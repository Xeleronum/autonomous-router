/**
 * autonomous-router: a plugin for OpenCode 2.x (@opencode/plugin >= 2.4.3, promise API).
 *
 * It picks the model and the reasoning effort for the task on its own while preserving Prompt Caching: the
 * reasoning effort changes first, and only past the edge of the scale does the model.
 *   catalog      -> ctx.model.list(), read at first use and again on every message of a routed session
 *   routing      -> ctx.session.hook("prompt") + ctx.session.switchModel(), before the first step of a session
 *   dispatcher   -> ctx.experimental.generate.text() with an abortable timeout and a neutral default as the fallback
 *   self-control -> the `adjust_cognition` tool (ctx.tool.transform)
 *   memory       -> ctx.storage, one key per session, written when an execution ends
 *
 * Every hook catches its own errors and reports them on stderr: a hook that throws fails the user's turn. The
 * host shows that output only with logs asked for, so what the user must know also goes into the first turn:
 * a line of the system prompt when a session is not routed, and the status direction of the tool. The
 * human-facing `router_control` tool answers for the whole project: the full status, and the pause that
 * stops the steering (in the storage, so a reload keeps it).
 */
import { Plugin } from "@opencode/plugin";
import { Schema } from "effect";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { ROUTER_RPC } from "./bridge.ts";

type Level = "low" | "medium" | "high";
type Tier = "fast" | "balanced" | "deep";
type Direction = "up" | "down";
type Outcome = "succeeded" | "failed" | "interrupted";
type Source = "memory" | "default" | "dispatcher";
type Decision = { model: number; level: Level; variant?: string };
type ModelInfo = Awaited<ReturnType<Plugin.Context["model"]["list"]>>["data"][number];
type SessionInfo = Awaited<ReturnType<Plugin.Context["session"]["get"]>>;

interface Tiers {
  fast?: string;
  balanced?: string;
  deep?: string;
}

interface Options {
  ladder: string[]; // "providerID/modelID" list, the whole ladder in order; empty: tiers, then pool, then the rest
  tiers: Tiers; // "providerID/modelID" per tier, cheap to capable; empty: ladder, then pool, then the rest
  pool: string[]; // "providerID/modelID" list: the only models allowed, order left to the ranking
  notes: Record<string, string>; // one line per model, the user's hint for the ranking and the dispatcher
  dispatcher: string; // "cheapest" | "free" | "providerID/modelID"
  dispatcherLevel: Level; // the explicit effort of the auxiliary dispatcher calls, resolved on its model
  llmDispatcher: boolean;
  dispatcherTimeoutMs: number;
  maxSwitchesPerTurn: number;
  cooldownMs: number;
  tool: boolean;
  control: boolean; // the human-facing `router_control` tool: status, pause, resume
  routeChildren: boolean;
  explicitModel: "learn" | "keep" | "ignore"; // what a session that starts on a model means
  observe: boolean;
  notices: boolean; // a line in the system prompt of the first turn when a session is not routed
  reroute: boolean; // re-ask the dispatcher at the anchors: a compaction and an agent switch
  briefing: boolean; // keep a one-line task summary, written by the dispatcher model each execution
  memoryLimit: number; // records kept; 0 turns the memory off
  rateLimitFallback: boolean; // on a 429 mark the model cooling and move its sessions down the ladder
  compactHandoff: boolean; // on an up blocked by the neighbors' windows, queue a compaction and hand the session over at the anchor
}

interface Rung {
  readonly id: string;
  readonly level: Level;
}

interface Entry {
  readonly key: string; // "providerID/modelID"
  readonly providerID: string;
  readonly id: string;
  readonly name: string;
  readonly status: string;
  readonly input: number; // USD per million tokens, base context tier; 0 for subscription and free models
  readonly output: number;
  readonly context: number; // context window in tokens
  readonly inputs: readonly string[]; // input media the host knows: "text", "image", ...; empty = unknown, nothing assumed
  readonly rungs: readonly Rung[]; // by rising effort; empty for a model with a fixed effort
}

interface Catalog {
  readonly ladder: readonly Entry[]; // cheap to capable
  readonly byKey: ReadonlyMap<string, Entry>; // every enabled chat model with tool calling
  readonly candidates: readonly Entry[]; // everything allowed on the ladder: config universe or all recent models
  readonly missing: readonly string[]; // model refs the configuration named that are not available
  readonly explicit: boolean; // the order came from the configuration (ladder or tiers), the ranking must not touch it
  readonly warnings: readonly string[];
}

interface Position {
  index: number;
  rung?: Rung;
  level: Level;
}

type Step = { moved: Position } | { moved: undefined; reason: "limit" | "context" | "cooling" | "media" };

interface State {
  sessionID: string;
  start: string; // "providerID/modelID#variant" chosen for the first message
  applied: string; // "providerID/modelID#variant" the router set last
  index: number; // place on the ladder
  level: Level;
  turns: number; // executions so far
  switches: number; // switches in the current turn
  escalations: number; // switches up the ladder, for the whole session
  lastSwitch: number; // 0 until the first switch: the cooldown runs between switches
  steps: number; // model steps of the session
  contextTokens: number; // estimate from the last request
  moving: boolean;
  handoffQueued: boolean; // a compaction the router queued to open a window-blocked step up; in memory only
  firstMessage: string; // the first user message, capped: the re-route prompt shows where the session began
  lastMessage: string; // the newest user message, capped: the re-route prompt shows where it stands
  reroutes: number; // switches made at the anchors (a compaction, an agent switch)
  compactionSummary?: string; // the summary of the last compaction; in memory only, it dies with the process
  briefing?: string; // the one-line task summary written by the dispatcher model; kept in the mark
  media: string[]; // media kinds the session's inputs carried ("image", ...); grows, never shrinks
  skills: string[]; // skill ids mentioned in the latest message; in memory only
  agent?: string; // the agent of the last request; in memory only
  tools?: { count: number; mcp: string[] }; // the last request's tool set; known only past the first step
}

interface MemoryRecord {
  sessionID: string;
  createdAt: number;
  updatedAt: number;
  profile?: string; // the grouping key of the withdrawn start rule; old records still carry it
  start: string;
  final: string;
  turns: number;
  steps: number;
  escalations: number;
  manual: boolean; // the user picked a model by hand
  outcome?: Outcome;
  cost: number;
  inputTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
}

interface MoveResult {
  text: string;
  switched: boolean;
  atLimit: boolean;
}

type ApplyResult = { ok: true; applied: string } | { ok: false; reason: "paused" | "manual" | "gone" };

interface PromptInput {
  sessionID: string;
  prompt: {
    text: string;
    files?: ReadonlyArray<{ uri: string; name?: string }>;
    skills?: ReadonlyArray<{ id: string }>;
  };
}

const LEVELS: readonly Level[] = ["low", "medium", "high"];
const TIERS: readonly Tier[] = ["fast", "balanced", "deep"];
const OUTCOMES: readonly Outcome[] = ["succeeded", "failed", "interrupted"];
// Every variant id the host generates from models.dev, listed by rising effort: the off switch, the effort levels,
// the budget pair (high, max) and the toggle (thinking). A model's variants form its scale in this order.
const LEVEL_OF_VARIANT: Record<string, Level> = {
  none: "low",
  minimal: "low",
  low: "low",
  medium: "medium",
  high: "high",
  xhigh: "high",
  max: "high",
  thinking: "high",
};
const VARIANT_RANK: Readonly<Record<string, number>> = Object.fromEntries(Object.keys(LEVEL_OF_VARIANT).map((id, index) => [id, index]));
// The media kinds the router tells apart, mapped from the file extensions an attachment can carry.
const EXTENSION_KIND: Readonly<Record<string, string>> = {
  png: "image", jpg: "image", jpeg: "image", webp: "image", gif: "image", bmp: "image", avif: "image",
  mp3: "audio", wav: "audio", ogg: "audio", flac: "audio", m4a: "audio",
  mp4: "video", webm: "video", mov: "video", mkv: "video", avi: "video",
  pdf: "pdf",
};
const MEDIA_KINDS: readonly string[] = ["image", "audio", "video", "pdf"];
const DEFAULTS: Options = {
  ladder: [],
  tiers: {},
  pool: [],
  notes: {},
  dispatcher: "cheapest",
  dispatcherLevel: "high",
  llmDispatcher: true,
  dispatcherTimeoutMs: 60_000,
  maxSwitchesPerTurn: 2,
  cooldownMs: 120_000,
  tool: true,
  control: true,
  routeChildren: false,
  explicitModel: "learn",
  observe: false,
  notices: true,
  reroute: true,
  briefing: true,
  memoryLimit: 200,
  rateLimitFallback: true,
  compactHandoff: true,
};
type NumberOption = "dispatcherTimeoutMs" | "maxSwitchesPerTurn" | "cooldownMs" | "memoryLimit";
const RANGES: Readonly<Record<NumberOption, readonly [number, number]>> = {
  dispatcherTimeoutMs: [100, 120_000],
  maxSwitchesPerTurn: [0, 20],
  cooldownMs: [0, 3_600_000],
  memoryLimit: [0, 100_000],
};
const CATALOG_TTL_MS = 10 * 60_000;
const MAX_STATES = 500;
const MAX_MARKS = 500;
const MAX_NOTES = 30;
const MARK_PREFIX = "route:";
const MEMORY_PREFIX = "memory:";
const START_PREFIX = "start:";
const RANK_PREFIX = "rank:";
const PAUSED_PREFIX = "paused:";
const DISPATCHER_PREFIX = "dispatcher:";
const MODELS_PREFIX = "models:";
// A model that answered 429 stays out of the picks at least this long, at most an hour; in between, what the provider asked.
const COOL_MIN_MS = 60_000;
const COOL_MAX_MS = 3_600_000;
const COOL_DEFAULT_MS = 600_000;
const MAX_COOLING = 64;
// buildCatalog says this when prices cannot order anything; rankLadder takes the message back once it ordered the models.
const NO_ORDER_WARNING = "no model order: prices rank nothing here and the ranking did not answer; set \"ladder\" in .opencode/autonomous-router.json to order the models by hand";
// The host drops what a plugin prints unless logs are asked for, so what the user must know goes where it is
// seen: one line of the system prompt of the first turn, for the agent to pass on once.
const TELL_ONCE = " Tell the user about it once, in one sentence, in the user's language, then get on with the task.";

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const describe = (error: unknown): string => (error instanceof Error ? error.message : String(error));
const log = (message: string): void => console.error(`[autonomous-router] ${message}`);
// The stored value crosses JSON: the round trip drops `undefined` and proves the value is JSON, without a cast.
const toJson = (value: unknown): Schema.Json => JSON.parse(JSON.stringify(value)) as Schema.Json;

// "providerID/modelID", split at the first slash: a model id may carry slashes of its own.
function parseRef(ref: string): { providerID: string; id: string } | undefined {
  const match = /^([^/\s#]+)\/([^#\s]+)$/.exec(ref);
  return match ? { providerID: match[1], id: match[2] } : undefined;
}

// What a dispatcher may be named: the two auto picks, or one model of the catalog.
function dispatcherRefOk(ref: string): boolean {
  return ref === "cheapest" || ref === "free" || parseRef(ref) !== undefined;
}

// The per-project models override, changed from the UI at runtime and kept in the storage like the pause:
// which models of the ladder are switched off, and the order snapshot of the last hand arrangement. A model
// absent from the snapshot stands at its base place; a snapshot ref the catalog no longer knows is ignored.
interface ModelsOverride {
  disabled: string[];
  order: string[];
}

// One model of the manager's columns — the shape of the bridge's `models` answer.
interface ModelRow {
  ref: string;
  name: string;
  provider: string;
  price: string;
  context: number;
  efforts: string[];
  cooling?: number;
  note?: string;
}

const isStringArray = (value: unknown): value is string[] => Array.isArray(value) && value.every((item) => typeof item === "string");

// The override shapes the ladder only: `byKey` keeps every catalog model, so a session left on a switched-off
// model is let go by the ordinary off-ladder rules, and a re-enabled model returns to its snapshot place.
function withOverride(catalog: Catalog, override: ModelsOverride | undefined): Catalog {
  if (!override || (override.disabled.length === 0 && override.order.length === 0)) return catalog;
  const disabled = new Set(override.disabled);
  const place = new Map(override.order.map((key, index) => [key, index]));
  const ladder = catalog.ladder
    .filter((entry) => !disabled.has(entry.key))
    .map((entry, index) => ({ entry, rank: place.get(entry.key) ?? override.order.length + index }))
    .sort((left, right) => left.rank - right.rank)
    .map((item) => item.entry);
  return { ...catalog, ladder };
}

const byPrice = (left: Entry, right: Entry): number => left.input - right.input || left.output - right.output;

function buildCatalog(models: readonly ModelInfo[], config: Pick<Options, "ladder" | "tiers" | "pool">): Catalog {
  const byKey = new Map<string, Entry>();
  for (const model of models) {
    if (!model.enabled || (model.type ?? "chat") !== "chat" || model.capabilities.tools === false) continue;
    const base = model.cost.find((cost) => cost.tier === undefined) ?? model.cost[0];
    const entry: Entry = {
      key: `${model.providerID}/${model.id}`,
      providerID: model.providerID,
      id: model.id,
      name: model.name,
      status: model.status,
      input: base?.input ?? 0,
      output: base?.output ?? 0,
      context: model.limit.context,
      inputs: model.capabilities.input,
      rungs: model.variants
        .map((variant) => ({ id: variant.id, level: LEVEL_OF_VARIANT[variant.id] }))
        .filter((rung): rung is Rung => rung.level !== undefined)
        .sort((left, right) => VARIANT_RANK[left.id] - VARIANT_RANK[right.id]),
    };
    if (!byKey.has(entry.key)) byKey.set(entry.key, entry);
  }
  const warnings: string[] = [];
  const missing: string[] = [];
  const wanted = (refs: readonly string[]): Entry[] => {
    const found: Entry[] = [];
    for (const ref of refs) {
      const entry = byKey.get(ref);
      if (!entry) {
        missing.push(ref);
        warnings.push(`"${ref}" from the configuration is not an enabled chat model with tool calling`);
      } else if (!found.includes(entry)) found.push(entry);
    }
    return found;
  };
  const ladder: Entry[] = [];
  let explicit = false;
  let candidates: readonly Entry[];
  if (config.ladder.length > 0) {
    // The whole order, named by the user: wins over everything, the ranking must not touch it.
    ladder.push(...wanted(config.ladder));
    explicit = true;
    candidates = ladder;
  } else if (Object.keys(config.tiers).length > 0) {
    // The old three-slot form: kept working, read as a three-model ladder.
    const configured = TIERS.map((tier) => config.tiers[tier]).filter((ref): ref is string => ref !== undefined);
    ladder.push(...wanted(configured));
    explicit = true;
    candidates = ladder;
  } else if (config.pool.length > 0) {
    // Only these models, but the order is not given: the ranking (or the price) provides it.
    candidates = wanted(config.pool);
    ladder.push(...candidates.filter((entry) => entry.input > 0 || entry.output > 0).sort(byPrice));
  } else {
    candidates = [...byKey.values()].filter((entry) => entry.status !== "deprecated" && entry.status !== "alpha");
    // The provisional order while no ranking has answered; free-per-token models join through the ranking only.
    ladder.push(...candidates.filter((entry) => entry.input > 0 || entry.output > 0).sort(byPrice));
  }
  if (ladder.length === 0 && candidates.length > 0) warnings.push(NO_ORDER_WARNING);
  return { ladder, byKey, candidates, missing, explicit, warnings };
}

// The nearest place strictly below `from` that is open: not cooling, wide enough for the session's
// context, and able to read its media. The rate-limit fallback and the repair walk down only — a quota
// ran out, not the task.
function fallbackIndex(ladder: readonly Entry[], from: number, contextTokens: number, blocked: ReadonlySet<string>, needs: ReadonlySet<string> = new Set()): number | undefined {
  for (let index = from - 1; index >= 0; index -= 1) {
    const entry = ladder[index];
    if (blocked.has(entry.key)) continue;
    if (entry.context > 0 && entry.context < contextTokens) continue;
    if (!covers(entry, needs)) continue;
    return index;
  }
  return undefined;
}

// The rung closest to the wanted effort: the exact one, else the first above it, else the top one.
function nearestRung(entry: Entry, wanted: Level): Rung | undefined {
  return (
    entry.rungs.find((rung) => rung.level === wanted) ??
    entry.rungs.find((rung) => LEVELS.indexOf(rung.level) > LEVELS.indexOf(wanted)) ??
    entry.rungs.at(-1)
  );
}

function positionOf(ladder: readonly Entry[], index: number, level: Level, variant?: string): Position {
  const entry = ladder[index];
  // An exact id was validated against the dispatcher's original pick. A media/cooling/window snap may have
  // changed the model since; only then is the nearest rung of the final model the safe fallback.
  const exact = variant === undefined ? undefined : entry.rungs.find((rung) => rung.id === variant && rung.level === level);
  const rung = exact ?? nearestRung(entry, level);
  return { index, rung, level: rung?.level ?? level };
}

// One step on the ladder: effort first, the neighboring model only past the edge of the current model's scale.
// `blocked` names cooling models (a rate limit): the neighbors walk past them, a walk that meets nothing else
// ends with the reason "cooling". `needs` names the media the session carries: a model that cannot read it
// fails as surely as a narrow window, so it is stepped past, reason "media".
function stepPosition(ladder: readonly Entry[], current: Position, direction: Direction, contextTokens: number, blocked: ReadonlySet<string> = new Set(), needs: ReadonlySet<string> = new Set()): Step {
  const rungs = ladder[current.index].rungs;
  const at = current.rung ? rungs.indexOf(current.rung) : -1;
  const adjacent = direction === "up" ? at + 1 : at - 1;
  if (at >= 0 && adjacent >= 0 && adjacent < rungs.length) {
    const rung = rungs[adjacent];
    return { moved: { index: current.index, rung, level: rung.level } };
  }
  const step = direction === "up" ? 1 : -1;
  let tooNarrow = false;
  let mediaBlocked = false;
  let blockedOnly = false;
  for (let index = current.index + step; index >= 0 && index < ladder.length; index += step) {
    const entry = ladder[index];
    if (blocked.has(entry.key)) {
      blockedOnly = true;
      continue;
    }
    // A window smaller than the context would fail on its first request.
    if (entry.context > 0 && entry.context < contextTokens) {
      tooNarrow = true;
      continue;
    }
    // So would a model the media does not fit.
    if (!covers(entry, needs)) {
      mediaBlocked = true;
      continue;
    }
    // Keep an exact id across a model hop when possible (max -> max), else map its abstract level.
    const currentVariant = current.rung?.id;
    const rung = (currentVariant === undefined ? undefined : entry.rungs.find((rung) => rung.id === currentVariant)) ?? nearestRung(entry, current.level);
    return { moved: { index, rung, level: rung?.level ?? current.level } };
  }
  return { moved: undefined, reason: tooNarrow ? "context" : mediaBlocked ? "media" : blockedOnly ? "cooling" : "limit" };
}

function normalizeOptions(raw: Record<string, unknown>): { options: Options; problems: string[] } {
  const problems: string[] = [];
  const options: Options = { ...DEFAULTS, tiers: {} };
  const ref = (value: unknown): string | undefined => (typeof value === "string" && parseRef(value) ? value : undefined);
  for (const [key, value] of Object.entries(raw)) {
    if (value === undefined) continue;
    const bad = (expected: string) => problems.push(`${key}: expected ${expected}`);
    switch (key) {
      case "tiers": {
        const tiers: Tiers = {};
        for (const tier of TIERS) {
          const found = isRecord(value) ? ref(value[tier]) : undefined;
          if (found) tiers[tier] = found;
        }
        if (isRecord(value) && Object.keys(tiers).length > 0) options.tiers = tiers;
        else bad('an object like {"fast": "providerID/modelID"}');
        break;
      }
      case "ladder":
      case "pool": {
        const refs = Array.isArray(value) ? value.map(ref).filter((item): item is string => item !== undefined) : [];
        if (Array.isArray(value) && refs.length > 0 && refs.length === value.length) options[key] = refs;
        else bad('an array of "providerID/modelID"');
        break;
      }
      case "notes": {
        if (!isRecord(value)) {
          bad('an object "providerID/modelID" -> note');
          break;
        }
        const notes: Record<string, string> = {};
        let good = true;
        for (const [model, note] of Object.entries(value)) {
          const line = typeof note === "string" ? sanitizeNote(note) : "";
          if (!ref(model) || !line || Object.keys(notes).length >= MAX_NOTES) {
            good = false;
            break;
          }
          notes[model] = line;
        }
        if (good) options.notes = notes;
        else bad(`an object "providerID/modelID" -> one short line per model, at most ${MAX_NOTES} entries`);
        break;
      }
      case "dispatcher": {
        const found = value === "cheapest" || value === "free" ? value : ref(value);
        if (found) options.dispatcher = found;
        else bad('"cheapest", "free" or "providerID/modelID"');
        break;
      }
      case "dispatcherLevel": {
        const found = LEVELS.find((level) => level === value);
        if (found) options.dispatcherLevel = found;
        else bad('"low", "medium" or "high"');
        break;
      }
      case "llmDispatcher":
      case "tool":
      case "control":
      case "routeChildren":
      case "observe":
      case "notices":
      case "reroute":
      case "briefing":
      case "rateLimitFallback":
      case "compactHandoff":
        if (typeof value === "boolean") options[key] = value;
        else bad("a boolean");
        break;
      case "explicitModel":
        if (value === "learn" || value === "keep" || value === "ignore") options.explicitModel = value;
        else bad('"learn", "keep" or "ignore"');
        break;
      case "dispatcherTimeoutMs":
      case "maxSwitchesPerTurn":
      case "cooldownMs":
      case "memoryLimit": {
        const [min, max] = RANGES[key];
        if (typeof value === "number" && Number.isFinite(value) && value >= min && value <= max) options[key] = value;
        else bad(`a number from ${min} to ${max}`);
        break;
      }
      default:
        problems.push(`unknown option "${key}"`);
    }
  }
  return { options, problems };
}

// The first {...} of an answer as JSON, when it is one.
function parseJson(text: string): unknown {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start === -1 || end <= start) return undefined;
  try {
    return JSON.parse(text.slice(start, end + 1));
  } catch {
    return undefined;
  }
}

// The dispatcher's answer: a place on the ladder and an effort. The optional exact variant must already
// exist on that model and agree with its Level; an invented id is off-schema, never repaired into a request.
function parseDecision(text: string, ladder: readonly Entry[]): Decision | undefined {
  const value = parseJson(text);
  if (!isRecord(value)) return undefined;
  const level = LEVELS.find((item) => item === value.level);
  const place = typeof value.model === "number" && Number.isInteger(value.model) && value.model >= 0 && value.model < ladder.length ? value.model : undefined;
  if (level === undefined || place === undefined) return undefined;
  if (value.variant === undefined) return { model: place, level };
  if (typeof value.variant !== "string") return undefined;
  const rung = ladder[place].rungs.find((item) => item.id === value.variant);
  return rung !== undefined && LEVEL_OF_VARIANT[value.variant] === level && rung.level === level ? { model: place, level, variant: value.variant } : undefined;
}

// The neutral default stands when the dispatcher is off, unavailable or answers off-schema: the lowest
// place of the ladder, without reading the text. Conservative by money — reaching the right effort is
// the duty of the adjustments the model asks for, not of the start.
const DEFAULT_DECISION: Decision = { model: 0, level: "low" };

// A ranking answer, or a cached one: a permutation of exactly these keys, else nothing.
function isPermutation(value: unknown, keys: readonly string[]): value is readonly string[] {
  if (!Array.isArray(value) || value.length !== keys.length) return false;
  const seen = new Set<string>();
  for (const item of value) {
    if (typeof item !== "string" || !keys.includes(item) || seen.has(item)) return false;
    seen.add(item);
  }
  return true;
}

function parseRanking(text: string, keys: readonly string[]): readonly string[] | undefined {
  const value = parseJson(text);
  return isRecord(value) && isPermutation(value.order, keys) ? value.order : undefined;
}

// A refusal the session can route around: the provider is throttling or the quota is out. The status code
// is the strong sign; the words cover the providers that wrap the error or name it their own way.
function isRateLimit(error: unknown): boolean {
  if (!isRecord(error)) return false;
  if (error.status === 429) return true;
  if (error.retryAfterMs !== undefined) return true;
  return /rate.?limit|quota|too many requests|usage limit|limit reached/i.test(`${String(error.type ?? "")} ${String(error.message ?? "")}`);
}

// How long the model stays out of the picks: what the provider asked, bounded to sane limits.
function coolMs(error: unknown): number {
  const asked = isRecord(error) && typeof error.retryAfterMs === "number" && error.retryAfterMs > 0 ? error.retryAfterMs : COOL_DEFAULT_MS;
  return Math.min(Math.max(asked, COOL_MIN_MS), COOL_MAX_MS);
}

// A short stable label for a set of model keys: one cache entry per set, whatever the order had been.
function hashKeys(keys: readonly string[]): string {
  let hash = 0x811c9dc5;
  for (const character of [...keys].sort().join("\n")) {
    hash ^= character.codePointAt(0) ?? 0;
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16);
}

// The task briefing: one line about the session, written by the dispatcher model, stored, and shown to the
// dispatcher again at a re-route. It is the one model-written string that ever reaches a prompt, so it is
// sanitized hard: whitespace collapsed, control characters dropped, bounded.
function sanitizeBriefing(text: string): string {
  const line = text.replace(/\s+/g, " ").trim();
  let clean = "";
  for (const character of line) {
    const code = character.codePointAt(0) ?? 0;
    if (code >= 32 && code !== 127) clean += character;
  }
  return clean.slice(0, 160);
}

// The user's note about a model: one short line, sanitized like a briefing, so a config cannot break a prompt.
function sanitizeNote(text: string): string {
  return sanitizeBriefing(text).slice(0, 120);
}

// Tokens of a request from the length of its text. Three characters per token overestimates Cyrillic and code a
// little, which is the safe side for a window check.
function estimateTokens(value: unknown): number {
  let characters = 0;
  const walk = (node: unknown, depth: number) => {
    if (depth > 16) return;
    if (typeof node === "string") characters += node.length;
    else if (Array.isArray(node)) for (const item of node) walk(item, depth + 1);
    else if (isRecord(node)) for (const item of Object.values(node)) walk(item, depth + 1);
  };
  walk(value, 0);
  return Math.ceil(characters / 3);
}

// The media kinds of a message's attachments, from what the file names say: the data: prefix carries the
// type, else the extension of the name or the uri. What neither names is taken as plain text.
function mediaKinds(files: ReadonlyArray<{ uri: string; name?: string }>): ReadonlySet<string> {
  const kinds = new Set<string>();
  for (const file of files) {
    const data = /^data:(image|audio|video)\//.exec(file.uri);
    if (data) {
      kinds.add(data[1]);
      continue;
    }
    if (/^data:application\/pdf\b/.test(file.uri)) {
      kinds.add("pdf");
      continue;
    }
    for (const source of [file.name, file.uri]) {
      const match = /\.([a-z0-9]+)(?:[?#].*)?$/i.exec(source ?? "");
      const kind = match ? EXTENSION_KIND[match[1].toLowerCase()] : undefined;
      if (kind) kinds.add(kind);
    }
  }
  return kinds;
}

// The media kinds the host itself wrote on the request's parts: the exact words where the file names only
// guess. Walks the request like estimateTokens and reads the `mime` of the file parts, nothing else.
function mimeKinds(node: unknown): ReadonlySet<string> {
  const kinds = new Set<string>();
  const walk = (item: unknown, depth: number): void => {
    if (depth > 16) return;
    if (Array.isArray(item)) for (const child of item) walk(child, depth + 1);
    else if (isRecord(item)) {
      for (const [key, child] of Object.entries(item)) {
        if (key === "mime" && typeof child === "string") {
          const kind = /^(image|audio|video)\//.exec(child);
          if (kind) kinds.add(kind[1]);
          else if (/^application\/pdf\b/.test(child)) kinds.add("pdf");
        } else walk(child, depth + 1);
      }
    }
  };
  walk(node, 0);
  return kinds;
}

// A model covers the session's media when the host lists every kind among its inputs. An empty list says
// the host does not know, and nothing is assumed either way.
function covers(entry: Entry, needs: ReadonlySet<string>): boolean {
  if (needs.size === 0 || entry.inputs.length === 0) return true;
  return [...needs].every((kind) => entry.inputs.includes(kind));
}

// A model is usable when it is not cooling, its window can hold the session, and it can read its media.
// An empty capability list stays unknown, not a refusal; `covers` owns that rule.
function canUse(entry: Entry, contextTokens: number, blocked: ReadonlySet<string>, needs: ReadonlySet<string>): boolean {
  return !blocked.has(entry.key) && (entry.context <= 0 || entry.context >= contextTokens) && covers(entry, needs);
}

// The nearest usable place, searching one side of the choice first and then the other. `undefined` means that
// the whole ladder is unsuitable: a repair must not silently apply the original, known-bad place.
function snapToUsable(
  ladder: readonly Entry[],
  index: number,
  needs: ReadonlySet<string>,
  blocked: ReadonlySet<string> = new Set(),
  contextTokens = 0,
  preference: Direction = "up",
): number | undefined {
  if (canUse(ladder[index], contextTokens, blocked, needs)) return index;
  const first = preference === "up" ? 1 : -1;
  for (const step of [first, -first]) {
    for (let place = index + step; place >= 0 && place < ladder.length; place += step) {
      if (canUse(ladder[place], contextTokens, blocked, needs)) return place;
    }
  }
  return undefined;
}

// The media-only choice keeps its historical fallback when nothing covers the input: the choice stands,
// and the caller explains why. Routing that also has cooling or window facts uses `snapToUsable` directly.
function snapToCapable(ladder: readonly Entry[], index: number, needs: ReadonlySet<string>): number {
  return snapToUsable(ladder, index, needs) ?? index;
}

// The MCP servers of a request's tool set: the host builds those names as "mcp__<server>__<tool>", so the
// server is everything between the prefix and the last separator. Unique, capped, in a stable order.
function mcpOf(tools: Record<string, unknown>): string[] {
  const found = new Set<string>();
  for (const key of Object.keys(tools)) {
    if (!key.startsWith("mcp__")) continue;
    const rest = key.slice("mcp__".length);
    const at = rest.lastIndexOf("__");
    if (at > 0) found.add(rest.slice(0, at));
  }
  return [...found].sort().slice(0, 8);
}

// Ids that may reach a prompt: short, no separators the line's shape would not survive. Anything else is
// dropped; an empty result means the line is not written at all.
function sanitizeIdList(ids: ReadonlyArray<unknown>): string[] {
  const seen = new Set<string>();
  for (const id of ids) {
    if (typeof id !== "string" || !/^[a-zA-Z0-9._-]{1,48}$/.test(id) || seen.has(id)) continue;
    seen.add(id);
    if (seen.size >= 8) break;
  }
  return [...seen];
}

// "providerID/modelID#variant" as the router writes it; the host reports "default" when it applied no variant.
function appliedOf(model: { providerID: string; id: string; variant?: string } | undefined): string {
  if (!model) return "";
  return `${model.providerID}/${model.id}${model.variant && model.variant !== "default" ? `#${model.variant}` : ""}`;
}

function split(applied: string): [string, string | undefined] {
  const at = applied.indexOf("#");
  return at === -1 ? [applied, undefined] : [applied.slice(0, at), applied.slice(at + 1)];
}

// "14:02" for the status lines: the wall clock of the moment, minutes zero-padded.
const clock = (at: number): string => {
  const date = new Date(at);
  return `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
};

// "3 min ago" for the status lines; an hour or more keeps the coarse unit.
const ago = (at: number): string => {
  const minutes = Math.max(0, Math.round((Date.now() - at) / 60_000));
  return minutes >= 60 ? `${Math.floor(minutes / 60)} h ${minutes % 60} min` : `${minutes} min`;
};

// The compact one-line form of the state, for the status slots of the TUI: the project facts first,
// then the session's own, when the session is routed. An absent fact takes no room.
type LineProject = {
  paused: boolean;
  pausedFor: number; // ms the router has been paused; 0 when not paused
  dispatcher: string; // "providerID/modelID", empty when off or not read yet
  dispatcherLast?: { ok: boolean; ms: number };
  models?: string; // "kept/whole": the UI's models override is on
  cooling: number; // how many models are cooling from rate limits
  observe: boolean;
};
type LineSession = {
  applied: string;
  level: Level;
  switches: number;
  maxSwitches: number;
  cooldownLeft: number; // seconds; 0 when none is running
};
function lineOf(project: LineProject, session?: LineSession): string {
  const parts: string[] = [];
  if (project.observe) parts.push("observe");
  if (project.paused) parts.push(project.pausedFor >= 60_000 ? `paused ${Math.round(project.pausedFor / 60_000)}m` : "paused");
  if (project.models) parts.push(`models ${project.models}`);
  if (project.dispatcher)
    parts.push(
      project.dispatcherLast
        ? `dispatcher ${project.dispatcher} ${project.dispatcherLast.ok ? `ok ${project.dispatcherLast.ms}ms` : `failed ${Math.round(project.dispatcherLast.ms / 1000)}s`}`
        : `dispatcher ${project.dispatcher}`,
    );
  if (project.cooling > 0) parts.push(`cooling ${project.cooling}`);
  if (session) {
    parts.push(`${session.applied} at ${session.level}`, `switches ${session.switches}/${session.maxSwitches}`);
    if (session.cooldownLeft > 0) parts.push(`cooldown ${session.cooldownLeft}s`);
  }
  return `router: ${parts.join(" · ") || "idle"}`;
}

// A record read back from the storage: every field is checked, a damaged record is ignored.
function readRecord(value: unknown): MemoryRecord | undefined {
  if (!isRecord(value)) return undefined;
  const text = (key: string): string | undefined => (typeof value[key] === "string" ? value[key] : undefined);
  const number = (key: string): number | undefined => (typeof value[key] === "number" ? value[key] : undefined);
  const sessionID = text("sessionID");
  const createdAt = number("createdAt");
  const updatedAt = number("updatedAt");
  const start = text("start");
  const final = text("final");
  const turns = number("turns");
  const steps = number("steps");
  const escalations = number("escalations");
  const cost = number("cost");
  const inputTokens = number("inputTokens");
  const outputTokens = number("outputTokens");
  const reasoningTokens = number("reasoningTokens");
  const cacheReadTokens = number("cacheReadTokens");
  const cacheWriteTokens = number("cacheWriteTokens");
  if (
    sessionID === undefined ||
    createdAt === undefined ||
    updatedAt === undefined ||
    start === undefined ||
    final === undefined ||
    turns === undefined ||
    steps === undefined ||
    escalations === undefined ||
    cost === undefined ||
    inputTokens === undefined ||
    outputTokens === undefined ||
    reasoningTokens === undefined ||
    cacheReadTokens === undefined ||
    cacheWriteTokens === undefined
  ) {
    return undefined;
  }
  return {
    sessionID,
    createdAt,
    updatedAt,
    profile: text("profile"),
    start,
    final,
    turns,
    steps,
    escalations,
    manual: value.manual === true,
    outcome: OUTCOMES.find((item) => item === value.outcome),
    cost,
    inputTokens,
    outputTokens,
    reasoningTokens,
    cacheReadTokens,
    cacheWriteTokens,
  };
}

// An auto-discovered plugin gets no options from the configuration: ctx.options is empty. The single-file form
// reads them from the project instead; in the configured directory form `plugins[].options` wins per key.
async function readOptionsFile(directory: string, problems?: string[]): Promise<Record<string, unknown>> {
  try {
    const value: unknown = JSON.parse(await readFile(path.join(directory, ".opencode", "autonomous-router.json"), "utf8"));
    if (!isRecord(value)) throw new Error("the top level is not an object");
    return value;
  } catch (error) {
    if (!(error instanceof Error && "code" in error && error.code === "ENOENT")) {
      const message = `options file ignored: ${describe(error)}`;
      log(message);
      problems?.push(message);
    }
    return {};
  }
}

export default Plugin.define({
  id: "autonomous-router",
  async setup(ctx) {
    const fileProblems: string[] = [];
    const fileOptions = await readOptionsFile(ctx.location.directory, fileProblems);
    const normalized = normalizeOptions({ ...fileOptions, ...ctx.options });
    const options = normalized.options;
    const problems = [...fileProblems, ...normalized.problems];
    const reported = new Set<string>();
    const warnOnce = (key: string, message: string) => {
      if (reported.has(key)) return;
      reported.add(key);
      log(message);
    };
    for (const problem of problems) warnOnce(problem, `ignored ${problem}`);

    // The pause: the steering stops for the whole project, the observation and the memory keep working. The
    // flag lives in the storage, so a reload does not quietly wake the router behind the user's back; a
    // damaged value reads as "not paused" and is overwritten at the next change.
    let paused = false;
    let pausedAt = 0;
    const pausedKey = `${PAUSED_PREFIX}${ctx.location.directory}`;
    const storedPause = await ctx.storage.get(pausedKey).catch(() => undefined);
    if (isRecord(storedPause) && storedPause.schema === 1 && typeof storedPause.pausedAt === "number") {
      paused = true;
      pausedAt = storedPause.pausedAt;
    }
    const setPaused = async (value: boolean): Promise<boolean> => {
      paused = value;
      pausedAt = value ? Date.now() : 0;
      try {
        if (value) await ctx.storage.set(pausedKey, toJson({ schema: 1, pausedAt }));
        else await ctx.storage.remove(pausedKey);
        return true;
      } catch (error) {
        log(`the pause state is not persisted: ${describe(error)}`);
        return false;
      }
    };
    // The change notice to the TUI parts, published over the rpc bridge. Nothing is registered at this
    // point of the setup, so it starts as a no-op and takes the real publisher once the bridge is in.
    let emitChanged: (kind: "pause" | "resume" | "switch" | "cool" | "dispatcher" | "models", extra?: { text?: string; sessionID?: string }) => void = () => undefined;
    // The one reply both the router_control tool and the rpc bridge answer with; it also carries the
    // change notice to the TUI parts, which toast it.
    const setPausedReply = async (wanted: boolean): Promise<string> => {
      if (paused === wanted)
        return wanted
          ? `The router is already paused${pausedAt > 0 ? ` since ${clock(pausedAt)}` : ""}; nothing changed.`
          : "The router is already running; nothing changed.";
      const persisted = await setPaused(wanted);
      const reply =
        (wanted
          ? "The router is paused: it steers nothing until you resume it. Sessions keep their current model; a turn already under way finishes on it."
          : "The router resumes: the next message is routed as usual.") +
        (persisted
          ? ""
          : wanted
            ? " The pause is not persisted: a reload forgets it."
            : " The resume is not persisted: a reload restores the pause.");
      emitChanged(wanted ? "pause" : "resume", { text: reply });
      return reply;
    };

    // The dispatcher override: the same setting as the `dispatcher` option, but changed from the UI at
    // runtime and kept per project, like the pause. `undefined` means the configured default stands.
    let dispatcherRef: string | undefined;
    const dispatcherKey = `${DISPATCHER_PREFIX}${ctx.location.directory}`;
    const storedDispatcher = await ctx.storage.get(dispatcherKey).catch(() => undefined);
    if (isRecord(storedDispatcher) && storedDispatcher.schema === 1 && typeof storedDispatcher.ref === "string" && dispatcherRefOk(storedDispatcher.ref)) {
      dispatcherRef = storedDispatcher.ref;
    }
    // The one name every consumer reads: the override, else the configured default.
    const effectiveDispatcher = (): string => dispatcherRef ?? options.dispatcher;
    const describeDispatcherChoice = (): string =>
      dispatcherRef
        ? `The dispatcher is now ${dispatcherRef} (chosen in the UI; the configured default is ${options.dispatcher}).`
        : `The dispatcher override is lifted: ${options.dispatcher} (the configured default) stands again.`;
    const setDispatcherRef = async (ref: string | undefined): Promise<string> => {
      dispatcherRef = ref;
      try {
        if (ref === undefined) await ctx.storage.remove(dispatcherKey);
        else await ctx.storage.set(dispatcherKey, toJson({ schema: 1, ref }));
      } catch (error) {
        log(`the dispatcher choice is not persisted: ${describe(error)}`);
      }
      emitChanged("dispatcher");
      return describeDispatcherChoice();
    };

    const states = new Map<string, State>();
    // Sessions of the observation mode: counted and logged, never switched.
    const observed = new Map<string, { start: string; steps: number; turns: number }>();
    // New sessions first seen under the pause may have run before the resume; their outcome must not make
    // them look like old sessions the plugin never saw. The set is in-memory, like the route decision itself.
    const deferred = new Set<string>();
    // Why a session is not routed, for the log, the status and the notice of its first turn.
    const unrouted = new Map<string, { reason: string; notice?: string }>();
    const notices = new Map<string, { text: string; turns: number }>();
    // Models that answered a rate limit, until the provider's wait is over: out of every pick, in every session.
    // Quota is account-wide, so a mark from one session protects them all.
    const cooling = new Map<string, number>();
    const isCooling = (key: string): boolean => {
      const until = cooling.get(key);
      if (until === undefined) return false;
      if (until <= Date.now()) {
        cooling.delete(key);
        return false;
      }
      return true;
    };
    const coolingKeys = (): Set<string> => {
      const now = Date.now();
      for (const [key, until] of cooling) if (until <= now) cooling.delete(key);
      return new Set(cooling.keys());
    };
    // The cooling marks with their remaining time, for the status line.
    const coolingList = (): Array<{ key: string; minutes: number }> => {
      const now = Date.now();
      const list: Array<{ key: string; minutes: number }> = [];
      for (const [key, until] of cooling) {
        if (until <= now) cooling.delete(key);
        else list.push({ key, minutes: Math.ceil((until - now) / 60_000) });
      }
      return list.sort((left, right) => left.key.localeCompare(right.key));
    };
    // The ranked orders seen in this process: the cache of record is the storage, this one saves the read.
    const rankMemory = new Map<string, readonly string[]>();
    const controller = new AbortController();
    // Prompt repairs await an active tool/anchor switch instead of disappearing on `state.moving`. Every
    // steering finally notifies this set; several waiting prompts then re-check and enter repair one by one.
    const steeringWaiters = new Map<string, Set<() => void>>();
    const notifySteering = (state: State): void => {
      const waiters = steeringWaiters.get(state.sessionID);
      steeringWaiters.delete(state.sessionID);
      if (waiters) for (const resolve of waiters) resolve();
    };
    const waitForSteering = (state: State): Promise<void> => {
      if (!state.moving) return Promise.resolve();
      return new Promise<void>((resolve) => {
        let finished = false;
        const finish = () => {
          if (finished) return;
          finished = true;
          controller.signal.removeEventListener("abort", finish);
          const current = steeringWaiters.get(state.sessionID);
          current?.delete(finish);
          if (current?.size === 0) steeringWaiters.delete(state.sessionID);
          resolve();
        };
        const waiters = steeringWaiters.get(state.sessionID) ?? new Set<() => void>();
        waiters.add(finish);
        steeringWaiters.set(state.sessionID, waiters);
        if (controller.signal.aborted) finish();
        else controller.signal.addEventListener("abort", finish, { once: true });
      });
    };
    let catalog: Catalog = { ladder: [], byKey: new Map(), candidates: [], missing: [], explicit: false, warnings: [] };
    let catalogAt = 0;
    let refreshing: Promise<void> | undefined;
    // What a session that is not routed needs to know, once: the notice lives through the first turn only.
    const leaveAlone = (sessionID: string, reason: string, notice?: string) => {
      if (unrouted.size > MAX_STATES) unrouted.clear();
      if (unrouted.has(sessionID)) return;
      unrouted.set(sessionID, { reason, ...(notice ? { notice } : {}) });
      if (notice && options.notices) notices.set(sessionID, { text: `[autonomous-router] ${notice}${TELL_ONCE}`, turns: 0 });
      log(`session ${sessionID} is left alone: ${reason}`);
    };

    // The list is incomplete while the plugin loads: models of configured providers appear later. So the catalog
    // is never read at setup, only when a session needs it.
    const refreshCatalog = async (): Promise<void> => {
      // Parallel cold prompts share both the catalog read and its ranking request. A forced refresh that is
      // already running is also the freshest one its callers can wait for.
      if (refreshing) return refreshing;
      const task = (async () => {
        const listed = await ctx.model.list();
        catalog = buildCatalog(listed.data, options);
        catalogAt = Date.now();
        for (const warning of catalog.warnings) warnOnce(warning, warning);
        // The order was not named by the configuration: the ranking may improve it. Cached, so a message of a
        // routed session pays no request for it.
        await rankLadder();
        // The UI's choices go last, over every other order source; the base ladder is what they act on.
        baseLadder = catalog.ladder;
        catalog = withOverride(catalog, modelsOverride);
      })();
      refreshing = task;
      try {
        await task;
      } finally {
        if (refreshing === task) refreshing = undefined;
      }
    };
    const ensureCatalog = () => refreshing ?? (Date.now() - catalogAt > CATALOG_TTL_MS || catalog.byKey.size === 0 ? refreshCatalog() : Promise.resolve());
    // A fresh ladder, read now: the callers keep this one reference, so a refresh by another session cannot move
    // the ground under a switch that is half done.
    const currentLadder = async (): Promise<readonly Entry[]> => {
      await ensureCatalog();
      return catalog.ladder;
    };

    // The models override: read once at setup (a damaged value means none, like the pause), changed from the
    // UI at runtime. The manager toggles membership and rearranges the order; every change rebuilds the
    // catalog, so every consumer — routing, stepping, the dispatcher's decision space, the picker — sees it.
    let modelsOverride: ModelsOverride | undefined;
    const modelsKey = `${MODELS_PREFIX}${ctx.location.directory}`;
    const storedModels = await ctx.storage.get(modelsKey).catch(() => undefined);
    if (isRecord(storedModels) && storedModels.schema === 1 && isStringArray(storedModels.disabled) && isStringArray(storedModels.order)) {
      modelsOverride = { disabled: [...storedModels.disabled], order: [...storedModels.order] };
    }
    // The ladder before the override: the manager needs it to tell a switched-off model from one the base
    // rules never placed, and to return a re-enabled model to its place.
    let baseLadder: readonly Entry[] = [];
    const modelsDescribe = (ref: string): string => {
      const entry = catalog.byKey.get(ref);
      return entry ? `${entry.key} — ${entry.name}` : ref;
    };
    // One row of the manager: the model, and the facts of the line about it under the lists. Both lists
    // stay cheap-first like the ladder — the manager turns them the strong end up.
    const modelRow = (entry: Entry): ModelRow => {
      const cooling = coolingList().find((item) => item.key === entry.key);
      const note = options.notes[entry.key];
      return {
        ref: entry.key,
        name: entry.name,
        provider: entry.providerID,
        price: entry.input === 0 && entry.output === 0 ? "free" : `$${entry.input}/$${entry.output}`,
        context: entry.context,
        // A provider may ship two variants of one level: the line about the model names the level once.
        efforts: [...new Set(entry.rungs.map((rung) => rung.level))],
        ...(cooling ? { cooling: cooling.minutes } : {}),
        ...(note ? { note } : {}),
      };
    };
    const modelsView = (): { active: ModelRow[]; inactive: ModelRow[]; customized: boolean } => ({
      active: catalog.ladder.map(modelRow),
      inactive: baseLadder.filter((entry) => catalog.ladder.every((on) => on.key !== entry.key)).map(modelRow),
      customized: modelsOverride !== undefined,
    });
    const setModelsOverride = async (next: ModelsOverride | undefined): Promise<void> => {
      modelsOverride = next;
      try {
        if (!next) await ctx.storage.remove(modelsKey);
        else await ctx.storage.set(modelsKey, toJson({ schema: 1, disabled: next.disabled, order: next.order }));
      } catch (error) {
        log(`the model choices are not persisted: ${describe(error)}`);
      }
      await refreshCatalog();
      emitChanged("models");
    };
    const modelToggle = async (ref: string): Promise<string> => {
      if (!catalog.byKey.has(ref) || baseLadder.every((entry) => entry.key !== ref)) return `"${ref}" is not a model of the ladder; nothing to switch.`;
      const disabled = modelsOverride?.disabled ?? [];
      // Membership is not an arrangement: only modelMove writes the order snapshot. Without a hand-made
      // snapshot the base ladder already remembers exactly where a re-enabled model belongs.
      const order = modelsOverride?.order ?? [];
      const nextDisabled = disabled.includes(ref) ? disabled.filter((key) => key !== ref) : [...disabled, ref];
      await setModelsOverride(nextDisabled.length > 0 || order.length > 0 ? { disabled: nextDisabled, order: [...order] } : undefined);
      return nextDisabled.includes(ref)
        ? `${modelsDescribe(ref)} is switched off: the router will not pick it in this project.`
        : `${modelsDescribe(ref)} is switched on: it stands back at its ladder place.`;
    };
    // One place along the ladder, named by the end the model goes toward: the ladder is cheap-first, so
    // "stronger" is one index up.
    const modelMove = async (ref: string, direction: "stronger" | "cheaper"): Promise<string> => {
      const active = catalog.ladder.map((entry) => entry.key);
      const at = active.indexOf(ref);
      if (at === -1) return `"${ref}" is not an active model; switch it on first.`;
      const delta = direction === "stronger" ? 1 : -1;
      const to = Math.max(0, Math.min(active.length - 1, at + delta));
      if (to === at)
        return direction === "stronger"
          ? `${modelsDescribe(ref)} already stands at the stronger end of the ladder.`
          : `${modelsDescribe(ref)} already stands at the cheaper end of the ladder.`;
      active.splice(to, 0, ...active.splice(at, 1));
      const order: string[] = [];
      for (const key of [...active, ...(modelsOverride?.order ?? []), ...baseLadder.map((entry) => entry.key)]) {
        if (!order.includes(key)) order.push(key);
      }
      await setModelsOverride({ disabled: modelsOverride?.disabled ?? [], order });
      return `${modelsDescribe(ref)} moved toward the ${direction === "stronger" ? "stronger" : "cheaper"} end of the ladder.`;
    };
    const modelsReset = async (): Promise<string> => {
      await setModelsOverride(undefined);
      return "The model choices are reset: the configured and ranked ladder stands again.";
    };

    // One cached ranking is enough: a changed set of models means a new key, the old entries go.
    const pruneRanks = async (keep: string): Promise<void> => {
      const all = await ctx.storage.scan({ prefix: RANK_PREFIX, limit: 100 });
      for (const item of all.entries) if (item.key !== keep) await ctx.storage.remove(item.key).catch(() => undefined);
    };

    // The ranking prompt: every candidate with the facts the host knows and the user's note, no indices to
    // copy. The answer is validated as a permutation, so a sloppy model cannot place anything foreign.
    const rankingPrompt = (candidates: readonly Entry[]): string =>
      [
        "Order these coding models from the most economical for routine work to the most capable for hard architecture and long context. Use what you know about these model families, and the notes: a note is the user's word on where that model is strong.",
        'Answer with JSON only: {"order":["providerID/modelID", ...]} — the same ids, each exactly once, no other ids.',
        `Models:\n${candidates.map((item) => `- ${describeModel(item)}`).join("\n")}`,
      ].join("\n\n");

    // The order of the models when no configuration names it: the dispatcher model ranks every candidate from
    // the most economical to the most capable — the price cannot place a free-per-token model. One request per
    // set of models, cached in the storage; a wrong or missing answer keeps the price order.
    const rankLadder = async (): Promise<void> => {
      if (catalog.explicit || !options.llmDispatcher) return;
      const keys = catalog.candidates.map((entry) => entry.key);
      if (keys.length < 2) return;
      const cacheKey = `${RANK_PREFIX}${hashKeys(keys)}`;
      let order = rankMemory.get(cacheKey);
      if (!order) {
        const stored = await ctx.storage.get(cacheKey).catch(() => undefined);
        if (isRecord(stored) && isPermutation(stored.order, keys)) {
          order = stored.order;
          rankMemory.set(cacheKey, order);
        }
      }
      if (!order) {
        // The UI can still rearrange an already cached ladder under the pause, but it must never turn that
        // local action into a ranking request on a cold process.
        if (paused) return;
        const model = dispatcherModel();
        if (!model) return;
        const answer = await ask(model, rankingPrompt(catalog.candidates), "ranking");
        const parsed = "text" in answer ? parseRanking(answer.text, keys) : undefined;
        if (!parsed) {
          warnOnce("ranking", `the model ranking ${"error" in answer ? `failed: ${answer.error}` : "answered off-schema"}; the order falls back to prices`);
          return;
        }
        order = parsed;
        rankMemory.set(cacheKey, order);
        await ctx.storage.set(cacheKey, toJson({ schema: 1, rankedAt: Date.now(), order })).catch((error) => log(`the ranking is not cached: ${describe(error)}`));
        await pruneRanks(cacheKey).catch((error) => log(`old rankings stayed: ${describe(error)}`));
        log(`ranking: ${order.join(" < ")}`);
      }
      const ladder = order.map((key) => catalog.byKey.get(key)).filter((entry): entry is Entry => entry !== undefined);
      if (ladder.length === keys.length) catalog = { ...catalog, ladder, warnings: catalog.warnings.filter((warning) => warning !== NO_ORDER_WARNING) };
    };

    // The route mark brings a session back after a reload. Losing it costs continuity, not the switch itself.
    const saveMark = (state: State) =>
      ctx.storage
        .set(
          `${MARK_PREFIX}${state.sessionID}`,
          toJson({
            schema: 1,
            markedAt: Date.now(),
            start: state.start,
            applied: state.applied,
            index: state.index,
            level: state.level,
            turns: state.turns,
            escalations: state.escalations,
            steps: state.steps,
            firstMessage: state.firstMessage,
            lastMessage: state.lastMessage,
            reroutes: state.reroutes,
            briefing: state.briefing,
            media: [...state.media],
          }),
        )
        .catch((error) => log(`the route of session ${state.sessionID} is not marked: ${describe(error)}`));

    // A mark is worth the life of its session. Sessions end, get deleted or fall out of sight, so the oldest
    // marks go once there are too many of them.
    const pruneMarks = async () => {
      const all = await ctx.storage.scan({ prefix: MARK_PREFIX, limit: 1000 });
      const extra = all.entries.length - MAX_MARKS;
      if (extra < 0) return;
      const markedAt = (value: unknown) => (isRecord(value) && typeof value.markedAt === "number" ? value.markedAt : 0);
      for (const item of [...all.entries].sort((left, right) => markedAt(left.value) - markedAt(right.value)).slice(0, extra + 1)) {
        await ctx.storage.remove(item.key);
      }
    };

    const scanMemory = async (): Promise<Array<{ key: string; record: MemoryRecord }>> => {
      const found: Array<{ key: string; record: MemoryRecord }> = [];
      let after: string | undefined;
      for (let page = 0; page < 20; page += 1) {
        const batch = await ctx.storage.scan({ prefix: MEMORY_PREFIX, limit: 1000, ...(after ? { after } : {}) });
        for (const item of batch.entries) {
          const record = readRecord(item.value);
          if (record) found.push({ key: item.key, record });
        }
        if (batch.next === undefined) break;
        after = batch.next;
      }
      return found;
    };

    // One record per session and one write per key: nothing is read, changed and written back across sessions, so
    // parallel sessions and a second plugin instance cannot lose a record.
    const writeRecord = async (state: State, patch: Partial<Omit<MemoryRecord, "sessionID" | "createdAt">>) => {
      const key = `${MEMORY_PREFIX}${state.sessionID}`;
      const previous = readRecord(await ctx.storage.get(key));
      const info = await ctx.session.get({ sessionID: state.sessionID });
      const tokens = info?.tokens;
      await ctx.storage.set(
        key,
        toJson({
          sessionID: state.sessionID,
          createdAt: previous?.createdAt ?? Date.now(),
          updatedAt: Date.now(),
          start: state.start,
          final: state.applied,
          turns: state.turns,
          steps: state.steps,
          escalations: state.escalations,
          manual: false,
          outcome: previous?.outcome,
          cost: info?.cost ?? 0,
          inputTokens: tokens?.input ?? 0,
          outputTokens: tokens?.output ?? 0,
          reasoningTokens: tokens?.reasoning ?? 0,
          cacheReadTokens: tokens?.cache.read ?? 0,
          cacheWriteTokens: tokens?.cache.write ?? 0,
          ...patch,
        }),
      );
      // Past the limit the memory keeps its newest records.
      if (previous === undefined) {
        const all = await scanMemory();
        const extra = Math.max(0, all.length - options.memoryLimit);
        for (const item of all.sort((left, right) => left.record.updatedAt - right.record.updatedAt).slice(0, extra)) {
          await ctx.storage.remove(item.key);
          // Its session is out of the memory: out of the routes as well.
          await ctx.storage.remove(`${MARK_PREFIX}${item.record.sessionID}`).catch(() => undefined);
        }
      }
    };

    // The router steps back: the state and its mark go, and a manual change stays visible in the memory.
    const forget = async (state: State, manual: boolean) => {
      states.delete(state.sessionID);
      await ctx.storage.remove(`${MARK_PREFIX}${state.sessionID}`).catch((error) => log(`the mark of session ${state.sessionID} stayed: ${describe(error)}`));
      if (manual && options.memoryLimit > 0) await writeRecord(state, { manual: true }).catch((error) => log(`the manual change of session ${state.sessionID} is not in the memory: ${describe(error)}`));
    };

    const apply = async (sessionID: string, entry: Entry, rung: Rung | undefined, expected: string): Promise<ApplyResult> => {
      // Every route waits on something: a catalog read, a dispatcher answer, or a host call. The decision is
      // stale if the human paused or changed the model meanwhile; no caller may bypass this last gate.
      if (paused) return { ok: false, reason: "paused" };
      if (controller.signal.aborted) return { ok: false, reason: "gone" };
      const info = await ctx.session.get({ sessionID });
      if (!info) return { ok: false, reason: "gone" };
      if (paused) return { ok: false, reason: "paused" };
      if (controller.signal.aborted) return { ok: false, reason: "gone" };
      if (appliedOf(info.model) !== expected) return { ok: false, reason: "manual" };
      const model = { providerID: entry.providerID, id: entry.id, ...(rung ? { variant: rung.id } : {}) };
      // Stored on the session, shown in the picker, used from the next model call on.
      await ctx.session.switchModel({ sessionID, model });
      return { ok: true, applied: `${entry.key}${rung ? `#${rung.id}` : ""}` };
    };

    // The window-blocked step up: the only thing that opens it is a compaction, so the router can queue one
    // itself (`compactHandoff`) — the turn under way finishes on the current model, and the compaction anchor
    // re-decides the route. Accuracy first: the model asked for more power, and the handoff is the cheap way to
    // give it (§4.4). Without the option, or once per turn, the reply asks the model to suggest /compact.
    const handoffReply = async (state: State): Promise<string> => {
      const blocked = "Every neighboring model has a smaller context window than this session needs.";
      const after = options.llmDispatcher && options.reroute ? "the route is re-decided at the compaction's end" : "call up again after it";
      if (!options.compactHandoff || state.handoffQueued) {
        return `${blocked} A /compact would shrink the context and open the step up (${after}). Suggest it to the user; do not call this tool again in this turn.`;
      }
      try {
        await ctx.session.compact({ sessionID: state.sessionID, delivery: "queue" });
        state.handoffQueued = true;
        log(`session ${state.sessionID}: the step up is blocked by the neighbors' windows, a compaction is queued to open it`);
        emitChanged("switch", { text: "compaction queued to open a step up", sessionID: state.sessionID });
        return `${blocked} A compaction is queued: the context shrinks and ${after}. Do not call this tool again in this turn.`;
      } catch (error) {
        log(`the handoff compaction could not be queued: ${describe(error)}`);
        return `${blocked} A /compact would shrink the context and open the step up (${after}); the router could not queue one: ${describe(error)}. Suggest it to the user; do not call this tool again in this turn.`;
      }
    };

    const move = async (sessionID: string, direction: Direction): Promise<MoveResult> => {
      const state = states.get(sessionID);
      if (!state) return { text: "Router state is missing; nothing changed.", switched: false, atLimit: false };
      if (paused) return { text: "The router is paused; no changes until it is resumed.", switched: false, atLimit: false };
      // Check, switch and count are one critical section: parallel calls get one switch, not one each.
      if (state.moving) return { text: "A switch is already in progress; nothing changed.", switched: false, atLimit: false };
      state.moving = true;
      try {
        if (state.switches >= options.maxSwitchesPerTurn) {
          return { text: `Switch limit for this turn (${options.maxSwitchesPerTurn}) is reached. Do not call this again in this turn.`, switched: false, atLimit: true };
        }
        const remaining = options.cooldownMs - (Date.now() - state.lastSwitch);
        if (remaining > 0) return { text: `Cooldown is active for ${Math.ceil(remaining / 1000)} more seconds.`, switched: false, atLimit: false };
        // The session's model is the truth: the user may have picked one by hand since the last message.
        const picked = appliedOf((await ctx.session.get({ sessionID }))?.model);
        if (picked === "") return { text: "The session is gone; nothing changed.", switched: false, atLimit: false };
        if (picked !== state.applied) {
          await forget(state, true);
          return { text: "The model of this session was changed by hand: the router no longer steers it.", switched: false, atLimit: false };
        }
        const [key, variant] = split(state.applied);
        let ladder = await currentLadder();
        let index = ladder.findIndex((entry) => entry.key === key);
        if (index === -1) {
          // Off the ladder is not the same as gone: read the list once more before deciding which it is.
          await refreshCatalog();
          ladder = catalog.ladder;
          index = ladder.findIndex((entry) => entry.key === key);
          if (index === -1) {
            const elsewhere = catalog.byKey.has(key);
            await forget(state, false);
            return {
              text: elsewhere ? "The current model is no longer on the ladder: the router no longer steers this session." : "The current model left the catalog: the router no longer steers this session.",
              switched: false,
              atLimit: true,
            };
          }
        }
        const step = stepPosition(ladder, { index, rung: ladder[index].rungs.find((rung) => rung.id === variant), level: state.level }, direction, state.contextTokens, coolingKeys(), new Set(state.media));
        if (!step.moved) {
          if (step.reason === "context") {
            if (direction === "up") return { text: await handoffReply(state), switched: false, atLimit: true };
            return { text: "Every lower model has a smaller context window than this session needs. Nothing changed.", switched: false, atLimit: true };
          }
          return {
            text:
              step.reason === "media"
                ? "Every neighboring model cannot read the media this session carries."
                : step.reason === "cooling"
                  ? "Every neighboring model is cooling down from a rate limit; try again in a few minutes."
                  : "Already at the limit of the catalog.",
            switched: false,
            atLimit: true,
          };
        }
        const changed = await apply(sessionID, ladder[step.moved.index], step.moved.rung, state.applied);
        if (!changed.ok) {
          if (changed.reason === "manual") {
            await forget(state, true);
            return { text: "The model of this session was changed by hand: the router no longer steers it.", switched: false, atLimit: false };
          }
          return {
            text: changed.reason === "paused" ? "The router is paused; no changes until it is resumed." : "The session is gone; nothing changed.",
            switched: false,
            atLimit: false,
          };
        }
        state.applied = changed.applied;
        // Every step up counts: a start that needs more effort every time is not a clean start either.
        if (direction === "up") state.escalations += 1;
        state.index = step.moved.index;
        state.level = step.moved.level;
        state.switches += 1;
        state.lastSwitch = Date.now();
        await saveMark(state);
        const entry = ladder[step.moved.index];
        const text = `Switched to ${entry.name}${step.moved.rung ? ` at effort ${step.moved.rung.id}` : ""}.`;
        emitChanged("switch", { text, sessionID });
        return { text, switched: true, atLimit: false };
      } finally {
        state.moving = false;
        notifySteering(state);
      }
    };

    const stateOfMark = (sessionID: string, mark: Record<string, unknown>): State => ({
      sessionID,
      start: typeof mark.start === "string" ? mark.start : String(mark.applied),
      applied: String(mark.applied),
      index: typeof mark.index === "number" ? mark.index : 0,
      level: LEVELS.find((level) => level === mark.level) ?? "medium",
      turns: typeof mark.turns === "number" ? mark.turns : 0,
      switches: 0,
      escalations: typeof mark.escalations === "number" ? mark.escalations : 0,
      lastSwitch: 0,
      steps: typeof mark.steps === "number" ? mark.steps : 0,
      contextTokens: 0,
      moving: false,
      handoffQueued: false,
      firstMessage: typeof mark.firstMessage === "string" ? mark.firstMessage.slice(0, 500) : "",
      lastMessage: typeof mark.lastMessage === "string" ? mark.lastMessage.slice(0, 500) : "",
      reroutes: typeof mark.reroutes === "number" ? mark.reroutes : 0,
      ...(typeof mark.briefing === "string" ? { briefing: mark.briefing.slice(0, 160) } : {}),
      media: Array.isArray(mark.media) ? mark.media.filter((kind): kind is string => typeof kind === "string" && MEDIA_KINDS.includes(kind)) : [],
      skills: [],
    });

    // A session the router steered before a reload or a restart: its mark outlives the in-memory state.
    const restore = async (info: SessionInfo): Promise<State | undefined> => {
      const mark = await ctx.storage.get(`${MARK_PREFIX}${info.id}`).catch(() => undefined);
      if (!isRecord(mark) || mark.schema !== 1 || typeof mark.applied !== "string") return undefined;
      const state = stateOfMark(info.id, mark);
      if (appliedOf(info.model) === state.applied) {
        states.set(info.id, state);
        return state;
      }
      // The model was changed while the plugin was not looking: a choice by hand, kept in the memory.
      await forget(state, true);
      log(`session ${info.id}: its model was changed by hand to ${appliedOf(info.model)}: the router no longer steers it`);
      return undefined;
    };

    // The router put the session on a model that is gone or no longer fits a hard fact: without a repair the
    // next turn fails. A vanished place keeps the old down-first fallback; an existing place is revalidated.
    const repair = async (state: State) => {
      // Repair shares the session's steering critical section with tool moves and anchor reroutes. Background
      // MIME work is serialized on the same `steer:` queue; a tool move already under way wins this check.
      if (state.moving) {
        await waitForSteering(state);
        if (controller.signal.aborted) return;
        return repair(state);
      }
      state.moving = true;
      try {
        const ladder = await currentLadder();
        if (ladder.length === 0) {
          await forget(state, false);
          leaveAlone(state.sessionID, `its model ${state.applied} is no longer available and nothing can replace it`, "The router has no model that can replace this session's vanished model. Pick a model by hand.");
          return;
        }
        const key = split(state.applied)[0];
        const current = ladder.findIndex((entry) => entry.key === key);
        if (current === -1 && catalog.byKey.has(key)) {
          // Switched off is not vanished: the ordinary off-ladder rule releases the session, never repairs it
          // onto a model the user did not choose.
          await forget(state, false);
          leaveAlone(state.sessionID, `its model ${key} is no longer on the ladder`);
          return;
        }
        const blocked = coolingKeys();
        const needs = new Set(state.media);
        // A preceding reroute may already have fixed the reason this repair was queued for.
        if (current !== -1 && canUse(ladder[current], state.contextTokens, blocked, needs)) return;
        let target: number | undefined;
        if (current !== -1 && blocked.has(key)) {
          // A quota repair only walks down. In particular, never move up on the next prompt after coolDown
          // already decided that no lower fallback exists. The state survives until the temporary mark ends.
          target = fallbackIndex(ladder, current, state.contextTokens, blocked, needs);
          if (target === undefined) {
            log(`session ${state.sessionID}: ${key} is cooling and nothing open fits below; it stays in place`);
            return;
          }
        } else {
          const index = current === -1 ? Math.min(state.index, ladder.length - 1) : current;
          target = snapToUsable(ladder, index, needs, blocked, state.contextTokens, "down");
        }
        if (target === undefined) {
          await forget(state, false);
          leaveAlone(
            state.sessionID,
            `no open model has the window and media inputs this session needs (${state.media.join(", ") || "text"})`,
            "The router has no open replacement with a wide enough window and the required attachment inputs. Pick a model by hand or suggest /compact.",
          );
          log(`session ${state.sessionID}: no suitable repair for ${state.applied}`);
          return;
        }
        const position = positionOf(ladder, target, state.level);
        const changed = await apply(state.sessionID, ladder[position.index], position.rung, state.applied);
        if (!changed.ok) {
          if (changed.reason === "manual") await forget(state, true);
          else if (changed.reason === "gone") await forget(state, false);
          return;
        }
        state.applied = changed.applied;
        state.index = position.index;
        state.level = position.level;
        await saveMark(state);
        log(`session ${state.sessionID}: its model left the catalog or stopped fitting, moved to ${state.applied}`);
        emitChanged("switch", { text: `repaired to ${state.applied}`, sessionID: state.sessionID });
      } finally {
        state.moving = false;
        notifySteering(state);
      }
    };

    // The rate-limit fallback: the model that answered 429 goes cooling, and the session that hit it moves down
    // to the first open place, once. This is a repair, not a switch: the hysteresis of the tool does not apply,
    // and the next message of the user lands on a model that works. Nothing open below — the session stays, the
    // mark still protects the other picks.
    const coolDown = async (sessionID: string, error: unknown): Promise<void> => {
      if (!options.rateLimitFallback || !isRateLimit(error)) return;
      const info = await ctx.session.get({ sessionID }).catch(() => undefined);
      const key = split(appliedOf(info?.model))[0];
      if (key === "") return;
      cooling.set(key, Date.now() + coolMs(error));
      if (cooling.size > MAX_COOLING) cooling.clear();
      emitChanged("cool", { text: `${key} hit a rate limit`, sessionID });
      // Paused: the mark still guards every pick (quota is account-wide), but nothing moves and no notice is
      // written — the repair is steering, and steering is what the pause stops.
      if (paused) {
        log(`session ${sessionID}: ${key} hit a rate limit; the router is paused, the session stays on its model`);
        return;
      }
      const state = states.get(sessionID);
      if (state && !state.moving) {
        const ladder = await currentLadder();
        const index = ladder.findIndex((entry) => entry.key === key);
        const next = index === -1 ? undefined : fallbackIndex(ladder, index, state.contextTokens, coolingKeys(), new Set(state.media));
        if (next !== undefined) {
          const position = positionOf(ladder, next, state.level);
          const changed = await apply(sessionID, ladder[next], position.rung, state.applied);
          if (!changed.ok) {
            if (changed.reason === "manual" || changed.reason === "gone") await forget(state, changed.reason === "manual");
            return;
          }
          state.applied = changed.applied;
          state.index = next;
          state.level = position.level;
          await saveMark(state);
          log(`session ${sessionID}: ${key} hit a rate limit, moved down to ${state.applied}`);
          emitChanged("switch", { text: `the rate limit moved this session to ${state.applied}`, sessionID });
          if (options.notices)
            notices.set(sessionID, {
              text: `[autonomous-router] The model hit its rate limit; the router moved this session to ${state.applied}. Repeat the message if it was lost.${TELL_ONCE}`,
              turns: 0,
            });
          return;
        }
        log(`session ${sessionID}: ${key} hit a rate limit, nothing open below to move to`);
        if (options.notices)
          notices.set(sessionID, {
            text: `[autonomous-router] The model hit its rate limit and there is no open model below; repeat the message in a few minutes, or pick a model by hand.${TELL_ONCE}`,
            turns: 0,
          });
        return;
      }
      if (state) log(`session ${sessionID}: ${key} hit a rate limit while a switch is in progress; the mark stands`);
      if (observed.has(sessionID)) log(`observe: session ${sessionID} hit a rate limit on ${key}; nothing is switched`);
    };

    const dispatcherModel = (): { providerID: string; id: string; variant?: string } | undefined => {
      const ref = effectiveDispatcher();
      // The candidates, not the ladder: on a subscription the ladder can still be empty, and a named-but-gone
      // model must not kill the ranking. The auto picks walk past the cooling models.
      const pool = catalog.candidates.length > 0 ? catalog.candidates : [...catalog.byKey.values()];
      const open = (item: Entry): boolean => !isCooling(item.key);
      const cheapestOf = (items: readonly Entry[]): Entry | undefined =>
        items.reduce<Entry | undefined>((best, item) => (best === undefined || byPrice(item, best) < 0 ? item : best), undefined);
      // `candidates` is the ranking universe, not a price-sorted list. The automatic cheap dispatcher must
      // compare prices itself instead of depending on the host's catalog order or the user's pool order.
      const paid = cheapestOf(pool.filter((item) => item.input > 0 && open(item))) ?? cheapestOf(pool.filter(open)) ?? pool[0];
      const entry =
        ref === "free"
          ? (cheapestOf(pool.filter((item) => item.input === 0 && item.output === 0 && open(item))) ?? paid)
          : ref === "cheapest"
            ? paid
            : catalog.byKey.get(ref);
      if (entry === undefined) {
        warnOnce("dispatcher", `the dispatcher model is unavailable (${ref}); the default stands`);
      }
      if (!entry) return undefined;
      // Auxiliary calls never inherit a provider default such as an implicit max. The configured Level is
      // resolved on the actual dispatcher model; a fixed-effort model keeps its natural, unspecified form.
      const rung = nearestRung(entry, options.dispatcherLevel);
      return { providerID: entry.providerID, id: entry.id, ...(rung ? { variant: rung.id } : {}) };
    };

    // The last dispatcher call, for the status line: kind, outcome, latency. In memory only, and it never
    // enters a prompt — the tools' status is the only reader.
    let dispatcherLast: { kind: string; ok: boolean; ms: number; at: number; detail: string } | undefined;
    const ask = async (model: { providerID: string; id: string; variant?: string }, prompt: string, kind: string): Promise<{ text: string } | { error: string }> => {
      const started = Date.now();
      const abort = new AbortController();
      const stop = () => abort.abort();
      if (controller.signal.aborted) abort.abort();
      else controller.signal.addEventListener("abort", stop, { once: true });
      const timer = setTimeout(() => abort.abort(), options.dispatcherTimeoutMs);
      try {
        // The signal closes the request to the provider: a timed-out dispatcher does not keep spending tokens.
        // The setup's lifecycle shares it, so a reload does not leave a background route or briefing behind.
        const text = (await ctx.experimental.generate.text({ prompt, model }, { signal: abort.signal })).text;
        if (abort.signal.aborted) throw new Error("dispatcher request aborted");
        dispatcherLast = { kind, ok: true, ms: Date.now() - started, at: Date.now(), detail: "" };
        emitChanged("dispatcher");
        return { text };
      } catch (error) {
        const why = abort.signal.aborted ? `no answer within ${options.dispatcherTimeoutMs} ms` : describe(error);
        dispatcherLast = { kind, ok: false, ms: Date.now() - started, at: Date.now(), detail: why };
        emitChanged("dispatcher");
        return { error: why };
      } finally {
        clearTimeout(timer);
        controller.signal.removeEventListener("abort", stop);
      }
    };

    // The recent sessions as places on the ladder, for the dispatcher prompt: only what the router itself
    // wrote — two places, the outcome, the steps. No free text enters from the storage.
    const recentSessions = async (): Promise<string[]> => {
      if (options.memoryLimit <= 0) return [];
      const memory = await scanMemory();
      const place = (ref: string): string | undefined => {
        const [key, variant] = split(ref);
        const index = catalog.ladder.findIndex((entry) => entry.key === key);
        if (index === -1) return undefined;
        const rung = variant === undefined ? undefined : catalog.ladder[index].rungs.find((item) => item.id === variant);
        return variant !== undefined && rung === undefined ? undefined : `#${index}${rung ? ` ${rung.id}` : ""}`;
      };
      return memory
        .flatMap(({ record }) => {
          const from = place(record.start);
          const to = place(record.final);
          return from && to ? [`${from} -> ${to}, ${record.outcome}, ${record.steps} steps`] : [];
        })
        .slice(-10);
    };

    // One model as a prompt line: the facts the host knows plus the user's note. Both prompts use it.
    const describeModel = (item: Entry): string => {
      const price = item.input === 0 && item.output === 0 ? "free" : `$${item.input}/M in, $${item.output}/M out`;
      const note = options.notes[item.key];
      const inputs = item.inputs.length > 0 ? `, inputs ${item.inputs.join("+")}` : "";
      return `${item.name} (${item.key}), ${price}, window ${Math.round(item.context / 1000)}k tokens, efforts ${item.rungs.map((rung) => rung.id).join("/") || "fixed"}${inputs}${note ? `, note: ${note}` : ""}`;
    };

    // The mentioned skills with the descriptions the user wrote for them: configuration text, of the same
    // trust as a note and sanitized like one. The list call failing leaves the bare ids.
    const skillLines = async (ids: readonly string[]): Promise<string[]> => {
      const wanted = sanitizeIdList(ids).slice(0, 5);
      let data: ReadonlyArray<{ id: string; description?: string }> | undefined;
      try {
        data = (await ctx.skill.list()).data;
      } catch {
        data = undefined;
      }
      return wanted.map((id) => {
        const description = data?.find((skill) => skill.id === id)?.description;
        return description ? `${id} — ${sanitizeNote(description)}` : id;
      });
    };

    // The dispatcher prompt: the fixed header, the JSON shape, the judgment rule, the ladder as numbered places
    // with the facts and the cooling marks, the recent sessions, then the task sections. The header is the
    // caller's: the first route and the re-route ask in different words. `needs` names the media the session
    // carries: models that cannot read it are marked, but the judgment stays the dispatcher's.
    const dispatcherPrompt = (header: string, recent: readonly string[], sections: readonly string[], needs: ReadonlySet<string> = new Set()): string => {
      const last = catalog.ladder.length - 1;
      const lines = catalog.ladder.map((item, index) => {
        const left = cooling.get(item.key);
        const minutes = left !== undefined && left > Date.now() ? Math.ceil((left - Date.now()) / 60_000) : 0;
        const missing = [...needs].filter((kind) => item.inputs.length > 0 && !item.inputs.includes(kind));
        return `${index}: ${describeModel(item)}${minutes > 0 ? `, rate-limited for ~${minutes}m — avoid` : ""}${missing.length > 0 ? `, no ${missing.join("/")} input — avoid` : ""}`;
      });
      return [
        header,
        '{"model":0,"level":"low|medium|high","variant":"optional exact id from the chosen model\'s efforts"}',
        "When variant is present, it must be listed for the chosen model and match level: none/minimal/low = low, medium = medium, high/xhigh/max/thinking = high. Omit it to let the router choose the nearest listed effort.",
        "Judge the work the message asks for, not the length of the reply: migrating or reviewing an architecture is deep even when the answer is one sentence, and a short factual question is fast.",
        "The harness counts both ways: many tools need a model that can drive them, while a mentioned skill may take part of the work off the model.",
        `Places: 0 is the most economical place, ${last} the most capable. Models:\n${lines.join("\n")}`,
        `Recent sessions:\n${recent.join("\n") || "none"}`,
        ...sections,
      ].join("\n\n");
    };

    const route = async (sessionID: string, start: string, text: string, prompt: PromptInput["prompt"], agent: string | undefined): Promise<void> => {
      if (paused) return;
      await ensureCatalog();
      // A model the configuration names that is missing right after the load usually means the list is not
      // complete yet — a configured provider may still be authenticating: read it once more.
      const ref = effectiveDispatcher();
      const namedDispatcher = ref !== "cheapest" && ref !== "free" ? ref : undefined;
      if (catalog.missing.length > 0 || (namedDispatcher !== undefined && !catalog.byKey.has(namedDispatcher))) await refreshCatalog();
      const ladder = catalog.ladder;
      if (ladder.length === 0) {
        // No order and no ranking answer: the session runs on the model it started with, and the user is told why.
        const why =
          catalog.byKey.size === 0
            ? "no chat model with tool calling is available"
            : catalog.candidates.length === 0
              ? "every chat model with tool calling is deprecated or alpha"
              : catalog.missing.length > 0
                ? `the configuration names models that are not available: ${catalog.missing.join(", ")}`
                : options.llmDispatcher
                  ? 'the model ranking did not answer; set "ladder" in .opencode/autonomous-router.json to order the models by hand'
                  : 'the router has no model order and the ranking is off; set "ladder" in .opencode/autonomous-router.json or turn llmDispatcher on';
        warnOnce("ladder", `no model to route to: ${why}`);
        leaveAlone(sessionID, why, `This session is not routed: ${why}.`);
        return;
      }
      let source: Source = "default";
      let decision: Decision = DEFAULT_DECISION;
      // What the session carries from the start: the media of its attachments, the mentioned skills, the agent.
      const needs = mediaKinds(prompt.files ?? []);
      const skills = sanitizeIdList((prompt.skills ?? []).map((skill) => skill.id));
      const agentId = sanitizeIdList(agent ? [agent] : []);
      if (options.llmDispatcher) {
        const model = dispatcherModel();
        if (model) {
          const sections = [
            agentId.length > 0 ? `Agent: ${agentId[0]}` : undefined,
            skills.length > 0 ? `Skills mentioned:\n${(await skillLines(skills)).join("\n")}` : undefined,
            needs.size > 0 ? `Attachments: ${[...needs].join(", ")}` : undefined,
            `Message:\n${text.slice(0, 2000)}`,
          ].filter((section): section is string => section !== undefined);
          const promptText = dispatcherPrompt(
            "Choose the model place and the reasoning effort for the first message of a coding session. Answer with JSON only.",
            await recentSessions(),
            sections,
            needs,
          );
          const answer = await ask(model, promptText, "first route");
          const parsed = "text" in answer ? parseDecision(answer.text, ladder) : undefined;
          if (parsed) {
            decision = parsed;
            source = "dispatcher";
          } else {
            warnOnce(
              "dispatcher",
              `the dispatcher ${"error" in answer ? `failed: ${answer.error}` : `answered off-schema: ${JSON.stringify(answer.text.slice(0, 120))}`}; the default stands`,
            );
          }
        }
      }
      // Media and cooling are physical facts the dispatcher's judgment cannot override. Unknown capability
      // lists still pass through `covers`; a known incompatible ladder is different: leave the session alone.
      const blocked = coolingKeys();
      const uncovered = needs.size > 0 && ladder.every((item) => !covers(item, needs));
      if (uncovered) {
        const why = `no model on the ladder can read the session's media (${[...needs].join(", ")})`;
        warnOnce("media", `${why}; nothing is switched`);
        leaveAlone(sessionID, why, `This session is not routed: ${why}. Its current model is left unchanged.`);
        return;
      }
      const snapped = snapToUsable(ladder, decision.model, needs, blocked);
      if (snapped === undefined) {
        const why = needs.size > 0 ? "every model that can read this session's media is cooling from a rate limit" : "every model on the ladder is cooling from a rate limit";
        // Cooling is temporary. Let this session try again even if the turn it ran unrouted already has an
        // outcome; the ordinary old-session guard would otherwise make "try again later" impossible.
        deferred.add(sessionID);
        leaveAlone(sessionID, why, `This session is not routed: ${why}. Try again later or pick a model by hand.`);
        return;
      }
      decision = { ...decision, model: snapped };
      const position = positionOf(ladder, decision.model, decision.level, decision.variant);
      const entry = ladder[position.index];
      if (options.observe) {
        // Observation: the decision is logged with the cost of the turn, and nothing is switched.
        log(`observe: session ${sessionID}, ${source} chose ${entry.key}${position.rung ? `#${position.rung.id}` : ""}; the session runs on ${start}`);
        observed.set(sessionID, { start, steps: 0, turns: 0 });
        return;
      }
      const changed = await apply(sessionID, entry, position.rung, start);
      if (!changed.ok) {
        if (changed.reason === "paused") {
          deferred.add(sessionID);
          leaveAlone(sessionID, "the router was paused while its first route was being chosen");
        } else if (changed.reason === "manual") {
          leaveAlone(sessionID, "its model was changed by hand while the first route was being chosen", "This session is not routed: its model was changed by hand while the router was deciding.");
        }
        return;
      }
      const applied = changed.applied;
      deferred.delete(sessionID);
      unrouted.delete(sessionID);
      notices.delete(sessionID);
      const state: State = {
        sessionID,
        start: applied,
        applied,
        index: position.index,
        level: position.level,
        turns: 0,
        switches: 0,
        escalations: 0,
        lastSwitch: 0,
        steps: 0,
        contextTokens: 0,
        moving: false,
        handoffQueued: false,
        firstMessage: text.slice(0, 500),
        lastMessage: text.slice(0, 500),
        reroutes: 0,
        media: [...needs],
        skills,
        ...(agentId.length > 0 ? { agent: agentId[0] } : {}),
      };
      states.set(sessionID, state);
      await saveMark(state);
      await pruneMarks().catch((error) => log(`old route marks stayed: ${describe(error)}`));
      log(`session ${sessionID}: ${source} chose ${applied}`);
      emitChanged("switch", { text: `started on ${applied}`, sessionID });
      // Bound the in-memory table; a mark brings an evicted session back at its next message.
      for (const oldest of states.keys()) {
        if (states.size <= MAX_STATES) break;
        states.delete(oldest);
      }
    };

    // The anchor re-route: at a compaction or an agent switch the dispatcher is asked again, with the task in
    // view — the briefing, the compaction summary, the first and the latest message. The anchor arrives exactly
    // when the cached prefix is dead anyway, so the switch spends none of the turn's switch budget: the
    // hysteresis stays with the tool. Without an answer nothing changes — the middle of a task is no place
    // for the neutral default.
    const reroute = async (state: State, why: string): Promise<void> => {
      if (paused || !options.reroute || !options.llmDispatcher || state.moving) return;
      state.moving = true;
      try {
        // The session's model is the truth: changed by hand means the next prompt releases the session anyway.
        const picked = appliedOf((await ctx.session.get({ sessionID: state.sessionID }))?.model);
        if (picked === "" || picked !== state.applied) return;
        const ladder = await currentLadder();
        const model = ladder.length > 0 ? dispatcherModel() : undefined;
        if (!model) return;
        const [key, variant] = split(state.applied);
        const index = ladder.findIndex((entry) => entry.key === key);
        if (index === -1) return;
        const current = ladder[index];
        const sections = [
          state.briefing ? `Task so far: ${state.briefing}` : undefined,
          state.compactionSummary ? `Summary of the context so far:\n${state.compactionSummary.slice(0, 2000)}` : undefined,
          state.agent ? `Agent: ${state.agent}` : undefined,
          state.skills.length > 0 ? `Skills mentioned:\n${(await skillLines(state.skills)).join("\n")}` : undefined,
          state.tools ? `Tools: ${state.tools.count} available${state.tools.mcp.length > 0 ? `, MCP servers: ${state.tools.mcp.join(", ")}` : ""}` : undefined,
          state.media.length > 0 ? `Attachments so far: ${state.media.join(", ")}` : undefined,
          `First message:\n${state.firstMessage.slice(0, 500)}`,
          `Latest message:\n${state.lastMessage.slice(0, 500)}`,
          `Session so far: ${state.steps} steps, ${state.escalations} escalations, now on place #${index}${variant ? ` at effort ${variant}` : ""} (${current.name}).`,
        ].filter((section): section is string => section !== undefined);
        const header =
          "A coding session is already under way. Choose the model place and the reasoning effort for the work that remains. Answer with JSON only.";
        const needs = new Set(state.media);
        const answer = await ask(model, dispatcherPrompt(header, await recentSessions(), sections, needs), "re-route");
        const parsed = "text" in answer ? parseDecision(answer.text, ladder) : undefined;
        if (!parsed) {
          warnOnce(
            "reroute",
            `the re-route at ${why} ${"error" in answer ? `failed: ${answer.error}` : "answered off-schema"}; the session stays on ${state.applied}`,
          );
          return;
        }
        // Media, cooling and the current window stay hard facts here too. If every known capability list
        // refuses the media, keep the session on its current model rather than deliberately making it worse.
        const uncovered = needs.size > 0 && ladder.every((item) => !covers(item, needs));
        if (uncovered) {
          log(`reroute at ${why}: no model can read (${[...needs].join(", ")}); the session stays on ${state.applied}`);
          if (options.notices)
            notices.set(state.sessionID, {
              text: `[autonomous-router] The route was left unchanged because no model on the ladder can read this session's attachments (${[...needs].join(", ")}).${TELL_ONCE}`,
              turns: 0,
            });
          return;
        }
        const snapped = snapToUsable(ladder, parsed.model, needs, coolingKeys(), state.contextTokens);
        if (snapped === undefined) {
          log(`reroute at ${why}: no open model fits the session; it stays on ${state.applied}`);
          return;
        }
        if (snapped !== parsed.model) log(`reroute at ${why}: the chosen place is blocked or cannot fit the session, moved to place ${snapped}`);
        const position = positionOf(ladder, snapped, parsed.level, parsed.variant);
        const entry = ladder[position.index];
        const applied = `${entry.key}${position.rung ? `#${position.rung.id}` : ""}`;
        if (applied === state.applied) {
          log(`reroute at ${why}: the dispatcher kept ${state.applied}`);
          return;
        }
        const changed = await apply(state.sessionID, entry, position.rung, state.applied);
        if (!changed.ok) {
          if (changed.reason === "manual" || changed.reason === "gone") await forget(state, changed.reason === "manual");
          return;
        }
        state.applied = changed.applied;
        const rungAt = (place: number, id: string | undefined): number => (id === undefined ? -1 : ladder[place].rungs.findIndex((item) => item.id === id));
        if (position.index > index || (position.index === index && rungAt(position.index, position.rung?.id) > rungAt(index, variant))) state.escalations += 1;
        state.index = position.index;
        state.level = position.level;
        state.reroutes += 1;
        await saveMark(state);
        log(`reroute at ${why}: the dispatcher chose ${applied}`);
        emitChanged("switch", { text: `rerouted to ${applied}`, sessionID: state.sessionID });
      } finally {
        state.moving = false;
        notifySteering(state);
      }
    };

    // The task briefing: at the end of an execution the dispatcher model writes one line about what this
    // session is doing. It feeds the anchor re-route prompt. A short or junk answer is not a briefing.
    const writeBriefing = async (state: State): Promise<void> => {
      if (paused || !options.briefing || !options.llmDispatcher) return;
      const model = dispatcherModel();
      if (!model) return;
      const answer = await ask(
        model,
        [
          "Write one line describing the task of this coding session, for a routing note. Answer with the line only: no quotes, no lists, no line breaks.",
          `First message:\n${state.firstMessage.slice(0, 500)}`,
          `Latest message:\n${state.lastMessage.slice(0, 500)}`,
        ].join("\n\n"),
        "briefing",
      );
      if (!("text" in answer)) return;
      const line = sanitizeBriefing(answer.text);
      if (line.length < 8) return;
      state.briefing = line;
      await saveMark(state);
    };

    // What a starting model means. The TUI creates every new session with the model its picker shows, and that
    // model changes only when the user picks one; a headless run leaves it unset unless a model was asked for. So
    // the router learns, per project and agent, the model new sessions start on: a session on that model is
    // routed, a session on any other model was given it by hand, is left alone and re-teaches.
    const manualStart = async (info: SessionInfo): Promise<boolean> => {
      // The model of an agent is a configuration, not a starting point: it holds under every explicitModel.
      if (info.agent !== undefined) {
        const agents = await ctx.agent.list().catch(() => undefined);
        if (agents?.data.some((agent) => agent.id === info.agent && agent.model)) {
          leaveAlone(info.id, `agent ${info.agent} has a model of its own`);
          return true;
        }
      }
      if (options.explicitModel === "ignore") return false;
      const start = appliedOf(info.model);
      // The client left the choice to the host: nothing was asked for by hand.
      if (start === "") return false;
      if (options.explicitModel === "keep") {
        leaveAlone(info.id, `it starts on ${start}, a model asked for by hand`);
        return true;
      }
      const key = `${START_PREFIX}${JSON.stringify([info.location.directory, info.agent ?? ""])}`;
      const learned = await ctx.storage.get(key).catch(() => undefined);
      if (learned === start) return false;
      await ctx.storage
        .set(key, start)
        .catch((error) => log(`the starting model of ${info.location.directory} is not remembered: ${describe(error)}`));
      if (typeof learned === "string") {
        leaveAlone(info.id, `it starts on ${start}, not on ${learned}, the model new sessions here started on before`);
      } else {
        leaveAlone(
          info.id,
          `it starts on ${start}, a starting model not seen in this project before`,
          `This session is not routed: it starts on ${start}, a model the router has not seen new sessions start on in this project. The next session that starts on it is routed.`,
        );
      }
      return true;
    };

    const handlePrompt = async (event: PromptInput) => {
      const sessionID = event.sessionID;
      const info = await ctx.session.get({ sessionID });
      if (!info) return;
      // Subagent children and forks are served by their parent's task, not routed by their own first message.
      if (!options.routeChildren && (info.parentID !== undefined || info.fork !== undefined)) return;
      // Paused: the session keeps its model; only the newest message is remembered for the resume. No catalog
      // read, no repair, no routing, no dispatcher call.
      if (paused) {
        const state = states.get(sessionID);
        if (state) state.lastMessage = event.prompt.text.slice(0, 500);
        else {
          if (info.time.busy === undefined && info.outcome === undefined) deferred.add(sessionID);
          leaveAlone(sessionID, "the router is paused");
        }
        return;
      }
      const state = states.get(sessionID) ?? (await restore(info));
      if (state) {
        state.lastMessage = event.prompt.text.slice(0, 500);
        state.skills = sanitizeIdList((event.prompt.skills ?? []).map((skill) => skill.id));
        // A later message can carry what the first did not: the session's media only grows.
        for (const kind of mediaKinds(event.prompt.files ?? [])) if (!state.media.includes(kind)) state.media.push(kind);
        if (appliedOf(info.model) !== state.applied) {
          await forget(state, true);
        } else {
          // The catalog is re-read on every message of a routed session: a vanished model, a new cooling
          // mark, a grown window, or media added by this message must not fail the next turn.
          await refreshCatalog();
          const key = split(state.applied)[0];
          if (!catalog.byKey.has(key)) await repair(state);
          else {
            const index = catalog.ladder.findIndex((entry) => entry.key === key);
            if (index !== -1 && !canUse(catalog.ladder[index], state.contextTokens, coolingKeys(), new Set(state.media))) await repair(state);
          }
        }
        return;
      }
      if (observed.has(sessionID)) return;
      const wasDeferred = deferred.delete(sessionID);
      if (wasDeferred) {
        // The old paused notice described the previous message, not the decision being made now.
        unrouted.delete(sessionID);
        notices.delete(sessionID);
      }
      // A session that already ran before the plugin saw it keeps its model. A session the plugin explicitly
      // deferred under the pause is the exception: it was new then, and its first post-resume message routes it.
      if (!wasDeferred && (info.time.busy !== undefined || info.outcome !== undefined)) return;
      if (await manualStart(info)) return;
      await route(sessionID, appliedOf(info.model), event.prompt.text, event.prompt, info.agent);
    };

    // The answer of the two tools' status: where the session stands and what the router warns about. `fresh`
    // (router_control) may read the catalog; while paused nothing is read — the pause promises no calls.
    // An empty `sessionID` is the project view of the TUI dialog: no session lines, and a long ladder is
    // compressed — the walls of fifteen "(free)" models read as noise, not as a report.
    const status = async (sessionID: string, fresh: boolean): Promise<string> => {
      if (fresh && !paused) await ensureCatalog().catch(() => undefined);
      const project = sessionID === "";
      const lines = [`autonomous-router ${options.observe ? "observes new sessions and switches nothing" : "routes new sessions"}.`];
      if (paused) lines.push(`The router is paused since ${clock(pausedAt)} (${ago(pausedAt)} ago): no switches and no dispatcher calls until it is resumed.`);
      const state = project ? undefined : states.get(sessionID);
      if (state) {
        lines.push(`This session is routed: it started on ${state.start} and is on ${state.applied} now (effort level: ${state.level}).`);
        const remaining = state.lastSwitch > 0 ? options.cooldownMs - (Date.now() - state.lastSwitch) : 0;
        lines.push(
          `Switches in this turn: ${state.switches} of ${options.maxSwitchesPerTurn}${remaining > 0 ? ` (cooldown ${Math.ceil(remaining / 1000)} s left)` : ""}. Turns: ${state.turns}. Steps: ${state.steps}.`,
        );
        lines.push(`Re-routes at anchors: ${state.reroutes}.`);
        if (state.handoffQueued) lines.push("A handoff compaction is queued: the context shrinks and the route is re-decided at its end.");
        const harness = [
          state.agent ? `agent ${state.agent}` : undefined,
          state.tools ? `${state.tools.count} tools${state.tools.mcp.length > 0 ? ` (MCP: ${state.tools.mcp.join(", ")})` : ""}` : undefined,
          state.media.length > 0 ? `media seen: ${state.media.join(", ")}` : undefined,
        ].filter((item): item is string => item !== undefined);
        if (harness.length > 0) lines.push(`Harness: ${harness.join(", ")}.`);
      } else if (!project) {
        const why = unrouted.get(sessionID)?.reason;
        lines.push(why ? `This session is not routed: ${why}.` : "This session is not routed: it is a child session, or it started before the router saw it.");
      }
      // The dispatcher model is named only when it is on and the catalog has been read; from a cold process
      // the status would otherwise log a misleading "unavailable" warning. An override names its origin.
      if (!options.llmDispatcher) lines.push("Dispatcher: off.");
      else {
        const dispatcher = catalog.byKey.size > 0 ? dispatcherModel() : undefined;
        const origin = dispatcherRef ? ` (chosen in the UI; the configured default is ${options.dispatcher})` : "";
        lines.push(dispatcher ? `Dispatcher: ${dispatcher.providerID}/${dispatcher.id}${dispatcher.variant ? `#${dispatcher.variant}` : ""}${origin}.` : `Dispatcher: not read yet (${effectiveDispatcher()}).`);
      }
      if (dispatcherLast)
        lines.push(
          `Last dispatcher call: ${dispatcherLast.kind} ${dispatcherLast.ok ? `answered in ${dispatcherLast.ms} ms` : `failed: ${dispatcherLast.detail}`}, ${ago(dispatcherLast.at)} ago.`,
        );
      const price = (entry: Entry): string => (entry.input === 0 && entry.output === 0 ? "(free)" : `($${entry.input}/$${entry.output})`);
      if (catalog.ladder.length === 0) lines.push("Ladder: empty.");
      else if (project && catalog.ladder.length > 8) {
        // The dialog on a long ladder: the count and the top say everything the human acts on.
        const allFree = catalog.ladder.every((entry) => entry.input === 0 && entry.output === 0);
        lines.push(
          `Ladder: ${catalog.ladder.length} models${allFree ? ", all free-per-token (the ranking orders them)" : ""}; top: ${catalog.ladder
            .slice(0, 4)
            .map((entry) => entry.key)
            .join(" < ")} < … +${catalog.ladder.length - 4} more.`,
        );
      } else lines.push(`Ladder, cheap to capable: ${catalog.ladder.map((entry) => `${entry.key} ${price(entry)}`).join(" < ")}.`);
      if (modelsOverride) {
        const done = [modelsOverride.disabled.length > 0 ? `${modelsOverride.disabled.length} switched off` : "", modelsOverride.order.length > 0 ? "reordered" : ""].filter(Boolean).join(", ");
        if (done) lines.push(`Models changed in the UI (${done}): /router models manages them.`);
      }
      const coolingNow = coolingList();
      if (coolingNow.length > 0) lines.push(`Cooling from rate limits: ${coolingNow.map((item) => `${item.key} (${item.minutes} min left)`).join(", ")}.`);
      if (catalog.warnings.length > 0) lines.push(`Catalog: ${catalog.warnings.join("; ")}.`);
      if (problems.length > 0) lines.push(`Options: ${problems.join("; ")}.`);
      return lines.join("\n");
    };

    // A rejection in a hook is a defect that fails the turn of the user, so each hook keeps its errors to itself.
    const guard = async (name: string, body: () => void | Promise<void>) => {
      try {
        await body();
      } catch (error) {
        log(`${name} skipped: ${describe(error)}`);
      }
    };
    const disposers: Array<() => Promise<void>> = [];
    // Slow model calls never sit in the one event subscription. A key names one kind of work for one session:
    // a repeated anchor while that work is running coalesces instead of paying for a second dispatcher call.
    const background = new Map<string, Promise<void>>();
    const pendingBackground = new Map<string, () => Promise<void>>();
    const scheduleBackground = (key: string, body: () => Promise<void>): void => {
      if (controller.signal.aborted) return;
      if (background.has(key)) {
        // Keep the newest event, not the first one: its closure reads the latest summary/message/state after
        // the active call finishes. Repeated events still cost at most one trailing dispatcher request.
        pendingBackground.set(key, body);
        return;
      }
      const task = (async () => {
        try {
          await body();
        } catch (error) {
          log(`${key} skipped: ${describe(error)}`);
        }
      })();
      background.set(key, task);
      void task.finally(() => {
        if (background.get(key) === task) background.delete(key);
        const next = pendingBackground.get(key);
        if (next) {
          pendingBackground.delete(key);
          scheduleBackground(key, next);
        }
      });
    };
    disposers.push((await ctx.session.hook("prompt", (event) => guard("routing", () => handlePrompt(event)))).dispose);
    // One call per model step: the step count and the size of the context, read from the request itself.
    disposers.push(
      (
        await ctx.session.hook(
          "context",
          (event) =>
            guard("step count", () => {
              // The notice of a session that is not routed rides on its first turn; a repeated text is not added twice.
              const notice = notices.get(event.sessionID);
              if (notice && !event.system.some((part) => part.text === notice.text)) event.system.push({ type: "text", text: notice.text });
              const state = states.get(event.sessionID);
              if (state) {
                state.steps += 1;
                state.contextTokens = estimateTokens(event.messages) + estimateTokens(event.tools) + estimateTokens(event.system);
                // The request is built: the agent and the tool set are the exact harness facts, and the mimes
                // of the file parts say the media kind where the file names only guessed.
                state.agent = sanitizeIdList([event.agent])[0];
                state.tools = { count: Object.keys(event.tools).length, mcp: mcpOf(event.tools) };
                const before = state.media.length;
                for (const kind of mimeKinds(event.messages)) if (!state.media.includes(kind)) state.media.push(kind);
                if (state.media.length > before) {
                  const currentKey = split(state.applied)[0];
                  const index = catalog.ladder.findIndex((entry) => entry.key === currentKey);
                  if (index !== -1 && !canUse(catalog.ladder[index], state.contextTokens, coolingKeys(), new Set(state.media))) {
                    // The request is already built. This repair is asynchronous and takes effect no later than
                    // the following model call, instead of pretending the current request changed its model.
                    scheduleBackground(`steer:${event.sessionID}`, () => repair(state));
                  }
                }
                return;
              }
              const watch = observed.get(event.sessionID);
              if (watch) watch.steps += 1;
            }),
        )
        ).dispose,
    );

    // The label for learning arrives when an execution ends: the host already knows how the turn went. The idle
    // event is deprecated and published by nothing, so it cannot carry it. The anchors ride the same stream:
    // a compaction and an agent switch are the moments when the cached prefix is dead anyway.
    const loop = (async () => {
      try {
        for await (const event of ctx.event.subscribe({
          types: [
            "session.execution.started",
            "session.execution.succeeded",
            "session.execution.failed",
            "session.execution.interrupted",
            "session.compaction.ended",
            "session.agent.selected",
          ],
          signal: controller.signal,
        })) {
          // One event is one attempt: a failed write must not end the loop for every session after it.
          try {
            // The anchors are handled before the execution branches: an unhandled type would be taken for
            // "execution.started" below and would reset the switch counter in the middle of a task.
            if (event.type === "session.compaction.ended") {
              const state = states.get(event.data.sessionID);
              if (state) {
                // The summary stays in memory only: it is big, and the next compaction replaces it.
                state.compactionSummary = event.data.text.slice(0, 2000);
                // The pre-compaction estimate describes a request that no longer exists. Unknown is the only
                // honest size until the next context hook; otherwise the handoff rejects its target window.
                state.contextTokens = 0;
                state.handoffQueued = false;
                scheduleBackground(`steer:${event.data.sessionID}`, () => reroute(state, "the compaction"));
              } else if (observed.has(event.data.sessionID)) {
                log(`observe: session ${event.data.sessionID} compacted; nothing is switched in observation mode`);
              }
              continue;
            }
            if (event.type === "session.agent.selected") {
              const state = states.get(event.data.sessionID);
              const { agent, previous } = event.data;
              if (state && agent !== previous) {
                // An agent with a model of its own is a configuration, not a routing decision: let the session go.
                const agents = await ctx.agent.list().catch(() => undefined);
                if (agents?.data.some((item) => item.id === agent && item.model)) {
                  await forget(state, false);
                  log(`session ${state.sessionID}: agent ${agent} has a model of its own, the router no longer steers it`);
                } else {
                  scheduleBackground(`steer:${event.data.sessionID}`, () => reroute(state, `the switch to agent ${agent}`));
                }
              }
              continue;
            }
            const outcome = OUTCOMES.find((item) => event.type === `session.execution.${item}`);
            if (outcome === undefined) {
              // A turn is an execution: a message steered into a running turn is not a new one.
              const notice = notices.get(event.data.sessionID);
              if (notice) {
                notice.turns += 1;
                if (notice.turns >= 2) notices.delete(event.data.sessionID);
              }
              for (const state of [states.get(event.data.sessionID), observed.get(event.data.sessionID)]) {
                if (state) state.turns += 1;
              }
              const state = states.get(event.data.sessionID);
              if (state) {
                state.switches = 0;
                state.handoffQueued = false;
              }
              continue;
            }
            const watch = observed.get(event.data.sessionID);
            if (watch) {
              const info = await ctx.session.get({ sessionID: event.data.sessionID });
              const tokens = info?.tokens;
              log(
                `observe: session ${event.data.sessionID} started on ${watch.start}, turn ${watch.turns} ended ${outcome}: ${watch.steps} steps` +
                  (info ? `, cost ${info.cost}, tokens in ${tokens?.input ?? 0}, out ${tokens?.output ?? 0}, reasoning ${tokens?.reasoning ?? 0}, cache read ${tokens?.cache.read ?? 0}` : ""),
              );
              watch.steps = 0;
              continue;
            }
            const state = states.get(event.data.sessionID);
            if (state && options.memoryLimit > 0) await writeRecord(state, { outcome });
            // The record above fixed which model failed; the fallback marks it cooling and moves the session
            // before the briefing is written, so the briefing never goes to the cooling model.
            if (event.type === "session.execution.failed") await coolDown(event.data.sessionID, "error" in event.data && isRecord(event.data.error) ? event.data.error : undefined);
            if (state) scheduleBackground(`briefing:${event.data.sessionID}`, () => writeBriefing(state));
          } catch (error) {
            log(`memory update skipped: ${describe(error)}`);
          }
        }
      } catch (error) {
        if (!controller.signal.aborted) log(`events ended: ${describe(error)}`);
      }
    })();

    // The compact one-line state for the TUI status slots: the project facts plus the session's own.
    const line = async (sessionID: string): Promise<string> => {
      const state = states.get(sessionID);
      const remaining = state && state.lastSwitch > 0 ? options.cooldownMs - (Date.now() - state.lastSwitch) : 0;
      const dispatcher = options.llmDispatcher && catalog.byKey.size > 0 ? dispatcherModel() : undefined;
      return lineOf(
        {
          paused,
          pausedFor: paused ? Date.now() - pausedAt : 0,
          dispatcher: dispatcher ? `${dispatcher.providerID}/${dispatcher.id}${dispatcher.variant ? `#${dispatcher.variant}` : ""}` : "",
          ...(dispatcherLast ? { dispatcherLast: { ok: dispatcherLast.ok, ms: dispatcherLast.ms } } : {}),
          ...(modelsOverride && baseLadder.length > 0 ? { models: `${catalog.ladder.length}/${baseLadder.length}` } : {}),
          cooling: coolingList().length,
          observe: options.observe,
        },
        state
          ? {
              applied: state.applied,
              level: state.level,
              switches: state.switches,
              maxSwitches: options.maxSwitchesPerTurn,
              cooldownLeft: remaining > 0 ? Math.ceil(remaining / 1000) : 0,
            }
          : undefined,
      );
    };

    // The picker's material for the TUI: the two auto picks and every model of the ladder, cheapest
    // first. The configured default goes first and is marked, so lifting the override is one click.
    const dispatcherChoices = (): Array<{ ref: string; label: string }> => {
      const choices: Array<{ ref: string; label: string }> = [];
      const push = (ref: string, label: string): void => {
        if (!choices.some((choice) => choice.ref === ref)) choices.push({ ref, label });
      };
      push(options.dispatcher, `${options.dispatcher} — the configured default`);
      push("cheapest", "cheapest — the cheapest paid candidate past the cooling ones");
      push("free", "free — a free-per-token model");
      for (const entry of catalog.ladder) push(entry.key, `${entry.key} — ${entry.name}`);
      return choices;
    };
    const dispatcherView = (): { text: string; current: string; choices: Array<{ ref: string; label: string }> } => ({
      text: describeDispatcherChoice(),
      current: effectiveDispatcher(),
      choices: dispatcherChoices(),
    });

    // The bridge the TUI part talks to: the shared report, the line form, the pause and the dispatcher —
    // one logic with the router_control tool, two doors into it. The change notices start flowing from here.
    const rpcRegistration = await ctx.rpc.register(ROUTER_RPC, {
      status: async ({ sessionID }) => ({ text: await status(sessionID ?? "", true) }),
      line: async ({ sessionID }) => ({ text: await line(sessionID ?? ""), paused }),
      pause: async () => ({ text: await setPausedReply(true) }),
      resume: async () => ({ text: await setPausedReply(false) }),
      dispatcher: async ({ ref }) => {
        if (ref === undefined) {
          // Opening the picker reads the catalog, so the ladder's models are in the list — unless the
          // router is paused: the pause promises no calls of any kind.
          if (!paused) await ensureCatalog().catch(() => undefined);
          return dispatcherView();
        }
        if (!dispatcherRefOk(ref)) {
          return { ...dispatcherView(), text: `"${ref}" is not a dispatcher choice: "cheapest", "free" or "providerID/modelID".` };
        }
        if (ref !== "cheapest" && ref !== "free") {
          // A syntactically valid ref is not necessarily a model. Refuse it at the border, but never turn a
          // paused picker into a fresh catalog/ranking read just to validate the typed form.
          if (!paused) await ensureCatalog().catch(() => undefined);
          if (!catalog.byKey.has(ref)) {
            return { ...dispatcherView(), text: `"${ref}" is not an available dispatcher model; nothing changed.` };
          }
        }
        return {
          text: await setDispatcherRef(ref === options.dispatcher ? undefined : ref),
          current: effectiveDispatcher(),
          choices: dispatcherChoices(),
        };
      },
      models: async () => {
        if (!paused) await ensureCatalog().catch(() => undefined);
        return modelsView();
      },
      modelToggle: async ({ ref }) => {
        if (!paused) await ensureCatalog().catch(() => undefined);
        if (!catalog.byKey.has(ref) || baseLadder.every((entry) => entry.key !== ref))
          return { text: `"${ref}" is not a model of the ladder; nothing to switch.` };
        return { text: await modelToggle(ref) };
      },
      modelMove: async ({ ref, direction }) => {
        if (!paused) await ensureCatalog().catch(() => undefined);
        return { text: await modelMove(ref, direction) };
      },
      modelsReset: async () => ({ text: await modelsReset() }),
    });
    emitChanged = (kind, extra) => {
      void rpcRegistration.events
        .emit("changed", {
          at: Date.now(),
          kind,
          ...(extra?.text !== undefined ? { text: extra.text } : {}),
          ...(extra?.sessionID !== undefined ? { sessionID: extra.sessionID } : {}),
        })
        .catch((error) => log(`the change notice stayed undelivered: ${describe(error)}`));
    };

    const registration = options.tool || options.control
      ? await ctx.tool.transform((editor) => {
          if (options.tool)
            editor.add({
              name: "adjust_cognition",
              options: { codemode: false },
              description:
                "Change the reasoning effort for the rest of this user turn: first the effort of the current model, the model itself only at the edge of its scale. " +
                  "The price is two full steps that re-read the context, plus a cold step when the model changes. " +
                  "direction=up: the task is harder than it looked (an architectural decision, an unfamiliar domain, a security review, concurrency; tests or the build keep failing after your fixes). " +
                  "direction=down: only routine is left (mechanical edits, renames, formatting, short answers). " +
                  "reason: one concrete sign of difficulty, required for up and down. Takes effect from your next step. " +
                  "After a reply about the switch limit or the cooldown, do not call this tool again in this turn. " +
                  "A reply about the neighbors' context windows means the step up needs a smaller context: the router has queued a compaction, or asks you to suggest /compact to the user — either way, do not call this tool again in this turn. " +
                  "direction=status needs no reason: it reports where this session stands and what the router warns about; use it when the user asks about the router.",
              input: Schema.Struct({
                direction: Schema.Literals(["up", "down", "status"]),
                reason: Schema.optional(Schema.String),
              }),
              execute: async (input, context) => {
                try {
                  if (input.direction === "status") return { content: await status(context.sessionID, false) };
                  if (paused) return { content: "The router is paused; no changes until it is resumed." };
                  if (options.observe) return { content: "The router is in observation mode: it changes nothing." };
                  if (!input.reason) return { content: "Nothing changed: a reason is required, one concrete sign that the task is harder or easier than it looked." };
                  return { content: (await move(context.sessionID, input.direction)).text };
                } catch (error) {
                  return { content: `The router could not switch: ${describe(error)}` };
                }
              },
            });
          if (options.control)
            editor.add({
              name: "router_control",
              options: { codemode: false },
              description:
                "Human-facing control of the autonomous-router: its status, pausing and resuming. " +
                  "action=status: where routing stands — the session's model and effort level, the dispatcher model and its last call, the ladder with prices, " +
                  "the switch budget and the cooldown, the models cooling from a rate limit, the pause. Use it when the user asks about the router. " +
                  "action=pause: the router stops steering this project — no new switches, no dispatcher calls, no anchor re-routes; a turn already under way " +
                  "finishes on its current model; the pause survives a reload. " +
                  "action=resume: steering resumes from the next message. " +
                  "Call it only when the user asks; never on your own initiative.",
              input: Schema.Struct({
                action: Schema.Literals(["status", "pause", "resume"]),
              }),
              execute: async (input, context) => {
                try {
                  if (input.action === "status") return { content: await status(context.sessionID, true) };
                  return { content: await setPausedReply(input.action === "pause") };
                } catch (error) {
                  return { content: `router_control failed: ${describe(error)}` };
                }
              },
            });
        })
      : undefined;

    return async () => {
      controller.abort();
      // The subscription and background dispatcher calls end on the signal; a host that keeps either open
      // does not hold the reload.
      let timer: ReturnType<typeof setTimeout> | undefined;
      const draining = Promise.allSettled([loop, ...background.values()]).then(() => undefined);
      await Promise.race([draining, new Promise<void>((resolve) => (timer = setTimeout(resolve, 1000)))]);
      clearTimeout(timer);
      for (const dispose of disposers) await dispose().catch(() => undefined);
      await rpcRegistration.dispose().catch(() => undefined);
      if (registration) await registration.dispose().catch(() => undefined);
    };
  },
});

// The pure parts, exported for the tests.
export {
  appliedOf,
  buildCatalog,
  canUse,
  coolMs,
  covers,
  estimateTokens,
  fallbackIndex,
  hashKeys,
  isPermutation,
  lineOf,
  isRateLimit,
  mcpOf,
  mediaKinds,
  mimeKinds,
  nearestRung,
  normalizeOptions,
  parseDecision,
  parseRanking,
  parseRef,
  positionOf,
  readOptionsFile,
  readRecord,
  sanitizeBriefing,
  sanitizeIdList,
  sanitizeNote,
  snapToCapable,
  snapToUsable,
  split,
  stepPosition,
  withOverride,
};
export type { Catalog, Decision, Entry, Level, MemoryRecord, ModelsOverride, Options, Outcome, Position, Rung, State, Step, Tier, Tiers };
