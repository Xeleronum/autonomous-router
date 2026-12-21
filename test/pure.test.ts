// Unit tests of the pure parts of the router.
import test from "node:test";
import assert from "node:assert/strict";
import {
  appliedOf,
  buildCatalog,
  coolMs,
  covers,
  compactCostThreshold,
  estimateTokens,
  fallbackDecision,
  fallbackIndex,
  fingerprint,
  formatContext,
  hashKeys,
  isPermutation,
  isRateLimit,
  lineOf,
  mcpOf,
  mediaKinds,
  mimeKinds,
  nearestRung,
  needsCostCompaction,
  normalizeOptions,
  parseCompactChoice,
  parseDecision,
  parseRanking,
  parseRoutingBrief,
  parseRef,
  positionOf,
  readRecord,
  sanitizeBriefing,
  sanitizeIdList,
  sanitizeNote,
  sanitizeRoutingBrief,
  snapToCapable,
  snapToUsable,
  split,
  stepPosition,
  withOverride,
} from "../.opencode/plugins/autonomous-router/server.ts";
import { catalogModel, type ModelSpec } from "./harness.ts";
import type { ContextMessage } from "../.opencode/plugins/autonomous-router/server.ts";

type Model = Parameters<typeof buildCatalog>[0][number];
const model = (spec: ModelSpec): Model => catalogModel(spec) as unknown as Model;

const tiny = model({ id: "tiny", input: 0.1, output: 0.5, variants: ["low", "medium", "high"] });
const mid = model({ id: "mid", input: 2, output: 10, variants: ["low", "high", "max"] });
const big = model({ id: "big", input: 5, output: 25, variants: ["minimal", "low", "medium", "high", "xhigh", "max"] });
const free = model({ id: "free", input: 0, output: 0, variants: ["low", "high"] });
const noTools = model({ id: "notools", input: 0.5, output: 0.5, tools: false });
const deprecated = model({ id: "gone", input: 1, output: 1, status: "deprecated" });
const alpha = model({ id: "alpha", input: 1, output: 1, status: "alpha" });
const narrow = model({ id: "narrow", input: 0.2, output: 1, variants: ["low", "high"], context: 8_000 });
const fixed = model({ id: "fixed", input: 3, output: 3 });
const paid = [tiny, narrow, mid, fixed, big];
const vision = model({ id: "vision", input: 1, output: 4, variants: ["low", "high"], inputs: ["text", "image"] });
const mediaPaid = [
  model({ id: "t1", input: 0.5, output: 1, variants: ["low", "high"] }),
  vision,
  model({ id: "t2", input: 2, output: 8, variants: ["low", "high"] }),
];

const noConfig = { ladder: [], tiers: {}, pool: [] };

const entry = (catalog: ReturnType<typeof buildCatalog>, key: string) => {
  const found = catalog.ladder.find((item) => item.key === `test/${key}`);
  assert.ok(found, `${key} is on the ladder`);
  return found;
};

test("catalog: paid models are ranked by price, filters drop the rest", () => {
  const catalog = buildCatalog([...paid, noTools, deprecated, alpha, free], noConfig);
  assert.deepEqual(catalog.ladder.map((item) => item.id), ["tiny", "narrow", "mid", "fixed", "big"]);
  assert.equal(catalog.byKey.get("test/notools"), undefined);
  assert.ok(catalog.byKey.has("test/gone"), "byKey keeps models that are off the ladder");
  // The candidates are the ranking's material: recent models, free ones included, deprecated and alpha left out.
  assert.deepEqual(catalog.candidates.map((item) => item.id), ["tiny", "narrow", "mid", "fixed", "big", "free"]);
  assert.equal(catalog.explicit, false);
  assert.deepEqual(catalog.warnings, []);
});

test("catalog: an all-free catalog produces a warning and no ladder", () => {
  const catalog = buildCatalog([free, noTools], noConfig);
  assert.equal(catalog.ladder.length, 0);
  assert.deepEqual(catalog.candidates.map((item) => item.id), ["free"]);
  assert.equal(catalog.warnings.length, 1);
  assert.match(catalog.warnings[0] as string, /set "ladder"/);
});

test("catalog: tiers set the order, free models included, misses warn", () => {
  const catalog = buildCatalog([...paid, free], { ...noConfig, tiers: { fast: "test/free", balanced: "test/mid", deep: "test/big" } });
  assert.deepEqual(catalog.ladder.map((item) => item.id), ["free", "mid", "big"]);
  assert.equal(catalog.explicit, true);
  assert.deepEqual(catalog.warnings, []);
  const missing = buildCatalog(paid, { ...noConfig, tiers: { fast: "test/nope", deep: "test/big" } });
  assert.deepEqual(missing.ladder.map((item) => item.id), ["big"]);
  assert.deepEqual(missing.warnings, ['"test/nope" from the configuration is not an enabled chat model with tool calling']);
  assert.deepEqual(missing.missing, ["test/nope"]);
});

test("catalog: the ladder names the whole order, pool only the universe", () => {
  const ladder = buildCatalog([...paid, free], { ...noConfig, ladder: ["test/free", "test/big", "test/tiny"] });
  assert.deepEqual(ladder.ladder.map((item) => item.id), ["free", "big", "tiny"]);
  assert.equal(ladder.explicit, true);
  assert.deepEqual(ladder.candidates.map((item) => item.id), ["free", "big", "tiny"], "the ladder is its own universe");
  const pool = buildCatalog([...paid, free], { ...noConfig, pool: ["test/big", "test/free"] });
  assert.equal(pool.explicit, false);
  assert.deepEqual(pool.candidates.map((item) => item.id), ["big", "free"], "the pool is the universe, free models in");
  assert.deepEqual(pool.ladder.map((item) => item.id), ["big"], "prices give the provisional order");
  const missed = buildCatalog([...paid, free], { ...noConfig, ladder: ["test/nope", "test/big"] });
  assert.deepEqual(missed.missing, ["test/nope"]);
  assert.deepEqual(missed.ladder.map((item) => item.id), ["big"]);
});

test("rungs keep the order of the variant scale", () => {
  const catalog = buildCatalog(paid, noConfig);
  assert.deepEqual(entry(catalog, "mid").rungs.map((rung) => rung.id), ["low", "high", "max"]);
  assert.deepEqual(entry(catalog, "big").rungs.map((rung) => rung.level), ["low", "low", "medium", "high", "high", "high"]);
  assert.deepEqual(entry(catalog, "fixed").rungs, []);
});

test("nearestRung: exact, then above, then the top", () => {
  const catalog = buildCatalog(paid, noConfig);
  assert.equal(nearestRung(entry(catalog, "mid"), "low")?.id, "low");
  assert.equal(nearestRung(entry(catalog, "mid"), "medium")?.id, "high");
  assert.equal(nearestRung(entry(catalog, "mid"), "high")?.id, "high");
  assert.equal(nearestRung(entry(catalog, "fixed"), "high"), undefined);
});

test("stepPosition: effort first, the neighbor only past the edge", () => {
  const catalog = buildCatalog(paid, noConfig);
  const ladder = catalog.ladder;
  const at = (index: number, level: "low" | "medium" | "high") => positionOf(ladder, index, level);
  // GLM's low|high|max: up from low stays on the model, down from high goes to low, not to the neighbor.
  const midIndex = ladder.findIndex((item) => item.id === "mid");
  const fixedIndex = ladder.findIndex((item) => item.id === "fixed");
  assert.deepEqual(stepPosition(ladder, at(midIndex, "low"), "up", 0).moved, { index: midIndex, rung: ladder[midIndex].rungs[1], level: "high" });
  assert.deepEqual(stepPosition(ladder, at(midIndex, "high"), "down", 0).moved, { index: midIndex, rung: ladder[midIndex].rungs[0], level: "low" });
  // The scale is walked to its top before the model changes.
  assert.deepEqual(stepPosition(ladder, at(midIndex, "high"), "up", 0).moved, { index: midIndex, rung: ladder[midIndex].rungs[2], level: "high" });
  // Past the top rung of mid the next ladder entry is fixed, a model without variants of its own.
  const past = stepPosition(ladder, { index: midIndex, rung: ladder[midIndex].rungs[2], level: "high" }, "up", 0);
  assert.equal(past.moved?.index, fixedIndex);
  assert.equal(past.moved?.rung, undefined);
  // A model without variants steps to the neighbor right away.
  const fromFixed = stepPosition(ladder, at(fixedIndex, "high"), "up", 0);
  assert.equal(fromFixed.moved?.index, fixedIndex + 1);
  // The ends of the ladder report the limit.
  assert.equal(stepPosition(ladder, at(0, "low"), "down", 0).moved, undefined);
  const last = ladder.length - 1;
  const topRung = ladder[last].rungs[ladder[last].rungs.length - 1];
  assert.ok(topRung);
  assert.deepEqual(stepPosition(ladder, { index: last, rung: topRung, level: "high" }, "up", 0), { moved: undefined, reason: "limit" });
  // From the second-to-top rung the step stays on the model: the scale is walked to its end first.
  assert.equal(stepPosition(ladder, at(last, "high"), "up", 0).moved?.index, last);
});

test("stepPosition preserves an exact variant across models when possible", () => {
  const ladder = buildCatalog(
    [
      model({ id: "one", input: 1, output: 2, variants: ["low", "high", "max"] }),
      model({ id: "two", input: 2, output: 4, variants: ["low", "high", "max"] }),
      model({ id: "three", input: 3, output: 6, variants: ["low", "high"] }),
    ],
    noConfig,
  ).ladder;
  const top = (index: number) => positionOf(ladder, index, "high", "max");
  const same = stepPosition(ladder, top(0), "up", 0).moved;
  assert.equal(same?.index, 1);
  assert.equal(same?.rung?.id, "max", "max stays max when the neighbor has it");
  const fallback = stepPosition(ladder, top(1), "up", 0).moved;
  assert.equal(fallback?.index, 2);
  assert.equal(fallback?.rung?.id, "high", "otherwise the nearest existing rung decides");
});

test("stepPosition uses the scale position of an applied variant missing from the fresh catalog", () => {
  const ladder = buildCatalog(
    [
      model({ id: "one", input: 1, output: 2, variants: ["low", "high"] }),
      model({ id: "two", input: 2, output: 4, variants: ["low", "high", "max"] }),
    ],
    noConfig,
  ).ladder;
  const vanished = { index: 0, rung: { id: "max", level: "high" as const }, level: "high" as const };
  const up = stepPosition(ladder, vanished, "up", 0).moved;
  assert.equal(up?.index, 1);
  assert.equal(up?.rung?.id, "max", "the exact id survives on the neighbor that still lists it");
  const down = stepPosition(ladder, vanished, "down", 0).moved;
  assert.equal(down?.index, 0);
  assert.equal(down?.rung?.id, "high", "down uses the nearest lower rung still listed on the current model");
});

test("stepPosition skips a neighbor whose window is too narrow", () => {
  const catalog = buildCatalog(paid, noConfig);
  const ladder = catalog.ladder;
  const midIndex = ladder.findIndex((item) => item.id === "mid");
  // A 10k context does not fit narrow (8k) but fits tiny (200k).
  const down = stepPosition(ladder, positionOf(ladder, midIndex, "low"), "down", 10_000);
  assert.equal(down.moved?.index, 0);
  // Going up from tiny with a context no model can hold reports the window, not the limit.
  const blocked = stepPosition(ladder, positionOf(ladder, 0, "high"), "up", 500_000);
  assert.deepEqual(blocked, { moved: undefined, reason: "context" });
  const limit = stepPosition(ladder, positionOf(ladder, 0, "low"), "down", 10_000);
  assert.deepEqual(limit, { moved: undefined, reason: "limit" });
});

test("stepPosition walks past cooling neighbors and reports when everything is cooling", () => {
  const catalog = buildCatalog(paid, noConfig);
  const ladder = catalog.ladder;
  const midIndex = ladder.findIndex((item) => item.id === "mid");
  const blocked = new Set([ladder[midIndex - 1].key]);
  const down = stepPosition(ladder, positionOf(ladder, midIndex, "low"), "down", 0, blocked);
  assert.equal(down.moved?.index, midIndex - 2, "the cooling neighbor is skipped");
  const everything = new Set(ladder.slice(0, midIndex).map((item) => item.key));
  const stuck = stepPosition(ladder, positionOf(ladder, midIndex, "low"), "down", 0, everything);
  assert.deepEqual(stuck, { moved: undefined, reason: "cooling" });
  // The blocked check comes first: a cooling neighbor is skipped whatever its window, and the window is
  // reported only when a narrow open model stopped the walk last.
  const bothKinds = stepPosition(ladder, positionOf(ladder, midIndex, "low"), "down", 500_000, new Set([ladder[midIndex - 1].key]));
  assert.deepEqual(bothKinds, { moved: undefined, reason: "context" });
});

test("fallbackDecision keeps the configured level and clamps to the current ladder", () => {
  const catalog = buildCatalog(paid, noConfig);
  assert.deepEqual(fallbackDecision(catalog.ladder, { fallbackPlace: 1, fallbackLevel: "high" }), { model: 1, level: "high" });
  assert.deepEqual(fallbackDecision(catalog.ladder, { fallbackPlace: 99, fallbackLevel: "medium" }), {
    model: catalog.ladder.length - 1,
    level: "medium",
  });
});

test("fallbackIndex: the first open place strictly below", () => {
  const catalog = buildCatalog(paid, noConfig);
  const ladder = catalog.ladder;
  const midIndex = ladder.findIndex((item) => item.id === "mid");
  assert.equal(fallbackIndex(ladder, midIndex, 0, new Set()), midIndex - 1);
  assert.equal(fallbackIndex(ladder, midIndex, 10_000, new Set([ladder[midIndex - 1].key])), midIndex - 2);
  assert.equal(fallbackIndex(ladder, midIndex, 500_000, new Set()), undefined, "a window nothing holds stops the walk");
  assert.equal(fallbackIndex(ladder, 0, 0, new Set()), undefined, "nothing below the first place");
});

test("mediaKinds reads the data prefix and the extensions, guesses nothing else", () => {
  assert.deepEqual([...mediaKinds([{ uri: "data:image/png;base64,AAAA" }])], ["image"]);
  assert.deepEqual([...mediaKinds([{ uri: "data:application/pdf;base64,AAAA" }])], ["pdf"]);
  assert.deepEqual([...mediaKinds([{ uri: "file:///C:/shots/shot.png" }])], ["image"]);
  assert.deepEqual([...mediaKinds([{ uri: "https://host/pic.jpg?v=2#top" }])], ["image"]);
  assert.deepEqual([...mediaKinds([{ uri: "file:///x/binary", name: "clip.mp4" }])], ["video"]);
  assert.deepEqual([...mediaKinds([{ uri: "file:///x/notes.txt" }]), ...mediaKinds([])], []);
  const both = mediaKinds([{ uri: "file:///a.mp3" }, { uri: "file:///b.wav" }]);
  assert.deepEqual([...both], ["audio"], "kinds fold, files do not count");
});

test("mimeKinds reads only the mime the host wrote", () => {
  const request = [
    {
      role: "user",
      parts: [
        { type: "text", text: "the log says image/png a lot" },
        { type: "file", mime: "image/png" },
        { type: "file", mime: "application/pdf" },
      ],
    },
    { role: "assistant", parts: [{ type: "text", text: "done" }] },
  ];
  assert.deepEqual([...mimeKinds(request)].sort(), ["image", "pdf"]);
  assert.deepEqual([...mimeKinds({})], []);
  assert.deepEqual([...mimeKinds(null)], []);
});

test("covers and snapToCapable: media is a hard gate with an unknown pass", () => {
  const ladder = buildCatalog(mediaPaid, noConfig).ladder;
  assert.deepEqual(ladder.map((item) => item.id), ["t1", "vision", "t2"], "prices order the media ladder");
  // An empty inputs list means the host does not know: nothing is assumed either way.
  const unknown = buildCatalog([model({ id: "u1", input: 1, output: 1, inputs: [] })], noConfig).ladder[0];
  assert.equal(unknown.inputs.length, 0);
  assert.equal(covers(unknown, new Set(["image"])), true, "the host does not know — nothing is assumed");
  assert.equal(covers(ladder[0], new Set(["image"])), false, "t1 lists only text");
  const visionIndex = ladder.findIndex((item) => item.id === "vision");
  assert.equal(covers(ladder[visionIndex], new Set(["image"])), true);
  assert.equal(covers(ladder[visionIndex], new Set()), true);
  assert.equal(snapToCapable(ladder, 0, new Set(["image"])), visionIndex, "slides up to the first covering");
  assert.equal(snapToCapable(ladder, 2, new Set(["image"])), visionIndex, "nothing above, slides down");
  assert.equal(snapToCapable(ladder, visionIndex, new Set(["image"])), visionIndex);
  assert.equal(snapToCapable(ladder, 2, new Set(["video"])), 2, "nothing covers — the choice stands");
  assert.equal(snapToCapable(ladder, 2, new Set()), 2, "no needs — no snap");
});

test("snapToUsable combines cooling, media and context, with a directed repair fallback", () => {
  const ladder = buildCatalog(
    [
      model({ id: "cheap", input: 1, output: 2 }),
      model({ id: "see", input: 2, output: 4, inputs: ["text", "image"] }),
      model({ id: "narrow-see", input: 3, output: 6, inputs: ["text", "image"], context: 8_000 }),
      model({ id: "top", input: 4, output: 8 }),
    ],
    noConfig,
  ).ladder;
  const image = new Set(["image"]);
  assert.equal(snapToUsable(ladder, 0, image), 1, "the first capable model above wins");
  assert.equal(snapToUsable(ladder, 0, image, new Set(["test/see"])), 2, "the cooling capable model is skipped");
  assert.equal(snapToUsable(ladder, 0, image, new Set(["test/see"]), 10_000), undefined, "the remaining image model is too narrow");
  assert.equal(snapToUsable(ladder, 2, new Set(), new Set(["test/narrow-see"]), 0, "down"), 1, "repair walks below first");
  assert.equal(snapToUsable(ladder, 2, new Set(), new Set(["test/narrow-see"]), 0, "up"), 3, "the dispatcher's snap walks above first");
  assert.equal(snapToUsable(ladder, 0, new Set(), new Set(ladder.map((item) => item.key))), undefined, "all cooling is not a route");
});

test("stepPosition and fallbackIndex step past models the media does not fit", () => {
  const ladder = buildCatalog(mediaPaid, noConfig).ladder;
  const visionIndex = ladder.findIndex((item) => item.id === "vision");
  // Down from the top: the text-only middle is stepped past.
  const down = stepPosition(ladder, positionOf(ladder, 2, "low"), "down", 0, new Set(), new Set(["image"]));
  assert.equal(down.moved?.index, visionIndex);
  // Nothing covers: the reason is the media, not the limit.
  const stuck = stepPosition(ladder, positionOf(ladder, 2, "low"), "down", 0, new Set([ladder[visionIndex].key]), new Set(["image"]));
  assert.deepEqual(stuck, { moved: undefined, reason: "media" });
  // The window is the stronger sign: a narrow open model stops the walk as "context" even with media behind it.
  const tightLadder = buildCatalog([model({ id: "s1", input: 0.4, output: 1, variants: ["low"], context: 8_000 }), model({ id: "s2", input: 0.8, output: 2, variants: ["low"], context: 8_000, inputs: ["text", "image"] }), model({ id: "s3", input: 2, output: 8, variants: ["low"] })], noConfig).ladder;
  assert.deepEqual(stepPosition(tightLadder, positionOf(tightLadder, 2, "low"), "down", 10_000, new Set(), new Set(["image"])), { moved: undefined, reason: "context" });
  assert.equal(stepPosition(tightLadder, positionOf(tightLadder, 2, "low"), "down", 0, new Set(), new Set(["image"])).moved?.index, 1, "the covering model fits when no context is known");
  assert.equal(fallbackIndex(ladder, 2, 0, new Set(), new Set(["image"])), visionIndex);
  assert.equal(fallbackIndex(ladder, 2, 0, new Set(), new Set(["video"])), undefined);
});

test("mcpOf names the servers of a request's tools", () => {
  const tools: Record<string, unknown> = {
    read: {},
    "mcp__postgres__query": {},
    "mcp__my_server__run_tool": {},
    "mcp__broken": {},
  };
  assert.deepEqual(mcpOf(tools), ["my_server", "postgres"]);
  assert.deepEqual(mcpOf({}), []);
  const many: Record<string, unknown> = {};
  for (let index = 0; index < 10; index += 1) many[`mcp__srv${index}__tool`] = {};
  assert.equal(mcpOf(many).length, 8, "the list is capped");
});

test("sanitizeIdList keeps short safe ids, deduplicated and capped", () => {
  assert.deepEqual(sanitizeIdList(["ok.id-1", "bad id", "x".repeat(50), "", 42, "ok.id-1"]), ["ok.id-1"]);
  const many = Array.from({ length: 10 }, (_, index) => `id${index}`);
  assert.deepEqual(sanitizeIdList(many), many.slice(0, 8));
  assert.deepEqual(sanitizeIdList([]), []);
  assert.deepEqual(sanitizeIdList([null, undefined]), []);
});

test("isRateLimit and coolMs read the provider's refusal", () => {
  assert.equal(isRateLimit({ status: 429 }), true);
  assert.equal(isRateLimit({ retryAfterMs: 5_000 }), true);
  assert.equal(isRateLimit({ type: "provider_error", message: "Too many requests in progress" }), true);
  assert.equal(isRateLimit({ message: "quota exceeded for this key" }), true);
  assert.equal(isRateLimit({ message: "Rate limit reached" }), true);
  assert.equal(isRateLimit({ message: "Free usage limit reached. Free models work in OpenCode" }), true, "the free-gateway refusal wording");
  assert.equal(isRateLimit({ status: 500, message: "internal error" }), false);
  assert.equal(isRateLimit("boom"), false);
  assert.equal(isRateLimit(undefined), false);
  assert.equal(coolMs({ retryAfterMs: 5_000 }), 60_000, "short asks are rounded up to a minute");
  assert.equal(coolMs({ retryAfterMs: 7_200_000 }), 3_600_000, "an hour is the longest cool");
  assert.equal(coolMs({ status: 429 }), 600_000, "no ask means ten minutes");
});

test("parseDecision accepts only a place on the ladder and a level", () => {
  const ladder = buildCatalog(paid, noConfig).ladder;
  assert.deepEqual(parseDecision('sure! {"model":2,"level":"high"} thanks', ladder), { model: 2, level: "high" });
  assert.deepEqual(parseDecision('{"model":0,"level":"low"}', ladder), { model: 0, level: "low" });
  assert.equal(parseDecision('{"model":5,"level":"high"}', ladder), undefined, "the place must exist");
  assert.equal(parseDecision('{"model":1.5,"level":"high"}', ladder), undefined);
  assert.equal(parseDecision('{"model":-1,"level":"high"}', ladder), undefined);
  assert.equal(parseDecision('{"tier":"deep","level":"high"}', ladder), undefined, "the old three-word shape is gone");
  assert.equal(parseDecision('{"model":2}', ladder), undefined);
  assert.equal(parseDecision("no json here", ladder), undefined);
  assert.equal(parseDecision('{"model":2,"level":"high"', ladder), undefined);
});

test("parseDecision validates an exact variant against the chosen model", () => {
  const ladder = buildCatalog(paid, noConfig).ladder;
  const midIndex = ladder.findIndex((item) => item.id === "mid");
  const tinyIndex = ladder.findIndex((item) => item.id === "tiny");
  assert.deepEqual(parseDecision(`{"model":${midIndex},"level":"high","variant":"max"}`, ladder), { model: midIndex, level: "high", variant: "max" });
  assert.equal(parseDecision(`{"model":${midIndex},"level":"high","variant":"medium"}`, ladder), undefined, "an absent medium is not repaired");
  assert.equal(parseDecision(`{"model":${midIndex},"level":"medium","variant":"max"}`, ladder), undefined, "the variant and Level must agree");
  assert.equal(parseDecision(`{"model":${midIndex},"level":"high","variant":"ultra"}`, ladder), undefined, "an unknown id is off-schema");
  assert.equal(parseDecision(`{"model":${tinyIndex},"level":"high","variant":"max"}`, ladder), undefined, "another model's variant is off-schema");
  assert.equal(parseDecision(`{"model":${midIndex},"level":"high","variant":3}`, ladder), undefined);
  assert.equal(positionOf(ladder, midIndex, "high").rung?.id, "high", "Level-only high stays below max");
  assert.equal(positionOf(ladder, midIndex, "high", "max").rung?.id, "max");
  assert.equal(positionOf(ladder, tinyIndex, "high", "max").rung?.id, "high", "a selector snap to another model uses its nearest rung");
});

test("parseRanking and isPermutation take a permutation and nothing else", () => {
  const keys = ["a/one", "a/two", "b/three"];
  assert.deepEqual(parseRanking('{"order":["b/three","a/one","a/two"]}', keys), ["b/three", "a/one", "a/two"]);
  assert.deepEqual(parseRanking('junk {"order":["a/two","b/three","a/one"]} trailing', keys), ["a/two", "b/three", "a/one"]);
  assert.equal(parseRanking('{"order":["a/one","a/two"]}', keys), undefined, "a model left out");
  assert.equal(parseRanking('{"order":["a/one","a/two","b/three","c/four"]}', keys), undefined, "a foreign model");
  assert.equal(parseRanking('{"order":["a/one","a/one","b/three"]}', keys), undefined, "a model twice");
  assert.equal(parseRanking('{"order":["a/one","a/two","b/three","b/three"]}', keys), undefined);
  assert.equal(parseRanking('{"models":[]}', keys), undefined);
  assert.equal(parseRanking("no json", keys), undefined);
  assert.equal(isPermutation(["a/one", "a/two", "b/three"], keys), true);
  assert.equal(isPermutation("nope", keys), false);
});

test("sanitizeNote: two meaningful lines, bounded and sanitized", () => {
  assert.equal(sanitizeNote("great at quick edits\nand renames"), "great at quick edits; and renames");
  assert.equal(sanitizeNote("first\nsecond\nthird"), "first; second");
  assert.equal(sanitizeNote("a\u0000b"), "ab");
  assert.equal(sanitizeNote("x".repeat(300)), "x".repeat(250));
  assert.equal(sanitizeNote("   "), "");
});

test("hashKeys labels a set, not an order", () => {
  assert.equal(hashKeys(["a", "b", "c"]), hashKeys(["c", "a", "b"]));
  assert.notEqual(hashKeys(["a", "b"]), hashKeys(["a", "b", "c"]));
  assert.equal(hashKeys([]), hashKeys([]));
});

test("sanitizeBriefing: one line, bounded, no control characters", () => {
  assert.equal(sanitizeBriefing("Fix the login bug\nin the auth module"), "Fix the login bug in the auth module");
  assert.equal(sanitizeBriefing("  spaced   out  "), "spaced out");
  assert.equal(sanitizeBriefing("a\u0000b\u0007c\u001bd"), "abcd");
  assert.equal(sanitizeBriefing("keeps кириллицу and 🙅 emoji"), "keeps кириллицу and 🙅 emoji");
  assert.equal(sanitizeBriefing("x".repeat(300)), "x".repeat(160));
});

test("estimateTokens walks the request", () => {
  assert.equal(estimateTokens("abc"), 1);
  assert.equal(estimateTokens(["ab", { text: "cdef" }]), 2);
  assert.equal(estimateTokens(null), 0);
});

test("appliedOf and split treat default as no variant", () => {
  assert.equal(appliedOf({ providerID: "p", id: "m", variant: "default" }), "p/m");
  assert.equal(appliedOf({ providerID: "p", id: "m", variant: "high" }), "p/m#high");
  assert.equal(appliedOf({ providerID: "p", id: "m" }), "p/m");
  assert.equal(appliedOf(undefined), "");
  assert.deepEqual(split("p/m#high"), ["p/m", "high"]);
  assert.deepEqual(split("p/m"), ["p/m", undefined]);
});

test("parseRef splits at the first slash, keeping slashed model ids", () => {
  assert.deepEqual(parseRef("openrouter/deepseek/deepseek-v4"), { providerID: "openrouter", id: "deepseek/deepseek-v4" });
  assert.deepEqual(parseRef("p/m"), { providerID: "p", id: "m" });
  assert.equal(parseRef("p/m#high"), undefined);
  assert.equal(parseRef("just-a-name"), undefined);
});

test("normalizeOptions reports bad values, clamps finite ranges and keeps the defaults", () => {
  const { options, problems, warnings } = normalizeOptions({
    tiers: { fast: "test/tiny", balanced: "test/mid", deep: "test/big" },
    dispatcher: "test/mid",
    dispatcherLevel: "low",
    cooldownMs: -5,
    maxSwitchesPerTurn: 99,
    escalate: false,
    observe: true,
    explicitModel: "learn",
    unknown: 1,
  });
  assert.deepEqual(options.tiers, { fast: "test/tiny", balanced: "test/mid", deep: "test/big" });
  assert.equal(options.dispatcher, "test/mid");
  assert.equal(options.dispatcherLevel, "low");
  assert.equal(options.observe, true);
  assert.equal(options.cooldownMs, 0);
  assert.equal(options.maxSwitchesPerTurn, 20);
  assert.deepEqual(problems.sort(), [
    'option "explicitModel" was removed: new sessions are routed regardless of their starting model',
    'unknown option "escalate"',
    'unknown option "unknown"',
  ].sort());
  assert.deepEqual(warnings.sort(), [
    "cooldownMs: -5 is out of range [0, 3600000]; clamped to 0",
    "maxSwitchesPerTurn: 99 is out of range [0, 20]; clamped to 20",
  ].sort());
  const empty = normalizeOptions({});
  assert.equal(empty.options.dispatcher, "cheapest");
  assert.equal(empty.options.dispatcherLevel, "high");
  assert.deepEqual(empty.problems, []);
  assert.deepEqual(empty.warnings, []);
  const badLevel = normalizeOptions({ dispatcherLevel: "max" });
  assert.equal(badLevel.options.dispatcherLevel, "high");
  assert.deepEqual(badLevel.problems, ['dispatcherLevel: expected "low", "medium" or "high"']);
});

test("normalizeOptions clamps every numeric range but rejects non-finite values", () => {
  const clamped = normalizeOptions({
    dispatcherTimeoutMs: 300_000,
    memoryLimit: -1,
    compactCostTokens: 1,
    compactCostWindow: 2,
  });
  assert.equal(clamped.options.dispatcherTimeoutMs, 120_000);
  assert.equal(clamped.options.memoryLimit, 0);
  assert.equal(clamped.options.compactCostTokens, 30_000);
  assert.equal(clamped.options.compactCostWindow, 1);
  assert.deepEqual(clamped.problems, []);
  assert.equal(clamped.warnings.length, 4);
  const invalid = normalizeOptions({ dispatcherTimeoutMs: Number.NaN, cooldownMs: Number.POSITIVE_INFINITY, memoryLimit: "many" });
  assert.equal(invalid.options.dispatcherTimeoutMs, 60_000);
  assert.equal(invalid.options.cooldownMs, 120_000);
  assert.equal(invalid.options.memoryLimit, 200);
  assert.equal(invalid.problems.length, 3);
  assert.deepEqual(invalid.warnings, []);
});

test("normalizeOptions reads the ladder, the pool, the notes and the fallback switch", () => {
  const good = normalizeOptions({
    ladder: ["test/tiny", "test/mid"],
    pool: ["test/tiny", "test/mid"],
    notes: { "test/tiny": "quick edits\nsecond line" },
    rateLimitFallback: false,
  });
  assert.deepEqual(good.options.ladder, ["test/tiny", "test/mid"]);
  assert.deepEqual(good.options.pool, ["test/tiny", "test/mid"]);
  assert.deepEqual(good.options.notes, { "test/tiny": "quick edits; second line" });
  assert.equal(good.options.rateLimitFallback, false);
  assert.deepEqual(good.problems, []);
  assert.deepEqual(good.warnings, []);
  const clipped = normalizeOptions({ notes: { "test/tiny": "first\nsecond\nthird" } });
  assert.deepEqual(clipped.options.notes, { "test/tiny": "first; second" });
  assert.deepEqual(clipped.problems, []);
  assert.deepEqual(clipped.warnings, ['notes["test/tiny"]: clipped to at most two lines and 250 characters']);
  const bad = normalizeOptions({ ladder: ["test/tiny", "not-a-ref"], notes: { "test/tiny": "fine", "no ref": "x" }, rateLimitFallback: "yes" });
  assert.deepEqual(bad.options.ladder, [], "a partly bad list is dropped whole");
  assert.deepEqual(bad.options.notes, {}, "one bad note drops the whole map");
  assert.equal(bad.options.rateLimitFallback, true);
  assert.equal(bad.problems.length, 3);
});

test("normalizeOptions validates the initial fallback place and level", () => {
  const good = normalizeOptions({ fallbackPlace: 1, fallbackLevel: "high" });
  assert.equal(good.options.fallbackPlace, 1);
  assert.equal(good.options.fallbackLevel, "high");
  assert.deepEqual(good.problems, []);
  assert.deepEqual(normalizeOptions({}).options.fallbackPlace, 0);
  assert.deepEqual(normalizeOptions({}).options.fallbackLevel, "low");
  for (const fallbackPlace of [-1, 1.5, Number.NaN, "1"]) {
    const bad = normalizeOptions({ fallbackPlace });
    assert.equal(bad.options.fallbackPlace, 0);
    assert.deepEqual(bad.problems, ["fallbackPlace: expected a non-negative integer"]);
  }
  assert.deepEqual(normalizeOptions({ fallbackLevel: "max" }).problems, ['fallbackLevel: expected "low", "medium" or "high"']);
});

test("normalizeOptions reads the control switch and keeps its default", () => {
  const off = normalizeOptions({ control: false });
  assert.equal(off.options.control, false);
  assert.deepEqual(off.problems, []);
  const bad = normalizeOptions({ control: "yes" });
  assert.equal(bad.options.control, true, "the default stands");
  assert.deepEqual(bad.problems, ['control: expected a boolean']);
  assert.equal(normalizeOptions({}).options.control, true);
});

test("lineOf composes the one-line state, absent facts take no room", () => {
  assert.equal(lineOf({ paused: false, pausedFor: 0, dispatcher: "", cooling: 0, observe: false }), "router: idle");
  assert.equal(
    lineOf({ paused: true, pausedFor: 12 * 60_000, dispatcher: "test/tiny", dispatcherLast: { ok: true, ms: 341 }, cooling: 1, observe: false }),
    "router: paused 12m · dispatcher test/tiny ok 341ms · cooling 1",
  );
  assert.equal(
    lineOf(
      { paused: false, pausedFor: 0, dispatcher: "test/tiny", dispatcherLast: { ok: false, ms: 60_400 }, cooling: 0, observe: true },
      { applied: "test/big#high", level: "high", switches: 1, maxSwitches: 2, cooldownLeft: 45 },
    ),
    "router: observe · dispatcher test/tiny failed 60s · test/big#high at high · switches 1/2 · cooldown 45s",
  );
  assert.equal(
    lineOf({ paused: true, pausedFor: 30_000, dispatcher: "", cooling: 0, observe: false }, { applied: "test/tiny#low", level: "low", switches: 0, maxSwitches: 2, cooldownLeft: 0 }),
    "router: paused · test/tiny#low at low · switches 0/2",
  );
  assert.equal(
    lineOf({ paused: false, pausedFor: 0, dispatcher: "test/tiny", models: "13/15", cooling: 0, observe: false }),
    "router: models 13/15 · dispatcher test/tiny",
  );
});

test("withOverride filters and rearranges the ladder, byKey stays whole", () => {
  const built = buildCatalog(
    [
      model({ id: "tiny", input: 1, output: 2 }),
      model({ id: "small", input: 2, output: 4 }),
      model({ id: "big", input: 3, output: 6 }),
    ],
    { ...noConfig, ladder: ["test/tiny", "test/small", "test/big"] },
  );
  assert.equal(withOverride(built, undefined), built);
  assert.equal(withOverride(built, { disabled: [], order: [] }), built);
  // Switched-off models leave the ladder, the order rearranges the rest; unknown refs are ignored.
  const mixed = withOverride(built, { disabled: ["test/small"], order: ["test/big", "test/tiny", "test/small", "test/gone"] });
  assert.deepEqual(mixed.ladder.map((item) => item.key), ["test/big", "test/tiny"]);
  assert.equal(mixed.byKey.size, 3, "byKey keeps every catalog model");
  assert.equal(mixed.byKey.get("test/small")?.key, "test/small");
  // A model the snapshot does not know stands after the ordered ones, in the base order.
  const partial = withOverride(built, { disabled: [], order: ["test/big"] });
  assert.deepEqual(partial.ladder.map((item) => item.key), ["test/big", "test/tiny", "test/small"]);
});

test("readRecord drops a damaged record", () => {
  const full = {
    sessionID: "s1",
    createdAt: 1,
    updatedAt: 2,
    profile: "ts|explain",
    start: "test/tiny#low",
    final: "test/mid#high",
    turns: 3,
    steps: 9,
    escalations: 1,
    manual: false,
    cost: 0.5,
    inputTokens: 1,
    outputTokens: 2,
    reasoningTokens: 3,
    cacheReadTokens: 4,
    cacheWriteTokens: 5,
  };
  assert.deepEqual(readRecord(full), { ...full, outcome: undefined });
  // The profile is gone from new records: a record without it still reads back.
  assert.deepEqual(readRecord({ ...full, profile: undefined }), { ...full, profile: undefined, outcome: undefined });
  assert.equal(readRecord({ ...full, steps: undefined }), undefined);
  assert.equal(readRecord({ ...full, outcome: "succeeded" })?.outcome, "succeeded");
  assert.equal(readRecord({ ...full, outcome: "weird" })?.outcome, undefined);
  assert.equal(readRecord("nope"), undefined);
});

test("rolling routing answers parse a brief and an adaptive compaction choice", () => {
  const text = JSON.stringify({ brief: "Goal: migrate the parser\n\nTests: the old suite passes", model: 0, level: "low", compact: "target" });
  assert.equal(parseRoutingBrief(text), "Goal: migrate the parser\n\nTests: the old suite passes");
  assert.equal(parseCompactChoice(text), "target");
  assert.equal(parseCompactChoice('{"model":0,"level":"low"}'), "current");
  assert.equal(parseCompactChoice('{"model":0,"level":"low","compact":"elsewhere"}'), undefined);
  assert.equal(parseRoutingBrief('{"model":0,"level":"low"}'), undefined);
  assert.equal(parseRoutingBrief('{"brief":"tiny","model":0,"level":"low"}'), undefined);
});

test("sanitizeRoutingBrief preserves lines, drops controls and bounds the result", () => {
  assert.equal(sanitizeRoutingBrief("  Goal: keep this line  \r\nNext\tline\u0007  "), "Goal: keep this line\nNext\tline");
  assert.equal(sanitizeRoutingBrief("x".repeat(9000)).length, 8000);
});

test("the cost gate uses the smaller window, an absolute cap and an up-only model hop", () => {
  const options = { compactCostTokens: 50_000, compactCostWindow: 0.5 };
  assert.equal(compactCostThreshold(200_000, 300_000, options), 50_000);
  assert.equal(compactCostThreshold(80_000, 100_000, options), 40_000);
  assert.equal(compactCostThreshold(40_000, 200_000, options), 30_000);
  assert.equal(compactCostThreshold(0, 0, options), 50_000);
  assert.equal(needsCostCompaction(49_999, 0, 1, 200_000, 200_000, options), false);
  assert.equal(needsCostCompaction(50_000, 0, 1, 200_000, 200_000, options), true);
  assert.equal(needsCostCompaction(50_000, 1, 1, 200_000, 200_000, options), false, "a same-model effort change is not a model hop");
  assert.equal(needsCostCompaction(50_000, 1, 0, 200_000, 200_000, options), false, "a downswitch needs no cost compaction");
});

test("formatContext preserves the late task and tool output but not inline base64", () => {
  const lateTask = `Implement the transactional outbox. ${"Detail. ".repeat(350)}END_OF_LATE_TASK`;
  const toolOutput = `tool-start ${"result ".repeat(400)} END_OF_TOOL_OUTPUT`;
  const messages: ContextMessage[] = [
    { id: "m1", type: "user", text: "Hello", time: { created: 1 } },
    {
      id: "m2",
      type: "assistant",
      agent: "build",
      model: { providerID: "test", id: "tiny", variant: "low" },
      time: { created: 2 },
      content: [{ type: "tool", id: "call1", name: "read", time: { created: 3 }, state: { status: "completed", input: { path: "a.ts" }, content: [{ type: "text", text: toolOutput }] } }],
    },
    {
      id: "m3",
      type: "user",
      text: lateTask,
      time: { created: 4 },
      files: [{ data: "DO_NOT_SEND_BASE64", mime: "image/png", source: { type: "inline" }, name: "requirements.png" }],
    },
    {
      id: "m4",
      type: "compaction",
      status: "completed",
      reason: "manual",
      summary: lateTask,
      native: { messages: [{ role: "user", content: "native replacement marker" }] },
      time: { created: 5 },
    },
  ];
  const text = formatContext(messages);
  assert.ok(text.indexOf("Hello") < text.indexOf("END_OF_LATE_TASK"), "message order survives");
  assert.match(text, /END_OF_TOOL_OUTPUT/);
  assert.match(text, /END_OF_LATE_TASK/);
  assert.match(text, /requirements\.png, image\/png/);
  assert.doesNotMatch(text, /DO_NOT_SEND_BASE64/);
  assert.match(text, /Provider-native replacement data \(JSON, not ordinary dialogue\)/);
  assert.match(text, /native replacement marker/);
  assert.equal(fingerprint(messages[0]), fingerprint(messages[0]));
  assert.notEqual(fingerprint(messages[0]), fingerprint(messages[2]));
});
