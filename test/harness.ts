// A test double of Plugin.Context: the domains the router uses, backed by plain maps. `setup()` runs against it
// unchanged. The single cast at the bottom exists because a real Context has a dozen more domains the router
// never touches.
import type { Plugin } from "@opencode/plugin";
import type { ContextMessage } from "../.opencode/plugins/autonomous-router/server.ts";
import { mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

export interface ModelSpec {
  id: string;
  providerID?: string;
  name?: string;
  input?: number;
  output?: number;
  variants?: readonly string[];
  tools?: boolean;
  status?: string;
  enabled?: boolean;
  context?: number;
  inputs?: readonly string[];
  released?: number;
}

export interface SessionSpec {
  id: string;
  parentID?: string;
  fork?: { sessionID: string; boundary: string };
  agent?: string;
  model?: { providerID: string; id: string; variant?: string };
  busy?: number;
  idle?: number;
  outcome?: string;
}

export interface GenerateCall {
  prompt: string;
  model: { providerID: string; id: string; variant?: string } | undefined;
  aborted: boolean;
}

export function catalogModel(spec: ModelSpec): Record<string, unknown> {
  return {
    id: spec.id,
    modelID: spec.id,
    providerID: spec.providerID ?? "test",
    name: spec.name ?? spec.id,
    type: "chat",
    enabled: spec.enabled ?? true,
    status: spec.status ?? "active",
    capabilities: { tools: spec.tools ?? true, input: spec.inputs ?? ["text"], output: ["text"] },
    variants: (spec.variants ?? []).map((id) => ({ id })),
    cost: [{ input: spec.input ?? 0, output: spec.output ?? 0, cache: { read: 0, write: 0 } }],
    limit: { context: spec.context ?? 200_000, output: 32_000 },
    time: { released: spec.released ?? 0 },
  };
}

interface HarnessConfig {
  models?: readonly ModelSpec[];
  agents?: ReadonlyArray<{ id: string; model?: { providerID: string; id: string; variant?: string } }>;
  skills?: ReadonlyArray<{ id: string; description?: string }>;
  options?: Record<string, unknown>;
  directory?: string;
  generate?: (input: { prompt: string; model?: { providerID: string; id: string; variant?: string } }, options?: { signal?: AbortSignal }) => Promise<string>;
}

/** What an rpc handler of the plugin answers: always a text, sometimes the picker's or menu's extras. */
export interface RpcReply {
  text: string;
  switched?: boolean;
  ok?: boolean;
  current?: string;
  paused?: boolean;
  active?: ModelRowReply[];
  inactive?: ModelRowReply[];
  customized?: boolean;
  choices?: Array<{ ref: string; label: string }>;
}

/** One model of the manager's columns: the model and the facts of the line about it. */
export interface ModelRowReply {
  ref: string;
  name: string;
  provider: string;
  price: string;
  context: number;
  efforts: string[];
  cooling?: number;
  note?: string;
}

export interface Harness {
  directory: string;
  sessions: Map<string, Record<string, unknown>>;
  storage: Map<string, unknown>;
  sessionHooks: Map<string, Array<(event: never) => Promise<void> | void>>;
  contexts: Map<string, ContextMessage[]>;
  contextCalls: string[];
  contextGate?: Promise<void>;
  routeWriteGate?: Promise<void>;
  routeWriteGateApplied?: string;
  releaseWriteGate?: Promise<void>;
  releaseWriteStarted: boolean;
  failNextContext: boolean;
  failNextCompact: boolean;
  failNextModelList: boolean;
  toolHooks: Map<string, Array<(event: never) => Promise<void> | void>>;
  tools: Map<string, { execute: (input: Record<string, string>, context: { sessionID: string }) => Promise<Record<string, unknown>> }>;
  /** The rpc definitions the plugin registered, by id, with their handlers. */
  rpcs: Map<string, { definition: { id: string }; handlers: Record<string, (input: Record<string, unknown>) => Promise<RpcReply>> }>;
  /** Every rpc event the plugin emitted, in order. */
  rpcEmitted: Array<{ id: string; name: string; data: Record<string, unknown> }>;
  switched: Array<{ sessionID: string; model: { providerID: string; id: string; variant?: string } }>;
  /** Shared order of host model switches and compaction queue calls. */
  operations: Array<{ type: "switch" | "compact"; sessionID: string }>;
  /** Every `session.compact` call, in order. */
  compacted: Array<{ sessionID: string; delivery?: string }>;
  generateCalls: GenerateCall[];
  modelReads: number;
  events: Array<{ type: string; data: Record<string, unknown> }>;
  models: ModelSpec[];
  /** When set, the next `storage.set` rejects once, like a locked database would. */
  failNextSet: boolean;
  addSession(spec: SessionSpec): Record<string, unknown>;
  setContext(sessionID: string, messages: readonly ContextMessage[]): void;
  ctx(): Plugin.Context;
  firePrompt(sessionID: string, text: string, files?: ReadonlyArray<{ uri: string; name?: string }>, skills?: ReadonlyArray<{ id: string }>): Promise<void>;
  fireContext(sessionID: string, messages: unknown, system?: Array<{ type: "text"; text: string }>, tools?: Record<string, unknown>): Promise<void>;
  fireExecuteAfter(event: { tool: string; sessionID: string; status: "completed" | "error"; result?: unknown; input?: unknown }): Promise<void>;
  callTool(name: string, input: Record<string, string>, sessionID: string): Promise<string>;
  emit(type: string, data: Record<string, unknown>): void;
  /** Lets the plugin's event loop finish the work an emit started: its awaits are all microtasks. */
  settle(): Promise<void>;
}

export async function makeHarness(config: HarnessConfig = {}): Promise<Harness> {
  const directory = config.directory ?? (await mkdtemp(path.join(tmpdir(), "ar-test-")));
  const sessions = new Map<string, Record<string, unknown>>();
  const storage = new Map<string, unknown>();
  const sessionHooks = new Map<string, Array<(event: never) => Promise<void> | void>>();
  const contexts = new Map<string, ContextMessage[]>();
  const contextCalls: string[] = [];
  let messageSequence = 0;
  const toolHooks = new Map<string, Array<(event: never) => Promise<void> | void>>();
  const tools = new Map<string, { execute: (input: Record<string, string>, context: { sessionID: string }) => Promise<Record<string, unknown>> }>();
  const rpcs: Harness["rpcs"] = new Map();
  const rpcEmitted: Harness["rpcEmitted"] = [];
  const switched: Array<{ sessionID: string; model: { providerID: string; id: string; variant?: string } }> = [];
  const operations: Array<{ type: "switch" | "compact"; sessionID: string }> = [];
  const compacted: Array<{ sessionID: string; delivery?: string }> = [];
  const generateCalls: GenerateCall[] = [];
  const events: Array<{ type: string; data: Record<string, unknown> }> = [];
  let waiting: (() => void) | undefined;
  const wake = () => {
    const call = waiting;
    waiting = undefined;
    call?.();
  };
  const models = [...(config.models ?? [])];

  const harness: Harness = {
    directory,
    sessions,
    storage,
    sessionHooks,
    contexts,
    contextCalls,
    failNextContext: false,
    failNextCompact: false,
    failNextModelList: false,
    toolHooks,
    tools,
    rpcs,
    rpcEmitted,
    switched,
    operations,
    compacted,
    generateCalls,
    modelReads: 0,
    events,
    models,
    failNextSet: false,
    releaseWriteStarted: false,
    addSession(spec) {
      const info: Record<string, unknown> = {
        id: spec.id,
        projectID: "project",
        location: { directory },
        ...(spec.parentID === undefined ? {} : { parentID: spec.parentID }),
        ...(spec.fork === undefined ? {} : { fork: spec.fork }),
        ...(spec.agent === undefined ? {} : { agent: spec.agent }),
        ...(spec.model === undefined ? {} : { model: spec.model }),
        cost: 0,
        tokens: { input: 0, output: 0, reasoning: 0, cache: { read: 0, write: 0 } },
        ...(spec.outcome === undefined ? {} : { outcome: spec.outcome }),
        time: { created: 1, updated: 1, ...(spec.busy === undefined ? {} : { busy: spec.busy }), ...(spec.idle === undefined ? {} : { idle: spec.idle }) },
      };
      sessions.set(spec.id, info);
      return info;
    },
    setContext(sessionID, messages) {
      contexts.set(sessionID, [...messages]);
    },
    ctx() {
      const ctx: Record<string, unknown> = {
        app: { name: "test", version: "0.0.0", channel: "latest" },
        location: { directory },
        options: config.options ?? {},
        agent: {
          list: async () => ({ location: { directory }, data: config.agents ?? [] }),
        },
        skill: {
          list: async () => ({ location: { directory }, data: config.skills ?? [] }),
        },
        model: {
          list: async () => {
            harness.modelReads += 1;
            if (harness.failNextModelList) {
              harness.failNextModelList = false;
              throw new Error("catalog unavailable");
            }
            return { location: { directory }, data: models.map(catalogModel) };
          },
        },
        session: {
          get: async ({ sessionID }: { sessionID: string }) => sessions.get(sessionID),
          switchModel: async ({ sessionID, model }: { sessionID: string; model: { providerID: string; id: string; variant?: string } }) => {
            switched.push({ sessionID, model });
            operations.push({ type: "switch", sessionID });
            const info = sessions.get(sessionID);
            if (info) info.model = model;
          },
          context: async ({ sessionID }: { sessionID: string }) => {
            contextCalls.push(sessionID);
            if (harness.failNextContext) {
              harness.failNextContext = false;
              throw new Error("context unavailable");
            }
            await harness.contextGate;
            return [...(contexts.get(sessionID) ?? [])];
          },
          compact: async ({ sessionID, delivery }: { sessionID: string; delivery?: string }) => {
            compacted.push({ sessionID, ...(delivery === undefined ? {} : { delivery }) });
            operations.push({ type: "compact", sessionID });
            if (harness.failNextCompact) {
              harness.failNextCompact = false;
              throw new Error("compaction queue unavailable");
            }
            return { id: `c${compacted.length}` };
          },
          hook: async (name: string, callback: (event: never) => Promise<void> | void) => {
            const list = sessionHooks.get(name) ?? [];
            list.push(callback);
            sessionHooks.set(name, list);
            return { dispose: async () => undefined };
          },
        },
        storage: {
          get: async (key: string) => storage.get(key),
          set: async (key: string, value: unknown) => {
            if (harness.failNextSet) {
              harness.failNextSet = false;
              throw new Error("database is locked");
            }
            if (key.startsWith("released:") && harness.releaseWriteGate) {
              harness.releaseWriteStarted = true;
              await harness.releaseWriteGate;
            }
            const applied = typeof value === "object" && value !== null && "applied" in value ? value.applied : undefined;
            if (key.startsWith("route:") && applied !== undefined && applied === harness.routeWriteGateApplied) await harness.routeWriteGate;
            storage.set(key, value);
          },
          remove: async (key: string) => {
            storage.delete(key);
          },
          scan: async (input: { prefix: string; after?: string; limit?: number }) => {
            const limit = input.limit ?? 100;
            const keys = [...storage.keys()].sort().filter((key) => key.startsWith(input.prefix) && (input.after === undefined || key > input.after));
            const page = keys.slice(0, limit);
            return { entries: page.map((key) => ({ key, value: storage.get(key) })), ...(keys.length > page.length ? { next: page.at(-1) } : {}) };
          },
        },
        event: {
          subscribe: (subscribe: { signal: AbortSignal }) => ({
            // The cursor lives as long as the subscription: an event that arrives while the consumer is busy
            // waits for it, like a real stream does.
            [Symbol.asyncIterator]: () => {
              subscribe.signal.addEventListener("abort", wake, { once: true });
              let cursor = 0;
              return {
                next: async (): Promise<IteratorResult<{ type: string; data: Record<string, unknown> }>> => {
                  for (;;) {
                    if (subscribe.signal.aborted) return { value: undefined, done: true };
                    if (cursor < events.length) return { value: events[cursor++] as { type: string; data: Record<string, unknown> }, done: false };
                    await new Promise<void>((resolve) => {
                      waiting = resolve;
                    });
                  }
                },
              };
            },
          }),
        },
        tool: {
          transform: async (callback: (editor: unknown) => void) => {
            callback({
              add: (tool: { name: string; execute: (input: Record<string, string>, context: { sessionID: string }) => Promise<Record<string, unknown>> }) => {
                tools.set(tool.name, tool);
              },
              list: () => [],
              get: () => undefined,
              update: () => undefined,
              remove: () => undefined,
              namespace: () => undefined,
            });
            return { dispose: async () => undefined };
          },
          hook: async (name: string, callback: (event: never) => Promise<void> | void) => {
            const list = toolHooks.get(name) ?? [];
            list.push(callback);
            toolHooks.set(name, list);
            return { dispose: async () => undefined };
          },
        },
        rpc: {
          register: async (definition: { id: string }, handlers: Record<string, (input: Record<string, unknown>) => Promise<RpcReply>>) => {
            rpcs.set(definition.id, { definition, handlers });
            return {
              dispose: async () => void rpcs.delete(definition.id),
              events: {
                emit: async (name: string, data: Record<string, unknown>) => {
                  rpcEmitted.push({ id: definition.id, name, data });
                },
              },
            };
          },
        },
        experimental: {
          generate: {
            text: async (
              input: { prompt: string; model?: { providerID: string; id: string; variant?: string } },
              options?: { signal?: AbortSignal },
            ) => {
              const call: GenerateCall = { prompt: input.prompt, model: input.model, aborted: false };
              generateCalls.push(call);
              const signal = options?.signal;
              if (signal?.aborted) call.aborted = true;
              signal?.addEventListener("abort", () => (call.aborted = true), { once: true });
              const text = config.generate
                ? await config.generate(input, options)
                : await Promise.resolve('{"tier":"fast","level":"low"}');
              if (signal?.aborted) throw new Error("All fibers interrupted without error");
              return { text };
            },
          },
        },
      };
      return ctx as unknown as Plugin.Context;
    },
    async firePrompt(sessionID, text, files, skills) {
      const id = `m${++messageSequence}`;
      const stored: ContextMessage = { id, type: "user", text, time: { created: messageSequence } };
      contexts.set(sessionID, [...(contexts.get(sessionID) ?? []), stored]);
      const hooks = sessionHooks.get("prompt") ?? [];
      for (const hook of hooks) await hook({ sessionID, messageID: id, prompt: { text, files, skills }, delivery: "queue" } as never);
      wake();
    },
    async fireContext(sessionID, messages, system = [], tools = {}) {
      const info = sessions.get(sessionID);
      if (info) info.agent = "build";
      const hooks = sessionHooks.get("context") ?? [];
      for (const hook of hooks) {
        await hook({ sessionID, agent: "build", model: { providerID: "test", id: "tiny" }, messages, tools, system } as never);
      }
    },
    async fireExecuteAfter(event) {      const hooks = toolHooks.get("execute.after") ?? [];
      for (const hook of hooks) {
        await hook({
          tool: event.tool,
          sessionID: event.sessionID,
          messageID: "m1",
          agent: "build",
          id: "call1",
          codemode: false,
          ...(event.result === undefined ? {} : { result: event.result }),
          ...(event.input === undefined ? {} : { input: event.input }),
          status: event.status,
          ...(event.status === "error" ? { error: { message: "boom" } } : {}),
        } as never);
      }
    },
    async callTool(name, input, sessionID) {
      const tool = tools.get(name);
      if (!tool) throw new Error(`tool ${name} is not registered`);
      const result = await tool.execute(input, { sessionID });
      return typeof result.content === "string" ? result.content : JSON.stringify(result.content);
    },
    emit(type, data) {
      events.push({ type, data });
      wake();
    },
    async settle() {
      for (let round = 0; round < 8; round += 1) await new Promise<void>((resolve) => setImmediate(resolve));
    },
  };
  return harness;
}
