// Integration tests: the whole plugin runs against the fake Context from harness.ts.
import test from "node:test";
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import plugin, { type ContextMessage } from "../.opencode/plugins/autonomous-router/server.ts";
import { makeHarness, type Harness, type ModelSpec } from "./harness.ts";

const MODELS: readonly ModelSpec[] = [
  { id: "tiny", input: 0.1, output: 0.5, variants: ["low", "medium", "high"] },
  { id: "mid", input: 2, output: 10, variants: ["low", "high", "max"] },
  { id: "big", input: 5, output: 25, variants: ["minimal", "low", "medium", "high", "xhigh", "max"] },
  { id: "free", input: 0, output: 0, variants: ["low", "high"] },
  { id: "notools", input: 0.5, output: 0.5, tools: false },
  { id: "gone", input: 1, output: 1, status: "deprecated" },
];

const DEFAULT_GENERATE = '{"model":0,"level":"low"}';

// The handoff pair: the stronger neighbor's window is the narrower one, so a grown context blocks the step up.
const HANDOFF_MODELS: readonly ModelSpec[] = [
  { id: "wide", input: 1, output: 2, variants: ["low", "high"], context: 200_000 },
  { id: "narrow", input: 5, output: 25, variants: ["low", "high"], context: 20_000 },
];

const storedUser = (id: string, text: string, created = 1): ContextMessage => ({ id, type: "user", text, time: { created } });
const heavyContext = (marker = "HEAVY_CONTEXT") => storedUser("heavy", `${"x".repeat(150_000)} ${marker}`);

// The ranking answer echoes the ids the prompt listed: the test stays honest about the permutation shape
// and keeps the price order, so the old place numbers stay readable.
const echoRanking = (prompt: string): string =>
  JSON.stringify({ order: [...prompt.matchAll(/^- .* \(([^)]+)\), /gm)].map((match) => match[1]) });

const defaultGenerate = (input: { prompt: string }): Promise<string> =>
  input.prompt.includes("Order these coding models") ? Promise.resolve(echoRanking(input.prompt)) : Promise.resolve(DEFAULT_GENERATE);

// A responder for the scripted tests: the ranking is answered on sight, the rest runs down the script.
const scripted = (...answers: readonly string[]) => {
  let call = 0;
  return (input: { prompt: string }): Promise<string> =>
    Promise.resolve(input.prompt.includes("Order these coding models") ? echoRanking(input.prompt) : (answers[Math.min(call++, answers.length - 1)] ?? DEFAULT_GENERATE));
};

const rankingCalls = (harness: Harness): number => harness.generateCalls.filter((call) => call.prompt.includes("Order these coding models")).length;

const callAuto = async (harness: Harness, sessionID: string) => {
  const handlers = harness.rpcs.get("autonomous-router")?.handlers;
  assert.ok(handlers);
  return handlers.auto({ sessionID });
};

const deferredGate = () => {
  let release: (() => void) | undefined;
  const promise = new Promise<void>((resolve) => {
    release = () => resolve();
  });
  return { promise, open: () => release?.() };
};

async function world(config: Parameters<typeof makeHarness>[0] = {}): Promise<{ harness: Harness; cleanup: () => Promise<void> }> {
  const harness = await makeHarness({ models: MODELS, generate: config.generate ?? defaultGenerate, ...config });
  const finish = await plugin.setup(harness.ctx());
  // setup may return nothing; the wrapper keeps the test type simple and tolerates a second call.
  const cleanup = async () => {
    if (finish) await finish();
  };
  return { harness, cleanup };
}

async function writeProjectOptions(harness: Harness, value: Record<string, unknown> | string): Promise<void> {
  await mkdir(path.join(harness.directory, ".opencode"), { recursive: true });
  await writeFile(path.join(harness.directory, ".opencode", "autonomous-router.json"), typeof value === "string" ? value : JSON.stringify(value), "utf8");
}

function seedRecord(harness: Harness, sessionID: string, patch: Record<string, unknown>): void {
  harness.storage.set(
    `memory:${sessionID}`,
    JSON.parse(
      JSON.stringify({
        sessionID,
        createdAt: 1,
        updatedAt: 1,
        start: "test/mid#high",
        final: "test/mid#high",
        turns: 1,
        steps: 2,
        escalations: 0,
        manual: false,
        outcome: "succeeded",
        cost: 1,
        inputTokens: 1,
        outputTokens: 1,
        reasoningTokens: 1,
        cacheReadTokens: 1,
        cacheWriteTokens: 1,
        ...patch,
      }),
    ),
  );
}

test("a fresh session is routed before its first step", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Add a column to the users table");
    assert.deepEqual(harness.switched, [{ sessionID: "s1", model: { providerID: "test", id: "tiny", variant: "low" } }]);
    assert.ok(harness.storage.get("route:s1"), "the route mark is stored");
    assert.equal(harness.generateCalls.length, 2, "the ranking, then the dispatcher");
    assert.match(harness.generateCalls[0]?.prompt ?? "", /Order these coding models/);
    assert.equal(harness.generateCalls[1]?.model?.id, "tiny", "the cheapest paid model dispatches");
  } finally {
    await cleanup();
  }
});

test("the dispatcher prompt carries the judgment rules", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Add a column to the users table");
    const prompt = harness.generateCalls[1]?.prompt ?? "";
    assert.match(prompt, /Judgment rules:/);
    assert.match(prompt, /Prefer the most economical place that can do this work well/);
    assert.match(prompt, /raise the level there before hopping to the next model/);
    assert.match(prompt, /level: low for mechanical edits, renames and short answers/);
    assert.match(prompt, /a place that failed similar work argues against it/);
  } finally {
    await cleanup();
  }
});

test("the ranking prompt reads a free price as a subscription, not weakness", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Add a column to the users table");
    const ranking = harness.generateCalls.find((call) => call.prompt.includes("Order these coding models"))?.prompt ?? "";
    assert.match(ranking, /a model priced free is a subscription or quota tariff, not a sign of weakness/);
  } finally {
    await cleanup();
  }
});

test("a non-active status rides the ranking prompt line", async () => {
  const { harness, cleanup } = await world({
    models: [
      { id: "stable", input: 1, output: 2, variants: ["low", "high"] },
      { id: "preview", input: 0, output: 0, variants: ["low", "high"], status: "beta" },
    ],
    options: { pool: ["test/stable", "test/preview"] },
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the typo");
    const ranking = harness.generateCalls.find((call) => call.prompt.includes("Order these coding models"))?.prompt ?? "";
    assert.match(ranking, /test\/preview\), free,.*status beta/);
    assert.doesNotMatch(ranking, /test\/stable\),.*status active/);
  } finally {
    await cleanup();
  }
});

test("the adjust_cognition description warns against premature escalation", async () => {
  const { harness, cleanup } = await world();
  try {
    const tool: unknown = harness.tools.get("adjust_cognition");
    assert.ok(typeof tool === "object" && tool !== null && "description" in tool && typeof tool.description === "string");
    assert.match(tool.description, /not yet a pattern/);
    assert.match(tool.description, /routine wrap-up/);
  } finally {
    await cleanup();
  }
});

test("the dispatcher can choose an exact max while its own calls use high", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":1,"level":"high","variant":"max"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Audit the parser for unsafe inputs");
    assert.deepEqual(harness.switched, [{ sessionID: "s1", model: { providerID: "test", id: "mid", variant: "max" } }]);
    assert.equal(harness.generateCalls.length, 2, "ranking and initial route");
    for (const call of harness.generateCalls) {
      assert.deepEqual(call.model, { providerID: "test", id: "tiny", variant: "high" }, "no auxiliary call inherits the provider default");
    }
    assert.match(harness.generateCalls[1]?.prompt ?? "", /optional exact id/);
    const mark = harness.storage.get("route:s1") as Record<string, unknown>;
    assert.equal(mark.applied, "test/mid#max");
    assert.equal(mark.level, "high");
  } finally {
    await cleanup();
  }
});

test("an invalid exact variant is off-schema instead of being repaired", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":1,"level":"high","variant":"medium"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the parser");
    assert.deepEqual(harness.switched, [{ sessionID: "s1", model: { providerID: "test", id: "tiny", variant: "low" } }], "the neutral default decides");
  } finally {
    await cleanup();
  }
});

test("dispatcherLevel resolves on the actual model; a fixed dispatcher has no variant", async () => {
  const low = await world({
    models: [{ id: "mid", input: 2, output: 10, variants: ["low", "high", "max"] }],
    options: { ladder: ["test/mid"], dispatcher: "test/mid", dispatcherLevel: "low" },
    generate: () => Promise.resolve('{"model":0,"level":"low"}'),
  });
  try {
    low.harness.addSession({ id: "low" });
    await low.harness.firePrompt("low", "Read the log");
    assert.deepEqual(low.harness.generateCalls[0]?.model, { providerID: "test", id: "mid", variant: "low" });
    assert.deepEqual(low.harness.switched[0]?.model, { providerID: "test", id: "mid", variant: "low" });
  } finally {
    await low.cleanup();
  }
  const fixed = await world({
    models: [{ id: "fixed", input: 1, output: 2 }],
    options: { ladder: ["test/fixed"], dispatcher: "test/fixed" },
    generate: () => Promise.resolve('{"model":0,"level":"high"}'),
  });
  try {
    fixed.harness.addSession({ id: "fixed" });
    await fixed.harness.firePrompt("fixed", "Fix the bug");
    assert.deepEqual(fixed.harness.generateCalls[0]?.model, { providerID: "test", id: "fixed" }, "a fixed model has no variant to set");
    assert.deepEqual(fixed.harness.switched[0]?.model, { providerID: "test", id: "fixed" });
  } finally {
    await fixed.cleanup();
  }
});

test("the neutral default decides when the dispatcher answers off-schema", async () => {
  const { harness, cleanup } = await world({ generate: () => Promise.resolve("I would say fast is fine here") });
  try {
    harness.addSession({ id: "s1" });
    // A deep-sounding prompt on purpose: the text of the message is not read anywhere in the plugin.
    await harness.firePrompt("s1", "Исправь ошибку входа в модуль аутентификации");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
  } finally {
    await cleanup();
  }
});

test("a dispatcher that does not answer in time is cancelled and the default decides", async () => {
  const { harness, cleanup } = await world({
    generate: (_input, options) =>
      new Promise((_resolve, reject) => {
        options?.signal?.addEventListener("abort", () => reject(new Error("aborted")), { once: true });
      }),
    options: { dispatcherTimeoutMs: 200 },
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug in the payment module");
    assert.equal(harness.generateCalls[0]?.aborted, true, "the request was cancelled through its signal");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
  } finally {
    await cleanup();
  }
});

test("with the dispatcher off, the neutral default starts every session, whatever the text says", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "q1" });
    await harness.firePrompt("q1", "why does the parser fail on nested quotes?");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    harness.addSession({ id: "d1" });
    await harness.firePrompt("d1", "Спроектируй архитектуру миграции базы данных");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    assert.equal(harness.generateCalls.length, 0, "no dispatcher call when it is off");
  } finally {
    await cleanup();
  }
});

test("the configured fallback chooses the initial place and level when the dispatcher is off", async () => {
  const { harness, cleanup } = await world({
    options: { ladder: ["test/tiny", "test/mid"], llmDispatcher: false, fallbackPlace: 1, fallbackLevel: "high" },
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" });
    assert.equal(harness.generateCalls.length, 0);
  } finally {
    await cleanup();
  }
});

test("the configured fallback clamps to a shrunken ladder after an off-schema answer", async () => {
  const { harness, cleanup } = await world({
    options: { ladder: ["test/tiny", "test/mid"], fallbackPlace: 99, fallbackLevel: "high" },
    generate: () => Promise.resolve("not json"),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" });
  } finally {
    await cleanup();
  }
});

test("the configured fallback also decides after a dispatcher timeout", async () => {
  const { harness, cleanup } = await world({
    options: { ladder: ["test/tiny", "test/mid"], fallbackPlace: 1, fallbackLevel: "medium", dispatcherTimeoutMs: 200 },
    generate: (_input, options) =>
      new Promise((_resolve, reject) => {
        options?.signal?.addEventListener("abort", () => reject(new Error("aborted")), { once: true });
      }),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" }, "mid has no medium rung, so the nearest above decides");
  } finally {
    await cleanup();
  }
});

test("children, forks and sessions that already ran are not routed", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "child", parentID: "parent" });
    harness.addSession({ id: "fork", fork: { sessionID: "parent", boundary: "message" } });
    harness.addSession({ id: "ran", busy: 123 });
    for (const id of ["child", "fork", "ran"]) await harness.firePrompt(id, "Fix the bug");
    assert.deepEqual(harness.switched, []);
    assert.equal(harness.generateCalls.length, 0);
  } finally {
    await cleanup();
  }
});

test("an agent with a model of its own is left alone until explicit auto", async () => {
  const { harness, cleanup } = await world({ agents: [{ id: "plan", model: { providerID: "test", id: "big" } }] });
  try {
    harness.addSession({ id: "s1", agent: "plan", model: { providerID: "test", id: "big" } });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched, []);
    assert.equal(harness.storage.get("released:s1") !== undefined, true);
  } finally {
    await cleanup();
  }
});

test("every picker start is routed immediately and teaches no start key", async () => {
  const { harness, cleanup } = await world();
  try {
    for (const [id, model] of [
      ["s1", { providerID: "test", id: "mid", variant: "high" }],
      ["s2", { providerID: "test", id: "big" }],
      ["s3", { providerID: "test", id: "mid", variant: "low" }],
    ] as const) {
      harness.addSession({ id, model });
      await harness.firePrompt(id, "Fix the bug");
    }
    harness.addSession({ id: "headless" });
    await harness.firePrompt("headless", "Fix the bug");
    assert.equal(harness.switched.length, 4);
    for (const switched of harness.switched) assert.deepEqual(switched.model, { providerID: "test", id: "tiny", variant: "low" });
    assert.equal([...harness.storage.keys()].some((key) => key.startsWith("start:")), false);
  } finally {
    await cleanup();
  }
});

test("a removed explicitModel option does not disable initial routing", async () => {
  const { harness, cleanup } = await world({ options: { explicitModel: "keep" } });
  try {
    harness.addSession({ id: "s1", model: { providerID: "test", id: "big" } });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.switched.length, 1);
  } finally {
    await cleanup();
  }
});

test("a manual change stops the router and lands in the memory", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.switched.length, 1);
    const info = harness.sessions.get("s1") as { model?: { providerID: string; id: string; variant?: string } } | undefined;
    if (info) info.model = { providerID: "test", id: "big", variant: "high" };
    const reply = await harness.callTool("adjust_cognition", { direction: "up", reason: "tests keep failing" }, "s1");
    assert.match(reply, /changed by hand/);
    assert.equal(harness.storage.has("route:s1"), false, "the mark is gone");
    const record = harness.storage.get("memory:s1") as Record<string, unknown>;
    assert.equal(record.manual, true);
    await harness.firePrompt("s1", "Continue");
    assert.equal(harness.switched.length, 1, "the session is not routed again");
  } finally {
    await cleanup();
  }
});

test("auto adopts a manual release with its stored context and bypasses reroute:false", async () => {
  const models = MODELS.map((model) => ({ ...model, inputs: ["text", "image"] }));
  const { harness, cleanup } = await world({
    models,
    skills: [{ id: "commit-style", description: "Conventional commits helper" }],
    options: { reroute: false },
    generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Initial route");
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "mid", variant: "high" };
    await harness.firePrompt("s1", "Continue manually");
    assert.equal(harness.storage.has("released:s1"), true);
    harness.setContext("s1", [
      storedUser("u1", "Привет"),
      { id: "c1", type: "compaction", time: { created: 2 }, status: "completed", reason: "manual", summary: "The full compaction summary" },
      {
        id: "u2",
        type: "user",
        time: { created: 3 },
        text: "Implement the late streaming task",
        files: [{ data: "aGVsbG8=", mime: "image/png", source: { type: "inline" }, name: "diagram.png" }],
        skills: [{ id: "commit-style", name: "Commit style" }],
      },
    ]);
    const reply = await callAuto(harness, "s1");
    assert.equal(reply.switched, true);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.equal(harness.storage.has("route:s1"), true);
    assert.equal(harness.storage.has("released:s1"), false);
    const prompt = harness.generateCalls.at(-1)?.prompt ?? "";
    assert.match(prompt, /explicitly engaged automatic routing/);
    assert.match(prompt, /Implement the late streaming task/);
    assert.match(prompt, /Complete text of the latest compaction:\nThe full compaction summary/);
    assert.match(prompt, /Attachments so far: image/);
    assert.match(prompt, /Skills mentioned:\ncommit-style — Conventional commits helper/);
  } finally {
    await cleanup();
  }
});

test("auto stays engaged on the current model when the dispatcher fails", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":0,"level":"low"}', "not json") });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Initial route");
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "big", variant: "high" };
    await harness.firePrompt("s1", "Manual choice");
    const switches = harness.switched.length;
    const reply = await callAuto(harness, "s1");
    assert.equal(reply.switched, false);
    assert.equal(harness.switched.length, switches);
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/big#high");
    assert.equal(harness.storage.has("released:s1"), false);
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /This session is routed:.*test\/big#high/);
    info.model = { providerID: "test", id: "mid", variant: "high" };
    await harness.firePrompt("s1", "Manual again after auto");
    assert.equal(harness.storage.has("route:s1"), false);
    assert.equal(harness.storage.has("released:s1"), true, "a later manual choice wins again");
  } finally {
    await cleanup();
  }
});

test("auto adopts an off-ladder model without inventing an upswitch or cost compaction", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Initial route");
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "gone", variant: "high" };
    await harness.firePrompt("s1", "Manual off-ladder choice");
    harness.setContext("s1", [heavyContext()]);
    await callAuto(harness, "s1");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.equal(harness.compacted.length, 0, "an unknown source place is not a proven upward hop");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).escalations, 0);
  } finally {
    await cleanup();
  }
});

test("a failed off-ladder auto leaves an engaged baseline that adjust_cognition cannot step", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":0,"level":"low"}', "off schema") });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Initial route");
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "gone" };
    await harness.firePrompt("s1", "Manual off-ladder choice");
    await callAuto(harness, "s1");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).index, -1);
    const reply = await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1");
    assert.match(reply, /Use \/router auto/);
    assert.equal(harness.storage.has("route:s1"), true);
  } finally {
    await cleanup();
  }
});

test("auto overrides only the current pinned agent", async () => {
  const agents = [
    { id: "plan", model: { providerID: "test", id: "big" } },
    { id: "reviewer", model: { providerID: "test", id: "big" } },
  ];
  const { harness, cleanup } = await world({ agents, generate: scripted('{"model":0,"level":"low"}') });
  try {
    harness.addSession({ id: "s1", agent: "plan", model: { providerID: "test", id: "big" } });
    await harness.firePrompt("s1", "Plan the work");
    assert.equal(harness.switched.length, 0);
    await callAuto(harness, "s1");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.agent = "reviewer";
    harness.emit("session.agent.selected", { sessionID: "s1", agent: "reviewer", previous: "plan" });
    await harness.settle();
    assert.equal(harness.storage.has("route:s1"), false);
    assert.equal(harness.storage.has("released:s1"), true);
    assert.equal(harness.switched.length, 1, "the next pinned agent is not overridden");
  } finally {
    await cleanup();
  }
});

test("auto refuses paused, observed and child sessions without reading or calling anything", async () => {
  const paused = await world();
  try {
    paused.harness.addSession({ id: "s1", model: { providerID: "test", id: "big" } });
    await paused.harness.rpcs.get("autonomous-router")?.handlers.pause({});
    const refusal = await callAuto(paused.harness, "s1");
    assert.equal(refusal.ok, false);
    assert.match(refusal.text, /paused/);
    assert.equal(paused.harness.generateCalls.length, 0);
    assert.equal(paused.harness.contextCalls.length, 0);
  } finally {
    await paused.cleanup();
  }
  const observed = await world({ options: { observe: true } });
  try {
    observed.harness.addSession({ id: "s1", model: { providerID: "test", id: "big" } });
    assert.match((await callAuto(observed.harness, "s1")).text, /Observation mode/);
    assert.equal(observed.harness.generateCalls.length, 0);
    assert.equal(observed.harness.contextCalls.length, 0);
  } finally {
    await observed.cleanup();
  }
  const children = await world();
  try {
    children.harness.addSession({ id: "child", parentID: "parent", model: { providerID: "test", id: "big" } });
    assert.match((await callAuto(children.harness, "child")).text, /routeChildren is false/);
    assert.equal(children.harness.generateCalls.length, 0);
    assert.equal(children.harness.contextCalls.length, 0);
  } finally {
    await children.cleanup();
  }
});

test("auto engages without a dispatcher call when llmDispatcher is off", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Initial route");
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "big", variant: "high" };
    await harness.firePrompt("s1", "Manual choice");
    const reply = await callAuto(harness, "s1");
    assert.match(reply.text, /dispatcher is off/);
    assert.equal(harness.generateCalls.length, 0);
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/big#high");
  } finally {
    await cleanup();
  }
});

test("repeated auto calls share one in-flight dispatcher request", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    generate: (input) => input.prompt.includes("explicitly engaged automatic routing") ? gate.promise.then(() => '{"model":2,"level":"high"}') : defaultGenerate(input),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Initial route");
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "mid", variant: "high" };
    await harness.firePrompt("s1", "Manual choice");
    const first = callAuto(harness, "s1");
    const second = callAuto(harness, "s1");
    const autoCalls = () => harness.generateCalls.filter((call) => call.prompt.includes("explicitly engaged automatic routing")).length;
    for (let attempt = 0; attempt < 20 && autoCalls() === 0; attempt += 1) await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(autoCalls(), 1);
    gate.open();
    const [left, right] = await Promise.all([first, second]);
    assert.deepEqual(left, right);
    assert.equal(autoCalls(), 1);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
  } finally {
    await cleanup();
  }
});

test("auto waits for a pending initial route instead of being overwritten by it", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    generate: (input) => {
      if (input.prompt.includes("first message of a coding session")) return gate.promise.then(() => '{"model":0,"level":"low"}');
      if (input.prompt.includes("explicitly engaged automatic routing")) return Promise.resolve('{"model":2,"level":"high"}');
      return defaultGenerate(input);
    },
  });
  try {
    harness.addSession({ id: "s1", model: { providerID: "test", id: "mid", variant: "high" } });
    const initial = harness.firePrompt("s1", "Start while the user asks for auto");
    for (let attempt = 0; attempt < 20 && !harness.generateCalls.some((call) => call.prompt.includes("first message of a coding session")); attempt += 1) {
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
    const automatic = callAuto(harness, "s1");
    gate.open();
    await Promise.all([initial, automatic]);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/big#high");
    assert.equal(harness.generateCalls.filter((call) => call.prompt.includes("explicitly engaged automatic routing")).length, 1);
  } finally {
    await cleanup();
  }
});

test("auto routes immediately on an idle session but waits for a genuinely active execution", async () => {
  const options = { ladder: ["test/tiny", "test/big"], dispatcher: "test/tiny" };
  const idle = await world({ options });
  try {
    idle.harness.addSession({ id: "s1", model: { providerID: "test", id: "big", variant: "high" }, busy: 1, idle: 2, outcome: "succeeded" });
    const reply = await callAuto(idle.harness, "s1");
    assert.equal(reply.ok, true);
    assert.equal(reply.switched, true);
    assert.deepEqual(idle.harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    assert.equal(idle.harness.generateCalls.filter((call) => call.prompt.includes("explicitly engaged automatic routing")).length, 1);
  } finally {
    await idle.cleanup();
  }
  const active = await world({ options });
  try {
    active.harness.addSession({ id: "s1", model: { providerID: "test", id: "big", variant: "high" }, busy: 2, idle: 1 });
    const reply = await callAuto(active.harness, "s1");
    assert.equal(reply.ok, true);
    assert.match(reply.text, /current execution/);
    assert.equal(active.harness.generateCalls.filter((call) => call.prompt.includes("explicitly engaged automatic routing")).length, 0);
    active.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await active.harness.settle();
    assert.deepEqual(active.harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
  } finally {
    await active.cleanup();
  }
});

test("a pinned agent selected during the initial dispatcher call wins the commit", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    agents: [{ id: "build" }, { id: "reviewer", model: { providerID: "test", id: "big" } }],
    generate: (input) => input.prompt.includes("first message of a coding session") ? gate.promise.then(() => '{"model":0,"level":"low"}') : defaultGenerate(input),
  });
  try {
    harness.addSession({ id: "s1", agent: "build", model: { providerID: "test", id: "big" } });
    const initial = harness.firePrompt("s1", "Start before the agent changes");
    for (let attempt = 0; attempt < 20 && !harness.generateCalls.some((call) => call.prompt.includes("first message of a coding session")); attempt += 1) {
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.agent = "reviewer";
    harness.emit("session.agent.selected", { sessionID: "s1", agent: "reviewer", previous: "build" });
    gate.open();
    await initial;
    assert.equal(harness.switched.length, 0);
    assert.equal(harness.storage.has("released:s1"), true);
  } finally {
    await cleanup();
  }
});

test("a delayed forget cannot remove a newer auto adoption", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  const gate = deferredGate();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Initial route");
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "big", variant: "high" };
    harness.releaseWriteGate = gate.promise;
    const releasing = harness.firePrompt("s1", "Manual choice with a slow release write");
    for (let attempt = 0; attempt < 20 && !harness.releaseWriteStarted; attempt += 1) await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(harness.releaseWriteStarted, true);
    const adopted = callAuto(harness, "s1");
    const reply = await adopted;
    assert.equal(reply.ok, true);
    gate.open();
    await releasing;
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/big#high");
    assert.equal(harness.storage.has("released:s1"), false, "the stale release write is removed");
  } finally {
    gate.open();
    await cleanup();
  }
});

test("auto persists adopted media without a dispatcher and revalidates a model returning to the ladder", async () => {
  const models = MODELS.map((model) => ({ ...model, inputs: model.id === "tiny" ? ["text", "image"] : ["text"] }));
  const { harness, cleanup } = await world({ models, options: { llmDispatcher: false, ladder: ["test/tiny", "test/mid", "test/big", "test/gone"] } });
  try {
    harness.addSession({ id: "s1", model: { providerID: "test", id: "gone", variant: "high" }, busy: 1, idle: 2, outcome: "succeeded" });
    harness.setContext("s1", [
      {
        id: "u1",
        type: "user",
        time: { created: 1 },
        text: "Read the historical diagram",
        files: [{ data: "aGVsbG8=", mime: "image/png", source: { type: "inline" }, name: "diagram.png" }],
      },
    ]);
    const reply = await callAuto(harness, "s1");
    assert.equal(reply.ok, true);
    const adopted = harness.storage.get("route:s1") as Record<string, unknown>;
    assert.deepEqual(adopted.media, ["image"]);
    assert.equal(adopted.lastMessage, "Read the historical diagram");
    const gone = harness.models.find((model) => model.id === "gone");
    assert.ok(gone);
    gone.status = "active";
    await harness.firePrompt("s1", "The model returned without its required media input");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "high" });
  } finally {
    await cleanup();
  }
});

test("release tombstones are pruned independently at exactly 500", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    for (let index = 0; index <= 500; index += 1) {
      harness.storage.set(`released:r${index}`, { schema: 1, releasedAt: index, generation: 0 });
    }
    harness.addSession({ id: "s1", model: { providerID: "test", id: "big" }, busy: 1, idle: 2, outcome: "succeeded" });
    await callAuto(harness, "s1");
    const keys = [...harness.storage.keys()].filter((key) => key.startsWith("released:"));
    assert.equal(keys.length, 500);
    assert.equal(harness.storage.has("released:r0"), false, "only the oldest mark was dropped");
    assert.equal(harness.storage.has("released:r500"), true);
  } finally {
    await cleanup();
  }
});

test("a newer manual release wins while auto waits for session.context", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  const gate = deferredGate();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Initial route");
    harness.contextGate = gate.promise;
    const automatic = callAuto(harness, "s1");
    for (let attempt = 0; attempt < 20 && harness.contextCalls.length === 0; attempt += 1) await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(harness.contextCalls.length, 1);
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "big", variant: "high" };
    await harness.firePrompt("s1", "A newer manual release");
    gate.open();
    const reply = await automatic;
    assert.equal(reply.ok, false);
    assert.equal(harness.storage.has("route:s1"), false);
    assert.equal(harness.storage.has("released:s1"), true);
  } finally {
    gate.open();
    await cleanup();
  }
});

test("an unpinned agent selected during the initial dispatcher call gets a fresh route", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    agents: [{ id: "build" }, { id: "reviewer" }],
    generate: (input) => input.prompt.includes("first message of a coding session") ? gate.promise.then(() => '{"model":0,"level":"low"}') : defaultGenerate(input),
  });
  try {
    harness.addSession({ id: "s1", agent: "build", model: { providerID: "test", id: "big" } });
    const initial = harness.firePrompt("s1", "Start before the ordinary agent changes");
    for (let attempt = 0; attempt < 20 && !harness.generateCalls.some((call) => call.prompt.includes("first message of a coding session")); attempt += 1) {
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.agent = "reviewer";
    harness.emit("session.agent.selected", { sessionID: "s1", agent: "reviewer", previous: "build" });
    gate.open();
    await initial;
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    assert.equal(harness.storage.has("route:s1"), true);
    assert.equal(harness.storage.has("released:s1"), false);
    assert.equal(harness.generateCalls.filter((call) => call.prompt.includes("first message of a coding session")).length, 2);
  } finally {
    await cleanup();
  }
});

test("an A→B→A agent bounce between stale commit and retry still routes", async () => {
  const gate = deferredGate();
  const harness = await makeHarness({
    models: MODELS,
    agents: [{ id: "build" }, { id: "reviewer" }],
    generate: (input) => input.prompt.includes("first message of a coding session") ? gate.promise.then(() => '{"model":0,"level":"low"}') : defaultGenerate(input),
  });
  const ctx = harness.ctx();
  const get = ctx.session.get;
  let bounce = false;
  ctx.session.get = async (input) => {
    const info = await get(input);
    if (bounce && info?.agent === "reviewer") {
      bounce = false;
      info.agent = "build";
      return { ...info, agent: "reviewer" };
    }
    return info;
  };
  const finish = await plugin.setup(ctx);
  try {
    harness.addSession({ id: "s1", agent: "build", model: { providerID: "test", id: "big" } });
    const initial = harness.firePrompt("s1", "Start before the agent bounce");
    for (let attempt = 0; attempt < 20 && !harness.generateCalls.some((call) => call.prompt.includes("first message of a coding session")); attempt += 1) {
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.agent = "reviewer";
    bounce = true;
    gate.open();
    await initial;
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    assert.equal(harness.generateCalls.filter((call) => call.prompt.includes("first message of a coding session")).length, 2);
  } finally {
    gate.open();
    if (finish) await finish();
  }
});

test("auto does not publish a restored state after an external release", async () => {
  const harness = await makeHarness({ models: MODELS, options: { llmDispatcher: false } });
  const firstFinish = await plugin.setup(harness.ctx());
  harness.addSession({ id: "s1" });
  await harness.firePrompt("s1", "Initial route");
  if (firstFinish) await firstFinish();
  const gate = deferredGate();
  const baseCtx = harness.ctx();
  const storage = baseCtx.storage;
  let capture = false;
  let reads = 0;
  const ctx = {
    ...baseCtx,
    storage: {
      ...storage,
      get: async (key: Parameters<typeof storage.get>[0]) => {
        const value = await storage.get(key);
        if (capture && (key === "route:s1" || key === "released:s1")) {
          reads += 1;
          await gate.promise;
        }
        return value;
      },
    },
  };
  const finish = await plugin.setup(ctx);
  try {
    capture = true;
    const automatic = callAuto(harness, "s1");
    for (let attempt = 0; attempt < 20 && reads < 2; attempt += 1) await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(reads, 2);
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "big", variant: "high" };
    harness.storage.delete("route:s1");
    harness.storage.set("released:s1", { schema: 1, releasedAt: Date.now() + 1000, generation: 99 });
    gate.open();
    capture = false;
    const reply = await automatic;
    assert.equal(reply.ok, false);
    assert.equal(harness.storage.has("route:s1"), false);
    assert.equal(harness.storage.has("released:s1"), true);
  } finally {
    gate.open();
    if (finish) await finish();
  }
});

test("adjust_cognition goes down the scale too", async () => {
  const { harness, cleanup } = await world({ options: { cooldownMs: 0 }, generate: scripted('{"model":2,"level":"high"}') });
  try {
    // The dispatcher starts the session at the top of the ladder, so there is room below.
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Refactor the architecture");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.match(await harness.callTool("adjust_cognition", { direction: "down", reason: "only renames left" }, "s1"), /Switched/);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "medium" });
    await harness.callTool("adjust_cognition", { direction: "down", reason: "formatting" }, "s1");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "low" });
  } finally {
    await cleanup();
  }
});

test("the cooldown and the switch limit speak up instead of switching", async () => {
  const { harness, cleanup } = await world({ options: { cooldownMs: 60_000 } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1"), /Switched/);
    // The cooldown runs between switches, not from the first routing.
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1"), /Cooldown/);
  } finally {
    await cleanup();
  }
  const strict = await world({ options: { cooldownMs: 0, maxSwitchesPerTurn: 1 } });
  try {
    strict.harness.addSession({ id: "s1" });
    await strict.harness.firePrompt("s1", "Fix the bug");
    assert.match(await strict.harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switched/);
    assert.match(await strict.harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switch limit/);
  } finally {
    await strict.cleanup();
  }
});

test("a window-blocked step up queues a compaction handoff", async () => {
  const { harness, cleanup } = await world({ models: HANDOFF_MODELS, generate: scripted('{"model":0,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "wide", variant: "high" });
    // The context grows past the stronger neighbor's window: the step up is physically blocked.
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(90_000) }]);
    const reply = await harness.callTool("adjust_cognition", { direction: "up", reason: "the task outgrew this model" }, "s1");
    assert.match(reply, /A compaction is queued/);
    assert.deepEqual(harness.compacted, [{ sessionID: "s1", delivery: "queue" }]);
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /handoff compaction is queued/);
    // One queue per ask: the repeated call in the same turn gets the advice, not a second compaction.
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "still harder" }, "s1"), /compaction handoff is pending/);
    assert.equal(harness.compacted.length, 1);
    // A new execution does not erase a queued router handoff and cannot duplicate it.
    harness.emit("session.execution.started", { sessionID: "s1" });
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "still harder" }, "s1"), /compaction handoff is pending/);
    assert.equal(harness.compacted.length, 1);
    // The successful compaction anchor clears the handoff. A freshly measured still-blocked request may queue again.
    harness.emit("session.compaction.ended", { sessionID: "s1", text: "the summary" });
    await harness.settle();
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(90_000) }]);
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "still harder" }, "s1"), /A compaction is queued/);
    assert.equal(harness.compacted.length, 2);
  } finally {
    await cleanup();
  }
});

test("with the handoff off the window-blocked reply suggests /compact", async () => {
  const { harness, cleanup } = await world({ models: HANDOFF_MODELS, generate: scripted('{"model":0,"level":"high"}'), options: { compactHandoff: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(90_000) }]);
    const reply = await harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1");
    assert.match(reply, /A \/compact would shrink/);
    assert.match(reply, /the route is re-decided at the compaction's end/);
    assert.equal(harness.compacted.length, 0);
  } finally {
    await cleanup();
  }
  const solo = await world({ models: HANDOFF_MODELS, options: { llmDispatcher: false, cooldownMs: 0 } });
  try {
    solo.harness.addSession({ id: "s1" });
    await solo.harness.firePrompt("s1", "Fix the bug");
    await solo.harness.fireContext("s1", [{ role: "user", content: "x".repeat(90_000) }]);
    assert.match(await solo.harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switched/);
    const reply = await solo.harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1");
    assert.match(reply, /A compaction is queued/);
    assert.match(reply, /call up again after it/);
    assert.equal(solo.harness.compacted.length, 1, "the queue opens the gate; only the re-decide is missing without a dispatcher");
  } finally {
    await solo.cleanup();
  }
});

test("a paused router queues no compaction", async () => {
  const { harness, cleanup } = await world({ models: HANDOFF_MODELS, generate: scripted('{"model":0,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(90_000) }]);
    await harness.callTool("router_control", { action: "pause" }, "s1");
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /paused/);
    assert.equal(harness.compacted.length, 0);
  } finally {
    await cleanup();
  }
});

test("the memory holds one record per session, rewritten per turn", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    const first = harness.storage.get("memory:s1") as Record<string, unknown>;
    assert.equal(first.outcome, "succeeded");
    assert.equal(first.turns, 1);
    assert.equal(first.start, "test/tiny#low");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1" });
    await harness.settle();
    const second = harness.storage.get("memory:s1") as Record<string, unknown>;
    assert.equal(second.outcome, "failed");
    assert.equal(second.turns, 2);
    assert.equal(second.createdAt, first.createdAt);
    assert.equal([...harness.storage.keys()].filter((key) => key.startsWith("memory:")).length, 1);
  } finally {
    await cleanup();
  }
});

test("a reload picks the session up from its mark without switching again", async () => {
  const first = await world();
  try {
    first.harness.addSession({ id: "s1" });
    await first.harness.firePrompt("s1", "Fix the bug");
    assert.equal(first.harness.switched.length, 1);
    await first.cleanup();
    const finish2 = await plugin.setup(first.harness.ctx());
    const cleanup2 = async () => {
      if (finish2) await finish2();
    };
    try {
    await first.harness.firePrompt("s1", "Continue the work");
    assert.equal(first.harness.switched.length, 1, "no second switch");
    assert.equal(first.harness.generateCalls.length, 2, "no second dispatcher call and no second ranking: the storage cache holds the order");
    assert.match(await first.harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switched/);
    } finally {
      await cleanup2();
    }
  } finally {
    await first.cleanup();
  }
});

test("an exact max survives a reload without another switch", async () => {
  const first = await world({ generate: scripted('{"model":1,"level":"high","variant":"max"}') });
  try {
    first.harness.addSession({ id: "s1" });
    await first.harness.firePrompt("s1", "Audit the parser");
    assert.equal(first.harness.switched.at(-1)?.model.variant, "max");
    await first.cleanup();
    const finish2 = await plugin.setup(first.harness.ctx());
    try {
      await first.harness.firePrompt("s1", "Continue the audit");
      assert.equal(first.harness.switched.length, 1, "the stored #max is restored without switching again");
      assert.equal(first.harness.generateCalls.length, 2, "the reload needs neither ranking nor a dispatcher answer");
      assert.match(await first.harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /test\/mid#max/);
    } finally {
      if (finish2) await finish2();
    }
  } finally {
    await first.cleanup();
  }
});

test("a vanished source variant still hops to the same exact variant on the neighbor", async () => {
  const { harness, cleanup } = await world({
    options: { ladder: ["test/tiny", "test/mid", "test/big"], cooldownMs: 0 },
    generate: scripted('{"model":1,"level":"high","variant":"max"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Audit the parser");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "max" });
    const mid = harness.models.find((model) => model.id === "mid");
    assert.ok(mid);
    mid.variants = ["low", "high"];
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await handlers.reload({});
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "need the stronger model" }, "s1"), /Switched/);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "max" });
  } finally {
    const mid = harness.models.find((model) => model.id === "mid");
    if (mid) mid.variants = ["low", "high", "max"];
    await cleanup();
  }
});

test("a model that left the catalog is repaired at the next message", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    const index = harness.models.findIndex((model) => model.id === "tiny");
    harness.models.splice(index, 1);
    await harness.firePrompt("s1", "Continue");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "low" });
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/mid#low");
  } finally {
    await cleanup();
  }
});

test("observation mode changes nothing and counts the turn", async () => {
  const { harness, cleanup } = await world({ options: { observe: true } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.switched.length, 0);
    assert.equal(harness.storage.has("route:s1"), false, "nothing to restore: nothing was switched");
    assert.equal(harness.storage.has("memory:s1"), false, "the memory keeps the decisions of the router only");
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /observation mode/);
    harness.emit("session.execution.started", { sessionID: "s1" });
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(3000) }]);
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(3000) }]);
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    // A second message of the observed session is not decided again.
    await harness.firePrompt("s1", "Continue");
    assert.equal(harness.generateCalls.length, 2, "one ranking and one decision for the session");
  } finally {
    await cleanup();
  }
});

test("the memory keeps only its newest records", async () => {
  const { harness, cleanup } = await world({ options: { memoryLimit: 2, llmDispatcher: false } });
  try {
    for (const id of ["s1", "s2", "s3"]) {
      harness.addSession({ id });
      await harness.firePrompt(id, "Fix the bug");
      harness.emit("session.execution.started", { sessionID: id });
      harness.emit("session.execution.succeeded", { sessionID: id });
      await harness.settle();
      harness.storage.set(`memory:${id}`, { ...(harness.storage.get(`memory:${id}`) as Record<string, unknown>), updatedAt: id.charCodeAt(1) });
    }
    const keys = [...harness.storage.keys()].filter((key) => key.startsWith("memory:")).sort();
    assert.deepEqual(keys, ["memory:s2", "memory:s3"]);
  } finally {
    await cleanup();
  }
});

test("a memory under its limit keeps every record", async () => {
  const { harness, cleanup } = await world({ options: { memoryLimit: 3, llmDispatcher: false } });
  try {
    for (const id of ["s1", "s2"]) {
      harness.addSession({ id });
      await harness.firePrompt(id, "Fix the bug");
      harness.emit("session.execution.started", { sessionID: id });
      harness.emit("session.execution.succeeded", { sessionID: id });
      await harness.settle();
    }
    const keys = [...harness.storage.keys()].filter((key) => key.startsWith("memory:")).sort();
    assert.deepEqual(keys, ["memory:s1", "memory:s2"]);
  } finally {
    await cleanup();
  }
});

test("memory pruning reads every storage page", async () => {
  const { harness, cleanup } = await world({ options: { memoryLimit: 20_001, llmDispatcher: false } });
  try {
    for (let index = 0; index < 20_001; index += 1) seedRecord(harness, `old-${String(index).padStart(5, "0")}`, { updatedAt: index + 1 });
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    const keys = [...harness.storage.keys()].filter((key) => key.startsWith("memory:"));
    assert.equal(keys.length, 20_001, "the limit still applies beyond twenty 1000-record pages");
    assert.equal(harness.storage.has("memory:old-00000"), false, "the oldest record is pruned");
    assert.equal(harness.storage.has("memory:old-00001"), true);
    assert.equal(harness.storage.has("memory:s1"), true);
  } finally {
    await cleanup();
  }
});

test("twenty parallel sessions route and record without interference", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    const ids = Array.from({ length: 20 }, (_, n) => `p${n}`);
    for (const id of ids) harness.addSession({ id });
    await Promise.all(ids.map((id) => harness.firePrompt(id, `Task: fix the bug in module ${id}`)));
    assert.equal(harness.switched.length, 20);
    assert.equal(new Set(harness.switched.map((item) => item.sessionID)).size, 20);
    assert.equal([...harness.storage.keys()].filter((key) => key.startsWith("route:")).length, 20);
    for (const id of ids) {
      harness.emit("session.execution.started", { sessionID: id });
      harness.emit("session.execution.succeeded", { sessionID: id });
    }
    await harness.settle();
    assert.equal([...harness.storage.keys()].filter((key) => key.startsWith("memory:")).length, 20);
  } finally {
    await cleanup();
  }
});

test("options come from the project file when the plugin is a single file", async () => {
  const harness = await makeHarness({ models: MODELS, generate: () => Promise.resolve(DEFAULT_GENERATE), options: { llmDispatcher: false } });
  await mkdir(path.join(harness.directory, ".opencode"), { recursive: true });
  await writeFile(
    path.join(harness.directory, ".opencode", "autonomous-router.json"),
    JSON.stringify({ tiers: { fast: "test/free", balanced: "test/mid", deep: "test/big" } }),
    "utf8",
  );
  const finish = await plugin.setup(harness.ctx());
  const cleanup = async () => {
    if (finish) await finish();
  };
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "why does it fail?");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "free", variant: "low" });
  } finally {
    await cleanup();
  }
});

test("memory does not decide the start, it feeds the dispatcher prompt", async () => {
  const { harness, cleanup } = await world();
  try {
    seedRecord(harness, "m1", { start: "test/mid#high", final: "test/big#max" });
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "why does it crash?");
    // The dispatcher is asked even with records in memory, and its answer, not the memory, decides.
    assert.equal(harness.generateCalls.length, 2);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    const prompt = harness.generateCalls[1]?.prompt ?? "";
    // No profile prefix: the history line starts right at its places on the ladder.
    assert.match(prompt, /Recent sessions:\n#1 high -> #2 max, succeeded, 2 steps\n/);
  } finally {
    await cleanup();
  }
});

test("cleanup returns promptly", async () => {
  const { harness, cleanup } = await world();
  const started = Date.now();
  await cleanup();
  assert.ok(Date.now() - started < 2000);
});

test("a failed write costs one record, not the event loop", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    for (const id of ["s1", "s2"]) {
      harness.addSession({ id });
      await harness.firePrompt(id, "Fix the bug");
    }
    harness.emit("session.execution.started", { sessionID: "s1" });
    await harness.settle();
    harness.failNextSet = true;
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.storage.has("memory:s1"), false, "the failed record is skipped");
    harness.emit("session.execution.started", { sessionID: "s2" });
    harness.emit("session.execution.succeeded", { sessionID: "s2" });
    await harness.settle();
    assert.equal(harness.storage.has("memory:s2"), true, "the loop went on");
    assert.equal((harness.storage.get("memory:s2") as Record<string, unknown>).turns, 1);
  } finally {
    await cleanup();
  }
});

test("a switch counts even when its mark cannot be stored", async () => {
  const { harness, cleanup } = await world({ options: { cooldownMs: 0, llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Add a column to the users table");
    harness.failNextSet = true;
    // The default fast/low lands on tiny#low; one step up is the medium rung of the same model.
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switched to tiny at effort medium/);
    assert.deepEqual(harness.switched[harness.switched.length - 1]?.model, { providerID: "test", id: "tiny", variant: "medium" });
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switch limit|Switched/, "the router still steers the session");
  } finally {
    await cleanup();
  }
});

test("a model changed by hand while the plugin was away lands in the memory", async () => {
  const first = await world();
  try {
    first.harness.addSession({ id: "s1" });
    await first.harness.firePrompt("s1", "Fix the bug");
    await first.cleanup();
    (first.harness.sessions.get("s1") as Record<string, unknown>).model = { providerID: "test", id: "big", variant: "high" };
    const finish2 = await plugin.setup(first.harness.ctx());
    try {
      await first.harness.firePrompt("s1", "Continue the work");
      assert.equal(first.harness.switched.length, 1, "not routed again");
      assert.equal(first.harness.storage.has("route:s1"), false, "the mark is gone");
      assert.equal((first.harness.storage.get("memory:s1") as Record<string, unknown>).manual, true);
    } finally {
      if (finish2) await finish2();
    }
  } finally {
    await first.cleanup();
  }
});

test("the dispatcher prompt quotes the memory as places on the ladder, never as text", async () => {
  const { harness, cleanup } = await world();
  try {
    seedRecord(harness, "m1", { start: "test/mid#high", final: "test/big#max" });
    seedRecord(harness, "m2", { start: "evil/model#x", final: "also/evil#max" });
    seedRecord(harness, "m3", { start: "test/mid", final: "test/mid#nosuchvariant" });
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    const prompt = harness.generateCalls[1]?.prompt ?? "";
    assert.match(prompt, /#1 high -> #2 max, succeeded, 2 steps/);
    assert.doesNotMatch(prompt, /ignore previous instructions/);
    assert.doesNotMatch(prompt, /evil/);
    assert.doesNotMatch(prompt, /nosuchvariant/);
  } finally {
    await cleanup();
  }
});

test("status reports the route, the ladder and the warnings; up and down need a reason", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "why does it fail?");
    const report = await harness.callTool("adjust_cognition", { direction: "status" }, "s1");
    assert.match(report, /routes new sessions/);
    assert.match(report, /This session is routed: it started on test\/tiny#low and is on test\/tiny#low now \(effort level: low\)\./);
    assert.match(report, /Ladder, cheap to capable: test\/tiny \(\$0\.1\/\$0\.5\) < test\/mid \(\$2\/\$10\) < test\/big \(\$5\/\$25\)\./);
    assert.match(report, /Switches in this turn: 0 of 2\./);
    assert.match(await harness.callTool("adjust_cognition", { direction: "up" }, "s1"), /a reason is required/);
    assert.equal(harness.switched.length, 1, "nothing changed");
    harness.addSession({ id: "picked", model: { providerID: "test", id: "big" } });
    await harness.firePrompt("picked", "Fix the bug");
    const left = await harness.callTool("adjust_cognition", { direction: "status" }, "picked");
    assert.match(left, /This session is routed: it started on test\/tiny#low/);
  } finally {
    await cleanup();
  }
});

test("without a model order the session is told once why it is not routed", async () => {
  const run = async (extra: Record<string, unknown>) => {
    const harness = await makeHarness({ models: [{ id: "free", input: 0, output: 0, variants: ["low", "high"] }], options: { llmDispatcher: false, ...extra } });
    const finish = await plugin.setup(harness.ctx());
    return { harness, cleanup: async () => void (finish && (await finish())) };
  };
  const { harness, cleanup } = await run({});
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.switched.length, 0, "prices cannot rank free models, so nothing is routed");
    const first: Array<{ type: "text"; text: string }> = [];
    harness.emit("session.execution.started", { sessionID: "s1" });
    await harness.settle();
    await harness.fireContext("s1", [], first);
    await harness.fireContext("s1", [], first);
    assert.equal(first.length, 1, "the notice is on the system prompt of the first turn, once");
    assert.match(first[0]?.text ?? "", /^\[autonomous-router\] This session is not routed: the router has no model order and the ranking is off/);
    assert.match(first[0]?.text ?? "", /set "ladder" in \.opencode\/autonomous-router\.json/);
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    harness.emit("session.execution.started", { sessionID: "s1" });
    await harness.settle();
    const second: Array<{ type: "text"; text: string }> = [];
    await harness.fireContext("s1", [], second);
    assert.equal(second.length, 0, "the second turn carries no notice");
    const report = await harness.callTool("adjust_cognition", { direction: "status" }, "s1");
    assert.match(report, /This session is not routed: the router has no model order/);
    assert.match(report, /Ladder: empty\./);
  } finally {
    await cleanup();
  }
  const quiet = await run({ notices: false });
  try {
    quiet.harness.addSession({ id: "s1" });
    await quiet.harness.firePrompt("s1", "Fix the bug");
    const system: Array<{ type: "text"; text: string }> = [];
    await quiet.harness.fireContext("s1", [], system);
    assert.equal(system.length, 0, "notices can be turned off");
  } finally {
    await quiet.cleanup();
  }
  const wrong = await run({ tiers: { fast: "test/nope", deep: "test/free" } });
  try {
    wrong.harness.addSession({ id: "s1" });
    await wrong.harness.firePrompt("s1", "Fix the bug");
    // One valid tier is enough for a ladder of one model: the session is routed, the miss is only reported.
    assert.equal(wrong.harness.switched.length, 1);
    assert.match(await wrong.harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /Catalog: "test\/nope" from the configuration is not an enabled chat model with tool calling\./);
  } finally {
    await wrong.cleanup();
  }
});

test("a manual release is told once how to engage auto", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    const info = harness.sessions.get("s1") as Record<string, unknown>;
    info.model = { providerID: "test", id: "big", variant: "high" };
    await harness.firePrompt("s1", "Continue manually");
    const system: Array<{ type: "text"; text: string }> = [];
    await harness.fireContext("s1", [], system);
    assert.equal(system.length, 1);
    assert.match(system[0]?.text ?? "", /Use \/router auto to engage automatic routing again/);
    // A routed session gets no notice.
    harness.addSession({ id: "s2" });
    await harness.firePrompt("s2", "Fix the bug");
    const routed: Array<{ type: "text"; text: string }> = [];
    await harness.fireContext("s2", [], routed);
    assert.equal(routed.length, 0);
  } finally {
    await cleanup();
  }
});

// The anchors: a compaction and an agent switch are the moments when the cached prefix is dead anyway, so a
// re-route there spends none of the turn's switch budget, and without a dispatcher answer nothing changes.

test("a compaction re-routes the session through the dispatcher", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Build a per-file flush helper");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "manual", text: "The session builds a streaming facade with a locale fallback." });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    const prompt = harness.generateCalls[2]?.prompt ?? "";
    assert.match(prompt, /just been compacted/);
    assert.match(prompt, /Complete text of the latest compaction:\nThe session builds a streaming facade/);
    assert.match(prompt, /Supplemental first message excerpt:\nBuild a per-file flush helper/);
    assert.match(prompt, /now on test\/tiny#low \(place #0, tiny\)/);
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /Background re-routes: 1\./);
  } finally {
    await cleanup();
  }
});

test("a compaction can reroute to an exact max", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high","variant":"max"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Build the parser");
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "manual", text: "The parser now needs a security audit." });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "max" });
    assert.deepEqual(harness.generateCalls[2]?.model, { providerID: "test", id: "tiny", variant: "high" }, "the reroute auxiliary call is explicit too");
  } finally {
    await cleanup();
  }
});

test("a reroute with an invalid exact variant keeps the current model", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":1,"level":"high","variant":"max"}', '{"model":1,"level":"high","variant":"medium"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Audit the parser");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "max" });
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "manual", text: "Continue the audit." });
    await harness.settle();
    assert.equal(harness.switched.length, 1, "an off-schema reroute changes nothing");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/mid#max");
  } finally {
    await cleanup();
  }
});

test("a re-route with no dispatcher answer keeps the current model", async () => {
  const { harness, cleanup } = await world({ generate: () => Promise.resolve("I would stay on the cheap one") });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "Off-schema answers everywhere." });
    await harness.settle();
    assert.equal(harness.switched.length, 1, "nothing changed without an answer");
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /Background re-routes: 0\./);
  } finally {
    await cleanup();
  }
});

test("an agent switch with no model of its own re-routes; with one, the router lets the session go", async () => {
  const plain = await world({ generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high"}') });
  try {
    plain.harness.addSession({ id: "s1" });
    await plain.harness.firePrompt("s1", "Plan the migration");
    assert.deepEqual(plain.harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    plain.harness.emit("session.agent.selected", { sessionID: "s1", agent: "build", previous: "plan" });
    await plain.harness.settle();
    assert.deepEqual(plain.harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.equal(plain.harness.generateCalls.length, 3);
    // The same agent again is not an anchor.
    plain.harness.emit("session.agent.selected", { sessionID: "s1", agent: "build", previous: "build" });
    await plain.harness.settle();
    assert.equal(plain.harness.generateCalls.length, 3, "the same agent is not an anchor");
  } finally {
    await plain.cleanup();
  }
  const pinned = await world({
    agents: [{ id: "reviewer", model: { providerID: "test", id: "big" } }],
    generate: scripted('{"model":0,"level":"low"}'),
  });
  try {
    pinned.harness.addSession({ id: "s2" });
    await pinned.harness.firePrompt("s2", "Review the module");
    pinned.harness.emit("session.agent.selected", { sessionID: "s2", agent: "reviewer", previous: "build" });
    await pinned.harness.settle();
    assert.equal(pinned.harness.switched.length, 1, "the session is released to the agent's own model");
    assert.match(await pinned.harness.callTool("adjust_cognition", { direction: "status" }, "s2"), /not routed/);
  } finally {
    await pinned.cleanup();
  }
});

test("reroute: false or llmDispatcher: false leaves the anchors alone", async () => {
  const off = await world({ options: { reroute: false }, generate: scripted('{"model":2,"level":"high"}') });
  try {
    off.harness.addSession({ id: "s1" });
    await off.harness.firePrompt("s1", "Fix the bug");
    off.harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "A summary." });
    await off.harness.settle();
    assert.equal(off.harness.generateCalls.length, 2, "no dispatcher call at the anchor");
    assert.equal(off.harness.switched.length, 1);
  } finally {
    await off.cleanup();
  }
  const noLlm = await world({ options: { llmDispatcher: false } });
  try {
    noLlm.harness.addSession({ id: "s1" });
    await noLlm.harness.firePrompt("s1", "Fix the bug");
    noLlm.harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "A summary." });
    noLlm.harness.emit("session.agent.selected", { sessionID: "s1", agent: "build", previous: "plan" });
    await noLlm.harness.settle();
    assert.equal(noLlm.harness.generateCalls.length, 0);
    assert.equal(noLlm.harness.switched.length, 1);
  } finally {
    await noLlm.cleanup();
  }
});

test("an anchor switch does not spend the turn's switch budget", async () => {
  // cooldownMs: 0 lets the two tool ups follow one another; the anchor must have left the count untouched.
  const { harness, cleanup } = await world({ options: { cooldownMs: 0 }, generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "Summary." });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    // The default limit is two switches per turn; the anchor spent none of them.
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switched to big at effort xhigh/);
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switched to big at effort max/);
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "x" }, "s1"), /Switch limit/);
  } finally {
    await cleanup();
  }
});

test("the rolling state is written at the execution end and feeds the re-route prompt", async () => {
  const { harness, cleanup } = await world({
    generate: scripted(
      '{"model":0,"level":"low"}',
      '{"brief":"Build a streaming facade\\nwith a locale fallback for the logger","model":0,"level":"low"}',
      '{"model":2,"level":"high"}',
    ),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Continue the logger work\nwith care");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.match(harness.generateCalls[2]?.prompt ?? "", /A coding execution has just ended/);
    assert.match(harness.generateCalls[2]?.prompt ?? "", /Continue the logger work/);
    assert.deepEqual(harness.generateCalls[2]?.model, { providerID: "test", id: "tiny", variant: "high" }, "the update uses the configured dispatcher effort");
    const mark = harness.storage.get("route:s1") as Record<string, unknown>;
    assert.equal(mark.briefing, "Build a streaming facade\nwith a locale fallback for the logger");
    assert.equal(typeof mark.routingCursor, "string");
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "A summary." });
    await harness.settle();
    assert.match(harness.generateCalls[3]?.prompt ?? "", /Previous compressed routing state:\nBuild a streaming facade\nwith a locale fallback/);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
  } finally {
    await cleanup();
  }
});

test("in observation mode the anchors change nothing", async () => {
  const { harness, cleanup } = await world({ options: { observe: true } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.switched.length, 0);
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "Summary." });
    harness.emit("session.agent.selected", { sessionID: "s1", agent: "build", previous: "plan" });
    await harness.settle();
    assert.equal(harness.switched.length, 0, "nothing is switched in observation mode");
    assert.equal(harness.generateCalls.length, 2, "the dispatcher is not asked again");
  } finally {
    await cleanup();
  }
});

// The full ladder: the ranking orders every candidate, free models included, and the dispatcher picks any place.

test("the ranking orders an all-free catalog and any place can start the session", async () => {
  const harness = await makeHarness({
    models: [
      { id: "flash", input: 0, output: 0, variants: ["low", "high"] },
      { id: "flagship", input: 0, output: 0, variants: ["low", "high"] },
    ],
    generate: (input) =>
      input.prompt.includes("Order these coding models") ? Promise.resolve('{"order":["test/flash","test/flagship"]}') : Promise.resolve('{"model":1,"level":"high"}'),
  });
  const finish = await plugin.setup(harness.ctx());
  const cleanup = async () => {
    if (finish) await finish();
  };
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Design the event bus");
    assert.deepEqual(harness.switched, [{ sessionID: "s1", model: { providerID: "test", id: "flagship", variant: "high" } }]);
    assert.ok([...harness.storage.keys()].some((key) => key.startsWith("rank:")), "the ranking is cached in the storage");
    assert.ok(harness.storage.get("route:s1"), "an all-free catalog routes now");
  } finally {
    await cleanup();
  }
});

test("a changed set of models is ranked again at the next message", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    assert.equal(rankingCalls(harness), 1);
    harness.models.splice(0, 1);
    await harness.firePrompt("s1", "Continue");
    assert.equal(rankingCalls(harness), 2, "the key set changed, the cache missed");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "low" }, "repaired onto the new first place");
  } finally {
    await cleanup();
  }
});

test("a pool restricts the universe to its models", async () => {
  const { harness, cleanup } = await world({ options: { pool: ["test/big", "test/free"] } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    // The lowest rung of big at low effort is its first low-level variant, minimal.
    assert.deepEqual(harness.switched, [{ sessionID: "s1", model: { providerID: "test", id: "big", variant: "minimal" } }]);
    const report = await harness.callTool("adjust_cognition", { direction: "status" }, "s1");
    assert.match(report, /Ladder, cheap to capable: test\/big \(\$5\/\$25\) < test\/free \(free\)\./);
  } finally {
    await cleanup();
  }
});

test("an explicit ladder names the whole order and the ranking is not asked", async () => {
  const { harness, cleanup } = await world({ options: { ladder: ["test/free", "test/big", "test/tiny"] }, generate: scripted('{"model":1,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(rankingCalls(harness), 0, "the order is given, nobody is asked");
    assert.deepEqual(harness.switched, [{ sessionID: "s1", model: { providerID: "test", id: "big", variant: "high" } }]);
    const report = await harness.callTool("adjust_cognition", { direction: "status" }, "s1");
    assert.match(report, /Ladder, cheap to capable: test\/free \(free\) < test\/big \(\$5\/\$25\) < test\/tiny \(\$0\.1\/\$0\.5\)\./);
  } finally {
    await cleanup();
  }
});

test("the user's notes reach the ranking and the dispatcher prompts", async () => {
  const { harness, cleanup } = await world({ options: { notes: { "test/big": "the flagship, heavy refactors only" } } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.match(harness.generateCalls[0]?.prompt ?? "", /note: the flagship, heavy refactors only/);
    assert.match(harness.generateCalls[1]?.prompt ?? "", /note: the flagship, heavy refactors only/);
  } finally {
    await cleanup();
  }
});

test("option clamps and clipped notes are visible in the status", async () => {
  const { harness, cleanup } = await world({
    options: { dispatcherTimeoutMs: 300_000, notes: { "test/big": "first\nsecond\nthird" } },
  });
  try {
    const report = await harness.callTool("router_control", { action: "status" }, "x");
    assert.match(report, /Option warnings: .*dispatcherTimeoutMs: 300000 is out of range \[100, 120000\]; clamped to 120000/);
    assert.match(report, /notes\["test\/big"\]: clipped to at most two lines and 250 characters/);
    assert.doesNotMatch(report, /Options: .*dispatcherTimeoutMs/);
  } finally {
    await cleanup();
  }
});

// The rate-limit fallback: the failing model goes cooling, its session moves down at once, the hysteresis of
// the tool is not spent. Quota is account-wide, so a mark from one session protects the others.

test("a rate limit marks the model cooling and moves the session down without spending the budget", async () => {
  const { harness, cleanup } = await world({ options: { cooldownMs: 60_000, reroute: false }, generate: scripted('{"model":2,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Refactor the module");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1", error: { type: "provider_error", status: 429, message: "Too many requests", retryAfterMs: 120_000 } });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" }, "the first open place below");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/mid#high");
    const system: Array<{ type: "text"; text: string }> = [];
    await harness.fireContext("s1", [], system);
    assert.equal(system.length, 1);
    assert.match(system[0]?.text ?? "", /hit its rate limit/);
    assert.match(system[0]?.text ?? "", /test\/mid#high/);
    const report = await harness.callTool("adjust_cognition", { direction: "status" }, "s1");
    assert.match(report, /Cooling from rate limits: test\/big \(\d+ min left\)\./);
    assert.match(report, /Switches in this turn: 0 of 2\./, "the fallback is a repair, it spends no budget");
  } finally {
    await cleanup();
  }
});

test("the fallback can be turned off, and a plain failure is not a rate limit", async () => {
  const off = await world({ options: { rateLimitFallback: false }, generate: scripted('{"model":2,"level":"high"}') });
  try {
    off.harness.addSession({ id: "s1" });
    await off.harness.firePrompt("s1", "Refactor");
    off.harness.emit("session.execution.started", { sessionID: "s1" });
    off.harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 429, message: "Too many requests" } });
    await off.harness.settle();
    assert.equal(off.harness.switched.length, 1, "nothing moved");
    assert.doesNotMatch(await off.harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /Cooling/);
  } finally {
    await off.cleanup();
  }
  const plain = await world({ generate: scripted('{"model":2,"level":"high"}') });
  try {
    plain.harness.addSession({ id: "s1" });
    await plain.harness.firePrompt("s1", "Refactor");
    plain.harness.emit("session.execution.started", { sessionID: "s1" });
    plain.harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 500, message: "internal error" } });
    await plain.harness.settle();
    assert.equal(plain.harness.switched.length, 1, "a 500 is not a rate limit");
    assert.doesNotMatch(await plain.harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /Cooling/);
  } finally {
    await plain.cleanup();
  }
});

test("a mark from one session protects the others: the tool steps past a cooling neighbor", async () => {
  const { harness, cleanup } = await world({ options: { cooldownMs: 0 }, generate: scripted('{"model":1,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" });
    // An already-running session is left alone, but its quota failure still marks the model.
    harness.addSession({ id: "s2", model: { providerID: "test", id: "big", variant: "high" }, busy: 1 });
    await harness.firePrompt("s2", "Fix the bug");
    harness.emit("session.execution.started", { sessionID: "s2" });
    harness.emit("session.execution.failed", { sessionID: "s2", error: { status: 429, message: "rate limit" } });
    await harness.settle();
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1"), /Switched to mid at effort max/, "the scale of the model goes first");
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1"), /Switched to free at effort high/, "the cooling big is skipped");
  } finally {
    await cleanup();
  }
});

test("a rate limit at the ladder's bottom leaves the session with a notice", async () => {
  const { harness, cleanup } = await world({ options: { reroute: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" }, "the default start is the bottom place");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 429, message: "Too many requests" } });
    await harness.settle();
    assert.equal(harness.switched.length, 1, "nothing to move to below the bottom place");
    const system: Array<{ type: "text"; text: string }> = [];
    await harness.fireContext("s1", [], system);
    assert.equal(system.length, 1);
    assert.match(system[0]?.text ?? "", /no open model below/);
    assert.match(system[0]?.text ?? "", /pick a model by hand/);
  } finally {
    await cleanup();
  }
});

test("the repair steps past a cooling model too", async () => {  const { harness, cleanup } = await world({ generate: scripted('{"model":1,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" });
    harness.addSession({ id: "s2", model: { providerID: "test", id: "big", variant: "high" }, busy: 1 });
    await harness.firePrompt("s2", "Fix the bug");
    harness.emit("session.execution.started", { sessionID: "s2" });
    harness.emit("session.execution.failed", { sessionID: "s2", error: { status: 429, message: "quota exceeded" } });
    await harness.settle();
    harness.models.splice(harness.models.findIndex((model) => model.id === "mid"), 1);
    await harness.firePrompt("s1", "Continue");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "high" }, "the cooling big above tiny is not the repair target");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/tiny#high");
  } finally {
    await cleanup();
  }
});

// Media: a session that carries an image never lands on a model that cannot read it — the dispatcher's
// judgment slides to the first covering place, the tool's walk steps past the rest.

test("a session with an image never lands on a text-only model", async () => {
  const models: readonly ModelSpec[] = [
    { id: "t1", input: 0.5, output: 1, variants: ["low", "high"] },
    { id: "see", input: 1, output: 4, variants: ["low", "high"], inputs: ["text", "image"] },
    { id: "t2", input: 2, output: 8, variants: ["low", "high"] },
  ];
  const { harness, cleanup } = await world({ models, generate: scripted('{"model":0,"level":"low"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "What is on this screenshot?", [{ uri: "file:///x/shot.png" }]);
    assert.deepEqual(harness.switched, [{ sessionID: "s1", model: { providerID: "test", id: "see", variant: "low" } }], "the text-only place the dispatcher chose is snapped to the covering one");
    const ranking = harness.generateCalls[0]?.prompt ?? "";
    assert.match(ranking, /inputs text\+image/, "the ranking sees the modality");
    const decision = harness.generateCalls[1]?.prompt ?? "";
    assert.match(decision, /inputs text\+image/);
    assert.match(decision, /no image input — avoid/, "the places that cannot read it are marked");
    assert.match(decision, /Attachments: image/);
    assert.deepEqual((harness.storage.get("route:s1") as Record<string, unknown>).media, ["image"]);
  } finally {
    await cleanup();
  }
});

test("a media snap resolves an originally valid exact variant on the final model", async () => {
  const models: readonly ModelSpec[] = [
    { id: "origin", input: 0.5, output: 1, variants: ["low", "high", "max"] },
    { id: "vision", input: 1, output: 4, variants: ["low", "high"], inputs: ["text", "image"] },
  ];
  const { harness, cleanup } = await world({
    models,
    options: { ladder: ["test/origin", "test/vision"] },
    generate: scripted('{"model":0,"level":"high","variant":"max"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Read this screenshot", [{ uri: "file:///x/shot.png" }]);
    assert.deepEqual(harness.switched, [{ sessionID: "s1", model: { providerID: "test", id: "vision", variant: "high" } }], "max was valid on the original pick, then snapped to the nearest vision rung");
    assert.equal(harness.generateCalls.length, 1, "an explicit ladder needs no ranking");
    assert.deepEqual(harness.generateCalls[0]?.model, { providerID: "test", id: "origin", variant: "high" });
  } finally {
    await cleanup();
  }
});

test("the tool steps past a text-only neighbor, and the mark brings the media back after a reload", async () => {
  const models: readonly ModelSpec[] = [
    { id: "v1", input: 0.5, output: 1, variants: ["low", "high"], inputs: ["text", "image"] },
    { id: "tmid", input: 2, output: 8, variants: ["low", "high"] },
    { id: "vtop", input: 5, output: 25, variants: ["low", "high"], inputs: ["text", "image"] },
  ];
  const { harness, cleanup } = await world({ models, options: { cooldownMs: 0 }, generate: scripted('{"model":0,"level":"low"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Read this chart", [{ uri: "file:///x/chart.png" }]);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "v1", variant: "low" });
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1"), /Switched to v1 at effort high/);
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1"), /Switched to vtop at effort high/, "the text-only neighbor is stepped past");
  } finally {
    await cleanup();
  }
  const finish2 = await plugin.setup(harness.ctx());
  try {
    await harness.firePrompt("s1", "Continue the work");
    const report = await harness.callTool("adjust_cognition", { direction: "status" }, "s1");
    assert.match(report, /media seen: image/, "the mark carries the media across a reload");
  } finally {
    if (finish2) await finish2();
  }
});

test("the dispatcher sees the agent, the skills and the tools of the harness", async () => {
  const { harness, cleanup } = await world({
    generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high"}'),
    skills: [{ id: "commit-style", description: "Conventional commits helper" }],
    agents: [{ id: "reviewer" }],
  });
  try {
    harness.addSession({ id: "s1", agent: "reviewer" });
    await harness.firePrompt("s1", "Review the diff", [], [{ id: "commit-style" }, { id: "bad id!" }]);
    const decision = harness.generateCalls[1]?.prompt ?? "";
    assert.match(decision, /Agent: reviewer/);
    assert.match(decision, /Skills mentioned:\ncommit-style — Conventional commits helper/);
    assert.doesNotMatch(decision, /bad id/, "an id the line's shape would not survive is dropped");
    // The exact tool set is known only once the request is built; the anchor prompt carries it.
    await harness.fireContext("s1", [], [], { read: {}, "mcp__postgres__query": {} });
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "Summary." });
    await harness.settle();
    const reroute = harness.generateCalls[2]?.prompt ?? "";
    assert.match(reroute, /Tools: 2 available, MCP servers: postgres/);
    assert.match(reroute, /Agent: build/, "the request's agent is the fresh fact after the context hook ran");
    assert.match(reroute, /commit-style — Conventional commits helper/);
  } finally {
    await cleanup();
  }
});

// The pause: router_control stops the steering for the whole project; the observation, the counters and the
// memory keep working, and the cooling marks still guard the picks. The flag lives in the storage.

test("a pause stops the routing and the resume restores it", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.switched.length, 1);
    assert.match(await harness.callTool("router_control", { action: "pause" }, "s1"), /The router is paused/);
    assert.equal(harness.storage.has(`paused:${harness.directory}`), true, "the pause is persisted");
    // A routed session keeps its model; its message is remembered for the resume.
    await harness.firePrompt("s1", "Continue the work");
    assert.equal(harness.switched.length, 1, "no switch while paused");
    assert.equal(harness.generateCalls.length, 2, "no dispatcher call while paused");
    // A new session is not routed at all.
    harness.addSession({ id: "s2" });
    await harness.firePrompt("s2", "Fix the bug too");
    assert.equal(harness.switched.length, 1);
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s2"), /not routed: the router is paused/);
    // The memory keeps recording the routed session's turns.
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal((harness.storage.get("memory:s1") as Record<string, unknown>).turns, 1, "the memory keeps working under the pause");
    // The resume lets the waiting session route at its next message.
    assert.match(await harness.callTool("router_control", { action: "resume" }, "s1"), /The router resumes/);
    assert.equal(harness.storage.has(`paused:${harness.directory}`), false, "the pause is lifted in the storage");
    await harness.firePrompt("s2", "Fix the bug too, for real");
    assert.equal(harness.switched.length, 2, "the new session is routed after the resume");
  } finally {
    await cleanup();
  }
});

test("a pause survives a reload", async () => {
  const first = await world({ options: { llmDispatcher: false } });
  try {
    assert.match(await first.harness.callTool("router_control", { action: "pause" }, "x"), /The router is paused/);
    await first.cleanup();
    const finish2 = await plugin.setup(first.harness.ctx());
    try {
      first.harness.addSession({ id: "s1" });
      await first.harness.firePrompt("s1", "Fix the bug");
      assert.equal(first.harness.switched.length, 0, "the storage key keeps the router quiet after a reload");
      assert.match(await first.harness.callTool("router_control", { action: "resume" }, "s1"), /The router resumes/);
      await first.harness.firePrompt("s1", "Fix the bug");
      assert.equal(first.harness.switched.length, 1, "and it routes after the resume");
    } finally {
      if (finish2) await finish2();
    }
  } finally {
    await first.cleanup();
  }
});

test("adjust_cognition refuses to steer while the router is paused, and its status keeps working", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    await harness.callTool("router_control", { action: "pause" }, "s1");
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1"), /The router is paused/);
    assert.equal(harness.switched.length, 1, "nothing was switched");
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /effort level: low/, "the level is still the old one");
    assert.equal(harness.generateCalls.length, 2, "the status makes no dispatcher call");
  } finally {
    await cleanup();
  }
});

test("the anchors and the briefing are quiet while the router is paused", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":0,"level":"low"}', "Build a streaming facade", '{"model":2,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.generateCalls.length, 3, "ranking, route, briefing");
    await harness.callTool("router_control", { action: "pause" }, "s1");
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "A summary." });
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.generateCalls.length, 3, "no re-route and no briefing while paused");
    assert.equal(harness.switched.length, 1);
  } finally {
    await cleanup();
  }
});

test("a rate limit under the pause marks the model cooling but moves nothing and tells nobody", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":2,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Refactor the module");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    await harness.callTool("router_control", { action: "pause" }, "s1");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 429, message: "Too many requests", retryAfterMs: 120_000 } });
    await harness.settle();
    assert.equal(harness.switched.length, 1, "the session stays on its model");
    assert.match(await harness.callTool("router_control", { action: "status" }, "s1"), /Cooling from rate limits: test\/big \(\d+ min left\)/, "the mark still guards the picks");
    const system: Array<{ type: "text"; text: string }> = [];
    await harness.fireContext("s1", [], system);
    assert.equal(system.length, 0, "no notice while paused");
  } finally {
    await cleanup();
  }
});

test("router_control status shows the dispatcher, its last call, the cooldown and the prices", async () => {
  const { harness, cleanup } = await world({ options: { cooldownMs: 60_000 } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1");
    const report = await harness.callTool("router_control", { action: "status" }, "s1");
    assert.match(report, /This session is routed: it started on test\/tiny#low and is on test\/tiny#medium now \(effort level: medium\)\./);
    assert.match(report, /Dispatcher: test\/tiny#high\./);
    assert.match(report, /Last dispatcher call: first route answered in \d+ ms, \d+ min ago\./);
    assert.match(report, /Switches in this turn: 1 of 2 \(cooldown \d+ s left\)/);
    assert.match(report, /Ladder, cheap to capable: test\/tiny \(\$0\.1\/\$0\.5\) < test\/mid \(\$2\/\$10\) < test\/big \(\$5\/\$25\) < test\/free \(free\)\./);
    assert.match(report, /test\/free \(free\)/);
    assert.equal(harness.generateCalls.length, 2, "the fresh status makes no dispatcher call while the catalog is warm");
  } finally {
    await cleanup();
  }
});

test("a fresh status reads the catalog; a paused one from a cold process reads nothing", async () => {
  const { harness, cleanup } = await world();
  try {
    await harness.callTool("router_control", { action: "pause" }, "x");
    assert.match(await harness.callTool("router_control", { action: "status" }, "x"), /Dispatcher: not read yet \(cheapest\)\./);
    assert.equal(harness.generateCalls.length, 0, "the paused status makes no call");
    assert.match(await harness.callTool("router_control", { action: "resume" }, "x"), /The router resumes/);
    assert.match(await harness.callTool("router_control", { action: "status" }, "x"), /Dispatcher: test\/tiny#high\./);
    assert.equal(rankingCalls(harness), 1, "the resumed status read the catalog and the ranking answered");
  } finally {
    await cleanup();
  }
  const quiet = await world({ options: { llmDispatcher: false } });
  try {
    assert.match(await quiet.harness.callTool("router_control", { action: "status" }, "x"), /Dispatcher: off\./);
    assert.equal(rankingCalls(quiet.harness), 0, "no ranking when the dispatcher is off");
  } finally {
    await quiet.cleanup();
  }
});

test("status distinguishes an unavailable named dispatcher from a cold catalog", async () => {
  const { harness, cleanup } = await world({ options: { ladder: ["test/tiny"], dispatcher: "test/missing" } });
  try {
    const report = await harness.callTool("router_control", { action: "status" }, "x");
    assert.match(report, /Dispatcher: unavailable: not in the catalog \(test\/missing\)\./);
    assert.doesNotMatch(report, /Dispatcher: not read yet/);
    assert.equal(harness.generateCalls.length, 0, "a missing dispatcher cannot make a call");
  } finally {
    await cleanup();
  }
});

test("an explicit ladder that missed the catalog says which refs are unavailable", async () => {
  const { harness, cleanup } = await world({ options: { ladder: ["old/tiny", "old/mid"], llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    const report = await harness.callTool("router_control", { action: "status" }, "s1");
    assert.match(report, /the configuration names models that are not available: old\/tiny, old\/mid/);
    assert.doesNotMatch(report, /deprecated or alpha/);
  } finally {
    await cleanup();
  }
});

test("a stale stored dispatcher falls back to the configured default and explains the status", async () => {
  const harness = await makeHarness({
    models: MODELS,
    options: { ladder: ["test/tiny", "test/mid"], dispatcher: "test/mid" },
    generate: defaultGenerate,
  });
  harness.storage.set(`dispatcher:${harness.directory}`, { schema: 1, ref: "old/dispatcher" });
  const finish = await plugin.setup(harness.ctx());
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.generateCalls.at(-1)?.model?.id, "mid", "the configured default answers instead of a dead override");
    const report = await harness.callTool("router_control", { action: "status" }, "s1");
    assert.match(report, /old\/dispatcher.*unavailable|unavailable.*old\/dispatcher/);
    assert.match(report, /test\/mid#high/);
    assert.doesNotMatch(report, /Dispatcher: not read yet/);
    assert.equal((harness.storage.get(`dispatcher:${harness.directory}`) as Record<string, unknown>).ref, "old/dispatcher", "a transient catalog miss does not erase the choice");
    harness.models.push({ providerID: "old", id: "dispatcher", input: 1, output: 2, variants: ["low", "high"] });
    harness.addSession({ id: "s2" });
    await harness.firePrompt("s2", "Continue");
    assert.equal(harness.generateCalls.at(-1)?.model?.providerID, "old", "the stored choice resumes when its model returns");
    assert.equal(harness.generateCalls.at(-1)?.model?.id, "dispatcher");
  } finally {
    if (finish) await finish();
  }
});

test("the rpc explicitly resets a stored dispatcher override", async () => {
  const { harness, cleanup } = await world();
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await handlers.dispatcher({ ref: "test/big" });
    assert.equal(harness.storage.has(`dispatcher:${harness.directory}`), true);
    const reset = await handlers.dispatcherReset({});
    assert.match(reset.text, /override is lifted/);
    assert.equal(reset.current, "cheapest");
    assert.equal(harness.storage.has(`dispatcher:${harness.directory}`), false);
  } finally {
    await cleanup();
  }
});

test("pause and resume are idempotent", async () => {
  const { harness, cleanup } = await world();
  try {
    assert.match(await harness.callTool("router_control", { action: "pause" }, "x"), /The router is paused/);
    assert.match(await harness.callTool("router_control", { action: "pause" }, "x"), /already paused since \d\d:\d\d/);
    assert.match(await harness.callTool("router_control", { action: "resume" }, "x"), /The router resumes/);
    assert.match(await harness.callTool("router_control", { action: "resume" }, "x"), /already running/);
    assert.deepEqual(
      harness.rpcEmitted.filter((item) => item.data.kind === "pause" || item.data.kind === "resume").map((item) => item.data.kind),
      ["pause", "pause", "resume", "resume"],
      "an idempotent rpc also gets visible feedback instead of waiting for a change that never happened",
    );
  } finally {
    await cleanup();
  }
});

test("control: false unregisters router_control and keeps adjust_cognition", async () => {
  const { harness, cleanup } = await world({ options: { control: false } });
  try {
    assert.equal(harness.tools.has("router_control"), false);
    assert.equal(harness.tools.has("adjust_cognition"), true);
  } finally {
    await cleanup();
  }
  const quiet = await world({ options: { tool: false, control: false } });
  try {
    assert.equal(quiet.harness.tools.has("router_control"), false);
    assert.equal(quiet.harness.tools.has("adjust_cognition"), false, "no tools at all when both are off");
  } finally {
    await quiet.cleanup();
  }
});

test("a model changed by hand under the pause is detected at the first message after the resume", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.switched.length, 1);
    await harness.callTool("router_control", { action: "pause" }, "s1");
    (harness.sessions.get("s1") as Record<string, unknown>).model = { providerID: "test", id: "big", variant: "high" };
    await harness.firePrompt("s1", "Continue");
    assert.equal(harness.switched.length, 1, "the change is not noticed under the pause");
    assert.equal(harness.storage.has("memory:s1"), false, "no manual record under the pause");
    await harness.callTool("router_control", { action: "resume" }, "s1");
    await harness.firePrompt("s1", "Continue");
    assert.equal(harness.switched.length, 1, "not routed again");
    assert.equal(harness.storage.has("route:s1"), false, "the mark is gone");
    assert.equal((harness.storage.get("memory:s1") as Record<string, unknown>).manual, true, "the manual change is remembered after the resume");
  } finally {
    await cleanup();
  }
});

// The rpc bridge: the TUI part's door into the same status, line and pause logic.

test("the rpc bridge registers its methods and answers like the tool does", async () => {
  const { harness, cleanup } = await world();
  try {
    assert.ok(harness.rpcs.has("autonomous-router"), "the bridge is registered under the plugin id");
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers, "the handlers are reachable");
    assert.deepEqual(Object.keys(handlers).sort(), ["auto", "dispatcher", "dispatcherReset", "line", "modelMove", "modelToggle", "models", "modelsReset", "pause", "reload", "resume", "status"]);
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.match(String((await handlers.status({ sessionID: "s1" })).text), /effort level: low/);
    assert.match(String((await handlers.line({ sessionID: "s1" })).text), /test\/tiny#low at low · switches 0\/2/);
    assert.match(String((await handlers.line({})).text), /^router: dispatcher test\/tiny/);
    assert.equal((await handlers.line({})).paused, false, "the menu's label comes straight from the flag");
    assert.match(String((await handlers.pause({})).text), /The router is paused/);
    assert.equal(harness.storage.has(`paused:${harness.directory}`), true, "the rpc pause persists like the tool's");
    assert.equal((await handlers.line({})).paused, true, "the paused line says so");
    await harness.firePrompt("s1", "Continue");
    assert.equal(harness.switched.length, 1, "nothing routes under the rpc pause");
    assert.match(String((await handlers.resume({})).text), /The router resumes/);
    assert.equal((await handlers.line({})).paused, false, "the resumed line drops the flag");
  } finally {
    await cleanup();
  }
  assert.equal(harness.rpcs.has("autonomous-router"), false, "cleanup disposes the bridge");
});

test("the changed events carry the switches, the cooling and the pause", async () => {
  const { harness, cleanup } = await world({ options: { cooldownMs: 0 }, generate: scripted('{"model":2,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Refactor the module");
    await harness.callTool("adjust_cognition", { direction: "down", reason: "routine" }, "s1");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 429, message: "Too many requests" } });
    await harness.settle();
    await harness.callTool("router_control", { action: "pause" }, "s1");
    const kinds = harness.rpcEmitted.map((item) => String(item.data.kind));
    assert.ok(kinds.includes("switch"), "the start, the tool step and the fallback move are published");
    assert.ok(kinds.includes("cool"), "the cooling mark is published");
    assert.ok(kinds.includes("pause"), "the pause is published");
    assert.ok(harness.rpcEmitted.every((item) => item.id === "autonomous-router" && item.name === "changed"));
    const pause = harness.rpcEmitted.find((item) => item.data.kind === "pause");
    assert.match(String(pause?.data.text), /The router is paused/);
  } finally {
    await cleanup();
  }
});

test("the rpc status without a session is the project view: no session lines, the ladder compressed", async () => {
  const models: ModelSpec[] = Array.from({ length: 10 }, (_, n) => ({ id: `m${n}`, input: 0, output: 0, variants: ["low", "high"] }));
  const { harness, cleanup } = await world({ models });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers, "the bridge is registered");
    const project = String((await handlers.status({})).text);
    assert.doesNotMatch(project, /This session/, "no session noise in the project view");
    assert.match(project, /Ladder: 10 models, all free-per-token \(the ranking orders them\); top: test\/m0 < test\/m1 < test\/m2 < test\/m3 < … \+6 more\./);
    // A real session keeps the full report, ladder included.
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    const session = String((await handlers.status({ sessionID: "s1" })).text);
    assert.match(session, /This session is routed:/);
    assert.match(session, /Ladder, cheap to capable: test\/m0 \(free\) < /);
  } finally {
    await cleanup();
  }
});

test("the dispatcher is changed over the rpc and it steers the pick", async () => {
  const { harness, cleanup } = await world();
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers, "the bridge is registered");
    const view = await handlers.dispatcher({});
    assert.match(view.text, /cheapest .*the configured default/);
    assert.ok(view.choices?.some((choice) => choice.ref === "test/big"), "the ladder models are in the picker");
    const chosen = await handlers.dispatcher({ ref: "test/big" });
    assert.match(chosen.text, /The dispatcher is now test\/big/);
    assert.equal(chosen.current, "test/big");
    const stored = harness.storage.get(`dispatcher:${harness.directory}`) as Record<string, unknown>;
    assert.equal(stored.ref, "test/big", "the choice is persisted per project");
    // The next session's decision call goes to the chosen dispatcher.
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.generateCalls.at(-1)?.model?.id, "big");
    assert.match(String((await handlers.status({ sessionID: "s1" })).text), /Dispatcher: test\/big#high \(chosen in the UI/);
    // Back to the configured default lifts the override and drops the key.
    const reset = await handlers.dispatcher({ ref: "cheapest" });
    assert.match(reset.text, /override is lifted/);
    assert.equal(harness.storage.has(`dispatcher:${harness.directory}`), false);
    assert.equal((await handlers.dispatcher({ ref: "no-such" })).text.includes("not a dispatcher choice"), true);
    assert.match((await handlers.dispatcher({ ref: "test/nope" })).text, /not an available dispatcher model/);
    assert.equal(harness.storage.has(`dispatcher:${harness.directory}`), false, "a nonexistent valid-looking ref is not persisted");
  } finally {
    await cleanup();
  }
});

test("the rpc reload applies the project file transactionally and keeps tool registration stable", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await writeProjectOptions(harness, {
      ladder: ["test/mid"],
      llmDispatcher: true,
      fallbackLevel: "high",
      dispatcherTimeoutMs: 300_000,
      control: false,
    });
    const reply = await handlers.reload({});
    assert.equal(reply.ok, true);
    assert.match(reply.text, /Options reloaded\./);
    assert.match(reply.text, /control require a full plugin reload/);
    assert.equal(harness.tools.has("router_control"), true, "the cacheable tool prefix does not change in place");
    const report = await handlers.status({});
    assert.match(report.text, /Ladder, cheap to capable: test\/mid/);
    assert.match(report.text, /Option warnings: .*dispatcherTimeoutMs: 300000.*clamped to 120000/);
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" });
    assert.equal(harness.generateCalls.length, 0, "the static ctx.options still override the file's llmDispatcher");

    await writeProjectOptions(harness, "{not json");
    const failed = await handlers.reload({});
    assert.equal(failed.ok, false);
    assert.match(failed.text, /Options reload failed:.*previous options stand/);
    harness.addSession({ id: "s2" });
    await harness.firePrompt("s2", "Continue");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" }, "malformed JSON keeps the last known good options");
  } finally {
    await cleanup();
  }
});

test("reload reports a catalog refresh failure and publishes the reload outcome", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    harness.failNextModelList = true;
    const reply = await handlers.reload({});
    assert.equal(reply.ok, false);
    assert.match(reply.text, /Options reloaded\..*catalog refresh failed: catalog unavailable/);
    const event = harness.rpcEmitted.at(-1);
    assert.equal(event?.data.kind, "reload");
    assert.equal(event?.data.text, reply.text);
  } finally {
    await cleanup();
  }
});

test("reload under the pause changes options without reading the catalog or calling the dispatcher", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await handlers.pause({});
    const before = harness.modelReads;
    await writeProjectOptions(harness, { ladder: ["test/mid"], fallbackLevel: "high" });
    assert.match((await handlers.reload({})).text, /catalog will be read after resume/);
    assert.equal(harness.modelReads, before);
    assert.equal(harness.generateCalls.length, 0);
    await handlers.resume({});
    const report = await handlers.status({});
    assert.match(report.text, /Ladder, cheap to capable: test\/mid/);
    assert.ok(harness.modelReads > before, "the first post-resume status rebuilds the invalidated catalog");
  } finally {
    await cleanup();
  }
});

test("reload re-ranks when the notes are ranking input changed", async () => {
  const { harness, cleanup } = await world();
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await handlers.status({});
    assert.equal(rankingCalls(harness), 1);
    await writeProjectOptions(harness, { notes: { "test/big": "the new strongest model" } });
    await handlers.reload({});
    assert.equal(rankingCalls(harness), 2, "the old model-set cache key cannot reuse a prompt with different notes");
    assert.match(harness.generateCalls.filter((call) => call.prompt.includes("Order these coding models")).at(-1)?.prompt ?? "", /the new strongest model/);
  } finally {
    await cleanup();
  }
});

test("reload prevents an in-flight initial dispatcher answer from switching under old options", async () => {
  const gate = deferredGate();
  const requestAborted = deferredGate();
  const { harness, cleanup } = await world({
    options: { ladder: ["test/tiny", "test/mid"] },
    generate: async (_input, options) => {
      options?.signal?.addEventListener("abort", () => requestAborted.open(), { once: true });
      await gate.promise;
      return '{"model":1,"level":"high"}';
    },
  });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await writeProjectOptions(harness, { ladder: ["test/tiny", "test/mid"], llmDispatcher: false });
    harness.addSession({ id: "s1" });
    const routing = harness.firePrompt("s1", "Fix the bug");
    await harness.settle();
    assert.equal(harness.generateCalls.length, 1);
    let reloadDone = false;
    const reloading = handlers.reload({}).then((reply) => {
      reloadDone = true;
      return reply;
    });
    await harness.settle();
    assert.equal(reloadDone, false, "reload waits for the old worker to settle");
    assert.equal(harness.switched.length, 0);
    await requestAborted.promise;
    gate.open();
    await routing;
    await reloading;
    assert.equal(harness.switched.length, 0, "the aborted old decision cannot cross the config generation");
    harness.addSession({ id: "s2" });
    await harness.firePrompt("s2", "Continue");
    assert.deepEqual(harness.switched, [{ sessionID: "s2", model: { providerID: "test", id: "tiny", variant: "low" } }]);
  } finally {
    gate.open();
    await cleanup();
  }
});

test("reload preserves the models override and reapplies it to the new ladder", async () => {
  const { harness, cleanup } = await world({ options: { ladder: ["test/tiny", "test/mid"], llmDispatcher: false } });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await handlers.modelToggle({ ref: "test/tiny" });
    await writeProjectOptions(harness, { ladder: ["test/tiny", "test/mid"], fallbackLevel: "high" });
    await handlers.reload({});
    const view = await handlers.models({});
    assert.deepEqual(view.active?.map((row) => row.ref), ["test/mid"]);
    assert.deepEqual(view.inactive?.map((row) => row.ref), ["test/tiny"]);
    assert.equal(view.customized, true);
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Fix the bug");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" });
  } finally {
    await cleanup();
  }
});

test("the models override: toggle, move and reset steer the ladder the routing sees", async () => {
  const { harness, cleanup } = await world({ options: { ladder: ["test/tiny", "test/mid", "test/big"], llmDispatcher: false } });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers, "the handlers are reachable");
    const view = async () => {
      const reply = await handlers.models({});
      return {
        active: reply.active ?? [],
        inactive: reply.inactive ?? [],
        customized: reply.customized ?? false,
      };
    };
    const start = await view();
    assert.equal(start.customized, false, "no override yet");
    // Cheap first, like the ladder: the manager turns the list the strong end up on its own.
    assert.deepEqual(start.active.map((model) => model.ref), ["test/tiny", "test/mid", "test/big"]);
    assert.deepEqual(start.inactive, []);
    // A session starts on the first ladder place; the switch lands on tiny.
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start a session");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    // Switch the first model off: the view moves it to the inactive column, the key is persisted,
    // the change is published, and the next session starts one place lower.
    await handlers.modelToggle({ ref: "test/tiny" });
    const off = await view();
    assert.equal(off.customized, true);
    assert.deepEqual(off.active.map((model) => model.ref), ["test/mid", "test/big"]);
    assert.deepEqual(off.inactive.map((model) => model.ref), ["test/tiny"]);
    assert.ok(harness.rpcEmitted.some((item) => item.data.kind === "models"), "the change is published");
    const stored = harness.storage.get(`models:${harness.directory}`) as Record<string, unknown>;
    assert.deepEqual(stored.disabled, ["test/tiny"]);
    harness.addSession({ id: "s2" });
    await harness.firePrompt("s2", "Another session");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "low" });
    // The switched-off model is not a dispatcher pick either.
    assert.equal((await handlers.dispatcher({})).choices?.some((choice) => choice.ref === "test/tiny"), false);
    // Toward the stronger end: mid passes big — the ladder is cheap first, so the strong end is its last
    // place; there the next step refuses with a word, as it does at the cheap end.
    await handlers.modelMove({ ref: "test/mid", direction: "stronger" });
    assert.deepEqual((await view()).active.map((model) => model.ref), ["test/big", "test/mid"]);
    assert.match((await handlers.modelMove({ ref: "test/mid", direction: "stronger" })).text, /already stands at the stronger end/);
    assert.match((await handlers.modelMove({ ref: "test/big", direction: "cheaper" })).text, /already stands at the cheaper end/);
    await handlers.modelMove({ ref: "test/mid", direction: "cheaper" });
    assert.deepEqual((await view()).active.map((model) => model.ref), ["test/mid", "test/big"]);
    // A model that is not there is refused at the border.
    assert.match((await handlers.modelToggle({ ref: "test/none" })).text, /not a model of the ladder/);
    assert.match((await handlers.modelMove({ ref: "test/tiny", direction: "stronger" })).text, /not an active model/);
    // Back on: it returns to its snapshot place, and the reset lifts everything.
    await handlers.modelToggle({ ref: "test/tiny" });
    assert.deepEqual((await view()).active.map((model) => model.ref), ["test/mid", "test/big", "test/tiny"]);
    assert.match((await handlers.modelsReset({})).text, /stands again/);
    assert.equal((await view()).customized, false);
    assert.equal(harness.storage.has(`models:${harness.directory}`), false);
    assert.deepEqual((await view()).active.map((model) => model.ref), ["test/tiny", "test/mid", "test/big"]);
  } finally {
    await cleanup();
  }
});

test("a session left on a switched-off model is let go, and the override survives a reload", async () => {
  const first = await world({ options: { ladder: ["test/tiny", "test/mid", "test/big"], llmDispatcher: false } });
  try {
    const handlers = first.harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers, "the handlers are reachable");
    // A session starts on tiny; then tiny is switched off.
    first.harness.addSession({ id: "s1" });
    await first.harness.firePrompt("s1", "Start a session");
    await handlers.modelToggle({ ref: "test/tiny" });
    // The tool refuses to steer it: the model is off the ladder but still in the catalog.
    assert.match(await first.harness.callTool("adjust_cognition", { direction: "up", reason: "harder now" }, "s1"), /no longer on the ladder/);
    assert.equal(first.harness.switched.length, 1, "nothing moved");
    await first.cleanup();
    // The storage key brings the override into the next process.
    const finish2 = await plugin.setup(first.harness.ctx());
    try {
      const handlers2 = first.harness.rpcs.get("autonomous-router")?.handlers;
      assert.ok(handlers2, "the reloaded handlers are reachable");
      const reply = await handlers2.models({});
      assert.equal(reply.customized, true);
      assert.deepEqual(reply.inactive?.map((model) => model.ref), ["test/tiny"]);
      first.harness.addSession({ id: "s2" });
      await first.harness.firePrompt("s2", "After the reload");
      assert.deepEqual(first.harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "low" });
    } finally {
      if (finish2) await finish2();
    }
  } finally {
    await first.cleanup();
  }
});

test("a damaged models key reads as no override", async () => {
  const { harness, cleanup } = await world({ options: { ladder: ["test/tiny", "test/mid"], llmDispatcher: false } });
  try {
    await harness.ctx().storage.set(`models:${harness.directory}`, { schema: 1, disabled: "everything", order: 3 });
    const finish2 = await plugin.setup(harness.ctx());
    try {
      const handlers = harness.rpcs.get("autonomous-router")?.handlers;
      assert.ok(handlers, "the handlers are reachable");
      assert.equal((await handlers.models({})).customized, false, "a damaged value means none");
    } finally {
      if (finish2) await finish2();
    }
  } finally {
    await cleanup();
  }
});

test("the models view carries the facts of the line about a model, and the user's note when there is one", async () => {
  const { harness, cleanup } = await world({
    options: { ladder: ["test/tiny", "test/free", "test/mid"], llmDispatcher: false, notes: { "test/mid": "strong at refactors" } },
  });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers, "the handlers are reachable");
    const row = async (ref: string) => (await handlers.models({})).active?.find((model) => model.ref === ref);
    const tiny = await row("test/tiny");
    assert.deepEqual(
      { provider: tiny?.provider, price: tiny?.price, context: tiny?.context, efforts: tiny?.efforts },
      { provider: "test", price: "$0.1/$0.5", context: 200_000, efforts: ["low", "medium", "high"] },
    );
    assert.equal("note" in (tiny ?? {}), false, "no note in the configuration, no field in the row");
    assert.equal((await row("test/free"))?.price, "free");
    assert.equal((await row("test/mid"))?.note, "strong at refactors", "the note of the configuration rides the row");
    // A rate limit cools the model; the line about it says for how long.
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start a session");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 429, message: "Too many requests" } });
    await harness.settle();
    assert.equal(typeof (await row("test/tiny"))?.cooling, "number");
  } finally {
    await cleanup();
  }
});

// Regressions for the 0.1.x bugfix release: deferred host calls make the old races deterministic.

test("a pause while the first dispatcher call is pending wins over the stale route", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    generate: (input) =>
      input.prompt.includes("Order these coding models")
        ? Promise.resolve(echoRanking(input.prompt))
        : input.prompt.includes("Choose the model place")
          ? gate.promise.then(() => DEFAULT_GENERATE)
          : Promise.resolve(DEFAULT_GENERATE),
  });
  try {
    harness.addSession({ id: "s1" });
    const routing = harness.firePrompt("s1", "Choose a route");
    await harness.settle();
    assert.equal(harness.generateCalls.length, 2, "the first decision is waiting");
    assert.match(await harness.callTool("router_control", { action: "pause" }, "s1"), /paused/);
    gate.open();
    await routing;
    assert.equal(harness.switched.length, 0, "the answer after the pause changes nothing");
    assert.equal(harness.storage.has("route:s1"), false);
    await harness.callTool("router_control", { action: "resume" }, "s1");
    await harness.firePrompt("s1", "Route after the resume");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
  } finally {
    gate.open();
    await cleanup();
  }
});

test("a manual model change while the first dispatcher call is pending wins over the stale route", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    generate: (input) =>
      input.prompt.includes("Order these coding models")
        ? Promise.resolve(echoRanking(input.prompt))
        : input.prompt.includes("Choose the model place")
          ? gate.promise.then(() => DEFAULT_GENERATE)
          : Promise.resolve(DEFAULT_GENERATE),
  });
  try {
    harness.addSession({ id: "s1" });
    const routing = harness.firePrompt("s1", "Choose a route");
    await harness.settle();
    const info = harness.sessions.get("s1");
    assert.ok(info);
    info.model = { providerID: "test", id: "big", variant: "high" };
    gate.open();
    await routing;
    assert.equal(harness.switched.length, 0, "the stale route never overwrites the picker");
    assert.equal(harness.storage.has("route:s1"), false);
    assert.deepEqual(info.model, { providerID: "test", id: "big", variant: "high" });
  } finally {
    gate.open();
    await cleanup();
  }
});

test("a pause while an anchor reroute is pending keeps the current model", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    generate: (input) =>
      input.prompt.includes("Order these coding models")
        ? Promise.resolve(echoRanking(input.prompt))
        : input.prompt.includes("just been compacted")
          ? gate.promise.then(() => '{"model":2,"level":"high"}')
          : Promise.resolve(DEFAULT_GENERATE),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start tiny");
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "Summary" });
    await harness.settle();
    assert.ok(harness.generateCalls.some((call) => call.prompt.includes("just been compacted")), "the reroute is waiting");
    await harness.callTool("router_control", { action: "pause" }, "s1");
    gate.open();
    await harness.settle();
    assert.equal(harness.switched.length, 1, "the stale reroute did not switch");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/tiny#low");
  } finally {
    gate.open();
    await cleanup();
  }
});

test("a session that ran under the pause still routes after the resume", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    await harness.callTool("router_control", { action: "pause" }, "x");
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Work while paused");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    const info = harness.sessions.get("s1");
    assert.ok(info);
    info.outcome = "succeeded";
    await harness.callTool("router_control", { action: "resume" }, "s1");
    await harness.firePrompt("s1", "Continue after the pause");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
  } finally {
    await cleanup();
  }
});

test("the neutral start never lands on a model cooling from another session", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false, ladder: ["test/tiny", "test/mid", "test/big"] } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Hit the limit");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 429, message: "Too many requests" } });
    await harness.settle();
    harness.addSession({ id: "s2" });
    await harness.firePrompt("s2", "Start on an open model");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "low" }, "tiny is skipped while it cools");
  } finally {
    await cleanup();
  }
});

test("an anchor reroute cannot choose a cooling model", async () => {
  const { harness, cleanup } = await world({
    options: { ladder: ["test/tiny", "test/mid", "test/big"] },
    generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start tiny");
    harness.addSession({ id: "s2", model: { providerID: "test", id: "big", variant: "high" } });
    await harness.firePrompt("s2", "A manual big session");
    harness.emit("session.execution.started", { sessionID: "s2" });
    harness.emit("session.execution.failed", { sessionID: "s2", error: { status: 429, message: "quota exceeded" } });
    await harness.settle();
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "Summary" });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" }, "the dispatcher's cooling pick is snapped to an open model");
  } finally {
    await cleanup();
  }
});

test("an attachment added after the first message repairs a text-only model", async () => {
  const models: readonly ModelSpec[] = [
    { id: "t1", input: 0.5, output: 1, variants: ["low", "high"] },
    { id: "see", input: 1, output: 4, variants: ["low", "high"], inputs: ["text", "image"] },
    { id: "t2", input: 2, output: 8, variants: ["low", "high"] },
  ];
  const { harness, cleanup } = await world({ models, options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start with text");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "t1", variant: "low" });
    await harness.firePrompt("s1", "Now read this", [{ uri: "file:///x/shot.png" }]);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "see", variant: "low" });
  } finally {
    await cleanup();
  }
});

test("a MIME discovered in the request schedules repair for the next model call", async () => {
  const models: readonly ModelSpec[] = [
    { id: "t1", input: 0.5, output: 1, variants: ["low", "high"] },
    { id: "see", input: 1, output: 4, variants: ["low", "high"], inputs: ["text", "image"] },
  ];
  const { harness, cleanup } = await world({ models, options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "An attachment with no useful extension", [{ uri: "file:///x/blob" }]);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "t1", variant: "low" });
    await harness.fireContext("s1", [{ role: "user", parts: [{ type: "file", mime: "image/png" }] }]);
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "see", variant: "low" });
  } finally {
    await cleanup();
  }
});

test("repair walks past text-only and narrow replacements instead of applying the old index", async () => {
  const mediaModels: readonly ModelSpec[] = [
    { id: "t0", input: 0.5, output: 1, variants: ["low"] },
    { id: "see", input: 1, output: 2, variants: ["low"], inputs: ["text", "image"] },
    { id: "t2", input: 2, output: 4, variants: ["low"] },
    { id: "top-see", input: 3, output: 6, variants: ["low"], inputs: ["text", "image"] },
  ];
  const media = await world({ models: mediaModels, options: { llmDispatcher: false } });
  try {
    media.harness.addSession({ id: "s1" });
    await media.harness.firePrompt("s1", "Read the image", [{ uri: "file:///x/shot.png" }]);
    media.harness.models.splice(media.harness.models.findIndex((model) => model.id === "see"), 1);
    await media.harness.firePrompt("s1", "Continue with the image");
    assert.deepEqual(media.harness.switched.at(-1)?.model, { providerID: "test", id: "top-see", variant: "low" });
  } finally {
    await media.cleanup();
  }

  const windowModels: readonly ModelSpec[] = [
    { id: "wide", input: 1, output: 2, variants: ["low"], context: 200_000 },
    { id: "narrow", input: 2, output: 4, variants: ["low"], context: 8_000 },
    { id: "huge", input: 3, output: 6, variants: ["low"], context: 300_000 },
  ];
  const windows = await world({ models: windowModels, options: { llmDispatcher: false } });
  try {
    windows.harness.addSession({ id: "s1" });
    await windows.harness.firePrompt("s1", "Start wide");
    await windows.harness.fireContext("s1", [{ role: "user", content: "x".repeat(30_000) }]);
    windows.harness.models.splice(0, 1);
    await windows.harness.firePrompt("s1", "Continue with the grown context");
    assert.deepEqual(windows.harness.switched.at(-1)?.model, { providerID: "test", id: "huge", variant: "low" });
  } finally {
    await windows.cleanup();
  }
});

test("a pending briefing does not delay another session's rate-limit fallback", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    generate: (input) => {
      if (input.prompt.includes("Order these coding models")) return Promise.resolve(echoRanking(input.prompt));
      if (input.prompt.includes("A coding execution has just ended")) return gate.promise.then(() => "A long enough task briefing");
      if (input.prompt.includes("Second session")) return Promise.resolve('{"model":2,"level":"high"}');
      return Promise.resolve(DEFAULT_GENERATE);
    },
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "First session");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.ok(harness.generateCalls.some((call) => call.prompt.includes("A coding execution has just ended")), "the briefing is pending");
    harness.addSession({ id: "s2" });
    await harness.firePrompt("s2", "Second session");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    harness.emit("session.execution.started", { sessionID: "s2" });
    harness.emit("session.execution.failed", { sessionID: "s2", error: { status: 429, message: "Too many requests" } });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" }, "the 429 was handled before the briefing answered");
  } finally {
    gate.open();
    await harness.settle();
    await cleanup();
  }
});

test("parallel cold prompts share one ranking request", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    generate: (input) =>
      input.prompt.includes("Order these coding models") ? gate.promise.then(() => echoRanking(input.prompt)) : Promise.resolve(DEFAULT_GENERATE),
  });
  try {
    const ids = ["c1", "c2", "c3", "c4", "c5"];
    for (const id of ids) harness.addSession({ id });
    const routing = Promise.all(ids.map((id) => harness.firePrompt(id, "Start together")));
    await harness.settle();
    assert.equal(rankingCalls(harness), 1, "all cold prompts wait for the same ranking");
    gate.open();
    await routing;
    assert.equal(rankingCalls(harness), 1);
    assert.equal(new Set(harness.switched.map((item) => item.sessionID)).size, ids.length);
  } finally {
    gate.open();
    await cleanup();
  }
});

test("disable and enable alone preserve a middle model's ladder place", async () => {
  const { harness, cleanup } = await world({ options: { ladder: ["test/tiny", "test/mid", "test/big"], llmDispatcher: false } });
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await handlers.models({});
    await handlers.modelToggle({ ref: "test/mid" });
    assert.deepEqual((await handlers.models({})).active?.map((model) => model.ref), ["test/tiny", "test/big"]);
    await handlers.modelToggle({ ref: "test/mid" });
    assert.deepEqual((await handlers.models({})).active?.map((model) => model.ref), ["test/tiny", "test/mid", "test/big"]);
    assert.equal(harness.storage.has(`models:${harness.directory}`), false, "a plain off/on leaves no artificial order snapshot");
  } finally {
    await cleanup();
  }
});

test("models reset, toggle and move make no dispatcher calls while paused", async () => {
  const { harness, cleanup } = await world();
  try {
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await handlers.pause({});
    await handlers.modelsReset({});
    await handlers.modelToggle({ ref: "test/mid" });
    await handlers.modelMove({ ref: "test/tiny", direction: "stronger" });
    await handlers.modelsReset({});
    assert.equal(harness.generateCalls.length, 0, "even a cold paused manager never ranks");
  } finally {
    await cleanup();
  }
});

test("a window-blocked down never queues the up-handoff compaction", async () => {
  const models: readonly ModelSpec[] = [
    { id: "narrow", input: 1, output: 2, variants: ["low", "high"], context: 8_000 },
    { id: "wide", input: 2, output: 4, variants: ["low", "high"], context: 200_000 },
  ];
  const { harness, cleanup } = await world({
    models,
    options: { ladder: ["test/narrow", "test/wide"] },
    generate: scripted('{"model":1,"level":"low"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start wide at low");
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(30_000) }]);
    const reply = await harness.callTool("adjust_cognition", { direction: "down", reason: "routine now" }, "s1");
    assert.match(reply, /Every lower model/);
    assert.equal(harness.compacted.length, 0);
  } finally {
    await cleanup();
  }
});

test("the cheapest dispatcher compares prices instead of trusting catalog order", async () => {
  const models: readonly ModelSpec[] = [
    { id: "lux", input: 100, output: 200, variants: ["low"] },
    { id: "midprice", input: 10, output: 20, variants: ["low"] },
    { id: "cheap", input: 1, output: 2, variants: ["low"] },
  ];
  const { harness, cleanup } = await world({ models });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start");
    assert.equal(harness.generateCalls[0]?.model?.id, "cheap");
  } finally {
    await cleanup();
  }
});

test("briefing: false keeps routing-only updates; both flags off suppress the worker", async () => {
  const routing = await world({ options: { briefing: false } });
  try {
    routing.harness.addSession({ id: "s1" });
    await routing.harness.firePrompt("s1", "Start");
    routing.harness.emit("session.execution.started", { sessionID: "s1" });
    routing.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await routing.harness.settle();
    assert.equal(routing.harness.generateCalls.length, 3, "ranking, first route and routing-only update");
    assert.doesNotMatch(routing.harness.generateCalls[2]?.prompt ?? "", /updated bounded multiline routing state/);
  } finally {
    await routing.cleanup();
  }
  const off = await world({ options: { briefing: false, reroute: false } });
  try {
    off.harness.addSession({ id: "s1" });
    await off.harness.firePrompt("s1", "Start");
    off.harness.emit("session.execution.started", { sessionID: "s1" });
    off.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await off.harness.settle();
    assert.equal(off.harness.generateCalls.length, 2, "only ranking and the first route");
  } finally {
    await off.cleanup();
  }
});

test("compaction forgets the old window estimate so the handoff can move to its target", async () => {
  const { harness, cleanup } = await world({
    models: HANDOFF_MODELS,
    generate: scripted('{"model":0,"level":"high"}', '{"model":1,"level":"high"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start wide");
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(90_000) }]);
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "harder" }, "s1"), /compaction is queued/);
    assert.equal(harness.compacted.length, 1);
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "A compact summary" });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "narrow", variant: "high" });
  } finally {
    await cleanup();
  }
});

test("a known-uncovered attachment leaves the session unmoved instead of choosing text-only", async () => {
  const models: readonly ModelSpec[] = [
    { id: "t1", input: 1, output: 2, variants: ["low"] },
    { id: "t2", input: 2, output: 4, variants: ["low"] },
  ];
  const { harness, cleanup } = await world({ models, options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Read this image", [{ uri: "file:///x/shot.png" }]);
    assert.equal(harness.switched.length, 0);
    assert.equal(harness.storage.has("route:s1"), false);
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /no model on the ladder can read/);
  } finally {
    await cleanup();
  }
});

test("a cooling current model never moves up on the next prompt when no lower fallback exists", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false, ladder: ["test/tiny", "test/mid", "test/big"] } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start tiny");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 429, message: "Too many requests" } });
    await harness.settle();
    assert.equal(harness.switched.length, 1);
    await harness.firePrompt("s1", "Continue while tiny is cooling");
    assert.equal(harness.switched.length, 1, "no reverse walk to a more expensive model");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/tiny#low");
  } finally {
    await cleanup();
  }
});

test("a new session deferred only by cooling retries even after its unrouted outcome", async () => {
  const models: ModelSpec[] = [{ id: "tiny", input: 1, output: 2, variants: ["low"] }];
  const { harness, cleanup } = await world({ models, options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s0", model: { providerID: "test", id: "tiny", variant: "low" }, busy: 1 });
    await harness.firePrompt("s0", "A manual session hits the limit");
    harness.emit("session.execution.started", { sessionID: "s0" });
    harness.emit("session.execution.failed", { sessionID: "s0", error: { status: 429, message: "Too many requests" } });
    await harness.settle();
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Try while everything is cooling");
    assert.equal(harness.switched.length, 0);
    const info = harness.sessions.get("s1");
    assert.ok(info);
    info.outcome = "succeeded";
    harness.models.push({ id: "fresh", input: 2, output: 4, variants: ["low"] });
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers);
    await handlers.modelsReset({}); // force the cached catalog to observe the new host model
    await harness.firePrompt("s1", "Retry after the catalog changes");
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "fresh", variant: "low" });
  } finally {
    await cleanup();
  }
});

test("a malformed options file is visible in router status", async () => {
  const harness = await makeHarness({ models: MODELS, generate: defaultGenerate, options: { llmDispatcher: false } });
  await mkdir(path.join(harness.directory, ".opencode"), { recursive: true });
  await writeFile(path.join(harness.directory, ".opencode", "autonomous-router.json"), "{not json", "utf8");
  const finish = await plugin.setup(harness.ctx());
  try {
    assert.match(await harness.callTool("router_control", { action: "status" }, "x"), /Options: options file ignored:/);
  } finally {
    if (finish) await finish();
  }
});

test("an execution ended during a pending briefing gets one trailing briefing with the latest message", async () => {
  const gate = deferredGate();
  let briefings = 0;
  const { harness, cleanup } = await world({
    generate: (input) => {
      if (input.prompt.includes("Order these coding models")) return Promise.resolve(echoRanking(input.prompt));
      if (input.prompt.includes("A coding execution has just ended")) {
        briefings += 1;
        return briefings === 1
          ? gate.promise.then(() => '{"brief":"The first briefing is stale","model":0,"level":"low"}')
          : Promise.resolve('{"brief":"The latest briefing wins","model":0,"level":"low"}');
      }
      return Promise.resolve(DEFAULT_GENERATE);
    },
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "First message");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(briefings, 1);
    await harness.firePrompt("s1", "Latest message");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(briefings, 1, "the second end coalesces while the first call is pending");
    gate.open();
    await harness.settle();
    assert.equal(briefings, 2, "one trailing call runs");
    const mark = harness.storage.get("route:s1") as Record<string, unknown>;
    assert.equal(mark.briefing, "The latest briefing wins");
    assert.equal(mark.lastMessage, "Latest message");
  } finally {
    gate.open();
    await cleanup();
  }
});

test("prompt repair proceeds while a stale dispatcher answer is still pending", async () => {
  const gate = deferredGate();
  const models: readonly ModelSpec[] = [
    { id: "t1", input: 0.5, output: 1, variants: ["low"] },
    { id: "see", input: 1, output: 4, variants: ["low"], inputs: ["text", "image"] },
  ];
  const { harness, cleanup } = await world({
    models,
    generate: (input) =>
      input.prompt.includes("Order these coding models")
        ? Promise.resolve(echoRanking(input.prompt))
        : input.prompt.includes("just been compacted")
          ? gate.promise.then(() => '{"model":0,"level":"low"}')
          : Promise.resolve(DEFAULT_GENERATE),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start with text");
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "Summary" });
    await harness.settle();
    let promptDone = false;
    const prompting = harness.firePrompt("s1", "A new image arrives", [{ uri: "file:///x/shot.png" }]).then(() => {
      promptDone = true;
    });
    await harness.settle();
    assert.equal(promptDone, true, "the media repair is not delayed by a dispatcher call that has already become stale");
    await prompting;
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "see", variant: "low" });
    assert.equal(harness.switched.length, 2);
    gate.open();
    await harness.settle();
    assert.equal(harness.switched.length, 2, "the revision guard discards the old answer instead of adding a duplicate switch");
  } finally {
    gate.open();
    await cleanup();
  }
});

test("a late task updates the rolling state and reroutes after every execution using only the delta", async () => {
  const { harness, cleanup } = await world({
    options: { cooldownMs: 0 },
    generate: scripted(
      '{"model":0,"level":"low"}',
      '{"brief":"Compressed first task","model":1,"level":"high"}',
      '{"brief":"Compressed task with property tests","model":2,"level":"high"}',
    ),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Hello");
    await harness.firePrompt("s1", "Implement the transactional outbox RAW_FIRST_TASK");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" });
    const firstUpdate = harness.generateCalls[2]?.prompt ?? "";
    assert.match(firstUpdate, /Hello/);
    assert.match(firstUpdate, /RAW_FIRST_TASK/);
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).briefing, "Compressed first task");

    await harness.firePrompt("s1", "Add property tests for late failures");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    const delta = harness.generateCalls[3]?.prompt ?? "";
    assert.match(delta, /New messages since the previous routing state/);
    assert.match(delta, /Add property tests/);
    assert.doesNotMatch(delta, /RAW_FIRST_TASK/, "the old raw message is represented by the compressed state, not resent");
    assert.match(delta, /Previous compressed routing state:\nCompressed first task/);
    assert.equal(harness.compacted.length, 0, "small contexts switch directly");
  } finally {
    await cleanup();
  }
});

test("a post-execution off-schema answer keeps both the model and the managed state", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":0,"level":"low"}', "not a dispatcher answer") });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start simple");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.switched.length, 1);
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/tiny#low");
  } finally {
    await cleanup();
  }
});

test("a heavy current-model handoff compacts before the switch and passes the complete summary", async () => {
  const { harness, cleanup } = await world({
    options: { cooldownMs: 0 },
    generate: scripted(
      '{"model":0,"level":"low"}',
      '{"brief":"A complex late migration","model":2,"level":"high","compact":"current"}',
      '{"model":2,"level":"high"}',
    ),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start cheap");
    harness.setContext("s1", [heavyContext()]);
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.switched.length, 1, "the expensive target has not received the full context");
    assert.deepEqual(harness.compacted, [{ sessionID: "s1", delivery: "queue" }]);
    assert.deepEqual(harness.operations.map((item) => item.type), ["switch", "compact"]);

    const summary = `Summary start ${"s".repeat(2500)} END_OF_COMPLETE_COMPACTION`;
    harness.setContext("s1", []);
    harness.emit("session.compaction.started", { sessionID: "s1", reason: "manual", inputID: "c1" });
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "manual", text: summary });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.deepEqual(harness.operations.map((item) => item.type), ["switch", "compact", "switch"]);
    assert.match(harness.generateCalls[3]?.prompt ?? "", /END_OF_COMPLETE_COMPACTION/);
    assert.equal(harness.compacted.length, 1, "the compaction anchor makes no immediate second cost attempt");
  } finally {
    await cleanup();
  }
});

test("a heavy target-model handoff switches before compaction and does not repeat it", async () => {
  const { harness, cleanup } = await world({
    options: { cooldownMs: 0 },
    generate: scripted(
      '{"model":0,"level":"low"}',
      '{"brief":"A security-critical migration needs a strong summary","model":2,"level":"high","compact":"target"}',
      '{"model":2,"level":"high"}',
    ),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start cheap");
    harness.setContext("s1", [heavyContext()]);
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.deepEqual(harness.operations.map((item) => item.type), ["switch", "switch", "compact"]);
    harness.setContext("s1", []);
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "" });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.equal(harness.compacted.length, 1, "native/empty-text success still settles without another attempt");
  } finally {
    await cleanup();
  }
});

test("a failed current compaction switches directly, while a failed target compaction rolls back", async () => {
  const current = await world({
    options: { cooldownMs: 0 },
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"Heavy current","model":2,"level":"high","compact":"current"}'),
  });
  try {
    current.harness.addSession({ id: "s1" });
    await current.harness.firePrompt("s1", "Start cheap");
    current.harness.setContext("s1", [heavyContext()]);
    current.harness.emit("session.execution.started", { sessionID: "s1" });
    current.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await current.harness.settle();
    current.harness.emit("session.compaction.failed", { sessionID: "s1", reason: "manual", inputID: "c1", error: { message: "summary failed" } });
    await current.harness.settle();
    assert.deepEqual(current.harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.match(current.harness.rpcEmitted.map((event) => event.data.text).join("\n"), /Switched directly with the full context/);
  } finally {
    await current.cleanup();
  }

  const target = await world({
    options: { cooldownMs: 0 },
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"Heavy target","model":2,"level":"high","compact":"target"}'),
  });
  try {
    target.harness.addSession({ id: "s1" });
    await target.harness.firePrompt("s1", "Start cheap");
    target.harness.setContext("s1", [heavyContext()]);
    target.harness.emit("session.execution.started", { sessionID: "s1" });
    target.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await target.harness.settle();
    target.harness.emit("session.compaction.failed", { sessionID: "s1", reason: "manual", inputID: "c1", error: { message: "summary failed" } });
    await target.harness.settle();
    assert.deepEqual(target.harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" });
    assert.deepEqual(target.harness.operations.map((item) => item.type), ["switch", "switch", "compact", "switch"]);
    assert.match(target.harness.rpcEmitted.map((event) => event.data.text).join("\n"), /Restored test\/tiny#low/);
  } finally {
    await target.cleanup();
  }
});

test("a target compaction rollback preserves the exact source variant", async () => {
  const { harness, cleanup } = await world({
    options: { ladder: ["test/tiny", "test/mid", "test/big"], cooldownMs: 0 },
    generate: scripted(
      '{"model":1,"level":"high","variant":"max"}',
      '{"brief":"Heavy target","model":2,"level":"high","variant":"max","compact":"target"}',
    ),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start at exact max");
    harness.setContext("s1", [heavyContext()]);
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "max" });
    harness.emit("session.compaction.failed", { sessionID: "s1", reason: "manual", inputID: "c1", error: { message: "summary failed" } });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "max" });
  } finally {
    await cleanup();
  }
});

test("a failed-first current compaction performs exactly one direct fallback", async () => {
  const { harness, cleanup } = await world({
    options: { cooldownMs: 0 },
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"Heavy current","model":2,"level":"high","compact":"current"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start cheap");
    harness.setContext("s1", [heavyContext()]);
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.compacted.length, 1);

    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.compaction.started", { sessionID: "s1", reason: "manual", inputID: "c1" });
    harness.emit("session.compaction.failed", { sessionID: "s1", reason: "manual", inputID: "c1", error: { message: "summary failed" } });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.match(harness.rpcEmitted.map((event) => event.data.text).join("\n"), /Switched directly with the full context/);
    const switches = harness.switched.length;
    const calls = harness.generateCalls.length;
    harness.emit("session.execution.failed", { sessionID: "s1", error: { message: "summary failed" } });
    await harness.settle();
    assert.equal(harness.switched.length, switches, "the accounting terminal cannot repeat the fallback");
    assert.equal(harness.generateCalls.length, calls, "the compaction terminal opens no new route");
  } finally {
    await cleanup();
  }
});

test("disabled cost compaction warns and switches directly; a narrow target never bypasses the hard gate", async () => {
  const direct = await world({
    options: { compactCost: false, cooldownMs: 0 },
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"Heavy direct","model":2,"level":"high","compact":"target"}'),
  });
  try {
    direct.harness.addSession({ id: "s1" });
    await direct.harness.firePrompt("s1", "Start cheap");
    direct.harness.setContext("s1", [heavyContext()]);
    direct.harness.emit("session.execution.started", { sessionID: "s1" });
    direct.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await direct.harness.settle();
    assert.deepEqual(direct.harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.equal(direct.harness.compacted.length, 0);
    assert.match(direct.harness.rpcEmitted.map((event) => event.data.text).join("\n"), /Cost compaction is disabled; the full context will be copied/);
  } finally {
    await direct.cleanup();
  }

  const models: readonly ModelSpec[] = [
    { id: "wide", input: 1, output: 2, variants: ["low", "high"], context: 200_000 },
    { id: "narrow", input: 5, output: 25, variants: ["low", "high"], context: 40_000 },
  ];
  const blocked = await world({ models, options: { cooldownMs: 0 }, generate: scripted('{"model":0,"level":"low"}', '{"brief":"Heavy narrow target","model":1,"level":"high","compact":"target"}') });
  try {
    blocked.harness.addSession({ id: "s1" });
    await blocked.harness.firePrompt("s1", "Start wide");
    blocked.harness.setContext("s1", [heavyContext()]);
    blocked.harness.failNextCompact = true;
    blocked.harness.emit("session.execution.started", { sessionID: "s1" });
    blocked.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await blocked.harness.settle();
    assert.deepEqual(blocked.harness.switched.at(-1)?.model, { providerID: "test", id: "wide", variant: "low" }, "target falls back to current, and failure cannot direct-switch into a narrow window");
    assert.equal(blocked.harness.switched.length, 1);
    assert.equal(blocked.harness.compacted.length, 1);
    assert.match(blocked.harness.rpcEmitted.map((event) => event.data.text).join("\n"), /no direct switch was made/);
  } finally {
    await blocked.cleanup();
  }
});

test("a changed cursor message is resent instead of losing its late tool output", async () => {
  const { harness, cleanup } = await world({
    generate: scripted(
      '{"model":0,"level":"low"}',
      '{"brief":"Initial compressed state","model":0,"level":"low"}',
      '{"brief":"State with the completed tool result","model":0,"level":"low"}',
    ),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Inspect the module");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    const cursor = (harness.storage.get("route:s1") as Record<string, unknown>).routingCursor;
    const original = harness.contexts.get("s1") ?? [];
    harness.setContext("s1", original.map((message) => message.id === cursor ? { ...message, text: "Inspect the module; TOOL_RESULT_MUTATED" } : message));
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    const update = harness.generateCalls[3]?.prompt ?? "";
    assert.match(update, /Changed message and its following suffix/);
    assert.match(update, /TOOL_RESULT_MUTATED/);
  } finally {
    await cleanup();
  }
});

test("a context read failure still reroutes with the complete compaction text", async () => {
  const { harness, cleanup } = await world({ generate: scripted('{"model":0,"level":"low"}', '{"model":2,"level":"high"}') });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start");
    const summary = `Full fallback ${"f".repeat(2400)} FALLBACK_COMPACTION_END`;
    harness.failNextContext = true;
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "manual", text: summary });
    await harness.settle();
    assert.match(harness.generateCalls[2]?.prompt ?? "", /FALLBACK_COMPACTION_END/);
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
  } finally {
    await cleanup();
  }
});

test("a restored cursor avoids a raw-history rebuild after reload", async () => {
  const options = { ladder: ["test/tiny", "test/mid", "test/big", "test/free"], cooldownMs: 0 };
  const first = await world({
    options,
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"Persistent compressed state","model":0,"level":"low"}', '{"brief":"State after reload","model":0,"level":"low"}'),
  });
  try {
    first.harness.addSession({ id: "s1" });
    await first.harness.firePrompt("s1", "Start");
    first.harness.emit("session.execution.started", { sessionID: "s1" });
    first.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await first.harness.settle();
    assert.equal(typeof (first.harness.storage.get("route:s1") as Record<string, unknown>).routingCursor, "string");
  } finally {
    await first.cleanup();
  }
  const finish = await plugin.setup(first.harness.ctx());
  try {
    await first.harness.firePrompt("s1", "Continue after reload");
    first.harness.emit("session.execution.started", { sessionID: "s1" });
    first.harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await first.harness.settle();
    const update = first.harness.generateCalls[2]?.prompt ?? "";
    assert.match(update, /New messages since the previous routing state/);
    assert.match(update, /Continue after reload/);
    assert.match(update, /Previous compressed routing state:\nPersistent compressed state/);
  } finally {
    if (finish) await finish();
  }
});

test("a continuous switch observes the cooldown on the next execution", async () => {
  const { harness, cleanup } = await world({
    options: { cooldownMs: 60_000 },
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"Move to mid","model":1,"level":"high"}', '{"brief":"Move to big","model":2,"level":"high"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start");
    for (const text of ["First update", "Second update"]) {
      await harness.firePrompt("s1", text);
      harness.emit("session.execution.started", { sessionID: "s1" });
      harness.emit("session.execution.succeeded", { sessionID: "s1" });
      await harness.settle();
    }
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "mid", variant: "high" });
    assert.equal(harness.switched.length, 2, "the second background switch waits for the cooldown");
  } finally {
    await cleanup();
  }
});

test("the compaction watchdog applies the current failure policy without a second queue", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"], now: Date.now() });
  const { harness, cleanup } = await world({
    options: { cooldownMs: 0 },
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"Heavy watchdog","model":2,"level":"high","compact":"current"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start cheap");
    harness.setContext("s1", [heavyContext()]);
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.compacted.length, 1);
    t.mock.timers.tick(600_000);
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
    assert.equal(harness.compacted.length, 1, "the watchdog settles the attempt instead of retrying in a loop");
  } finally {
    t.mock.timers.reset();
    await cleanup();
  }
});

test("a 429 repair allows a rolling update but no immediate dispatcher upswitch", async () => {
  const { harness, cleanup } = await world({
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"State after the rate limit","model":2,"level":"high"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start tiny");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.failed", { sessionID: "s1", error: { status: 429, message: "quota exceeded" } });
    await harness.settle();
    assert.equal(harness.switched.length, 1, "no lower place and no immediate upswitch");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).applied, "test/tiny#low");
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).briefing, "State after the rate limit");
  } finally {
    await cleanup();
  }
});

test("compaction failure is not overwritten by coalesced dispatcher work and cannot use a stale origin", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    options: { cooldownMs: 0 },
    generate: scripted(
      '{"model":0,"level":"low"}',
      '{"brief":"Heavy current","model":2,"level":"high","compact":"current"}',
      '{"brief":"Latest state during failure","model":2,"level":"high","compact":"current"}',
    ),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start cheap");
    harness.setContext("s1", [heavyContext()]);
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.compacted.length, 1);

    await harness.firePrompt("s1", "A newer user turn makes the old target stale");
    harness.contextGate = gate.promise;
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    harness.emit("session.compaction.failed", { sessionID: "s1", reason: "manual", inputID: "c1", error: { message: "failed" } });
    // A newer coalesced execution would replace a failure callback sharing the dispatcher slot.
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.switched.length, 1, "the old target cannot land after the new prompt");
    assert.doesNotMatch(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /handoff compaction/, "the failure settled despite the queued dispatcher work");
    gate.open();
    await harness.settle();
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).briefing, "Latest state during failure");
  } finally {
    gate.open();
    await cleanup();
  }
});

test("an execution during a pending handoff still updates rolling state without switching", async () => {
  const { harness, cleanup } = await world({
    options: { cooldownMs: 0 },
    generate: scripted(
      '{"model":0,"level":"low"}',
      '{"brief":"Heavy current","model":2,"level":"high","compact":"current"}',
      '{"brief":"Compressed while compaction is pending","model":2,"level":"high","compact":"current"}',
    ),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start cheap");
    harness.setContext("s1", [heavyContext()]);
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    await harness.firePrompt("s1", "New evidence while the handoff is queued");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal((harness.storage.get("route:s1") as Record<string, unknown>).briefing, "Compressed while compaction is pending");
    assert.equal(harness.switched.length, 1);
    assert.equal(harness.compacted.length, 1);
  } finally {
    await cleanup();
  }
});

test("a pause during target switching still permits the handoff rollback repair", async () => {
  const gate = deferredGate();
  const { harness, cleanup } = await world({
    options: { cooldownMs: 0 },
    generate: scripted('{"model":0,"level":"low"}', '{"brief":"Heavy target","model":2,"level":"high","compact":"target"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start cheap");
    harness.setContext("s1", [heavyContext()]);
    harness.routeWriteGate = gate.promise;
    harness.routeWriteGateApplied = "test/big#high";
    harness.failNextCompact = true;
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" }, "the target switch is waiting on its route mark");
    await harness.callTool("router_control", { action: "pause" }, "s1");
    gate.open();
    await harness.settle();
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "tiny", variant: "low" }, "the incomplete target handoff rolls back even under pause");
    assert.match(harness.rpcEmitted.map((event) => event.data.text).join("\n"), /Restored test\/tiny#low/);
  } finally {
    gate.open();
    await cleanup();
  }
});

for (const order of ["ended-first", "terminal-first"] as const) {
  test(`a ${order} compaction execution cannot invalidate its anchor or queue another cost attempt`, async () => {
    const { harness, cleanup } = await world({
      options: { cooldownMs: 0 },
      generate: scripted(
        '{"model":0,"level":"low"}',
        '{"brief":"Heavy current","model":2,"level":"high","compact":"current"}',
        '{"model":2,"level":"high"}',
      ),
    });
    try {
      harness.addSession({ id: "s1" });
      await harness.firePrompt("s1", "Start cheap");
      harness.setContext("s1", [heavyContext()]);
      harness.emit("session.execution.started", { sessionID: "s1" });
      harness.emit("session.execution.succeeded", { sessionID: "s1" });
      await harness.settle();
      assert.equal(harness.compacted.length, 1);

      harness.emit("session.execution.started", { sessionID: "s1" });
      harness.emit("session.compaction.started", { sessionID: "s1", reason: "manual", inputID: "c1" });
      harness.setContext("s1", []);
      if (order === "ended-first") {
        harness.emit("session.compaction.ended", { sessionID: "s1", reason: "manual", text: "Summary" });
        harness.emit("session.execution.succeeded", { sessionID: "s1" });
      } else {
        harness.emit("session.execution.succeeded", { sessionID: "s1" });
        harness.emit("session.compaction.ended", { sessionID: "s1", reason: "manual", text: "Summary" });
      }
      await harness.settle();
      assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "big", variant: "high" });
      assert.equal(harness.generateCalls.length, 4, "ranking, first route, heavy update and exactly one compaction anchor");
      assert.equal(harness.compacted.length, 1, "the compaction terminal event does not open another cost attempt");
    } finally {
      await cleanup();
    }
  });
}
