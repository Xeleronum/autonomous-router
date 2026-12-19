// Integration tests: the whole plugin runs against the fake Context from harness.ts.
import test from "node:test";
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import plugin from "../.opencode/plugins/autonomous-router/server.ts";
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

test("an agent with a model of its own is left alone, whatever explicitModel says", async () => {
  for (const explicitModel of ["learn", "keep", "ignore"] as const) {
    const { harness, cleanup } = await world({
      agents: [{ id: "plan", model: { providerID: "test", id: "big" } }],
      options: { explicitModel },
    });
    try {
      harness.addSession({ id: "s1", agent: "plan" });
      await harness.firePrompt("s1", "Fix the bug");
      assert.deepEqual(harness.switched, [], explicitModel);
    } finally {
      await cleanup();
    }
  }
});

const startKey = (directory: string, agent = "") => `start:${JSON.stringify([directory, agent])}`;

test("the model new sessions start on is learned: a new one is a choice by hand", async () => {
  const { harness, cleanup } = await world();
  try {
    // The TUI creates every session with the model its picker shows. The first one teaches the router.
    harness.addSession({ id: "s1", model: { providerID: "test", id: "mid", variant: "high" } });
    await harness.firePrompt("s1", "Fix the bug");
    assert.equal(harness.switched.length, 0, "the first session of a project is left alone");
    assert.equal(harness.storage.get(startKey(harness.directory)), "test/mid#high");
    // The same starting model again: routed, and the router's own switches do not re-teach it.
    harness.addSession({ id: "s2", model: { providerID: "test", id: "mid", variant: "high" } });
    await harness.firePrompt("s2", "Fix the bug");
    assert.deepEqual(harness.switched[0]?.model, { providerID: "test", id: "tiny", variant: "low" });
    assert.equal(harness.storage.get(startKey(harness.directory)), "test/mid#high");
    // Another starting model: a choice by hand, left alone, and it re-teaches.
    harness.addSession({ id: "s3", model: { providerID: "test", id: "big" } });
    await harness.firePrompt("s3", "Fix the bug");
    assert.equal(harness.switched.length, 1, "a session on a model picked by hand is left alone");
    assert.equal(harness.storage.get(startKey(harness.directory)), "test/big");
    harness.addSession({ id: "s4", model: { providerID: "test", id: "big" } });
    await harness.firePrompt("s4", "Fix the bug");
    assert.equal(harness.switched.length, 2, "the model seen before is routed from its second session");
    harness.addSession({ id: "s5", model: { providerID: "test", id: "mid", variant: "high" } });
    await harness.firePrompt("s5", "Fix the bug");
    assert.equal(harness.switched.length, 2, "the previous starting model is a choice again");
    // A variant counts: the same model at another effort was picked by hand too.
    harness.addSession({ id: "s6", model: { providerID: "test", id: "mid", variant: "low" } });
    await harness.firePrompt("s6", "Fix the bug");
    assert.equal(harness.switched.length, 2);
    // The client that leaves the choice to the host is always routed.
    harness.addSession({ id: "headless" });
    await harness.firePrompt("headless", "Fix the bug");
    assert.equal(harness.switched.length, 3);
  } finally {
    await cleanup();
  }
});

test("starting models are learned per project", async () => {
  const { harness, cleanup } = await world();
  try {
    harness.addSession({ id: "a1", model: { providerID: "test", id: "mid" } });
    await harness.firePrompt("a1", "Fix the bug");
    const elsewhere = await makeHarness({ models: MODELS });
    harness.addSession({ id: "b1", model: { providerID: "test", id: "mid" } });
    (harness.sessions.get("b1") as Record<string, unknown>).location = { directory: elsewhere.directory };
    await harness.firePrompt("b1", "Fix the bug");
    assert.equal(harness.switched.length, 0, "the other project has its own starting model to learn");
    harness.addSession({ id: "b2", model: { providerID: "test", id: "mid" } });
    (harness.sessions.get("b2") as Record<string, unknown>).location = { directory: elsewhere.directory };
    await harness.firePrompt("b2", "Fix the bug");
    assert.equal(harness.switched.length, 1, "and is routed from its second session");
  } finally {
    await cleanup();
  }
});

test("explicitModel keep and ignore", async () => {
  const keep = await world({ options: { explicitModel: "keep" } });
  try {
    keep.harness.addSession({ id: "s1", model: { providerID: "test", id: "mid" } });
    await keep.harness.firePrompt("s1", "Fix the bug");
    keep.harness.addSession({ id: "s2", model: { providerID: "test", id: "mid" } });
    await keep.harness.firePrompt("s2", "Fix the bug");
    assert.equal(keep.harness.switched.length, 0, "a model asked for by hand is never routed");
    keep.harness.addSession({ id: "s3" });
    await keep.harness.firePrompt("s3", "Fix the bug");
    assert.equal(keep.harness.switched.length, 1, "a session without a model is routed");
    assert.equal(keep.harness.storage.has(startKey(keep.harness.directory)), false, "nothing to learn in this mode");
  } finally {
    await keep.cleanup();
  }
  const ignore = await world({ options: { explicitModel: "ignore" } });
  try {
    ignore.harness.addSession({ id: "s1", model: { providerID: "test", id: "big" } });
    await ignore.harness.firePrompt("s1", "Fix the bug");
    assert.equal(ignore.harness.switched.length, 1, "every new session is routed");
  } finally {
    await ignore.cleanup();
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
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "still harder" }, "s1"), /A \/compact would shrink/);
    assert.equal(harness.compacted.length, 1);
    // A new execution clears the flag too: a compaction that never landed must not lock the path.
    harness.emit("session.execution.started", { sessionID: "s1" });
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "still harder" }, "s1"), /A compaction is queued/);
    assert.equal(harness.compacted.length, 2);
    // The compaction anchor clears the flag as well: a still-blocked ask can queue again.
    harness.emit("session.compaction.ended", { sessionID: "s1", text: "the summary" });
    await harness.settle();
    // The next request measures the compacted context again. If it is still too large, the cleared flag
    // permits another handoff; without this hook the estimate is simply unknown, not "still blocked".
    await harness.fireContext("s1", [{ role: "user", content: "x".repeat(90_000) }]);
    assert.match(await harness.callTool("adjust_cognition", { direction: "up", reason: "still harder" }, "s1"), /A compaction is queued/);
    assert.equal(harness.compacted.length, 3);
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
    assert.match(left, /This session is not routed: it starts on test\/big, a starting model not seen in this project before\./);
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

test("a session on a model picked by hand is told once that it is not routed", async () => {
  const { harness, cleanup } = await world({ options: { llmDispatcher: false } });
  try {
    harness.addSession({ id: "s1", model: { providerID: "test", id: "big" } });
    await harness.firePrompt("s1", "Fix the bug");
    const system: Array<{ type: "text"; text: string }> = [];
    await harness.fireContext("s1", [], system);
    assert.equal(system.length, 1);
    assert.match(system[0]?.text ?? "", /starts on test\/big, a model the router has not seen new sessions start on/);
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
    assert.match(prompt, /work that remains/);
    assert.match(prompt, /Summary of the context so far:\nThe session builds a streaming facade/);
    assert.match(prompt, /First message:\nBuild a per-file flush helper/);
    assert.match(prompt, /now on place #0 at effort low/);
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /Re-routes at anchors: 1\./);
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
    assert.match(await harness.callTool("adjust_cognition", { direction: "status" }, "s1"), /Re-routes at anchors: 0\./);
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

test("the briefing is written at the execution end and feeds the re-route prompt", async () => {
  const { harness, cleanup } = await world({
    generate: scripted('{"model":0,"level":"low"}', "Build a streaming facade with a locale fallback for the logger", '{"model":2,"level":"high"}'),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Continue the logger work\nwith care");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    // The briefing call carries the bounded messages and stores the sanitized one-line answer in the mark.
    assert.match(harness.generateCalls[2]?.prompt ?? "", /Write one line describing the task/);
    assert.match(harness.generateCalls[2]?.prompt ?? "", /Continue the logger work/);
    assert.deepEqual(harness.generateCalls[2]?.model, { providerID: "test", id: "tiny", variant: "high" }, "the briefing uses the configured dispatcher effort");
    const mark = harness.storage.get("route:s1") as Record<string, unknown>;
    assert.equal(mark.briefing, "Build a streaming facade with a locale fallback for the logger");
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "A summary." });
    await harness.settle();
    assert.match(harness.generateCalls[3]?.prompt ?? "", /Task so far: Build a streaming facade with a locale fallback/);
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

// The rate-limit fallback: the failing model goes cooling, its session moves down at once, the hysteresis of
// the tool is not spent. Quota is account-wide, so a mark from one session protects the others.

test("a rate limit marks the model cooling and moves the session down without spending the budget", async () => {
  const { harness, cleanup } = await world({ options: { cooldownMs: 60_000 }, generate: scripted('{"model":2,"level":"high"}') });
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
    // A session that starts on big is not routed, but its quota failure still marks the model.
    harness.addSession({ id: "s2", model: { providerID: "test", id: "big", variant: "high" } });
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
  const { harness, cleanup } = await world();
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
    harness.addSession({ id: "s2", model: { providerID: "test", id: "big", variant: "high" } });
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

test("pause and resume are idempotent", async () => {
  const { harness, cleanup } = await world();
  try {
    assert.match(await harness.callTool("router_control", { action: "pause" }, "x"), /The router is paused/);
    assert.match(await harness.callTool("router_control", { action: "pause" }, "x"), /already paused since \d\d:\d\d/);
    assert.match(await harness.callTool("router_control", { action: "resume" }, "x"), /The router resumes/);
    assert.match(await harness.callTool("router_control", { action: "resume" }, "x"), /already running/);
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

test("the rpc bridge registers the five methods and answers like the tool does", async () => {
  const { harness, cleanup } = await world();
  try {
    assert.ok(harness.rpcs.has("autonomous-router"), "the bridge is registered under the plugin id");
    const handlers = harness.rpcs.get("autonomous-router")?.handlers;
    assert.ok(handlers, "the handlers are reachable");
    assert.deepEqual(Object.keys(handlers).sort(), ["dispatcher", "line", "modelMove", "modelToggle", "models", "modelsReset", "pause", "resume", "status"]);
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
        : input.prompt.includes("already under way")
          ? gate.promise.then(() => '{"model":2,"level":"high"}')
          : Promise.resolve(DEFAULT_GENERATE),
  });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start tiny");
    harness.emit("session.compaction.ended", { sessionID: "s1", reason: "auto", text: "Summary" });
    await harness.settle();
    assert.ok(harness.generateCalls.some((call) => call.prompt.includes("already under way")), "the reroute is waiting");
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
      if (input.prompt.includes("Write one line describing")) return gate.promise.then(() => "A long enough task briefing");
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
    assert.ok(harness.generateCalls.some((call) => call.prompt.includes("Write one line describing")), "the briefing is pending");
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

test("briefing: false suppresses the post-execution dispatcher request", async () => {
  const { harness, cleanup } = await world({ options: { briefing: false } });
  try {
    harness.addSession({ id: "s1" });
    await harness.firePrompt("s1", "Start");
    harness.emit("session.execution.started", { sessionID: "s1" });
    harness.emit("session.execution.succeeded", { sessionID: "s1" });
    await harness.settle();
    assert.equal(harness.generateCalls.length, 2, "only ranking and the first route");
  } finally {
    await cleanup();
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
    harness.addSession({ id: "s0", model: { providerID: "test", id: "tiny", variant: "low" } });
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
      if (input.prompt.includes("Write one line describing")) {
        briefings += 1;
        return briefings === 1 ? gate.promise.then(() => "The first briefing is stale") : Promise.resolve("The latest briefing wins");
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

test("prompt repair waits for active steering and rechecks instead of disappearing", async () => {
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
        : input.prompt.includes("already under way")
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
    assert.equal(promptDone, false, "the prompt waits for the active reroute and its repair recheck");
    gate.open();
    await prompting;
    assert.deepEqual(harness.switched.at(-1)?.model, { providerID: "test", id: "see", variant: "low" });
    assert.equal(harness.switched.length, 2, "the reroute fixed the media; no duplicate repair switch followed");
  } finally {
    gate.open();
    await cleanup();
  }
});
