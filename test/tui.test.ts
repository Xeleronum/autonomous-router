// Unit tests of the TUI's pure slash-command parser.
import test from "node:test";
import assert from "node:assert/strict";
import { parseRouterCommand } from "../.opencode/plugins/autonomous-router/tui.ts";

test("router commands match case-insensitively", () => {
  assert.deepEqual(parseRouterCommand("  MoDeLs  "), { action: "models" });
  assert.deepEqual(parseRouterCommand("MODELS   RESET"), { action: "modelsReset" });
  assert.deepEqual(parseRouterCommand("ReLoAd"), { action: "reload" });
  assert.deepEqual(parseRouterCommand("StAtUs"), { action: "status" });
  assert.deepEqual(parseRouterCommand("PAUSE"), { action: "pause" });
  assert.deepEqual(parseRouterCommand("ReSuMe"), { action: "resume" });
  assert.deepEqual(parseRouterCommand("AuTo"), { action: "auto" });
  assert.deepEqual(parseRouterCommand("DISPATCHER"), { action: "dispatcher" });
  assert.deepEqual(parseRouterCommand("DiSpAtChEr   ReSeT"), { action: "dispatcherReset" });
});

test("a dispatcher reference keeps its original case", () => {
  assert.deepEqual(parseRouterCommand("  DiSpAtChEr   AcMe/Reasoner-XL  "), {
    action: "setDispatcher",
    ref: "AcMe/Reasoner-XL",
  });
  assert.deepEqual(parseRouterCommand("dispatcher\tAnotherProvider/Model"), {
    action: "setDispatcher",
    ref: "AnotherProvider/Model",
  });
});

test("empty and unknown arguments open the menu", () => {
  assert.deepEqual(parseRouterCommand(undefined), { action: "menu" });
  assert.deepEqual(parseRouterCommand("   "), { action: "menu" });
  assert.deepEqual(parseRouterCommand("unknown"), { action: "menu" });
});
