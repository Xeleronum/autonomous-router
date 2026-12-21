// The published JSON Schema and the runtime normalizer are one public contract.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { normalizeOptions } from "../.opencode/plugins/autonomous-router/server.ts";

interface PropertySchema {
  type?: string;
  default?: unknown;
  enum?: unknown[];
  minimum?: number;
  maximum?: number;
}

interface SchemaDocument {
  additionalProperties: boolean;
  properties: Record<string, PropertySchema>;
}

const schema: SchemaDocument = JSON.parse(readFileSync(new URL("../autonomous-router.schema.json", import.meta.url), "utf8"));
const configurable = Object.entries(schema.properties).filter(([key]) => key !== "$schema" && key !== "explicitModel");

test("schema keys and defaults describe the normalized options", () => {
  assert.equal(schema.additionalProperties, false);
  const baseline = normalizeOptions({});
  assert.deepEqual(configurable.map(([key]) => key).sort(), Object.keys(baseline.options).sort());

  const defaults: Record<string, unknown> = {};
  for (const [key, property] of configurable) if ("default" in property) defaults[key] = property.default;
  const normalized = normalizeOptions(defaults);
  assert.deepEqual(normalized.options, baseline.options);
  assert.deepEqual(normalized.problems, []);
  assert.deepEqual(normalized.warnings, []);

  const unknown = normalizeOptions({ notAnOption: true });
  assert.equal(unknown.problems.length, 1);
  assert.match(unknown.problems[0], /unknown option/);
});

test("schema numeric bounds are the bounds applied by the normalizer", () => {
  for (const [key, property] of configurable) {
    if (property.minimum === undefined || property.maximum === undefined) continue;
    for (const [boundary, outside] of [
      [property.minimum, property.minimum - 1],
      [property.maximum, property.maximum + 1],
    ] as const) {
      const normalized = normalizeOptions({ [key]: outside });
      assert.equal(normalized.options[key as keyof typeof normalized.options], boundary, `${key} clamps to ${boundary}`);
      assert.deepEqual(normalized.problems, [], `${key} accepts a finite out-of-range number`);
      assert.ok(normalized.warnings.some((warning) => warning.includes("clamped")), `${key} reports the clamp`);
    }
  }
});

test("schema enums and the fallback place match runtime validation", () => {
  for (const [key, property] of configurable) {
    if (!property.enum) continue;
    for (const value of property.enum) {
      const normalized = normalizeOptions({ [key]: value });
      assert.equal(normalized.options[key as keyof typeof normalized.options], value);
      assert.deepEqual(normalized.problems, []);
    }
    assert.equal(normalizeOptions({ [key]: "not-in-the-enum" }).problems.length, 1);
  }

  assert.equal(normalizeOptions({ fallbackPlace: -1 }).problems.length, 1);
  assert.equal(normalizeOptions({ fallbackPlace: 1.5 }).problems.length, 1);
  assert.equal(normalizeOptions({ fallbackPlace: Number.MAX_SAFE_INTEGER }).options.fallbackPlace, Number.MAX_SAFE_INTEGER);
});
