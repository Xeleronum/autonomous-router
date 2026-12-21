// The contract between the two parts of the plugin: the server part registers these methods and
// publishes the event, the TUI part calls and subscribes through its client. One shared module,
// imported by both — deliberately not named rpc.ts, because the host resolves an rpc.* entrypoint
// out of a plugin directory, and this module is a library, not an entrypoint.
//
// The rpc wire type accepts the Standard Schema only, so every schema here goes through
// `Schema.toStandardSchemaV1`: it wraps the effect schema and keeps it in the intersection, which
// preserves the exact decoded types on both sides of the bridge.
import { Rpc } from "@opencode/plugin";
import { Schema } from "effect";

// One model of the manager's columns: what it is, and the facts of the line about it under the lists.
const ModelRow = Schema.Struct({
  ref: Schema.String,
  name: Schema.String,
  provider: Schema.String,
  // Ready to show: "free", or the input and output prices per million tokens.
  price: Schema.String,
  context: Schema.Number,
  efforts: Schema.Array(Schema.String),
  cooling: Schema.optional(Schema.Number),
  // The user's own note on where the model is strong; absent when there is none.
  note: Schema.optional(Schema.String),
});

const DispatcherReply = Schema.toStandardSchemaV1(
  Schema.Struct({
    text: Schema.String,
    current: Schema.String,
    choices: Schema.Array(Schema.Struct({ ref: Schema.String, label: Schema.String })),
  }),
);

export const ROUTER_RPC = Rpc.define({
  id: "autonomous-router",
  methods: {
    status: {
      // The full report, the same text the router_control tool answers with.
      input: Schema.toStandardSchemaV1(Schema.Struct({ sessionID: Schema.optional(Schema.String) })),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String })),
    },
    reload: {
      // Re-read the project options in the server process, without reloading the whole location.
      input: Schema.toStandardSchemaV1(Schema.Struct({})),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String, ok: Schema.Boolean })),
    },
    line: {
      // The compact one-line form for the status slots of the TUI; `paused` labels the menu's
      // pause/resume item before it opens.
      input: Schema.toStandardSchemaV1(Schema.Struct({ sessionID: Schema.optional(Schema.String) })),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String, paused: Schema.optional(Schema.Boolean) })),
    },
    pause: {
      input: Schema.toStandardSchemaV1(Schema.Struct({})),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String })),
    },
    resume: {
      input: Schema.toStandardSchemaV1(Schema.Struct({})),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String })),
    },
    auto: {
      // Engage the active session on its current model, then ask for an immediate route.
      input: Schema.toStandardSchemaV1(Schema.Struct({ sessionID: Schema.String })),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String, switched: Schema.Boolean, ok: Schema.Boolean })),
    },
    dispatcher: {
      // Without `ref` — the current choice with the picker's options; with it — the change itself.
      input: Schema.toStandardSchemaV1(Schema.Struct({ ref: Schema.optional(Schema.String) })),
      output: DispatcherReply,
    },
    dispatcherReset: {
      // Lift the per-project override explicitly; the configured default stands again.
      input: Schema.toStandardSchemaV1(Schema.Struct({})),
      output: DispatcherReply,
    },
    models: {
      // The manager's two columns: the active ladder and the models switched off. Both lists come cheap
      // first, like the ladder itself — the manager shows them the strong end up.
      input: Schema.toStandardSchemaV1(Schema.Struct({})),
      output: Schema.toStandardSchemaV1(
        Schema.Struct({
          active: Schema.Array(ModelRow),
          inactive: Schema.Array(ModelRow),
          customized: Schema.Boolean,
        }),
      ),
    },
    modelToggle: {
      // Switch a model between the columns; it keeps its ladder place for when it comes back.
      input: Schema.toStandardSchemaV1(Schema.Struct({ ref: Schema.String })),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String })),
    },
    modelMove: {
      // Shift an active model one place along the ladder, named by the end it goes toward.
      input: Schema.toStandardSchemaV1(Schema.Struct({ ref: Schema.String, direction: Schema.Literals(["stronger", "cheaper"]) })),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String })),
    },
    modelsReset: {
      // Lift the whole per-project override; the configured and ranked ladder stands again.
      input: Schema.toStandardSchemaV1(Schema.Struct({})),
      output: Schema.toStandardSchemaV1(Schema.Struct({ text: Schema.String })),
    },
  },
  events: {
    changed: {
      schema: Schema.toStandardSchemaV1(
        Schema.Struct({
          at: Schema.Number,
          kind: Schema.Literals(["pause", "resume", "switch", "cool", "dispatcher", "models", "reload"]),
          text: Schema.optional(Schema.String),
          sessionID: Schema.optional(Schema.String),
        }),
      ),
    },
  },
});

export type RouterRpc = typeof ROUTER_RPC;
