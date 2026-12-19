# autonomous-router — agent instructions

Reply in Russian. Artifacts are single-language: code, comments and dev docs (this file) in English. No translated copies.

## Purpose

An OpenCode plugin that picks the model and the reasoning effort per task while preserving Prompt Caching: a cold step after a switch costs several warm ones, so the effort changes first, the model only past the scale's edge. `Level` (`low|medium|high`) is the router's abstraction, `variant` the provider's real id; `LEVEL_OF_VARIANT` maps them.

- Host: OpenCode >= 2.4.3; 0 errors against `@opencode/plugin` 2.4.3, 2.4.6, 2.5.1; live in 2.5.1 and 2.4.3. Nothing 2.5.1-only: `ctx.experimental.push`, the `"form"` hook domain, `http.request.response`.
- Not implemented by choice: cheap auxiliary requests (needs `experimental.*`); the compaction handoff is implemented as the window-blocked tool path — `ctx.session.compact` is a plain API since 2.4.3.
- Host limits: plugin output dropped without `--print-logs`; an effort change keeps the cache only on some providers; a Windows exit code is reliable only for a single command.
- No linter, no build — the `.ts` loads directly; the source of truth is the `.ts`.

## Structure

| Path | Contents |
|:--|:--|
| `.opencode/plugins/autonomous-router/` | The plugin as a directory: `server.ts` — the whole server part (`Plugin.define`; pure functions exported for tests), `tui.ts` — the TUI part (status line, toasts, commands), `bridge.ts` — the shared rpc contract |
| `test/` | `node --test`: `pure.test.ts` (pure functions), `router.test.ts` (whole plugin on `harness.ts`'s fake `Plugin.Context`) |
| `package.json`, `tsconfig.json` | `@opencode/plugin` pinned to exactly 2.5.1; `strict`, `noEmit` |
| `.zcode/plans/` | Local plans (gitignored) |

## Commands

- `npm install` — Node 24 + npm; no Bun/pnpm (missing tools may be installed). No `Bun.*` API.
- `npm run typecheck` — `tsc --noEmit` (TS 7); after every code change; expected exit 0.
- `npm test` — `node --test` over `test/**/*.test.ts`; expected: all pass.
- A new `.ts` is checked only via `include` or an import from a listed file.
- Lower bound: compile the plugin in a scratch dir with `@opencode/plugin@2.4.3`, `effect@4.1.0`, `typescript@7`, and the TUI type deps at the matching-era versions (`solid-js`, `@opentui/core`, `@opentui/solid`, `@opencode/theme`; 2.4.3 pins the theme exactly) — 0 errors.
- Router output: `opencode run --standalone --print-logs` or `OPENCODE_PRINT_LOGS=1`; else dropped. Tool `status` always works.

## SDK: dos and don'ts

- 2.x API only (`@opencode/plugin`): `Plugin.define()` + registration through the context. An old-style hooks-object plugin file is not registered, and the compiler rejects its calls.
- Hooks: `ctx.session.hook()`, `ctx.tool.hook()`; tools: `ctx.tool.transform(editor => editor.add(...))`, schema on `Schema` from `effect`; a directly callable tool needs `options: { codemode: false }`.
- `effect`: peer + dev dependency, one copy (4.1.0), never bundled.
- `ctx.experimental.*` shifts between minors (hence the exact pin); `ctx.generate` is deprecated; API methods take `{ signal }` second — an aborted `generate.text` rejects and closes the request.
- `ctx.model.list()`: typed `Model.Info[]`, no casts; check catalog fields against `@opencode/schema/model`. `generate.decisions` is not for chat models — the dispatcher is `generate.text` + JSON.
- The model list is incomplete at load: never build the catalog in `setup`.

## Router rules

- **Strict typing** — no weakened `strict`, `any`, `@ts-ignore`, `as unknown as`; the only casts are the test double's.
- **No hardcoded models** — list, prices, variants only from `ctx.model.list()`; `LEVEL_OF_VARIANT` is the single variant table; unfamiliar variants ignored.
- **The ladder order by precedence** — `ladder` (whole explicit order) → `tiers` (old three slots) → the dispatcher model's ranking, cached in storage per model set (`pool` limits the universe, `notes` speaks for a model) → price as the fallback; a ranking answer must be a permutation of the exact keys; no order → nothing routes, the session is told why. The price fallback uses only the catalog's base input/output API prices, never subscription quota multipliers, cached-input discounts or off-peak windows: a tariff-specific order belongs to `ladder`, model strengths to `notes`.
- **Only an existing variant** — the wanted level maps to the nearest rung (`nearestRung`). A dispatcher decision may add an exact `variant`, but only one listed by the chosen model whose `LEVEL_OF_VARIANT` agrees with `level`; an invalid one is off-schema, never repaired. After a media/cooling/window snap to another model, that exact id is used only if present there, else the final model's nearest rung decides.
- **A hook error tears the turn** — every body catches itself, `console.error("[autonomous-router] …")`; failure = no route, not a stop.
- **Rung before model** — `move()` steps along the current model's scale (`stepPosition`); the neighbor only past its edge, skipping one with a smaller context window than the session's context, one the session's media does not fit (`covers`, reason "media"), or one cooling from a rate limit. A model hop keeps the current exact variant id when the neighbor has it (`max → max`), else uses `nearestRung`. A window-blocked up is the handoff case (`compactHandoff`): the router queues a compaction (`delivery: "queue"`, once per turn) and the anchor re-decides; off or repeated — the reply tells the model to suggest /compact.
- **Media is a hard fact of the host** — kinds from the attachments (`mediaKinds` at the prompt hook, `mimeKinds` at the context hook), capability from `capabilities.input`; empty inputs = the host does not know, nothing is assumed either way. It gates `stepPosition`/`fallbackIndex` and slides the dispatcher's pick (`snapToCapable`); the kinds ride the mark. Capabilities are never copied into the plugin: what the catalog lacks is declared in opencode.json (`provider.<id>.models.<modelID>.capabilities` works for built-in providers too) — a private copy would rot.
- **A 429 cools the model** (`rateLimitFallback`) — `session.execution.failed` carries the status, text and `retryAfterMs`; the mark is account-wide (any session's failure protects the rest), the hit session steps down at once — a repair: no switch budget, no cooldown; host retries untouched.
- **Hysteresis** — ≤ `maxSwitchesPerTurn` (2) per turn, `cooldownMs` (120 s) between, from the first switch; the counter is the tool's. A turn is an execution (`session.execution.started`), not a message: `delivery` can't tell them apart; headless first message = `steer`.
- **A manual choice wins** — on mismatch with the last applied model the router stops steering for good and records it; `variant: "default"` = no variant, not a change.
- **The start is learned** (`explicitModel: "learn"`) — per project+agent, the model new sessions start on is remembered (the TUI starts every session with the picker's model; `ctx.model.default()` = the newest session's); on it — routed, on another — left alone and re-taught.
- **Children not routed** (`routeChildren: false`); a fork has no `parentID` but a `fork` field.
- **The tool list opens the cacheable prefix** — the tools register once at setup and never change: `adjust_cognition` always (unless `tool: false`), `router_control` unless `control: false`.
- **The dispatcher is on the critical path** — timeout (`dispatcherTimeoutMs`, 60 s) via abort signal + JSON parsing; the answer is a ladder place + level + optional exact variant (`{"model":N,"level":…,"variant":…}`), with Level-only answers kept valid; no answer → the neutral default (lowest place at low), at an anchor → no change; failures logged. Every auxiliary call (ranking, route, reroute, briefing) carries the `dispatcherLevel` (default `high`) resolved through `nearestRung` on the actual dispatcher model — never an inherited provider default such as implicit `max`; a fixed-effort model gets no variant. Status and the footer show the dispatcher's actual `#variant`. This removes variant uncertainty, not a substitute for measuring auxiliary tokens and cost.
- **Only router-written data enters the dispatcher prompt** — models as numbered places with prices, window, inputs, notes, cooling marks and media-blind marks, memory as places with outcome and steps; free text would be an instruction. No release dates: `notes` is the channel for "where a model is strong". The harness goes in as facts: the agent id, the mentioned skills with the user's own descriptions (config text, sanitized like a note), tool/MCP counts at the anchors; tool and MCP descriptions are never read.
- **The route is revisited at the anchors** — `session.compaction.ended`, `session.agent.selected`: the dispatcher is re-asked (briefing, compaction summary, first/latest message). The prefix is dead there anyway → no turn budget spent; no answer → nothing changes; an agent with its own model releases the session.
- **The briefing is the one model-written string in a prompt** — one line per execution by the dispatcher model, sanitized, ≤160 chars, kept in the mark. `reroute: false` / `briefing: false` disable.
- **User-facing facts not on stderr** — a first-turn `notices` line + the tools' `status`.
- **The pause stops the steering, nothing else** — `router_control` `pause`/`resume` (idempotent), the flag in storage (`paused:<directory>`) survives a reload. On pause: no `switchModel`, no dispatcher calls, no anchor re-routes, no notices; the counters, the memory writes and the cooling marks keep working (a 429 still protects the account, but nothing moves). A turn under way finishes on its current model; a manual change is detected at the first message after the resume.
- **The dispatcher is a per-project runtime choice too** — `dispatcher:<directory>` in the storage keeps the UI's override of the `dispatcher` option; every consumer reads `effectiveDispatcher()` (the override, else the option). Picking the configured default in the UI lifts the override; invalid refs are refused at the rpc border. The picker opens over `/router dispatcher`, the `/router` menu or the palette command and reads the catalog fresh — unless paused (the pause promises no calls).
- **The models are a per-project runtime choice too** — `models:<directory>` keeps the UI's override: `disabled` (switched-off models) and `order` (the snapshot of the last hand arrangement). `withOverride` (pure) filters and rearranges the ladder and runs last in `refreshCatalog`; `byKey`/`candidates` stay whole, so a session left on a switched-off model is let go by the ordinary off-ladder rules (`move` refuses, `repair` does not fire), the dispatcher's decision space and the picker shrink with the ladder, and a re-enabled model returns to its snapshot place (new models append, stale snapshot refs are ignored). The override wins over the `ladder` option while it exists; `/router models reset` (or the rpc `modelsReset`) lifts it. The footer line shows `models kept/whole` while an override stands.
- **The TUI part is another process** — `server.ts` and `tui.ts` run in different processes and share only `bridge.ts`, the rpc contract (`rpc.ts` re-exports it under the host's `rpc.*` entrypoint name). `tui.ts` imports `@opencode/plugin/tui`, `@opentui/solid/jsx-runtime` and the bridge: a bare string type-checks as `JSX.Element` but the reconciler mounts only components — render through `jsx("text", { children })` of the host's own runtime. The host redirects `solid-js`, `@opentui`, `effect` and `@opencode/plugin` to its copies, so no second Solid instance is possible. The rpc wire accepts the Standard Schema only — the bridge's schemas go through `Schema.toStandardSchemaV1`, which keeps the decoded types exact. Three live facts: the TUI's first rpc read races the server part's setup and is refused (`rpc.unavailable`) — the first read retries quietly until it lands; the keymap layer needs `mode: "global"` — a layer in the default base mode is inactive while the prompt is being typed in, and the slash menu and the palette list only the layers active in the current mode; do not call `layer` inside `createRoot` — it throws `Keymap.Provider is missing`, the layer wants the plugin's own reactive scope. `/router` without an argument opens an action menu — Models, pause/resume (relabeled by the `paused` flag the `line` rpc carries), the dispatcher picker; the typed arguments stay for the hands-on habit. Models is the manager, a custom `dialog.show`: the look of the host's own dialogs (bold title, the tokens of `ctx.theme.surface("dialog")`, the selected row on `background.selection`), two columns with the strong end up — the rpc stays cheap-first like the ladder, the reversal is the display's alone — as many rows as the terminal has room for, and a muted facts line about the model under the cursor with the user's `notes` line under it when there is one (the catalog carries no descriptions, and the router invents none). One cursor walks both lists; it is the model's ref, so a toggle or a move carries it along. The keys are alike on a Russian and an English layout: tab / shift+tab walk, space or return toggles, `-` / `=` move one place toward the cheaper / the stronger end (the rpc names the end, never a signed delta), esc closes; `/router models reset` lifts the override. Live facts of a custom dialog: the host sizes the panel its own way — `ctx.ui.dialog.set({ size: "xlarge", centered: true })` gives it the whole terminal, and its width is known only after the first layout (read the root's `width` in a `ref`, then lay out); of the keyboard only tab, space, escape, return, the digits and the punctuation reach the layer — the arrows, the letters and the ctrl-chords are consumed whatever the layer's priority, and return needs the root `focusable` and focused; `,` aliases `.`; the dialog does not close on escape by itself — the close is ours (`ctx.ui.dialog.clear()`); mouse clicks on the rows are not delivered; a dialog left open across a plugin reload keeps the closures of the old code — restart the TUI before judging a frame. Plugin directories under `.opencode/plugins/` are auto-discovered — no config entry, that would double-load.

## State and races

- Route in the session record (`switchModel`), counters in an in-process `Map`, a storage mark (`route:<sessionID>`) survives reloads without a second switch; marks dropped past 500, oldest first.
- No counters shared between parent and children.
- `move()` holds the session (`state.moving`): parallel calls get one switch. Keep it.
- One ladder reference per switch (`refreshCatalog` rebuilds on the fly); address models as `providerID/modelID`, never an index across an `await`.
- A vanished model is repaired at the next message (`repair`), or the turn fails.
- Memory: one key per session (`memory:<sessionID>`), written at execution end (`succeeded|failed|interrupted`); `session.idle` is dead. Nothing read-changed-written across sessions; no compare-and-swap in `ctx.storage`.
- The pause is one key per project (`paused:<directory>`, `{schema, pausedAt}`), read once at setup; a damaged value means "not paused" and is overwritten at the next change. `ctx.options` cannot be mutated at runtime — the toggle lives in the flag, not in options.
- The loop catches per event: a failed write costs one record.
- No shared `.opencode/router-memory.json`; file state only via atomic write (temp + `rename`).

## The tools

- **`adjust_cognition`** (the model's): in-session self-regulation — `direction: "up"|"down"|"status"` + `reason` (required for up/down, one concrete sign; enters neither memory nor the dispatcher). The router picks the change — next rung of the same model first; a specific model cannot be requested. A call costs two full steps (+ a cold one if the model changes); when-to-call guidance lives in the tool description. Refuses up/down while paused; `status` always answers. A window-blocked up answers with the handoff: a queued compaction (`compactHandoff`) or the advice to suggest /compact.
- **`router_control`** (human-facing, `control: true`): `action: "status"|"pause"|"resume"`. Its status is the fresh one — it may read the catalog (a ranking call on a cold process), never does so on pause; it shows what `adjust_cognition`'s does not: the pause, the effort level, the dispatcher model with its last call (kind, outcome, latency), prices on the ladder, the cooldown seconds left, the cooling minutes left. Pause/resume are idempotent; the description tells the model to call only when the user asks. A single-file plugin cannot carry a TUI part (the host resolves a `tui` entry only for a directory plugin), so this tool is the whole user-facing control surface for now.

## Conventions

- Options arrive untyped, checked and merged with `DEFAULTS` in `normalizeOptions`; a bad value reported and ignored. New option → `DEFAULTS` + check + a row in the README's options table.
- Auto-discovered plugins get empty `ctx.options`: the single-file form reads `.opencode/autonomous-router.json`; the directory form takes them from the configuration (wins per key).
- The plugin never reads the message's words or judges the task: start = dispatcher (else neutral default); up = the model's, via the tool.
- LF (`core.autocrlf=true`, no `.gitattributes`); edit with an editor, never shell replacement — a shell eats backslashes.
