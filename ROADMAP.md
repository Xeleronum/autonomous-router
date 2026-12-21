# autonomous-router roadmap

This roadmap turns the initial public release into a measurable, reliable routing product without weakening its cache-first design or its OpenCode compatibility floor.

Releases are ordered by evidence and readiness, not calendar dates. Each stage has an exit criterion; later work does not justify skipping an earlier correctness gate.

The synchronized sequence is **0.1.x audit correctness → 0.2.0 explicit effort/variants → 0.2.1 configured-directory docs/diagnostics → 0.3.0 production reliability/measurement/privacy → 0.4.0 explainability/routing quality → 0.5.0 UX/distribution → 1.0 stabilization**.

## Starting point

The initial public 0.1.0 release included the model ladder, reasoning-effort levels, an LLM dispatcher, cache-aware switching, media/context/rate-limit handling, compaction handoff, persistent pause and project overrides, observation and memory, RPC/TUI controls, 101 tests, and a basic CI workflow.

A static audit then identified behavior that the original tests did not cover. The audit bugfix and a scoped effort/variant package are now implemented on the development branch, in that order. The coordinated handoff reports 137/137 passing tests, successful typecheck and diff checks, and zero-error scratch compilation on OpenCode 2.4.3 and 2.4.6. No new live smoke has been run for the combined state, so implementation status must not be confused with completion of the live release gate.

Subsequent releases must demonstrate that routing improves the quality/cost/latency trade-off rather than assuming that it does. Explicit dispatcher effort removes variant uncertainty; it does not measure or prove auxiliary-request savings.

## Invariants

Every stage preserves these rules:

- Models, prices, variants, and capabilities come from OpenCode. The plugin does not grow a hardcoded provider catalog.
- Effort changes before the model; a model change happens at the scale's edge or at an anchor where the cached prefix is already dead.
- A manual model choice and pause win over automation. A hook or dispatcher failure must not fail the user's turn.
- OpenCode 2.4.3 remains the compatibility floor. The source `.ts` files load directly, without a build step.
- `server.ts` remains the server module; it is not split merely to reduce its line count.
- No hidden telemetry, mandatory external dashboard, or upload of private code for analytics.
- Unknown host facts stay unknown. The router does not invent media capabilities, token counts, or provider behavior.

## Production integration signal

A real corporate integration runs a vendored snapshot through the global `plugins[].package` configuration on OpenCode 2.4.3. The environment is a monorepo with many short headless sessions and OpenAI-compatible gateways; models.dev is disabled and the catalog has no prices. The integration verified filename-based server/TUI/RPC resolution and a clean local test/typecheck run on its snapshot. This is direct evidence for the configured-directory form on 2.4.3, but it does not replace live smoke of the current combined working tree.

| Production request | Roadmap disposition | Target |
|:--|:--|:--|
| Document configured-directory installation | Accept: entrypoints, per-key options precedence, and double-load prevention belong in user documentation | 0.2.1 |
| Make no-order guidance source-aware | Accept: name `plugins[].options.ladder` for configured options and the project JSON file for auto-discovery | 0.2.1 |
| Add a fallback when no order exists | Diagnose first; an explicit valid ladder already skips ranking. If a fallback is still needed, use an explicit eligible model with default `none`, not an undefined `cheapest` order in a price-free catalog | 0.3.0 |
| Cool models after connection errors/5xx | Accept as production reliability work, restricted to classified transient failures and consecutive-failure thresholds | 0.3.0 |
| Avoid dispatcher latency in short headless sessions | Document the existing no-dispatcher workaround, measure its trade-offs, then decide on an opt-in policy; do not equate short with simple by default | 0.3.0 measurement, 0.4.0 decision |
| Add an entrypoint manifest | Run a host-compatibility spike before adopting `package.json` exports; working filename conventions are not replaced on assumption | 0.5.0 |

## 0.1.x — audit correctness and release confidence · P0

**Status:** the audit bugfix is implemented on the development branch. Automated tests, typecheck, diff checks, and scratch compilation are reported green; the combined live-host smoke gate remains open.

This is a focused bugfix release. It introduces no new routing options.

### Protect asynchronous switches

- Immediately before `ctx.session.switchModel`, after every catalog or dispatcher await, recheck both `paused` and the session's current model.
- Apply the same small commit guard to `route`, `move`, `reroute`, `repair`, and `coolDown`. A stale operation must neither overwrite a manual choice nor save state for a switch that did not happen.
- Treat a session first seen while paused as deferred. After resume it can be routed even if `info.outcome` is already populated, but only after the ordinary manual-start checks.

### Make model eligibility consistent

- Add a small, pure, tested selector on top of the existing `snapToCapable`, `fallbackIndex`, `covers`, and `stepPosition` functions. Use the same cooling, media, and known-context rules in initial `route`, anchor `reroute`, and `repair`.
- Keep the down-only semantics of `fallbackIndex` for a 429 repair.
- Never select a model known to be cooling, incompatible with the session media, or too small for the known context. If no replacement qualifies, leave the session unmoved and expose the reason.
- Recheck the current model when an existing session gains an attachment. A MIME kind first learned in the context hook protects the next model call; it cannot retroactively change the request already being built.
- A context-blocked `down` move must not queue a compaction handoff. The handoff is exclusively for a blocked `up` move.

### Keep dispatcher waits out of the global event loop

- Keep counters, outcomes, and cooling updates sequential.
- Run `reroute` and `writeBriefing` as tracked background tasks with per-session deduplication, their own error handling, and cleanup. One session's dispatcher wait must not delay another session's 429 handling, memory write, or switch-budget reset.
- Make cold catalog refresh and ranking single-flight. Parallel first prompts for one model set should produce one ranking request and one cache write.
- While paused, an existing ranking cache may be read, but no new dispatcher request may be made. This includes model toggle, move, and reset paths on a cold process.

### Fix the remaining server defects

- A simple model disable followed by enable must not append a new order entry or move the model to the cheap end.
- `dispatcher: "cheapest"` must select the minimum-price available candidate through the existing price ordering, not the first entry returned by the host.
- `/router dispatcher <ref>` must recognize command words case-insensitively while preserving the original model ref. Validate a concrete ref against the catalog before saving it. While paused, make no fresh catalog call and refuse a ref that cannot be validated from an already loaded catalog.

### Fix RPC/TUI behavior and discoverability

- Preserve the model cursor across the first toggle or move and show meaningful RPC replies, including ladder-boundary replies.
- If a change event arrives during an active footer `line()` request, mark the line dirty and request it again after the current request settles. Ignore replies that complete after cleanup.
- Add the existing Status action to the `/router` menu. Expose loading, error, and stale states instead of presenting them as an empty router; offer model reset only when an override exists.
- Surface options-file read and parse failures through `/router status`, not only through logs that may be hidden by the host.

### Tests, compatibility, and documentation

- Add deferred dispatcher responses to the harness so pause/manual races, non-blocking event handling, and parallel cold ranking are deterministic tests.
- Cover cooling during initial route and reroute, late media, repair under media/context/cooling constraints, a paused session with a completed outcome, a mid-ladder disable/enable round trip, paused model operations, context-blocked down without handoff, cheapest dispatch on an unsorted catalog, mixed-case dispatcher refs, and `briefing: false`.
- Add coverage for `routeChildren: true`, `memoryLimit: 0`, malformed configuration and option precedence, concurrent moves in one session, and failures of individual host APIs. Coverage reports may locate missing branches, but a coverage percentage is not a release goal by itself.
- Keep the existing OpenCode 2.5.1 CI check and add scratch-directory checks for 2.4.3 and 2.4.6 with `effect@4.1.0`, TypeScript 7, and matching-era TUI dependencies. Do not churn the primary lockfile for the matrix.
- Document `reroute` and `briefing` separately, including the additional dispatcher request after an execution. Document `/router models`, numeric ranges, and configuration precedence.
- Document the current data flow now: which message excerpts reach the dispatcher and which excerpts are stored in route marks. A new retention option belongs to 0.3.0, not this bugfix release.
- Add `.vs/` to `.gitignore`.

**Exit criterion:** old and new tests pass; scratch compilation reports zero errors on 2.4.3 and 2.4.6; real-host smoke tests on the minimum and current OpenCode versions cover discovery, server setup, real RPC transport, and TUI loading; user-critical failures are visible without enabling hidden logs.

## 0.2.0 — explicit dispatcher effort and exact variants · P0

**Status:** implemented on the development branch after the audit bugfix. This is a separate minor release because it adds the public `dispatcherLevel` option; it is not part of the no-new-options 0.1.x scope.

This scoped package removes hidden provider-default effort, such as an implicit `max`, without hardcoding any provider, model, price, or scheduler behavior.

### Exact variants in dispatcher decisions

- Extend a dispatcher decision with an optional exact `variant` alongside `model` and `level`. Level-only answers remain valid.
- Accept an exact variant only when the selected model lists that rung and `LEVEL_OF_VARIANT[variant]` agrees with `level`. An unknown or mismatched variant makes the answer off-schema; it is never silently repaired.
- After a media, cooling, or window snap changes the final model, retain the exact id only if that model has it. Otherwise resolve the requested level through the final model's `nearestRung`.
- Preserve the existing fallback semantics: an invalid or absent initial decision uses the neutral default; an invalid or absent anchor decision changes nothing.

### Explicit effort for every auxiliary call

- Add `dispatcherLevel: "low" | "medium" | "high"` with default `high`, including option normalization, validation, and README documentation.
- Resolve that level through `nearestRung` on the actual dispatcher model for ranking, initial route, reroute, and briefing. A fixed-effort dispatcher receives no variant.
- Show the dispatcher's actual `#variant` in status and the footer. A missing medium rung follows the ordinary nearest-rung rule; an explicit high must not fall through to an inherited provider default such as `max`.

### Preserve exact variants across model hops

- When `stepPosition` crosses to a neighboring model, keep the current exact variant id when the neighbor has it (`max → max`); otherwise use `nearestRung`.
- Keep the existing rung-before-model order and all cooling/media/context gates. The route mark continues to store the applied ref; no storage migration is required.
- Extend the harness and pure/integration tests additively for exact `max`, legacy Level-only answers, fixed-effort dispatch, media snap fallback, reload restoration, model hops, and every auxiliary-call variant.

**Verification status:** the coordinated handoff reports 137/137 passing tests, successful typecheck and diff checks, and successful 2.4.3/2.4.6 scratch compilation. No new live smoke has been run.

**Exit criterion:** the automated checks remain green and a fresh live smoke confirms the explicit dispatcher variant, exact-decision handling, model hops, and reload behavior on the minimum and current hosts. Auxiliary token/cost measurement remains a separate 0.3.0 deliverable; explicit effort is not evidence of savings.

## 0.2.1 — configured-directory installation and no-order guidance · P1

**Status:** accepted from production feedback. This is a documentation/diagnostics patch with no new options.

- Document registration of an external plugin directory through global `plugins[].package`, including the resolved `server.ts`, `tui.ts`, and `rpc.ts` entrypoint names and the absence of a build step.
- Document that configured `options` reach the plugin and win per key over `.opencode/autonomous-router.json`. Warn against simultaneously registering the same plugin through configuration and leaving it under auto-discovered `.opencode/plugins/`, which would double-load it.
- Make no-order notices source-aware: a configured-directory installation should be directed to `plugins[].options.ladder`; an auto-discovered installation should be directed to the project JSON file. Tests must cover both forms.
- Document the existing short-headless workaround: with an explicit `ladder`, `llmDispatcher: false` bypasses auxiliary dispatcher calls and starts at the lowest ladder place at low effort. Do not call this price-based `cheapest` behavior when the catalog has no prices.
- While touching the README, correct any stale retention-version reference to point to 0.3.0.

**Exit criterion:** a user can reproduce the verified 2.4.3 configured-directory installation from README alone, receives the correct no-order configuration hint for either installation form, and can disable dispatcher latency for known headless workloads without reading AGENTS.md.

## 0.3.0 — production reliability, measurable efficiency, and privacy · P1

### Diagnose no-order configurations before adding a fallback

- Capture a reproducible catalog/options snapshot if `no model order` appears while a valid explicit `ladder` is loaded. An explicit ladder already sets `catalog.explicit` and skips ranking; unavailable configured refs are a different failure from an unranked pool.
- If an additional fallback is still justified, prefer an explicit `provider/model` ref with default `none`. Validate it against the allowed candidates, start it at low through `nearestRung`, and apply the same media/cooling/window and final pause/manual commit gates as any other route.
- Do not name a fallback `cheapest` when prices are absent, and do not assign a semantic order to `pool`, which is intentionally unordered. Preserve the current no-route behavior unless the user deliberately configures the fallback.

### Cool transient gateway and connection failures

- Extend the existing cooling mechanism beyond 429 only for positively classified transient provider failures: connection/transport errors and HTTP 5xx. Do not cool a model for task/tool failures, invalid requests, authentication/authorization errors, deliberate interruption, or an unclassified exception.
- Require a documented number of consecutive classified failures per model, reset the streak after a successful execution, and expose the remaining cooldown in status. Keep the account-wide model mark, host retry behavior, and pause semantics unchanged: paused routing records the mark but moves nothing.
- Reuse the unified selector and down-only repair so both the neutral default and active sessions skip a cooling model. If no eligible replacement exists, keep the session unmoved and explain why.
- Add deterministic harness coverage for repeated 500 responses while `/v1/models` remains healthy, connection failures, streak reset, unrelated execution errors, concurrent sessions, media/context-constrained fallback, cooldown expiry, and paused operation.

### Add a local, content-free decision journal

Extend the existing session state, route marks, and memory records rather than introducing a parallel state file. The journal should work in routed and observation modes and contain:

- model and variant, decision source, reason, and active constraints;
- switches, reroutes, latency, and technical outcome;
- input, output, reasoning, cache-read, and cache-write tokens, plus cost where the host provides it;
- kind, latency, and result of ranking, dispatcher, and briefing calls.

Do not put message text in this journal. Give stored schemas explicit versions and bounded retention, and provide deliberate export and clear operations through the existing `router_control` and RPC surfaces.

Add a separate content-retention mode for route marks. `memoryLimit: 0` currently disables memory records but does not disable first/last-message retention in route marks; it must not be presented as a substitute for content retention control.

### Build a reproducible evaluation harness

Compare the same versioned coding tasks under four policies:

1. a fixed inexpensive model;
2. a fixed strong model;
3. the router with the LLM dispatcher disabled;
4. the complete router.

The suite should cover simple edits, bug fixing, refactoring, architecture, tool-heavy work, media, and long-context/compaction behavior. Repeat runs because model outputs are stochastic. Measure semantic quality with objective task tests or explicit human review: `execution.succeeded` is a technical outcome, not proof that the task was solved correctly.

Report task success, total cost, p50/p95 latency, cache reads/writes, switch counts, and dispatcher overhead/failures. Include ranking, dispatcher, and briefing costs in the total. Report first-step dispatcher wait separately for short headless sessions so a multi-second pause on trivial automation cannot disappear inside aggregate turn latency. If the host cannot provide auxiliary costs, label the result as a lower bound instead of claiming full savings. Paid live benchmarks are explicit opt-in runs, never mandatory CI.

Observation mode is useful for diagnostics, but a hypothetical route that was never executed is not evidence of its quality or savings.

### Reduce dispatcher overhead

- Add failure backoff and a bounded negative cache for failed ranking attempts.
- Invalidate cached rankings when ranking-relevant inputs change.
- Measure whether ranking, briefing, and reroute justify their requests before adding more dispatcher work.

**Exit criterion:** deterministic transient-failure tests demonstrate automatic failover without cooling non-transient errors; the no-order cause is diagnosed and any explicit fallback preserves all eligibility gates; one command produces a reproducible local report; a baseline is published; quality and cost thresholds for subsequent releases are fixed. No policy improvement is claimed without a comparison against this baseline.

## 0.4.0 — explainability and routing quality · P2

- Show the latest decision and its reason through `/router status`: dispatcher, default, repair, rate limit, or compaction, together with media, context, cooling, and budget constraints. Keep a bounded route history.
- Sort and aggregate memory by model/variant and agent/harness. Technical failures may inform reliability; semantic quality requires explicit user feedback rather than an assumption based on execution success.
- Use the benchmark to evaluate dispatcher prompts, timeout, neutral default, and the value of reroute and briefing. Change defaults only when the measurements support the change.
- Decide whether short headless workloads need an opt-in dispatcher-bypass policy only after measuring first-step latency and task quality. Document `llmDispatcher: false` plus an explicit ladder as the existing whole-project workaround. Do not make prompt length a proxy for task simplicity, and do not race the dispatcher against an uncontrolled first model step by default; either behavior can destroy the expected route or cache economics.
- Persist cooling marks with expiry across restarts or processes only if this can be done without cross-session read-modify-write. Do not blindly restore per-turn counters after a reload without a reliable execution identity.
- Consider per-agent routing profiles only after concrete user scenarios justify them. Global defaults and manual model choice retain precedence.

**Exit criterion:** every route is explainable through the UI/tool surface. A changed policy stays within the predeclared quality non-inferiority threshold and improves cost or latency on the same benchmark; otherwise the previous defaults remain.

## 0.5.0 — mature UX and distribution · P2

- Add TUI behavior tests and real-host smoke coverage for footer retries/events/toasts, commands, cursor wrapping, focus, resize, and cleanup.
- Support narrow and short terminals, terminal-cell/grapheme-safe truncation, compact/verbose footer modes, and configurable toast verbosity.
- Publish configuration recipes for cost-first, free-only, quality-first, and private/trusted-dispatcher setups.
- Add a tag-triggered source release: an archive containing exactly the plugin files, an installation smoke test from a clean archive, checksums, release notes, and visible release-version metadata. Do not adopt npm distribution or a build step without a separate demonstrated need.
- Spike an explicit plugin `package.json` entrypoint manifest only after checking the actual OpenCode resolver contract on 2.4.3 and the current host. Preserve direct `.ts` loading, verify configured-directory and auto-discovery forms without double-loading, and retain the filename convention if exports are unsupported or change resolution semantics.
- Add contributor and troubleshooting guides plus a matrix of verified host/provider scenarios.

**Exit criterion:** installation and the primary workflows work without reading hidden logs; releases are reproducible; the UX is checked on both the minimum and current OpenCode versions.

## 1.0 — stabilization

- Stable option, storage, and RPC schemas, with migrations and semantic versioning.
- A privacy/security review and explicit retention/reset documentation.
- A complete compatibility matrix, upgrade guide, and reproducible release artifacts.
- A published baseline and at least one measured policy comparison against it.
- No open P0/P1 correctness defects. Experimental policies introduced after stabilization remain opt-in.

## Research after a baseline, not commitments for 1.0

- Adaptive or bandit-style routing based on technical signals and explicit feedback, with a bounded exploration budget and a deterministic fallback.
- Cache-transition measurements that test the rung-first strategy across providers without hardcoding provider-specific behavior.
- Upstream OpenCode proposals for stable usage accounting and currently missing TUI keyboard/mouse events.
- Other hosts only after a separate feasibility spike; no premature multi-host abstraction.

## Non-goals

- Switching models on every message by default.
- Hardcoded model, price, or capability catalogs.
- Hidden telemetry or a required external dashboard.
- A second task-text judge inside the plugin runtime, or treating a short prompt as a simple task by default.
- An uncontrolled dispatcher/first-step race that changes the cache-first contract.
- Additional auxiliary requests through unstable host APIs.
- Large refactors without a functional requirement.

## Verification policy

Every code change requires `npm run typecheck` and `npm test`. Compatibility changes additionally require the supported scratch compiles and live `opencode run --standalone --print-logs` smoke checks on the minimum and current hosts.

TUI checks require a full restart before judging behavior: `/router`, Status, Models, Dispatcher, pause/resume, RPC failure/retry, and reload persistence. Rate limits, timeouts, and races belong in deterministic harness tests rather than attempts to provoke live provider failures.

From 0.3.0 onward, routing-policy acceptance also requires the reproducible benchmark report. Documentation-only changes require a link/consistency review and `git diff --check`. No commit or push is implied by this roadmap.
