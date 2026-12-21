/**
 * The TUI part of autonomous-router: a status line in the footer slots, toasts on the router's moves,
 * and the palette and slash commands for the pause and the status. It runs in the TUI process and
 * knows nothing of the routing state on its own — every fact comes from the server part over the
 * rpc bridge (see bridge.ts). The lines render through the host's own jsx runtime (a bare string
 * type-checks but the reconciler mounts only components); an update re-claims the slot.
 */
import { Plugin } from "@opencode/plugin/tui";
import { jsx } from "@opentui/solid/jsx-runtime";
import { createSignal } from "solid-js";
import { ROUTER_RPC } from "./bridge.ts";
import type { BoxRenderable, RGBA } from "@opentui/core";

type RouterCommand =
  | { action: "menu" | "models" | "modelsReset" | "status" | "pause" | "resume" | "auto" | "dispatcher" | "dispatcherReset" | "reload" }
  | { action: "setDispatcher"; ref: string };

/** Parse slash-command arguments without changing the case of a model reference. */
export function parseRouterCommand(input: string | undefined): RouterCommand {
  const arg = (input ?? "").trim();
  const command = arg.toLowerCase().replace(/\s+/g, " ");
  if (command === "models") return { action: "models" };
  if (command === "models reset") return { action: "modelsReset" };
  if (command === "reload") return { action: "reload" };
  if (command === "status") return { action: "status" };
  if (command === "pause") return { action: "pause" };
  if (command === "resume") return { action: "resume" };
  if (command === "auto") return { action: "auto" };
  if (command === "dispatcher") return { action: "dispatcher" };
  if (command === "dispatcher reset") return { action: "dispatcherReset" };
  const dispatcher = /^dispatcher\s+(.+)$/i.exec(arg);
  if (dispatcher) return { action: "setDispatcher", ref: dispatcher[1].trim() };
  return { action: "menu" };
}

export default Plugin.define({
  id: "autonomous-router",
  async setup(ctx) {
    const router = ctx.client.rpc(ROUTER_RPC);
    const rpcOptions = ctx.location ? { location: { directory: ctx.location.directory } } : undefined;
    const line = (text: string) => jsx("text", { children: text });

    // One line per key: "" is the project's own, a sessionID is that session's. The rendered values
    // are cached; a fresh value re-claims the slot it belongs to.
    const lines = new Map<string, string>();
    const fetching = new Set<string>();
    const pending = new Set<string>();
    const lastAttempt = new Map<string, number>();
    let disposed = false;
    let disposeHome: (() => void) | undefined;
    let disposePrompt: (() => void) | undefined;

    const reclaimHome = (): void => {
      disposeHome?.();
      disposeHome = ctx.ui.slot({ append: "home.footer.status", render: () => line(lines.get("") ?? "") });
    };
    const reclaimPrompt = (): void => {
      disposePrompt?.();
      disposePrompt = ctx.ui.slot({
        append: "prompt.footer.status",
        render: (input) => {
          const key = input.sessionID ?? "";
          void refreshLine(key);
          return line(lines.get(key) ?? "");
        },
      });
    };

    const refreshLine = (sessionID: string | undefined, force = false): void => {
      if (disposed) return;
      const key = sessionID ?? "";
      const now = Date.now();
      // The render path asks often; one attempt per second per key is enough for it. Events force.
      if (!force && now - (lastAttempt.get(key) ?? 0) < 1000) return;
      if (fetching.has(key)) {
        // A forced change must not disappear behind the request already in flight. Coalesce any number
        // of changes into one fresh read after it finishes.
        if (force) pending.add(key);
        return;
      }
      fetching.add(key);
      lastAttempt.set(key, now);
      void router
        .line(sessionID ? { sessionID } : {}, rpcOptions)
        .then(({ text }) => {
          if (disposed || lines.get(key) === text) return;
          lines.set(key, text);
          if (key === "") reclaimHome();
          else reclaimPrompt();
        })
        // The server part may be absent or still starting: the stale line stays until the next nudge.
        .catch(() => undefined)
        .finally(() => {
          fetching.delete(key);
          if (disposed || !pending.delete(key)) return;
          refreshLine(key === "" ? undefined : key, true);
        });
    };

    // Every change the server part publishes: the lines refresh, and the kinds a human should see
    // without asking — a switch, a cooling, a pause, a resume — toast.
    const offChanged = router.events.on("changed", (event) => {
      const { kind, text, sessionID } = event.data;
      void refreshLine(sessionID, true);
      void refreshLine(undefined, true);
      if (kind === "switch" || kind === "cool")
        ctx.ui.toast.show({
          message: text ?? (kind === "cool" ? "a model is cooling from a rate limit" : "the router switched the model"),
          ...(sessionID ? { sessionID } : {}),
        });
      if (kind === "pause" || kind === "resume") ctx.ui.toast.show({ message: text ?? `the router is ${kind}ed`, variant: kind === "pause" ? "warning" : "success" });
    });

    const fail = (what: string): void => ctx.ui.toast.show({ message: `the router did not answer: ${what} failed`, variant: "error" });
    const toggle = async (action: "pause" | "resume"): Promise<void> => {
      try {
        await (action === "pause" ? router.pause({}, rpcOptions) : router.resume({}, rpcOptions));
        // The change notice comes back as an event and carries the toast.
      } catch {
        fail(action);
      }
    };
    const activeSessionID = (): string | undefined => {
      const tab = ctx.ui.tabs.list().find((item) => item.active);
      if (tab) return tab.sessionID;
      const route = ctx.ui.router.current();
      return route.type === "session" ? route.sessionID : undefined;
    };
    const runAuto = async (): Promise<void> => {
      const sessionID = activeSessionID();
      if (!sessionID) {
        ctx.ui.toast.show({ message: "Open a session before calling /router auto.", variant: "error" });
        return;
      }
      try {
        const reply = await router.auto({ sessionID }, rpcOptions);
        // A real switch already carries its own changed-event toast; do not show the same fact twice.
        if (!reply.switched) ctx.ui.toast.show({ message: reply.text, variant: reply.ok ? "success" : "error" });
      } catch {
        fail("auto");
      }
    };
    const showStatus = async (): Promise<void> => {
      try {
        // The dialog is the human view: the session of the active tab, if any, and the project around it.
        const sessionID = activeSessionID();
        const { text } = await router.status(sessionID ? { sessionID } : {}, rpcOptions);
        await ctx.ui.dialog.alert({ title: "autonomous-router", message: text.replace(/^autonomous-router /, "") });
      } catch {
        fail("status");
      }
    };
    const reloadRouter = async (): Promise<void> => {
      try {
        const reply = await router.reload({}, rpcOptions);
        ctx.ui.toast.show({ message: reply.text, variant: reply.ok ? "success" : "error" });
      } catch {
        fail("reload");
      }
    };
    // The /router menu: the actions instead of typed arguments. The pause/resume item is labeled by
    // the current state — one best-effort read before the dialog; on a failure the menu still opens,
    // and the pause action stays idempotent anyway.
    // Lifting the whole models override: no key left for it in the manager, so it lives one argument away.
    const resetModels = async (): Promise<void> => {
      try {
        const reply = await router.modelsReset({}, rpcOptions);
        ctx.ui.toast.show({ message: reply.text });
      } catch {
        fail("models");
      }
    };
    const showMenu = async (): Promise<void> => {
      let paused = false;
      try {
        ({ paused = false } = await router.line({}, rpcOptions));
      } catch {
        // The state is only a label; the actions speak for themselves.
      }
      const picked = await ctx.ui.dialog.select<"models" | "status" | "pause" | "resume" | "auto" | "dispatcher">({
        title: "Router",
        placeholder: "What to do with the steering",
        options: [
          { title: "Models", value: "models", description: "switch them on and off, reorder the priority" },
          { title: "Status", value: "status", description: "show the router's current state" },
          { title: "Auto-route this session", value: "auto", description: "engage automatic routing and ask the dispatcher now" },
          { title: paused ? "Resume steering" : "Pause steering", value: paused ? "resume" : "pause" },
          { title: "Choose the dispatcher", value: "dispatcher", description: "the model that evaluates the task and ranks the ladder" },
        ],
      });
      if (picked === "models") return manageModels();
      if (picked === "status") return showStatus();
      if (picked === "auto") return runAuto();
      if (picked === "pause" || picked === "resume") return toggle(picked);
      if (picked === "dispatcher") return chooseDispatcher();
    };
    const applyDispatcher = async (ref: string): Promise<void> => {
      try {
        const applied = await router.dispatcher({ ref }, rpcOptions);
        ctx.ui.toast.show({ message: applied.text });
      } catch {
        fail("dispatcher");
      }
    };
    const resetDispatcher = async (): Promise<void> => {
      try {
        const reply = await router.dispatcherReset({}, rpcOptions);
        ctx.ui.toast.show({ message: reply.text });
      } catch {
        fail("dispatcher reset");
      }
    };
    // The dispatcher picker: the choices come from the server part (the two auto picks plus every
    // ladder model), the current one is preselected, picking one changes it for the whole project.
    const chooseDispatcher = async (): Promise<void> => {
      try {
        const view = await router.dispatcher({}, rpcOptions);
        const picked = await ctx.ui.dialog.select<string>({
          title: "Router: dispatcher",
          placeholder: "The model that evaluates the task and ranks the ladder",
          options: view.choices.map((choice) => ({ title: choice.label, value: choice.ref })),
          current: view.current,
        });
        if (picked === undefined || picked === view.current) return;
        await applyDispatcher(picked);
      } catch {
        fail("dispatcher");
      }
    };

    // The models manager, in the look of the host's own dialogs: a bold title, muted hints, the selected row
    // highlighted. Two columns — the active ladder and the switched-off models — with the strong end up: the
    // server answers cheap-first like the ladder, the reversal is the display's alone. One cursor walks both
    // lists in the shown order; it is the model's ref, so a toggle or a move carries it along. The keys are
    // the ones alike in every keyboard layout: the arrows never reach a layer under a dialog, and the dots
    // of an earlier version are other letters on a Russian layout.
    const manageModels = async (): Promise<void> => {
      type Row = { ref: string; name: string; provider: string; price: string; context: number; efforts: readonly string[]; cooling?: number; note?: string };
      const [view, setView] = createSignal<{ active: readonly Row[]; inactive: readonly Row[]; customized: boolean }>({ active: [], inactive: [], customized: false });
      const [loadState, setLoadState] = createSignal<"loading" | "ready" | "error">("loading");
      const [cursor, setCursor] = createSignal<string>();
      const shown = (): Row[] => [...view().active].reverse().concat([...view().inactive].reverse());
      const current = (): Row | undefined => {
        if (loadState() !== "ready") return undefined;
        return shown().find((row) => row.ref === cursor()) ?? shown()[0];
      };
      const step = (delta: number): void => {
        if (loadState() !== "ready") return;
        const rows = shown();
        if (rows.length === 0) return;
        // Without a cursor yet the first row is the one under the eye: a step starts from there.
        const at = Math.max(0, rows.findIndex((row) => row.ref === cursor()));
        setCursor(rows[(at + delta + rows.length) % rows.length].ref);
      };
      const refresh = async (): Promise<void> => {
        try {
          const fresh = await router.models({}, rpcOptions);
          setView({ active: fresh.active, inactive: fresh.inactive, customized: fresh.customized });
          setLoadState("ready");
        } catch (error) {
          setLoadState("error");
          throw error;
        }
      };
      const act = async (call: () => Promise<{ text: string }>): Promise<void> => {
        try {
          const reply = await call();
          // A resolved RPC always has something to report, including a move stopped at an end.
          ctx.ui.toast.show({ message: reply.text });
          await refresh();
        } catch {
          fail("models");
        }
      };
      modelsOpen = true;
      modelsAction = (what): void => {
        if (what === "close") {
          modelsOpen = false;
          ctx.ui.dialog.clear();
          return;
        }
        if (what === "down") return step(1);
        if (what === "up") return step(-1);
        if (what === "reset") {
          // Reset is a property of the whole override, not of the model under the cursor.
          if (view().customized) void act(() => router.modelsReset({}, rpcOptions));
          return;
        }
        const row = current();
        if (!row) return;
        // `current` falls back to the visible first row; make that row the real cursor before it moves.
        setCursor(row.ref);
        if (what === "toggle") void act(() => router.modelToggle({ ref: row.ref }, rpcOptions));
        // The display is the ladder turned upside down, so its ends keep their names; a switched-off model has
        // no place to move to.
        else if (view().active.some((item) => item.ref === row.ref)) void act(() => router.modelMove({ ref: row.ref, direction: what }, rpcOptions));
      };
      // The host sizes the dialog panel its own way; the first layout tells how wide it came out.
      const [panelWidth, setPanelWidth] = createSignal(0);
      void refresh().catch(() => fail("models"));
      const build = (): ReturnType<typeof jsx> => {
        const theme = ctx.theme.surface("dialog");
        const muted = theme.text.muted;
        const width = panelWidth() > 20 ? panelWidth() : Math.min(ctx.renderer.width - 6, 100);
        const col = Math.floor((width - 6) / 2);
        // As many rows as the terminal has room for: every model of a plain ladder shows at once, a low
        // terminal scrolls the column after the cursor. The rest of the dialog takes fourteen rows with the
        // host's own margins.
        const rows = Math.max(6, Math.min(ctx.renderer.height - 14, 24));
        const here = current();
        // One line of the dialog: never wrapped, cut with an ellipsis instead.
        const text = (content: string, look: { fg?: string | RGBA; bg?: string | RGBA } = {}) =>
          jsx("text", { ...look, wrapMode: "none", truncate: true, children: content });
        const fit = (value: string, room: number): string => (value.length > room ? `${value.slice(0, room - 1)}…` : value);
        const column = (name: "active" | "inactive") => {
          const items = (name === "active" ? [...view().active] : [...view().inactive]).reverse();
          const at = here ? items.findIndex((row) => row.ref === here.ref) : -1;
          const start = Math.max(0, Math.min(at < 0 ? 0 : at - Math.floor(rows / 2), items.length - rows));
          const above = start;
          const below = Math.max(0, items.length - start - rows);
          const body = items.slice(start, start + rows).map((row, index) => {
            const selected = here?.ref === row.ref;
            const number = name === "active" ? `${start + index + 1}`.padStart(3) : "   ";
            return text(`${selected ? "▌" : " "}${number}  ${fit(row.name, col - 6)}`.padEnd(col), {
              ...(selected ? { bg: theme.background.selection } : name === "inactive" ? { fg: muted } : {}),
            });
          });
          if (items.length === 0)
            body.push(
              text(name === "active" ? "nothing is active: the router" : "space switches the model", { fg: muted }),
              text(name === "active" ? "cannot route in this project" : "under the cursor off", { fg: muted }),
            );
          return jsx("box", {
            style: { flexDirection: "column", width: col },
            children: [
              jsx("box", {
                style: { flexDirection: "row" },
                children: [
                  text(`${name === "active" ? "Active" : "Switched off"} · ${items.length}`),
                  text(`${above > 0 ? `  ↑${above}` : ""}${below > 0 ? `  ↓${below}` : ""}`, { fg: muted }),
                ],
              }),
              text("─".repeat(col), { fg: theme.border.base }),
              ...body,
            ],
          });
        };
        const facts = (row: Row): string =>
          `${row.ref} · context ${row.context >= 1_000_000 ? `${Math.round(row.context / 100_000) / 10}M` : `${Math.round(row.context / 1000)}K`} · ${
            row.efforts.length > 0 ? `effort ${row.efforts.join("/")}` : "fixed effort"
          } · ${row.price}${row.cooling ? ` · cooling ${row.cooling} min` : ""}`;
        const state = loadState();
        const content =
          state === "ready"
            ? jsx("box", { style: { flexDirection: "row", gap: 2, height: rows + 2 }, children: [column("active"), column("inactive")] })
            : jsx("box", {
                style: { flexDirection: "column", height: rows + 2 },
                children: [
                  text(state === "loading" ? "Loading models…" : "Could not load models.", { fg: muted }),
                  text(state === "loading" ? "The router is reading its catalog." : "Close and reopen the manager to retry.", { fg: muted }),
                ],
              });
        return jsx("box", {
          // Focusable and focused: that is what lets return reach the layer under the dialog.
          ref: (el: BoxRenderable) => {
            el.focus();
            setTimeout(() => {
              const laid = Math.floor(el.width);
              if (laid > 20 && laid !== panelWidth()) setPanelWidth(laid);
            }, 80);
          },
          focusable: true,
          style: { flexDirection: "column", paddingX: 2, paddingY: 1 },
          children: [
            jsx("box", {
              style: { flexDirection: "row" },
              children: [
                jsx("text", { flexGrow: 1, children: jsx("b", { children: "Router: models" }) }),
                text("esc", { fg: muted }),
              ],
            }),
            text("The strongest at the top; the router starts at the cheap end.", { fg: muted }),
            text(" "),
            content,
            text(" "),
            text(here ? facts(here) : "", { fg: muted }),
            // The user's own note on the model, when there is one: the catalog carries no descriptions, and
            // the router invents none.
            text(here?.note ?? "", { fg: muted }),
            text(`tab/shift+tab move · enter/space on/off · - cheaper · = stronger${view().customized ? " · 0 reset override" : ""} · esc close`, { fg: muted }),
          ],
        });
      };
      ctx.ui.dialog.show(build, () => {
        modelsOpen = false;
      });
      ctx.ui.dialog.set({ size: "xlarge", centered: true });
    };

    // The manager's keys: its layer answers only while its dialog is open; the actions are the closures
    // manageModels installs when it opens. Every key here is the same on a Russian and an English layout.
    let modelsOpen = false;
    let modelsAction: ((what: "up" | "down" | "toggle" | "stronger" | "cheaper" | "reset" | "close") => void) | undefined;
    ctx.keymap.layer(() => ({
      mode: "global",
      enabled: () => modelsOpen,
      commands: [
        { id: "router.models.down", bind: "tab", run: () => modelsAction?.("down") },
        { id: "router.models.up", bind: "shift+tab", run: () => modelsAction?.("up") },
        { id: "router.models.toggleEnter", bind: "return", run: () => void modelsAction?.("toggle") },
        { id: "router.models.stronger", bind: "=", run: () => void modelsAction?.("stronger") },
        { id: "router.models.cheaper", bind: "-", run: () => void modelsAction?.("cheaper") },
        { id: "router.models.reset", bind: "0", run: () => modelsAction?.("reset") },
        { id: "router.models.toggle", bind: "space", run: () => void modelsAction?.("toggle") },
        { id: "router.models.close", bind: "escape", run: () => modelsAction?.("close") },
      ],
    }));

    ctx.keymap.layer(() => ({
      // Global: the layer must be reachable while the prompt is being typed in — the slash completion
      // and the palette list only the commands of the layers active in the current input mode.
      mode: "global",
      commands: [
        { id: "router.pause", title: "Router: pause steering", group: "Router", palette: true, bind: false, run: () => toggle("pause") },
        { id: "router.resume", title: "Router: resume steering", group: "Router", palette: true, bind: false, run: () => toggle("resume") },
        { id: "router.auto", title: "Router: auto-route this session", group: "Router", palette: true, bind: false, run: () => runAuto() },
        { id: "router.dispatcher", title: "Router: choose the dispatcher", group: "Router", palette: true, bind: false, run: () => chooseDispatcher() },
        {
          id: "router",
          title: "Router: open the menu",
          description: "Models, status, auto-route this session, pause or resume the steering, choose the dispatcher.",
          group: "Router",
          palette: true,
          bind: false,
          slash: { name: "router", arguments: true },
          run: (input) => {
            // The menu is the main path; the typed arguments stay for the hands-on habit.
            const command = parseRouterCommand(input);
            if (command.action === "models") return manageModels();
            if (command.action === "modelsReset") return resetModels();
            if (command.action === "reload") return reloadRouter();
            if (command.action === "status") return showStatus();
            if (command.action === "pause" || command.action === "resume") return toggle(command.action);
            if (command.action === "auto") return runAuto();
            if (command.action === "dispatcher") return chooseDispatcher();
            if (command.action === "dispatcherReset") return resetDispatcher();
            if (command.action === "setDispatcher") return applyDispatcher(command.ref);
            return showMenu();
          },
        },
      ],
    }));

    reclaimHome();
    reclaimPrompt();
    void refreshLine(undefined, true);
    // The server part may still be starting when the TUI boots: the first read races its setup and is
    // refused — retry quietly until it lands.
    const retry = setInterval(() => {
      if (lines.has("")) clearInterval(retry);
      else void refreshLine(undefined, true);
    }, 2000);

    return async () => {
      disposed = true;
      pending.clear();
      clearInterval(retry);
      offChanged();
      disposeHome?.();
      disposePrompt?.();
    };
  },
});
