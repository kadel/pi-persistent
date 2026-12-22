import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ExtensionCommandContext, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { parseGoal, parsePersist } from "../state/parse.ts";
import type { GoalRequest, GoalState, InitialBaseline, Limits, PersistCommand } from "../types.ts";
import { VerificationInterrupted } from "../verify/deliverables.ts";
import { computeWorkspaceFingerprint } from "../verify/fingerprint.ts";
import { resolveRoute } from "../model-layer/wire.ts";
import { isOwnedVirtual, resolvePhysicalModel } from "../model-layer/virtual-models.ts";
import { resolveEffectiveThresholds } from "../state/pi-config.ts";
import { describeGoal, formatDuration, formatThresholdHud } from "../ui/render.ts";
import type { LoopHost } from "./host.ts";
import { mechanical } from "./prompts.ts";

function routeName(loop: LoopHost, ctx: ExtensionContext): string {
  const route = resolveRoute(ctx, loop.wire.allOpenAI);
  if (!route) return "non-astra";
  if (route.model.api === "openai-codex-responses") return "codex";
  return route.isOAuth ? "oauth" : "sk-api";
}

function successfulResponse(message: AgentMessage): boolean {
  return message.role === "assistant" && message.stopReason !== "error" && message.stopReason !== "aborted";
}

function hasObservedRoute({ model, sessionManager }: ExtensionContext): boolean {
  if (model?.api !== "pi-virtual" || isOwnedVirtual(model)) return false;
  // Pi resolves routed limits from the current context, not compacted history.
  if (typeof sessionManager.buildSessionProjection === "function") {
    return sessionManager.buildSessionProjection()?.messages.some(successfulResponse) ?? false;
  }
  return sessionManager.getBranch().some(entry => entry.type === "message" && successfulResponse(entry.message));
}

function thresholds(loop: LoopHost, ctx: ExtensionContext) {
  return resolveEffectiveThresholds(loop.pi.getSettings?.(), ctx.model, ctx.getContextUsage?.(), loop.state.goal, {
    resolvedPhysicalWindow: resolvePhysicalModel(ctx)?.contextWindow, hasObservedRoute: hasObservedRoute(ctx),
  });
}

function describePersistent(loop: LoopHost, ctx: ExtensionContext): string {
  const p = loop.state.persistent;
  const name = routeName(loop, ctx);
  const mode = p.wireMode === "auto" ? p.fallbackWireMode ?? "disabled" : p.wireMode;
  const remaining = p.deadlineAt ? Math.max(0, Math.ceil((p.deadlineAt - Date.now()) / 1000)) : 0;
  const ledger = loop.wire.ledger;
  return [
    `Persistent ${p.enabled ? "on" : "off"} (${p.origin ?? "unlinked"}) · ${name}`,
    `Wire ${p.wireMode} · ${name === "sk-api" ? mode : name === "non-astra" ? "passthrough" : "disabled"}`,
    `Deadline ${formatDuration(p.deadlineSec)} · ${formatDuration(remaining)} remaining`,
    `Ledger ${ledger.baseline ?? "unpinned"} · ${ledger.updates.length} updates`,
    formatThresholdHud(thresholds(loop, ctx), loop.state.goal),
  ].join("\n");
}

function configure(loop: LoopHost, command: PersistCommand, ctx: ExtensionContext): void {
  const p = loop.state.persistent;
  if (command.kind === "error") ctx.ui.notify(command.error, "warning");
  if (command.kind === "deadline") {
    p.deadlineSec = command.seconds;
    if (p.enabled) p.deadlineAt = Date.now() + p.deadlineSec * 1000;
  }
  if (command.kind === "wire") {
    p.wireMode = command.mode;
    p.fallbackWireMode = null;
  }
}

export function applyFlags(loop: LoopHost, ctx: ExtensionContext, restored: boolean): void {
  const { pi, state } = loop;
  loop.wire.allOpenAI = pi.getFlag("persistent-all-openai") === true;
  if (!restored) {
    const deadline = pi.getFlag("persistent-deadline");
    const wire = pi.getFlag("persistent-wire");
    if (typeof deadline === "string") configure(loop, parsePersist(`deadline ${deadline}`), ctx);
    if (typeof wire === "string") configure(loop, parsePersist(`wire ${wire}`), ctx);
    if (pi.getFlag("persistent") === true) state.setPersistent("cli");
  }
  if (isOwnedVirtual(ctx.model) && state.persistent.origin !== "manual") state.setPersistent("manual");
}

async function switchPersistent(loop: LoopHost, ctx: ExtensionContext, enabled: boolean): Promise<void> {
  loop.state.setPersistent(enabled ? "manual" : null);
  if (enabled || !isOwnedVirtual(ctx.model)) return;
  const target = resolvePhysicalModel(ctx);
  let ok = false;
  if (target) {
    try { ok = await loop.pi.setModel(target); } catch { ok = false; }
  }
  if (!ok) ctx.ui.notify("Persistent mode is off. Could not select the physical Astra model.", "warning");
}

async function persistCommand(loop: LoopHost, args: string, ctx: ExtensionContext) {
  const cmd = parsePersist(args);
  if (cmd.kind === "error") return ctx.ui.notify(cmd.error, "warning");
  if (cmd.kind === "status" || cmd.kind === "on") loop.warnOverrideMismatch(ctx);
  if (cmd.kind === "status") return ctx.ui.notify(describePersistent(loop, ctx), "info");
  if (cmd.kind === "deadline" || cmd.kind === "wire") {
    configure(loop, cmd, ctx);
  } else {
    const enabled = cmd.kind === "on" || (cmd.kind === "toggle" && !loop.state.persistent.enabled);
    await switchPersistent(loop, ctx, enabled);
  }
  loop.persist(ctx);
  ctx.ui.notify(describePersistent(loop, ctx), "info");
}

function needsConsent(current: GoalState | null, request: GoalRequest): current is GoalState {
  return current !== null && current.status !== "complete" && !request.replace;
}

async function canReplace(current: GoalState, request: GoalRequest, ctx: ExtensionContext, signal: AbortSignal) {
  if (ctx.mode === "tui" && ctx.hasUI) {
    const text = `Current goal\n${current.objective}\n\nNew goal\n${request.objective}`;
    return ctx.ui.confirm("Replace active goal?", text, { signal });
  }
  ctx.ui.notify("An unfinished goal is active. Pass --replace or run /goal clear first.", "warning");
  return false;
}

async function captureBaseline(config: GoalRequest["config"], cwd: string, signal: AbortSignal): Promise<InitialBaseline | undefined> {
  const wallMs = config.wallBudgetSec ? config.wallBudgetSec * 1000 : Infinity;
  const deadlineMs = Date.now() + Math.min(5000, (config.verifyTimeoutSec ?? 120) * 1000, wallMs);
  try {
    const result = await computeWorkspaceFingerprint(cwd, config.deliverables ?? [], { signal, deadlineMs });
    if (result.complete) return { state: "captured", fp: result.fp };
  } catch (error) {
    if (!(error instanceof VerificationInterrupted)) throw error;
    if (!error.timedOut) return undefined;
  }
  return { state: "incomplete", fp: null };
}

function commitGoal(loop: LoopHost, request: GoalRequest, ctx: ExtensionContext, baseline: InitialBaseline): void {
  const previous = loop.state.goal?.id;
  if (previous && loop.ownsCurrentOrPendingRun(previous)) loop.stopActiveRun(ctx, previous);
  const goal = loop.state.create(request, Date.now(), baseline);
  loop.persist(ctx, "on-dispatch");
  loop.dispatchPursuit(ctx, "active", goal);
}

async function create(loop: LoopHost, request: GoalRequest, ctx: ExtensionContext): Promise<void> {
  loop.cancelPendingCreate();
  const { goal, goalGeneration: generation } = loop.state;
  const controller = new AbortController();
  const { signal } = controller;
  const pending = { generation, controller, superseded: false };
  loop.pendingCreate = pending;
  const changed = () => pending.superseded || (!signal.aborted && loop.state.goalGeneration !== generation);
  const supersededNotice = () =>
    ctx.ui.notify("The active goal changed while preparing the new goal. Re-run /goal.", "warning");
  try {
    if (needsConsent(goal, request)) {
      const confirmed = await canReplace(goal, request, ctx, signal);
      if (changed()) return supersededNotice();
      if (!confirmed || signal.aborted) return;
    }
    const baseline: InitialBaseline | undefined = mechanical(request.config)
      ? await captureBaseline(request.config, ctx.cwd, signal) : { state: "legacy", fp: null };
    if (changed()) return supersededNotice();
    if (!baseline || signal.aborted || loop.state.goalGeneration !== generation) return;
    loop.pendingCreate = undefined;
    commitGoal(loop, request, ctx, baseline);
  } finally {
    if (loop.pendingCreate?.controller === controller) loop.pendingCreate = undefined;
  }
}

function stop(loop: LoopHost, ctx: ExtensionContext, goal: GoalState, action: "pause" | "clear"): void {
  loop.state.cancelPending();
  if (action === "pause" && goal.status !== "active" && goal.status !== "usage_limited") {
    return ctx.ui.notify(`Goal is ${goal.status}.`, "info");
  }
  const owned = loop.stopActiveRun(ctx, goal.id);
  if (action === "clear") loop.state.clear();
  else loop.state.transition("paused");
  loop.persist(ctx);
  const kind = action === "clear" ? "cleared" : "paused";
  if (owned || ctx.isIdle()) loop.send(kind, goal, false);
  else ctx.ui.notify(`Goal ${kind}.`, "info");
}

function resume(loop: LoopHost, ctx: ExtensionContext, goal: GoalState, limits: Partial<Limits>): void {
  loop.state.cancelPending();
  const problem = loop.state.resume(limits);
  if (problem) return ctx.ui.notify(problem, "warning");
  loop.persist(ctx, "on-dispatch");
  loop.dispatchPursuit(ctx, "resumed", goal);
}

function forceWave(loop: LoopHost, ctx: ExtensionContext, goal: GoalState): void {
  if (goal.status !== "active") return ctx.ui.notify("Resume the goal before rotating waves.", "warning");
  loop.state.cancelPending();
  loop.state.forceWaveNextTurn = true;
  if (ctx.isIdle()) loop.dispatchPursuit(ctx, "continuation", goal);
  else ctx.ui.notify("Wave change requested at the next boundary.", "info");
}

function toggleBar(loop: LoopHost, ctx: ExtensionContext, value: string): void {
  const { data } = loop.state;
  data.statusBarEnabled = value === "toggle" ? !data.statusBarEnabled : value === "on";
  loop.persist(ctx);
  ctx.ui.notify(`Goal status bar ${data.statusBarEnabled ? "on" : "off"}.`, "info");
}

async function goalCommand(loop: LoopHost, args: string, ctx: ExtensionContext): Promise<void> {
  const cmd = parseGoal(args);
  const { state } = loop;
  if (cmd.kind === "error") return ctx.ui.notify(cmd.error, "warning");
  if (cmd.kind === "create" || cmd.kind === "status") loop.warnOverrideMismatch(ctx);
  if (cmd.kind === "status") return ctx.ui.notify(describeGoal(state.data, thresholds(loop, ctx)), "info");
  if (cmd.kind === "statusbar") return toggleBar(loop, ctx, cmd.value);
  if (cmd.kind === "create") return create(loop, cmd.request, ctx);
  const goal = state.goal;
  if (cmd.kind === "resume") {
    if (!goal) return ctx.ui.notify("No goal is set.", "warning");
    return resume(loop, ctx, goal, cmd.limits);
  }
  const cancelled = loop.cancelPendingCreate();
  if (!goal) {
    if (!cancelled) ctx.ui.notify("No goal is set.", "warning");
    return;
  }
  if (cmd.kind === "wave") return forceWave(loop, ctx, goal);
  stop(loop, ctx, goal, cmd.kind);
}

function completions(values: string[]) {
  return (prefix: string) => {
    const matches = values.filter(v => v.startsWith(prefix)).map(value => ({ value, label: value }));
    return matches.length ? matches : null;
  };
}

const goalDescription = "Start, inspect, pause, resume, rotate or clear a verifiable goal";

function bindGoalCommand(loop: LoopHost) {
  let wait: ExtensionCommandContext["waitForIdle"] | undefined;
  let acquiring = false;
  loop.waitForQuotaIdle = () => {
    // Tool-created and restored goals may never have seen a command context. Pi 1.10
    // dispatches registered commands synchronously before input handling, even while busy.
    // Only invoke our resolved command, never submit an unresolved prompt to the model.
    if (!wait) {
      const commands = loop.pi.getCommands().filter(c => c.source === "extension" &&
        /^goal(?::\d+)?$/.test(c.name) && c.description === goalDescription);
      if (commands.length !== 1) return undefined;
      acquiring = true;
      try { loop.pi.sendUserMessage(`/${commands[0].name} status`, { expandPromptTemplates: true }); }
      finally { acquiring = false; }
    }
    return wait?.();
  };
  return async (args: string, ctx: ExtensionCommandContext) => {
    wait = ctx.waitForIdle?.bind(ctx);
    if (!acquiring) await goalCommand(loop, args, ctx);
  };
}

export function registerCommands(loop: LoopHost): void {
  const { pi } = loop;
  pi.registerFlag("persistent", { type: "boolean", description: "Enable persistent reasoning" });
  pi.registerFlag("persistent-deadline", { type: "string", description: "Renewable deadline (default 24h)" });
  pi.registerFlag("persistent-wire", { type: "string", description: "auto, disabled or experimental" });
  pi.registerFlag("persistent-all-openai", { type: "boolean", description: "Allow other Responses models" });
  pi.registerShortcut("alt+shift+p", {
    description: "Toggle persistent reasoning", handler: ctx => persistCommand(loop, "", ctx),
  });
  pi.registerCommand("persist", {
    description: "Toggle persistent reasoning or inspect the wire mode and deadline",
    getArgumentCompletions: completions(["on", "off", "status", "deadline ", "wire auto", "wire disabled", "wire experimental"]),
    handler: (args, ctx) => persistCommand(loop, args, ctx),
  });
  pi.registerCommand("goal", {
    description: goalDescription,
    getArgumentCompletions: completions(["status", "statusbar", "statusbar on", "statusbar off", "statusbar toggle",
      "pause", "resume", "clear", "wave", "--persistent ", "--verify ", "--deliverable ", "--replace ",
      "--wave-turns ", "--wave-context "]),
    handler: bindGoalCommand(loop),
  });
  pi.on("model_select", (event, ctx) => {
    loop.wire.resetHosted();
    loop.warnOverrideMismatch(ctx, event.model);
    if (!isOwnedVirtual(event.model)) {
      loop.refreshStatusBar(ctx, event.model);
      return;
    }
    loop.state.setPersistent("manual");
    loop.persist(ctx);
    if (ctx.model !== event.model) loop.refreshStatusBar(ctx, event.model);
  });
}
