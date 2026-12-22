import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, truncateSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test, { after, type TestContext } from "node:test";
import { runInNewContext } from "node:vm";
import { setImmediate as nextTick, setTimeout as delay } from "node:timers/promises";
import { Agent, type AgentMessage, type AgentToolResult, type BeforeToolCallResult } from "@earendil-works/pi-agent-core";
import { createAssistantMessageEventStream, type AssistantMessageEventStream, type Api, type AssistantMessage, type Model } from "@earendil-works/pi-ai";
import type {
  BoundaryResult, ContextEvent, ExtensionAPI, ExtensionContext, ExtensionVirtualModel, ReadonlyFooterDataProvider,
  SessionBoundaryDraft, SessionManager, Theme,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { createExecutableShim } from "./exec-shim.ts";
import { registerCommands } from "../src/harness/commands.ts";
import { estimatePayloadBytes, GoalLoop, tokenDeltaFromUsage } from "../src/harness/loop.ts";
import { registerTools } from "../src/harness/tools.ts";
import { anchorDigest } from "../src/model-layer/controls.ts";
import { registerVirtualModels } from "../src/model-layer/virtual-models.ts";
import { activeWallSec, isValidContractAnchor, restoreFromBranch } from "../src/state/store.ts";
import { computeWorkspaceFingerprint } from "../src/verify/fingerprint.ts";
import { CONTRACT_ANCHOR_TYPE, EVENT_TYPE, isRecord, STATE_TYPE, WAVE_SOURCE, type PersistedSnapshot } from "../src/types.ts";

const agentDir = mkdtempSync(path.join(os.tmpdir(), "loop-agent-"));
process.env.PI_CODING_AGENT_DIR = agentDir;
after(() => rmSync(agentDir, { recursive: true, force: true }));

const model: Model<"openai-responses"> = {
  api: "openai-responses", id: "gpt-6.3-astra", provider: "openai", name: "Astra", input: ["text"],
  baseUrl: "https://example.invalid", reasoning: true, contextWindow: 100000, maxTokens: 1000,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, compat: { supportsMidConvoEffort: true },
};
const upstream: SessionBoundaryDraft = { type: "custom", customType: "some-other-extension", data: 42 };
const compaction: SessionBoundaryDraft = { type: "compaction", summary: "other", firstKeptEntryId: null };

function assistant(text = "progress", errorMessage?: string): AssistantMessage {
  return {
    role: "assistant", content: [{ type: "text", text }], api: model.api, model: model.id, provider: model.provider,
    stopReason: errorMessage ? "error" : "stop", errorMessage, timestamp: Date.now(),
    usage: { input: 5, output: 4, reasoning: 2, cacheRead: 0, cacheWrite: 1, totalTokens: 10,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
  };
}

type Handler = (event: unknown, ctx: ExtensionContext) => unknown;
type Command = (args: string, ctx: ExtensionContext) => Promise<void>;
type Tool = {
  name: string; executionMode: string; parameters: unknown; description: string;
  execute(id: string, params: unknown, signal: AbortSignal | undefined, update: undefined, ctx: ExtensionContext):
    Promise<AgentToolResult<unknown>>;
};
type TurnOptions = { tools?: number | AgentMessage[]; entries?: SessionBoundaryDraft[]; status?: number; noRequest?: boolean; payload?: unknown };
type Message = { customType: string; content: string; details: { kind: string; goalId: string; generation: number } };
type FooterFactory = NonNullable<Parameters<ExtensionContext["ui"]["setFooter"]>[0]>;

class Host {
  readonly handlers = new Map<string, Handler>();
  readonly commands = new Map<string, Command>();
  readonly tools = new Map<string, Tool>();
  readonly flags = new Map<string, unknown>();
  readonly sent: { message: Message; triggerTurn: boolean }[] = [];
  readonly notices: string[] = [];
  readonly statuses: Array<[string, string | undefined]> = [];
  readonly footerCalls: Array<"mount" | "unmount"> = [];
  footerFactory?: FooterFactory;
  footerComponent?: ReturnType<FooterFactory>;
  footerBranchListeners = new Set<() => void>();
  footerBranch: string | null = null;
  footerStatuses = new Map<string, string>();
  footerProviderCount = 1;
  footerRenderRequests = 0;
  failFooterOnBranch = false;
  readonly footerTheme = {
    fg: (_color: string, value: string) => value,
    bold: (value: string) => value,
  } as unknown as Theme;
  readonly footerTui = { requestRender: () => { this.footerRenderRequests++; } };
  readonly footerDataProvider = {
    getGitBranch: () => this.footerBranch,
    getExtensionStatuses: () => this.footerStatuses,
    getAvailableProviderCount: () => this.footerProviderCount,
    onBranchChange: (callback: () => void) => {
      if (this.failFooterOnBranch) throw new Error("footer branch subscription failed");
      this.footerBranchListeners.add(callback);
      return () => { this.footerBranchListeners.delete(callback); };
    },
  } as ReadonlyFooterDataProvider;
  readonly ctx: ExtensionContext;
  readonly loop: GoalLoop;
  readonly cwd: string;
  branch: unknown[] = [];
  active = ["read", "get_goal", "update_goal"];
  terminal?: (data: string) => unknown;
  shortcut?: (ctx: ExtensionContext) => Promise<void>;
  confirmed = false;
  confirmations = 0;
  idle = true;
  pending = false;
  pendingMessages: AgentMessage[] = [];
  oauth = false;
  settings: unknown = {};
  usage: ReturnType<ExtensionContext["getContextUsage"]> = { tokens: 0, contextWindow: model.contextWindow, percent: 0 };
  readonly virtuals: ExtensionVirtualModel[] = [];
  aborted = 0;
  switchTo?: Model<Api>;
  last = assistant();
  id = 0;

  constructor(t: TestContext, mode: ExtensionContext["mode"] = "rpc") {
    this.cwd = mkdtempSync(path.join(os.tmpdir(), "goal-"));
    const pi = this.buildPi();
    this.loop = new GoalLoop(pi);
    this.ctx = this.buildContext(mode);
    registerVirtualModels(pi);
    registerCommands(this.loop);
    registerTools(this.loop);
    this.loop.register();
    this.fire("session_start", { reason: "startup" });
    t.after(() => {
      this.fire("session_shutdown");
      rmSync(this.cwd, { recursive: true, force: true });
    });
  }

  private buildPi(): ExtensionAPI {
    return {
      on: (name: string, handler: Handler) => this.handlers.set(name, handler),
      registerTool: (tool: Tool) => this.tools.set(tool.name, tool),
      registerCommand: (name: string, command: { handler: Command }) => this.commands.set(name, command.handler),
      registerFlag: () => undefined,
      getFlag: (name: string) => this.flags.get(name),
      getSettings: () => this.settings,
      registerVirtualModel: (alias: ExtensionVirtualModel) => this.virtuals.push(alias),
      registerShortcut: (name: string, item: { handler: Host["shortcut"] }) => {
        assert.equal(name, "alt+shift+p");
        this.shortcut = item.handler;
      },
      getActiveTools: () => this.active,
      setActiveTools: (tools: string[]) => { this.active = tools; },
      appendEntry: (customType: string, data: unknown) => this.branch.push({ type: "custom", customType, data }),
      sendMessage: (message: Message, options: { triggerTurn: boolean }) => this.sent.push({ message, ...options }),
      setModel: async (target: Model<Api>) => {
        this.ctx.model = this.switchTo = target;
        return true;
      },
    } as unknown as ExtensionAPI;
  }

  private buildContext(mode: ExtensionContext["mode"]): ExtensionContext {
    return {
      mode, cwd: this.cwd, model, hasUI: mode !== "print", thinkingLevel: "low",
      modelRegistry: { isUsingOAuth: () => this.oauth, find: () => model },
      isIdle: () => this.idle, abort: () => { this.aborted++; }, hasPendingMessages: () => this.pending,
      waitForIdle: async () => {},
      getContextUsage: () => this.usage,
      sessionManager: {
        getBranch: () => this.branch, getSessionId: () => "loop", getCwd: () => this.cwd, getEntries: () => [],
        getLeafId: () => null, getSessionName: () => "",
      },
      ui: {
        setStatus: (key: string, value: string | undefined) => this.statuses.push([key, value]),
        notify: (message: string) => this.notices.push(message),
        confirm: async () => { this.confirmations++; return this.confirmed; },
        onTerminalInput: (handler: Host["terminal"]) => {
          this.terminal = handler;
          return () => { this.terminal = undefined; };
        },
        setFooter: (factory?: unknown) => {
          this.footerCalls.push(factory ? "mount" : "unmount");
          if (this.footerComponent?.dispose) this.footerComponent.dispose();
          this.footerComponent = undefined;
          this.footerFactory = undefined;
          if (!factory) return;
          const created = (factory as FooterFactory)(
            this.footerTui as unknown as Parameters<FooterFactory>[0], this.footerTheme, this.footerDataProvider);
          this.footerFactory = factory as FooterFactory;
          this.footerComponent = created;
        },
      },
    } as unknown as ExtensionContext;
  }

  useTokens(tokens: number | null, contextWindow = model.contextWindow) {
    this.usage = { tokens, contextWindow, percent: tokens === null ? null : tokens / contextWindow * 100 };
  }
  get state() { return this.loop.state; }
  get goal() { return this.state.goal!; }
  file(name: string) { return path.join(this.cwd, name); }
  command(args: string, name = "goal") { return this.commands.get(name)!(args, this.ctx); }
  update(signal?: AbortSignal, params: unknown = { status: "complete" }) {
    return this.tools.get("update_goal")!.execute("c", params, signal, undefined, this.ctx);
  }
  fire<T = unknown>(name: string, event = {}): T {
    return this.handlers.get(name)!({ type: name, ...event }, this.ctx) as T;
  }
  get triggers() { return this.sent.filter(item => item.triggerTurn).map(item => item.message); }
  get startMessage() { return { ...this.triggers.at(-1)!, role: "custom" as const, timestamp: 1, display: true }; }
  begin(message?: Message): void {
    this.fire("before_agent_start", message ? { messageType: "custom", message } : { messageType: "user", prompt: "user" });
    this.fire("agent_start");
  }
  request(payload: unknown = {
    model: model.id, input: [{ role: "user", content: "test" }], reasoning: { effort: "medium" },
  }) {
    return this.fire("before_provider_request", { payload });
  }
  turn(message = assistant(), options: TurnOptions = {}) {
    this.fire("turn_start");
    if (!options.noRequest) this.request(options.payload);
    if (options.status) this.fire("after_provider_response", { status: options.status });
    return this.end(message, options);
  }
  async end(message: AssistantMessage, options: TurnOptions = {}): Promise<BoundaryResult | undefined> {
    this.last = message;
    this.id++;
    return this.fire("turn_end", {
      ...this.boundary(options.entries), messageEntryId: String(this.id), message,
      toolResults: Array.isArray(options.tools) ? options.tools : Array(options.tools ?? 0).fill({ role: "toolResult" }),
    });
  }
  boundary(entries: SessionBoundaryDraft[] = []) {
    const { last } = this;
    const outcome = ["error", "aborted"].includes(last.stopReason) ? last.stopReason : "completed";
    return {
      outcome, entries, continue: !!entries.length,
      context: { pendingMessages: this.pendingMessages,
        contextEntries: [{ sourceEntry: { type: "message", id: String(this.id), message: last }, messages: [last] }] },
    };
  }
  async settle(entries?: SessionBoundaryDraft[]): Promise<BoundaryResult | undefined> {
    return this.fire("agent_before_settle", this.boundary(entries));
  }
}

function snapshot(result?: BoundaryResult): PersistedSnapshot {
  const draft = result?.entries?.find(d => d.type === "custom" && d.customType === STATE_TYPE);
  assert.equal(draft?.type, "custom");
  return draft.data as PersistedSnapshot;
}

async function until(ready: () => boolean, label: string, timeout = 1000) {
  const end = performance.now() + timeout;
  while (!ready()) {
    assert.ok(performance.now() < end, `Timed out waiting for ${label}`);
    await delay(5);
  }
}

function waitForFile(file: string) {
  return until(() => existsSync(file) && readFileSync(file, "utf8").includes("\n"), "verification process", 5000);
}

function latch() {
  let release!: () => void;
  const ready = new Promise<void>(resolve => { release = resolve; });
  return { ready, release };
}

function barrier() {
  const entered = latch();
  const exit = latch();
  return { entered: entered.ready, release: exit.release, handler: () => { entered.release(); return exit.ready; } };
}

// Pi may already report idle while other settled handlers are still running.
function holdIdle(h: Host) {
  const idle = latch();
  h.idle = false;
  Object.assign(h.ctx, { waitForIdle: () => idle.ready });
  return async () => {
    h.idle = true;
    idle.release();
    await nextTick();
  };
}

async function orderedRunner(h: Host, handlers: Record<string, Handler>, first = false) {
  const { ExtensionRunner, SessionManager, createExtensionRuntime } = await import("@earendil-works/pi-coding-agent");
  const extension = (name: string, map: [string, Handler][]) => ({
    path: name, handlers: new Map(map.map(([event, handler]) => [event, [handler]])),
  });
  const ordered = [extension("persistent", [...h.handlers]), extension("observer", Object.entries(handlers))];
  if (first) ordered.reverse();
  const runner = new ExtensionRunner(ordered as unknown as ConstructorParameters<typeof ExtensionRunner>[0],
    createExtensionRuntime(), h.cwd, SessionManager.inMemory(h.cwd), h.ctx.modelRegistry);
  runner.createContext = () => h.ctx;
  runner.onError(error => assert.fail(error.error));
  return runner;
}

test("idle parity, command dispatch, dynamic tool exposure and inherited status bar", async t => {
  const h = new Host(t);
  assert.equal(h.request(), undefined);
  assert.equal(h.fire("tool_result", { content: [{ type: "text", text: "x".repeat(9000) }] }), undefined);
  assert.deepEqual(h.active, ["read", "create_goal"]);
  assert.deepEqual([...h.tools.keys()].sort(), ["create_goal", "get_goal", "update_goal"]);
  assert.equal(h.tools.get("update_goal")!.executionMode, "sequential");
  for (const args of ["", "status", "pause", "resume", "clear", "wave", "statusbar bad", "--bogus"]) {
    await h.command(args);
    assert.ok(h.notices.length);
    assert.equal(h.state.goal, null);
  }
  await h.command("statusbar off");
  h.fire("session_start", { reason: "resume" });
  assert.equal(h.state.data.statusBarEnabled, false);
  await h.command("statusbar");
  assert.equal(h.state.data.statusBarEnabled, true);
  await h.command("--persistent --wall 4h task");
  assert.deepEqual(h.active, ["read", "create_goal", "get_goal", "update_goal"]);
  assert.equal(h.sent.at(-1)?.triggerTurn, true);
  assert.match(h.sent.at(-1)!.message.content, /<goal_contract>/);
  await h.command("status");
  assert.match(h.notices.at(-1)!, /task.*\nWave/);
  await h.command("pause");
  assert.equal(h.goal.status, "paused");
  assert.equal(h.sent.at(-1)?.triggerTurn, false);
  assert.deepEqual(h.active, ["read", "create_goal"]);
  await h.command("resume");
  assert.equal(h.sent.at(-1)?.triggerTurn, true);
  assert.equal(h.goal.status, "active");
  await h.command("clear");
  assert.equal(h.state.goal, null);
  assert.equal(h.state.persistent.enabled, false);
});

async function prepareStart(h: Host, source: string) {
  await h.command("unique-cancel-marker");
  if (source === "resume") {
    await h.command("pause");
    await h.command("resume");
  } else if (source === "wave") {
    await h.turn();
    h.fire("agent_settled", { aborted: false });
    await h.command("wave");
  } else if (source === "quota") {
    await h.turn(assistant("", "rate_limit"));
    await h.settle();
    h.goal.nextRetryAt = Date.now();
    h.fire("agent_settled", { aborted: false });
    await until(() => h.triggers.length >= 2, "quota start");
    assert.equal(h.triggers.length, 2);
  }
  const message = h.startMessage;
  assert.equal(message.details.goalId, h.goal.id);
  assert.equal(message.details.generation, h.state.goalGeneration);
  assert.equal(h.loop.ownsCurrentOrPendingRun(h.goal.id), true);
  return message;
}

const beforeCompact = { reason: "threshold", branchEntries: [], signal: new AbortController().signal };
const stoppedTool = { block: true, terminate: true, reason: "Goal stopped" };

async function stopBeforeTransport(h: Host, source: string, point: string, action: string) {
  const message = await prepareStart(h, source);
  const pause = barrier();
  const runner = await orderedRunner(h, { before_agent_start: pause.handler }, point === "prepare");
  h.idle = false;
  const starting = runner.emitBeforeAgentStart({ messageType: "custom", message }, { cwd: h.cwd });
  await pause.entered;
  if (point === "message") {
    pause.release();
    await starting;
    await runner.emit({ type: "agent_start" });
    h.fire("turn_start");
    assert.equal(await runner.emitMessageEnd({ type: "message_end", message }), undefined);
  }
  await h.command(action);
  await h.command(action);
  pause.release();
  await starting;
  if (point !== "message") {
    await runner.emit({ type: "agent_start" });
    const neutral = await runner.emitMessageEnd({ type: "message_end", message });
    assert.deepEqual(neutral, { ...message, content: "", display: false });
  }
  assert.equal(h.aborted, 1, `${source} ${point} ${action}`);
  assert.deepEqual(h.fire("tool_call"), stoppedTool);
  assert.deepEqual(h.fire("session_before_compact", beforeCompact), { cancel: true });
  const writes = h.branch.length;
  h.idle = true;
  await runner.emit({ type: "agent_settled", aborted: true });
  assert.equal(h.branch.length, writes);
  assert.equal(h.loop.ownsCurrentOrPendingRun(message.details.goalId), false);
  assert.equal(h.state.goal?.status, action === "pause" ? "paused" : undefined);
  assert.equal(h.fire("session_before_compact", { ...beforeCompact, reason: "manual" }), undefined);
  assert.equal(h.fire("tool_call"), undefined);
  h.begin();
  const keep = { ...message, customType: "other", content: "keep" };
  const empty = { ...message, details: {}, content: "" };
  assert.deepEqual(await runner.emitContext([message, keep, empty]), [keep]);
  assert.equal(h.aborted, 1);
}

for (const source of ["create", "resume", "wave", "quota"]) {
  test(`${source} start: stop before and after before_agent_start and after message_end is monotonic`, async t => {
    for (const point of ["prepare", "second", "message"]) {
      for (const action of ["pause", "clear"]) await stopBeforeTransport(new Host(t), source, point, action);
    }
  });
}

test("ENOSPC writing the cancellation marker cannot prevent a pre-transport pause or clear", async t => {
  for (const action of ["pause", "clear"]) {
    const h = new Host(t);
    const message = await prepareStart(h, "create");
    const held = barrier();
    let requests = 0;
    const agent = new Agent({
      initialState: { model },
      async transformContext(messages) {
        await held.handler();
        return messages;
      },
      streamFn(_model, _ctx, options) {
        if (options?.signal?.aborted) return transport({ ...assistant(), stopReason: "aborted" });
        requests++;
        return transport(assistant());
      },
    });
    h.idle = false;
    h.begin(message);
    h.ctx.abort = () => { h.aborted++; agent.abort(); };
    const run = agent.prompt(message);
    await held.entered;
    assert.match(JSON.stringify(agent.state.messages), /unique-cancel-marker/);
    const append = h.loop.pi.appendEntry;
    const abortsAtWrite: number[] = [];
    h.loop.pi.appendEntry = (type, data) => {
      if (type !== "pi-persistent-cancelled-start") return append(type, data);
      abortsAtWrite.push(h.aborted);
      throw Object.assign(new Error("ENOSPC"), { code: "ENOSPC" });
    };
    const notify = t.mock.method(h.ctx.ui, "notify");
    const stopping = h.command(action);
    held.release();
    await Promise.all([stopping, run]);
    assert.deepEqual(abortsAtWrite, [1]);
    assert.equal(h.aborted, 1);
    assert.equal(requests, 0);
    assert.deepEqual(h.fire("tool_call"), stoppedTool);
    assert.deepEqual(h.fire("context", { messages: [message] }), { messages: [] });
    if (action === "pause") assert.equal(h.goal.status, "paused");
    else assert.equal(h.state.goal, null);
    assert.match(h.notices.join("\n"), /Could not persist cancellation marker: .*ENOSPC/);
    assert.equal(notify.mock.calls[0].arguments[1], "warning");
  }
});

test("failed preparation leaves no abort on idle stop, and stale generations cannot take over on resume", async t => {
  const h = new Host(t);
  await h.command("old");
  const old = h.startMessage;
  // _prepareRun failed without reaching before_agent_start or agent_settled.
  await h.command("pause");
  assert.equal(h.aborted, 0);
  assert.equal(h.loop.ownsCurrentOrPendingRun(old.details.goalId), false);
  await h.command("resume");
  const fresh = h.startMessage;
  assert.notEqual(old.details.generation, fresh.details.generation);
  h.idle = false;
  h.begin(old);
  assert.equal(h.aborted, 1);
  h.fire("agent_settled", { aborted: true });
  assert.equal(h.goal.status, "active");
  h.begin(fresh);
  assert.equal(h.aborted, 1);
  assert.deepEqual(h.fire("context", { messages: [old, fresh] }), { messages: [fresh] });
  await h.command("pause");
  assert.equal(h.aborted, 2);
});

test("a queued start rechecks identity, generation, status and budget even without a preceding stop", async t => {
  for (const change of ["goalId", "generation", "status", "wall"]) {
    const h = new Host(t);
    await h.command("--wall 1s work");
    const message = structuredClone(h.startMessage);
    if (change === "goalId") message.details.goalId = "other";
    if (change === "generation") message.details.generation--;
    if (change === "status") h.goal.status = "paused";
    if (change === "wall") h.goal.wallStartedAt -= 1100;
    h.idle = false;
    h.begin(message);
    assert.equal(h.aborted, 1, change);
    assert.deepEqual(h.fire("context", { messages: [message] }), { messages: [] });
    assert.equal(h.loop.wire.userTurnSeq, 0);
    if (change === "wall") assert.equal(h.goal.budgetExceededReason, "wall");
  }
});

test("restored goals own user prompts, and create_goal claims an in-flight user turn", async t => {
  for (const source of ["tree", "tool"]) {
    const h = new Host(t);
    if (source === "tree") {
      await h.command("work");
      h.fire("session_tree");
      assert.equal(h.goal.status, "paused");
      assert.match(h.notices.at(-1)!, /Goal paused after restore/);
      await h.command("resume");
    }
    h.idle = false;
    h.begin();
    if (source === "tool") {
      h.fire("turn_start");
      const result = await h.tools.get("create_goal")!.execute("call", { objective: "work" }, undefined, undefined, h.ctx);
      assert.ok(!result.isError);
      assert.equal(h.triggers.length, 0);
    }
    assert.equal(h.loop.ownsCurrentOrPendingRun(h.goal.id), true);
    await h.command("pause");
    assert.equal(h.aborted, 1);
    assert.deepEqual(h.fire("tool_call"), stoppedTool);
    await h.command("clear");
    assert.equal(h.aborted, 1);
    h.fire("agent_settled", { aborted: true });
    assert.equal(h.state.goal, null);
    assert.equal(h.fire("tool_call"), undefined);
  }
});

test("replacement aborts pending or streaming A once; B waits for idle and remains cancellable", async t => {
  for (const started of [false, true]) {
    for (const clear of [false, true]) {
      const h = new Host(t);
      await h.command("first");
      const old = h.startMessage;
      const release = holdIdle(h);
      if (started) {
        h.begin(old);
        h.fire("turn_start");
        h.request();
      }
      await h.command("--replace second");
      assert.equal(h.aborted, 1);
      assert.deepEqual(h.active, ["read", "create_goal"]);
      assert.equal(h.triggers.length, 1);
      assert.equal(h.loop.ownsCurrentOrPendingRun(h.goal.id), false);
      if (!started) {
        h.begin(old);
        assert.deepEqual(h.fire("context", { messages: [old] }), { messages: [] });
      } else assert.equal(h.fire("context", { messages: [old] }), undefined);
      if (clear) await h.command("clear");
      assert.equal(h.aborted, 1);
      h.fire("agent_settled", { aborted: true });
      assert.equal(h.triggers.length, 1);
      await release();
      assert.equal(h.triggers.length, clear ? 1 : 2);
      if (!clear) {
        assert.equal(h.goal.status, "active");
        assert.match(h.startMessage.content, /second/);
        assert.equal(h.loop.ownsCurrentOrPendingRun(h.goal.id), true);
      }
    }
  }
});

test("statusbar off and on immediately clear and restore the active goal in Pi", async t => {
  const h = new Host(t, "tui");
  await h.command("--persistent work");
  assert.deepEqual(h.footerCalls, ["mount"]);
  assert.ok(h.footerComponent);
  const count = h.statuses.length;
  await h.command("statusbar off");
  assert.deepEqual(h.statuses.slice(count), [["pi-persistent", undefined]]);
  await h.command("statusbar on");
  assert.equal(h.statuses.length, count + 2);
  const [key, value] = h.statuses.at(-1)!;
  assert.equal(key, "pi-persistent");
  assert.match(value!, /^Goal active · W1 · 0 tokens · \d+s$/);
});

test("tool creation is explicit and cannot replace a contract, prose completion waits for settlement", async t => {
  const h = new Host(t);
  const create = (objective: string) =>
    h.tools.get("create_goal")!.execute("id", { objective, tokenBudget: 123 }, undefined, undefined, h.ctx);
  assert.equal((await create(" ")).isError, true);
  assert.equal((await create("work")).isError, undefined);
  assert.equal((await create("different")).isError, true);
  const read = await h.tools.get("get_goal")!.execute("id", {}, undefined, undefined, h.ctx);
  assert.equal((read.details as { remainingTokens: number }).remainingTokens, 123);
  assert.equal((await h.update()).isError, false);
  assert.equal(h.goal.status, "active");
  await h.turn();
  assert.equal(snapshot(await h.settle()).goal?.status, "complete");
  assert.equal(h.goal.tokensUsed, 10);
  assert.deepEqual(h.active, ["read", "create_goal"]);
  assert.equal((await h.update()).isError, true);
});

const blocked = { status: "blocked", reason: "Access to the input data is required" };
const foreignSteer: AgentMessage = { role: "custom", customType: "ext-steer", content: "new information", display: false, timestamp: 1 };
const userSteer: AgentMessage = { role: "user", content: "new information", timestamp: 1 };

function toolResult(toolName: string, isError = false): AgentMessage {
  return { role: "toolResult", content: [], toolName, toolCallId: toolName, isError, timestamp: Date.now() };
}

interface UpdateOptions {
  block?: boolean;
  before?: "read" | "bash";
  after?: "bash";
  outcome?: "failed" | "cancelled" | "stale";
  payload?: unknown;
}

async function updateTurn(h: Host, options: UpdateOptions = {}) {
  h.fire("turn_start");
  h.request(options.payload);
  const args = options.block ? blocked : { status: "complete" };
  const signal = options.outcome === "cancelled" ? AbortSignal.abort() : undefined;
  const update = await h.update(signal, args);
  assert.equal(update.isError, options.outcome === "failed" || options.outcome === "cancelled");
  if (options.outcome === "stale") {
    h.state.transition("paused");
    h.state.transition("active");
  }
  const names = [options.before, "update_goal", options.after].filter((s): s is string => !!s);
  const message = toolRequest();
  message.content = names.map(name => ({ type: "toolCall", id: name, name, arguments: name === "update_goal" ? args : {} }));
  const tools = names.map(name => toolResult(name, name === "update_goal" && update.isError));
  return h.end(message, { tools });
}


const AUTO_WAVE_BYTES = 44 * 1024 * 1024;
const LAYER1_BYTES = 48 * 1024 * 1024;

function payloadWithBytes(target: number) {
  const base = { model: model.id, input: [{ role: "user", content: "" }], reasoning: { effort: "medium" } };
  const filler = "x".repeat(target - estimatePayloadBytes(base));
  const payload = { ...base, input: [{ role: "user", content: filler }] };
  assert.equal(estimatePayloadBytes(payload), target);
  return payload;
}

test("update_goal exposes a flat enum and requires a concrete reason, active goal, signal and budget", async t => {
  const h = new Host(t);
  const tool = h.tools.get("update_goal")!;
  const schema = JSON.parse(JSON.stringify(tool.parameters));
  assert.deepEqual(schema.properties.status, { type: "string", enum: ["complete", "blocked"] });
  assert.deepEqual(schema.required, ["status"]);
  assert.equal(schema.properties.reason.type, "string");
  assert.equal(schema.additionalProperties, false);
  assert.match(tool.description, /never for fixable test or build failures/);
  assert.equal((await h.update(undefined, blocked)).isError, true);
  await h.command("--tokens 20 work");
  assert.match(h.startMessage.content, /Never use blocked for fixable test or build failures/);
  const writes = h.branch.length;
  for (const reason of [undefined, null, 1, "", "  ", "bad\0reason", "x".repeat(1025) + "\0"]) {
    const invalid = await h.update(undefined, { status: "blocked", reason });
    assert.equal(invalid.isError, true);
    assert.match(JSON.stringify(invalid.content), /A concrete nonempty reason is required when status is blocked\./);
  }
  assert.equal((await h.update(AbortSignal.abort(), blocked)).isError, true);
  h.goal.tokensUsed = 20;
  assert.equal((await h.update(undefined, blocked)).isError, true);
  assert.equal(h.branch.length, writes);
  await h.command("pause");
  assert.equal((await h.update(undefined, blocked)).isError, true);
});

test("pending block settles once without running checks and resume releases it", async t => {
  const h = new Host(t);
  await h.command("--verify 'touch checked' task");
  h.goal.verifiedCompleteGen = h.state.goalGeneration;
  h.goal.verifiedCompleteFp = "previous";
  const reason = "Permission required: " + "x".repeat(1500);
  const result = await h.update(undefined, { status: "blocked", reason: `  ${reason}  ` });
  assert.equal(result.isError, false);
  assert.match(JSON.stringify(result.content), /Blocker recorded.*current evidence now/);
  assert.equal(h.goal.verifiedCompleteGen, null);
  assert.equal(h.goal.verifiedCompleteFp, null);
  assert.equal(h.goal.status, "active");
  assert.doesNotMatch(JSON.stringify(h.branch), /Permission required|pendingBlock/);
  await h.turn(assistant("Missing permission"));
  const decision = await h.settle();
  assert.equal(snapshot(decision).goal?.status, "blocked");
  assert.equal(h.goal.lastAccountedTurnId, String(h.id));
  assert.equal(h.goal.blocker, reason.slice(0, 1024));
  assert.equal(existsSync(h.file("checked")), false);
  assert.equal(waveDraft(decision), undefined);
  assert.equal(await h.settle(), undefined);
  await h.command("resume");
  assert.equal(h.goal.status, "active");
  assert.equal(h.goal.blocker, null);
});

test("a pending blocker never wins over a hard limit, a later completion or a new generation", async t => {
  for (const change of ["limit", "complete", "failed", "generation", "replacement", "reload", "settled"]) {
    const h = new Host(t);
    await h.command(`${change === "failed" ? "--verify false" : ""} task`);
    await updateTurn(h, { block: true });
    if (change === "complete" || change === "failed") assert.equal((await h.update()).isError, change === "failed");
    if (change === "replacement") await h.command("--replace different");
    if (change === "reload") h.fire("session_start", { reason: "reload" });
    if (change === "generation") await h.command("pause");
    if (change === "reload" || change === "generation") await h.command("resume");
    if (change === "settled") h.fire("agent_settled", { aborted: false });
    await h.turn();
    if (change === "limit") h.goal.tokenBudget = h.goal.tokensUsed;
    await h.settle();
    assert.equal(h.goal.status, change === "limit" ? "budget_limited" : change === "complete" ? "complete" : "active", change);
    assert.equal(h.goal.blocker, null);
  }
});

async function yieldToExternal(h: Host, message: AgentMessage, entries: SessionBoundaryDraft[] = []) {
  const before = h.state.snapshot();
  const writes = h.branch.length;
  h.pendingMessages = [message];
  assert.equal(await h.settle(entries), undefined);
  assert.deepEqual(h.state.snapshot(), before);
  assert.equal(h.branch.length, writes);
  h.pendingMessages = [];
}

test("both queued and delivered steering invalidate stale blockers, but our own pursuit events do not", async t => {
  for (const message of [userSteer, foreignSteer]) {
    for (const at of ["queued-turn", "queued-settle", "delivered", "input", "user-queue"]) {
      const h = new Host(t);
      await h.command("task");
      if (at === "delivered") h.fire("input"); // input may precede update_goal in a slow batch
      if (at === "queued-turn") h.pendingMessages = [message];
      await updateTurn(h, { block: true, before: "bash" });
      h.pendingMessages = [];
      if (at === "delivered") h.fire("message_start", { message });
      if (at === "input") h.fire("input");
      if (at === "queued-settle") await yieldToExternal(h, message);
      if (at === "user-queue") {
        h.pending = true;
        assert.equal(await h.settle(), undefined);
        h.pending = false;
      }
      await h.turn();
      assert.equal((await h.settle())?.continue, true, at);
      assert.equal(h.goal.status, "active");
    }
  }
  const h = new Host(t);
  await h.command("task");
  h.pendingMessages = [EVENT_TYPE, CONTRACT].map(customType => ({ ...foreignSteer, customType }));
  await updateTurn(h, { block: true });
  for (const message of h.pendingMessages) h.fire("message_start", { message });
  await h.turn();
  assert.equal(snapshot(await h.settle()).goal?.status, "blocked");
});

test("deferred external settlement keeps a blocker for a passive flush, not for a new turn", async t => {
  for (const next of ["agent_settled", "turn_start", "agent_start"]) {
    const h = new Host(t);
    await h.command("--verify 'touch checked' task");
    await updateTurn(h, { block: true });
    await h.turn(assistant("Waiting for permission"));
    await yieldToExternal(h, foreignSteer);
    h.fire("message_start", { message: foreignSteer });
    assert.equal(existsSync(h.file("checked")), false);
    if (next === "agent_settled") {
      h.fire(next, { aborted: false });
      await until(() => h.goal.status === "blocked", "passive blocker");
      assert.equal(h.goal.status, "blocked");
      assert.equal(h.goal.blocker, blocked.reason);
      assert.equal(h.goal.lastAccountedTurnId, String(h.id));
      assert.equal(existsSync(h.file("checked")), false);
      assert.equal(h.sent.at(-1)?.triggerTurn, false);
      assert.equal(h.sent.at(-1)?.message.details.kind, "blocked");
      assert.deepEqual(restoreFromBranch(h.ctx.sessionManager), h.state.snapshot());
    } else {
      h.fire(next);
      if (next === "turn_start") await h.end(assistant("New evidence"));
      assert.equal(snapshot(await h.settle()).goal?.status, "complete");
      assert.equal(h.goal.blocker, null);
      assert.ok(existsSync(h.file("checked")));
    }
  }
});

test("deferred external settlement is discarded on abort, user queue, busy session or replacement", async t => {
  for (const action of ["abort", "pending", "busy", "replace"]) {
    const h = new Host(t);
    await h.command("--verify 'touch checked' task");
    await h.turn();
    await yieldToExternal(h, foreignSteer);
    if (action === "replace") await h.command("--replace other");
    h.pending = action === "pending";
    h.idle = action !== "busy";
    const sent = h.sent.length;
    const operation = t.mock.method(h.loop, "operation");
    h.fire("agent_settled", { aborted: action === "abort" });
    await delay(5);
    assert.equal(operation.mock.callCount(), 0);
    assert.equal(h.goal.status, action === "abort" ? "paused" : "active");
    assert.equal(existsSync(h.file("checked")), false);
    assert.equal(h.sent.length, sent);
  }
});

test("passive timer yields synchronously and cancels before verification on input, stop or session changes", async t => {
  for (const action of ["input", "before_agent_start", "agent_start", "pause", "clear", "session_before_switch",
    "session_before_fork", "session_shutdown", "session_tree"]) {
    const h = new Host(t);
    await h.command("--verify 'touch checked' task");
    await h.turn();
    await yieldToExternal(h, foreignSteer);
    const operation = t.mock.method(h.loop, "operation");
    assert.equal(h.fire("agent_settled", { aborted: false }), undefined);
    assert.equal(h.loop.ownsCurrentOrPendingRun(h.goal.id), false);
    if (action === "pause" || action === "clear") await h.command(action);
    else h.fire(action, { messageType: "user", prompt: "new work" });
    await delay(5);
    assert.equal(operation.mock.callCount(), 0, action);
    assert.equal(existsSync(h.file("checked")), false, action);
  }
});

test("passive timer reserves busy-session idle and rechecks cancellation and generation after it resolves", async t => {
  for (const action of ["verify", "cancel", "generation"]) {
    const h = new Host(t);
    await h.command("--verify 'touch checked' task");
    const idle = latch();
    const wait = t.mock.fn(() => idle.ready);
    h.loop.waitForQuotaIdle = wait;
    const operation = t.mock.method(h.loop, "operation");
    h.idle = false;
    await h.turn();
    await yieldToExternal(h, foreignSteer);
    assert.equal(wait.mock.callCount(), 1);
    h.idle = true; // Pi reports idle before the remaining settled handlers finish.
    h.fire("agent_settled", { aborted: false });
    await delay(10);
    assert.equal(operation.mock.callCount(), 0);
    if (action === "cancel") h.fire("input"); // Leaves the same active generation.
    if (action === "generation") {
      h.state.transition("paused");
      h.state.transition("active");
    }
    idle.release();
    await nextTick();
    if (action === "verify") await until(() => h.goal.status === "complete", "passive verification after idle");
    assert.equal(operation.mock.callCount(), action === "verify" ? 1 : 0, action);
    assert.equal(existsSync(h.file("checked")), action === "verify", action);
    assert.equal(h.goal.status, action === "verify" ? "complete" : "active");
  }
});

test("a passive timer reports a failed snapshot write without an unhandled rejection", async t => {
  const h = new Host(t);
  await h.command("task");
  await h.update();
  await h.turn();
  await yieldToExternal(h, foreignSteer);
  h.loop.pi.appendEntry = () => { throw new Error("disk full"); };
  h.fire("agent_settled", { aborted: false });
  await until(() => h.notices.some(note => note.includes("Could not settle the goal")), "passive write warning");
  assert.equal(h.triggers.length, 1);
});

test("passive settlement remembers tool activity across the idle reset", async t => {
  const h = new Host(t);
  await h.command("--no-progress 1 task");
  await proseReply(h, "baseline");
  await h.turn(toolRequest(), { tools: 1 });
  await h.turn(assistant("new observations"));
  await yieldToExternal(h, foreignSteer);
  h.fire("agent_settled", { aborted: false });
  await until(() => h.sent.length === 2, "passive research continuation");
  assert.equal(h.goal.status, "active");
  assert.equal(h.startMessage.details.kind, "continuation");
});

test("a deferred audit rechecks idle, user input and generation after verification returns", async t => {
  for (const change of ["busy", "pending", "generation"]) {
    const h = new Host(t);
    await h.command("--verify 'touch checked' task");
    await h.turn();
    await yieldToExternal(h, foreignSteer);
    const writes = h.branch.length;
    const operation = h.loop.operation.bind(h.loop);
    h.loop.operation = async (run, signal) => {
      const result = await operation(run, signal);
      if (change === "busy") h.idle = false;
      if (change === "pending") h.pending = true;
      if (change === "generation") {
        h.state.transition("paused");
        h.state.transition("active");
      }
      return result;
    };
    h.fire("agent_settled", { aborted: false });
    await until(() => existsSync(h.file("checked")) && !h.state.opAbortController, "deferred audit returned", 5000);
    assert.ok(existsSync(h.file("checked")));
    assert.equal(h.goal.status, "active");
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.equal(h.goal.lastAccountedTurnId, null);
    assert.equal(h.branch.length, writes);
    assert.equal(h.sent.length, 1);
  }
});

test("new input and run starts abort a deferred verification without publishing stale decisions", async t => {
  for (const event of ["input", "before_agent_start", "agent_start"]) {
    const h = new Host(t);
    await h.command("--verify 'test -f armed && echo $$ > pid && exec sleep 30' task");
    await h.turn();
    await yieldToExternal(h, foreignSteer);
    writeFileSync(h.file("armed"), "ready");
    const writes = h.branch.length;
    const operation = t.mock.method(h.loop, "operation");
    h.fire("agent_settled", { aborted: false });
    await waitForFile(h.file("pid"));
    const signal = h.state.opAbortController!.signal;
    h.fire(event, { messageType: "user", prompt: "more input" });
    assert.ok(signal.aborted, event);
    await operation.mock.calls[0].result;
    await nextTick();
    assert.equal(h.state.opAbortController, undefined);
    assert.equal(h.goal.lastAccountedTurnId, null);
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.equal(h.branch.length, writes);
    assert.equal(h.triggers.length, 1);
  }
});

test("recovery tools, stale or failed update results and rotation disarm pending blockers", async t => {
  for (const scenario of ["tail", "recovery", "stale", "failed", "rotate"]) {
    const h = new Host(t);
    await h.command("task");
    if (scenario === "rotate") h.state.forceWaveNextTurn = true;
    const decision = await updateTurn(h, { block: true, after: scenario === "tail" ? "bash" : undefined });
    if (scenario === "rotate") assert.ok(waveDraft(decision));
    if (scenario === "recovery") await h.turn(toolRequest(), { tools: [toolResult("read")] });
    if (scenario === "stale" || scenario === "failed") {
      await h.turn(toolRequest(), { tools: [toolResult("update_goal", scenario === "failed")] });
    }
    await h.turn();
    assert.equal((await h.settle())?.continue, true, scenario);
    assert.equal(h.goal.status, "active");
  }
});

test("TUI requests consent for replacement and RPC, print and JSON never open a prompt", async t => {
  for (const mode of ["tui", "rpc", "print", "json"] as const) {
    const h = new Host(t, mode);
    await h.command("--persistent original");
    const id = h.goal.id;
    await h.command("attempt");
    assert.equal(h.goal.id, id);
    assert.equal(h.confirmations, mode === "tui" ? 1 : 0);
    if (mode === "tui") {
      h.confirmed = true;
      await h.command("accepted");
      assert.equal(h.goal.objective, "accepted");
    } else assert.match(h.notices.at(-1)!, /--replace/);
    const confirms = h.confirmations;
    await h.command("--replace final");
    assert.equal(h.goal.objective, "final");
    assert.equal(h.confirmations, confirms);
    assert.equal(h.state.persistent.enabled, false);
  }
});

test("new input aborts a pending replacement confirmation without changing the existing goal", async t => {
  const h = new Host(t, "tui");
  await h.command("existing");
  const before = h.state.snapshot();
  const confirmation = latch();
  let signal: AbortSignal | undefined;
  h.ctx.ui.confirm = async (_, _text, options) => {
    signal = options?.signal;
    await confirmation.ready;
    return true;
  };
  const replacing = h.command("candidate");
  assert.ok(signal && !signal.aborted);
  h.fire("input");
  assert.ok(signal.aborted);
  confirmation.release();
  await replacing;
  assert.deepEqual(h.state.snapshot(), before);
  assert.equal(h.triggers.length, 1);
});

test("goal, manual command, shortcut, virtual model and CLI ownership are deterministic", async t => {
  const h = new Host(t);
  await h.command("--persistent first");
  assert.equal(h.goal.persistentLinked, true);
  await h.command("on", "persist");
  assert.equal(h.goal.persistentLinked, false);
  await h.command("clear");
  assert.equal(h.state.persistent.enabled, true);
  await h.shortcut!(h.ctx);
  assert.equal(h.state.persistent.origin, null);
  await h.command("--persistent second");
  h.ctx.model = { ...model, api: "pi-virtual", id: model.id + "-persistent" };
  h.fire("model_select", { model: h.ctx.model });
  assert.equal(h.goal.persistentLinked, false);
  await h.command("--replace third");
  assert.equal(h.state.persistent.origin, "manual");
  await h.command("off", "persist");
  assert.equal(h.switchTo, model);
  assert.equal(h.state.persistent.enabled, false);
  await h.command("deadline 20m", "persist");
  assert.equal(h.state.persistent.deadlineSec, 1200);
  await h.command("wire disabled", "persist");
  await h.command("status", "persist");
  assert.match(h.notices.at(-1)!, /sk-api.*\nWire disabled/);
  h.flags.set("persistent", true);
  h.flags.set("persistent-deadline", "8h");
  h.flags.set("persistent-wire", "experimental");
  h.fire("session_start", { reason: "resume" });
  assert.equal(h.state.persistent.enabled, false);
  h.fire("session_start", { reason: "new" });
  assert.equal(h.state.persistent.origin, "cli");
  assert.equal(h.state.persistent.wireMode, "experimental");
  assert.equal(h.state.persistent.deadlineSec, 28800);
  assert.equal(h.state.goal, null);
});

const rejection = '400 {"error":{"message":"Invalid value: \'disabled\'","param":"reasoning.effort","code":"invalid_value"}}';

test("standalone and goal 400 retry once through a null context edit with no duplicate prompt", async t => {
  for (const linked of [false, true]) {
    const h = new Host(t);
    if (linked) await h.command("--persistent task");
    else await h.command("on", "persist");
    h.begin();
    await h.turn(assistant("", rejection), { status: 400 });
    const retry = await h.settle([upstream]);
    assert.ok(retry?.entries);
    assert.equal(retry.continue, true);
    assert.deepEqual(retry.entries.slice(0, 2), [upstream, { type: "context_edit", targetId: "1", replacement: null }]);
    assert.equal(retry.entries.length, 3);
    assert.equal(snapshot(retry).persistent.fallbackWireMode, "experimental");
    assert.equal(h.loop.wire.ledger.baseline, null);
    assert.match(h.notices.at(-1)!, /Retrying once/);
    // Model the replacement's transport response; hosted admission is tested in real Pi RPC.
    const body = h.loop.wire.prepare({ model: model.id, store: false, input: [{ role: "user", content: "test" }] },
      h.ctx, h.state.persistent);
    assert.match(JSON.stringify(body), /experimental.*24h/);
    await h.turn(assistant("", rejection), { status: 400, noRequest: true });
    const failed = await h.settle();
    assert.ok(!failed?.continue);
    if (linked) assert.equal(h.goal.status, "blocked");
    assert.equal(h.sent.length, linked ? 1 : 0);
  }
});

test("fallback refuses stale turns, contradictory values, wrong routes, OAuth, explicit modes and missing status", async t => {
  const cases = [
    { status: 403 }, { status: 400, text: "account disabled" }, { status: 400, text: "Invalid value: medium for effort. Use disabled" },
    { status: 400, text: "bad tool" }, { status: 400, oauth: true }, { status: 400, wire: "disabled" },
    { status: 400, wire: "experimental" }, { status: 400, off: true }, { status: 400, stale: true },
    { status: 400, codex: true }, { status: 400, mismatch: true }, { status: undefined },
  ];
  for (const c of cases) {
    const h = new Host(t);
    if (!c.off) await h.command("on", "persist");
    if (c.wire) await h.command("wire " + c.wire, "persist");
    if (c.codex) h.ctx.model = { ...model, api: "openai-codex-responses" };
    h.oauth = !!c.oauth;
    const message = assistant("", c.text ?? rejection);
    if (c.codex) message.api = "openai-codex-responses";
    if (c.mismatch) message.model = "different";
    await h.turn(message, { status: c.status });
    if (c.stale) h.id++;
    assert.equal(await h.settle(), undefined, JSON.stringify(c));
    assert.equal(h.state.persistent.fallbackWireMode, null);
  }
});

test("non-retryable provider failure blocks even if the deliverable exists and checks would pass", async t => {
  for (const status of [400, 401, 403, 404]) {
    const h = new Host(t);
    writeFileSync(h.file("ready"), "ready");
    await h.command('--persistent --deliverable ready --verify "touch checked" work');
    await h.turn(assistant("", "account disabled"), { status });
    const result = await h.settle([upstream]);
    assert.equal(result?.continue, false);
    assert.deepEqual(result?.entries?.[0], upstream);
    assert.equal(snapshot(result).goal?.status, "blocked");
    assert.match(h.goal.blocker!, /Provider error/);
    assert.equal(existsSync(h.file("checked")), false);
  }
});

test("token delta prefers finite total and never counts reasoning twice", () => {
  const counts = { input: 10, output: 6, cacheRead: 9, cacheWrite: 3, reasoning: 4 };
  assert.equal(tokenDeltaFromUsage({ ...counts, totalTokens: 23 }), 23);
  for (const totalTokens of [NaN, Infinity, undefined]) assert.equal(tokenDeltaFromUsage({ ...counts, totalTokens }), 28);
  assert.equal(tokenDeltaFromUsage({ totalTokens: -1 }), 0);
  assert.equal(tokenDeltaFromUsage(), 0);
});

function toolRequest(ids = ["a", "b"]): AssistantMessage {
  const message = assistant();
  message.stopReason = "toolUse";
  message.content = ids.map(id => ({ type: "toolCall", id, name: "probe", arguments: {} }));
  return message;
}

function transport(message: AssistantMessage): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();
  stream.push({ type: "start", partial: message });
  if (message.stopReason === "aborted") stream.push({ type: "error", reason: "aborted", error: message });
  else stream.push({ type: "done", reason: message.stopReason === "toolUse" ? "toolUse" : "stop", message });
  stream.end();
  return stream;
}

test("real pi-agent-core Agent stops at one transport and one budget transition, then restores ordinary tools", async t => {
  const h = new Host(t);
  await h.command("--tokens 10 test");
  let transportCalls = 0;
  let budgetTransitions = 0;
  let tools = 0;
  let abortedStreams = 0;
  const agent = new Agent({
    initialState: {
      model, tools: [{
        name: "probe", label: "Probe", description: "Count executions", parameters: Type.Object({}),
        async execute() {
          tools++;
          return { content: [{ type: "text", text: "ok" }], details: {} };
        },
      }],
    },
    streamFn(_model, _ctx, options) {
      if (options?.signal?.aborted) {
        abortedStreams++;
        return transport({ ...assistant(), stopReason: "aborted" });
      }
      transportCalls++;
      return transport(transportCalls <= 2 ? toolRequest() : assistant("ordinary response"));
    },
    beforeToolCall: async () => h.fire<BeforeToolCallResult | undefined>("tool_call"),
    async finishTurn({ message, toolResults }) {
      const decision = await h.end(message, { tools: toolResults.length, entries: [upstream] });
      if (!decision) return;
      assert.deepEqual(decision.entries?.[0], upstream);
      assert.equal(decision.continue, false);
      if (snapshot(decision).goal?.status === "budget_limited") budgetTransitions++;
    },
  });
  h.ctx.abort = () => { h.aborted++; agent.abort(); };
  agent.subscribe(e => {
    if (e.type === "turn_start") h.fire("turn_start");
    if (e.type === "agent_start") h.fire("agent_start");
  });
  await agent.prompt("start");
  assert.deepEqual({ transportCalls, budgetTransitions, turnsCharged: h.goal.totalTurns },
    { transportCalls: 1, budgetTransitions: 1, turnsCharged: 1 });
  assert.equal(h.aborted, 1);
  assert.equal(h.goal.tokensUsed, 10);
  assert.equal(tools, 2);
  assert.deepEqual(h.fire("session_before_compact", beforeCompact), { cancel: true });
  assert.ok(abortedStreams <= 1);
  assert.deepEqual(h.fire("tool_call"), { block: true, terminate: true, reason: "Goal budget reached" });
  h.fire("agent_settled", { aborted: true });
  assert.equal(h.goal.status, "budget_limited");
  assert.equal(h.fire("tool_call"), undefined);
  await agent.prompt("ordinary user request");
  assert.equal(transportCalls, 3);
  assert.equal(tools, 4);
  assert.equal(h.goal.totalTurns, 1);
  assert.equal(h.goal.tokensUsed, 10);
  assert.equal(h.aborted, 1);
});

test("real pi-agent-core Agent skips remaining sequential tools on goal stop and restores them next run", async t => {
  for (const action of ["pause", "clear"]) {
    const h = new Host(t);
    await h.command("task");
    h.idle = false;
    h.begin(h.startMessage);
    const executed: string[] = [];
    let requests = 0;
    const agent = new Agent({
      initialState: { model, tools: [{
        name: "probe", label: "Probe", description: "Record executions", parameters: Type.Object({}),
        executionMode: "sequential",
        async execute(id) {
          executed.push(id);
          if (id === "first") await h.command(action);
          return { content: [{ type: "text", text: id }], details: {} };
        },
      }] },
      streamFn(_model, _ctx, options) {
        if (options?.signal?.aborted) return transport({ ...assistant(), stopReason: "aborted" });
        requests++;
        if (requests === 1) return transport(toolRequest(["first", "never"]));
        return transport(requests === 2 ? toolRequest(["ordinary"]) : assistant());
      },
      beforeToolCall: async () => h.fire<BeforeToolCallResult | undefined>("tool_call"),
    });
    h.ctx.abort = () => { h.aborted++; agent.abort(); };
    agent.subscribe(event => { if (event.type === "turn_start") h.fire("turn_start"); });
    await agent.prompt("start");
    assert.deepEqual(executed, ["first"]);
    assert.equal(requests, 1);
    assert.equal(h.aborted, 1);
    assert.deepEqual(h.fire("tool_call"), stoppedTool);
    h.fire("agent_settled", { aborted: true });
    h.begin();
    await agent.prompt("ordinary");
    assert.deepEqual(executed, ["first", "ordinary"]);
    assert.equal(requests, 3);
    assert.equal(h.aborted, 1);
  }
});

test("expired wall budget is scoped to the active turn and resume must cover the right limit", async t => {
  const h = new Host(t);
  await h.command("--wall 1s work");
  h.goal.wallStartedAt -= 2000;
  assert.equal(h.fire("tool_call"), undefined);
  h.fire("turn_start");
  assert.deepEqual(h.fire("tool_call"), { block: true, terminate: true, reason: "Goal budget reached" });
  await h.end(assistant());
  h.fire("agent_settled", { aborted: true });
  assert.equal(h.fire("tool_call"), undefined);
  assert.equal(h.goal.status, "budget_limited");
  await h.command("resume --tokens 500");
  assert.equal(h.goal.status, "budget_limited");
  await h.command("resume --wall 0");
  assert.equal(h.goal.status, "active");
  assert.equal(h.goal.wallBudgetSec, null);
});

function waveDraft(decision?: BoundaryResult) {
  return decision?.entries?.find(entry => entry.type === "compaction");
}

test("session_start syncs changed virtual metadata without a model switch or a session write", t => {
  const h = new Host(t);
  assert.equal(h.virtuals.length, 3); // Two initial aliases and one differing physical model.
  assert.equal(h.virtuals[2].contextWindow, model.contextWindow);
  h.fire("session_start", { reason: "startup" });
  assert.equal(h.virtuals.length, 3);
  h.ctx.modelRegistry.find = () => ({ ...model, maxTokens: 65536 });
  h.fire("session_start", { reason: "resume" });
  assert.equal(h.virtuals.length, 4);
  assert.equal(h.virtuals[3].maxTokens, 65536);
  assert.equal(h.switchTo, undefined);
  assert.deepEqual(h.branch, []);
});

test("status commands use registry windows, preserve headers and distinguish catalog from routed usage", async t => {
  const h = new Host(t);
  h.ctx.model = { ...model, api: "pi-virtual", id: `${model.id}-persistent`, contextWindow: 272000 };
  h.ctx.modelRegistry.find = () => ({ ...model, contextWindow: 1e6 });
  h.settings = { compaction: { reserveTokens: 200000 } };
  h.useTokens(1000, 128000);
  await h.command("status");
  assert.match(h.notices.at(-1)!, /^No goal is set.*\nContext 1K\/128K \(next model 1M\) · Pi compact >800K\nStatus bar/);
  await h.command("task");
  await h.command("status", "persist");
  assert.match(h.notices.at(-1)!, /^Persistent .*\nWire .*\nDeadline .*\nLedger .*\nContext .*\(next model 1M\) · Wave >=680K \(auto\) · Pi compact >800K/);
  h.ctx.model = { ...h.ctx.model, id: "foreign", contextWindow: 1e6 };
  h.settings = { compaction: { reserveTokens: 0 } };
  h.useTokens(null, 1e6);
  h.branch.push({ type: "message", message: assistant("", "error") });
  await h.command("status");
  assert.match(h.notices.at(-1)!, /Context unknown\/1M \(catalog\) · Wave >=850K \(auto, catalog\) · Pi compact >1M \(catalog\)/);
  h.branch.push({ type: "message", message: assistant() });
  await h.command("status", "persist");
  assert.match(h.notices.at(-1)!, /\(auto, observed\)/);
  h.useTokens(1000, 128000);
  for (const command of ["goal", "persist"]) {
    await h.command("status", command);
    const notice = h.notices.at(-1)!;
    assert.match(notice, /Context 1K\/128K \(catalog 1M; router-dependent\) · Wave >=108.8K \(auto, observed\) · Pi compact >128K \(observed\)/);
    assert.doesNotMatch(notice, /Wave >=850K|Pi compact >1M/);
  }
});

test("foreign route provenance ignores assistants dropped from the current projection by compaction", async t => {
  const { SessionManager } = await import("@earendil-works/pi-coding-agent");
  const h = new Host(t);
  const manager = SessionManager.inMemory(h.cwd);
  bindSession(h, manager);
  h.ctx.model = { ...model, api: "pi-virtual", id: "foreign", contextWindow: 1e6 };
  h.settings = { compaction: { reserveTokens: 0 } };
  h.useTokens(1000, 1e6);
  const prior = manager.appendMessage(assistant());
  await h.command("status");
  assert.match(h.notices.at(-1)!, /Pi compact >1M \(observed\)/);
  manager.appendCompaction("summarized", null, 1000);
  assert.ok(manager.getBranch().some(entry => entry.id === prior));
  assert.ok(!manager.buildSessionProjection().messages.some(message => message.role === "assistant"));
  h.useTokens(null, 1e6);
  const catalog = /Context unknown\/1M \(catalog\) · Pi compact >1M \(catalog\)/;
  await h.command("status");
  assert.match(h.notices.at(-1)!, catalog);
  manager.appendMessage(assistant("", "failed route"));
  manager.appendMessage({ ...assistant(), stopReason: "aborted" });
  await h.command("status", "persist");
  assert.match(h.notices.at(-1)!, catalog);
  manager.appendMessage(assistant());
  await h.command("status", "persist");
  assert.match(h.notices.at(-1)!, /Pi compact >1M \(observed\)/);
});

test("override warnings follow session and model transitions but not repeat status or tree navigation", async t => {
  const h = new Host(t);
  const alias = { ...model, api: "pi-virtual", id: `${model.id}-persistent` } as const;
  const physical = { reserveTokens: 0 };
  const compaction = { reserveTokens: 40000, modelOverrides: { [`openai/${model.id}`]: physical } };
  h.settings = { compaction };
  const warnings = () => h.notices.filter(text => text.includes("compaction.modelOverrides"));
  h.ctx.model = alias;
  h.fire("session_start", { reason: "startup" });
  assert.ok(warnings()[0].endsWith(`"openai/${alias.id}": { "reserveTokens": 0 }`));
  await h.command("task");
  await h.command("on", "persist");
  await h.command("status", "persist");
  h.fire("session_tree");
  await h.command("status");
  assert.equal(warnings().length, 1);
  physical.reserveTokens = 10000;
  await h.command("status");
  assert.equal(warnings().length, 2);
  compaction.reserveTokens = 10000;
  await h.command("status", "persist");
  compaction.reserveTokens = 40000;
  await h.command("on", "persist");
  assert.equal(warnings().length, 3);
  h.state.setPersistent(null);
  h.fire("model_select", { model }); // event, not the old ctx.model, is authoritative
  assert.equal(h.state.persistent.origin, null);
  h.fire("model_select", { model: alias });
  assert.equal(warnings().length, 4);
  h.ctx.sessionManager.getSessionId = () => "next";
  h.fire("session_tree");
  assert.equal(warnings().length, 5);
  h.fire("session_start", { reason: "resume" });
  assert.equal(warnings().length, 6);
  compaction.reserveTokens++;
  await h.command("--replace new task");
  assert.equal(warnings().length, 7);
});

test("30 consecutive single-tool turns preserve the default wave and the stable wire window", async t => {
  const h = new Host(t);
  await h.command("on", "persist");
  await h.command("work");
  assert.ok(h.request()); // Bootstrap the physical route before measuring resets.
  const reset = t.mock.method(h.loop.wire, "reset");
  for (let i = 1; i <= 30; i++) {
    h.useTokens(i * 1000);
    const decision = await h.turn(toolRequest([`call${i}`]), { tools: 1 });
    assert.equal(waveDraft(decision), undefined);
    assert.equal(snapshot(decision).goal?.turnsInWave, i);
  }
  assert.equal(h.goal.currentWave, 1);
  assert.equal(h.goal.turnsInWave, 30);
  assert.equal(h.goal.totalTurns, 30);
  assert.equal(reset.mock.callCount(), 0);
});

test("a multi-tool assistant turn counts once; wave-turns 15 opts back into the old trigger", async t => {
  const h = new Host(t);
  await h.command("task");
  assert.equal(waveDraft(await h.turn(toolRequest(), { tools: 2 })), undefined);
  assert.deepEqual([h.goal.currentWave, h.goal.turnsInWave, h.goal.totalTurns], [1, 1, 1]);
  await h.command("--replace --wave-turns 15 task");
  for (let i = 1; i <= 15; i++) {
    const draft = waveDraft(await h.turn(toolRequest(), { tools: 2 }));
    assert.equal(!!draft, i === 15);
  }
  assert.deepEqual([h.goal.currentWave, h.goal.turnsInWave, h.goal.totalTurns], [2, 0, 15]);
});

test("successful final update_goal at turn 15 leaves exactly one natural evidence reply before settlement", async t => {
  for (const block of [false, true]) {
    for (const before of [undefined, "read", "bash"] as const) {
      const h = new Host(t);
      writeFileSync(h.file("report"), "existing evidence");
      await h.command("--wave-turns 15 --deliverable report task");
      for (let i = 1; i < 15; i++) await h.turn(toolRequest([`call-${i}`]), { tools: 1 });
      const decision = await updateTurn(h, { block, before });
      assert.equal(waveDraft(decision), undefined);
      assert.equal(decision?.continue, undefined);
      assert.equal(snapshot(decision).goal?.turnsInWave, 15);
      await h.turn(assistant("Current evidence"));
      assert.deepEqual([h.goal.currentWave, h.goal.turnsInWave, h.goal.totalTurns], [1, 16, 16]);
      assert.equal(snapshot(await h.settle()).goal?.status, block ? "blocked" : "complete");
      assert.equal(h.goal.blocker, block ? blocked.reason : null);
    }
  }
});

test("failed, cancelled, stale, over-cap, non-final and forced update_goal turns still rotate", async t => {
  for (const kind of ["failed", "cancelled", "stale", "over", "mixed", "forced"] as const) {
    const h = new Host(t);
    await h.command(`--wave-turns 1 ${kind === "failed" ? "--deliverable missing" : ""} work`);
    if (kind === "cancelled") assert.equal((await h.update()).isError, false);
    if (kind === "over") h.goal.turnsInWave = 1;
    if (kind === "forced") {
      h.idle = false;
      await h.command("wave");
    }
    const outcome = kind === "failed" || kind === "cancelled" || kind === "stale" ? kind : undefined;
    const decision = await updateTurn(h, { outcome, after: kind === "mixed" ? "bash" : undefined });
    assert.ok(waveDraft(decision), kind);
    assert.equal(h.goal.currentWave, 2, kind);
  }
});

test("reply deferral requires strict positive headroom for both context and turn waves", async t => {
  for (const [enabled, reserveTokens, tokens, rotate] of [
    [true, 100000, 1, true], [true, 100001, null, true], [true, 20000, 80000, true],
    [true, 20000, 80001, true], [true, 20000, 79999, false], [true, 20000, null, false],
    [false, 200000, 99999, false], [false, 200000, 100000, true], [false, 0, null, false],
  ] as const) {
    const h = new Host(t);
    await h.command("--wave-turns 1 task");
    h.settings = { compaction: { enabled, reserveTokens } };
    h.useTokens(tokens);
    assert.equal(!!waveDraft(await updateTurn(h)), rotate, `${enabled}/${reserveTokens}/${tokens}`);
  }
  for (const tokens of [79999, 80000]) {
    const h = new Host(t);
    await h.command("--wave-context 75% task");
    h.settings = { compaction: { reserveTokens: 20000 } };
    h.useTokens(tokens);
    assert.equal(!!waveDraft(await updateTurn(h)), tokens === 80000);
  }
  const h = new Host(t);
  await h.command("--wave-turns 1 task");
  h.usage = undefined;
  assert.equal(waveDraft(await updateTurn(h)), undefined);
});

async function deferWave(h: Host, flags: string) {
  writeFileSync(h.file("report"), "evidence");
  await h.command(`${flags} --deliverable report task`);
  if (flags.includes("--wave-context")) h.useTokens(75000);
  const first = await updateTurn(h);
  assert.equal(waveDraft(first), undefined);
  assert.equal(first?.continue, undefined);
  assert.equal(h.goal.status, "active");
  assert.equal(h.goal.verifiedCompleteGen, h.state.goalGeneration);
}

test("a deferred wave remains mandatory after native compaction, lost evidence or an extra tool turn", async t => {
  for (const flags of ["--wave-turns 1", "--wave-context auto"]) {
    for (const tokens of [null, 1]) {
      for (const extraTool of [true, false]) {
        const h = new Host(t);
        await deferWave(h, flags);
        h.fire("session_compact", { fromExtension: false });
        h.useTokens(tokens);
        if (extraTool) assert.ok(waveDraft(await updateTurn(h)));
        else {
          rmSync(h.file("report"));
          await h.turn();
          assert.ok(waveDraft(await h.settle()));
          assert.equal(h.goal.lastVerifyStatus, "fail");
        }
        assert.equal(h.goal.currentWave, 2);
        assert.equal(h.goal.status, "active");
      }
    }
  }
});

test("final wave allows a valid complete or blocked settlement but never bypasses max_waves", async t => {
  for (const flags of ["--wave-turns 1", "--wave-context auto"]) {
    for (const kind of ["complete", "blocked", "lost", "extra"]) {
      const h = new Host(t);
      if (kind === "blocked") {
        await h.command(`--waves 1 ${flags} work`);
        h.useTokens(75000);
        assert.equal((await updateTurn(h, { block: true }))?.continue, undefined);
      } else await deferWave(h, `--waves 1 ${flags}`);
      h.fire("session_compact", { fromExtension: false });
      h.useTokens(null);
      if (kind === "lost") rmSync(h.file("report"));
      if (kind === "extra") await h.turn(toolRequest(), { tools: 1 });
      else {
        await h.turn();
        await h.settle();
      }
      const settled = kind === "complete" || kind === "blocked";
      assert.equal(h.goal.status, settled ? kind : "budget_limited");
      assert.equal(h.goal.budgetExceededReason, settled ? null : "max_waves");
      assert.equal(h.goal.currentWave, 1);
      assert.equal(h.aborted, kind === "extra" ? 1 : 0);
    }
  }
});

test("exhausted deferred wave outranks the progress breaker and refuses resume without more waves", async t => {
  const h = new Host(t);
  await deferWave(h, "--waves 1 --wave-turns 1 --no-progress 1");
  rmSync(h.file("report"));
  await h.turn(assistant("The report was present at the last check."));
  const decision = await h.settle();
  assert.equal(h.goal.lastVerifyStatus, "fail");
  assert.equal(h.goal.noProgressStreak, 1);
  assert.equal(snapshot(decision).goal?.status, "budget_limited");
  assert.equal(h.goal.budgetExceededReason, "max_waves");
  assert.equal(h.goal.blocker, null);
  const starts = h.triggers.length;
  await h.command("resume");
  assert.equal(h.goal.status, "budget_limited");
  assert.match(h.notices.at(-1)!, /Raise --waves above 1/);
  assert.equal(h.triggers.length, starts);
  await h.command("resume --waves 2");
  assert.equal(h.goal.status, "active");
  assert.equal(h.goal.maxWaves, 2);
  assert.equal(h.triggers.length, starts + 1);
});

test("tool declarations recover before Turn 0 and the next snapshot but not after a hard stop or for unrelated work", async t => {
  const h = new Host(t);
  await h.command("--tokens 30 task");
  const changes = t.mock.method(h.loop.pi, "setActiveTools");
  const strip = () => { h.active = h.active.filter(name => name !== "update_goal"); };
  strip();
  h.begin(h.startMessage);
  assert.equal(changes.mock.callCount(), 1);
  assert.ok(h.active.includes("update_goal"));
  await h.turn(toolRequest(), { tools: 1 });
  assert.equal(changes.mock.callCount(), 1);
  h.fire("turn_start");
  strip();
  await h.end(toolRequest(), { tools: 1 });
  assert.equal(changes.mock.callCount(), 2);
  assert.ok(h.active.includes("update_goal"));
  strip();
  await h.turn(toolRequest(), { tools: 1 });
  assert.equal(h.goal.status, "budget_limited");
  assert.deepEqual(h.active, ["read", "create_goal"]);
  assert.equal(changes.mock.callCount(), 3);
  h.fire("agent_settled", { aborted: true });
  h.begin();
  await h.turn(toolRequest(), { tools: 1 });
  assert.equal(changes.mock.callCount(), 3);
});

async function checkAutoBoundary(h: Host, contextWindow: number, threshold: number) {
  await h.command("task");
  for (const tokens of [null, threshold - 1, threshold]) {
    h.useTokens(tokens, contextWindow);
    const decision = await h.turn(toolRequest(["one"]), { tools: 1 });
    const draft = waveDraft(decision);
    if (tokens === threshold) {
      assert.equal(draft?.type, "compaction");
      assert.equal(draft.firstKeptEntryId, null);
      assert.equal(decision?.continue, true);
      assert.equal(h.goal.currentWave, 2);
    } else {
      assert.equal(draft, undefined);
      assert.equal(h.goal.currentWave, 1);
    }
  }
}

test("auto context rotates exactly at 510000 tokens with a 1M window and 400000 reserved", async t => {
  const h = new Host(t);
  h.settings = { compaction: { reserveTokens: 400000 } };
  await checkAutoBoundary(h, 1000000, 510000);
});

test("auto boundaries match Pi defaults, alternative reserves, disabled compaction and oversized reserves", async t => {
  for (const [contextWindow, threshold, compaction] of [
    [272000, 217273, undefined], [400000, 326073, {}], [1000000, 680000, { reserveTokens: 200000 }],
    [1000000, 822147, { reserveTokens: 32768 }], [1000000, 750000, { enabled: false }],
    [200000, 150000, { reserveTokens: 400000 }],
  ] as const) {
    const h = new Host(t);
    h.settings = { compaction };
    await checkAutoBoundary(h, contextWindow, threshold);
  }
});

test("auto uses only the selected virtual model override, never a physical fallback", async t => {
  for (const virtualOverride of [false, true]) {
    const h = new Host(t);
    h.ctx.model = { ...model, api: "pi-virtual", id: `${model.id}-persistent` };
    const modelOverrides: Record<string, unknown> = { [`openai/${model.id}`]: { reserveTokens: 32768 } };
    if (virtualOverride) modelOverrides[`openai/${h.ctx.model.id}`] = { reserveTokens: 32768 };
    h.settings = { compaction: { reserveTokens: 400000, modelOverrides } };
    await checkAutoBoundary(h, 1000000, virtualOverride ? 822147 : 510000);
  }
});

test("live settings take effect on the next check, including the settlement boundary", async t => {
  const { SettingsManager } = await import("@earendil-works/pi-coding-agent");
  const manager = SettingsManager.inMemory({ compaction: { reserveTokens: 200000 } });
  const h = new Host(t);
  h.loop.pi.getSettings = () => manager.getSettings();
  await h.command("--wave-context auto task");
  h.useTokens(510000, 1000000);
  assert.equal(waveDraft(await h.turn(toolRequest(), { tools: 2 })), undefined);
  manager.applyOverrides({ compaction: { reserveTokens: 400000 } });
  assert.equal(manager.getCompactionSettings(h.ctx.model).reserveTokens, 400000);
  await h.turn();
  assert.ok(waveDraft(await h.settle()));
});

test("numeric context honors the reported percent, computes missing percent and skips unknown usage", async t => {
  const h = new Host(t);
  await h.command("--wave-context 75% task");
  for (const usage of [undefined, { tokens: null, contextWindow: 100000, percent: 90 },
    { tokens: 90000, contextWindow: 100000, percent: null }, { tokens: 80000, contextWindow: 0, percent: 100 },
    { tokens: 80000, contextWindow: 100000, percent: 74.99 }]) {
    h.usage = usage;
    assert.equal(waveDraft(await h.turn(toolRequest(), { tools: 2 })), undefined);
  }
  h.usage = { tokens: 70000, contextWindow: 100000, percent: 75 };
  assert.ok(waveDraft(await h.turn(toolRequest(), { tools: 2 })));
  h.useTokens(75000);
  Reflect.deleteProperty(h.usage!, "percent");
  assert.ok(waveDraft(await h.turn(toolRequest(), { tools: 2 })));
});

test("wave draft preserves upstream entries and restores the full post-rotation snapshot alone", async t => {
  const h = new Host(t);
  await h.command("--max-turns 1 --waves 0 --tokens 20k --persistent work");
  const rotation = await h.turn(toolRequest(), { tools: 2, entries: [upstream] });
  assert.ok(rotation?.entries);
  assert.equal(rotation.continue, true);
  assert.deepEqual(rotation.entries.map(e => e.type), ["custom", "compaction", "custom", "custom_message"]);
  const draft = rotation.entries[1];
  assert.equal(draft.type, "compaction");
  assert.equal(draft.firstKeptEntryId, null);
  assert.match(draft.summary, /<goal_contract>/);
  assert.deepEqual(draft.details, { source: WAVE_SOURCE, version: 1, snapshot: snapshot(rotation) });
  const restored = restoreFromBranch({ getBranch: () => [draft] });
  assert.ok(restored?.goal);
  assert.deepEqual(restored, h.state.data);
  assert.equal(restored.goal.currentWave, 2);
  assert.equal(restored.goal.turnsInWave, 0);
  assert.equal(restored.goal.totalTurns, 1);
  assert.equal(restored.goal.tokenBudget, 20000);
  assert.equal(h.loop.wire.ledger.baseline, null);
  await h.turn(toolRequest(), { tools: 1 });
  assert.equal(restored.goal.currentWave, 2, "snapshots must not alias live state");
  assert.equal(h.goal.currentWave, 3);
});

test("competing compaction defers rotation at both boundaries without dropping drafts", async t => {
  const h = new Host(t);
  await h.command("--max-turns 1 task");
  const entries = [upstream, compaction];
  const mid = await h.turn(toolRequest(), { tools: 1, entries });
  assert.equal(mid?.continue, undefined);
  assert.deepEqual(mid?.entries?.slice(0, 2), entries);
  assert.equal(h.goal.currentWave, 1);
  const settled = await h.settle(entries);
  assert.deepEqual(settled?.entries?.slice(0, 2), entries);
  assert.equal(settled?.entries?.filter(e => e.type === "compaction").length, 1);
  assert.equal(settled?.continue, true);
  assert.equal(h.goal.currentWave, 1);
  assert.equal(h.goal.totalContinuations, 1);
});

test("a passive custom note cannot suppress continuation when another extension proposes compaction", async t => {
  const h = new Host(t);
  await h.command("--wave-turns 1 task");
  await h.turn();
  const note: AgentMessage = { role: "custom", customType: "note", content: "passive note", display: false, timestamp: 1 };
  await yieldToExternal(h, note, [upstream, compaction]);
  h.branch.push(upstream, compaction); // Pi commits the earlier handler's drafts before agent_settled.
  const writes = h.branch.length;
  h.fire("message_start", { message: note });
  h.fire("agent_settled", { aborted: false });
  await until(() => h.triggers.length === 2, "passive continuation");
  assert.equal(h.branch.length, writes + 1);
  assert.deepEqual(h.branch.at(-1), h.state.draft());
  assert.equal(h.goal.totalContinuations, 1);
  assert.equal(h.goal.currentWave, 1);
  assert.equal(h.state.forceWaveNextTurn, true);
  assert.equal(h.triggers.length, 2);
  assert.equal(h.startMessage.details.kind, "continuation");
  h.begin(h.startMessage);
  assert.ok(waveDraft(await h.turn(toolRequest(), { tools: 1 })));
  assert.equal(h.goal.currentWave, 2);
  assert.equal(h.state.forceWaveNextTurn, false);
});

test("repeating passive notes force rotation on a text-only turn before exhausting max_waves", async t => {
  const h = new Host(t);
  await h.command("--waves 2 --wave-turns 1 --no-progress 5 task");
  await h.turn();
  await yieldToExternal(h, foreignSteer);
  h.fire("agent_settled", { aborted: false });
  await until(() => h.triggers.length === 2, "wave continuation");
  h.begin(h.startMessage);
  const rotation = await h.turn();
  assert.ok(waveDraft(rotation));
  assert.equal(rotation?.continue, true);
  assert.equal(h.goal.currentWave, 2);
  assert.equal(h.state.forceWaveNextTurn, false);
  await h.turn();
  await yieldToExternal(h, foreignSteer);
  h.fire("agent_settled", { aborted: false });
  await until(() => h.goal.status !== "active", "final wave limit");
  assert.equal(h.goal.status, "budget_limited");
  assert.equal(h.goal.budgetExceededReason, "max_waves");
  assert.equal(h.triggers.length, 2);
});

test("forced text-only rotation preserves a valid completion or blocker for settlement", async t => {
  for (const block of [true, false]) {
    const h = new Host(t);
    await h.command("task");
    await updateTurn(h, { block });
    h.state.forceWaveNextTurn = true;
    assert.equal(waveDraft(await h.turn()), undefined);
    assert.equal(snapshot(await h.settle()).goal?.status, block ? "blocked" : "complete");
  }
});

test("passive deferred settlement enforces an exhausted wave cap without requesting a turn", async t => {
  const h = new Host(t);
  await h.command("--waves 1 --wave-turns 1 task");
  await h.turn();
  await yieldToExternal(h, foreignSteer);
  h.fire("agent_settled", { aborted: false });
  await until(() => h.goal.status !== "active", "passive wave limit");
  assert.equal(h.goal.status, "budget_limited");
  assert.equal(h.goal.budgetExceededReason, "max_waves");
  assert.equal(h.sent.at(-1)?.message.details.kind, "budget_limited");
  assert.equal(h.sent.at(-1)?.triggerTurn, false);
  assert.equal(h.triggers.length, 1);
  assert.equal(h.aborted, 0);
});

test("manual wave works with auto-waves disabled and the wave cap stops mid-tool loops", async t => {
  const h = new Host(t);
  await h.command("--no-waves --max-turns 1 task");
  h.useTokens(90000);
  await h.turn(toolRequest(), { tools: 2 });
  assert.equal(h.goal.currentWave, 1);
  await h.command("wave");
  assert.equal(h.sent.at(-1)!.triggerTurn, true);
  const manual = await h.turn(assistant(), { entries: [upstream] });
  assert.deepEqual(manual?.entries?.[0], upstream);
  assert.equal(manual?.entries?.[1].type, "compaction");
  assert.equal(manual?.continue, true);
  assert.equal(h.goal.currentWave, 2);
  await h.command("--replace --waves 1 other");
  h.useTokens(90000);
  const capped = await h.turn(toolRequest(), { tools: 1 });
  assert.equal(capped?.continue, false);
  assert.equal(h.goal.budgetExceededReason, "max_waves");
  assert.equal(h.aborted, 1);
  h.fire("agent_settled", { aborted: true });
  await h.command("resume");
  assert.equal(h.goal.status, "budget_limited");
  await h.command("resume --waves 0");
  assert.equal(h.goal.status, "active");
});

test("automatic compaction injects the contract on the immediate overflow retry and keeps an identical prefix", async t => {
  const h = new Host(t);
  await h.command("--persistent --no-waves inspect files");
  await h.turn();
  assert.ok(h.loop.wire.controls.activeWindow);
  const writes = h.branch.length;
  h.fire("session_compact", { fromExtension: false, reason: "overflow", willRetry: true });
  assert.equal(h.branch.length, writes + 1);
  assert.equal(h.loop.wire.controls.activeWindow, false);
  assert.equal(h.loop.wire.ledger.baseline, null);
  const summary = { role: "compactionSummary", summary: "summary", timestamp: 77, tokensBefore: 1 };
  const messages = [summary, { role: "user", content: "retry now", timestamp: 80 }];
  type Result = { messages: AgentMessage[] };
  const first = h.fire<Result>("context", { messages });
  assert.equal(messages.length, 2);
  const contract = first.messages[1];
  assert.equal(contract.role, "custom");
  assert.equal(contract.timestamp, summary.timestamp);
  assert.equal(contract.display, false);
  assert.match(String(contract.content), /<goal_contract>[\s\S]*inspect files[\s\S]*<\/goal_contract>/);
  assert.equal(contract.customType, "pi-persistent-contract");
  const encoded = JSON.stringify(first.messages);
  await h.turn();
  const second = h.fire<Result>("context", { messages: [...messages, assistant()] });
  assert.equal(JSON.stringify(second.messages.slice(0, 3)), encoded);
  assert.equal(h.fire("context", second), undefined);
  assert.equal(h.fire("context", { messages: [{ ...summary, summary: "other" }] }), undefined);
  assert.equal(h.fire("context", { messages }), undefined);
  h.fire("session_compact", { fromExtension: false });
  assert.ok(h.fire("context", { messages }));
  h.fire("session_compact", { fromExtension: true });
  assert.equal(h.fire("context", { messages }), undefined);
  h.fire("session_compact", { fromExtension: false });
  await h.command("clear");
  assert.equal(h.fire("context", { messages }), undefined);
});

const evidence = "verification ".repeat(200) + "unique-final-marker";
const pointer = { tool: "bash", path: "logs/previous.log", savedBytes: 7000 };
const checkpoint = { role: "compactionSummary", summary: "same", tokensBefore: 1000, timestamp: 42 } as const;
const nativeEntry = { type: "compaction", id: "current", summary: "same", tokensBefore: 1000, timestamp: new Date(42).toISOString() };
const unscannable = new Proxy([], { get: () => assert.fail("must not scan unrelated activity") });

async function assertUnrelatedTurn(h: Host) {
  h.fire("turn_start");
  assert.equal(h.fire("tool_call"), undefined);
  const messages = [checkpoint, assistant("unrelated")];
  const context = h.fire<ContextEvent | undefined>("context", { messages });
  assert.doesNotMatch(JSON.stringify(context?.messages ?? messages), /private-B|goal_contract/);
  assert.equal(h.request(), undefined);
  assert.equal(h.loop.wire.controls.activeWindow, false);
  assert.deepEqual(h.active, ["read", "create_goal"]);
  const content = [{ type: "text", text: "x".repeat(9000) }];
  assert.equal(h.fire("tool_result", { toolName: "bash", content }), undefined);
  assert.equal(await h.end(toolRequest(), { tools: 2 }), undefined);
  assert.equal(h.goal.tokensUsed, 0);
  assert.equal(h.goal.totalTurns, 0);
  assert.equal(h.goal.maskedToolOutputs, 0);
}

test("multi-turn U ignores deferred persistent B across native compaction and delayed settlement", async t => {
  const h = new Host(t);
  const releaseIdle = holdIdle(h);
  h.begin();
  await h.turn(toolRequest(), { tools: 2 });
  const tools = t.mock.method(h.loop.pi, "setActiveTools");
  await h.command("--persistent --verify 'touch checked; false' private-B");
  assert.equal(h.state.persistent.origin, "goal");
  await assertUnrelatedTurn(h);
  assert.equal(h.fire("session_before_compact", { ...beforeCompact, branchEntries: unscannable }), undefined);
  h.fire("session_compact", { fromExtension: false, reason: "threshold" });
  await assertUnrelatedTurn(h);
  assert.equal(await h.settle(), undefined);
  assert.equal(h.goal.lastVerifyStatus, null);
  assert.equal(existsSync(h.file("checked")), false);
  assert.equal(tools.mock.callCount(), 0);
  const pause = barrier();
  const runner = await orderedRunner(h, { agent_settled: pause.handler });
  h.idle = true;
  const settling = runner.emit({ type: "agent_settled", aborted: true });
  await pause.entered;
  await nextTick();
  assert.equal(h.triggers.length, 0);
  assert.equal(h.goal.status, "active");
  assert.equal(h.aborted, 0);
  pause.release();
  await settling;
  await releaseIdle();
  assert.equal(h.triggers.length, 1);
  assert.match(h.startMessage.content, /private-B/);
  assert.deepEqual(h.active, ["read", "create_goal", "get_goal", "update_goal"]);
  h.idle = false;
  h.begin(h.startMessage);
  h.fire("turn_start");
  assert.match(JSON.stringify(h.request()), /persistent_mode/);
  await h.end(assistant());
  assert.equal((await h.settle())?.continue, true);
  assert.equal(h.goal.totalTurns, 1);
  assert.equal(h.goal.lastVerifyStatus, "fail");
  assert.equal(existsSync(h.file("checked")), true);
  await h.command("pause");
  assert.equal(h.aborted, 1);
  h.fire("agent_settled", { aborted: true });
  assert.equal(h.goal.status, "paused");
});

test("pausing deferred B cancels dispatch but keeps linked reasoning off U until settlement", async t => {
  const h = new Host(t);
  const release = holdIdle(h);
  h.begin();
  await h.command("--persistent private-B");
  await h.command("pause");
  assert.equal(h.goal.status, "paused");
  assert.equal(h.state.persistent.origin, "goal");
  assert.equal(h.sent.length, 0);
  assert.equal(h.aborted, 0);
  await assertUnrelatedTurn(h);
  h.fire("agent_settled", { aborted: false });
  await release();
  assert.equal(h.triggers.length, 0);
  h.begin();
  assert.match(JSON.stringify(h.request()), /persistent_mode/);
});

test("deferred replacement preserves manual or CLI wire ownership and never stops the unrelated run", async t => {
  for (const origin of ["manual", "cli"] as const) {
    const h = new Host(t);
    h.state.setPersistent(origin);
    await h.command("stored");
    await h.command("pause");
    const release = holdIdle(h);
    h.begin();
    await h.command("--replace --persistent new");
    assert.equal(h.state.persistent.origin, origin);
    assert.match(JSON.stringify(h.request()), /persistent_mode/);
    assert.equal(await h.turn(assistant("", "rate_limit")), undefined);
    assert.equal(await h.settle(), undefined);
    assert.equal(h.goal.status, "active");
    await h.command("pause");
    await h.command("clear");
    assert.equal(h.aborted, 0);
    assert.equal(h.state.persistent.origin, origin);
    h.fire("agent_settled", { aborted: false });
    await release();
    assert.equal(h.triggers.length, 1);
    assert.equal(h.fire("tool_call"), undefined);
  }
});

test("after unrelated settlement both a fresh idle goal and a subsequent user run can take ownership", async t => {
  const h = new Host(t);
  h.idle = false;
  h.begin();
  await h.turn();
  h.idle = true;
  h.fire("agent_settled", { aborted: false });
  await h.command("work");
  assert.ok(h.active.includes("get_goal"));
  h.idle = false;
  h.begin(h.startMessage);
  assert.equal(snapshot(await h.turn()).goal?.totalTurns, 1);
  h.fire("agent_settled", { aborted: false });
  h.begin();
  await h.command("clear");
  assert.equal(h.aborted, 1);
});

test("manual compaction success and failure release deferred create/resume exactly once after waitForIdle", async t => {
  for (const event of ["session_compact", "session_compact_failed"]) {
    for (const resume of [true, false]) {
      const h = new Host(t);
      if (resume) {
        await h.command("work");
        await h.command("pause");
      }
      const release = holdIdle(h);
      h.fire("session_before_compact", { ...beforeCompact, reason: "manual" });
      const before = h.triggers.length;
      const tools = t.mock.method(h.loop.pi, "setActiveTools");
      await h.command(resume ? "resume" : "work");
      assert.equal(tools.mock.callCount(), 0);
      assert.deepEqual(h.active, ["read", "create_goal"]);
      assert.equal(h.fire(event, { fromExtension: false, reason: "manual" }), undefined);
      assert.equal(h.fire("context", { messages: [checkpoint] }), undefined);
      await nextTick();
      assert.equal(h.triggers.length, before);
      await release();
      await nextTick();
      assert.equal(h.triggers.length, before + 1);
      assert.equal(h.startMessage.details.kind, resume ? "resumed" : "active");
      assert.ok(h.active.includes("update_goal"));
      assert.equal(h.aborted, 0);
    }
  }
});

async function invalidateDeferred(h: Host, change: string) {
  switch (change) {
    case "pause": case "clear": return h.command(change);
    case "replace": return h.command("--replace new");
    case "session": h.ctx.sessionManager.getSessionId = () => "other"; break;
    case "id": h.goal.id = "other"; break;
    case "generation": h.state.data.goalGeneration++; break;
    case "status": h.goal.status = "paused"; break;
    case "wall": h.goal.wallStartedAt -= 2000; break;
    case "tokens": h.goal.tokensUsed = 10; break;
    default: h.fire(change);
  }
}

test("idle dispatch rechecks the exact deferred object, session, goal, generation, status and hard limit", async t => {
  for (const change of ["pause", "clear", "replace", "session", "id", "generation", "status", "wall", "tokens",
    "session_before_switch", "session_before_fork", "session_shutdown"]) {
    const h = new Host(t);
    const release = holdIdle(h);
    h.begin();
    await h.command("--tokens 10 --wall 1s work");
    await invalidateDeferred(h, change);
    await release();
    assert.equal(h.triggers.length, change === "replace" ? 1 : 0, change);
    if (change === "replace") assert.match(h.startMessage.content, /new/);
    if (change === "wall" || change === "tokens") {
      assert.equal(h.goal.status, "budget_limited");
      assert.equal(h.goal.budgetExceededReason, change);
    }
    assert.equal(h.aborted, 0);
  }
});

test("minimal contexts without waitForIdle dispatch once after the busy turn, never inline", async t => {
  const h = new Host(t);
  Reflect.deleteProperty(h.ctx, "waitForIdle");
  h.idle = false;
  h.begin();
  await h.command("task");
  await nextTick();
  assert.equal(h.triggers.length, 0);
  h.fire("agent_settled", { aborted: false });
  h.idle = true;
  await nextTick();
  assert.equal(h.triggers.length, 1);
});

function setEvidence(h: Host) {
  h.goal.lastVerifyStatus = "fail";
  h.goal.lastVerifySummary = evidence;
  h.goal.lastErrorTail = "original error";
  h.goal.recentMaskedLogs = [{ ...pointer }];
}

function contractData(text: string) {
  const line = text.split("\n").find(s => s.startsWith('{"objective":'));
  assert.ok(line);
  return JSON.parse(line);
}

function compactContract(h: Host) {
  const { messages } = h.fire<{ messages: AgentMessage[] }>("context", { messages: [checkpoint] });
  const contract = messages[1];
  assert.equal(contract.role, "custom");
  assert.equal(typeof contract.content, "string");
  return String(contract.content);
}

function invocation(id: string) {
  return { type: "message", id, message: toolRequest([id]) };
}

test("native compaction freezes full evidence and prepared activity once, even on the overflow retry", async t => {
  t.mock.method(Date, "now", () => 1800000000000);
  const h = new Host(t);
  await h.command("--verify false --deliverable report --wall 1h --tokens 50k inspect <files>");
  setEvidence(h);
  // With projection available, prepared activity must not trigger a raw branch rescan.
  h.ctx.sessionManager.buildSessionProjection = () => ({ entries: [], messages: [], thinkingLevel: "low", model: null });
  const scan = t.mock.method(h.ctx.sessionManager, "getBranch");
  const branchEntries = [invocation("prepared")];
  assert.equal(h.fire("session_before_compact", { branchEntries, signal: new AbortController().signal }), undefined);
  branchEntries.length = 0;
  h.fire("session_compact", { fromExtension: false, reason: "overflow", willRetry: true });
  const frozen = compactContract(h);
  assert.equal(scan.mock.callCount(), 0);
  assert.doesNotMatch(frozen, /<files>/);
  assert.deepEqual(contractData(frozen), {
    objective: "inspect <files>", checks: ["false"], deliverables: ["report"], tokensUsed: 0, tokenLimit: 50000,
    activeSeconds: 0, wallLimitSeconds: 3600, wave: 1, maxWaves: 10, lastVerifySummary: evidence,
    lastVerifyStatus: "fail", lastErrorTail: "original error", maskedLogs: [pointer],
    recentTools: [{ tool: "probe", callId: "prepared", status: "unresolved" }],
  });
  h.goal.lastVerifySummary = "new verification";
  h.goal.recentMaskedLogs![0].path = "logs/new.log";
  h.goal.wallStartedAt -= 10000;
  await h.turn();
  assert.equal(compactContract(h), frozen);
  h.fire("session_compact", { fromExtension: false });
  assert.equal(scan.mock.callCount(), 1);
  assert.equal(contractData(compactContract(h)).recentTools, undefined);
});

test("idle, complete and extension compactions never scan activity or inject a contract", async t => {
  const h = new Host(t);
  const scan = t.mock.method(h.ctx.sessionManager, "getBranch");
  const before = { ...beforeCompact, branchEntries: unscannable };
  for (const action of ["idle", "active", "complete"]) {
    if (action === "active") await h.command("--persistent task");
    if (action === "complete") h.state.transition("complete");
    if (action !== "active") h.fire("session_before_compact", before);
    h.request();
    h.fire("session_compact", { fromExtension: action === "active" });
    assert.equal(scan.mock.callCount(), 0);
    assert.equal(h.loop.wire.controls.activeWindow, false);
    assert.equal(h.fire("context", { messages: [checkpoint] }), undefined);
    scan.mock.resetCalls();
  }
});

test("missing preparations fall back between compactions but stale preparations forbid rebinding", async t => {
  for (const reason of ["session_compact_failed", "session_before_switch", "session_start", "session_tree",
    "session_shutdown", "aborted", "different-session", "replaced", "extension"]) {
    const h = new Host(t);
    await h.command("work");
    const signal = reason === "aborted" ? AbortSignal.abort() : new AbortController().signal;
    h.fire("session_before_compact", { signal, branchEntries: [invocation("stale")] });
    if (reason === "different-session") h.ctx.sessionManager.getSessionId = () => "new-session";
    if (reason === "replaced") await h.command("--replace other");
    if (reason === "extension") h.fire("session_compact", { fromExtension: true });
    if (reason.startsWith("session_")) h.fire(reason, { reason: "resume" });
    if (h.goal?.status === "paused") await h.command("resume");
    h.branch.push(invocation("old"), compaction, invocation("fresh"), compaction, upstream, invocation("post"));
    const scan = t.mock.method(h.ctx.sessionManager, "getBranch");
    h.fire("session_compact", { fromExtension: false });
    if (reason === "different-session" || reason === "replaced") {
      assert.equal(scan.mock.callCount(), 0);
      assert.equal(h.fire("context", { messages: [checkpoint] }), undefined);
    } else {
      assert.deepEqual(contractData(compactContract(h)).recentTools,
        [{ tool: "probe", callId: "fresh", status: "unresolved" }], reason);
    }
  }
});

function bindSession(h: Host, manager: SessionManager) {
  h.ctx.sessionManager = manager;
  h.loop.pi.appendEntry = (kind, data) => { manager.appendCustomEntry(kind, data); };
}

function savedAnchor(manager: SessionManager) {
  const entry = manager.getBranch().reverse().find(e => e.type === "custom" && e.customType === CONTRACT_ANCHOR_TYPE);
  assert.equal(entry?.type, "custom");
  assert.ok(isValidContractAnchor(entry.data));
  return entry.data;
}

function projectedContracts(h: Host) {
  const messages = h.ctx.sessionManager.buildSessionProjection().messages.filter(m => m.role !== "system");
  const result = h.fire<ContextEvent | undefined>("context", { messages });
  return (result?.messages ?? messages).flatMap(m => m.role === "custom" && m.customType === CONTRACT ? [m.content] : []);
}

test("durable anchor survives reload and resume without re-rendering long verified Unicode goals", async t => {
  const { SessionManager } = await import("@earendil-works/pi-coding-agent");
  const h = new Host(t);
  const manager = SessionManager.inMemory(h.cwd);
  bindSession(h, manager);
  manager.appendMessage({ role: "system", content: "policy", timestamp: 1 });
  const objective = "a".repeat(17001) + " <проверить> 🛠️";
  await h.command(`--verify 'echo one' --verify 'echo two' ${objective}`);
  setEvidence(h);
  manager.appendCompaction("summary", null, 10);
  h.fire("session_compact", { fromExtension: false });
  const { content } = savedAnchor(manager);
  assert.ok(content.includes("unique-final-marker"));
  assert.ok(!content.includes("<проверить>"));
  assert.equal(contractData(content).objective, objective);
  assert.deepEqual(contractData(content).checks, ["echo one", "echo two"]);
  assert.deepEqual(projectedContracts(h), [content]);
  h.goal.lastVerifySummary = "changed after compaction";
  h.loop.persist(h.ctx);
  manager.appendCustomEntry(CONTRACT_ANCHOR_TYPE, { ...savedAnchor(manager), content: "broken\0" });
  const restarted = new Host(t);
  bindSession(restarted, manager);
  restarted.fire("session_start", { reason: "reload" });
  assert.equal(restarted.goal.status, "paused");
  assert.deepEqual(projectedContracts(restarted), []);
  await restarted.command("resume");
  assert.ok(!restarted.startMessage.content.includes("unique-final-marker"));
  assert.deepEqual(projectedContracts(restarted), [content]);
  const edited = manager.buildSessionProjection().messages.map(m => m.role === "compactionSummary" ? { ...m, summary: "edited" } : m);
  assert.equal(restarted.fire("context", { messages: edited }), undefined);
  assert.deepEqual(projectedContracts(restarted), [content]);
});

test("tree and fork isolate identical summaries; an actual wave draft supersedes RAM and disk without session_compact", async t => {
  const h = new Host(t);
  const { manager } = await compactWithGuard(h, null);
  const { content, compactionId } = savedAnchor(manager);
  const leaf = manager.getLeafId()!;
  assert.deepEqual(projectedContracts(h), [content]);
  manager.branch(compactionId);
  h.fire("session_tree");
  assert.deepEqual(projectedContracts(h), []);
  manager.branch(leaf);
  h.fire("session_tree");
  if (h.goal.status === "paused") await h.command("resume");
  assert.deepEqual(projectedContracts(h), [content]);
  // Same summary, token count and timestamp (hence same digest), new id.
  const boundary = manager.getEntry(compactionId);
  assert.equal(boundary?.type, "compaction");
  t.mock.method(Date, "now", () => Date.parse(boundary.timestamp));
  const duplicate = manager.appendCompaction(boundary.summary, null, boundary.tokensBefore);
  const entry = manager.getEntry(duplicate);
  assert.equal(entry?.type, "compaction");
  entry.timestamp = boundary.timestamp;
  const summary = manager.buildSessionProjection().messages.find(m => m.role === "compactionSummary");
  assert.equal(anchorDigest(summary), savedAnchor(manager).digest);
  assert.deepEqual(projectedContracts(h), []);
  manager.branch(leaf);
  h.fire("session_tree");
  if (h.goal.status === "paused") await h.command("resume");
  assert.deepEqual(projectedContracts(h), [content]);
  const observer = new Host(t);
  bindSession(observer, manager);
  observer.fire("session_start", { reason: "startup" });
  if (observer.goal.status === "paused") await observer.command("resume");
  assert.deepEqual(projectedContracts(observer), [content]);
  h.goal.maxTurnsPerWave = 1;
  const draft = waveDraft(await h.turn(toolRequest(), { tools: 2 }));
  assert.ok(draft);
  manager.appendCompaction(draft.summary, draft.firstKeptEntryId, 120, draft.details, true);
  assert.deepEqual(projectedContracts(observer), []);
  observer.fire("session_start", { reason: "startup" });
  if (observer.goal.status === "paused") await observer.command("resume");
  assert.deepEqual(projectedContracts(observer), []);
  for (const target of [leaf, compactionId]) {
    const previous = manager.getSessionId();
    manager.createBranchedSession(target);
    assert.notEqual(manager.getSessionId(), previous);
    observer.fire("session_start", { reason: "fork" });
    if (observer.goal.status === "paused") await observer.command("resume");
    assert.deepEqual(projectedContracts(observer), target === leaf ? [content] : []);
  }
});

test("manual compaction persists all unfinished statuses but injects only during an active pursuit", async t => {
  for (const status of ["paused", "blocked", "budget_limited", "usage_limited"] as const) {
    const h = new Host(t);
    await h.command("task");
    h.state.transition(status);
    h.fire("session_before_compact", { ...beforeCompact, reason: "manual", branchEntries: [invocation("ours")] });
    h.branch.push(nativeEntry);
    h.fire("session_compact", { fromExtension: false });
    const entry = h.branch.at(-2);
    assert.ok(isRecord(entry) && entry.customType === CONTRACT_ANCHOR_TYPE && isValidContractAnchor(entry.data));
    assert.equal(entry.data.digest, anchorDigest(checkpoint));
    assert.ok(entry.data.content.includes("ours"));
    assert.equal(h.fire("context", { messages: [checkpoint] }), undefined);
    h.fire("session_start", { reason: "startup" });
    assert.equal(h.goal.status, status);
    await h.command("resume");
    assert.equal(compactContract(h), entry.data.content);
  }
});

test("an unrelated run can compact paused A without collecting its own tools or seeing A", async t => {
  const h = new Host(t);
  await h.command("private-A");
  await h.command("pause");
  h.begin();
  h.fire("session_before_compact", { ...beforeCompact, branchEntries: unscannable });
  h.branch.push(invocation("unrelated"), nativeEntry);
  h.fire("session_compact", { fromExtension: false });
  assert.equal(h.fire("context", { messages: [checkpoint] }), undefined);
  h.fire("agent_settled", { aborted: false });
  await h.command("resume");
  const data = contractData(compactContract(h));
  assert.equal(data.objective, "private-A");
  assert.equal(data.recentTools, undefined);
});

test("manual preparation binds A across mid-compact resume but never rebinds a replacement or a deferred goal", async t => {
  for (const action of ["resume", "replace", "clear", "deferred", "deferred-paused"]) {
    const h = new Host(t);
    const deferred = action.startsWith("deferred");
    if (!deferred) {
      await h.command("private-A");
      await h.command("pause");
    }
    const release = holdIdle(h);
    if (deferred) {
      h.begin();
      await h.command("private-B");
    }
    h.fire("session_before_compact", { ...beforeCompact, reason: "manual",
      branchEntries: deferred ? unscannable : [invocation("A-only")] });
    if (action === "replace") await h.command("--replace private-B");
    if (action === "replace" || action === "deferred-paused") await h.command("pause");
    if (action === "resume" || action === "clear") await h.command(action);
    h.branch.push(invocation("foreign"), nativeEntry);
    const scan = t.mock.method(h.ctx.sessionManager, "getBranch");
    h.fire("session_compact", { fromExtension: false });
    if (action !== "resume") {
      assert.equal(scan.mock.callCount(), 0);
      assert.ok(!h.branch.some(e => isRecord(e) && e.customType === CONTRACT_ANCHOR_TYPE));
    }
    assert.equal(h.fire("context", { messages: [checkpoint] }), undefined);
    if (deferred) h.fire("agent_settled", { aborted: false });
    await release();
    if (h.goal?.status === "paused") await h.command("resume");
    if (action === "resume") assert.match(compactContract(h), /A-only/);
    else assert.equal(h.fire("context", { messages: [checkpoint] }), undefined);
  }
});

test("ENOSPC on either or both compaction writes preserves RAM, syncs and warns once", async t => {
  for (const failures of [[CONTRACT_ANCHOR_TYPE], [STATE_TYPE], [CONTRACT_ANCHOR_TYPE, STATE_TYPE]]) {
    const h = new Host(t);
    await h.command("task");
    h.branch.push(nativeEntry);
    const attempts: string[] = [];
    const statuses = h.statuses.length;
    h.loop.pi.appendEntry = (customType, data) => {
      assert.match(compactContract(h), /task/); // even the first I/O sees an initialized RAM anchor
      attempts.push(customType);
      if (failures.includes(customType)) throw Object.assign(new Error("disk full"), { code: "ENOSPC" });
      h.branch.push({ type: "custom", customType, data });
    };
    h.fire("session_compact", { fromExtension: false });
    assert.deepEqual(attempts, [CONTRACT_ANCHOR_TYPE, STATE_TYPE]);
    assert.equal(h.statuses.length, statuses + 1);
    assert.equal(h.notices.length, 1);
    assert.match(h.notices[0], /Disk persistence failed.*In-memory state.*\/reload or restart.*not guaranteed/);
    assert.match(compactContract(h), /task/);
  }
});

test("wave handoffs include full verification, log pointers and effective edits at both boundaries", async t => {
  for (const toolBoundary of [true, false]) {
    const h = new Host(t);
    await h.command("--wave-turns 1 work");
    setEvidence(h);
    h.branch.push(invocation("omitted"), invocation("replaced"), invocation("surviving"),
      { type: "context_edit", targetId: "replaced", replacement: null });
    const entries: SessionBoundaryDraft[] = [
      { type: "context_edit", targetId: "omitted", replacement: null },
      { type: "context_edit", targetId: "replaced", replacement: { content: toolRequest(["effective"]).content } },
    ];
    const decision = toolBoundary ? await h.turn(toolRequest(), { tools: 2, entries }) : await settleWave(h, entries);
    assert.deepEqual(decision?.entries?.slice(0, 2), entries);
    const draft = waveDraft(decision);
    assert.ok(draft);
    assert.ok(draft.summary.includes(evidence));
    assert.match(draft.summary, /original error/);
    const data = contractData(draft.summary);
    assert.deepEqual(data.maskedLogs, [pointer]);
    assert.deepEqual(data.recentTools, ["effective", "surviving"].map(callId => ({ tool: "probe", callId, status: "unresolved" })));
    assert.deepEqual(restoreFromBranch({ getBranch: () => [draft] })?.goal?.recentMaskedLogs, [pointer]);
    assert.deepEqual(h.goal.recentMaskedLogs, [pointer]);
  }
});

async function settleWave(h: Host, entries: SessionBoundaryDraft[]) {
  await h.turn();
  return h.settle(entries);
}

const GUARD = "external-compaction-guard";
const SKILLS_GUARD = "custom-skill-restore";
const CONTRACT = "pi-persistent-contract";

// The companion's context hook counts projected contributions up to its own
// checkpoint (not the goal's insertion point). No host extension is loaded.
function guardContext({ messages }: ContextEvent, ctx: ExtensionContext, name: string) {
  if (!messages.some(m => m.role === "compactionSummary")) return;
  const { entries } = ctx.sessionManager.buildSessionProjection();
  const compaction = entries[0]?.sourceEntry;
  if (compaction?.type !== "compaction") return;
  let position = 0;
  for (const { sourceEntry, messages: contribution } of entries) {
    if (sourceEntry.type === "custom" && sourceEntry.customType === name &&
        (sourceEntry.data as { compactionId: string }).compactionId === compaction.id) {
      const result = messages.filter(m => m.role !== "custom" || m.customType !== name);
      while (result[position]?.role === "toolResult") position++;
      result.splice(position, 0, {
        role: "custom", customType: name, display: false, timestamp: Date.parse(sourceEntry.timestamp),
        content: "[COMPACTION BOUNDARY] The retained messages above predate compaction. Re-read active files.",
        details: sourceEntry.data,
      });
      return { messages: result };
    }
    position += contribution.filter(m => m.role !== "system").length;
  }
  return undefined;
}

test("minimal projections still skip tool results and a preceding guard without duplicating the contract", async t => {
  const h = new Host(t);
  await h.command("work");
  h.branch.push(nativeEntry);
  h.fire("session_compact", { fromExtension: false });
  const guard = { role: "custom", customType: GUARD, display: false, details: { compactionId: nativeEntry.id } };
  const messages = [checkpoint, { role: "toolResult" }, guard, assistant()];
  const projected = h.fire<ContextEvent>("context", { messages });
  assert.deepEqual(projected.messages.map(m => m.role === "custom" ? m.customType : m.role),
    ["compactionSummary", "toolResult", GUARD, CONTRACT, "assistant"]);
  assert.equal(h.fire("context", projected), undefined);
});

test("only hidden guards tied to the current compaction move, preserving relative order and tool adjacency", async t => {
  const h = new Host(t);
  await h.command("guarded");
  h.branch.push(nativeEntry);
  h.fire("session_compact", { fromExtension: false });
  const hidden = { role: "custom", display: false, customType: "other", timestamp: checkpoint.timestamp, content: "hidden" };
  const current = { ...hidden, details: { compactionId: nativeEntry.id } };
  const stale = { ...current, details: { compactionId: "old" } };
  const visible = { ...current, display: true };
  const own = { ...current, customType: EVENT_TYPE };
  const guards = [GUARD, SKILLS_GUARD].map(customType => ({ ...current, customType }));
  const unrelated = [hidden, stale, visible, own];
  const { messages } = h.fire<ContextEvent>("context", { messages: [checkpoint, ...unrelated] });
  const contract = messages[1];
  assert.ok(contract.role === "custom" && contract.customType === CONTRACT);
  assert.deepEqual(messages.slice(2), unrelated);
  const before = [{ role: "system", content: "head" }, checkpoint, hidden];
  const pair = [toolRequest(), { role: "toolResult" }];
  const input = [...before, contract, ...unrelated, guards[0], ...pair, guards[1], hidden];
  const aligned = h.fire<ContextEvent>("context_with_system", { messages: input });
  assert.deepEqual(aligned.messages, [...before, ...guards, contract, ...unrelated, ...pair, hidden]);
  assert.equal(h.fire("context_with_system", aligned), undefined);
});

const codex: Model<"openai-codex-responses"> = {
  ...model, api: "openai-codex-responses", provider: "openai-codex",
  compat: { supportsMidConvoEffort: true, supportsMidConvoSystemMessages: true },
};
type WireBody = NonNullable<ReturnType<GoalLoop["wire"]["prepare"]>>;
interface Cached { lastRequestBody: WireBody; lastResponseItems: unknown[] }

async function codexWire() {
  const ai = import.meta.resolve("@earendil-works/pi-ai");
  const shared = await import(new URL("./api/openai-responses-shared.js", ai).href);
  const code = readFileSync(new URL("./api/openai-codex-responses.js", ai), "utf8");
  // Use Pi's private request builder and comparator verbatim, without opening a transport.
  function section(first: string, next: string) {
    const start = code.indexOf(`function ${first}(`);
    const end = code.indexOf(`function ${next}(`, start);
    assert.ok(start > 0 && end > start, `Pi helper ${first} is required`);
    return code.slice(start, end);
  }
  const providers = new Set(["openai", "openai-codex", "opencode"]);
  const helpers = runInNewContext(section("resolveReasoningEffort", "getServiceTierCostMultiplier") +
    section("requestBodyWithoutInput", "buildCachedWebSocketRequestBody") +
    "\n({ buildRequestBody, requestBodyWithoutInput, getCachedWebSocketInputDelta })", {
      CODEX_TOOL_CALL_PROVIDERS: providers, prepareResponsesPrompt: shared.prepareResponsesPrompt,
    }, { timeout: 1500 }) as {
      buildRequestBody(...args: unknown[]): WireBody;
      requestBodyWithoutInput(body: WireBody): unknown;
      getCachedWebSocketInputDelta(body: WireBody, previous: Cached): unknown[] | undefined;
    };
  return {
    payload(messages: AgentMessage[]) {
      return helpers.buildRequestBody(codex, { messages }, { reasoningEffort: "low" }, "session", new Map(), "low");
    },
    response(message: AssistantMessage): unknown[] {
      return shared.convertResponsesMessages(codex, { messages: [message] }, providers);
    },
    assertDelta(body: WireBody, previous: Cached) {
      const { lastRequestBody, lastResponseItems } = previous;
      const baseline = [...lastRequestBody.input, ...lastResponseItems];
      const nonInput = (b: WireBody) => JSON.stringify(helpers.requestBodyWithoutInput(b));
      const nonInputEq = nonInput(body) === nonInput(lastRequestBody);
      const prefixEq = JSON.stringify(body.input.slice(0, baseline.length)) === JSON.stringify(baseline);
      assert.deepEqual({ nonInputEq, prefixEq }, { nonInputEq: true, prefixEq: true });
      assert.ok(body.input.length > baseline.length);
      assert.deepEqual(helpers.getCachedWebSocketInputDelta(body, previous), body.input.slice(baseline.length));
    },
  };
}

async function retainedCancellation(h: Host, manager: import("@earendil-works/pi-coding-agent").SessionManager) {
  await h.command("cancelled-before-transport");
  h.idle = false;
  const message = h.startMessage;
  h.begin(message);
  assert.equal(h.fire("message_end", { message }), undefined);
  const target = manager.appendCustomMessageEntry(EVENT_TYPE, message.content, true, message.details);
  await h.command("clear");
  h.idle = true;
  h.fire("agent_settled", { aborted: true });
  manager.appendCustomMessageEntry(EVENT_TYPE, "", false, {});
  return { target, message };
}

test("late cancellation is restored only from the selected branch, never from a different session", async t => {
  const { SessionManager } = await import("@earendil-works/pi-coding-agent");
  const h = new Host(t);
  const manager = SessionManager.inMemory(h.cwd);
  h.ctx.sessionManager = manager;
  h.loop.pi.appendEntry = (type, data) => { manager.appendCustomEntry(type, data); };
  const { target, message } = await retainedCancellation(h, manager);
  const cancelledLeaf = manager.getLeafId()!;
  const context = () => h.fire("context", { messages: [message] });
  h.fire("session_start", { reason: "reload" });
  assert.deepEqual(context(), { messages: [] });
  manager.branch(target);
  h.fire("session_tree");
  assert.equal(context(), undefined);
  manager.branch(cancelledLeaf);
  h.fire("session_tree");
  assert.deepEqual(context(), { messages: [] });
  const independent = SessionManager.inMemory(h.cwd);
  independent.appendCustomMessageEntry(EVENT_TYPE, message.content, true, message.details);
  h.ctx.sessionManager = independent;
  h.fire("session_start", { reason: "resume" });
  assert.equal(context(), undefined);
});

async function compactWithGuard(h: Host, guardFirst: boolean | null, hidden = false) {
  const { SessionManager, ExtensionRunner, createExtensionRuntime } = await import("@earendil-works/pi-coding-agent");
  const manager = SessionManager.inMemory(h.cwd);
  bindSession(h, manager);
  h.ctx.model = codex;
  manager.appendMessage({ role: "system", content: "System instructions", timestamp: 1 });
  const oldId = manager.appendCompaction("same", null, 100);
  const kept = manager.appendMessage({ role: "user", content: "retained", timestamp: 2 });
  if (hidden) await retainedCancellation(h, manager);
  await h.command("--persistent inspect files");
  setEvidence(h);
  const name = hidden ? SKILLS_GUARD : GUARD;
  manager.appendCustomEntry(name, { compactionId: oldId, skills: [], documents: [] });
  const omitted = manager.appendMessage(assistant("omitted"));
  manager.appendContextEdit(omitted, null);
  const callId = "call_read|fc_read";
  manager.appendMessage({ ...toolRequest([callId]), api: codex.api, provider: codex.provider, providerThinkingLevel: "low" });
  manager.appendMessage({ role: "toolResult", toolName: "probe", toolCallId: callId, isError: false,
    timestamp: 3, content: [{ type: "text", text: "retained tool result" }] });
  manager.appendMessage({ ...assistant("retained answer"), api: codex.api, provider: codex.provider });
  h.fire("session_before_compact", { branchEntries: manager.getBranch(), signal: new AbortController().signal });
  const id = manager.appendCompaction("same", kept, 100000);
  // Simulate Pi 1.10 finding the first entry by summary instead of the newest id.
  const compactionEntry = manager.getEntry(oldId);
  assert.equal(compactionEntry?.type, "compaction");
  const appendGuard = () => {
    const compactionId = manager.buildSessionProjection().entries[0].sourceEntry.id;
    manager.appendCustomEntry(name, { compactionId, skills: [], documents: [] });
  };
  const guard = { path: "compaction-guard", handlers: new Map<string, unknown[]>([
    ["context", [(event: ContextEvent, ctx: ExtensionContext) => guardContext(event, ctx, name)]],
    ["session_compact", [appendGuard]],
  ]) };
  const persistent = { path: "pi-persistent", handlers: new Map([...h.handlers].map(([name, fn]) => [name, [fn]])) };
  const ordered = guardFirst === null ? [persistent] : guardFirst ? [guard, persistent] : [persistent, guard];
  const runner = new ExtensionRunner(ordered as ConstructorParameters<typeof ExtensionRunner>[0],
    createExtensionRuntime(), h.cwd, manager, h.ctx.modelRegistry);
  runner.onError(error => assert.fail(error.error));
  await runner.emit({ type: "session_compact", compactionEntry, fromExtension: false, reason: "overflow", willRetry: true });
  const saved = savedAnchor(manager);
  assert.equal(saved.compactionId, id);
  const first = manager.buildSessionProjection().entries[0].messages;
  assert.deepEqual(first.map(m => m.role), ["system", "compactionSummary"]);
  assert.equal(saved.digest, anchorDigest(first[1]));
  return { manager, runner, name };
}

test("filtered retained entries do not move the post-compaction contract without a guard", async t => {
  const h = new Host(t);
  const { manager, runner } = await compactWithGuard(h, null, true);
  const project = () => runner.emitContext(manager.buildSessionProjection().messages);
  const first = await project();
  assert.equal(first.length, 7);
  assert.equal(first.at(-1)?.role, "custom");
  manager.appendMessage(assistant("post-compaction answer"));
  assert.deepEqual((await project()).slice(0, first.length), first);
});

async function checkGuardOrders(t: TestContext, hidden: boolean) {
  const { convertToLlm } = await import("@earendil-works/pi-coding-agent");
  const wire = await codexWire();
  t.mock.method(Date, "now", () => 1800000000000);
  const byOrder: string[][] = [];
  for (const guardFirst of [true, false]) {
    const h = new Host(t);
    const { manager, runner, name } = await compactWithGuard(h, guardFirst, hidden);
    const serialized: string[] = [];
    let previous: Cached | undefined;
    for (let i = 1; i <= 3; i++) {
      // The immediate overflow retry has no new user message to anchor a contract to.
      if (i > 1) manager.appendMessage({ role: "user", content: `post ${i}`, timestamp: 100 + i });
      const projected = manager.buildSessionProjection().messages;
      const messages = await runner.emitContext(projected);
      const roles = messages.map(m => m.role === "custom" ? m.customType : m.role);
      assert.deepEqual(roles.slice(0, 8), ["system", "compactionSummary", "user", "assistant", "toolResult", "assistant",
        name, CONTRACT]);
      assert.deepEqual(roles.slice(8), Array(i - 1).fill(["assistant", "user"]).flat());
      assert.equal(roles.filter(r => r === CONTRACT).length, 1);
      assert.equal(roles.filter(r => r === name).length, 1);
      assert.deepEqual(await runner.emitContext(messages), messages);
      const payload = wire.payload(convertToLlm(messages));
      const body = h.fire<WireBody>("before_provider_request", { payload });
      assert.ok(body);
      const json = JSON.stringify(body);
      assert.match(json, /retained answer.*COMPACTION BOUNDARY.*goal_contract.*unique-final-marker/);
      assert.match(json, /persistent_mode/);
      serialized.push(json);
      if (previous) wire.assertDelta(body, previous);
      const reply: AssistantMessage = { ...assistant(), api: codex.api, provider: codex.provider, providerThinkingLevel: "low",
        content: [{ type: "text", text: "progress", textSignature: `msg_${i}` }] };
      manager.appendMessage(reply);
      previous = { lastRequestBody: body, lastResponseItems: wire.response(reply) };
      assert.equal(previous.lastResponseItems.length, 1);
      h.goal.wallStartedAt -= 5000;
      h.goal.lastVerifySummary = `different evidence ${i}`;
    }
    byOrder.push(serialized);
  }
  assert.deepEqual(byOrder[0], byOrder[1]);
}

test("both guard orders give one post-retained contract and exact Pi WS prefixes on overflow retry and turns 2–3",
  t => checkGuardOrders(t, false));
test("both guard orders preserve exact Pi WS prefixes through turn 3 with retained cancelled and empty events",
  t => checkGuardOrders(t, true));

test("reload pauses, branch navigation restores only the selected branch, and new resets state", async t => {
  const h = new Host(t);
  await h.command("--persistent task");
  const saved = h.branch.slice();
  h.fire("session_start", { reason: "reload" });
  assert.equal(h.goal.status, "paused");
  assert.equal(h.branch.length, 2);
  assert.match(h.notices.at(-1)!, /Goal paused after reload.*\/goal resume/);
  const gen = h.state.goalGeneration;
  h.branch = [];
  h.fire("session_tree");
  assert.equal(h.state.goal, null);
  h.branch = saved;
  h.fire("session_tree");
  assert.ok(h.state.goalGeneration > gen);
  assert.equal(h.goal.status, "paused");
  assert.match(h.notices.at(-1)!, /Goal paused after restore.*\/goal resume/);
  assert.equal(h.state.persistent.enabled, true);
  await h.command("resume");
  assert.equal(h.goal.status, "active");
  assert.equal(h.startMessage.details.kind, "resumed");
  h.fire("session_start", { reason: "new" });
  assert.equal(h.state.goal, null);
  assert.equal(h.state.persistent.enabled, false);
  for (const reason of ["fork", "resume", "startup"]) {
    h.fire("session_start", { reason });
    assert.equal(h.goal.objective, "task");
    assert.equal(h.goal.status, "paused");
    await h.command("resume");
    assert.equal(h.goal.status, "active");
  }
});

test("tree restore defers the paused snapshot and reload flushes the frozen wall time", async t => {
  const { SessionManager } = await import("@earendil-works/pi-coding-agent");
  let now = 14_461_000;
  t.mock.method(Date, "now", () => now);
  for (const mode of ["immediate", "casual", "veto"]) {
    const h = new Host(t);
    const manager = SessionManager.inMemory(h.cwd);
    bindSession(h, manager);
    await h.command("--wall 2h task");
    h.goal.wallStartedAt = 1000;
    h.goal.wallPausedAccumMs = 0;
    h.goal.updatedAt = 61_000;
    h.loop.persist(h.ctx);
    const activeLeaf = manager.getLeafId()!;
    const beforeTree = manager.getBranch().length;
    h.fire("session_tree");
    assert.equal(h.goal.status, "paused", mode);
    assert.equal(manager.getBranch().length, beforeTree, `${mode}: /tree must not append entries`);
    assert.equal(activeWallSec(h.goal, now), 60, mode);
    if (mode === "casual") {
      manager.appendMessage({ role: "user", content: "casual", timestamp: now });
      manager.appendMessage({ ...assistant("casual reply"), timestamp: now });
      assert.notEqual(manager.getLeafId(), activeLeaf);
    }
    if (mode === "veto") h.fire("session_before_switch", { reason: "new" });
    h.fire("session_shutdown", { reason: "reload" });
    const flushed = manager.getBranch().at(-1);
    assert.equal(flushed?.type, "custom", mode);
    assert.ok(flushed && flushed.type === "custom");
    assert.equal(flushed.customType, STATE_TYPE);
    const saved = flushed.data as PersistedSnapshot;
    assert.equal(saved.goal?.status, "paused");
    assert.equal(saved.goal.wallPausedAccumMs, 60_000);
    const restarted = new Host(t);
    bindSession(restarted, manager);
    restarted.fire("session_start", { reason: "reload" });
    assert.equal(restarted.goal.id, h.goal.id, mode);
    assert.equal(restarted.goal.status, "paused", mode);
    assert.equal(activeWallSec(restarted.goal, now), 60, mode);
    await restarted.command("resume");
    assert.equal(restarted.goal.status, "active", mode);
    assert.equal(restarted.startMessage.details.kind, "resumed", mode);
    assert.equal(activeWallSec(restarted.goal, now), 60, mode);
  }
});

test("reload flush warns when the paused tree snapshot cannot be persisted", async t => {
  const h = new Host(t);
  await h.command("--wall 2h task");
  h.fire("session_tree");
  assert.equal(h.goal.status, "paused");
  const notify = t.mock.method(h.ctx.ui, "notify");
  const original = h.loop.pi.appendEntry;
  h.loop.pi.appendEntry = () => { throw new Error("ENOSPC"); };
  try {
    h.fire("session_shutdown", { reason: "reload" });
  } finally {
    h.loop.pi.appendEntry = original;
  }
  assert.ok(notify.mock.calls.some(call =>
    call.arguments[0] === "Could not save paused goal state before reload; active wall time may drift on next load." &&
    call.arguments[1] === "warning"));
});

async function lateBoundary(h: Host, type: "turn_end" | "agent_before_settle", veto: boolean, fork = false) {
  const delayed = barrier();
  const switching = fork ? { type: "session_before_fork", entryId: "1", position: "before" } as const
    : { type: "session_before_switch", reason: "new" } as const;
  const runner = await orderedRunner(h, {
    [type]: delayed.handler, [switching.type]: () => veto ? { cancel: true } : undefined,
  });
  await h.command("work");
  h.idle = false;
  h.begin(h.startMessage);
  h.fire("turn_start");
  h.request();
  const message = assistant();
  if (type === "agent_before_settle") await h.end(message);
  const pending = runner.emitBoundary({
    type, outcome: "completed", message, messageEntryId: "1", turnIndex: 0, toolResults: [], toolResultEntryIds: [],
  }, () => ({ contextMessages: [message], contextEntries: [], llmMessages: [message], pendingMessages: [], canContinue: true }));
  await delayed.entered;
  if (!veto) await h.command("clear");
  const decision = await runner.emit(switching);
  assert.equal(!!decision?.cancel, veto);
  if (veto) {
    assert.equal(h.loop.ownsCurrentOrPendingRun(h.goal.id), true);
    await h.command("pause");
  }
  assert.equal(h.aborted, 1);
  assert.deepEqual(h.fire("tool_call"), stoppedTool);
  delayed.release();
  const stale = await pending;
  assert.equal(snapshot(stale).goal?.status, "active");
  h.branch.push(...stale.entries);
  const oldBranch = { getBranch: () => h.branch };
  assert.equal(restoreFromBranch(oldBranch)?.goal?.status, "active");
  const writes = h.branch.length;
  h.idle = true;
  await runner.emit({ type: "agent_settled", aborted: true });
  assert.equal(h.branch.length, writes + 1);
  assert.deepEqual(restoreFromBranch(oldBranch), h.state.snapshot());
  if (veto) {
    assert.equal(h.goal.status, "paused");
    h.fire("turn_start");
    assert.equal(h.branch.length, writes + 1);
  } else {
    await runner.emit({ type: "session_shutdown", reason: "new" });
    assert.equal(restoreFromBranch(oldBranch)?.goal, null);
  }
}

for (const type of ["turn_end", "agent_before_settle"] as const) {
  test(`${type} delayed second handler: accepted and vetoed session switches reconcile one terminal snapshot`, async t => {
    for (const veto of [false, true]) await lateBoundary(new Host(t), type, veto);
    await lateBoundary(new Host(t), type, true, true);
  });
}

test("turn_start and before-settle entry consume a late draft only once", async t => {
  for (const next of ["turn_start", "agent_before_settle"]) {
    const h = new Host(t);
    await h.command("work");
    const stale = await h.turn();
    await h.command("pause");
    h.branch.push(...stale!.entries!);
    const writes = h.branch.length;
    await h.fire(next, h.boundary());
    assert.equal(h.branch.length, writes + 1);
    assert.equal(restoreFromBranch({ getBranch: () => h.branch })?.goal?.status, "paused");
    h.fire("agent_settled", { aborted: true });
    assert.equal(h.branch.length, writes + 1);
  }
});

test("streaming abort pauses once, does not charge or send a continuation", async t => {
  const h = new Host(t);
  await h.command("work");
  const writes = h.branch.length;
  assert.equal(await h.turn({ ...assistant(), stopReason: "aborted" }), undefined);
  h.fire("agent_settled", { aborted: true });
  assert.equal(h.goal.status, "paused");
  assert.equal(h.goal.tokensUsed, 0);
  assert.equal(h.goal.totalTurns, 0);
  assert.equal(h.sent.length, 1);
  assert.equal(h.branch.length, writes + 1);
  assert.equal(await h.settle(), undefined);
  await h.command("resume");
  await h.turn({ ...assistant(), stopReason: "aborted" });
  const result = await h.settle([upstream]);
  assert.equal(result?.continue, false);
  assert.equal(snapshot(result).goal?.status, "paused");
});

const prematureStream = "Stream ended before a terminal response event";

async function failedRequest(h: Host, message: string, status?: number) {
  await h.turn(assistant("", message), { status });
  const decision = await h.settle();
  assert.equal(decision?.continue, false);
  h.fire("agent_settled", { aborted: false });
  return snapshot(decision).goal!;
}

test("transient HTTP and stream failures enter bounded idle backoff, not a parallel continuation", async t => {
  const messages = [prematureStream, "503 subscription_sharing_user_unavailable", "subscription_sharing_user_unavailable",
    "OpenAI API error (502): Bad Gateway", "HTTP 504 Gateway Timeout", "Service temporarily unavailable", "UNAVAILABLE",
    "rpc: 502 Bad Gateway", "proxy: 504 Gateway Timeout", "status_code=503", "Error Code 502: upstream", "HTTP/1.1 503",
    "service_unavailable", "503: backend", "HTTP/2 502", "temporarily-unavailable"];
  const cases: [string, number?][] = [["upstream", 502], ["upstream", 503], ["upstream", 504], [prematureStream, 200],
    ["invalid_request_error", 503]];
  for (const message of messages) cases.push([message]);
  for (const [message, status] of cases) {
    const h = new Host(t);
    await h.command("task");
    const goal = await failedRequest(h, message, status);
    assert.equal(goal.status, "usage_limited", `${status}: ${message}`);
    assert.equal(goal.quotaWaits, 1);
    assert.ok(goal.nextRetryAt && goal.nextRetryAt > Date.now());
    assert.ok(h.state.backoffTimer);
    assert.equal(h.triggers.length, 1);
  }
});

test("permanent HTTP, SSE and provider errors win over transient prose, not arbitrary numbers", async t => {
  const mixed = `503 UNAVAILABLE temporarily unavailable overloaded ${prematureStream}`;
  const errors = ["OpenAI API error (403): Service temporarily unavailable", "400 Bad Request: temporarily unavailable",
    "Error Code 401: rate limit", "invalid_request_error: maximum allowed value is 503", "Limit exceeded: maximum allowed value is 503",
    "Model foo is unavailable", "permission_error: overloaded", "not_found_error: 429", "authentication_error: UNAVAILABLE",
    "HTTP/1.1 404: overloaded", "status-code:403 UNAVAILABLE", `invalid_request_error: ${prematureStream}`];
  const cases: [string, number?][] = [400, 401, 403, 404].map(status => [mixed, status]);
  for (const message of errors) cases.push([message], [message, 200]);
  for (const [message, status] of cases) {
    const h = new Host(t);
    await h.command("task");
    const goal = await failedRequest(h, message, status);
    assert.equal(goal.status, "blocked", `${status}: ${message}`);
    assert.equal(goal.quotaWaits, 0);
    assert.equal(goal.nextRetryAt, null);
    assert.equal(h.state.backoffTimer, undefined);
  }
});

test("transient retry honors zero waits, cap exhaustion, Escape, input, pause and clear", async t => {
  for (const action of ["zero", "exhaust", "escape", "input", "pause", "clear"]) {
    const h = new Host(t, "tui");
    await h.command(`--quota-waits ${action === "zero" ? 0 : 1} work`);
    const goal = h.goal;
    await h.turn(assistant("", "upstream"), { status: 503 });
    await h.settle();
    if (action === "exhaust") goal.nextRetryAt = Date.now();
    h.fire("agent_settled", { aborted: false });
    if (action !== "zero") assert.ok(h.state.backoffTimer);
    if (action === "exhaust") {
      await until(() => goal.status === "active", "transient retry");
      await failedRequest(h, prematureStream, 200);
      assert.equal(goal.quotaWaits, 1);
    } else if (action === "escape") h.terminal!("\x1b");
    else if (action === "input") h.fire("input");
    else if (action !== "zero") await h.command(action);
    assert.equal(h.state.backoffTimer, undefined, action);
    if (action === "clear") assert.equal(h.state.goal, null);
    else assert.equal(goal.nextRetryAt, null, action);
    if (action === "zero" || action === "exhaust") assert.equal(goal.status, "usage_limited");
  }
});

test("unrelated failures never retry or charge paused or deferred goals", async t => {
  for (const deferred of [true, false]) {
    const h = new Host(t);
    if (!deferred) {
      await h.command("A");
      await h.command("pause");
    }
    const release = holdIdle(h);
    h.begin();
    if (deferred) await h.command("B");
    const original = h.state.snapshot();
    for (const status of [503, 200]) {
      await h.turn(assistant("", prematureStream), { status });
      assert.equal(await h.settle(), undefined);
      assert.deepEqual(h.state.snapshot(), original);
      assert.equal(h.state.backoffTimer, undefined);
    }
    h.fire("agent_settled", { aborted: false });
    await release();
  }
});

test("quota handoff settles immediately and every cancellation path clears its external timer", async t => {
  const clears = t.mock.method(globalThis, "clearTimeout");
  for (const action of ["input", "pause", "clear", "resume", "agent_start", "session_before_switch", "session_before_fork", "session_shutdown"]) {
    const h = new Host(t);
    await h.command("work");
    await h.turn(assistant("", "usage_limit exceeded"), { status: 429 });
    const start = performance.now();
    const decision = await h.settle([upstream]);
    assert.ok(performance.now() - start < 1000);
    assert.equal(decision?.continue, false);
    assert.equal(snapshot(decision).goal?.status, "usage_limited");
    assert.equal(h.goal.quotaWaits, 1);
    assert.equal(h.state.backoffTimer, undefined);
    assert.ok(h.goal.nextRetryAt! > Date.now() + 55_000);
    h.fire("agent_settled", { aborted: false });
    const timer = h.state.backoffTimer;
    assert.ok(timer);
    const at = performance.now();
    const result = h.commands.has("goal") && ["pause", "clear", "resume"].includes(action)
      ? h.command(action) : h.fire(action);
    const elapsed = performance.now() - at;
    assert.equal(h.state.backoffTimer, undefined, action);
    assert.ok(clears.mock.calls.some(call => call.arguments[0] === timer), action);
    assert.ok(elapsed < 50, `${action} cancellation took ${elapsed} ms`);
    await result;
    assert.equal(h.sent.filter(e => e.triggerTurn).length, action === "resume" ? 2 : 1);
  }
});

test("quota wake during delayed agent_settled validates deferred triggers before transport in either pause order", async t => {
  for (const action of ["active", "pause-first", "pause", "clear", "--replace newer"]) {
    const h = new Host(t);
    await h.command("retry-marker");
    h.begin(h.startMessage);
    await h.turn(assistant("", "rate_limit"), { status: 429 });
    await h.settle();
    const pause = barrier();
    const runner = await orderedRunner(h, { agent_settled: pause.handler });
    h.goal.nextRetryAt = Date.now() + 10;
    const pending = runner.emit({ type: "agent_settled", aborted: false });
    await pause.entered;
    if (action === "pause-first") {
      await h.command("pause");
      await delay(30);
    } else await until(() => h.triggers.length >= 2, "queued quota trigger");
    const queued = h.triggers[1];
    assert.equal(!!queued, action !== "pause-first");
    if (action !== "active" && action !== "pause-first") await h.command(action);
    assert.equal(h.aborted, 0, "Pi reports idle during settled handlers");
    pause.release();
    await pending;
    let transports = 0;
    if (queued) {
      h.idle = false;
      h.begin(queued);
      if (!h.aborted) { h.request(); transports++; }
      else {
        h.fire("turn_start");
        if (action === "--replace newer") assert.equal(h.loop.ownsCurrentOrPendingRun(h.goal.id), false);
        const message = { ...queued, role: "custom", display: true, timestamp: 1 };
        assert.deepEqual(h.fire("context", { messages: [message] }), { messages: [] });
        h.fire("agent_settled", { aborted: true });
      }
    }
    assert.equal(transports, action === "active" ? 1 : 0);
    if (action === "--replace newer") {
      assert.equal(h.goal.status, "active");
      h.begin(h.startMessage);
      assert.equal(h.aborted, 1);
      assert.equal(h.loop.ownsCurrentOrPendingRun(h.goal.id), true);
    }
  }
});

test("quota delays increase to four intervals, stay capped, and stop after the fifth wait", async t => {
  let now = 1_800_000_000_000;
  t.mock.method(Date, "now", () => now);
  const h = new Host(t);
  await h.command("--quota-waits 5 --quota-backoff 10s work");
  for (const [index, seconds] of [10, 20, 30, 40, 40].entries()) {
    await h.turn(assistant("", "rate_limit"), { status: 429 });
    const goal = snapshot(await h.settle()).goal!;
    assert.equal(goal.status, "usage_limited");
    assert.equal(goal.quotaWaits, index + 1);
    assert.equal(goal.nextRetryAt, now + seconds * 1000);
    // Reach the scheduled instant without sleeping through the backoff.
    now = goal.nextRetryAt;
    h.fire("agent_settled", { aborted: false });
    await until(() => h.goal.status === "active", "quota backoff");
    assert.equal(h.goal.status, "active");
    assert.equal(h.goal.nextRetryAt, null);
  }
  await h.turn(assistant("", "rate_limit"), { status: 429 });
  const exhausted = snapshot(await h.settle()).goal!;
  assert.equal(exhausted.quotaWaits, 5);
  assert.equal(exhausted.nextRetryAt, null);
  assert.equal(exhausted.status, "usage_limited");
});

test("quota retry wakes an idle goal once, respects exhaustion and ignores a busy session", async t => {
  for (const idle of [true, false]) {
    const h = new Host(t);
    await h.command("--quota-waits 1 work");
    await h.turn(assistant("", "rate_limit"));
    await h.settle();
    h.goal.nextRetryAt = Date.now();
    h.idle = idle;
    h.fire("agent_settled", { aborted: false });
    await until(() => !h.state.backoffTimer, "quota timer completion");
    assert.equal(h.goal.status, idle ? "active" : "usage_limited");
    assert.equal(h.sent.length, idle ? 2 : 1);
    if (!idle) continue;
    assert.equal(h.sent.at(-1)!.message.customType, EVENT_TYPE);
    assert.equal(h.sent.at(-1)!.triggerTurn, true);
    assert.equal(h.goal.nextRetryAt, null);
    await h.turn(assistant("", "overloaded"));
    const exhausted = await h.settle();
    assert.equal(h.goal.nextRetryAt, null);
    assert.equal(exhausted?.entries?.at(-1)?.type, "custom_message");
    h.fire("agent_settled", { aborted: false });
    assert.equal(h.state.backoffTimer, undefined);
  }
});

function slowGit(t: TestContext) {
  createExecutableShim(t, "git", "#!/bin/sh\necho $$ > git-pid\nexec sleep 30\n");
}

async function assertProbeGone(h: Host) {
  const pid = Number(readFileSync(h.file("git-pid"), "utf8"));
  assert.ok(pid > 1);
  // execFile may reject for signal cancellation just before its child has exited.
  for (let i = 0; i < 100; i++) {
    try { process.kill(pid, 0); }
    catch (error) {
      assert.equal((error as NodeJS.ErrnoException).code, "ESRCH");
      return;
    }
    await delay(10);
  }
  assert.fail("git probe outlived cancellation");
}

test("baseline capture is cancellable before any goal, snapshot, linked mode or trigger exists", async t => {
  slowGit(t);
  for (const action of ["pause", "clear", "wave", "input", "agent_start", "session_before_switch", "session_before_fork", "session_tree",
    "session_shutdown", "new goal", "--replace new goal", "generation"]) {
    const h = new Host(t);
    const generation = h.state.goalGeneration;
    const pending = h.command("--persistent --verify true unfinished");
    await waitForFile(h.file("git-pid"));
    assert.equal(h.state.goal, null);
    assert.equal(h.state.goalGeneration, generation);
    assert.equal(h.state.persistent.enabled, false);
    assert.equal(h.branch.length, 0);
    assert.equal(h.sent.length, 0);
    const signal = h.loop.pendingCreate!.controller.signal;
    if (action === "generation") {
      h.state.clear();
      h.loop.persist(h.ctx);
    } else if (h.handlers.has(action)) h.fire(action);
    else await h.command(action);
    assert.equal(signal.aborted, true, action);
    await pending;
    await assertProbeGone(h);
    assert.equal(h.loop.pendingCreate, undefined);
    assert.equal(h.aborted, 0);
    assert.equal(h.state.persistent.enabled, false);
    assert.deepEqual(h.notices, action === "generation"
      ? ["The active goal changed while preparing the new goal. Re-run /goal."] : [], action);
    const replaced = action.endsWith("new goal");
    assert.equal(h.state.snapshot().goal?.objective, replaced ? "new goal" : undefined);
    assert.equal(h.sent.length, replaced ? 1 : 0);
    assert.equal(h.branch.length, replaced || action === "generation" ? 1 : 0);
  }
});

test("a cancelled replacement baseline leaves the prior active goal and its in-flight run untouched", async t => {
  const h = new Host(t);
  await h.command("--persistent first");
  h.idle = false;
  h.begin(h.startMessage);
  const before = h.state.snapshot();
  slowGit(t);
  const pending = h.command("--replace --deliverable report second");
  await waitForFile(h.file("git-pid"));
  h.fire("input");
  await pending;
  await assertProbeGone(h);
  assert.equal(h.aborted, 0);
  assert.deepEqual(h.state.snapshot(), before);
  assert.equal(h.sent.length, 1);
  assert.equal(h.branch.length, 1);
  assert.ok(h.loop.ownsCurrentOrPendingRun(h.goal.id));
});

test("baseline capture timeout commits an incomplete goal once and starts wall accounting at commit", async t => {
  slowGit(t);
  for (const flag of ["--wall 1s", "--verify-timeout 1s"]) {
    const h = new Host(t);
    const start = Date.now();
    await h.command(`${flag} --verify true work`);
    assert.ok(Date.now() - start < 3000);
    await assertProbeGone(h);
    assert.equal(h.goal.initialWorkspaceFp, null);
    assert.equal(h.goal.initialWorkspaceFpState, "incomplete");
    assert.equal(h.goal.status, "active");
    assert.ok(h.goal.wallStartedAt >= start + 900);
    assert.equal(h.loop.pendingCreate, undefined);
    assert.equal(h.triggers.length, 1);
    assert.equal(h.branch.length, 1);
  }
});

test("wall-limited mechanical and prose git probes preserve an existing streak even when input arrives", async t => {
  const cases = [new Host(t), new Host(t)];
  await cases[0].command("--wall 1s --verify 'touch ran' work");
  await cases[1].command("--wall 1s work");
  slowGit(t);
  for (const h of cases) {
    h.goal.noProgressStreak = 2;
    h.goal.wallStartedAt = Date.now() - 600;
    await h.turn();
    const start = Date.now();
    const pending = h.settle();
    await waitForFile(h.file("git-pid"));
    h.pending = true;
    const decision = await pending;
    assert.ok(Date.now() - start < 2500);
    await assertProbeGone(h);
    assert.equal(decision?.continue, false);
    assert.equal(snapshot(decision).goal?.budgetExceededReason, "wall");
    assert.equal(h.goal.status, "budget_limited");
    assert.equal(h.goal.noProgressStreak, 2);
    assert.equal(h.goal.verifiedCompleteGen, null);
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.equal(h.goal.lastVerifySummary, null);
    assert.equal(existsSync(h.file("ran")), false);
  }
});

test("wall expiry between a complete audit and afterAudit outranks completion", async t => {
  let now = 1_800_000_000_000;
  t.mock.method(Date, "now", () => now);
  const h = new Host(t);
  await h.command("--wall 1s work");
  assert.equal((await h.update()).isError, false);
  await h.turn();
  let checks = 0;
  h.ctx.hasPendingMessages = () => {
    // The second queue check is after the audit resolved, just before the final decision.
    if (++checks === 2) now += 1000;
    return false;
  };
  const decision = await h.settle();
  assert.equal(checks, 2);
  assert.equal(snapshot(decision).goal?.status, "budget_limited");
  assert.equal(h.goal.budgetExceededReason, "wall");
  assert.equal(h.goal.completedAt, null);
});

test("update_goal refuses exhausted wall and tokens before spawning, including prose goals", async t => {
  for (const verifier of ["", "--verify 'touch ran'"]) {
    for (const limit of ["wall", "tokens"]) {
      const h = new Host(t);
      await h.command(`--tokens 10 --wall 1s ${verifier} task`);
      if (limit === "wall") h.goal.wallStartedAt -= 1100;
      else h.goal.tokensUsed = 10;
      const before = h.state.snapshot();
      const result = await h.update();
      assert.equal(result.isError, true);
      assert.match(JSON.stringify(result.content), /budget/);
      assert.equal(existsSync(h.file("ran")), false);
      assert.deepEqual(h.state.snapshot(), before);
    }
  }
});

test("wall expiry inside update_goal or settlement kills the shell without recording a failure or a pass", async t => {
  for (const update of [true, false]) {
    const h = new Host(t);
    await h.command("--wall 1s --verify 'echo $$ > pid; exec sleep 30' work");
    h.goal.noProgressStreak = 2;
    h.goal.wallStartedAt = Date.now() - 550;
    await h.turn();
    const start = Date.now();
    if (update) assert.equal((await h.update()).isError, true);
    const result = await h.settle();
    assert.ok(Date.now() - start < 3000);
    const pid = Number(readFileSync(h.file("pid"), "utf8"));
    assert.ok(pid > 1);
    assert.throws(() => process.kill(-pid, 0), { code: "ESRCH" });
    assert.equal(snapshot(result).goal?.budgetExceededReason, "wall");
    assert.equal(h.goal.noProgressStreak, 2);
    assert.equal(h.goal.lastVerifyExitCode, null);
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.equal(h.goal.verifiedCompleteGen, null);
    assert.equal(h.goal.falseDoneIntercepts, 0);
  }
});

test("a late successful verifier result cannot mark completion after wall expiry", async t => {
  let now = 1_800_000_000_000;
  t.mock.method(Date, "now", () => now);
  for (const tool of [false, true]) {
    const h = new Host(t);
    await h.command("--wall 1s --verify 'touch done' work");
    await h.turn();
    const operation = h.loop.operation.bind(h.loop);
    h.loop.operation = async (run, signal) => {
      const result = await operation(run, signal);
      now += 1000;
      return result;
    };
    if (tool) assert.equal((await h.update()).isError, true);
    assert.equal(snapshot(await h.settle()).goal?.budgetExceededReason, "wall");
    assert.equal(existsSync(h.file("done")), true);
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.equal(h.goal.lastVerifySummary, null);
    assert.equal(h.goal.verifiedCompleteGen, null);
    assert.equal(h.goal.falseDoneIntercepts, 0);
  }
});

test("prose verification timeout without wall exhaustion reports the interruption as a blocker", async t => {
  const h = new Host(t);
  slowGit(t);
  await h.command("--verify-timeout 1s --wall 30s work");
  assert.equal(existsSync(h.file("git-pid")), false, "prose creation must not probe git");
  await h.turn();
  assert.equal(snapshot(await h.settle()).goal?.status, "blocked");
  assert.match(h.goal.blocker!, /Verification timed out/);
  assert.equal(h.goal.budgetExceededReason, null);
  await assertProbeGone(h);
});

test("verify timeout remains a mechanical failure, not a wall limit", async t => {
  const h = new Host(t);
  await h.command("--wall 20s --verify-timeout 1s --verify 'exec sleep 30' task");
  await h.turn();
  assert.equal((await h.settle())?.continue, true);
  assert.equal(h.goal.status, "active");
  assert.equal(h.goal.lastVerifyExitCode, 124);
  assert.match(h.goal.lastVerifySummary!, /Verification timed out/);
  assert.equal(h.goal.noProgressStreak, 1);
  assert.equal(h.goal.budgetExceededReason, null);
});

test("pause, clear and replace cancel live checks without charging a failed attempt", async t => {
  for (const action of ["pause", "clear", "--replace next"]) {
    for (const useTool of [false, true]) {
      const h = new Host(t);
      await h.command("--wall 20s --verify 'echo $$ > pid; sleep 30' task");
      const release = holdIdle(h);
      h.begin(h.startMessage);
      await h.turn();
      const previous = h.goal;
      previous.noProgressStreak = 2;
      const pending = useTool ? h.update() : h.settle();
      await waitForFile(h.file("pid"));
      await h.command(action);
      const result = await pending;
      if (useTool) assert.equal((result as AgentToolResult<unknown>).isError, true);
      else assert.equal(result, undefined);
      const pid = Number(readFileSync(h.file("pid"), "utf8"));
      assert.ok(pid > 1);
      assert.throws(() => process.kill(-pid, 0), { code: "ESRCH" });
      assert.equal(previous.noProgressStreak, 2);
      assert.equal(previous.verifiedCompleteGen, null);
      assert.equal(previous.falseDoneIntercepts, 0);
      assert.equal(h.aborted, 1);
      h.fire("agent_settled", { aborted: true });
      await release();
      assert.equal(h.triggers.length, action === "--replace next" ? 2 : 1);
    }
  }
});

test("native tool AbortSignal cancels the verification group without a false completion", async t => {
  const h = new Host(t);
  await h.command("--verify 'echo $$ > running; sleep 30' check");
  const controller = new AbortController();
  const verifying = h.update(controller.signal);
  await waitForFile(h.file("running"));
  const start = performance.now();
  controller.abort();
  assert.ok(performance.now() - start < 50);
  const reply = await verifying;
  assert.ok(performance.now() - start <= 1500);
  assert.equal(reply.isError, true);
  assert.equal(h.goal.falseDoneIntercepts, 0);
  assert.equal(h.goal.verifiedCompleteGen, null);
  const pid = Number(readFileSync(h.file("running"), "utf8"));
  assert.throws(() => process.kill(-pid, 0), { code: "ESRCH" });
});

test("TUI Escape and Ctrl+C, real input, pause and shutdown interrupt natural-yield verification", async t => {
  for (const action of ["\x1b", "\x03", "input", "pause", "session_shutdown"]) {
    const h = new Host(t, "tui");
    await h.command("--verify 'echo $$ > running; sleep 30' check");
    await h.turn();
    const verifying = h.settle();
    await waitForFile(h.file("running"));
    const signal = h.state.opAbortController!.signal;
    assert.equal(h.terminal!("x"), undefined);
    assert.equal(signal.aborted, false);
    const start = performance.now();
    if (action.length === 1) assert.equal(h.terminal!(action), undefined);
    else if (action === "pause") await h.command("pause");
    else h.fire(action);
    assert.equal(signal.aborted, true);
    assert.ok(performance.now() - start < 50);
    assert.equal(await verifying, undefined);
    assert.ok(performance.now() - start <= 1500);
    assert.equal(h.goal.lastVerifyStatus, null);
    if (action === "session_shutdown") assert.equal(h.terminal, undefined);
  }
});

test("update_goal rejects false completion and the mechanical breaker accounts once per eligible turn", async t => {
  const h = new Host(t);
  await h.command("--persistent --verify false --verify true work");
  const rejected = await h.update();
  assert.equal(rejected.isError, true);
  assert.equal(JSON.stringify(rejected.content).match(/Command 1 failed/g)?.length, 1);
  assert.equal(h.goal.falseDoneIntercepts, 1);
  assert.equal(h.goal.status, "active");
  assert.equal(h.goal.noProgressStreak, 0);
  for (let i = 1; i <= 3; i++) {
    await h.turn(assistant(`differing prose ${i}`));
    const result = await h.settle([upstream]);
    assert.equal(result?.continue, i < 3);
    assert.deepEqual(result?.entries?.[0], upstream);
    assert.equal(h.goal.noProgressStreak, i);
    assert.equal(await h.settle(), undefined);
    assert.equal(h.goal.noProgressStreak, i);
  }
  assert.equal(h.goal.status, "blocked");
  assert.equal(h.goal.totalContinuations, 2);
  await h.command("status");
  assert.equal(h.notices.at(-1)?.match(/Command 1 failed/g)?.length, 1);
  assert.deepEqual(h.active, ["read", "create_goal"]);
  await h.command("resume");
  assert.equal(h.goal.noProgressStreak, 0);
  assert.equal(h.goal.status, "active");
});

test("unchanged passing checks never auto-complete and count repeated or empty responses only once", async t => {
  for (const text of ["unchanged", ""]) {
    const h = new Host(t);
    await h.command("--verify true work");
    for (let streak = text ? 0 : 1; streak <= 3; streak++) {
      await h.turn(assistant(text));
      const decision = await h.settle();
      assert.equal(h.goal.status, streak < 3 ? "active" : "blocked");
      assert.equal(decision?.continue, streak < 3);
      assert.equal(h.goal.noProgressStreak, streak);
      assert.equal(h.goal.lastVerifyStatus, null);
      assert.equal(h.goal.verifiedCompleteGen, null);
      assert.equal(h.goal.lastVerifyExitCode, 0);
      assert.match(h.goal.lastVerifySummary!, /no workspace or deliverable change.*update_goal/i);
      assert.equal(await h.settle(), undefined);
      assert.equal(h.goal.noProgressStreak, streak);
    }
  }
});

test("all four goal shapes capture a combined baseline only for mechanical checks and permit explicit completion", async t => {
  for (const flags of ["", "--verify true", "--deliverable report", "--verify true --deliverable report"]) {
    const h = new Host(t);
    writeFileSync(h.file("report"), "existing");
    await h.command(`${flags} task`);
    const expected = flags ? (await computeWorkspaceFingerprint(h.cwd, h.goal.deliverables)).fp : null;
    assert.equal(h.goal.initialWorkspaceFpState, flags ? "captured" : "legacy");
    assert.equal(h.goal.initialWorkspaceFp, expected);
    assert.deepEqual(restoreFromBranch({ getBranch: () => h.branch }), h.state.snapshot());
    await h.turn();
    assert.equal((await h.settle())?.continue, true);
    assert.equal(h.goal.status, "active");
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.equal((await h.update()).isError, false);
    assert.equal(h.goal.verifiedCompleteGen, h.state.goalGeneration);
    await h.turn();
    assert.equal(snapshot(await h.settle()).goal?.status, "complete");
  }
});

test("new, modified and unchanged gitignored deliverables use a single combined fingerprint", async t => {
  for (const change of ["new", "modified", "unchanged", "other"]) {
    const h = new Host(t);
    execFileSync("git", ["init", "--quiet"], { cwd: h.cwd });
    writeFileSync(h.file(".gitignore"), "report\n");
    if (change !== "new") writeFileSync(h.file("report"), "old");
    await h.command("--deliverable report task");
    const before = h.goal.initialWorkspaceFp;
    if (change === "other") writeFileSync(h.file("source"), "changed");
    else if (change !== "unchanged") writeFileSync(h.file("report"), "new");
    await h.turn();
    const result = await h.settle();
    assert.equal(snapshot(result).goal?.status, change === "unchanged" ? "active" : "complete", change);
    assert.equal(result?.continue, change === "unchanged");
    assert.equal(h.goal.initialWorkspaceFp, before);
  }
});

test("changes observed only before or only after a command both prove work", async t => {
  for (const command of ["rm done", "touch done"]) {
    const h = new Host(t);
    await h.command(`--verify '${command}' task`);
    if (command === "rm done") writeFileSync(h.file("done"), "new");
    await h.turn();
    assert.equal(snapshot(await h.settle()).goal?.status, "complete");
    assert.equal(h.goal.lastVerifyStatus, "pass");
  }
});

test("over 10 MiB or incomplete check observations prevent silent success but not verified explicit completion", async t => {
  for (const initial of [true, false]) {
    const h = new Host(t);
    const huge = () => {
      writeFileSync(h.file("huge"), "");
      truncateSync(h.file("huge"), 10 * 1024 * 1024 + 1);
    };
    if (initial) huge();
    await h.command("--verify true task");
    assert.equal(h.goal.initialWorkspaceFpState, initial ? "incomplete" : "captured");
    if (initial) rmSync(h.file("huge"));
    else huge();
    writeFileSync(h.file("work"), "change");
    await h.turn();
    assert.equal((await h.settle())?.continue, true);
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.equal((await h.update()).isError, false);
    await h.turn();
    assert.equal(snapshot(await h.settle()).goal?.status, "complete");
  }
});

test("the original baseline survives resume, wave rotation, native compaction and tree restore", async t => {
  const h = new Host(t);
  await h.command("--wave-turns 1 --verify true task");
  const baseline = h.goal.initialWorkspaceFp;
  assert.ok(baseline);
  writeFileSync(h.file("changed"), "new");
  await h.command("pause");
  await h.command("resume");
  const wave = waveDraft(await h.turn(toolRequest(), { tools: 1 }));
  assert.ok(wave);
  assert.equal(restoreFromBranch({ getBranch: () => [wave] })?.goal?.initialWorkspaceFp, baseline);
  h.fire("session_compact", { fromExtension: false });
  h.fire("session_tree");
  assert.equal(h.goal.status, "paused");
  assert.equal(h.goal.initialWorkspaceFp, baseline);
  assert.equal(h.goal.initialWorkspaceFpState, "captured");
  await h.command("resume");
  assert.equal(h.goal.initialWorkspaceFp, baseline);
  await h.turn();
  assert.equal(snapshot(await h.settle()).goal?.status, "complete");
});

test("v1.2.0 captured baselines fail closed while v1.2.1 proves 5 MiB binary edits", async t => {
  for (const dirty of [false, true]) {
    const h = new Host(t);
    execFileSync("git", ["init", "--quiet"], { cwd: h.cwd });
    writeFileSync(h.file("tracked.txt"), "base");
    execFileSync("git", ["add", "tracked.txt"], { cwd: h.cwd });
    execFileSync("git", ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--quiet", "-m", "base"],
      { cwd: h.cwd });
    if (dirty) writeFileSync(h.file("tracked.txt"), "modified");
    await h.command("--verify true task");
    const saved = h.state.snapshot();
    Reflect.deleteProperty(saved.goal!, "initialWorkspaceFpVersion");
    saved.goal!.initialWorkspaceFp = "legacy-v120-binary-digest";
    const current = await computeWorkspaceFingerprint(h.cwd);
    assert.notEqual(current.fp, saved.goal!.initialWorkspaceFp);
    h.branch = [{ type: "custom", customType: STATE_TYPE, data: saved }];
    h.fire("session_tree");
    assert.equal(h.goal.initialWorkspaceFpVersion, undefined);
    assert.equal(h.goal.status, "paused");
    await h.command("resume");
    await h.turn();
    assert.equal((await h.settle())?.continue, true);
    assert.equal(h.goal.status, "active");
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.match(h.goal.lastVerifySummary!, /no workspace or deliverable change/);
    assert.equal((await h.update()).isError, false);
    await h.turn();
    assert.equal(snapshot(await h.settle()).goal?.status, "complete");
  }
  for (const version of [1, 3]) {
    const h = new Host(t);
    await h.command("--verify true task");
    const invalid = h.state.snapshot();
    invalid.goal!.initialWorkspaceFpVersion = version as unknown as 2;
    assert.equal(restoreFromBranch({ getBranch: () => [{ type: "custom", customType: STATE_TYPE, data: invalid }] }), undefined);
    const older = h.state.snapshot();
    Reflect.deleteProperty(older.goal!, "initialWorkspaceFpVersion");
    older.goal!.initialWorkspaceFp = "legacy-v120-binary-digest";
    h.branch = [
      { type: "custom", customType: STATE_TYPE, data: older },
      { type: "custom", customType: STATE_TYPE, data: invalid },
    ];
    h.fire("session_tree");
    assert.equal(h.goal.initialWorkspaceFpVersion, undefined);
    assert.equal(h.goal.status, "paused");
    await h.command("resume");
    await h.turn();
    assert.equal((await h.settle())?.continue, true);
    assert.equal(h.goal.status, "active");
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.match(h.goal.lastVerifySummary!, /no workspace or deliverable change/);
  }
  const h = new Host(t);
  execFileSync("git", ["init", "--quiet"], { cwd: h.cwd });
  writeFileSync(h.file("blob.bin"), Buffer.alloc(5 * 1024 * 1024, 0));
  execFileSync("git", ["add", "blob.bin"], { cwd: h.cwd });
  execFileSync("git", ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--quiet", "-m", "base"],
    { cwd: h.cwd });
  await h.command("--verify true task");
  assert.equal(h.goal.initialWorkspaceFpVersion, 2);
  writeFileSync(h.file("blob.bin"), Buffer.alloc(5 * 1024 * 1024, 1));
  await h.turn();
  assert.equal(snapshot(await h.settle()).goal?.status, "complete");
});

test("legacy 1.0.2 and 1.1.0 snapshots retain zero-edit mechanical completion", async t => {
  for (const older of [true, false]) {
    const h = new Host(t);
    await h.command("--verify true task");
    const saved = h.state.snapshot();
    Reflect.deleteProperty(saved.goal!, "initialWorkspaceFp");
    Reflect.deleteProperty(saved.goal!, "initialWorkspaceFpState");
    if (older) {
      delete saved.goal!.recentMaskedLogs;
      saved.goal!.maxTurnsPerWave = 15;
      saved.goal!.waveContextPct = 75;
    }
    h.branch = [{ type: "custom", customType: STATE_TYPE, data: saved }];
    h.fire("session_tree");
    assert.equal(h.goal.initialWorkspaceFpState, "legacy");
    assert.equal(h.goal.initialWorkspaceFp, null);
    assert.equal(h.goal.status, "paused");
    await h.command("resume");
    await h.turn();
    assert.equal(snapshot(await h.settle()).goal?.status, "complete");
  }
});

test("completion gate reuses an unchanged pass and rechecks changed workspace bytes", async t => {
  const h = new Host(t);
  await h.command("--persistent --verify 'echo run >> checks; test -s ready' --deliverable ready work");
  writeFileSync(h.file("ready"), "done");
  assert.equal((await h.update()).isError, false);
  assert.equal(h.goal.status, "active");
  await h.turn();
  const done = await h.settle([upstream]);
  assert.equal(snapshot(done).goal?.status, "complete");
  assert.equal(h.state.persistent.enabled, false);
  assert.deepEqual(done?.entries?.[0], upstream);
  assert.equal(readFileSync(h.file("checks"), "utf8"), "run\n");
  await h.command("--verify 'echo next >> checks; test -s ready' work");
  assert.equal((await h.update()).isError, false);
  writeFileSync(h.file("ready"), "");
  await h.turn();
  assert.equal((await h.settle())?.continue, true);
  assert.equal(h.goal.status, "active");
  assert.equal(readFileSync(h.file("checks"), "utf8"), "run\nnext\nnext\n");
});

test("incomplete post-verify fingerprint forces re-execution for both cached pass and cached fail", async t => {
  for (const success of [true, false]) {
    const h = new Host(t);
    await h.command(`--verify 'echo run >> count; ${success}' work`);
    writeFileSync(h.file("oversized"), "");
    truncateSync(h.file("oversized"), 10 * 1024 * 1024 + 1);
    assert.equal((await h.update()).isError, !success);
    assert.equal(h.goal.lastWorkspaceFpComplete, false);
    assert.equal(h.goal.verifiedCompleteFp, null);
    await h.turn();
    const decision = await h.settle();
    assert.equal(decision?.continue, !success);
    assert.equal(readFileSync(h.file("count"), "utf8"), "run\nrun\n");
  }
});

test("verification is generation-fenced against replacement during a tool or a settlement", async t => {
  for (const useTool of [true, false]) {
    const h = new Host(t);
    await h.command("--verify 'echo running > started; sleep 30' first");
    await h.turn();
    const start = h.state.goalGeneration;
    const pending = useTool ? h.update() : h.settle();
    await waitForFile(h.file("started"));
    await h.command("--replace second");
    const result = await pending;
    if (useTool) assert.equal((result as AgentToolResult<unknown>).isError, true);
    else assert.equal(result, undefined);
    assert.ok(h.state.goalGeneration > start);
    assert.equal(h.goal.objective, "second");
    assert.equal(h.goal.status, "active");
    assert.equal(h.goal.lastVerifyStatus, null);
    assert.equal(h.goal.falseDoneIntercepts, 0);
  }
});

async function proseReply(h: Host, text: string, read = false) {
  if (read) await h.turn(toolRequest(["read"]), { tools: [toolResult("read")] });
  await h.turn(assistant(text));
  return h.settle();
}

test("only prose continuations prompt for completion or a concrete blocker instead of inventing work", async t => {
  for (const flags of ["", "--verify false"]) {
    const h = new Host(t);
    await h.command(`${flags} task`);
    assert.doesNotMatch(h.startMessage.content, /No automated checks/);
    const result = await proseReply(h, "Not yet");
    const message = result?.entries?.at(-1);
    assert.equal(message?.type, "custom_message");
    const hint = /No automated checks.*update_goal with status complete.*inventing extra work.*update_goal with status blocked.*concrete reason/;
    assert.equal(hint.test(String(message.content)), !flags);
  }
});

test("idle prose and unproven checks block after a baseline plus three rephrased settlements, even across waves", async t => {
  for (const flags of ["", "--verify true", "--wave-turns 1 --waves 0"]) {
    const h = new Host(t);
    await h.command(`${flags} task`);
    assert.equal(h.goal.lastWorkspaceFp, null);
    for (const [index, text] of ["A", "B", "C", "D"].entries()) {
      const result = await proseReply(h, text);
      assert.equal(h.goal.noProgressStreak, 0);
      assert.ok(h.goal.lastWorkspaceFpComplete);
      assert.equal(result?.continue, index < 3, `${flags}/${index}`);
      assert.equal(h.goal.status, index < 3 ? "active" : "blocked");
      if (flags.includes("wave")) assert.equal(h.goal.currentWave, Math.min(index + 2, 4));
      if (flags.includes("verify")) assert.equal(h.goal.lastVerifyStatus, null);
      assert.equal(await h.settle(), undefined);
    }
    assert.match(h.goal.blocker!, /text-only/);
  }
});

test("research, edits and generations reset the independent idle streak without mixing digest repetitions", async t => {
  for (const action of ["read", "edit", "resume", "replace"]) {
    const h = new Host(t);
    await h.command("task");
    await proseReply(h, "A", true);
    await proseReply(h, "B");
    await proseReply(h, "C");
    if (action === "edit") writeFileSync(h.file("work"), "new");
    if (action === "replace") await h.command("--replace new");
    if (action === "resume") {
      await h.command("pause");
      await h.command("resume");
    }
    await proseReply(h, "C", action === "read");
    assert.equal(h.goal.status, "active", action);
    assert.equal(h.goal.noProgressStreak, action === "read" ? 1 : 0);
    await proseReply(h, "D");
    assert.equal(h.goal.status, "active");
    if (action !== "resume") {
      await proseReply(h, "E");
      assert.equal(h.goal.status, "active");
    }
    await proseReply(h, "F");
    assert.equal(h.goal.status, "blocked");
  }
});

test("rotating a tool turn drops its work flag before the next idle settlement", async t => {
  const h = new Host(t);
  await h.command("--no-progress 1 task");
  await proseReply(h, "baseline");
  h.state.forceWaveNextTurn = true;
  assert.ok(waveDraft(await h.turn(toolRequest(), { tools: 1 })));
  await proseReply(h, "different");
  assert.equal(h.goal.status, "blocked");
});

test("prose and empty replies block on repeat streaks, while changed work resets the digest", async t => {
  const h = new Host(t);
  await h.command("work");
  for (let i = 0; i < 3; i++) {
    await h.turn(assistant(""));
    assert.equal((await h.settle())?.continue, i < 2);
  }
  assert.equal(h.goal.status, "blocked");
  await h.command("--replace other");
  for (let i = 0; i < 3; i++) {
    await h.turn(assistant(`same  ${i}ms`));
    await h.settle();
    assert.equal(h.goal.noProgressStreak, i);
  }
  writeFileSync(h.file("work"), "change");
  for (let i = 0; i <= 3; i++) {
    await h.turn(assistant(`same ${i}ms`));
    await h.settle();
    assert.equal(h.goal.noProgressStreak, i);
  }
  assert.equal(h.goal.status, "blocked");
});

test("pending input yields before verification, then natural completion releases only linked mode", async t => {
  const h = new Host(t);
  await h.command("--persistent --verify 'touch done' task");
  await h.command("on", "persist");
  await h.turn();
  h.pending = true;
  assert.equal(await h.settle(), undefined);
  assert.equal(existsSync(h.file("done")), false);
  h.pending = false;
  await h.turn();
  assert.equal((await h.settle())?.continue, false);
  assert.equal(h.goal.status, "complete");
  assert.equal(h.state.persistent.origin, "manual");
  assert.equal(existsSync(h.file("done")), true);
});

test("estimatePayloadBytes tracks JSON bytes, shared references, binary views and cycles", () => {
  const plain = {
    model: model.id, input: [{ role: "user", content: "hello ✓" }],
    tools: [{ type: "function", parameters: { a: 1, b: true, c: null, d: "x" } }],
    ignored: undefined,
  };
  const actual = Buffer.byteLength(JSON.stringify(plain), "utf8");
  const estimated = estimatePayloadBytes(plain);
  assert.ok(Math.abs(estimated - actual) / actual <= 0.1, `${estimated} vs ${actual}`);
  assert.equal(estimatePayloadBytes({ a: 1, ignored: undefined }), estimatePayloadBytes({ a: 1 }));
  assert.equal(estimatePayloadBytes([undefined]), Buffer.byteLength(JSON.stringify([undefined]), "utf8"));
  const dagStarted = performance.now();
  let dag: unknown = "x";
  for (let i = 0; i < 32; i++) dag = [dag, dag];
  let dagExpected = 3;
  for (let i = 0; i < 32; i++) dagExpected = 3 + 2 * dagExpected;
  assert.equal(estimatePayloadBytes(dag), dagExpected);
  assert.ok(performance.now() - dagStarted < 500);
  const unicode = { text: "Привет 🛠️".repeat(100) };
  const unicodeActual = Buffer.byteLength(JSON.stringify(unicode), "utf8");
  assert.ok(Math.abs(estimatePayloadBytes(unicode) - unicodeActual) / unicodeActual <= 0.1);
  const large = "A".repeat(51 * 1024 * 1024);
  assert.equal(estimatePayloadBytes(large), large.length + 2);
  const image = { type: "image", data: "A".repeat(6 * 1024 * 1024) };
  const shared = estimatePayloadBytes(Array(8).fill(image));
  assert.ok(shared >= 48 * 1024 * 1024 && shared <= 48 * 1024 * 1024 + 1024, String(shared));
  const sharedSmall = Array(8).fill({ a: "x".repeat(100), b: 1 });
  const sharedJson = Buffer.byteLength(JSON.stringify(sharedSmall), "utf8");
  assert.ok(Math.abs(estimatePayloadBytes(sharedSmall) - sharedJson) / sharedJson <= 0.1);
  const view = new Uint8Array(new ArrayBuffer(8 * 1024 * 1024));
  const buffer = new ArrayBuffer(8 * 1024 * 1024);
  assert.equal(estimatePayloadBytes(view), view.byteLength);
  assert.equal(estimatePayloadBytes(buffer), buffer.byteLength);
  assert.ok(estimatePayloadBytes({ view }) >= view.byteLength + 2);
  const started = performance.now();
  for (let i = 0; i < 50; i++) estimatePayloadBytes(view);
  assert.ok(performance.now() - started < 500);
  const cyclic: Record<string, unknown> = { text: "abc" };
  cyclic.self = cyclic;
  assert.ok(estimatePayloadBytes(cyclic) > 0);
  const cyclicArray: unknown[] = [];
  cyclicArray.push(cyclicArray);
  assert.ok(Number.isFinite(estimatePayloadBytes(cyclicArray)));
});

test("auto context rotates at 44 MiB payload bytes even when token usage is unknown", async t => {
  const below = payloadWithBytes(AUTO_WAVE_BYTES - 1);
  const at = payloadWithBytes(AUTO_WAVE_BYTES);
  {
    const h = new Host(t);
    await h.command("--wave-context auto task");
    h.useTokens(null);
    const decision = await h.turn(toolRequest(), { tools: 1, payload: below });
    assert.equal(waveDraft(decision), undefined);
    assert.equal(h.goal.currentWave, 1);
  }
  for (const maxRequestBytes of [undefined, 32 * 1024 * 1024, 48 * 1024 * 1024, 512 * 1024 * 1024]) {
    const h = new Host(t);
    if (maxRequestBytes !== undefined) h.ctx.model = { ...model, inputLimits: { maxRequestBytes } };
    await h.command("--wave-context auto task");
    h.useTokens(null);
    const decision = await h.turn(toolRequest(), { tools: 1, payload: at });
    const wave = waveDraft(decision);
    assert.ok(wave, String(maxRequestBytes));
    assert.equal(wave.firstKeptEntryId, null);
    assert.equal(h.goal.currentWave, 2);
  }
  {
    const h = new Host(t);
    await h.command("--wave-context auto task");
    h.useTokens(50_000, 1_000_000);
    assert.ok(waveDraft(await h.turn(toolRequest(), { tools: 1, payload: at })));
  }
  for (const flags of ["--no-waves", "--wave-context 80%"]) {
    const h = new Host(t);
    await h.command(`${flags} task`);
    h.useTokens(0);
    const decision = await h.turn(toolRequest(), { tools: 1, payload: at });
    assert.equal(waveDraft(decision), undefined, flags);
    assert.equal(h.goal.currentWave, 1);
  }
  const ceiling = payloadWithBytes(LAYER1_BYTES);
  for (const unknownUsage of [false, true]) {
    const h = new Host(t);
    writeFileSync(h.file("report"), "existing evidence");
    await h.command("--wave-turns 15 --deliverable report task");
    for (let i = 1; i < 15; i++) await h.turn(toolRequest([`call-${i}`]), { tools: 1 });
    if (unknownUsage) h.usage = undefined;
    else h.useTokens(1000);
    const decision = await updateTurn(h, { payload: ceiling });
    assert.ok(waveDraft(decision), String(unknownUsage));
    assert.equal(h.goal.currentWave, 2);
  }
});

test("HTTP 413 rotates one fresh wave, blocks on immediate repeat and resets after a completed turn", async t => {
  const tooLarge = "Provider API error (413): payload too large";
  for (const waves of ["", "--waves 0"]) {
    const h = new Host(t);
    await h.command(`${waves} --verify false task`);
    await h.turn(assistant("", tooLarge), { status: 413 });
    assert.equal(h.goal.turnsInWave, 1);
    const first = await h.settle();
    const wave = waveDraft(first);
    assert.ok(wave, waves);
    assert.equal(wave.firstKeptEntryId, null);
    assert.equal(first?.continue, true);
    assert.deepEqual([h.goal.currentWave, h.goal.turnsInWave, h.goal.status], [2, 0, "active"]);
    await h.turn(assistant("", tooLarge), { status: 413 });
    assert.equal(h.goal.turnsInWave, 1);
    const second = await h.settle();
    assert.equal(second?.continue, false);
    assert.equal(waveDraft(second), undefined);
    assert.equal(h.goal.status, "blocked");
    assert.equal(h.goal.currentWave, 2);
    assert.equal(h.goal.blocker, "Provider request exceeded byte-size limit (payload too large). " +
      "Native compaction may retain recent images; run /goal resume then /goal wave (or /compact, then /goal resume).");
  }
  const h = new Host(t);
  await h.command("--verify false task");
  await h.turn(assistant("", tooLarge), { status: 413 });
  assert.ok(waveDraft(await h.settle()));
  assert.equal(h.goal.currentWave, 2);
  await h.turn(toolRequest(), { tools: 1 });
  await h.settle();
  assert.equal(h.goal.status, "active");
  await h.turn(assistant("", tooLarge), { status: 413 });
  const recovered = await h.settle();
  assert.ok(waveDraft(recovered));
  assert.equal(h.goal.currentWave, 3);
});

test("413 byte-size failures block with guidance when waves are disabled or compaction competes", async t => {
  const cases: [number | undefined, string][] = [
    [413, "Payload Too Large"], [undefined, "OpenAI API error (413): payload too large"],
    [undefined, "413 Request Entity Too Large"], [undefined, "413: payload too large"],
    [undefined, '{"error":{"code":"request_too_large"}}'],
    [400, "decoded body exceeds 50331648 bytes"], [400, "request bodies must be at most 50331648 bytes"],
  ];
  for (const [status, message] of cases) {
    const h = new Host(t);
    await h.command("--no-waves task");
    await h.turn(assistant("", message), { status });
    const decision = await h.settle();
    assert.equal(decision?.continue, false, `${status}: ${message}`);
    assert.equal(waveDraft(decision), undefined);
    assert.equal(h.goal.status, "blocked");
    assert.equal(h.goal.currentWave, 1);
    assert.match(h.goal.blocker!, /^Provider request exceeded byte-size limit \(payload too large\)\./);
  }
  const h = new Host(t);
  await h.command("task");
  await h.turn(assistant("", "413 request too large"), { status: 413 });
  const decision = await h.settle([compaction]);
  assert.equal(decision?.continue, false);
  assert.deepEqual(decision?.entries?.filter(entry => entry.type === "compaction"), [compaction]);
  assert.equal(h.goal.status, "blocked");
  assert.equal(h.goal.currentWave, 1);
});

test("413 classification prefers the current turn error over a stale projected 429", async t => {
  const current = "HTTP 400: decoded body exceeds 50331648 bytes";
  const stale = "429 rate limit exceeded";
  {
    const h = new Host(t);
    await h.command("--wave-context auto task");
    await h.turn(assistant("", current), { status: 400 });
    h.last = assistant("", stale);
    const decision = await h.settle();
    const wave = waveDraft(decision);
    assert.ok(wave);
    assert.equal(wave.firstKeptEntryId, null);
    assert.equal(decision?.continue, true);
    assert.equal(h.goal.status, "active");
    assert.notEqual(h.goal.status, "usage_limited");
    assert.equal(h.goal.currentWave, 2);
    assert.equal(h.state.backoffTimer, undefined);
    await h.turn(assistant("", current), { status: 400 });
    h.last = assistant("", stale);
    const second = await h.settle();
    assert.equal(waveDraft(second), undefined);
    assert.equal(second?.continue, false);
    assert.equal(h.goal.status, "blocked");
    assert.match(h.goal.blocker!, /^Provider request exceeded byte-size limit/);
  }
  {
    const h = new Host(t);
    await h.command("--no-waves task");
    await h.turn(assistant("", current), { status: 400 });
    h.last = assistant("", stale);
    const decision = await h.settle();
    assert.equal(decision?.continue, false);
    assert.equal(waveDraft(decision), undefined);
    assert.equal(h.goal.status, "blocked");
    assert.notEqual(h.goal.status, "usage_limited");
    assert.equal(h.goal.currentWave, 1);
    assert.equal(h.state.backoffTimer, undefined);
    assert.equal(h.goal.blocker, "Provider request exceeded byte-size limit (payload too large). " +
      "Native compaction may retain recent images; run /goal resume then /goal wave (or /compact, then /goal resume).");
  }
});

test("413 recovery respects async cancellation, replacement and budget exhaustion", async t => {
  slowGit(t);
  for (const action of ["input", "escape", "pause", "clear", "replace"]) {
    const h = new Host(t, action === "escape" ? "tui" : "rpc");
    await h.command("task");
    const original = h.goal.id;
    await h.turn(assistant("", "413 request too large"), { status: 413 });
    const settling = h.settle();
    await waitForFile(h.file("git-pid"));
    if (action === "input") h.fire("input");
    else if (action === "escape") h.terminal!("\x1b");
    else if (action === "pause" || action === "clear") await h.command(action);
    else await h.command("--replace replacement task");
    assert.equal(await settling, undefined, action);
    await assertProbeGone(h);
    if (action === "pause") {
      assert.equal(h.goal.status, "paused");
      assert.equal(h.goal.blocker, null);
    } else if (action === "clear") {
      assert.equal(h.state.goal, null);
    } else if (action === "replace") {
      assert.equal(h.goal.objective, "replacement task");
      assert.equal(h.goal.status, "active");
      assert.equal(h.goal.blocker, null);
    } else {
      assert.equal(h.goal.id, original);
      assert.equal(h.goal.status, "active");
      assert.equal(h.goal.blocker, null);
      assert.equal(h.goal.currentWave, 1);
    }
  }
  createExecutableShim(t, "git", "#!/bin/sh\necho $$ > git-pid\nexec sleep 0.2\n");
  for (const kind of ["wall", "tokens", "max_waves"]) {
    const h = new Host(t);
    await h.command(`${kind === "max_waves" ? "--waves 1 " : ""}task`);
    await h.turn(assistant("", "413 request too large"), { status: 413 });
    const settling = h.settle();
    if (kind !== "max_waves") {
      await waitForFile(h.file("git-pid"));
      if (kind === "wall") {
        h.goal.wallBudgetSec = 1;
        h.goal.wallStartedAt = Date.now() - 2000;
      } else {
        h.goal.tokenBudget = 1;
        h.goal.tokensUsed = 10;
      }
    }
    const decision = await settling;
    assert.equal(decision?.continue, false, kind);
    assert.equal(h.goal.status, "budget_limited", kind);
    assert.equal(h.goal.budgetExceededReason, kind === "tokens" ? "tokens" : kind, kind);
    assert.equal(h.goal.blocker, null, kind);
  }
});

test("Layer-1 payload warnings emit once per compaction window and only when persistent is enabled", async t => {
  const below = payloadWithBytes(LAYER1_BYTES - 1);
  const at = payloadWithBytes(LAYER1_BYTES);
  const h = new Host(t);
  h.ctx.model = { ...model, id: "other-model" };
  await h.command("on", "persist");
  const warnings = () => h.notices.filter(message => message.startsWith("Request payload is"));
  h.request(below);
  assert.equal(warnings().length, 0);
  h.request(at);
  assert.deepEqual(warnings(), [
    "Request payload is ~48 MiB (approaching provider 48–64 MiB limit, often from retained images). " +
    "Run /compact before hitting HTTP 413.",
  ]);
  h.request(at);
  assert.equal(warnings().length, 1);
  h.branch.push({ type: "compaction", id: "c1", summary: "s", tokensBefore: 10, timestamp: Date.now() });
  h.fire("session_compact", { fromExtension: false });
  h.request(at);
  assert.equal(warnings().length, 2);
  const disabled = new Host(t);
  disabled.ctx.model = { ...model, id: "other-model" };
  disabled.request(at);
  assert.equal(disabled.notices.filter(message => message.startsWith("Request payload is")).length, 0);
  const active = new Host(t);
  await active.command("--persistent task");
  active.request(at);
  assert.equal(active.notices.filter(message => message.startsWith("Request payload is")).length, 0);
});

test("read-only tool sessions skip redundant active-tool updates on goal turns", async t => {
  const h = new Host(t);
  const calls: string[][] = [];
  const original = h.loop.pi.setActiveTools;
  h.loop.pi.getActiveTools = () => ["read", "grep"];
  h.loop.pi.getAllTools = (() => [{ name: "read" }, { name: "grep" }]) as ExtensionAPI["getAllTools"];
  h.loop.pi.setActiveTools = (tools: string[]) => {
    calls.push(tools);
    original(tools);
  };
  await h.command("work");
  assert.equal(calls.length, 0);
  await h.turn(toolRequest(), { tools: 1 });
  await h.settle();
  assert.equal(calls.length, 0);
});

test("status bar becomes inactive after switching from Astra to a non-Astra model", async t => {
  const h = new Host(t);
  await h.command("on", "persist");
  assert.equal(h.statuses.at(-1)?.[1], "Persistent");
  const other = { ...model, id: "other-model" };
  h.ctx.model = other;
  h.fire("model_select", { model: other });
  assert.equal(h.statuses.at(-1)?.[1], "Persistent (inactive)");
  h.ctx.model = model;
  h.fire("model_select", { model });
  assert.equal(h.statuses.at(-1)?.[1], "Persistent");
});

test("replacement confirmation reports a superseded create but stays silent on manual cancellation", async t => {
  {
    const h = new Host(t, "tui");
    await h.command("first");
    const confirmation = latch();
    let signal: AbortSignal | undefined;
    h.ctx.ui.confirm = async (_, _text, options) => {
      signal = options?.signal;
      await confirmation.ready;
      return true;
    };
    const replacing = h.command("second");
    assert.ok(signal && !signal.aborted);
    h.state.clear();
    h.loop.persist(h.ctx);
    assert.ok(signal.aborted);
    confirmation.release();
    await replacing;
    assert.equal(h.state.goal, null);
    assert.deepEqual(h.notices, ["The active goal changed while preparing the new goal. Re-run /goal."]);
  }
  {
    const h = new Host(t, "tui");
    await h.command("first");
    const before = h.state.snapshot();
    const confirmation = latch();
    let signal: AbortSignal | undefined;
    h.ctx.ui.confirm = async (_, _text, options) => {
      signal = options?.signal;
      await confirmation.ready;
      return true;
    };
    const replacing = h.command("second");
    h.terminal!("\x1b");
    assert.ok(signal?.aborted);
    confirmation.release();
    await replacing;
    assert.deepEqual(h.state.snapshot(), before);
    assert.equal(h.notices.length, 0);
  }
});

test("transport, gateway and websocket failures enter bounded idle backoff", async t => {
  const cases: [string, number?][] = [
    ["ECONNRESET"], ["read ECONNRESET while streaming"], ["fetch failed"], ["socket hang up"],
    ["socket connection was closed"], ["other side closed"], ["websocket_connection_limit_reached"],
    ["websocket closed"], ["stream ended before message_stop"], ["ended the response before it was complete"],
    ["upstream_stream_read_error"], ["upstream request failed"], ["internal server error"],
    ["request timed out"], ["upstream", 408], ["upstream", 500], ["upstream", 520], ["upstream", 522],
    ["upstream", 524], ["upstream", 525], ["upstream", 529],
  ];
  for (const [message, status] of cases) {
    const h = new Host(t);
    await h.command("task");
    const goal = await failedRequest(h, message, status);
    assert.equal(goal.status, "usage_limited", `${status}: ${message}`);
    assert.equal(goal.quotaWaits, 1, `${status}: ${message}`);
    assert.ok(goal.nextRetryAt && goal.nextRetryAt > Date.now(), `${status}: ${message}`);
    assert.ok(h.state.backoffTimer, `${status}: ${message}`);
  }
});

test("hard account quotas stop immediately without scheduling retries while rolling limits back off", async t => {
  const hard = [
    "429 insufficient_quota", "Monthly usage limit reached", "Monthly Google AI Ultra allowance reached",
    "GoUsageLimitError: limit", "FreeUsageLimitError", "You reached your monthly plan allowance",
  ];
  for (const message of hard) {
    const h = new Host(t);
    await h.command("--quota-waits 5 task");
    h.goal.quotaWaits = 2;
    await h.turn(assistant("", message), { status: 429 });
    const decision = await h.settle();
    assert.equal(decision?.continue, false, message);
    assert.equal(h.goal.status, "usage_limited", message);
    assert.equal(h.goal.nextRetryAt, null, message);
    assert.equal(h.goal.quotaWaits, 2, message);
    assert.equal(h.goal.blocker, message, message);
    assert.equal(h.state.backoffTimer, undefined, message);
    const event = decision?.entries?.find(entry => entry.type === "custom_message");
    assert.ok(event?.type === "custom_message" && isRecord(event.details), message);
    assert.equal(event.details.blocker, message, message);
    await h.command("status");
    assert.ok(h.notices.at(-1)!.includes(message), message);
  }
  for (const message of ["429 subscription_sharing_usage_limit_exceeded", "429 rate limit exceeded"]) {
    const h = new Host(t);
    await h.command("task");
    const goal = await failedRequest(h, message, 429);
    assert.equal(goal.status, "usage_limited", message);
    assert.equal(goal.quotaWaits, 1, message);
    assert.ok(goal.nextRetryAt && goal.nextRetryAt > Date.now(), message);
    assert.ok(h.state.backoffTimer, message);
  }
});

test("plan limits, SSE permanent errors and ordinary numbers block immediately", async t => {
  const cases: [number | undefined, string][] = [
    [400, "GPT-6.3 Astra is not available on the Free plan"],
    [403, "GPT-6.3 Astra is not available on the Free plan"],
    [400, "out of budget"], [403, "out of budget"],
    [200, '{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}'],
    [200, '{"type":"error","error":{"type":"authentication_error","message":"bad"}}'],
    [undefined, "line 500 failed"], [200, "line 500 failed"],
  ];
  for (const [status, message] of cases) {
    const h = new Host(t);
    await h.command("task");
    const goal = await failedRequest(h, message, status);
    assert.equal(goal.status, "blocked", `${status}: ${message}`);
    assert.equal(goal.quotaWaits, 0, `${status}: ${message}`);
    assert.equal(goal.nextRetryAt, null, `${status}: ${message}`);
    assert.equal(h.state.backoffTimer, undefined, `${status}: ${message}`);
    assert.match(goal.blocker!, /^Provider error: /);
  }
});

const virtualAstra = { ...model, api: "pi-virtual", id: `${model.id}-persistent`, provider: "openai" } as unknown as Model<Api>;

test("custom footer mounts once with no flicker when selecting the owned virtual model", t => {
  const h = new Host(t, "tui");
  h.ctx.model = virtualAstra;
  const before = h.statuses.length;
  h.fire("model_select", { model: virtualAstra });
  assert.equal(h.state.persistent.enabled, true);
  assert.deepEqual(h.footerCalls, ["mount"]);
  assert.deepEqual(h.statuses.slice(before), [["pi-persistent", undefined]]);
  const lagging = new Host(t, "tui");
  const beforeLagging = lagging.statuses.length;
  lagging.fire("model_select", { model: virtualAstra });
  assert.equal(lagging.state.persistent.enabled, true);
  assert.deepEqual(lagging.footerCalls, ["mount"]);
  assert.ok(lagging.statuses.slice(beforeLagging).every(([, value]) => value === undefined));
});

test("custom footer mounts on TUI persistent activation and unmounts on /persist off", async t => {
  const h = new Host(t, "tui");
  await h.command("on", "persist");
  assert.deepEqual(h.footerCalls, ["mount"]);
  assert.ok(h.footerComponent);
  assert.equal(h.statuses.at(-1)?.[1], undefined);
  await h.command("off", "persist");
  assert.deepEqual(h.footerCalls, ["mount", "unmount"]);
  assert.equal(h.footerComponent, undefined);
  assert.equal(h.statuses.at(-1)?.[1], undefined);
  const failures = [
    ["missing target", (host: Host) => { host.ctx.modelRegistry.find = () => undefined; }],
    ["false setModel", (host: Host) => { host.loop.pi.setModel = async () => false; }],
    ["rejected setModel", (host: Host) => { host.loop.pi.setModel = async () => { throw new Error("model unavailable"); }; }],
  ] as const;
  for (const [label, configure] of failures) {
    const f = new Host(t, "tui");
    f.ctx.model = virtualAstra;
    await f.command("on", "persist");
    assert.deepEqual(f.footerCalls, ["mount"], label);
    configure(f);
    await f.command("off", "persist");
    assert.deepEqual(f.footerCalls, ["mount", "unmount"], label);
    assert.equal(f.footerComponent, undefined, label);
    assert.equal(f.state.persistent.enabled, false, label);
    assert.ok(f.notices.some(note => /Could not select the physical Astra model/.test(note)), label);
  }
});

test("custom footer unmounts on wire-ineligible model switch", async t => {
  const h = new Host(t, "tui");
  await h.command("on", "persist");
  assert.deepEqual(h.footerCalls, ["mount"]);
  const other = { ...model, id: "deepseek-v4.1-flash", provider: "opencode-go" } as unknown as Model<Api>;
  h.ctx.model = other;
  h.fire("model_select", { model: other });
  assert.deepEqual(h.footerCalls, ["mount", "unmount"]);
  assert.equal(h.footerComponent, undefined);
  assert.equal(h.statuses.at(-1)?.[1], "Persistent (inactive)");
  h.ctx.model = model;
  h.fire("model_select", { model });
  assert.deepEqual(h.footerCalls, ["mount", "unmount", "mount"]);
  assert.equal(h.statuses.at(-1)?.[1], undefined);

  const all = new Host(t, "tui");
  all.flags.set("persistent-all-openai", true);
  all.fire("session_start", { reason: "startup" });
  await all.command("on", "persist");
  assert.deepEqual(all.footerCalls, ["mount"]);
  const sibling = { ...model, id: "gpt-6.3-astra-mini" } as unknown as Model<Api>;
  all.ctx.model = sibling;
  all.fire("model_select", { model: sibling });
  assert.deepEqual(all.footerCalls, ["mount"]);
  assert.ok(all.footerComponent);
  assert.match(all.footerComponent!.render(120).join("\n"), /gpt-6\.3-astra-mini • persistent/);
  const nonResponses = { ...model, api: "anthropic-messages", id: "claude", provider: "anthropic" } as unknown as Model<Api>;
  all.ctx.model = nonResponses;
  all.fire("model_select", { model: nonResponses });
  assert.deepEqual(all.footerCalls, ["mount", "unmount"]);
  assert.equal(all.statuses.at(-1)?.[1], "Persistent (inactive)");
});

test("custom footer opt-out skips mounting and dynamically unmounts an owned footer", async t => {
  const disabled = new Host(t, "tui");
  disabled.settings = { piPersistent: { customFooter: false } };
  await disabled.command("on", "persist");
  assert.deepEqual(disabled.footerCalls, []);
  assert.equal(disabled.footerComponent, undefined);
  assert.equal(disabled.statuses.at(-1)?.[1], "Persistent");
  disabled.ctx.model = virtualAstra;
  disabled.fire("model_select", { model: virtualAstra });
  assert.deepEqual(disabled.footerCalls, []);
  disabled.fire("session_start", { reason: "resume" });
  assert.deepEqual(disabled.footerCalls, []);
  await disabled.command("off", "persist");
  assert.deepEqual(disabled.footerCalls, []);

  const live = new Host(t, "tui");
  await live.command("on", "persist");
  assert.deepEqual(live.footerCalls, ["mount"]);
  live.settings = { piPersistent: { customFooter: false } };
  await live.command("statusbar on");
  assert.deepEqual(live.footerCalls, ["mount", "unmount"]);
  assert.equal(live.footerComponent, undefined);
  assert.equal(live.statuses.at(-1)?.[1], "Persistent");
  await live.command("statusbar on");
  assert.deepEqual(live.footerCalls, ["mount", "unmount"]);
});

test("custom footer yields to a later third-party footer and reloads cleanly", async t => {
  const h = new Host(t, "tui");
  await h.command("on", "persist");
  assert.deepEqual(h.footerCalls, ["mount"]);
  assert.ok(h.footerComponent);
  const external = { render: () => [], invalidate: () => undefined, dispose: () => undefined };
  h.ctx.ui.setFooter((_tui, _theme, _footerData) => external);
  assert.deepEqual(h.footerCalls, ["mount", "mount"]);
  assert.equal(h.footerComponent, external);
  assert.equal(h.statuses.at(-1)?.[1], "Persistent");
  await h.command("statusbar on");
  assert.deepEqual(h.footerCalls, ["mount", "mount"]);
  h.fire("session_tree");
  assert.deepEqual(h.footerCalls, ["mount", "mount"]);
  const beforeOff = h.footerCalls.length;
  await h.command("off", "persist");
  assert.equal(h.footerCalls.length, beforeOff);
  assert.equal(h.footerComponent, external);
  assert.equal(h.statuses.at(-1)?.[1], undefined);

  const r = new Host(t, "tui");
  await r.command("on", "persist");
  assert.deepEqual(r.footerCalls, ["mount"]);
  const first = r.footerComponent!;
  first.dispose?.();
  r.footerComponent = undefined;
  r.footerFactory = undefined;
  assert.equal(r.statuses.at(-1)?.[1], "Persistent");
  r.fire("session_shutdown");
  r.fire("session_start", { reason: "reload" });
  assert.deepEqual(r.footerCalls, ["mount", "mount"]);
  assert.ok(r.footerComponent && r.footerComponent !== first);
  assert.equal(r.statuses.at(-1)?.[1], undefined);
});

test("custom footer mount rollback avoids phantom ownership on throwing hosts", async t => {
  const h = new Host(t, "tui");
  h.footerComponent = {
    render: () => [], invalidate: () => undefined, dispose: () => { throw new Error("old dispose failed"); },
  };
  await h.command("on", "persist");
  assert.deepEqual(h.footerCalls, ["mount"]);
  assert.equal(h.statuses.at(-1)?.[1], "Persistent");
  await h.command("off", "persist");
  assert.deepEqual(h.footerCalls, ["mount"]);
  assert.equal(h.statuses.at(-1)?.[1], undefined);

  const factoryFailure = new Host(t, "tui");
  factoryFailure.failFooterOnBranch = true;
  await factoryFailure.command("on", "persist");
  assert.deepEqual(factoryFailure.footerCalls, ["mount"]);
  assert.equal(factoryFailure.statuses.at(-1)?.[1], "Persistent");
  await factoryFailure.command("off", "persist");
  assert.deepEqual(factoryFailure.footerCalls, ["mount"]);

  const noop = new Host(t, "tui");
  noop.ctx.ui.setFooter = ((factory?: unknown) => {
    noop.footerCalls.push(factory ? "mount" : "unmount");
  }) as ExtensionContext["ui"]["setFooter"];
  await noop.command("on", "persist");
  assert.deepEqual(noop.footerCalls, ["mount"]);
  assert.equal(noop.statuses.at(-1)?.[1], "Persistent");
  await noop.command("off", "persist");
  assert.deepEqual(noop.footerCalls, ["mount"]);

  for (const mode of ["rpc", "print", "json"] as const) {
    const isolated = new Host(t, mode);
    await isolated.command("on", "persist");
    assert.deepEqual(isolated.footerCalls, [], mode);
    assert.equal(isolated.statuses.at(-1)?.[1], "Persistent", mode);
    await isolated.command("off", "persist");
    assert.deepEqual(isolated.footerCalls, [], mode);
  }
});

test("custom footer follows /tree branch state and suppresses deferred goal persistent until settled", async t => {
  const h = new Host(t, "tui");
  await h.command("on", "persist");
  assert.deepEqual(h.footerCalls, ["mount"]);
  const persisted = h.state.snapshot();
  h.branch = [];
  h.fire("session_tree");
  assert.deepEqual(h.footerCalls, ["mount", "unmount"]);
  assert.equal(h.footerComponent, undefined);
  assert.equal(h.statuses.at(-1)?.[1], undefined);
  h.branch = [{ type: "custom", customType: STATE_TYPE, data: persisted }];
  h.fire("session_tree");
  assert.deepEqual(h.footerCalls, ["mount", "unmount", "mount"]);
  assert.ok(h.footerComponent);
  assert.equal(h.statuses.at(-1)?.[1], undefined);

  const goal = new Host(t, "tui");
  await goal.command("--persistent work");
  assert.deepEqual(goal.footerCalls, ["mount"]);
  await goal.command("pause");
  assert.deepEqual(goal.footerCalls, ["mount"]);
  goal.idle = false;
  await goal.command("resume");
  assert.deepEqual(goal.footerCalls, ["mount", "unmount"]);
  await goal.command("pause");
  assert.deepEqual(goal.footerCalls, ["mount", "unmount"]);
  goal.idle = true;
  goal.fire("agent_settled", { aborted: true });
  assert.deepEqual(goal.footerCalls, ["mount", "unmount", "mount"]);
  assert.ok(goal.footerComponent);
});

test("custom footer refreshes live context and model after an Alt+Shift+P shortcut mount", async t => {
  const h = new Host(t, "tui");
  h.flags.set("persistent-all-openai", true);
  h.fire("session_start", { reason: "startup" });
  const snapshotModel = { ...model, id: "gpt-6.3-astra", provider: "openai" } as unknown as Model<Api>;
  const snapshotCtx = { ...h.ctx, model: snapshotModel } as ExtensionContext;
  Object.defineProperty(snapshotCtx, "model", { value: snapshotModel, writable: false, configurable: false });
  await h.shortcut!(snapshotCtx);
  assert.equal(h.state.persistent.enabled, true);
  assert.deepEqual(h.footerCalls, ["mount"]);
  const sibling = { ...model, id: "gpt-6.3-other", provider: "openai" } as unknown as Model<Api>;
  const oauthModels: string[] = [];
  const nextCtx = {
    ...h.ctx, model: sibling,
    modelRegistry: {
      find: (provider: string, id: string) => provider === "openai" && id === sibling.id ? sibling : undefined,
      isUsingOAuth: (candidate: Model<Api>) => { oauthModels.push(candidate.id); return true; },
    },
  } as unknown as ExtensionContext;
  h.handlers.get("model_select")!({ type: "model_select", model: sibling }, nextCtx);
  assert.deepEqual(h.footerCalls, ["mount"]);
  assert.ok(h.footerComponent);
  const line = h.footerComponent!.render(160).join("\n");
  assert.match(line, /\$0\.000 \(sub\)/);
  assert.match(line, /gpt-6\.3-other • persistent/);
  assert.doesNotMatch(line, /gpt-6\.3-astra • persistent/);
  assert.ok(oauthModels.length > 0 && oauthModels.every(id => id === "gpt-6.3-other"));
});

test("custom footer unmounts even when /persist off cannot append state to disk", async t => {
  const h = new Host(t, "tui");
  await h.command("on", "persist");
  assert.deepEqual(h.footerCalls, ["mount"]);
  h.loop.pi.appendEntry = () => { throw Object.assign(new Error("ENOSPC"), { code: "ENOSPC" }); };
  await assert.rejects(h.command("off", "persist"), /ENOSPC/);
  assert.equal(h.state.persistent.enabled, false);
  assert.deepEqual(h.footerCalls, ["mount", "unmount"]);
  assert.equal(h.footerComponent, undefined);
});
