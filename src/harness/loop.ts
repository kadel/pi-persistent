import { setImmediate as nextTick } from "node:timers/promises";
import { matchesKey } from "@earendil-works/pi-tui";
import type { Api, AssistantMessage, Model, Usage } from "@earendil-works/pi-ai";
import type {
  AgentBeforeSettleEvent, BeforeAgentStartEvent, BoundaryResult, BoundaryState, CompactionEntryDraft,
  ContextEvent, ContextEventResult, ExtensionAPI, ExtensionCommandContext, ExtensionContext,
  SessionBeforeCompactEvent, SessionStartEvent, ToolCallEventResult, TurnEndEvent,
} from "@earendil-works/pi-coding-agent";
import {
  CONTRACT_ANCHOR_TYPE, EVENT_TYPE, isRecord, STATE_TYPE, WAVE_SOURCE, type BudgetReason, type GoalEventKind,
  type GoalState, type PersistedContractAnchor, type ToolActivityEntry,
} from "../types.ts";
import {
  hostedCacheWarmingIsOff, resolveAutoWaveThresholdTokens, resolveCompactionSettings, resolveCustomFooterEnabled,
  resolveEffectiveThresholds,
} from "../state/pi-config.ts";
import { activeWallSec, effectiveVerifyDeadlineMs, hardLimit, remainingWallMs, restoreContractAnchor, SessionState } from "../state/store.ts";
import { anchorDigest } from "../model-layer/controls.ts";
import { HostedReplayError } from "../model-layer/hosted-timing.ts";
import { syncVirtualModelsFromRegistry } from "../model-layer/virtual-models.ts";
import { isUnsupportedDisabledEffort400, resolveRoute, WireAdapter, type RequestMeta } from "../model-layer/wire.ts";
import { maskToolResult } from "../masking/mask.ts";
import { VerificationInterrupted } from "../verify/deliverables.ts";
import { computeWorkspaceFingerprint, type Fingerprint } from "../verify/fingerprint.ts";
import { normalizeVisibleText, turnDigest } from "../verify/normalize.ts";
import { runVerification, type VerificationResult } from "../verify/runner.ts";
import { createPersistentFooter, formatOverrideWarning, updateStatusBar } from "../ui/render.ts";
import { applyFlags } from "./commands.ts";
import type { LoopHost, PendingCreate, PursuitKind } from "./host.ts";
import { branchBeforeLatestCompaction, collectToolActivity } from "./invariants.ts";
import { goalMessage, mechanical, renderCompactGoalContract, waveHandoff } from "./prompts.ts";
import { recordVerification, syncGoalTools } from "./tools.ts";

type Ctx = ExtensionContext;
type Decision = BoundaryResult | undefined;
type Audit = "complete" | "failed" | "cancelled" | "limit";
type Message = ContextEvent["messages"][number];
interface GoalStart { goalId: string; generation: number }
interface DeferredPursuit extends GoalStart { kind: PursuitKind; sessionId: string; detach?: () => void }
interface GoalContext { ctx: Ctx; goal: GoalState }
interface AtBoundary extends GoalContext { event: AgentBeforeSettleEvent | TurnEndEvent; allowCompact?: true }
interface AtIdle extends GoalContext { event?: never; allowCompact: false; snapshot: PassiveSnapshot }
type Settlement = AtBoundary | AtIdle;
interface Turn { id: string; message: AssistantMessage; requestSeq?: number }
interface DeferredExternal extends GoalStart { turn: Turn; idle?: Promise<void> }
interface PassiveSnapshot { deferred: DeferredExternal; pendingBlock?: string; hadToolWork: boolean }
interface AuditTurn extends Turn { hadToolWork: boolean }
interface ContractAnchor { goalId: string; compactionId: string | null; content: string; anchorDigest: string | null }
interface PreparedCompaction { sessionId: string; goalId: string | null; unrelated: boolean; tools?: ToolActivityEntry[] }

export function tokenDeltaFromUsage(usage?: Partial<Usage>): number {
  if (!usage) return 0;
  const total = usage.totalTokens;
  if (typeof total === "number" && Number.isFinite(total)) return Math.max(0, Math.round(total));
  const counts = [usage.input, usage.output, usage.cacheRead, usage.cacheWrite];
  const sum = counts.reduce<number>((n, v) => n + (Number.isFinite(Number(v)) ? Number(v) : 0), 0);
  return Math.max(0, Math.round(sum));
}

const AUTO_WAVE_BYTE_THRESHOLD = 44 * 1024 * 1024;
const BYTE_REPLY_HEADROOM_CEILING = 48 * 1024 * 1024;
const LAYER1_WARN_BYTE_THRESHOLD = 48 * 1024 * 1024;

type EstimateTask =
  | { kind: "value"; value: unknown }
  | { kind: "exit"; object: object; start: number };

export function estimatePayloadBytes(payload: unknown): number {
  let total = 0;
  const inStack = new WeakSet<object>();
  const memo = new WeakMap<object, number>();
  const stack: EstimateTask[] = [{ kind: "value", value: payload }];
  while (stack.length) {
    const task = stack.pop()!;
    if (task.kind === "exit") {
      memo.set(task.object, total - task.start);
      inStack.delete(task.object);
      continue;
    }
    const value = task.value;
    if (value === null) {
      total += 4;
      continue;
    }
    if (typeof value === "string") {
      total += Buffer.byteLength(value, "utf8") + 2;
      continue;
    }
    if (typeof value === "number" || typeof value === "boolean") {
      total += String(value).length;
      continue;
    }
    if (typeof value !== "object") continue;
    if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) {
      total += value.byteLength;
      continue;
    }
    if (inStack.has(value)) continue;
    const cached = memo.get(value);
    if (cached !== undefined) {
      total += cached;
      continue;
    }
    inStack.add(value);
    const start = total;
    if (Array.isArray(value)) {
      total += 2 + Math.max(0, value.length - 1);
      stack.push({ kind: "exit", object: value, start });
      for (let i = value.length - 1; i >= 0; i--) {
        const element = value[i];
        stack.push({ kind: "value", value: element === undefined ? null : element });
      }
      continue;
    }
    const entries: [string, unknown][] = [];
    for (const key of Object.keys(value)) {
      const child = (value as Record<string, unknown>)[key];
      if (child === undefined) continue;
      entries.push([key, child]);
    }
    total += 2 + Math.max(0, entries.length - 1);
    for (const [key] of entries) total += Buffer.byteLength(key, "utf8") + 3;
    stack.push({ kind: "exit", object: value, start });
    for (let i = entries.length - 1; i >= 0; i--) stack.push({ kind: "value", value: entries[i][1] });
  }
  return total;
}

function contextWaveDue(goal: GoalState, ctx: Ctx, settings: unknown, lastPayloadBytes: number | null): boolean {
  if (!goal.wavesDisabled && goal.waveContextPct === "auto" &&
      lastPayloadBytes !== null && lastPayloadBytes >= AUTO_WAVE_BYTE_THRESHOLD) return true;
  const usage = ctx.getContextUsage();
  if (!usage || usage.tokens == null || !(usage.contextWindow > 0)) return false;
  if (goal.waveContextPct === "auto") {
    const compaction = resolveCompactionSettings(settings, ctx.model);
    return usage.tokens >= resolveAutoWaveThresholdTokens(usage.contextWindow, compaction);
  }
  if (usage.percent === null) return false;
  return (usage.percent ?? usage.tokens / usage.contextWindow * 100) >= goal.waveContextPct;
}

function turnsWaveDue(goal: GoalState): boolean {
  return goal.maxTurnsPerWave > 0 && goal.turnsInWave >= goal.maxTurnsPerWave;
}

function waveBudgetExhausted(goal: GoalState): boolean {
  return goal.maxWaves > 0 && goal.currentWave >= goal.maxWaves;
}

function hasSafeReplyHeadroom(ctx: Ctx, settings: unknown, lastPayloadBytes: number | null): boolean {
  if (lastPayloadBytes !== null && lastPayloadBytes >= BYTE_REPLY_HEADROOM_CEILING) return false;
  const usage = ctx.getContextUsage();
  if (!usage || !(usage.contextWindow > 0)) return true;
  const compaction = resolveCompactionSettings(settings, ctx.model);
  if (!compaction.enabled) return usage.tokens == null || usage.tokens < usage.contextWindow;
  const compactAt = usage.contextWindow - compaction.reserveTokens;
  return compactAt > 0 && (usage.tokens == null || usage.tokens < compactAt);
}

function endsWithGoalUpdate(event: TurnEndEvent): boolean {
  const last = event.toolResults.at(-1);
  return last?.toolName === "update_goal" && last.isError === false;
}

function correlation(details: unknown): details is GoalStart & Record<string, unknown> {
  return isRecord(details) && typeof details.goalId === "string" && typeof details.generation === "number";
}

function pursuitDetails(details: unknown): details is GoalStart {
  if (!correlation(details)) return false;
  const { kind } = details;
  return kind === "active" || kind === "resumed" || kind === "continuation";
}

function pursuitTrigger(event: BeforeAgentStartEvent): GoalStart | undefined {
  if (event.messageType !== "custom" || event.message.customType !== EVENT_TYPE) return undefined;
  const { details } = event.message;
  return pursuitDetails(details) ? details : undefined;
}

function triggerKey({ goalId, generation }: GoalStart): string {
  return `${goalId}:${generation}`;
}

const CANCELLED_START = "pi-persistent-cancelled-start";

const CONTRACT_TYPE = "pi-persistent-contract";

function externalInput(message: Message): boolean {
  return message.role === "user" || (message.role === "custom" &&
    message.customType !== EVENT_TYPE && message.customType !== CONTRACT_TYPE);
}

// Pi merges real extension steering and passive notes into the same preview.
// Only the next turn or agent_settled tells us which one it was.
function pendingInput(ctx: Ctx, event: BoundaryState) {
  const user = ctx.hasPendingMessages();
  const external = user || (event.context.pendingMessages?.some(externalInput) ?? false);
  return { user, external };
}

function lostIdle(at: Settlement): boolean {
  return at.allowCompact === false && (!at.ctx.isIdle() || at.ctx.hasPendingMessages());
}

function isForeignCompactionGuard(message: Message, compactionId: string | null): boolean {
  return compactionId !== null && message.role === "custom" && message.display === false &&
    message.customType !== CONTRACT_TYPE && message.customType !== EVENT_TYPE &&
    isRecord(message.details) && message.details.compactionId === compactionId;
}

function isContract(message: Message): boolean {
  return message.role === "custom" && message.customType === CONTRACT_TYPE;
}

// Pi can report the first entry with an equal summary in session_compact.
// Bind to the actual projected boundary and message, not the event's entry.
function latestCompaction(ctx: Ctx): { id: string; digest: string } | undefined {
  const manager = ctx.sessionManager;
  if (typeof manager.buildSessionProjection === "function") {
    const first = manager.buildSessionProjection()?.entries[0];
    if (first?.sourceEntry.type !== "compaction" || typeof first.sourceEntry.id !== "string") return undefined;
    const summary = first.messages.find(m => m.role === "compactionSummary");
    return summary ? { id: first.sourceEntry.id, digest: anchorDigest(summary) } : undefined;
  }
  const entries = manager.getBranch();
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i];
    if (entry?.type !== "compaction" || typeof entry.id !== "string" || typeof entry.summary !== "string") continue;
    const summary = { role: "compactionSummary", summary: entry.summary, tokensBefore: entry.tokensBefore,
      timestamp: new Date(entry.timestamp).getTime() };
    return { id: entry.id, digest: anchorDigest(summary) };
  }
  return undefined;
}

function summaryIndex(messages: ContextEvent["messages"]): number {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === "compactionSummary") return i;
  }
  return -1;
}

// Pi projects the latest summary, then retained entries, then post-compaction messages.
// Count actual contributions (including context edits), not raw branch positions.
function boundaryPosition(ctx: Ctx, keep: (message: Message) => boolean): number {
  const projection = ctx.sessionManager.buildSessionProjection?.();
  const compaction = projection?.entries[0]?.sourceEntry;
  if (!projection || compaction?.type !== "compaction") return 0;
  const counts = new Map<string, number>();
  for (const { sourceEntry, messages } of projection.entries) {
    if (messages.length) counts.set(sourceEntry.id, messages.filter(m => m.role !== "system" && keep(m)).length);
  }
  let position = 0;
  for (const entry of ctx.sessionManager.getBranch()) {
    position += counts.get(entry.id) ?? 0;
    if (entry.id === compaction.id) return position;
  }
  return 0;
}

function contractPosition(ctx: Ctx, messages: Message[], summary: number,
  boundary: { keep: (message: Message) => boolean; compactionId: string | null }): number {
  let at = Math.min(Math.max(summary + 1, boundaryPosition(ctx, boundary.keep)), messages.length);
  while (at < messages.length) {
    const message = messages[at];
    if (message.role !== "toolResult" && !isForeignCompactionGuard(message, boundary.compactionId)) break;
    at++;
  }
  return at;
}

function visible(message?: AssistantMessage): string {
  return message?.content.filter(item => item.type === "text").map(item => item.text).join("\n") ?? "";
}

function lastAssistant(event: BoundaryState): Turn | undefined {
  const entries = event.context.contextEntries;
  for (let i = entries.length - 1; i >= 0; i--) {
    const { sourceEntry, messages } = entries[i];
    const message = messages.find(m => m.role === "assistant");
    if (message) return { message, id: sourceEntry.id };
  }
  return undefined;
}

function sameRequest(meta: RequestMeta, turn: Turn | undefined, last: Turn | undefined): turn is Turn {
  if (!turn || !last || last.id !== turn.id || last.requestSeq !== meta.requestSeq) return false;
  const { message } = turn;
  return message.stopReason === "error" && message.model === meta.modelId &&
    message.api === meta.wireRoute && message.provider === meta.provider;
}

// A successful HTTP handshake can still carry a permanent API error in SSE.
// Match status syntax, not arbitrary numbers in validation messages.
const permanentErrors = [
  /^(?:http(?:\/\d(?:\.\d)?)?\s+)?(?:400|401|403|404)\b/i,
  /\b(?:http(?:\/\d(?:\.\d)?)?|status(?:[ _-]?code)?|error(?:[ _-]?code)?)\s*[:=(]?\s*(?:400|401|403|404)\b|\(\s*(?:400|401|403|404)\s*\)/i,
  /\b(?:invalid_request_error|authentication_error|permission_error|not_found_error)\b/i,
];
const permanentStatuses = [400, 401, 403, 404];
const retryableStatuses = [408, 500, 502, 503, 504, 520, 522, 524, 525, 529];
const transientErrors = [
  /^(?:http(?:\/\d(?:\.\d)?)?\s+)?(?:408|500|502|503|504|520|522|524|525|529)\b/i,
  /\b(?:http(?:\/\d(?:\.\d)?)?|status(?:[ _-]?code)?|error(?:[ _-]?code)?)\s*[:=(]?\s*(?:408|500|502|503|504|520|522|524|525|529)\b|\(\s*(?:408|500|502|503|504|520|522|524|525|529)\s*\)/i,
  /\b(?:502\s+bad\s+gateway|503\s+service\s+unavailable|504\s+gateway\s+timeout)\b/i,
  /stream ended before a terminal response event/i,
  /(?:temporarily|service)[ _-]unavailable|subscription_sharing_user_unavailable/i,
  /\bUNAVAILABLE\b/,
];
const transportErrors = [
  /(?<![a-z0-9_])(?:ECONNRESET|ECONNABORTED|ECONNREFUSED|ETIMEDOUT|EPIPE|ENOTFOUND|EAI_AGAIN)(?![a-z0-9_])/i,
  /fetch failed|socket hang up|socket connection was closed|connection reset by peer|connection[ _-](?:error|refused|lost|closed)|other side closed/i,
  /websocket[ _-](?:closed|error|connection[ _-]limit[ _-]reached)/i,
  /stream disconnected before completion|stream ended before message_stop|ended the response before it was complete|upstream_stream_read_error|upstream[ _-]request[ _-]failed/i,
  /(?:server|internal)[ _-]error|request timed out|\btimed out\b/i,
];
const hardQuotaErrors = [
  /\b(?:GoUsageLimitError|FreeUsageLimitError|insufficient_quota)\b/i,
  /Monthly usage limit reached|Monthly Google AI Ultra allowance reached/i,
  /reached (?:your monthly|today's) .*?(?:allowance|limit)/i,
  /is not available on the .* plan|out of budget/i,
];

function isPayloadTooLarge(status: number | null, text: string): boolean {
  return status === 413 ||
    /^(?:[\w -]+ API error \(413\):|413(?:\s|:|$))/i.test(text) ||
    /(?<![a-z0-9_])request_too_large(?![a-z0-9_])/i.test(text) ||
    /decoded body exceeds \d+ bytes/i.test(text) ||
    /request bodies must be at most/i.test(text);
}

function isHardQuotaExhaustion(text: string): boolean {
  return hardQuotaErrors.some(pattern => pattern.test(text));
}

function rateLimited(status: number | null, text: string): boolean {
  if (status !== null && (status === 429 || retryableStatuses.includes(status))) return true;
  if (status !== null && permanentStatuses.includes(status)) return false;
  if (permanentErrors.some(pattern => pattern.test(text))) return false;
  return /\b429\b|(?:usage|rate)[ _-]limit|overloaded/i.test(text) ||
    transientErrors.some(pattern => pattern.test(text)) || transportErrors.some(pattern => pattern.test(text));
}

function countFailure(goal: GoalState, hash: string): void {
  goal.noProgressStreak = goal.lastErrorHash === hash ? goal.noProgressStreak + 1 : 1;
  goal.lastErrorHash = hash;
}

function hasProvenWorkspaceChange(goal: GoalState, result: VerificationResult): boolean {
  if (goal.initialWorkspaceFpState === "legacy") return true;
  if (goal.initialWorkspaceFpState === "incomplete") return false;
  if (goal.initialWorkspaceFpVersion !== 2) return false;
  const { preFp, postFp } = result;
  return preFp.complete && postFp.complete &&
    (preFp.fp !== goal.initialWorkspaceFp || postFp.fp !== goal.initialWorkspaceFp);
}

// Pi 1.10 RPC waits for idle before session_shutdown. Observe close only while
// work is outstanding; never read stdin or change default signal handling.
function observeRpcClose(abort: () => void): () => void {
  const signals = (["SIGTERM", "SIGHUP"] as const).filter(s => process.listenerCount(s) > 0);
  process.stdin.once("end", abort);
  for (const signal of signals) process.once(signal, abort);
  return () => {
    process.stdin.off("end", abort);
    for (const signal of signals) process.off(signal, abort);
  };
}

export class GoalLoop implements LoopHost {
  readonly state = new SessionState();
  readonly wire = new WireAdapter();
  pendingCreate?: PendingCreate;
  waitForQuotaIdle?: () => Promise<void> | undefined;
  private quotaIdle?: Promise<void>;
  private runOwner: "none" | "unrelated" | { goalId: string } = "none";
  private activeGoalThisTurnId: string | null = null;
  private pendingGoalStart: GoalStart | null = null;
  private activeTriggerKey: string | null = null;
  private readonly cancelledPendingStarts = new Set<string>();
  private deferredPursuit: DeferredPursuit | null = null;
  private deferredExternal: DeferredExternal | null = null;
  private passiveTimer?: ReturnType<typeof setTimeout>;
  private pendingBlock: (GoalStart & { reason: string }) | null = null;
  private pendingBlockSetThisTurn = false;
  private deferredWave: (GoalStart & { wave: number }) | null = null;
  private hadToolWorkInRun = false;
  private idleProseStreak = 0;
  private progressGeneration = 0;
  // Pausing cancels dispatch but retains linked mode. Keep it off the preceding run's wire.
  private isolatedWireGoalId: string | null = null;
  private internalAbort: "budget" | "stop" | null = null;
  private inFlightBoundaryDraftGen: number | null = null;
  private lastTurn?: Turn;
  private lastStatus: number | null = null;
  private lastFallbackAssistantId?: string;
  private fallbackRetriedTurnSeqs = new Set<number>();
  private postCompactContractAnchor?: ContractAnchor;
  private preparedCompaction?: PreparedCompaction;
  private unsubscribe?: () => void;
  private rpc = false;
  private rpcClosing = false;
  private warnedOverrideSignature: string | null = null;
  private pendingTreePause: { goalId: string; generation: number; leafId: string | null } | null = null;
  private lastPayloadBytes: number | null = null;
  private warnedPayloadWindowKey: string | null = null;
  private payloadRecoveryPending: (GoalStart & { wave: number }) | null = null;
  private customFooterToken: symbol | null = null;
  private unmountingFooter = false;
  private footerSuperseded = false;
  private footerContext: Ctx | null = null;
  private footerModel: Model<Api> | undefined = undefined;

  private hostedStartupCwd?: string;

  constructor(readonly pi: ExtensionAPI) {}

  warnOverrideMismatch(ctx: Ctx, model: Model<Api> | undefined = ctx.model): boolean {
    const { overrideMismatch: mismatch } = resolveEffectiveThresholds(this.pi.getSettings?.(), model);
    if (!mismatch) {
      this.warnedOverrideSignature = null;
      return false;
    }
    const { virtualKey, physicalReserveTokens, virtualReserveTokens } = mismatch;
    const signature = `${ctx.sessionManager.getSessionId()}:${virtualKey}:${physicalReserveTokens}:${virtualReserveTokens}`;
    if (this.warnedOverrideSignature === signature) return false;
    this.warnedOverrideSignature = signature;
    ctx.ui.notify(formatOverrideWarning(mismatch), "warning");
    return true;
  }

  recordPendingBlock(goal: GoalState, reason: string): void {
    this.syncGeneration();
    this.pendingBlock = { goalId: goal.id, generation: this.state.goalGeneration, reason };
    this.pendingBlockSetThisTurn = true;
  }

  clearPendingBlock(): void {
    this.pendingBlock = null;
    this.pendingBlockSetThisTurn = false;
  }

  private matchesGoal(goal: GoalState, marker: GoalStart): boolean {
    return marker.goalId === goal.id && marker.generation === goal.generation && marker.generation === this.state.goalGeneration;
  }

  private hasPendingBlock(goal: GoalState): boolean {
    if (this.pendingBlock && !this.matchesGoal(goal, this.pendingBlock)) this.clearPendingBlock();
    return this.pendingBlock !== null;
  }

  private consumePendingBlock(goal: GoalState): string | undefined {
    if (!this.hasPendingBlock(goal)) return undefined;
    const reason = this.pendingBlock?.reason;
    this.clearPendingBlock();
    return reason;
  }

  private discardPendingSettlement(): void {
    this.deferredExternal = null;
    this.clearPendingBlock();
  }

  private resetProgress(): void {
    this.discardPendingSettlement();
    this.deferredWave = null;
    this.hadToolWorkInRun = false;
    this.idleProseStreak = 0;
    this.payloadRecoveryPending = null;
  }

  private syncGeneration(): void {
    if (this.progressGeneration === this.state.goalGeneration) return;
    this.progressGeneration = this.state.goalGeneration;
    this.resetProgress();
  }

  cancelPendingCreate(): boolean {
    const pending = this.pendingCreate;
    if (!pending) return false;
    this.pendingCreate = undefined;
    pending.controller.abort();
    return true;
  }

  ownsCurrentOrPendingRun(goalId: string): boolean {
    return (typeof this.runOwner === "object" && this.runOwner.goalId === goalId) ||
      this.pendingGoalStart?.goalId === goalId;
  }

  claimActiveRun(goalId: string): void {
    this.runOwner = { goalId };
    this.activeGoalThisTurnId = goalId;
    this.pendingGoalStart = null;
  }

  private resetRun(): void {
    this.discardPendingSettlement();
    this.hadToolWorkInRun = false;
    this.runOwner = "none";
    this.activeGoalThisTurnId = null;
    this.pendingGoalStart = null;
    this.activeTriggerKey = null;
    this.internalAbort = null;
    this.isolatedWireGoalId = null;
  }

  private cancelTrigger(goalId: string): string | undefined {
    let marker: string | undefined;
    if (this.pendingGoalStart?.goalId === goalId) {
      this.cancelledPendingStarts.add(triggerKey(this.pendingGoalStart));
    } else if (this.activeTriggerKey?.startsWith(`${goalId}:`)) {
      // message_end may already have persisted the contract on this branch.
      marker = this.activeTriggerKey;
      this.cancelledPendingStarts.add(marker);
    }
    this.pendingGoalStart = null;
    return marker;
  }

  private persistCancelledStart(ctx: Ctx, key: string): void {
    try {
      this.pi.appendEntry(CANCELLED_START, key);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      ctx.ui.notify(`Could not persist cancellation marker: ${detail}`, "warning");
    }
  }

  private clearDeferred(): void {
    this.deferredPursuit?.detach?.();
    this.deferredPursuit = null;
  }

  stopActiveRun(ctx: Ctx, goalId: string): boolean {
    this.cancelPassive();
    if (this.deferredPursuit?.goalId === goalId) this.clearDeferred();
    const idle = ctx.isIdle();
    if (!idle && (!this.ownsCurrentOrPendingRun(goalId) || this.internalAbort !== null)) return false;
    const marker = this.cancelTrigger(goalId);
    if (idle) {
      this.resetRun();
    } else {
      this.internalAbort = "stop";
      ctx.abort();
    }
    if (marker) this.persistCancelledStart(ctx, marker);
    return !idle;
  }

  private isDeferredGoal(goal: GoalState | null): boolean {
    return goal !== null && this.deferredPursuit?.goalId === goal.id;
  }

  private goalActiveForCurrentRun(goal: GoalState | null): goal is GoalState {
    return goal?.status === "active" && !this.isDeferredGoal(goal) && this.runOwner !== "unrelated";
  }

  private effectivePersistentActive(ctx: Ctx, model: Model<Api> | undefined): boolean {
    const { persistent, goal } = this.state;
    if (persistent.enabled !== true) return false;
    if (persistent.origin === "goal" && (this.isDeferredGoal(goal) || this.isolatedWireGoalId === goal?.id)) return false;
    return resolveRoute({ model, modelRegistry: ctx.modelRegistry, thinkingLevel: "off" }, this.wire.allOpenAI) !== undefined;
  }

  private shouldMountCustomFooter(ctx: Ctx, model: Model<Api> | undefined): boolean {
    return ctx.mode === "tui" && typeof ctx.ui.setFooter === "function" &&
      resolveCustomFooterEnabled(this.pi.getSettings?.()) && this.effectivePersistentActive(ctx, model) &&
      !this.footerSuperseded;
  }

  private onFooterDispose(token: symbol, ctx: Ctx): void {
    if (this.customFooterToken !== token) return;
    this.customFooterToken = null;
    if (!this.unmountingFooter) {
      this.footerSuperseded = true;
      try { this.refreshStatusBar(ctx); } catch { /* The runtime may already be replaced. */ }
    }
    this.footerContext = null;
    this.footerModel = undefined;
  }

  refreshStatusBar(ctx: Ctx, model: Model<Api> | undefined = ctx.model): void {
    this.footerContext = ctx;
    this.footerModel = model;
    const routeCtx = { model, modelRegistry: ctx.modelRegistry, thinkingLevel: "off" as const };
    const wireEligible = resolveRoute(routeCtx, this.wire.allOpenAI) !== undefined;
    const shouldMount = this.shouldMountCustomFooter(ctx, model);
    if (shouldMount && this.customFooterToken === null) {
      const token = Symbol("pi-persistent-footer");
      try {
        ctx.ui.setFooter((tui, theme, footerData) => {
          const component = createPersistentFooter({
            ctx, tui, theme, footerData,
            getSettings: () => this.pi.getSettings?.(),
            getContext: () => this.footerContext ?? ctx,
            getModel: () => this.footerModel,
            onDispose: () => this.onFooterDispose(token, this.footerContext ?? ctx),
          });
          this.customFooterToken = token;
          return component;
        });
      } catch {
        if (this.customFooterToken === token) this.customFooterToken = null;
      }
    } else if (!shouldMount && this.customFooterToken !== null) {
      this.customFooterToken = null;
      this.footerContext = null;
      this.footerModel = undefined;
      this.unmountingFooter = true;
      try { ctx.ui.setFooter?.(undefined); } catch {} finally { this.unmountingFooter = false; }
    }
    updateStatusBar(ctx, this.state.data, wireEligible, this.customFooterToken !== null);
  }

  private sync(ctx: Ctx): void {
    this.syncGeneration();
    const goal = this.state.goal;
    if (this.pendingCreate && this.pendingCreate.generation !== this.state.goalGeneration) {
      this.pendingCreate.superseded = true;
      this.cancelPendingCreate();
    }
    if (goal?.id !== this.postCompactContractAnchor?.goalId || goal?.status === "complete") {
      this.postCompactContractAnchor = undefined;
    }
    syncGoalTools(this.pi, this.goalActiveForCurrentRun(goal));
    this.refreshStatusBar(ctx);
  }

  persist(ctx: Ctx, sync?: "on-dispatch"): void {
    this.pendingTreePause = null;
    try {
      this.pi.appendEntry(STATE_TYPE, this.state.snapshot());
    } catch (error) {
      if (sync !== "on-dispatch") this.refreshStatusBar(ctx);
      throw error;
    }
    // Dispatch decides whether tools belong to this run before changing Pi's loadout.
    if (sync !== "on-dispatch") this.sync(ctx);
  }

  send(kind: GoalEventKind, goal: GoalState, triggerTurn: boolean): void {
    this.pi.sendMessage(goalMessage(kind, goal), { triggerTurn });
  }

  private withinBudget(ctx: Ctx, goal: GoalState): boolean {
    const reason = hardLimit(goal);
    if (!reason) return true;
    goal.budgetExceededReason = reason;
    this.state.transition("budget_limited");
    this.persist(ctx);
    return false;
  }

  private startImmediatePursuit(ctx: Ctx, kind: PursuitKind, goal: GoalState): void {
    this.isolatedWireGoalId = null;
    this.pendingGoalStart = { goalId: goal.id, generation: goal.generation };
    this.activeTriggerKey = triggerKey(this.pendingGoalStart);
    this.sync(ctx);
    this.send(kind, goal, true);
  }

  dispatchPursuit(ctx: Ctx | ExtensionCommandContext, kind: PursuitKind, goal: GoalState): void {
    this.clearDeferred();
    if (this.rpcClosing || !this.withinBudget(ctx, goal)) return;
    if (ctx.isIdle()) return this.startImmediatePursuit(ctx, kind, goal);
    const deferred: DeferredPursuit = {
      goalId: goal.id, generation: goal.generation, kind, sessionId: ctx.sessionManager.getSessionId(),
    };
    this.deferredPursuit = deferred;
    if (this.rpc) deferred.detach = observeRpcClose(() => {
      this.rpcClosing = true;
      this.cancelSessionWork();
    });
    this.isolatedWireGoalId = goal.id;
    this.sync(ctx);
    // Never hold a command or compaction handler open waiting for its own run to settle.
    void this.awaitIdleAndDispatch(ctx, deferred);
  }

  private async awaitIdleAndDispatch(ctx: Ctx | ExtensionCommandContext, deferred: DeferredPursuit): Promise<void> {
    while (this.deferredPursuit === deferred && !ctx.isIdle()) {
      if ("waitForIdle" in ctx && typeof ctx.waitForIdle === "function") await ctx.waitForIdle();
      if (this.deferredPursuit === deferred && !ctx.isIdle()) await nextTick();
    }
    // Check identity before touching a possibly invalidated Pi context.
    if (this.deferredPursuit === deferred) this.dispatchDeferred(ctx, deferred);
  }

  private dispatchDeferred(ctx: Ctx, deferred: DeferredPursuit): void {
    this.clearDeferred();
    const goal = this.state.goal;
    if (ctx.sessionManager.getSessionId() !== deferred.sessionId || goal?.id !== deferred.goalId ||
        this.state.goalGeneration !== deferred.generation || goal.status !== "active") return;
    if (!this.withinBudget(ctx, goal)) return;
    this.runOwner = "none";
    this.startImmediatePursuit(ctx, deferred.kind, goal);
  }

  private validTrigger(ctx: Ctx, start: GoalStart): boolean {
    const goal = this.state.goal;
    return !this.cancelledPendingStarts.has(triggerKey(start)) && goal?.id === start.goalId &&
      this.state.goalGeneration === start.generation && goal.status === "active" &&
      !this.isDeferredGoal(goal) && this.withinBudget(ctx, goal);
  }

  private beforeAgentStart(event: BeforeAgentStartEvent, ctx: Ctx): void {
    this.cancelPassive();
    this.cancelOperation();
    const start = pursuitTrigger(event);
    this.pendingGoalStart = null;
    if (start && !this.validTrigger(ctx, start)) {
      const key = triggerKey(start);
      const stopped = this.internalAbort === "stop" && this.activeTriggerKey === key;
      this.cancelledPendingStarts.add(key);
      this.internalAbort = "stop";
      this.runOwner = "none";
      this.activeTriggerKey = key;
      if (!stopped) ctx.abort();
      return;
    }
    this.internalAbort = null;
    this.activeTriggerKey = start ? triggerKey(start) : null;
    const goal = this.state.goal;
    this.runOwner = goal?.status === "active" && !this.isDeferredGoal(goal) ? { goalId: goal.id } : "unrelated";
    this.hadToolWorkInRun = false;
    if (this.goalActiveForCurrentRun(goal)) syncGoalTools(this.pi, true);
    this.wire.userTurnSeq++;
  }

  private cancelledMessage(message: Message): boolean {
    return message.role === "custom" && message.customType === EVENT_TYPE && correlation(message.details) &&
      this.cancelledPendingStarts.has(triggerKey(message.details));
  }

  private cancelOperation(): void {
    this.state.opAbortController?.abort();
    this.state.opAbortController = undefined;
  }

  private beginOperation(native?: AbortSignal) {
    this.cancelOperation();
    const controller = new AbortController();
    this.state.opAbortController = controller;
    const detach = this.rpc ? observeRpcClose(() => controller.abort()) : undefined;
    const signal = native ? AbortSignal.any([native, controller.signal]) : controller.signal;
    return { controller, signal, detach };
  }

  /** Fence every asynchronous check against cancellation and branch or goal replacement. */
  async operation<T>(run: (signal: AbortSignal) => Promise<T>, native?: AbortSignal): Promise<T | undefined> {
    const startGen = this.state.goalGeneration;
    const { controller, signal, detach } = this.beginOperation(native);
    try {
      if (signal.aborted) return undefined;
      const result = await run(signal);
      return signal.aborted || startGen !== this.state.goalGeneration ? undefined : result;
    } catch (error) {
      if (signal.aborted) return undefined;
      throw error;
    } finally {
      detach?.();
      if (this.state.opAbortController === controller) this.state.opAbortController = undefined;
    }
  }

  private cancelSessionWork(): void {
    this.cancelPassive();
    this.cancelPendingCreate();
    this.clearDeferred();
    this.quotaIdle = undefined;
    this.state.cancelPending();
    this.preparedCompaction = undefined;
  }

  private resetSession(): void {
    this.cancelSessionWork();
    this.resetRun();
    this.resetProgress();
    this.inFlightBoundaryDraftGen = null;
    this.cancelledPendingStarts.clear();
    this.postCompactContractAnchor = undefined;
    this.pendingTreePause = null;
    this.lastPayloadBytes = null;
    this.warnedPayloadWindowKey = null;
  }

  private restore(ctx: Ctx, reason: SessionStartEvent["reason"] | "tree"): void {
    this.resetSession();
    this.rpc = ctx.mode === "rpc";
    this.rpcClosing = false;
    const branch = reason === "new" ? [] : ctx.sessionManager.getBranch();
    for (const entry of branch) {
      if (entry?.type === "custom" && entry.customType === CANCELLED_START && typeof entry.data === "string") {
        this.cancelledPendingStarts.add(entry.data);
      }
    }
    const { paused, restored } = this.state.restore({ getBranch: () => branch }, reason);
    this.wire.reset();
    this.lastTurn = this.lastFallbackAssistantId = undefined;
    this.lastStatus = null;
    this.fallbackRetriedTurnSeqs.clear();
    if (reason !== "tree") {
      this.footerSuperseded = false;
      this.warnedOverrideSignature = null;
      applyFlags(this, ctx, restored);
    }
    this.warnOverrideMismatch(ctx);
    if (paused) {
      if (reason === "tree") {
        this.sync(ctx);
        this.pendingTreePause = {
          goalId: this.state.goal!.id, generation: this.state.goalGeneration,
          leafId: ctx.sessionManager.getLeafId?.() ?? null,
        };
      } else {
        this.persist(ctx);
      }
      ctx.ui.notify(reason === "reload"
        ? "Goal paused after reload. Use /goal resume to continue, or /goal clear to remove it."
        : "Goal paused after restore. Use /goal resume to continue, or /goal clear to remove it.", "info");
    } else {
      this.sync(ctx);
    }
  }

  private terminal(ctx: Ctx): void {
    this.unsubscribe?.();
    if (ctx.mode !== "tui" || !ctx.hasUI) return;
    this.unsubscribe = ctx.ui.onTerminalInput(data => {
      if (matchesKey(data, "escape") || matchesKey(data, "ctrl+c")) this.cancel(ctx);
      return undefined;
    });
  }

  private cancel(ctx: Ctx): void {
    this.cancelPassive();
    this.cancelPendingCreate();
    this.state.cancelPending();
    const goal = this.state.goal;
    if (goal?.status === "usage_limited" && goal.nextRetryAt !== null) {
      goal.nextRetryAt = null;
      this.persist(ctx);
    }
  }

  private beforeCompact(event: SessionBeforeCompactEvent, ctx: Ctx): { cancel: true } | undefined {
    if (this.internalAbort !== null) return { cancel: true };
    this.preparedCompaction = undefined;
    if (event.signal.aborted) return undefined;
    const goal = this.state.goal;
    const goalId = goal && goal.status !== "complete" && !this.isDeferredGoal(goal) ? goal.id : null;
    const unrelated = this.runOwner === "unrelated";
    // A prepared null is a veto, distinct from a missing preparation.
    this.preparedCompaction = { sessionId: ctx.sessionManager.getSessionId(), goalId, unrelated };
    if (goalId !== null && !unrelated) this.preparedCompaction.tools = collectToolActivity(event.branchEntries);
    return undefined;
  }

  private freezeAnchor(ctx: Ctx, prepared?: PreparedCompaction): PersistedContractAnchor | undefined {
    const goal = this.state.goal;
    if (!goal || goal.status === "complete") return undefined;
    if (prepared) {
      if (prepared.goalId !== goal.id || prepared.sessionId !== ctx.sessionManager.getSessionId()) return undefined;
    } else if (this.isDeferredGoal(goal)) return undefined;
    const compaction = latestCompaction(ctx);
    const recentTools = prepared ? prepared.tools : this.runOwner === "unrelated" ? undefined :
      collectToolActivity(branchBeforeLatestCompaction(ctx.sessionManager.getBranch()));
    const content = renderCompactGoalContract(goal, { recentTools, includeVerify: true });
    this.postCompactContractAnchor = {
      goalId: goal.id, content, compactionId: compaction?.id ?? null, anchorDigest: compaction?.digest ?? null,
    };
    if (!compaction) return undefined;
    return { version: 1, goalId: goal.id, content, compactionId: compaction.id, digest: compaction.digest };
  }

  private tryAppend(type: string, data: unknown): boolean {
    try {
      this.pi.appendEntry(type, data);
      return true;
    } catch {
      return false;
    }
  }

  private compact(ctx: Ctx, fromExtension: boolean): void {
    this.wire.reset();
    this.lastPayloadBytes = null;
    this.warnedPayloadWindowKey = null;
    const prepared = this.preparedCompaction;
    this.preparedCompaction = this.postCompactContractAnchor = undefined;
    const anchor = fromExtension ? undefined : this.freezeAnchor(ctx, prepared);
    const savedAnchor = !anchor || this.tryAppend(CONTRACT_ANCHOR_TYPE, anchor);
    const savedSnapshot = this.tryAppend(STATE_TYPE, this.state.snapshot());
    this.sync(ctx);
    if (!savedAnchor || !savedSnapshot) {
      ctx.ui.notify("Disk persistence failed after compaction. In-memory state remains active for this session; " +
        "recovery of unsaved entries after /reload or restart is not guaranteed.", "warning");
    }
  }

  private resolveActiveAnchor(ctx: Ctx, summaryDigest: string): ContractAnchor | undefined {
    const goal = this.state.goal;
    if (!this.goalActiveForCurrentRun(goal)) return undefined;
    const compaction = latestCompaction(ctx);
    const anchor = this.postCompactContractAnchor;
    if (anchor?.goalId === goal.id && (anchor.compactionId === null || anchor.compactionId === compaction?.id) &&
        (anchor.anchorDigest === null || anchor.anchorDigest === summaryDigest)) {
      anchor.anchorDigest = summaryDigest;
      anchor.compactionId ??= compaction?.id ?? null;
      return anchor;
    }
    this.postCompactContractAnchor = undefined;
    if (!compaction || compaction.digest !== summaryDigest) return undefined;
    const restored = restoreContractAnchor(ctx.sessionManager.getBranch(), goal.id, compaction.id, summaryDigest);
    if (!restored) return undefined;
    this.postCompactContractAnchor = {
      goalId: goal.id, content: restored.content, compactionId: compaction.id, anchorDigest: summaryDigest,
    };
    return this.postCompactContractAnchor;
  }

  private context(event: ContextEvent, ctx: Ctx): ContextEventResult | undefined {
    const keep = (message: Message) => {
      if (message.role !== "custom" || message.customType !== EVENT_TYPE) return true;
      return message.content.length > 0 && !this.cancelledMessage(message);
    };
    const messages = event.messages.filter(keep);
    const filtered = messages.length !== event.messages.length ? { messages } : undefined;
    if (messages.some(isContract)) return filtered;
    const index = summaryIndex(messages);
    if (index < 0) return filtered;
    const anchor = this.resolveActiveAnchor(ctx, anchorDigest(messages[index]));
    if (!anchor) return filtered;
    const at = contractPosition(ctx, messages, index, { keep, compactionId: anchor.compactionId });
    messages.splice(at, 0, {
      role: "custom", customType: CONTRACT_TYPE, content: anchor.content,
      display: false, timestamp: messages[index].timestamp,
    });
    return { messages };
  }

  // A later guard handler can count the unfiltered Pi projection and overshoot
  // our anchor. Only repair that pair after all conversation transforms ran.
  private alignGuard(messages: Message[]): ContextEventResult | undefined {
    const anchor = this.postCompactContractAnchor;
    const goal = this.state.goal;
    if (anchor?.compactionId == null || !this.goalActiveForCurrentRun(goal) || anchor.goalId !== goal.id) return undefined;
    const contract = messages.findIndex(m => m.role === "custom" && isContract(m) && m.content === anchor.content);
    if (contract < 0) return undefined;
    const guards: Message[] = [];
    const ordered = messages.filter((message, index) => {
      if (index <= contract || !isForeignCompactionGuard(message, anchor.compactionId)) return true;
      guards.push(message);
      return false;
    });
    if (!guards.length) return undefined;
    ordered.splice(contract, 0, ...guards);
    return { messages: ordered };
  }

  private boundaryDraft() {
    this.inFlightBoundaryDraftGen = this.state.goalGeneration;
    return this.state.draft();
  }

  // Pi commits the entire draft list after the last handler, even on abort.
  private reconcileBoundary(): void {
    const draftGen = this.inFlightBoundaryDraftGen;
    this.inFlightBoundaryDraftGen = null;
    if (draftGen !== null && this.state.goalGeneration > draftGen) this.pi.appendEntry(STATE_TYPE, this.state.snapshot());
  }

  private startTurn(): void {
    if (this.deferredExternal) this.discardPendingSettlement();
    this.pendingBlockSetThisTurn = false;
    this.syncGeneration();
    this.reconcileBoundary();
    this.lastPayloadBytes = null;
    const goal = this.state.goal;
    if (this.internalAbort === null && this.goalActiveForCurrentRun(goal)) this.claimActiveRun(goal.id);
    else this.activeGoalThisTurnId = null;
    this.lastStatus = null;
    this.wire.lastRequestMeta = null;
    this.lastTurn = undefined;
  }

  private toolGuard(): ToolCallEventResult | undefined {
    const goal = this.state.goal;
    if (this.internalAbort === "stop") return { block: true, terminate: true, reason: "Goal stopped" };
    const expired = this.goalActiveForCurrentRun(goal) && this.activeGoalThisTurnId === goal.id && remainingWallMs(goal) === 0;
    return this.internalAbort === "budget" || expired
      ? { block: true, terminate: true, reason: "Goal budget reached" } : undefined;
  }

  private decisionEntries(at: Settlement): BoundaryState["entries"] {
    // At idle Pi already committed all earlier proposals. Never replay them or
    // mark our direct snapshot write as an outstanding boundary draft.
    return at.event ? [...at.event.entries, this.boundaryDraft()] : [this.state.draft()];
  }

  private finish(at: Settlement, kind?: GoalEventKind): BoundaryResult {
    const entries = this.decisionEntries(at);
    if (kind) entries.push(goalMessage(kind, at.goal));
    this.sync(at.ctx);
    return { entries, continue: false };
  }

  private limit(at: Settlement, reason: BudgetReason): BoundaryResult {
    at.goal.budgetExceededReason = reason;
    this.state.transition("budget_limited");
    const decision = this.finish(at, "budget_limited");
    if (at.event?.type === "turn_end") {
      this.internalAbort = "budget";
      at.ctx.abort();
    }
    return decision;
  }

  private chargeable(goal: GoalState | null, event: TurnEndEvent): goal is GoalState {
    return this.internalAbort === null && this.goalActiveForCurrentRun(goal) &&
      this.activeGoalThisTurnId === goal.id && event.outcome !== "aborted";
  }

  private hasDeferredWave(goal: GoalState): boolean {
    const marker = this.deferredWave;
    if (marker && (!this.matchesGoal(goal, marker) || marker.wave !== goal.currentWave)) this.deferredWave = null;
    return this.deferredWave !== null;
  }

  private waveDue(goal: GoalState, ctx: Ctx): boolean {
    if (this.state.forceWaveNextTurn || this.hasDeferredWave(goal)) return true;
    if (goal.wavesDisabled) return false;
    return turnsWaveDue(goal) || contextWaveDue(goal, ctx, this.pi.getSettings?.(), this.lastPayloadBytes);
  }

  private hasPendingReply(goal: GoalState): boolean {
    return goal.verifiedCompleteGen === this.state.goalGeneration || this.hasPendingBlock(goal);
  }

  private canDeferWaveForReply(goal: GoalState, ctx: Ctx, event: TurnEndEvent): boolean {
    if (this.state.forceWaveNextTurn || this.hasDeferredWave(goal)) return false;
    if (!this.hasPendingReply(goal)) return false;
    if (turnsWaveDue(goal) && goal.turnsInWave !== goal.maxTurnsPerWave) return false;
    return endsWithGoalUpdate(event) && hasSafeReplyHeadroom(ctx, this.pi.getSettings?.(), this.lastPayloadBytes);
  }

  private shouldRotateAtTurnEnd(goal: GoalState, ctx: Ctx, event: TurnEndEvent): boolean {
    if (event.outcome !== "completed") return false;
    if (!event.toolResults.length) return this.state.forceWaveNextTurn && !this.hasPendingReply(goal);
    if (!this.waveDue(goal, ctx)) return false;
    if (!this.canDeferWaveForReply(goal, ctx, event)) return true;
    // One natural reply, even on the final wave. Compaction may lower reported
    // usage, but cannot erase the rotation owed if the reply fails to settle.
    this.deferredWave = { goalId: goal.id, generation: this.state.goalGeneration, wave: goal.currentWave };
    return false;
  }

  private trackToolWork(event: TurnEndEvent, ctx: Ctx): void {
    const tools = event.toolResults.length > 0;
    if (tools) {
      this.hadToolWorkInRun = true;
      this.idleProseStreak = 0;
    }
    if (pendingInput(ctx, event).external || (tools && (!endsWithGoalUpdate(event) || !this.pendingBlockSetThisTurn))) {
      this.clearPendingBlock();
    }
  }

  // Pi normally commits turn_end even on abort. Also omit the persisted start
  // from its native projection (including future compaction input) when possible.
  private cancelledStartEdit(event: TurnEndEvent): Decision {
    if (this.internalAbort !== "stop" || !this.cancelledPendingStarts.size) return undefined;
    const entries = event.context.contextEntries;
    for (let i = entries.length - 1; i >= 0; i--) {
      const { sourceEntry: entry, messages } = entries[i];
      if (entry.type !== "custom_message" || entry.customType !== EVENT_TYPE || !pursuitDetails(entry.details)) continue;
      if (!messages.length || !this.cancelledPendingStarts.has(triggerKey(entry.details))) return undefined;
      return { entries: [...event.entries, { type: "context_edit", targetId: entry.id, replacement: null }] };
    }
    return undefined;
  }

  private async turnEnd(event: TurnEndEvent, ctx: Ctx): Promise<Decision> {
    if (event.message.role !== "assistant") return undefined;
    this.lastTurn = { id: event.messageEntryId, message: event.message, requestSeq: this.wire.lastRequestMeta?.requestSeq };
    const goal = this.state.goal;
    if (!this.chargeable(goal, event)) return undefined;
    if (event.outcome === "completed" && this.payloadRecoveryPending !== null &&
        this.matchesGoal(goal, this.payloadRecoveryPending)) {
      this.payloadRecoveryPending = null;
    }
    this.trackToolWork(event, ctx);
    goal.tokensUsed += tokenDeltaFromUsage(event.message.usage);
    goal.timeUsedSeconds = activeWallSec(goal);
    goal.turnsInWave++;
    goal.totalTurns++;
    goal.updatedAt = Date.now();
    const at = { goal, event, ctx };
    const budget = hardLimit(goal);
    if (budget) return this.limit(at, budget);
    // prepareNextTurnWithContext snapshots tools before turn_start.
    syncGoalTools(this.pi, true);
    if (this.shouldRotateAtTurnEnd(goal, ctx, event)) {
      const rotated = await this.rotate(at);
      if (rotated || this.state.goal !== goal || goal.status !== "active") return rotated;
    }
    this.refreshStatusBar(ctx);
    return { entries: [...event.entries, this.boundaryDraft()] };
  }

  private async rotate(at: AtBoundary): Promise<Decision> {
    this.lastPayloadBytes = null;
    this.clearPendingBlock();
    this.hadToolWorkInRun = false;
    const { goal, event, ctx } = at;
    if (waveBudgetExhausted(goal)) return this.limit(at, "max_waves");
    if (event.entries.some(entry => entry.type === "compaction")) return undefined;
    const recentTools = collectToolActivity(ctx.sessionManager.getBranch(), event.entries);
    const summary = await this.operation(signal => waveHandoff(goal, {
      cwd: ctx.cwd, text: visible(this.lastTurn?.message), signal, recentTools,
    }));
    if (!summary || this.state.goal !== goal || goal.status !== "active") return undefined;
    const exhausted = hardLimit(goal);
    if (exhausted) return this.limit(at, exhausted);
    goal.currentWave++;
    goal.turnsInWave = goal.continuationsInWave = 0;
    goal.updatedAt = Date.now();
    this.state.forceWaveNextTurn = false;
    this.deferredWave = null;
    this.postCompactContractAnchor = undefined;
    this.wire.reset();
    const compaction: CompactionEntryDraft = {
      type: "compaction", summary, firstKeptEntryId: null,
      details: { source: WAVE_SOURCE, version: 1, snapshot: this.state.snapshot() },
    };
    this.sync(ctx);
    return {
      entries: [...event.entries, compaction, this.boundaryDraft(), goalMessage("wave_rotated", goal)],
      continue: true,
    };
  }

  private retryAllowed(meta: RequestMeta): boolean {
    const p = this.state.persistent;
    return meta.wireRoute === "openai-responses" && !meta.isOAuth && meta.wireModeUsed === "disabled" &&
      p.enabled && p.wireMode === "auto" && p.fallbackWireMode === null &&
      meta.userTurnSeq === this.wire.userTurnSeq && !this.fallbackRetriedTurnSeqs.has(meta.userTurnSeq);
  }

  private fallback(event: AgentBeforeSettleEvent, ctx: Ctx, turn?: Turn): Decision {
    const meta = this.wire.lastRequestMeta;
    if (!meta || !this.retryAllowed(meta) || !sameRequest(meta, turn, this.lastTurn)) return undefined;
    if (this.lastFallbackAssistantId === turn.id ||
        !isUnsupportedDisabledEffort400(meta.httpStatus, turn.message.errorMessage ?? "")) return undefined;
    this.lastFallbackAssistantId = turn.id;
    this.fallbackRetriedTurnSeqs.add(meta.userTurnSeq);
    this.state.persistent.fallbackWireMode = "experimental";
    this.wire.reset();
    ctx.ui.notify("Provider rejected disabled effort. Retrying once with experimental persistent reasoning.", "warning");
    return {
      entries: [...event.entries, { type: "context_edit", targetId: turn.id, replacement: null }, this.boundaryDraft()],
      continue: true,
    };
  }

  private block(at: Settlement, reason: string): BoundaryResult {
    at.goal.blocker = reason;
    this.state.transition("blocked");
    return this.finish(at, "blocked");
  }

  private retryRateLimit(at: AtBoundary, goal: GoalState): BoundaryResult {
    this.state.transition("usage_limited");
    if (goal.quotaWaits >= goal.maxQuotaWaits) return this.finish(at, "usage_limited");
    // Reserve the busy session's idle promise now, without awaiting it. During
    // agent_settled isIdle() is already true and a new wait would resolve early.
    this.quotaIdle = this.waitForQuotaIdle?.();
    if (!this.quotaIdle) return this.finish(at, "usage_limited");
    goal.quotaWaits++;
    goal.nextRetryAt = Date.now() + goal.quotaBackoffSec * Math.min(4, goal.quotaWaits) * 1000;
    return this.finish(at);
  }

  private async problem(at: AtBoundary, turn?: Turn): Promise<Decision> {
    const { event, goal } = at;
    if (event.outcome === "aborted") {
      this.state.transition("paused");
      return this.finish(at);
    }
    const error = this.lastTurn?.message.errorMessage || turn?.message.errorMessage || "Unknown provider failure";
    if (isPayloadTooLarge(this.lastStatus, error)) {
      const alreadyRecovered = this.payloadRecoveryPending !== null &&
        this.matchesGoal(goal, this.payloadRecoveryPending) && goal.currentWave === this.payloadRecoveryPending.wave;
      const canRotate = !goal.wavesDisabled && !alreadyRecovered &&
        !event.entries.some(entry => entry.type === "compaction");
      if (!canRotate) {
        return this.block(at, "Provider request exceeded byte-size limit (payload too large). Native compaction may " +
          "retain recent images; run /goal resume then /goal wave (or /compact, then /goal resume).");
      }
      const startGen = this.state.goalGeneration;
      const rotated = await this.rotate(at);
      if (!rotated) return undefined;
      if (rotated.continue === true && this.state.goalGeneration === startGen &&
          this.state.goal === goal && goal.status === "active") {
        this.payloadRecoveryPending = {
          goalId: goal.id, generation: this.state.goalGeneration, wave: goal.currentWave,
        };
      }
      return rotated;
    }
    if (this.lastStatus !== null && permanentStatuses.includes(this.lastStatus)) {
      return this.block(at, `Provider error: ${error.slice(0, 1024)}`);
    }
    if (this.lastStatus !== null && retryableStatuses.includes(this.lastStatus)) {
      return this.retryRateLimit(at, goal);
    }
    if (permanentErrors.some(pattern => pattern.test(error))) {
      return this.block(at, `Provider error: ${error.slice(0, 1024)}`);
    }
    if (isHardQuotaExhaustion(error)) {
      goal.blocker = error.slice(0, 1024);
      goal.nextRetryAt = null;
      this.state.transition("usage_limited");
      return this.finish(at, "usage_limited");
    }
    if (rateLimited(this.lastStatus, error)) return this.retryRateLimit(at, goal);
    return this.block(at, `Provider error: ${error.slice(0, 1024)}`);
  }

  private countProse(goal: GoalState, { fp, complete }: Fingerprint, turn: AuditTurn): void {
    const priorFp = goal.lastWorkspaceFp;
    const priorComplete = goal.lastWorkspaceFpComplete;
    const text = normalizeVisibleText(visible(turn.message));
    const empty = !text && !turn.message.content.some(block => block.type === "toolCall");
    const digest = turnDigest(fp, text);
    goal.noProgressStreak = empty || goal.lastTurnDigest === digest ? goal.noProgressStreak + 1 : 0;
    const unchangedIdle = !turn.hadToolWork && complete && priorComplete && priorFp === fp;
    this.idleProseStreak = unchangedIdle ? this.idleProseStreak + 1 : 0;
    goal.lastTurnDigest = digest;
    goal.lastWorkspaceFp = fp;
    goal.lastWorkspaceFpComplete = complete;
  }

  private unprovenPass(goal: GoalState, result: VerificationResult, turn: AuditTurn): void {
    goal.lastVerifyStatus = null;
    goal.lastVerifyExitCode = result.exitCode;
    goal.lastVerifySummary = "Checks passed, but no workspace or deliverable change could be proven. " +
      "Review the objective and call update_goal with status complete if it is already satisfied.";
    goal.lastErrorTail = goal.lastErrorHash = null;
    goal.updatedAt = Date.now();
    const complete = result.preFp.complete && result.postFp.complete;
    this.countProse(goal, { fp: result.postFp.fp, complete }, turn);
  }

  private async verify(at: Settlement, turn: AuditTurn): Promise<Audit> {
    const { goal, ctx } = at;
    if (hardLimit(goal)) return "limit";
    const startGen = this.state.goalGeneration;
    const deadlineMs = effectiveVerifyDeadlineMs(goal);
    const result = await this.operation(signal => runVerification(goal, ctx.cwd, { signal, cache: goal, deadlineMs }));
    if (!result || result.cancelled || this.state.goalGeneration !== startGen || lostIdle(at)) return "cancelled";
    if (hardLimit(goal)) return "limit";
    if (result.passed && !hasProvenWorkspaceChange(goal, result) && goal.verifiedCompleteGen !== startGen) {
      this.unprovenPass(goal, result, turn);
      return "failed";
    }
    recordVerification(goal, result);
    if (result.passed) return "complete";
    countFailure(goal, result.errorHash);
    return "failed";
  }

  private async audit(at: Settlement, turn: AuditTurn): Promise<Audit> {
    const { goal } = at;
    if (mechanical(goal)) return this.verify(at, turn);
    if (goal.verifiedCompleteGen === this.state.goalGeneration) return hardLimit(goal) ? "limit" : "complete";
    return this.auditProse(at, turn);
  }

  private async auditProse(at: Settlement, turn: AuditTurn): Promise<Audit> {
    const { goal, ctx } = at;
    const startGen = this.state.goalGeneration;
    const deadlineMs = effectiveVerifyDeadlineMs(goal);
    try {
      const result = await this.operation(signal => computeWorkspaceFingerprint(ctx.cwd, [], { signal, deadlineMs }));
      if (!result || this.state.goalGeneration !== startGen || lostIdle(at)) return "cancelled";
      if (hardLimit(goal)) return "limit";
      this.countProse(goal, result, turn);
      return "failed";
    } catch (error) {
      if (!(error instanceof VerificationInterrupted)) throw error;
      if (this.state.goalGeneration !== startGen) return "cancelled";
      if (hardLimit(goal)) return "limit";
      throw error;
    }
  }

  private async continueGoal(at: Settlement): Promise<Decision> {
    const { goal, ctx } = at;
    const generation = this.state.goalGeneration;
    if (this.waveDue(goal, ctx)) {
      if (at.allowCompact === false) {
        if (waveBudgetExhausted(goal)) return this.limit(at, "max_waves");
        this.state.forceWaveNextTurn = true;
      } else {
        const rotated = await this.rotate(at);
        if (rotated || generation !== this.state.goalGeneration || ctx.hasPendingMessages()) return rotated;
      }
    }
    goal.continuationsInWave++;
    goal.totalContinuations++;
    goal.updatedAt = Date.now();
    this.sync(ctx);
    return { entries: [...this.decisionEntries(at), goalMessage("continuation", goal)], continue: true };
  }

  private yieldToInput(at: Settlement, turn: Turn): boolean {
    if (!at.event) return false;
    const { user, external } = pendingInput(at.ctx, at.event);
    if (user) this.discardPendingSettlement();
    else if (external) {
      this.deferredExternal = {
        goalId: at.goal.id, generation: this.state.goalGeneration, turn,
        idle: this.deferredExternal?.idle ?? this.waitForQuotaIdle?.(),
      };
    }
    return external;
  }

  private accountTurn(goal: GoalState, turn: Turn): void {
    goal.lastAccountedTurnId = turn.id;
    this.hadToolWorkInRun = false;
  }

  private takeSettlementInput(goal: GoalState) {
    const reason = this.consumePendingBlock(goal);
    return { pendingBlock: reason, hadToolWork: this.hadToolWorkInRun };
  }

  private async settleCompleted(at: Settlement, turn: Turn): Promise<Decision> {
    const { goal } = at;
    const limit = hardLimit(goal);
    if (limit) return this.limit(at, limit);
    if (this.yieldToInput(at, turn) || goal.lastAccountedTurnId === turn.id) return undefined;
    const { pendingBlock, hadToolWork } = at.event ? this.takeSettlementInput(goal) : at.snapshot;
    if (pendingBlock !== undefined) {
      this.accountTurn(goal, turn);
      return this.block(at, pendingBlock);
    }
    const startGen = this.state.goalGeneration;
    const result = await this.audit(at, { ...turn, hadToolWork });
    if (startGen !== this.state.goalGeneration || lostIdle(at)) return undefined;
    if (result === "limit") return this.limit(at, hardLimit(goal) ?? "wall");
    if (this.yieldToInput(at, turn)) return undefined;
    if (result === "cancelled") return at.event && this.state.forceWaveNextTurn ? this.continueGoal(at) : undefined;
    this.accountTurn(goal, turn);
    return this.afterAudit(at, result);
  }

  private afterAudit(at: Settlement, result: "complete" | "failed"): Decision | Promise<Decision> {
    const { goal } = at;
    const afterCheck = hardLimit(goal);
    if (afterCheck) return this.limit(at, afterCheck);
    if (result === "complete") {
      this.state.transition("complete");
      return this.finish(at, "complete");
    }
    if (this.hasDeferredWave(goal) && waveBudgetExhausted(goal)) return this.limit(at, "max_waves");
    if (goal.noProgressStreak >= goal.maxNoProgress) {
      return this.block(at, goal.lastVerifySummary ?? "Repeated or empty responses without progress.");
    }
    if (this.idleProseStreak >= goal.maxNoProgress) {
      return this.block(at, "Repeated text-only replies without tool activity or workspace changes.");
    }
    return this.continueGoal(at);
  }

  private async beforeSettle(event: AgentBeforeSettleEvent, ctx: Ctx): Promise<Decision> {
    this.reconcileBoundary();
    if (this.internalAbort !== null) return undefined;
    const goal = this.state.goal;
    if (event.outcome !== "error" && !this.goalActiveForCurrentRun(goal)) return undefined;
    const turn = lastAssistant(event);
    if (event.outcome === "error") {
      const retry = this.fallback(event, ctx, turn);
      if (retry) return retry;
    }
    if (!this.goalActiveForCurrentRun(goal)) return undefined;
    const at = { ctx, goal, event };
    if (event.outcome !== "completed") return this.problem(at, turn);
    return this.settleLatest(at, this.lastTurn ?? turn);
  }

  private async settleLatest(at: Settlement, latest?: Turn): Promise<Decision> {
    const { goal } = at;
    if (!latest) return undefined;
    const generation = this.state.goalGeneration;
    try {
      return await this.settleCompleted(at, latest);
    } catch (error) {
      if (generation !== this.state.goalGeneration || lostIdle(at)) return undefined;
      if (this.state.goal !== goal || goal.status !== "active") return undefined;
      return this.block(at, `Could not verify progress. ${(error as Error).message.slice(0, 1024)}`);
    }
  }

  private scheduleRetry(ctx: Ctx, goal: GoalState, idle: Promise<void>): void {
    const startGen = this.state.goalGeneration;
    const remaining = Math.max(0, goal.nextRetryAt! - Date.now());
    clearTimeout(this.state.backoffTimer);
    const timer = setTimeout(async () => {
      await idle;
      // Queued pause/clear/input may have run after the timer fired, before
      // Pi resolved the original idle promise. Never touch a stale context.
      if (this.state.backoffTimer !== timer) return;
      this.state.backoffTimer = undefined;
      if (this.state.goalGeneration !== startGen || goal.status !== "usage_limited" || !ctx.isIdle()) return;
      if (goal.nextRetryAt && goal.nextRetryAt > Date.now()) return this.scheduleRetry(ctx, goal, idle);
      this.state.transition("active");
      this.persist(ctx, "on-dispatch");
      this.dispatchPursuit(ctx, "resumed", goal);
    }, Math.min(remaining, 2_147_483_647));
    this.state.backoffTimer = timer.unref();
  }

  private applyIdleDecision(decision: BoundaryResult): void {
    const entries = decision.entries ?? [];
    const lastMessage = entries.map(entry => entry.type).lastIndexOf("custom_message");
    for (const [index, entry] of entries.entries()) {
      if (entry.type === "custom") this.pi.appendEntry(entry.customType, entry.data);
      if (entry.type === "custom_message") {
        const { customType, content, display, details } = entry;
        const triggerTurn = Boolean(decision.continue && index === lastMessage);
        this.pi.sendMessage({ customType, content, display, details }, { triggerTurn });
      }
    }
  }

  private cancelPassive(): void {
    clearTimeout(this.passiveTimer);
    this.passiveTimer = undefined;
  }

  // Pi queues commands while awaiting agent_settled. Leave that handler before
  // starting verification so /goal pause and /goal clear can interrupt it.
  private schedulePassive(ctx: Ctx, snapshot: PassiveSnapshot): void {
    this.cancelPassive();
    const timer = setTimeout(() => {
      void this.settlePassive(ctx, snapshot, timer).catch(() => {
        try { ctx.ui.notify("Could not settle the goal after a passive message. Check /goal status.", "warning"); }
        catch { /* The runtime may already have been replaced. */ }
      });
    }, 0);
    this.passiveTimer = timer.unref();
  }

  private async settlePassive(ctx: Ctx, snapshot: PassiveSnapshot, timer: ReturnType<typeof setTimeout>): Promise<void> {
    if (snapshot.deferred.idle) await snapshot.deferred.idle; // isIdle() is already true during agent_settled.
    if (this.passiveTimer !== timer) return;
    this.passiveTimer = undefined;
    const goal = this.state.goal;
    if (!this.goalActiveForCurrentRun(goal) || !this.matchesGoal(goal, snapshot.deferred)) return;
    const at: AtIdle = { ctx, goal, allowCompact: false, snapshot };
    if (lostIdle(at)) return;
    const decision = await this.settleLatest(at, snapshot.deferred.turn);
    if (decision && this.state.goal === goal && !lostIdle(at)) this.applyIdleDecision(decision);
  }

  private settled(ctx: Ctx, aborted: boolean): void {
    try {
      this.reconcileBoundary();
      const goal = this.state.goal;
      const idle = this.quotaIdle;
      this.quotaIdle = undefined;
      if (this.internalAbort !== null) return this.sync(ctx);
      if (aborted) {
        if (!this.goalActiveForCurrentRun(goal)) return;
        this.state.transition("paused");
        this.persist(ctx);
        ctx.ui.notify("Goal paused. Use /goal resume to continue.", "info");
      } else if (this.deferredExternal && this.goalActiveForCurrentRun(goal)) {
        this.schedulePassive(ctx, { deferred: this.deferredExternal, ...this.takeSettlementInput(goal) });
      } else if (idle && goal?.status === "usage_limited" && goal.nextRetryAt !== null) {
        this.scheduleRetry(ctx, goal, idle);
      }
    } finally {
      const hadIsolated = this.isolatedWireGoalId !== null;
      this.resetRun();
      if (hadIsolated) this.refreshStatusBar(ctx);
    }
  }

  private registerSession(): void {
    const { pi } = this;
    pi.on("session_start", (event, ctx) => {
      if (typeof pi.registerVirtualModel === "function" && typeof ctx.modelRegistry?.find === "function") {
        syncVirtualModelsFromRegistry(pi, ctx.modelRegistry);
      }
      this.hostedStartupCwd = hostedCacheWarmingIsOff(ctx.cwd, pi.getSettings?.(), true) ? ctx.cwd : undefined;
      this.restore(ctx, event.reason);
      this.terminal(ctx);
    });
    pi.on("session_tree", (_event, ctx) => this.restore(ctx, "tree"));
    pi.on("session_before_switch", () => this.cancelSessionWork());
    pi.on("session_before_fork", () => this.cancelSessionWork());
    pi.on("session_shutdown", (event, ctx) => {
      const pending = this.pendingTreePause;
      const goal = this.state.goal;
      if (event?.reason === "reload" && pending && goal?.status === "paused" &&
          goal.id === pending.goalId && this.state.goalGeneration === pending.generation &&
          (pending.leafId === null || ctx.sessionManager.getBranch().some(entry => entry?.id === pending.leafId))) {
        if (!this.tryAppend(STATE_TYPE, this.state.snapshot())) {
          ctx.ui.notify("Could not save paused goal state before reload; active wall time may drift on next load.", "warning");
        }
      }
      this.warnedOverrideSignature = null;
      this.resetSession();
      this.customFooterToken = null;
      this.footerSuperseded = false;
      this.footerContext = null;
      this.footerModel = undefined;
      this.unsubscribe?.();
      this.unsubscribe = undefined;
    });
    pi.on("session_before_compact", (event, ctx) => this.beforeCompact(event, ctx));
    pi.on("session_compact_failed", () => { this.preparedCompaction = undefined; });
    pi.on("session_compact", (event, ctx) => this.compact(ctx, event.fromExtension));
    pi.on("context", (event, ctx) => this.context(event, ctx));
    pi.on("context_with_system", ({ messages }) => this.alignGuard(messages));
    pi.on("message_end", ({ message }, ctx) => {
      if (message.role === "assistant" &&
        !this.wire.finishHosted(message, ctx, this.wirePersistent()) && message.stopReason === "stop") {
        this.reportHostedError(ctx, new HostedReplayError("the response did not provide compatible timing and completed history"));
      }
      if (message.role !== "custom" || !this.cancelledMessage(message)) return undefined;
      return { message: { ...message, content: "", display: false } };
    });
  }

  private wirePersistent() {
    const { persistent, goal } = this.state;
    const inactive = persistent.origin === "goal" && (this.isDeferredGoal(goal) || this.isolatedWireGoalId === goal?.id);
    return inactive ? { ...persistent, enabled: false, origin: null } : persistent;
  }

  private reportHostedError(ctx: Ctx, error: HostedReplayError): void {
    // Print and JSON mode have no extension UI. Let Pi report the static diagnostic on stderr.
    if (ctx.mode === "print" || ctx.mode === "json") throw error;
    ctx.ui.notify(error.message, "error");
  }

  private prepareRequest(payload: unknown, ctx: Ctx) {
    this.activeTriggerKey = null;
    const { persistent } = this.state;
    let modified;
    try {
      const wirePersistent = this.wirePersistent();
      if (this.wire.usesHosted(ctx, wirePersistent) &&
        (this.hostedStartupCwd !== ctx.cwd || !hostedCacheWarmingIsOff(ctx.cwd, this.pi.getSettings?.(), false))) {
        this.wire.resetHosted();
        throw new HostedReplayError('set "cacheWarming": "off" in Pi’s global settings.json, remove any project cacheWarming setting, and restart Pi');
      }
      modified = this.wire.prepare(payload, ctx, wirePersistent);
    } catch (error) {
      if (!(error instanceof HostedReplayError)) throw error;
      // Pi reports hook exceptions but still sends the payload. Abort the request's signal instead.
      ctx.abort();
      this.reportHostedError(ctx, error);
      return;
    }
    const estimatedBytes = estimatePayloadBytes(modified ?? payload);
    this.lastPayloadBytes = estimatedBytes;
    if (persistent.enabled && !this.goalActiveForCurrentRun(this.state.goal) &&
        estimatedBytes >= LAYER1_WARN_BYTE_THRESHOLD) {
      const windowKey = `${ctx.sessionManager.getSessionId()}:${latestCompaction(ctx)?.id ?? "root"}`;
      if (this.warnedPayloadWindowKey !== windowKey) {
        this.warnedPayloadWindowKey = windowKey;
        ctx.ui.notify(`Request payload is ~${Math.round(estimatedBytes / (1024 * 1024))} MiB (approaching provider ` +
          "48–64 MiB limit, often from retained images). Run /compact before hitting HTTP 413.", "warning");
      }
    }
    return modified;
  }

  register(): void {
    this.registerSession();
    const { pi, wire, state } = this;
    pi.on("input", (_event, ctx) => {
      this.discardPendingSettlement();
      this.cancel(ctx);
    });
    pi.on("message_start", ({ message }) => {
      if (!this.deferredExternal && externalInput(message)) this.clearPendingBlock();
    });
    pi.on("before_agent_start", (event, ctx) => this.beforeAgentStart(event, ctx));
    pi.on("agent_start", (_event, ctx) => {
      if (this.deferredExternal) this.discardPendingSettlement();
      this.cancel(ctx);
    });
    pi.on("turn_start", () => this.startTurn());
    pi.on("cache_warming_decision", (_event, ctx) => {
      return wire.usesHosted(ctx, this.wirePersistent()) ? { action: "stop" } : undefined;
    });
    pi.on("before_provider_request", (event, ctx) => this.prepareRequest(event.payload, ctx));
    pi.on("provider_stream_event", (event, ctx) => wire.observe(event, ctx, this.wirePersistent()));
    pi.on("after_provider_response", event => {
      this.lastStatus = event.status;
      wire.response(event.status);
    });
    pi.on("tool_call", () => this.toolGuard());
    pi.on("tool_result", (event, ctx) => maskToolResult(event, ctx, this.goalActiveForCurrentRun(state.goal) ? state.goal : null));
    pi.on("turn_end", (event, ctx) => this.cancelledStartEdit(event) ?? this.turnEnd(event, ctx));
    pi.on("agent_before_settle", (event, ctx) => this.beforeSettle(event, ctx));
    pi.on("agent_settled", (event, ctx) => this.settled(ctx, event.aborted));
  }
}
