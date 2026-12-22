import type { ExtensionAPI, ExtensionCommandContext, ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { WireAdapter } from "../model-layer/wire.ts";
import type { SessionState } from "../state/store.ts";
import type { GoalEventKind, GoalState } from "../types.ts";

export type PursuitKind = "active" | "resumed" | "continuation";
export interface PendingCreate { generation: number; controller: AbortController; superseded: boolean }

/** The part of the goal loop used by slash commands and tools. */
export interface LoopHost {
  readonly pi: Pick<ExtensionAPI, "getFlag" | "getCommands" | "sendUserMessage" | "on" | "registerCommand" | "registerFlag" |
    "registerShortcut" | "registerTool" | "setModel"> & Partial<Pick<ExtensionAPI, "getSettings" | "registerVirtualModel">>;
  readonly state: Pick<SessionState, "cancelPending" | "clear" | "create" | "data" | "forceWaveNextTurn" |
    "goal" | "goalGeneration" | "persistent" | "resume" | "setPersistent" | "transition">;
  readonly wire: Pick<WireAdapter, "allOpenAI" | "ledger" | "resetHosted">;
  pendingCreate?: PendingCreate;
  waitForQuotaIdle?: () => Promise<void> | undefined;
  warnOverrideMismatch(ctx: ExtensionContext, model?: Model<Api>): boolean;
  refreshStatusBar(ctx: ExtensionContext, model?: Model<Api>): void;
  recordPendingBlock(goal: GoalState, reason: string): void;
  clearPendingBlock(): void;
  cancelPendingCreate(): boolean;
  ownsCurrentOrPendingRun(goalId: string): boolean;
  stopActiveRun(ctx: ExtensionContext, goalId: string): boolean;
  claimActiveRun(goalId: string): void;
  dispatchPursuit(ctx: ExtensionContext | ExtensionCommandContext, kind: PursuitKind, goal: GoalState): void;
  persist(ctx: ExtensionContext, sync?: "on-dispatch"): void;
  send(kind: GoalEventKind, goal: GoalState, triggerTurn: boolean): void;
  operation<T>(run: (signal: AbortSignal) => Promise<T>, native?: AbortSignal): Promise<T | undefined>;
}
