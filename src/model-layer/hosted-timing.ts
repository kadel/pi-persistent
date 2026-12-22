import { isDeepStrictEqual } from "node:util";
import { isRecord } from "../types.ts";
import { anchorDigest } from "./controls.ts";

type Item = Record<string, unknown> & { id: string; type: string };
type Anchor = Pick<Item, "id" | "type">;
type Output = { item: Item; timing: boolean };
type ExpectDeadline = "activated" | "turn_start" | "unchanged";
interface Prefix { count: number; digest: string }
interface Capture {
  prefix: Prefix;
  expect: ExpectDeadline;
  replay: ReplayItem[];
  httpStatus?: number;
  streamStarted?: boolean;
  responseId?: string;
  done: Map<number, Output>;
  output?: Output[];
}
interface ReplayItem { index: number; item: Item; replaces: boolean }

const timingTypes = new Set(["reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output"]);
const anchorTypes = new Set(["reasoning", "message", "function_call", "custom_tool_call"]);
const toolResultTypes = new Set(["function_call_output", "custom_tool_call_output"]);
const historyTypes = new Set(["reasoning", "function_call", "custom_tool_call", "item_reference",
  ...toolResultTypes, ...timingTypes]);

export class HostedReplayError extends Error {
  constructor(reason: string) {
    super(`Experimental persistent reasoning stopped: ${reason}. Start a fresh session or use /persist off.`);
  }
}

function outputItem(value: unknown): Output | undefined {
  if (!isRecord(value) || typeof value.id !== "string" || !value.id || typeof value.type !== "string") return;
  const { id, type } = value;
  const timing = timingTypes.has(type);
  if (!timing && !anchorTypes.has(type)) return;
  return { item: structuredClone({ ...value, id, type }), timing };
}

function hasEncryptedContent(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function reconcileOutput(done: Output, terminal: Output): Output | undefined {
  if (!matches(terminal.item, done.item)) return;
  if (done.timing) {
    // A timing observation can fill missing fields, but cannot revise a field already observed.
    for (const [key, value] of Object.entries(done.item)) {
      if (Object.hasOwn(terminal.item, key) && !isDeepStrictEqual(value, terminal.item[key])) return;
    }
    return { item: { ...done.item, ...terminal.item }, timing: true };
  }
  if (done.item.type === "reasoning") {
    // Pi keeps the done item as its signature and only backfills missing encrypted content.
    const blob = terminal.item.encrypted_content;
    if (!done.item.encrypted_content && hasEncryptedContent(blob)) {
      return { item: { ...done.item, encrypted_content: blob }, timing: false };
    }
    if (hasEncryptedContent(blob) && done.item.encrypted_content !== blob) return;
    return done;
  }
  return terminal;
}

function hasIncompatibleReasoningRemoval(transformations: unknown): boolean {
  // Match Pi's parser: the normal turn_boundary removal is not a replay mismatch.
  return Array.isArray(transformations) && transformations.some(item => isRecord(item) &&
    item.type === "reasoning" && item.action === "removed" && item.reason !== "turn_boundary");
}

function validTime(value: unknown): value is string {
  return typeof value === "string" && Number.isFinite(Date.parse(value));
}

function matches(item: unknown, anchor: Anchor): boolean {
  return isRecord(item) && item.id === anchor.id && item.type === anchor.type;
}

// Compare against Pi 1.10's supported Responses projections, not just the item ID.
// Allow its known lossy serialization without undoing edits from context or payload hooks.
function matchesReplay(input: Record<string, unknown>, original: Item): boolean {
  const { id, type, phase, call_id, name, namespace } = original;
  if (type === "reasoning") return isDeepStrictEqual(input, original);
  let expected;
  if (type === "message" && original.role === "assistant" && Array.isArray(original.content)) {
    const parts: string[] = [];
    for (const part of original.content) {
      if (!isRecord(part)) return false;
      const text = part.type === "output_text" ? part.text : part.type === "refusal" ? part.refusal : undefined;
      if (typeof text !== "string") return false;
      parts.push(text);
    }
    expected = { type, id, role: "assistant", status: "completed", phase: phase ?? undefined,
      content: [{ type: "output_text", text: parts.join(""), annotations: [] }] };
  } else if (type === "function_call" || type === "custom_tool_call") {
    const call = { type, id, call_id, name, namespace, status: "completed" };
    if (type === "custom_tool_call") expected = { ...call, input: original.input };
    else {
      if (typeof input.arguments !== "string" || typeof original.arguments !== "string") return false;
      try {
        if (!isDeepStrictEqual(JSON.parse(input.arguments), JSON.parse(original.arguments))) return false;
      } catch {
        return false;
      }
      expected = { ...call, arguments: input.arguments };
    }
  } else return false;
  const defined = (record: Record<string, unknown>) => Object.fromEntries(Object.entries(record).filter(([, value]) => value !== undefined));
  return isDeepStrictEqual(defined(input), defined(expected));
}

function isUser(item: unknown): boolean { return isRecord(item) && item.role === "user"; }

function deadlineInstant(value: unknown): bigint | undefined {
  if (typeof value !== "string") return;
  const iso = /^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)$/.exec(value);
  if (!iso) return;
  const ms = Date.parse(iso[1] + iso[3]);
  if (!Number.isFinite(ms)) return;
  return BigInt(ms) * 1_000_000n + BigInt((iso[2] ?? "").padEnd(9, "0"));
}

function validOutput(output: Output[]): boolean {
  const clocks = new Map<unknown, boolean>();
  for (const { item } of output) {
    if (item.type === "reasoning" && !hasEncryptedContent(item.encrypted_content)) return false;
    if (item.type === "current_time_reminder" && !validTime(item.current_time)) return false;
    if (item.type === "clock_call") {
      if (typeof item.call_id !== "string" || !item.call_id || clocks.has(item.call_id)) return false;
      clocks.set(item.call_id, false);
    } else if (item.type === "clock_call_output") {
      if (clocks.get(item.call_id) !== false || !validTime(item.output)) return false;
      clocks.set(item.call_id, true);
    }
  }
  return [...clocks.values()].every(Boolean);
}

function expectedToolResults(output: Output[]): Map<string, string> | undefined {
  const expected = new Map<string, string>();
  for (const { item } of output) {
    if (item.type !== "function_call" && item.type !== "custom_tool_call") continue;
    if (typeof item.call_id !== "string" || !item.call_id || expected.has(item.call_id)) return;
    expected.set(item.call_id, `${item.type}_output`);
  }
  return expected;
}

/** Retain original server output in memory for an append-only hosted wire prefix. */
export class HostedTiming {
  private capture?: Capture;
  private previous?: { prefix: Prefix; output: Output[]; finalAnswer: boolean };
  private replay: ReplayItem[] = [];
  private deadline?: bigint;
  private failed = false;

  private reject(reason: string): never {
    this.failed = true;
    this.capture = undefined;
    throw new HostedReplayError(reason);
  }

  prepare(input: unknown[], now: number, hasRetainedHistory: boolean): unknown[] {
    if (this.capture) this.reject("overlapping provider requests cannot be correlated");
    if (this.failed) this.reject("a previous response did not provide compatible timing and completed history");
    const previous = this.previous;
    const additions: ReplayItem[] = [];
    let expect: ExpectDeadline = "activated";
    if (!previous) {
      if (hasRetainedHistory || !input.some(isUser) || input.some(item => isRecord(item) &&
        (item.role === "assistant" || historyTypes.has(String(item.type))))) {
        this.reject("the original deadline is unavailable for retained or compacted history");
      }
    } else {
      const { count, digest } = previous.prefix;
      if (anchorDigest(input.slice(0, count)) !== digest) this.reject("the retained request prefix changed");
      let cursor = count;
      for (const { item, timing } of previous.output) {
        if (!timing) {
          const retained = input[cursor];
          if (!isRecord(retained) || !matches(retained, item)) this.reject("a provider output replay anchor is missing or out of order");
          if (!matchesReplay(retained, item)) this.reject("a provider output replay anchor was edited or cannot be verified");
        }
        additions.push({ index: cursor, item, replaces: !timing });
        if (!timing) cursor++;
      }
      const results = expectedToolResults(previous.output);
      if (!results) this.reject("the previous response has invalid or duplicate tool call IDs");
      let userAppended = false;
      for (const item of input.slice(cursor)) {
        if (!isRecord(item)) continue;
        userAppended ||= isUser(item);
        if (timingTypes.has(String(item.type))) this.reject("the appended request contains foreign hosted timing");
        if (!toolResultTypes.has(String(item.type))) continue;
        if (userAppended || typeof item.call_id !== "string" || results.get(item.call_id) !== item.type) {
          this.reject("an appended tool result does not match a previous tool call");
        }
        results.delete(item.call_id);
      }
      if (results.size) this.reject("an expected tool result is missing");
      const newTurn = previous.finalAnswer && userAppended;
      if (!newTurn && this.deadline! <= BigInt(now) * 1_000_000n) this.reject("the original server deadline expired");
      expect = newTurn ? "turn_start" : "unchanged";
    }
    const replay = [...this.replay, ...additions];
    const ids = new Map<unknown, number>();
    for (const item of input) if (isRecord(item)) ids.set(item.id, (ids.get(item.id) ?? 0) + 1);
    for (const { item, replaces } of replay) {
      if ((ids.get(item.id) ?? 0) !== Number(replaces)) this.reject("the replay would duplicate a server item ID");
      if (!replaces) ids.set(item.id, 1);
    }
    this.capture = { prefix: { count: input.length, digest: anchorDigest(input) }, expect, replay, done: new Map() };
    if (!replay.length) return input;
    const result: unknown[] = [];
    let cursor = 0;
    for (const { index, item, replaces } of replay) {
      while (cursor < index) result.push(input[cursor++]);
      // Later payload handlers must not be able to mutate the retained originals.
      result.push(structuredClone(item));
      if (replaces) cursor++;
    }
    while (cursor < input.length) result.push(input[cursor++]);
    return result;
  }

  response(status: number): void {
    const c = this.capture;
    if (!c) return;
    if (c.streamStarted) this.failed = true;
    c.httpStatus = status;
    c.streamStarted = status >= 200 && status < 300;
  }

  observe(data: unknown): void {
    const c = this.capture;
    if (!c || this.failed) return;
    if (!c.streamStarted || !isRecord(data)) {
      this.failed = true;
      return;
    }
    const response = isRecord(data.response) ? data.response : undefined;
    if (data.response_id !== undefined && c.responseId && data.response_id !== c.responseId) return;
    if (data.type === "response.created") {
      if (c.responseId || typeof response?.id !== "string" || !response.id) this.failed = true;
      else c.responseId = response.id;
    } else if (!c.responseId) {
      return;
    } else if (data.type === "response.output_item.done") {
      const item = outputItem(data.item);
      const index = data.output_index;
      if (c.output || !item || typeof index !== "number" || !Number.isSafeInteger(index) || index < 0 || c.done.has(index)) {
        this.failed = true;
      } else c.done.set(index, item);
    } else if (data.type === "response.completed") {
      if (c.output || response?.id !== c.responseId || response.status !== "completed" || !Array.isArray(response.output) ||
        hasIncompatibleReasoningRemoval(response.input_transformations)) {
        this.failed = true;
        return;
      }
      // Some servers supply timing only in the terminal array, others in item.done.
      // When item.done exposes additional indexes, merge by position, never by item order of arrival.
      const items = new Map(c.done);
      for (const [index, value] of response.output.entries()) {
        const terminal = outputItem(value);
        const done = items.get(index);
        const item = done && terminal ? reconcileOutput(done, terminal) : terminal;
        if (!item) {
          this.failed = true;
          return;
        }
        items.set(index, item);
      }
      c.output = Array.from({ length: items.size }, (_, index) => items.get(index)!).filter(Boolean);
      if (c.output.length !== items.size) this.failed = true;
    } else if (["response.incomplete", "response.failed", "error"].includes(String(data.type))) {
      this.failed = true;
    }
  }

  finish(responseId: string | undefined, stopReason: string,
    transport?: { provider: string; errorMessage?: string }): boolean {
    const c = this.capture;
    this.capture = undefined;
    if (!c) return true;
    const status = c.httpStatus;
    const provider = transport?.provider === "openai" ? "OpenAI" : transport?.provider;
    // Pi can retry internally before message_end. A delay capped before the next attempt
    // wraps the SDK error without a provider prefix, but the SDK message still starts with its HTTP status.
    if (!this.failed && !c.streamStarted && responseId === undefined && stopReason === "error" &&
      status !== undefined && Number.isInteger(status) && status >= 300 && status <= 599) {
      const error = transport?.errorMessage ?? "";
      const cappedStatus = /^Server requested [1-9]\d*s retry delay \(max: [1-9]\d*s\)\. (\d{3}) /.exec(error)?.[1];
      if (error.startsWith(`${provider} API error (${status}): `) || cappedStatus === String(status)) return true;
    }
    const output = c.output;
    if (this.failed || !output?.some(item => !item.timing) || responseId !== c.responseId ||
      (stopReason !== "stop" && stopReason !== "toolUse")) {
      this.failed = true;
      return false;
    }
    const deadlines = output.map(({ item }) => item).filter(item => item.type === "reasoning_deadline");
    const deadline = deadlineInstant(deadlines[0]?.deadline);
    if (!validOutput(output) || new Set(output.map(({ item }) => item.id)).size !== output.length ||
      (c.expect === "unchanged" ? deadlines.length !== 0 : deadlines.length !== 1 ||
        deadlines[0].reason !== c.expect || deadline === undefined ||
        (this.deadline !== undefined && deadline <= this.deadline))) {
      this.failed = true;
      return false;
    }
    if (deadline !== undefined) this.deadline = deadline;
    this.replay = c.replay;
    this.previous = { prefix: c.prefix, output, finalAnswer: stopReason === "stop" };
    return true;
  }
}
