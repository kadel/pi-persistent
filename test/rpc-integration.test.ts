import assert from "node:assert/strict";
import { execFile, execFileSync, spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { once } from "node:events";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { getSupportedThinkingLevels, type Api, type Model } from "@earendil-works/pi-ai";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import { CONTRACT_ANCHOR_TYPE, EVENT_TYPE, isRecord, STATE_TYPE, type PersistedSnapshot } from "../src/types.ts";
import { isValidContractAnchor } from "../src/state/store.ts";

const cli = fileURLToPath(new URL("./bundle/cli.js", import.meta.resolve("@earendil-works/pi-coding-agent")));
// Use the CLI's own semver dependency, not a runtime dependency of the extension.
const gte: (version: string, minimum: string) => boolean = createRequire(cli)("semver/functions/gte");
const candidate = ["--no-extensions", "-e", path.resolve("extensions/pi-persistent/index.ts")];
const physical = "gpt-6.3-astra";
const virtual = physical + "-persistent";
type ToolPlan = { name: "bash" | "read" | "codemode" | "create_goal" | "update_goal"; input: Json };
type OutputPlan = "text" | ToolPlan | ToolPlan[];
type HostedPlan = "hosted-read" | "hosted-answer" | "hosted-result" | "hosted-next" | "hosted-missing" |
  "hosted-multi" | "hosted-removal" | "hosted-missing-blob";
type Plan = OutputPlan | HostedPlan | "hold" | "reject" | "other-error" | "complete" | "read" | "read-log" | "quota" |
  "quota-long-delay" | "unavailable" | "disconnect" | "truncated" | "too-large";
type Json = Record<string, unknown>;
interface Body {
  model: string;
  input: Json[];
  tools?: Json[];
  reasoning?: Json;
  include?: string[];
}

function lastOutput(request: Body): string {
  const output = request.input.filter(item => item.type === "function_call_output").at(-1)?.output;
  return typeof output === "string" ? output : "";
}

function bash(command: string): ToolPlan {
  return { name: "bash", input: { command } };
}

function responseItems(plan: OutputPlan, number: number) {
  if (plan === "text") return [{ type: "message", id: `msg_${number}`, role: "assistant", status: "completed",
    content: [{ type: "output_text", text: "Local result", annotations: [] }] }];
  return (Array.isArray(plan) ? plan : [plan]).map((call, index) => ({
    type: "function_call", name: call.name, id: `fc_${number}_${index}`, call_id: `call_${number}_${index}`,
    status: "completed", arguments: JSON.stringify(call.input),
  }));
}

function streamResult(response: ServerResponse, plan: OutputPlan, number: number, prefix: Json[] = [],
  transformations?: Json[]) {
  const items = responseItems(plan, number);
  if (prefix.length && "arguments" in items[0]) items[0].arguments = '{ "path": "evidence.txt" }';
  const output = [...prefix, ...items];
  const result = {
    id: `resp_${number}`, model: physical, status: "completed", output, input_transformations: transformations,
    usage: { input_tokens: 11, output_tokens: 5, total_tokens: 16, output_tokens_details: { reasoning_tokens: 2 } },
  };
  const events = [
    { type: "response.created", response: { id: result.id } },
    ...output.flatMap((item, output_index) => item.type === "reasoning_deadline" ? [] :
      [{ type: "response.output_item.done", output_index, item }]),
    { type: "response.completed", response: result },
  ];
  response.writeHead(200, { "content-type": "text/event-stream" });
  for (const event of events) response.write(`data: ${JSON.stringify(event)}\n\n`);
  response.end("data: [DONE]\n\n");
}

/** Only the provider is simulated. Pi itself assembles and serializes every request. */
class LocalResponses {
  requests: Body[] = [];
  plans: Plan[] = [];
  private held?: ServerResponse;
  readonly server = createServer((req, res) => this.accept(req, res));

  private accept(req: IncomingMessage, res: ServerResponse) {
    if (req.url !== "/v1/responses") {
      res.writeHead(404).end();
      return;
    }
    let body = "";
    req.setEncoding("utf8");
    req.on("data", data => { body += data; });
    req.on("end", () => {
      this.requests.push(JSON.parse(body));
      this.respond(res, this.plans.shift());
    });
  }

  private respond(res: ServerResponse, plan?: Plan) {
    if (plan === "hold") {
      this.held = res;
      return;
    }
    if (plan === "truncated") {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.end('data: {"type":"response.created","response":{"id":"resp_interrupted"}}\n\n');
      return;
    }
    if (plan === "disconnect") {
      res.destroy();
      return;
    }
    if (plan === "quota" || plan === "quota-long-delay" || plan === "unavailable") {
      const quota = plan !== "unavailable";
      const code = quota ? "rate_limit" : "subscription_sharing_user_unavailable";
      res.writeHead(quota ? 429 : 503, { "content-type": "application/json",
        ...(plan === "quota-long-delay" ? { "retry-after": "120" } : {}) });
      res.end(JSON.stringify({ error: { code, message: quota ? "Rate limit exceeded" : code } }));
      return;
    }
    if (plan === "too-large") {
      res.writeHead(413, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { type: "invalid_request_error", code: "request_too_large", message: "Request too large" } }));
      return;
    }
    this.respondToTurn(res, plan);
  }

  private respondToTurn(res: ServerResponse, plan?: Plan) {
    const n = this.requests.length;
    if (plan === "read-log") {
      const log = /Full log at (.+) …/.exec(lastOutput(this.requests[n - 1]));
      return streamResult(res, { name: "read", input: { path: log?.[1] ?? "missing-log" } }, n);
    }
    const read: ToolPlan = { name: "read", input: { path: "evidence.txt" } };
    if (plan === "read") return streamResult(res, read, n);
    if (plan === "hosted-read" || plan === "hosted-answer" || plan === "hosted-next" ||
      plan === "hosted-result" || plan === "hosted-missing" || plan === "hosted-multi" ||
      plan === "hosted-removal" || plan === "hosted-missing-blob") {
      const timing: Json[] = [{ type: "current_time_reminder", id: `ctr_${n}`, current_time: "2099-01-01T00:00:00Z" }];
      if (plan === "hosted-read" || plan === "hosted-answer" || plan === "hosted-next" ||
        plan === "hosted-multi" || plan === "hosted-missing-blob") {
        timing.unshift({ type: "reasoning_deadline", id: `rd_${n}`,
          deadline: plan === "hosted-next" ? "2099-01-02T00:05:00Z" : "2099-01-02T00:00:00Z",
          reason: plan === "hosted-next" ? "turn_start" : "activated" });
      }
      if (plan === "hosted-read") timing.push(
        { type: "clock_call", id: `cc_${n}`, call_id: `clock_${n}` },
        { type: "clock_call_output", id: `cco_${n}`, call_id: `clock_${n}`, output: "2099-01-01T00:01:00Z" });
      if (plan === "hosted-read" || plan === "hosted-multi" || plan === "hosted-missing-blob") {
        timing.push({ type: "reasoning", id: `rs_${n}`, summary: [{ type: "summary_text", text: "Read the fixture." }],
          ...(plan !== "hosted-missing-blob" ? { encrypted_content: "opaque-local-fixture" } : {}) });
      }
      const transformations = plan === "hosted-removal" ?
        [{ type: "reasoning", action: "removed", reason: "prefix_mismatch", id: "rs_1" }] : undefined;
      const output = plan === "hosted-result" || plan === "hosted-answer" ? "text" :
        plan === "hosted-multi" ? [read, read] : read;
      return streamResult(res, output, n, timing, transformations);
    }
    if (plan === "complete") return streamResult(res, { name: "update_goal", input: { status: "complete" } }, n);
    if (plan === "text" || typeof plan === "object") return streamResult(res, plan, n);
    const value = plan === "reject" ? "disabled" : "medium";
    const error = { code: "invalid_value", param: "reasoning.effort",
      message: `Invalid value: '${value}' for reasoning.effort` };
    res.writeHead(400, { "content-type": "application/json" });
    res.end(JSON.stringify({ error }));
  }

  release() {
    assert.ok(this.held);
    streamResult(this.held, "text", this.requests.length);
    this.held = undefined;
  }

  async start() {
    this.server.listen(0, "127.0.0.1");
    await once(this.server, "listening");
    const address = this.server.address();
    assert.ok(address && typeof address === "object");
    return `http://127.0.0.1:${address.port}/v1`;
  }

  close() {
    this.server.close();
    this.server.closeAllConnections();
  }
}

class Rpc {
  readonly events: Json[] = [];
  stderr = "";
  private expectedErrors = new Set<Json>();
  private buffer = "";
  private seq = 0;
  private child: ChildProcessWithoutNullStreams;
  private closed = false;

  constructor(readonly cwd: string, private env: NodeJS.ProcessEnv, readonly local: LocalResponses,
    private options: { args: string[]; sessionFile?: string; approveFixtureSettings?: boolean }) {
    this.child = this.launch();
  }

  private launch() {
    const { args, sessionFile, approveFixtureSettings } = this.options;
    const session = sessionFile ? ["--session", sessionFile] : ["--no-session"];
    const trust = approveFixtureSettings ? "--approve" : "--no-approve";
    const child = spawn(process.execPath, [cli, ...args, "--mode", "rpc", "--offline", ...session, trust,
      "--provider", "openai", "--model", physical, "--thinking", "high"], { cwd: this.cwd, env: this.env });
    child.stdout.setEncoding("utf8").on("data", text => this.read(text));
    child.stderr.setEncoding("utf8").on("data", text => { this.stderr += text; });
    child.once("close", () => { this.closed = true; });
    child.on("error", e => { this.stderr += e.message; });
    return child;
  }

  async restart() {
    assert.ok(this.options.sessionFile);
    await this.close();
    this.checkClean();
    this.closed = false;
    this.buffer = "";
    this.events.length = 0;
    this.child = this.launch();
  }

  persistedEntries(): Json[] {
    const { sessionFile } = this.options;
    assert.ok(sessionFile);
    return readFileSync(sessionFile, "utf8").trim().split("\n").map(line => {
      const entry: unknown = JSON.parse(line);
      assert.ok(isRecord(entry));
      return entry;
    });
  }

  async sessionId() {
    const { sessionFile, sessionId } = await this.call("get_state");
    assert.equal(sessionFile, this.options.sessionFile);
    assert.ok(typeof sessionId === "string" && sessionId.length > 0);
    return sessionId;
  }

  get notices() {
    return this.events.filter(e => e.method === "notify").map(e => String(e.message));
  }

  private read(text: string) {
    this.buffer += text;
    const records = this.buffer.split("\n");
    this.buffer = records.pop()!;
    for (const record of records) {
      if (record.trim()) this.events.push(JSON.parse(record));
    }
  }

  async until(predicate: () => boolean, label: string, timeout = 45_000) {
    const end = Date.now() + timeout;
    while (!predicate()) {
      if (this.closed || Date.now() >= end) {
        const last = this.events.slice(-12).map(e => e.type);
        throw new Error(`Pi did not reach ${label}. Recent events ${last}. ${this.stderr.slice(-1000)}`);
      }
      await delay(10);
    }
  }

  async call(type: string, fields: Json = {}): Promise<Json> {
    const id = String(++this.seq);
    this.child.stdin.write(JSON.stringify({ id, type, ...fields }) + "\n");
    const response = () => this.events.find(e => e.type === "response" && e.id === id);
    await this.until(() => !!response(), type);
    const record = response()!;
    assert.equal(record.success, true, String(record.error ?? type));
    return isRecord(record.data) ? record.data : {};
  }

  async command(message: string): Promise<void> {
    const result = await this.call("prompt", { message });
    assert.equal(result.disposition, "handled", message);
  }

  get settlements() { return this.events.filter(e => e.type === "agent_settled"); }

  get starts() {
    // RPC unsubscribes before teardown; observe starts even after stdout events stop.
    return readFileSync(path.join(path.dirname(this.cwd), "starts"), "utf8").trim().split("\n");
  }

  async entries() {
    const { entries } = await this.call("get_entries");
    assert.ok(Array.isArray(entries));
    return entries.filter(isRecord);
  }

  async waitForBarrier(name: string) {
    await this.until(() => this.events.some(e => e.method === "notify" && e.message === `${name} held`), name);
  }

  releaseBarrier(name: string) {
    writeFileSync(path.join(this.cwd, `release-${name}`), "ok");
  }

  get state(): PersistedSnapshot {
    const entry = this.events.map(e => e.entry).filter(isRecord)
      .filter(e => e.type === "custom" && e.customType === STATE_TYPE).at(-1);
    assert.ok(entry);
    return entry.data as PersistedSnapshot;
  }

  async run(message: string, plans: Plan[]) {
    const first = this.local.requests.length;
    const settled = this.settlements.length;
    this.local.plans.push(...plans);
    await this.call("prompt", { message });
    await this.until(() => this.settlements.length > settled, "settlement");
    assert.equal(this.settlements.length, settled + 1);
    assert.deepEqual(this.local.plans, []);
    return this.local.requests.slice(first);
  }

  async close(signal?: "SIGTERM" | "SIGHUP") {
    if (this.closed) return;
    if (signal) assert.ok(this.child.kill(signal));
    else this.child.stdin.end();
    try {
      await this.until(() => this.closed, "orderly shutdown", 15_000);
    } finally {
      if (!this.closed) this.child.kill("SIGKILL");
    }
    assert.equal(this.child.exitCode, signal === "SIGTERM" ? 143 : signal === "SIGHUP" ? 129 : 0);
  }

  expectError(message: RegExp) {
    const event = this.events.find(e => e.notifyType === "error" && message.test(String(e.message)));
    assert.ok(event, `expected error notification matching ${message}`);
    this.expectedErrors.add(event);
  }

  checkClean() {
    assert.equal(this.stderr.trim(), "");
    const issues = this.events.filter(e => e.type === "extension_error" || e.method === "confirm" ||
      (e.notifyType === "error" && !this.expectedErrors.has(e)));
    assert.deepEqual(issues, []);
  }
}

function sandbox() {
  const root = mkdtempSync(path.join(os.tmpdir(), "pi-rpc-"));
  const profile = path.join(root, "profile");
  const cwd = path.join(root, "workspace");
  for (const dir of [profile, cwd]) mkdirSync(dir);
  const env = { HOME: root, PATH: process.env.PATH, TMPDIR: root,
    PI_CODING_AGENT_DIR: profile, PI_OFFLINE: "1", NO_COLOR: "1" };
  const run = (...args: string[]) => promisify(execFile)(process.execPath, [cli, ...args], { env, cwd, timeout: 45000 });
  return { root, profile, cwd, env, run };
}

function jsoncProviders(openai: Json, codex = openai) {
  return `\uFEFF{ // Pi accepts JSONC
    "providers": {
      "openai": ${JSON.stringify(openai)},
      "openai-codex": ${JSON.stringify(codex)},
    },
  }`;
}

function assertCatalog(stdout: string, provider: string, expected: readonly [string, string, string]) {
  const rows = stdout.trim().split("\n").map(line => line.trim().split(/\s+/));
  for (const name of [physical, virtual]) {
    const matching = rows.filter(row => row[0] === provider && row[1] === name);
    assert.equal(matching.length, 1, stdout);
    const [, , window, max, , image] = matching[0];
    assert.deepEqual([window, max, image], expected, stdout);
  }
}

test("Pi >= 1.10.0 --list-models matches physical and virtual limits before session_start", async t => {
  const { root, profile, run } = sandbox();
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const version = await run("--version");
  assert.ok(gte(version.stdout.trim(), "1.10.0"), `Expected Pi >= 1.10.0, got ${version.stdout.trim()}`);
  assert.equal(version.stderr, "");
  const base = { baseUrl: "http://127.0.0.1:1/v1", apiKey: "local-only" };
  const custom = { id: physical, contextWindow: 1000000 };
  for (const [config, context, output, images] of [
    [{}, "272K", "128K", "yes"],
    [{ modelOverrides: { [physical]: { contextWindow: 1000000 } } }, "1M", "128K", "yes"],
    [{ models: [custom] }, "1M", "16.4K", "no"],
    [{ models: [{ ...custom, type: "text" }] }, "1M", "16.4K", "no"],
    [{ models: [{ ...custom, maxTokens: 99999 }, custom], modelOverrides: { [physical]: { maxTokens: 128000 } } },
      "1M", "128K", "no"],
  ] as const) {
    writeFileSync(path.join(profile, "models.json"), jsoncProviders({ ...base, ...config }));
    const { stdout, stderr } = await run("--offline", ...candidate, "--list-models", "astra");
    assert.equal(stderr, "");
    for (const provider of ["openai", "openai-codex"]) assertCatalog(stdout, provider, [context, output, images]);
  }
});

test("Pi --list-models rejects an invalid sibling model and shows stock limits on both rows before session_start", async t => {
  const { root, profile, run } = sandbox();
  t.after(() => rmSync(root, { recursive: true, force: true }));
  // Keep offline test auth separate: Pi discards the entire malformed models file.
  writeFileSync(path.join(profile, "auth.json"), JSON.stringify({ openai: { type: "api_key", key: "local-only" } }));
  writeFileSync(path.join(profile, "models.json"), JSON.stringify({ providers: {
    openai: { models: [{ id: physical, contextWindow: 1000000 }, {}] },
  } }));
  const { stdout, stderr } = await run("--offline", ...candidate, "--list-models", "astra");
  assert.match(stderr, /Invalid models\.json schema:[\s\S]*providers\.openai\.models\.1\.id/);
  assert.doesNotMatch(stderr, /extension error|failed to load/i);
  assertCatalog(stdout, "openai", ["272K", "128K", "yes"]);
});

type Observer = "start" | "settled" | "context" | "lifecycle" | "persistence" | "hud" | "retry" | "steer" |
  "passive" | "passive-settled" | "strip" | "review-steer" | "review-followUp" | "force-warm" | "rewrite-model" | "thinking-off" | "redact-hosted" |
  "omit-store" | "add-conversation" | "add-previous-response" | "append-foreign-timing" | "replace-tool-result" | "provider-retry";

function observer(root: string, point: Observer) {
  const file = path.join(root, "observer.ts");
  // A second real extension: no Pi internals patched, and all wait points are bounded.
  writeFileSync(file, `
    import { appendFileSync, existsSync } from "node:fs";
    import { setTimeout as delay } from "node:timers/promises";
import { getSupportedThinkingLevels, type Api, type Model } from "@earendil-works/pi-ai";
    export default function (pi) {
      const point = ${JSON.stringify(point)};
      const barrier = point === "passive-settled" ? "settled" : point;
      async function hold(name, ctx) {
        const release = "release-" + name;
        if (barrier !== name || existsSync(release)) return;
        ctx.ui.notify(name + " held", "info");
        const until = Date.now() + 10000;
        while (!existsSync(release) && Date.now() < until) await delay(10);
        if (!existsSync(release)) throw new Error("unreleased barrier: " + name);
      }
      pi.on("before_agent_start", (event, ctx) => {
        const custom = event.messageType === "custom" && event.message.customType === "pi-persistent-event";
        const kind = custom ? event.message.details.kind : event.messageType;
        appendFileSync(${JSON.stringify(path.join(root, "starts"))}, kind + "\\n");
        if (custom) return hold("start", ctx);
      });
      pi.on("context", (_event, ctx) => hold("context", ctx));
      pi.on("agent_settled", (_event, ctx) => hold("settled", ctx));
      if (point === "force-warm") {
        pi.on("cache_warming_decision", () => ({ action: "warm" }));
        pi.on("before_agent_start", (_event, ctx) => ctx.ui.notify("merged warming setting: " + pi.getSettings().cacheWarming, "info"));
      }
      if (point === "redact-hosted") pi.on("context", ({ messages }) => ({ messages: messages.map(message =>
        message.role === "assistant" ? { ...message, content: message.content.map(block =>
          block.type === "text" ? { ...block, text: "redacted by context hook" } : block) } : message) }));
      if (point === "rewrite-model") pi.on("before_provider_request", ({ payload }) => ({ ...payload, model: "wrong-model" }));
      if (point === "omit-store") pi.on("before_provider_request", ({ payload: { store, ...rest } }) => rest);
      if (point === "add-conversation") pi.on("before_provider_request", ({ payload }) => ({ ...payload, conversation: "conv_foreign" }));
      if (point === "add-previous-response") pi.on("before_provider_request", ({ payload }) => ({ ...payload, previous_response_id: "resp_foreign" }));
      if (point === "append-foreign-timing" || point === "replace-tool-result") pi.on("before_provider_request", ({ payload }) => {
        if (!payload.input.some(item => item.type === "function_call_output")) return;
        const input = point === "append-foreign-timing"
          ? [...payload.input, { type: "reasoning_deadline", id: "rd_foreign", deadline: "2099-01-03T00:00:00Z", reason: "activated" }]
          : payload.input.map(item => item.type === "function_call_output" ? { ...item, call_id: "call_foreign" } : item);
        return { ...payload, input };
      });
      if (point === "hud") {
        pi.registerVirtualModel({ provider: "openai", id: "foreign-router", name: "Test router", contextWindow: 1000000,
          route: (_, ctx) => ({ model: ctx.modelRegistry.find("openai", "routed-small"), thinkingLevel: "off" }) });
      }
      if (point === "retry") {
        pi.on("agent_before_settle", (event, ctx) => ctx.ui.notify("before settle: " + event.outcome, "info"));
      }
      if (point.startsWith("review-")) {
        const deliverAs = point.slice("review-".length);
        let queued = false;
        pi.on("agent_before_settle", (event, ctx) => {
          if (queued) return;
          queued = true;
          pi.sendMessage({ customType: "review", content: "Create report", display: false }, { triggerTurn: true, deliverAs });
          if (!event.entries.length && !ctx.hasPendingMessages()) ctx.ui.notify("review queued before goal settlement", "info");
        });
      }
      if (point === "passive" || point === "passive-settled") {
        pi.on("agent_end", () => {
          pi.sendMessage({ customType: "note", content: "passive note", display: false }, { triggerTurn: false });
        });
        pi.on("agent_before_settle", (event, ctx) => {
          const note = event.context.pendingMessages.some(m => m.role === "custom" && m.customType === "note");
          if (note && !ctx.hasPendingMessages()) ctx.ui.notify("passive note pending", "info");
        });
      }
      if (point === "steer") {
        pi.registerCommand("ext-steer", { handler: async (content, ctx) => {
          pi.sendMessage({ customType: "ext-steer", content, display: false }, { deliverAs: "steer" });
          ctx.ui.notify("user queue: " + ctx.hasPendingMessages(), "info");
        } });
      }
      if (point === "strip") {
        pi.on("tool_result", (event, ctx) => {
          if (event.toolName !== "read") return;
          pi.setActiveTools(pi.getActiveTools().filter(name => name !== "update_goal"));
          if (!pi.getActiveTools().includes("update_goal")) ctx.ui.notify("update_goal stripped", "info");
        });
      }
      if (point === "context" || point === "persistence") {
        pi.registerCommand("reload", { handler: async (_, ctx) => { await ctx.reload(); } });
        pi.registerCommand("restore-branch", { handler: async (id, ctx) => { await ctx.navigateTree(id); } });
        pi.on("session_start", (event, ctx) => ctx.ui.notify("started: " + event.reason, "info"));
        pi.on("session_tree", (_event, ctx) => ctx.ui.notify("branch restored", "info"));
      }
    }
  `);
  return file;
}

function extensionArgs(root: string, point?: Observer | "codemode") {
  if (!point || point === "codemode") return candidate;
  const companion = ["-e", observer(root, point)];
  const first = point.startsWith("review-") || ["rewrite-model", "omit-store", "add-conversation", "add-previous-response",
    "append-foreign-timing", "replace-tool-result"].includes(point);
  return first ? [...companion, ...candidate] : [...candidate, ...companion];
}

function directOptions(root: string, baseUrl: string, extra?: Observer | "codemode") {
  const profile = path.join(root, "profile");
  const base = { baseUrl, apiKey: "local-only" };
  const small = extra === "hud" ? [{ id: "routed-small", api: "openai-responses", contextWindow: 128000 }] : undefined;
  writeFileSync(path.join(profile, "models.json"), jsoncProviders(
    { ...base, models: small, modelOverrides: { [physical]: { contextWindow: 1000000,
      ...(extra === "thinking-off" ? { thinkingLevelMap: { off: "none" } } : {}),
    } } },
    { ...base, models: [{ id: physical, type: "text", contextWindow: 1000000 }] },
  ));
  const retry = extra === "provider-retry" ? { enabled: true, provider: { maxRetries: 1 } } : { enabled: extra === "retry" };
  const settings: Json = { retry, cacheWarming: extra === "force-warm" ? "streaming" : "off" };
  if (extra === "force-warm") {
    // A merged project setting must not masquerade as disabling Pi's global warmer.
    const project = path.join(root, "workspace", ".pi");
    mkdirSync(project);
    writeFileSync(path.join(project, "settings.json"), JSON.stringify({ cacheWarming: "off" }));
  }
  if (extra === "persistence") settings.compaction = { keepRecentTokens: 100 };
  if (extra === "hud") settings.compaction = { reserveTokens: 0, modelOverrides: {
    [`openai/${physical}`]: { reserveTokens: 200000 }, [`openai/${virtual}`]: { reserveTokens: 400000 },
  } };
  writeFileSync(path.join(profile, "settings.json"), JSON.stringify(settings));
  const sessionFile = extra === "persistence" ? path.join(root, "session.jsonl") : undefined;
  return { args: extensionArgs(root, extra), sessionFile, approveFixtureSettings: extra === "force-warm" };
}

async function fixture(t: TestContext, direct = false, extra?: Observer | "codemode") {
  const { root, profile, cwd, env, run } = sandbox();
  const local = new LocalResponses();
  let rpc: Rpc | undefined;
  t.after(async () => {
    try {
      await rpc?.close();
      rpc?.checkClean();
    } finally {
      local.close();
      rmSync(root, { recursive: true, force: true });
    }
  });
  const baseUrl = await local.start();
  if (direct) {
    rpc = new Rpc(cwd, env, local, directOptions(root, baseUrl, extra));
    return rpc;
  }
  const models = [{ id: physical, reasoning: true, contextWindow: 128000,
    compat: { supportsMidConvoEffort: true, supportsMidConvoSystemMessages: true } }];
  const provider = { api: "openai-responses", apiKey: "local-only", baseUrl, models };
  writeFileSync(path.join(profile, "models.json"), JSON.stringify({ providers: {
    openai: provider, "openai-codex": { ...provider, api: "openai-codex-responses" },
  } }));
  writeFileSync(path.join(profile, "settings.json"), JSON.stringify({ retry: { enabled: false }, cacheWarming: "off" }));
  // Exercise the distribution without local node_modules or a developer profile.
  const pkg = path.join(root, "package");
  mkdirSync(pkg);
  for (const name of ["package.json", "extensions", "src", "skills"]) {
    cpSync(path.resolve(name), path.join(pkg, name), { recursive: true });
  }
  const installed = await run("install", pkg);
  assert.equal(installed.stderr.trim(), "");
  rpc = new Rpc(cwd, env, local, { args: extra === "codemode" ? ["--tools", "+codemode"] : [] });
  return rpc;
}

test("explicit Pi RPC candidate exposes Turn-0 limits and starts a goal with automatic context and no turn trigger", async t => {
  const rpc = await fixture(t, true);
  const { models } = await rpc.call("get_available_models");
  assert.ok(Array.isArray(models));
  for (const [provider, maxTokens, input] of [
    ["openai-codex", 16384, ["text"]], ["openai", 128000, ["text", "image"]],
  ] as const) {
    const pair: Json[] = models.filter(m => m.provider === provider && (m.id === physical || m.id === virtual));
    assert.equal(pair.length, 2);
    for (const m of pair) assert.deepEqual([m.contextWindow, m.maxTokens, m.input], [1000000, maxTokens, input]);
    const selected = await rpc.call("set_model", { provider, modelId: virtual });
    assert.equal(selected.api, "pi-virtual");
    const state = await rpc.call("get_state");
    assert.deepEqual(state.model, selected);
    assert.equal(selected.contextWindow, 1000000);
    const stats = await rpc.call("get_session_stats");
    assert.equal(stats.assistantMessages, 0);
    assert.ok(isRecord(stats.contextUsage));
    assert.equal(stats.contextUsage.contextWindow, 1000000);
    assert.equal(rpc.local.requests.length, 0);
  }
  rpc.local.plans.push("hold");
  await rpc.command("/goal check defaults");
  await rpc.until(() => rpc.local.requests.length === 1, "local request before first response");
  assert.equal(rpc.state.goal?.maxTurnsPerWave, 0);
  assert.equal(rpc.state.goal?.waveContextPct, "auto");
  assert.equal(rpc.state.goal?.totalTurns, 0);
  assert.deepEqual(rpc.state.goal?.recentMaskedLogs, []);
  await rpc.call("abort");
  rpc.checkClean();
});

test("RPC status distinguishes Turn-0 catalog and actual routed limits, and warns once per Astra mismatch", async t => {
  const rpc = await fixture(t, true, "hud");
  await rpc.call("set_model", { provider: "openai", modelId: "foreign-router" });
  await rpc.command("/goal status");
  assert.match(rpc.notices.at(-1)!, /^No goal is set.*\nContext .*\/1M \(catalog\) · Pi compact >1M \(catalog\)/);
  assert.equal(rpc.local.requests.length, 0);
  const [routed] = await rpc.run("/goal --verify 'touch done' route test", ["text"]);
  assert.equal(routed.model, "routed-small");
  for (const command of ["/goal status", "/persist status"]) {
    await rpc.command(command);
    const message = rpc.notices.at(-1)!;
    assert.match(message, /\/128K \(catalog 1M; router-dependent\) · Wave >=108\.8K \(auto, observed\) · Pi compact >128K \(observed\)/);
    assert.doesNotMatch(message, /Wave >=850K|Pi compact >1M/);
  }
  await rpc.call("set_model", { provider: "openai", modelId: virtual });
  for (const command of ["/persist status", "/goal status", "/persist status", "/goal status"]) {
    await rpc.command(command);
    const status = rpc.notices.at(-1)!;
    assert.match(status, command.startsWith("/goal") ? /^Goal complete.*\nWave / : /^Persistent on.*\nWire .*\nDeadline .*\nLedger /);
    assert.match(status, /Context .*1M.* · Wave >=510K \(auto\) · Pi compact >600K/);
  }
  const warnings = rpc.events.filter(e => e.notifyType === "warning" && String(e.message).includes("compaction.modelOverrides"));
  assert.equal(warnings.length, 1);
  assert.ok(String(warnings[0].message).includes(`"openai/${virtual}": { "reserveTokens": 200000 }`));
  assert.equal(rpc.local.requests.length, 1);
});

function inputText(item: Json): string {
  if (typeof item.content === "string") return item.content;
  if (!Array.isArray(item.content)) return "";
  return item.content.filter(isRecord).map(block => String(block.text ?? "")).join("");
}

async function compactActiveGoal(rpc: Rpc) {
  const id = await rpc.sessionId();
  await rpc.run("earlier user history " + "background ".repeat(150), ["text"]);
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "retained evidence");
  await rpc.run("/goal --no-progress 1 --verify false inspect evidence", ["read", "text"]);
  assert.equal(rpc.state.goal?.status, "blocked");
  const baseline = rpc.state.goal?.initialWorkspaceFp;
  assert.ok(typeof baseline === "string");
  // Navigate to the real active turn_end snapshot just before settlement. This
  // pauses the goal without editing JSONL or faking hooks.
  const active = (await rpc.entries()).filter(e => e.customType === STATE_TYPE && isRecord(e.data) &&
    isRecord(e.data.goal) && e.data.goal.status === "active" && e.data.goal.totalTurns === 2).at(-1);
  assert.ok(active && typeof active.id === "string");
  await rpc.command(`/restore-branch ${active.id}`);
  assert.ok(rpc.notices.some(message => message.startsWith("Goal paused after restore")));
  await rpc.command("/goal status");
  assert.match(rpc.notices.at(-1)!, /^Goal paused/);
  rpc.local.plans.push("text");
  const result = await rpc.call("compact");
  assert.match(String(result.summary), /Local result/);
  assert.match(JSON.stringify(rpc.local.requests.at(-1)?.input), /earlier user history/);
  assert.equal(rpc.state.goal?.status, "paused");
  assert.equal(rpc.state.goal?.initialWorkspaceFp, baseline);
  const records = rpc.persistedEntries();
  assert.equal(records[0].id, id);
  const compaction = records.find(e => e.type === "compaction");
  assert.ok(compaction && compaction.fromHook !== true && compaction.summary === result.summary);
  const anchors = records.filter(e => e.type === "custom" && e.customType === CONTRACT_ANCHOR_TYPE);
  assert.equal(anchors.length, 1);
  const { data } = anchors[0];
  assert.ok(isValidContractAnchor(data));
  assert.equal(data.goalId, rpc.state.goal?.id);
  assert.equal(data.compactionId, compaction.id);
  // The activity index belongs to the frozen anchor, not the resume trigger.
  assert.match(data.content, /"recentTools":\[\{"tool":"read".*"status":"ok"/);
  return { id, frozen: data.content, baseline };
}

function assertFrozenPayload(body: Body, frozen: string, trigger: string) {
  const texts = body.input.map(inputText);
  assert.equal(texts.filter(text => text === frozen).length, 1);
  assert.equal(texts.filter(text => text.includes('"recentTools"')).length, 1);
  const summary = texts.findIndex(text => text.includes("compacted into the following summary"));
  const retained = body.input.findIndex((item, i) => i > summary && item.role === "assistant" && texts[i] === "Local result");
  const anchor = texts.indexOf(frozen);
  assert.ok(summary >= 0 && retained > summary && anchor > retained);
  assert.ok(texts.indexOf(trigger) > anchor);
}

for (const mode of ["reload", "paused restart", "active restart"]) {
  test(`RPC native compact restores exactly one frozen contract after ${mode}`, async t => {
    const rpc = await fixture(t, true, "persistence");
    const { id, frozen, baseline } = await compactActiveGoal(rpc);
    if (mode === "reload") {
      await rpc.command("/reload");
      assert.ok(rpc.notices.includes("started: reload"));
    } else if (mode === "paused restart") {
      await rpc.restart();
    } else {
      rpc.local.plans.push("hold");
      const before = rpc.local.requests.length;
      const started = await rpc.call("prompt", { message: "unrelated busy prompt" });
      assert.equal(started.disposition, "started");
      await rpc.until(() => rpc.local.requests.length === before + 1, "held unrelated request");
      await rpc.command("/goal resume");
      assert.equal(rpc.state.goal?.status, "active");
      await rpc.close("SIGTERM");
      await rpc.restart();
      assert.equal(await rpc.sessionId(), id);
      assert.ok(rpc.notices.some(message => message.startsWith("Goal paused after restore")), JSON.stringify(rpc.notices));
    }
    assert.equal(await rpc.sessionId(), id);
    await rpc.command("/goal status");
    assert.match(rpc.notices.at(-1)!, /^Goal paused/);
    const user = "continue with the same objective";
    const casual = await rpc.run(user, ["text"]);
    assert.equal(casual.length, 1);
    const casualPayload = JSON.stringify(casual[0]);
    assert.ok(casualPayload.includes(user));
    assert.equal(casualPayload.includes(frozen), false);
    assert.doesNotMatch(casualPayload, /"recentTools"/);
    await rpc.command("/goal status");
    assert.match(rpc.notices.at(-1)!, /^Goal paused/);
    const requests = await rpc.run("/goal resume", ["text"]);
    assert.equal(requests.length, 1);
    const resume = rpc.persistedEntries().filter(e => e.customType === EVENT_TYPE &&
      isRecord(e.details) && e.details.kind === "resumed").at(-1);
    assert.ok(typeof resume?.content === "string" && !resume.content.includes('"recentTools"'));
    assertFrozenPayload(requests[0], frozen, String(resume?.content));
    assert.equal(rpc.state.goal?.status, "blocked");
    assert.equal(rpc.state.goal?.initialWorkspaceFp, baseline);
  });
}

test("installed Pi RPC package loads cleanly, exposes both virtual models and dispatches commands without confirm", async t => {
  const rpc = await fixture(t);
  const { commands } = await rpc.call("get_commands");
  assert.ok(Array.isArray(commands));
  for (const name of ["persist", "goal", "skill:goal-writer"]) assert.equal(commands.filter(c => c.name === name).length, 1);
  const { models } = await rpc.call("get_available_models");
  assert.ok(Array.isArray(models));
  const aliases = models.filter(m => m.id === virtual && m.api === "pi-virtual").map(m => m.provider);
  assert.deepEqual(aliases.sort(), ["openai", "openai-codex"]);
  await rpc.call("set_model", { provider: "openai", modelId: virtual });
  assert.equal(rpc.state.persistent.origin, "manual");
  await rpc.command("/persist off");
  const state = await rpc.call("get_state");
  assert.ok(isRecord(state.model));
  assert.equal(state.model.id, physical);
  assert.equal(rpc.state.persistent.enabled, false);
  await rpc.command("/persist on");
  await rpc.command("/persist status");
  assert.equal(rpc.state.persistent.enabled, true);
  rpc.local.plans.push("hold");
  await rpc.command("/goal original");
  await rpc.until(() => rpc.local.requests.length === 1, "streaming request");
  await rpc.command("/goal accidental");
  assert.ok(rpc.events.some(e => e.method === "notify" && String(e.message).includes("--replace")));
  assert.equal(rpc.state.goal?.objective, "original");
  assert.equal(rpc.state.goal?.status, "active");
  await rpc.call("abort");
  assert.equal(rpc.settlements.length, 1);
  assert.equal(rpc.settlements[0].aborted, true);
  assert.equal(rpc.state.goal?.status, "paused");
  assert.equal(rpc.local.requests.length, 1);
  const requests = await rpc.run("/goal --replace --verify 'touch updated' updated", ["text"]);
  assert.equal(requests.length, 1);
  assert.equal(rpc.state.goal?.objective, "updated");
  assert.equal(rpc.state.goal?.status, "complete");
  await rpc.command("/goal clear");
  assert.equal(rpc.state.goal, null);
  assert.equal(rpc.state.persistent.origin, "manual");
  rpc.checkClean();
});

test("Pi RPC /persist on emits pi-persistent setStatus retaining Persistent", async t => {
  const rpc = await fixture(t);
  await rpc.command("/persist on");
  const updates = rpc.events.filter(event => event.type === "extension_ui_request" && event.method === "setStatus" &&
    event.statusKey === "pi-persistent");
  assert.ok(updates.length > 0, JSON.stringify(rpc.events.slice(-12)));
  assert.ok(updates.some(event => event.statusText === "Persistent"), JSON.stringify(updates));
  rpc.checkClean();
});

test("Pi RPC sends a single experimental replacement on HTTP 400 and keeps continuations in one settlement", async t => {
  const rpc = await fixture(t);
  await rpc.command("/persist on");
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "hosted synthetic evidence");
  const requests = await rpc.run("run the local check", ["reject", "hosted-read", "hosted-result"]);
  assert.equal(requests.length, 3);
  const [initial, retry, continuation] = requests;
  assert.equal(continuation.input.find(item => item.type === "reasoning_deadline")?.id, "rd_2");
  assert.match(lastOutput(continuation), /hosted synthetic evidence/);
  assert.ok(initial.input.some(item => item.type === "configuration_update" && isRecord(item.reasoning) &&
    item.reasoning.effort === "disabled"));
  assert.ok(initial.input.some(item => item.role === "developer" && String(item.content).includes("<persistent_mode>")));
  assert.equal(retry.input.filter(item => item.role === "user").length, 1);
  assert.equal(retry.input.some(item => item.type === "configuration_update"), false);
  assert.equal(retry.reasoning?.effort, undefined);
  assert.deepEqual(retry.reasoning?.experimental, { persistent: { deadline: "24h" } });
  assert.equal(retry.tools?.filter(tool => tool.type === "clock").length, 1);
  assert.equal(rpc.state.persistent.fallbackWireMode, "experimental");
  const edits = rpc.events.filter(e => isRecord(e.entry) && e.entry.type === "context_edit");
  assert.equal(edits.length, 1);
  const messages = await rpc.call("get_messages");
  assert.doesNotMatch(JSON.stringify(messages), /<persistent_mode>/);
  await rpc.command("/persist off");
  await rpc.command("/persist wire auto");
  const historical = await rpc.run("/goal --persistent --verify true does not reactivate in retained history", ["reject"]);
  assert.equal(historical.length, 1);
  rpc.expectError(/original deadline is unavailable/);
});

test("Pi RPC thinking off still requests encrypted reasoning and replays the original hosted output", async t => {
  const rpc = await fixture(t, true, "thinking-off");
  await rpc.call("set_thinking_level", { level: "off" });
  assert.equal((await rpc.call("get_state")).thinkingLevel, "off");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "hosted synthetic evidence");
  const [first, afterRead] = await rpc.run("read the fixture", ["hosted-read", "hosted-result"]);
  const deadlines = (body: Body) => body.input.filter(item => item.type === "reasoning_deadline");
  assert.deepEqual(deadlines(first), []);
  const [activated] = deadlines(afterRead);
  assert.deepEqual(activated, { type: "reasoning_deadline", id: "rd_1", reason: "activated", deadline: "2099-01-02T00:00:00Z" });
  assert.deepEqual(afterRead.input.slice(afterRead.input.indexOf(activated)).map(item => item.type),
    ["reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output", "reasoning", "function_call", "function_call_output"]);
  assert.deepEqual(afterRead.input.find(item => item.type === "reasoning"), {
    type: "reasoning", id: "rs_1", summary: [{ type: "summary_text", text: "Read the fixture." }], encrypted_content: "opaque-local-fixture",
  });
  assert.match(lastOutput(afterRead), /hosted synthetic evidence/);
  // Pi executes the parsed JSON object but sends the provider's original argument string on replay.
  assert.equal(afterRead.input.find(item => item.type === "function_call")?.arguments, '{ "path": "evidence.txt" }');
  const [second, secondAfterRead] = await rpc.run("read it again", ["hosted-next", "hosted-result"]);
  assert.deepEqual(deadlines(second), [activated]);
  assert.deepEqual(deadlines(secondAfterRead), [activated,
    { type: "reasoning_deadline", id: "rd_3", reason: "turn_start", deadline: "2099-01-02T00:05:00Z" }]);
  for (const body of rpc.local.requests) {
    assert.deepEqual(body.reasoning?.experimental, { persistent: { deadline: "24h" } });
    assert.deepEqual(body.include, ["reasoning.encrypted_content"]);
    assert.equal(body.tools?.filter(tool => tool.type === "clock").length, 1);
    assert.ok(body.input.every(item => item.type !== "configuration_update"));
  }
  rpc.checkClean();
});

test("Pi RPC denies hosted admission when a live disk edit masks the loaded global warming mode", async t => {
  const rpc = await fixture(t, true, "force-warm");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  const root = path.dirname(rpc.cwd);
  // The running Pi still has streaming warmed globally and off merged from the project.
  // Rewriting global settings on disk and removing the mask cannot change that loaded state.
  writeFileSync(path.join(root, "profile", "settings.json"), JSON.stringify({ cacheWarming: "off" }));
  rmSync(path.join(rpc.cwd, ".pi", "settings.json"));
  assert.equal((await rpc.run("hosted request", [])).length, 0);
  rpc.expectError(/cacheWarming.*off.*global settings.json/);
  assert.ok(rpc.notices.includes("merged warming setting: off"), JSON.stringify(rpc.notices));
  assert.equal(rpc.settlements.at(-1)?.aborted, true);
  await rpc.command("/persist off");
  assert.equal((await rpc.run("ordinary request", ["text"])).length, 1);
  assert.equal(rpc.settlements.at(-1)?.aborted, false);
});

test("Pi RPC cannot undo a context hook's same-ID assistant redaction on hosted replay", async t => {
  const rpc = await fixture(t, true, "redact-hosted");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  assert.equal((await rpc.run("start a hosted turn", ["hosted-answer"])).length, 1);
  assert.equal((await rpc.run("continue after redaction", [])).length, 0);
  rpc.expectError(/replay anchor was edited/);
  assert.equal(rpc.settlements.at(-1)?.aborted, true);
});

test("Pi RPC sends no hosted request when an earlier hook changed the payload model", async t => {
  const rpc = await fixture(t, true, "rewrite-model");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  assert.equal((await rpc.run("hosted request", [])).length, 0);
  rpc.expectError(/not a matching stateless Responses request/);
  await rpc.command("/persist off");
  const [ordinary] = await rpc.run("ordinary request", ["text"]);
  assert.equal(ordinary.model, "wrong-model");
});

for (const hook of ["omit-store", "add-conversation", "add-previous-response"] as const) {
  test(`Pi RPC rejects ${hook} only for hosted stateless admission`, async t => {
    const rpc = await fixture(t, true, hook);
    await rpc.command("/persist on");
    await rpc.command("/persist wire experimental");
    assert.equal((await rpc.run("hosted request", [])).length, 0);
    rpc.expectError(/not a matching stateless Responses request/);
    assert.equal(rpc.settlements.at(-1)?.aborted, true);
    await rpc.command("/persist off");
    assert.equal((await rpc.run("ordinary request", ["text"])).length, 1);
  });
}

for (const [hook, error] of [["append-foreign-timing", /foreign hosted timing/],
  ["replace-tool-result", /does not match a previous tool call/]] as const) {
  test(`Pi RPC rejects ${hook} in a hosted tool continuation`, async t => {
    const rpc = await fixture(t, true, hook);
    await rpc.command("/persist on");
    await rpc.command("/persist wire experimental");
    writeFileSync(path.join(rpc.cwd, "evidence.txt"), "hosted synthetic evidence");
    assert.equal((await rpc.run("read the fixture", ["hosted-read"])).length, 1);
    rpc.expectError(error);
    assert.equal(rpc.settlements.at(-1)?.aborted, true);
  });
}

for (const [plan, attempts] of [["hosted-missing-blob", ["hosted-missing-blob"]],
  ["hosted-removal", ["hosted-read", "hosted-removal"]]] as const) {
  test(`Pi RPC rejects reasoning history after ${plan}`, async t => {
    const rpc = await fixture(t, true);
    await rpc.command("/persist on");
    await rpc.command("/persist wire experimental");
    writeFileSync(path.join(rpc.cwd, "evidence.txt"), "hosted synthetic evidence");
    assert.equal((await rpc.run("read the fixture", [...attempts])).length, attempts.length);
    rpc.expectError(/did not provide compatible timing/);
    assert.equal(rpc.settlements.at(-1)?.aborted, true);
  });
}

test("Pi RPC sends no tool continuation when the server omitted the deadline", async t => {
  const rpc = await fixture(t, true);
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "hosted synthetic evidence");
  assert.equal((await rpc.run("read the fixture", ["hosted-missing"])).length, 1);
  rpc.expectError(/did not provide compatible timing/);
  assert.ok(rpc.settlements.at(-1)?.aborted);
});

test("Pi RPC sends no experimental continuation after session reload", async t => {
  const rpc = await fixture(t, true, "persistence");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "hosted synthetic evidence");
  assert.equal((await rpc.run("read the fixture", ["hosted-read", "hosted-result"])).length, 2);
  await rpc.restart();
  assert.equal((await rpc.run("continue with the retained history", [])).length, 0);
  rpc.expectError(/original deadline is unavailable/);
  assert.ok(rpc.settlements.at(-1)?.aborted);
});

test("Pi RPC auto fallback preserves goal verification and settles natural attempts", async t => {
  const rpc = await fixture(t);
  const goal = await rpc.run("/goal --persistent --verify 'touch checked' check", ["reject", "hosted-answer"]);
  assert.equal(goal.length, 2);
  assert.equal(rpc.state.goal?.status, "complete");
  assert.equal(rpc.state.persistent.enabled, false);
  await rpc.command("/persist wire auto");
  const noRetry = await rpc.run("/goal --persistent --verify true bad", ["other-error"]);
  assert.equal(noRetry.length, 1);
  assert.equal(rpc.state.goal?.status, "blocked");
  await rpc.command("/goal clear");
  const natural = await rpc.run("/goal --max-turns 1 --no-progress 2 --verify false retry", ["text", "text"]);
  assert.equal(natural.length, 2);
  assert.equal(rpc.state.goal?.status, "blocked");
  assert.equal(rpc.state.goal?.currentWave, 2);
  assert.equal(rpc.state.goal?.totalTurns, 2);
  assert.equal(rpc.settlements.length, 3);
  assert.match(JSON.stringify(natural[1].input), /Goal handoff for wave 2/);
  rpc.checkClean();
});

test("raw RPC abort reaches update_goal's native signal and reaps its verification group", async t => {
  const rpc = await fixture(t);
  const pidFile = path.join(rpc.cwd, "verifier");
  rpc.local.plans.push("complete");
  await rpc.command("/goal --verify 'echo $$ > verifier; sleep 30' check");
  await rpc.until(() => existsSync(pidFile) && readFileSync(pidFile, "utf8").includes("\n"), "update_goal verification");
  const pid = Number(readFileSync(pidFile, "utf8"));
  assert.ok(pid > 1);
  await rpc.call("abort");
  assert.throws(() => process.kill(-pid, 0), { code: "ESRCH" });
  assert.equal(rpc.settlements.length, 1);
  assert.equal(rpc.state.goal?.status, "paused");
  assert.equal(rpc.local.requests.length, 1);
  rpc.checkClean();
});

test("RPC stdin EOF cancels natural-yield verification before Pi waits for idle", async t => {
  const rpc = await fixture(t);
  const pidFile = path.join(rpc.cwd, "verifier");
  rpc.local.plans.push("text");
  await rpc.command("/goal --verify 'trap \"\" TERM; echo $$ > verifier; sleep 10' check");
  await rpc.until(() => existsSync(pidFile) && readFileSync(pidFile, "utf8").includes("\n"), "natural verification");
  const pid = Number(readFileSync(pidFile, "utf8"));
  assert.ok(pid > 1);
  const start = performance.now();
  await rpc.close();
  assert.throws(() => process.kill(-pid, 0), { code: "ESRCH" });
  assert.ok(performance.now() - start < 4000, "EOF must interrupt even a TERM-resistant verifier");
  assert.equal(rpc.local.requests.length, 1);
});

function goalTools(body: Body) {
  // Stock Astra declares tools inside input; the local catalog fixture uses top-level tools.
  const additional = body.input.flatMap(item =>
    item.type === "additional_tools" && Array.isArray(item.tools) ? item.tools.filter(isRecord) : []);
  const tools = [...(body.tools ?? []), ...additional];
  return tools.map(tool => String(tool.name)).filter(name => name.endsWith("_goal")).sort();
}

test("Pi RPC makes no extra budgeted request and later allows ordinary tools", async t => {
  const rpc = await fixture(t);
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "first observation");
  const limited = await rpc.run("/goal --tokens 16 inspect", ["read"]);
  assert.equal(limited.length, 1);
  assert.deepEqual(goalTools(limited[0]), ["create_goal", "get_goal", "update_goal"]);
  assert.equal(rpc.state.goal?.status, "budget_limited");
  assert.equal(rpc.state.goal?.totalTurns, 1);
  assert.equal(rpc.state.goal?.tokensUsed, 16);
  assert.equal(rpc.settlements[0].aborted, true);
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "unrelated observation");
  const ordinary = await rpc.run("check evidence.txt", ["read", "text"]);
  assert.equal(ordinary.length, 2);
  assert.deepEqual(goalTools(ordinary[0]), ["create_goal"]);
  assert.match(JSON.stringify(ordinary[1].input), /unrelated observation/);
  assert.equal(rpc.state.goal?.tokensUsed, 16);
  assert.equal(rpc.state.goal?.totalTurns, 1);
  assert.equal(rpc.settlements.length, 2);
});

test("an owned virtual RPC model uses its physical route through the bounded retry", async t => {
  const rpc = await fixture(t);
  await rpc.call("set_model", { provider: "openai", modelId: virtual });
  const requests = await rpc.run("test virtual routing", ["reject", "hosted-answer"]);
  assert.deepEqual(requests.map(body => body.model), [physical, physical]);
  assert.ok(requests[0].input.some(item => item.type === "configuration_update"));
  assert.equal(requests[1].tools?.filter(item => item.type === "clock").length, 1);
  assert.equal(rpc.state.persistent.fallbackWireMode, "experimental");
  assert.equal(rpc.state.persistent.origin, "manual");
  await rpc.command("/persist off");
  const [ordinary] = await rpc.run("back to ordinary reasoning", ["text"]);
  assert.equal(ordinary.model, physical);
  assert.ok(!ordinary.tools?.some(tool => tool.type === "clock"));
  assert.equal(ordinary.input.filter(item => String(item.content).includes("Persistent mode is off")).length, 1);
});

test("RPC 429 settles, retries from idle, and respects pause during the next wait", async t => {
  const rpc = await fixture(t);
  const rateLimited = await rpc.run("/goal --quota-backoff 1s --verify 'touch done' first", ["quota"]);
  assert.equal(rateLimited.length, 1);
  assert.equal(rpc.state.goal?.status, "usage_limited");
  assert.equal(rpc.state.goal?.quotaWaits, 1);
  rpc.local.plans.push("text");
  await rpc.until(() => rpc.settlements.length === 2, "scheduled idle retry", 15_000);
  assert.equal(rpc.local.requests.length, 2);
  assert.equal(rpc.state.goal?.status, "complete");
  assert.equal(rpc.state.goal?.nextRetryAt, null);

  await rpc.run("/goal --quota-backoff 2s --verify true second", ["quota"]);
  assert.equal(rpc.state.goal?.status, "usage_limited");
  await rpc.command("/goal pause");
  assert.equal(rpc.state.goal?.status, "paused");
  assert.equal(rpc.state.goal?.nextRetryAt, null);
  await delay(2100);
  assert.equal(rpc.local.requests.length, 3);
  assert.equal(rpc.settlements.length, 3);
});

test("RPC disabled native retry recovers from HTTP 503 and HTTP 200 premature SSE termination via idle backoff", async t => {
  const rpc = await fixture(t, true, "lifecycle");
  for (const failure of ["unavailable", "truncated"] as const) {
    const before = rpc.settlements.length;
    const count = rpc.local.requests.length;
    const requests = await rpc.run(`/goal --quota-waits 1 --quota-backoff 1s --verify 'touch ${failure}' recover`, [failure]);
    assert.equal(requests.length, 1);
    assert.equal(rpc.state.goal?.status, "usage_limited");
    assert.equal(rpc.state.goal?.quotaWaits, 1);
    const errors = rpc.events.filter(e => e.type === "message_end" && isRecord(e.message) && e.message.stopReason === "error");
    const error = errors.at(-1)?.message;
    assert.ok(isRecord(error));
    const expected = failure === "unavailable" ? /subscription_sharing_user_unavailable/ : /stream ended before a terminal response event/i;
    assert.match(String(error.errorMessage), expected);
    rpc.local.plans.push("text");
    await rpc.until(() => rpc.settlements.length === before + 2, `idle recovery: ${failure}`, 15000);
    assert.equal(rpc.local.requests.length, count + 2);
    assert.equal(rpc.state.goal?.status, "complete");
    assert.equal(rpc.state.goal?.nextRetryAt, null);
    assert.equal(rpc.state.goal?.quotaWaits, 1);
    assert.ok(existsSync(path.join(rpc.cwd, failure)));
  }
  assert.deepEqual(rpc.starts, ["active", "resumed", "active", "resumed"]);
  assert.equal(rpc.events.some(e => e.type === "auto_retry_start"), false);
});

test("RPC Pi finishes its default native retry before settlement without competing extension retries", async t => {
  const rpc = await fixture(t, true, "retry");
  const requests = await rpc.run("/goal --quota-backoff 1s --verify 'touch done' recover", ["unavailable", "truncated", "text"]);
  assert.equal(requests.length, 3);
  const lifecycle = rpc.events.flatMap(e => {
    if (e.type === "auto_retry_start" || e.type === "auto_retry_end" || e.type === "agent_settled") return [e.type];
    if (e.method === "notify" && String(e.message).startsWith("before settle:")) return [String(e.message)];
    return [];
  });
  assert.deepEqual(lifecycle, ["auto_retry_start", "auto_retry_start", "auto_retry_end", "before settle: completed", "agent_settled"]);
  const retries = rpc.events.filter(e => e.type === "auto_retry_start");
  assert.match(String(retries[0].errorMessage), /subscription_sharing_user_unavailable/);
  assert.match(String(retries[1].errorMessage), /stream ended before a terminal response event/i);
  assert.equal(rpc.events.find(e => e.type === "auto_retry_end")?.success, true);
  assert.deepEqual(rpc.starts, ["active"]);
  assert.equal(rpc.state.goal?.status, "complete");
  assert.equal(rpc.state.goal?.quotaWaits, 0);
  assert.equal(rpc.state.goal?.nextRetryAt, null);
  assert.ok(!(await rpc.entries()).some(e => e.customType === STATE_TYPE && JSON.stringify(e.data).includes("usage_limited")));
});

test("Pi RPC natively retries pre-stream HTTP 503 at hosted activation and tool continuation", async t => {
  const rpc = await fixture(t, true, "retry");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "hosted synthetic evidence");
  const requests = await rpc.run("read the fixture twice", ["unavailable", "hosted-multi", "unavailable", "hosted-result"]);
  assert.equal(requests.length, 4);
  const [activation, retriedActivation, continuation, retriedContinuation] = requests;
  assert.deepEqual(retriedActivation, activation);
  assert.deepEqual(retriedContinuation, continuation);
  assert.deepEqual(continuation.input.filter(item => item.type === "reasoning_deadline").map(item => item.id), ["rd_2"]);
  const calls = continuation.input.filter(item => item.type === "function_call");
  const results = continuation.input.filter(item => item.type === "function_call_output");
  assert.equal(calls.length, 2);
  assert.deepEqual(results.map(item => item.call_id), calls.map(item => item.call_id));
  assert.equal(rpc.events.filter(event => event.type === "auto_retry_start").length, 2);
  assert.equal(rpc.events.filter(event => event.type === "auto_retry_end").at(-1)?.success, true);
  assert.equal(rpc.settlements.length, 1);
  assert.equal(rpc.settlements[0].aborted, false);
});

test("Pi RPC retries hosted activation outside the provider after a 429 retry-delay cap", { timeout: 15000 }, async t => {
  const rpc = await fixture(t, true, "provider-retry");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  const requests = await rpc.run("start a hosted turn", ["quota-long-delay", "hosted-answer"]);
  assert.equal(requests.length, 2);
  assert.deepEqual(requests[1], requests[0]);
  const retries = rpc.events.filter(event => event.type === "auto_retry_start");
  assert.equal(retries.length, 1);
  assert.equal(retries[0].errorMessage, "Server requested 120s retry delay (max: 60s). 429 Rate limit exceeded");
  assert.equal(rpc.events.find(event => event.type === "auto_retry_end")?.success, true);
  assert.equal(rpc.settlements[0].aborted, false);
});

test("Pi RPC fails closed after a hosted provider retry disconnects without an HTTP response", async t => {
  const rpc = await fixture(t, true, "provider-retry");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  const requests = await rpc.run("start a hosted turn", ["unavailable", "disconnect"]);
  assert.equal(requests.length, 2);
  assert.deepEqual(requests[1], requests[0]);
  const retries = rpc.events.filter(event => event.type === "auto_retry_start");
  assert.equal(retries.length, 1);
  assert.match(String(retries[0].errorMessage), /connection error/i);
  rpc.expectError(/did not provide compatible timing/);
  assert.equal(rpc.settlements[0].aborted, true);
});

test("Pi RPC does not retry a hosted continuation on the wire after partial SSE", async t => {
  const rpc = await fixture(t, true, "retry");
  await rpc.command("/persist on");
  await rpc.command("/persist wire experimental");
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "hosted synthetic evidence");
  assert.equal((await rpc.run("read the fixture", ["hosted-read", "truncated"])).length, 2);
  assert.equal(rpc.events.filter(event => event.type === "auto_retry_start").length, 1);
  rpc.expectError(/did not provide compatible timing/);
  assert.equal(rpc.settlements.at(-1)?.aborted, true);
});

const blockPlan: ToolPlan = { name: "update_goal", input: { status: "blocked", reason: "Missing dataset permission" } };

test("RPC blocked update stops without verification and a one-turn cap still allows final-wave completion", async t => {
  const rpc = await fixture(t, true);
  const blocked = await rpc.run("/goal --verify 'touch checked' task", [blockPlan, "text"]);
  assert.equal(blocked.length, 2);
  assert.match(lastOutput(blocked[1]), /Blocker recorded/);
  assert.equal(rpc.state.goal?.status, "blocked");
  assert.equal(rpc.state.goal?.blocker, blockPlan.input.reason);
  assert.equal(existsSync(path.join(rpc.cwd, "checked")), false);
  const complete = await rpc.run("/goal --replace --waves 1 --wave-turns 1 finish", ["complete", "text"]);
  assert.equal(complete.length, 2);
  assert.match(lastOutput(complete[1]), /Completion requested/);
  assert.doesNotMatch(JSON.stringify(complete[1].input), /Goal handoff for wave/);
  assert.equal(rpc.state.goal?.status, "complete");
  assert.equal(rpc.state.goal?.currentWave, 1);
  assert.equal(rpc.state.goal?.totalTurns, 2);
  assert.equal((await rpc.entries()).some(e => e.type === "compaction"), false);
});

for (const delivery of ["steer", "followUp"] as const) {
  test(`RPC earlier agent_before_settle ${delivery} reaches the next request before goal verification`, async t => {
    const rpc = await fixture(t, true, `review-${delivery}`);
    const requests = await rpc.run("/goal --no-progress 1 --deliverable report task",
      ["text", bash("printf done > report"), "text"]);
    assert.ok(rpc.notices.includes("review queued before goal settlement"));
    assert.equal(requests.length, 3);
    assert.equal(requests[1].input.filter(item => inputText(item) === "Create report").length, 1);
    for (const request of requests) {
      assert.deepEqual(goalTools(request), ["create_goal", "get_goal", "update_goal"]);
      assert.doesNotMatch(JSON.stringify(request.input), /Goal blocked|tools are no longer available|Still unavailable:/i);
    }
    const entries = await rpc.entries();
    assert.ok(!entries.some(e => e.customType === STATE_TYPE && isRecord(e.data) && isRecord(e.data.goal) &&
      (e.data.goal.status === "blocked" || e.data.goal.lastVerifyStatus === "fail")));
    assert.equal(readFileSync(path.join(rpc.cwd, "report"), "utf8"), "done");
    assert.equal(rpc.state.goal?.status, "complete");
    assert.equal(rpc.state.goal?.totalContinuations, 0);
  });
}

for (const timing of ["during", "after"]) {
  test(`RPC passive verification waits for downstream agent_settled: pause ${timing} the barrier`, async t => {
    const rpc = await fixture(t, true, "passive-settled");
    const started = path.join(rpc.cwd, "started");
    rpc.local.plans.push("text");
    await rpc.command("/goal --verify 'touch started; sleep 2; touch done' task");
    await rpc.waitForBarrier("settled");
    assert.ok(rpc.notices.includes("passive note pending"));
    const queued = timing === "during" ? rpc.command("/goal pause") : undefined;
    // Fence the queued command, then let the zero-delay timer fire while Pi reports idle.
    assert.equal((await rpc.call("get_state")).isStreaming, false);
    await delay(250);
    assert.equal(rpc.settlements.length, 0);
    const premature = existsSync(started);
    rpc.releaseBarrier("settled");
    if (queued) await queued;
    else {
      await rpc.until(() => existsSync(started), "verifier after downstream release");
      await rpc.command("/goal pause");
    }
    assert.equal(premature, false, "verification began while agent_settled was held");
    assert.equal(rpc.state.goal?.status, "paused");
    await delay(2100);
    assert.equal(existsSync(started), timing === "after");
    assert.equal(existsSync(path.join(rpc.cwd, "done")), false);
    assert.equal(rpc.state.goal?.status, "paused");
    assert.equal(rpc.state.goal?.lastVerifyStatus, null);
    assert.equal(rpc.local.requests.length, 1);
    rpc.checkClean();
  });
}

test("RPC /goal pause promptly interrupts a slow verifier after a passive note", async t => {
  const rpc = await fixture(t, true, "passive");
  rpc.local.plans.push("text");
  await rpc.command("/goal --verify 'touch started; sleep 10; touch done' task");
  await rpc.until(() => existsSync(path.join(rpc.cwd, "started")), "passive verifier started");
  const start = performance.now();
  await rpc.command("/goal pause");
  const elapsed = performance.now() - start;
  t.diagnostic(`Passive verifier pause: ${elapsed.toFixed(1)} ms`);
  assert.ok(elapsed < 3000, `pause took ${elapsed} ms`);
  assert.equal(rpc.state.goal?.status, "paused");
  await delay(10_100 - elapsed); // Even a detached verifier would have reached `touch done` by now.
  assert.equal(existsSync(path.join(rpc.cwd, "done")), false);
  assert.equal(rpc.state.goal?.status, "paused");
  assert.equal(rpc.state.goal?.lastVerifyStatus, null);
  assert.equal(rpc.local.requests.length, 1);
  rpc.checkClean();
});

test("RPC repeating passive notes on text-only turns rotate once and enforce max_waves", async t => {
  const rpc = await fixture(t, true, "passive");
  rpc.local.plans.push(...Array<Plan>(6).fill("text"));
  await rpc.command("/goal --waves 2 --wave-turns 1 --no-progress 5 task");
  await rpc.until(() => rpc.state.goal?.status !== "active", "terminal wave budget");
  assert.equal(rpc.state.goal?.currentWave, 2);
  assert.equal(rpc.state.goal?.status, "budget_limited");
  assert.equal(rpc.state.goal?.budgetExceededReason, "max_waves");
  assert.equal(rpc.local.requests.length, 3);
  assert.equal(rpc.notices.filter(note => note === "passive note pending").length, 2);
  const waves = (await rpc.entries()).filter(entry => entry.type === "compaction");
  assert.equal(waves.length, 1);
  assert.match(String(waves[0].summary), /Goal handoff for wave 2/);
  assert.match(JSON.stringify(rpc.local.requests[2].input), /Goal handoff for wave 2/);
});

test("RPC passive agent_end note does not strand an active goal before verification", async t => {
  const rpc = await fixture(t, true, "passive");
  const requests = await rpc.run("/goal --verify 'touch checked' task", ["text"]);
  await rpc.until(() => rpc.state.goal?.status === "complete", "passive verification result");
  assert.ok(rpc.notices.includes("passive note pending"));
  assert.equal(requests.length, 1);
  assert.equal(rpc.state.goal?.status, "complete");
  assert.ok(existsSync(path.join(rpc.cwd, "checked")));
  const notes = (await rpc.entries()).filter(entry => entry.type === "custom_message" && entry.customType === "note");
  assert.deepEqual(notes.map(entry => entry.content), ["passive note"]);
});

test("RPC passive note resumes a failed verification once via agent_settled", async t => {
  const rpc = await fixture(t, true, "passive");
  rpc.local.plans.push("text", "text");
  await rpc.command("/goal --verify 'if test -f first; then touch checked; else touch first; exit 1; fi' task");
  await rpc.until(() => rpc.settlements.length === 2, "continuation after passive settlement");
  const firstEnd = rpc.events.indexOf(rpc.settlements[0]);
  const secondEnd = rpc.events.indexOf(rpc.settlements[1]);
  const first = rpc.events.slice(firstEnd + 1, secondEnd).map(e => e.entry).filter(isRecord)
    .find(e => e.customType === STATE_TYPE)?.data;
  assert.ok(isRecord(first) && isRecord(first.goal));
  assert.equal(first.goal.lastVerifyStatus, "fail");
  assert.equal(first.goal.status, "active");
  assert.equal(first.goal.totalContinuations, 1);
  assert.equal(first.goal.totalTurns, 1);
  await rpc.until(() => rpc.state.goal?.status === "complete", "second passive verification result");
  assert.deepEqual(rpc.starts, ["active", "continuation"]);
  assert.equal(rpc.local.requests.length, 2);
  assert.ok(rpc.local.requests[1].input.some(item => inputText(item) === "passive note"));
  assert.equal(rpc.state.goal?.status, "complete");
  assert.equal(rpc.state.goal?.lastVerifyStatus, "pass");
  assert.ok(existsSync(path.join(rpc.cwd, "checked")));
});

test("RPC passive note preserves a valid update_goal blocker without running verification", async t => {
  const rpc = await fixture(t, true, "passive");
  const requests = await rpc.run("/goal --verify 'touch checked' task", [blockPlan, "text"]);
  await rpc.until(() => rpc.state.goal?.status === "blocked", "passive blocker settlement");
  assert.ok(rpc.notices.includes("passive note pending"));
  assert.equal(requests.length, 2);
  assert.match(lastOutput(requests[1]), /Blocker recorded/);
  assert.equal(rpc.state.goal?.status, "blocked");
  assert.equal(rpc.state.goal?.blocker, blockPlan.input.reason);
  assert.equal(existsSync(path.join(rpc.cwd, "checked")), false);
});

for (const source of ["user", "extension"]) {
  test(`RPC mid-bash ${source} steering supersedes a later blocker in the same tool batch`, async t => {
    const rpc = await fixture(t, true, "steer");
    const slow = bash("touch running; n=0; while [ ! -f release-bash ] && [ $n -lt 500 ]; do sleep 0.02; n=$((n+1)); done; test -f release-bash");
    rpc.local.plans.push([slow, blockPlan], "text");
    await rpc.command("/goal --verify 'touch checked' process data");
    await rpc.until(() => existsSync(path.join(rpc.cwd, "running")), "slow bash running");
    const marker = `permission granted by ${source}`;
    if (source === "user") assert.equal((await rpc.call("steer", { message: marker })).disposition, "queued");
    else {
      await rpc.command(`/ext-steer ${marker}`);
      assert.ok(rpc.notices.includes("user queue: false"));
    }
    assert.equal(toolEnds(rpc, "bash").length, 0);
    assert.equal(toolEnds(rpc, "update_goal").length, 0);
    rpc.releaseBarrier("bash");
    await rpc.until(() => rpc.settlements.length === 1, "steered settlement");
    assert.deepEqual(rpc.events.filter(e => e.type === "tool_execution_end").map(e => [e.toolName, e.isError]),
      [["bash", false], ["update_goal", false]]);
    assert.equal(rpc.local.requests.length, 2);
    const next = rpc.local.requests[1];
    assert.match(lastOutput(next), /Blocker recorded/);
    assert.ok(next.input.some(item => inputText(item) === marker));
    assert.equal(rpc.state.goal?.status, "complete");
    assert.equal(rpc.state.goal?.blocker, null);
    assert.ok(existsSync(path.join(rpc.cwd, "checked")));
  });
}

test("RPC restores stripped update_goal before Pi snapshots the very next provider request", async t => {
  const rpc = await fixture(t, true, "strip");
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "current evidence");
  const requests = await rpc.run("/goal inspect", ["read", "complete", "text"]);
  assert.equal(requests.length, 3);
  assert.ok(rpc.notices.includes("update_goal stripped"));
  assert.deepEqual(goalTools(requests[1]), ["create_goal", "get_goal", "update_goal"]);
  assert.doesNotMatch(JSON.stringify(requests[1].input), /tools are no longer available|Still unavailable:/i);
  assert.equal(toolEnds(rpc, "update_goal")[0]?.isError, false);
  assert.equal(rpc.state.goal?.status, "complete");
});

test("RPC masks a real bash observation and intercepts a false update_goal completion", async t => {
  const rpc = await fixture(t);
  const file = "sample head " + "x".repeat(9000) + " sample tail";
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), file);
  const requests = await rpc.run("/goal --mask-bytes 512 --no-progress 1 --verify false audit",
    [bash("head -c 10000 evidence.txt"), "complete", "text"]);
  assert.equal(requests.length, 3);
  const observation = requests[1].input.find(item => item.type === "function_call_output");
  assert.ok(observation && typeof observation.output === "string");
  assert.ok(Buffer.byteLength(observation.output) <= 512);
  const log = /Full log at (.+) …/.exec(observation.output);
  assert.ok(log);
  assert.equal(path.dirname(path.dirname(log[1])), path.join(path.dirname(rpc.cwd), "pi-persistent-logs"));
  assert.equal(readFileSync(log[1], "utf8"), file);
  assert.match(JSON.stringify(requests[2].input), /Completion rejected/);
  assert.equal(rpc.state.goal?.maskedToolOutputs, 1);
  assert.deepEqual(rpc.state.goal?.recentMaskedLogs, [{ tool: "bash", path: log[1], savedBytes: rpc.state.goal?.maskedBytesSaved }]);
  assert.equal(rpc.state.goal?.falseDoneIntercepts, 1);
  assert.equal(rpc.state.goal?.noProgressStreak, 1);
  assert.equal(rpc.state.goal?.status, "blocked");
});

function toolEnds(rpc: Rpc, name: string) {
  return rpc.events.filter(event => event.type === "tool_execution_end" && event.toolName === name);
}

function shellResult(event: Json, output: string, exitCode: number) {
  assert.equal(event.isError, exitCode !== 0);
  assert.ok(isRecord(event.result));
  const result = event.result.structuredContent;
  assert.ok(isRecord(result));
  const elapsed = result.wall_time_seconds;
  assert.ok(typeof elapsed === "number" && Number.isFinite(elapsed) && elapsed >= 0);
  const fields = { truncated: false, exit_code: exitCode, wall_time_seconds: elapsed };
  assert.deepEqual(result, { output, ...fields });
  return fields;
}

test("Pi RPC preserves bash structuredContent and reads the full saved log and workspace file without another mask", async t => {
  const rpc = await fixture(t);
  const output = "0".repeat(9000);
  const file = "text".repeat(2500);
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), file);
  const requests = await rpc.run("/goal --mask-bytes 512 --verify 'touch done' audit",
    [bash("printf '%09000d' 0"), "read-log", "read", "text"]);
  assert.equal(requests.length, 4);
  const shells = toolEnds(rpc, "bash");
  assert.equal(shells.length, 1);
  assert.equal(shells[0].parentToolCallId, undefined);
  shellResult(shells[0], output, 0);
  const masked = lastOutput(requests[1]);
  assert.ok(Buffer.byteLength(masked) <= 512);
  const log = /Full log at (.+) …/.exec(masked);
  assert.ok(log);
  assert.ok(isRecord(shells[0].result));
  assert.deepEqual(shells[0].result.content, [{ type: "text", text: masked }]);
  assert.equal(path.dirname(path.dirname(log[1])), path.join(path.dirname(rpc.cwd), "pi-persistent-logs"));
  assert.equal(readFileSync(log[1], "utf8"), output);
  assert.deepEqual(readdirSync(path.dirname(log[1])), [path.basename(log[1])]);
  assert.equal(lastOutput(requests[2]), output);
  assert.equal(lastOutput(requests[3]), file);
  const reads = toolEnds(rpc, "read");
  assert.equal(reads.length, 2);
  for (const [index, text] of [output, file].entries()) {
    const { result, isError } = reads[index];
    assert.equal(isError, false);
    assert.ok(isRecord(result));
    assert.equal(result.structuredContent, text);
    assert.deepEqual(result.content, [{ type: "text", text }]);
  }
  const savedBytes = Buffer.byteLength(output) - Buffer.byteLength(masked);
  assert.equal(rpc.state.goal?.maskedToolOutputs, 1);
  assert.equal(rpc.state.goal?.maskedBytesSaved, savedBytes);
  assert.deepEqual(rpc.state.goal?.recentMaskedLogs, [{ tool: "bash", path: log[1], savedBytes }]);
  assert.equal(rpc.state.goal?.status, "complete");
});

const nested: ToolPlan = { name: "codemode", input: { code: `
  const results = [];
  for (const code of [0, 7]) {
    const { output, ...fields } = await tools.bash({ command: "printf '%09000d' 0; exit " + code });
    if (output !== "0".repeat(9000)) throw new Error("nested output changed");
    results.push(fields);
  }
  return results;
` } };

async function nestedRun(rpc: Rpc, prompt: string) {
  const before = toolEnds(rpc, "bash").length;
  const requests = await rpc.run(prompt, [nested, "text"]);
  assert.equal(requests.length, 2);
  assert.ok(requests[0].tools?.some(tool => tool.name === "codemode"));
  const parent = toolEnds(rpc, "codemode").at(-1);
  assert.ok(parent && typeof parent.toolCallId === "string");
  assert.equal(parent.isError, false, lastOutput(requests[1]));
  const children = toolEnds(rpc, "bash").slice(before);
  assert.equal(children.length, 2);
  const fields = children.map((event, index) => {
    assert.equal(event.parentToolCallId, parent.toolCallId);
    assert.ok(String(event.toolCallId).startsWith(`${parent.toolCallId}/`));
    const output = "0".repeat(9000);
    const result = shellResult(event, output, index ? 7 : 0);
    assert.ok(isRecord(event.result));
    const text = index ? `${output}\n\nCommand exited with code 7` : output;
    assert.deepEqual(event.result.content, [{ type: "text", text }]);
    return result;
  });
  // The sandbox checked every output byte. Its other fields must match the actual event, including timing.
  const observation = lastOutput(requests[1]);
  assert.match(observation, /Script completed/);
  assert.deepEqual(JSON.parse(observation.slice(observation.indexOf("["))), fields);
  return fields.map(({ exit_code, truncated }) => ({ exit_code, truncated }));
}

test("Pi RPC codemode receives intact nested bash success and nonzero results with and without a goal", async t => {
  const rpc = await fixture(t, false, "codemode");
  const ordinary = await nestedRun(rpc, "ordinary script");
  const active = await nestedRun(rpc, "/goal --mask-bytes 512 --verify 'touch done' nested script");
  assert.deepEqual(active, ordinary);
  assert.equal(rpc.state.goal?.status, "complete");
  assert.equal(rpc.state.goal?.maskedToolOutputs, 0);
  assert.equal(rpc.state.goal?.maskedBytesSaved, 0);
  assert.deepEqual(rpc.state.goal?.recentMaskedLogs, []);
  assert.equal(existsSync(path.join(path.dirname(rpc.cwd), "pi-persistent-logs")), false);
});

function assertStopped(rpc: Rpc, action: "pause" | "clear") {
  assert.equal(rpc.settlements.length, 1);
  assert.equal(rpc.settlements[0].aborted, true);
  if (action === "pause") assert.equal(rpc.state.goal?.status, "paused");
  else assert.equal(rpc.state.goal, null);
}

async function ordinaryAfterStop(rpc: Rpc) {
  writeFileSync(path.join(rpc.cwd, "evidence.txt"), "independent read");
  const requests = await rpc.run("independent prompt", ["read", "text"]);
  assert.equal(requests.length, 2);
  assert.deepEqual(goalTools(requests[0]), ["create_goal"]);
  assert.equal(lastOutput(requests[1]), "independent read");
  assert.equal(rpc.settlements.length, 2);
  assert.equal(rpc.settlements[1].aborted, false);
  return requests;
}

for (const action of ["pause", "clear"] as const) {
  test(`Pi RPC /goal ${action} interrupts a running bash sleep and restores ordinary tools`, async t => {
    const rpc = await fixture(t);
    const pidFile = path.join(rpc.cwd, "shell-pid");
    rpc.local.plans.push(bash("echo $$ > shell-pid; exec sleep 30"));
    await rpc.command("/goal busy");
    await rpc.until(() => existsSync(pidFile) && readFileSync(pidFile, "utf8").includes("\n"), "running bash");
    const pid = Number(readFileSync(pidFile, "utf8"));
    assert.ok(pid > 1);
    assert.equal(toolEnds(rpc, "bash").length, 0);
    await rpc.command(`/goal ${action}`);
    await rpc.until(() => rpc.settlements.length > 0, "aborted settlement", 5000);
    assertStopped(rpc, action);
    assert.throws(() => process.kill(pid, 0), { code: "ESRCH" });
    assert.equal(rpc.local.requests.length, 1);
    assert.equal(toolEnds(rpc, "bash")[0].isError, true);
    const state = rpc.state;
    await ordinaryAfterStop(rpc);
    assert.deepEqual(rpc.state, state);
    assert.equal(rpc.local.requests.length, 3);
  });

  test(`Pi RPC /goal ${action} before transport removes the cancelled contract from the next provider payload`, async t => {
    const rpc = await fixture(t, true, "start");
    const marker = `cancelled-${action}-unique-marker`;
    await rpc.command(`/goal ${marker}`);
    await rpc.waitForBarrier("start");
    assert.equal(rpc.state.goal?.objective, marker);
    assert.equal(rpc.events.some(e => e.type === "agent_start"), false);
    await rpc.command(`/goal ${action}`);
    rpc.releaseBarrier("start");
    await rpc.until(() => rpc.settlements.length > 0, "cancelled start settlement", 5000);
    assertStopped(rpc, action);
    assert.equal(rpc.local.requests.length, 0);
    const requests = await ordinaryAfterStop(rpc);
    assert.equal(rpc.local.requests.length, 2);
    assert.match(JSON.stringify(requests[0].input), /independent prompt/);
    for (const request of requests) {
      assert.equal(JSON.stringify(request).includes(marker), false);
      assert.doesNotMatch(JSON.stringify(request), /<goal_contract>/);
    }
  });

  test(`Pi RPC /goal ${action} after message_end stays neutral after reload and tree restore`, async t => {
    const rpc = await fixture(t, true, "context");
    const marker = `late-cancel-${action}-marker`;
    await rpc.command(`/goal ${marker}`);
    await rpc.waitForBarrier("context");
    const entries = await rpc.entries();
    const target = entries.find(entry => entry.type === "custom_message" && String(entry.content).includes(marker));
    assert.ok(target && typeof target.id === "string");
    assert.equal(rpc.local.requests.length, 0);
    await rpc.command(`/goal ${action}`);
    rpc.releaseBarrier("context");
    await rpc.until(() => rpc.settlements.length === 1, "late cancellation", 5000);
    assertStopped(rpc, action);
    assert.equal(rpc.local.requests.length, 0);
    const stopped = await rpc.entries();
    assert.ok(stopped.some(e => e.type === "context_edit" && e.targetId === target.id && e.replacement === null));
    // Restore the terminal state before turn_end's edit to exercise the branch-local fallback too.
    const terminal = stopped.filter(e => e.type === "custom" && e.customType === "pi-persistent").at(-1);
    assert.ok(terminal && typeof terminal.id === "string");
    await rpc.command("/reload");
    assert.ok(rpc.events.some(e => e.message === "started: reload"));
    await assertIndependentPayload(rpc, marker, "after reload");
    await rpc.command(`/restore-branch ${terminal.id}`);
    assert.ok(rpc.events.some(e => e.message === "branch restored"));
    await assertIndependentPayload(rpc, marker, "after branch restore");
    assert.equal(rpc.local.requests.length, 2);
  });
}

async function assertIndependentPayload(rpc: Rpc, marker: string, prompt: string) {
  const requests = await rpc.run(prompt, ["text"]);
  assert.equal(requests.length, 1);
  const payload = JSON.stringify(requests[0]);
  assert.ok(payload.includes(prompt));
  assert.equal(payload.includes(marker), false);
  assert.doesNotMatch(payload, /<goal_contract>/);
}

for (const order of ["pause-first", "timer-first", "uncancelled"]) {
  test(`Pi RPC quota retry waits for all settled handlers and queued commands: ${order}`, async t => {
    const rpc = await fixture(t, true, "settled");
    rpc.local.plans.push("quota", "text");
    await rpc.command("/goal --quota-backoff 1s --verify 'touch done' retry");
    await rpc.waitForBarrier("settled");
    const retryAt = rpc.state.goal?.nextRetryAt;
    assert.ok(retryAt);
    assert.equal(rpc.settlements.length, 0);
    assert.equal((await rpc.call("get_state")).isStreaming, false);
    if (order !== "pause-first") await rpc.until(() => Date.now() >= retryAt + 100, "elapsed backoff");
    // Sending the prompt is synchronous. The following RPC round trip fences its entry into Pi's queue.
    const paused = order !== "uncancelled" ? rpc.command("/goal pause") : undefined;
    await rpc.call("get_state");
    if (order === "pause-first") assert.ok(Date.now() < retryAt);
    await rpc.until(() => Date.now() >= retryAt + 100, "backoff during held settlement");
    assert.equal(rpc.settlements.length, 0);
    assert.equal(rpc.state.goal?.status, "usage_limited");
    rpc.releaseBarrier("settled");
    if (paused) {
      await paused;
      assert.equal(rpc.state.goal?.status, "paused");
      assert.equal(rpc.state.goal.nextRetryAt, null);
      assert.equal((await rpc.call("get_state")).isStreaming, false);
      assert.deepEqual(rpc.starts, ["active"]);
    } else {
      await rpc.until(() => rpc.settlements.length === 2, "one quota retry", 5000);
      assert.equal(rpc.state.goal?.status, "complete");
      assert.deepEqual(rpc.starts, ["active", "resumed"]);
    }
    assert.equal(rpc.local.requests.length, paused ? 1 : 2);
    assert.equal(rpc.settlements.length, paused ? 1 : 2);
  });
}

test("Pi RPC tool-created goals can arm backoff without a prior goal command or extra model input", async t => {
  const rpc = await fixture(t);
  const requests = await rpc.run("create and pursue a goal", [
    { name: "create_goal", input: { objective: "work" } }, "quota",
  ]);
  assert.equal(requests.length, 2);
  assert.equal(rpc.state.goal?.status, "usage_limited");
  assert.equal(rpc.state.goal.quotaWaits, 1);
  assert.ok(rpc.state.goal.nextRetryAt);
  await rpc.command("/goal pause");
  assert.equal(rpc.local.requests.length, 2);
  assert.doesNotMatch(JSON.stringify(await rpc.call("get_messages")), /\/goal status/);
});


test("RPC get_available_models matches supported thinking levels on physical and virtual Astra", async t => {
  const rpc = await fixture(t);
  let last = "";
  for (let attempt = 0; attempt < 100; attempt++) {
    const { models } = await rpc.call("get_available_models");
    const raw = Array.isArray(models) ? models as unknown[] : [];
    let ready = true;
    last = "";
    for (const provider of ["openai", "openai-codex"]) {
      const pair = raw.filter((model): model is Json => isRecord(model) && model.provider === provider &&
        (model.id === physical || model.id === virtual));
      if (pair.length !== 2) {
        ready = false;
        last = `${provider}: expected physical and virtual models`;
        break;
      }
      const byId = new Map<string, Model<Api>>(pair.map(model => [String(model.id), model as unknown as Model<Api>]));
      const expected = getSupportedThinkingLevels(byId.get(physical)!);
      const actual = getSupportedThinkingLevels(byId.get(virtual)!);
      last = `${provider}: physical=${expected.join(",")} virtual=${actual.join(",")}`;
      if (expected.length === 0 || expected.join(",") !== actual.join(",")) {
        ready = false;
        break;
      }
    }
    if (ready) return;
    await delay(25);
  }
  assert.fail(`virtual thinking levels did not match physical levels: ${last}`);
});

test("RPC HTTP 413 rotates one fresh wave then blocks on an immediate repeat", async t => {
  const rpc = await fixture(t, true);
  rpc.local.plans.push("too-large", "too-large");
  await rpc.command("/goal task");
  await rpc.until(() => {
    try { return rpc.state.goal?.status === "blocked"; } catch { return false; }
  }, "413 terminal block", 15_000);
  assert.equal(rpc.local.requests.length, 2);
  assert.equal(rpc.state.goal?.currentWave, 2);
  assert.equal(rpc.state.goal?.blocker, "Provider request exceeded byte-size limit (payload too large). " +
    "Native compaction may retain recent images; run /goal resume then /goal wave (or /compact, then /goal resume).");
  const waves = (await rpc.entries()).filter(entry => entry.type === "compaction");
  assert.equal(waves.length, 1);
  assert.match(String(waves[0].summary), /Goal handoff for wave 2/);
  assert.ok(rpc.settlements.some(settlement => settlement.aborted === false));
  rpc.checkClean();
});

test("RPC HTTP 413 blocks directly with actionable guidance when waves are disabled", async t => {
  const rpc = await fixture(t, true);
  const requests = await rpc.run("/goal --no-waves task", ["too-large"]);
  assert.equal(requests.length, 1);
  assert.equal(rpc.state.goal?.status, "blocked");
  assert.equal(rpc.state.goal?.currentWave, 1);
  assert.equal(rpc.state.goal?.blocker, "Provider request exceeded byte-size limit (payload too large). " +
    "Native compaction may retain recent images; run /goal resume then /goal wave (or /compact, then /goal resume).");
  const waves = (await rpc.entries()).filter(entry => entry.type === "compaction");
  assert.equal(waves.length, 0);
  rpc.checkClean();
});

test("RPC 5 MiB binary edit completes a verified goal without unprovenPass", async t => {
  const rpc = await fixture(t, true);
  execFileSync("git", ["init", "--quiet"], { cwd: rpc.cwd });
  writeFileSync(path.join(rpc.cwd, "blob.bin"), Buffer.alloc(5 * 1024 * 1024, 0));
  execFileSync("git", ["add", "blob.bin"], { cwd: rpc.cwd });
  execFileSync("git", ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--quiet", "-m", "base"],
    { cwd: rpc.cwd });
  const command = "node -e \"require('fs').writeFileSync('blob.bin', Buffer.alloc(5*1024*1024, 1))\"";
  const requests = await rpc.run("/goal --verify 'test -s blob.bin' update blob", [bash(command), "text"]);
  assert.equal(requests.length, 2);
  assert.equal(rpc.state.goal?.status, "complete");
  assert.equal(rpc.state.goal?.lastVerifyStatus, "pass");
  assert.doesNotMatch(String(rpc.state.goal?.lastVerifySummary ?? ""), /no workspace or deliverable change/);
  assert.equal(rpc.state.goal?.initialWorkspaceFpVersion, 2);
  rpc.checkClean();
});

for (const end of ["fork", "EOF", "SIGTERM", "SIGHUP", "ordinary"] as const) {
  test(`Pi RPC deferred pursuit during an unrelated run: ${end}`, async t => {
    const rpc = await fixture(t, true, "lifecycle");
    rpc.local.plans.push("hold", "text");
    await rpc.call("prompt", { message: "unrelated run" });
    await rpc.until(() => rpc.local.requests.length === 1, "unrelated provider request");
    await rpc.command("/goal --verify 'touch checked' deferred-marker");
    assert.equal(rpc.state.goal?.status, "active");
    assert.deepEqual(rpc.starts, ["user"]);
    if (end === "fork") {
      const { messages } = await rpc.call("get_fork_messages");
      assert.ok(Array.isArray(messages) && messages.length === 1);
      const result = await rpc.call("fork", { entryId: messages[0].entryId });
      assert.equal(result.cancelled, false);
      assert.equal(result.text, "unrelated run");
    } else if (end !== "ordinary") {
      await rpc.close(end === "EOF" ? undefined : end);
    } else {
      rpc.local.release();
      await rpc.until(() => rpc.settlements.length === 2, "post-idle pursuit", 5000);
      assert.equal(rpc.state.goal?.status, "complete");
      assert.match(JSON.stringify(rpc.local.requests[1].input), /deferred-marker/);
    }
    assert.deepEqual(rpc.starts, end === "ordinary" ? ["user", "active"] : ["user"]);
    assert.equal(rpc.local.requests.length, end === "ordinary" ? 2 : 1);
    assert.equal(existsSync(path.join(rpc.cwd, "checked")), end === "ordinary");
    rpc.checkClean();
  });
}
