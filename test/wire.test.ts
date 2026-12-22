import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test, { after } from "node:test";
import { runInNewContext } from "node:vm";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext, ExtensionVirtualModel } from "@earendil-works/pi-coding-agent";
import { WireAdapter, isUnsupportedDisabledEffort400 } from "../src/model-layer/wire.ts";
import { registerVirtualModels, resolvePhysicalModel, syncVirtualModelsFromRegistry } from "../src/model-layer/virtual-models.ts";
import { SessionState } from "../src/state/store.ts";
import { isRecord } from "../src/types.ts";

const agentDir = mkdtempSync(path.join(os.tmpdir(), "wire-agent-"));
process.env.PI_CODING_AGENT_DIR = agentDir;
after(() => rmSync(agentDir, { recursive: true, force: true }));

const ai = import.meta.resolve("@earendil-works/pi-ai");
const shared = await import(new URL("./api/openai-responses-shared.js", ai).href);
const providers = new Set(["openai", "openai-codex"]);
type Body = NonNullable<ReturnType<WireAdapter["prepare"]>>;
interface Continuation { lastRequestBody: Body; lastResponseItems: unknown[] }

// These helpers are private in Pi 1.10. Evaluate the exact installed functions,
// without rewriting the peer module or maintaining a second comparator.
function piComparators() {
  const code = readFileSync(new URL("./api/openai-codex-responses.js", ai), "utf8");
  const start = code.indexOf("function requestBodyWithoutInput(");
  const end = code.indexOf("function buildCachedWebSocketRequestBody(", start);
  assert.ok(start > 0 && end > start, "Pi WebSocket comparator source is required");
  return runInNewContext(code.slice(start, end) +
    "\n({ requestBodyWithoutInput, getCachedWebSocketInputDelta })", {}, { timeout: 1500 }) as {
      requestBodyWithoutInput(body: Body): unknown;
      getCachedWebSocketInputDelta(body: Body, previous: Continuation): unknown[] | undefined;
    };
}

const ws = piComparators();
const codex: Model<"openai-codex-responses"> = {
  id: "gpt-6.3-astra", name: "Astra", api: "openai-codex-responses", provider: "openai-codex",
  baseUrl: "https://example.invalid", input: ["text"], reasoning: true, contextWindow: 100000, maxTokens: 4000,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, compat: { supportsMidConvoEffort: true },
};
const openai: Model<"openai-responses"> = { ...codex, api: "openai-responses", provider: "openai" };
const user = (content: string) => ({ role: "user", content, timestamp: 0 });
const system = { role: "system", content: "system", timestamp: 0 };
const update = (effort: string) => ({ type: "configuration_update", reasoning: { effort } });

function ctx(model: Model<Api> | undefined, oauth = false, physical?: Model<Api>) {
  const modelRegistry = {
    isUsingOAuth(actual: Model<Api>) {
      assert.equal(actual, physical ?? model, "classify only the resolved physical model");
      return oauth;
    },
    find(provider: string, id: string) {
      assert.equal(provider, model?.provider);
      assert.equal(id, "gpt-6.3-astra");
      return physical;
    },
  } as ExtensionContext["modelRegistry"];
  return { model, modelRegistry, thinkingLevel: "low" as const };
}

function assertDelta(body: Body, previous: Continuation): void {
  const prev = previous.lastRequestBody;
  const baseline = [...prev.input, ...previous.lastResponseItems];
  const nonInputEq = JSON.stringify(ws.requestBodyWithoutInput(body)) === JSON.stringify(ws.requestBodyWithoutInput(prev));
  const prefixEq = JSON.stringify(body.input.slice(0, baseline.length)) === JSON.stringify(baseline);
  assert.deepEqual({ nonInputEq, prefixEq }, { nonInputEq: true, prefixEq: true });
  assert.deepEqual(ws.getCachedWebSocketInputDelta(body, previous), body.input.slice(baseline.length));
}

function conversation() {
  const wire = new WireAdapter();
  const state = new SessionState();
  const messages: unknown[] = [system];
  let previous: Continuation | undefined;

  function request(effort: "high" | "low", input: unknown, now: number, tool = false) {
    messages.push(input);
    const prompt = shared.prepareResponsesPrompt(codex, { messages }, providers, {
      configurationUpdateEffort: effort, effortBaseline: "initial", supportsMidConvoSystemMessages: true,
    });
    const original = {
      model: codex.id, input: prompt.input, store: false,
      reasoning: { effort: prompt.requestEffortBaseline, summary: "auto" },
    };
    const body = wire.prepare(original, { ...ctx(codex), thinkingLevel: effort }, state.persistent, now) ?? original;
    if (previous) assertDelta(body, previous);
    const content = tool ? { type: "toolCall", id: "call_a|fc_a", name: "read", arguments: {} }
      : { type: "text", text: "ok", textSignature: `msg_${messages.length}` };
    const assistant = Object.freeze({
      role: "assistant", model: codex.id, api: codex.api, provider: codex.provider, providerThinkingLevel: effort,
      stopReason: tool ? "toolUse" : "stop", content: [content], timestamp: now,
    });
    // Match processWebSocketStream: isolated tool calls get synthetic results
    // from transcript repair. Only the provider's own items are cached.
    const lastResponseItems = shared.convertResponsesMessages(codex, { messages: [assistant] }, providers)
      .filter((item: { type: string }) => !["function_call_output", "custom_tool_call_output"].includes(item.type));
    assert.equal(lastResponseItems.length, 1);
    previous = { lastRequestBody: body, lastResponseItems };
    messages.push(assistant);
    return body as Body;
  }
  function compact() {
    messages.splice(1, messages.length, user("compacted"));
    wire.reset();
    previous = undefined;
  }
  return { wire, state, request, compact };
}

test("Pi WS high → low → persistent → low preserves historical bootstrap and pinned baseline", () => {
  const { wire, state, request } = conversation();
  request("high", user("first"), 0);
  request("low", user("second"), 1);
  state.setPersistent("manual", 2);
  const third = request("low", user("third"), 2);
  assert.equal(third.reasoning?.effort, "high");
  assert.deepEqual(wire.ledger.updates.map(u => u.effort), ["low", "disabled"]);
  state.setPersistent(null, 3);
  const fourth = request("low", user("fourth"), 3);
  assert.equal(fourth.reasoning?.effort, "high");
  assert.deepEqual(wire.ledger.updates.map(u => u.effort), ["low", "disabled", "low"]);
  request("low", user("ordinary"), 4);
});

test("Pi WS first-turn activation, tool result, renewal, repeated turns and two post-compaction requests", () => {
  const { wire, state, request, compact } = conversation();
  state.setPersistent("manual", 0);
  const initial = request("high", user("begin"), 0, true);
  assert.equal(initial.reasoning?.effort, "high");
  assert.deepEqual(initial.input.at(-2), update("disabled"));
  request("low", { role: "toolResult", toolName: "read", toolCallId: "call_a|fc_a",
    isError: false, content: [{ type: "text", text: "done" }], timestamp: 1 }, 1);
  request("low", user("renew"), 43_200_000);
  request("low", user("continue"), 43_200_001);
  assert.equal(wire.ledger.updates.length, 1);
  compact();
  request("low", user("new window"), 43_200_002);
  request("high", user("next"), 43_200_003);
  assert.equal(wire.ledger.baseline, "low");
});

function payload() {
  return {
    model: openai.id, store: false, input: [system, user("request"), update("low")],
    tools: [{ type: "function", name: "read" }, { type: "clock" }], reasoning: { effort: "medium", summary: "auto" },
  };
}

function updates(body: Body) {
  return body.input.filter(item => isRecord(item) && item.type === "configuration_update");
}

test("OAuth Responses never sends configuration_update or clock, even with experimental selected", () => {
  const wire = new WireAdapter();
  const state = new SessionState();
  state.setPersistent("manual");
  for (const mode of ["auto", "experimental", "disabled"] as const) {
    const original = payload();
    state.persistent.wireMode = mode;
    const result = wire.prepare(original, ctx(openai, true), state.persistent)!;
    assert.deepEqual(result.reasoning, { effort: "disabled", summary: "auto" });
    assert.deepEqual(updates(result), []);
    assert.deepEqual(result.tools, [{ type: "function", name: "read" }]);
    assert.equal(result.input[0], original.input[0]);
    assert.deepEqual(original, payload());
  }
});

test("API-key route uses updates or deduplicated hosted clock, never mixes protocols", () => {
  const state = new SessionState();
  state.setPersistent("manual");
  const wire = new WireAdapter();
  const direct = wire.prepare(payload(), ctx(openai), state.persistent)!;
  assert.equal(direct.reasoning?.effort, "medium");
  assert.deepEqual(direct.tools, [{ type: "function", name: "read" }]);
  assert.deepEqual(updates(direct), [update("disabled")]);
  assert.equal(wire.lastRequestMeta?.wireModeUsed, "disabled");
  wire.response(400);
  assert.equal(wire.lastRequestMeta?.httpStatus, 400);
  state.persistent.fallbackWireMode = "experimental";
  const fallback = wire.prepare({ ...payload(), include: ["message.output_text.logprobs"] }, ctx(openai), state.persistent)!;
  assert.deepEqual(updates(fallback), []);
  assert.deepEqual(fallback.include, ["message.output_text.logprobs", "reasoning.encrypted_content"]);
  assert.deepEqual(fallback.reasoning, { experimental: { persistent: { deadline: "24h" } }, summary: "auto" });
  assert.deepEqual(fallback.tools, payload().tools);
  assert.equal(wire.lastRequestMeta?.wireModeUsed, "experimental");
  assert.equal(wire.lastRequestMeta?.httpStatus, null);
  state.persistent.wireMode = "disabled";
  assert.deepEqual(updates(wire.prepare(payload(), ctx(openai), state.persistent)!), [update("disabled")]);
});

test("OAuth and experimental sessions replay a single deactivation and the current user effort", () => {
  for (const oauth of [false, true]) {
    const wire = new WireAdapter();
    const state = new SessionState();
    const context = ctx(openai, oauth);
    state.setPersistent("manual");
    state.persistent.wireMode = "experimental";
    const first = wire.prepare(payload(), context, state.persistent)!;
    state.setPersistent(null);
    const next = payload();
    next.input.push(user("ordinary"));
    const off = wire.prepare(next, context, state.persistent)!;
    assert.deepEqual(off.input.slice(0, first.input.length), first.input);
    assert.deepEqual(updates(off), oauth ? [] : [update("low")]);
    assert.equal(off.reasoning?.effort, oauth ? "low" : "medium");
    assert.deepEqual(off.tools, [{ type: "function", name: "read" }]);
    assert.match(JSON.stringify(off.input.at(-1)), /Persistent mode is off/);
    assert.deepEqual(wire.prepare(next, context, state.persistent), off);
  }
});

function apiKeyPrompt(messages: unknown[], effort: "high" | "low"): Body {
  const { input } = shared.prepareResponsesPrompt(openai, { messages }, providers, {
    configurationUpdateEffort: effort, supportsMidConvoSystemMessages: true,
  });
  // Pi 1.10 pins medium on this route. Exercise stale experimental fields too.
  return {
    ...payload(), input,
    reasoning: { effort: "medium", summary: "auto", experimental: { persistent: { deadline: "24h" } } },
  };
}

function response(id: string) {
  return {
    role: "assistant", model: openai.id, api: openai.api, provider: openai.provider,
    providerThinkingLevel: "high", stopReason: "stop", timestamp: 1,
    content: [{ type: "text", text: "ok", textSignature: id }],
  };
}

test("experimental → off at high → low rebuilds ordinary effort history and preserves Pi's WS prefix", () => {
  const wire = new WireAdapter();
  const state = new SessionState();
  const high = { ...ctx(openai), thinkingLevel: "high" as const };
  state.setPersistent("manual");
  state.persistent.wireMode = "experimental";
  const messages: unknown[] = [system, user("start")];
  const first = wire.prepare(apiKeyPrompt(messages, "high"), high, state.persistent);
  assert.ok(first);
  assert.deepEqual(updates(first), []);
  assert.ok(first.tools?.some(tool => isRecord(tool) && tool.type === "clock"));

  state.setPersistent(null);
  messages.push(response("msg_first"), user("ordinary high"));
  const second = wire.prepare(apiKeyPrompt(messages, "high"), high, state.persistent);
  assert.ok(second, "deactivation must resume the effort ledger");
  assert.equal(wire.ledger.baseline, "medium");
  assert.deepEqual(second.reasoning, { effort: "medium", summary: "auto" });
  assert.deepEqual(second.tools, [{ type: "function", name: "read" }]);
  assert.deepEqual(updates(second), [update("high")]);
  assert.match(JSON.stringify(second.input.at(-1)), /Persistent mode is off/);

  const reply = response("msg_second");
  messages.push(reply, user("ordinary low"));
  const third = wire.prepare(apiKeyPrompt(messages, "low"), ctx(openai), state.persistent);
  assert.ok(third, "ordinary turns must retain the deactivation and effort history");
  assert.deepEqual(updates(third), [update("high"), update("low")]);
  const lastResponseItems = shared.convertResponsesMessages(openai, { messages: [reply] }, providers);
  assert.equal(lastResponseItems.length, 1);
  assertDelta(third, { lastRequestBody: second, lastResponseItems });
  assert.equal(third.input.filter(item => isRecord(item) && String(item.content).includes("Persistent mode is off")).length, 1);
});

test("experimental activation without the original deadline is rejected in retained history", () => {
  const wire = new WireAdapter();
  const state = new SessionState();
  state.setPersistent("manual");
  state.persistent.wireMode = "experimental";
  const messages = [system, user("prior"), response("msg_prior"), user("activate")];
  assert.throws(() => wire.prepare(apiKeyPrompt(messages, "high"), ctx(openai), state.persistent), /original deadline is unavailable/);
});

test("hosted timing is scoped to the exact provider route, session and active request signal", () => {
  const state = new SessionState();
  state.setPersistent("manual");
  state.persistent.wireMode = "experimental";
  const context = { ...ctx(openai), signal: new AbortController().signal, sessionManager: {
    getSessionId: () => "original-session", getBranch: () => [],
  } as unknown as ExtensionContext["sessionManager"] };
  const source = { provider: openai.provider, api: openai.api, model: openai.id };
  const events = [
    { type: "response.created", response: { id: "resp_fixture" } },
    { type: "response.completed", response: { id: "resp_fixture", status: "completed", output: [
      { type: "reasoning_deadline", id: "rd_fixture", reason: "activated", deadline: "2099-01-02T00:00:00Z" },
      { type: "message", id: "msg_fixture" },
    ] } },
  ];
  const replay = apiKeyPrompt([system, user("request"), response("msg_fixture"), user("next")], "high");
  for (const changed of [
    { ...context, ...ctx({ ...openai, baseUrl: "https://other.example.invalid" }) },
    { ...context, sessionManager: { ...context.sessionManager, getSessionId: () => "other-session" } },
  ]) {
    const wire = new WireAdapter();
    wire.prepare(payload(), context, state.persistent);
    wire.response(200);
    for (const data of events) wire.observe({ ...source, type: "provider_stream_event", data }, context, state.persistent);
    assert.ok(wire.finishHosted({ ...source, responseId: "resp_fixture", stopReason: "stop" }, context, state.persistent));
    assert.throws(() => wire.prepare(replay, changed, state.persistent), /original deadline is unavailable/);
  }
  const wire = new WireAdapter();
  wire.prepare(payload(), context, state.persistent);
  wire.response(200);
  for (const data of events) {
    const event = { ...source, type: "provider_stream_event" as const, data };
    wire.observe({ ...event, model: "different-model" }, context, state.persistent);
    wire.observe(event, { ...context, signal: new AbortController().signal }, state.persistent);
  }
  assert.equal(wire.finishHosted({ ...source, responseId: "resp_fixture", stopReason: "stop" }, context, state.persistent), false);
});

test("ordinary effort maps off to none and honors provider thinking-level overrides", () => {
  for (const [level, expected] of [["off", "none"], ["low", "minimal"]] as const) {
    const wire = new WireAdapter();
    const state = new SessionState();
    const context = { ...ctx({ ...openai, thinkingLevelMap: { low: "minimal" } }), thinkingLevel: level };
    state.setPersistent("manual");
    wire.prepare(payload(), context, state.persistent);
    state.setPersistent(null);
    const off = wire.prepare(payload(), context, state.persistent)!;
    assert.deepEqual(updates(off), [update("disabled"), update(expected)]);
    assert.equal(off.reasoning?.effort, "medium");
  }
});

test("idle and ineligible requests are byte-identical, unrelated virtual providers never resolve", () => {
  const wire = new WireAdapter();
  const state = new SessionState();
  const body = payload();
  const throwing = { modelRegistry: new Proxy({} as ExtensionContext["modelRegistry"], {
    get: () => assert.fail("idle and third-party routes must not inspect auth or catalog"),
  }) };
  assert.equal(wire.prepare(body, { ...throwing, model: openai }, state.persistent), undefined);
  state.setPersistent("manual");
  for (const model of [
    undefined, { ...openai, id: "gpt-6.3-astral" }, { ...openai, api: "other" },
    { ...openai, api: "pi-virtual", id: "router" },
    { ...openai, api: "pi-virtual", provider: "other", id: openai.id + "-persistent" },
  ]) {
    assert.equal(wire.prepare(body, { ...throwing, model }, state.persistent), undefined);
  }
  assert.deepEqual(body, payload());
  wire.allOpenAI = true;
  const other = { ...openai, id: "other" };
  assert.ok(wire.prepare({ ...body, model: other.id }, ctx(other), state.persistent));
  assert.equal(wire.prepare(body, ctx(other), state.persistent), undefined);
  assert.equal(wire.lastRequestMeta, null);
});

test("registered virtual routes forward the selected level to the same provider before effort mapping", async () => {
  const registered = new Map<string, ExtensionVirtualModel>();
  registerVirtualModels({
    registerVirtualModel(model: ExtensionVirtualModel) { registered.set(model.provider, model); },
  } as ExtensionAPI);
  assert.equal(registered.size, 2);
  for (const model of [openai, codex]) {
    const alias = registered.get(model.provider)!;
    assert.equal(alias.id, model.id + "-persistent");
    assert.deepEqual([alias.contextWindow, alias.maxTokens, alias.input], [272000, 128000, ["text", "image"]]);
    assert.deepEqual(alias.thinkingLevels,
      model.provider === "openai" ? ["low", "medium", "high", "xhigh", "max"]
        : ["minimal", "low", "medium", "high", "xhigh", "max"]);
    const virtual = { ...model, api: "pi-virtual", id: alias.id };
    const request = { model: virtual, thinkingLevel: "off" as const, reason: "user" as const, messages: [] };
    const selected = await alias.route(request, ctx(virtual, false, model) as ExtensionContext);
    assert.deepEqual(selected, { model, thinkingLevel: "off" });
    await assert.rejects(async () => alias.route(request, ctx(virtual) as ExtensionContext), /Missing physical model/);
  }
});

test("initial registration honors per-provider overrides, JSONC and partial model replacements before session_start", t => {
  const dir = mkdtempSync(path.join(agentDir, "profile-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, "models.json");
  function registered(json: string) {
    writeFileSync(file, json);
    const limits: unknown[] = [];
    registerVirtualModels({
      registerVirtualModel({ provider, contextWindow, maxTokens, input }) {
        limits.push([provider, contextWindow, maxTokens, input]);
      },
    }, { agentDir: dir });
    return limits;
  }
  for (const extra of ["", '"type": "text",']) {
    assert.deepEqual(registered(`{ "providers": {
      "openai": {"modelOverrides": {"${openai.id}": {"contextWindow": 1000000,}}}, // stock output
      "openai-codex": {"models": [{"id": "${codex.id}", ${extra} "contextWindow": 1000000,},]},
    } }`), [
      ["openai", 1000000, 128000, ["text", "image"]], ["openai-codex", 1000000, 16384, ["text"]],
    ]);
  }
  assert.deepEqual(registered("bad JSONC"), [...providers].map(provider => [provider, 272000, 128000, ["text", "image"]]));
});

test("registry sync is per instance and only re-registers changed, valid physical limits", () => {
  const seen: ExtensionVirtualModel[] = [];
  const pi = {
    registerVirtualModel(definition: ExtensionVirtualModel) { seen.push(definition); },
    setModel() { assert.fail("sync must never switch the selected model"); },
  };
  const live = new Map<string, Model<Api>>();
  const sync = () => syncVirtualModelsFromRegistry(pi, {
    find(provider, id) {
      assert.equal(id, openai.id);
      return live.get(provider);
    },
  });
  registerVirtualModels(pi);
  sync();
  type LevelMap = NonNullable<Model<Api>["thinkingLevelMap"]>;
  const openaiMap: LevelMap = { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: "xhigh", max: "max" };
  const codexMap: LevelMap = { off: null, minimal: "low", low: "low", medium: "medium", high: "high", xhigh: "xhigh", max: "max" };
  const stock: Model<Api> = { ...openai, contextWindow: 272000, maxTokens: 128000, input: ["text", "image"],
    thinkingLevelMap: openaiMap };
  const codexStock: Model<Api> = { ...codex, thinkingLevelMap: codexMap };
  live.set(openai.provider, stock);
  for (const bad of [{ ...codex, api: "pi-virtual" }, { ...codex, maxTokens: 0 }, { ...codex, contextWindow: -1 },
    { ...codex, id: "other" }, { ...codex, input: ["invalid"] } as unknown as Model<Api>, openai]) {
    live.set(codex.provider, bad);
    sync();
    assert.equal(seen.length, 2);
  }
  live.set(codex.provider, codexStock);
  sync();
  sync();
  assert.equal(seen.length, 3);
  assert.equal(seen[2].provider, codex.provider);
  assert.deepEqual([seen[2].contextWindow, seen[2].maxTokens, seen[2].input], [100000, 4000, ["text"]]);
  assert.deepEqual(seen[2].thinkingLevels, ["minimal", "low", "medium", "high", "xhigh", "max"]);
  live.set(openai.provider, { ...stock, name: "new name" });
  sync();
  assert.equal(seen.length, 3);
  for (const change of [{ input: ["text"] as Model<Api>["input"] }, { maxTokens: 50000 }, { contextWindow: 1000000 }]) {
    Object.assign(stock, change);
    live.set(openai.provider, stock);
    sync();
    sync();
  }
  assert.deepEqual(seen.slice(3).map(m => m.provider), ["openai", "openai", "openai"]);
  stock.thinkingLevelMap = { ...openaiMap, high: null };
  live.set(openai.provider, stock);
  sync();
  sync();
  assert.equal(seen.length, 7);
  assert.deepEqual(seen[6].thinkingLevels, ["low", "medium", "xhigh", "max"]);
  registerVirtualModels({ ...pi });
  assert.equal(seen.length, 9);
});

test("explicit null thinking levels never emit unsupported none or minimal efforts", () => {
  function deactivationEffort(
    model: Model<Api>, map: Model<Api>["thinkingLevelMap"], level: "off" | "minimal", baseline: string,
  ): string | undefined {
    const wire = new WireAdapter();
    const state = new SessionState();
    const configured = { ...model, thinkingLevelMap: map };
    const context = { ...ctx(configured), thinkingLevel: level as ExtensionContext["thinkingLevel"] };
    state.setPersistent("manual");
    const first = payload();
    first.reasoning = { effort: baseline, summary: "auto" };
    wire.prepare(first, context, state.persistent);
    state.setPersistent(null);
    const next = payload();
    next.reasoning = { effort: baseline, summary: "auto" };
    const off = wire.prepare(next, context, state.persistent)!;
    assert.equal(updates(off).length, 2);
    return wire.ledger.updates.at(-1)?.effort;
  }
  const openaiMap = { off: null, minimal: null, low: "low", high: "high" };
  for (const level of ["off", "minimal"] as const) {
    for (const baseline of ["none", "medium"]) {
      assert.equal(deactivationEffort(openai, openaiMap, level, baseline), "low", `${level}/${baseline}`);
    }
  }
  const codexMap = { off: null, minimal: "low", low: "low", high: "high" };
  for (const level of ["off", "minimal"] as const) {
    for (const baseline of ["none", "minimal", "medium"]) {
      assert.equal(deactivationEffort(codex, codexMap, level, baseline), "low", `${level}/${baseline}`);
    }
  }
  const sparse = { low: "minimal" };
  assert.equal(deactivationEffort(openai, sparse, "off", "medium"), "none");
  assert.equal(deactivationEffort(openai, sparse, "minimal", "medium"), "minimal");
});

test("owned virtual models resolve and authenticate only their same-provider physical models", () => {
  const state = new SessionState();
  state.setPersistent("manual");
  for (const model of [openai, codex]) {
    const virtual = { ...model, api: "pi-virtual", id: model.id + "-persistent" };
    const context = ctx(virtual, true, model);
    assert.equal(resolvePhysicalModel(context), model);
    assert.equal(resolvePhysicalModel(ctx(virtual)), undefined);
    assert.equal(resolvePhysicalModel(ctx(virtual, false, model === codex ? openai : codex)), undefined);
    const wire = new WireAdapter();
    const body = wire.prepare(payload(), context, state.persistent)!;
    assert.equal(wire.lastRequestMeta?.provider, model.provider);
    assert.deepEqual(updates(body), model === codex ? [update("disabled")] : []);
  }
});

test("model switches, truncated windows and changed prefixes cannot replay stale effort", () => {
  const state = new SessionState();
  state.setPersistent("manual");
  const wire = new WireAdapter();
  const body = payload();
  wire.prepare(body, ctx(codex), state.persistent);
  body.reasoning.effort = "low";
  body.input[0] = { ...system, content: "new" };
  wire.prepare(body, ctx(codex), state.persistent);
  assert.equal(wire.ledger.baseline, "low");
  body.reasoning.effort = "high";
  body.input.length = 1;
  wire.prepare(body, ctx(codex), state.persistent);
  assert.equal(wire.ledger.baseline, "high");
  wire.prepare(payload(), ctx(openai), state.persistent);
  assert.equal(wire.ledger.baseline, "medium");
  const noUpdates = { ...openai, compat: { supportsMidConvoEffort: false } };
  assert.equal(wire.prepare(payload(), ctx(noUpdates), state.persistent)?.reasoning?.effort, "disabled");
});

test("an implicit context reset while off leaves no ledger or deactivation in the next window", () => {
  const state = new SessionState();
  const wire = new WireAdapter();
  state.setPersistent("manual");
  wire.prepare(payload(), ctx(codex), state.persistent);
  state.setPersistent(null);
  const next = payload();
  next.input[0] = { ...system, content: "new context" };
  assert.equal(wire.prepare(next, ctx(codex), state.persistent), undefined);
  assert.equal(wire.ledger.baseline, null);
  assert.equal(wire.controls.activeWindow, false);
});

test("400 classifier requires a rejected disabled effort, regardless of JSON field order", () => {
  const valid = [
    "Invalid value: 'disabled' for effort",
    "reasoning.effort does not support disabled",
    "reasoning.effort Invalid value: disabled. Expected low or high.",
    'HTTP 400 {"error":{"code":"invalid_value","message":"Invalid value: disabled","param":"reasoning.effort"}} end',
    '{"message":"unsupported {disabled}","param":"reasoning.effort"}',
    '{"error":{"param":"reasoning.effort","message":"Invalid value: disabled","code":null}}',
    '{"message":"bad request"} {"error":{"message":"disabled rejected","param":"reasoning.effort"}}',
  ];
  for (const error of valid) {
    assert.equal(isUnsupportedDisabledEffort400(400, error), true, error);
    for (const status of [null, 200, 401, 403, 429, 500]) assert.equal(isUnsupportedDisabledEffort400(status, error), false);
  }
  const invalid = [
    "account disabled", "account disabled for reasoning.effort", "invalid value disabled", "malformed effort",
    "Invalid value 'medium' for reasoning.effort. Expected disabled",
    "my_account was disabled for reasoning.effort",
    "unsupported tool clock", "invalid value: high for reasoning.effort (disabled supported)",
    '{"message":"disabled","param":"temperature","code":"invalid_value"}',
    '{"message":"disabled","param":"reasoning.effort","code":"other"}',
    '{"error":{"message":"Invalid value: \'medium\'. Expected disabled","param":"reasoning.effort"}}',
    "reasoning.effort Invalid value: 'persistent'. Use disabled",
  ];
  for (const error of invalid) assert.equal(isUnsupportedDisabledEffort400(400, error), false, error);
});
