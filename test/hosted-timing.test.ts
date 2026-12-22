import assert from "node:assert/strict";
import test from "node:test";
import { HostedTiming } from "../src/model-layer/hosted-timing.ts";

const prompt = [{ role: "developer", content: "test instructions" }, { role: "user", content: "read" }];
const deadline = { type: "reasoning_deadline", id: "rd_1", reason: "activated", deadline: "2099-01-02T00:00:00Z" };
const reminder = { type: "current_time_reminder", id: "ct_1", current_time: "2099-01-01T00:00:00Z" };
const reasoning = { type: "reasoning", id: "rs_1", encrypted_content: "synthetic" };
const call = { type: "function_call", id: "fc_1", call_id: "call_1", name: "read", arguments: "{ }", status: "completed" };
const reply = { type: "message", id: "msg_1", role: "assistant", status: "completed",
  content: [{ type: "output_text", text: "original", annotations: [] }] };
const toolResult = { type: "function_call_output", call_id: "call_1", output: "synthetic result" };
const now = Date.parse("2099-01-01T00:00:00Z");

function capture(timing: HostedTiming, output: readonly unknown[], { id = "resp_1", terminal = output,
  skipDone = [] as readonly number[], terminalType = "response.completed" } = {}) {
  timing.response(200);
  timing.observe({ type: "response.created", response: { id } });
  output.forEach((item, output_index) => {
    if (!skipDone.includes(output_index)) timing.observe({ type: "response.output_item.done", output_index, item });
  });
  timing.observe({ type: terminalType, response: { id, status: "completed", output: terminal } });
}

function start() {
  const timing = new HostedTiming();
  assert.equal(timing.prepare(prompt, now, false), prompt);
  return timing;
}

function activated() {
  const timing = start();
  capture(timing, [deadline, reasoning, reminder, call]);
  assert.ok(timing.finish("resp_1", "toolUse"));
  return timing;
}

for (const [source, options] of [
  ["terminal", { skipDone: [0, 2] }],
  ["item.done", { terminal: [] }],
  ["combined", { terminal: [deadline, reasoning], skipDone: [0] }],
] as const) {
  test(`hosted timing from ${source} is replayed unchanged at ordered output anchors`, () => {
    const timing = start();
    const original = structuredClone(deadline);
    capture(timing, [original, reasoning, reminder, call], options);
    assert.ok(timing.finish("resp_1", "toolUse"));
    original.deadline = "2099-01-05T00:00:00Z";
    const normalizedCall = { ...call, arguments: "{}" };
    const input = [...prompt, reasoning, normalizedCall, toolResult];
    assert.deepEqual(timing.prepare(input, now, false), [...prompt, deadline, reasoning, reminder, call, toolResult]);
    assert.deepEqual(input, [...prompt, reasoning, normalizedCall, toolResult]);
  });
}

test("hosted timing rejects a rewritten prefix, absent anchor, duplicate timing ID, and expired continuation", () => {
  const input = [...prompt, reasoning, call, toolResult];
  assert.throws(() => activated().prepare([{ ...prompt[0], content: "changed" }, ...input.slice(1)], now, false), /prefix changed/);
  assert.throws(() => activated().prepare([...prompt, call, toolResult], now, false), /replay anchor/);
  assert.throws(() => activated().prepare([...input, reminder], now, false), /duplicate a server item ID/);
  assert.throws(() => activated().prepare(input, Date.parse(deadline.deadline), false), /server deadline expired/);
});

test("hosted timing refuses uncorrelated, overlapping, and incomplete streams", () => {
  const uncorrelated = start();
  capture(uncorrelated, [deadline, call], { id: "other_response" });
  assert.equal(uncorrelated.finish("resp_1", "toolUse"), false);
  assert.throws(() => uncorrelated.prepare([...prompt, call, toolResult], now, false), /did not provide compatible timing/);

  const incomplete = start();
  capture(incomplete, [deadline, call], { terminalType: "response.incomplete" });
  assert.equal(incomplete.finish("resp_1", "toolUse"), false);
  assert.throws(() => incomplete.prepare([...prompt, call, toolResult], now, false), /did not provide compatible timing/);

  const overlapping = start();
  assert.throws(() => overlapping.prepare(prompt, now, false), /overlapping provider requests/);
  assert.throws(() => overlapping.prepare(prompt, now, false), /did not provide compatible timing/);
});

test("hosted timing refuses orphaned, reversed, mismatched and duplicate clock pairs", () => {
  const clockCall = { type: "clock_call", id: "cc_1", call_id: "clock" };
  const clockOutput = { type: "clock_call_output", id: "cco_1", call_id: "clock", output: "2099-01-01T00:00:00Z" };
  for (const items of [[clockCall], [clockOutput], [clockOutput, clockCall],
    [clockCall, { ...clockOutput, call_id: "wrong_clock" }], [clockCall, clockOutput, { ...clockOutput, id: "cco_2" }]]) {
    const timing = start();
    capture(timing, [deadline, ...items, call]);
    assert.equal(timing.finish("resp_1", "toolUse"), false);
  }
});

test("turn_start must carry a strictly later parsed UTC cutoff", () => {
  for (const [next, expected] of [
    ["2099-01-02T01:00:00+01:00", false],
    ["2099-01-02T00:00:00.000Z", false],
    ["2099-01-01T23:59:59Z", false],
    ["2099-01-02T00:00:00.000000001Z", true],
  ] as const) {
    const timing = start();
    capture(timing, [deadline, reply]);
    assert.equal(timing.finish("resp_1", "stop"), true);
    timing.prepare([...prompt, reply, { role: "user", content: "next" }], now, false);
    capture(timing, [{ ...deadline, id: "rd_2", reason: "turn_start", deadline: next },
      { ...reply, id: "msg_2" }], { id: "resp_2" });
    assert.equal(timing.finish("resp_2", "stop"), expected, next);
  }
});

test("hosted timing rejects substantive edits to same-ID replay anchors", () => {
  const timing = start();
  capture(timing, [deadline, reply]);
  assert.ok(timing.finish("resp_1", "stop"));
  assert.throws(() => timing.prepare([...prompt, { ...reply, content: [{ type: "output_text", text: "redacted", annotations: [] }] }],
    now, false), /replay anchor was edited/);
  assert.throws(() => activated().prepare([...prompt, reasoning, { ...call, arguments: '{"path":"changed"}' }, toolResult],
    now, false), /replay anchor was edited/);
});

test("hosted timing rejects an unsolicited deadline renewal on a tool return", () => {
  const timing = activated();
  timing.prepare([...prompt, reasoning, call, toolResult], now, false);
  capture(timing, [{ ...deadline, id: "rd_2", reason: "updated", deadline: "2099-01-03T00:00:00Z" },
    { type: "message", id: "msg_1" }], { id: "resp_2" });
  assert.equal(timing.finish("resp_2", "stop"), false);
  assert.throws(() => timing.prepare([...prompt, reasoning, call, toolResult, { type: "message", id: "msg_1" }], now, false),
    /did not provide compatible timing/);
});
