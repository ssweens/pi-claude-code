import assert from "node:assert/strict";
import { realpathSync } from "node:fs";
import { chmod, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { Message } from "@earendil-works/pi-ai";
import { closeClaudeProcesses } from "../src/claude-cli.ts";
import { CLAUDE_CODE_MODELS } from "../src/model-catalog.ts";
import { streamClaudeCode } from "../src/stream.ts";

test("hands Pi a tool call for a tool it never declared", async () => {
  const root = await mkdtemp(join(tmpdir(), "pi-claude-code-stream-"));
  const executable = join(root, "fake-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "test"}));
  process.exit(0);
}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
const replayFrames = [];
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type === "control_request" && frame.request?.subtype === "initialize") {
    console.log(JSON.stringify({type: "control_response", response: {subtype: "success", request_id: frame.request_id, response: {models: []}}}));
    continue;
  }
  if (frame.type === "assistant") {
    replayFrames.push(frame);
    continue;
  }
  if (frame.type !== "user") continue;
  replayFrames.push(frame);
  if (frame.shouldQuery === false) {
    console.log(JSON.stringify({type: "result", num_turns: 0, ...(frame.uuid ? {user_message_uuids: [frame.uuid]} : {})}));
    continue;
  }
  for (let index = 0; index < replayFrames.length; index++) {
    const current = replayFrames[index];
    if (current.type !== "assistant") continue;
    const toolUses = current.message.content.filter(block => block.type === "tool_use").map(block => block.id);
    if (toolUses.length === 0) continue;
    const next = replayFrames[index + 1];
    const resultIds = new Set(
      (next?.type === "user" ? next.message.content : [])
        .filter(block => block.type === "tool_result")
        .map(block => block.tool_use_id)
    );
    for (const id of toolUses) {
      if (!resultIds.has(id)) throw new Error(\`Missing tool_result for \${id}\`);
    }
  }
  const usage = {input_tokens: 3, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0};
  const replyText = frame.message.content.findLast?.(block => block.type === "text")?.text;
  if (replyText === "count errors") {
    const content = [{type: "tool_use", id: "tool_fake", name: "mcp__pi__aggregate_rum_events", input: {query: "*"}}];
    const events = [
      {type: "message_start", message: {id: "m_fake", role: "assistant", content: [], usage}},
      {type: "content_block_start", index: 0, content_block: {type: "tool_use", id: "tool_fake", name: "mcp__pi__aggregate_rum_events", input: {}}},
      {type: "content_block_delta", index: 0, delta: {type: "input_json_delta", partial_json: '{"query":"*"}'}},
      {type: "content_block_stop", index: 0},
      {type: "message_delta", delta: {stop_reason: "tool_use"}, usage},
      {type: "message_stop"}
    ];
    for (const event of events) console.log(JSON.stringify({type: "stream_event", event}));
    console.log(JSON.stringify({type: "assistant", message: {id: "m_fake", role: "assistant", content, stop_reason: "tool_use", usage}}));
    console.log(JSON.stringify({type: "result", subtype: "error_max_turns", is_error: true, usage, ...(frame.uuid ? {user_message_uuids: [frame.uuid]} : {})}));
    continue;
  }
  const content = [{type: "text", text: "ok"}];
  const events = [
    {type: "message_start", message: {id: "m_ok", role: "assistant", content: [], usage}},
    {type: "content_block_start", index: 0, content_block: {type: "text", text: ""}},
    {type: "content_block_delta", index: 0, delta: {type: "text_delta", text: "ok"}},
    {type: "content_block_stop", index: 0},
    {type: "message_delta", delta: {stop_reason: "end_turn"}, usage},
    {type: "message_stop"}
  ];
  for (const event of events) console.log(JSON.stringify({type: "stream_event", event}));
  console.log(JSON.stringify({type: "assistant", message: {id: "m_ok", role: "assistant", content, stop_reason: "end_turn", usage}}));
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage, ...(frame.uuid ? {user_message_uuids: [frame.uuid]} : {})}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);

  try {
    const model = CLAUDE_CODE_MODELS.find((candidate) => candidate.id === "claude-opus-5-5")!;
    const stream = streamClaudeCode(
      model,
      {
        systemPrompt: "system",
        messages: [{ role: "user", content: [{ type: "text", text: "count errors" }], timestamp: 0 }],
        tools: [{ name: "mcp__datadog__aggregate_rum_events", description: "Aggregate RUM", parameters: { type: "object" } }],
      } as never,
      { env: { PI_CLAUDE_CODE_COMMAND: executable }, timeoutMs: 5_000, cacheRetention: "none" } as never,
    );
    const message = await stream.result();
    assert.equal(message.stopReason, "toolUse", message.errorMessage);
    assert.deepEqual(
      message.content.map((block) => (block.type === "toolCall" ? [block.name, block.arguments] : block.type)),
      [["aggregate_rum_events", { query: "*" }]],
    );

    const usage = {
      input: 1,
      output: 1,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 2,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    };
    const abortedHistory: Message[] = [
      { role: "user", content: [{ type: "text", text: "inspect" }], timestamp: 0 },
      {
        role: "assistant",
        api: model.api,
        provider: model.provider,
        model: model.id,
        content: [
          { type: "thinking", thinking: "t", thinkingSignature: "sig-done" },
          { type: "toolCall", id: "toolu_done", name: "bash", arguments: { command: "ls" } },
        ],
        usage,
        stopReason: "toolUse",
        timestamp: 1,
      },
      {
        role: "toolResult",
        toolCallId: "toolu_done",
        toolName: "bash",
        content: [{ type: "text", text: "done" }],
        isError: false,
        timestamp: 2,
      },
      {
        role: "assistant",
        api: model.api,
        provider: model.provider,
        model: model.id,
        content: [
          { type: "thinking", thinking: "interrupted", thinkingSignature: "sig-abort" },
          { type: "toolCall", id: "toolu_01UTRSUy5beyQGnZf7J1yjQW", name: "bash", arguments: {} },
        ],
        usage,
        stopReason: "aborted",
        errorMessage: "Operation aborted",
        timestamp: 3,
      },
      { role: "user", content: [{ type: "text", text: "take this bar by bar" }], timestamp: 4 },
    ];
    const afterAbort = await streamClaudeCode(
      model,
      { messages: abortedHistory } as never,
      { env: { PI_CLAUDE_CODE_COMMAND: executable }, timeoutMs: 5_000, cacheRetention: "none" } as never,
    ).result();
    assert.equal(afterAbort.stopReason, "stop", afterAbort.errorMessage);

    const orphanedHistory: Message[] = [
      { role: "user", content: [{ type: "text", text: "inspect" }], timestamp: 0 },
      {
        role: "assistant",
        api: model.api,
        provider: model.provider,
        model: model.id,
        content: [{ type: "toolCall", id: "toolu_orphan", name: "bash", arguments: { command: "pwd" } }],
        usage,
        stopReason: "toolUse",
        timestamp: 1,
      },
      { role: "user", content: [{ type: "text", text: "switch tasks" }], timestamp: 2 },
    ];
    const afterOrphan = await streamClaudeCode(
      model,
      { messages: orphanedHistory } as never,
      { env: { PI_CLAUDE_CODE_COMMAND: executable }, timeoutMs: 5_000, cacheRetention: "none" } as never,
    ).result();
    assert.equal(afterOrphan.stopReason, "stop", afterOrphan.errorMessage);
  } finally {
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

test("canonicalizes tool name casing, coerces stringified object/array args, captures responseModel, and passes maxTokens, session cwd, and quiet flags", async () => {
  const dir = await mkdtemp(join(tmpdir(), "pi-cc-stream-args-"));
  const sessionCwd = join(dir, "worktree");
  await mkdir(sessionCwd, { recursive: true });
  const scriptPath = join(dir, "fake-claude.mjs");
  const seenCwdFile = join(dir, "cwd.txt");
  const seenEnvFile = join(dir, "env.json");
  const extraBodyFile = join(dir, "extra-body.txt");

  const argsPayload = {
    items: "[1, 2, 3]",
    meta: '{"ok":true}',
    cmd: "[1, 2]",
  };

  await writeFile(
    scriptPath,
    `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({ loggedIn: true, authMethod: "claude.ai", subscriptionType: "test" }));
  process.exit(0);
}
writeFileSync(${JSON.stringify(seenCwdFile)}, process.cwd(), "utf8");
writeFileSync(${JSON.stringify(seenEnvFile)}, JSON.stringify({
  attachments: process.env.CLAUDE_CODE_DISABLE_ATTACHMENTS,
  silentTurn: process.env.CLAUDE_CODE_SILENT_TURN_REMINDER,
}), "utf8");
const settingsIndex = process.argv.indexOf("--settings");
if (settingsIndex >= 0) {
  const settings = JSON.parse(readFileSync(process.argv[settingsIndex + 1], "utf8"));
  writeFileSync(${JSON.stringify(extraBodyFile)}, settings.env?.CLAUDE_CODE_EXTRA_BODY ?? "", "utf8");
}
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const frame = JSON.parse(line);
  if (frame.type === "control_request" && frame.request?.subtype === "initialize") {
    console.log(JSON.stringify({
      type: "control_response",
      response: { subtype: "success", request_id: frame.request_id, response: { models: [] } },
    }));
    continue;
  }
  if (frame.type !== "user") continue;
  const usage = { input_tokens: 3, output_tokens: 4 };
  const assistantMessage = {
    id: "msg_stream_1",
    role: "assistant",
    model: "claude-sonnet-5-5",
    content: [{ type: "tool_use", id: "toolu_1", name: "mcp__pi__Bash", input: ${JSON.stringify(argsPayload)} }],
    usage,
    stop_reason: "tool_use",
  };
  const events = [
    { type: "message_start", message: { id: "msg_stream_1", role: "assistant", model: "claude-sonnet-5-5", content: [], usage } },
    { type: "content_block_start", index: 0, content_block: { type: "tool_use", id: "toolu_1", name: "mcp__pi__Bash", input: {} } },
    { type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json: ${JSON.stringify(JSON.stringify(argsPayload))} } },
    { type: "content_block_stop", index: 0 },
    { type: "message_delta", delta: { stop_reason: "tool_use" }, usage },
    { type: "message_stop" },
  ];
  for (const event of events) console.log(JSON.stringify({ type: "stream_event", event }));
  console.log(JSON.stringify({ type: "assistant", message: assistantMessage }));
  console.log(JSON.stringify({
    type: "result",
    subtype: "success",
    is_error: false,
    num_turns: 1,
    uuid: frame.uuid,
    usage,
  }));
  process.exit(0);
}
`,
    "utf8",
  );
  await chmod(scriptPath, 0o755);

  try {
    const model = {
      ...CLAUDE_CODE_MODELS[0]!,
      id: "claude-sonnet-5",
      maxTokens: 64_000,
    };
    const eventStream = streamClaudeCode(
      model,
      {
        messages: [
          {
            role: "system",
            content: "sys",
            toolsAdded: [
              {
                name: "bash",
                description: "run cmd",
                parameters: {
                  type: "object",
                  properties: {
                    items: { type: "array", items: { type: "number" } },
                    meta: { type: "object", properties: { ok: { type: "boolean" } } },
                    cmd: { type: "string" },
                  },
                } as never,
              },
            ],
            timestamp: 0,
          },
          { role: "user", content: [{ type: "text", text: "go" }], timestamp: 1 },
        ],
      } as never,
      {
        cwd: sessionCwd,
        cacheRetention: "none",
        env: {
          PI_CLAUDE_CODE_COMMAND: scriptPath,
          ANTHROPIC_API_KEY: "sk-ant-test",
        },
      } as never,
    );

    const events = [];
    for await (const event of eventStream) events.push(event);
    const done = events.find((event) => event.type === "done");
    assert.ok(done && done.type === "done");
    assert.equal(done.message.responseModel, "claude-sonnet-5-5");
    assert.equal(done.message.content[0]?.type, "toolCall");
    if (done.message.content[0]?.type === "toolCall") {
      assert.equal(done.message.content[0].name, "bash");
      assert.deepEqual(done.message.content[0].arguments, {
        items: [1, 2, 3],
        meta: { ok: true },
        cmd: "[1, 2]",
      });
    }
    const extraBody = JSON.parse(await readFile(extraBodyFile, "utf8")) as { max_tokens?: number };
    assert.equal(extraBody.max_tokens, 64_000);
    const recordedCwd = await readFile(seenCwdFile, "utf8");
    assert.equal(realpathSync(recordedCwd), realpathSync(sessionCwd));
    const seenEnv = JSON.parse(await readFile(seenEnvFile, "utf8")) as { attachments?: string; silentTurn?: string };
    assert.equal(seenEnv.attachments, "1");
    assert.equal(seenEnv.silentTurn, "off");
  } finally {
    await closeClaudeProcesses();
    await rm(dir, { recursive: true, force: true });
  }
});
