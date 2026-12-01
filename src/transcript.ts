import {
  getDeclaredTools,
  getInitialSystemMessage,
  hasToolRedefinitions,
  renderSystemMessageUpdate,
  type AssistantMessage,
  type ImageContent,
  type Message,
  type Model,
  type SimpleStreamOptions,
  type SystemMessage,
  type TextContent,
  type Tool,
  type ToolCall,
  type ToolResultMessage,
} from "@earendil-works/pi-ai";
import { supportsAdaptiveThinking, supportsDisabledThinking } from "./model-catalog.ts";
import type { NativeContentBlock, NativeFrame, NativeMessage } from "./native-types.ts";

export const TOOL_PREFIX = "mcp__pi__";
export const NATIVE_REPLAY_DIAGNOSTIC = "claude-code.native-assistant.v1";
export const NATIVE_TOOL_CHANGES_BETA = "mid-conversation-tool-changes-2026-07-01";

const DEFERRED_TOOL_PLACEHOLDER = {
  name: "__pi_deferred_placeholder__",
  description: "Reserved placeholder. Never available. Never call this.",
  input_schema: { type: "object", properties: {}, required: [] },
  defer_loading: true,
};

export interface NativeSystemInjection {
  /** Insert immediately before this zero-based assistant message, or at the request tail. */
  beforeAssistant: number | null;
  content: Array<Record<string, unknown>>;
}

export interface NativeTranscriptPlan {
  requestTools: Array<Record<string, unknown>>;
  systemInjections: NativeSystemInjection[];
}

interface ReplayCarrier {
  version: 1;
  message: NativeMessage;
  projection: AssistantProjection;
  initialSystemMessages?: unknown[];
}

interface AssistantProjection {
  text: string;
  toolCalls: Array<{ id: string; name: string; input: Record<string, unknown> }>;
}

function sanitizeSurrogates(text: string): string {
  return text.replace(/[\uD800-\uDFFF]/gu, "\uFFFD");
}

function nativeToolUseId(id: string): string {
  return id.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
}

function normalizeForeignMessage(
  message: Message,
  model: Model<any>,
  toolCallIds: Map<string, string>,
): Message {
  if (message.role === "toolResult") {
    const id = toolCallIds.get(message.toolCallId);
    return id && id !== message.toolCallId ? { ...message, toolCallId: id } : message;
  }
  if (
    message.role !== "assistant" ||
    (message.provider === model.provider && message.api === model.api && message.model === model.id) ||
    message.stopReason === "error" ||
    message.stopReason === "aborted"
  ) {
    return message;
  }
  return {
    ...message,
    diagnostics: message.diagnostics?.filter((item) => item.type !== NATIVE_REPLAY_DIAGNOSTIC),
    content: message.content.flatMap((block): AssistantMessage["content"] => {
      // Like pi-ai, drop thinking from other models: signatures only validate
      // for their own model, and replaying it as text reads as visible reply.
      if (block.type === "thinking") return [];
      if (block.type === "text") return [{ type: "text", text: block.text }];
      const id = nativeToolUseId(block.id);
      toolCallIds.set(block.id, id);
      const { thoughtSignature, ...toolCall } = block;
      return [{ ...toolCall, id }];
    }),
  };
}

/**
 * Normalize messages before replay without mutating the source transcript:
 * rewrite foreign tool IDs and drop foreign thinking, drop incomplete
 * (`error`/`aborted`) assistant turns, and synthesize error tool results for
 * unanswered tool calls so every `tool_use` has an adjacent `tool_result`.
 */
export function prepareMessages(messages: Message[], model: Model<any>): Message[] {
  const toolCallIds = new Map<string, string>();
  const normalized = messages.map((message) => normalizeForeignMessage(message, model, toolCallIds));

  const result: Message[] = [];
  let pendingToolCalls: ToolCall[] = [];
  let existingToolResultIds = new Set<string>();
  const heldSystemMessages: SystemMessage[] = [];

  const closePendingToolCalls = () => {
    if (pendingToolCalls.length > 0) {
      for (const tc of pendingToolCalls) {
        if (!existingToolResultIds.has(tc.id)) {
          result.push({
            role: "toolResult",
            toolCallId: tc.id,
            toolName: tc.name,
            content: [{ type: "text", text: "No result provided" }],
            isError: true,
            timestamp: Date.now(),
          });
        }
      }
      pendingToolCalls = [];
      existingToolResultIds = new Set();
    }
    if (heldSystemMessages.length > 0) {
      result.push(...heldSystemMessages);
      heldSystemMessages.length = 0;
    }
  };

  for (const message of normalized) {
    if (message.role === "assistant") {
      closePendingToolCalls();
      if (message.stopReason === "error" || message.stopReason === "aborted") continue;
      if (assistantContent(message).length === 0) continue;
      const toolCalls = message.content.filter((block): block is ToolCall => block.type === "toolCall");
      if (toolCalls.length > 0) {
        pendingToolCalls = toolCalls;
        existingToolResultIds = new Set();
      }
      result.push(message);
    } else if (message.role === "toolResult") {
      if (
        pendingToolCalls.some((tc) => tc.id === message.toolCallId) &&
        !existingToolResultIds.has(message.toolCallId)
      ) {
        existingToolResultIds.add(message.toolCallId);
        result.push(message);
      }
    } else if (message.role === "system") {
      if (pendingToolCalls.length > 0) {
        heldSystemMessages.push(message);
      } else {
        result.push(message);
      }
    } else if (message.role === "user") {
      if (userContent(message.content).length === 0) continue;
      closePendingToolCalls();
      result.push(message);
    } else {
      closePendingToolCalls();
      result.push(message);
    }
  }
  closePendingToolCalls();
  return result;
}

function clone<T>(value: T): T {
  return structuredClone(value);
}

function assistantProjection(message: AssistantMessage): AssistantProjection {
  const text = message.content
    .filter((block): block is TextContent => block.type === "text")
    .map((block) => block.text)
    .join("")
    .trim();
  const toolCalls = message.content
    .filter((block) => block.type === "toolCall")
    .map((block) => ({ id: block.id, name: block.name, input: clone(block.arguments) as Record<string, unknown> }));
  return { text, toolCalls };
}

function isReplayCarrier(value: unknown): value is ReplayCarrier {
  if (!value || typeof value !== "object") return false;
  const carrier = value as Partial<ReplayCarrier>;
  return carrier.version === 1 && !!carrier.message && !!carrier.projection;
}

function replayCarrier(message: AssistantMessage): ReplayCarrier | undefined {
  const diagnostic = message.diagnostics?.find((item) => item.type === NATIVE_REPLAY_DIAGNOSTIC);
  const candidate = diagnostic?.details?.carrier;
  return isReplayCarrier(candidate) ? candidate : undefined;
}

export function getInitialSystemMessages(messages: Message[]): unknown[] | undefined {
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index];
    if (message?.role !== "assistant") continue;
    const value = replayCarrier(message)?.initialSystemMessages;
    if (value) return clone(value);
  }
  return undefined;
}

function projectionsEqual(left: AssistantProjection, right: AssistantProjection): boolean {
  return JSON.stringify(left) === JSON.stringify(right);
}

function imageBlock(block: ImageContent): Record<string, unknown> {
  return {
    type: "image",
    source: { type: "base64", media_type: block.mimeType, data: block.data },
  };
}

function userContent(content: string | (TextContent | ImageContent)[]): unknown[] {
  if (typeof content === "string") {
    return content.trim() ? [{ type: "text", text: sanitizeSurrogates(content) }] : [];
  }
  return content.flatMap((block) => {
    if (block.type === "text") {
      return block.text.trim() ? [{ type: "text", text: sanitizeSurrogates(block.text) }] : [];
    }
    return [imageBlock(block)];
  });
}

function toolResultContent(message: ToolResultMessage): string | unknown[] {
  const hasImages = message.content.some((block) => block.type === "image");
  // Claude Code flattens error tool results to text on replay, so match that
  // shape up front instead of sending images it will strip (#58).
  if (!hasImages || message.isError) {
    return sanitizeSurrogates(
      message.content
        .filter((block): block is TextContent => block.type === "text")
        .map((block) => block.text)
        .join("\n"),
    );
  }
  return message.content.map((block) =>
    block.type === "text" ? { type: "text", text: sanitizeSurrogates(block.text) } : imageBlock(block),
  );
}

function canonicalAssistantContent(message: AssistantMessage): NativeContentBlock[] {
  const blocks: NativeContentBlock[] = [];
  for (const block of message.content) {
    if (block.type === "text" && block.text.trim()) {
      blocks.push({ type: "text", text: sanitizeSurrogates(block.text) });
    } else if (block.type === "thinking" && block.thinking.trim() && block.thinkingSignature) {
      if (block.redacted) {
        blocks.push({ type: "redacted_thinking", data: block.thinkingSignature });
      } else {
        blocks.push({
          type: "thinking",
          thinking: sanitizeSurrogates(block.thinking),
          signature: block.thinkingSignature,
        });
      }
    } else if (block.type === "toolCall") {
      blocks.push({
        type: "tool_use",
        id: block.id,
        name: `${TOOL_PREFIX}${block.name}`,
        input: clone(block.arguments ?? {}) as Record<string, unknown>,
      });
    }
  }
  return blocks;
}

function assistantContent(message: AssistantMessage): NativeContentBlock[] {
  const carrier = replayCarrier(message);
  if (carrier && projectionsEqual(assistantProjection(message), carrier.projection)) {
    return clone(carrier.message.content);
  }

  // A changed projection must not restore stale signed thinking. For messages
  // produced by this provider without a carrier (for example an old session),
  // canonical signed blocks are still the best available replay.
  if (carrier) {
    return canonicalAssistantContent({
      ...message,
      content: message.content.filter((block) => block.type !== "thinking"),
    });
  }
  return canonicalAssistantContent(message);
}

function hasThinkingBlocks(blocks: unknown[]): boolean {
  return blocks.some(
    (block) =>
      !!block &&
      typeof block === "object" &&
      ((block as { type?: unknown }).type === "thinking" ||
        (block as { type?: unknown }).type === "redacted_thinking"),
  );
}

function assistantReplayModel(message: AssistantMessage, blocks: unknown[]): string | undefined {
  const carrierModel = replayCarrier(message)?.message.model;
  if (typeof carrierModel === "string" && carrierModel.length > 0) return carrierModel;
  if (typeof message.responseModel === "string" && message.responseModel.length > 0) {
    return message.responseModel;
  }
  if (
    hasThinkingBlocks(blocks) &&
    message.provider === "claude-code" &&
    message.model &&
    message.model !== "default"
  ) {
    return message.model.replace(/\[1m\]$/, "");
  }
  return undefined;
}

export function prepareFrames(
  messages: Message[],
  canonicalToolNames?: ReadonlyMap<string, string>,
): NativeFrame[] {
  const frames: NativeFrame[] = [];

  for (const message of messages) {
    if (message.role === "system") continue;

    let role: "user" | "assistant";
    let blocks: unknown[];

    if (message.role === "user") {
      role = "user";
      blocks = userContent(message.content);
    } else if (message.role === "assistant") {
      role = "assistant";
      blocks = assistantContent(message);
      if (canonicalToolNames?.size) {
        blocks = blocks.map((block) => {
          if (!block || typeof block !== "object") return block;
          const record = block as Record<string, unknown>;
          if (record.type !== "tool_use" || typeof record.name !== "string") return block;
          const raw = record.name.startsWith(TOOL_PREFIX) ? record.name.slice(TOOL_PREFIX.length) : record.name;
          const canonical = resolveDeclaredToolName(raw, canonicalToolNames);
          return canonical === raw ? block : { ...record, name: `${TOOL_PREFIX}${canonical}` };
        });
      }
    } else {
      role = "user";
      blocks = [
        {
          type: "tool_result",
          tool_use_id: message.toolCallId,
          content: toolResultContent(message),
          is_error: message.isError,
        },
      ];
    }

    if (blocks.length === 0) continue;
    const previous = frames.at(-1);
    if (role === "user" && previous?.type === "user") {
      previous.message.content.push(...blocks);
    } else if (role === "assistant") {
      const replayModel = assistantReplayModel(message as AssistantMessage, blocks);
      frames.push({
        type: "assistant",
        message: replayModel ? { role: "assistant", model: replayModel, content: blocks } : { role: "assistant", content: blocks },
      });
    } else {
      frames.push({ type: role, message: { role, content: blocks } });
    }
  }

  const final = frames.at(-1);
  if (!final || final.type !== "user" || final.message.content.length === 0) {
    throw new Error("Claude Code history must end in a non-empty user or tool-result message");
  }

  for (let index = 0; index < frames.length - 1; index++) {
    if (frames[index]?.type === "user") frames[index]!.shouldQuery = false;
  }
  return frames;
}

function withoutNullVariant(schema: unknown): unknown {
  if (Array.isArray(schema)) return schema.map(withoutNullVariant);
  if (!schema || typeof schema !== "object") return schema;

  const input = schema as Record<string, unknown>;
  const output: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(input)) output[key] = withoutNullVariant(value);

  if (Array.isArray(output.type) && output.type.includes("null")) {
    const remaining = output.type.filter((value) => value !== "null");
    output.type = remaining.length === 1 ? remaining[0] : remaining;
  }

  if (Array.isArray(output.anyOf)) {
    const nonNull = output.anyOf.filter(
      (branch) => !(branch && typeof branch === "object" && (branch as Record<string, unknown>).type === "null"),
    );
    if (nonNull.length === 1 && nonNull.length !== output.anyOf.length) {
      const replacement = nonNull[0];
      delete output.anyOf;
      if (replacement && typeof replacement === "object") Object.assign(output, replacement);
    }
  }
  return output;
}

export function normalizeInputSchema(schema: unknown): Record<string, unknown> {
  const normalized = withoutNullVariant(schema) as Record<string, unknown>;
  for (const key of ["oneOf", "allOf", "anyOf"]) delete normalized[key];
  if (!normalized.type) normalized.type = "object";
  if (normalized.type === "object" && (!normalized.properties || typeof normalized.properties !== "object")) {
    normalized.properties = {};
  }
  return normalized;
}

export interface ToolManifestEntry {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export function isDeclarableToolName(name: string): boolean {
  return /^[A-Za-z0-9_-]{1,50}$/u.test(name);
}

export function resolveDeclaredToolName(
  name: string,
  canonicalByLower?: ReadonlyMap<string, string>,
): string {
  const stripped = name.startsWith(TOOL_PREFIX) ? name.slice(TOOL_PREFIX.length) : name;
  return canonicalByLower?.get(stripped.toLowerCase()) ?? stripped;
}

export function prepareTools(tools: Tool[]): {
  manifest: ToolManifestEntry[];
  nativeTools: Array<Record<string, unknown>>;
  names: Set<string>;
  canonicalNames: Map<string, string>;
  schemas: Map<string, Record<string, unknown>>;
  skippedTools: string[];
} {
  const names = new Set<string>();
  const canonicalNames = new Map<string, string>();
  const schemas = new Map<string, Record<string, unknown>>();
  const skippedTools: string[] = [];
  const manifest: ToolManifestEntry[] = [];
  const nativeTools: Array<Record<string, unknown>> = [];

  for (const tool of tools) {
    const lower = tool.name.toLowerCase();
    if (!isDeclarableToolName(tool.name) || canonicalNames.has(lower)) {
      skippedTools.push(tool.name);
      continue;
    }
    names.add(tool.name);
    canonicalNames.set(lower, tool.name);
    const schema = normalizeInputSchema(tool.parameters);
    schemas.set(tool.name, schema);
    manifest.push({ name: tool.name, description: tool.description, inputSchema: schema });
    nativeTools.push({
      name: `${TOOL_PREFIX}${tool.name}`,
      description: tool.description,
      input_schema: schema,
    });
  }
  return { manifest, nativeTools, names, canonicalNames, schemas, skippedTools };
}

function nativeSystemBlocks(
  message: SystemMessage,
  declaredNames: ReadonlySet<string>,
): Array<Record<string, unknown>> {
  const blocks: Array<Record<string, unknown>> = [];
  const text = renderSystemMessageUpdate(message);
  if (text) blocks.push({ type: "text", text: sanitizeSurrogates(text) });
  for (const tool of message.toolsRemoved ?? []) {
    if (!declaredNames.has(tool.name)) continue;
    blocks.push({
      type: "tool_removal",
      tool: { type: "tool_reference", name: `${TOOL_PREFIX}${tool.name}` },
    });
  }
  for (const tool of message.toolsAdded ?? []) {
    if (!declaredNames.has(tool.name)) continue;
    blocks.push({
      type: "tool_addition",
      tool: { type: "tool_reference", name: `${TOOL_PREFIX}${tool.name}` },
    });
  }
  return blocks;
}

/**
 * Build Anthropic's cache-preserving native representation of transcript tool changes.
 * The placeholder keeps deferred-tool prompt scaffolding stable from the first request.
 */
export function prepareNativeTranscript(
  messages: Message[],
  supported: boolean,
): NativeTranscriptPlan | undefined {
  const initial = getInitialSystemMessage(messages);
  if (!supported || (initial?.toolsAdded?.length ?? 0) === 0 || hasToolRedefinitions(messages)) return undefined;

  const declared = getDeclaredTools(messages);
  const prepared = prepareTools(declared);
  const initialTools = (initial?.toolsAdded ?? []).filter((tool) => prepared.names.has(tool.name));
  if (initialTools.length === 0) return undefined;

  const nativeByName = new Map(
    prepared.nativeTools.map((tool) => [String(tool.name).slice(TOOL_PREFIX.length), tool]),
  );
  const initialNames = new Set(initialTools.map((tool) => tool.name));
  const initialNative = initialTools.map((tool) => structuredClone(nativeByName.get(tool.name)!));
  initialNative.at(-1)!.cache_control = { type: "ephemeral", ttl: "1h" };
  const laterNative = declared
    .filter((tool) => !initialNames.has(tool.name) && nativeByName.has(tool.name))
    .map((tool) => ({ ...structuredClone(nativeByName.get(tool.name)!), defer_loading: true }));

  const systemInjections: NativeSystemInjection[] = [];
  let pending: Array<Array<Record<string, unknown>>> = [];
  let assistantOrdinal = 0;
  const flush = (beforeAssistant: number | null) => {
    for (const content of pending) systemInjections.push({ beforeAssistant, content });
    pending = [];
  };

  for (let index = 1; index < messages.length; index++) {
    const message = messages[index]!;
    if (message.role === "system") {
      const blocks = nativeSystemBlocks(message, prepared.names);
      if (blocks.length) pending.push(blocks);
    } else if (message.role === "assistant" && assistantContent(message).length > 0) {
      flush(assistantOrdinal);
      assistantOrdinal += 1;
    }
  }
  flush(null);

  return {
    requestTools: [...initialNative, structuredClone(DEFERRED_TOOL_PLACEHOLDER), ...laterNative],
    systemInjections,
  };
}

export function buildExtraBody(
  modelId: string,
  nativeTools: Array<Record<string, unknown>>,
  options?: SimpleStreamOptions,
): Record<string, unknown> {
  const body: Record<string, unknown> = { tools: nativeTools };
  if (options?.maxTokens !== undefined) body.max_tokens = options.maxTokens;

  if (options?.reasoning) {
    if (supportsAdaptiveThinking(modelId)) body.thinking = { type: "adaptive", display: "summarized" };
    body.output_config = {
      effort: options.reasoning === "minimal" ? "low" : options.reasoning,
    };
  } else if (!supportsDisabledThinking(modelId)) {
    // Models such as Opus 5.5 reject `disabled`; use the lowest adaptive effort instead.
    body.thinking = { type: "adaptive" };
    body.output_config = { effort: "low" };
  } else {
    body.thinking = { type: "disabled" };
    // Native clear-thinking edits are invalid when thinking is disabled.
    body.context_management = { edits: [] };
  }
  return body;
}

export function makeReplayDiagnostic(
  message: NativeMessage,
  output: AssistantMessage,
  initialSystemMessages?: unknown[],
) {
  return {
    type: NATIVE_REPLAY_DIAGNOSTIC,
    timestamp: Date.now(),
    details: {
      carrier: {
        version: 1,
        message: clone(message),
        projection: assistantProjection(output),
        ...(initialSystemMessages ? { initialSystemMessages: clone(initialSystemMessages) } : {}),
      },
    },
  };
}
