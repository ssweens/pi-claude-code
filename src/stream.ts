import {
  calculateCost,
  collapseSystemMessages,
  createAssistantMessageEventStream,
  getCurrentSystemPrompt,
  getCurrentTools,
  getInitialSystemMessage,
  getSystemMessageText,
  type AssistantMessage,
  type AssistantMessageEventStream,
  type Model,
  type SimpleStreamOptions,
  type StopReason,
  type ThinkingContent,
  type ToolCall,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import { describeUsageCreditsRejection } from "./billing.ts";
import { runClaudeRequest } from "./claude-cli.ts";
import { nativeModel, supportsNativeToolChanges } from "./model-catalog.ts";
import type { AnthropicStreamEvent, NativeContentBlock, NativeMessage, NativeUsage } from "./native-types.ts";
import {
  buildExtraBody,
  getInitialSystemMessages,
  makeReplayDiagnostic,
  NATIVE_TOOL_CHANGES_BETA,
  prepareFrames,
  prepareMessages,
  prepareNativeTranscript,
  prepareTools,
  TOOL_PREFIX,
} from "./transcript.ts";

interface IndexedText {
  type: "text";
  text: string;
  nativeIndex: number;
}

interface IndexedThinking extends ThinkingContent {
  nativeIndex: number;
}

interface IndexedToolCall extends ToolCall {
  nativeIndex: number;
  partialJson: string;
}

type IndexedBlock = IndexedText | IndexedThinking | IndexedToolCall;

function emptyUsage(): AssistantMessage["usage"] {
  return {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 0,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

function mapStopReason(reason: string | null | undefined): {
  stopReason: StopReason;
  errorMessage?: string;
} {
  switch (reason) {
    case "end_turn":
    case "pause_turn":
    case "stop_sequence":
      return { stopReason: "stop" };
    case "max_tokens":
    case "model_context_window_exceeded":
      return { stopReason: "length" };
    case "tool_use":
      return { stopReason: "toolUse" };
    case "refusal":
      return { stopReason: "error", errorMessage: "The model refused to complete the request" };
    case "sensitive":
      return { stopReason: "error", errorMessage: "Provider stopped with: sensitive" };
    default:
      return { stopReason: "error", errorMessage: `Unhandled Claude Code stop reason: ${reason ?? "missing"}` };
  }
}

function parseArguments(raw: string, fallback: ToolCall["arguments"]): ToolCall["arguments"] {
  if (!raw.trim()) return fallback;
  try {
    const parsed = JSON.parse(raw) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as ToolCall["arguments"]) : fallback;
  } catch {
    return fallback;
  }
}

function updateUsage(output: AssistantMessage, model: Model<any>, usage: Partial<NativeUsage> | undefined): void {
  if (!usage) return;
  if (typeof usage.input_tokens === "number") output.usage.input = usage.input_tokens;
  if (typeof usage.output_tokens === "number") output.usage.output = usage.output_tokens;
  if (typeof usage.cache_read_input_tokens === "number") output.usage.cacheRead = usage.cache_read_input_tokens;
  if (typeof usage.cache_creation_input_tokens === "number") output.usage.cacheWrite = usage.cache_creation_input_tokens;
  const oneHour = usage.cache_creation?.ephemeral_1h_input_tokens;
  if (typeof oneHour === "number") output.usage.cacheWrite1h = oneHour;
  const thinking = usage.output_tokens_details?.thinking_tokens;
  if (typeof thinking === "number") output.usage.reasoning = thinking;
  output.usage.totalTokens =
    output.usage.input + output.usage.output + output.usage.cacheRead + output.usage.cacheWrite;
  calculateCost(model, output.usage);
}

function comparableContent(content: AssistantMessage["content"]): unknown[] {
  return content.map((block) => {
    if (block.type === "text") return { type: "text", text: block.text };
    if (block.type === "thinking") {
      return {
        type: "thinking",
        thinking: block.thinking,
        thinkingSignature: block.thinkingSignature,
        redacted: block.redacted,
      };
    }
    return { type: "toolCall", id: block.id, name: block.name, arguments: block.arguments };
  });
}

// Claude can name a tool that Pi never declared. Pi's agent loop answers that
// with a "not found" tool result the model can recover from, so the name passes
// through rather than failing the turn.
function piToolName(nativeName: string, canonicalToolNames?: ReadonlyMap<string, string>): string {
  const stripped = nativeName.startsWith(TOOL_PREFIX) ? nativeName.slice(TOOL_PREFIX.length) : nativeName;
  return canonicalToolNames?.get(stripped.toLowerCase()) ?? stripped;
}

function schemaTypes(schema: Record<string, unknown>): Set<string> {
  const types = new Set<string>();
  if (typeof schema.type === "string") types.add(schema.type);
  else if (Array.isArray(schema.type)) {
    for (const entry of schema.type) {
      if (typeof entry === "string") types.add(entry);
    }
  }
  return types;
}

function coerceSchemaValue(value: unknown, schema: Record<string, unknown> | undefined): unknown {
  if (!schema || typeof schema !== "object") return value;
  const expected = schemaTypes(schema);
  if (typeof value === "string" && (expected.has("array") || expected.has("object"))) {
    const trimmed = value.trim();
    if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
      try {
        const parsed: unknown = JSON.parse(trimmed);
        if (expected.has("array") && Array.isArray(parsed)) {
          return coerceSchemaValue(parsed, schema);
        }
        if (expected.has("object") && parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
          return coerceSchemaValue(parsed, schema);
        }
      } catch {
        // Leave unparseable JSON strings intact for tool-level validation errors.
      }
    }
  }
  if (Array.isArray(value) && schema.items && typeof schema.items === "object") {
    const itemSchema = schema.items as Record<string, unknown>;
    return value.map((item) => coerceSchemaValue(item, itemSchema));
  }
  if (
    value !== null &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    schema.properties &&
    typeof schema.properties === "object"
  ) {
    const properties = schema.properties as Record<string, unknown>;
    const record = value as Record<string, unknown>;
    let changed = false;
    const out: Record<string, unknown> = {};
    for (const [key, propValue] of Object.entries(record)) {
      const propSchema = properties[key];
      const next =
        propSchema && typeof propSchema === "object"
          ? coerceSchemaValue(propValue, propSchema as Record<string, unknown>)
          : propValue;
      if (next !== propValue) changed = true;
      out[key] = next;
    }
    return changed ? out : value;
  }
  return value;
}

function coerceToolArguments(
  args: ToolCall["arguments"],
  toolName: string,
  toolSchemas?: ReadonlyMap<string, Record<string, unknown>>,
): ToolCall["arguments"] {
  const schema = toolSchemas?.get(toolName);
  if (!schema || !args || typeof args !== "object") return args;
  return coerceSchemaValue(args, schema) as ToolCall["arguments"];
}

function resolveSessionCwd(options?: SimpleStreamOptions): string {
  const candidate = (options as { cwd?: unknown } | undefined)?.cwd;
  return typeof candidate === "string" && candidate.trim().length > 0 ? candidate : process.cwd();
}

function nativeContent(
  content: NativeContentBlock[],
  canonicalToolNames?: ReadonlyMap<string, string>,
  toolSchemas?: ReadonlyMap<string, Record<string, unknown>>,
): AssistantMessage["content"] {
  const converted: AssistantMessage["content"] = [];
  for (const block of content) {
    if (block.type === "text") {
      converted.push({ type: "text", text: block.text });
    } else if (block.type === "thinking") {
      converted.push({
        type: "thinking",
        thinking: block.thinking,
        thinkingSignature: block.signature,
      });
    } else if (block.type === "redacted_thinking") {
      converted.push({
        type: "thinking",
        thinking: "[Reasoning redacted]",
        thinkingSignature: block.data,
        redacted: true,
      });
    } else if (block.type === "tool_use") {
      const name = piToolName(block.name, canonicalToolNames);
      converted.push({
        type: "toolCall",
        id: block.id,
        name,
        arguments: coerceToolArguments((block.input ?? {}) as ToolCall["arguments"], name, toolSchemas),
      });
    }
  }
  return converted;
}

class EventTranslator {
  private readonly nativeToContent = new Map<number, number>();
  private sawContentEvent = false;
  private readonly model: Model<any>;
  private readonly output: AssistantMessage;
  private readonly stream: AssistantMessageEventStream;
  private readonly canonicalToolNames?: ReadonlyMap<string, string>;
  private readonly toolSchemas?: ReadonlyMap<string, Record<string, unknown>>;

  constructor(
    model: Model<any>,
    output: AssistantMessage,
    stream: AssistantMessageEventStream,
    canonicalToolNames?: ReadonlyMap<string, string>,
    toolSchemas?: ReadonlyMap<string, Record<string, unknown>>,
  ) {
    this.model = model;
    this.output = output;
    this.stream = stream;
    this.canonicalToolNames = canonicalToolNames;
    this.toolSchemas = toolSchemas;
  }

  event(event: AnthropicStreamEvent): void {
    switch (event.type) {
      case "message_start":
        if (event.message.id) this.output.responseId = event.message.id;
        if (event.message.model) this.output.responseModel = event.message.model;
        updateUsage(this.output, this.model, event.message.usage);
        break;
      case "content_block_start":
        this.startBlock(event.index, event.content_block);
        break;
      case "content_block_delta":
        this.delta(event.index, event.delta);
        break;
      case "content_block_stop":
        this.stopBlock(event.index);
        break;
      case "message_delta": {
        if (event.delta.stop_reason) {
          this.output.rawStopReason = event.delta.stop_reason;
          const mapped = mapStopReason(event.delta.stop_reason);
          this.output.stopReason = mapped.stopReason;
          this.output.errorMessage = mapped.errorMessage;
        }
        updateUsage(this.output, this.model, event.usage);
        break;
      }
    }
  }

  finish(
    message: NativeMessage,
    usage: NativeUsage,
    initialSystemMessages?: unknown[],
  ): void {
    const authoritative = nativeContent(message.content, this.canonicalToolNames, this.toolSchemas);
    if (!this.sawContentEvent) {
      this.emitComplete(authoritative);
    } else if (JSON.stringify(comparableContent(this.output.content)) !== JSON.stringify(comparableContent(authoritative))) {
      throw new Error("Claude Code final response differs from its incremental stream");
    }

    if (message.id) this.output.responseId = message.id;
    if (message.model) this.output.responseModel = message.model;
    updateUsage(this.output, this.model, usage);
    this.output.rawStopReason = message.stop_reason ?? undefined;
    const mapped = mapStopReason(message.stop_reason);
    this.output.stopReason = mapped.stopReason;
    this.output.errorMessage = mapped.errorMessage;
    this.output.diagnostics = [
      ...(this.output.diagnostics ?? []),
      makeReplayDiagnostic(message, this.output, initialSystemMessages) as never,
    ];
  }

  private startBlock(nativeIndex: number, native: NativeContentBlock): void {
    this.sawContentEvent = true;
    const contentIndex = this.output.content.length;
    this.nativeToContent.set(nativeIndex, contentIndex);
    if (native.type === "text") {
      this.output.content.push({ type: "text", text: native.text ?? "", nativeIndex } as IndexedText);
      this.stream.push({ type: "text_start", contentIndex, partial: this.output });
    } else if (native.type === "thinking") {
      this.output.content.push({
        type: "thinking",
        thinking: native.thinking ?? "",
        thinkingSignature: native.signature ?? "",
        nativeIndex,
      } as IndexedThinking);
      this.stream.push({ type: "thinking_start", contentIndex, partial: this.output });
    } else if (native.type === "redacted_thinking") {
      this.output.content.push({
        type: "thinking",
        thinking: "[Reasoning redacted]",
        thinkingSignature: native.data,
        redacted: true,
        nativeIndex,
      } as IndexedThinking);
      this.stream.push({ type: "thinking_start", contentIndex, partial: this.output });
    } else if (native.type === "tool_use") {
      const name = piToolName(native.name, this.canonicalToolNames);
      this.output.content.push({
        type: "toolCall",
        id: native.id,
        name,
        arguments: coerceToolArguments((native.input ?? {}) as ToolCall["arguments"], name, this.toolSchemas),
        nativeIndex,
        partialJson: "",
      } as IndexedToolCall);
      this.stream.push({ type: "toolcall_start", contentIndex, partial: this.output });
    }
  }

  private delta(nativeIndex: number, delta: Extract<AnthropicStreamEvent, { type: "content_block_delta" }>["delta"]): void {
    const contentIndex = this.nativeToContent.get(nativeIndex);
    if (contentIndex === undefined) return;
    const block = this.output.content[contentIndex] as IndexedBlock | undefined;
    if (!block) return;

    if (delta.type === "text_delta" && block.type === "text") {
      block.text += delta.text;
      this.stream.push({ type: "text_delta", contentIndex, delta: delta.text, partial: this.output });
    } else if (delta.type === "thinking_delta" && block.type === "thinking") {
      block.thinking += delta.thinking;
      this.stream.push({ type: "thinking_delta", contentIndex, delta: delta.thinking, partial: this.output });
    } else if (delta.type === "signature_delta" && block.type === "thinking") {
      block.thinkingSignature = (block.thinkingSignature ?? "") + delta.signature;
    } else if (delta.type === "input_json_delta" && block.type === "toolCall") {
      block.partialJson += delta.partial_json;
      block.arguments = parseArguments(block.partialJson, block.arguments);
      this.stream.push({ type: "toolcall_delta", contentIndex, delta: delta.partial_json, partial: this.output });
    }
  }

  private stopBlock(nativeIndex: number): void {
    const contentIndex = this.nativeToContent.get(nativeIndex);
    if (contentIndex === undefined) return;
    const block = this.output.content[contentIndex] as IndexedBlock | undefined;
    if (!block) return;
    delete (block as Partial<IndexedBlock>).nativeIndex;
    if (block.type === "text") {
      this.stream.push({ type: "text_end", contentIndex, content: block.text, partial: this.output });
    } else if (block.type === "thinking") {
      this.stream.push({ type: "thinking_end", contentIndex, content: block.thinking, partial: this.output });
    } else {
      block.arguments = coerceToolArguments(
        parseArguments(block.partialJson, block.arguments),
        block.name,
        this.toolSchemas,
      );
      delete (block as Partial<IndexedToolCall>).partialJson;
      this.stream.push({ type: "toolcall_end", contentIndex, toolCall: block, partial: this.output });
    }
  }

  private emitComplete(content: AssistantMessage["content"]): void {
    for (const source of content) {
      const contentIndex = this.output.content.length;
      if (source.type === "text") {
        this.output.content.push({ ...source });
        this.stream.push({ type: "text_start", contentIndex, partial: this.output });
        if (source.text) this.stream.push({ type: "text_delta", contentIndex, delta: source.text, partial: this.output });
        this.stream.push({ type: "text_end", contentIndex, content: source.text, partial: this.output });
      } else if (source.type === "thinking") {
        this.output.content.push({ ...source });
        this.stream.push({ type: "thinking_start", contentIndex, partial: this.output });
        if (source.thinking && !source.redacted) {
          this.stream.push({ type: "thinking_delta", contentIndex, delta: source.thinking, partial: this.output });
        }
        this.stream.push({ type: "thinking_end", contentIndex, content: source.thinking, partial: this.output });
      } else {
        this.output.content.push({ ...source });
        this.stream.push({ type: "toolcall_start", contentIndex, partial: this.output });
        const json = JSON.stringify(source.arguments);
        if (json) this.stream.push({ type: "toolcall_delta", contentIndex, delta: json, partial: this.output });
        this.stream.push({ type: "toolcall_end", contentIndex, toolCall: source, partial: this.output });
      }
    }
  }
}

export function normalizeError(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  const usageCredits = describeUsageCreditsRejection(message);
  if (usageCredits) return usageCredits;
  if (/prompt is too long|context(?:_| )length|context window exceeded|too many input tokens/iu.test(message)) {
    return `context_length_exceeded: ${message}`;
  }
  return message;
}

export function streamClaudeCode(
  model: Model<any>,
  sourceContext: TranscriptContext,
  options?: SimpleStreamOptions,
): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();
  const output: AssistantMessage = {
    role: "assistant",
    content: [],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: emptyUsage(),
    stopReason: "pending",
    timestamp: Date.now(),
  };

  void (async () => {
    try {
      const context = { ...sourceContext, messages: prepareMessages(sourceContext.messages, model) };
      const nativeTranscript = prepareNativeTranscript(
        context.messages,
        supportsNativeToolChanges(model.id),
      );
      const transcript = nativeTranscript ? context : collapseSystemMessages(context);
      const initialSystem = getInitialSystemMessage(transcript.messages);
      const systemPrompt = nativeTranscript
        ? initialSystem
          ? getSystemMessageText(initialSystem)
          : ""
        : getCurrentSystemPrompt(transcript.messages);
      const tools = getCurrentTools(transcript.messages);
      const preparedTools = prepareTools(tools);
      const frames = prepareFrames(transcript.messages, preparedTools.canonicalNames);
      const initialSystemMessages = getInitialSystemMessages(transcript.messages);
      const effectiveOptions =
        options?.maxTokens !== undefined || !(model.maxTokens > 0)
          ? options
          : { ...options, maxTokens: model.maxTokens };
      const extraBody = buildExtraBody(
        model.id,
        nativeTranscript?.requestTools ?? preparedTools.nativeTools,
        effectiveOptions,
      );
      const translator = new EventTranslator(
        model,
        output,
        stream,
        preparedTools.canonicalNames,
        preparedTools.schemas,
      );

      stream.push({ type: "start", partial: output });
      const response = await runClaudeRequest({
        model: nativeModel(model.id),
        cwd: resolveSessionCwd(options),
        frames,
        systemPrompt,
        manifest: preparedTools.manifest,
        extraBody,
        signal: options?.signal,
        timeoutMs: options?.timeoutMs,
        env: options?.env,
        initialSystemMessages,
        nativeSystemInjections: nativeTranscript?.systemInjections,
        betas: nativeTranscript ? [NATIVE_TOOL_CHANGES_BETA] : undefined,
        sessionId: options?.cacheRetention === "none" ? undefined : options?.sessionId,
        onEvent: (event) => translator.event(event),
      });
      translator.finish(response.message, response.usage, response.initialSystemMessages);
      output.providerThinkingLevel = options?.reasoning;
      output.diagnostics = [
        ...(output.diagnostics ?? []),
        {
          type: "claude-code.turn-relay",
          timestamp: Date.now(),
          details: response.relay as never,
        },
        ...(response.rateLimit
          ? [
              {
                type: "claude-code.rate-limit",
                timestamp: Date.now(),
                details: response.rateLimit as never,
              },
            ]
          : []),
      ];

      if (output.stopReason === "error" || output.stopReason === "aborted" || output.stopReason === "pending") {
        throw new Error(output.errorMessage || `Claude Code ended with ${output.stopReason}`);
      }
      stream.push({ type: "done", reason: output.stopReason, message: output });
      stream.end();
    } catch (error) {
      output.stopReason = options?.signal?.aborted ? "aborted" : "error";
      output.errorMessage = normalizeError(error);
      for (const block of output.content) {
        delete (block as Partial<IndexedBlock>).nativeIndex;
        delete (block as Partial<IndexedToolCall>).partialJson;
      }
      stream.push({ type: "error", reason: output.stopReason, error: output });
      stream.end();
    }
  })();

  return stream;
}
