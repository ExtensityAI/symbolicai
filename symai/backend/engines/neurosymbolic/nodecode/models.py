"""Nodecode chat completions wire models (OpenAI-compatible endpoint).

Locked against https://api.nodecode.ai/v1/chat/completions
Model facts and pricing from https://api.nodecode.ai/v1/models at API_PINNED.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from symai.backend.request import EngineAPIRequest, EngineRequestPayload, EngineResponsePayload
from symai.backend.usage import ModelPricing

API_PINNED = "2026-12-10"


@dataclass(frozen=True)
class NodecodeModelSpec:
    context_tokens: int
    response_tokens: int
    reasoning: bool
    vision: bool
    pricing: ModelPricing | None


NODECODE_MODEL_SPECS = {
    "nodecode-cyber-v1": NodecodeModelSpec(
        context_tokens=1_048_576,
        response_tokens=131_072,
        reasoning=True,
        vision=True,
        pricing=ModelPricing(input=0.33, output=1.32, cached_input=0.009),
    ),
}

SUPPORTED_CHAT_MODELS = [
    f"nodecode:{model}" for model, spec in NODECODE_MODEL_SPECS.items() if not spec.reasoning
]
SUPPORTED_REASONING_MODELS = [
    f"nodecode:{model}" for model, spec in NODECODE_MODEL_SPECS.items() if spec.reasoning
]
SUPPORTED_NODECODE_MODELS = [f"nodecode:{model}" for model in NODECODE_MODEL_SPECS]


def nodecode_strip_prefix(model_name: str) -> str:
    if model_name.startswith("nodecode:"):
        return model_name.removeprefix("nodecode:")
    return model_name


def nodecode_model_spec_for(model: str) -> NodecodeModelSpec:
    model_id = nodecode_strip_prefix(model)
    try:
        return NODECODE_MODEL_SPECS[model_id]
    except KeyError as e:
        msg = f"Unsupported Nodecode model: {model}. Supported: {SUPPORTED_NODECODE_MODELS}"
        raise ValueError(msg) from e


class NodecodeToolCallFunction(EngineRequestPayload):
    name: str
    arguments: str


class NodecodeToolCall(EngineRequestPayload):
    id: str
    type: Literal["function"]
    function: NodecodeToolCallFunction | None = None


class NodecodeMessage(EngineRequestPayload):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    # NOTE: assistant tool-call messages carry content=null; exclude_none omits it from
    # the wire body when replaying conversations.
    content: str | list[dict[str, JsonValue]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[NodecodeToolCall] | None = None


class NodecodePayload(EngineRequestPayload):
    messages: list[NodecodeMessage]
    model: str
    frequency_penalty: float | int | None = None
    logit_bias: dict[str, float | int] | None = None
    logprobs: bool | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    n: int | None = Field(default=None, gt=0)
    parallel_tool_calls: bool | None = None
    presence_penalty: float | int | None = None
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    response_format: dict[str, JsonValue] | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool | None = None
    stream_options: dict[Literal["include_usage"], bool] | None = Field(
        default=None,
        min_length=1,
        max_length=1,
    )
    temperature: float | int | None = Field(default=None, ge=0, le=2)
    tool_choice: Literal["none", "auto", "required"] | dict[str, JsonValue] | None = None
    tools: list[dict[str, JsonValue]] | None = None
    top_logprobs: int | None = Field(default=None, ge=0)
    top_p: float | int | None = Field(default=None, ge=0, le=1)
    user: str | None = None


class NodecodeOptions(EngineRequestPayload):
    extra_headers: dict[str, str] | None = None
    extra_query: dict[str, JsonValue] | None = None
    extra_body: dict[str, JsonValue] | None = None
    timeout: float | None = None


NodecodeRequest = EngineAPIRequest[
    NodecodePayload,
    NodecodeOptions,
]


class NodecodePromptTokensDetails(EngineResponsePayload):
    cached_tokens: int | None = None
    created_cache_tokens: int | None = None


class NodecodeCompletionTokensDetails(EngineResponsePayload):
    reasoning_tokens: int | None = None


class NodecodeUsage(EngineResponsePayload):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: NodecodePromptTokensDetails | None = None
    completion_tokens_details: NodecodeCompletionTokensDetails | None = None


class NodecodeToolCallResult(EngineResponsePayload):
    id: str
    type: str
    function: NodecodeToolCallFunction | None = None
    index: int | None = None


class NodecodeResponseMessage(EngineResponsePayload):
    role: str
    # NOTE: null content is valid on assistant tool-call messages, and the key may be
    # absent entirely there; a text answer without content is a malformed response.
    content: str | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None
    refusal: str | None = None
    tool_calls: list[NodecodeToolCallResult] | None = None

    @model_validator(mode="after")
    def require_content_or_tool_calls(self):
        if self.content is None and not self.tool_calls:
            msg = "Nodecode response message requires content when no tool calls are present."
            raise ValueError(msg)
        return self


class NodecodeChoice(EngineResponsePayload):
    index: int
    message: NodecodeResponseMessage
    finish_reason: str | None = None


class NodecodeResponse(EngineResponsePayload):
    choices: list[NodecodeChoice] = Field(min_length=1)
    # NOTE: MetadataTracker reads raw_output.usage for token accounting; streaming
    # requests force stream_options.include_usage so the final chunk carries it.
    usage: NodecodeUsage
