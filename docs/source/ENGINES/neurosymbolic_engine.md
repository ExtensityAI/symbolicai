# Neuro-Symbolic Engine

The **neuro-symbolic** engine is our generic wrapper around large language models (LLMs) that support prompts, function/tool calls, vision tokens, token‐counting/truncation, etc.

## Architecture

Each provider lives in its own folder under `symai/backend/engines/neurosymbolic/<provider>/` with an `engine.py` (the `Engine` subclass), a `models.py` (pydantic wire models plus the model spec table), and a `stream.py` (SSE adapter). There are **no vendor SDKs**: every provider is called over raw REST through the shared `httpx` transport in `symai/backend/transport.py` (connection pooling, retries, SSE parsing). Every engine follows the same forward pipeline: `build_request` → `call_request` → `parse_response`, where the request/response payloads are validated against the pydantic wire models in `models.py` (subclasses of `EngineRequestPayload` / `EngineResponsePayload` from `symai/backend/request.py`).

The neuro-symbolic engines are `OpenAIEngine`, `AnthropicEngine`, `GoogleEngine`, `DeepseekEngine`, `CerebrasEngine`, `GroqEngine`, `OpenRouterEngine`, `OrcaRouterEngine`, and `NodecodeEngine`, plus the local `LlamaCppEngine` and `VLLMEngine`. Engine selection is driven by the `NEUROSYMBOLIC_ENGINE_MODEL` config key: canonical model IDs are **provider-prefixed** (`openai:gpt-5.4`, `anthropic:claude-sonnet-4-6`, `gemini:gemini-2.5-pro`, `deepseek:deepseek-v4-pro`, `cerebras:gpt-oss-120b`, `groq:openai/gpt-oss-120b`, `openrouter:moonshotai/kimi-k2.5`, `orcarouter:orcarouter/auto`, `nodecode:nodecode-cyber-v1`). The prefix is required - it selects the provider; shared names like `gpt-oss-120b` exist on both Cerebras and Groq.

Depending on which backend you configure (OpenAI/GPT, Claude, Gemini, Deepseek, Groq, Cerebras, …), a few things must be handled differently:

* GPT-family (OpenAI) and most backends accept the usual `max_tokens`, `temperature`, etc., out of the box. Reasoning models (picked by name, e.g. `openai:o3`) drop sampling parameters and default to a `reasoning` effort instead.
* Claude (Anthropic), Gemini (Google), Deepseek, Groq, and Cerebras can return an internal "thinking trace" when you enable it.
* Local engines (`llama.cpp`, vLLM) do *not* support token counting, JSON format enforcement, or vision inputs in the same way as the hosted backends.
* Token‐truncation and streaming are handled automatically but may vary in behavior by engine.

> ❗️**NOTE**❗️the most accurate documentation is the _code_, so be sure to check out the tests. Look for the `mandatory` mark since those are the features that were tested and are guaranteed to work.

---

## Basic Query

```python
from symai import Symbol, Expression

# A one-off question
res = Symbol("Hello, world!").query("Translate to German.")
print(res.value)
# → "Hallo, Welt!"
```

Under the hood this uses the `neurosymbolic` engine.

---

## Raw LLM Response

If you need the raw LLM response object, use `raw_output=True`. The raw output is the engine's validated pydantic wire model (a subclass of `EngineResponsePayload` from `symai/backend/request.py`) — e.g. `OpenAIResponse`, `AnthropicResponse`, or `GoogleResponse` from the provider's `models.py`:

```python
from symai import Expression

raw = Expression.prompt("What is the capital of France?", raw_output=True)
# raw.value is the provider's wire response model, e.g. OpenAIResponse
# (with .output items and .usage) or AnthropicResponse (with .content blocks)
```

---

## Function/Tool Calls

Models that support function calls (OpenAI, Claude, Gemini, …) can dispatch to your `symai.components.Function` definitions:

```python
from symai.components import Function

tools = [{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Get current temperature for a location.",
    "parameters": {
      "type": "object",
      "properties": {
        "location": {"type": "string"}
      },
      "required": ["location"]
    }
  }
}]

fn = Function(
  "Choose and call the appropriate function",
  tools=tools
)

# OpenAI-style tool call (Responses API wire shape)
resp = fn("What's the temperature in Bogotá, Colombia?", raw_output=True)
# resp is an OpenAIResponse; tool calls appear as output items:
calls = [item for item in resp.output if item.type == "function_call"]
assert calls[0].name == "get_weather"
```

For Claude the API shapes differ slightly:

```python
tools = [
  {
    "name": "get_stock_price",
    "description": "Get stock price for a ticker.",
    "input_schema": { … }
  }
]
fn = Function("Pick a function", tools=tools)

# Enable thinking trace (see next section) if needed
resp = fn("What's the S&P 500 today?", raw_output=True, thinking=thinking, max_tokens=16000)
# resp is an AnthropicResponse; tool calls are content blocks of type "tool_use":
blocks = [b for b in resp.content if b.type == "tool_use"]
assert blocks[0].name == "get_stock_price"
```

---

## Thinking Trace (Claude, Gemini, Deepseek, Groq, Cerebras, OpenAI, OpenRouter, OrcaRouter, Nodecode)

Some engines (Anthropic's Claude, Google's Gemini, Deepseek, Groq, Cerebras, OpenAI reasoning models, OpenRouter, OrcaRouter, Nodecode) can return an internal **thinking trace** that shows how they arrived at an answer. To get it, you must:

1. Pass `return_metadata=True`.
2. Pass a `thinking=` configuration if required.
3. Inspect `metadata["thinking"]` after the call.

### Claude (Anthropic)

```python
from symai import Symbol

thinking = {"budget_tokens": 4092}

# anthropic:claude-sonnet-4-6
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      return_metadata=True,
      thinking=thinking,
      max_tokens=16_000
    )
print(res)
print(metadata["thinking"])
```

### Claude Adaptive Thinking (Runtime)

Anthropic adaptive thinking (`thinking={"type": "adaptive", "effort": ...}`) is available at runtime for models whose spec enables it:

- `claude-fable-5-1`
- `claude-fable-5`
- `claude-opus-5-5`
- `claude-opus-5`
- `claude-sonnet-5-5`
- `claude-sonnet-5`
- `claude-opus-4-8`
- `claude-opus-4-7`
- `claude-opus-4-6`
- `claude-sonnet-4-6`

```python
from symai import Symbol

res, metadata = Symbol("Topic: Disneyland").query(
    "Write a dystopic take on the topic.",
    model="anthropic:claude-opus-4-6",
    return_metadata=True,
    thinking={"type": "adaptive", "effort": "medium"},
)
print(res)
print(metadata["thinking"])
```

If `thinking={"type":"adaptive"}` is used on a model that does not support it, SymbolicAI logs a
warning through the `symai` logger and falls back to manual thinking
(`{"type":"enabled","budget_tokens":...}`). This is runtime behavior and not a
`symai.config.json` key.

`thinking={"type": "disabled"}` (or `{"type": "between_tools"}`) is translated per model. On `claude-fable-5`, `claude-fable-5-1`
and `claude-opus-5-5` thinking is always on, so the parameter is omitted (with a warning) and the
requested `effort` is still sent. On `claude-sonnet-5-5` it becomes `{"type": "between_tools"}`,
which the API accepts only at effort `high` or lower; at `xhigh`/`max` the parameter is omitted
with a warning. `claude-opus-5-5` defaults to effort `medium` (the others to `high`), so pass the
effort you want explicitly. These three models also reject forced `tool_choice` (`any`/`tool`)
with an HTTP 400 — use `tool_choice` `auto` with strict tools, or `response_format`
`json_schema` (sent as `output_config.format`) for structured output.

### Gemini (Google)

Two ways to enable thinking — a **token budget** (exact cap) or a **preset level** (`"low"`, `"medium"`, `"high"`):

```python
from symai import Symbol

# Option 1: token budget (fine-grained control)
thinking = {"thinking_budget": 1024}

# Option 2: preset level (simpler, recommended for gemini-3+)
thinking = {"thinking_level": "high"}

# gemini:gemini-2.5-pro, gemini:gemini-2.5-flash, gemini:gemini-3.5-flash,
# gemini:gemini-3.8-flash, gemini:gemini-3.5-flash-lite,
# gemini:gemini-3.1-pro-preview, gemini:gemini-3-flash-preview
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      return_metadata=True,
      thinking=thinking
    )
print(res)
print(metadata["thinking"])
```

`thinking_level` is validated locally where the model's levels are known: `gemini-3.8-flash`
accepts `low`, `medium`, `high` (default `medium`; `minimal` is an API error) and
`gemini-3.5-flash-lite` accepts `minimal`, `low`, `medium`, `high` (default `minimal`).

### Deepseek

```python
from symai import Symbol

# deepseek:deepseek-v4-pro or deepseek:deepseek-v4-flash
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      return_metadata=True
    )
print(res)
print(metadata["thinking"])
```

Deepseek models return the trace in the message's `reasoning_content` field, which the engine surfaces as `metadata["thinking"]`.

### Groq
```python
from symai import Symbol

# groq:openai/gpt-oss-120b or groq:openai/gpt-oss-20b
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      return_metadata=True
    )
print(res)
print(metadata["thinking"])
```

### Cerebras

```python
from symai import Symbol

# cerebras:gpt-oss-120b, cerebras:gemma-4-31b, cerebras:zai-glm-4.7
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      return_metadata=True,
      reasoning_effort="medium",   # forwarded as Cerebras reasoning_effort
      disable_reasoning=False      # forwarded as disable_reasoning
    )
print(res)
print(metadata["thinking"])
```

`reasoning_effort` is validated against the model's supported values (`("low", "medium", "high")` for `gpt-oss-120b` and `gemma-4-31b`; `("none", "low", "medium", "high")` for `zai-glm-4.7`) and raises `ValueError` on an unsupported value. For Cerebras backends, `symai` collects the reasoning trace from either the dedicated `reasoning` field on the message (when present) or from `<think>…</think>` blocks embedded in the content. In both cases the trace is exposed as `metadata["thinking"]` and removed from the final user-facing text.

### OpenAI (reasoning models)

OpenAI reasoning models are picked by name — there is a single `OpenAIEngine` talking to the `/v1/responses` endpoint:

```python
from symai import Symbol

# openai:o3, openai:o3-pro, openai:gpt-5.4, openai:gpt-5.5, openai:gpt-5.6-sol, openai:gpt-6-astra,
# openai:gpt-6.1-sol, openai:gpt-6-luna, ...
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      model="openai:o3",
      return_metadata=True,
      reasoning={"effort": "medium"}  # optional: low, medium, high (GPT-6 models also xhigh, max)
    )
print(res)
print(metadata["thinking"])
```

For reasoning models (`o3`, `o3-pro`, `gpt-5.4*`, `gpt-5.5*`, `gpt-5.6-*`, `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6-luna`), the thinking trace is extracted from the reasoning summary items in the response output. Sampling parameters (`temperature`, `top_p`) are dropped for these models; the `pro` models (`o3-pro`, `gpt-5.4-pro`, `gpt-5.5-pro`) default to `{"effort": "high"}`, all other reasoning models to `{"effort": "medium"}`. `gpt-6-astra` and `gpt-6.1-sol` accept `low`, `medium`, `high`, `xhigh` and `max`; `gpt-6-luna` also accepts `none`. Anything else is rejected locally (it is an HTTP 400 at the API). Explicit prompt-cache breakpoints (`prompt_cache_options` mode `explicit`, at most four writes per request) are available on the GPT-5.6 and GPT-6 models; cache writes bill at 1.25x the input rate and reads at 0.1x (0.05x on `gpt-6.1-sol`).

### OpenRouter

```python
from symai import Symbol

# openrouter:moonshotai/kimi-k2.5
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      return_metadata=True
    )
print(res)
print(metadata.get("thinking", "No thinking trace available"))
```

OpenRouter backends provide access to multiple model providers through a unified API gateway. The engine automatically handles model routing and supports provider-specific features when available. Token counting is not implemented for OpenRouter models, similar to Groq and Cerebras engines.

### OrcaRouter

```python
from symai import Symbol

# orcarouter:orcarouter/auto
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      return_metadata=True
    )
print(res)
print(metadata.get("thinking", "No thinking trace available"))
```

[OrcaRouter](https://www.orcarouter.ai) is an OpenAI-compatible model routing gateway that exposes 150+ models from OpenAI, Anthropic, Google, DeepSeek, Qwen, MiniMax, xAI, and others behind a single endpoint and API key. The `orcarouter:orcarouter/auto` model is the gateway's default router — it selects the best underlying model for each request. Since billing and the effective context window follow the routed model, the spec table lists conservative token defaults for pre-flight accounting and no fixed per-token pricing. Token counting is not implemented for OrcaRouter models, similar to the OpenRouter, Groq, and Cerebras engines.

### Nodecode

```python
from symai import Symbol

# nodecode:nodecode-cyber-v1
res, metadata = Symbol("Topic: Disneyland") \
    .query(
      "Write a dystopic take on the topic.",
      return_metadata=True
    )
print(res)
print(metadata.get("thinking", "No thinking trace available"))
```

[Nodecode](https://nodecode.ai/docs/cyber) provides an OpenAI-compatible Chat Completions endpoint (`https://api.nodecode.ai/v1/chat/completions`) serving `nodecode-cyber-v1` (1M context window, 128K max output, reasoning, vision, tool calling, and automatic prefix caching; API keys use the `sk-nc-` prefix). Set `NEUROSYMBOLIC_ENGINE_MODEL="nodecode:nodecode-cyber-v1"` and `NEUROSYMBOLIC_ENGINE_API_KEY` (or `NODECODE_API_KEY` in `.env` for live engine tests). Token counting is not implemented for Nodecode models, similar to the OpenRouter, OrcaRouter, Groq, and Cerebras engines.

---

## JSON‐Only Responses

To force the model to return valid JSON and have `symai` validate it:

```python
import json
from symai import Expression

admin_role = "system"  # or "developer" for non-GPT backends

resp = Expression.prompt(
  message=[
    {"role": admin_role, "content": "You output valid JSON."},
    {"role": "user", "content": (
       "Who won the world series in 2020?"
       " Return as { 'team':'str','year':int,'coach':'str' }"
    )}
  ],
  response_format={"type": "json_object"},
  suppress_verbose_output=True
)
data = json.loads(resp.value)
# data == {"team":"Los Angeles Dodgers", "year":2020, "coach":"Dave Roberts"}
```

### Groq JSON mode caveat

Groq currently has a quirk (arguably a bug) when combining JSON Object Mode with an explicit `tool_choice: "none"`. Their API may return:

```
Error code: 400 - {'error': {'message': 'Tool choice is none, but model called a tool', 'type': 'invalid_request_error', 'code': 'tool_use_failed', 'failed_generation': '{"name": "<|constrain|>json" …'}}
```

This happens because JSON Object Mode internally invokes a JSON “constrainer” tool (`<|constrain|>json`), which collides with `tool_choice: "none"`. Groq’s own docs state JSON modes can’t be mixed with tool use; here, the model implicitly “uses a tool” even when you didn’t ask. As of Aug. 22, 2025, this behavior is triggered regardless of whether you set `tool_choice: "auto"` or `tool_choice: "none"`. Enforcing not choosing that tool via prompting also doesn't work.

---

## Token Counting & Truncation

The default pipeline will automatically estimate token usage and truncate conversation as needed.
On GPT-family backends, raw API usage in `response.usage` matches what `symai` computes (tokenization is local via `tiktoken`).
For Gemini, an API call is made to retrieve token counts.
For Claude / llama.cpp / vLLM, skip token‐comparison tests as they are not uniformly supported yet.

If a tokenizer is available for the current engine, you can easily count tokens in a string via `Symbol`:
```python
string = "Hello, World!"
print(Symbol(string).tokens)
```

### Tracking Usage and Estimating Costs with `MetadataTracker`

For more detailed tracking of API calls, token usage, and estimating costs, you can use the `MetadataTracker` in conjunction with `RuntimeInfo`. This is particularly useful for monitoring multiple calls within a specific code block.
> ❗️**NOTE**❗️`MetadataTracker` collects raw per-call metadata for any `Engine`. **Token usage extraction** (i.e. `tracker.usage` → `RuntimeInfo`) works through each engine's `usage_record_from_metadata` and is available for:
>
> - **OpenAI**: `OpenAIEngine` (e.g. `openai:gpt-4.1`, `openai:o3`) and `OpenAISearchEngine`
> - **Claude (Anthropic)**: `AnthropicEngine` (e.g. `anthropic:claude-sonnet-4-6`)
> - **Gemini (Google)**: `GoogleEngine` (e.g. `gemini:gemini-2.5-pro`, `gemini:gemini-2.5-flash`, `gemini:gemini-3.1-flash-lite`)
> - **Deepseek / Cerebras / Groq / OpenRouter**: `DeepseekEngine`, `CerebrasEngine`, `GroqEngine`, `OpenRouterEngine`
>
> The model IDs that appear in `tracker.usage` keys are the provider-prefixed forms (`openai:gpt-4.1-mini`); `OpenAISearchEngine` keeps the bare `SEARCH_ENGINE_MODEL` string. For other engines, `tracker.metadata` will still contain raw outputs, but `tracker.usage` may be empty or partial.

`MetadataTracker` collects metadata from engine calls made within its context. `RuntimeInfo` then processes this raw metadata to provide a summary of token counts, number of API calls, elapsed time, and an estimated cost if pricing information is provided.

Here's an example of how to use them:

```python
import time
from symai import Symbol, Interface
from symai.components import MetadataTracker
from symai.utils import RuntimeInfo

def estimate_cost_for_engine(info: RuntimeInfo, pricing: dict) -> float:
    input_cost = (info.prompt_tokens - info.cached_tokens) * pricing.get("input", 0)
    cached_input_cost = info.cached_tokens * pricing.get("cached_input", 0)
    output_cost = info.completion_tokens * pricing.get("output", 0)
    call_cost = info.total_calls * pricing.get("calls", 0)
    return input_cost + cached_input_cost + output_cost + call_cost

sym = Symbol("France")
search = Interface('openai_search')
start_time = time.perf_counter()
with MetadataTracker() as tracker:
    res = sym.query("What is the capital?")
    search_res = search("What are the latest developments in AI?")
end_time = time.perf_counter()

# Dummy pricing for cost estimation.
# Keys are tuples of (engine_name, model_id) and should match the keys
# that appear in the tracker.usage dictionary. These depend on your SYMAI_CONFIG
# and the models used by the engines.
dummy_pricing = {
    ("OpenAIEngine", "openai:gpt-4.1-mini"): {
        "input": 0.000002,
        "cached_input": 0.000001,
        "output": 0.000002
    },
    ("OpenAISearchEngine", "gpt-4.1-mini"): {
        "input": 0.000002,
        "cached_input": 0.000001,
        "output": 0.000002,
        "calls": 0.0001
    }
}

# Process collected data:
# RuntimeInfo.from_tracker returns a dictionary where keys are (engine_name, model_id) tuples
# and values are RuntimeInfo objects for each engine-model combination.
# We pass 0 for total_elapsed_time initially, as it's set for the aggregated sum later.
usage_per_engine = RuntimeInfo.from_tracker(tracker, 0)

# Initialize an empty RuntimeInfo object to aggregate totals
aggregated_usage = RuntimeInfo(
    total_elapsed_time=0,
    prompt_tokens=0,
    completion_tokens=0,
    reasoning_tokens=0,
    cached_tokens=0,
    total_calls=0,
    total_tokens=0,
    cost_estimate=0,
    extras={}
)
for (engine_name, model_id), engine_data in usage_per_engine.items():
    pricing_key = (engine_name, model_id)
    if pricing_key in dummy_pricing:
        # Estimate cost for this specific engine and model
        engine_data_with_cost = RuntimeInfo.estimate_cost(engine_data, estimate_cost_for_engine, pricing=dummy_pricing[pricing_key])
        aggregated_usage += engine_data_with_cost # Aggregate data
# Set the total elapsed time for the aggregated object
aggregated_usage.total_elapsed_time = end_time - start_time
print(aggregated_usage)
```

This approach provides a robust way to monitor and control costs associated with LLM API usage, especially when making multiple calls. Remember to update the `pricing` dictionary with the current rates for the models you are using. The `estimate_cost` function can also be customized to reflect complex pricing schemes (e.g., different rates for different models, image tokens, etc.).

#### The `extras` Field

`RuntimeInfo` includes an `extras` dictionary for engine-specific usage metrics that don't fit the standard token fields. For example, when using `ParallelEngine`, the tracker captures additional usage items like `sku_search` (number of search operations) and `sku_extract_excerpts` (number of excerpt extractions):

```python
# After tracking parallel search operations:
usage_per_engine = RuntimeInfo.from_tracker(tracker, 0)
for (engine_name, model_id), engine_data in usage_per_engine.items():
    if engine_name == "ParallelEngine":
        print(f"Search calls: {engine_data.extras.get('sku_search', 0)}")
        print(f"Excerpt extractions: {engine_data.extras.get('sku_extract_excerpts', 0)}")
```

When aggregating `RuntimeInfo` objects with `+`, numeric values in `extras` are summed, while non-numeric values are overwritten.

---

## Preview Mode

When building new `Function` objects, preview mode lets you inspect the *prepared* prompt **before** calling the engine:

```python
from symai.components import Function

preview_fn = Function(
  "Return a JSON markdown string.",
  static_context="Static…",
  dynamic_context="Dynamic…"
)
# Instead of executing, retrieve prop.processed_input
preview = preview_fn("Hello, World!", preview=True)
assert preview.prop.processed_input == "Hello, World!"
```

---

## Self-Prompting

If you want the model to “self-prompt” (i.e. use the original symbol text as context):

```python
from symai import Symbol

sym = Symbol("np.log2(2)", self_prompt=True)
res = sym.query("Is this equal to 1?", self_prompt=True)
assert "yes" in res.value.lower()
```

---

## Vision Inputs

Vision tokens (e.g. `<<vision:path/to/cat.jpg:>>`) can be passed in prompts on supported backends:

```python
from pathlib import Path
from symai import Symbol

file = Path("artifacts/images/cat.jpg")
res = Symbol(f"<<vision:{file}:>>").query("What is in the image?")
assert "cat" in res.value.lower()
```
