# Provider payload fixtures

These response bodies were written by hand to match the response shapes in the
OpenAI Chat Completions and Anthropic Messages API references, and the
behaviour of vLLM and Ollama's OpenAI-compatible servers as documented. They
were **not** captured from live calls: this workspace can't reach those APIs.

The malformed tool-call cases (`vllm_*`, `ollama_*`) reproduce failure shapes
that small open models are known to produce (argument strings with code fences,
trailing commas, Python literals, text-embedded `<tool_call>` blocks, cut-off
JSON). Ids, timestamps and token counts are made up.

When real runs happen on Colab (day 8 onward), `mas.llm.RecordingTransport`
saves request/response pairs with credentials removed; real captures will be
added next to these with a `recorded_` prefix and the date and server version
they came from.
