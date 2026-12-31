# multi-agent-system

[![CI](https://github.com/Mayur074/multi-agent-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Mayur074/multi-agent-system/actions/workflows/ci.yml)

A multi-agent LLM system built from small typed parts (planner, tool-using researcher, coder/analyst, critic/verifier) and an honest test of whether it is worth it: the same model and tools, run as one agent, as a team, and as a team with a critic, on public benchmarks with checkable answers, scored with [llm-eval-harness](https://github.com/Mayur074/llm-eval-harness).

Status: day 4 of 14 (see [ROADMAP.md](ROADMAP.md) and [PROGRESS.md](PROGRESS.md)). Done: messages, typed tools, the chat model interface, budgets, the single tool-loop agent, span tracing to JSONL with a summary CLI, retries for transient model errors, real backends (OpenAI-compatible servers including vLLM and Ollama, and Anthropic) with repair of malformed tool-call arguments, a disk cache for replaying runs, and the benchmark tools (BM25 search and read over per-question passages, an exact calculator, a sandboxed Python runner). No experiment has been run yet, so there are no results below.

## The problem

Multi-agent setups are often presented as an upgrade over one agent with tools, but they multiply model calls, add coordination failures (agents talking past each other, loops, a critic rejecting correct answers), and are rarely compared against a fair single-agent baseline with the same budget. This project builds the system carefully enough that the comparison means something:

- every agent, tool call and model call is typed, budgeted and traced, so cost and failure modes can be measured rather than guessed;
- the single-agent baseline is the same loop the team members use, with the same tools;
- results are paired comparisons on the same benchmark items, with bootstrap confidence intervals and permutation tests.

## Architecture (planned; parts marked "day N" don't exist yet)

```mermaid
flowchart LR
    Q[question] --> O[orchestrator]
    O --> P[planner<br/>day 6]
    P -->|typed plan| O
    O --> R[researcher<br/>BM25 search, read]
    O --> C[coder / analyst<br/>calculator, python sandbox]
    R --> S[(shared state<br/>day 5)]
    C --> S
    S --> V[critic / verifier<br/>day 7]
    V -->|accept| A[answer]
    V -->|revise| O
    subgraph core [core, days 1 to 3]
        T[ToolAgent loop] --- TR[ToolRegistry]
        T --- B[BudgetTracker]
        T --- M[ChatModel]
        T --- RP[RetryPolicy]
        T --- TC[Tracer]
    end
    TC --> J[(trace.jsonl)] --> CLI[mas-trace<br/>summary, tree]
    M --> CC[CachedChatModel<br/>disk cache] --> BK[OpenAI-compatible / Anthropic<br/>argument repair] --> HT[Transport<br/>urllib, fake, recording]
```

Every role is a `ToolAgent` with its own system prompt, tool subset and budget share; the budget tracker is shared, so the team can't spend more than the run's total.

## What exists today

| module | what it does |
|---|---|
| `mas.messages` | `Message`, `ToolCall`, `Usage`. Provider-neutral, frozen, validated (only assistant turns carry tool calls, tool results name the call they answer). |
| `mas.tools` | `@tool` turns a typed Python function into a tool: the JSON schema the model sees and the validation of what it sends back come from one pydantic model built from the signature, with descriptions taken from the docstring. Exports OpenAI and Anthropic tool shapes. Bad arguments, unknown tools and tool exceptions come back to the model as error results it can act on; budget stops pass through. Long outputs are truncated with a marker. |
| `mas.llm` | `ChatModel` interface, `ChatParams`, `Pricing`, and `ScriptedChatModel`, which replays a script of turns (answers, tool calls, exceptions, or functions of the conversation) so agent logic is tested without a network. |
| `mas.llm` backends | `OpenAIChatModel` (OpenAI, plus `.vllm()` and `.ollama()` constructors for local servers) and `AnthropicChatModel`, both translating the provider-neutral messages to and from the wire format. `make_model("ollama:qwen2.5:7b")` builds one from a spec string. HTTP goes through a `Transport`: `UrllibTransport` (standard library), `FakeTransport` for tests, `RecordingTransport` to capture real payloads with credentials stripped. Failures map to `TransientModelError` (with Retry-After), `ContextWindowExceeded`, or `ModelError`. |
| `mas.llm.repair` | `parse_arguments` fixes the argument mistakes small models make (code fences, trailing commas, Python literals, single-quoted dicts, surrounding prose, double encoding) and records each fix on the `ToolCall`. Cut-off JSON is never completed: it becomes an `arguments_error`, which the tool layer returns to the model as a `malformed_arguments` result. `extract_text_tool_calls` turns `<tool_call>` blocks in reply text (Qwen without a server tool parser) into real calls. |
| `mas.llm.cache` | `CachedChatModel`: content-addressed disk cache keyed on model and endpoint, messages, tools and decoding parameters. Deterministic requests only by default; errors are never cached; hits keep their original usage so a replay hits the same budget stops. Atomic writes, corrupt entries treated as misses. `read_only` mode checks a replay is complete. |
| `mas.budget` | `Budget` (steps, tool calls, tokens, cost, wall time) and `BudgetTracker`, checked before each model or tool call. Trackers nest: a sub-agent's spending is charged to its parent too. |
| `mas.agent` | `ToolAgent`: the model, tools, repeat loop. Returns an `AgentResult` with the answer, stop reason (`final_answer`, `budget`, `error`), full transcript, tool results and usage. Every run is traced and every model call goes through the retry policy. |
| `mas.retry` | `RetryPolicy` (capped exponential backoff, full or equal jitter, Retry-After honoured) and `call_with_retries`. Only `TransientModelError` is retried; each retry is charged to the run budget's `max_retries`, and a wait that would overrun the wall-time budget is not started. `error_from_status` and `parse_retry_after` for the HTTP backends. |
| `mas.tracing` | `Tracer` opens nested spans (`run`, `agent`, `model_call`, `tool_call`) found through a context variable, with usage, attributes and events (retries). Sinks: in-memory and JSONL. `read_trace`, `summarize`, `render_tree`, and the `mas-trace` CLI. Prompt and output capture can be turned off or truncated. |
| `mas.tools.corpus` | `Corpus`: Okapi BM25 (Lucene IDF, k1 = 1.2, b = 0.75) over title plus text of a small passage set, with deterministic tie-breaking and the best-matching sentence as a snippet. `corpus_tools(corpus)` builds a `search` and a `read` tool for one question's corpus; `read` takes an id or a title, numbers the sentences (so they line up with HotpotQA's supporting-fact indices) and suggests close matches for a wrong name. |
| `mas.tools.calculator` | `calculator`: arithmetic parsed with `ast` and evaluated on `Fraction`s, so `0.1 + 0.2` is `0.3` and `7 / 3 * 3` is `7`; irrational results are floats marked approximate. Guards against `9**9**9`-style inputs, and errors that say what to send instead (`^`, `1,200`, `x`). |
| `mas.tools.sandbox` | `PythonSandbox` and `python_tool`: model-written code in a fresh `python -s -B` per call, in a temporary work directory, with a fixed environment (no inherited keys or proxies, `PYTHONHASHSEED=0`), address-space, CPU, file-size and wall-clock limits, and an audit hook that refuses sockets, new processes, signals, ctypes and writes outside the work directory. Results are typed (`ok`, `error`, `timeout`, `memory`, `output_limit`, `blocked`, `crashed`) and become `python_<status>` tool errors. |

## Quick start

```bash
git clone https://github.com/Mayur074/multi-agent-system && cd multi-agent-system
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest          # 434 tests, offline, about 6 seconds (the sandbox tests start real interpreters)
ruff check src tests
```

A tool and an agent, run against a scripted model (no API key needed):

```python
from mas import Budget, Message, ToolAgent
from mas.llm import ScriptedChatModel, call
from mas.tools import ToolRegistry, tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: First addend.
        b: Second addend.
    """
    return a + b

model = ScriptedChatModel([
    Message.assistant("", [call("add", a=2, b=3)]),        # turn 1: ask for a tool call
    lambda messages, tools: f"2 + 3 = {messages[-1].content}",  # turn 2: read the result
])
result = ToolAgent(model, tools=ToolRegistry([add])).run("What is 2 + 3?", Budget(max_steps=5))
print(result.answer, result.stop_reason, result.usage.steps)   # 2 + 3 = 5 final_answer 2
```

### Tracing a run

```bash
python examples/traced_run.py traces/demo.jsonl   # two scripted agents, one 429, one bad tool argument
mas-trace summary traces/demo.jsonl
mas-trace tree traces/demo.jsonl
```

Output of the tree command for that example (scripted models, so the token counts are word counts and the durations are just Python overhead plus the 10 ms Retry-After wait):

```
run demo  10.8ms
  agent planner  10.4ms
    model_call scripted-planner  10.2ms  tok 17/9  retries 1
  agent solver  0.4ms
    model_call scripted-solver  0.0ms  tok 43/5
    tool_call multiply  0.0ms  [error: invalid_arguments]
    model_call scripted-solver  0.0ms  tok 65/5
    tool_call multiply  0.0ms
    model_call scripted-solver  0.0ms  tok 71/5
```

`mas-trace summary` adds totals (tokens, cost, retries, model latency p50/p95), a per-agent table (model calls, tool calls and errors, retries, tokens, cost, stop reasons) and a per-tool table (calls, errors by type, mean and p95 latency). These are the raw material for the cost and failure-mode analysis in the experiments.

### Real backends

```python
from mas import Budget, ToolAgent
from mas.llm import make_model

model = make_model("ollama:qwen2.5:7b", cache_dir=".cache/llm")   # or "vllm:Qwen/Qwen2.5-7B-Instruct",
                                                                  # "openai:gpt-4o-mini", "anthropic:<model>"
result = ToolAgent(model, tools=...).run("...", Budget(max_steps=8, max_tokens=20_000))
```

API keys are read only from `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`; local servers need none. `MAS_VLLM_BASE_URL` and `MAS_OLLAMA_BASE_URL` override the default `localhost` URLs. To check tool calling end to end against a live server before running experiments:

```bash
python scripts/smoke_backend.py --model ollama:qwen2.5:7b --record recordings/ollama.jsonl
```

It runs four arithmetic tasks with two tools, prints what each run did (including repaired or rejected tool calls), and with `--record` saves every HTTP exchange with credentials removed. No live model has been run from this repo yet: the backend tests use hand-written payloads that follow the providers' documented formats (see `tests/fixtures/payloads/README.md`), plus a real HTTP server on 127.0.0.1 for the transport.

### Benchmark tools

```python
from mas.tools import (
    Corpus, Passage, PythonSandbox, ToolRegistry, calculator, corpus_tools, python_tool,
)

text = "Kettle Bay is a town. Its lighthouse was built in 1874."
corpus = Corpus([Passage(id="p0", title="Kettle Bay", text=text)])
tools = ToolRegistry([*corpus_tools(corpus), calculator, python_tool(PythonSandbox())])
print(tools.get("search")(query="lighthouse built"))
# 1. [p0] Kettle Bay (score 0.58)
#    Its lighthouse was built in 1874.
print(tools.get("calculator")(expression="0.1 + 0.2"))   # 0.3
print(tools.get("python")(code="sum(range(1, 101))"))    # stdout:\n5050
```

`python scripts/bench_tools.py` times them. On a 2 vCPU Intel Xeon @ 2.60 GHz with Python 3.13: a sandbox call that prints one number takes 30 ms (median of 30), one that imports numpy 91 ms; BM25 indexes a 10-passage corpus in 0.3 ms and answers a query in 0.07 ms; a calculator call takes 0.02 ms. Model calls take hundreds of milliseconds, so none of these matter for the experiments' latency.

## Results

None yet. The experiments (single vs multi-agent vs multi-agent with critic on GSM8K and HotpotQA; critic value; budget sensitivity) are planned for days 9 to 12. Every number that appears here will come from a real run, with the commands to reproduce it.

## Design decisions so far

- **Tool errors go back to the model, budget stops don't.** A wrong argument from a small model is normal and recoverable, so the agent sees `Error: invalid arguments: b: Field required` and can retry. A budget stop is a decision to end the run, so it is a separate exception family (`AgentStop`) that tool execution never catches.
- **One source for schema and validation.** The tool schema is generated from the same pydantic model that validates the call, so they can't drift.
- **Budgets are checked before work, not after.** Stopping after a call saves nothing. Tokens are only known after a call, so each call's `max_tokens` is shrunk to what is left, which bounds the overshoot. A tool call is also refused when no model step is left to read its result.
- **Retries are part of the budget.** In a team, every agent hits the same rate limit at the same moment. A per-call retry limit alone lets retries grow with team size, so retries also count against a run-level `max_retries`, and jitter keeps agents from retrying in lockstep. A retry repeats a step already counted, so the step cap does not block it.
- **Spans are written when they end.** Children land in the file before parents, and a killed run leaves children whose parent never appears. Those are reported as orphans instead of being dropped, because the runs that crashed are the ones worth reading. Tracing never breaks a run: a failing sink is logged and counted.
- **Repair syntax, never content.** Small models' tool-call JSON is often broken in boring ways (a code fence, a trailing comma, `True` instead of `true`), and fixing those is safe. A cut-off argument string is different: closing the braces would invent the end of the input, so it goes back to the model as an error and it resends. Every repair is recorded on the call, so the failure-mode analysis can count them per model.
- **No HTTP client dependency.** Backends speak JSON over a three-method `Transport` interface with a standard-library implementation. pydantic stays the only runtime dependency, and tests replay payloads without mocking a library's internals.
- **Cache for reproducibility, not just speed.** Greedy decoding on a GPU server is not bit-exact across runs (batching changes the float sums), so the cache is what makes an experiment replayable. Hits return the original token usage, so a replayed run stops at the same budget limit as the live one and reports the cost of producing the answers.
- **The sandbox contains accidents, not attackers.** The code it runs is written by the model under test, so the realistic failures are infinite loops, huge allocations, output floods and file operations on the wrong path. Those are handled by resource limits, a wall-clock kill of the whole process group, and a PEP 578 audit hook. The hook is not a security boundary (C extensions can go around it, and reads are allowed so imports work); untrusted users would need a container or a microVM on top. Each call is a fresh process with no state, which keeps runs reproducible at the cost of the model resending setup code.
- **Exact arithmetic for the calculator.** GSM8K answers are integers, and float error shows up in final answers (`0.1 * 3` is `0.30000000000000004`). Evaluating on `Fraction`s removes that class of error; anything irrational is a float and labeled approximate, so the model knows which results to round.
- **BM25 with Lucene's IDF, written out.** Ten passages per question is far too small for the classic Robertson IDF, which goes negative for a word in six or more of them and then penalises passages for matching the query. The implementation is 60 lines and its scores match bm25s's `lucene` variant (checked on 200 random corpora, see PROGRESS.md), so there was no reason to add a dependency.
- **The baseline is the building block.** The single-agent baseline is the exact loop every team member runs, so a difference between systems comes from the coordination, not from a better-tuned loop.

## Layout

```
src/mas/        package (messages, tools/, llm/ with backends, repair and cache, budget, retry, tracing/, agent)
examples/       runnable offline examples
scripts/        smoke test for live backends, small benchmarks (tracing and cache overhead)
tests/          pytest suite, offline
experiments/    one folder per experiment (from day 9)
docs/           DESIGN.md (day 13)
```

## License

MIT
