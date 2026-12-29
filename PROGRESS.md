# Progress

One entry per working day. Numbers are only ones produced by running code; anything not run says so.

## Day 1 (2026-12-28): plan, scaffold, typed tools, budgets, the single-agent loop

**Built**
- `ROADMAP.md`: a 14-day plan with an engineering track (core, tracing and retries, real backends, sandboxed tools, shared state, planner, critic, benchmark runners) and an experiments track (single vs multi-agent vs multi-agent with critic; critic value; budget sensitivity), all scored with llm-eval-harness. Benchmarks: GSM8K test (reachable from this workspace, so its loader can be checksummed and tested here) and HotpotQA distractor dev (Hugging Face is blocked here, so it gets pulled on Colab).
- `mas.messages`: frozen pydantic `Message`, `ToolCall`, `Usage`. Construction rejects histories providers would reject later with vague 400s: tool calls on non-assistant turns, tool results with no `tool_call_id`, a `tool_call_id` on other roles, empty system or user turns, duplicate call ids in one turn.
- `mas.tools`: `@tool` builds a pydantic arguments model from a function's signature (`Annotated[..., Field(...)]` constraints, defaults, `Literal` enums, nested models) and takes parameter descriptions from a Google-style `Args:` section, including `name (type):` forms and continuation lines. The same model produces the JSON schema and validates the model's arguments. `ToolSpec.to_openai()` and `.to_anthropic()` give both providers' shapes. Definition-time checks: names must match the providers' `^[a-zA-Z0-9_-]{1,64}$`, every parameter needs an annotation, no `*args`/`**kwargs` or positional-only parameters, a description is required. At call time, invalid arguments, unknown tools, tool exceptions and unrenderable outputs (NaN, arbitrary objects) all become `ToolResult(ok=False, error_type=...)` with a message the model can act on; outputs over `max_output_chars` are truncated with a marker. `ToolRegistry` holds a role's tools and can hand out subsets.
- `mas.llm`: the `ChatModel` interface, `ChatParams`, `ChatResponse`, `Pricing`, and `ScriptedChatModel`, which replays answers, tool calls, exceptions, or functions of the conversation so far. Its token counts are word counts, so budget tests don't depend on a tokenizer.
- `mas.budget`: `Budget` (steps, tool calls, tokens, cost, wall time) and `BudgetTracker`, checked before each model call and each tool call. `tracker.child(budget)` gives a sub-agent its own limits while charging the parent, so a team can't exceed the run total even if each member stays in its share. Each call's `max_tokens` is shrunk to the tokens left.
- `mas.agent.ToolAgent`: the call model, run tools, repeat loop, returning an `AgentResult` (answer, stop reason, transcript, tool results, usage, truncation flag). This is both the building block for every role and the single-agent baseline.
- CI: ruff lint and format check, pytest on Python 3.10 to 3.13. `requirements.lock` pins what the suite last ran with.
- 96 tests: argument validation failures by type, model recovery after a bad call, unknown tools, parallel tool calls keeping their ids in order, step, tool-call, token and cost budgets, a tool that stops the run from inside, model errors vs bugs, truncated answers, two agents sharing one budget, the public API surface, and the README example (run and checked against its printed output).

**Learned**
- A test I expected to pass failed and showed a rule I hadn't decided on. With `max_steps=3` and a model that calls a tool every turn, I expected 3 tool calls; there were 2. `begin_tool_call` checks every limit, and after the third model step the step limit is already used up, so the third tool call was refused. That turns out to be the right behaviour: no model step is left to read that tool's result, so running it only spends time and, for tools with side effects, does something nobody sees. I kept it, documented it in `begin_tool_call`, and the test now asserts it.
- Pydantic's generated JSON schema puts a `title` on the model and every field (`"title": "Query"`). For a three-argument search tool, stripping them cut the schema from 415 to 343 characters (17%), and tool schemas are resent on every model call of every agent. The stripping skips a property that is actually named `title`, which has its own test.
- Pinning broke Python 3.10 before CI even ran: the lock resolved on 3.13 includes `annotated-types==0.9.0`, which needs 3.11+. Checked locally with uv on 3.10, 3.11 and 3.12. The 3.13 job installs from the lock; older versions resolve freely.
- Small models often send `"2"` where an int is expected. Pydantic's default lax mode accepts numeric strings, which is what we want for tool calls, so strict mode stays off; a test pins this.

**Tools added**
- pydantic v2 (the only runtime dependency): typed, validated, frozen models and JSON schema generation for tools.
- pytest, ruff (dev). uv locally to test the 3.10 to 3.12 interpreters.
- llm-eval-harness is not a dependency yet; it comes in with the benchmark runners on day 8.

**Numbers** (2 vCPUs, Intel Xeon, Python 3.13.18, pydantic 2.14.4)
- Test suite: 96 passed in 0.15 s. Also passes on Python 3.10.20, 3.11 and 3.12. Ruff clean.
- No model was called today; all agent runs used the scripted model.

## Day 2 (2026-12-29): tracing and retries

**Built**
- `mas.retry`: `RetryPolicy` (max attempts, base delay, multiplier, per-wait cap, `full`/`equal`/`none` jitter, Retry-After honoured) and `call_with_retries`. Only `TransientModelError` is retried; any other `ModelError` fails on the first try, and non-model exceptions (bugs) pass straight through. Giving up raises `RetryExhausted` with the attempt count, a reason (`max_attempts`, `max_delay`, `wall_time`) and the last error chained. HTTP helpers for day 3's backends: `error_from_status` (408, 425, 429, 5xx and Anthropic's 529 are transient; 400, 401, 403, 404, 409, 422 are not) and `parse_retry_after` (delta-seconds, fractional seconds, HTTP dates, garbage gives None).
- `Budget.max_retries` and `BudgetTracker.begin_retry`: retries are charged up the tracker chain like everything else, so a team shares one retry cap. A wait that would run past the remaining wall-time budget (checked across the whole chain with the new `remaining_wall_s`) is never started.
- `mas.tracing`: `Tracer` with nested spans (`run`, `agent`, `model_call`, `tool_call`, `custom`). Parents come from a context variable, so code never passes span objects around. Spans carry status (`ok`, `error`, `stopped` for budget stops), attributes, token usage and timestamped events. Attributes are made strict-JSON safe (pydantic models dumped, sets sorted, NaN turned into a string). `capture_content=False` drops prompts, outputs and tool arguments while keeping the structure; long strings are truncated with a marker. Sinks: `MemorySink` and `JsonlSink` (append, flush per line, thread lock). A sink that raises is logged and counted in `Tracer.dropped`; the run continues.
- `read_trace`, `summarize`, `render_summary`, `render_tree`, and a `mas-trace` console script (`summary` with `--json`, `tree` with `--trace`). The summary gives totals (tokens, cost, retries, model latency p50/p95 by nearest rank), a per-agent table (attributing each model and tool call to its nearest enclosing agent span) and a per-tool table with error types. Orphan spans are counted and shown; spans caught in a parent cycle (only possible in a corrupt file) are still printed.
- `ToolAgent` now traces every run and sends every model call through the retry policy. New constructor arguments: `retry`, `tracer`, and injectable `sleep` and `rng` so tests never wait.
- `examples/traced_run.py` (two scripted agents under one run span, with a 429 and a bad tool argument) and `scripts/bench_tracing.py`. CI lint now covers `examples/` and `scripts/`.
- 65 new tests (161 total): backoff growth and caps, jitter bounds and seeding, Retry-After beyond the cap, retry caps shared by sibling agents, wall-time budget in a parent tracker, status classification, span nesting and context restoration after exceptions, budget stops vs errors in span status, failing sinks, JSONL round trips and appends, a truncated last line vs corruption in the middle, orphans and cycles in the tree, the CLI's exit codes, and the agent's spans matching its `AgentResult` usage exactly.

**Learned**
- A test found a real bug in my first version. `begin_retry` reused `check()`, which includes the step limit. On the run's last allowed model call, the step is already counted, so `steps >= max_steps` and a 429 on that call could never be retried: the run would end as a budget stop even though nothing was spent. A retry repeats a step that was already counted, so it should be checked against every limit except steps. I split `check()` into `_check_limits(steps=...)`, and `test_last_allowed_step_can_still_be_retried` covers it at the agent level.
- Writing spans when they end (not when they start) keeps each line complete and immutable, but it means children are written before parents, and a process killed mid-run leaves child spans whose parent never appears. I first had the tree view drop anything it couldn't reach from a root; that hides exactly the runs worth debugging, so orphans are now shown and counted, and `read_trace` skips only a half-written *last* line (what a kill leaves) while a bad line anywhere else is an error with its line number.
- Measured tracing overhead (below): about 2.6 us per span in memory and 14.9 us per span with the JSONL sink. I haven't profiled where the JSONL cost goes; the per-line flush is the likely part. Either way, real model calls take hundreds of milliseconds, so this is far below 0.1% of a run, and I kept flush-per-line for crash safety.

**Tools added**
- No new dependencies. Standard library only for the new code: `contextvars` (span parents that follow the call stack and will also work with asyncio tasks later), `email.utils` for HTTP-date parsing, `random.Random` instances for seedable jitter.
- A `[project.scripts]` entry, so `pip install -e .` puts `mas-trace` on the path.

**Numbers** (2 vCPUs, aarch64 Cortex-A78, Python 3.13.18; a different machine from day 1)
- Test suite: 161 passed in 0.20 s. Also passes on Python 3.10.20, 3.11.18 and 3.12.3 (run with uv). Ruff clean.
- `python scripts/bench_tracing.py --runs 2000 --repeats 5`, scripted model, 8 spans per run, median of 5 repeats: default tracer with no sink 231.3 us/run, memory sink 252.4 us/run (+2.6 us per span), JSONL sink 350.8 us/run (+14.9 us per span). JSONL spans average 421 bytes with content capture on.
- No real model was called today; all runs used the scripted model.
