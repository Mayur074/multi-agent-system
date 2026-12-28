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
