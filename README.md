# multi-agent-system

[![CI](https://github.com/Mayur074/multi-agent-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Mayur074/multi-agent-system/actions/workflows/ci.yml)

A multi-agent LLM system built from small typed parts (planner, tool-using researcher, coder/analyst, critic/verifier) and an honest test of whether it is worth it: the same model and tools, run as one agent, as a team, and as a team with a critic, on public benchmarks with checkable answers, scored with [llm-eval-harness](https://github.com/Mayur074/llm-eval-harness).

Status: day 1 of 14 (see [ROADMAP.md](ROADMAP.md) and [PROGRESS.md](PROGRESS.md)). The core layer is done: messages, typed tools, the chat model interface, budgets and the single tool-loop agent. No experiment has been run yet, so there are no results below.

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
    O --> R[researcher<br/>search, read]
    O --> C[coder / analyst<br/>python sandbox]
    R --> S[(shared state<br/>day 5)]
    C --> S
    S --> V[critic / verifier<br/>day 7]
    V -->|accept| A[answer]
    V -->|revise| O
    subgraph core [core, day 1]
        T[ToolAgent loop] --- TR[ToolRegistry]
        T --- B[BudgetTracker]
        T --- M[ChatModel]
    end
```

Every role is a `ToolAgent` with its own system prompt, tool subset and budget share; the budget tracker is shared, so the team can't spend more than the run's total.

## What exists today

| module | what it does |
|---|---|
| `mas.messages` | `Message`, `ToolCall`, `Usage`. Provider-neutral, frozen, validated (only assistant turns carry tool calls, tool results name the call they answer). |
| `mas.tools` | `@tool` turns a typed Python function into a tool: the JSON schema the model sees and the validation of what it sends back come from one pydantic model built from the signature, with descriptions taken from the docstring. Exports OpenAI and Anthropic tool shapes. Bad arguments, unknown tools and tool exceptions come back to the model as error results it can act on; budget stops pass through. Long outputs are truncated with a marker. |
| `mas.llm` | `ChatModel` interface, `ChatParams`, `Pricing`, and `ScriptedChatModel`, which replays a script of turns (answers, tool calls, exceptions, or functions of the conversation) so agent logic is tested without a network. |
| `mas.budget` | `Budget` (steps, tool calls, tokens, cost, wall time) and `BudgetTracker`, checked before each model or tool call. Trackers nest: a sub-agent's spending is charged to its parent too. |
| `mas.agent` | `ToolAgent`: the model, tools, repeat loop. Returns an `AgentResult` with the answer, stop reason (`final_answer`, `budget`, `error`), full transcript, tool results and usage. |

## Quick start

```bash
git clone https://github.com/Mayur074/multi-agent-system && cd multi-agent-system
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest          # 96 tests, offline, under a second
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

Real backends (OpenAI-compatible endpoints including vLLM and Ollama, and Anthropic) arrive on day 3. API keys are read only from `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`.

## Results

None yet. The experiments (single vs multi-agent vs multi-agent with critic on GSM8K and HotpotQA; critic value; budget sensitivity) are planned for days 9 to 12. Every number that appears here will come from a real run, with the commands to reproduce it.

## Design decisions so far

- **Tool errors go back to the model, budget stops don't.** A wrong argument from a small model is normal and recoverable, so the agent sees `Error: invalid arguments: b: Field required` and can retry. A budget stop is a decision to end the run, so it is a separate exception family (`AgentStop`) that tool execution never catches.
- **One source for schema and validation.** The tool schema is generated from the same pydantic model that validates the call, so they can't drift.
- **Budgets are checked before work, not after.** Stopping after a call saves nothing. Tokens are only known after a call, so each call's `max_tokens` is shrunk to what is left, which bounds the overshoot. A tool call is also refused when no model step is left to read its result.
- **The baseline is the building block.** The single-agent baseline is the exact loop every team member runs, so a difference between systems comes from the coordination, not from a better-tuned loop.

## Layout

```
src/mas/        package (messages, tools/, llm/, budget, agent)
tests/          pytest suite, offline
experiments/    one folder per experiment (from day 9)
docs/           DESIGN.md (day 13)
```

## License

MIT
