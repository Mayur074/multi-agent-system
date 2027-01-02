# Roadmap

Window: 2026-12-28 to 2027-01-10 (14 days). One working session per day, one or more pushed commits per day.

## Goal

A multi-agent system built from small, typed parts: a planner, a tool-using researcher, a coder/analyst that runs Python in a sandbox, and a critic/verifier. Agents share a typed state and talk through messages; every model call and tool call is traced, budgeted and retried under explicit rules. The question the experiments answer:

> On public benchmarks with checkable answers, when does splitting work across agents (and adding a critic) beat one agent with the same tools, and what does it cost in tokens, latency and new failure modes?

Answers are scored with [llm-eval-harness](https://github.com/Mayur074/llm-eval-harness) (`llmeval.score_outputs`, paired bootstrap CIs, paired permutation tests), imported as a dependency, not copied.

## Benchmarks

- **GSM8K test** (grade-school math, numeric answers). Reachable from this workspace on GitHub, so the loader and its checksum are tested here. Exercises the coder (Python tool) and the critic.
- **HotpotQA distractor dev** (multi-hop questions, 10 paragraphs each, 2 of them gold). The paragraphs become a per-question search corpus, so the researcher must find and combine evidence. Hugging Face is blocked here, so this subset is pulled in the Colab notebook and the loader is tested on a labeled synthetic fixture.
- Subset sizes are chosen on day 9 from a power calculation (`llmeval.stats` power/MDE tools) on a pilot, not picked by feel.

## Models

No GPU and no API keys in this workspace. Every component runs offline against a scripted chat model in tests. Real runs use:
- an open model with native tool calling (Qwen2.5-7B-Instruct, 4-bit, or Qwen2.5-3B-Instruct fp16) served on a free Colab T4 through an OpenAI-compatible endpoint (vLLM or Ollama), which Mayur runs; and/or
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` from the environment if Mayur chooses to spend a few dollars. Keys are never committed.

## Engineering track

| Day | Date | Milestone |
|---|---|---|
| 1 | 12-28 | Scaffold, pyproject, CI (ruff + pytest on 3.10 to 3.13). Core types: messages, tool calls, usage. Tool layer: typed tools from function signatures, JSON schema export (OpenAI and Anthropic shapes), argument validation, errors returned to the model instead of raised. Chat model interface plus a scripted model for tests. Budgets (steps, tool calls, tokens, cost, wall time). A single tool-loop agent as the baseline building block. |
| 2 | 12-29 | Tracing: spans for runs, agent turns, model calls and tool calls with parent ids, token and cost totals; JSONL trace writer and a trace summary CLI. Retry policy for model calls (transient vs permanent errors, backoff with jitter, retry budget counted against the run budget). |
| 3 | 12-30 | Real backends: OpenAI-compatible chat with tools (OpenAI, vLLM, Ollama), Anthropic messages with tool use; response parsing tested on recorded payloads, including malformed tool-call JSON from small models and the repair path. Disk cache for deterministic calls. |
| 4 | 12-31 | Tools for the benchmarks: per-question search over a passage corpus (BM25, no network), a page/paragraph reader, a calculator, and a sandboxed Python runner (subprocess, time and memory limits, no network, no filesystem writes outside a temp dir). Tests for escapes and timeouts. |
| 5 | 01-01 | Typed shared state (blackboard) and message bus: who may write which fields, an append-only event log, and state snapshots in the trace. Agent roles as configs (system prompt, tools, budget share). |
| 6 | 01-02 | Planner and orchestrator: planner emits a typed plan (steps with assigned role and dependencies), the orchestrator runs it, re-plans on failure, and stops on budget. Guardrails: output schemas for each role, a max-depth rule, loop detection on repeated identical tool calls. |
| 7 | 01-03 | Critic/verifier: checks a draft answer against the evidence and the question, returns a typed verdict (accept, revise with reasons, reject); bounded revise loop. The orchestrator currently ends a run as `unverified` on a current negative verdict; day 7 replaces that with the revise loop (revise goes back to the step that wrote the draft, reject triggers a re-plan) and adds a single-agent system with the same loop guardrail for the baseline. Week 1 notes and a README architecture diagram. |
| 8 | 01-04 | Benchmark runners: GSM8K and HotpotQA loaders (pinned, checksummed), answer extraction, three systems behind one interface (single agent, multi-agent, multi-agent plus critic), predictions written in llmeval's format with cost and latency per item. Colab notebook to serve the open model and run everything, including `scripts/smoke_backend.py --record` so real vLLM/Ollama payloads replace the hand-written fixtures. |
| 9 | 01-05 | Pilot run (Mayur on Colab or with an API key), power analysis to fix subset sizes, failure-mode taxonomy and an automatic tagger from traces and `TeamResult.steps` (wrong tool, bad arguments, loop guardrail, budget stop, missed output contract, plan refusals by code, re-plans, critic false reject, answer format, refused state writes and messages). Measure how many prompt tokens the coordination tools cost per call (day 5 measured 1.7k to 2.7k characters of schema per role) and trim their descriptions if it matters. |
| 10 | 01-06 | Experiment 1: accuracy, tokens, cost and latency for the three systems on both benchmarks, paired bootstrap CIs and paired permutation tests via llmeval. |
| 11 | 01-07 | Experiment 2: does the critic help? Critic accept/reject confusion matrix against gold, revisions that fixed vs broke answers, cost per corrected answer. |
| 12 | 01-08 | Experiment 3: budget sensitivity. Accuracy vs token budget curves for single and multi-agent, and where each fails when starved. |
| 13 | 01-09 | Hardening: property tests on the state, plan (random DAGs: `order()` respects every edge, `depth()` matches a brute-force longest path) and budget rules, run independent plan steps in parallel if the pilot shows latency matters, end-to-end trace replay test, docs/DESIGN.md with the tradeoffs. |
| 14 | 01-10 | README results with real numbers, final cleanup, learning walkthrough for Mayur. |

## Experiments track

Each experiment gets `experiments/<name>/README.md` with question, method, setup (model, subset, seeds, budgets, hardware), results table with CIs, analysis and limitations, plus the exact commands and the raw predictions and traces needed to recompute every number.

1. **Single vs multi-agent vs multi-agent plus critic** (days 9 to 10). Same model, same tools, same total token budget. Primary metric exact match (GSM8K) and EM/F1 (HotpotQA); secondary: tokens, cost, wall time per item. Paired comparisons on the same items.
2. **Critic value and failure modes** (day 11). When the critic flips an answer, is it a fix or a break? Measured against gold, with CIs on the net effect.
3. **Budget sensitivity** (day 12). Accuracy at several token budgets for each system; is the multi-agent overhead worth it at low budgets?

If the Colab run is not available in time, the experiment READMEs say so and only report what was actually run. No number in this repo is estimated or invented.

## Out of scope

Long-term memory across tasks, human-in-the-loop UI, web browsing on the open internet (the benchmarks use fixed corpora so runs are reproducible).
