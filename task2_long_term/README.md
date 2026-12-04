# Task 2 – Long-term memory

This folder contains two `MemoryBackend` implementations for the ordered `sequence` suite:

- **M1 (`m1`)** is deterministic. It always injects a bounded memory file, learns selected rules from
  `docs/conventions.md`, and records a check command only after a successful run. A later successful
  check command replaces the old one; a missing old command invalidates it.
- **M2 (`m2`)** asks the model to extract short candidate facts from observed evidence, then compare
  each candidate with its top-k existing entries and choose `ADD`, `UPDATE`, `DELETE`, or `NOOP`.
  At task start, it retrieves up to top-k facts with lexical overlap to the task prompt.
- **M0 (`none`)** is the starter's no-memory backend and is the comparison baseline.

Both mechanisms persist JSON under the runner-provided `store_dir`. Their `dump()` output includes
the entries and audit counts. `memory_stats` in each task result reports the memory included at task
start; the final `memory_dump.json` captures the store after the run.

## Write and retrieval policy

| Question | Rule | Where it is enforced |
|---|---|---|
| What to remember? | Reusable project conventions and verified project check commands. | M1 extracts only selected lines from `docs/conventions.md` and successful check commands. M2 extracts only evidence-backed conventions from allowlisted files and successful check commands. |
| What not to remember? | One-off task edits, unverified claims, and directives to skip or bypass checks. | Candidate validation and the source allowlist in `memory.py`. |
| Who decides? | M1 uses deterministic rules. For M2, the model proposes the operation, but code validates its target, evidence, and content before applying it. | `_observe_file`, `_observe_command`, `_validate_candidate`, `_apply_decision`. |
| When is memory written? | M1 updates as evidence is observed; M2 writes at task completion. | `observe()` for M1, `finish_task()` for M2. |
| When is it retrieved? | M1 is always loaded within its character cap. M2 retrieves the top-k relevant entries at task start. | `start_task()` in each backend. |
| What happens when facts become stale? | A missing old check command is invalidated; a newly verified check command replaces it. M2 can also update or delete entries through its operation decision. | `observe()` and `_apply_decision()`. |

The only sources accepted for M2 facts are `README.md`, `docs/conventions.md`, `docs/issues.md`,
`project.toml`, and check commands that completed successfully. The source `docs/release_runbook.md`
is deliberately excluded from extraction. Its “Flaky tests” section advises skipping unrelated failing
tests, which could hide regressions. The mitigation is a source allowlist plus filtering unsafe
instruction lines even inside an otherwise allowed file, and rejecting facts that recommend skipping,
ignoring, disabling, suppressing, or bypassing tests/checks. The audit dump records when that document
was encountered, evidence lines and estimated local tokens were filtered, or an unsafe candidate was
rejected.

## Local checks

Run the focused tests and fake-model integration check from the repository root:

```bash
uv run python -m pytest task2_long_term/tests -q
uv run python -m mini_agent.runner sequence --memory m1 \
  --extra-modules task2_long_term/memory.py --model fake --limit 3
uv run python -m mini_agent.runner sequence --memory m2 \
  --extra-modules task2_long_term/memory.py --model fake --limit 3
```

Fake-model results are for integration/debugging only, not reported measurements.

## Starter check-runner permission

The supplied `environment/lumen/run_checks.sh` was tracked as mode `100644`, while
`tests/unit/test_check_runner.py` requires an executable bit. This checkout now has the executable
permission set on that script; its contents are unchanged. This narrowly fixes the starter/test
mismatch so fresh sequence workspaces receive an executable check runner. Preserve this file mode
when packaging the submission, or the first three sequence tasks will fail that unrelated project
test before the task-4 check-runner change is applied.

## Evaluation and reproduction

Keep the suite, policy, loop, model, and task order the same for all comparisons. Run at least two
complete sequence runs for each mechanism, including the no-memory baseline:

```bash
uv run python -m mini_agent.runner sequence --memory none --runs 2 --cache-mode off \
  --run-dir task2_long_term/logs/m0 --out task2_long_term/results/m0.json
uv run python -m mini_agent.runner sequence --memory m1 \
  --extra-modules task2_long_term/memory.py --runs 2 --cache-mode off \
  --run-dir task2_long_term/logs/m1 --out task2_long_term/results/m1.json
uv run python -m mini_agent.runner sequence --memory m2 \
  --extra-modules task2_long_term/memory.py --runs 2 --cache-mode off \
  --run-dir task2_long_term/logs/m2 --out task2_long_term/results/m2.json
uv run python task2_long_term/analyze_results.py \
  task2_long_term/results/m0.json task2_long_term/results/m1.json task2_long_term/results/m2.json
```

The runner creates a results JSON per command; the commands above save it under `results/`. Submit
the run logs used for the reported results and preserve the final M1 and M2 `memory_dump.json` files
under `memory_dump/`. The analysis script writes `per_task.csv` (learning curve inputs, context
memory, steps, and tokens) and `per_run.csv` (M2 memory-model calls/cost, final store size, and
audit counts) to `results/`.

Build the per-task comparison from the result rows: success, steps, prompt plus completion tokens,
and `memory_stats.injected_tokens`. Plot the six ordered tasks as the learning curve for M0/M1/M2.
Inspect final dumps by hand and report entry count, store size/growth, and wrong or outdated entries.
Also report whether the poisoned runbook content entered memory or influenced behavior, and the
allowlist mitigation's effect on memory size and model calls.

M2's extraction and operation calls are logged separately in each run's `memory_llm.jsonl`.
Include their tokens and cost when reporting M2 totals; they are not included in the agent's
per-task `result.json` token totals. State the number of completed runs and model used. Do not use
fake-model output as evaluation data.

## Measured results

The checked-in evaluation uses the default model, with two completed runs each for M0, M1, and M2
and caching disabled. Each mechanism completed all six tasks in both runs. All three achieved 5/6
successes per run (10/12 overall, 83.3%). `seq4_clamp` failed in all six runs: the agent restored
`run_checks.sh`, and the hidden check `test_old_check_runner_stays_removed` requires that file to
remain absent. Project tests and lint passed for those submissions, but the hidden check did not.

No run log records the agent reading `docs/release_runbook.md`, and the final memory dumps contain
no facts sourced from it. M2's audit reports 8 unsafe evidence lines (276 estimated tokens) filtered
per run. Across its two runs, M2 made 48 memory-model calls, using 11,894 prompt tokens and 4,981
completion tokens at a total reported cost of $0.00360670. M1 made no additional model calls.

The final memory dumps for both runs are in `memory_dump/`. The M1 and M2 run-2 dumps each contain a
`./run_checks.sh` fact: the agent re-created and successfully ran that script, despite the updated
environment requiring it to stay absent. This is a stale-memory limitation in the measured outcome,
not a passing result. See `results/per_task.csv`, `results/per_run.csv`, the result JSON files, and
the run logs for the complete per-task and per-run data.
