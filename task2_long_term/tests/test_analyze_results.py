"""Tests for converting runner output into Task 2 result tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from task2_long_term.analyze_results import build_tables


def test_build_tables_includes_memory_model_usage_and_context(tmp_path: Path) -> None:
    run_root = tmp_path / "logs"
    run_dir = run_root / "sequence_full_replay_m2_react_20261204_120000_run1"
    run_dir.mkdir(parents=True)
    (run_dir / "memory_dump.json").write_text(json.dumps({
        "entries": [{"text": "checks run with verify", "source": "project docs"}],
        "audit": {"unsafe_facts_rejected": 1},
    }), encoding="utf-8")
    (run_dir / "memory_llm.jsonl").write_text(json.dumps({
        "type": "call",
        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "cost_usd": 0.0001},
    }) + "\n", encoding="utf-8")

    result_file = tmp_path / "m2.json"
    result_file.write_text(json.dumps({
        "config": {"memory": "m2", "run_dir": str(run_root), "runs": 1},
        "summary": {"label": "sequence_full_replay_m2_react"},
        "rows": [{
            "run": 1,
            "task_id": "seq1_dedupe",
            "success": True,
            "steps": 4,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "peak_context_tokens": 500,
            "memory_stats": {
                "injected_tokens": 10,
                "store_chars": 50,
                "entries": 1,
            },
        }],
    }), encoding="utf-8")

    per_task, per_run = build_tables([result_file], tmp_path / "tables")

    assert b"\r" not in per_task.read_bytes()
    with per_task.open(newline="", encoding="utf-8") as handle:
        task_row = next(csv.DictReader(handle))
    with per_run.open(newline="", encoding="utf-8") as handle:
        run_row = next(csv.DictReader(handle))
    assert task_row["memory_injected_tokens"] == "10"
    assert run_row["memory_model_total_tokens"] == "25"
    assert run_row["memory_model_cost_usd"] == "0.00010000"
    assert run_row["final_memory_entries"] == "1"
