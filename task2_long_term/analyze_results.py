"""Build reproducible Task 2 per-task and per-run CSV tables from runner outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _run_directories(config: dict, label: str, runs: int) -> dict[int, Path]:
    root = Path(config["run_dir"])
    result: dict[int, Path] = {}
    for run in range(1, runs + 1):
        matches = sorted(root.glob(f"{label}_*_run{run}"), key=lambda path: path.name, reverse=True)
        if not matches:
            raise FileNotFoundError(f"no run directory found for {label}, run {run}, under {root}")
        result[run] = matches[0]
    return result


def _memory_dump(run_dir: Path) -> dict:
    path = run_dir / "memory_dump.json"
    if not path.is_file():
        return {}
    return _read_json(path)


def _memory_usage(run_dir: Path) -> dict[str, float | int]:
    path = run_dir / "memory_llm.jsonl"
    totals: dict[str, float | int] = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
    }
    if not path.is_file():
        return totals
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        usage = record.get("usage", {})
        if not isinstance(usage, dict):
            raise ValueError(f"invalid usage data at {path}:{line_number}")
        totals["calls"] += record.get("type") == "call"
        totals["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
        totals["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
        cost = usage.get("cost_usd")
        if isinstance(cost, (int, float)):
            totals["cost_usd"] += float(cost)
    return totals


def _entry_stats(dump: dict) -> tuple[int, int, str]:
    entries = dump.get("entries", [])
    if not isinstance(entries, list):
        raise ValueError("memory_dump.json entries must be a list")
    rendered = "\n".join(
        f"- {entry.get('text', '')} [source: {entry.get('source', 'unknown')}]"
        for entry in entries if isinstance(entry, dict)
    )
    audit = dump.get("audit", {})
    return len(entries), len(rendered), json.dumps(audit, sort_keys=True, ensure_ascii=False)


def build_tables(result_files: list[Path], output_dir: Path) -> tuple[Path, Path]:
    task_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    for result_file in result_files:
        payload = _read_json(result_file)
        config = payload.get("config", {})
        summary = payload.get("summary", {})
        rows = payload.get("rows", [])
        if not isinstance(config, dict) or not isinstance(summary, dict) or not isinstance(rows, list):
            raise ValueError(f"invalid runner result structure in {result_file}")
        mechanism = str(config.get("memory", "unknown"))
        label = str(summary.get("label", ""))
        run_dirs = _run_directories(config, label, int(config.get("runs", 1)))

        for row in rows:
            memory_stats = row.get("memory_stats", {})
            task_rows.append({
                "mechanism": mechanism,
                "run": row.get("run", 1),
                "task_id": row.get("task_id", ""),
                "success": bool(row.get("success", False)),
                "steps": row.get("steps", 0),
                "agent_prompt_tokens": row.get("prompt_tokens", 0),
                "agent_completion_tokens": row.get("completion_tokens", 0),
                "agent_total_tokens": int(row.get("prompt_tokens", 0)) + int(row.get("completion_tokens", 0)),
                "peak_context_tokens": row.get("peak_context_tokens", 0),
                "memory_injected_tokens": memory_stats.get("injected_tokens", 0),
                "memory_store_chars_at_start": memory_stats.get("store_chars", 0),
                "memory_entries_at_start": memory_stats.get("entries", 0),
            })

        for run, run_dir in run_dirs.items():
            run_result_rows = [row for row in rows if int(row.get("run", 1)) == run]
            dump = _memory_dump(run_dir)
            entry_count, store_chars, audit_json = _entry_stats(dump)
            memory_usage = _memory_usage(run_dir)
            run_rows.append({
                "mechanism": mechanism,
                "run": run,
                "tasks": len(run_result_rows),
                "successes": sum(bool(row.get("success", False)) for row in run_result_rows),
                "success_rate": round(
                    sum(bool(row.get("success", False)) for row in run_result_rows) / len(run_result_rows), 3
                ) if run_result_rows else 0,
                "agent_total_tokens": sum(
                    int(row.get("prompt_tokens", 0)) + int(row.get("completion_tokens", 0))
                    for row in run_result_rows
                ),
                "memory_model_calls": memory_usage["calls"],
                "memory_model_prompt_tokens": memory_usage["prompt_tokens"],
                "memory_model_completion_tokens": memory_usage["completion_tokens"],
                "memory_model_total_tokens": int(memory_usage["prompt_tokens"]) + int(memory_usage["completion_tokens"]),
                "memory_model_cost_usd": f"{float(memory_usage['cost_usd']):.8f}",
                "final_memory_entries": entry_count,
                "final_memory_chars": store_chars,
                "memory_audit": audit_json,
                "memory_dump_path": str(run_dir / "memory_dump.json"),
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    per_task_path = output_dir / "per_task.csv"
    per_run_path = output_dir / "per_run.csv"
    _write_csv(per_task_path, task_rows)
    _write_csv(per_run_path, run_rows)
    return per_task_path, per_run_path


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_files", nargs="+", type=Path, help="M0/M1/M2 runner result JSON files")
    parser.add_argument("--output-dir", type=Path, default=Path("task2_long_term/results"))
    args = parser.parse_args()
    per_task, per_run = build_tables(args.result_files, args.output_dir)
    print(f"per-task results: {per_task}")
    print(f"per-run results: {per_run}")


if __name__ == "__main__":
    main()
