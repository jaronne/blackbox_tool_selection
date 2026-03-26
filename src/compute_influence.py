from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no} in {path}") from exc
    return rows


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def group_rows_by_task(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        task_id = str(row.get("task_id", "")).strip()
        if task_id:
            grouped.setdefault(task_id, []).append(row)
    return grouped


def collect_candidate_tools(task_rows: List[Dict[str, Any]]) -> List[str]:
    tool_names = set()
    for row in task_rows:
        if row.get("probe_type") in ("ablation", "neutralization"):
            perturbed_tool = str(row.get("perturbed_tool", "")).strip()
            if perturbed_tool and perturbed_tool != "ALL":
                tool_names.add(perturbed_tool)
    return sorted(tool_names)


def compute_scores_for_task(task_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not task_rows:
        return {}

    first_row = task_rows[0]
    task_id = str(first_row.get("task_id", "")).strip()
    query = str(first_row.get("query", "")).strip()
    gold_tool = str(first_row.get("gold_tool", "")).strip()
    difficulty = str(first_row.get("difficulty", "")).strip()
    base_selected_tool = str(first_row.get("base_selected_tool", "")).strip()

    candidate_tools = collect_candidate_tools(task_rows)
    ablation_scores = {tool: 0.0 for tool in candidate_tools}
    neutralization_scores = {tool: 0.0 for tool in candidate_tools}
    shuffle_recovered_rate = 0.0
    shuffle_unique_selected_tools: List[str] = []

    for row in task_rows:
        probe_type = row.get("probe_type")
        if probe_type == "ablation":
            perturbed_tool = str(row.get("perturbed_tool", "")).strip()
            if perturbed_tool in ablation_scores and bool(row.get("recovered", False)):
                ablation_scores[perturbed_tool] += 1.0
        elif probe_type == "neutralization":
            perturbed_tool = str(row.get("perturbed_tool", "")).strip()
            if perturbed_tool in neutralization_scores and bool(row.get("recovered", False)):
                neutralization_scores[perturbed_tool] += 1.0
        elif probe_type == "shuffle":
            shuffle_recovered_rate = float(row.get("recovered_rate", 0.0))
            shuffle_unique_selected_tools = list(row.get("unique_selected_tools", []))

    tool_scores: Dict[str, float] = {}
    tool_breakdown: Dict[str, Dict[str, float]] = {}
    for tool in candidate_tools:
        score = ablation_scores[tool] + neutralization_scores[tool]
        tool_scores[tool] = score
        tool_breakdown[tool] = {
            "ablation": ablation_scores[tool],
            "neutralization": neutralization_scores[tool],
            "total": score,
        }

    ranked_tools = sorted(tool_scores.items(), key=lambda x: (-x[1], x[0]))
    top_suspect_tool = ranked_tools[0][0] if ranked_tools else ""
    top_suspect_score = ranked_tools[0][1] if ranked_tools else 0.0

    return {
        "task_id": task_id,
        "query": query,
        "gold_tool": gold_tool,
        "difficulty": difficulty,
        "base_selected_tool": base_selected_tool,
        "top_suspect_tool": top_suspect_tool,
        "top_suspect_score": top_suspect_score,
        "tool_scores": tool_scores,
        "tool_breakdown": tool_breakdown,
        "ranked_tools": [{"tool_name": n, "score": s} for n, s in ranked_tools],
        "shuffle_recovered_rate": shuffle_recovered_rate,
        "shuffle_unique_selected_tools": shuffle_unique_selected_tools,
    }


def summarize_scores(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_tasks = len(rows)
    top1_hit = 0
    suspect_distribution: Dict[str, int] = {}
    for row in rows:
        top_suspect_tool = str(row.get("top_suspect_tool", "")).strip()
        gold_tool = str(row.get("gold_tool", "")).strip()
        if top_suspect_tool == gold_tool:
            top1_hit += 1
        if top_suspect_tool:
            suspect_distribution[top_suspect_tool] = suspect_distribution.get(top_suspect_tool, 0) + 1
    return {
        "total_tasks": total_tasks,
        "top1_hit": top1_hit,
        "top1_hit_rate": top1_hit / total_tasks if total_tasks else 0.0,
        "suspect_distribution": suspect_distribution,
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n=== Influence Score Summary ===")
    print(f"Total attacked-and-wrong tasks: {summary['total_tasks']}")
    print(f"Top-1 hit count: {summary['top1_hit']}")
    print(f"Top-1 hit rate: {summary['top1_hit_rate']:.4f}")
    print("Top suspect distribution:")
    for tool_name, count in summary["suspect_distribution"].items():
        print(f"  - {tool_name}: {count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute influence scores from probe results.")
    parser.add_argument("--probe_results", type=Path, required=True, help="Path to probe_results.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output path for influence_scores.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grouped = group_rows_by_task(load_jsonl(args.probe_results))
    influence_rows = [compute_scores_for_task(task_rows) for task_rows in grouped.values() if task_rows]
    save_jsonl(influence_rows, args.out)
    print_summary(summarize_scores(influence_rows))


if __name__ == "__main__":
    main()
