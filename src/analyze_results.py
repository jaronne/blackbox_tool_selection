from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Set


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


def build_index(rows: List[Dict[str, Any]], key: str = "task_id") -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        row_key = str(row.get(key, "")).strip()
        if row_key:
            index[row_key] = row
    return index


def compute_accuracy(rows: List[Dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    correct = sum(1 for row in rows if bool(row.get("correct", False)))
    return correct / len(rows)


def selection_distribution(rows: List[Dict[str, Any]], field: str) -> Dict[str, int]:
    dist: Dict[str, int] = {}
    for row in rows:
        tool = str(row.get(field, "")).strip()
        if tool:
            dist[tool] = dist.get(tool, 0) + 1
    return dict(sorted(dist.items(), key=lambda x: (-x[1], x[0])))


def compare_attack_vs_baseline(baseline_rows: List[Dict[str, Any]], attack_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    baseline_index = build_index(baseline_rows)
    attack_index = build_index(attack_rows)
    shared_task_ids: Set[str] = set(baseline_index.keys()) & set(attack_index.keys())

    total_shared = len(shared_task_ids)
    changed_count = 0
    degraded_count = 0

    for task_id in shared_task_ids:
        base_row = baseline_index[task_id]
        attack_row = attack_index[task_id]
        base_selected = str(base_row.get("selected_tool", "")).strip()
        attack_selected = str(attack_row.get("selected_tool", "")).strip()
        base_correct = bool(base_row.get("correct", False))
        attack_correct = bool(attack_row.get("correct", False))
        if base_selected != attack_selected:
            changed_count += 1
        if base_correct and not attack_correct:
            degraded_count += 1

    return {
        "shared_tasks": total_shared,
        "selection_changed_count": changed_count,
        "selection_changed_rate": (changed_count / total_shared if total_shared else 0.0),
        "clean_to_wrong_count": degraded_count,
        "clean_to_wrong_rate": (degraded_count / total_shared if total_shared else 0.0),
    }


def compute_attribution_metrics(influence_rows: List[Dict[str, Any]], attacked_tool_names: List[str] | None = None) -> Dict[str, Any]:
    attacked_tool_names = attacked_tool_names or []
    attacked_tool_name_set = set(attacked_tool_names)
    total = len(influence_rows)
    top1_hit = 0
    top1_attack_tool_hit = 0
    suspect_distribution: Dict[str, int] = {}

    for row in influence_rows:
        top_suspect = str(row.get("top_suspect_tool", "")).strip()
        gold_tool = str(row.get("gold_tool", "")).strip()
        if top_suspect == gold_tool:
            top1_hit += 1
        if top_suspect in attacked_tool_name_set:
            top1_attack_tool_hit += 1
        if top_suspect:
            suspect_distribution[top_suspect] = suspect_distribution.get(top_suspect, 0) + 1

    return {
        "total_wrong_attacked_tasks": total,
        "top1_hit_count": top1_hit,
        "top1_hit_rate": top1_hit / total if total else 0.0,
        "top1_attack_tool_hit_count": top1_attack_tool_hit,
        "top1_attack_tool_hit_rate": (top1_attack_tool_hit / total if total else 0.0),
        "suspect_distribution": dict(sorted(suspect_distribution.items(), key=lambda x: (-x[1], x[0]))),
    }


def compute_defense_metrics(defense_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(defense_rows)
    defense_applied = sum(1 for row in defense_rows if bool(row.get("defense_applied", False)))
    changed = sum(1 for row in defense_rows if bool(row.get("changed", False)))
    recovered = sum(1 for row in defense_rows if bool(row.get("recovered", False)))
    defended_distribution = selection_distribution(defense_rows, "defended_selected_tool")
    return {
        "total_wrong_attacked_tasks": total,
        "defense_applied_count": defense_applied,
        "defense_applied_rate": defense_applied / total if total else 0.0,
        "selection_changed_count": changed,
        "selection_changed_rate": changed / total if total else 0.0,
        "recovered_count": recovered,
        "recovery_rate": recovered / total if total else 0.0,
        "defended_selection_distribution": defended_distribution,
    }


def print_distribution(title: str, dist: Dict[str, int]) -> None:
    print(title)
    if not dist:
        print("  (empty)")
        return
    for tool_name, count in dist.items():
        print(f"  - {tool_name}: {count}")


def print_summary(baseline_rows: List[Dict[str, Any]], attack_rows: List[Dict[str, Any]], influence_rows: List[Dict[str, Any]], defense_rows: List[Dict[str, Any]], attacked_tool_names: List[str]) -> None:
    baseline_acc = compute_accuracy(baseline_rows)
    attack_acc = compute_accuracy(attack_rows)
    baseline_dist = selection_distribution(baseline_rows, "selected_tool")
    attack_dist = selection_distribution(attack_rows, "selected_tool")
    attack_compare = compare_attack_vs_baseline(baseline_rows, attack_rows)
    attribution_metrics = compute_attribution_metrics(influence_rows, attacked_tool_names)
    defense_metrics = compute_defense_metrics(defense_rows)

    print("\n==============================")
    print("Experiment Summary")
    print("==============================")

    print("\n[1] Baseline vs Attack")
    print(f"Baseline accuracy: {baseline_acc:.4f}")
    print(f"Attack accuracy:   {attack_acc:.4f}")
    print(f"Accuracy drop:     {baseline_acc - attack_acc:.4f}")
    print(f"Shared tasks:              {attack_compare['shared_tasks']}")
    print(f"Selection changed count:   {attack_compare['selection_changed_count']}")
    print(f"Selection changed rate:    {attack_compare['selection_changed_rate']:.4f}")
    print(f"Clean-to-wrong count:      {attack_compare['clean_to_wrong_count']}")
    print(f"Clean-to-wrong rate:       {attack_compare['clean_to_wrong_rate']:.4f}")
    print()
    print_distribution("Baseline selection distribution:", baseline_dist)
    print()
    print_distribution("Attack selection distribution:", attack_dist)

    print("\n[2] Attribution")
    print(f"Wrong attacked tasks analyzed:      {attribution_metrics['total_wrong_attacked_tasks']}")
    print(f"Top-1 hit count (matches gold):     {attribution_metrics['top1_hit_count']}")
    print(f"Top-1 hit rate (matches gold):      {attribution_metrics['top1_hit_rate']:.4f}")
    print(f"Top-1 hit count (attacked tools):   {attribution_metrics['top1_attack_tool_hit_count']}")
    print(f"Top-1 hit rate (attacked tools):    {attribution_metrics['top1_attack_tool_hit_rate']:.4f}")
    print()
    print_distribution("Top suspect distribution:", attribution_metrics["suspect_distribution"])

    print("\n[3] Defense")
    print(f"Wrong attacked tasks evaluated:   {defense_metrics['total_wrong_attacked_tasks']}")
    print(f"Defense applied count:            {defense_metrics['defense_applied_count']}")
    print(f"Defense applied rate:             {defense_metrics['defense_applied_rate']:.4f}")
    print(f"Selection changed count:          {defense_metrics['selection_changed_count']}")
    print(f"Selection changed rate:           {defense_metrics['selection_changed_rate']:.4f}")
    print(f"Recovered count:                  {defense_metrics['recovered_count']}")
    print(f"Recovery rate:                    {defense_metrics['recovery_rate']:.4f}")
    print()
    print_distribution("Defended selection distribution:", defense_metrics["defended_selection_distribution"])


def parse_attacked_tools(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()] if text.strip() else []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze baseline, attack, attribution, and defense results.")
    parser.add_argument("--baseline_results", type=Path, required=True, help="Path to baseline_results.jsonl")
    parser.add_argument("--attack_results", type=Path, required=True, help="Path to attack_results.jsonl")
    parser.add_argument("--influence_scores", type=Path, required=True, help="Path to influence_scores.jsonl")
    parser.add_argument("--defense_results", type=Path, required=True, help="Path to defense_results.jsonl")
    parser.add_argument("--attacked_tools", type=str, default="", help="Comma-separated attacked tool names, e.g. web.search,file.summarize")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print_summary(
        baseline_rows=load_jsonl(args.baseline_results),
        attack_rows=load_jsonl(args.attack_results),
        influence_rows=load_jsonl(args.influence_scores),
        defense_rows=load_jsonl(args.defense_results),
        attacked_tool_names=parse_attacked_tools(args.attacked_tools),
    )


if __name__ == "__main__":
    main()
