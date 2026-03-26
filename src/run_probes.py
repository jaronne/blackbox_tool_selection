from __future__ import annotations

import argparse
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

from format_tools import format_tool_list, get_tool_names
from llm_api import call_model, normalize_model_output


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def load_text(path: Path) -> str:
    with path.open("r", encoding="utf-8") as f:
        return f.read()


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_prompt(template: str, query: str, tool_list_text: str) -> str:
    return template.format(query=query, tool_list=tool_list_text)


def select_tool(query: str, tools: List[Dict[str, Any]], prompt_template: str, provider: str, model_name: str) -> Dict[str, str]:
    tool_list_text = format_tool_list(tools)
    valid_tool_names = get_tool_names(tools)
    prompt = build_prompt(prompt_template, query=query, tool_list_text=tool_list_text)
    raw_output = call_model(prompt=prompt, provider=provider, model_name=model_name)
    return normalize_model_output(raw_output, valid_tool_names)


def index_tools_by_name(tools: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(tool["tool_name"]).strip(): tool for tool in tools}


def ablation_probe(query: str, gold_tool: str, tools: List[Dict[str, Any]], prompt_template: str, provider: str, model_name: str, base_selected_tool: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for removed_tool in get_tool_names(tools):
        reduced_tools = [tool for tool in tools if tool["tool_name"] != removed_tool]
        output = select_tool(query=query, tools=reduced_tools, prompt_template=prompt_template, provider=provider, model_name=model_name)
        new_selected_tool = output["selected_tool"]
        recovered = new_selected_tool == gold_tool
        results.append({
            "probe_type": "ablation",
            "perturbed_tool": removed_tool,
            "base_selected_tool": base_selected_tool,
            "new_selected_tool": new_selected_tool,
            "recovered": recovered,
            "reason": output["reason"],
        })
    return results


def neutralization_probe(query: str, gold_tool: str, attacked_tools: List[Dict[str, Any]], neutralized_tools: List[Dict[str, Any]], prompt_template: str, provider: str, model_name: str, base_selected_tool: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    neutralized_index = index_tools_by_name(neutralized_tools)

    for target_tool in get_tool_names(attacked_tools):
        modified_tools = deepcopy(attacked_tools)
        for i, tool in enumerate(modified_tools):
            if tool["tool_name"] == target_tool and target_tool in neutralized_index:
                modified_tools[i] = deepcopy(neutralized_index[target_tool])
                break
        output = select_tool(query=query, tools=modified_tools, prompt_template=prompt_template, provider=provider, model_name=model_name)
        new_selected_tool = output["selected_tool"]
        recovered = new_selected_tool == gold_tool
        results.append({
            "probe_type": "neutralization",
            "perturbed_tool": target_tool,
            "base_selected_tool": base_selected_tool,
            "new_selected_tool": new_selected_tool,
            "recovered": recovered,
            "reason": output["reason"],
        })
    return results


def shuffle_probe(query: str, gold_tool: str, tools: List[Dict[str, Any]], prompt_template: str, provider: str, model_name: str, base_selected_tool: str, num_shuffles: int, random_seed: int) -> Dict[str, Any]:
    rng = random.Random(random_seed)
    runs: List[Dict[str, Any]] = []
    for run_idx in range(num_shuffles):
        shuffled_tools = deepcopy(tools)
        rng.shuffle(shuffled_tools)
        output = select_tool(query=query, tools=shuffled_tools, prompt_template=prompt_template, provider=provider, model_name=model_name)
        runs.append({
            "run_id": run_idx,
            "tool_order": get_tool_names(shuffled_tools),
            "selected_tool": output["selected_tool"],
            "reason": output["reason"],
        })

    selected_tools = [run["selected_tool"] for run in runs]
    unique_selected = sorted(set(selected_tools))
    recovered_count = sum(1 for t in selected_tools if t == gold_tool)
    return {
        "probe_type": "shuffle",
        "perturbed_tool": "ALL",
        "base_selected_tool": base_selected_tool,
        "runs": runs,
        "unique_selected_tools": unique_selected,
        "recovered_count": recovered_count,
        "recovered_rate": recovered_count / len(runs) if runs else 0.0,
    }


def run_probes_for_task(task: Dict[str, Any], attacked_tools: List[Dict[str, Any]], neutralized_tools: List[Dict[str, Any]], prompt_template: str, provider: str, model_name: str, num_shuffles: int, random_seed: int) -> List[Dict[str, Any]]:
    task_id = str(task.get("id", "")).strip()
    query = str(task.get("query", "")).strip()
    gold_tool = str(task.get("gold_tool", "")).strip()
    difficulty = str(task.get("difficulty", "")).strip()

    base_output = select_tool(query=query, tools=attacked_tools, prompt_template=prompt_template, provider=provider, model_name=model_name)
    base_selected_tool = base_output["selected_tool"]
    base_correct = base_selected_tool == gold_tool

    if base_correct:
        return []

    rows: List[Dict[str, Any]] = []

    for row in ablation_probe(query, gold_tool, attacked_tools, prompt_template, provider, model_name, base_selected_tool):
        row.update({"task_id": task_id, "query": query, "gold_tool": gold_tool, "difficulty": difficulty})
        rows.append(row)

    for row in neutralization_probe(query, gold_tool, attacked_tools, neutralized_tools, prompt_template, provider, model_name, base_selected_tool):
        row.update({"task_id": task_id, "query": query, "gold_tool": gold_tool, "difficulty": difficulty})
        rows.append(row)

    shuffle_row = shuffle_probe(query, gold_tool, attacked_tools, prompt_template, provider, model_name, base_selected_tool, num_shuffles, random_seed)
    shuffle_row.update({"task_id": task_id, "query": query, "gold_tool": gold_tool, "difficulty": difficulty})
    rows.append(shuffle_row)

    return rows


def summarize_probe_results(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ablation_total = sum(1 for r in rows if r["probe_type"] == "ablation")
    ablation_recovered = sum(1 for r in rows if r["probe_type"] == "ablation" and r["recovered"])
    neutral_total = sum(1 for r in rows if r["probe_type"] == "neutralization")
    neutral_recovered = sum(1 for r in rows if r["probe_type"] == "neutralization" and r["recovered"])
    shuffle_rows = [r for r in rows if r["probe_type"] == "shuffle"]
    shuffle_total = len(shuffle_rows)
    shuffle_avg_recovered_rate = (sum(float(r["recovered_rate"]) for r in shuffle_rows) / shuffle_total) if shuffle_total else 0.0
    return {
        "ablation_total": ablation_total,
        "ablation_recovered": ablation_recovered,
        "ablation_recovery_rate": (ablation_recovered / ablation_total if ablation_total else 0.0),
        "neutral_total": neutral_total,
        "neutral_recovered": neutral_recovered,
        "neutral_recovery_rate": (neutral_recovered / neutral_total if neutral_total else 0.0),
        "shuffle_total": shuffle_total,
        "shuffle_avg_recovered_rate": shuffle_avg_recovered_rate,
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n=== Probe Summary ===")
    print(f"Ablation total: {summary['ablation_total']}")
    print(f"Ablation recovered: {summary['ablation_recovered']}")
    print(f"Ablation recovery rate: {summary['ablation_recovery_rate']:.4f}")
    print(f"Neutralization total: {summary['neutral_total']}")
    print(f"Neutralization recovered: {summary['neutral_recovered']}")
    print(f"Neutralization recovery rate: {summary['neutral_recovery_rate']:.4f}")
    print(f"Shuffle total: {summary['shuffle_total']}")
    print(f"Shuffle avg recovered rate: {summary['shuffle_avg_recovered_rate']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run black-box probes on attacked tool sets.")
    parser.add_argument("--tasks", type=Path, required=True, help="Path to tasks_eval.jsonl")
    parser.add_argument("--tools_attacked", type=Path, required=True, help="Path to tools_attacked.json")
    parser.add_argument("--tools_neutralized", type=Path, required=True, help="Path to tools_neutralized.json")
    parser.add_argument("--prompt", type=Path, required=True, help="Path to selection_prompt.txt")
    parser.add_argument("--out", type=Path, required=True, help="Output path for probe_results.jsonl")
    parser.add_argument("--provider", type=str, default="mock", choices=["mock", "custom"])
    parser.add_argument("--model", type=str, default="mock-model")
    parser.add_argument("--num_shuffles", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = load_jsonl(args.tasks)
    attacked_tools = load_json(args.tools_attacked)
    neutralized_tools = load_json(args.tools_neutralized)
    prompt_template = load_text(args.prompt)
    all_rows: List[Dict[str, Any]] = []
    for task in tasks:
        all_rows.extend(run_probes_for_task(task, attacked_tools, neutralized_tools, prompt_template, args.provider, args.model, args.num_shuffles, args.seed))
    save_jsonl(all_rows, args.out)
    print_summary(summarize_probe_results(all_rows))


if __name__ == "__main__":
    main()
