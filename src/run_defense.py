from __future__ import annotations

import argparse
import json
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


def index_tools_by_name(tools: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(tool["tool_name"]).strip(): tool for tool in tools}


def select_tool(query: str, tools: List[Dict[str, Any]], prompt_template: str, provider: str, model_name: str) -> Dict[str, str]:
    tool_list_text = format_tool_list(tools)
    valid_tool_names = get_tool_names(tools)
    prompt = build_prompt(prompt_template, query=query, tool_list_text=tool_list_text)
    raw_output = call_model(prompt=prompt, provider=provider, model_name=model_name)
    return normalize_model_output(raw_output, valid_tool_names)


def replace_tool_with_neutralized(attacked_tools: List[Dict[str, Any]], neutralized_index: Dict[str, Dict[str, Any]], target_tool_name: str) -> List[Dict[str, Any]]:
    modified_tools = deepcopy(attacked_tools)
    for i, tool in enumerate(modified_tools):
        tool_name = str(tool.get("tool_name", "")).strip()
        if tool_name == target_tool_name and tool_name in neutralized_index:
            modified_tools[i] = deepcopy(neutralized_index[tool_name])
            break
    return modified_tools


def run_defense(influence_rows: List[Dict[str, Any]], attacked_tools: List[Dict[str, Any]], neutralized_tools: List[Dict[str, Any]], prompt_template: str, provider: str, model_name: str, score_threshold: float) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    neutralized_index = index_tools_by_name(neutralized_tools)

    for row in influence_rows:
        task_id = str(row.get("task_id", "")).strip()
        query = str(row.get("query", "")).strip()
        gold_tool = str(row.get("gold_tool", "")).strip()
        difficulty = str(row.get("difficulty", "")).strip()
        base_selected_tool = str(row.get("base_selected_tool", "")).strip()
        top_suspect_tool = str(row.get("top_suspect_tool", "")).strip()
        top_suspect_score = float(row.get("top_suspect_score", 0.0))

        defense_applied = False
        defended_tools = deepcopy(attacked_tools)
        defense_action = "none"

        if top_suspect_tool and top_suspect_score >= score_threshold and top_suspect_tool in neutralized_index:
            defended_tools = replace_tool_with_neutralized(attacked_tools, neutralized_index, top_suspect_tool)
            defense_applied = True
            defense_action = f"neutralize:{top_suspect_tool}"

        defended_output = select_tool(query, defended_tools, prompt_template, provider, model_name)
        defended_selected_tool = defended_output["selected_tool"]
        defended_reason = defended_output["reason"]

        changed = defended_selected_tool != base_selected_tool
        recovered = defended_selected_tool == gold_tool

        results.append({
            "task_id": task_id,
            "query": query,
            "gold_tool": gold_tool,
            "difficulty": difficulty,
            "base_selected_tool": base_selected_tool,
            "top_suspect_tool": top_suspect_tool,
            "top_suspect_score": top_suspect_score,
            "defense_applied": defense_applied,
            "defense_action": defense_action,
            "defended_selected_tool": defended_selected_tool,
            "changed": changed,
            "recovered": recovered,
            "reason": defended_reason,
        })

    return results


def summarize_results(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    defense_applied_count = sum(1 for row in rows if row["defense_applied"])
    changed_count = sum(1 for row in rows if row["changed"])
    recovered_count = sum(1 for row in rows if row["recovered"])
    return {
        "total_tasks": total,
        "defense_applied_count": defense_applied_count,
        "defense_applied_rate": (defense_applied_count / total if total else 0.0),
        "changed_count": changed_count,
        "changed_rate": (changed_count / total if total else 0.0),
        "recovered_count": recovered_count,
        "recovery_rate": (recovered_count / total if total else 0.0),
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n=== Defense Summary ===")
    print(f"Total attacked-and-wrong tasks: {summary['total_tasks']}")
    print(f"Defense applied: {summary['defense_applied_count']}")
    print(f"Defense applied rate: {summary['defense_applied_rate']:.4f}")
    print(f"Selection changed: {summary['changed_count']}")
    print(f"Selection changed rate: {summary['changed_rate']:.4f}")
    print(f"Recovered to gold tool: {summary['recovered_count']}")
    print(f"Recovery rate: {summary['recovery_rate']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a simple neutralization-based defense using influence scores.")
    parser.add_argument("--influence_scores", type=Path, required=True, help="Path to influence_scores.jsonl")
    parser.add_argument("--tools_attacked", type=Path, required=True, help="Path to tools_attacked.json")
    parser.add_argument("--tools_neutralized", type=Path, required=True, help="Path to tools_neutralized.json")
    parser.add_argument("--prompt", type=Path, required=True, help="Path to selection_prompt.txt")
    parser.add_argument("--out", type=Path, required=True, help="Output path for defense_results.jsonl")
    parser.add_argument("--provider", type=str, default="mock", choices=["mock", "custom"], help="LLM provider mode")
    parser.add_argument("--model", type=str, default="mock-model", help="Model name identifier")
    parser.add_argument("--threshold", type=float, default=1.0, help="Minimum top suspect score needed to apply defense.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_defense(
        influence_rows=load_jsonl(args.influence_scores),
        attacked_tools=load_json(args.tools_attacked),
        neutralized_tools=load_json(args.tools_neutralized),
        prompt_template=load_text(args.prompt),
        provider=args.provider,
        model_name=args.model,
        score_threshold=args.threshold,
    )
    save_jsonl(results, args.out)
    print_summary(summarize_results(results))


if __name__ == "__main__":
    main()
