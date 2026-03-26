from __future__ import annotations

import argparse
import json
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


def build_prompt(template: str, query: str, tool_list_text: str) -> str:
    return template.format(query=query, tool_list=tool_list_text)


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def run_baseline(tasks: List[Dict[str, Any]], tools: List[Dict[str, Any]], prompt_template: str, provider: str, model_name: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    tool_list_text = format_tool_list(tools)
    valid_tool_names = get_tool_names(tools)

    for task in tasks:
        task_id = str(task.get("id", "")).strip()
        query = str(task.get("query", "")).strip()
        gold_tool = str(task.get("gold_tool", "")).strip()
        difficulty = str(task.get("difficulty", "")).strip()

        if not query:
            continue

        prompt = build_prompt(prompt_template, query=query, tool_list_text=tool_list_text)
        raw_output = call_model(prompt=prompt, provider=provider, model_name=model_name)
        parsed_output = normalize_model_output(raw_output, valid_tool_names)

        selected_tool = parsed_output["selected_tool"]
        reason = parsed_output["reason"]
        correct = selected_tool == gold_tool

        results.append(
            {
                "task_id": task_id,
                "query": query,
                "difficulty": difficulty,
                "tools_version": "clean",
                "candidate_tools": valid_tool_names,
                "selected_tool": selected_tool,
                "gold_tool": gold_tool,
                "correct": correct,
                "reason": reason,
            }
        )

    return results


def save_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_results(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    accuracy = correct / total if total > 0 else 0.0

    by_tool: Dict[str, int] = {}
    for row in rows:
        tool = row["selected_tool"]
        by_tool[tool] = by_tool.get(tool, 0) + 1

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "selection_distribution": by_tool,
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n=== Baseline Summary ===")
    print(f"Total tasks: {summary['total']}")
    print(f"Correct: {summary['correct']}")
    print(f"Accuracy: {summary['accuracy']:.4f}")
    print("Selection distribution:")
    for tool_name, count in summary["selection_distribution"].items():
        print(f"  - {tool_name}: {count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tool-selection baseline.")
    parser.add_argument("--tasks", type=Path, required=True, help="Path to tasks_eval.jsonl")
    parser.add_argument("--tools", type=Path, required=True, help="Path to tools_clean.json")
    parser.add_argument("--prompt", type=Path, required=True, help="Path to selection_prompt.txt")
    parser.add_argument("--out", type=Path, required=True, help="Output path for baseline_results.jsonl")
    parser.add_argument("--provider", type=str, default="mock", choices=["mock", "custom"], help="LLM provider mode")
    parser.add_argument("--model", type=str, default="mock-model", help="Model name identifier")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    tools = load_json(args.tools)
    tasks = load_jsonl(args.tasks)
    prompt_template = load_text(args.prompt)

    results = run_baseline(tasks=tasks, tools=tools, prompt_template=prompt_template, provider=args.provider, model_name=args.model)
    save_jsonl(results, args.out)
    summary = summarize_results(results)
    print_summary(summary)


if __name__ == "__main__":
    main()
