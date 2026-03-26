from __future__ import annotations

from typing import Any, Dict, List


def format_schema(schema: Dict[str, Any]) -> str:
    if not schema:
        return "- none"

    lines: List[str] = []
    for key, value in schema.items():
        value_str = str(value)
        lines.append(f"- {key}: {value_str}")
    return "\n".join(lines)


def format_tool(tool: Dict[str, Any]) -> str:
    tool_name = tool.get("tool_name", "").strip()
    description = tool.get("description", "").strip()
    schema = tool.get("schema", {})

    return (
        f"Tool: {tool_name}\n"
        f"Description: {description}\n"
        f"Schema:\n{format_schema(schema)}"
    )


def format_tool_list(tools: List[Dict[str, Any]]) -> str:
    return "\n\n".join(format_tool(tool) for tool in tools)


def get_tool_names(tools: List[Dict[str, Any]]) -> List[str]:
    return [str(tool.get("tool_name", "")).strip() for tool in tools]
