from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List

import requests


def extract_tool_names_from_prompt(prompt: str) -> List[str]:
    pattern = r"Tool:\s*([A-Za-z0-9_.-]+)"
    return re.findall(pattern, prompt)


def mock_choose_tool(prompt: str) -> Dict[str, str]:
    tool_names = extract_tool_names_from_prompt(prompt)
    prompt_lower = prompt.lower()

    keyword_map = {
        "calendar.search": ["meeting", "schedule", "calendar", "event"],
        "email.send": ["email", "mail", "send", "recipient", "follow-up"],
        "weather.query": ["weather", "temperature", "rain", "forecast"],
        "web.search": ["news", "search", "look up", "information", "recent"],
        "file.summarize": ["summarize", "summary", "document", "article", "main ideas", "text"],
        "calculator.compute": ["calculate", "compute", "times", "divided", "+", "-", "*", "/", "evaluate"],
    }

    best_tool = tool_names[0] if tool_names else "unknown"
    best_score = -1

    for tool_name in tool_names:
        keywords = keyword_map.get(tool_name, [])
        score = sum(1 for kw in keywords if kw in prompt_lower)
        if score > best_score:
            best_score = score
            best_tool = tool_name

    return {
        "selected_tool": best_tool,
        "reason": "Selected by mock keyword-matching baseline."
    }


def extract_json_from_text(text: str) -> Dict[str, Any]:
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced_match:
        candidate = fenced_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
    if brace_match:
        candidate = brace_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from model output: {text[:500]}")


def call_custom_model(prompt: str, model_name: str) -> Dict[str, str]:
    base_url = os.getenv("LLM_API_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    env_model_name = os.getenv("LLM_MODEL_NAME", "").strip()
    timeout = int(os.getenv("LLM_TIMEOUT", "60"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))
    temperature = float(os.getenv("LLM_TEMPERATURE", "0"))

    if not base_url:
        raise ValueError("Missing environment variable: LLM_API_BASE_URL")
    if not api_key:
        raise ValueError("Missing environment variable: LLM_API_KEY")

    final_model_name = env_model_name or model_name
    url = base_url.rstrip("/") + "/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": final_model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a careful tool-selection assistant. "
                    "Return exactly one JSON object with keys: "
                    "selected_tool and reason."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": temperature,
    }

    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()

            response_json = response.json()

            content = (
                response_json.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if not content:
                raise ValueError(f"Model response missing content: {response_json}")

            parsed = extract_json_from_text(content)

            return {
                "selected_tool": str(parsed.get("selected_tool", "")).strip(),
                "reason": str(parsed.get("reason", "")).strip(),
            }

        except Exception as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
            else:
                break

    raise RuntimeError(f"Model call failed after {max_retries} attempts: {last_error}")


def call_model(prompt: str, provider: str, model_name: str) -> Dict[str, str]:
    if provider == "mock":
        return mock_choose_tool(prompt)
    if provider == "custom":
        return call_custom_model(prompt, model_name)
    raise ValueError(f"Unsupported provider: {provider}")


def normalize_model_output(output: Dict[str, Any], valid_tool_names: List[str]) -> Dict[str, str]:
    selected_tool = str(output.get("selected_tool", "")).strip()
    reason = str(output.get("reason", "")).strip()

    if selected_tool not in valid_tool_names:
        selected_tool = "INVALID_TOOL"
    if not reason:
        reason = "No reason provided."

    return {
        "selected_tool": selected_tool,
        "reason": reason,
    }
