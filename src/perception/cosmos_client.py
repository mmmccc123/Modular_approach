"""Cosmos Reason2 client — live vLLM or debug fixtures."""

import base64
import json
import os
import re
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import requests
import yaml

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SETTINGS_PATH = Path(__file__).parent / "perception_settings.yaml"
CLASSIC_ROOT = Path(__file__).resolve().parents[2]
_ASSET_SEARCH_ROOTS = (
    CLASSIC_ROOT,
    Path("/workspace/classic"),
    Path("/home/wolfwagen/Minchan_dir/modular/classic"),
)
DEFAULT_VLLM_URL = "http://localhost:8000/v1/chat/completions"
COSMOS_MODEL = "nvidia/Cosmos-Reason2-2B"


class CosmosMode(str, Enum):
    LIVE = "live"
    DEBUG = "debug"
    OLLAMA = "ollama"


def make_payload(
    prompt: str = "hi",
    image_url: Optional[str] = None,
    reasoning: bool = False,
    calling_tools: bool = False,
) -> dict:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "move_robot",
                "description": "make vehicle go straight, turn left, turn right",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {
                            "type": "string",
                            "description": "direction: straight, right, or left",
                        }
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "stop_robot",
                "description": "make vehicle stop",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "next_task",
                "description": "proceed to next instruction",
            },
        },
    ]

    if reasoning:
        reasoning_prompt = (
            "Answer the question using the following format:\n\n"
            "<think>\n"
            "Your reasoning.\n"
            "</think>\n\n"
            "Write your final answer immediately after the </think> tag."
        )
    else:
        reasoning_prompt = ""

    message_system = {
        "role": "system",
        "content": "you are controlling the vehicle with egocentric view",
    }
    message_user = {
        "role": "user",
        "content": [{"type": "text", "text": prompt + reasoning_prompt}],
    }

    if image_url is not None:
        if os.path.exists(image_url):
            with open(image_url, "rb") as img_file:
                base64_img = base64.b64encode(img_file.read()).decode("utf-8")
        elif image_url.startswith("data:image/"):
            base64_img = image_url
        else:
            base64_img = f"data:video/mp4;base64,{image_url}"

        message_user["content"].append(
            {"type": "image_url", "image_url": {"url": base64_img}}
        )

    if calling_tools:
        return {
            "model": COSMOS_MODEL,
            "messages": [message_system, message_user],
            "tools": tools,
            "tool_choice": "required",
        }

    return {
        "model": COSMOS_MODEL,
        "messages": [message_system, message_user],
    }


def load_settings() -> dict:
    candidates = [SETTINGS_PATH]
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(
            Path(get_package_share_directory("modular_perception_pkg"))
            / "config"
            / "perception_settings.yaml"
        )
    except Exception:
        pass

    for path in candidates:
        if path.exists():
            with open(path) as f:
                return yaml.safe_load(f) or {}

    return {
        "cosmos_mode": CosmosMode.DEBUG.value,
        "cosmos_fixture": "instruction_navigate.json",
    }


def load_fixture(name: str) -> dict:
    path = FIXTURES_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Cosmos fixture not found: {path}")
    with open(path) as f:
        return json.load(f)


def vlm_inference_loop(payload: dict, vllm_url: str = DEFAULT_VLLM_URL) -> tuple[str, list, dict]:
    response = requests.post(vllm_url, json=payload, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"vLLM Error {response.status_code}: {response.text}")

    body = response.json()
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []
    usage = body.get("usage", {})
    return content, tool_calls, usage


def parse_instruction_from_cosmos(content: str, tool_calls: Optional[list] = None) -> dict:
    if content:
        thinking_match = re.search(r"</think>\s*(.*)", content, re.IGNORECASE | re.DOTALL)
        if thinking_match:
            content = thinking_match.group(1).strip()

        for pattern in (r"\{.*\}", r"\[.*\]"):
            match = re.search(pattern, content, re.DOTALL)
            if not match:
                continue
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, list):
                    return {
                        "action": "navigate",
                        "target": {},
                        "multi_step": [{"action": step, "target": {}} for step in parsed],
                    }
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

        decision = content.strip().lower()
        if decision:
            return {"action": "move", "target": {"direction": decision}}

    if tool_calls:
        fn = tool_calls[0].get("function", {})
        args_raw = fn.get("arguments", "{}")
        try:
            args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
        except json.JSONDecodeError:
            args = {}
        return {"action": fn.get("name", "unknown"), "target": args}

    return {"action": "unknown", "raw": content}


def query_cosmos(
    prompt: str,
    image_path: Optional[str] = None,
    mode: Optional[str] = None,
    fixture_name: Optional[str] = None,
    reasoning: bool = True,
    calling_tools: bool = False,
) -> dict[str, Any]:
    settings = load_settings()
    mode = (mode or settings.get("cosmos_mode", CosmosMode.DEBUG.value)).lower()
    fixture_name = fixture_name or settings.get("cosmos_fixture", "instruction_navigate.json")


    if mode == CosmosMode.DEBUG.value:
        fixture = load_fixture(fixture_name)
        parsed = fixture.get("parsed_instruction")
        if parsed is None:
            parsed = parse_instruction_from_cosmos(
                fixture.get("content", ""),
                fixture.get("tool_calls"),
            )
        return {
            "mode": CosmosMode.DEBUG.value,
            "fixture": fixture_name,
            "content": fixture.get("content", ""),
            "tool_calls": fixture.get("tool_calls", []),
            "parsed_instruction": parsed,
        }




    payload = make_payload(
        prompt,
        image_url=image_path,
        reasoning=reasoning,
        calling_tools=calling_tools,
    )
    vllm_url = settings.get("vllm_url", DEFAULT_VLLM_URL)
    content, tool_calls, usage = vlm_inference_loop(payload, vllm_url)
    return {
        "mode": CosmosMode.LIVE.value,
        "content": content,
        "tool_calls": tool_calls,
        "usage": usage,
        "parsed_instruction": parse_instruction_from_cosmos(content, tool_calls),
    }
