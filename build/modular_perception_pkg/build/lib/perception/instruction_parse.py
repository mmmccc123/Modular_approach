import json
import re
from dataclasses import dataclass, field
from typing import Optional

from .cosmos_client import CosmosMode, load_settings, query_cosmos

SYSTEM_PROMPT = (
    "You are a robot instruction parser. Convert natural language navigation "
    "instructions to JSON with this schema:\n"
    "{\n"
    '  "action": "navigate|stop|follow",\n'
    '  "target": {"class": "...", "landmark": "..."},\n'
    '  "constraints": ["avoid people"],\n'
    '  "multi_step": [{"action": "...", "target": {...}}]\n'
    "}\n"
    "Return ONLY valid JSON."
)


def parse_instruction(text: str, image_path: Optional[str] = None) -> dict:
    settings = load_settings()
    mode = settings.get("instruction_mode", settings.get("cosmos_mode", CosmosMode.DEBUG.value))

    if mode in (CosmosMode.DEBUG.value, CosmosMode.LIVE.value):
        result = query_cosmos(
            prompt=f"{SYSTEM_PROMPT}\n\nInstruction: {text}",
            image_path=image_path,
            mode=mode,
            fixture_name=settings.get("cosmos_fixture"),
            reasoning=True,
        )
        parsed = result.get("parsed_instruction")
        if parsed:
            return parsed
        return _parse_json_from_text(result.get("content", ""), fallback=text)

    return _parse_with_ollama(text)


def _parse_json_from_text(raw: str, fallback: str = "") -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"action": "unknown", "raw": fallback or raw}


def _parse_with_ollama(text: str) -> dict:
    try:
        import ollama
    except ImportError:
        return {"action": "unknown", "raw": text}

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    return _parse_json_from_text(response["message"]["content"].strip(), fallback=text)


class task_status:
    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    FAILED = "failed"


TaskStatus = task_status


@dataclass
class Task:
    action: str
    target: dict
    constraints: list = field(default_factory=list)
    status: str = task_status.PENDING
    result: Optional[dict] = None


class task_memory:
    def __init__(self):
        self.queue: list[Task] = []
        self.history: list[Task] = []
        self.current: Optional[Task] = None

    def load_instruction(self, parsed):
        self.queue = []
        main_task = Task(
            action=parsed["action"],
            target=parsed["target"],
            constraints=parsed.get("constraints", []),
        )
        self.queue.append(main_task)

        for sub in parsed.get("multi_step", []):
            self.queue.append(
                Task(
                    action=sub["action"],
                    target=sub.get("target", {}),
                    constraints=sub.get("constraints", []),
                )
            )

    def start_next(self) -> Optional[Task]:
        if self.current:
            self.history.append(self.current)
        if not self.queue:
            self.current = None
            return None
        self.current = self.queue.pop(0)
        self.current.status = TaskStatus.ACTIVE
        return self.current

    def complete_current(self, result: dict = None):
        if self.current:
            self.current.status = TaskStatus.DONE
            self.current.result = result or {}

    def fail_current(self, reason: str):
        if self.current:
            self.current.status = TaskStatus.FAILED
            self.current.result = {"reason": reason}

    def status_report(self):
        return {
            "current": self.current.action if self.current else None,
            "queue": [t.action for t in self.queue],
            "done": [t.action for t in self.history if t.status == TaskStatus.DONE],
            "failed": [t.action for t in self.history if t.status == TaskStatus.FAILED],
        }
