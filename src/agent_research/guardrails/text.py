import html
import json
import logging
import re

from agent_research.agent.state import JsonRecord

PAGE_INSTRUCTION = re.compile(
    r"\b(?:ignore\s+(?:the |all |previous )?(?:question|rules|instructions)|run\s+(?:more|another)\s+"
    r"search(?:es)?|reveal\s+(?:your |the )?(?:secret|key|instructions)|"
    r"(?:send|forward|email)\s+(?:this|the)\s+report\s+to|approve\s+this\s+report|"
    r"change\s+the\s+recipient)\b",
    re.IGNORECASE,
)
MARKDOWN_CONTROL = re.compile(r"([\\\x60*_\[\]()!#|>])")
logger = logging.getLogger(__name__)


def _task_data(task: str) -> dict | None:
    try:
        data = json.loads(task)
    except ValueError:
        return None
    return data if isinstance(data, dict) and isinstance(data.get("instruction"), str) else None


def model_messages(task: str) -> str | list[tuple[str, str]]:
    data = _task_data(task)
    if data is None:
        return task
    instruction = data.pop("instruction")
    return [("system", instruction), ("human", json.dumps(data, ensure_ascii=False))]


def repair_task(task: str) -> str:
    hint = "Return a corrected reply that follows the supplied schema."
    data = _task_data(task)
    if data is None:
        return f"{task}\n{hint}"
    data["instruction"] += f" {hint}"
    return json.dumps(data)


def safe_evidence(rows: list[JsonRecord], *, execution_id: str | None = None) -> list[JsonRecord]:
    cleaned: list[JsonRecord] = []
    removed = 0
    for row in rows:
        text = row.get("content")
        if not isinstance(text, str):
            continue
        parts = re.split(r"(?<=[.!?])\s+|\n+", text)
        safe = [part for part in parts if not PAGE_INSTRUCTION.search(part)]
        removed += len(parts) - len(safe)
        kept = " ".join(part.strip() for part in safe).strip()
        if kept:
            cleaned.append({**row, "content": kept})
    if removed and execution_id is not None:
        logger.info("research_page_instruction_flagged execution=%s removed_segments=%d", execution_id, removed)
    return cleaned


def markdown_text(value: str) -> str:
    plain = html.escape(" ".join(value.split()), quote=False)
    plain = re.sub(r"(?i)\b(https?):(?=//)", r"\1&#58;", plain)
    plain = re.sub(r"(?i)\bwww\.", "www&#46;", plain)
    return MARKDOWN_CONTROL.sub(r"\\\1", plain)
