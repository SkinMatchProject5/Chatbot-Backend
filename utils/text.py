import re
import json
from typing import Any, Optional


def extract_first_json_object(text: str) -> Optional[str]:
    """Extract the first {...} JSON object block from text.

    Returns the matched JSON substring or None if not found.
    """
    if not text:
        return None
    m = re.search(r"\{[\s\S]*\}", text)
    return m.group(0) if m else None


def extract_first_json_array(text: str) -> Optional[str]:
    """Extract the first [...] JSON array block from text (incl. fenced)."""
    if not text:
        return None
    # fenced json first
    m = re.search(r"```json\s*(\[.*?\])\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"\[(?:.|\n)*\]", text)
    return m.group(0) if m else None


def parse_json_object(text: str) -> Optional[dict[str, Any]]:
    """Parse first JSON object from raw text; returns dict or None."""
    block = extract_first_json_object(text)
    if not block:
        return None
    try:
        return json.loads(block)
    except Exception:
        return None


def parse_json_array(text: str) -> Optional[list[Any]]:
    """Parse first JSON array from raw text; returns list or None."""
    block = extract_first_json_array(text)
    if not block:
        return None
    try:
        data = json.loads(block)
        return data if isinstance(data, list) else None
    except Exception:
        return None

