"""Helpers for parsing LLM-emitted JSON.

LLMs often wrap JSON output in ``` fences or prepend prose; this module
strips the wrapper before json.loads(). Returning a dict; callers that
need stricter validation should layer their own type/key checks on top.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def parse_llm_json(content: str) -> Any:
    """Parse a JSON value from possibly fenced/prose-wrapped LLM output.

    Strategy:
      1. Strip ```json...``` fences (most common LLM wrapping).
      2. If still not starting with { or [, slice the first '{' to last '}'.
      3. json.loads.

    Raises json.JSONDecodeError on malformed payloads.
    """
    text = content.strip()
    fenced = _FENCED_BLOCK_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    if not text.startswith(("{", "[")):
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    return json.loads(text)
