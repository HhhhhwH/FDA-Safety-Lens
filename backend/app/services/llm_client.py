from __future__ import annotations

import os

import httpx

ChatOpenAI = None
DEFAULT_TIMEOUT_SECONDS = 90
DEFAULT_CONNECT_TIMEOUT_SECONDS = 20


def _verify_ssl() -> bool:
    value = os.getenv("OPENAI_VERIFY_SSL", "true").strip().lower()
    return value not in {"0", "false", "no", "off"}


def _env_positive_int(name: str) -> int | None:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _resolve_timeout(requested_timeout: int) -> int:
    override = _env_positive_int("OPENAI_TIMEOUT_SECONDS")
    if override is not None:
        return override
    floor = _env_positive_int("OPENAI_TIMEOUT_FLOOR_SECONDS") or DEFAULT_TIMEOUT_SECONDS
    return max(requested_timeout, floor)


def create_chat_openai(*, temperature: float, timeout: int) -> ChatOpenAI:
    global ChatOpenAI
    if ChatOpenAI is None:
        from langchain_openai import ChatOpenAI as ImportedChatOpenAI

        ChatOpenAI = ImportedChatOpenAI
    verify = _verify_ssl()
    resolved_timeout = _resolve_timeout(timeout)
    connect_timeout = _env_positive_int("OPENAI_CONNECT_TIMEOUT_SECONDS") or min(
        DEFAULT_CONNECT_TIMEOUT_SECONDS, resolved_timeout
    )
    http_timeout = httpx.Timeout(resolved_timeout, connect=connect_timeout)
    http_client = None if verify else httpx.Client(verify=False, trust_env=True, timeout=http_timeout)
    max_retries_env = os.getenv("OPENAI_MAX_RETRIES", "2")
    try:
        max_retries = max(0, int(max_retries_env))
    except ValueError:
        max_retries = 2
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        temperature=temperature,
        timeout=resolved_timeout,
        max_retries=max_retries,
        http_client=http_client,
        http_socket_options=(),
    )
