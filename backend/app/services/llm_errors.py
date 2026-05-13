from __future__ import annotations


SOCKSIO_HINT = (
    "当前环境启用了 SOCKS 代理，但 Python 缺少 socksio 依赖。"
    "请在后端环境执行：pip install 'httpx[socks]'，或执行：pip install socksio。"
    "安装后重新启动 uvicorn。"
)


def humanize_llm_error(exc: Exception) -> str:
    message = str(exc)
    if "socksio" in message.lower() or "httpx[socks]" in message.lower() or "SOCKS proxy" in message:
        return SOCKSIO_HINT
    if "timed out" in message.lower() or "timeout" in message.lower():
        return (
            "LLM 调用超时：模型服务在当前时间窗口内没有返回结果。"
            "可在 .env 中增加 OPENAI_TIMEOUT_SECONDS=120（或更高），"
            "必要时再配合 OPENAI_MAX_RETRIES=3，并确认 OPENAI_BASE_URL 指向的服务当前响应正常。"
        )
    if "connection error" in message.lower() or "connecterror" in message.lower():
        return (
            "LLM 连接失败：无法连接到 OPENAI_BASE_URL 指向的模型服务。"
            "请确认后端环境可以访问该地址，代理 127.0.0.1:7891 是否正在运行，"
            "以及 OPENAI_BASE_URL/OPENAI_MODEL 是否正确。"
        )
    return f"LLM 调用失败：{message}"
