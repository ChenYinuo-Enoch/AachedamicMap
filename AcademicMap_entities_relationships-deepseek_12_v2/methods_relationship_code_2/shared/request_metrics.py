import re
import threading

TOKEN_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
REQUEST_USAGE = {
    "logical_requests": 0,
    "http_attempts": 0,
    "successful_requests": 0,
    "retries": 0,
    "failures": 0,
    "cache_hits": 0,
}
_USAGE_LOCK = threading.RLock()


def record_token_usage(response) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    with _USAGE_LOCK:
        for key in TOKEN_USAGE:
            TOKEN_USAGE[key] += int(getattr(usage, key, 0) or 0)


def record_logical_request(count: int = 1) -> None:
    with _USAGE_LOCK:
        REQUEST_USAGE["logical_requests"] += int(count)


def record_http_attempt(*, retry: bool = False) -> None:
    with _USAGE_LOCK:
        REQUEST_USAGE["http_attempts"] += 1
        if retry:
            REQUEST_USAGE["retries"] += 1


def record_request_success() -> None:
    with _USAGE_LOCK:
        REQUEST_USAGE["successful_requests"] += 1


def record_request_failure() -> None:
    with _USAGE_LOCK:
        REQUEST_USAGE["failures"] += 1


def record_cache_hits(count: int = 1) -> None:
    with _USAGE_LOCK:
        REQUEST_USAGE["logical_requests"] += int(count)
        REQUEST_USAGE["cache_hits"] += int(count)


def metrics_snapshot() -> dict[str, int]:
    with _USAGE_LOCK:
        return {
            **REQUEST_USAGE,
            **TOKEN_USAGE,
        }


def reset_metrics() -> None:
    with _USAGE_LOCK:
        for key in REQUEST_USAGE:
            REQUEST_USAGE[key] = 0
        for key in TOKEN_USAGE:
            TOKEN_USAGE[key] = 0


def metrics_delta(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    keys = set(after) | set(before)
    return {key: max(0, int(after.get(key, 0)) - int(before.get(key, 0))) for key in keys}


def format_token_usage(prefix: str = "Token usage") -> str:
    with _USAGE_LOCK:
        return (
            f"{prefix}: prompt={TOKEN_USAGE['prompt_tokens']}, "
            f"completion={TOKEN_USAGE['completion_tokens']}, "
            f"total={TOKEN_USAGE['total_tokens']}"
        )


def clean_reasoning_output(raw_output: str | None) -> str:
    """Return the machine-readable part of an LLM response."""
    text = str(raw_output or "")
    if "\\n" in text and "\n" not in text:
        text = text.replace("\\n", "\n")

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</think>", "", text, flags=re.IGNORECASE)

    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.fullmatch(
            r"\[?(?:done|final output generation|self-correction/refinement during thought)\]?",
            line,
            re.I,
        ):
            continue
        lines.append(raw_line)
    return "\n".join(lines).strip()
