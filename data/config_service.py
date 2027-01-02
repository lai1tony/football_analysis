from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
LEGACY_MODEL_KEYS = {
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "MODEL_PROVIDER",
    "OPENAI_MODEL_PREDICTOR",
}

_OPENAI_REQUEST_LOCKS: dict[str, threading.Lock] = {}
_OPENAI_REQUEST_LOCKS_GUARD = threading.Lock()
_OPENAI_LAST_REQUEST_AT: dict[str, float] = {}

DEFAULT_REVIEW_MAX_TOKENS = 900
MIN_REVIEW_MAX_TOKENS = 256
MAX_REVIEW_MAX_TOKENS = 4096


class ChatProtocolError(RuntimeError):
    def __init__(
        self,
        public_message: str,
        diagnostic: str = "",
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.diagnostic = diagnostic or public_message
        self.retryable = retryable

    def __str__(self) -> str:
        return self.public_message


class ChatTruncatedError(ChatProtocolError):
    """The provider stopped generation at its token limit."""


def load_env_config() -> dict[str, str]:
    """Load .env file and return as dict."""
    config: dict[str, str] = {}
    if not ENV_PATH.exists():
        return config
    with open(ENV_PATH, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().lstrip("\ufeff")] = value.strip()
    return config


def save_env_config(config: dict[str, str]) -> None:
    """Save config dict to .env file."""
    lines = [f"{key}={value}\n" for key, value in config.items()]
    with open(ENV_PATH, "w", encoding="utf-8") as file:
        file.writelines(lines)


def _truncate_text(text: str, limit: int = 320) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 1]}…"


def get_review_max_tokens(value: Any | None = None) -> int:
    raw_value = os.getenv("COLLECTION_REVIEW_MAX_TOKENS", "") if value is None else value
    text = str(raw_value or "").strip()
    if not text:
        return DEFAULT_REVIEW_MAX_TOKENS
    try:
        parsed = int(text)
    except ValueError:
        return DEFAULT_REVIEW_MAX_TOKENS
    return max(MIN_REVIEW_MAX_TOKENS, min(MAX_REVIEW_MAX_TOKENS, parsed))


def get_review_reasoning_effort(value: Any | None = None) -> str:
    raw_value = os.getenv("COLLECTION_REVIEW_REASONING_EFFORT", "") if value is None else value
    effort = str(raw_value or "").strip().lower()
    return effort if effort in {"low", "medium", "high", "xhigh"} else "xhigh"


def _candidate_chat_endpoints(base_url: str) -> list[str]:
    base = base_url.rstrip("/")
    if base.lower().endswith("/chat/completions"):
        return [base]

    candidates = [f"{base}/chat/completions"]
    if not base.lower().endswith("/v1"):
        candidates.append(f"{base}/v1/chat/completions")

    unique_candidates: list[str] = []
    seen = set()
    for url in candidates:
        if url in seen:
            continue
        seen.add(url)
        unique_candidates.append(url)
    return unique_candidates


def _extract_text_fragment(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        text_value = value.get("text")
        if isinstance(text_value, str):
            return text_value.strip()
        if isinstance(text_value, dict):
            nested = text_value.get("value")
            if isinstance(nested, str):
                return nested.strip()
        value_field = value.get("value")
        if isinstance(value_field, str):
            return value_field.strip()
        return ""
    if isinstance(value, list):
        parts = [_extract_text_fragment(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    return str(value).strip()


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                fragment = item.strip()
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    fragment = _extract_text_fragment(item.get("text"))
                else:
                    fragment = _extract_text_fragment(item)
            else:
                fragment = ""
            if fragment:
                parts.append(fragment)
        return "\n".join(parts).strip()
    return _extract_text_fragment(content)


def _response_summary(
    *,
    endpoint: str,
    response_payload: Any | None = None,
    raw_text: str = "",
) -> str:
    parts = [f"endpoint={endpoint}"]
    finish_reason = ""
    if isinstance(response_payload, dict):
        choices = response_payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish_reason = str(choices[0].get("finish_reason", "") or "").strip()
    if finish_reason:
        parts.append(f"finish_reason={finish_reason}")

    response_excerpt = _truncate_text(raw_text)
    if not response_excerpt and response_payload is not None:
        try:
            response_excerpt = _truncate_text(json.dumps(response_payload, ensure_ascii=False))
        except TypeError:
            response_excerpt = _truncate_text(repr(response_payload))
    if response_excerpt:
        parts.append(f"response={response_excerpt}")
    return " | ".join(parts)


def _extract_chat_content(
    response_payload: dict[str, Any],
    *,
    endpoint: str,
    raw_text: str = "",
    require_non_empty_content: bool = False,
) -> str:
    choices = response_payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ChatProtocolError(
            "模型响应格式异常",
            _response_summary(endpoint=endpoint, response_payload=response_payload, raw_text=raw_text),
        )

    choice = choices[0]
    content = ""
    message = choice.get("message")
    if isinstance(message, dict):
        content = _extract_text_from_content(message.get("content", ""))
    if not content:
        content = _extract_text_from_content(choice.get("text", ""))
    content = content.strip()
    finish_reason = str(choice.get("finish_reason", "") or "").strip().lower()
    if require_non_empty_content and finish_reason in {"length", "max_tokens"}:
        raise ChatTruncatedError(
            "模型回复被截断",
            _response_summary(endpoint=endpoint, response_payload=response_payload, raw_text=raw_text),
            retryable=True,
        )
    if require_non_empty_content and not content:
        raise ChatProtocolError(
            "模型返回空响应",
            _response_summary(endpoint=endpoint, response_payload=response_payload, raw_text=raw_text),
            retryable=True,
        )
    return content


def _request_bucket(base_url: str) -> str:
    return base_url.rstrip("/").lower()


def _get_request_lock(bucket: str) -> threading.Lock:
    with _OPENAI_REQUEST_LOCKS_GUARD:
        lock = _OPENAI_REQUEST_LOCKS.get(bucket)
        if lock is None:
            lock = threading.Lock()
            _OPENAI_REQUEST_LOCKS[bucket] = lock
        return lock


def _wait_for_request_slot(bucket: str, min_interval_seconds: float) -> None:
    if min_interval_seconds <= 0:
        return
    last_request_at = _OPENAI_LAST_REQUEST_AT.get(bucket, 0.0)
    wait_seconds = min_interval_seconds - (time.monotonic() - last_request_at)
    if wait_seconds > 0:
        time.sleep(wait_seconds)


def _mark_request_finished(bucket: str) -> None:
    _OPENAI_LAST_REQUEST_AT[bucket] = time.monotonic()


def _retry_delay_seconds(
    exc: urllib.error.HTTPError,
    attempt: int,
    retry_backoff_seconds: float,
) -> float:
    retry_after = exc.headers.get("Retry-After") if exc.headers else ""
    if retry_after:
        try:
            return max(float(retry_after), 0.0)
        except ValueError:
            pass
    return max(retry_backoff_seconds, 0.5) * (2**attempt)


def _generic_retry_delay(attempt: int, retry_backoff_seconds: float) -> float:
    return max(retry_backoff_seconds, 0.5) * (2**attempt)


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError | socket.timeout):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, TimeoutError | socket.timeout):
            return True
        return "timed out" in str(reason).lower()
    return "timed out" in str(exc).lower()


def _is_retryable_connection_error(exc: BaseException) -> bool:
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(
        reason,
        (ConnectionAbortedError, ConnectionResetError, BrokenPipeError),
    ) or getattr(reason, "winerror", None) in {10053, 10054}


def _format_http_error(exc: urllib.error.HTTPError, body: str) -> str:
    if exc.code == 403 and "1010" in body.lower():
        response = _truncate_text(body, 240)
        return (
            "HTTP 错误 403（Cloudflare 1010）：上游按客户端请求特征拦截了连接。"
            f"请确认 Base URL 并联系 API 服务提供方放行。响应：{response}"
        )
    if body:
        return f"HTTP 错误 {exc.code}: {_truncate_text(body, 240)}"
    return f"HTTP 错误 {exc.code}: {exc.reason}"


def is_response_format_unsupported(exc: BaseException) -> bool:
    text = str(exc).lower()
    if "response_format" not in text and "json_object" not in text:
        return False
    markers = (
        "unsupported",
        "not support",
        "not supported",
        "unknown parameter",
        "invalid parameter",
        "invalid_request_error",
        "not allowed",
    )
    return any(marker in text for marker in markers)


def request_openai_compatible_chat(
    base_url: str,
    api_key: str,
    model: str,
    *,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 128,
    timeout: int = 20,
    response_format: dict[str, Any] | None = None,
    max_retries: int = 0,
    retry_backoff_seconds: float = 4.0,
    min_interval_seconds: float = 0.0,
    serialize_requests: bool = False,
    pace_requests: bool = False,
    require_non_empty_content: bool = False,
    truncation_retry_messages: list[dict[str, str]] | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible /chat/completions endpoint."""
    if not base_url or not api_key or not model:
        raise ValueError("缺少必要参数：base_url, api_key, model")

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        payload["response_format"] = response_format
    if extra_payload:
        payload.update(extra_payload)

    last_error: Exception | None = None
    bucket = _request_bucket(base_url)
    request_lock = _get_request_lock(bucket)

    def _run_request() -> dict[str, Any]:
        nonlocal last_error
        for endpoint in _candidate_chat_endpoints(base_url):
            attempt = 0
            while True:
                if pace_requests:
                    paced_bucket = f"parallel:{bucket}"
                    with _get_request_lock(paced_bucket):
                        _wait_for_request_slot(paced_bucket, min_interval_seconds)
                        _OPENAI_LAST_REQUEST_AT[paced_bucket] = time.monotonic()
                else:
                    _wait_for_request_slot(bucket, min_interval_seconds)
                request = urllib.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                        "User-Agent": "football-analysis/1.0",
                        "Connection": "close",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        raw_text = response.read().decode("utf-8", errors="replace")
                    response_payload = json.loads(raw_text)
                    content = _extract_chat_content(
                        response_payload,
                        endpoint=endpoint,
                        raw_text=raw_text,
                        require_non_empty_content=require_non_empty_content,
                    )
                    _mark_request_finished(bucket)
                    return {
                        "endpoint": endpoint,
                        "content": content,
                        "response": response_payload,
                        "raw_response": raw_text,
                    }
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", errors="replace")
                    _mark_request_finished(bucket)
                    last_error = RuntimeError(_format_http_error(exc, body))
                    if exc.code in {404, 405}:
                        break
                    if exc.code == 429 and attempt < max_retries:
                        time.sleep(_retry_delay_seconds(exc, attempt, retry_backoff_seconds))
                        attempt += 1
                        continue
                    raise last_error from exc
                except ChatProtocolError as exc:
                    _mark_request_finished(bucket)
                    last_error = exc
                    if exc.retryable and attempt < max_retries:
                        if isinstance(exc, ChatTruncatedError) and truncation_retry_messages:
                            if payload["max_tokens"] < MAX_REVIEW_MAX_TOKENS:
                                payload["max_tokens"] = MAX_REVIEW_MAX_TOKENS
                            else:
                                payload["messages"] = truncation_retry_messages
                        time.sleep(_generic_retry_delay(attempt, retry_backoff_seconds))
                        attempt += 1
                        continue
                    raise
                except urllib.error.URLError as exc:
                    _mark_request_finished(bucket)
                    if (
                        _is_timeout_error(exc) or _is_retryable_connection_error(exc)
                    ) and attempt < max_retries:
                        time.sleep(_generic_retry_delay(attempt, retry_backoff_seconds))
                        attempt += 1
                        continue
                    raise RuntimeError(f"网络错误: {exc.reason}") from exc
                except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError) as exc:
                    _mark_request_finished(bucket)
                    if attempt < max_retries:
                        time.sleep(_generic_retry_delay(attempt, retry_backoff_seconds))
                        attempt += 1
                        continue
                    raise RuntimeError(f"网络错误: {exc}") from exc
                except (TimeoutError, socket.timeout) as exc:
                    _mark_request_finished(bucket)
                    if attempt < max_retries:
                        time.sleep(_generic_retry_delay(attempt, retry_backoff_seconds))
                        attempt += 1
                        continue
                    raise RuntimeError(f"请求超时: {exc}") from exc
                except json.JSONDecodeError as exc:
                    _mark_request_finished(bucket)
                    raise RuntimeError(f"响应不是有效 JSON: {exc}") from exc

        if last_error is not None:
            raise last_error
        raise RuntimeError("未能请求聊天接口")

    if serialize_requests:
        with request_lock:
            return _run_request()
    return _run_request()


def _test_openai_compatible_api(base_url: str, api_key: str, model: str) -> dict[str, Any]:
    try:
        for attempt in range(2):
            try:
                response = request_openai_compatible_chat(
                    base_url,
                    api_key,
                    model,
                    messages=[{"role": "user", "content": "请只回复 OK，不要输出推理过程。"}],
                    temperature=0.0,
                    max_tokens=128,
                    timeout=20,
                    max_retries=2,
                    serialize_requests=True,
                    require_non_empty_content=True,
                )
            except ChatProtocolError as exc:
                if exc.retryable and attempt == 0:
                    time.sleep(0.5)
                    continue
                raise

            response_payload = response.get("response", {})
            choices = response_payload.get("choices") if isinstance(response_payload, dict) else None
            choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            final_content = _extract_text_from_content(message.get("content", "")) or _extract_text_from_content(
                choice.get("text", "")
            )
            reasoning_content = _extract_text_from_content(message.get("reasoning_content", ""))
            finish_reason = str(choice.get("finish_reason", "") or "").strip().lower()

            if finish_reason in {"length", "max_tokens"} or (reasoning_content and not final_content):
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                public_message = (
                    "模型输出被截断"
                    if finish_reason in {"length", "max_tokens"}
                    else "模型只返回推理内容"
                )
                raise ChatProtocolError(
                    public_message,
                    _response_summary(
                        endpoint=str(response.get("endpoint", "") or ""),
                        response_payload=response_payload,
                        raw_text=str(response.get("raw_response", "") or ""),
                    ),
                )
            return {
                "success": True,
                "message": "连接成功，摘要模型可用",
                "response": response["content"][:240],
            }
        raise ChatProtocolError("模型返回空响应")
    except ValueError as exc:
        return {"success": False, "message": str(exc)}
    except ChatProtocolError as exc:
        public_message = exc.public_message
        if public_message.startswith("模型"):
            public_message = public_message[2:]
        return {
            "success": False,
            "message": f"连接成功，但摘要模型{public_message}",
            "detail": exc.diagnostic,
        }
    except RuntimeError as exc:
        return {"success": False, "message": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "message": f"未知错误: {exc}"}


def test_openai_api(base_url: str, api_key: str, model: str) -> dict[str, Any]:
    """Test summary model endpoint."""
    return _test_openai_compatible_api(base_url, api_key, model)


def test_collection_api(
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: Any | None = None,
    reasoning_effort: Any | None = None,
) -> dict[str, Any]:
    """Test an OpenAI-compatible review model endpoint."""
    request_kwargs = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "请按复核预测格式只输出 JSON："
                    '{"wdl":3,"handicap_side":"home","reason":"连通性测试"}'
                ),
            }
        ],
        "temperature": 0.5,
        "max_tokens": get_review_max_tokens(max_tokens),
        "extra_payload": {"reasoning_effort": get_review_reasoning_effort(reasoning_effort)},
        "timeout": 20,
        "max_retries": 2,
        "retry_backoff_seconds": 2.0,
        "serialize_requests": True,
        "require_non_empty_content": True,
    }

    try:
        response = request_openai_compatible_chat(base_url, api_key, model, **request_kwargs)
        return {
            "success": True,
            "message": "连接成功，复核模型接口可用",
            "response": _truncate_text(response["content"], 240),
        }
    except ValueError as exc:
        return {"success": False, "message": str(exc)}
    except ChatProtocolError as exc:
        if exc.public_message == "模型返回空响应":
            message = "连接成功，但复核模型返回空响应，不适合作为复核模型"
        elif exc.public_message == "模型响应格式异常":
            message = "连接成功，但复核模型返回非 JSON 内容，不适合作为复核模型"
        else:
            message = f"连接成功，但复核模型{exc.public_message}，不适合作为复核模型"
        return {
            "success": False,
            "message": message,
            "detail": exc.diagnostic,
        }
    except RuntimeError as exc:
        return {"success": False, "message": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "message": f"未知错误: {exc}"}


def reload_env_to_os() -> None:
    """Reload .env config into os.environ."""
    config = load_env_config()
    for key in LEGACY_MODEL_KEYS:
        os.environ.pop(key, None)
    for key, value in config.items():
        os.environ[key] = value
