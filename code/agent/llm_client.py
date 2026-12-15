"""P0.4 Provider-Independent LLM/VLM Client, Atomic Disk Cache & Transports for UOCA-v3.2."""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import math
import mimetypes
import os
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import httpx
from dotenv import dotenv_values

from agent.models import WORKLOAD_MAX_BATCH_SIZE, WorkloadId
from agent.usage import UsageTracker, atomic_write_utf8_lf

_CODE_DIR = Path(__file__).resolve().parents[1]
_PROJECT_DIR = _CODE_DIR.parent
_VALID_PROVIDERS: frozenset[str] = frozenset({"openai", "openai-compatible", "gemini", "anthropic"})
_VALID_MODES: frozenset[str] = frozenset({"uoca-v3.2", "uoca-v3.1", "offline-baseline"})
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\r?\n(.*?)\r?\n\s*```\s*$",
    re.DOTALL,
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NS_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_RETRY_AFTER_SEC = 60.0
_ZERO = Decimal("0")
_DAILY_QUOTA_INDICATORS: tuple[str, ...] = (
    "per day",
    "perday",
    "per_day",
    "per-day",
    "daily",
    "free_tier_requests",
    "generaterequestsperday",
)


class LLMConfigurationError(ValueError):
    """Raised when required live provider configuration or credentials are missing."""


class LLMResponseValidationError(RuntimeError):
    """Raised when response text fails strict JSON parsing or schema validation."""


class TransportError(RuntimeError):
    """Normalized provider/mock transport failure carrying retry metadata."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
        retry_after_sec: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = bool(retryable)
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is forbidden: {token!r}")


def _parse_bool_env(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(env: Mapping[str, str], key: str, default: str = "") -> str:
    raw = env.get(key)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _parse_int_env(env: Mapping[str, str], key: str, default: int) -> int:
    raw = _env_str(env, key)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise LLMConfigurationError(f"Invalid integer value for {key}") from exc


def _parse_float_env(env: Mapping[str, str], key: str, default: float) -> float:
    raw = _env_str(env, key)
    if not raw:
        return default
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise LLMConfigurationError(f"Invalid numeric value for {key}") from exc
    if not math.isfinite(parsed):
        raise LLMConfigurationError(f"Non-finite numeric value for {key}")
    return parsed


def resolve_project_dotenv_path(
    env_file: Path | str | None = None,
    *,
    project_dir: Path | None = None,
    code_dir: Path | None = None,
) -> Path | None:
    """Return the active `.env` file (`PROJECT/.env` first, then `code/.env` fallback)."""
    if env_file is not None:
        candidate = Path(env_file)
        return candidate if candidate.is_file() else None
    proj = _PROJECT_DIR if project_dir is None else Path(project_dir)
    code = _CODE_DIR if code_dir is None else Path(code_dir)
    for candidate in (proj / ".env", code / ".env"):
        if candidate.is_file():
            return candidate
    return None


def load_project_dotenv(
    env_file: Path | str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    project_dir: Path | None = None,
    code_dir: Path | None = None,
) -> dict[str, str]:
    """Load canonical `UOCA_*` keys from `.env` without modifying `.env` or `os.environ`."""
    active_env = os.environ if environ is None else environ
    if _parse_bool_env(active_env.get("UOCA_DOTENV_DISABLE"), default=False):
        return {}
    target = resolve_project_dotenv_path(
        env_file,
        project_dir=project_dir,
        code_dir=code_dir,
    )
    if target is None:
        return {}
    raw = dotenv_values(target, encoding="utf-8")
    return {
        key: value
        for key, value in raw.items()
        if isinstance(key, str) and key.startswith("UOCA_") and value is not None
    }


def parse_strict_json(raw_text: str) -> dict[str, Any]:
    """Parse strict RFC-8259 JSON object, stripping outer markdown code fences safely."""
    if not isinstance(raw_text, str):
        raise ValueError(f"Expected JSON string response, got {type(raw_text).__name__}")
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Empty LLM response text cannot be parsed as JSON")

    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = json.loads(cleaned, parse_constant=_reject_nonfinite_json_constant)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected top-level JSON object, got {type(parsed).__name__}")
    return parsed


@dataclass(frozen=True)
class LLMConfig:
    """Provider-independent client configuration (never pre-validates AI-02b live)."""

    provider: str = ""
    api_base_url: str = ""
    api_key: str = field(default="", repr=False)
    text_model: str = ""
    vlm_model: str = ""
    max_workers: int = 6
    timeout_sec: float = 60.0
    cache_dir: Path = Path(".cache")
    cold_cache: bool = False
    max_total_attempts: int = 3
    rate_limit_rps: float = 0.0
    ai01_max_batch: int = 8
    ai02b_max_batch: int = 4
    ai02b_live_validated: bool = False
    mode: str = "uoca-v3.2"

    def __post_init__(self) -> None:
        normalized_mode = self.mode.strip() if isinstance(self.mode, str) else ""
        if normalized_mode not in _VALID_MODES:
            raise LLMConfigurationError(
                f"Unsupported UOCA_MODE {self.mode!r}; expected one of "
                "'uoca-v3.2', 'uoca-v3.1', 'offline-baseline'"
            )
        object.__setattr__(self, "mode", normalized_mode)
        if isinstance(self.max_workers, bool) or self.max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {self.max_workers!r}")
        if isinstance(self.timeout_sec, bool) or self.timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0, got {self.timeout_sec!r}")
        if isinstance(self.max_total_attempts, bool) or self.max_total_attempts < 1:
            raise ValueError(f"max_total_attempts must be >= 1, got {self.max_total_attempts!r}")
        if isinstance(self.rate_limit_rps, bool) or self.rate_limit_rps < 0:
            raise ValueError(f"rate_limit_rps must be >= 0, got {self.rate_limit_rps!r}")
        ai01_cap = WORKLOAD_MAX_BATCH_SIZE[WorkloadId.AI_01_Q]
        ai02b_cap = WORKLOAD_MAX_BATCH_SIZE[WorkloadId.AI_02B]
        if not (1 <= self.ai01_max_batch <= ai01_cap):
            raise ValueError(f"ai01_max_batch must be in [1, {ai01_cap}]")
        if not (1 <= self.ai02b_max_batch <= ai02b_cap):
            raise ValueError(f"ai02b_max_batch must be in [1, {ai02b_cap}]")
        object.__setattr__(self, "cache_dir", Path(self.cache_dir))

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        env_file: Path | str | None = None,
    ) -> LLMConfig:
        """Load configuration strictly from canonical `UOCA_*` environment variables."""
        if environ is None:
            dotenv_vals = load_project_dotenv(env_file=env_file, environ=os.environ)
            env: Mapping[str, str] = {**dotenv_vals, **os.environ}
        elif env_file is not None:
            dotenv_vals = load_project_dotenv(env_file=env_file, environ=environ)
            env = {**dotenv_vals, **environ}
        else:
            env = environ
        return cls(
            provider=_env_str(env, "UOCA_LLM_PROVIDER"),
            api_base_url=_env_str(env, "UOCA_API_BASE_URL"),
            api_key=_env_str(env, "UOCA_API_KEY"),
            text_model=_env_str(env, "UOCA_TEXT_MODEL"),
            vlm_model=_env_str(env, "UOCA_VLM_MODEL"),
            mode=_env_str(env, "UOCA_MODE", "uoca-v3.2"),
            max_workers=_parse_int_env(env, "UOCA_MAX_WORKERS", 6),
            timeout_sec=_parse_float_env(env, "UOCA_REQUEST_TIMEOUT_SEC", 60.0),
            cache_dir=Path(_env_str(env, "UOCA_CACHE_DIR", ".cache")),
            cold_cache=_parse_bool_env(env.get("UOCA_COLD_CACHE"), default=False),
            max_total_attempts=_parse_int_env(env, "UOCA_MAX_TOTAL_ATTEMPTS", 3),
            rate_limit_rps=_parse_float_env(env, "UOCA_RATE_LIMIT_RPS", 0.0),
            ai01_max_batch=_parse_int_env(env, "UOCA_AI01_MAX_BATCH", 8),
            ai02b_max_batch=_parse_int_env(env, "UOCA_AI02B_MAX_BATCH", 4),
            ai02b_live_validated=_parse_bool_env(
                env.get("UOCA_AI02B_LIVE_VALIDATED"), default=False
            ),
        )

    def validate_live_credentials(self, *, require_both_models: bool = True) -> None:
        """Validate required live provider credentials before any network call."""
        provider_norm = self.provider.strip().lower()
        if not provider_norm:
            raise LLMConfigurationError(
                "Missing UOCA_LLM_PROVIDER; expected one of "
                "'openai', 'openai-compatible', 'gemini', 'anthropic'"
            )
        if provider_norm not in _VALID_PROVIDERS:
            raise LLMConfigurationError(
                f"Unsupported UOCA_LLM_PROVIDER {self.provider!r}; expected one of "
                "'openai', 'openai-compatible', 'gemini', 'anthropic'"
            )
        if not self.api_key.strip():
            raise LLMConfigurationError("Missing UOCA_API_KEY for live provider execution")
        if provider_norm == "openai-compatible" and not self.api_base_url.strip():
            raise LLMConfigurationError(
                "Missing UOCA_API_BASE_URL (required when UOCA_LLM_PROVIDER='openai-compatible')"
            )
        if require_both_models:
            missing_models: list[str] = []
            if not self.text_model.strip():
                missing_models.append("UOCA_TEXT_MODEL")
            if not self.vlm_model.strip():
                missing_models.append("UOCA_VLM_MODEL")
            if missing_models:
                raise LLMConfigurationError(
                    f"Missing required live model configuration: {', '.join(missing_models)}"
                )
        elif not (self.text_model.strip() or self.vlm_model.strip()):
            raise LLMConfigurationError(
                "Missing UOCA_TEXT_MODEL / UOCA_VLM_MODEL for HttpProviderTransport"
            )

    def model_for_workload(self, workload_id: WorkloadId) -> str:
        """Return configured VLM model for asset-window workloads and text model otherwise."""
        if workload_id in (WorkloadId.AI_02A, WorkloadId.AI_02C):
            return self.vlm_model or self.text_model
        return self.text_model


class AtomicDiskCache:
    """Thread-safe, crash-atomic UTF-8 LF JSON disk cache using temp-file + `os.replace`."""

    def __init__(
        self,
        cache_dir: Path,
        namespace: str = "uoca_v32",
        *,
        read_only: bool = False,
    ) -> None:
        if (
            not isinstance(namespace, str)
            or not _SAFE_NS_RE.fullmatch(namespace)
            or namespace in {".", ".."}
            or ".." in namespace
        ):
            raise ValueError(f"Invalid cache namespace: {namespace!r}")
        self.cache_dir = Path(cache_dir)
        self.namespace = namespace
        self.read_only = bool(read_only)
        self._base_dir = self.cache_dir / self.namespace
        if not self._base_dir.resolve().is_relative_to(self.cache_dir.resolve()):
            raise ValueError(f"Cache namespace escapes cache_dir: {namespace!r}")
        self._lock = threading.Lock()

    def _entry_path(self, key: str) -> Path:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Cache key must be a non-empty string")
        if _SHA256_HEX_RE.fullmatch(key):
            safe_stem = key
        else:
            safe_stem = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self._base_dir / f"{safe_stem}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached JSON dict if present and valid; otherwise None."""
        path = self._entry_path(key)
        with self._lock:
            if not path.is_file():
                return None
            try:
                raw = path.read_text(encoding="utf-8")
                parsed = json.loads(raw, parse_constant=_reject_nonfinite_json_constant)
            except (OSError, ValueError, json.JSONDecodeError):
                return None
            return parsed if isinstance(parsed, dict) else None

    def set(self, key: str, value: Mapping[str, Any]) -> Path:
        """Atomically write JSON mapping to disk (rejecting NaN/Infinity)."""
        if self.read_only:
            raise PermissionError("Cannot write to read-only AtomicDiskCache")
        if not isinstance(value, Mapping):
            raise TypeError(f"Cache value must be a Mapping, got {type(value).__name__}")
        serialized = (
            json.dumps(
                dict(value),
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        target = self._entry_path(key)
        with self._lock:
            return atomic_write_utf8_lf(target, serialized)


@dataclass(frozen=True)
class LLMRequest:
    """Immutable normalized prompt request passed to `LLMClient`."""

    workload_id: WorkloadId
    case_id: str
    system_prompt: str
    user_prompt: str
    prompt_version: str = "v3.2"
    prompt_sha256: str = ""
    model: str = ""
    provider: str = ""
    batch_size: int = 1
    max_tokens: int = 4096
    temperature: float = 0.0
    image_paths: tuple[Path, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    cache_key_extra: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("LLMRequest.case_id must be non-empty")
        if self.batch_size < 1:
            raise ValueError(f"LLMRequest.batch_size must be >= 1, got {self.batch_size}")
        object.__setattr__(self, "image_paths", tuple(Path(p) for p in self.image_paths))


@dataclass(frozen=True)
class MockReply:
    """Optional structured mock reply overriding finish_reason or token counts."""

    raw_text: str
    finish_reason: str = "stop"
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: Decimal = Decimal("1.0")


@dataclass(frozen=True)
class RawTransportResponse:
    """Single-attempt transport response prior to JSON/schema validation."""

    raw_text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str
    provider: str
    model: str
    is_mock: bool
    latency_ms: Decimal


@dataclass(frozen=True)
class LLMResponse:
    """Validated final response returned by `LLMClient.complete`."""

    raw_text: str
    parsed_json: dict[str, Any]
    input_tokens: int
    output_tokens: int
    finish_reason: str
    provider: str
    model: str
    is_mock: bool
    cache_hit: bool
    attempts: int
    latency_ms: Decimal


class LLMTransport(Protocol):
    """Protocol implemented by `MockTransport` and `HttpProviderTransport`."""

    provider_name: str
    is_mock: bool

    def resolve_model(self, request: LLMRequest) -> str: ...

    def send(self, request: LLMRequest, *, timeout_sec: float = 60.0) -> RawTransportResponse: ...


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _invoke_mock_handler(handler: Callable[..., Any], request: LLMRequest, call_num: int) -> Any:
    sig = inspect.signature(handler)
    positional = [
        p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(positional) >= 2:
        return handler(request, call_num)
    return handler(request)


class MockTransport:
    """Zero-cost programmable mock transport for deterministic offline testing."""

    is_mock: bool = True

    def __init__(
        self,
        *,
        handlers: Mapping[WorkloadId, Callable[..., Any]] | None = None,
        default_handler: Callable[..., Any] | None = None,
        fault_sequence: Sequence[Any] | None = None,
        provider: str = "mock",
        model: str = "mock-uoca-v32",
    ) -> None:
        self.provider_name = provider
        self.default_model = model
        self._handlers: dict[WorkloadId, Callable[..., Any]] = dict(handlers or {})
        self._default_handler = default_handler
        self._fault_queue: deque[Any] = deque(fault_sequence or ())
        self._lock = threading.Lock()
        self._calls: list[LLMRequest] = []

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self._calls)

    @property
    def calls(self) -> tuple[LLMRequest, ...]:
        with self._lock:
            return tuple(self._calls)

    def calls_for_workload(self, workload_id: WorkloadId) -> int:
        with self._lock:
            return sum(1 for req in self._calls if req.workload_id == workload_id)

    def resolve_model(self, request: LLMRequest) -> str:
        return request.model or self.default_model

    def send(self, request: LLMRequest, *, timeout_sec: float = 60.0) -> RawTransportResponse:
        del timeout_sec
        with self._lock:
            self._calls.append(request)
            call_num = len(self._calls)
            queued = self._fault_queue.popleft() if self._fault_queue else None

        if queued is not None:
            outcome = queued
        elif request.workload_id in self._handlers:
            outcome = _invoke_mock_handler(self._handlers[request.workload_id], request, call_num)
        elif self._default_handler is not None:
            outcome = _invoke_mock_handler(self._default_handler, request, call_num)
        else:
            outcome = {"status": "ok", "case_id": request.case_id}

        if isinstance(outcome, Exception):
            raise outcome

        resolved_model = self.resolve_model(request)
        if isinstance(outcome, RawTransportResponse):
            return outcome
        if isinstance(outcome, MockReply):
            in_tok = (
                outcome.input_tokens
                if outcome.input_tokens is not None
                else _approx_tokens(request.system_prompt + request.user_prompt)
            )
            out_tok = (
                outcome.output_tokens
                if outcome.output_tokens is not None
                else _approx_tokens(outcome.raw_text)
            )
            return RawTransportResponse(
                raw_text=outcome.raw_text,
                input_tokens=in_tok,
                output_tokens=out_tok,
                finish_reason=outcome.finish_reason,
                provider=request.provider or self.provider_name,
                model=resolved_model,
                is_mock=True,
                latency_ms=outcome.latency_ms,
            )

        if isinstance(outcome, Mapping):
            raw_text = json.dumps(dict(outcome), ensure_ascii=False)
        elif isinstance(outcome, str):
            raw_text = outcome
        else:
            raise TypeError(f"Unsupported mock handler outcome type: {type(outcome).__name__}")

        return RawTransportResponse(
            raw_text=raw_text,
            input_tokens=_approx_tokens(request.system_prompt + request.user_prompt),
            output_tokens=_approx_tokens(raw_text),
            finish_reason="stop",
            provider=request.provider or self.provider_name,
            model=resolved_model,
            is_mock=True,
            latency_ms=Decimal("1.0"),
        )


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return max(0.0, min(val, _MAX_RETRY_AFTER_SEC))


def _is_daily_quota_exhausted(resp_text: str) -> bool:
    """Return True when an HTTP 429 body signals daily quota exhaustion (not transient RPM/TPM)."""
    if not isinstance(resp_text, str) or not resp_text:
        return False
    lowered = resp_text.lower()
    return any(indicator in lowered for indicator in _DAILY_QUOTA_INDICATORS)


def _encode_image_b64(path: Path) -> tuple[str, str]:
    mime, _ = mimetypes.guess_type(str(path))
    media_type = mime or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return media_type, data


class CacheOnlyTransport:
    """Deadline-safe non-network transport that reuses cached responses and fails closed on miss."""

    is_mock: bool = False
    cache_only: bool = True

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.provider_name = config.provider.strip().lower() or "cache-only"

    def resolve_model(self, request: LLMRequest) -> str:
        return request.model or self.config.model_for_workload(request.workload_id) or "cached"

    def send(self, request: LLMRequest, *, timeout_sec: float = 60.0) -> RawTransportResponse:
        del timeout_sec
        raise TransportError(
            "Cache-only mode: live API call disabled on cache miss for "
            f"{request.workload_id.value}",
            retryable=False,
        )


class HttpProviderTransport:
    """Provider-independent httpx REST transport (`openai`, `gemini`, `anthropic`)."""

    is_mock: bool = False

    _DEFAULT_BASE_URLS: Mapping[str, str] = MappingProxyType(
        {
            "openai": "https://api.openai.com/v1",
            "gemini": "https://generativelanguage.googleapis.com/v1beta",
            "anthropic": "https://api.anthropic.com/v1",
        }
    )

    def __init__(
        self,
        config: LLMConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        config.validate_live_credentials(require_both_models=False)
        self.config = config
        self.provider_name = config.provider.strip().lower()
        self.base_url = (
            config.api_base_url.strip().rstrip("/") or self._DEFAULT_BASE_URLS[self.provider_name]
        )
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=config.timeout_sec)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def resolve_model(self, request: LLMRequest) -> str:
        model = request.model or self.config.model_for_workload(request.workload_id)
        if not model:
            raise LLMConfigurationError(
                f"No model configured for workload {request.workload_id.value}"
            )
        return model

    def _build_request_spec(
        self, request: LLMRequest, model: str
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.provider_name in {"openai", "openai-compatible"}:
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            }
            if request.image_paths:
                user_content: Any = [{"type": "text", "text": request.user_prompt}]
                for p in request.image_paths:
                    mime, b64 = _encode_image_b64(p)
                    user_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        }
                    )
            else:
                user_content = request.user_prompt
            body: dict[str, Any] = {
                "model": model,
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": request.system_prompt},
                    {"role": "user", "content": user_content},
                ],
            }
            return url, headers, body

        if self.provider_name == "gemini":
            url = f"{self.base_url}/models/{model}:generateContent"
            headers = {
                "x-goog-api-key": self.config.api_key,
                "Content-Type": "application/json",
            }
            parts: list[dict[str, Any]] = [{"text": request.user_prompt}]
            for p in request.image_paths:
                mime, b64 = _encode_image_b64(p)
                parts.append({"inlineData": {"mimeType": mime, "data": b64}})
            body = {
                "systemInstruction": {"parts": [{"text": request.system_prompt}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": request.temperature,
                    "maxOutputTokens": request.max_tokens,
                    "responseMimeType": "application/json",
                },
            }
            return url, headers, body

        # anthropic
        url = f"{self.base_url}/messages"
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        if request.image_paths:
            content_blocks: Any = []
            for p in request.image_paths:
                mime, b64 = _encode_image_b64(p)
                content_blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime, "data": b64},
                    }
                )
            content_blocks.append({"type": "text", "text": request.user_prompt})
        else:
            content_blocks = request.user_prompt
        body = {
            "model": model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "system": request.system_prompt,
            "messages": [{"role": "user", "content": content_blocks}],
        }
        return url, headers, body

    def _normalize_response(
        self, payload: Mapping[str, Any], model: str, latency_ms: Decimal
    ) -> RawTransportResponse:
        if self.provider_name in {"openai", "openai-compatible"}:
            choices = payload.get("choices") or []
            if not choices:
                raise TransportError("OpenAI response missing choices", retryable=True)
            choice = choices[0]
            raw_text = str(choice.get("message", {}).get("content") or "")
            finish_reason = str(choice.get("finish_reason") or "stop")
            usage = payload.get("usage") or {}
            return RawTransportResponse(
                raw_text=raw_text,
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
                finish_reason=finish_reason,
                provider=self.provider_name,
                model=model,
                is_mock=False,
                latency_ms=latency_ms,
            )

        if self.provider_name == "gemini":
            candidates = payload.get("candidates") or []
            if not candidates:
                raise TransportError("Gemini response missing candidates", retryable=True)
            cand = candidates[0]
            parts = cand.get("content", {}).get("parts") or []
            raw_text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, Mapping))
            raw_finish = str(cand.get("finishReason") or "STOP").upper()
            finish_reason = "length" if raw_finish == "MAX_TOKENS" else raw_finish.lower()
            usage = payload.get("usageMetadata") or {}
            return RawTransportResponse(
                raw_text=raw_text,
                input_tokens=int(usage.get("promptTokenCount", 0)),
                output_tokens=int(usage.get("candidatesTokenCount", 0)),
                finish_reason=finish_reason,
                provider=self.provider_name,
                model=model,
                is_mock=False,
                latency_ms=latency_ms,
            )

        # anthropic
        blocks = payload.get("content") or []
        raw_text = "".join(
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, Mapping) and b.get("type") == "text"
        )
        raw_stop = str(payload.get("stop_reason") or "end_turn").lower()
        finish_reason = "length" if raw_stop == "max_tokens" else "stop"
        usage = payload.get("usage") or {}
        return RawTransportResponse(
            raw_text=raw_text,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            finish_reason=finish_reason,
            provider=self.provider_name,
            model=model,
            is_mock=False,
            latency_ms=latency_ms,
        )

    def send(self, request: LLMRequest, *, timeout_sec: float = 60.0) -> RawTransportResponse:
        model = self.resolve_model(request)
        url, headers, body = self._build_request_spec(request, model)
        t0 = time.perf_counter()
        try:
            resp = self._client.post(url, headers=headers, json=body, timeout=timeout_sec)
        except httpx.TimeoutException as exc:
            raise TransportError(f"HTTP timeout ({type(exc).__name__})", retryable=True) from None
        except httpx.HTTPError as exc:
            raise TransportError(
                f"HTTP transport error ({type(exc).__name__})", retryable=True
            ) from None

        latency_ms = Decimal(str(round((time.perf_counter() - t0) * 1000.0, 3)))
        if resp.status_code == 429 and _is_daily_quota_exhausted(resp.text):
            raise TransportError(
                "Provider daily quota exhausted (status 429)",
                retryable=False,
                status_code=429,
            )
        if resp.status_code == 429 or resp.status_code >= 500:
            raise TransportError(
                f"Provider returned retryable status {resp.status_code}",
                retryable=True,
                status_code=resp.status_code,
                retry_after_sec=_parse_retry_after(resp.headers),
            )
        if resp.status_code >= 400:
            raise TransportError(
                f"Provider returned client status {resp.status_code}",
                retryable=False,
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise TransportError(
                f"Provider returned non-JSON payload ({type(exc).__name__})", retryable=True
            ) from None
        if not isinstance(data, Mapping):
            raise TransportError("Provider returned non-object JSON payload", retryable=True)
        try:
            return self._normalize_response(data, model, latency_ms)
        except TransportError:
            raise
        except Exception as exc:
            raise TransportError(
                f"Provider response normalization failed ({type(exc).__name__})", retryable=True
            ) from None


class _TokenBucketRateLimiter:
    """Thread-safe loop-free reservation rate limiter pacing calls when `rate_limit_rps > 0`."""

    def __init__(
        self,
        rate_rps: float,
        *,
        clock_fn: Callable[[], float],
        sleep_fn: Callable[[float], None],
    ) -> None:
        self._interval = 1.0 / float(rate_rps)
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._next_slot = clock_fn()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self._clock_fn()
            scheduled = max(now, self._next_slot)
            wait_sec = max(0.0, scheduled - now)
            self._next_slot = scheduled + self._interval
        if wait_sec > 0.0:
            self._sleep_fn(wait_sec)


class LLMClient:
    """Thread-safe LLM/VLM client with cache, rate limit, concurrency & unified retry cap."""

    def __init__(
        self,
        config: LLMConfig,
        transport: LLMTransport,
        *,
        cache: AtomicDiskCache | None = None,
        usage_tracker: UsageTracker | None = None,
        use_cache: bool = True,
        base_backoff_sec: float = 0.05,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        rng_fn: Callable[[], float] = random.random,
    ) -> None:
        self.config = config
        self.transport = transport
        resolved_cache = (
            cache
            if cache is not None
            else (AtomicDiskCache(config.cache_dir) if use_cache else None)
        )
        self.cache = resolved_cache
        self.usage_tracker = usage_tracker
        self.base_backoff_sec = max(0.0, float(base_backoff_sec))
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._rng_fn = rng_fn
        self._semaphore = threading.BoundedSemaphore(config.max_workers)
        self._rate_limiter = (
            _TokenBucketRateLimiter(config.rate_limit_rps, clock_fn=clock_fn, sleep_fn=sleep_fn)
            if config.rate_limit_rps > 0.0
            else None
        )

    def _resolve_provider_and_model(self, request: LLMRequest) -> tuple[str, str]:
        provider = request.provider or self.config.provider or self.transport.provider_name
        model = self.transport.resolve_model(request) or self.config.model_for_workload(
            request.workload_id
        )
        return provider, model

    def build_cache_key(self, request: LLMRequest) -> str:
        """Compute deterministic 64-char SHA-256 cache key isolated by model & prompt version."""
        provider, model = self._resolve_provider_and_model(request)
        img_digests: list[str] = []
        for p in request.image_paths:
            if p.is_file():
                img_digests.append(hashlib.sha256(p.read_bytes()).hexdigest())
            else:
                img_digests.append(str(p))

        sys_sha = hashlib.sha256(request.system_prompt.encode("utf-8")).hexdigest()
        usr_sha = hashlib.sha256(request.user_prompt.encode("utf-8")).hexdigest()
        payload = {
            "schema": "uoca_v32_llm_cache_v1",
            "provider": provider,
            "model": model,
            "is_mock": bool(self.transport.is_mock),
            "workload_id": request.workload_id.value,
            "prompt_version": request.prompt_version,
            "prompt_sha256": request.prompt_sha256 or sys_sha,
            "system_sha256": sys_sha,
            "user_sha256": usr_sha,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "images": img_digests,
            "extra": dict(request.cache_key_extra),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _record_usage(
        self,
        request: LLMRequest,
        *,
        provider: str,
        model: str,
        is_mock: bool,
        cache_hit: bool,
        input_tokens: int,
        output_tokens: int,
        latency_ms: Decimal,
        attempts: int,
        status: str,
    ) -> None:
        if self.usage_tracker is None:
            return
        self.usage_tracker.record_call(
            case_id=request.case_id,
            workload_id=request.workload_id,
            provider=provider,
            model=model,
            is_mock=is_mock,
            cache_hit=cache_hit,
            batch_size=request.batch_size,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            attempts=attempts,
            status=status,
        )

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            val = float(retry_after)
            if math.isfinite(val):
                return max(0.0, min(val, _MAX_RETRY_AFTER_SEC))
        jitter = 0.25 * self.base_backoff_sec * max(0.0, min(1.0, self._rng_fn()))
        return self.base_backoff_sec * (2 ** (attempt - 1)) + jitter

    def complete(
        self,
        request: LLMRequest,
        *,
        validator_fn: Callable[[dict[str, Any]], None] | None = None,
    ) -> LLMResponse:
        """Execute request with disk cache, rate limit, concurrency cap, and unified retry cap."""
        provider, model = self._resolve_provider_and_model(request)
        cache_key = self.build_cache_key(request)

        if self.cache is not None and not self.config.cold_cache:
            cached = self.cache.get(cache_key)
            if cached is not None and isinstance(cached.get("parsed_json"), dict):
                cached_is_mock = cached.get("is_mock")
                if cached_is_mock is True and not self.transport.is_mock:
                    cached = None
            if cached is not None and isinstance(cached.get("parsed_json"), dict):
                parsed_cached = cached["parsed_json"]
                cache_valid = True
                if validator_fn is not None:
                    try:
                        validator_fn(parsed_cached)
                    except Exception:
                        cache_valid = False
                if cache_valid:
                    self._record_usage(
                        request,
                        provider=str(cached.get("provider", provider)),
                        model=str(cached.get("model", model)),
                        is_mock=self.transport.is_mock,
                        cache_hit=True,
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=_ZERO,
                        attempts=0,
                        status="cached",
                    )
                    return LLMResponse(
                        raw_text=str(cached.get("raw_text", "")),
                        parsed_json=parsed_cached,
                        input_tokens=0,
                        output_tokens=0,
                        finish_reason=str(cached.get("finish_reason", "stop")),
                        provider=str(cached.get("provider", provider)),
                        model=str(cached.get("model", model)),
                        is_mock=self.transport.is_mock,
                        cache_hit=True,
                        attempts=0,
                        latency_ms=_ZERO,
                    )

        if getattr(self.transport, "cache_only", False):
            self._record_usage(
                request,
                provider=provider,
                model=model,
                is_mock=False,
                cache_hit=False,
                input_tokens=0,
                output_tokens=0,
                latency_ms=_ZERO,
                attempts=0,
                status="abstained",
            )
            raise TransportError(
                f"Cache-only mode: no cached entry for {request.workload_id.value}",
                retryable=False,
            )

        attempts = 0
        total_in = 0
        total_out = 0
        total_latency = _ZERO

        while attempts < self.config.max_total_attempts:
            attempts += 1
            if self._rate_limiter is not None:
                self._rate_limiter.acquire()

            try:
                with self._semaphore:
                    raw_resp = self.transport.send(request, timeout_sec=self.config.timeout_sec)
            except TransportError as exc:
                if not exc.retryable or attempts >= self.config.max_total_attempts:
                    self._record_usage(
                        request,
                        provider=provider,
                        model=model,
                        is_mock=self.transport.is_mock,
                        cache_hit=False,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        latency_ms=total_latency,
                        attempts=attempts,
                        status="error",
                    )
                    raise
                self._sleep_fn(self._compute_backoff(attempts, exc.retry_after_sec))
                continue

            total_in += raw_resp.input_tokens
            total_out += raw_resp.output_tokens
            total_latency += raw_resp.latency_ms
            provider = raw_resp.provider
            model = raw_resp.model

            try:
                parsed = parse_strict_json(raw_resp.raw_text)
                if validator_fn is not None:
                    validator_fn(parsed)
            except Exception as exc:
                if attempts >= self.config.max_total_attempts:
                    self._record_usage(
                        request,
                        provider=provider,
                        model=model,
                        is_mock=raw_resp.is_mock,
                        cache_hit=False,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        latency_ms=total_latency,
                        attempts=attempts,
                        status="error",
                    )
                    raise LLMResponseValidationError(
                        f"Response validation failed after {attempts} attempt(s): {exc}"
                    ) from exc
                self._sleep_fn(self._compute_backoff(attempts))
                continue

            if self.cache is not None:
                self.cache.set(
                    cache_key,
                    {
                        "raw_text": raw_resp.raw_text,
                        "parsed_json": parsed,
                        "finish_reason": raw_resp.finish_reason,
                        "provider": provider,
                        "model": model,
                        "is_mock": bool(raw_resp.is_mock),
                        "workload_id": request.workload_id.value,
                        "prompt_version": request.prompt_version,
                    },
                )

            self._record_usage(
                request,
                provider=provider,
                model=model,
                is_mock=raw_resp.is_mock,
                cache_hit=False,
                input_tokens=total_in,
                output_tokens=total_out,
                latency_ms=total_latency,
                attempts=attempts,
                status="ok",
            )
            return LLMResponse(
                raw_text=raw_resp.raw_text,
                parsed_json=parsed,
                input_tokens=total_in,
                output_tokens=total_out,
                finish_reason=raw_resp.finish_reason,
                provider=provider,
                model=model,
                is_mock=raw_resp.is_mock,
                cache_hit=False,
                attempts=attempts,
                latency_ms=total_latency,
            )

        raise RuntimeError("Unreachable: retry loop exited without result or exception")
