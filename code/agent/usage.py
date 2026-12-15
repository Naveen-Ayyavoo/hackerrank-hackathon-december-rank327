"""P0.4 Thread-Safe Usage Telemetry & Competition Markdown Reporter for UOCA-v3.2."""

from __future__ import annotations

import os
import tempfile
import threading
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent.models import RuntimeMode, WorkloadId

_ZERO = Decimal("0")
_ONE_MILLION = Decimal("1000000")


def atomic_write_utf8_lf(path: Path, content: str) -> Path:
    """Atomically write UTF-8 text with LF endings via temp file + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _require_finite_nonneg_decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} cannot be bool")
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    if not dec.is_finite() or dec < _ZERO:
        raise ValueError(f"{name} must be a finite non-negative Decimal, got {value!r}")
    return dec


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _format_usd(value: Decimal) -> str:
    return f"${value:.6f}"


@dataclass(frozen=True)
class ModelRateCard:
    """Immutable per-1M-token USD pricing for a model."""

    input_per_1m_usd: Decimal
    output_per_1m_usd: Decimal

    def __post_init__(self) -> None:
        in_rate = _require_finite_nonneg_decimal(self.input_per_1m_usd, "input_per_1m_usd")
        out_rate = _require_finite_nonneg_decimal(self.output_per_1m_usd, "output_per_1m_usd")
        object.__setattr__(self, "input_per_1m_usd", in_rate)
        object.__setattr__(self, "output_per_1m_usd", out_rate)

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        """Return exact Decimal USD spend for the given token counts."""
        in_tok = _require_nonneg_int(input_tokens, "input_tokens")
        out_tok = _require_nonneg_int(output_tokens, "output_tokens")
        total = (Decimal(in_tok) * self.input_per_1m_usd) + (
            Decimal(out_tok) * self.output_per_1m_usd
        )
        return total / _ONE_MILLION


@dataclass(frozen=True)
class UsageRecord:
    """Immutable telemetry record for one completed or cached AI call."""

    call_id: str
    run_id: str
    case_id: str
    workload_id: WorkloadId | str
    provider: str
    model: str
    is_mock: bool
    cache_hit: bool
    batch_size: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: Decimal
    latency_ms: Decimal
    attempts: int
    status: str

    def __post_init__(self) -> None:
        if not self.call_id.strip():
            raise ValueError("call_id must be non-empty")
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")
        if isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        _require_nonneg_int(self.input_tokens, "input_tokens")
        _require_nonneg_int(self.output_tokens, "output_tokens")
        _require_nonneg_int(self.attempts, "attempts")
        cost = _require_finite_nonneg_decimal(self.estimated_cost_usd, "estimated_cost_usd")
        latency = _require_finite_nonneg_decimal(self.latency_ms, "latency_ms")
        object.__setattr__(self, "estimated_cost_usd", cost)
        object.__setattr__(self, "latency_ms", latency)


class UsageTracker:
    """Thread-safe accumulator for model calls, tokens, cache hits, and spend."""

    def __init__(
        self,
        run_id: str,
        mode: str | RuntimeMode = RuntimeMode.OFFLINE_DETERMINISTIC,
        is_mock: bool = False,
        rate_cards: Mapping[str, ModelRateCard] | None = None,
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        self.run_id = run_id
        self.mode = mode.value if isinstance(mode, RuntimeMode) else str(mode)
        self.is_mock = bool(is_mock)
        self._rate_cards: dict[str, ModelRateCard] = dict(rate_cards or {})
        self._lock = threading.Lock()
        self._records: list[UsageRecord] = []

    @property
    def records(self) -> tuple[UsageRecord, ...]:
        """Thread-safe snapshot of recorded usage events."""
        with self._lock:
            return tuple(self._records)

    def record_call(
        self,
        *,
        case_id: str,
        workload_id: WorkloadId | str,
        provider: str,
        model: str,
        is_mock: bool | None = None,
        cache_hit: bool = False,
        batch_size: int = 1,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: Decimal | None = None,
        latency_ms: Decimal | int | float | str = _ZERO,
        attempts: int = 1,
        status: str = "ok",
        call_id: str | None = None,
    ) -> UsageRecord:
        """Record one AI call or cache hit under lock without fabricating mock spend."""
        effective_mock = self.is_mock if is_mock is None else bool(is_mock)
        in_tok = _require_nonneg_int(input_tokens, "input_tokens")
        out_tok = _require_nonneg_int(output_tokens, "output_tokens")
        latency_dec = _require_finite_nonneg_decimal(latency_ms, "latency_ms")

        if effective_mock or cache_hit:
            cost_dec = _ZERO
        elif estimated_cost_usd is not None:
            cost_dec = _require_finite_nonneg_decimal(estimated_cost_usd, "estimated_cost_usd")
        elif model in self._rate_cards:
            cost_dec = self._rate_cards[model].estimate_cost(in_tok, out_tok)
        else:
            cost_dec = _ZERO

        wid_val = workload_id.value if isinstance(workload_id, WorkloadId) else str(workload_id)
        with self._lock:
            seq = len(self._records) + 1
            resolved_call_id = call_id or f"{self.run_id}-call-{seq:06d}"
            record = UsageRecord(
                call_id=resolved_call_id,
                run_id=self.run_id,
                case_id=case_id,
                workload_id=wid_val,
                provider=provider,
                model=model,
                is_mock=effective_mock,
                cache_hit=bool(cache_hit),
                batch_size=batch_size,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost_dec,
                latency_ms=latency_dec,
                attempts=attempts,
                status=status,
            )
            self._records.append(record)
            return record

    def workload_counts(self) -> dict[str, int]:
        """Return actual recorded call counts grouped by workload_id."""
        counts: dict[str, int] = defaultdict(int)
        for rec in self.records:
            key = (
                rec.workload_id.value
                if isinstance(rec.workload_id, WorkloadId)
                else str(rec.workload_id)
            )
            counts[key] += 1
        return {k: counts[k] for k in sorted(counts)}

    def model_breakdown(self) -> dict[str, dict[str, Any]]:
        """Return per-model call, token, cache, and cost breakdown from recorded calls."""
        grouped: dict[str, list[UsageRecord]] = defaultdict(list)
        for rec in self.records:
            grouped[rec.model].append(rec)

        breakdown: dict[str, dict[str, Any]] = {}
        for model in sorted(grouped):
            recs = grouped[model]
            providers = sorted({r.provider for r in recs})
            in_tok = sum(r.input_tokens for r in recs)
            out_tok = sum(r.output_tokens for r in recs)
            has_mock = any(r.is_mock for r in recs)
            cost = _ZERO if has_mock else sum((r.estimated_cost_usd for r in recs), _ZERO)
            non_abstained = [r for r in recs if r.status != "abstained"]
            breakdown[model] = {
                "provider": providers[0] if len(providers) == 1 else ", ".join(providers),
                "providers": providers,
                "model": model,
                "calls": len(non_abstained),
                "live_calls": sum(1 for r in non_abstained if not r.is_mock and not r.cache_hit),
                "mock_calls": sum(1 for r in non_abstained if r.is_mock),
                "cache_hits": sum(1 for r in non_abstained if r.cache_hit),
                "abstained_calls": sum(1 for r in recs if r.status == "abstained"),
                "total_items": sum(r.batch_size for r in non_abstained),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "estimated_cost_usd": cost,
            }
        return breakdown

    def summary(self, total_requests: int) -> dict[str, Any]:
        """Compute aggregate run telemetry and per-request averages."""
        req_count = _require_nonneg_int(total_requests, "total_requests")
        snapshot = self.records
        has_mock = self.is_mock or any(r.is_mock for r in snapshot)
        in_tok = sum(r.input_tokens for r in snapshot)
        out_tok = sum(r.output_tokens for r in snapshot)
        tot_tok = in_tok + out_tok
        total_cost = _ZERO if has_mock else sum((r.estimated_cost_usd for r in snapshot), _ZERO)
        non_abstained = [r for r in snapshot if r.status != "abstained"]
        abstained_calls = sum(1 for r in snapshot if r.status == "abstained")
        total_latency_ms = sum((r.latency_ms for r in non_abstained), _ZERO)
        avg_latency_ms = (
            (total_latency_ms / Decimal(len(non_abstained))) if non_abstained else _ZERO
        )

        if req_count > 0:
            avg_tokens = round(tot_tok / req_count, 4)
            cost_per_req = total_cost / Decimal(req_count)
        else:
            avg_tokens = 0.0
            cost_per_req = _ZERO

        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "is_mock": has_mock,
            "total_requests": req_count,
            "total_calls": len(non_abstained),
            "live_calls": sum(1 for r in non_abstained if not r.is_mock and not r.cache_hit),
            "mock_calls": sum(1 for r in non_abstained if r.is_mock),
            "cache_hits": sum(1 for r in non_abstained if r.cache_hit),
            "abstained_calls": abstained_calls,
            "total_items_processed": sum(r.batch_size for r in non_abstained),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "avg_tokens_per_request": avg_tokens,
            "avg_latency_ms_per_call": avg_latency_ms,
            "estimated_total_cost_usd": total_cost,
            "estimated_cost_per_request_usd": cost_per_req,
            "providers": sorted({r.provider for r in snapshot}),
            "models": sorted({r.model for r in snapshot}),
            "workload_counts": self.workload_counts(),
            "model_breakdown": self.model_breakdown(),
        }

    def render_markdown(self, total_requests: int) -> str:
        """Render competition `evaluation/usage_report.md` Markdown report."""
        data = self.summary(total_requests)
        lines: list[str] = ["# UOCA-v3.2 Token Usage and Cost Report", ""]

        if data["is_mock"]:
            lines.extend(
                [
                    "> **MOCK / SYNTHETIC TELEMETRY — NOT LIVE PROVIDER USAGE**",
                    ">",
                    "> This report contains mock or synthetic test telemetry (`is_mock=True`). "
                    "Live USD spend is `$0.000000` (not fabricated).",
                    "",
                ]
            )

        providers_str = ", ".join(data["providers"]) if data["providers"] else "none"
        models_str = ", ".join(data["models"]) if data["models"] else "none"
        cost_note = " (mock/synthetic)" if data["is_mock"] else ""

        abstained_suffix = (
            f", abstained={data['abstained_calls']}" if data["abstained_calls"] > 0 else ""
        )
        lines.extend(
            [
                "## Run Summary",
                "",
                f"- **Run ID**: `{data['run_id']}`",
                f"- **Mode**: `{data['mode']}`",
                f"- **Is Mock**: `{data['is_mock']}`",
                f"- **Providers**: {providers_str}",
                f"- **Models**: {models_str}",
                f"- **Requests in Run**: {data['total_requests']}",
                f"- **Model Calls**: {data['total_calls']} "
                f"(live={data['live_calls']}, cache_hits={data['cache_hits']}, "
                f"mock={data['mock_calls']}{abstained_suffix})",
                f"- **Input Tokens**: {data['input_tokens']}",
                f"- **Output Tokens**: {data['output_tokens']}",
                f"- **Total Tokens**: {data['total_tokens']}",
                f"- **Average Tokens per Request**: {data['avg_tokens_per_request']:.4f}",
                f"- **Average Latency / Call**: {data['avg_latency_ms_per_call']:.3f} ms",
                f"- **Estimated Total Cost (USD)**: "
                f"{_format_usd(data['estimated_total_cost_usd'])}{cost_note}",
                f"- **Estimated Cost per Request (USD)**: "
                f"{_format_usd(data['estimated_cost_per_request_usd'])}{cost_note}",
                "",
                "## Per-Model Breakdown",
                "",
                "| Provider | Model | Calls | Cache Hits | Input Tokens | Output Tokens | "
                "Total Tokens | Estimated Cost (USD) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        breakdown = data["model_breakdown"]
        if breakdown:
            for model, stats in breakdown.items():
                model_cost = f"{_format_usd(stats['estimated_cost_usd'])}{cost_note}"
                lines.append(
                    f"| {stats['provider']} | `{model}` | {stats['calls']} | "
                    f"{stats['cache_hits']} | {stats['input_tokens']} | "
                    f"{stats['output_tokens']} | {stats['total_tokens']} | {model_cost} |"
                )
        else:
            lines.append("| none | none | 0 | 0 | 0 | 0 | 0 | $0.000000 |")

        lines.extend(
            [
                "",
                "## Per-Workload Breakdown",
                "",
                "| Workload ID | Calls | Items Processed | Cache Hits | Input Tokens | "
                "Output Tokens | Total Tokens |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        by_workload: dict[str, list[UsageRecord]] = defaultdict(list)
        for rec in self.records:
            wid = (
                rec.workload_id.value
                if isinstance(rec.workload_id, WorkloadId)
                else str(rec.workload_id)
            )
            by_workload[wid].append(rec)

        if by_workload:
            for wid in sorted(by_workload):
                recs = by_workload[wid]
                in_t = sum(r.input_tokens for r in recs)
                out_t = sum(r.output_tokens for r in recs)
                lines.append(
                    f"| `{wid}` | {len(recs)} | {sum(r.batch_size for r in recs)} | "
                    f"{sum(1 for r in recs if r.cache_hit)} | {in_t} | {out_t} | {in_t + out_t} |"
                )
        else:
            lines.append("| none | 0 | 0 | 0 | 0 | 0 | 0 |")

        if data["abstained_calls"] > 0:
            lines.extend(
                [
                    "",
                    "## Deterministic / Cache-Only Telemetry Note",
                    "",
                    f"- **Fresh Live Inference Calls**: {data['live_calls']}",
                    f"- **Reused Cached AI Evidence Calls**: {data['cache_hits']} "
                    "(read-only reuse of prior live disk cache; original token counts from "
                    "prior cache-populating runs were not persisted in cache entries and are "
                    "reported honestly as unavailable rather than fabricated)",
                    f"- **Abstained / Deterministic Fallback Workloads**: "
                    f"{data['abstained_calls']} "
                    "(zero additional API calls; fail-closed unresolved handling and "
                    "deterministic composer fallback preserved)",
                ]
            )

        lines.append("")
        return "\n".join(lines)

    def write_report(self, path: Path, total_requests: int) -> Path:
        """Atomically write UTF-8 LF Markdown telemetry report to `path`."""
        return atomic_write_utf8_lf(Path(path), self.render_markdown(total_requests))
