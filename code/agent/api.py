"""P4.1 Official CampaignAgent API, Atomic CSV Writer & Checkpoint/Resume for UOCA-v3.2."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from agent.ai_compiler import compile_requirements_with_ai
from agent.ai_media import VisualInspectionTask, run_visual_compliance_pipeline
from agent.batching import BatchingPolicy
from agent.compiler import compile_deterministic_constraints, validate_compiled_constraints
from agent.composer import compose_plan_record
from agent.ingestion import RawDatasetSnapshot, load_dataset
from agent.knowledge import compile_all_campaign_briefs, resolve_request_with_knowledge
from agent.llm_client import (
    HttpProviderTransport,
    LLMClient,
    LLMConfig,
    LLMRequest,
    MockTransport,
)
from agent.models import (
    OFFICIAL_OUTPUT_COLUMNS,
    CampaignKnowledge,
    CaseConstraintSet,
    CaseEvidenceContext,
    CaseTrace,
    CheckMode,
    ComplianceState,
    CreativeComplianceRule,
    CreativeComplianceVerdict,
    DecisionLedger,
    EvaluateComparisonInput,
    InspectCreativeInput,
    MarketingRequest,
    PlanRecord,
    PooledDeliveryResult,
    QueryPerformanceInput,
    RetrieveBriefInput,
    RuntimeMode,
    VisualObservationCard,
    WorkloadId,
)
from agent.prompts import PromptSpec, load_all_prompts
from agent.solver import EvidenceReducer, solve_case
from agent.tools import CampaignToolkit, CaseTraceCollector
from agent.usage import UsageRecord, UsageTracker, atomic_write_utf8_lf

AgentMode = Literal["uoca-v3.2", "uoca-v3.1", "offline-baseline"]

_CODE_DIR = Path(__file__).resolve().parents[1]
_PROJECT_DIR = _CODE_DIR.parent
_FORBIDDEN_MOCK_PATHS: frozenset[Path] = frozenset(
    {
        (_PROJECT_DIR / "output.csv").resolve(),
        (_CODE_DIR / "evaluation" / "usage_report.md").resolve(),
        (_CODE_DIR / "evaluation" / "evaluation.md").resolve(),
        (_CODE_DIR / "traces" / "case_traces.jsonl").resolve(),
        (_CODE_DIR / ".checkpoints" / "uoca-v3.2.jsonl").resolve(),
        (_CODE_DIR / ".checkpoints" / "uoca-v3.1.jsonl").resolve(),
        (_CODE_DIR / ".checkpoints" / "offline-baseline.jsonl").resolve(),
    }
)
_OFFICIAL_TRACES_DIR = (_CODE_DIR / "traces").resolve()
_OFFICIAL_CKPT_DIR = (_CODE_DIR / ".checkpoints").resolve()
_CHECKPOINT_SCHEMA = "uoca_v32_checkpoint_v1"
_ZERO = Decimal("0")


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed in checkpoint: {token!r}")


@dataclass(frozen=True)
class AgentRunSummary:
    """Structured telemetry and integrity summary for a `CampaignAgent.run_requests` run."""

    run_id: str
    mode: AgentMode
    is_mock: bool
    cold_cache: bool
    resumed_cases: int
    executed_cases: int
    total_cases: int
    output_csv_path: Path
    trace_dir: Path | None
    usage_report_path: Path | None
    workload_counts: dict[str, int]
    unresolved_case_count: int
    unresolved_case_ids: tuple[str, ...]
    ai_calls_total: int
    wall_clock_ms: float
    csv_sha256: str


def write_plans_csv_atomic(plans: Sequence[PlanRecord], output_path: Path) -> str:
    """Write official UTF-8 LF `output.csv` atomically via temp file + `os.replace`."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(OFFICIAL_OUTPUT_COLUMNS)
            for plan in plans:
                row = plan.to_csv_row()
                writer.writerow([row[col] for col in OFFICIAL_OUTPUT_COLUMNS])
            handle.flush()
        digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        os.replace(tmp_path, target)
        return digest
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def build_default_mock_transport() -> MockTransport:
    """Create a deterministic, H7/H8-compliant zero-cost `MockTransport` across all 6 workloads."""

    def _handle_ai01_q(req: LLMRequest) -> dict[str, Any]:
        items = json.loads(req.user_prompt)["items"]
        return {
            "results": [
                {
                    "item_id": it["item_id"],
                    "status": "ok",
                    "output": {
                        "campaign_id": it["campaign_id"],
                        "original_requirements": ["Mock semantic requirement verification."],
                        "locked_facts": it.get("locked_facts", []),
                        "locked_params": it.get("locked_params", {}),
                        "negations": [],
                        "exceptions": [],
                        "scope_constraints": [],
                        "compound_requirements": [],
                        "negation_or_exception_preserved": True,
                        "unresolved_ambiguities": [],
                    },
                }
                for it in items
            ]
        }

    def _handle_ai01_l(req: LLMRequest) -> dict[str, Any]:
        items = json.loads(req.user_prompt)["items"]
        return {
            "results": [
                {
                    "item_id": it["item_id"],
                    "status": "ok",
                    "output": {
                        "campaign_id": it["campaign_id"],
                        "limit_id": it.get("limit_id", ""),
                        "scope_id": it.get("scope_id", ""),
                        "ad_id": it.get("ad_id", ""),
                        "original_requirements": ["Mock limit clause verification."],
                        "locked_facts": it.get("locked_facts", []),
                        "locked_params": it.get("locked_params", {}),
                        "negations": [],
                        "exceptions": [],
                        "scope_constraints": [],
                        "predicate_requirements": [],
                        "negation_or_exception_preserved": True,
                    },
                }
                for it in items
            ]
        }

    def _handle_ai02a(req: LLMRequest) -> dict[str, Any]:
        meta = json.loads(req.user_prompt)
        media_type = meta.get("media_type", "none")
        strips = bool(meta.get("strips_attached", False))
        obs = (
            [f"Mock visual observation for {meta['ad_id']} ({media_type})."]
            if media_type != "none"
            else []
        )
        return {
            "item_id": meta["item_id"],
            "ad_id": meta["ad_id"],
            "start_ms": meta.get("start_ms"),
            "end_ms": meta.get("end_ms"),
            "strips_attached": strips,
            "observed_details": obs,
            "footer_or_border_text": "Mock margin strip text" if strips else None,
            "cited_timestamp_or_region": (
                "bottom_strip" if strips else ("00:00.000" if media_type == "video" else "center")
            ),
            "cta_observed": None,
            "detected_language": None,
            "uncertainty_notes": ["Mock visual card (U-004)."],
        }

    def _handle_ai02b(req: LLMRequest) -> dict[str, Any]:
        items = json.loads(req.user_prompt)["items"]
        results = []
        for it in items:
            card_blob = str(it.get("fenced_visual_card") or "")
            needs_fallback = (
                '"observed_details": []' in card_blob or '"strips_attached": true' in card_blob
            )
            results.append(
                {
                    "item_id": it["item_id"],
                    "status": "ok",
                    "output": {
                        "campaign_id": it["campaign_id"],
                        "ad_id": it["ad_id"],
                        "state": "UNRESOLVED" if needs_fallback else "PASS",
                        "confidence": "low" if needs_fallback else "medium",
                        "cited_evidence": (
                            []
                            if needs_fallback
                            else ["Verified factual VisualObservationCard details (mock)."]
                        ),
                        "unresolved_reasons": (
                            ["Requires detailed fallback margin/text verification (mock)."]
                            if needs_fallback
                            else []
                        ),
                        "negation_or_exception_preserved": True,
                        "locked_params": it.get("locked_params", {}),
                    },
                }
            )
        return {"results": results}

    def _handle_ai02c(req: LLMRequest) -> dict[str, Any]:
        meta = json.loads(req.user_prompt)
        return {
            "item_id": meta["item_id"],
            "ad_id": meta["ad_id"],
            "state": "UNRESOLVED",
            "confidence": "low",
            "observed_details": [f"Mock fallback visual inspection for {meta['ad_id']}."],
            "footer_or_border_text": None,
            "cited_timestamp_or_region": (
                "bottom_strip" if meta.get("strips_attached") else "center"
            ),
            "unresolved_reasons": [
                "Mock fallback inspection — live VLM verification pending (U-004)."
            ],
        }

    def _handle_ai03(req: LLMRequest) -> dict[str, Any]:
        payload = json.loads(req.user_prompt)
        case_id = str(payload["case_id"])
        ledger = payload["DecisionLedger"]
        budget_usd = ledger.get("budget_usd", "0")
        unalloc = ledger.get("unallocated_budget_usd", "0")
        # Avoid hyphenated numeric suffixes like "-03" in mock prose so H7 guard passes.
        rationale = (
            f"Plan for {case_id}: budget ${budget_usd}, "
            f"unallocated ${unalloc} (mock narrator synthesis)."
        )
        return {
            "item_id": payload["item_id"],
            "case_id": case_id,
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [
                {
                    "source_id": case_id,
                    "detail": f"Budget ${budget_usd}; unallocated ${unalloc}.",
                }
            ],
            "rationale": rationale,
        }

    return MockTransport(
        handlers={
            WorkloadId.AI_01_Q: _handle_ai01_q,
            WorkloadId.AI_01_L: _handle_ai01_l,
            WorkloadId.AI_02A: _handle_ai02a,
            WorkloadId.AI_02B: _handle_ai02b,
            WorkloadId.AI_02C: _handle_ai02c,
            WorkloadId.AI_03: _handle_ai03,
        }
    )


def _extract_video_window(
    pooled: PooledDeliveryResult,
) -> tuple[tuple[tuple[int, int], ...], int | None, int | None]:
    vsegs = tuple(
        sorted({(vs.segment_start_ms, vs.segment_end_ms) for vs in pooled.video_segments})
    )
    if not vsegs:
        return (), None, None
    return vsegs, min(s for s, _ in vsegs), max(e for _, e in vsegs)


def _derive_runtime_mode(mode: AgentMode, *, cold_cache: bool, resume: bool) -> RuntimeMode:
    if mode == "offline-baseline":
        return RuntimeMode.OFFLINE_DETERMINISTIC
    if resume:
        return RuntimeMode.LIVE_RESUME
    if cold_cache:
        return RuntimeMode.LIVE_COLD_CACHE
    return RuntimeMode.LIVE_WARM_CACHE


def _validate_not_mock_official_path(path: Path, label: str) -> None:
    resolved = Path(path).resolve()
    if resolved in _FORBIDDEN_MOCK_PATHS or (
        label in ("trace_dir", "checkpoint_path")
        and (
            resolved == _OFFICIAL_TRACES_DIR
            or resolved.is_relative_to(_OFFICIAL_TRACES_DIR)
            or resolved == _OFFICIAL_CKPT_DIR
            or resolved.is_relative_to(_OFFICIAL_CKPT_DIR)
        )
    ):
        raise ValueError(
            f"Mock safety guard: refusing to write mock {label} to official path {resolved}"
        )


def _extract_ad_ids_for_case(
    request: MarketingRequest,
    context: CaseEvidenceContext,
    constraints: CaseConstraintSet,
    ads_by_campaign: Mapping[str, tuple[Mapping[str, Any], ...]],
) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for p in context.pooled_deliveries:
        if p.ad_id not in seen:
            seen.add(p.ad_id)
            ordered.append(p.ad_id)
    for d in context.raw_deliveries:
        if d.ad_id not in seen:
            seen.add(d.ad_id)
            ordered.append(d.ad_id)
    for r in constraints.creative_compliance_rules:
        for aid in r.target_ad_ids or ():
            if aid not in seen:
                seen.add(aid)
                ordered.append(aid)
    for ad in ads_by_campaign.get(request.campaign_id, ()):
        aid = str(ad["ad_id"])
        if aid not in seen:
            seen.add(aid)
            ordered.append(aid)
    return tuple(ordered)


class CampaignAgent:
    """Official UOCA-v3.2 orchestrator coordinating all 4 tools, Stage 5, Stage 6, and traces."""

    def __init__(
        self,
        dataset_dir: Path,
        *,
        mode: AgentMode = "uoca-v3.2",
        cold_cache: bool = False,
        workers: int = 6,
        trace_dir: Path | None = None,
        checkpoint_path: Path | None = None,
        usage_report_path: Path | None = None,
        llm_client: LLMClient | None = None,
        llm_config: LLMConfig | None = None,
        batching_policy: BatchingPolicy | None = None,
        run_id: str | None = None,
        is_mock: bool = False,
        controlled_probe: bool = False,
    ) -> None:
        if mode not in ("uoca-v3.2", "uoca-v3.1", "offline-baseline"):
            raise ValueError(f"Unsupported agent mode: {mode!r}")
        if isinstance(workers, bool) or workers < 1:
            raise ValueError(f"workers must be integer >= 1, got {workers!r}")

        self.dataset_dir = Path(dataset_dir).resolve()
        self.mode: AgentMode = mode
        self.cold_cache = bool(cold_cache)
        self.workers = int(workers)
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.usage_report_path = Path(usage_report_path) if usage_report_path is not None else None

        self.snapshot: RawDatasetSnapshot = load_dataset(self.dataset_dir)
        self.compiled_briefs = compile_all_campaign_briefs(self.snapshot.raw_briefs)
        self.prompts: MappingProxyType[WorkloadId, PromptSpec] = load_all_prompts()

        self._ads_by_id: MappingProxyType[str, Mapping[str, Any]] = MappingProxyType(
            {str(a["ad_id"]): a for a in self.snapshot.ads}
        )
        by_camp: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for ad in self.snapshot.ads:
            by_camp[str(ad["campaign_id"])].append(ad)
        self._ads_by_campaign: MappingProxyType[str, tuple[Mapping[str, Any], ...]] = (
            MappingProxyType({cid: tuple(rows) for cid, rows in by_camp.items()})
        )

        self._scope_to_case: dict[str, str] = {
            str(sc["scope_id"]): str(sc["case_id"])
            for sc in self.snapshot.case_scopes
            if sc.get("case_id")
        }
        self._delivs_by_case: dict[str, set[str]] = defaultdict(set)
        for d in self.snapshot.delivery_report:
            cid = self._scope_to_case.get(str(d["scope_id"]))
            if cid:
                self._delivs_by_case[cid].add(str(d["delivery_id"]))
        self._limits_by_case: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for lim in self.snapshot.ad_limits:
            cid = self._scope_to_case.get(str(lim["scope_id"]))
            if cid:
                self._limits_by_case[cid].append(lim)
        self._outcomes_by_deliv: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for out in self.snapshot.outcome_reports:
            self._outcomes_by_deliv[str(out["delivery_id"])].append(out)
        self._valid_ad_ids: tuple[str, ...] = tuple(str(a["ad_id"]) for a in self.snapshot.ads)
        self._scopes_by_case: dict[str, list[str]] = defaultdict(list)
        for sc in self.snapshot.case_scopes:
            if sc.get("case_id"):
                self._scopes_by_case[str(sc["case_id"])].append(str(sc["scope_id"]))

        if llm_client is not None:
            effective_is_mock = bool(is_mock or llm_client.transport.is_mock)
        else:
            effective_is_mock = bool(is_mock)
        self.is_mock = effective_is_mock
        self.controlled_probe = bool(controlled_probe)

        env_cfg: LLMConfig | None = None
        if (
            mode != "offline-baseline"
            and llm_client is None
            and llm_config is None
            and not self.is_mock
        ):
            env_cfg = LLMConfig.from_env()

        cfg_validated = bool(
            (llm_config.ai02b_live_validated if llm_config is not None else False)
            or (llm_client.config.ai02b_live_validated if llm_client is not None else False)
            or (batching_policy.ai02b_live_validated if batching_policy is not None else False)
            or (env_cfg.ai02b_live_validated if env_cfg is not None else False)
        )
        if batching_policy is not None:
            if mode == "uoca-v3.1":
                self.batching_policy = BatchingPolicy.for_mode("uoca-v3.1")
            else:
                eff_ai02b = (
                    batching_policy.ai02b_max
                    if (cfg_validated or self.is_mock or self.controlled_probe)
                    else 1
                )
                self.batching_policy = dataclasses.replace(
                    batching_policy,
                    ai02b_max=eff_ai02b,
                    ai02b_live_validated=cfg_validated,
                )
        else:
            ai02b_max = (
                llm_config.ai02b_max_batch
                if llm_config is not None
                else (
                    llm_client.config.ai02b_max_batch
                    if llm_client is not None
                    else (env_cfg.ai02b_max_batch if env_cfg is not None else 4)
                )
            )
            self.batching_policy = BatchingPolicy.for_mode(
                mode,
                ai02b_max=ai02b_max,
                ai02b_live_validated=cfg_validated,
                is_mock=self.is_mock,
                controlled_probe=self.controlled_probe,
            )
            eff_ai01 = (
                llm_config.ai01_max_batch
                if llm_config is not None
                else (
                    llm_client.config.ai01_max_batch
                    if llm_client is not None
                    else (env_cfg.ai01_max_batch if env_cfg is not None else 8)
                )
            )
            if (
                mode == "uoca-v3.2"
                and not self.is_mock
                and eff_ai01 < self.batching_policy.ai01_q_max
            ):
                self.batching_policy = dataclasses.replace(
                    self.batching_policy,
                    ai01_q_max=eff_ai01,
                    ai01_l_max=eff_ai01,
                )

        if self.is_mock:
            if self.usage_report_path is not None:
                _validate_not_mock_official_path(self.usage_report_path, "usage_report_path")
            if self.trace_dir is not None:
                _validate_not_mock_official_path(self.trace_dir, "trace_dir")
            if self.checkpoint_path is not None:
                _validate_not_mock_official_path(self.checkpoint_path, "checkpoint_path")

        self.runtime_mode = _derive_runtime_mode(mode, cold_cache=self.cold_cache, resume=False)

        # Resolve model names for fingerprint before building client/run_id
        if mode == "offline-baseline":
            text_model = "deterministic"
            vlm_model = "deterministic"
        elif llm_client is not None:
            text_model = (
                llm_client.config.text_model
                or getattr(llm_client.transport, "default_model", "")
                or "default"
            )
            vlm_model = (
                llm_client.config.vlm_model
                or text_model
                or getattr(llm_client.transport, "default_model", "")
                or "default"
            )
        elif llm_config is not None:
            text_model = llm_config.text_model or ("mock-text" if self.is_mock else "")
            vlm_model = llm_config.vlm_model or text_model or ("mock-vlm" if self.is_mock else "")
        elif self.is_mock:
            text_model = "mock-text"
            vlm_model = "mock-vlm"
        else:
            resolved_env = env_cfg if env_cfg is not None else LLMConfig.from_env()
            text_model = resolved_env.text_model
            vlm_model = resolved_env.vlm_model or text_model

        fp_payload = {
            "schema": "uoca_v32_fingerprint_v1",
            "mode": self.mode,
            "prompts": {wid.value: self.prompts[wid].sha256 for wid in sorted(self.prompts)},
            "text_model": text_model,
            "vlm_model": vlm_model,
            "ai02b_max": self.batching_policy.ai02b_max,
            "is_mock": self.is_mock,
        }
        self.run_fingerprint: str = hashlib.sha256(
            json.dumps(fp_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        self.run_id: str = (
            run_id or f"uoca_{mode}_{self.run_fingerprint[:10]}_{uuid.uuid4().hex[:8]}"
        )

        # Build / normalize LLM client (NEVER used when mode == "offline-baseline")
        self._owns_transport = False
        self.llm_client: LLMClient | None = None
        if mode != "offline-baseline":
            if llm_client is not None:
                eff_cfg = llm_client.config
                if self.cold_cache and not eff_cfg.cold_cache:
                    eff_cfg = dataclasses.replace(eff_cfg, cold_cache=True)
                tracker = llm_client.usage_tracker or UsageTracker(
                    run_id=self.run_id,
                    mode=self.runtime_mode,
                    is_mock=self.is_mock,
                )
                if eff_cfg is not llm_client.config or llm_client.usage_tracker is None:
                    self.llm_client = LLMClient(
                        eff_cfg,
                        llm_client.transport,
                        cache=llm_client.cache,
                        usage_tracker=tracker,
                        use_cache=llm_client.cache is not None,
                        base_backoff_sec=llm_client.base_backoff_sec,
                    )
                else:
                    self.llm_client = llm_client
            else:
                cfg = llm_config or (
                    LLMConfig(
                        provider="mock",
                        text_model="mock-text",
                        vlm_model="mock-vlm",
                        max_workers=self.workers,
                        cold_cache=self.cold_cache,
                        ai01_max_batch=self.batching_policy.ai01_q_max,
                        ai02b_max_batch=self.batching_policy.ai02b_max,
                    )
                    if self.is_mock
                    else dataclasses.replace(
                        env_cfg if env_cfg is not None else LLMConfig.from_env(),
                        ai01_max_batch=self.batching_policy.ai01_q_max,
                        ai02b_max_batch=self.batching_policy.ai02b_max,
                    )
                )
                if self.cold_cache and not cfg.cold_cache:
                    cfg = dataclasses.replace(cfg, cold_cache=True)
                tracker = UsageTracker(
                    run_id=self.run_id,
                    mode=self.runtime_mode,
                    is_mock=self.is_mock,
                )
                if self.is_mock:
                    transport = build_default_mock_transport()
                else:
                    cfg.validate_live_credentials(require_both_models=True)
                    transport = HttpProviderTransport(cfg)
                    self._owns_transport = True
                self.llm_client = LLMClient(
                    cfg,
                    transport,
                    usage_tracker=tracker,
                    use_cache=not self.cold_cache,
                )

    def close(self) -> None:
        """Close any internally created HTTP provider transport."""
        if getattr(self, "_owns_transport", False) and self.llm_client is not None:
            close_fn = getattr(self.llm_client.transport, "close", None)
            if callable(close_fn):
                close_fn()
            self._owns_transport = False

    def __enter__(self) -> CampaignAgent:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _compile_det_constraints_for_request(self, request: MarketingRequest) -> CaseConstraintSet:
        from agent.compiler import _parse_iso_date_strict

        case_scope_ids = tuple(self._scopes_by_case.get(request.case_id, ()))
        active_limits: list[dict[str, Any]] = []
        for lim in self._limits_by_case.get(request.case_id, ()):
            rep_d = _parse_iso_date_strict(lim.get("reported_on"))
            eff_d = _parse_iso_date_strict(lim.get("effective_on"))
            if (
                rep_d is not None
                and eff_d is not None
                and rep_d <= request.as_of
                and eff_d <= request.as_of
            ):
                active_limits.append(dict(lim))

        deliv_ids = self._delivs_by_case.get(request.case_id, set())
        mdefs_list: list[str] = []
        for did in deliv_ids:
            for o in self._outcomes_by_deliv.get(did, ()):
                rep_d = _parse_iso_date_strict(o.get("reported_on"))
                if rep_d is not None and rep_d <= request.as_of and o.get("measurement_definition"):
                    mdefs_list.append(str(o["measurement_definition"]))
        mdefs = tuple(mdefs_list)
        cons = compile_deterministic_constraints(
            request,
            active_limits,
            scope_ids=case_scope_ids,
            valid_ad_ids=self._valid_ad_ids,
            measurement_defs=mdefs,
        )
        validate_compiled_constraints(request, cons, valid_ad_ids=self._valid_ad_ids)
        return cons

    def _build_visual_tasks_for_case(
        self,
        request: MarketingRequest,
        context: CaseEvidenceContext,
        constraints: CaseConstraintSet,
    ) -> list[VisualInspectionTask]:
        tasks: list[VisualInspectionTask] = []
        covered_pairs: set[tuple[str, str | None]] = set()

        # 1. Placement compliance checks (CheckMode.CLEARANCE)
        if constraints.creative_compliance_rules:
            for pooled in context.pooled_deliveries:
                ad_row = self._ads_by_id.get(pooled.ad_id)
                if ad_row is None:
                    continue
                vsegs, s_ms, e_ms = _extract_video_window(pooled)
                tasks.append(
                    VisualInspectionTask(
                        task_id=f"{request.case_id}__clr__{pooled.ad_id}__{pooled.scope_id}",
                        case_id=request.case_id,
                        campaign_id=request.campaign_id,
                        ad_row=ad_row,
                        rules=constraints.creative_compliance_rules,
                        scope_id=pooled.scope_id,
                        check_mode=CheckMode.CLEARANCE,
                        start_ms=s_ms,
                        end_ms=e_ms,
                        segment_intervals_ms=vsegs,
                    )
                )
                covered_pairs.add((pooled.ad_id, pooled.scope_id))

            if not context.pooled_deliveries:
                for raw in context.raw_deliveries:
                    if (raw.ad_id, raw.scope_id) in covered_pairs:
                        continue
                    ad_row = self._ads_by_id.get(raw.ad_id)
                    if ad_row is None:
                        continue
                    tasks.append(
                        VisualInspectionTask(
                            task_id=f"{request.case_id}__clr__{raw.ad_id}__{raw.scope_id}",
                            case_id=request.case_id,
                            campaign_id=request.campaign_id,
                            ad_row=ad_row,
                            rules=constraints.creative_compliance_rules,
                            scope_id=raw.scope_id,
                            check_mode=CheckMode.CLEARANCE,
                        )
                    )
                    covered_pairs.add((raw.ad_id, raw.scope_id))

        # 2. Advisory video edit inspections (only when not already inspected in CLEARANCE)
        if constraints.video_edit_requested:
            added_vedit = False
            for pooled in context.pooled_deliveries:
                if (pooled.ad_id, pooled.scope_id) in covered_pairs:
                    continue
                ad_row = self._ads_by_id.get(pooled.ad_id)
                if ad_row is None:
                    continue
                raw_paths = str(ad_row.get("media_path") or "").splitlines()
                is_mp4 = any(p.strip().lower().endswith(".mp4") for p in raw_paths if p.strip())
                if not (pooled.video_segments or is_mp4):
                    continue
                vsegs, s_ms, e_ms = _extract_video_window(pooled)
                tasks.append(
                    VisualInspectionTask(
                        task_id=f"{request.case_id}__vedit__{pooled.ad_id}__{pooled.scope_id}",
                        case_id=request.case_id,
                        campaign_id=request.campaign_id,
                        ad_row=ad_row,
                        rules=(
                            CreativeComplianceRule(
                                target_ad_ids=(pooled.ad_id,),
                                requirement_text="Inspect video opening and segment edit cues.",
                                source_surface="question",
                            ),
                        ),
                        scope_id=pooled.scope_id,
                        check_mode=CheckMode.VIDEO_EDIT,
                        start_ms=s_ms,
                        end_ms=e_ms,
                        segment_intervals_ms=vsegs,
                    )
                )
                covered_pairs.add((pooled.ad_id, pooled.scope_id))
                added_vedit = True
            if not added_vedit and not covered_pairs:
                for pooled in context.pooled_deliveries:
                    ad_row = self._ads_by_id.get(pooled.ad_id)
                    if ad_row is None:
                        continue
                    tasks.append(
                        VisualInspectionTask(
                            task_id=f"{request.case_id}__vedit__{pooled.ad_id}__{pooled.scope_id}",
                            case_id=request.case_id,
                            campaign_id=request.campaign_id,
                            ad_row=ad_row,
                            rules=(
                                CreativeComplianceRule(
                                    target_ad_ids=(pooled.ad_id,),
                                    requirement_text="Inspect creative elements for edit cues.",
                                    source_surface="question",
                                ),
                            ),
                            scope_id=pooled.scope_id,
                            check_mode=CheckMode.VIDEO_EDIT,
                        )
                    )
                    covered_pairs.add((pooled.ad_id, pooled.scope_id))

        # 3. Advisory peer creative inspections (CheckMode.PEER_IDEA)
        if constraints.peer_creative_idea_requested:
            for ad_row in self._ads_by_campaign.get(request.campaign_id, ()):
                if ad_row.get("ad_source") != "peer":
                    continue
                peer_id = str(ad_row["ad_id"])
                if (peer_id, None) in covered_pairs:
                    continue
                tasks.append(
                    VisualInspectionTask(
                        task_id=f"{request.case_id}__peer__{peer_id}",
                        case_id=request.case_id,
                        campaign_id=request.campaign_id,
                        ad_row=ad_row,
                        rules=(
                            CreativeComplianceRule(
                                target_ad_ids=(peer_id,),
                                requirement_text=(
                                    "Inspect peer creative details for adaptable ideas."
                                ),
                                source_surface="question",
                            ),
                        ),
                        scope_id=None,
                        check_mode=CheckMode.PEER_IDEA,
                    )
                )
                covered_pairs.add((peer_id, None))

        return tasks

    def plan_case(
        self,
        request: MarketingRequest,
        *,
        constraints_override: CaseConstraintSet | None = None,
        precomputed_media: Mapping[
            tuple[str, str | None], tuple[CreativeComplianceVerdict, VisualObservationCard | None]
        ]
        | None = None,
        _runtime_mode_override: RuntimeMode | None = None,
    ) -> tuple[PlanRecord, CaseTrace, DecisionLedger]:
        """Run all 4 traced tools, Stage 5 `solve_case`, and Stage 6 `compose_plan_record`."""
        eff_rt_mode = _runtime_mode_override or self.runtime_mode
        collector = CaseTraceCollector(run_id=self.run_id, runtime_mode=eff_rt_mode)
        toolkit = CampaignToolkit(
            self.snapshot,
            dataset_dir=self.dataset_dir,
            compiled_briefs=self.compiled_briefs,
            mode=self.mode,
            runtime_mode=eff_rt_mode,
            client=self.llm_client,
            policy=self.batching_policy,
            prompts=self.prompts,
            run_id=self.run_id,
            collector=collector,
        )

        # Tool 1: Retrieve campaign brief
        brief_out = toolkit.retrieve_campaign_brief(
            RetrieveBriefInput(
                case_id=request.case_id,
                campaign_id=request.campaign_id,
                as_of=request.as_of,
            )
        )
        knowledge: CampaignKnowledge = brief_out.campaign_knowledge
        eff_request, _ = resolve_request_with_knowledge(request, knowledge)

        # Resolve constraints (either pre-compiled batch override or standalone)
        if constraints_override is not None:
            constraints = constraints_override
        else:
            det_cons = self._compile_det_constraints_for_request(eff_request)
            if self.mode != "offline-baseline" and self.llm_client is not None:
                ai_res = compile_requirements_with_ai(
                    (eff_request,),
                    self.snapshot,
                    det_constraints_by_case={eff_request.case_id: det_cons},
                    client=self.llm_client,
                    policy=self.batching_policy,
                    mode=self.mode,
                    prompts=self.prompts,
                )
                constraints = ai_res.constraints_by_case[eff_request.case_id]
            else:
                constraints = det_cons

        # Tool 2: Query performance (pre-cutoff)
        toolkit.query_performance(
            QueryPerformanceInput(
                case_id=eff_request.case_id,
                as_of=eff_request.as_of,
                success_event=eff_request.success_event,
                secondary_metric=eff_request.secondary_metric,
                include_ineligible=True,
            ),
            request=eff_request,
            knowledge=knowledge,
            constraints=constraints,
        )
        context = EvidenceReducer.reduce_case(
            eff_request,
            self.snapshot,
            knowledge=knowledge,
            constraints=constraints,
        )

        # Tool 3: Inspect creative details (clearance verdicts vs advisory creative cards)
        clearance_verdicts: dict[tuple[str, str | None], CreativeComplianceVerdict] = {}
        extra_ad_artifacts: dict[str, dict[str, Any]] = {}
        inspected_any_tool3 = False

        def _record_artifact(
            ad_id: str,
            card: VisualObservationCard | None,
            verdict: CreativeComplianceVerdict | None = None,
        ) -> None:
            ad_row = self._ads_by_id.get(ad_id)
            if ad_row is None and card is None:
                return
            entry = extra_ad_artifacts.setdefault(ad_id, {})
            if ad_row is not None:
                if ad_row.get("ad_copy"):
                    entry["ad_copy"] = str(ad_row["ad_copy"])
                if ad_row.get("cta"):
                    entry["cta"] = str(ad_row["cta"])
            if verdict is not None and verdict.observed_details:
                entry["observed_details"] = "; ".join(verdict.observed_details)
            elif card is not None and card.observed_details:
                entry["observed_details"] = "; ".join(card.observed_details)

        if precomputed_media:
            for (ad_id, scope_id), (verdict, card) in sorted(
                precomputed_media.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
            ):
                insp_out = toolkit.inspect_creative_details(
                    InspectCreativeInput(
                        case_id=eff_request.case_id,
                        ad_id=ad_id,
                        scope_id=scope_id,
                        check_mode=verdict.check_mode,
                        start_ms=verdict.start_ms,
                        end_ms=verdict.end_ms,
                        rules=constraints.creative_compliance_rules,
                    ),
                    precomputed_verdict=verdict,
                    precomputed_card=card,
                )
                inspected_any_tool3 = True
                _record_artifact(ad_id, insp_out.observation_card, insp_out.verdict)
                if (
                    verdict.check_mode == CheckMode.CLEARANCE
                    and constraints.creative_compliance_rules
                ):
                    clearance_verdicts[(ad_id, scope_id)] = insp_out.verdict
        else:
            tasks = self._build_visual_tasks_for_case(eff_request, context, constraints)
            task_verdicts: list[CreativeComplianceVerdict] = []
            for task in tasks:
                ad_id = str(task.ad_row["ad_id"])
                insp_out = toolkit.inspect_creative_details(
                    InspectCreativeInput(
                        case_id=eff_request.case_id,
                        ad_id=ad_id,
                        scope_id=task.scope_id,
                        check_mode=task.check_mode,
                        start_ms=task.start_ms,
                        end_ms=task.end_ms,
                        rules=task.rules,
                    ),
                    ad_row=task.ad_row,
                )
                inspected_any_tool3 = True
                task_verdicts.append(insp_out.verdict)
                _record_artifact(ad_id, insp_out.observation_card, insp_out.verdict)
                if task.check_mode == CheckMode.CLEARANCE and constraints.creative_compliance_rules:
                    clearance_verdicts[(ad_id, task.scope_id)] = insp_out.verdict
            if (
                not self.is_mock
                and task_verdicts
                and all(
                    v.state in (ComplianceState.PASS, ComplianceState.FAIL)
                    and not any(u.blocking for u in v.unresolved_conditions)
                    for v in task_verdicts
                )
            ):
                kept = tuple(
                    u for u in constraints.unresolved_conditions if u.stage != "stage_3_media"
                )
                constraints = constraints.model_copy(update={"unresolved_conditions": kept})

        if not inspected_any_tool3:
            fallback_ad_ids = _extract_ad_ids_for_case(
                eff_request, context, constraints, self._ads_by_campaign
            )
            if fallback_ad_ids:
                top_ad = fallback_ad_ids[0]
                top_scope = (
                    context.pooled_deliveries[0].scope_id if context.pooled_deliveries else None
                )
                insp_out = toolkit.inspect_creative_details(
                    InspectCreativeInput(
                        case_id=eff_request.case_id,
                        ad_id=top_ad,
                        scope_id=top_scope,
                        check_mode=CheckMode.CLEARANCE,
                        rules=(),
                    )
                )
                _record_artifact(top_ad, insp_out.observation_card, insp_out.verdict)

        # Ensure all case-relevant ad_copy/CTA artifacts are fenced for AI-03 when needed
        for aid in _extract_ad_ids_for_case(
            eff_request, context, constraints, self._ads_by_campaign
        ):
            _record_artifact(aid, None, None)

        # Stage 5: Deterministic 4-operator solver
        ledger = solve_case(
            eff_request,
            self.snapshot,
            knowledge=knowledge,
            constraints=constraints,
            compliance_verdicts=clearance_verdicts or None,
        )

        # Tool 4: Evaluate / propose comparisons
        toolkit.evaluate_or_propose_comparison(
            EvaluateComparisonInput(
                case_id=eff_request.case_id,
                as_of=eff_request.as_of,
                available_budget_usd=ledger.unallocated_budget_usd,
            ),
            context=context,
            constraints=constraints,
            ledger=ledger,
        )

        # Stage 6: Compose PlanRecord (with AI-03 usage tracking attribution per case_id)
        tracker = self.llm_client.usage_tracker if self.llm_client is not None else None
        start_seq = len(tracker.records) if tracker is not None else 0
        t_comp0 = time.perf_counter_ns()
        plan, route, _ = compose_plan_record(
            eff_request,
            context,
            constraints,
            ledger,
            knowledge=knowledge,
            client=self.llm_client if self.mode != "offline-baseline" else None,
            mode=self.mode,
            prompt_spec=self.prompts[WorkloadId.AI_03],
            extra_ad_artifacts=extra_ad_artifacts or None,
        )
        if tracker is not None:
            case_ai03_recs = [
                r
                for r in tracker.records[start_seq:]
                if r.case_id == eff_request.case_id and r.workload_id == WorkloadId.AI_03.value
            ]
            for rec in case_ai03_recs:
                collector.record(
                    eff_request.case_id,
                    tool_name="compose_plan",
                    workload_id=WorkloadId.AI_03,
                    model_name=rec.model,
                    cache_hit=rec.cache_hit,
                    input_tokens=rec.input_tokens,
                    output_tokens=rec.output_tokens,
                    estimated_cost_usd=rec.estimated_cost_usd,
                    latency_ms=rec.latency_ms,
                    status=(
                        "cached"
                        if rec.cache_hit
                        else (
                            "abstained"
                            if rec.status == "abstained"
                            else ("error" if rec.status == "error" else "ok")
                        )
                    ),
                )
        elif route != "AI_03":
            # Deterministic narration uses 0 AI tokens; keep explicit elapsed if desired?
            # Leave tool_calls cleanly anchored to the 4 official tools + actual AI calls.
            _ = t_comp0

        trace = collector.build_case_trace(eff_request.case_id, ledger.unresolved_conditions)
        return plan, trace, ledger

    def _load_and_validate_checkpoint(
        self,
        checkpoint_path: Path,
        valid_case_ids: set[str],
    ) -> dict[str, tuple[PlanRecord, CaseTrace | None, bool]]:
        if not checkpoint_path.is_file():
            return {}
        raw_text = checkpoint_path.read_text(encoding="utf-8")
        lines = [line for line in raw_text.splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Corrupted empty checkpoint file: {checkpoint_path}")

        try:
            header = json.loads(lines[0], parse_constant=_reject_nonfinite_json_constant)
        except Exception as exc:
            raise ValueError(f"Corrupted checkpoint header in {checkpoint_path}: {exc}") from exc

        if (
            not isinstance(header, Mapping)
            or header.get("record_type") != "header"
            or header.get("schema") != _CHECKPOINT_SCHEMA
        ):
            raise ValueError(f"Invalid checkpoint header format in {checkpoint_path}")

        if header.get("run_fingerprint") != self.run_fingerprint:
            raise ValueError(
                "Checkpoint run_fingerprint mismatch: "
                f"checkpoint={header.get('run_fingerprint')!r} != current={self.run_fingerprint!r}"
            )

        restored: dict[str, tuple[PlanRecord, CaseTrace | None, bool]] = {}
        for idx, line in enumerate(lines[1:], start=2):
            try:
                entry = json.loads(line, parse_constant=_reject_nonfinite_json_constant)
            except Exception as exc:
                raise ValueError(
                    f"Corrupted checkpoint JSON at line {idx} in {checkpoint_path}: {exc}"
                ) from exc
            if not isinstance(entry, Mapping) or entry.get("record_type") != "case":
                raise ValueError(f"Corrupted checkpoint entry type at line {idx}")
            cid = entry.get("case_id")
            if not isinstance(cid, str) or not cid or cid in restored:
                raise ValueError(f"Invalid or duplicate checkpoint case_id at line {idx}: {cid!r}")
            try:
                plan = PlanRecord.from_csv_row(entry["plan_row"])
            except Exception as exc:
                raise ValueError(
                    f"Invalid PlanRecord in checkpoint at line {idx} ({cid}): {exc}"
                ) from exc
            if plan.case_id != cid:
                raise ValueError(
                    f"Checkpoint case_id mismatch at line {idx}: {plan.case_id} != {cid}"
                )
            trace_obj: CaseTrace | None = None
            if entry.get("trace") is not None:
                try:
                    trace_obj = CaseTrace.model_validate(entry["trace"])
                except Exception as exc:
                    raise ValueError(
                        f"Invalid CaseTrace in checkpoint at line {idx} ({cid}): {exc}"
                    ) from exc
            is_unres = bool(entry.get("unresolved", False))
            if cid in valid_case_ids:
                restored[cid] = (plan, trace_obj, is_unres)
        return restored

    def _init_checkpoint_header(self, checkpoint_path: Path) -> None:
        header = {
            "record_type": "header",
            "schema": _CHECKPOINT_SCHEMA,
            "run_id": self.run_id,
            "run_fingerprint": self.run_fingerprint,
            "mode": self.mode,
            "is_mock": self.is_mock,
            "ai02b_max": self.batching_policy.ai02b_max,
        }
        atomic_write_utf8_lf(
            checkpoint_path,
            json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n",
        )

    def _append_checkpoint_case(
        self,
        checkpoint_path: Path,
        plan: PlanRecord,
        trace: CaseTrace,
        unresolved: bool,
    ) -> None:
        record = {
            "record_type": "case",
            "case_id": plan.case_id,
            "plan_row": plan.to_csv_row(),
            "unresolved": unresolved,
            "trace": trace.model_dump(mode="json"),
        }
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
        with checkpoint_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()

    def _build_run_usage_tracker(
        self,
        records: Sequence[UsageRecord],
        runtime_mode: RuntimeMode,
    ) -> UsageTracker:
        run_tracker = UsageTracker(
            run_id=self.run_id,
            mode=runtime_mode,
            is_mock=self.is_mock,
        )
        for rec in records:
            run_tracker.record_call(
                case_id=rec.case_id,
                workload_id=rec.workload_id,
                provider=rec.provider,
                model=rec.model,
                is_mock=rec.is_mock,
                cache_hit=rec.cache_hit,
                batch_size=rec.batch_size,
                input_tokens=rec.input_tokens,
                output_tokens=rec.output_tokens,
                estimated_cost_usd=rec.estimated_cost_usd,
                latency_ms=rec.latency_ms,
                attempts=rec.attempts,
                status=rec.status,
                call_id=rec.call_id,
            )
        return run_tracker

    def run_requests(
        self,
        requests: Sequence[MarketingRequest],
        output_csv: Path,
        *,
        resume: bool = False,
    ) -> AgentRunSummary:
        """Execute requests end-to-end with checkpointing, traces, CSV, and usage report."""
        t_start = time.perf_counter()
        out_path = Path(output_csv)

        if self.is_mock:
            _validate_not_mock_official_path(out_path, "output_csv")
            if self.usage_report_path is not None:
                _validate_not_mock_official_path(self.usage_report_path, "usage_report_path")
            if self.trace_dir is not None:
                _validate_not_mock_official_path(self.trace_dir, "trace_dir")
            if self.checkpoint_path is not None:
                _validate_not_mock_official_path(self.checkpoint_path, "checkpoint_path")

        if resume and self.cold_cache:
            raise ValueError("Cannot combine --resume with --cold-cache")

        eff_rt_mode = _derive_runtime_mode(self.mode, cold_cache=self.cold_cache, resume=resume)

        req_list = tuple(requests)
        seen_ids: set[str] = set()
        for req in req_list:
            if req.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id in requests: {req.case_id!r}")
            seen_ids.add(req.case_id)

        restored_map: dict[str, tuple[PlanRecord, CaseTrace | None, bool]] = {}
        if resume:
            if self.checkpoint_path is None:
                raise ValueError("checkpoint_path must be set when resume=True")
            if self.checkpoint_path.is_file():
                restored_map = self._load_and_validate_checkpoint(self.checkpoint_path, seen_ids)
            else:
                self._init_checkpoint_header(self.checkpoint_path)
        elif self.checkpoint_path is not None:
            self._init_checkpoint_header(self.checkpoint_path)

        pending_reqs = tuple(r for r in req_list if r.case_id not in restored_map)

        tracker = self.llm_client.usage_tracker if self.llm_client is not None else None
        usage_start_seq = len(tracker.records) if tracker is not None else 0

        # Pre-run bounded batch AI-01 and AI-02 strictly on pending requests
        constraints_by_case: dict[str, CaseConstraintSet] = {
            r.case_id: self._compile_det_constraints_for_request(r) for r in pending_reqs
        }
        precomputed_by_case: dict[
            str,
            dict[
                tuple[str, str | None],
                tuple[CreativeComplianceVerdict, VisualObservationCard | None],
            ],
        ] = defaultdict(dict)

        if self.mode != "offline-baseline" and self.llm_client is not None and pending_reqs:
            ai01_res = compile_requirements_with_ai(
                pending_reqs,
                self.snapshot,
                det_constraints_by_case=constraints_by_case,
                client=self.llm_client,
                policy=self.batching_policy,
                mode=self.mode,
                prompts=self.prompts,
            )
            constraints_by_case = dict(ai01_res.constraints_by_case)

            all_visual_tasks: list[VisualInspectionTask] = []
            task_meta: dict[str, tuple[str, str, str | None]] = {}
            for req in pending_reqs:
                cons = constraints_by_case[req.case_id]
                knowledge = self.compiled_briefs.get(req.campaign_id)
                eff_req, _ = (
                    resolve_request_with_knowledge(req, knowledge) if knowledge else (req, ())
                )
                ctx = EvidenceReducer.reduce_case(
                    eff_req,
                    self.snapshot,
                    knowledge=knowledge,
                    constraints=cons,
                )
                for task in self._build_visual_tasks_for_case(eff_req, ctx, cons):
                    all_visual_tasks.append(task)
                    task_meta[task.task_id] = (
                        req.case_id,
                        str(task.ad_row["ad_id"]),
                        task.scope_id,
                    )

            if all_visual_tasks:
                vis_res = run_visual_compliance_pipeline(
                    all_visual_tasks,
                    media_inventory=self.snapshot.media_inventory,
                    dataset_dir=self.dataset_dir,
                    client=self.llm_client,
                    policy=self.batching_policy,
                    mode=self.mode,
                    prompts=self.prompts,
                    controlled_probe=self.controlled_probe,
                )
                case_verdicts: dict[str, list[CreativeComplianceVerdict]] = defaultdict(list)
                for tid, verdict in vis_res.verdicts_by_task_id.items():
                    cid, aid, sid = task_meta[tid]
                    card = vis_res.cards_by_task_id.get(tid)
                    precomputed_by_case[cid][(aid, sid)] = (verdict, card)
                    case_verdicts[cid].append(verdict)

                # Clear placeholder stage_3_media ONLY when live AI-02 resolved decisively
                if not self.is_mock:
                    for cid, verdicts_list in case_verdicts.items():
                        if verdicts_list and all(
                            v.state in (ComplianceState.PASS, ComplianceState.FAIL)
                            and not any(u.blocking for u in v.unresolved_conditions)
                            for v in verdicts_list
                        ):
                            old_cons = constraints_by_case[cid]
                            kept = tuple(
                                u
                                for u in old_cons.unresolved_conditions
                                if u.stage != "stage_3_media"
                            )
                            constraints_by_case[cid] = old_cons.model_copy(
                                update={"unresolved_conditions": kept}
                            )

        # Execute pending cases via ThreadPoolExecutor while preserving input order
        completed_plans: dict[str, PlanRecord] = {}
        completed_traces: dict[str, CaseTrace] = {}
        unresolved_map: dict[str, bool] = {}

        for cid, (plan, trace_obj, is_unres) in restored_map.items():
            completed_plans[cid] = plan
            completed_traces[cid] = trace_obj or CaseTrace(
                case_id=cid,
                run_id=self.run_id,
                runtime_mode=eff_rt_mode,
                tool_calls=(),
                unresolved_conditions=(),
            )
            unresolved_map[cid] = is_unres

        ckpt_lock = threading.Lock()
        if pending_reqs:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                future_map = {
                    pool.submit(
                        self.plan_case,
                        req,
                        constraints_override=constraints_by_case[req.case_id],
                        precomputed_media=precomputed_by_case.get(req.case_id) or None,
                        _runtime_mode_override=eff_rt_mode,
                    ): req.case_id
                    for req in pending_reqs
                }
                for fut in as_completed(future_map):
                    cid = future_map[fut]
                    plan, trace, ledger = fut.result()
                    is_unres = bool(ledger.unresolved_conditions or trace.unresolved_conditions)
                    completed_plans[cid] = plan
                    completed_traces[cid] = trace
                    unresolved_map[cid] = is_unres
                    if self.checkpoint_path is not None:
                        with ckpt_lock:
                            self._append_checkpoint_case(
                                self.checkpoint_path, plan, trace, is_unres
                            )

        ordered_plans = [completed_plans[r.case_id] for r in req_list]
        ordered_traces = [completed_traces[r.case_id] for r in req_list]
        unresolved_ids = tuple(r.case_id for r in req_list if unresolved_map.get(r.case_id, False))

        csv_sha256 = write_plans_csv_atomic(ordered_plans, out_path)

        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            trace_lines = "\n".join(
                json.dumps(t.model_dump(mode="json"), separators=(",", ":"), ensure_ascii=False)
                for t in ordered_traces
            )
            atomic_write_utf8_lf(
                self.trace_dir / "case_traces.jsonl",
                (trace_lines + "\n") if trace_lines else "",
            )

        run_records = (
            tracker.records[usage_start_seq:]
            if tracker is not None and self.mode != "offline-baseline"
            else ()
        )
        run_tracker = self._build_run_usage_tracker(run_records, eff_rt_mode)
        if self.usage_report_path is not None:
            run_tracker.write_report(self.usage_report_path, total_requests=len(req_list))

        workload_counts = run_tracker.workload_counts()
        wall_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        return AgentRunSummary(
            run_id=self.run_id,
            mode=self.mode,
            is_mock=self.is_mock,
            cold_cache=self.cold_cache,
            resumed_cases=len(restored_map),
            executed_cases=len(pending_reqs),
            total_cases=len(req_list),
            output_csv_path=out_path,
            trace_dir=self.trace_dir,
            usage_report_path=self.usage_report_path,
            workload_counts=workload_counts,
            unresolved_case_count=len(unresolved_ids),
            unresolved_case_ids=unresolved_ids,
            ai_calls_total=len(run_records),
            wall_clock_ms=wall_ms,
            csv_sha256=csv_sha256,
        )
