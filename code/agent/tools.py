"""P4.1 Official Traced Tools (`CampaignToolkit`) for UOCA-v3.2.

Exposes the four required typed tools backed by frozen P0/P1/P3 modules:
1. `retrieve_campaign_brief`
2. `query_performance`
3. `inspect_creative_details`
4. `evaluate_or_propose_comparison`

Every tool invocation records an immutable `ToolCallTrace` on a thread-safe
per-case collector (`CaseTraceCollector`).
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from agent.ai_media import inspect_creative_with_ai
from agent.batching import BatchingPolicy
from agent.ingestion import RawDatasetSnapshot
from agent.knowledge import compile_campaign_brief
from agent.llm_client import LLMClient
from agent.models import (
    CampaignKnowledge,
    CaseConstraintSet,
    CaseEvidenceContext,
    CaseTrace,
    ComparisonOperator,
    ComparisonSummary,
    ComplianceState,
    CreativeComplianceVerdict,
    DecisionLedger,
    EvaluateComparisonInput,
    EvaluateComparisonOutput,
    EvidenceProvenance,
    ExperimentFeasibility,
    InspectCreativeInput,
    InspectCreativeOutput,
    MarketingRequest,
    ObjectiveType,
    QueryPerformanceInput,
    QueryPerformanceOutput,
    RetrieveBriefInput,
    RetrieveBriefOutput,
    RuntimeMode,
    SourceTier,
    ToolCallTrace,
    UnresolvedCondition,
    VisualObservationCard,
    WorkloadId,
)
from agent.prompts import PromptSpec
from agent.solver import EvidenceReducer, TestFeasibilityEvaluator, analyze_ab_comparisons

_ZERO = Decimal("0")


def _elapsed_ms(start_ns: int) -> Decimal:
    ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    return Decimal(str(round(max(0.0, ms), 3)))


class CaseTraceCollector:
    """Thread-safe per-case collector accumulating genuine `ToolCallTrace` entries."""

    def __init__(self, run_id: str, runtime_mode: RuntimeMode) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        self.run_id = run_id
        self.runtime_mode = RuntimeMode(runtime_mode)
        self._lock = threading.Lock()
        self._seq_by_case: dict[str, int] = defaultdict(int)
        self._traces_by_case: dict[str, list[ToolCallTrace]] = defaultdict(list)

    def record(
        self,
        case_id: str,
        *,
        tool_name: str,
        workload_id: WorkloadId | None = None,
        model_name: str | None = None,
        cache_hit: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: Decimal = _ZERO,
        latency_ms: Decimal = _ZERO,
        status: Literal["ok", "error", "cached", "abstained"] = "ok",
    ) -> ToolCallTrace:
        """Append and return a `ToolCallTrace` for `case_id`."""
        with self._lock:
            self._seq_by_case[case_id] += 1
            seq = self._seq_by_case[case_id]
            trace = ToolCallTrace(
                call_id=f"{self.run_id}:{case_id}:tc_{seq:04d}",
                tool_name=tool_name,
                workload_id=workload_id,
                runtime_mode=self.runtime_mode,
                model_name=model_name,
                cache_hit=cache_hit,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd=estimated_cost_usd,
                latency_ms=latency_ms,
                status=status,
            )
            self._traces_by_case[case_id].append(trace)
            return trace

    def traces_for_case(self, case_id: str) -> tuple[ToolCallTrace, ...]:
        """Return ordered `ToolCallTrace`s recorded for `case_id`."""
        with self._lock:
            return tuple(self._traces_by_case.get(case_id, ()))

    def clear_case(self, case_id: str) -> None:
        """Clear accumulated traces for `case_id`."""
        with self._lock:
            self._traces_by_case.pop(case_id, None)
            self._seq_by_case.pop(case_id, None)

    def build_case_trace(
        self,
        case_id: str,
        unresolved_conditions: Sequence[UnresolvedCondition] = (),
    ) -> CaseTrace:
        """Assemble an immutable `CaseTrace` summarizing all calls for `case_id`."""
        calls = self.traces_for_case(case_id)
        return CaseTrace(
            case_id=case_id,
            run_id=self.run_id,
            runtime_mode=self.runtime_mode,
            tool_calls=calls,
            unresolved_conditions=tuple(unresolved_conditions),
            total_input_tokens=sum(t.input_tokens for t in calls),
            total_output_tokens=sum(t.output_tokens for t in calls),
            total_estimated_cost_usd=sum((t.estimated_cost_usd for t in calls), _ZERO),
        )


class CampaignToolkit:
    """Official traced four-tool surface for UOCA-v3.2 campaign planning."""

    def __init__(
        self,
        snapshot: RawDatasetSnapshot,
        *,
        dataset_dir: Path | None = None,
        compiled_briefs: Mapping[str, CampaignKnowledge] | None = None,
        mode: Literal["uoca-v3.2", "uoca-v3.1", "offline-baseline"] = "offline-baseline",
        runtime_mode: RuntimeMode | None = None,
        client: LLMClient | None = None,
        policy: BatchingPolicy | None = None,
        prompts: Mapping[WorkloadId, PromptSpec] | None = None,
        run_id: str = "run_local",
        collector: CaseTraceCollector | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else None
        self.mode = mode
        if runtime_mode is not None:
            self.runtime_mode = RuntimeMode(runtime_mode)
        elif mode == "offline-baseline":
            self.runtime_mode = RuntimeMode.OFFLINE_DETERMINISTIC
        elif client is not None and client.config.cold_cache:
            self.runtime_mode = RuntimeMode.LIVE_COLD_CACHE
        else:
            self.runtime_mode = RuntimeMode.LIVE_WARM_CACHE

        self.client = client
        self.policy = policy or BatchingPolicy.for_mode(mode)
        self.prompts = prompts
        self.run_id = run_id
        self.collector = collector or CaseTraceCollector(
            run_id=run_id, runtime_mode=self.runtime_mode
        )

        self._brief_lock = threading.Lock()
        self._compiled_briefs: dict[str, CampaignKnowledge] = dict(compiled_briefs or {})
        self._ads_by_id: MappingProxyType[str, Mapping[str, Any]] = MappingProxyType(
            {str(a["ad_id"]): a for a in snapshot.ads}
        )
        self._requests_by_case: MappingProxyType[str, MarketingRequest] = MappingProxyType(
            {r.case_id: r for r in (*snapshot.sample_requests, *snapshot.scored_requests)}
        )

        scope_to_case = {
            str(sc["scope_id"]): str(sc["case_id"])
            for sc in snapshot.case_scopes
            if sc.get("case_id")
        }
        deliv_info = {
            str(d["delivery_id"]): (scope_to_case.get(str(d["scope_id"])), str(d["ad_id"]))
            for d in snapshot.delivery_report
        }
        vsegs_by_case_ad: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        for vs in snapshot.video_segment_metrics:
            did = str(vs["delivery_id"])
            cid, aid = deliv_info.get(did, (None, None))
            if cid and aid:
                vsegs_by_case_ad[(cid, aid)].append(
                    (int(vs["segment_start_ms"]), int(vs["segment_end_ms"]))
                )
        self._vsegs_by_case_ad = vsegs_by_case_ad

    def _vlm_model_name(self) -> str | None:
        if self.client is None:
            return None
        model = self.client.config.model_for_workload(WorkloadId.AI_02A)
        if model:
            return model
        return getattr(self.client.transport, "default_model", None)

    def traces_for_case(self, case_id: str) -> tuple[ToolCallTrace, ...]:
        """Return all `ToolCallTrace` entries collected for `case_id`."""
        return self.collector.traces_for_case(case_id)

    def build_case_trace(
        self,
        case_id: str,
        unresolved_conditions: Sequence[UnresolvedCondition] = (),
    ) -> CaseTrace:
        """Build an immutable `CaseTrace` for `case_id`."""
        return self.collector.build_case_trace(case_id, unresolved_conditions)

    def retrieve_campaign_brief(self, inp: RetrieveBriefInput) -> RetrieveBriefOutput:
        """Tool 1: Retrieve and compile the client brief matching `inp.campaign_id`."""
        t0 = time.perf_counter_ns()
        try:
            with self._brief_lock:
                cached = self._compiled_briefs.get(inp.campaign_id)
                cache_hit = cached is not None
                if cached is None:
                    if inp.campaign_id not in self.snapshot.raw_briefs:
                        raise KeyError(f"Campaign brief not found: {inp.campaign_id!r}")
                    rel_path, file_sha, raw_text = self.snapshot.raw_briefs[inp.campaign_id]
                    cached = compile_campaign_brief(rel_path, file_sha, raw_text)
                    self._compiled_briefs[inp.campaign_id] = cached

            provenance = EvidenceProvenance(
                source_id=cached.campaign_id,
                source_tier=SourceTier.BRIEF,
                source_path=cached.source_path,
                sha256=cached.file_sha256,
            )
            self.collector.record(
                inp.case_id,
                tool_name="retrieve_campaign_brief",
                workload_id=None,
                model_name=None,
                cache_hit=cache_hit,
                latency_ms=_elapsed_ms(t0),
                status="ok",
            )
            return RetrieveBriefOutput(
                case_id=inp.case_id,
                campaign_id=inp.campaign_id,
                campaign_knowledge=cached,
                provenance=provenance,
            )
        except Exception:
            self.collector.record(
                inp.case_id,
                tool_name="retrieve_campaign_brief",
                workload_id=None,
                model_name=None,
                cache_hit=False,
                latency_ms=_elapsed_ms(t0),
                status="error",
            )
            raise

    def _resolve_request_for_query(self, inp: QueryPerformanceInput) -> MarketingRequest:
        base = self._requests_by_case.get(inp.case_id)
        if base is not None:
            deadline = max(base.decision_deadline, inp.as_of)
            return base.model_copy(
                update={
                    "as_of": inp.as_of,
                    "decision_deadline": deadline,
                    "success_event": inp.success_event,
                    "secondary_metric": inp.secondary_metric,
                }
            )
        inferred_campaign = "campaign_01"
        case_sids = {
            str(sc["scope_id"])
            for sc in self.snapshot.case_scopes
            if sc.get("case_id") == inp.case_id
        }
        for d in self.snapshot.delivery_report:
            if str(d["scope_id"]) in case_sids:
                ad_row = self._ads_by_id.get(str(d["ad_id"]))
                if ad_row and ad_row.get("campaign_id"):
                    inferred_campaign = str(ad_row["campaign_id"])
                    break
        return MarketingRequest(
            case_id=inp.case_id,
            campaign_id=inferred_campaign,
            question="Performance query.",
            as_of=inp.as_of,
            decision_deadline=inp.as_of,
            budget_usd=_ZERO,
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event=inp.success_event,
            secondary_metric=inp.secondary_metric,
            secondary_operator=ComparisonOperator.LE,
            secondary_limit_pct=100,
        )

    def query_performance(
        self,
        inp: QueryPerformanceInput,
        *,
        request: MarketingRequest | None = None,
        knowledge: CampaignKnowledge | None = None,
        constraints: CaseConstraintSet | None = None,
    ) -> QueryPerformanceOutput:
        """Tool 2: Query pre-cutoff delivery, outcome, secondary, and pooled performance."""
        t0 = time.perf_counter_ns()
        try:
            eff_request = request or self._resolve_request_for_query(inp)
            ctx = EvidenceReducer.reduce_case(
                eff_request,
                self.snapshot,
                knowledge=knowledge,
                constraints=constraints,
            )
            scope_filter = set(inp.scope_ids) if inp.scope_ids else None
            pooled = tuple(
                p
                for p in ctx.pooled_deliveries
                if scope_filter is None or p.scope_id in scope_filter
            )
            raw = tuple(
                d
                for d in ctx.raw_deliveries
                if (scope_filter is None or d.scope_id in scope_filter)
                and (inp.include_ineligible or d.eligible_scope)
            )
            self.collector.record(
                inp.case_id,
                tool_name="query_performance",
                workload_id=None,
                model_name=None,
                cache_hit=False,
                latency_ms=_elapsed_ms(t0),
                status="ok",
            )
            return QueryPerformanceOutput(
                case_id=inp.case_id,
                as_of=inp.as_of,
                pooled_deliveries=pooled,
                raw_deliveries=raw,
                provenance=ctx.provenance,
            )
        except Exception:
            self.collector.record(
                inp.case_id,
                tool_name="query_performance",
                workload_id=None,
                model_name=None,
                cache_hit=False,
                latency_ms=_elapsed_ms(t0),
                status="error",
            )
            raise

    def inspect_creative_details(
        self,
        inp: InspectCreativeInput,
        *,
        precomputed_verdict: CreativeComplianceVerdict | None = None,
        precomputed_card: VisualObservationCard | None = None,
        ad_row: Mapping[str, Any] | None = None,
    ) -> InspectCreativeOutput:
        """Tool 3: Inspect creative copy, CTA, image/margin strips, or video window."""
        t0 = time.perf_counter_ns()
        try:
            if precomputed_verdict is not None:
                if precomputed_verdict.ad_id != inp.ad_id:
                    raise ValueError(
                        f"precomputed_verdict.ad_id={precomputed_verdict.ad_id!r} != {inp.ad_id!r}"
                    )
                if precomputed_card is not None:
                    wid: WorkloadId | None = WorkloadId.AI_02A
                    model_name = self._vlm_model_name()
                    cache_hit = True
                    status: Literal["ok", "error", "cached", "abstained"] = "cached"
                elif precomputed_verdict.state == ComplianceState.UNRESOLVED:
                    wid = None
                    model_name = None
                    cache_hit = False
                    status = "abstained"
                else:
                    wid = None
                    model_name = None
                    cache_hit = True
                    status = "cached"

                self.collector.record(
                    inp.case_id,
                    tool_name="inspect_creative_details",
                    workload_id=wid,
                    model_name=model_name,
                    cache_hit=cache_hit,
                    latency_ms=_elapsed_ms(t0),
                    status=status,
                )
                return InspectCreativeOutput(
                    case_id=inp.case_id,
                    ad_id=inp.ad_id,
                    verdict=precomputed_verdict,
                    observation_card=precomputed_card,
                )

            eff_ad = ad_row if ad_row is not None else self._ads_by_id.get(inp.ad_id)
            if eff_ad is None:
                raise KeyError(f"Ad not found in ads catalog: {inp.ad_id!r}")

            seg_intervals: tuple[tuple[int, int], ...] = tuple(
                sorted(set(self._vsegs_by_case_ad.get((inp.case_id, inp.ad_id), ())))
            )
            if not seg_intervals and inp.start_ms is not None and inp.end_ms is not None:
                if inp.end_ms > inp.start_ms:
                    seg_intervals = ((inp.start_ms, inp.end_ms),)

            tracker = self.client.usage_tracker if self.client is not None else None
            start_seq = len(tracker.records) if tracker is not None else 0

            verdict, card, _ = inspect_creative_with_ai(
                eff_ad,
                inp.rules,
                case_id=inp.case_id,
                campaign_id=str(eff_ad.get("campaign_id") or "campaign_unknown"),
                scope_id=inp.scope_id,
                check_mode=inp.check_mode,
                start_ms=inp.start_ms,
                end_ms=inp.end_ms,
                segment_intervals_ms=seg_intervals,
                media_inventory=self.snapshot.media_inventory,
                dataset_dir=self.dataset_dir,
                client=self.client,
                policy=self.policy,
                mode=self.mode,
                prompts=self.prompts,
            )

            new_usage = (
                tuple(r for r in tracker.records[start_seq:] if r.case_id == inp.case_id)
                if tracker is not None
                else ()
            )
            in_tok = sum(r.input_tokens for r in new_usage)
            out_tok = sum(r.output_tokens for r in new_usage)
            cost_usd = sum((r.estimated_cost_usd for r in new_usage), _ZERO)
            wid_live: WorkloadId | None = None
            model_live: str | None = None
            cache_hit_live = False
            if new_usage:
                raw_wid = new_usage[0].workload_id
                wid_live = raw_wid if isinstance(raw_wid, WorkloadId) else WorkloadId(raw_wid)
                model_live = new_usage[0].model
                cache_hit_live = all(r.cache_hit for r in new_usage)

            if not new_usage and verdict.state == ComplianceState.UNRESOLVED:
                status_live: Literal["ok", "error", "cached", "abstained"] = "abstained"
            elif new_usage and cache_hit_live:
                status_live = "cached"
            else:
                status_live = "ok"

            self.collector.record(
                inp.case_id,
                tool_name="inspect_creative_details",
                workload_id=wid_live,
                model_name=model_live,
                cache_hit=cache_hit_live,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost_usd,
                latency_ms=_elapsed_ms(t0),
                status=status_live,
            )
            return InspectCreativeOutput(
                case_id=inp.case_id,
                ad_id=inp.ad_id,
                verdict=verdict,
                observation_card=card,
            )
        except Exception:
            self.collector.record(
                inp.case_id,
                tool_name="inspect_creative_details",
                workload_id=None,
                model_name=None,
                cache_hit=False,
                latency_ms=_elapsed_ms(t0),
                status="error",
            )
            raise

    def evaluate_or_propose_comparison(
        self,
        inp: EvaluateComparisonInput,
        *,
        context: CaseEvidenceContext,
        constraints: CaseConstraintSet,
        ledger: DecisionLedger,
    ) -> EvaluateComparisonOutput:
        """Tool 4: Inspect completed A/B comparisons and evaluate proposed test feasibility."""
        t0 = time.perf_counter_ns()
        try:
            if inp.case_id != context.request.case_id or inp.case_id != ledger.case_id:
                raise ValueError(
                    f"case_id mismatch: inp={inp.case_id!r}, "
                    f"context={context.request.case_id!r}, ledger={ledger.case_id!r}"
                )

            analyzed: list[ComparisonSummary] = list(
                ledger.ab_comparisons
                if ledger.ab_comparisons
                else (
                    analyze_ab_comparisons(context, self.snapshot)
                    if context.ab_test_records
                    else ()
                )
            )
            if inp.comparison_id is not None:
                analyzed = [c for c in analyzed if c.comparison_id == inp.comparison_id]

            feasibilities: tuple[ExperimentFeasibility, ...] = ledger.test_feasibility
            if inp.test_slot is not None:
                avail = (
                    inp.available_budget_usd
                    if inp.available_budget_usd is not None
                    else ledger.unallocated_budget_usd
                )
                extra_cons = constraints.model_copy(update={"test_slots": (inp.test_slot,)})
                extra_feas = TestFeasibilityEvaluator.evaluate(context, extra_cons, avail)
                feasibilities = (*feasibilities, *extra_feas)

            all_comps: list[ComparisonSummary] = list(analyzed)
            if inp.proposed_arms and not any(c.status == "proposed" for c in all_comps):
                all_comps.append(
                    ComparisonSummary(
                        status="proposed",
                        comparison_id=None,
                        arms=inp.proposed_arms,
                        varied=("proposed_variant",),
                        held_fixed=("audience", "placement", "objective"),
                        decision_rule=(
                            "Adopt the variant only if primary metric improves while "
                            "protecting the secondary metric limit after both arms settle."
                        ),
                        feasibility=feasibilities[0] if feasibilities else None,
                    )
                )

            matched_comp_ids = {c.comparison_id for c in analyzed if c.comparison_id}
            ab_prov = tuple(
                p
                for p in context.provenance
                if p.source_path == "ab_tests.sqlite" or p.source_id in matched_comp_ids
            )
            self.collector.record(
                inp.case_id,
                tool_name="evaluate_or_propose_comparison",
                workload_id=None,
                model_name=None,
                cache_hit=False,
                latency_ms=_elapsed_ms(t0),
                status="ok",
            )
            return EvaluateComparisonOutput(
                case_id=inp.case_id,
                comparisons=tuple(all_comps),
                feasibility=feasibilities,
                provenance=ab_prov,
            )
        except Exception:
            self.collector.record(
                inp.case_id,
                tool_name="evaluate_or_propose_comparison",
                workload_id=None,
                model_name=None,
                cache_hit=False,
                latency_ms=_elapsed_ms(t0),
                status="error",
            )
            raise
