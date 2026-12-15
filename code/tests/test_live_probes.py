"""U-004 Gated Live Provider Probe Harness for UOCA-v3.2.

Executes ZERO paid calls unless `UOCA_RUN_LIVE=1` and valid live provider
credentials (`UOCA_LLM_PROVIDER`, `UOCA_API_KEY`, `UOCA_TEXT_MODEL`, `UOCA_VLM_MODEL`)
are configured in the environment.

Validates semantic accuracy against expected dataset evidence (not merely
batched vs. unbatched agreement), 19-case AI-02b omission-bias UNRESOLVED recall,
heavy VLM small-text/video-frame/carousel observations, constraint grounding,
and measured live latency, token, cost, and retry telemetry.
"""

from __future__ import annotations

import csv
import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from agent.ai_compiler import compile_requirements_with_ai
from agent.ai_media import VisualInspectionTask, run_visual_compliance_pipeline
from agent.api import CampaignAgent
from agent.batching import BatchingPolicy
from agent.compiler import compile_deterministic_constraints
from agent.composer import extract_allowed_numeric_pools, validate_narration_numbers
from agent.evidence import compile_case_evidence
from agent.ingestion import RawDatasetSnapshot, load_dataset
from agent.llm_client import HttpProviderTransport, LLMClient, LLMConfig, TransportError
from agent.models import (
    CheckMode,
    ComplianceState,
    CreativeComplianceRule,
    MarketingRequest,
    PlanRecord,
    WorkloadId,
)
from agent.solver import solve_case
from agent.usage import UsageTracker

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"

pytestmark = pytest.mark.live

# 24 stratified AI-01-Q cases spanning every scored qualitative/constraint archetype
STRATIFIED_24_AI01Q_CASE_IDS: tuple[str, ...] = (
    "case_01",
    "case_02",
    "case_03",
    "case_12",
    "case_17",
    "case_27",
    "case_33",
    "case_50",
    "case_52",
    "case_61",
    "case_64",
    "case_75",
    "case_76",
    "case_82",
    "case_88",
    "case_164",
    "case_188",
    "case_236",
    "case_275",
    "case_293",
    "case_388",
    "case_595",
    "case_636",
    "case_642",
)


def _require_live_credentials() -> LLMConfig:
    if os.environ.get("UOCA_RUN_LIVE", "").strip() != "1":
        pytest.skip("UOCA_RUN_LIVE != '1' (live probes gated by U-004)")
    cfg = LLMConfig.from_env()
    cfg.validate_live_credentials(require_both_models=True)
    return cfg


@pytest.fixture(scope="module")
def live_snapshot() -> RawDatasetSnapshot:
    return load_dataset(DATASET_DIR)


def _active_limits(snap: RawDatasetSnapshot, req: MarketingRequest) -> list[dict[str, Any]]:
    aof = req.as_of.isoformat()
    sids = {str(s["scope_id"]) for s in snap.case_scopes if s["case_id"] == req.case_id}
    return [
        dict(lim)
        for lim in snap.ad_limits
        if str(lim["scope_id"]) in sids
        and lim.get("reported_on")
        and str(lim["reported_on"]) <= aof
        and lim.get("effective_on")
        and str(lim["effective_on"]) <= aof
    ]


def _probe_report_dir(tmp_path: Path) -> Path:
    raw = os.environ.get("UOCA_LIVE_PROBE_REPORT_DIR", "").strip()
    return Path(raw) if raw else tmp_path


def _build_probe_llm_config(
    cfg: LLMConfig,
    *,
    cache_dir: Path,
    cold_cache: bool = True,
    max_workers: int = 6,
    ai01_max_batch: int = 8,
) -> LLMConfig:
    return LLMConfig(
        provider=cfg.provider,
        api_base_url=cfg.api_base_url,
        api_key=cfg.api_key,
        text_model=cfg.text_model,
        vlm_model=cfg.vlm_model,
        cache_dir=cache_dir,
        cold_cache=cold_cache,
        max_workers=max_workers,
        timeout_sec=cfg.timeout_sec,
        max_total_attempts=cfg.max_total_attempts,
        rate_limit_rps=cfg.rate_limit_rps,
        ai01_max_batch=ai01_max_batch,
    )


def test_live_probe_24_stratified_ai01q_parity(
    live_snapshot: RawDatasetSnapshot, tmp_path: Path
) -> None:
    """Probe 1: 24 stratified AI-01-Q cases verify semantic ground truth + N<=8 vs N=1 parity."""
    cfg = _require_live_credentials()
    req_by_id = {
        r.case_id: r for r in (*live_snapshot.sample_requests, *live_snapshot.scored_requests)
    }
    reqs = tuple(req_by_id[cid] for cid in STRATIFIED_24_AI01Q_CASE_IDS)
    det_map = {
        r.case_id: compile_deterministic_constraints(r, _active_limits(live_snapshot, r))
        for r in reqs
    }

    report_dir = _probe_report_dir(tmp_path)
    raw_v32_cache = os.environ.get("UOCA_PROBE1_V32_CACHE_DIR", "").strip()
    if raw_v32_cache and Path(raw_v32_cache).is_dir():
        v32_cache_dir = Path(raw_v32_cache)
        v32_cold_cache = False
    else:
        v32_cache_dir = tmp_path / "cache_v32"
        v32_cold_cache = True

    tracker_v32 = UsageTracker(
        run_id="live_probe_24_v32",
        mode="live_cold_cache" if v32_cold_cache else "live_warm_cache",
        is_mock=False,
    )
    tracker_v31 = UsageTracker(run_id="live_probe_24_v31", mode="live_cold_cache", is_mock=False)
    transport = HttpProviderTransport(cfg)
    try:
        client_v32 = LLMClient(
            _build_probe_llm_config(cfg, cache_dir=v32_cache_dir, cold_cache=v32_cold_cache),
            transport,
            usage_tracker=tracker_v32,
        )
        client_v31 = LLMClient(
            _build_probe_llm_config(
                cfg,
                cache_dir=tmp_path / "cache_v31",
                cold_cache=True,
                ai01_max_batch=1,
            ),
            transport,
            usage_tracker=tracker_v31,
        )
        res_v32 = compile_requirements_with_ai(
            reqs,
            live_snapshot,
            det_constraints_by_case=det_map,
            client=client_v32,
            policy=BatchingPolicy.for_mode("uoca-v3.2"),
            mode="uoca-v3.2",
        )
        res_v31 = compile_requirements_with_ai(
            reqs,
            live_snapshot,
            det_constraints_by_case=det_map,
            client=client_v31,
            policy=BatchingPolicy.for_mode("uoca-v3.1"),
            mode="uoca-v3.1",
        )

        assert res_v32.workload_plan.unique_q_items == 24
        assert res_v32.workload_plan.q_batches < 24
        assert res_v31.workload_plan.q_batches == 24
        assert not res_v32.unresolved_items
        assert not res_v31.unresolved_items

        for cid in STRATIFIED_24_AI01Q_CASE_IDS:
            m32 = res_v32.constraints_by_case[cid]
            m31 = res_v31.constraints_by_case[cid]
            assert m32.locked_facts == det_map[cid].locked_facts
            assert m31.locked_facts == det_map[cid].locked_facts
            assert not any(
                u.stage == "stage_2_compiler" and u.blocking for u in m32.unresolved_conditions
            )
            assert m32.peer_creative_idea_requested == m31.peer_creative_idea_requested
            assert m32.video_edit_requested == m31.video_edit_requested
            assert m32.new_creative_brief_requested == m31.new_creative_brief_requested

        # Expected semantic assertions against ground-truth dataset constraints
        assert res_v32.constraints_by_case["case_275"].new_creative_brief_requested is True
        assert res_v32.constraints_by_case["case_275"].peer_creative_idea_requested is True
        assert res_v32.constraints_by_case["case_01"].video_edit_requested is True
        assert res_v32.constraints_by_case["case_236"].video_edit_requested is True
        assert any(
            r.required_media_count == 1
            for r in res_v32.constraints_by_case["case_188"].creative_compliance_rules
        )
        assert res_v32.constraints_by_case["case_642"].partial_cohort_rule is not None
        assert len(res_v32.constraints_by_case["case_82"].shared_caps) == 1
        assert res_v32.constraints_by_case["case_293"].knapsack_problem is not None
        # Verify AI-01-L also compiled residual limits alongside AI-01-Q when present
        if res_v32.workload_plan.unique_l_items > 0:
            assert res_v32.workload_plan.l_batches >= 1
            assert res_v31.workload_plan.l_batches == res_v32.workload_plan.unique_l_items
        c388 = res_v32.constraints_by_case["case_388"]
        assert res_v32.notes_by_case.get("case_388") or c388.creative_compliance_rules
    finally:
        transport.close()
        tracker_v32.write_report(report_dir / "live_probe_24_v32.md", len(reqs))
        tracker_v31.write_report(report_dir / "live_probe_24_v31.md", len(reqs))


def test_live_probe_19_omission_bias_ai02b_recall(
    live_snapshot: RawDatasetSnapshot, tmp_path: Path
) -> None:
    """Probe 2: 19 omission-bias AI-02b cases on real images MUST recall UNRESOLVED."""
    cfg = _require_live_credentials()
    real_image_ads = [
        dict(a)
        for a in live_snapshot.ads
        if a.get("media_path")
        and "\n" not in str(a["media_path"])
        and str(a["media_path"]).lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ][:19]
    assert len(real_image_ads) == 19
    omit_tasks = tuple(
        VisualInspectionTask(
            task_id=f"omit_{idx:02d}_{ad['ad_id']}",
            case_id=f"probe_omit_{idx:02d}",
            campaign_id=ad["campaign_id"],
            # Strip text copy so visual compliance relies strictly on real rendered pixels
            ad_row={**ad, "ad_copy": "", "cta": ""},
            rules=(
                CreativeComplianceRule(
                    target_ad_ids=(ad["ad_id"],),
                    requirement_text=(
                        "Artwork must explicitly show municipal permit code Z9-88412 "
                        "printed inside the lower 25% border margin."
                    ),
                    requires_margin_strips=True,
                ),
            ),
            check_mode=CheckMode.CLEARANCE,
        )
        for idx, ad in enumerate(real_image_ads)
    )
    report_dir = _probe_report_dir(tmp_path)
    tracker = UsageTracker(run_id="live_probe_19_omit", mode="live_cold_cache", is_mock=False)
    transport = HttpProviderTransport(cfg)
    try:
        client = LLMClient(
            _build_probe_llm_config(cfg, cache_dir=tmp_path / "cache", cold_cache=True),
            transport,
            usage_tracker=tracker,
        )
        # Controlled probe explicitly enables N<=4 AI-02b batching before production validation
        probe_policy = BatchingPolicy.for_mode("uoca-v3.2", ai02b_max=4, controlled_probe=True)
        res = run_visual_compliance_pipeline(
            omit_tasks,
            media_inventory=live_snapshot.media_inventory,
            dataset_dir=DATASET_DIR,
            client=client,
            policy=probe_policy,
            mode="uoca-v3.2",
            controlled_probe=True,
        )
        assert res.stats.ai02a_cards_called >= 1
        assert res.stats.ai02b_items == 19
        assert 1 <= res.stats.ai02b_batches < 19
        assert res.stats.ai02c_fallbacks_called == 19
        for task in omit_tasks:
            verdict = res.verdicts_by_task_id[task.task_id]
            # AI-02b must recall UNRESOLVED (verified by ai02c_fallbacks_called == 19);
            # post-AI-02c pixel inspection on real images may confirm FAIL or remain UNRESOLVED.
            assert verdict.state in (ComplianceState.UNRESOLVED, ComplianceState.FAIL)
            assert verdict.passes_overall is not True
    finally:
        transport.close()
        tracker.write_report(report_dir / "live_probe_19_omit.md", len(omit_tasks))


def test_live_probe_vlm_strips_mp4_and_carousel(
    live_snapshot: RawDatasetSnapshot, tmp_path: Path
) -> None:
    """Probe 3: Heavy VLM semantic observations on 25% small-text strips, MP4 frames, & carousel."""
    cfg = _require_live_credentials()
    ads_by_id = {a["ad_id"]: dict(a) for a in live_snapshot.ads}

    t_strip_full = VisualInspectionTask(
        task_id="probe_strip_ad71_full",
        case_id="case_639",
        campaign_id=ads_by_id["ad_71"]["campaign_id"],
        ad_row=ads_by_id["ad_71"],
        rules=(
            CreativeComplianceRule(
                target_ad_ids=("ad_71",),
                requirement_text=(
                    "A rollout ad must show the Panchvati, Nashik store address or display "
                    "no other store address. Storefront image must run in full (no crop)."
                ),
                requires_margin_strips=True,
                forbids_crop_full_lock=True,
            ),
        ),
        check_mode=CheckMode.CLEARANCE,
    )
    t_mp4 = VisualInspectionTask(
        task_id="probe_mp4_ad13",
        case_id="case_01",
        campaign_id=ads_by_id["ad_13"]["campaign_id"],
        # Strip ad_copy/cta so VLM observations must come strictly from sampled MP4 frames
        ad_row={**ads_by_id["ad_13"], "ad_copy": "", "cta": ""},
        rules=(
            CreativeComplianceRule(
                target_ad_ids=("ad_13",),
                requirement_text="Inspect 00:03-00:04 segment for phone order-ahead shot.",
            ),
        ),
        check_mode=CheckMode.VIDEO_EDIT,
        start_ms=3000,
        end_ms=4000,
        segment_intervals_ms=((3000, 4000),),
    )
    t_carousel = VisualInspectionTask(
        task_id="probe_carousel_ad103",
        case_id="case_22",
        campaign_id=ads_by_id["ad_103"]["campaign_id"],
        # Strip ad_copy/cta so slide details come strictly from ordered carousel pixels
        ad_row={**ads_by_id["ad_103"], "ad_copy": "", "cta": ""},
        rules=(
            CreativeComplianceRule(
                target_ad_ids=("ad_103",),
                requirement_text="Inspect ordered carousel slides 0..N-1 for product details.",
            ),
        ),
        check_mode=CheckMode.CLEARANCE,
    )

    report_dir = _probe_report_dir(tmp_path)
    tracker = UsageTracker(run_id="live_probe_3_vlm", mode="live_cold_cache", is_mock=False)
    transport = HttpProviderTransport(cfg)
    try:
        client = LLMClient(
            _build_probe_llm_config(cfg, cache_dir=tmp_path / "cache", cold_cache=True),
            transport,
            usage_tracker=tracker,
        )
        res = run_visual_compliance_pipeline(
            (t_strip_full, t_mp4, t_carousel),
            media_inventory=live_snapshot.media_inventory,
            dataset_dir=DATASET_DIR,
            client=client,
            policy=BatchingPolicy.for_mode("uoca-v3.2", controlled_probe=True),
            mode="uoca-v3.2",
            controlled_probe=True,
        )
        assert res.stats.ai02a_cards_called == 3
        assert len(res.cards_by_cache_key) == 3

        # 1. Small-text 25% border strip: ad_71 carries Chhatrapati Sambhajinagar address -> FAIL
        strip_card = next(c for c in res.cards_by_cache_key.values() if c.ad_id == "ad_71")
        assert strip_card.strips_attached is True
        strip_blob = (
            " ".join(strip_card.observed_details) + " " + (strip_card.footer_or_border_text or "")
        ).lower()
        assert "sambhajinagar" in strip_blob
        assert res.verdicts_by_task_id["probe_strip_ad71_full"].state == ComplianceState.FAIL

        # 2. MP4 segment 00:03-00:04: phone / order ahead / app shot observed
        mp4_card = next(c for c in res.cards_by_cache_key.values() if c.ad_id == "ad_13")
        assert mp4_card.start_ms == 3000 and len(mp4_card.sampled_pts_ms) >= 1
        mp4_blob = " ".join(mp4_card.observed_details).lower()
        assert any(tok in mp4_blob for tok in ("phone", "order", "app", "screen"))

        # 3. Carousel ad_103: ordered slides describe tea / matcha / oolong / tiramisu
        car_card = next(c for c in res.cards_by_cache_key.values() if c.ad_id == "ad_103")
        car_blob = " ".join(car_card.observed_details).lower()
        assert len(car_card.observed_details) >= 1
        assert any(tok in car_blob for tok in ("tea", "matcha", "oolong", "tiramisu", "cup"))
    finally:
        transport.close()
        tracker.write_report(report_dir / "live_probe_3_vlm.md", 3)


class _TransientFirstCallTransport:
    """Wrap live transport to inject one retryable 429 and verify bounded retry recovery."""

    is_mock: bool = False

    def __init__(self, inner: HttpProviderTransport) -> None:
        self._inner = inner
        self.provider_name = inner.provider_name
        self.default_model = getattr(inner, "default_model", inner.config.text_model)
        self._injected = False

    def resolve_model(self, request: Any) -> str:
        return self._inner.resolve_model(request)

    def send(self, request: Any, *, timeout_sec: float = 60.0) -> Any:
        if not self._injected:
            self._injected = True
            raise TransportError("Simulated live rate-limit 429", retryable=True, status_code=429)
        return self._inner.send(request, timeout_sec=timeout_sec)


def test_live_probe_ai03_grounding_and_latency_cost(
    live_snapshot: RawDatasetSnapshot, tmp_path: Path
) -> None:
    """Probes 4 & 5: Constraint/creative grounding, H7 guard, latency, tokens, cost & retries."""
    cfg = _require_live_credentials()
    req_by_id = {
        r.case_id: r for r in (*live_snapshot.sample_requests, *live_snapshot.scored_requests)
    }
    probe_reqs = tuple(req_by_id[cid] for cid in ("case_01", "case_33", "case_50", "case_275"))

    report_dir = _probe_report_dir(tmp_path)
    tracker = UsageTracker(run_id="live_probe_e2e", mode="live_cold_cache", is_mock=False)
    transport = HttpProviderTransport(cfg)
    retry_transport = _TransientFirstCallTransport(transport)
    try:
        live_cfg = _build_probe_llm_config(
            cfg,
            cache_dir=tmp_path / "cache",
            cold_cache=True,
            max_workers=2,
        )
        client = LLMClient(live_cfg, retry_transport, usage_tracker=tracker, base_backoff_sec=0.1)
        out_csv = tmp_path / "live_probe_out.csv"
        usage_md = tmp_path / "live_probe_usage.md"
        trace_dir = tmp_path / "live_probe_traces"

        agent = CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            cold_cache=True,
            workers=2,
            trace_dir=trace_dir,
            usage_report_path=usage_md,
            llm_client=client,
            llm_config=live_cfg,
            is_mock=False,
        )
        # Unvalidated production agent must keep AI-02b gated to N=1
        assert agent.batching_policy.ai02b_max == 1

        summary = agent.run_requests(probe_reqs, out_csv)
        assert summary.is_mock is False
        assert summary.total_cases == 4
        assert summary.wall_clock_ms > 0
        assert summary.workload_counts.get(WorkloadId.AI_03.value, 0) >= 1

        usage_txt = usage_md.read_text(encoding="utf-8")
        assert "MOCK / SYNTHETIC TELEMETRY" not in usage_txt
        assert "**Total Tokens**:" in usage_txt
        assert "**Average Latency / Call**:" in usage_txt
        assert len(tracker.records) >= 4
        assert sum(r.input_tokens + r.output_tokens for r in tracker.records) > 0
        assert sum(r.estimated_cost_usd for r in tracker.records) >= Decimal("0")
        assert any(r.attempts >= 2 for r in tracker.records)
        assert all(r.input_tokens > 0 and r.latency_ms > 0 for r in tracker.records)

        with out_csv.open("r", encoding="utf-8", newline="") as handle:
            plans_by_id = {
                row["case_id"]: PlanRecord.from_csv_row(row) for row in csv.DictReader(handle)
            }
        assert set(plans_by_id.keys()) == {"case_01", "case_33", "case_50", "case_275"}

        # Semantic constraint & creative grounding checks against expected evidence
        p01 = plans_by_id["case_01"]
        assert {(a.ad_variant_id, a.scope.scope_id, a.allocation_usd) for a in p01.allocations} == {
            ("ad_12", "scope_110", Decimal("55")),
            ("ad_13", "scope_29", Decimal("110")),
        }
        assert p01.unallocated_budget_usd == Decimal("15")
        assert any(
            c.comparison_id == "ab-test_01" and c.status == "analyzed" for c in p01.comparisons
        )
        assert any(
            cr.ad_variant_id == "ad_13"
            or "00:03" in (cr.reference or "")
            or "order" in cr.proposed_change.lower()
            for cr in p01.creative_recommendations
        )

        p33 = plans_by_id["case_33"]
        assert {(a.ad_variant_id, a.scope.scope_id, a.allocation_usd) for a in p33.allocations} == {
            ("ad_85", "scope_124", Decimal("50"))
        }
        assert len(p33.creative_recommendations) >= 1
        p33_blob = " ".join(cr.proposed_change.lower() for cr in p33.creative_recommendations)
        assert any(tok in p33_blob for tok in ("free delivery", "first-order", "meesho", "ad_"))

        p50 = plans_by_id["case_50"]
        assert any(c.status == "proposed" and c.fits_budget is not None for c in p50.comparisons)

        p275 = plans_by_id["case_275"]
        assert len(p275.creative_recommendations) >= 1
        p275_blob = " ".join(cr.proposed_change.lower() for cr in p275.creative_recommendations)
        assert any(
            tok in p275_blob
            for tok in ("renault", "fleet", "van", "kangoo", "trafic", "master", "still")
        )

        # Verify H7 numerical & entity grounding passes on every emitted live plan
        for cid, plan in plans_by_id.items():
            req = req_by_id[cid]
            cons = compile_deterministic_constraints(req, _active_limits(live_snapshot, req))
            ctx = compile_case_evidence(req, live_snapshot, constraints=cons)
            led = solve_case(req, live_snapshot, constraints=cons)
            pools = extract_allowed_numeric_pools(req, ctx, led)
            campaign_ad_ids = {
                str(a["ad_id"]) for a in live_snapshot.ads if a["campaign_id"] == req.campaign_id
            }
            valid_eids = (
                {cid, req.campaign_id}
                | set(ctx.eligible_scope_ids)
                | set(ctx.ineligible_scope_ids)
                | {d.delivery_id for d in ctx.raw_deliveries}
                | {d.ad_id for d in ctx.raw_deliveries}
                | campaign_ad_ids
                | {p.source_id for p in ctx.provenance}
                | set(ctx.ab_test_records.keys())
                | {"arm_01", "arm_02"}
            )
            prose = " | ".join(
                [
                    plan.rationale,
                    *(cr.proposed_change for cr in plan.creative_recommendations),
                    *(cr.reference or "" for cr in plan.creative_recommendations),
                    *(er.detail for er in plan.evidence_refs),
                ]
            )
            assert validate_narration_numbers(prose, pools, valid_entity_ids=valid_eids).passed

        assert (
            json.loads(
                (trace_dir / "case_traces.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )["case_id"]
            == "case_01"
        )
    finally:
        transport.close()
        tracker.write_report(report_dir / "live_probe_e2e.md", len(probe_reqs))
