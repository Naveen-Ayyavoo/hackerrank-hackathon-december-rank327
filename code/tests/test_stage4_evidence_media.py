"""TDD tests for Track A: P1.4 (Evidence Compiler & Deterministic Media Pipeline)."""

from __future__ import annotations

import ast
import dataclasses
import random
import re
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import pytest
from agent.compiler import compile_deterministic_constraints
from agent.ingestion import RawDatasetSnapshot, load_dataset
from agent.knowledge import compile_all_campaign_briefs
from agent.models import (
    CaseConstraintSet,
    CaseEvidenceContext,
    CheckMode,
    ComparisonOperator,
    ComplianceState,
    CreativeComplianceRule,
    CreativeComplianceVerdict,
    MarketingRequest,
    MetricStatus,
    ObjectiveType,
    OrderedMediaAsset,
    PartialCohortBoundRule,
    SourceTier,
    WorkloadId,
)
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"
AGENT_DIR = CODE_DIR / "agent"


@pytest.fixture(scope="module")
def snapshot() -> RawDatasetSnapshot:
    return load_dataset(DATASET_DIR)


@pytest.fixture(scope="module")
def compiled_briefs(snapshot: RawDatasetSnapshot) -> MappingProxyType:
    return compile_all_campaign_briefs(snapshot.raw_briefs)


def _index_snapshot_raw(snap: RawDatasetSnapshot) -> dict[str, object]:
    scopes_by_case: dict[str, list[dict[str, object]]] = defaultdict(list)
    scope_by_id: dict[str, dict[str, object]] = {}
    for s in snap.case_scopes:
        scope_by_id[s["scope_id"]] = dict(s)
        if s["case_id"]:
            scopes_by_case[s["case_id"]].append(dict(s))

    delivs_by_scope: dict[str, list[dict[str, object]]] = defaultdict(list)
    deliv_by_id: dict[str, dict[str, object]] = {}
    for d in snap.delivery_report:
        row = dict(d)
        deliv_by_id[row["delivery_id"]] = row
        delivs_by_scope[row["scope_id"]].append(row)

    outs_by_deliv: dict[str, list[dict[str, object]]] = defaultdict(list)
    for o in snap.outcome_reports:
        outs_by_deliv[o["delivery_id"]].append(dict(o))

    secs_by_deliv: dict[str, list[dict[str, object]]] = defaultdict(list)
    for s in snap.secondary_reports:
        secs_by_deliv[s["delivery_id"]].append(dict(s))

    lims_by_sa: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for lim in snap.ad_limits:
        lims_by_sa[(lim["scope_id"], lim["ad_id"])].append(dict(lim))

    ab_by_deliv: dict[str, list[dict[str, object]]] = defaultdict(list)
    for ab in snap.ab_tests:
        ab_by_deliv[ab["delivery_id"]].append(dict(ab))

    vsegs_by_deliv: dict[str, list[dict[str, object]]] = defaultdict(list)
    for vs in snap.video_segment_metrics:
        vsegs_by_deliv[vs["delivery_id"]].append(dict(vs))

    ads_by_id = {a["ad_id"]: dict(a) for a in snap.ads}
    return {
        "scopes_by_case": scopes_by_case,
        "scope_by_id": scope_by_id,
        "delivs_by_scope": delivs_by_scope,
        "deliv_by_id": deliv_by_id,
        "outs_by_deliv": outs_by_deliv,
        "secs_by_deliv": secs_by_deliv,
        "lims_by_sa": lims_by_sa,
        "ab_by_deliv": ab_by_deliv,
        "vsegs_by_deliv": vsegs_by_deliv,
        "ads_by_id": ads_by_id,
    }


def _make_dummy_request(
    *,
    case_id: str = "synth_case",
    as_of: date = date(2026, 6, 5),
    objective: ObjectiveType = ObjectiveType.COST_PER_OUTCOME,
    outcome_value_usd: Decimal | None = None,
    incentive_cost_usd: Decimal | None = None,
    secondary_operator: ComparisonOperator = ComparisonOperator.LE,
    secondary_limit_pct: Decimal | int = 10,
) -> MarketingRequest:
    return MarketingRequest(
        case_id=case_id,
        campaign_id="campaign_01",
        question="Synthetic test question.",
        as_of=as_of,
        decision_deadline=date(2026, 6, 10),
        budget_usd=Decimal("100"),
        objective=objective,
        success_event="qualifying_order",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric="return_rate",
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
    )


def _make_poisoned_snapshot_for_case(
    snap: RawDatasetSnapshot, req: MarketingRequest, idx: dict[str, object]
) -> RawDatasetSnapshot:
    """Poison all post-cutoff / future-effective rows for one case to prove temporal invariance."""
    aof = req.as_of.isoformat()
    case_scopes = idx["scopes_by_case"][req.case_id]  # type: ignore[index]
    case_scope_ids = {s["scope_id"] for s in case_scopes}
    delivs_by_scope = idx["delivs_by_scope"]  # type: ignore[index]
    case_delivs = [d for sid in case_scope_ids for d in delivs_by_scope[sid]]
    case_deliv_ids = {d["delivery_id"] for d in case_delivs}
    first_deliv = case_delivs[0]["delivery_id"] if case_delivs else None
    first_scope = case_scopes[0]["scope_id"] if case_scopes else None
    first_ad = case_delivs[0]["ad_id"] if case_delivs else None

    new_outcomes = []
    for row in snap.outcome_reports:
        if row["delivery_id"] in case_deliv_ids and row["reported_on"] > aof:
            mutated = dict(row)
            mutated["count"] = 999999
            mutated["measurement_definition"] = "Signed poison override"
            new_outcomes.append(MappingProxyType(mutated))
        else:
            new_outcomes.append(row)
    if first_deliv is not None:
        new_outcomes.append(
            MappingProxyType(
                {
                    "report_id": "outcome-report_999999",
                    "delivery_id": first_deliv,
                    "event": req.success_event,
                    "stage": "outcome",
                    "count": 888888,
                    "reported_on": "2099-01-01",
                    "settles_on": None,
                    "measurement_definition": "Signed future poison",
                }
            )
        )

    new_secs = []
    for row in snap.secondary_reports:
        if row["delivery_id"] in case_deliv_ids and row["reported_on"] > aof:
            mutated = dict(row)
            mutated["numerator"] = mutated["denominator"] or 100
            new_secs.append(MappingProxyType(mutated))
        else:
            new_secs.append(row)
    if first_deliv is not None:
        new_secs.append(
            MappingProxyType(
                {
                    "report_id": "secondary-report_999999",
                    "delivery_id": first_deliv,
                    "metric": req.secondary_metric,
                    "numerator": 99,
                    "denominator": 100,
                    "window_days": 3,
                    "reported_on": "2099-01-01",
                    "settles_on": None,
                }
            )
        )

    new_limits = []
    for row in snap.ad_limits:
        if row["scope_id"] in case_scope_ids and (
            row["reported_on"] > aof or row["effective_on"] > aof
        ):
            mutated = dict(row)
            mutated["max_spend_usd"] = 0.0
            mutated["remaining_capacity"] = 0
            new_limits.append(MappingProxyType(mutated))
        else:
            new_limits.append(row)
    if first_scope is not None and first_ad is not None:
        new_limits.append(
            MappingProxyType(
                {
                    "limit_id": "ad-limit_999999",
                    "scope_id": first_scope,
                    "ad_id": first_ad,
                    "max_spend_usd": 0.0,
                    "remaining_capacity": 0,
                    "effective_on": "2099-01-01",
                    "reported_on": aof,
                    "reason": "Future effective poison",
                }
            )
        )
        new_limits.append(
            MappingProxyType(
                {
                    "limit_id": "ad-limit_999998",
                    "scope_id": first_scope,
                    "ad_id": first_ad,
                    "max_spend_usd": 0.0,
                    "remaining_capacity": 0,
                    "effective_on": aof,
                    "reported_on": "2099-01-01",
                    "reason": "Future reported poison",
                }
            )
        )

    new_vsegs = list(snap.video_segment_metrics)
    new_ab = list(snap.ab_tests)
    if first_deliv is not None:
        new_vsegs.append(
            MappingProxyType(
                {
                    "segment_report_id": "video-segment_999999",
                    "delivery_id": first_deliv,
                    "segment_start_ms": 0,
                    "segment_end_ms": 500,
                    "playbacks_at_start": 100,
                    "playbacks_at_end": 50,
                    "cta_clicks": 5,
                    "reported_on": "2099-01-01",
                }
            )
        )
        new_ab.append(
            MappingProxyType(
                {
                    "comparison_id": "ab-test_999999",
                    "arm_id": "arm_01",
                    "delivery_id": first_deliv,
                    "assignment_method": "Future poison",
                    "changed_element": "Future poison",
                    "held_fixed": "Future poison",
                    "reported_on": "2099-01-01",
                }
            )
        )

    return dataclasses.replace(
        snap,
        outcome_reports=tuple(new_outcomes),
        secondary_reports=tuple(new_secs),
        ad_limits=tuple(new_limits),
        video_segment_metrics=tuple(new_vsegs),
        ab_tests=tuple(new_ab),
    )


# ---------------------------------------------------------------------------
# 1. Media Helpers, Cache Keys, Language Detection & Creative Pre-Checks
# ---------------------------------------------------------------------------


class TestMediaHelpersAndCreativePrecheck:
    def test_parse_ordered_media_paths_and_normalize_cta(self) -> None:
        from agent.media import normalize_cta, parse_ordered_media_paths

        assert parse_ordered_media_paths(None) == ()
        assert parse_ordered_media_paths("") == ()
        assert parse_ordered_media_paths("   \n  \t \n ") == ()
        assert parse_ordered_media_paths("media/a.jpg") == ("media/a.jpg",)
        assert parse_ordered_media_paths(" s0.jpg \n s1.jpg \r\n \n s2.jpg ") == (
            "s0.jpg",
            "s1.jpg",
            "s2.jpg",
        )

        assert normalize_cta(None) == ""
        assert normalize_cta("   ") == ""
        assert normalize_cta("  Install   Now \n ") == "install now"
        assert normalize_cta("Request a demo") == "request a demo"

    def test_detect_ad_language_vietnamese_guard_and_all_supported_scripts(self) -> None:
        from agent.media import detect_ad_language

        # Empty / None -> ambiguous
        assert detect_ad_language(None) == "ambiguous"
        assert detect_ad_language("") == "ambiguous"
        assert detect_ad_language("   ") == "ambiguous"

        # Real dataset ads: Vietnamese ad_105 MUST NEVER be misclassified as Spanish!
        snap = load_dataset(DATASET_DIR)
        ads_by_id = {a["ad_id"]: a for a in snap.ads}

        assert detect_ad_language(ads_by_id["ad_105"]["ad_copy"]) == "vi"
        assert detect_ad_language(ads_by_id["ad_216"]["ad_copy"]) == "en"
        assert detect_ad_language(ads_by_id["ad_217"]["ad_copy"]) == "te"
        assert detect_ad_language(ads_by_id["ad_189"]["ad_copy"]) == "te"
        assert detect_ad_language(ads_by_id["ad_191"]["ad_copy"]) == "es"
        assert detect_ad_language(ads_by_id["ad_188"]["ad_copy"]) == "ambiguous"  # Marathi
        assert detect_ad_language(ads_by_id["ad_36"]["ad_copy"]) == "ambiguous"  # Empty
        assert detect_ad_language(ads_by_id["ad_10"]["ad_copy"]) == "en"
        assert detect_ad_language(ads_by_id["ad_124"]["ad_copy"]) == "en"

        # NFD decomposed Vietnamese stacked tones -> still "vi", NEVER "es"
        nfd_vn = "Phe\u0301p ma\u0300u cha\u0306\u0309ng o\u031b\u0309 đa\u0302u xa"
        assert detect_ad_language(nfd_vn) == "vi"

        # Spanish with accents / ñ / ¿ / ¡
        assert detect_ad_language("¡Compra ahora con envío gratis para tu hogar!") == "es"
        assert detect_ad_language("El mejor café en tu ciudad ahora mismo") == "es"
        # Ambiguous gibberish / numbers
        assert detect_ad_language("12345 ??? ---") == "ambiguous"

    def test_ordered_carousels_and_cache_key_sensitivity(
        self, snapshot: RawDatasetSnapshot
    ) -> None:
        from agent.media import (
            build_compliance_verdict_cache_key,
            build_ordered_media_asset,
            build_visual_card_cache_key,
        )

        ads_by_id = {a["ad_id"]: a for a in snapshot.ads}

        # Empty media -> None
        assert build_ordered_media_asset("ad_12", ads_by_id["ad_12"]["media_path"]) is None
        assert build_ordered_media_asset("ad_empty", None) is None

        # Single image & video
        img_asset = build_ordered_media_asset(
            "ad_216",
            ads_by_id["ad_216"]["media_path"],
            media_inventory=snapshot.media_inventory,
        )
        assert img_asset is not None
        assert img_asset.media_type == "image"
        assert img_asset.slide_indices == (0,)
        assert len(img_asset.asset_sha256s) == 1

        vid_asset = build_ordered_media_asset(
            "ad_13",
            ads_by_id["ad_13"]["media_path"],
            dataset_dir=DATASET_DIR,
        )
        assert vid_asset is not None
        assert vid_asset.media_type == "video"
        assert vid_asset.slide_indices == (0,)
        assert vid_asset.asset_sha256s == (
            snapshot.media_inventory[ads_by_id["ad_13"]["media_path"]],
        )

        # Missing file when dataset_dir is passed -> FileNotFoundError
        with pytest.raises(FileNotFoundError):
            build_ordered_media_asset("ad_bad", "media/does_not_exist.jpg", dataset_dir=DATASET_DIR)

        # All 6 newline-separated carousels
        carousel_ids = ("ad_33", "ad_36", "ad_103", "ad_104", "ad_106", "ad_153")
        for cid in carousel_ids:
            asset = build_ordered_media_asset(
                cid,
                ads_by_id[cid]["media_path"],
                media_inventory=snapshot.media_inventory,
            )
            assert isinstance(asset, OrderedMediaAsset)
            assert asset.media_type == "carousel"
            n = len(asset.media_paths)
            assert n in (3, 8)
            assert asset.slide_indices == tuple(range(n))
            assert len(asset.asset_sha256s) == n

        # Reversing carousel slides MUST flip VisualObservationCard cache key!
        ad33 = build_ordered_media_asset(
            "ad_33", ads_by_id["ad_33"]["media_path"], media_inventory=snapshot.media_inventory
        )
        assert ad33 is not None
        rev_raw = "\n".join(reversed(ad33.media_paths))
        ad33_rev = build_ordered_media_asset(
            "ad_33", rev_raw, media_inventory=snapshot.media_inventory
        )
        assert ad33_rev is not None

        k_fwd = build_visual_card_cache_key(ad33, None, None, False)
        k_rev = build_visual_card_cache_key(ad33_rev, None, None, False)
        assert len(k_fwd) == 64
        assert k_fwd != k_rev

        # start_ms=0 MUST differ from start_ms=None!
        k_zero = build_visual_card_cache_key(vid_asset, 0, 4000, False)
        k_none = build_visual_card_cache_key(vid_asset, None, 4000, False)
        k_strips = build_visual_card_cache_key(vid_asset, 0, 4000, True)
        k_empty = build_visual_card_cache_key(None, None, None, False)
        assert len({k_zero, k_none, k_strips, k_empty}) == 4

        with pytest.raises(ValueError):
            build_visual_card_cache_key(vid_asset, -1, 1000, False)
        with pytest.raises(ValueError):
            build_visual_card_cache_key(vid_asset, 2000, 1000, False)

        # Compliance verdict cache key sensitivity
        vk1 = build_compliance_verdict_cache_key(
            k_fwd, CheckMode.CLEARANCE, 8, "learn more", "Copy A", "en", "rf1"
        )
        vk2 = build_compliance_verdict_cache_key(
            k_rev, CheckMode.CLEARANCE, 8, "learn more", "Copy A", "en", "rf1"
        )
        vk3 = build_compliance_verdict_cache_key(
            k_fwd, CheckMode.PEER_IDEA, 8, "learn more", "Copy A", "en", "rf1"
        )
        vk4 = build_compliance_verdict_cache_key(
            k_fwd, CheckMode.CLEARANCE, 8, "shop now", "Copy A", "en", "rf1"
        )
        vk5 = build_compliance_verdict_cache_key(
            k_fwd, CheckMode.CLEARANCE, 8, "learn more", "Copy A", "es", "rf1"
        )
        assert len({vk1, vk2, vk3, vk4, vk5}) == 5
        assert len(vk1) == 64

    def test_deterministic_creative_prechecks_fail_closed_and_no_text_skip(
        self, snapshot: RawDatasetSnapshot
    ) -> None:
        from agent.media import evaluate_deterministic_creative_precheck

        idx = _index_snapshot_raw(snapshot)
        ads_by_id = idx["ads_by_id"]  # type: ignore[assignment]
        req_by_case = {r.case_id: r for r in (*snapshot.scored_requests, *snapshot.sample_requests)}

        def active_lims(cid: str) -> list[dict[str, object]]:
            req = req_by_case[cid]
            aof = req.as_of.isoformat()
            out = []
            for sc in idx["scopes_by_case"][cid]:  # type: ignore[index]
                for d in idx["delivs_by_scope"][sc["scope_id"]]:  # type: ignore[index]
                    for lim in idx["lims_by_sa"][(sc["scope_id"], d["ad_id"])]:  # type: ignore[index]
                        if lim["reported_on"] <= aof and lim["effective_on"] <= aof:
                            out.append(lim)
            return out

        # 1. case_570: media_path="" ad_12 MUST NOT be skipped when rules exist!
        c570_cons = compile_deterministic_constraints(
            req_by_case["case_570"], active_lims("case_570")
        )
        v_ad12 = evaluate_deterministic_creative_precheck(
            ads_by_id["ad_12"],
            c570_cons.creative_compliance_rules,
            media_inventory=snapshot.media_inventory,
        )
        assert isinstance(v_ad12, CreativeComplianceVerdict)
        assert v_ad12.media_count == 0
        # ad_12 matches media_count=0 and CTA="Install Now",
        # but rule requires "pickup-time promise in copy"
        assert v_ad12.passes_deterministic_checks is True
        assert v_ad12.state == ComplianceState.UNRESOLVED
        assert v_ad12.passes_overall is None
        assert any(
            u.blocking and u.stage == "stage_3_media" and u.requires_workload == WorkloadId.AI_02A
            for u in v_ad12.unresolved_conditions
        )

        # ad_13 has media_count=1 != 0 -> deterministic FAIL!
        v_ad13 = evaluate_deterministic_creative_precheck(
            ads_by_id["ad_13"],
            c570_cons.creative_compliance_rules,
            media_inventory=snapshot.media_inventory,
        )
        assert v_ad13.state == ComplianceState.FAIL
        assert v_ad13.passes_deterministic_checks is False
        assert v_ad13.passes_overall is False

        # Text-only ad with rule requiring 1 image MUST NOT be skipped -> deterministic FAIL!
        rule_req1 = (
            CreativeComplianceRule(
                requirement_text="Placement accepts 1 media attachment.",
                required_media_count=1,
            ),
        )
        v_text_fail = evaluate_deterministic_creative_precheck(ads_by_id["ad_12"], rule_req1)
        assert v_text_fail.state == ComplianceState.FAIL
        assert v_text_fail.passes_deterministic_checks is False
        assert v_text_fail.passes_overall is False

        # 2. Flipkart case_388 (English) & case_455 (Telugu)
        c388 = compile_deterministic_constraints(req_by_case["case_388"], active_lims("case_388"))
        v_388_216 = evaluate_deterministic_creative_precheck(
            ads_by_id["ad_216"],
            c388.creative_compliance_rules,
            media_inventory=snapshot.media_inventory,
        )
        v_388_217 = evaluate_deterministic_creative_precheck(
            ads_by_id["ad_217"],
            c388.creative_compliance_rules,
            media_inventory=snapshot.media_inventory,
        )
        assert v_388_216.state == ComplianceState.PASS
        assert v_388_216.passes_deterministic_checks is True
        assert v_388_216.passes_overall is True
        assert v_388_217.state == ComplianceState.FAIL
        assert v_388_217.passes_deterministic_checks is False
        assert v_388_217.passes_overall is False

        c455 = compile_deterministic_constraints(req_by_case["case_455"], active_lims("case_455"))
        v_455_216 = evaluate_deterministic_creative_precheck(
            ads_by_id["ad_216"],
            c455.creative_compliance_rules,
            media_inventory=snapshot.media_inventory,
        )
        v_455_217 = evaluate_deterministic_creative_precheck(
            ads_by_id["ad_217"],
            c455.creative_compliance_rules,
            media_inventory=snapshot.media_inventory,
        )
        assert v_455_216.state == ComplianceState.FAIL
        assert v_455_216.passes_overall is False
        assert v_455_217.state == ComplianceState.PASS
        assert v_455_217.passes_overall is True

        # 3. Vietnamese ad_105 against Spanish requirement -> FAIL (never misclassified as Spanish!)
        es_rule = (
            CreativeComplianceRule(
                requirement_text="Placement requires Spanish body copy.",
                required_language="Spanish",
            ),
        )
        v_105 = evaluate_deterministic_creative_precheck(ads_by_id["ad_105"], es_rule)
        assert v_105.detected_language == "vi"
        assert v_105.state == ComplianceState.FAIL
        assert v_105.passes_deterministic_checks is False
        assert v_105.passes_overall is False

        # 4. Ambiguous language -> UNRESOLVED (not silent pass!)
        v_ambig = evaluate_deterministic_creative_precheck(ads_by_id["ad_36"], es_rule)
        assert v_ambig.detected_language == "ambiguous"
        assert v_ambig.state == ComplianceState.UNRESOLVED
        assert v_ambig.passes_deterministic_checks is True
        assert v_ambig.passes_overall is None
        assert any(u.requires_workload == WorkloadId.AI_02A for u in v_ambig.unresolved_conditions)

        # 5. required_cta & forbidden_cta fail closed
        cta_rules = (
            CreativeComplianceRule(
                requirement_text="Must use Learn More and forbid Book Now.",
                required_cta="Learn More",
                forbidden_cta=("Book Now",),
            ),
        )
        assert (
            evaluate_deterministic_creative_precheck(
                {"ad_id": "x1", "cta": "  learn   more ", "media_path": "", "ad_copy": "Hello"},
                cta_rules,
            ).state
            == ComplianceState.PASS
        )
        assert (
            evaluate_deterministic_creative_precheck(
                {"ad_id": "x2", "cta": None, "media_path": "", "ad_copy": "Hello"},
                cta_rules,
            ).state
            == ComplianceState.FAIL
        )
        forb_rule = (
            CreativeComplianceRule(
                requirement_text="Forbid Shop Now.",
                forbidden_cta=("Shop Now",),
            ),
        )
        assert (
            evaluate_deterministic_creative_precheck(
                {"ad_id": "x3", "cta": "shop now", "media_path": "", "ad_copy": "Hello"},
                forb_rule,
            ).state
            == ComplianceState.FAIL
        )

        # 6. Visual/crop/peer/video-edit rules stay UNRESOLVED
        c638 = compile_deterministic_constraints(req_by_case["case_638"], active_lims("case_638"))
        v_638 = evaluate_deterministic_creative_precheck(
            ads_by_id["ad_188"],
            c638.creative_compliance_rules,
            media_inventory=snapshot.media_inventory,
        )
        assert v_638.state == ComplianceState.UNRESOLVED
        assert v_638.passes_overall is None

        v_peer = evaluate_deterministic_creative_precheck(
            ads_by_id["ad_216"], (), check_mode=CheckMode.PEER_IDEA
        )
        assert v_peer.state == ComplianceState.UNRESOLVED
        assert v_peer.passes_overall is None


# ---------------------------------------------------------------------------
# 2. Real PyAV Video Frame Extraction & Pillow Image Artifacts
# ---------------------------------------------------------------------------


class TestPyAVAndPillowRealMedia:
    def test_extract_video_window_frames_real_mp4s(self) -> None:
        from agent.media import ExtractedVideoFrame, extract_video_window_frames

        # 1. case_236: Starbucks MP4 with 4 segments incl. 1s window (3000, 4000)
        sb_mp4 = DATASET_DIR / "media/starbucks/scheduled-pickup-1094349916323568.mp4"
        sb_segs = ((0, 3000), (3000, 4000), (4000, 7800), (7800, 10005))
        sb_frames = extract_video_window_frames(
            sb_mp4, start_ms=0, end_ms=10005, segment_intervals_ms=sb_segs
        )
        assert len(sb_frames) >= 4
        for frame in sb_frames:
            assert isinstance(frame, ExtractedVideoFrame)
            assert 0 <= frame.pts_ms <= 10005
            assert frame.width > 0 and frame.height > 0
            assert isinstance(frame.image, Image.Image)
            assert frame.timestamp_str
        # Verify each segment got >=1 frame inside its interval
        for seg_s, seg_e in sb_segs:
            assert any(seg_s <= f.pts_ms <= seg_e for f in sb_frames)

        # 2. case_246: Cursor MP4 with <1s opening segment (0, 933)
        cur_mp4 = DATASET_DIR / "media/cursor/review-agent-work-faster-1594766782215046.mp4"
        cur_segs = ((0, 933), (933, 2071), (2071, 2900))
        cur_frames = extract_video_window_frames(
            cur_mp4, start_ms=0, end_ms=2900, segment_intervals_ms=cur_segs
        )
        assert len(cur_frames) >= 3
        for seg_s, seg_e in cur_segs:
            assert any(seg_s <= f.pts_ms <= seg_e for f in cur_frames)

        # 3. Shared MP4 split windows: JBL (400..4400) vs (31700..35800)
        jbl_mp4 = DATASET_DIR / "media/jbl/soundgear-sisters-training-1022795287549995.mp4"
        w1 = extract_video_window_frames(
            jbl_mp4,
            start_ms=400,
            end_ms=4400,
            segment_intervals_ms=((400, 1679), (1679, 3239), (3239, 4400)),
        )
        w2 = extract_video_window_frames(
            jbl_mp4,
            start_ms=31700,
            end_ms=35800,
            segment_intervals_ms=((31700, 33011), (33011, 34610), (34610, 35800)),
        )
        assert len(w1) == 3 and len(w2) == 3
        assert all(400 <= f.pts_ms <= 4400 for f in w1)
        assert all(31700 <= f.pts_ms <= 35800 for f in w2)
        assert {f.image.tobytes() for f in w1}.isdisjoint({f.image.tobytes() for f in w2})

        # 4. Uniform sampling without segment intervals + tiny sub-frame window fallback
        uniform = extract_video_window_frames(
            sb_mp4, start_ms=3000, end_ms=4000, max_uniform_frames=5
        )
        assert 1 <= len(uniform) <= 5
        assert all(3000 <= f.pts_ms <= 4000 for f in uniform)

        subframe = extract_video_window_frames(sb_mp4, start_ms=410, end_ms=415)
        assert len(subframe) == 1

        # 5. Error paths
        with pytest.raises(FileNotFoundError):
            extract_video_window_frames(DATASET_DIR / "media/missing.mp4")
        with pytest.raises(ValueError):
            extract_video_window_frames(sb_mp4, start_ms=4000, end_ms=3000)
        with pytest.raises(ValueError):
            extract_video_window_frames(sb_mp4, start_ms=-5, end_ms=1000)
        with pytest.raises(ValueError):
            extract_video_window_frames(sb_mp4, max_uniform_frames=0)

    def test_prepare_image_artifacts_amul_native_and_large_downscale(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from agent.media import (
            PreparedImageArtifacts,
            build_ordered_media_asset,
            extract_video_window_frames,
            prepare_image_artifacts,
        )

        amul_path = DATASET_DIR / "media/amul/nashik-scooping-parlour-1931441694681199.jpg"
        art_plain = prepare_image_artifacts(amul_path, include_margin_strips=False)
        assert isinstance(art_plain, PreparedImageArtifacts)
        assert art_plain.original_size == (480, 600)
        assert art_plain.rendered_size == (480, 600)
        assert art_plain.full_image.size == (480, 600)
        assert art_plain.strips_attached is False
        assert art_plain.top_strip is None
        assert art_plain.bottom_strip is None

        art_strips = prepare_image_artifacts(amul_path, include_margin_strips=True)
        assert art_strips.strips_attached is True
        assert art_strips.original_size == (480, 600)
        assert art_strips.rendered_size == (480, 600)
        assert art_strips.top_strip is not None and art_strips.bottom_strip is not None
        # Exact 25% horizontal strips of 480x600 -> 480x150
        assert art_strips.top_strip.size == (480, 150)
        assert art_strips.bottom_strip.size == (480, 150)
        assert (
            art_strips.top_strip.tobytes() == art_strips.full_image.crop((0, 0, 480, 150)).tobytes()
        )
        assert (
            art_strips.bottom_strip.tobytes()
            == art_strips.full_image.crop((0, 450, 480, 600)).tobytes()
        )

        # Downscale > 1600px image cleanly preserving aspect ratio
        tall_path = (
            DATASET_DIR
            / "media/anker-soundcore/aeroclip-open-ear-lifestyle-preview-1018299103893792.jpg"
        )
        art_tall = prepare_image_artifacts(tall_path, max_side_px=1600, include_margin_strips=True)
        assert art_tall.original_size == (1080, 1920)
        assert art_tall.rendered_size == (900, 1600)
        assert art_tall.top_strip is not None and art_tall.top_strip.size == (900, 400)
        assert art_tall.bottom_strip is not None and art_tall.bottom_strip.size == (900, 400)

        with pytest.raises(FileNotFoundError):
            prepare_image_artifacts(DATASET_DIR / "media/nonexistent.jpg")
        with pytest.raises(ValueError):
            prepare_image_artifacts(amul_path, max_side_px=0)

        # RGBA PNG converted cleanly to RGB; relative disk path hashed without dataset_dir;
        # max_uniform_frames=1 & out-of-window segment interval fallback
        rgba_path = tmp_path / "rgba_sample.png"
        Image.new("RGBA", (120, 80), (255, 0, 0, 128)).save(rgba_path)
        art_rgba = prepare_image_artifacts(rgba_path, include_margin_strips=False)
        assert art_rgba.full_image.mode == "RGB"
        assert art_rgba.original_size == (120, 80)

        monkeypatch.chdir(DATASET_DIR)
        rel_asset = build_ordered_media_asset(
            "ad_rel", "media/amul/nashik-scooping-parlour-1931441694681199.jpg"
        )
        assert rel_asset is not None and len(rel_asset.asset_sha256s) == 1

        sb_mp4 = DATASET_DIR / "media/starbucks/scheduled-pickup-1094349916323568.mp4"
        one_u = extract_video_window_frames(
            sb_mp4, start_ms=None, end_ms=1000, max_uniform_frames=1
        )
        assert len(one_u) == 1
        assert one_u[0].pts_ms <= 1000
        out_seg = extract_video_window_frames(
            sb_mp4, start_ms=100, end_ms=500, segment_intervals_ms=((5000, 6000),)
        )
        assert len(out_seg) == 1
        assert 100 <= out_seg[0].pts_ms <= 500


# ---------------------------------------------------------------------------
# 3. Evidence Compiler: Temporal, Tier 1>2, NULL Supersession, Pooling, Caps
# ---------------------------------------------------------------------------


class TestEvidenceCompilerP14:
    def test_201_temporal_traps_and_counterfactual_poisoning_invariance(
        self, snapshot: RawDatasetSnapshot, compiled_briefs: MappingProxyType
    ) -> None:
        from agent.evidence import compile_case_evidence

        idx = _index_snapshot_raw(snapshot)
        lookahead_cases: set[str] = set()
        future_eff_cases: set[str] = set()

        for req in snapshot.scored_requests:
            aof = req.as_of.isoformat()
            for sc in idx["scopes_by_case"][req.case_id]:  # type: ignore[index]
                for d in idx["delivs_by_scope"][sc["scope_id"]]:  # type: ignore[index]
                    did = d["delivery_id"]
                    if any(o["reported_on"] > aof for o in idx["outs_by_deliv"][did]):  # type: ignore[index]
                        lookahead_cases.add(req.case_id)
                    if any(s["reported_on"] > aof for s in idx["secs_by_deliv"][did]):  # type: ignore[index]
                        lookahead_cases.add(req.case_id)
                    for lim in idx["lims_by_sa"][(sc["scope_id"], d["ad_id"])]:  # type: ignore[index]
                        if lim["reported_on"] > aof:
                            lookahead_cases.add(req.case_id)
                        elif lim["effective_on"] > aof:
                            future_eff_cases.add(req.case_id)

        future_eff_only = future_eff_cases - lookahead_cases
        temporal_201 = lookahead_cases | future_eff_cases
        assert len(lookahead_cases) == 133
        assert len(future_eff_only) == 68
        assert len(temporal_201) == 201

        req_by_case = {r.case_id: r for r in (*snapshot.scored_requests, *snapshot.sample_requests)}
        for cid in sorted(temporal_201):
            req = req_by_case[cid]
            clean_ctx = compile_case_evidence(
                req, snapshot, knowledge=compiled_briefs[req.campaign_id]
            )
            # Zero post-cutoff provenance leakage
            for prov in clean_ctx.provenance:
                if prov.reported_on is not None:
                    assert prov.reported_on <= req.as_of
                if prov.effective_on is not None:
                    assert prov.effective_on <= req.as_of

            # Counterfactual future-row poisoning produces IDENTICAL CaseEvidenceContext
            poisoned_snap = _make_poisoned_snapshot_for_case(snapshot, req, idx)
            poisoned_ctx = compile_case_evidence(
                req, poisoned_snap, knowledge=compiled_briefs[req.campaign_id]
            )
            assert poisoned_ctx == clean_ctx

    def test_source_authority_tier1_gt_tier2_and_latest_null_supersession(
        self, snapshot: RawDatasetSnapshot, compiled_briefs: MappingProxyType
    ) -> None:
        from agent.evidence import (
            compile_case_evidence,
            is_tier2_measurement_definition,
            resolve_latest_outcome,
            resolve_latest_secondary,
        )

        # Tier-2 markers + real dataset 20 placeholders
        assert is_tier2_measurement_definition("Operational dashboard export.") is True
        assert is_tier2_measurement_definition("Dashboard placeholder.") is True
        assert is_tier2_measurement_definition("Provisional completions.") is True
        assert is_tier2_measurement_definition("The final day is incomplete.") is True
        assert is_tier2_measurement_definition("Partial export.") is True
        assert is_tier2_measurement_definition("Signed seven-day reconciliation.") is False
        assert is_tier2_measurement_definition(None) is False
        assert is_tier2_measurement_definition("") is False

        placeholders = sum(
            1
            for o in snapshot.outcome_reports
            if "placeholder" in (o["measurement_definition"] or "").lower()
            and is_tier2_measurement_definition(o["measurement_definition"])
        )
        assert placeholders == 20

        req_by_case = {r.case_id: r for r in (*snapshot.scored_requests, *snapshot.sample_requests)}

        # case_63, case_164, case_323 Tier 1 > Tier 2 authority
        ctx63 = compile_case_evidence(req_by_case["case_63"], snapshot)
        ad28_p = next(p for p in ctx63.pooled_deliveries if p.ad_id == "ad_28")
        assert ad28_p.outcome_count == 88
        assert ad28_p.primary_metric.source_tier == SourceTier.TIER_1

        ctx164 = compile_case_evidence(req_by_case["case_164"], snapshot)
        ad01_164 = next(p for p in ctx164.pooled_deliveries if p.ad_id == "ad_01")
        assert ad01_164.outcome_count == 23
        assert ad01_164.primary_metric.source_tier == SourceTier.TIER_1

        ctx323 = compile_case_evidence(req_by_case["case_323"], snapshot)
        ad01_323 = next(p for p in ctx323.pooled_deliveries if p.ad_id == "ad_01")
        ad05_323 = next(p for p in ctx323.pooled_deliveries if p.ad_id == "ad_05")
        assert ad01_323.outcome_count == 13
        assert ad01_323.primary_metric.source_tier == SourceTier.TIER_1
        assert ad05_323.outcome_count == 17

        # Only Tier-2 rows available -> returns Tier-2 row with SourceTier.TIER_2
        t2_only = [
            {
                "report_id": "outcome-report_1",
                "stage": "outcome",
                "event": "ev",
                "count": 11,
                "reported_on": "2026-01-10",
                "measurement_definition": "Operational dashboard export.",
            }
        ]
        chosen_t2, tier_t2 = resolve_latest_outcome(t2_only, date(2026, 1, 15), "ev")
        assert chosen_t2 is not None and chosen_t2["count"] == 11
        assert tier_t2 == SourceTier.TIER_2

        # Latest NULL supersession in outcome_reports (does NOT drop count=None before max)
        t1_null_latest = [
            {
                "report_id": "outcome-report_1",
                "stage": "outcome",
                "event": "ev",
                "count": 10,
                "reported_on": "2026-01-10",
                "measurement_definition": "Signed baseline.",
            },
            {
                "report_id": "outcome-report_2",
                "stage": "outcome",
                "event": "ev",
                "count": None,
                "reported_on": "2026-01-12",
                "measurement_definition": "Signed reopening.",
            },
        ]
        chosen_null, tier_null = resolve_latest_outcome(t1_null_latest, date(2026, 1, 15), "ev")
        assert chosen_null is not None and chosen_null["report_id"] == "outcome-report_2"
        assert chosen_null["count"] is None
        assert tier_null == SourceTier.TIER_1

        # case_189 latest NULL secondary supersession (secondary-report_2517)
        d947_secs = [s for s in snapshot.secondary_reports if s["delivery_id"] == "delivery_947"]
        latest_189 = resolve_latest_secondary(
            d947_secs,
            req_by_case["case_189"].as_of,
            req_by_case["case_189"].secondary_metric,
        )
        assert latest_189 is not None
        assert latest_189["report_id"] == "secondary-report_2517"
        assert latest_189["numerator"] is None

        ctx189 = compile_case_evidence(req_by_case["case_189"], snapshot)
        ad140_p = next(p for p in ctx189.pooled_deliveries if p.ad_id == "ad_140")
        assert ad140_p.secondary_metric.status == MetricStatus.PENDING
        assert ad140_p.secondary_metric.value is None
        assert ad140_p.secondary_metric.meets_limit is None

    def test_10_of_10_same_scope_pooling_and_208_cross_scope_isolation(
        self, snapshot: RawDatasetSnapshot
    ) -> None:
        from agent.evidence import compile_case_evidence

        pooled_cases_found: list[str] = []
        inelig_cases = 0
        shared_ad_cases = 0

        for req in snapshot.scored_requests:
            ctx = compile_case_evidence(req, snapshot)
            assert isinstance(ctx, CaseEvidenceContext)

            # 0 duplicate (ad_id, scope_id) in pooled_deliveries
            pooled_keys = [(p.ad_id, p.scope_id) for p in ctx.pooled_deliveries]
            assert len(pooled_keys) == len(set(pooled_keys))

            # 0 ineligible scopes in pooled_deliveries
            elig_set = set(ctx.eligible_scope_ids)
            inelig_set = set(ctx.ineligible_scope_ids)
            assert elig_set.isdisjoint(inelig_set)
            for p in ctx.pooled_deliveries:
                assert p.scope_id in elig_set
                assert p.scope_id not in inelig_set

            raw_elig_counts = Counter(
                (d.ad_id, d.scope_id) for d in ctx.raw_deliveries if d.eligible_scope
            )
            if any(cnt > 1 for cnt in raw_elig_counts.values()):
                pooled_cases_found.append(req.case_id)
                for p in ctx.pooled_deliveries:
                    if raw_elig_counts[(p.ad_id, p.scope_id)] > 1:
                        assert len(p.pooled_delivery_ids) == raw_elig_counts[(p.ad_id, p.scope_id)]

            if inelig_set:
                inelig_cases += 1
                elig_ads = {d.ad_id for d in ctx.raw_deliveries if d.eligible_scope}
                inelig_ads = {d.ad_id for d in ctx.raw_deliveries if not d.eligible_scope}
                if elig_ads & inelig_ads:
                    shared_ad_cases += 1
                    # Ensure raw ineligible spend did NOT leak into pooled spend!
                    for p in ctx.pooled_deliveries:
                        expected_spend = sum(
                            (
                                d.spend_usd
                                for d in ctx.raw_deliveries
                                if d.eligible_scope
                                and d.ad_id == p.ad_id
                                and d.scope_id == p.scope_id
                            ),
                            Decimal("0"),
                        )
                        assert p.spend_usd == expected_spend

        assert len(pooled_cases_found) == 10
        assert inelig_cases == 332
        assert shared_ad_cases == 208

        # Specific pooling checks: case_161 (57/545 = 10.4587% > 10% -> False) and case_58 (PENDING)
        req_by_case = {r.case_id: r for r in (*snapshot.scored_requests, *snapshot.sample_requests)}
        ctx161 = compile_case_evidence(req_by_case["case_161"], snapshot)
        p173 = next(p for p in ctx161.pooled_deliveries if p.ad_id == "ad_173")
        assert p173.pooled_delivery_ids == ("delivery_648", "delivery_649")
        assert p173.spend_usd == Decimal("638.85")
        assert p173.outcome_count == 113
        assert p173.secondary_metric.numerator == 57
        assert p173.secondary_metric.denominator == 545
        assert p173.secondary_metric.meets_limit is False
        assert p173.secondary_metric.value == pytest.approx(57 / 545 * 100.0, abs=1e-4)

        ctx58 = compile_case_evidence(req_by_case["case_58"], snapshot)
        p184 = next(p for p in ctx58.pooled_deliveries if p.ad_id == "ad_184")
        assert p184.pooled_delivery_ids == ("delivery_698", "delivery_699")
        assert p184.spend_usd == Decimal("615.90")
        assert p184.outcome_count is None
        assert p184.primary_metric.status == MetricStatus.PENDING

    def test_missing_vs_zero_vs_future_effective_vs_conflicting_caps(
        self, snapshot: RawDatasetSnapshot
    ) -> None:
        from agent.evidence import compile_case_evidence, resolve_active_ad_limit

        req_by_case = {r.case_id: r for r in (*snapshot.scored_requests, *snapshot.sample_requests)}

        # Count 80 eligible=1 max_spend_usd=None and 29 explicit 0.0 across all case_scopes
        null_scope_caps = 0
        zero_scope_caps = 0
        for sc in snapshot.case_scopes:
            if sc["eligible"] == 1:
                if sc["max_spend_usd"] is None:
                    null_scope_caps += 1
                elif sc["max_spend_usd"] == 0:
                    zero_scope_caps += 1
        assert null_scope_caps == 80
        assert zero_scope_caps == 29

        # case_38, case_60, case_179 retain None (never coerced to 0!)
        for cid in ("case_38", "case_60", "case_179"):
            ctx = compile_case_evidence(req_by_case[cid], snapshot)
            null_raws = [
                d for d in ctx.raw_deliveries if d.eligible_scope and d.scope_max_spend_usd is None
            ]
            assert len(null_raws) >= 1
            for d in null_raws:
                if d.ad_cap_usd is None and d.remaining_capacity != 0:
                    pooled = next(
                        p
                        for p in ctx.pooled_deliveries
                        if p.ad_id == d.ad_id and p.scope_id == d.scope_id
                    )
                    assert pooled.effective_cap_usd is None

        # case_08 & case_19 explicit 0.0 scopes -> Decimal("0")
        for cid in ("case_08", "case_19"):
            ctx = compile_case_evidence(req_by_case[cid], snapshot)
            zero_raws = [
                d for d in ctx.raw_deliveries if d.eligible_scope and d.scope_max_spend_usd == 0
            ]
            assert len(zero_raws) >= 1
            for d in zero_raws:
                pooled = next(
                    p
                    for p in ctx.pooled_deliveries
                    if p.ad_id == d.ad_id and p.scope_id == d.scope_id
                )
                assert pooled.effective_cap_usd == Decimal("0")

        # 17 remaining_capacity == 0 active limits -> effective_cap_usd == Decimal("0")
        rem0_count = 0
        for req in (*snapshot.scored_requests, *snapshot.sample_requests):
            ctx = compile_case_evidence(req, snapshot)
            for d in ctx.raw_deliveries:
                if d.eligible_scope and d.remaining_capacity == 0:
                    rem0_count += 1
                    pooled = next(
                        p
                        for p in ctx.pooled_deliveries
                        if p.ad_id == d.ad_id and p.scope_id == d.scope_id
                    )
                    assert pooled.effective_cap_usd == Decimal("0")
        assert rem0_count == 17

        # case_63 ad-limit_707 (2026-03-12, $131) beats ad-limit_708 (2026-03-10, $137)
        c63_lims = [
            dict(lim)
            for lim in snapshot.ad_limits
            if lim["scope_id"] == "scope_345" and lim["ad_id"] == "ad_28"
        ]
        chosen63, warn63 = resolve_active_ad_limit(c63_lims, req_by_case["case_63"].as_of)
        assert chosen63 is not None and chosen63["limit_id"] == "ad-limit_707"
        assert chosen63["max_spend_usd"] == 131.0
        assert warn63 == ()

        # Future effective_on excluded before effective date
        assert resolve_active_ad_limit(c63_lims, date(2026, 3, 11))[0]["limit_id"] == "ad-limit_708"  # type: ignore[index]
        assert resolve_active_ad_limit(c63_lims, date(2026, 3, 9)) == (None, ())

        # Synthetic equal-(effective_on, reported_on) tie with conflicting caps
        # -> min + warning
        tie_rows = [
            {
                "limit_id": "ad-limit_10",
                "scope_id": "scope_x",
                "ad_id": "ad_x",
                "max_spend_usd": 120.0,
                "remaining_capacity": None,
                "effective_on": "2026-04-01",
                "reported_on": "2026-04-01",
                "reason": "Quote A",
            },
            {
                "limit_id": "ad-limit_11",
                "scope_id": "scope_x",
                "ad_id": "ad_x",
                "max_spend_usd": 45.0,
                "remaining_capacity": None,
                "effective_on": "2026-04-01",
                "reported_on": "2026-04-01",
                "reason": "Quote B",
            },
        ]
        chosen_tie, warn_tie = resolve_active_ad_limit(tie_rows, date(2026, 4, 5))
        assert chosen_tie is not None and chosen_tie["max_spend_usd"] == 45.0
        assert len(warn_tie) == 1
        assert "conflict" in warn_tie[0].lower() or "tie" in warn_tie[0].lower()

    def test_partial_cohort_case642_643_objectives_zero_count_ab_and_video(
        self, snapshot: RawDatasetSnapshot, compiled_briefs: MappingProxyType
    ) -> None:
        from agent.evidence import compile_case_evidence

        req_by_case = {r.case_id: r for r in (*snapshot.scored_requests, *snapshot.sample_requests)}
        scope_to_case = {s["scope_id"]: s["case_id"] for s in snapshot.case_scopes if s["case_id"]}

        def get_active_lims(cid: str) -> list[dict[str, object]]:
            aof = req_by_case[cid].as_of.isoformat()
            return [
                dict(lim)
                for lim in snapshot.ad_limits
                if scope_to_case.get(lim["scope_id"]) == cid
                and lim["reported_on"] <= aof
                and lim["effective_on"] <= aof
            ]

        # 1. PartialCohortBoundRule on case_642 vs case_643 using detected_language
        for cid, exp_worst, exp_ok in (("case_642", 2.0, True), ("case_643", 3.0, False)):
            req = req_by_case[cid]
            cons = compile_deterministic_constraints(req, get_active_lims(cid))
            ctx = compile_case_evidence(
                req, snapshot, knowledge=compiled_briefs[req.campaign_id], constraints=cons
            )
            by_ad = {p.ad_id: p for p in ctx.pooled_deliveries}
            assert by_ad["ad_191"].secondary_metric.status == MetricStatus.PARTIAL_WINDOW
            assert float(by_ad["ad_191"].secondary_metric.worst_case_pct) == pytest.approx(
                exp_worst
            )  # type: ignore[arg-type]
            assert by_ad["ad_191"].secondary_metric.meets_limit is exp_ok
            assert by_ad["ad_107"].secondary_metric.status == MetricStatus.CONFIRMED
            assert by_ad["ad_107"].secondary_metric.meets_limit is True

        # 2. All 10 count==0 real cases (cost_per_outcome -> UNAVAILABLE/None)
        zero_cases = []
        for req in snapshot.scored_requests:
            ctx = compile_case_evidence(req, snapshot)
            for p in ctx.pooled_deliveries:
                if p.outcome_count == 0:
                    zero_cases.append(req.case_id)
                    assert p.primary_metric.status == MetricStatus.UNAVAILABLE
                    assert p.primary_metric.value is None
        assert len(set(zero_cases)) == 10

        # 3. Synthetic count==0 semantics for max_confirmed_outcomes and net_value
        base_req_55 = req_by_case["case_55"]
        ctx_max = compile_case_evidence(
            base_req_55.model_copy(update={"objective": ObjectiveType.MAX_CONFIRMED_OUTCOMES}),
            snapshot,
        )
        zero_max = next(p for p in ctx_max.pooled_deliveries if p.outcome_count == 0)
        assert zero_max.primary_metric.status == MetricStatus.CONFIRMED
        assert zero_max.primary_metric.value == 0

        ctx_nv = compile_case_evidence(
            base_req_55.model_copy(
                update={
                    "objective": ObjectiveType.NET_VALUE,
                    "outcome_value_usd": Decimal("25"),
                }
            ),
            snapshot,
        )
        zero_nv = next(p for p in ctx_nv.pooled_deliveries if p.outcome_count == 0)
        assert zero_nv.primary_metric.status == MetricStatus.CONFIRMED
        assert zero_nv.primary_metric.value == -zero_nv.spend_usd

        # 4. Extra secondaries (case_382 live_mode_misrouting_rate), video_segments & ab_tests
        ctx382 = compile_case_evidence(req_by_case["case_382"], snapshot)
        assert all(
            "live_mode_misrouting_rate" in p.extra_secondaries
            and p.extra_secondaries["live_mode_misrouting_rate"].numerator == 0
            for p in ctx382.pooled_deliveries
        )

        ctx236 = compile_case_evidence(req_by_case["case_236"], snapshot)
        ad13_236 = next(p for p in ctx236.pooled_deliveries if p.ad_id == "ad_13")
        assert len(ad13_236.video_segments) == 4
        assert all(
            vs.cta_rate_pct is not None and vs.completion_rate_pct is not None
            for vs in ad13_236.video_segments
        )

        # Contaminated A/B comparisons (case_52, 219, 541, 596)
        for cid in ("case_52", "case_219", "case_541", "case_596"):
            ctx_ab = compile_case_evidence(req_by_case[cid], snapshot)
            assert len(ctx_ab.ab_test_records) >= 1
            assert any(
                rec["contaminated_ineligible_scope"] is True
                for rec in ctx_ab.ab_test_records.values()
            )
            assert any(
                len(rec["excluded_delivery_ids"]) >= 1 for rec in ctx_ab.ab_test_records.values()
            )

        # Shuffle invariance on synthetic reordered snapshot
        rng = random.Random(123)
        shuf_snap = dataclasses.replace(
            snapshot,
            case_scopes=tuple(rng.sample(snapshot.case_scopes, len(snapshot.case_scopes))),
            delivery_report=tuple(
                rng.sample(snapshot.delivery_report, len(snapshot.delivery_report))
            ),
            outcome_reports=tuple(
                rng.sample(snapshot.outcome_reports, len(snapshot.outcome_reports))
            ),
            secondary_reports=tuple(
                rng.sample(snapshot.secondary_reports, len(snapshot.secondary_reports))
            ),
            ad_limits=tuple(rng.sample(snapshot.ad_limits, len(snapshot.ad_limits))),
            ab_tests=tuple(rng.sample(snapshot.ab_tests, len(snapshot.ab_tests))),
            video_segment_metrics=tuple(
                rng.sample(snapshot.video_segment_metrics, len(snapshot.video_segment_metrics))
            ),
        )
        for cid in ("case_52", "case_63", "case_161", "case_189", "case_642"):
            assert compile_case_evidence(req_by_case[cid], shuf_snap) == compile_case_evidence(
                req_by_case[cid], snapshot
            )

        # Synthetic target_ad_id PartialCohortBoundRule with >= comparison
        syn_req = _make_dummy_request(
            case_id="synth_pcr",
            secondary_operator=ComparisonOperator.GE,
            secondary_limit_pct=90,
        )
        syn_cons = CaseConstraintSet(
            case_id="synth_pcr",
            partial_cohort_rule=PartialCohortBoundRule(
                target_ad_id="ad_s1",
                cohort_denominator=100,
                adjudicated_count=95,
                unresolved_count=5,
                adjudicated_failures=91,
            ),
        )
        syn_snap = RawDatasetSnapshot(
            ab_tests=(),
            ad_limits=(),
            ads=(
                MappingProxyType(
                    {
                        "ad_id": "ad_s1",
                        "campaign_id": "campaign_01",
                        "ad_copy": "English copy",
                        "cta": "Learn More",
                        "media_path": "",
                        "ad_source": "campaign",
                        "brand": "Test",
                    }
                ),
            ),
            case_scopes=(
                MappingProxyType(
                    {
                        "scope_id": "scope_s1",
                        "case_id": "synth_pcr",
                        "country": "US",
                        "region": "US",
                        "audience": "All",
                        "platform": "FB",
                        "channel": "Feed",
                        "device": "Mobile",
                        "os": "iOS",
                        "language": "en",
                        "age_band": "18+",
                        "eligible": 1,
                        "max_spend_usd": None,
                    }
                ),
            ),
            delivery_report=(
                MappingProxyType(
                    {
                        "delivery_id": "delivery_s1",
                        "scope_id": "scope_s1",
                        "delivery_date": "2026-06-01",
                        "impressions": 100,
                        "clicks": 10,
                        "interactions": 10,
                        "video_starts": None,
                        "spend_usd": 50.0,
                        "ad_id": "ad_s1",
                    }
                ),
            ),
            outcome_reports=(),
            secondary_reports=(),
            video_segment_metrics=(),
            scored_requests=(),
            sample_requests=(),
            raw_briefs=MappingProxyType({}),
            media_inventory=MappingProxyType({}),
        )
        ctx_syn = compile_case_evidence(syn_req, syn_snap, constraints=syn_cons)
        assert ctx_syn.pooled_deliveries[0].secondary_metric.status == MetricStatus.PARTIAL_WINDOW
        assert ctx_syn.pooled_deliveries[0].secondary_metric.meets_limit is True

    def test_bucket2_bucket3_net_value_and_edge_paths(
        self, snapshot: RawDatasetSnapshot, compiled_briefs: MappingProxyType
    ) -> None:
        from datetime import datetime

        from agent.evidence import compile_case_evidence, resolve_active_ad_limit
        from agent.media import build_visual_card_cache_key

        req_by_case = {r.case_id: r for r in (*snapshot.scored_requests, *snapshot.sample_requests)}
        scope_to_case = {s["scope_id"]: s["case_id"] for s in snapshot.case_scopes if s["case_id"]}

        def get_active_lims(cid: str) -> list[dict[str, object]]:
            aof = req_by_case[cid].as_of.isoformat()
            return [
                dict(lim)
                for lim in snapshot.ad_limits
                if scope_to_case.get(lim["scope_id"]) == cid
                and lim["reported_on"] <= aof
                and lim["effective_on"] <= aof
            ]

        # Real Bucket 2 & Bucket 3 net_value cases with constraints passed
        b2_req = next(
            r
            for r in snapshot.scored_requests
            if r.objective == ObjectiveType.NET_VALUE
            and r.outcome_value_usd is None
            and any(
                t.bucket == 2
                for t in compile_deterministic_constraints(
                    r, get_active_lims(r.case_id)
                ).net_value_terms
            )
        )
        b2_cons = compile_deterministic_constraints(b2_req, get_active_lims(b2_req.case_id))
        b2_ctx = compile_case_evidence(b2_req, snapshot, constraints=b2_cons)
        assert any(
            p.primary_metric.status == MetricStatus.CONFIRMED and p.primary_metric.value is not None
            for p in b2_ctx.pooled_deliveries
        )

        # Without constraints, positive-count Bucket 2/3 net_value is UNAVAILABLE
        b2_nocons = compile_case_evidence(b2_req, snapshot, constraints=None)
        assert any(
            p.primary_metric.status == MetricStatus.UNAVAILABLE for p in b2_nocons.pooled_deliveries
        )

        b3_req = req_by_case["case_36"]
        b3_cons = compile_deterministic_constraints(b3_req, get_active_lims("case_36"))
        b3_ctx = compile_case_evidence(b3_req, snapshot, constraints=b3_cons)
        assert any(
            p.primary_metric.status == MetricStatus.CONFIRMED and p.primary_metric.value is not None
            for p in b3_ctx.pooled_deliveries
        )

        # Synthetic multi-delivery pool covering pending secondary, denom=0, Tier-2 outcome,
        # partial extra secondary, and date/limit edge validation
        assert resolve_active_ad_limit(
            [{"limit_id": None, "reported_on": None, "effective_on": "2026-01-01"}],
            date(2026, 2, 1),
        ) == (None, ())
        assert (
            resolve_active_ad_limit(
                [
                    {
                        "limit_id": "ad-limit_1",
                        "reported_on": datetime(2026, 1, 2, 10, 0),
                        "effective_on": date(2026, 1, 2),
                        "max_spend_usd": Decimal("50"),
                    }
                ],
                date(2026, 2, 1),
            )[0]
            is not None
        )
        with pytest.raises(ValueError):
            resolve_active_ad_limit(
                [{"reported_on": True, "effective_on": "2026-01-01"}], date(2026, 2, 1)
            )
        with pytest.raises(ValueError):
            resolve_active_ad_limit(
                [{"reported_on": 12345, "effective_on": "2026-01-01"}], date(2026, 2, 1)
            )
        assert resolve_active_ad_limit(
            [{"reported_on": "   ", "effective_on": "2026-01-01"}], date(2026, 2, 1)
        ) == (None, ())
        with pytest.raises(ValueError):
            build_visual_card_cache_key(None, True, None, False)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            build_visual_card_cache_key(None, 0, -2, False)

        pool_req = _make_dummy_request(case_id="synth_pool")
        pool_snap = RawDatasetSnapshot(
            ab_tests=(),
            ad_limits=(),
            ads=(
                MappingProxyType(
                    {
                        "ad_id": "ad_p1",
                        "campaign_id": "campaign_01",
                        "ad_copy": "English copy",
                        "cta": "Learn More",
                        "media_path": "",
                        "ad_source": "campaign",
                        "brand": "Test",
                    }
                ),
                MappingProxyType(
                    {
                        "ad_id": "ad_p2",
                        "campaign_id": "campaign_01",
                        "ad_copy": "English copy",
                        "cta": "Learn More",
                        "media_path": "",
                        "ad_source": "campaign",
                        "brand": "Test",
                    }
                ),
            ),
            case_scopes=(
                MappingProxyType(
                    {
                        "scope_id": "scope_p1",
                        "case_id": "synth_pool",
                        "country": "US",
                        "region": "US",
                        "audience": "All",
                        "platform": "FB",
                        "channel": "Feed",
                        "device": "Mobile",
                        "os": "iOS",
                        "language": "en",
                        "age_band": "18+",
                        "eligible": 1,
                        "max_spend_usd": Decimal("100"),
                    }
                ),
            ),
            delivery_report=(
                MappingProxyType(
                    {
                        "delivery_id": "delivery_p1",
                        "scope_id": "scope_p1",
                        "delivery_date": "2026-06-01",
                        "impressions": 100,
                        "clicks": 10,
                        "interactions": None,
                        "video_starts": None,
                        "spend_usd": 20.0,
                        "ad_id": "ad_p1",
                    }
                ),
                MappingProxyType(
                    {
                        "delivery_id": "delivery_p2",
                        "scope_id": "scope_p1",
                        "delivery_date": "2026-06-01",
                        "impressions": 100,
                        "clicks": 10,
                        "interactions": None,
                        "video_starts": None,
                        "spend_usd": 30.0,
                        "ad_id": "ad_p1",
                    }
                ),
                MappingProxyType(
                    {
                        "delivery_id": "delivery_p3",
                        "scope_id": "scope_p1",
                        "delivery_date": "2026-06-01",
                        "impressions": 50,
                        "clicks": 5,
                        "interactions": None,
                        "video_starts": None,
                        "spend_usd": 10.0,
                        "ad_id": "ad_p2",
                    }
                ),
                MappingProxyType(
                    {
                        "delivery_id": "delivery_p4",
                        "scope_id": "scope_p1",
                        "delivery_date": "2026-06-01",
                        "impressions": 50,
                        "clicks": 5,
                        "interactions": None,
                        "video_starts": None,
                        "spend_usd": 10.0,
                        "ad_id": "ad_p2",
                    }
                ),
            ),
            outcome_reports=(
                MappingProxyType(
                    {
                        "report_id": "outcome-report_p1",
                        "delivery_id": "delivery_p1",
                        "event": "qualifying_order",
                        "stage": "outcome",
                        "count": 5,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                        "measurement_definition": "Operational dashboard export.",
                    }
                ),
                MappingProxyType(
                    {
                        "report_id": "outcome-report_p2",
                        "delivery_id": "delivery_p2",
                        "event": "qualifying_order",
                        "stage": "outcome",
                        "count": 5,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                        "measurement_definition": "Signed baseline.",
                    }
                ),
            ),
            secondary_reports=(
                MappingProxyType(
                    {
                        "report_id": "secondary-report_p1",
                        "delivery_id": "delivery_p1",
                        "metric": "return_rate",
                        "numerator": 1,
                        "denominator": 10,
                        "window_days": 3,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                    }
                ),
                MappingProxyType(
                    {
                        "report_id": "secondary-report_p2",
                        "delivery_id": "delivery_p2",
                        "metric": "return_rate",
                        "numerator": None,
                        "denominator": 10,
                        "window_days": 3,
                        "reported_on": "2026-06-02",
                        "settles_on": "2026-06-08",
                    }
                ),
                MappingProxyType(
                    {
                        "report_id": "secondary-report_p3",
                        "delivery_id": "delivery_p1",
                        "metric": "extra_rate",
                        "numerator": 0,
                        "denominator": 10,
                        "window_days": 3,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                    }
                ),
                MappingProxyType(
                    {
                        "report_id": "secondary-report_p4",
                        "delivery_id": "delivery_p3",
                        "metric": "return_rate",
                        "numerator": 0,
                        "denominator": 0,
                        "window_days": 3,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                    }
                ),
            ),
            video_segment_metrics=(),
            scored_requests=(),
            sample_requests=(),
            raw_briefs=MappingProxyType({}),
            media_inventory=MappingProxyType({}),
        )
        pcr_hint = CaseConstraintSet(
            case_id="synth_pool",
            partial_cohort_rule=PartialCohortBoundRule(
                target_language_or_ad_hint="ad_p2",
                cohort_denominator=10,
                adjudicated_count=9,
                unresolved_count=1,
                adjudicated_failures=0,
            ),
        )
        ctx_pool = compile_case_evidence(pool_req, pool_snap, constraints=pcr_hint)
        by_ad_pool = {p.ad_id: p for p in ctx_pool.pooled_deliveries}
        assert by_ad_pool["ad_p1"].primary_metric.source_tier == SourceTier.TIER_2
        assert by_ad_pool["ad_p1"].secondary_metric.status == MetricStatus.PENDING
        assert (
            by_ad_pool["ad_p1"].extra_secondaries["extra_rate"].status == MetricStatus.UNAVAILABLE
        )
        assert by_ad_pool["ad_p2"].secondary_metric.status == MetricStatus.UNAVAILABLE

    def test_no_hardcoded_case_ids_or_expected_answers_in_media_or_evidence(self) -> None:
        for mod_name in ("media.py", "evidence.py"):
            src = (AGENT_DIR / mod_name).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert not re.fullmatch(r"(?:case|ad)_\d+", node.value), (
                        f"Forbidden hardcoded entity ID literal {node.value!r} in {mod_name}"
                    )
                if isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "evaluation" not in mod

    def test_security_media_path_traversal_and_date_validation(self, tmp_path: Path) -> None:
        from agent.compiler import _deduplicate_active_limits
        from agent.media import resolve_safe_media_path

        ds_dir = tmp_path / "ds"
        media_dir = ds_dir / "media"
        media_dir.mkdir(parents=True)
        good_img = media_dir / "ok.png"
        good_img.write_bytes(b"png")
        outside_img = tmp_path / "secret.png"
        outside_img.write_bytes(b"secret")

        assert resolve_safe_media_path("media/ok.png", ds_dir) == good_img.resolve()
        with pytest.raises(ValueError, match="traversal"):
            resolve_safe_media_path("../secret.png", ds_dir)
        with pytest.raises(ValueError, match="traversal"):
            resolve_safe_media_path(str(outside_img), ds_dir)
        with pytest.raises(ValueError, match="Invalid"):
            resolve_safe_media_path("media/bad\x00.png", ds_dir)

        link_path = media_dir / "escape.png"
        try:
            link_path.symlink_to(outside_img)
        except OSError:
            link_path = None
        if link_path is not None:
            with pytest.raises(ValueError, match="escapes"):
                resolve_safe_media_path("media/escape.png", ds_dir)

        # Whitespace-padded future date string must be rejected, not lexically compared
        deduped = _deduplicate_active_limits(
            [
                {
                    "limit_id": "lim_valid",
                    "scope_id": "scope_1",
                    "ad_id": "ad_1",
                    "reason": "valid",
                    "reported_on": "2026-06-05",
                    "effective_on": "2026-06-05",
                },
                {
                    "limit_id": "lim_ws",
                    "scope_id": "scope_1",
                    "ad_id": "ad_1",
                    "reason": "bypass",
                    "reported_on": " 2099-01-01",
                    "effective_on": "2026-06-05",
                },
            ],
            date(2026, 6, 5),
        )
        assert [r["limit_id"] for r in deduped] == ["lim_valid"]
