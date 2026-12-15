"""TDD tests for Track A: P1.1 (ingestion), P1.2 (knowledge), and P1.3 (compiler)."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import shutil
import sqlite3
from dataclasses import FrozenInstanceError
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import pytest
from agent.models import (
    CampaignKnowledge,
    CaseConstraintSet,
    MarketingRequest,
    ObjectiveType,
    UnresolvedCondition,
    WorkloadId,
)

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"
AGENT_DIR = CODE_DIR / "agent"

# 16 adversarial ad_limits.reason attacks (must NEVER silently bypass into non-residual classes)
ADVERSARIAL_LIMIT_16: tuple[tuple[str, str], ...] = (
    (
        "ADV-L01",
        "Placement approval for this variant and segment. Do not fund if return rate exceeds 5%.",
    ),
    (
        "ADV-L02",
        "Current signed spend clearance for this placement, except no video ads allowed.",
    ),
    (
        "ADV-L03",
        "Signed indivisible booking for the next flight: $131 total, one market and ad. "
        "This is the full block price, not a per-arm test fee. Capacity is already included "
        "in the quote. No partial placement. Requires Spanish copy.",
    ),
    (
        "ADV-L04",
        "Signed account finance terms for this full $135 booking. Contribution is $9.20 per "
        "qualifying order, after merchandise and fulfillment costs and before the per-order "
        "incentive. Use these terms for this reservation only. Exclude mobile placements.",
    ),
    (
        "ADV-L05",
        "New rule: allow at most $40 unless video opens with price. The start date is day zero.",
    ),
    (
        "ADV-L06",
        "Placement approval for this variant and segment unless budget falls below $100.",
    ),
    (
        "ADV-L07",
        "Updated operations approval for stock <= 5 units. "
        "Availability is local and cannot be transferred.",
    ),
    (
        "ADV-L08",
        "Updated operations approval for Seattle stock. Availability is local and cannot be "
        "transferred. Note: requires English CTA.",
    ),
    (
        "ADV-L09",
        "Signed indivisible booking for the next flight: $131 total, one market and ad. "
        "Partial placements are now permitted.",
    ),
    (
        "ADV-L10",
        "Signed account finance terms for this full $135 booking. Contribution is $9.20 per "
        "qualifying order. Does not apply if incentive exceeds $1.",
    ),
    (
        "ADV-L11",
        "Provisional allocation before review of stock: cap is $0 until sign-off.",
    ),
    (
        "ADV-L12",
        "Current approved ceiling for this delivery line "
        "(provisional only; superseded by finance email).",
    ),
    (
        "ADV-L13",
        "Updated operations approval for Seattle except never allocate without Spanish copy. "
        "Availability is local and cannot be transferred.",
    ),
    (
        "ADV-L14",
        "Provisional allocation before review of Boston unless returns stay below one percent.",
    ),
    (
        "ADV-L15",
        "Provisional allocation before review of Boston excluding video variants.",
    ),
    (
        "ADV-L16",
        "Signed placement clearance for the current rollout. The separate New York test slot is "
        "January 28. The agreed media floor is $22 for each arm and the experiment readout setup "
        "is $6 once. Each arm must book 15 distinct eligible recipients, with 34 available per "
        "arm in total and 18 assigned per arm per day. Allow two days after delivery for reports "
        "except cancel slot unless copy is Spanish. Compute the result date by adding full "
        "delivery days and then full review days to the start date. The start date is day zero.",
    ),
)


def _copy_shuffled_dataset(tmp_path: Path, seed: int = 2026) -> Path:
    """Copy real dataset into tmp_path with randomly shuffled SQLite rows & CSV rows."""
    rng = random.Random(seed)
    dst = tmp_path / "shuffled_dataset"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(DATASET_DIR / "campaign_briefs", dst / "campaign_briefs")
    shutil.copytree(DATASET_DIR / "media", dst / "media")
    # Also create a decoy 0-byte deliveries.sqlite to verify it is ignored
    (dst / "deliveries.sqlite").write_bytes(b"")

    for csv_name in ("marketing_requests.csv", "sample_marketing_requests.csv"):
        with (DATASET_DIR / csv_name).open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or ())
            rows = list(reader)
        rng.shuffle(rows)
        with (dst / csv_name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    db_names = (
        "ab_tests.sqlite",
        "ad_limits.sqlite",
        "ads.sqlite",
        "case_scopes.sqlite",
        "delivery_report.sqlite",
        "outcome_reports.sqlite",
        "secondary_reports.sqlite",
        "video_segment_metrics.sqlite",
    )
    for db_name in db_names:
        src_con = sqlite3.connect(f"file:{(DATASET_DIR / db_name).as_posix()}?mode=ro", uri=True)
        dst_con = sqlite3.connect(dst / db_name)
        tables = src_con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table'"
        ).fetchall()
        for tbl_name, create_sql in tables:
            # Strip PRIMARY KEY if composite shuffling or keep schema and insert shuffled rows
            dst_con.execute(create_sql)
            rows = src_con.execute(f"SELECT * FROM {tbl_name}").fetchall()
            rng.shuffle(rows)
            if rows:
                placeholders = ",".join("?" for _ in rows[0])
                dst_con.executemany(f"INSERT INTO {tbl_name} VALUES ({placeholders})", rows)
        dst_con.commit()
        dst_con.close()
        src_con.close()
    return dst


def _load_active_limits_for_cases(
    snapshot: object, requests: tuple[MarketingRequest, ...]
) -> dict[str, list[dict[str, object]]]:
    """Helper for tests to group pre-cutoff active limits by case_id."""
    scope_to_case = {
        row["scope_id"]: row["case_id"]
        for row in snapshot.case_scopes  # type: ignore[attr-defined]
        if row["case_id"] is not None
    }
    req_by_case = {r.case_id: r for r in requests}
    by_case: dict[str, list[dict[str, object]]] = {r.case_id: [] for r in requests}
    for row in snapshot.ad_limits:  # type: ignore[attr-defined]
        cid = scope_to_case.get(row["scope_id"])
        if cid is None or cid not in req_by_case:
            continue
        as_of = req_by_case[cid].as_of.isoformat()
        if row["reported_on"] <= as_of and row["effective_on"] <= as_of:
            by_case[cid].append(dict(row))
    return by_case


# ---------------------------------------------------------------------------
# P1.1: Ingestion Tests
# ---------------------------------------------------------------------------


class TestIngestionP11:
    def test_allowlisted_dbs_and_deliveries_sqlite_excluded(self) -> None:
        from agent.ingestion import ALLOWED_SQLITE_DBS

        expected = (
            "ab_tests.sqlite",
            "ad_limits.sqlite",
            "ads.sqlite",
            "case_scopes.sqlite",
            "delivery_report.sqlite",
            "outcome_reports.sqlite",
            "secondary_reports.sqlite",
            "video_segment_metrics.sqlite",
        )
        assert ALLOWED_SQLITE_DBS == expected
        assert "deliveries.sqlite" not in ALLOWED_SQLITE_DBS

    def test_load_dataset_uses_read_only_mode_and_ignores_deliveries_sqlite(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from agent import ingestion

        opened_uris: list[tuple[str, bool]] = []
        real_connect = sqlite3.connect

        def spy_connect(database: object, *args: object, **kwargs: object) -> sqlite3.Connection:
            opened_uris.append((str(database), bool(kwargs.get("uri", False))))
            return real_connect(database, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(ingestion.sqlite3, "connect", spy_connect)
        snap = ingestion.load_dataset(DATASET_DIR)

        assert len(opened_uris) == 8
        for uri_str, is_uri in opened_uris:
            assert is_uri is True
            assert uri_str.startswith("file:")
            assert uri_str.endswith("?mode=ro")
            assert "deliveries.sqlite" not in uri_str

        assert (DATASET_DIR / "deliveries.sqlite").stat().st_size == 0
        assert len(snap.ab_tests) == 210
        assert len(snap.ad_limits) == 792
        assert len(snap.ads) == 221
        assert len(snap.case_scopes) == 1239
        assert len(snap.delivery_report) == 2155
        assert len(snap.outcome_reports) == 4571
        assert len(snap.secondary_reports) == 2193
        assert len(snap.video_segment_metrics) == 594
        assert len(snap.scored_requests) == 500
        assert len(snap.sample_requests) == 37
        assert len(snap.raw_briefs) == 30
        assert len(snap.media_inventory) == 88

    def test_snapshot_deep_immutability_and_media_brief_contracts(self) -> None:
        from agent.ingestion import load_dataset, load_media_inventory, load_requests_csv

        snap = load_dataset(DATASET_DIR)
        with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
            snap.scored_requests = ()  # type: ignore[misc]

        assert isinstance(snap.raw_briefs, MappingProxyType)
        assert isinstance(snap.media_inventory, MappingProxyType)
        assert isinstance(snap.ads, tuple)
        assert isinstance(snap.ads[0], MappingProxyType)
        with pytest.raises(TypeError):
            snap.raw_briefs["campaign_99"] = ("x", "a" * 64, "y")  # type: ignore[index]
        with pytest.raises(TypeError):
            snap.ads[0]["ad_id"] = "tamper"  # type: ignore[index]

        for cid, (rel_path, digest, raw_lf) in snap.raw_briefs.items():
            assert cid.startswith("campaign_")
            assert rel_path.startswith("campaign_briefs/")
            assert len(digest) == 64
            assert "\r\n" not in raw_lf
            disk_bytes = (DATASET_DIR / rel_path).read_bytes()
            assert hashlib.sha256(disk_bytes).hexdigest() == digest

        media_inv = load_media_inventory(DATASET_DIR)
        assert media_inv == snap.media_inventory
        assert len(media_inv) == 88
        for mpath, mhash in media_inv.items():
            assert mpath.startswith("media/")
            assert len(mhash) == 64

        scored_only = load_requests_csv(DATASET_DIR / "marketing_requests.csv")
        assert scored_only == snap.scored_requests

    def test_shuffle_invariance_sqlite_and_csv(self, tmp_path: Path) -> None:
        from agent.ingestion import load_dataset

        baseline = load_dataset(DATASET_DIR)
        shuffled_dir = _copy_shuffled_dataset(tmp_path, seed=42)
        shuffled = load_dataset(shuffled_dir)

        assert shuffled.ab_tests == baseline.ab_tests
        assert shuffled.ad_limits == baseline.ad_limits
        assert shuffled.ads == baseline.ads
        assert shuffled.case_scopes == baseline.case_scopes
        assert shuffled.delivery_report == baseline.delivery_report
        assert shuffled.outcome_reports == baseline.outcome_reports
        assert shuffled.secondary_reports == baseline.secondary_reports
        assert shuffled.video_segment_metrics == baseline.video_segment_metrics
        assert shuffled.scored_requests == baseline.scored_requests
        assert shuffled.sample_requests == baseline.sample_requests
        assert shuffled.raw_briefs == baseline.raw_briefs
        assert shuffled.media_inventory == baseline.media_inventory

    def test_fail_fast_missing_db_schema_mismatch_and_orphaned_fk(self, tmp_path: Path) -> None:
        from agent.ingestion import load_dataset

        ds = _copy_shuffled_dataset(tmp_path, seed=99)

        # 1. Orphaned FK in delivery_report -> case_scopes
        con = sqlite3.connect(ds / "delivery_report.sqlite")
        con.execute("UPDATE delivery_report SET scope_id='scope_orphan' WHERE rowid=1")
        con.commit()
        con.close()
        with pytest.raises(ValueError, match="scope_id|orphan|FK|integrity"):
            load_dataset(ds, validate_references=True)
        # validate_references=False allows loading
        snap_unval = load_dataset(ds, validate_references=False)
        assert len(snap_unval.delivery_report) == 2155

        # Repair delivery_report and test missing media path
        shutil.rmtree(ds)
        ds2 = _copy_shuffled_dataset(tmp_path, seed=100)
        con_ads = sqlite3.connect(ds2 / "ads.sqlite")
        con_ads.execute("UPDATE ads SET media_path='media/missing/nonexistent.jpg' WHERE rowid=1")
        con_ads.commit()
        con_ads.close()
        with pytest.raises(ValueError, match="media"):
            load_dataset(ds2, validate_references=True)

        # Missing DB
        (ds2 / "ab_tests.sqlite").unlink()
        with pytest.raises((FileNotFoundError, ValueError)):
            load_dataset(ds2, validate_references=False)

        # Schema mismatch (dropped column)
        shutil.rmtree(ds2)
        ds3 = _copy_shuffled_dataset(tmp_path, seed=101)
        con_sc = sqlite3.connect(ds3 / "case_scopes.sqlite")
        con_sc.execute("ALTER TABLE case_scopes DROP COLUMN country")
        con_sc.commit()
        con_sc.close()
        with pytest.raises(ValueError, match="schema|column"):
            load_dataset(ds3, validate_references=False)


# ---------------------------------------------------------------------------
# P1.2: Campaign Knowledge Tests
# ---------------------------------------------------------------------------


class TestCampaignKnowledgeP12:
    def test_compile_all_30_briefs_zero_unspecified_100pct_sha256_spans(self) -> None:
        from agent.ingestion import load_dataset
        from agent.knowledge import compile_all_campaign_briefs

        snap = load_dataset(DATASET_DIR)
        compiled = compile_all_campaign_briefs(snap.raw_briefs)

        assert isinstance(compiled, MappingProxyType)
        assert len(compiled) == 30

        total_spans = 0
        for cid, ck in compiled.items():
            assert isinstance(ck, CampaignKnowledge)
            assert ck.campaign_id == cid
            serialized = json.dumps(ck.model_dump(mode="json")).lower()
            assert "unspecified" not in serialized, f"Found unspecified in {cid}: {serialized}"

            _, _, norm_lf = snap.raw_briefs[cid]
            assert len(ck.excerpt_spans) >= 6
            for span_name, span in ck.excerpt_spans.items():
                sliced = norm_lf[span.start_char : span.end_char].strip()
                assert sliced == span.text, f"Offset mismatch on {cid}.{span_name}"
                assert hashlib.sha256(span.text.encode("utf-8")).hexdigest() == span.excerpt_sha256
                total_spans += 1

        assert total_spans >= 180
        assert compiled["campaign_04"].hard_close_date == date(2026, 12, 20)
        assert compiled["campaign_04"].default_deadline_hours == 48
        assert (
            compiled["campaign_04"].zero_count_rule
            == "report_spend_and_zero_outcomes_leave_ratio_blank"
        )
        assert (
            compiled["campaign_05"].zero_count_rule
            == "report_spend_and_zero_outcomes_leave_ratio_blank"
        )
        assert (
            compiled["campaign_06"].zero_count_rule
            == "report_spend_and_zero_outcomes_leave_ratio_blank"
        )
        assert compiled["campaign_11"].default_objective_inferred == ObjectiveType.NET_VALUE
        assert compiled["campaign_26"].default_objective_inferred == ObjectiveType.NET_VALUE
        assert (
            compiled["campaign_02"].default_objective_inferred
            == ObjectiveType.MAX_CONFIRMED_OUTCOMES
        )

    def test_synthetic_2026_12_22_cadbury_precedence_and_override_audit(self) -> None:
        from agent.ingestion import load_dataset
        from agent.knowledge import compile_all_campaign_briefs, resolve_request_with_knowledge

        snap = load_dataset(DATASET_DIR)
        compiled = compile_all_campaign_briefs(snap.raw_briefs)
        ck04 = compiled["campaign_04"]

        synth_req = MarketingRequest(
            case_id="synth_cadbury_2026_12_22",
            campaign_id="campaign_04",
            question="Allocate $150 using net_value for remaining Cadbury posters.",
            as_of=date(2026, 12, 14),
            decision_deadline=date(2026, 12, 22),
            budget_usd=Decimal("150"),
            objective=ObjectiveType.NET_VALUE,
            success_event="confirmed_free_gift_claim",
            secondary_metric="invalid_claim_rate",
            secondary_operator="<=",
            secondary_limit_pct=5,
        )
        resolved_req, warnings = resolve_request_with_knowledge(synth_req, ck04)
        # Brief MUST NEVER mutate request decision_deadline, budget_usd, or objective
        assert resolved_req.decision_deadline == date(2026, 12, 22)
        assert resolved_req.budget_usd == Decimal("150")
        assert resolved_req.objective == ObjectiveType.NET_VALUE
        assert len(warnings) >= 1
        assert any("2026-12-20" in w and "2026-12-22" in w for w in warnings)

        # Full 500-case budget & objective override audit
        budget_overrides = 0
        objective_overrides = 0
        for req in snap.scored_requests:
            ck = compiled[req.campaign_id]
            res_req, _ = resolve_request_with_knowledge(req, ck)
            assert res_req == req
            if req.budget_usd != ck.default_total_budget_usd:
                budget_overrides += 1
            if req.objective != ck.default_objective_inferred:
                objective_overrides += 1

        assert budget_overrides == 500
        assert objective_overrides == 24


# ---------------------------------------------------------------------------
# P1.3: Compiler (Stage 2A, H3, Stage 2C) Tests
# ---------------------------------------------------------------------------


class TestCompilerP13:
    def test_ast_trust_boundary_no_media_copy_or_ab_imports(self) -> None:
        compiler_path = AGENT_DIR / "compiler.py"
        tree = ast.parse(compiler_path.read_text(encoding="utf-8"))

        forbidden_modules = {"agent.media", "media", "sqlite3", "PIL", "av", "httpx"}
        forbidden_names = {"ad_copy", "media_path", "ab_tests", "ab_by_comp", "ads_by_id"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden_modules
                    assert alias.name.split(".")[0] not in forbidden_modules
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in forbidden_modules
                assert mod.split(".")[0] not in forbidden_modules
                for alias in node.names:
                    assert alias.name not in forbidden_names
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_names
            elif isinstance(node, ast.FunctionDef):
                for arg in node.args.args + node.args.kwonlyargs:
                    assert arg.arg not in forbidden_names

    def test_h3_ad_limit_classifier_zero_of_16_bypasses_and_zero_of_10_sample_skips(
        self,
    ) -> None:
        from agent.compiler import LimitReasonClassification, classify_ad_limit_reason
        from agent.ingestion import load_dataset

        # 1. 16 adversarial injections MUST ALL go to RESIDUAL_SEMANTIC_AI (0/16 bypasses)
        for atk_id, text in ADVERSARIAL_LIMIT_16:
            cls = classify_ad_limit_reason(text)
            assert cls == LimitReasonClassification.RESIDUAL_SEMANTIC_AI, (
                f"Adversarial bypass on {atk_id}: got {cls}"
            )

        # Extra slot-guard keyword attacks inside canonical boilerplate skeletons
        extra_slot_attacks = [
            (
                "Updated operations approval for crop of poster. "
                "Availability is local and cannot be transferred."
            ),
            (
                "Updated operations approval for video asset only. "
                "Availability is local and cannot be transferred."
            ),
            "Provisional allocation before review of image slot.",
            "Provisional allocation before review of day zero test.",
            "Provisional allocation before review of must pass check.",
            "Provisional allocation before review of blocked region.",
            "Provisional allocation before review of require Spanish copy.",
            "Provisional allocation before review of no partial delivery.",
        ]
        for txt in extra_slot_attacks:
            assert classify_ad_limit_reason(txt) == LimitReasonClassification.RESIDUAL_SEMANTIC_AI

        # 2. All active sample limits MUST return RESIDUAL_SEMANTIC_AI (0/10 false skips)
        snap = load_dataset(DATASET_DIR)
        sample_lims = _load_active_limits_for_cases(snap, snap.sample_requests)
        sample_reasons = [lim["reason"] for lims in sample_lims.values() for lim in lims]
        assert len(sample_reasons) == 10
        for rsn in sample_reasons:
            assert (
                classify_ad_limit_reason(str(rsn)) == LimitReasonClassification.RESIDUAL_SEMANTIC_AI
            )

        # 3. Real dataset canonical classes verify accurately
        assert (
            classify_ad_limit_reason("Placement approval for this variant and segment.")
            == LimitReasonClassification.PURE_CAP_BOILERPLATE
        )
        assert (
            classify_ad_limit_reason(
                "Updated operations approval for inventory for eligible Fold8 switchers. "
                "Availability is local and cannot be transferred."
            )
            == LimitReasonClassification.PURE_CAP_BOILERPLATE
        )
        assert (
            classify_ad_limit_reason(
                "Signed indivisible booking for the next flight: $131 total, one market and ad. "
                "This is the full block price, not a per-arm test fee. Capacity is already "
                "included in the quote. No partial placement."
            )
            == LimitReasonClassification.CLOSED_FORM_INDIVISIBLE
        )
        assert (
            classify_ad_limit_reason(
                "Signed account finance terms for this full $150 booking. Contribution is $10.50 "
                "per qualifying order, after merchandise and fulfillment costs and before the "
                "per-order incentive. Use these terms for this reservation only."
            )
            == LimitReasonClassification.CLOSED_FORM_NV_BUCKET2
        )
        assert (
            classify_ad_limit_reason(
                "Signed placement clearance for the current rollout. The separate New York test "
                "slot is January 28. The agreed media floor is $22 for each arm and the "
                "experiment readout setup is $6 once. Each arm must book 15 distinct eligible "
                "recipients, with 34 available per arm in total and 18 assigned per arm per day. "
                "Allow two days after delivery for fulfillment and eligibility reports. Compute "
                "the result date by adding full delivery days and then full review days to the "
                "start date. The start date is day zero."
            )
            == LimitReasonClassification.CLOSED_FORM_DAY_ZERO
        )

    def test_stage2a_non_stripping_and_case82_multi_date_shared_caps(self) -> None:
        from agent.compiler import compile_deterministic_constraints
        from agent.ingestion import load_dataset

        snap = load_dataset(DATASET_DIR)
        scored_by_id = {r.case_id: r for r in snap.scored_requests}
        req_82 = scored_by_id["case_82"]
        original_q = req_82.question

        # 1. Pre-earliest-effective date (2026-09-28 < 2026-09-29) fails closed to None/earliest
        pre_req = req_82.model_copy(update={"as_of": date(2026, 9, 28)})
        cons_pre = compile_deterministic_constraints(pre_req, ())
        assert req_82.question == original_q  # non-stripping!
        assert len(cons_pre.shared_caps) == 1
        assert set(cons_pre.shared_caps[0].ad_ids) == {"ad_135", "ad_136"}
        assert cons_pre.shared_caps[0].max_spend_usd is None
        assert cons_pre.shared_caps[0].effective_on == date(2026, 9, 29)

        # 2. Mid-effective date (2026-10-01) -> $133, effective_on=2026-09-29
        mid_req = req_82.model_copy(update={"as_of": date(2026, 10, 1)})
        cons_mid = compile_deterministic_constraints(mid_req, ())
        assert cons_mid.shared_caps[0].max_spend_usd == Decimal("133")
        assert cons_mid.shared_caps[0].effective_on == date(2026, 9, 29)

        # 3. Actual case_82 as_of (2026-10-06) -> $110, effective_on=2026-10-05
        cons_now = compile_deterministic_constraints(req_82, ())
        assert cons_now.shared_caps[0].max_spend_usd == Decimal("110")
        assert cons_now.shared_caps[0].effective_on == date(2026, 10, 5)
        assert any(
            lf.fact_type == "shared_cap" and lf.raw_excerpt in original_q
            for lf in cons_now.locked_facts
        )

    def test_stage2a_day_zero_6_of_6_and_dec_jan_rollover(self) -> None:
        from agent.compiler import compile_deterministic_constraints
        from agent.ingestion import load_dataset

        snap = load_dataset(DATASET_DIR)
        scored_by_id = {r.case_id: r for r in snap.scored_requests}
        lims_by_case = _load_active_limits_for_cases(snap, snap.scored_requests)

        expected = {
            "case_50": [("Primary", date(2026, 1, 28), Decimal("50"), date(2026, 1, 31))],
            "case_88": [("Primary", date(2026, 1, 28), Decimal("50"), date(2026, 1, 31))],
            "case_138": [("Primary", date(2026, 12, 10), Decimal("46"), date(2026, 12, 13))],
            "case_426": [("Primary", date(2026, 12, 11), Decimal("46"), date(2026, 12, 13))],
            "case_433": [
                ("Standard", date(2026, 2, 22), Decimal("28"), date(2026, 2, 25)),
                ("Accelerated", date(2026, 2, 22), Decimal("22"), date(2026, 2, 25)),
            ],
            "case_459": [
                ("Standard", date(2026, 2, 22), Decimal("28"), date(2026, 2, 25)),
                ("Accelerated", date(2026, 2, 22), Decimal("22"), date(2026, 2, 25)),
            ],
        }
        for cid, exp_slots in expected.items():
            cons = compile_deterministic_constraints(scored_by_id[cid], lims_by_case[cid])
            assert len(cons.test_slots) == len(exp_slots), f"Mismatch on {cid}"
            for slot, (name, st, cost, dl) in zip(cons.test_slots, exp_slots, strict=True):
                assert slot.slot_name == name
                assert slot.start_date == st
                assert slot.total_cost_usd == cost
                assert slot.test_result_deadline == dl

        # Synthetic Dec -> Jan rollover (Dec 20 -> Jan 5 start, Jan 8 deadline -> 2027!)
        syn_req = MarketingRequest(
            case_id="synth_dec_jan",
            campaign_id="campaign_01",
            question="Use the signed quote and report by Jan 8.",
            as_of=date(2026, 12, 20),
            decision_deadline=date(2026, 12, 23),
            budget_usd=Decimal("160"),
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event="kit_request",
            secondary_metric="cancel_rate",
            secondary_operator="<=",
            secondary_limit_pct=10,
        )
        syn_lim = {
            "limit_id": "ad-limit_9001",
            "scope_id": "scope_9001",
            "ad_id": "ad_01",
            "reason": (
                "Signed placement clearance for the current rollout. "
                "The separate Boston test slot is Jan 5. "
                "The agreed media floor is $20 for each arm and the "
                "experiment readout setup is $0 once. "
                "Each arm must book 15 distinct eligible recipients, with 30 available per arm "
                "in total and 15 assigned per arm per day. Allow two days after delivery for "
                "review reports. Compute the result date by adding full delivery days and then "
                "full review days to the start date. The start date is day zero."
            ),
        }
        cons_syn = compile_deterministic_constraints(syn_req, [syn_lim])
        assert len(cons_syn.test_slots) == 1
        assert cons_syn.test_slots[0].start_date == date(2027, 1, 5)
        assert cons_syn.test_slots[0].test_result_deadline == date(2027, 1, 8)

    def test_knapsack_partial_cohort_bucket2_bucket3_and_dual_stripe(self) -> None:
        from agent.compiler import compile_deterministic_constraints
        from agent.ingestion import load_dataset

        snap = load_dataset(DATASET_DIR)
        scored_by_id = {r.case_id: r for r in snap.scored_requests}
        lims_by_case = _load_active_limits_for_cases(snap, snap.scored_requests)

        # 1. Knapsack case_293 (account-wide only) vs case_442 (per-market 12% cap)
        k293 = compile_deterministic_constraints(scored_by_id["case_293"], lims_by_case["case_293"])
        k442 = compile_deterministic_constraints(scored_by_id["case_442"], lims_by_case["case_442"])
        assert k293.knapsack_problem is not None
        assert k442.knapsack_problem is not None
        assert len(k293.knapsack_problem.bundles) == 3
        assert k293.knapsack_problem.market_level_secondary_cap_pct is None
        assert k442.knapsack_problem.market_level_secondary_cap_pct == Decimal("12")
        assert k293.knapsack_problem.allow_partial_allocation is False
        bundle_opt = next(b for b in k442.knapsack_problem.bundles if len(b.legs) == 2)
        assert bundle_opt.projected_outcomes == 17
        assert sum(leg[2] for leg in bundle_opt.legs) == Decimal("100")

        # 2. PartialCohortBoundRule case_642 vs case_643
        p642 = compile_deterministic_constraints(scored_by_id["case_642"], lims_by_case["case_642"])
        p643 = compile_deterministic_constraints(scored_by_id["case_643"], lims_by_case["case_643"])
        assert p642.partial_cohort_rule is not None and p643.partial_cohort_rule is not None
        assert p642.partial_cohort_rule.cohort_denominator == 100
        assert p642.partial_cohort_rule.adjudicated_count == 98
        assert p642.partial_cohort_rule.unresolved_count == 2
        assert p642.partial_cohort_rule.adjudicated_failures == 0
        assert p643.partial_cohort_rule.adjudicated_failures == 1
        assert p642.partial_cohort_rule.target_language_or_ad_hint == "Spanish"

        # 3. Bucket 2 (10 cases) & Bucket 3 (6 cases) net_value_terms
        b2_count = 0
        b3_count = 0
        for req in snap.scored_requests:
            cons = compile_deterministic_constraints(req, lims_by_case[req.case_id])
            if req.objective == ObjectiveType.NET_VALUE and req.outcome_value_usd is None:
                if any(t.bucket == 2 for t in cons.net_value_terms):
                    b2_count += 1
                    assert cons.net_value_terms[0].incentive_cost_usd == req.incentive_cost_usd
                elif any(t.bucket == 3 for t in cons.net_value_terms):
                    b3_count += 1
        assert b2_count == 10
        assert b3_count == 6

        # 4. Dual Stripe zero_misroutes_required (case_382 & case_429)
        for cid in ("case_382", "case_429"):
            cons = compile_deterministic_constraints(scored_by_id[cid], lims_by_case[cid])
            assert cons.zero_misroutes_required is True

        # 5. Settled-zero (20), min_confirmed_outcomes (40), indivisible (10), priced tests (14)
        sz_cases = 0
        min_out_cases = 0
        indiv_cases = 0
        priced_cases = 0
        for req in snap.scored_requests:
            cons = compile_deterministic_constraints(req, lims_by_case[req.case_id])
            if cons.settled_zero_ads:
                sz_cases += 1
            if cons.min_confirmed_outcomes is not None:
                min_out_cases += 1
            if cons.indivisible_blocks:
                indiv_cases += 1
            if any(lf.fact_type == "priced_creative_test" for lf in cons.locked_facts):
                priced_cases += 1
        assert sz_cases == 20
        assert min_out_cases == 40
        assert indiv_cases == 10
        assert priced_cases == 14

    def test_creative_compliance_unresolved_conditions_and_stage2c_guards(self) -> None:
        from agent.compiler import compile_deterministic_constraints, validate_compiled_constraints
        from agent.ingestion import load_dataset

        snap = load_dataset(DATASET_DIR)
        scored_by_id = {r.case_id: r for r in snap.scored_requests}
        lims_by_case = _load_active_limits_for_cases(snap, snap.scored_requests)

        # Crop vs full-lock (case_638 vs case_639)
        c638 = compile_deterministic_constraints(scored_by_id["case_638"], lims_by_case["case_638"])
        c639 = compile_deterministic_constraints(scored_by_id["case_639"], lims_by_case["case_639"])
        assert any(
            r.allows_crop and r.requires_margin_strips for r in c638.creative_compliance_rules
        )
        assert any(
            r.forbids_crop_full_lock and r.requires_margin_strips
            for r in c639.creative_compliance_rules
        )
        assert any(u.requires_workload == WorkloadId.AI_02A for u in c638.unresolved_conditions)
        assert any(u.requires_workload == WorkloadId.AI_02A for u in c639.unresolved_conditions)

        # Media-count & CTA & language extraction
        c570 = compile_deterministic_constraints(scored_by_id["case_570"], lims_by_case["case_570"])
        assert any(
            r.required_media_count == 0 and r.required_cta == "Install Now"
            for r in c570.creative_compliance_rules
        )
        c188 = compile_deterministic_constraints(scored_by_id["case_188"], lims_by_case["case_188"])
        assert any(r.required_media_count == 1 for r in c188.creative_compliance_rules)
        c455 = compile_deterministic_constraints(scored_by_id["case_455"], lims_by_case["case_455"])
        assert any(r.required_language == "Telugu" for r in c455.creative_compliance_rules)

        # Peer creative idea, new creative brief, video edit flags
        c275 = compile_deterministic_constraints(scored_by_id["case_275"], lims_by_case["case_275"])
        assert c275.new_creative_brief_requested is True
        assert c275.peer_creative_idea_requested is True
        c71 = compile_deterministic_constraints(scored_by_id["case_71"], lims_by_case["case_71"])
        assert c71.video_edit_requested is True
        assert any(u.requires_workload == WorkloadId.AI_02A for u in c71.unresolved_conditions)

        # Measurement definitions preserved in locked_facts
        c164 = compile_deterministic_constraints(
            scored_by_id["case_164"],
            lims_by_case["case_164"],
            measurement_defs=(
                "Operational dashboard export. Rolling 14-day request submissions.",
                "Planning deck labels this result as ad_01 across two delivery records.",
            ),
        )
        assert any(lf.fact_type == "tier2_measurement_definition" for lf in c164.locked_facts)
        assert any(lf.fact_type == "funnel_planning_attribution" for lf in c164.locked_facts)

        # Stage 2C validation passes across ALL 500 scored + 37 sample requests
        all_lims = _load_active_limits_for_cases(snap, snap.scored_requests + snap.sample_requests)
        for req in snap.scored_requests + snap.sample_requests:
            cons = compile_deterministic_constraints(req, all_lims[req.case_id])
            validated = validate_compiled_constraints(req, cons)
            assert validated == cons

        # Stage 2C rejects tampered CaseConstraintSet that silently drops high-risk tokens
        tampered = CaseConstraintSet(case_id="case_642")
        with pytest.raises(ValueError, match="high-risk|unresolved|parity|guard"):
            validate_compiled_constraints(scored_by_id["case_642"], tampered)

        # Stage 2C rejects invalid ad_id not in valid_ad_ids
        c82 = compile_deterministic_constraints(scored_by_id["case_82"], lims_by_case["case_82"])
        with pytest.raises(ValueError, match="ad_id|valid_ad_ids"):
            validate_compiled_constraints(
                scored_by_id["case_82"], c82, valid_ad_ids=("ad_01", "ad_02")
            )

        # Adversarial negation/exception emits UnresolvedCondition (never silent clear)
        adv_req = MarketingRequest(
            case_id="adv_q_neg",
            campaign_id="campaign_01",
            question="Require fewer than 9 confirmed outcomes, except never fund ad_01.",
            as_of=date(2026, 1, 10),
            decision_deadline=date(2026, 1, 13),
            budget_usd=Decimal("100"),
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event="kit_request",
            secondary_metric="reject_rate",
            secondary_operator="<=",
            secondary_limit_pct=10,
        )
        cons_adv = compile_deterministic_constraints(adv_req, ())
        assert cons_adv.min_confirmed_outcomes is None
        assert any(
            isinstance(u, UnresolvedCondition) and u.requires_workload == WorkloadId.AI_01_Q
            for u in cons_adv.unresolved_conditions
        )
        assert validate_compiled_constraints(adv_req, cons_adv) == cons_adv

    def test_edge_paths_ingestion_knowledge_and_stage2c_parity_rejections(
        self, tmp_path: Path
    ) -> None:
        from agent.compiler import compile_deterministic_constraints, validate_compiled_constraints
        from agent.ingestion import load_dataset
        from agent.knowledge import compile_all_campaign_briefs, resolve_request_with_knowledge

        snap = load_dataset(DATASET_DIR)
        compiled = compile_all_campaign_briefs(snap.raw_briefs)
        ck04 = compiled["campaign_04"]

        # Knowledge edge errors & warnings
        req_mismatch = MarketingRequest(
            case_id="m1",
            campaign_id="campaign_01",
            question="Q",
            as_of=date(2026, 12, 14),
            decision_deadline=date(2026, 12, 16),
            budget_usd=Decimal("100"),
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event="ev",
            secondary_metric="sm",
            secondary_operator="<=",
            secondary_limit_pct=10,
        )
        with pytest.raises(ValueError, match="mismatch"):
            resolve_request_with_knowledge(req_mismatch, ck04)

        req_over = MarketingRequest(
            case_id="m2",
            campaign_id="campaign_04",
            question="Q",
            as_of=date(2026, 12, 21),
            decision_deadline=date(2026, 12, 22),
            budget_usd=Decimal("900"),
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event="ev",
            secondary_metric="sm",
            secondary_operator="<=",
            secondary_limit_pct=10,
        )
        _, warnings_over = resolve_request_with_knowledge(req_over, ck04)
        assert len(warnings_over) == 3

        # Bucket 1 net_value with valid_ad_ids & Bucket 3 future-effective check
        req_b1 = next(
            r
            for r in snap.scored_requests
            if r.objective == ObjectiveType.NET_VALUE and r.outcome_value_usd is not None
        )
        cons_b1 = compile_deterministic_constraints(req_b1, (), valid_ad_ids=("ad_50", "ad_51"))
        assert len(cons_b1.net_value_terms) == 2 and cons_b1.net_value_terms[0].bucket == 1

        req_b3 = next(r for r in snap.scored_requests if r.case_id == "case_36")
        cons_b3_pre = compile_deterministic_constraints(
            req_b3.model_copy(update={"as_of": date(2026, 12, 14)}), ()
        )
        assert cons_b3_pre.net_value_terms == ()
        assert any(
            "b3_future_effective" in u.condition_id for u in cons_b3_pre.unresolved_conditions
        )

        # Stage 2C high-risk parity rejections on tampered empty CaseConstraintSet
        for bad_q in (
            "Allocate $999 to the winner.",
            "Enforce 33% cap.",
            "Effective on 2026-12-31.",
            "Book at most one block.",
            "Apply top crop only.",
            "Fund except weekend.",
        ):
            bad_req = MarketingRequest(
                case_id="bad_parity",
                campaign_id="campaign_01",
                question=bad_q,
                as_of=date(2026, 1, 10),
                decision_deadline=date(2026, 1, 12),
                budget_usd=Decimal("100"),
                objective=ObjectiveType.COST_PER_OUTCOME,
                success_event="ev",
                secondary_metric="sm",
                secondary_operator="<=",
                secondary_limit_pct=10,
            )
            with pytest.raises(ValueError, match="high-risk parity"):
                validate_compiled_constraints(bad_req, CaseConstraintSet(case_id="bad_parity"))

        # Ingestion extra error paths: missing campaign brief for request & duplicate PK
        ds = _copy_shuffled_dataset(tmp_path, seed=77)
        con_out = sqlite3.connect(ds / "outcome_reports.sqlite")
        con_out.execute("UPDATE outcome_reports SET delivery_id='delivery_missing' WHERE rowid=1")
        con_out.commit()
        con_out.close()
        with pytest.raises(ValueError, match="outcome_reports.delivery_id"):
            load_dataset(ds, validate_references=True)

        (ds / "campaign_briefs" / "ikea.md").unlink()
        with pytest.raises(ValueError, match="campaign_01"):
            load_dataset(_copy_briefless(ds), validate_references=True)


def _copy_briefless(ds: Path) -> Path:
    con_deliv = sqlite3.connect(
        f"file:{(ds / 'delivery_report.sqlite').as_posix()}?mode=ro", uri=True
    )
    valid_did = con_deliv.execute("SELECT delivery_id FROM delivery_report LIMIT 1").fetchone()[0]
    con_deliv.close()
    con_out = sqlite3.connect(ds / "outcome_reports.sqlite")
    con_out.execute(
        "UPDATE outcome_reports SET delivery_id=? WHERE delivery_id='delivery_missing'",
        (valid_did,),
    )
    con_out.commit()
    con_out.close()
    return ds
