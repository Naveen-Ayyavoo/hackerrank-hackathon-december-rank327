"""Comprehensive TDD contract tests for UOCA-v3.2 typed data models (P0.2)."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import pytest
from agent.models import (
    OFFICIAL_OUTPUT_COLUMNS,
    WORKLOAD_MAX_BATCH_SIZE,
    AllocationDecision,
    AllocationOutputRecord,
    BatchEnvelope,
    BatchItem,
    BatchResultItem,
    CampaignKnowledge,
    CaseConstraintSet,
    CaseEvidenceContext,
    CaseTrace,
    CheckMode,
    ComparisonOperator,
    ComparisonOutputRecord,
    ComparisonSummary,
    ComplianceState,
    ConfidenceLevel,
    CreativeComplianceRule,
    CreativeComplianceVerdict,
    CreativeRecommendationOutputRecord,
    DecisionLedger,
    DecisionMetricOutputRecord,
    DeliveryEvidence,
    EligibleCandidate,
    EvaluateComparisonInput,
    EvaluateComparisonOutput,
    EvaluationVerdictContract,
    EvidenceProvenance,
    EvidenceRefOutputRecord,
    ExcerptSpan,
    ExperimentFeasibility,
    IndivisibleBlockSpec,
    InspectCreativeInput,
    InspectCreativeOutput,
    KnapsackBundleOption,
    KnapsackSpec,
    LockedFact,
    MarketingRequest,
    MetricStatus,
    MetricValue,
    NetValueTerm,
    ObjectiveType,
    OrderedMediaAsset,
    PartialCohortBoundRule,
    PlanRecord,
    PooledDeliveryResult,
    PrimaryMetricOutput,
    QueryPerformanceInput,
    QueryPerformanceOutput,
    RetrieveBriefInput,
    RetrieveBriefOutput,
    RuntimeMode,
    ScopeRef,
    SecondaryMetricCheck,
    SecondaryMetricOutput,
    SharedCapRule,
    SourceTier,
    TestSlotSpec,
    ToolCallTrace,
    UnresolvedCondition,
    VideoSegmentStat,
    VisualObservationCard,
    WorkloadId,
)
from pydantic import ValidationError

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODELS_PATH = CODE_DIR / "agent" / "models.py"
VALID_SHA256 = "a" * 64


def _make_span(field_name: str = "about_summary", start: int = 0, end: int = 12) -> ExcerptSpan:
    text = "Sample text!"[: end - start] if end - start <= 12 else "x" * (end - start)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return ExcerptSpan(
        field_name=field_name,
        start_char=start,
        end_char=end,
        text=text,
        excerpt_sha256=digest,
    )


def _make_batch_item(
    item_id: str,
    workload_id: WorkloadId,
    campaign_id: str,
    asset_sha: str | None = None,
    mirror_key: str | None = None,
) -> BatchItem:
    return BatchItem(
        item_id=item_id,
        workload_id=workload_id,
        campaign_ids=frozenset({campaign_id}),
        asset_sha256s=frozenset({asset_sha}) if asset_sha else frozenset(),
        mirror_keys=frozenset({mirror_key}) if mirror_key else frozenset(),
        payload={"question": f"Q for {item_id}"},
    )


def _make_decision_ledger(
    *,
    budget_usd: Decimal = Decimal("100.00"),
    allocations: tuple[AllocationDecision, ...] = (
        AllocationDecision(
            ad_variant_id="ad_12",
            scope_id="scope_110",
            allocation_usd=Decimal("12.34"),
        ),
    ),
    unallocated_budget_usd: Decimal = Decimal("87.66"),
    derived_figures: dict[str, object] | None = None,
) -> DecisionLedger:
    return DecisionLedger(
        case_id="case_01",
        budget_usd=budget_usd,
        pooled_deliveries=(
            PooledDeliveryResult(
                ad_id="ad_12",
                scope_id="scope_110",
                pooled_delivery_ids=("delivery_01",),
                spend_usd=Decimal("55.00"),
                outcome_count=6,
                primary_metric=MetricValue(
                    name="cost_per_outcome",
                    value=Decimal("9.17"),
                    unit="USD",
                    status=MetricStatus.CONFIRMED,
                ),
                secondary_metric=SecondaryMetricCheck(
                    name="seven_day_uninstall_rate",
                    value=4.0,
                    unit="percent",
                    status=MetricStatus.CONFIRMED,
                    operator=ComparisonOperator.LE,
                    limit=10.0,
                    meets_limit=True,
                    numerator=1,
                    denominator=25,
                ),
            ),
        ),
        allocations=allocations,
        unallocated_budget_usd=unallocated_budget_usd,
        derived_figures=(
            derived_figures
            if derived_figures is not None
            else {"usd": Decimal("12.34"), "headroom": Decimal("87.66")}
        ),
    )


# ---------------------------------------------------------------------------
# 1. Schema Validation & Malformed Input Rejection
# ---------------------------------------------------------------------------


class TestSchemaValidationAndMalformedRejection:
    def test_missing_required_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MarketingRequest(case_id="case_01")  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            AllocationOutputRecord(ad_variant_id="ad_12")  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            PlanRecord(case_id="case_01", unallocated_budget_usd=Decimal("0"))  # type: ignore[call-arg]

    def test_wrong_types_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ScopeRef(scope_id=123)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            PrimaryMetricOutput(
                name="cost_per_outcome",
                value="not-a-number",  # type: ignore[arg-type]
                unit="USD",
                status=MetricStatus.CONFIRMED,
            )

    @pytest.mark.parametrize("bad_bool", [True, False])
    def test_bool_rejected_where_numeric_expected(self, bad_bool: bool) -> None:
        with pytest.raises(ValidationError):
            AllocationOutputRecord(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                allocation_usd=bad_bool,  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            MarketingRequest(
                case_id="case_01",
                campaign_id="campaign_03",
                question="Test?",
                as_of="2026-06-05",
                decision_deadline="2026-06-07",
                budget_usd=bad_bool,  # type: ignore[arg-type]
                objective=ObjectiveType.COST_PER_OUTCOME,
                success_event="order",
                secondary_metric="uninstall_rate",
                secondary_operator=ComparisonOperator.LE,
                secondary_limit_pct=10,
            )
        with pytest.raises(ValidationError):
            PrimaryMetricOutput(
                name="max_confirmed_outcomes",
                value=bad_bool,  # type: ignore[arg-type]
                unit="count",
                status=MetricStatus.CONFIRMED,
            )
        with pytest.raises(ValidationError):
            SecondaryMetricOutput(
                name="rate",
                value=1.0,
                unit="percent",
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=bad_bool,  # type: ignore[arg-type]
                meets_limit=True,
            )
        with pytest.raises(ValidationError):
            VisualObservationCard(
                cache_key="k1",
                ad_id="ad_1",
                start_ms=bad_bool,  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            ExcerptSpan(
                field_name="about",
                start_char=bad_bool,  # type: ignore[arg-type]
                end_char=5,
                text="hello",
                excerpt_sha256=VALID_SHA256,
            )

    @pytest.mark.parametrize(
        "bad_val",
        [
            Decimal("NaN"),
            Decimal("Infinity"),
            Decimal("-Infinity"),
            float("nan"),
            float("inf"),
            "NaN",
            "inf",
        ],
    )
    def test_nan_and_infinity_monetary_values_rejected(self, bad_val: object) -> None:
        with pytest.raises(ValidationError):
            AllocationOutputRecord(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                allocation_usd=bad_val,  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            PrimaryMetricOutput(
                name="cost_per_outcome",
                value=bad_val,  # type: ignore[arg-type]
                unit="USD",
                status=MetricStatus.CONFIRMED,
            )

    def test_negative_budget_and_allocation_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AllocationOutputRecord(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                allocation_usd=Decimal("-0.01"),
            )
        with pytest.raises(ValidationError):
            MarketingRequest(
                case_id="case_01",
                campaign_id="campaign_03",
                question="Test?",
                as_of="2026-06-05",
                decision_deadline="2026-06-07",
                budget_usd=Decimal("-10"),
                objective=ObjectiveType.COST_PER_OUTCOME,
                success_event="order",
                secondary_metric="uninstall_rate",
                secondary_operator=ComparisonOperator.LE,
                secondary_limit_pct=10,
            )
        with pytest.raises(ValidationError):
            PlanRecord(
                case_id="case_01",
                unallocated_budget_usd=Decimal("-1"),
                rationale="Negative unallocated invalid.",
            )

    @pytest.mark.parametrize(
        "bad_date",
        ["2026-02-30", "2026-13-01", "06/05/2026", "not-a-date", "20260605", 12345, True],
    )
    def test_invalid_as_of_dates_rejected(self, bad_date: object) -> None:
        with pytest.raises(ValidationError):
            MarketingRequest(
                case_id="case_01",
                campaign_id="campaign_03",
                question="Test?",
                as_of=bad_date,  # type: ignore[arg-type]
                decision_deadline="2026-06-07",
                budget_usd=Decimal("100"),
                objective=ObjectiveType.COST_PER_OUTCOME,
                success_event="order",
                secondary_metric="uninstall_rate",
                secondary_operator=ComparisonOperator.LE,
                secondary_limit_pct=10,
            )

    def test_decision_deadline_before_as_of_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MarketingRequest(
                case_id="case_01",
                campaign_id="campaign_03",
                question="Test?",
                as_of="2026-06-07",
                decision_deadline="2026-06-05",
                budget_usd=Decimal("100"),
                objective=ObjectiveType.COST_PER_OUTCOME,
                success_event="order",
                secondary_metric="uninstall_rate",
                secondary_operator=ComparisonOperator.LE,
                secondary_limit_pct=10,
            )

    @pytest.mark.parametrize(
        ("workload_id", "max_size"),
        [
            (WorkloadId.AI_01_Q, 8),
            (WorkloadId.AI_01_L, 8),
            (WorkloadId.AI_02A, 1),
            (WorkloadId.AI_02B, 4),
            (WorkloadId.AI_02C, 1),
            (WorkloadId.AI_03, 1),
        ],
    )
    def test_batch_size_limits_enforced(self, workload_id: WorkloadId, max_size: int) -> None:
        assert WORKLOAD_MAX_BATCH_SIZE[workload_id] == max_size
        ok_items = tuple(
            _make_batch_item(f"item_{i}", workload_id, f"campaign_{i:02d}") for i in range(max_size)
        )
        env = BatchEnvelope(batch_id="b_ok", workload_id=workload_id, items=ok_items)
        assert len(env.items) == max_size

        over_items = tuple(
            _make_batch_item(f"item_{i}", workload_id, f"campaign_{i:02d}")
            for i in range(max_size + 1)
        )
        with pytest.raises(ValidationError):
            BatchEnvelope(batch_id="b_over", workload_id=workload_id, items=over_items)

    def test_empty_and_duplicate_item_id_in_batch_envelope_rejected(self) -> None:
        with pytest.raises(ValidationError):
            BatchEnvelope(batch_id="b_empty", workload_id=WorkloadId.AI_01_Q, items=())

        item1 = _make_batch_item("dup_id", WorkloadId.AI_01_Q, "campaign_01")
        item2 = _make_batch_item("dup_id", WorkloadId.AI_01_Q, "campaign_02")
        with pytest.raises(ValidationError):
            BatchEnvelope(batch_id="b_dup", workload_id=WorkloadId.AI_01_Q, items=(item1, item2))

        with pytest.raises(ValidationError):
            BatchEnvelope(
                batch_id="b_dup_res",
                workload_id=WorkloadId.AI_01_Q,
                items=(_make_batch_item("it_1", WorkloadId.AI_01_Q, "campaign_01"),),
                results=(
                    BatchResultItem(item_id="it_1", status="ok", output={"parsed": True}),
                    BatchResultItem(item_id="it_1", status="ok", output={"parsed": True}),
                ),
            )

    def test_batch_anti_contamination_rejects_same_campaign_or_asset(self) -> None:
        i1 = _make_batch_item("it_1", WorkloadId.AI_01_Q, "campaign_01", asset_sha="hash_a")
        i2 = _make_batch_item("it_2", WorkloadId.AI_01_Q, "campaign_01", asset_sha="hash_b")
        with pytest.raises(ValidationError):
            BatchEnvelope(batch_id="b_same_camp", workload_id=WorkloadId.AI_01_Q, items=(i1, i2))

        i3 = _make_batch_item("it_3", WorkloadId.AI_02B, "campaign_01", asset_sha="same_sha")
        i4 = _make_batch_item("it_4", WorkloadId.AI_02B, "campaign_02", asset_sha="same_sha")
        with pytest.raises(ValidationError):
            BatchEnvelope(batch_id="b_same_asset", workload_id=WorkloadId.AI_02B, items=(i3, i4))


# ---------------------------------------------------------------------------
# 2. Official JSON Serialization & Round-Trip Against Real Sample Output
# ---------------------------------------------------------------------------


class TestOfficialSerializationAndSampleRoundTrip:
    def test_official_output_columns_match_dataset_output_csv(self) -> None:
        header_line = (DATASET_DIR / "output.csv").read_text(encoding="utf-8").splitlines()[0]
        assert tuple(header_line.split(",")) == OFFICIAL_OUTPUT_COLUMNS
        assert len(OFFICIAL_OUTPUT_COLUMNS) == 8

    def test_empty_json_arrays_serialize_as_compact_brackets(self) -> None:
        rec = PlanRecord(
            case_id="case_99",
            allocations=(),
            unallocated_budget_usd=Decimal("100"),
            decision_metrics=(),
            creative_recommendations=(),
            comparisons=(),
            evidence_refs=(),
            rationale="Insufficient settled evidence; hold entire $100.",
        )
        row = rec.to_csv_row()
        assert tuple(row.keys()) == OFFICIAL_OUTPUT_COLUMNS
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            assert row[col] == "[]"
            assert "\n" not in row[col]
            assert "\r" not in row[col]
        assert PlanRecord.from_csv_row(row) == rec

    def test_output_json_md_examples_round_trip(self) -> None:
        alloc = AllocationOutputRecord(
            ad_variant_id="ad_12",
            scope=ScopeRef(scope_id="scope_110"),
            allocation_usd=Decimal("55"),
        )
        assert alloc.model_dump(mode="json") == {
            "ad_variant_id": "ad_12",
            "scope": {"scope_id": "scope_110"},
            "allocation_usd": 55,
        }

        dm = DecisionMetricOutputRecord(
            ad_variant_id="ad_12",
            scope=ScopeRef(scope_id="scope_110"),
            primary=PrimaryMetricOutput(
                name="cost_per_outcome",
                value=9,
                unit="USD",
                status=MetricStatus.CONFIRMED,
            ),
            secondary=SecondaryMetricOutput(
                name="seven_day_uninstall_rate",
                value=4,
                unit="percent",
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=10,
                meets_limit=True,
            ),
        )
        dm_json = json.loads(dm.model_dump_json())
        assert "spend_usd" not in dm_json
        assert "qualifying_outcomes" not in dm_json
        assert "numerator" not in dm_json["secondary"]
        assert "denominator" not in dm_json["secondary"]
        assert DecisionMetricOutputRecord.model_validate(dm_json) == dm

    def test_all_37_sample_output_rows_validate_and_round_trip(self) -> None:
        sample_csv = DATASET_DIR / "sample_output.csv"
        with sample_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 37
        for raw_row in rows:
            plan = PlanRecord.from_csv_row(raw_row)
            emitted = plan.to_csv_row()
            assert tuple(emitted.keys()) == OFFICIAL_OUTPUT_COLUMNS
            for col in OFFICIAL_OUTPUT_COLUMNS:
                assert "\n" not in emitted[col]
                assert "\r" not in emitted[col]
            assert PlanRecord.from_csv_row(emitted) == plan


# ---------------------------------------------------------------------------
# 3. Null vs Numeric Zero Semantics & Optional vs Mandatory Nullable Fields
# ---------------------------------------------------------------------------


class TestNullVsZeroAndOptionalSemantics:
    def test_confirmed_zero_serializes_as_numeric_zero(self) -> None:
        pm = PrimaryMetricOutput(
            name="max_confirmed_outcomes",
            value=0,
            unit="count",
            status=MetricStatus.CONFIRMED,
        )
        dumped = json.loads(pm.model_dump_json())
        assert dumped["value"] == 0
        assert type(dumped["value"]) is int

        sm = SecondaryMetricOutput(
            name="live_mode_misrouting_rate",
            value=0,
            unit="percent",
            status=MetricStatus.CONFIRMED,
            operator=ComparisonOperator.LE,
            limit=0,
            meets_limit=True,
            numerator=0,
            denominator=20,
        )
        sm_dumped = json.loads(sm.model_dump_json())
        assert sm_dumped["value"] == 0
        assert sm_dumped["numerator"] == 0
        assert sm_dumped["meets_limit"] is True

    @pytest.mark.parametrize("status", [MetricStatus.PENDING, MetricStatus.UNAVAILABLE])
    def test_pending_and_unavailable_serialize_as_explicit_null(self, status: MetricStatus) -> None:
        pm = PrimaryMetricOutput(name="cost_per_outcome", value=None, unit="USD", status=status)
        pm_raw = pm.model_dump_json()
        pm_dict = json.loads(pm_raw)
        assert "value" in pm_dict
        assert pm_dict["value"] is None

        sm = SecondaryMetricOutput(
            name="seven_day_uninstall_rate",
            value=None,
            unit="percent",
            status=status,
            operator=ComparisonOperator.LE,
            limit=10,
            meets_limit=None,
        )
        sm_dict = json.loads(sm.model_dump_json())
        assert "value" in sm_dict and sm_dict["value"] is None
        assert "meets_limit" in sm_dict and sm_dict["meets_limit"] is None
        assert "numerator" not in sm_dict
        assert "denominator" not in sm_dict

        with pytest.raises(ValidationError):
            PrimaryMetricOutput(name="cost_per_outcome", value=5, unit="USD", status=status)
        with pytest.raises(ValidationError):
            SecondaryMetricOutput(
                name="rate",
                value=None,
                unit="percent",
                status=status,
                operator=ComparisonOperator.LE,
                limit=10,
                meets_limit=True,
            )

    def test_confirmed_rejects_null_value_and_null_meets_limit(self) -> None:
        with pytest.raises(ValidationError):
            PrimaryMetricOutput(
                name="cost_per_outcome",
                value=None,
                unit="USD",
                status=MetricStatus.CONFIRMED,
            )
        with pytest.raises(ValidationError):
            SecondaryMetricOutput(
                name="rate",
                value=4.0,
                unit="percent",
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=10,
                meets_limit=None,
            )

    def test_creative_brief_null_ad_id_and_proposed_null_comparison_id(self) -> None:
        brief = CreativeRecommendationOutputRecord(
            ad_variant_id=None,
            element="new still concept",
            proposed_change="Create a fresh product still with clear headline.",
        )
        brief_dict = json.loads(brief.model_dump_json())
        assert "ad_variant_id" in brief_dict and brief_dict["ad_variant_id"] is None
        assert "reference" not in brief_dict
        assert "reason" not in brief_dict
        assert "source_id" not in brief_dict

        prop = ComparisonOutputRecord(
            status="proposed",
            comparison_id=None,
            arms=("current", "edited"),
            varied=("opening scene",),
            held_fixed=("audience", "copy"),
            decision_rule="Switch if CPO improves and secondary <= 10%.",
        )
        prop_dict = json.loads(prop.model_dump_json())
        assert "comparison_id" in prop_dict and prop_dict["comparison_id"] is None
        assert "finding" not in prop_dict
        assert "estimated_cost_usd" not in prop_dict
        assert "fits_deadline" not in prop_dict

        with pytest.raises(ValidationError):
            ComparisonOutputRecord(
                status="proposed",
                comparison_id="ab-test_01",
                arms=("a", "b"),
                varied=("x",),
                held_fixed=("y",),
            )
        with pytest.raises(ValidationError):
            ComparisonOutputRecord(
                status="analyzed",
                comparison_id=None,
                arms=("a", "b"),
                varied=("x",),
                held_fixed=("y",),
            )


# ---------------------------------------------------------------------------
# 4. Monetary Precision (Decimal Preserved, Exact Conservation, JSON Numbers)
# ---------------------------------------------------------------------------


class TestMonetaryPrecision:
    def test_decimal_preserved_across_all_monetary_fields(self) -> None:
        req = MarketingRequest(
            case_id="case_frac",
            campaign_id="campaign_01",
            question="Test?",
            as_of="2026-05-01",
            decision_deadline="2026-05-03",
            budget_usd=Decimal("100.00"),
            objective=ObjectiveType.NET_VALUE,
            success_event="order",
            outcome_value_usd=Decimal("24.55"),
            incentive_cost_usd=Decimal("3.25"),
            secondary_metric="return_rate",
            secondary_operator=ComparisonOperator.LE,
            secondary_limit_pct=8,
        )
        assert isinstance(req.budget_usd, Decimal)
        assert req.budget_usd == Decimal("100.00")
        assert isinstance(req.outcome_value_usd, Decimal)
        assert req.outcome_value_usd == Decimal("24.55")
        assert isinstance(req.incentive_cost_usd, Decimal)
        assert req.incentive_cost_usd == Decimal("3.25")

        alloc = AllocationOutputRecord(
            ad_variant_id="ad_01",
            scope=ScopeRef(scope_id="scope_01"),
            allocation_usd=Decimal("12.34"),
        )
        assert isinstance(alloc.allocation_usd, Decimal)
        assert alloc.allocation_usd == Decimal("12.34")

        plan = PlanRecord(
            case_id="case_frac",
            allocations=(alloc,),
            unallocated_budget_usd=Decimal("87.66"),
            rationale="Fractional split.",
        )
        assert isinstance(plan.unallocated_budget_usd, Decimal)
        assert plan.unallocated_budget_usd == Decimal("87.66")
        assert alloc.allocation_usd + plan.unallocated_budget_usd == Decimal("100.00")

        dm = DecisionMetricOutputRecord(
            ad_variant_id="ad_01",
            scope=ScopeRef(scope_id="scope_01"),
            spend_usd=Decimal("55.25"),
            qualifying_outcomes=5,
            primary=PrimaryMetricOutput(
                name="cost_per_outcome",
                value=Decimal("11.05"),
                unit="USD",
                status=MetricStatus.CONFIRMED,
            ),
            secondary=SecondaryMetricOutput(
                name="return_rate",
                value=4.0,
                unit="percent",
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=8.0,
                meets_limit=True,
            ),
        )
        assert isinstance(dm.spend_usd, Decimal)
        assert dm.spend_usd == Decimal("55.25")

        cap_rule = SharedCapRule(
            cap_id="cap_1",
            ad_ids=("ad_01",),
            max_spend_usd=Decimal("65.50"),
        )
        assert isinstance(cap_rule.max_spend_usd, Decimal)
        assert cap_rule.max_spend_usd == Decimal("65.50")

        comp = ComparisonOutputRecord(
            status="proposed",
            comparison_id=None,
            arms=("a", "b"),
            varied=("v",),
            held_fixed=("h",),
            estimated_cost_usd=Decimal("42.75"),
            available_for_test_usd=Decimal("44.91"),
            fits_budget=True,
            fits_deadline=True,
            decision_rule="Switch if better.",
        )
        assert isinstance(comp.estimated_cost_usd, Decimal)
        assert comp.estimated_cost_usd == Decimal("42.75")
        assert isinstance(comp.available_for_test_usd, Decimal)
        assert comp.available_for_test_usd == Decimal("44.91")

        # JSON output MUST encode monetary fields as JSON numbers, NOT quoted strings!
        comp_raw = comp.model_dump_json()
        assert '"estimated_cost_usd":42.75' in comp_raw or '"estimated_cost_usd": 42.75' in comp_raw
        assert '"estimated_cost_usd":"42.75"' not in comp_raw
        alloc_dict = json.loads(alloc.model_dump_json())
        assert isinstance(alloc_dict["allocation_usd"], float)
        assert alloc_dict["allocation_usd"] == 12.34

        csv_row = plan.to_csv_row()
        assert csv_row["unallocated_budget_usd"] == "87.66"
        assert '"allocation_usd":12.34' in csv_row["allocations_json"]

    def test_decision_ledger_enforces_exact_decimal_budget_conservation(self) -> None:
        ledger = _make_decision_ledger(
            budget_usd=Decimal("100.00"),
            allocations=(
                AllocationDecision(
                    ad_variant_id="ad_12",
                    scope_id="scope_110",
                    allocation_usd=Decimal("12.34"),
                ),
            ),
            unallocated_budget_usd=Decimal("87.66"),
        )
        assert ledger.total_allocated_usd == Decimal("12.34")

        with pytest.raises(ValidationError):
            _make_decision_ledger(
                budget_usd=Decimal("100.00"),
                allocations=(
                    AllocationDecision(
                        ad_variant_id="ad_12",
                        scope_id="scope_110",
                        allocation_usd=Decimal("12.34"),
                    ),
                ),
                unallocated_budget_usd=Decimal("87.65"),
            )


# ---------------------------------------------------------------------------
# 5. Deep Immutability of DecisionLedger and Nested Contracts
# ---------------------------------------------------------------------------


class TestDeepImmutability:
    def test_decision_ledger_top_level_and_nested_mutations_fail(self) -> None:
        raw_derived = {"usd": Decimal("12.34"), "nested": {"items": [1, 2]}}
        ledger = _make_decision_ledger(derived_figures=raw_derived)

        # Mutating caller dict after creation must NOT affect ledger
        raw_derived["usd"] = Decimal("999.99")
        assert ledger.derived_figures["usd"] == Decimal("12.34")

        with pytest.raises(ValidationError):
            ledger.unallocated_budget_usd = Decimal("0")  # type: ignore[misc]

        assert isinstance(ledger.allocations, tuple)
        with pytest.raises((TypeError, AttributeError)):
            ledger.allocations.append(ledger.allocations[0])  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            ledger.allocations[0] = ledger.allocations[0]  # type: ignore[index]

        assert isinstance(ledger.derived_figures, MappingProxyType)
        with pytest.raises(TypeError):
            ledger.derived_figures["usd"] = Decimal("0")  # type: ignore[index]
        with pytest.raises(TypeError):
            ledger.derived_figures["new_key"] = 42  # type: ignore[index]
        with pytest.raises(TypeError):
            del ledger.derived_figures["usd"]  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            ledger.derived_figures["nested"]["x"] = 99  # type: ignore[index]
        with pytest.raises((TypeError, AttributeError)):
            ledger.derived_figures["nested"]["items"].append(3)  # type: ignore[attr-defined]

    def test_nested_contracts_immutability(self) -> None:
        ck = CampaignKnowledge(
            campaign_id="campaign_01",
            source_path="campaign_briefs/ikea.md",
            file_sha256=VALID_SHA256,
            raw_bytes=1200,
            title="IKEA Brief",
            about_summary="Wall anchoring kits.",
            default_primary_metric="cost_per_outcome",
            default_objective_inferred=ObjectiveType.COST_PER_OUTCOME,
            qualifying_outcome_desc="Confirmed kit request.",
            default_total_budget_usd=Decimal("200"),
            default_testing_allowance_desc="$50 test allowance",
            default_decision_deadline="Within 48 hours",
            zero_count_rule="standard_cpo_unavailable_if_zero",
            dedup_unit="kit_request",
            attribution_window_text="3 days",
            unresolved_ambiguities=("none",),
            excerpt_spans={"about_summary": _make_span()},
        )
        assert isinstance(ck.excerpt_spans, MappingProxyType)
        with pytest.raises(TypeError):
            ck.excerpt_spans["about_summary"] = _make_span()  # type: ignore[index]
        with pytest.raises(TypeError):
            ck.excerpt_spans["extra"] = _make_span()  # type: ignore[index]


# ---------------------------------------------------------------------------
# 6. Evidence Provenance & ExcerptSpan
# ---------------------------------------------------------------------------


class TestEvidenceProvenanceAndExcerptSpan:
    def test_excerpt_span_offsets_and_sha256_validation(self) -> None:
        span = _make_span("about_summary", 0, 10)
        assert span.start_char == 0
        assert span.end_char == 10

        with pytest.raises(ValidationError):
            ExcerptSpan(
                field_name="about",
                start_char=-1,
                end_char=5,
                text="hello",
                excerpt_sha256=VALID_SHA256,
            )
        with pytest.raises(ValidationError):
            ExcerptSpan(
                field_name="about",
                start_char=5,
                end_char=5,
                text="x",
                excerpt_sha256=VALID_SHA256,
            )
        with pytest.raises(ValidationError):
            ExcerptSpan(
                field_name="about",
                start_char=8,
                end_char=5,
                text="x",
                excerpt_sha256=VALID_SHA256,
            )
        for bad_hash in ["", "not-hex", "a" * 63, "g" * 64]:
            with pytest.raises(ValidationError):
                ExcerptSpan(
                    field_name="about",
                    start_char=0,
                    end_char=5,
                    text="hello",
                    excerpt_sha256=bad_hash,
                )

    def test_evidence_provenance_source_tier_validation(self) -> None:
        prov = EvidenceProvenance(
            source_id="outcome-report_02",
            source_tier=SourceTier.TIER_1,
            sha256=VALID_SHA256,
            reported_on="2026-06-05",
            excerpt_span=_make_span(),
        )
        assert prov.source_tier == SourceTier.TIER_1

        with pytest.raises(ValidationError):
            EvidenceProvenance(
                source_id="outcome-report_02",
                source_tier="tier_99",  # type: ignore[arg-type]
                sha256=VALID_SHA256,
            )


# ---------------------------------------------------------------------------
# 7. Metric Statuses Validation
# ---------------------------------------------------------------------------


class TestMetricStatuses:
    @pytest.mark.parametrize(
        ("status", "value", "meets_limit"),
        [
            (MetricStatus.CONFIRMED, 4.5, True),
            (MetricStatus.PENDING, None, None),
            (MetricStatus.UNAVAILABLE, None, None),
            (MetricStatus.PARTIAL_WINDOW, 8.0, False),
            (MetricStatus.PROJECTED, 5.2, True),
        ],
    )
    def test_all_5_valid_metric_statuses_accepted(
        self,
        status: MetricStatus,
        value: float | None,
        meets_limit: bool | None,
    ) -> None:
        pm = PrimaryMetricOutput(name="cpo", value=value, unit="USD", status=status)
        assert pm.status == status
        sm = SecondaryMetricOutput(
            name="ret",
            value=value,
            unit="percent",
            status=status,
            operator=ComparisonOperator.LE,
            limit=10.0,
            meets_limit=meets_limit,
        )
        assert sm.status == status

    @pytest.mark.parametrize("bad_status", ["settled", "unknown", "CONFIRMED", "", None])
    def test_invalid_metric_statuses_rejected(self, bad_status: object) -> None:
        with pytest.raises(ValidationError):
            PrimaryMetricOutput(
                name="cpo",
                value=5.0,
                unit="USD",
                status=bad_status,  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            MetricValue(
                name="cpo",
                value=5.0,
                unit="USD",
                status=bad_status,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 8. Ordered Media Handling & VisualObservationCard
# ---------------------------------------------------------------------------


class TestOrderedMediaAndVisualObservationCard:
    def test_ordered_media_asset_preserves_order_and_rejects_bad_indices(self) -> None:
        fwd = OrderedMediaAsset(
            ad_id="ad_100",
            media_paths=("slide_0.jpg", "slide_1.jpg", "slide_2.jpg"),
            slide_indices=(0, 1, 2),
        )
        rev = OrderedMediaAsset(
            ad_id="ad_100",
            media_paths=("slide_2.jpg", "slide_1.jpg", "slide_0.jpg"),
            slide_indices=(0, 1, 2),
        )
        assert fwd != rev
        assert fwd.slides == ((0, "slide_0.jpg"), (1, "slide_1.jpg"), (2, "slide_2.jpg"))

        for bad_indices in [(0, 0, 1), (0, 2, 1), (1, 2, 3), (0, 1)]:
            with pytest.raises(ValidationError):
                OrderedMediaAsset(
                    ad_id="ad_100",
                    media_paths=("slide_0.jpg", "slide_1.jpg", "slide_2.jpg"),
                    slide_indices=bad_indices,
                )

    def test_visual_observation_card_start_ms_zero_vs_none_and_bounds(self) -> None:
        zero_card = VisualObservationCard(
            cache_key="k_zero",
            ad_id="ad_13",
            media_paths=("clip.mp4",),
            start_ms=0,
            end_ms=960,
        )
        none_card = VisualObservationCard(
            cache_key="k_none",
            ad_id="ad_13",
            media_paths=("clip.mp4",),
            start_ms=None,
            end_ms=None,
        )
        assert zero_card.start_ms == 0
        assert zero_card.has_explicit_start is True
        assert none_card.start_ms is None
        assert none_card.has_explicit_start is False
        assert zero_card.window_cache_token != none_card.window_cache_token

        with pytest.raises(ValidationError):
            VisualObservationCard(
                cache_key="k_bad",
                ad_id="ad_13",
                media_paths=("clip.mp4",),
                start_ms=3000,
                end_ms=2000,
            )


# ---------------------------------------------------------------------------
# 9. Unresolved Verdict Handling & Deterministic Override
# ---------------------------------------------------------------------------


class TestUnresolvedVerdictHandling:
    def test_creative_compliance_three_state_and_deterministic_override(self) -> None:
        cond = UnresolvedCondition(
            condition_id="uc_1",
            reason="Offline mode cannot inspect image pixels.",
            stage="stage_3_media",
            blocking=True,
            target_ad_id="ad_71",
            requires_workload=WorkloadId.AI_02A,
        )
        unresolved_verdict = CreativeComplianceVerdict(
            cache_key="ck_1",
            ad_id="ad_71",
            check_mode=CheckMode.CLEARANCE,
            state=ComplianceState.UNRESOLVED,
            passes_deterministic_checks=True,
            passes_overall=False,
            confidence=ConfidenceLevel.LOW,
            unresolved_conditions=(cond,),
        )
        assert unresolved_verdict.state == ComplianceState.UNRESOLVED
        assert unresolved_verdict.passes_overall is False

        # UNRESOLVED with passes_overall=True MUST fail
        with pytest.raises(ValidationError):
            CreativeComplianceVerdict(
                cache_key="ck_bad1",
                ad_id="ad_71",
                check_mode=CheckMode.CLEARANCE,
                state=ComplianceState.UNRESOLVED,
                passes_deterministic_checks=True,
                passes_overall=True,
                confidence=ConfidenceLevel.LOW,
                unresolved_conditions=(cond,),
            )

        # Deterministic check failure overrides passes_overall=True and PASS
        with pytest.raises(ValidationError):
            CreativeComplianceVerdict(
                cache_key="ck_bad2",
                ad_id="ad_71",
                check_mode=CheckMode.CLEARANCE,
                state=ComplianceState.PASS,
                passes_deterministic_checks=False,
                passes_overall=True,
                confidence=ConfidenceLevel.HIGH,
            )
        with pytest.raises(ValidationError):
            CreativeComplianceVerdict(
                cache_key="ck_bad3",
                ad_id="ad_71",
                check_mode=CheckMode.CLEARANCE,
                state=ComplianceState.FAIL,
                passes_deterministic_checks=False,
                passes_overall=True,
                confidence=ConfidenceLevel.HIGH,
            )


# ---------------------------------------------------------------------------
# 10. All Domain, Tool Payload, Trace & Evaluator Contract Smoke Tests
# ---------------------------------------------------------------------------


class TestDomainToolPayloadsAndTracingContracts:
    def test_constraint_solver_tool_and_trace_models_construct_cleanly(self) -> None:
        req = MarketingRequest(
            case_id="case_01",
            campaign_id="campaign_03",
            question="Divide $180",
            as_of="2026-06-05",
            decision_deadline="2026-06-07",
            budget_usd=Decimal("180"),
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event="first_fulfilled_attributed_app_order",
            secondary_metric="seven_day_uninstall_rate",
            secondary_operator=ComparisonOperator.LE,
            secondary_limit_pct=10,
        )
        ck = CampaignKnowledge(
            campaign_id="campaign_03",
            source_path="campaign_briefs/starbucks.md",
            file_sha256=VALID_SHA256,
            raw_bytes=1024,
            title="Starbucks",
            about_summary="Order ahead.",
            default_primary_metric="cost_per_outcome",
            default_objective_inferred=ObjectiveType.COST_PER_OUTCOME,
            qualifying_outcome_desc="First paid app order.",
            default_total_budget_usd=Decimal("180"),
            default_testing_allowance_desc="None",
            default_decision_deadline="Within 48 hours",
            zero_count_rule="standard_cpo_unavailable_if_zero",
            dedup_unit="customer",
            attribution_window_text="7 days",
            excerpt_spans={"about_summary": _make_span()},
        )
        prov = EvidenceProvenance(
            source_id="case_01",
            source_tier=SourceTier.BRIEF,
            sha256=VALID_SHA256,
        )
        vseg = VideoSegmentStat(
            segment_report_id="video-segment_02",
            delivery_id="delivery_04",
            ad_id="ad_13",
            segment_start_ms=3000,
            segment_end_ms=4000,
            playbacks_at_start=500,
            playbacks_at_end=400,
            cta_clicks=25,
            cta_rate_pct=5.0,
            completion_rate_pct=80.0,
        )
        cons = CaseConstraintSet(
            case_id="case_01",
            locked_facts=(
                LockedFact(
                    fact_type="min_confirmed_outcomes",
                    raw_excerpt="at least 9 confirmed outcomes",
                    source_surface="question",
                    numeric_value=9,
                ),
            ),
            shared_caps=(
                SharedCapRule(
                    cap_id="sc_1",
                    ad_ids=("ad_12", "ad_13"),
                    max_spend_usd=Decimal("110"),
                ),
            ),
            indivisible_blocks=(
                IndivisibleBlockSpec(
                    scope_id="scope_110",
                    ad_id="ad_12",
                    block_size_usd=Decimal("55"),
                ),
            ),
            net_value_terms=(
                NetValueTerm(
                    ad_id="ad_12",
                    bucket=2,
                    contribution_usd=Decimal("22"),
                ),
            ),
            knapsack_problem=KnapsackSpec(
                bundles=(
                    KnapsackBundleOption(
                        option_id="opt_1",
                        legs=(("ad_12", "scope_110", Decimal("55")),),
                        projected_outcomes=8,
                    ),
                ),
            ),
            partial_cohort_rule=PartialCohortBoundRule(
                target_language_or_ad_hint="Spanish",
                cohort_denominator=50,
                adjudicated_count=49,
                unresolved_count=1,
                adjudicated_failures=1,
            ),
            test_slots=(
                TestSlotSpec(
                    slot_name="slot_1",
                    start_date=date(2026, 6, 6),
                    total_cost_usd=Decimal("50"),
                    min_sample=20,
                    daily_assign_rate=10.0,
                    review_days=2,
                    available_audience=200,
                    test_result_deadline=date(2026, 6, 10),
                ),
            ),
            creative_compliance_rules=(
                CreativeComplianceRule(
                    target_ad_ids=("ad_13",),
                    requirement_text="Open with phone shot.",
                ),
            ),
        )
        deliv = DeliveryEvidence(
            delivery_id="delivery_04",
            scope_id="scope_29",
            ad_id="ad_12",
            eligible_scope=True,
            spend_usd=Decimal("90"),
            impressions=7430,
            clicks=151,
            outcome=MetricValue(
                name="orders", value=9, unit="count", status=MetricStatus.CONFIRMED
            ),
            secondary_main=SecondaryMetricCheck(
                name="seven_day_uninstall_rate",
                value=None,
                status=MetricStatus.PENDING,
                operator=ComparisonOperator.LE,
                limit=10.0,
                meets_limit=None,
            ),
            video_segments=(vseg,),
        )
        ctx = CaseEvidenceContext(
            request=req,
            campaign_knowledge=ck,
            eligible_scope_ids=("scope_29",),
            raw_deliveries=(deliv,),
        )
        cand = EligibleCandidate(
            ad_id="ad_12",
            scope_id="scope_29",
            spend_usd=Decimal("90"),
            qualifying_outcomes=9,
            primary_score=10.0,
        )
        feas = ExperimentFeasibility(
            slot_name="slot_1",
            estimated_cost_usd=Decimal("50"),
            available_for_test_usd=Decimal("60"),
            fits_budget=True,
            fits_deadline=True,
        )
        comp_sum = ComparisonSummary(
            status="analyzed",
            comparison_id="ab-test_01",
            arms=("arm_01", "arm_02"),
            varied=("video vs text",),
            held_fixed=("copy", "CTA"),
            finding="Text passed.",
            feasibility=feas,
        )
        ev_ref = EvidenceRefOutputRecord(source_id="case_01", detail="$180 budget")

        b_in = RetrieveBriefInput(case_id="case_01", campaign_id="campaign_03", as_of="2026-06-05")
        b_out = RetrieveBriefOutput(
            case_id="case_01",
            campaign_id="campaign_03",
            campaign_knowledge=ck,
            provenance=prov,
        )
        q_in = QueryPerformanceInput(
            case_id="case_01",
            as_of="2026-06-05",
            success_event="order",
            secondary_metric="uninstall",
        )
        q_out = QueryPerformanceOutput(
            case_id="case_01", as_of="2026-06-05", raw_deliveries=(deliv,)
        )
        c_in = InspectCreativeInput(
            case_id="case_01", ad_id="ad_13", check_mode=CheckMode.VIDEO_EDIT
        )
        c_out = InspectCreativeOutput(
            case_id="case_01",
            ad_id="ad_13",
            verdict=CreativeComplianceVerdict(
                cache_key="ck",
                ad_id="ad_13",
                check_mode=CheckMode.VIDEO_EDIT,
                state=ComplianceState.PASS,
                passes_deterministic_checks=True,
                passes_overall=True,
                confidence=ConfidenceLevel.HIGH,
            ),
        )
        e_in = EvaluateComparisonInput(
            case_id="case_01", as_of="2026-06-05", comparison_id="ab-test_01"
        )
        e_out = EvaluateComparisonOutput(
            case_id="case_01", comparisons=(comp_sum,), feasibility=(feas,)
        )
        t_call = ToolCallTrace(
            call_id="tc_1",
            tool_name="retrieve_brief",
            runtime_mode=RuntimeMode.OFFLINE_DETERMINISTIC,
        )
        trace = CaseTrace(
            case_id="case_01",
            run_id="run_001",
            runtime_mode=RuntimeMode.OFFLINE_DETERMINISTIC,
            tool_calls=(t_call,),
        )
        verdict = EvaluationVerdictContract(
            case_id="case_01",
            overall_verdict="PASS",
            evidence_pass=True,
            math_decision_pass=True,
            copy_cta_structural_pass=True,
            cross_check_pass=True,
            visual_and_prose_status="TRACE_VERIFIED_ONLY",
            summary_reason="All deterministic checks passed.",
        )

        assert ctx.request.case_id == "case_01"
        assert cand.ad_id == "ad_12"
        assert cons.case_id == "case_01"
        assert ev_ref.source_id == "case_01"
        assert b_in.case_id == b_out.case_id
        assert q_in.case_id == q_out.case_id
        assert c_in.ad_id == c_out.ad_id
        assert e_in.case_id == e_out.case_id
        assert trace.case_id == verdict.case_id

        with pytest.raises(ValidationError):
            EvaluationVerdictContract(
                case_id="case_01",
                overall_verdict="PASS",
                evidence_pass=False,
                math_decision_pass=True,
                copy_cta_structural_pass=True,
                cross_check_pass=True,
                visual_and_prose_status="TRACE_VERIFIED_ONLY",
                summary_reason="Contradictory verdict.",
            )

    def test_additional_edge_cases_and_internal_json_roundtrip(self) -> None:
        # Whitespace strings, datetime instead of date, invalid numeric strings, out-of-range pct
        with pytest.raises(ValidationError):
            ScopeRef(scope_id="   ")
        with pytest.raises(ValidationError):
            MarketingRequest(
                case_id="case_01",
                campaign_id="campaign_01",
                question="Q",
                as_of=datetime(2026, 6, 5, 12, 0),  # type: ignore[arg-type]
                decision_deadline="2026-06-07",
                budget_usd=Decimal("100"),
                objective=ObjectiveType.COST_PER_OUTCOME,
                success_event="order",
                secondary_metric="ret",
                secondary_operator=ComparisonOperator.LE,
                secondary_limit_pct=150,
            )
        for bad_money in ["", "not_decimal", object()]:
            with pytest.raises(ValidationError):
                AllocationOutputRecord(
                    ad_variant_id="ad_1",
                    scope=ScopeRef(scope_id="scope_1"),
                    allocation_usd=bad_money,  # type: ignore[arg-type]
                )
        with pytest.raises(ValidationError):
            PrimaryMetricOutput(
                name="cpo",
                value=Decimal("NaN"),
                unit="USD",
                status=MetricStatus.CONFIRMED,
            )

        # CSV column mismatch, non-array JSON, NaN JSON constant
        valid_row = PlanRecord(
            case_id="case_01",
            unallocated_budget_usd=Decimal("10"),
            rationale="Hold.",
        ).to_csv_row()
        bad_cols = dict(valid_row)
        del bad_cols["rationale"]
        with pytest.raises(ValueError):
            PlanRecord.from_csv_row(bad_cols)
        bad_arr = dict(valid_row)
        bad_arr["allocations_json"] = "{}"
        with pytest.raises(ValueError):
            PlanRecord.from_csv_row(bad_arr)
        bad_nan = dict(valid_row)
        bad_nan["allocations_json"] = (
            '[{"ad_variant_id":"ad_1","scope":{"scope_id":"s1"},"allocation_usd":NaN}]'
        )
        with pytest.raises(ValueError):
            PlanRecord.from_csv_row(bad_nan)

        # Secondary metric numerator/denominator bounds
        with pytest.raises(ValidationError):
            SecondaryMetricOutput(
                name="ret",
                value=5.0,
                unit="percent",
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=10.0,
                meets_limit=True,
                numerator=1,
            )
        with pytest.raises(ValidationError):
            SecondaryMetricOutput(
                name="ret",
                value=5.0,
                unit="percent",
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=10.0,
                meets_limit=True,
                numerator=11,
                denominator=10,
            )

        # PartialCohortBoundRule, TestSlotSpec, VideoSegmentStat, InspectCreativeInput guards
        with pytest.raises(ValidationError):
            PartialCohortBoundRule(
                cohort_denominator=10,
                adjudicated_count=8,
                unresolved_count=3,
                adjudicated_failures=0,
            )
        with pytest.raises(ValidationError):
            PartialCohortBoundRule(
                cohort_denominator=10,
                adjudicated_count=5,
                unresolved_count=2,
                adjudicated_failures=6,
            )
        with pytest.raises(ValidationError):
            TestSlotSpec(
                slot_name="s",
                start_date=date(2026, 6, 1),
                total_cost_usd=Decimal("50"),
                min_sample=10,
                daily_assign_rate=0,
                review_days=2,
                available_audience=100,
            )
        with pytest.raises(ValidationError):
            VideoSegmentStat(
                segment_report_id="vs_1",
                delivery_id="d_1",
                ad_id="ad_1",
                segment_start_ms=1000,
                segment_end_ms=1000,
                playbacks_at_start=10,
                playbacks_at_end=5,
            )
        with pytest.raises(ValidationError):
            VideoSegmentStat(
                segment_report_id="vs_1",
                delivery_id="d_1",
                ad_id="ad_1",
                segment_start_ms=0,
                segment_end_ms=1000,
                playbacks_at_start=10,
                playbacks_at_end=11,
            )
        with pytest.raises(ValidationError):
            InspectCreativeInput(
                case_id="c1",
                ad_id="ad_1",
                check_mode=CheckMode.VIDEO_EDIT,
                start_ms=500,
                end_ms=100,
            )

        # OrderedMediaAsset auto-indices and sha mismatch; CreativeComplianceVerdict guards
        auto_asset = OrderedMediaAsset(ad_id="ad_1", media_paths=("a.jpg", "b.jpg"))
        assert auto_asset.slide_indices == (0, 1)
        with pytest.raises(ValidationError):
            OrderedMediaAsset(
                ad_id="ad_1",
                media_paths=("a.jpg", "b.jpg"),
                asset_sha256s=(VALID_SHA256,),
            )
        with pytest.raises(ValidationError):
            CreativeComplianceVerdict(
                cache_key="k",
                ad_id="ad_1",
                check_mode=CheckMode.CLEARANCE,
                state=ComplianceState.PASS,
                passes_overall=False,
                confidence=ConfidenceLevel.HIGH,
            )
        with pytest.raises(ValidationError):
            CreativeComplianceVerdict(
                cache_key="k",
                ad_id="ad_1",
                check_mode=CheckMode.CLEARANCE,
                state=ComplianceState.PASS,
                passes_deterministic_checks=False,
                passes_overall=False,
                confidence=ConfidenceLevel.HIGH,
            )
        with pytest.raises(ValidationError):
            CreativeComplianceVerdict(
                cache_key="k",
                ad_id="ad_1",
                check_mode=CheckMode.CLEARANCE,
                state=ComplianceState.FAIL,
                passes_overall=True,
                confidence=ConfidenceLevel.HIGH,
            )
        with pytest.raises(ValidationError):
            CreativeComplianceVerdict(
                cache_key="k",
                ad_id="ad_1",
                check_mode=CheckMode.CLEARANCE,
                state=ComplianceState.FAIL,
                passes_overall=None,
                confidence=ConfidenceLevel.HIGH,
                start_ms=200,
                end_ms=100,
            )
        with pytest.raises(ValidationError):
            CreativeComplianceVerdict(
                cache_key="k",
                ad_id="ad_1",
                check_mode=CheckMode.CLEARANCE,
                state=ComplianceState.PASS,
                passes_overall=True,
                confidence=ConfidenceLevel.HIGH,
                unresolved_conditions=(
                    UnresolvedCondition(condition_id="u1", reason="blocked", blocking=True),
                ),
            )

        # BatchResultItem & BatchEnvelope workload mismatch / mirror bleed
        with pytest.raises(ValidationError):
            BatchResultItem(item_id="i1", status="ok", output=None)
        with pytest.raises(ValidationError):
            BatchEnvelope(
                batch_id="b_wm",
                workload_id=WorkloadId.AI_01_Q,
                items=(_make_batch_item("i1", WorkloadId.AI_01_L, "campaign_01"),),
            )
        with pytest.raises(ValidationError):
            BatchEnvelope(
                batch_id="b_mirror",
                workload_id=WorkloadId.AI_01_Q,
                items=(
                    _make_batch_item("i1", WorkloadId.AI_01_Q, "campaign_01", mirror_key="mk1"),
                    _make_batch_item("i2", WorkloadId.AI_01_Q, "campaign_02", mirror_key="mk1"),
                ),
            )

        # Deep freeze rejects NaN/Inf, ComparisonSummary rules, DecisionLedger duplicate keys + JSON
        with pytest.raises(ValidationError):
            _make_decision_ledger(derived_figures={"bad": float("inf")})
        with pytest.raises(ValidationError):
            _make_decision_ledger(derived_figures={"bad": Decimal("NaN")})
        with pytest.raises(ValidationError):
            ComparisonSummary(
                status="proposed",
                comparison_id="ab_1",
                arms=("a", "b"),
                varied=("v",),
                held_fixed=("h",),
            )
        with pytest.raises(ValidationError):
            ComparisonSummary(
                status="analyzed",
                comparison_id=None,
                arms=("a", "b"),
                varied=("v",),
                held_fixed=("h",),
            )
        with pytest.raises(ValidationError):
            _make_decision_ledger(
                budget_usd=Decimal("20"),
                allocations=(
                    AllocationDecision(
                        ad_variant_id="ad_12",
                        scope_id="scope_110",
                        allocation_usd=Decimal("10"),
                    ),
                    AllocationDecision(
                        ad_variant_id="ad_12",
                        scope_id="scope_110",
                        allocation_usd=Decimal("10"),
                    ),
                ),
                unallocated_budget_usd=Decimal("0"),
            )

        # JSON serialization of internal frozen models with MappingProxyType / Decimal / sets
        ledger = _make_decision_ledger(
            derived_figures={
                "usd": Decimal("12.34"),
                "as_of": date(2026, 6, 5),
                "tags": {"b", "a"},
                "meta": {"list": [1, Decimal("2.5")]},
            }
        )
        ledger_json = json.loads(ledger.model_dump_json())
        assert ledger_json["derived_figures"]["usd"] == 12.34
        assert ledger_json["derived_figures"]["tags"] == ["a", "b"]
        assert ledger_json["derived_figures"]["as_of"] == "2026-06-05"
        assert DecisionLedger.model_validate_json(ledger.model_dump_json()).case_id == "case_01"


# ---------------------------------------------------------------------------
# 11. Protected Kickoff-File Integrity Check
# ---------------------------------------------------------------------------


class TestProtectedKickoffIntegrity:
    def test_protected_files_unmodified_and_deliveries_sqlite_zero_bytes(self) -> None:
        expected_prefixes = {
            PROJECT_DIR / "AGENTS.md": "180fc15302d614d0",
            PROJECT_DIR / "problem_statement.md": "f8c59d7c9163c211",
            PROJECT_DIR / "SUBMISSION.md": "8d48027e1c43e7c5",
            DATASET_DIR / "output.csv": "cfe8af54c123f8ac",
            DATASET_DIR / "marketing_requests.csv": "bd60db76ca825e5e",
        }
        for path, prefix in expected_prefixes.items():
            assert path.exists(), f"Missing protected file: {path}"
            actual = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            assert actual == prefix, f"Protected file mutated: {path} ({actual} != {prefix})"

        deliveries_sqlite = DATASET_DIR / "deliveries.sqlite"
        assert deliveries_sqlite.exists()
        assert deliveries_sqlite.stat().st_size == 0


# ---------------------------------------------------------------------------
# 12. Separation of Internal vs Official Schemas & AST Purity Check
# ---------------------------------------------------------------------------


class TestArchitectureSeparationAndAstPurity:
    def test_models_py_has_no_solver_network_or_sqlite_imports(self) -> None:
        tree = ast.parse(MODELS_PATH.read_text(encoding="utf-8"))
        forbidden_modules = {
            "sqlite3",
            "httpx",
            "av",
            "PIL",
            "Pillow",
            "requests",
            "urllib",
            "openai",
            "google",
            "anthropic",
            "agent.retrieval",
            "agent.compiler",
            "agent.media",
            "agent.solver",
            "agent.narrator",
            "agent.llm_client",
            "evaluation",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
                imported.add(node.module)
        overlap = imported & forbidden_modules
        assert not overlap, f"Forbidden business/IO imports in models.py: {sorted(overlap)}"

    def test_official_output_models_are_disjoint_from_internal_domain_models(self) -> None:
        official_classes = {
            ScopeRef,
            AllocationOutputRecord,
            PrimaryMetricOutput,
            SecondaryMetricOutput,
            DecisionMetricOutputRecord,
            CreativeRecommendationOutputRecord,
            ComparisonOutputRecord,
            EvidenceRefOutputRecord,
            PlanRecord,
        }
        internal_classes = {
            MarketingRequest,
            ExcerptSpan,
            EvidenceProvenance,
            CampaignKnowledge,
            DeliveryEvidence,
            PooledDeliveryResult,
            CaseEvidenceContext,
            EligibleCandidate,
            MetricValue,
            SecondaryMetricCheck,
            AllocationDecision,
            DecisionLedger,
            CreativeComplianceVerdict,
        }
        assert official_classes.isdisjoint(internal_classes)
        for off_cls in official_classes:
            for int_cls in internal_classes:
                assert not issubclass(off_cls, int_cls)
                assert not issubclass(int_cls, off_cls)
