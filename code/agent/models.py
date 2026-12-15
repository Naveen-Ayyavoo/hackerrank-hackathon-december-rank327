"""Frozen Pydantic v2 typed data contracts for UOCA-v3.2.

Strictly separates official serialized CSV/JSON output models from internal
domain, compiler, media compliance, solver, tool, and trace contracts.
Contains zero business-logic solver, database, media I/O, or network imports.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

# ---------------------------------------------------------------------------
# Constants & Enumerations
# ---------------------------------------------------------------------------

OFFICIAL_OUTPUT_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class MetricStatus(StrEnum):
    """Official measurement status values for primary and secondary metrics."""

    CONFIRMED = "confirmed"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"
    PARTIAL_WINDOW = "partial_window"
    PROJECTED = "projected"


class ComparisonOperator(StrEnum):
    """Supported guardrail comparison operators."""

    LE = "<="
    GE = ">="


class ObjectiveType(StrEnum):
    """Campaign optimization objective types."""

    COST_PER_OUTCOME = "cost_per_outcome"
    MAX_CONFIRMED_OUTCOMES = "max_confirmed_outcomes"
    NET_VALUE = "net_value"


class WorkloadId(StrEnum):
    """Bounded runtime AI workload identifiers."""

    AI_01_Q = "AI-01-Q"
    AI_01_L = "AI-01-L"
    AI_02A = "AI-02a"
    AI_02B = "AI-02b"
    AI_02C = "AI-02c"
    AI_03 = "AI-03"


WORKLOAD_MAX_BATCH_SIZE: MappingProxyType[WorkloadId, int] = MappingProxyType(
    {
        WorkloadId.AI_01_Q: 8,
        WorkloadId.AI_01_L: 8,
        WorkloadId.AI_02A: 1,
        WorkloadId.AI_02B: 4,
        WorkloadId.AI_02C: 1,
        WorkloadId.AI_03: 1,
    }
)


class ComplianceState(StrEnum):
    """Three-state fail-closed creative compliance outcome."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNRESOLVED = "UNRESOLVED"


class ConfidenceLevel(StrEnum):
    """Confidence tier for media or compliance assessment."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class CheckMode(StrEnum):
    """Stage 3 creative inspection execution mode."""

    CLEARANCE = "clearance"
    PEER_IDEA = "peer_idea"
    VIDEO_EDIT = "video_edit"
    COPY_ONLY = "copy_only"


class SourceTier(StrEnum):
    """Authority tier for retrieved evidence records."""

    TIER_1 = "tier_1"
    TIER_2 = "tier_2"
    FUNNEL = "funnel"
    BRIEF = "brief"
    DATABASE = "database"


class RuntimeMode(StrEnum):
    """Execution mode recorded on tool and case traces."""

    OFFLINE_DETERMINISTIC = "offline_deterministic"
    LIVE_COLD_CACHE = "live_cold_cache"
    LIVE_WARM_CACHE = "live_warm_cache"
    LIVE_RESUME = "live_resume"


# ---------------------------------------------------------------------------
# Shared Primitive Validators & Deep Immutability Helpers
# ---------------------------------------------------------------------------


def _require_non_empty_str(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected string")
    if not value.strip():
        raise ValueError("String must not be empty or whitespace-only")
    return value


def _require_sha256_hex(value: Any) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.fullmatch(value):
        raise ValueError("Expected non-empty 64-character SHA-256 hex digest")
    return value.lower()


def _parse_strict_iso_date(value: Any) -> date:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid date")
    if isinstance(value, datetime):
        raise ValueError("Expected calendar date, got datetime")
    if isinstance(value, date):
        return value
    if isinstance(value, str) and _ISO_DATE_RE.fullmatch(value):
        return date.fromisoformat(value)
    raise ValueError("Expected strict ISO YYYY-MM-DD date")


def _require_int_no_bool(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Expected strict integer (booleans and floats rejected)")
    return value


def _parse_strict_decimal(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid monetary Decimal")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float is not allowed")
        dec = Decimal(str(value))
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty string is not a valid Decimal")
        try:
            dec = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid Decimal value: {value!r}") from exc
    else:
        raise ValueError(f"Expected numeric Decimal input, got {type(value).__name__}")

    if not dec.is_finite():
        raise ValueError("NaN and Infinity monetary values are forbidden")
    return dec


def _parse_strict_finite_number(value: Any) -> Decimal | int | float:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Non-finite Decimal is not allowed")
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float is not allowed")
        return value
    raise ValueError(f"Expected numeric value, got {type(value).__name__}")


def _decimal_to_json_number(value: Decimal) -> int | float:
    if value == value.to_integral_value():
        return int(value)
    return float(value)


def _finite_number_to_json(value: Decimal | int | float | None) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return _decimal_to_json_number(value)
    return value


def _format_decimal_for_csv(value: Decimal) -> str:
    if value == value.to_integral_value():
        return str(int(value))
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite float is not allowed inside frozen container")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError("Non-finite Decimal is not allowed inside frozen container")
    if isinstance(value, Mapping):
        return MappingProxyType({k: _deep_freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_deep_freeze(v) for v in value)
    return value


def _freeze_mapping(value: Mapping[Any, Any]) -> MappingProxyType[Any, Any]:
    return MappingProxyType(dict(value))


def _deep_freeze_mapping(value: Mapping[Any, Any]) -> MappingProxyType[Any, Any]:
    return _deep_freeze(value)


def _unfreeze_for_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _unfreeze_for_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_unfreeze_for_json(v) for v in value]
    if isinstance(value, (frozenset, set)):
        return sorted((_unfreeze_for_json(v) for v in value), key=str)
    if isinstance(value, Decimal):
        return _decimal_to_json_number(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


def _validate_ms_window(start_ms: int | None, end_ms: int | None, owner: str) -> None:
    if start_ms is not None and end_ms is not None and end_ms < start_ms:
        raise ValueError(f"{owner} requires end_ms >= start_ms")


def _validate_comparison_id(status: str, comparison_id: str | None, owner: str) -> None:
    if status == "proposed" and comparison_id is not None:
        raise ValueError(f"Proposed {owner} must set comparison_id=None")
    if status == "analyzed" and comparison_id is None:
        raise ValueError(f"Analyzed {owner} must provide a non-null comparison_id")


def _validate_metric_status_value(status: MetricStatus, value: Any) -> None:
    if status == MetricStatus.CONFIRMED and value is None:
        raise ValueError("Confirmed metric must report a numeric value (use 0 for measured zero)")
    if status in (MetricStatus.PENDING, MetricStatus.UNAVAILABLE) and value is not None:
        raise ValueError(f"Metric with status={status!r} must have value=None")


def _validate_secondary_consistency(
    status: MetricStatus,
    value: Any,
    meets_limit: bool | None,
    numerator: int | None,
    denominator: int | None,
) -> None:
    _validate_metric_status_value(status, value)
    if status == MetricStatus.CONFIRMED and meets_limit is None:
        raise ValueError("Confirmed secondary metric must specify meets_limit as True or False")
    if status in (MetricStatus.PENDING, MetricStatus.UNAVAILABLE) and meets_limit is not None:
        raise ValueError(f"Secondary metric with status={status!r} must have meets_limit=None")
    if numerator is not None and denominator is None:
        raise ValueError("denominator is required when numerator is provided")
    if numerator is not None and denominator is not None and numerator > denominator:
        raise ValueError("numerator cannot exceed denominator")


NonEmptyStr = Annotated[str, BeforeValidator(_require_non_empty_str)]
Sha256Hex = Annotated[str, BeforeValidator(_require_sha256_hex)]
StrictDate = Annotated[date, BeforeValidator(_parse_strict_iso_date)]
NonNegativeInt = Annotated[int, BeforeValidator(_require_int_no_bool), Field(ge=0)]
PositiveInt = Annotated[int, BeforeValidator(_require_int_no_bool), Field(ge=1)]
StrictFiniteNumber = Annotated[
    Decimal | int | float,
    BeforeValidator(_parse_strict_finite_number),
    PlainSerializer(_finite_number_to_json, when_used="json"),
]
StrictFiniteMoney = Annotated[
    Decimal,
    BeforeValidator(_parse_strict_decimal),
    PlainSerializer(_decimal_to_json_number, when_used="json"),
]
NonNegativeMoney = Annotated[
    Decimal,
    BeforeValidator(_parse_strict_decimal),
    Field(ge=Decimal("0")),
    PlainSerializer(_decimal_to_json_number, when_used="json"),
]
PositiveMoney = Annotated[
    Decimal,
    BeforeValidator(_parse_strict_decimal),
    Field(gt=Decimal("0")),
    PlainSerializer(_decimal_to_json_number, when_used="json"),
]
FrozenStrAnyMap = Annotated[
    Mapping[NonEmptyStr, Any],
    AfterValidator(_deep_freeze_mapping),
    PlainSerializer(_unfreeze_for_json, when_used="json"),
]
FrozenStrIntMap = Annotated[
    Mapping[NonEmptyStr, NonNegativeInt],
    AfterValidator(_freeze_mapping),
    PlainSerializer(_unfreeze_for_json, when_used="json"),
]
FrozenStrStrMap = Annotated[
    Mapping[NonEmptyStr, str],
    AfterValidator(_freeze_mapping),
    PlainSerializer(_unfreeze_for_json, when_used="json"),
]


class FrozenContractModel(BaseModel):
    """Base class for all immutable UOCA-v3.2 contracts."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )


class _OfficialOutputModel(FrozenContractModel):
    """Base for official output JSON objects preserving mandatory nullable keys."""

    _MANDATORY_NULLABLE_FIELDS: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _serialize_official_record(
        self,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> dict[str, Any]:
        raw: dict[str, Any] = handler(self)
        mandatory = self._MANDATORY_NULLABLE_FIELDS
        return {k: v for k, v in raw.items() if v is not None or k in mandatory}


# ---------------------------------------------------------------------------
# Official Serialized Output Models (Strictly Separate from Internal Models)
# ---------------------------------------------------------------------------


class ScopeRef(_OfficialOutputModel):
    """Scope reference object inside official allocation and decision metric records."""

    scope_id: NonEmptyStr


class AllocationOutputRecord(_OfficialOutputModel):
    """One funded placement entry in `allocations_json`."""

    ad_variant_id: NonEmptyStr
    scope: ScopeRef
    allocation_usd: NonNegativeMoney


class PrimaryMetricOutput(_OfficialOutputModel):
    """Primary metric block inside `decision_metrics_json`."""

    _MANDATORY_NULLABLE_FIELDS: ClassVar[frozenset[str]] = frozenset({"value"})

    name: NonEmptyStr
    value: StrictFiniteNumber | None
    unit: NonEmptyStr
    status: MetricStatus

    @model_validator(mode="after")
    def _check_status_value(self) -> PrimaryMetricOutput:
        _validate_metric_status_value(self.status, self.value)
        return self


class SecondaryMetricOutput(_OfficialOutputModel):
    """Secondary metric guardrail block inside `decision_metrics_json`."""

    _MANDATORY_NULLABLE_FIELDS: ClassVar[frozenset[str]] = frozenset({"value", "meets_limit"})

    name: NonEmptyStr
    value: StrictFiniteNumber | None
    unit: NonEmptyStr
    status: MetricStatus
    operator: ComparisonOperator
    limit: StrictFiniteNumber
    meets_limit: bool | None
    numerator: NonNegativeInt | None = None
    denominator: NonNegativeInt | None = None

    @model_validator(mode="after")
    def _check_secondary_invariants(self) -> SecondaryMetricOutput:
        _validate_secondary_consistency(
            self.status,
            self.value,
            self.meets_limit,
            self.numerator,
            self.denominator,
        )
        return self


class DecisionMetricOutputRecord(_OfficialOutputModel):
    """Per-(ad, scope) entry in `decision_metrics_json`."""

    ad_variant_id: NonEmptyStr
    scope: ScopeRef
    spend_usd: NonNegativeMoney | None = None
    qualifying_outcomes: NonNegativeInt | None = None
    primary: PrimaryMetricOutput
    secondary: SecondaryMetricOutput


class CreativeRecommendationOutputRecord(_OfficialOutputModel):
    """Entry in `creative_recommendations_json`; `ad_variant_id` is explicit null for new briefs."""

    _MANDATORY_NULLABLE_FIELDS: ClassVar[frozenset[str]] = frozenset({"ad_variant_id"})

    ad_variant_id: NonEmptyStr | None
    element: NonEmptyStr
    proposed_change: NonEmptyStr
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonOutputRecord(_OfficialOutputModel):
    """Entry in `comparisons_json` for analyzed or proposed A/B comparisons."""

    _MANDATORY_NULLABLE_FIELDS: ClassVar[frozenset[str]] = frozenset({"comparison_id"})

    status: Literal["analyzed", "proposed"]
    comparison_id: NonEmptyStr | None
    arms: tuple[NonEmptyStr, ...] = Field(min_length=1)
    varied: tuple[NonEmptyStr, ...] = Field(min_length=1)
    held_fixed: tuple[NonEmptyStr, ...] = Field(min_length=1)
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: NonNegativeMoney | None = None
    available_for_test_usd: NonNegativeMoney | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def _check_comparison_id_rule(self) -> ComparisonOutputRecord:
        _validate_comparison_id(self.status, self.comparison_id, "ComparisonOutputRecord")
        return self


class EvidenceRefOutputRecord(_OfficialOutputModel):
    """Citation entry inside `evidence_refs_json`."""

    source_id: NonEmptyStr
    detail: NonEmptyStr


class PlanRecord(_OfficialOutputModel):
    """Complete official 8-column output record matching `dataset/output.csv`."""

    case_id: NonEmptyStr
    allocations: tuple[AllocationOutputRecord, ...] = ()
    unallocated_budget_usd: NonNegativeMoney
    decision_metrics: tuple[DecisionMetricOutputRecord, ...] = ()
    creative_recommendations: tuple[CreativeRecommendationOutputRecord, ...] = ()
    comparisons: tuple[ComparisonOutputRecord, ...] = ()
    evidence_refs: tuple[EvidenceRefOutputRecord, ...] = ()
    rationale: NonEmptyStr

    @staticmethod
    def _compact_json(records: tuple[_OfficialOutputModel, ...]) -> str:
        payload = [rec.model_dump(mode="json") for rec in records]
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def _parse_json_array(cell: str, col_name: str) -> list[dict[str, Any]]:
        parsed = json.loads(
            cell,
            parse_float=Decimal,
            parse_constant=_reject_nonfinite_json_constant,
        )
        if not isinstance(parsed, list):
            raise ValueError(f"Column {col_name!r} must contain a JSON array")
        return parsed

    def to_csv_row(self) -> dict[str, str]:
        """Serialize into an ordered 8-column dict matching `OFFICIAL_OUTPUT_COLUMNS`."""
        single_line_rationale = " ".join(self.rationale.splitlines()).strip()
        return {
            "case_id": self.case_id,
            "allocations_json": self._compact_json(self.allocations),
            "unallocated_budget_usd": _format_decimal_for_csv(self.unallocated_budget_usd),
            "decision_metrics_json": self._compact_json(self.decision_metrics),
            "creative_recommendations_json": self._compact_json(self.creative_recommendations),
            "comparisons_json": self._compact_json(self.comparisons),
            "evidence_refs_json": self._compact_json(self.evidence_refs),
            "rationale": single_line_rationale,
        }

    @classmethod
    def from_csv_row(cls, row: Mapping[str, str]) -> PlanRecord:
        """Parse and validate a CSV row dict conforming to `OFFICIAL_OUTPUT_COLUMNS`."""
        expected = set(OFFICIAL_OUTPUT_COLUMNS)
        actual = set(row.keys())
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(f"CSV row columns mismatch: missing={missing}, extra={extra}")

        return cls(
            case_id=row["case_id"],
            allocations=tuple(
                AllocationOutputRecord.model_validate(item)
                for item in cls._parse_json_array(row["allocations_json"], "allocations_json")
            ),
            unallocated_budget_usd=row["unallocated_budget_usd"],
            decision_metrics=tuple(
                DecisionMetricOutputRecord.model_validate(item)
                for item in cls._parse_json_array(
                    row["decision_metrics_json"], "decision_metrics_json"
                )
            ),
            creative_recommendations=tuple(
                CreativeRecommendationOutputRecord.model_validate(item)
                for item in cls._parse_json_array(
                    row["creative_recommendations_json"], "creative_recommendations_json"
                )
            ),
            comparisons=tuple(
                ComparisonOutputRecord.model_validate(item)
                for item in cls._parse_json_array(row["comparisons_json"], "comparisons_json")
            ),
            evidence_refs=tuple(
                EvidenceRefOutputRecord.model_validate(item)
                for item in cls._parse_json_array(row["evidence_refs_json"], "evidence_refs_json")
            ),
            rationale=row["rationale"],
        )


# ---------------------------------------------------------------------------
# Internal Domain Models: Request, Provenance & Campaign Knowledge
# ---------------------------------------------------------------------------


class MarketingRequest(FrozenContractModel):
    """Typed representation of one row from `marketing_requests.csv`."""

    case_id: NonEmptyStr
    campaign_id: NonEmptyStr
    question: NonEmptyStr
    as_of: StrictDate
    decision_deadline: StrictDate
    budget_usd: NonNegativeMoney
    objective: ObjectiveType
    success_event: NonEmptyStr
    outcome_value_usd: NonNegativeMoney | None = None
    incentive_cost_usd: NonNegativeMoney | None = None
    secondary_metric: NonEmptyStr
    secondary_operator: ComparisonOperator
    secondary_limit_pct: StrictFiniteNumber

    @model_validator(mode="after")
    def _check_request_bounds(self) -> MarketingRequest:
        if self.decision_deadline < self.as_of:
            raise ValueError("decision_deadline cannot precede as_of")
        if self.secondary_limit_pct < 0 or self.secondary_limit_pct > 100:
            raise ValueError("secondary_limit_pct must be within [0, 100]")
        return self


class ExcerptSpan(FrozenContractModel):
    """Verified character-offset span with SHA-256 excerpt digest."""

    field_name: NonEmptyStr
    start_char: NonNegativeInt
    end_char: NonNegativeInt
    text: NonEmptyStr
    excerpt_sha256: Sha256Hex

    @model_validator(mode="after")
    def _check_char_offsets(self) -> ExcerptSpan:
        if self.end_char <= self.start_char:
            raise ValueError("ExcerptSpan requires 0 <= start_char < end_char")
        return self


class EvidenceProvenance(FrozenContractModel):
    """Audit provenance record tying a claim or artifact to its source and tier."""

    source_id: NonEmptyStr
    source_tier: SourceTier
    source_path: str | None = None
    sha256: Sha256Hex
    reported_on: StrictDate | None = None
    effective_on: StrictDate | None = None
    excerpt_span: ExcerptSpan | None = None
    measurement_definition: str | None = None


FrozenExcerptSpanMap = Annotated[
    Mapping[NonEmptyStr, ExcerptSpan],
    AfterValidator(_freeze_mapping),
    PlainSerializer(_unfreeze_for_json, when_used="json"),
]


class CampaignKnowledge(FrozenContractModel):
    """Compiled advisory campaign brief metadata (`Request + Evidence > CampaignKnowledge`)."""

    campaign_id: NonEmptyStr
    source_path: NonEmptyStr
    file_sha256: Sha256Hex
    raw_bytes: NonNegativeInt
    title: NonEmptyStr
    about_summary: NonEmptyStr
    default_primary_metric: NonEmptyStr
    default_objective_inferred: ObjectiveType
    qualifying_outcome_desc: NonEmptyStr
    default_total_budget_usd: NonNegativeMoney
    default_testing_allowance_desc: str
    default_testing_allowance_usd: NonNegativeMoney | None = None
    default_decision_deadline: str
    default_deadline_hours: NonNegativeInt | None = None
    hard_close_date: StrictDate | None = None
    zero_count_rule: str
    dedup_unit: str
    attribution_window_text: str
    unresolved_ambiguities: tuple[str, ...] = ()
    excerpt_spans: FrozenExcerptSpanMap = Field(default_factory=lambda: MappingProxyType({}))


# ---------------------------------------------------------------------------
# Internal Domain Models: Stage 2 Compiler & Constraints
# ---------------------------------------------------------------------------


class LockedFact(FrozenContractModel):
    """Deterministic Stage 2A extracted anchor fact without sentence stripping."""

    fact_type: NonEmptyStr
    raw_excerpt: NonEmptyStr
    source_surface: Literal["question", "ad_limit_reason", "measurement_definition", "brief"]
    ad_ids: tuple[NonEmptyStr, ...] = ()
    scope_ids: tuple[NonEmptyStr, ...] = ()
    numeric_value: StrictFiniteNumber | None = None
    metadata: FrozenStrAnyMap = Field(default_factory=lambda: MappingProxyType({}))


class SharedCapRule(FrozenContractModel):
    """Cross-ad or cross-scope spending limit rule."""

    cap_id: NonEmptyStr
    ad_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)
    scope_ids: tuple[NonEmptyStr, ...] = ()
    max_spend_usd: NonNegativeMoney | None = None
    effective_on: StrictDate | None = None
    reported_on: StrictDate | None = None
    source_surface: Literal["question", "ad_limit_reason"] = "question"
    reason: str = ""


class IndivisibleBlockSpec(FrozenContractModel):
    """Fixed indivisible spend-block rule for a `(scope_id, ad_id)` placement."""

    scope_id: NonEmptyStr
    ad_id: NonEmptyStr
    block_size_usd: PositiveMoney
    max_blocks: NonNegativeInt = 1
    allow_partial: bool = False
    source_surface: Literal["question", "ad_limit_reason"] = "ad_limit_reason"


class NetValueTerm(FrozenContractModel):
    """Signed contribution specification for Bucket 1/2/3 `net_value` optimization."""

    ad_id: NonEmptyStr
    scope_id: str | None = None
    bucket: Literal[1, 2, 3]
    contribution_usd: StrictFiniteMoney
    incentive_cost_usd: NonNegativeMoney = Decimal("0")
    effective_on: StrictDate | None = None
    reported_on: StrictDate | None = None


class KnapsackBundleOption(FrozenContractModel):
    """Discrete 0/1 knapsack bundle option across one or more placement legs."""

    option_id: NonEmptyStr
    legs: tuple[tuple[NonEmptyStr, NonEmptyStr, NonNegativeMoney], ...] = Field(min_length=1)
    projected_outcomes: NonNegativeInt
    secondary_numerators: FrozenStrIntMap = Field(default_factory=lambda: MappingProxyType({}))
    secondary_denominators: FrozenStrIntMap = Field(default_factory=lambda: MappingProxyType({}))


class KnapsackSpec(FrozenContractModel):
    """Discrete fixed-bundle knapsack specification."""

    bundles: tuple[KnapsackBundleOption, ...] = Field(min_length=1)
    market_level_secondary_cap_pct: StrictFiniteNumber | None = None
    allow_partial_allocation: bool = False


class PartialCohortBoundRule(FrozenContractModel):
    """Worst-case / best-case cohort bounding rule for partial-window deliveries."""

    target_language_or_ad_hint: str | None = None
    target_ad_id: str | None = None
    cohort_denominator: PositiveInt
    adjudicated_count: NonNegativeInt
    unresolved_count: NonNegativeInt
    adjudicated_failures: NonNegativeInt
    max_extra_per_unresolved: NonNegativeInt = 1
    require_worst_case_within_limit: bool = True

    @model_validator(mode="after")
    def _check_cohort_counts(self) -> PartialCohortBoundRule:
        if self.adjudicated_count + self.unresolved_count > self.cohort_denominator:
            raise ValueError("adjudicated_count + unresolved_count exceeds cohort_denominator")
        if self.adjudicated_failures > self.adjudicated_count:
            raise ValueError("adjudicated_failures cannot exceed adjudicated_count")
        return self


class TestSlotSpec(FrozenContractModel):
    """Proposed A/B experiment slot cost and timing specification."""

    __test__: ClassVar[bool] = False

    slot_name: NonEmptyStr
    start_date: StrictDate
    total_cost_usd: NonNegativeMoney
    min_sample: NonNegativeInt
    daily_assign_rate: StrictFiniteNumber
    review_days: NonNegativeInt
    available_audience: NonNegativeInt
    test_result_deadline: StrictDate | None = None

    @model_validator(mode="after")
    def _check_rates(self) -> TestSlotSpec:
        if self.daily_assign_rate <= 0:
            raise ValueError("daily_assign_rate must be positive")
        return self


class CreativeComplianceRule(FrozenContractModel):
    """Creative clearance, CTA, media-count, language, or crop constraint."""

    target_ad_ids: tuple[NonEmptyStr, ...] | None = None
    requirement_text: NonEmptyStr
    required_media_count: NonNegativeInt | None = None
    required_cta: str | None = None
    forbidden_cta: tuple[NonEmptyStr, ...] | None = None
    required_language: str | None = None
    requires_margin_strips: bool = False
    allows_crop: bool = False
    forbids_crop_full_lock: bool = False
    source_surface: Literal["question", "ad_limit_reason"] = "ad_limit_reason"


class UnresolvedCondition(FrozenContractModel):
    """Explicit representation of an unresolved material condition blocking silent clearance."""

    condition_id: NonEmptyStr
    reason: NonEmptyStr
    stage: Literal[
        "stage_2_compiler",
        "stage_3_media",
        "stage_4_solver",
        "stage_5_narrator",
    ] = "stage_3_media"
    blocking: bool = True
    source_surface: str | None = None
    target_ad_id: str | None = None
    target_scope_id: str | None = None
    requires_workload: WorkloadId | None = None


class CaseConstraintSet(FrozenContractModel):
    """Compiled per-case constraints fed into Stage 3 media checks and Stage 4 solver."""

    case_id: NonEmptyStr
    locked_facts: tuple[LockedFact, ...] = ()
    shared_caps: tuple[SharedCapRule, ...] = ()
    min_confirmed_outcomes: NonNegativeInt | None = None
    indivisible_blocks: tuple[IndivisibleBlockSpec, ...] = ()
    net_value_terms: tuple[NetValueTerm, ...] = ()
    knapsack_problem: KnapsackSpec | None = None
    partial_cohort_rule: PartialCohortBoundRule | None = None
    test_slots: tuple[TestSlotSpec, ...] = ()
    settled_zero_ads: tuple[NonEmptyStr, ...] = ()
    zero_misroutes_required: bool = False
    creative_compliance_rules: tuple[CreativeComplianceRule, ...] = ()
    unresolved_conditions: tuple[UnresolvedCondition, ...] = ()
    peer_creative_idea_requested: bool = False
    video_edit_requested: bool = False
    new_creative_brief_requested: bool = False
    has_untemplated_qualitative_subquestion: bool = False


# ---------------------------------------------------------------------------
# Internal Domain Models: Safe Micro-Batching (H8)
# ---------------------------------------------------------------------------


class BatchItem(FrozenContractModel):
    """Single isolated item queued inside a `BatchEnvelope`."""

    item_id: NonEmptyStr
    workload_id: WorkloadId
    campaign_ids: frozenset[NonEmptyStr] = Field(min_length=1)
    asset_sha256s: frozenset[NonEmptyStr] = frozenset()
    mirror_keys: frozenset[NonEmptyStr] = frozenset()
    own_entities: frozenset[NonEmptyStr] = frozenset()
    own_numbers: frozenset[NonEmptyStr] = frozenset()
    locked_params: FrozenStrAnyMap = Field(default_factory=lambda: MappingProxyType({}))
    payload: FrozenStrAnyMap = Field(default_factory=lambda: MappingProxyType({}))
    est_input_tokens: NonNegativeInt = 0
    est_output_tokens: NonNegativeInt = 0


class BatchResultItem(FrozenContractModel):
    """Validated per-item result parsed from a micro-batch response."""

    item_id: NonEmptyStr
    status: Literal["ok", "error"]
    output: FrozenStrAnyMap | None = None
    error_message: str | None = None

    @model_validator(mode="after")
    def _check_result_state(self) -> BatchResultItem:
        if self.status == "ok" and self.output is None:
            raise ValueError("BatchResultItem with status='ok' must include output")
        return self


class BatchEnvelope(FrozenContractModel):
    """Anti-contamination micro-batch envelope enforcing frozen `H8` batch limits."""

    batch_id: NonEmptyStr
    workload_id: WorkloadId
    items: tuple[BatchItem, ...] = Field(min_length=1)
    results: tuple[BatchResultItem, ...] = ()
    finish_reason: str | None = None
    max_input_tokens: PositiveInt = 6000
    max_output_tokens: PositiveInt = 4096

    @model_validator(mode="after")
    def _check_batch_limits_and_isolation(self) -> BatchEnvelope:
        max_size = WORKLOAD_MAX_BATCH_SIZE[self.workload_id]
        if len(self.items) > max_size:
            raise ValueError(
                f"Batch size {len(self.items)} exceeds frozen limit {max_size} "
                f"for {self.workload_id}"
            )

        seen_item_ids: set[str] = set()
        seen_campaigns: set[str] = set()
        seen_assets: set[str] = set()
        seen_mirrors: set[str] = set()

        for item in self.items:
            if item.workload_id != self.workload_id:
                raise ValueError(
                    f"Item {item.item_id!r} workload {item.workload_id} != "
                    f"envelope {self.workload_id}"
                )
            if item.item_id in seen_item_ids:
                raise ValueError(f"Duplicate item_id in BatchEnvelope items: {item.item_id!r}")
            seen_item_ids.add(item.item_id)

            if len(self.items) > 1:
                if not item.campaign_ids.isdisjoint(seen_campaigns):
                    raise ValueError("Anti-contamination violation: co-batched same campaign_id")
                if item.asset_sha256s and not item.asset_sha256s.isdisjoint(seen_assets):
                    raise ValueError("Anti-contamination violation: co-batched same asset_sha256")
                if item.mirror_keys and not item.mirror_keys.isdisjoint(seen_mirrors):
                    raise ValueError("Anti-contamination violation: co-batched same mirror_key")
                seen_campaigns.update(item.campaign_ids)
                seen_assets.update(item.asset_sha256s)
                seen_mirrors.update(item.mirror_keys)

        seen_result_ids: set[str] = set()
        for res in self.results:
            if res.item_id in seen_result_ids:
                raise ValueError(f"Duplicate item_id in BatchEnvelope results: {res.item_id!r}")
            seen_result_ids.add(res.item_id)
        return self


# ---------------------------------------------------------------------------
# Internal Domain Models: Ordered Media & Creative Compliance (Stage 3)
# ---------------------------------------------------------------------------


class OrderedMediaAsset(FrozenContractModel):
    """Order-preserving carousel or single media asset sequence (`0..N-1`)."""

    ad_id: NonEmptyStr
    media_paths: tuple[NonEmptyStr, ...] = Field(min_length=1)
    slide_indices: tuple[NonNegativeInt, ...] | None = None
    asset_sha256s: tuple[Sha256Hex, ...] = ()
    media_type: Literal["image", "video", "carousel"] | None = None

    @model_validator(mode="after")
    def _check_ordered_slides(self) -> OrderedMediaAsset:
        expected_indices = tuple(range(len(self.media_paths)))
        if self.slide_indices is None:
            object.__setattr__(self, "slide_indices", expected_indices)
        elif self.slide_indices != expected_indices:
            raise ValueError(
                f"slide_indices must be strictly sequential 0..N-1 {expected_indices}, "
                f"got {self.slide_indices}"
            )
        if self.asset_sha256s and len(self.asset_sha256s) != len(self.media_paths):
            raise ValueError("asset_sha256s length must match media_paths length when provided")
        return self

    @property
    def slides(self) -> tuple[tuple[int, str], ...]:
        """Ordered `(slide_index, media_path)` pairs."""
        indices = (
            self.slide_indices
            if self.slide_indices is not None
            else tuple(range(len(self.media_paths)))
        )
        return tuple(zip(indices, self.media_paths, strict=True))


class VisualObservationCard(FrozenContractModel):
    """Asset-window visual inspection record distinguishing `start_ms=0` from `None`."""

    cache_key: NonEmptyStr
    ad_id: NonEmptyStr
    media_paths: tuple[NonEmptyStr, ...] = ()
    start_ms: NonNegativeInt | None = None
    end_ms: NonNegativeInt | None = None
    sampled_pts_ms: tuple[NonNegativeInt, ...] = ()
    strips_attached: bool = False
    observed_details: tuple[str, ...] = ()
    footer_or_border_text: str | None = None
    cited_timestamp_or_region: str | None = None
    cta_observed: str | None = None
    detected_language: str | None = None

    @model_validator(mode="after")
    def _check_timestamp_window(self) -> VisualObservationCard:
        _validate_ms_window(self.start_ms, self.end_ms, "VisualObservationCard")
        return self

    @property
    def has_explicit_start(self) -> bool:
        """Return True iff `start_ms` is explicitly set (including `start_ms=0`)."""
        return self.start_ms is not None

    @property
    def window_cache_token(self) -> tuple[int, int]:
        """Collision-free window token distinguishing `start_ms=0` (`0`) from `None` (`-1`)."""
        return (
            -1 if self.start_ms is None else self.start_ms,
            -1 if self.end_ms is None else self.end_ms,
        )


class CreativeComplianceVerdict(FrozenContractModel):
    """Unified fail-closed Stage 3 compliance verdict with deterministic override guard."""

    cache_key: NonEmptyStr
    ad_id: NonEmptyStr
    scope_id: str | None = None
    media_paths: tuple[NonEmptyStr, ...] = ()
    ordered_media: OrderedMediaAsset | None = None
    media_count: NonNegativeInt = 0
    cta_observed: str | None = None
    detected_language: str | None = None
    start_ms: NonNegativeInt | None = None
    end_ms: NonNegativeInt | None = None
    check_mode: CheckMode
    state: ComplianceState
    passes_deterministic_checks: bool | None = None
    passes_overall: bool | None = None
    confidence: ConfidenceLevel
    observed_details: tuple[str, ...] = ()
    footer_or_border_text: str | None = None
    cited_timestamp_or_region: str | None = None
    strips_attached: bool = False
    unresolved_conditions: tuple[UnresolvedCondition, ...] = ()

    @model_validator(mode="after")
    def _check_verdict_consistency(self) -> CreativeComplianceVerdict:
        _validate_ms_window(self.start_ms, self.end_ms, "CreativeComplianceVerdict")
        if self.passes_deterministic_checks is False and self.passes_overall is True:
            raise ValueError("Deterministic check failure overrides passes_overall; cannot be True")
        if self.passes_deterministic_checks is False and self.state == ComplianceState.PASS:
            raise ValueError("Deterministic check failure cannot yield ComplianceState.PASS")
        if self.state == ComplianceState.UNRESOLVED and self.passes_overall is True:
            raise ValueError("UNRESOLVED compliance verdict cannot set passes_overall=True")
        if self.state == ComplianceState.FAIL and self.passes_overall is True:
            raise ValueError("FAIL compliance verdict cannot set passes_overall=True")
        if self.state == ComplianceState.PASS and self.passes_overall is False:
            raise ValueError("PASS compliance verdict cannot set passes_overall=False")
        if (
            any(cond.blocking for cond in self.unresolved_conditions)
            and self.passes_overall is True
        ):
            raise ValueError("Blocking UnresolvedCondition forbids passes_overall=True")
        return self


# ---------------------------------------------------------------------------
# Internal Domain Models: Stage 1 Evidence & Stage 4 Solver Ledger
# ---------------------------------------------------------------------------


class VideoSegmentStat(FrozenContractModel):
    """Per-segment video playback and CTA click metrics aligned with SQLite schema."""

    segment_report_id: NonEmptyStr
    delivery_id: NonEmptyStr
    ad_id: NonEmptyStr
    segment_start_ms: NonNegativeInt
    segment_end_ms: PositiveInt
    playbacks_at_start: NonNegativeInt
    playbacks_at_end: NonNegativeInt
    cta_clicks: NonNegativeInt | None = None
    cta_rate_pct: StrictFiniteNumber | None = None
    completion_rate_pct: StrictFiniteNumber | None = None
    reported_on: StrictDate | None = None

    @model_validator(mode="after")
    def _check_segment_bounds(self) -> VideoSegmentStat:
        if self.segment_end_ms <= self.segment_start_ms:
            raise ValueError("segment_end_ms must exceed segment_start_ms")
        if self.playbacks_at_end > self.playbacks_at_start:
            raise ValueError("playbacks_at_end cannot exceed playbacks_at_start")
        return self


class MetricValue(FrozenContractModel):
    """Internal domain primary/outcome metric measurement."""

    name: NonEmptyStr
    value: StrictFiniteNumber | None = None
    unit: NonEmptyStr
    status: MetricStatus
    source_tier: SourceTier | None = None
    report_ids: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _check_status_value(self) -> MetricValue:
        _validate_metric_status_value(self.status, self.value)
        return self


class SecondaryMetricCheck(FrozenContractModel):
    """Internal domain secondary metric guardrail evaluation."""

    name: NonEmptyStr
    value: StrictFiniteNumber | None = None
    unit: NonEmptyStr = "percent"
    status: MetricStatus
    operator: ComparisonOperator
    limit: StrictFiniteNumber
    meets_limit: bool | None = None
    numerator: NonNegativeInt | None = None
    denominator: NonNegativeInt | None = None
    best_case_pct: StrictFiniteNumber | None = None
    worst_case_pct: StrictFiniteNumber | None = None
    unresolved_count: NonNegativeInt | None = None
    report_ids: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _check_secondary_invariants(self) -> SecondaryMetricCheck:
        _validate_secondary_consistency(
            self.status,
            self.value,
            self.meets_limit,
            self.numerator,
            self.denominator,
        )
        return self


FrozenSecondaryMap = Annotated[
    Mapping[NonEmptyStr, SecondaryMetricCheck],
    AfterValidator(_freeze_mapping),
    PlainSerializer(_unfreeze_for_json, when_used="json"),
]


class DeliveryEvidence(FrozenContractModel):
    """Unmerged raw delivery record assembled by Stage 1 retrieval."""

    delivery_id: NonEmptyStr
    scope_id: NonEmptyStr
    ad_id: NonEmptyStr
    eligible_scope: bool
    delivery_date: StrictDate | None = None
    spend_usd: NonNegativeMoney
    impressions: NonNegativeInt = 0
    clicks: NonNegativeInt = 0
    interactions: NonNegativeInt | None = None
    video_starts: NonNegativeInt | None = None
    scope_max_spend_usd: NonNegativeMoney | None = None
    ad_cap_usd: NonNegativeMoney | None = None
    remaining_capacity: NonNegativeInt | None = None
    outcome: MetricValue
    secondary_main: SecondaryMetricCheck
    extra_secondaries: FrozenSecondaryMap = Field(default_factory=lambda: MappingProxyType({}))
    video_segments: tuple[VideoSegmentStat, ...] = ()
    detected_language: str | None = None
    provenance: tuple[EvidenceProvenance, ...] = ()


class PooledDeliveryResult(FrozenContractModel):
    """Same-`(ad_id, scope_id)` pooled evidence aggregated upstream of solver modes."""

    ad_id: NonEmptyStr
    scope_id: NonEmptyStr
    pooled_delivery_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)
    spend_usd: NonNegativeMoney
    outcome_count: NonNegativeInt | None = None
    primary_metric: MetricValue
    secondary_metric: SecondaryMetricCheck
    extra_secondaries: FrozenSecondaryMap = Field(default_factory=lambda: MappingProxyType({}))
    effective_cap_usd: NonNegativeMoney | None = None
    video_segments: tuple[VideoSegmentStat, ...] = ()


class CaseEvidenceContext(FrozenContractModel):
    """Complete pre-cutoff evidence context for one case."""

    request: MarketingRequest
    campaign_knowledge: CampaignKnowledge | None = None
    eligible_scope_ids: tuple[NonEmptyStr, ...] = ()
    ineligible_scope_ids: tuple[NonEmptyStr, ...] = ()
    raw_deliveries: tuple[DeliveryEvidence, ...] = ()
    pooled_deliveries: tuple[PooledDeliveryResult, ...] = ()
    active_limit_reasons: FrozenStrStrMap = Field(default_factory=lambda: MappingProxyType({}))
    ab_test_records: FrozenStrAnyMap = Field(default_factory=lambda: MappingProxyType({}))
    provenance: tuple[EvidenceProvenance, ...] = ()


class EligibleCandidate(FrozenContractModel):
    """Candidate placement after Stage 4 guardrail and Stage 3 compliance checks."""

    ad_id: NonEmptyStr
    scope_id: NonEmptyStr
    spend_usd: NonNegativeMoney
    qualifying_outcomes: NonNegativeInt
    effective_cap_usd: NonNegativeMoney | None = None
    primary_score: StrictFiniteNumber
    compliance_verdict: CreativeComplianceVerdict | None = None
    passes_all_gates: bool = True


class AllocationDecision(FrozenContractModel):
    """Internal deterministic Stage 4 budget allocation decision."""

    ad_variant_id: NonEmptyStr
    scope_id: NonEmptyStr
    allocation_usd: NonNegativeMoney
    projected_outcomes: StrictFiniteNumber | None = None
    rule_applied: str | None = None


class ExperimentFeasibility(FrozenContractModel):
    """Deterministic budget and deadline feasibility for a proposed test."""

    slot_name: NonEmptyStr
    estimated_cost_usd: NonNegativeMoney
    available_for_test_usd: NonNegativeMoney
    fits_budget: bool
    fits_deadline: bool | None = None
    required_days: NonNegativeInt | None = None
    earliest_settled_date: StrictDate | None = None
    test_result_deadline: StrictDate | None = None
    sample_size_target: NonNegativeInt | None = None


class ComparisonSummary(FrozenContractModel):
    """Internal analyzed or proposed A/B comparison summary."""

    status: Literal["analyzed", "proposed"]
    comparison_id: NonEmptyStr | None = None
    arms: tuple[NonEmptyStr, ...] = Field(min_length=1)
    varied: tuple[NonEmptyStr, ...] = Field(min_length=1)
    held_fixed: tuple[NonEmptyStr, ...] = Field(min_length=1)
    contaminated_ineligible_scope: bool = False
    excluded_delivery_ids: tuple[NonEmptyStr, ...] = ()
    confounded: bool = False
    confound_reasons: tuple[NonEmptyStr, ...] = ()
    finding: str | None = None
    decision_rule: str | None = None
    feasibility: ExperimentFeasibility | None = None

    @model_validator(mode="after")
    def _check_comparison_id(self) -> ComparisonSummary:
        _validate_comparison_id(self.status, self.comparison_id, "ComparisonSummary")
        return self


class DecisionLedger(FrozenContractModel):
    """Deeply immutable deterministic Stage 4 solver output ledger."""

    case_id: NonEmptyStr
    budget_usd: NonNegativeMoney | None = None
    pooled_deliveries: tuple[PooledDeliveryResult, ...] = ()
    eligible_candidates: tuple[EligibleCandidate, ...] = ()
    allocations: tuple[AllocationDecision, ...] = ()
    unallocated_budget_usd: NonNegativeMoney
    test_feasibility: tuple[ExperimentFeasibility, ...] = ()
    video_segment_stats: tuple[VideoSegmentStat, ...] = ()
    derived_figures: FrozenStrAnyMap = Field(default_factory=lambda: MappingProxyType({}))
    ab_comparisons: tuple[ComparisonSummary, ...] = ()
    compliance_verdicts: tuple[CreativeComplianceVerdict, ...] = ()
    unresolved_conditions: tuple[UnresolvedCondition, ...] = ()

    @property
    def total_allocated_usd(self) -> Decimal:
        """Exact Decimal sum of allocated spend across funded placements."""
        return sum((alloc.allocation_usd for alloc in self.allocations), Decimal("0"))

    @model_validator(mode="after")
    def _check_ledger_invariants(self) -> DecisionLedger:
        alloc_keys: set[tuple[str, str]] = set()
        for alloc in self.allocations:
            key = (alloc.ad_variant_id, alloc.scope_id)
            if key in alloc_keys:
                raise ValueError(f"Duplicate allocation key: {key}")
            alloc_keys.add(key)

        pooled_keys: set[tuple[str, str]] = set()
        for pooled in self.pooled_deliveries:
            key = (pooled.ad_id, pooled.scope_id)
            if key in pooled_keys:
                raise ValueError(f"Duplicate pooled delivery key: {key}")
            pooled_keys.add(key)

        if self.budget_usd is not None:
            total = self.total_allocated_usd + self.unallocated_budget_usd
            if total != self.budget_usd:
                raise ValueError(
                    f"Budget conservation violated: allocated+unallocated={total} != "
                    f"{self.budget_usd}"
                )
        return self


# ---------------------------------------------------------------------------
# Tool Payloads
# ---------------------------------------------------------------------------


class RetrieveBriefInput(FrozenContractModel):
    """Input payload for brief retrieval tool."""

    case_id: NonEmptyStr
    campaign_id: NonEmptyStr
    as_of: StrictDate


class RetrieveBriefOutput(FrozenContractModel):
    """Output payload for brief retrieval tool."""

    case_id: NonEmptyStr
    campaign_id: NonEmptyStr
    campaign_knowledge: CampaignKnowledge
    provenance: EvidenceProvenance


class QueryPerformanceInput(FrozenContractModel):
    """Input payload for performance querying tool."""

    case_id: NonEmptyStr
    as_of: StrictDate
    success_event: NonEmptyStr
    secondary_metric: NonEmptyStr
    scope_ids: tuple[NonEmptyStr, ...] = ()
    include_ineligible: bool = False


class QueryPerformanceOutput(FrozenContractModel):
    """Output payload for performance querying tool."""

    case_id: NonEmptyStr
    as_of: StrictDate
    pooled_deliveries: tuple[PooledDeliveryResult, ...] = ()
    raw_deliveries: tuple[DeliveryEvidence, ...] = ()
    provenance: tuple[EvidenceProvenance, ...] = ()


class InspectCreativeInput(FrozenContractModel):
    """Input payload for creative and media inspection tool."""

    case_id: NonEmptyStr
    ad_id: NonEmptyStr
    scope_id: str | None = None
    check_mode: CheckMode
    start_ms: NonNegativeInt | None = None
    end_ms: NonNegativeInt | None = None
    rules: tuple[CreativeComplianceRule, ...] = ()

    @model_validator(mode="after")
    def _check_window_bounds(self) -> InspectCreativeInput:
        _validate_ms_window(self.start_ms, self.end_ms, "InspectCreativeInput")
        return self


class InspectCreativeOutput(FrozenContractModel):
    """Output payload for creative and media inspection tool."""

    case_id: NonEmptyStr
    ad_id: NonEmptyStr
    verdict: CreativeComplianceVerdict
    observation_card: VisualObservationCard | None = None


class EvaluateComparisonInput(FrozenContractModel):
    """Input payload for A/B comparison and feasibility evaluation tool."""

    case_id: NonEmptyStr
    as_of: StrictDate
    comparison_id: str | None = None
    proposed_arms: tuple[NonEmptyStr, ...] = ()
    test_slot: TestSlotSpec | None = None
    available_budget_usd: NonNegativeMoney | None = None


class EvaluateComparisonOutput(FrozenContractModel):
    """Output payload for A/B comparison and feasibility evaluation tool."""

    case_id: NonEmptyStr
    comparisons: tuple[ComparisonSummary, ...] = ()
    feasibility: tuple[ExperimentFeasibility, ...] = ()
    provenance: tuple[EvidenceProvenance, ...] = ()


# ---------------------------------------------------------------------------
# Tracing & Evaluation Verdict Contracts
# ---------------------------------------------------------------------------


class ToolCallTrace(FrozenContractModel):
    """Immutable telemetry record for one tool or AI model call."""

    call_id: NonEmptyStr
    tool_name: NonEmptyStr
    workload_id: WorkloadId | None = None
    runtime_mode: RuntimeMode
    model_name: str | None = None
    cache_hit: bool = False
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    estimated_cost_usd: NonNegativeMoney = Decimal("0")
    latency_ms: NonNegativeMoney = Decimal("0")
    status: Literal["ok", "error", "cached", "abstained"] = "ok"


class CaseTrace(FrozenContractModel):
    """Per-case execution trace aggregating tool calls and unresolved conditions."""

    case_id: NonEmptyStr
    run_id: NonEmptyStr
    runtime_mode: RuntimeMode
    tool_calls: tuple[ToolCallTrace, ...] = ()
    unresolved_conditions: tuple[UnresolvedCondition, ...] = ()
    total_input_tokens: NonNegativeInt = 0
    total_output_tokens: NonNegativeInt = 0
    total_estimated_cost_usd: NonNegativeMoney = Decimal("0")


class EvaluationVerdictContract(FrozenContractModel):
    """Typed schema contract mirroring clean-room evaluator verdicts.

    Note: `evaluation/main.py` implements its own stdlib-only frozen dataclass
    without importing `agent.models` to preserve clean-room separation (`BI-08`).
    """

    case_id: NonEmptyStr
    overall_verdict: Literal["PASS", "FAIL"]
    evidence_pass: bool
    math_decision_pass: bool
    copy_cta_structural_pass: bool
    cross_check_pass: bool
    visual_and_prose_status: Literal["TRACE_VERIFIED_ONLY", "HUMAN_OR_VLM_AUDITED"]
    failures: tuple[str, ...] = ()
    checked_steps: tuple[str, ...] = ()
    summary_reason: NonEmptyStr

    @model_validator(mode="after")
    def _check_verdict_alignment(self) -> EvaluationVerdictContract:
        all_passed = (
            self.evidence_pass
            and self.math_decision_pass
            and self.copy_cta_structural_pass
            and self.cross_check_pass
        )
        if not all_passed and self.overall_verdict == "PASS":
            raise ValueError("overall_verdict cannot be 'PASS' when any verification gate failed")
        return self
