"""P1.4 Deterministic Stage 1 Evidence Compiler & Same-Scope Pooling for UOCA-v3.2.

Enforces strict pre-cutoff temporal filtering (`reported_on <= as_of` and
`effective_on <= as_of`), Tier 1 > Tier 2 source authority precedence, latest-report
NULL supersession, upstream same-`(ad_id, scope_id)` delivery pooling strictly
over `eligible == 1` scopes, and exact `Decimal` spend/cap accounting.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Any

from agent.ingestion import RawDatasetSnapshot, _natural_id_key
from agent.media import detect_ad_language
from agent.models import (
    CampaignKnowledge,
    CaseConstraintSet,
    CaseEvidenceContext,
    ComparisonOperator,
    DeliveryEvidence,
    EvidenceProvenance,
    MarketingRequest,
    MetricStatus,
    MetricValue,
    ObjectiveType,
    PartialCohortBoundRule,
    PooledDeliveryResult,
    SecondaryMetricCheck,
    SourceTier,
    VideoSegmentStat,
)

TIER2_MEASUREMENT_MARKERS: tuple[str, ...] = (
    "operational dashboard",
    "dashboard placeholder",
    "provisional",
    "incomplete",
    "partial export",
)

_ID_NUM_RE = re.compile(r"^(.*?)_(\d+)$")

_LANG_HINT_MAP: Mapping[str, str] = {
    "en": "en",
    "english": "en",
    "es": "es",
    "spanish": "es",
    "te": "te",
    "telugu": "te",
    "vi": "vi",
    "vietnamese": "vi",
}


def _numeric_id(identifier: str | None) -> int:
    if not identifier:
        return 0
    match = _ID_NUM_RE.match(str(identifier))
    return int(match.group(2)) if match else 0


def _to_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean cannot be converted to date")
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return date.fromisoformat(text)
    raise ValueError(f"Unsupported date value: {value!r}")


def _to_decimal_or_none(value: Any) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        dec = value
    else:
        dec = Decimal(str(value))
    return Decimal("0") if dec == 0 else dec


def _row_sha256(row: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        dict(row), sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def is_tier2_measurement_definition(mdef: str | None) -> bool:
    """Return True if `measurement_definition` contains any Tier-2 non-authoritative marker."""
    if not mdef:
        return False
    low = mdef.lower()
    return any(marker in low for marker in TIER2_MEASUREMENT_MARKERS)


def resolve_active_ad_limit(
    rows: Sequence[Mapping[str, Any]], as_of: date
) -> tuple[Mapping[str, Any] | None, tuple[str, ...]]:
    """Resolve active ad_limit (`reported_on <= as_of` and `effective_on <= as_of`).

    Sorts by `(effective_on, reported_on, numeric_id(limit_id))`. On equal
    `(effective_on, reported_on)` ties with multiple distinct `max_spend_usd`
    values, selects the conservative minimum `max_spend_usd` and emits an explicit
    conflict warning.
    """
    pre: list[tuple[date, date, int, Mapping[str, Any]]] = []
    for row in rows:
        rep_d = _to_date(row.get("reported_on"))
        eff_d = _to_date(row.get("effective_on"))
        if rep_d is None or eff_d is None:
            continue
        if rep_d <= as_of and eff_d <= as_of:
            pre.append((eff_d, rep_d, _numeric_id(row.get("limit_id")), row))

    if not pre:
        return None, ()

    pre.sort(key=lambda item: (item[0], item[1], item[2], str(item[3].get("limit_id") or "")))
    top_eff, top_rep, _, top_row = pre[-1]
    tied = [item for item in pre if item[0] == top_eff and item[1] == top_rep]

    if len(tied) > 1:
        distinct_caps = {_to_decimal_or_none(item[3].get("max_spend_usd")) for item in tied}
        if len(distinct_caps) > 1:
            chosen_item = min(
                tied,
                key=lambda item: (
                    item[3].get("max_spend_usd") is None,
                    _to_decimal_or_none(item[3].get("max_spend_usd")) or Decimal("0"),
                    -item[2],
                ),
            )
            chosen = chosen_item[3]
            cap_list = sorted(
                ("None" if c is None else str(c) for c in distinct_caps),
            )
            warning = (
                "AD_LIMIT_CONFLICTING_TIE: "
                f"scope_id={chosen.get('scope_id')} ad_id={chosen.get('ad_id')} "
                f"effective_on={top_eff.isoformat()} reported_on={top_rep.isoformat()} "
                f"caps={cap_list} selected_min={_to_decimal_or_none(chosen.get('max_spend_usd'))}"
            )
            return chosen, (warning,)

    return top_row, ()


def resolve_latest_outcome(
    rows: Sequence[Mapping[str, Any]], as_of: date, success_event: str
) -> tuple[Mapping[str, Any] | None, SourceTier | None]:
    """Select latest pre-cutoff `outcome` report preferring Tier-1 authority over recency."""
    pre: list[tuple[date, int, Mapping[str, Any]]] = []
    for row in rows:
        if row.get("stage") != "outcome" or row.get("event") != success_event:
            continue
        rep_d = _to_date(row.get("reported_on"))
        if rep_d is not None and rep_d <= as_of:
            pre.append((rep_d, _numeric_id(row.get("report_id")), row))

    if not pre:
        return None, None

    t1 = [
        item
        for item in pre
        if not is_tier2_measurement_definition(item[2].get("measurement_definition"))
    ]
    if t1:
        pool = t1
        tier = SourceTier.TIER_1
    else:
        pool = pre
        tier = SourceTier.TIER_2

    pool.sort(key=lambda item: (item[0], item[1], str(item[2].get("report_id") or "")))
    return pool[-1][2], tier


def resolve_latest_secondary(
    rows: Sequence[Mapping[str, Any]], as_of: date, metric: str
) -> Mapping[str, Any] | None:
    """Select latest pre-cutoff secondary report before inspecting NULL numerator/denominator."""
    pre: list[tuple[date, int, Mapping[str, Any]]] = []
    for row in rows:
        if row.get("metric") != metric:
            continue
        rep_d = _to_date(row.get("reported_on"))
        if rep_d is not None and rep_d <= as_of:
            pre.append((rep_d, _numeric_id(row.get("report_id")), row))

    if not pre:
        return None

    pre.sort(key=lambda item: (item[0], item[1], str(item[2].get("report_id") or "")))
    return pre[-1][2]


def _exact_meets_limit(
    numerator: int,
    denominator: int,
    operator: ComparisonOperator,
    limit_pct: Decimal | int | float,
) -> bool:
    limit_dec = Decimal(str(limit_pct))
    lhs = Decimal(numerator) * Decimal("100")
    rhs = limit_dec * Decimal(denominator)
    if operator == ComparisonOperator.LE:
        return lhs <= rhs
    return lhs >= rhs


def _build_secondary_check_from_row(
    row: Mapping[str, Any] | None,
    metric_name: str,
    operator: ComparisonOperator,
    limit_pct: Decimal | int | float,
) -> SecondaryMetricCheck:
    if row is None:
        return SecondaryMetricCheck(
            name=metric_name,
            value=None,
            unit="percent",
            status=MetricStatus.UNAVAILABLE,
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
        )

    rep_ids = (str(row["report_id"]),)
    raw_num = row.get("numerator")
    raw_den = row.get("denominator")
    if raw_num is None or raw_den is None:
        return SecondaryMetricCheck(
            name=metric_name,
            value=None,
            unit="percent",
            status=MetricStatus.PENDING,
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=int(raw_den) if raw_den is not None else None,
            report_ids=rep_ids,
        )

    num = int(raw_num)
    den = int(raw_den)
    if den <= 0:
        return SecondaryMetricCheck(
            name=metric_name,
            value=None,
            unit="percent",
            status=MetricStatus.UNAVAILABLE,
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=num,
            denominator=den,
            report_ids=rep_ids,
        )

    exact_rate = float((Decimal(num) * Decimal("100")) / Decimal(den))
    meets = _exact_meets_limit(num, den, operator, limit_pct)
    return SecondaryMetricCheck(
        name=metric_name,
        value=exact_rate,
        unit="percent",
        status=MetricStatus.CONFIRMED,
        operator=operator,
        limit=limit_pct,
        meets_limit=meets,
        numerator=num,
        denominator=den,
        report_ids=rep_ids,
    )


def _matches_partial_cohort_rule(
    rule: PartialCohortBoundRule, ad_id: str, detected_lang: str
) -> bool:
    if rule.target_ad_id is not None and ad_id == rule.target_ad_id:
        return True
    if rule.target_language_or_ad_hint is not None:
        hint = rule.target_language_or_ad_hint.strip().lower()
        if ad_id.lower() == hint:
            return True
        expected_lang = _LANG_HINT_MAP.get(hint, hint)
        if detected_lang == expected_lang:
            return True
    return False


def _apply_partial_cohort_rule(
    rule: PartialCohortBoundRule,
    request: MarketingRequest,
    base_report_ids: tuple[str, ...],
) -> SecondaryMetricCheck:
    denom = rule.cohort_denominator
    adj_fail = rule.adjudicated_failures
    unres = rule.unresolved_count
    worst_fail = min(denom, adj_fail + unres * rule.max_extra_per_unresolved)

    best_pct = float((Decimal(adj_fail) * Decimal("100")) / Decimal(denom))
    worst_pct = float((Decimal(worst_fail) * Decimal("100")) / Decimal(denom))
    limit_dec = Decimal(str(request.secondary_limit_pct))

    if request.secondary_operator == ComparisonOperator.LE:
        reported_val = worst_pct
        check_num = worst_fail if rule.require_worst_case_within_limit else adj_fail
        meets = Decimal(check_num) * Decimal("100") <= limit_dec * Decimal(denom)
    else:
        reported_val = best_pct
        check_num = adj_fail if rule.require_worst_case_within_limit else worst_fail
        meets = Decimal(check_num) * Decimal("100") >= limit_dec * Decimal(denom)

    return SecondaryMetricCheck(
        name=request.secondary_metric,
        value=reported_val,
        unit="percent",
        status=MetricStatus.PARTIAL_WINDOW,
        operator=request.secondary_operator,
        limit=request.secondary_limit_pct,
        meets_limit=meets,
        numerator=adj_fail,
        denominator=denom,
        best_case_pct=best_pct,
        worst_case_pct=worst_pct,
        unresolved_count=unres,
        report_ids=base_report_ids,
    )


def _build_video_segments(
    rows: Sequence[Mapping[str, Any]], ad_id: str, as_of: date
) -> tuple[tuple[VideoSegmentStat, ...], tuple[EvidenceProvenance, ...]]:
    pre: list[tuple[int, tuple[str, int, str], Mapping[str, Any]]] = []
    for row in rows:
        rep_d = _to_date(row.get("reported_on"))
        if rep_d is not None and rep_d <= as_of:
            seg_start = int(row["segment_start_ms"])
            seg_id = str(row["segment_report_id"])
            pre.append((seg_start, _natural_id_key(seg_id), row))

    pre.sort(key=lambda item: (item[0], item[1]))
    stats: list[VideoSegmentStat] = []
    provs: list[EvidenceProvenance] = []
    for _, _, row in pre:
        ps = int(row["playbacks_at_start"])
        pe = int(row["playbacks_at_end"])
        cta_clicks = int(row["cta_clicks"]) if row.get("cta_clicks") is not None else None
        cta_rate = round(cta_clicks / ps * 100.0, 2) if ps > 0 and cta_clicks is not None else None
        comp_rate = round(pe / ps * 100.0, 2) if ps > 0 else None
        stat = VideoSegmentStat(
            segment_report_id=str(row["segment_report_id"]),
            delivery_id=str(row["delivery_id"]),
            ad_id=ad_id,
            segment_start_ms=int(row["segment_start_ms"]),
            segment_end_ms=int(row["segment_end_ms"]),
            playbacks_at_start=ps,
            playbacks_at_end=pe,
            cta_clicks=cta_clicks,
            cta_rate_pct=cta_rate,
            completion_rate_pct=comp_rate,
            reported_on=row["reported_on"],
        )
        stats.append(stat)
        provs.append(
            EvidenceProvenance(
                source_id=stat.segment_report_id,
                source_tier=SourceTier.DATABASE,
                source_path="video_segment_metrics.sqlite",
                sha256=_row_sha256(row),
                reported_on=stat.reported_on,
            )
        )
    return tuple(stats), tuple(provs)


def _compute_primary_metric(
    request: MarketingRequest,
    status: MetricStatus,
    outcome_count: int | None,
    spend_usd: Decimal,
    ad_id: str,
    scope_id: str,
    constraints: CaseConstraintSet | None,
    source_tier: SourceTier | None,
    report_ids: tuple[str, ...],
) -> MetricValue:
    obj = request.objective
    unit = "count" if obj == ObjectiveType.MAX_CONFIRMED_OUTCOMES else "USD"
    if status != MetricStatus.CONFIRMED:
        return MetricValue(
            name=obj.value,
            value=None,
            unit=unit,
            status=status,
            source_tier=source_tier,
            report_ids=report_ids,
        )

    assert outcome_count is not None
    if obj == ObjectiveType.COST_PER_OUTCOME:
        if outcome_count == 0:
            return MetricValue(
                name=obj.value,
                value=None,
                unit=unit,
                status=MetricStatus.UNAVAILABLE,
                source_tier=source_tier,
                report_ids=report_ids,
            )
        return MetricValue(
            name=obj.value,
            value=spend_usd / Decimal(outcome_count),
            unit=unit,
            status=MetricStatus.CONFIRMED,
            source_tier=source_tier,
            report_ids=report_ids,
        )

    if obj == ObjectiveType.MAX_CONFIRMED_OUTCOMES:
        return MetricValue(
            name=obj.value,
            value=outcome_count,
            unit=unit,
            status=MetricStatus.CONFIRMED,
            source_tier=source_tier,
            report_ids=report_ids,
        )

    # ObjectiveType.NET_VALUE
    if outcome_count == 0:
        return MetricValue(
            name=obj.value,
            value=-spend_usd,
            unit=unit,
            status=MetricStatus.CONFIRMED,
            source_tier=source_tier,
            report_ids=report_ids,
        )

    if request.outcome_value_usd is not None:
        net_val = Decimal(outcome_count) * request.outcome_value_usd - spend_usd
        return MetricValue(
            name=obj.value,
            value=net_val,
            unit=unit,
            status=MetricStatus.CONFIRMED,
            source_tier=source_tier,
            report_ids=report_ids,
        )

    if constraints is not None and constraints.net_value_terms:
        exact_scope_term = next(
            (t for t in constraints.net_value_terms if t.ad_id == ad_id and t.scope_id == scope_id),
            None,
        )
        ad_term = exact_scope_term or next(
            (t for t in constraints.net_value_terms if t.ad_id == ad_id and t.scope_id is None),
            None,
        )
        if ad_term is not None:
            per_unit = ad_term.contribution_usd - ad_term.incentive_cost_usd
            net_val = Decimal(outcome_count) * per_unit - spend_usd
            return MetricValue(
                name=obj.value,
                value=net_val,
                unit=unit,
                status=MetricStatus.CONFIRMED,
                source_tier=source_tier,
                report_ids=report_ids,
            )

    return MetricValue(
        name=obj.value,
        value=None,
        unit=unit,
        status=MetricStatus.UNAVAILABLE,
        source_tier=source_tier,
        report_ids=report_ids,
    )


def _pool_secondary_checks(
    checks: Sequence[SecondaryMetricCheck],
    metric_name: str,
    operator: ComparisonOperator,
    limit_pct: Decimal | int | float,
) -> SecondaryMetricCheck:
    if len(checks) == 1:
        return checks[0]

    report_ids = tuple(dict.fromkeys(rid for ch in checks for rid in ch.report_ids))
    if all(ch.status == MetricStatus.CONFIRMED for ch in checks):
        num = sum(int(ch.numerator) for ch in checks if ch.numerator is not None)
        den = sum(int(ch.denominator) for ch in checks if ch.denominator is not None)
        if den <= 0:
            return SecondaryMetricCheck(
                name=metric_name,
                value=None,
                unit="percent",
                status=MetricStatus.UNAVAILABLE,
                operator=operator,
                limit=limit_pct,
                meets_limit=None,
                numerator=num,
                denominator=den,
                report_ids=report_ids,
            )
        exact_rate = float((Decimal(num) * Decimal("100")) / Decimal(den))
        meets = _exact_meets_limit(num, den, operator, limit_pct)
        return SecondaryMetricCheck(
            name=metric_name,
            value=exact_rate,
            unit="percent",
            status=MetricStatus.CONFIRMED,
            operator=operator,
            limit=limit_pct,
            meets_limit=meets,
            numerator=num,
            denominator=den,
            report_ids=report_ids,
        )

    if any(ch.status == MetricStatus.PENDING for ch in checks):
        return SecondaryMetricCheck(
            name=metric_name,
            value=None,
            unit="percent",
            status=MetricStatus.PENDING,
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            report_ids=report_ids,
        )

    return SecondaryMetricCheck(
        name=metric_name,
        value=None,
        unit="percent",
        status=MetricStatus.UNAVAILABLE,
        operator=operator,
        limit=limit_pct,
        meets_limit=None,
        report_ids=report_ids,
    )


def _compute_effective_cap(deliveries: Sequence[DeliveryEvidence]) -> Decimal | None:
    caps: list[Decimal] = []
    for d in deliveries:
        if d.remaining_capacity == 0:
            return Decimal("0")
        if d.scope_max_spend_usd is not None:
            if d.scope_max_spend_usd == 0:
                return Decimal("0")
            caps.append(d.scope_max_spend_usd)
        if d.ad_cap_usd is not None:
            if d.ad_cap_usd == 0:
                return Decimal("0")
            caps.append(d.ad_cap_usd)
    return min(caps) if caps else None


def compile_case_evidence(
    request: MarketingRequest,
    snapshot: RawDatasetSnapshot,
    *,
    knowledge: CampaignKnowledge | None = None,
    constraints: CaseConstraintSet | None = None,
) -> CaseEvidenceContext:
    """Assemble immutable pre-cutoff `CaseEvidenceContext` and upstream pooled evidence."""
    as_of = request.as_of
    as_of_iso = as_of.isoformat()

    case_scopes = sorted(
        (sc for sc in snapshot.case_scopes if sc.get("case_id") == request.case_id),
        key=lambda sc: _natural_id_key(str(sc["scope_id"])),
    )
    scope_by_id = {str(sc["scope_id"]): sc for sc in case_scopes}
    eligible_scope_ids = tuple(str(sc["scope_id"]) for sc in case_scopes if sc["eligible"] == 1)
    ineligible_scope_ids = tuple(str(sc["scope_id"]) for sc in case_scopes if sc["eligible"] != 1)

    case_delivs = sorted(
        (d for d in snapshot.delivery_report if str(d["scope_id"]) in scope_by_id),
        key=lambda d: (
            _natural_id_key(str(d["scope_id"])),
            _natural_id_key(str(d["ad_id"])),
            _natural_id_key(str(d["delivery_id"])),
        ),
    )
    deliv_by_id = {str(d["delivery_id"]): d for d in case_delivs}

    outs_by_deliv: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in snapshot.outcome_reports:
        did = str(row["delivery_id"])
        if did in deliv_by_id:
            outs_by_deliv[did].append(row)

    secs_by_deliv: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in snapshot.secondary_reports:
        did = str(row["delivery_id"])
        if did in deliv_by_id:
            secs_by_deliv[did].append(row)

    vsegs_by_deliv: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in snapshot.video_segment_metrics:
        did = str(row["delivery_id"])
        if did in deliv_by_id:
            vsegs_by_deliv[did].append(row)

    lims_by_sa: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in snapshot.ad_limits:
        sid = str(row["scope_id"])
        if sid in scope_by_id:
            lims_by_sa[(sid, str(row["ad_id"]))].append(row)

    ads_by_id = {str(a["ad_id"]): a for a in snapshot.ads}
    partial_rule = constraints.partial_cohort_rule if constraints is not None else None

    raw_deliveries: list[DeliveryEvidence] = []
    active_limit_reasons: dict[str, str] = {}
    all_provs: list[EvidenceProvenance] = []

    if knowledge is not None:
        all_provs.append(
            EvidenceProvenance(
                source_id=knowledge.campaign_id,
                source_tier=SourceTier.BRIEF,
                source_path=knowledge.source_path,
                sha256=knowledge.file_sha256,
            )
        )

    for d in case_delivs:
        did = str(d["delivery_id"])
        sid = str(d["scope_id"])
        aid = str(d["ad_id"])
        sc = scope_by_id[sid]
        eligible_flag = sc["eligible"] == 1
        ad_row = ads_by_id[aid]
        detected_lang = detect_ad_language(ad_row.get("ad_copy"))

        deliv_provs: list[EvidenceProvenance] = [
            EvidenceProvenance(
                source_id=did,
                source_tier=SourceTier.DATABASE,
                source_path="delivery_report.sqlite",
                sha256=_row_sha256(d),
                reported_on=d.get("delivery_date"),
            ),
            EvidenceProvenance(
                source_id=sid,
                source_tier=SourceTier.DATABASE,
                source_path="case_scopes.sqlite",
                sha256=_row_sha256(sc),
            ),
            EvidenceProvenance(
                source_id=aid,
                source_tier=SourceTier.DATABASE,
                source_path="ads.sqlite",
                sha256=_row_sha256(ad_row),
            ),
        ]

        # Outcome resolution (Tier 1 > Tier 2 authority, latest NULL preserved)
        chosen_out, out_tier = resolve_latest_outcome(
            outs_by_deliv[did], as_of, request.success_event
        )
        if chosen_out is None:
            outcome_metric = MetricValue(
                name=request.success_event,
                value=None,
                unit="count",
                status=MetricStatus.UNAVAILABLE,
                source_tier=None,
                report_ids=(),
            )
        else:
            rep_id = str(chosen_out["report_id"])
            raw_cnt = chosen_out.get("count")
            outcome_metric = MetricValue(
                name=request.success_event,
                value=int(raw_cnt) if raw_cnt is not None else None,
                unit="count",
                status=MetricStatus.PENDING if raw_cnt is None else MetricStatus.CONFIRMED,
                source_tier=out_tier,
                report_ids=(rep_id,),
            )
            assert out_tier is not None
            deliv_provs.append(
                EvidenceProvenance(
                    source_id=rep_id,
                    source_tier=out_tier,
                    source_path="outcome_reports.sqlite",
                    sha256=_row_sha256(chosen_out),
                    reported_on=chosen_out.get("reported_on"),
                    measurement_definition=chosen_out.get("measurement_definition"),
                )
            )

        # Main secondary resolution + PartialCohortBoundRule
        chosen_sec = resolve_latest_secondary(secs_by_deliv[did], as_of, request.secondary_metric)
        if chosen_sec is not None:
            deliv_provs.append(
                EvidenceProvenance(
                    source_id=str(chosen_sec["report_id"]),
                    source_tier=SourceTier.DATABASE,
                    source_path="secondary_reports.sqlite",
                    sha256=_row_sha256(chosen_sec),
                    reported_on=chosen_sec.get("reported_on"),
                )
            )

        if (
            partial_rule is not None
            and (chosen_sec is None or chosen_sec.get("numerator") is None)
            and _matches_partial_cohort_rule(partial_rule, aid, detected_lang)
        ):
            base_rids = (str(chosen_sec["report_id"]),) if chosen_sec is not None else ()
            sec_main = _apply_partial_cohort_rule(partial_rule, request, base_rids)
        else:
            sec_main = _build_secondary_check_from_row(
                chosen_sec,
                request.secondary_metric,
                request.secondary_operator,
                request.secondary_limit_pct,
            )

        # Extra pre-cutoff secondary metrics (e.g. live_mode_misrouting_rate)
        extra_metric_names = sorted(
            {
                str(r["metric"])
                for r in secs_by_deliv[did]
                if r.get("reported_on")
                and str(r["reported_on"]) <= as_of_iso
                and str(r["metric"]) != request.secondary_metric
            }
        )
        extra_secs: dict[str, SecondaryMetricCheck] = {}
        for m_name in extra_metric_names:
            chosen_extra = resolve_latest_secondary(secs_by_deliv[did], as_of, m_name)
            extra_secs[m_name] = _build_secondary_check_from_row(
                chosen_extra, m_name, ComparisonOperator.LE, 0
            )
            if chosen_extra is not None:
                deliv_provs.append(
                    EvidenceProvenance(
                        source_id=str(chosen_extra["report_id"]),
                        source_tier=SourceTier.DATABASE,
                        source_path="secondary_reports.sqlite",
                        sha256=_row_sha256(chosen_extra),
                        reported_on=chosen_extra.get("reported_on"),
                    )
                )

        # Active pre-cutoff ad_limit
        chosen_lim, _ = resolve_active_ad_limit(lims_by_sa[(sid, aid)], as_of)
        ad_cap_usd: Decimal | None = None
        rem_cap: int | None = None
        if chosen_lim is not None:
            ad_cap_usd = _to_decimal_or_none(chosen_lim.get("max_spend_usd"))
            rem_cap = (
                int(chosen_lim["remaining_capacity"])
                if chosen_lim.get("remaining_capacity") is not None
                else None
            )
            lim_id = str(chosen_lim["limit_id"])
            if eligible_flag and chosen_lim.get("reason") is not None:
                active_limit_reasons[lim_id] = str(chosen_lim["reason"])
            deliv_provs.append(
                EvidenceProvenance(
                    source_id=lim_id,
                    source_tier=SourceTier.DATABASE,
                    source_path="ad_limits.sqlite",
                    sha256=_row_sha256(chosen_lim),
                    reported_on=chosen_lim.get("reported_on"),
                    effective_on=chosen_lim.get("effective_on"),
                )
            )

        # Pre-cutoff video_segment_metrics
        vsegs, vseg_provs = _build_video_segments(vsegs_by_deliv[did], aid, as_of)
        deliv_provs.extend(vseg_provs)

        deliv_ev = DeliveryEvidence(
            delivery_id=did,
            scope_id=sid,
            ad_id=aid,
            eligible_scope=eligible_flag,
            delivery_date=d.get("delivery_date"),
            spend_usd=Decimal(str(d["spend_usd"])),
            impressions=int(d.get("impressions") or 0),
            clicks=int(d.get("clicks") or 0),
            interactions=int(d["interactions"]) if d.get("interactions") is not None else None,
            video_starts=int(d["video_starts"]) if d.get("video_starts") is not None else None,
            scope_max_spend_usd=_to_decimal_or_none(sc.get("max_spend_usd")),
            ad_cap_usd=ad_cap_usd,
            remaining_capacity=rem_cap,
            outcome=outcome_metric,
            secondary_main=sec_main,
            extra_secondaries=extra_secs,
            video_segments=vsegs,
            detected_language=detected_lang,
            provenance=tuple(deliv_provs),
        )
        raw_deliveries.append(deliv_ev)
        all_provs.extend(deliv_provs)

    # Upstream same-(ad_id, scope_id) pooling strictly over eligible == 1 scopes!
    elig_groups: dict[tuple[str, str], list[DeliveryEvidence]] = defaultdict(list)
    for d_ev in raw_deliveries:
        if d_ev.eligible_scope:
            elig_groups[(d_ev.ad_id, d_ev.scope_id)].append(d_ev)

    pooled_results: list[PooledDeliveryResult] = []
    for ad_id, scope_id in sorted(
        elig_groups.keys(),
        key=lambda pair: (_natural_id_key(pair[1]), _natural_id_key(pair[0])),
    ):
        ds = elig_groups[(ad_id, scope_id)]
        pooled_ids = tuple(d.delivery_id for d in ds)
        total_spend = sum((d.spend_usd for d in ds), Decimal("0"))

        out_rids = tuple(dict.fromkeys(rid for d in ds for rid in d.outcome.report_ids))
        out_tier_pooled: SourceTier | None = None
        if any(d.outcome.source_tier == SourceTier.TIER_2 for d in ds):
            out_tier_pooled = SourceTier.TIER_2
        elif any(d.outcome.source_tier == SourceTier.TIER_1 for d in ds):
            out_tier_pooled = SourceTier.TIER_1

        if all(d.outcome.status == MetricStatus.CONFIRMED for d in ds):
            pooled_out_status = MetricStatus.CONFIRMED
            pooled_out_count: int | None = sum(int(d.outcome.value) for d in ds)
        elif any(d.outcome.status == MetricStatus.PENDING for d in ds):
            pooled_out_status = MetricStatus.PENDING
            pooled_out_count = None
        else:
            pooled_out_status = MetricStatus.UNAVAILABLE
            pooled_out_count = None

        primary_metric = _compute_primary_metric(
            request=request,
            status=pooled_out_status,
            outcome_count=pooled_out_count,
            spend_usd=total_spend,
            ad_id=ad_id,
            scope_id=scope_id,
            constraints=constraints,
            source_tier=out_tier_pooled,
            report_ids=out_rids,
        )

        pooled_secondary = _pool_secondary_checks(
            [d.secondary_main for d in ds],
            request.secondary_metric,
            request.secondary_operator,
            request.secondary_limit_pct,
        )

        extra_names = sorted({m for d in ds for m in d.extra_secondaries})
        pooled_extras: dict[str, SecondaryMetricCheck] = {}
        for m_name in extra_names:
            checks = [d.extra_secondaries[m_name] for d in ds if m_name in d.extra_secondaries]
            if len(checks) == len(ds):
                pooled_extras[m_name] = _pool_secondary_checks(
                    checks, m_name, ComparisonOperator.LE, 0
                )
            else:
                pooled_extras[m_name] = SecondaryMetricCheck(
                    name=m_name,
                    value=None,
                    unit="percent",
                    status=(
                        MetricStatus.PENDING
                        if any(c.status == MetricStatus.PENDING for c in checks)
                        else MetricStatus.UNAVAILABLE
                    ),
                    operator=ComparisonOperator.LE,
                    limit=0,
                    meets_limit=None,
                    report_ids=tuple(dict.fromkeys(rid for c in checks for rid in c.report_ids)),
                )

        pooled_vsegs = tuple(
            sorted(
                (vs for d in ds for vs in d.video_segments),
                key=lambda vs: (vs.segment_start_ms, _natural_id_key(vs.segment_report_id)),
            )
        )

        pooled_results.append(
            PooledDeliveryResult(
                ad_id=ad_id,
                scope_id=scope_id,
                pooled_delivery_ids=pooled_ids,
                spend_usd=total_spend,
                outcome_count=pooled_out_count,
                primary_metric=primary_metric,
                secondary_metric=pooled_secondary,
                extra_secondaries=pooled_extras,
                effective_cap_usd=_compute_effective_cap(ds),
                video_segments=pooled_vsegs,
            )
        )

    # Pre-cutoff A/B tests touching all case scopes (eligible + ineligible)
    ab_by_comp: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    touched_comp_ids: set[str] = set()
    for row in snapshot.ab_tests:
        rep_d = _to_date(row.get("reported_on"))
        if rep_d is None or rep_d > as_of:
            continue
        comp_id = str(row["comparison_id"])
        ab_by_comp[comp_id].append(row)
        if str(row["delivery_id"]) in deliv_by_id:
            touched_comp_ids.add(comp_id)

    ab_test_records: dict[str, Any] = {}
    for comp_id in sorted(touched_comp_ids, key=_natural_id_key):
        comp_rows = sorted(
            ab_by_comp[comp_id],
            key=lambda r: (str(r["arm_id"]), _natural_id_key(str(r["delivery_id"]))),
        )
        excluded_ids = tuple(
            str(r["delivery_id"])
            for r in comp_rows
            if str(r["delivery_id"]) not in deliv_by_id
            or scope_by_id[str(deliv_by_id[str(r["delivery_id"])]["scope_id"])]["eligible"] != 1
        )
        ab_test_records[comp_id] = {
            "rows": tuple(dict(r) for r in comp_rows),
            "contaminated_ineligible_scope": bool(excluded_ids),
            "excluded_delivery_ids": excluded_ids,
        }
        for row in comp_rows:
            all_provs.append(
                EvidenceProvenance(
                    source_id=comp_id,
                    source_tier=SourceTier.DATABASE,
                    source_path="ab_tests.sqlite",
                    sha256=_row_sha256(row),
                    reported_on=row.get("reported_on"),
                )
            )

    dedup_provs: list[EvidenceProvenance] = []
    seen_prov_keys: set[tuple[str, SourceTier, str]] = set()
    for prov in all_provs:
        pkey = (prov.source_id, prov.source_tier, prov.sha256)
        if pkey not in seen_prov_keys:
            seen_prov_keys.add(pkey)
            dedup_provs.append(prov)

    return CaseEvidenceContext(
        request=request,
        campaign_knowledge=knowledge,
        eligible_scope_ids=eligible_scope_ids,
        ineligible_scope_ids=ineligible_scope_ids,
        raw_deliveries=tuple(raw_deliveries),
        pooled_deliveries=tuple(pooled_results),
        active_limit_reasons=MappingProxyType(dict(sorted(active_limit_reasons.items()))),
        ab_test_records=ab_test_records,
        provenance=tuple(dedup_provs),
    )
