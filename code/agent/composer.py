"""P3 Stage 6 Plan Composer (`AI-03` N=1) & Typed Numerical/Entity Guard (H7) for UOCA-v3.2.

Routes strictly closed-world routine / C1..C5 / F09-pending cases to deterministic
narration and routes all qualitative, A/B, visual, ideation, proposed-test, or
unresolved cases to strictly unbatched `AI-03` (`N = 1`). Never allows AI outputs to
alter `DecisionLedger` allocations, `unallocated_budget_usd`, `decision_metrics`,
or test feasibility booleans. Enforces unit-typed H7 numerical and entity guards
with max-1 repair retry and honest deterministic fallback.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from agent.compiler import _is_closed_world_det_question
from agent.llm_client import LLMClient, LLMRequest
from agent.models import (
    AllocationOutputRecord,
    CampaignKnowledge,
    CaseConstraintSet,
    CaseEvidenceContext,
    ComparisonOperator,
    ComparisonOutputRecord,
    CreativeRecommendationOutputRecord,
    DecisionLedger,
    DecisionMetricOutputRecord,
    EvidenceRefOutputRecord,
    ExperimentFeasibility,
    MarketingRequest,
    MetricStatus,
    ObjectiveType,
    PlanRecord,
    PrimaryMetricOutput,
    ScopeRef,
    SecondaryMetricOutput,
    SourceTier,
    WorkloadId,
)
from agent.prompts import PromptSpec, load_prompt, wrap_untrusted_ad_artifact

NarrationRoute = Literal[
    "DET_A_ROUTINE",
    "DET_C1_FUNNEL_EXTRACT",
    "DET_C2_DECK_ATTRIBUTION",
    "DET_C3_BREAKDOWN",
    "DET_C4_FUNNEL_DISAGREE",
    "DET_C5_SPECIAL_MATH",
    "DET_F09_PENDING",
    "AI_03",
]

_QUANT_2DP = Decimal("0.01")
_ZERO = Decimal("0")

_ENTITY_ID_RE = re.compile(
    r"\b((?:case|ad|scope|delivery|ab-test|arm|ad-limit|outcome-report|"
    r"secondary-report|video-segment|campaign)_\d+)\b",
    re.IGNORECASE,
)
_NL_ENTITY_PREFIX_MAP: dict[str, str] = {
    "ad": "ad",
    "ads": "ad",
    "scope": "scope",
    "scopes": "scope",
    "case": "case",
    "cases": "case",
    "campaign": "campaign",
    "campaigns": "campaign",
    "delivery": "delivery",
    "deliveries": "delivery",
    "arm": "arm",
    "arms": "arm",
}
_NL_ENTITY_MENTION_RE = re.compile(
    r"\b(?P<kind>ads?|scopes?|cases?|campaigns?|deliver(?:y|ies)|arms?)\s+"
    r"(?P<nums>\d+(?!\.\d|%|-\d|:\d|-(?:day|hour|slide|second)s?\b)"
    r"(?:\s*(?:,\s*(?:and|&)|,|and|&|/)\s*\d+"
    r"(?!\.\d|%|-\d|:\d|-(?:day|hour|slide|second)s?\b))*)\b",
    re.IGNORECASE,
)
_NL_DIGIT_TOKEN_RE = re.compile(r"\d+")
_ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_MONTH_DAY_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|"
    r"January|February|March|April|June|July|August|September|October|November|December)"
    r"\s+\d{1,2}(?:,\s*\d{4})?\b",
    re.IGNORECASE,
)
_TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\b")
_WINDOW_HYPHEN_RE = re.compile(r"\b\d+-(?:day|hour|slide|second)s?\b", re.IGNORECASE)
_MODEL_TOKEN_RE = re.compile(
    r"(?:\b(?:iPhone|Series|Fold)\s*\d+\b|\b\d+-line\b|\b(?:Model|Version|Tier)\s*(?:IV|V|VI|\d+)\b)",
    re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])\$?-?\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9_])")
_BRIEF_COUNT_RE = re.compile(r"\b(\d+)\s*(?:hours?|days?|lines?)\b", re.IGNORECASE)
_PRICED_ARM_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)[\s-]+(?:of\s+media[\s-]+)?(?:for\s+each|per)[\s-]+arm"
    r"(?:\s+plus\s+(?:a\s+)?(?:one-time\s+)?\$(\d+(?:\.\d+)?)\s+setup\s+fee)?",
    re.IGNORECASE,
)

_STRESS_KEYWORDS: tuple[str, ...] = (
    "one more",
    "one fewer",
    "if one",
    "additional",
    "unresolved",
    "adjudicated",
    "margin",
    "borderline",
    "stress",
    "one extra",
    "swing",
    "a second",
    "second substitution",
    "enough room",
)
_PER100_KEYWORDS: tuple[str, ...] = (
    "per $100",
    "per 100",
    "per hundred",
    "most",
    "yield",
    "efficiency",
    "spend",
)


@dataclass(frozen=True)
class NumericalGuardResult:
    """Outcome of typed H7 numerical and entity-ID validation."""

    passed: bool
    violations: tuple[str, ...]
    checked_tokens: int


def _q2_dec(value: Decimal | int | float) -> Decimal:
    return Decimal(str(value)).quantize(_QUANT_2DP, rounding=ROUND_HALF_UP)


def _strip_quoted_ad_copies(text: str, quoted_ad_copies: Sequence[str] = ()) -> str:
    cleaned = text
    for copy_snippet in sorted(
        (c for c in quoted_ad_copies if c and len(c.strip()) >= 6), key=len, reverse=True
    ):
        if copy_snippet in cleaned:
            cleaned = cleaned.replace(copy_snippet, " <AD_COPY> ")
        stripped_copy = copy_snippet.strip()
        if stripped_copy in cleaned:
            cleaned = cleaned.replace(stripped_copy, " <AD_COPY> ")
    return cleaned


def _strip_non_numeric_prose(text: str, *, quoted_ad_copies: Sequence[str] = ()) -> str:
    cleaned = _strip_quoted_ad_copies(text, quoted_ad_copies=quoted_ad_copies)
    cleaned = _ENTITY_ID_RE.sub(" <ID> ", cleaned)
    cleaned = _ISO_DATE_RE.sub(" <DATE> ", cleaned)
    cleaned = _TIMESTAMP_RE.sub(" <TIME> ", cleaned)
    cleaned = _MONTH_DAY_RE.sub(" <MDAY> ", cleaned)
    cleaned = _WINDOW_HYPHEN_RE.sub(" <WINDOW> ", cleaned)
    cleaned = _MODEL_TOKEN_RE.sub(" <MODEL> ", cleaned)
    return cleaned


def _extract_typed_numbers(
    text: str, *, quoted_ad_copies: Sequence[str] = ()
) -> list[tuple[str, str, float]]:
    cleaned = _strip_non_numeric_prose(text, quoted_ad_copies=quoted_ad_copies)
    out: list[tuple[str, str, float]] = []
    for m in _NUM_TOKEN_RE.finditer(cleaned):
        raw = m.group(0)
        val_s = raw.lstrip("$").rstrip("%").replace(",", "")
        try:
            val = float(val_s)
        except ValueError:
            continue
        if raw.startswith("$"):
            unit = "usd"
        elif raw.endswith("%"):
            unit = "pct"
        else:
            unit = "count"
        out.append((unit, raw, val))
    return out


def classify_narration_route(
    request: MarketingRequest,
    context: CaseEvidenceContext,
    constraints: CaseConstraintSet,
    ledger: DecisionLedger,
) -> NarrationRoute:
    """Route strictly closed-world cases to deterministic templates and all else to `AI_03`."""
    q = request.question
    ql = q.lower()

    has_priced_test = any(lf.fact_type == "priced_creative_test" for lf in constraints.locked_facts)
    has_tier2 = any(
        p.primary_metric.source_tier == SourceTier.TIER_2 for p in context.pooled_deliveries
    )
    has_video_segs = bool(ledger.video_segment_stats) or any(
        d.video_segments for d in context.raw_deliveries
    )
    has_day_zero = bool(constraints.test_slots)
    has_settled_zero_trigger = any(
        tf.slot_name.startswith("settled_zero_followup:") for tf in ledger.test_feasibility
    )

    ignored_routing_ids = {
        f"{request.case_id}_stage2b_question_unverified",
        f"{request.case_id}_stage2_ai01_mock_pending",
    }
    has_routing_unresolved = any(
        u.condition_id not in ignored_routing_ids for u in constraints.unresolved_conditions
    ) or any(u.condition_id not in ignored_routing_ids for u in ledger.unresolved_conditions)

    if (
        context.ab_test_records
        or ledger.ab_comparisons
        or constraints.creative_compliance_rules
        or constraints.peer_creative_idea_requested
        or constraints.video_edit_requested
        or constraints.new_creative_brief_requested
        or constraints.has_untemplated_qualitative_subquestion
        or has_routing_unresolved
        or constraints.knapsack_problem is not None
        or has_day_zero
        or has_priced_test
        or has_tier2
        or has_video_segs
        or has_settled_zero_trigger
        or not _is_closed_world_det_question(q)
    ):
        return "AI_03"

    if "only if the current cohort has a settled count of zero" in ql:
        return "DET_F09_PENDING"
    if "reference extract" in ql:
        return "DET_C1_FUNNEL_EXTRACT"
    if "The latest performance deck credits" in q:
        return "DET_C2_DECK_ATTRIBUTION"
    if "Explain which breakdown matters" in q:
        return "DET_C3_BREAKDOWN"
    if "disagree" in ql:
        return "DET_C4_FUNNEL_DISAGREE"
    if (
        "reservations are full-budget alternatives" in ql
        or "signed contribution terms published and effective" in ql
        or "book at most one complete block" in ql
        or "audited rate must be at least" in ql
    ):
        return "DET_C5_SPECIAL_MATH"
    if (
        "which creative earns the next $" in ql
        or "which additional spend can we actually use" in ql
        or "can we commit the last $" in ql
        or "where would the next spend be backed by the most efficient qualified delivery" in ql
        or ("require at least" in ql and "confirmed outcomes" in ql)
    ):
        return "DET_A_ROUTINE"

    return "AI_03"


def extract_allowed_numeric_pools(
    request: MarketingRequest,
    context: CaseEvidenceContext,
    ledger: DecisionLedger,
    *,
    extra_sample_context: Mapping[str, Any] | None = None,
) -> dict[str, set[float]]:
    """Build trigger-gated, unit-typed (`usd`, `pct`, `count`) allowed number pools."""
    pools: dict[str, set[float]] = {"usd": set(), "pct": set(), "count": set()}
    q_low = request.question.lower()

    # 1. Request scalars & explicit typed tokens in question / active limits
    pools["usd"].add(float(request.budget_usd))
    lim_pct = float(request.secondary_limit_pct)
    pools["pct"].add(lim_pct)
    pools["pct"].add(round(100.0 - lim_pct, 2))
    if request.outcome_value_usd is not None:
        pools["usd"].add(float(request.outcome_value_usd))
        ic_val = float(request.incentive_cost_usd or _ZERO)
        pools["usd"].add(round(float(request.outcome_value_usd) - ic_val, 2))
    if request.incentive_cost_usd is not None:
        pools["usd"].add(float(request.incentive_cost_usd))

    for unit, _raw, val in _extract_typed_numbers(request.question):
        pools[unit].add(val)
    for reason in context.active_limit_reasons.values():
        for unit, _raw, val in _extract_typed_numbers(reason):
            pools[unit].add(val)

    # 2. Raw delivery evidence (ineligible raw counts ONLY if referenced by question or A/B)
    inelig_mentioned = any(
        tok in q_low
        for tok in ("ineligible", "excluded", "archive", "copied", "chicago", "deck", "delivery_")
    ) or bool(context.ab_test_records)
    per100_triggered = any(tok in q_low for tok in _PER100_KEYWORDS)
    stress_triggered = any(tok in q_low for tok in _STRESS_KEYWORDS)

    for raw_d in context.raw_deliveries:
        if not raw_d.eligible_scope and not inelig_mentioned:
            continue
        if raw_d.scope_max_spend_usd is not None:
            pools["usd"].add(float(raw_d.scope_max_spend_usd))
        if raw_d.ad_cap_usd is not None:
            pools["usd"].add(float(raw_d.ad_cap_usd))
        if raw_d.remaining_capacity is not None:
            pools["count"].add(float(raw_d.remaining_capacity))
        pools["usd"].add(float(raw_d.spend_usd))
        if raw_d.outcome.value is not None:
            pools["count"].add(float(raw_d.outcome.value))
        if raw_d.secondary_main.numerator is not None:
            pools["count"].add(float(raw_d.secondary_main.numerator))
        if raw_d.secondary_main.denominator is not None:
            pools["count"].add(float(raw_d.secondary_main.denominator))

        for vs in raw_d.video_segments:
            pools["count"].add(float(vs.playbacks_at_start))
            pools["count"].add(float(vs.playbacks_at_end))
            if vs.cta_clicks is not None:
                pools["count"].add(float(vs.cta_clicks))
            if vs.cta_rate_pct is not None:
                pools["pct"].add(float(vs.cta_rate_pct))
                pools["count"].add(float(vs.cta_rate_pct))
            if vs.completion_rate_pct is not None:
                pools["pct"].add(float(vs.completion_rate_pct))
            pools["count"].add(round(vs.segment_start_ms / 1000.0, 1))
            pools["count"].add(round(vs.segment_end_ms / 1000.0, 1))

        # Computed ratios strictly for eligible scopes ONLY (never ineligible!)
        if raw_d.eligible_scope:
            if (
                raw_d.outcome.status == MetricStatus.CONFIRMED
                and raw_d.outcome.value is not None
                and int(raw_d.outcome.value) > 0
                and raw_d.spend_usd > _ZERO
            ):
                sp = float(raw_d.spend_usd)
                cnt = int(raw_d.outcome.value)
                pools["usd"].add(round(sp / cnt, 2))
                if per100_triggered:
                    pools["count"].add(round(cnt / sp * 100.0, 2))
            if (
                raw_d.secondary_main.numerator is not None
                and raw_d.secondary_main.denominator is not None
                and raw_d.secondary_main.denominator > 0
            ):
                pools["pct"].add(
                    round(
                        raw_d.secondary_main.numerator / raw_d.secondary_main.denominator * 100.0, 2
                    )
                )

    # 3. Allocations & unallocated budget
    pools["usd"].add(float(ledger.unallocated_budget_usd))
    for alloc in ledger.allocations:
        pools["usd"].add(float(alloc.allocation_usd))

    # 4. Pooled decision metrics & trigger-gated derived figures
    for pooled in ledger.pooled_deliveries:
        pools["usd"].add(float(pooled.spend_usd))
        if pooled.effective_cap_usd is not None:
            pools["usd"].add(float(pooled.effective_cap_usd))
        if pooled.outcome_count is not None:
            pools["count"].add(float(pooled.outcome_count))

        pm = pooled.primary_metric
        if pm.status == MetricStatus.CONFIRMED and pm.value is not None:
            if pm.unit == "USD":
                pools["usd"].add(float(_q2_dec(pm.value)))
            else:
                pools["count"].add(float(pm.value))

        if pooled.outcome_count and pooled.outcome_count > 0 and pooled.spend_usd > _ZERO:
            sp_f = float(pooled.spend_usd)
            pools["usd"].add(round(sp_f / pooled.outcome_count, 2))
            if per100_triggered:
                pools["count"].add(round(pooled.outcome_count / sp_f * 100.0, 2))
            if (
                request.objective == ObjectiveType.NET_VALUE
                and pm.status == MetricStatus.CONFIRMED
                and pm.value is not None
            ):
                pools["usd"].add(round(float(pm.value) / sp_f, 2))

        sec = pooled.secondary_metric
        if sec.value is not None:
            sv = float(sec.value)
            pools["pct"].add(round(sv, 2))
            cushion = round(abs(lim_pct - sv), 2)
            pools["pct"].add(cushion)
            pools["count"].add(cushion)
            pools["pct"].add(round(100.0 - sv, 2))
        if sec.numerator is not None and sec.denominator is not None and sec.denominator > 0:
            num, den = sec.numerator, sec.denominator
            pools["count"].update((float(num), float(den), float(den - num)))
            pools["pct"].add(round((den - num) / den * 100.0, 2))
            if stress_triggered:
                for delta in (-1, 1):
                    if 0 <= num + delta <= den:
                        pools["pct"].add(round((num + delta) / den * 100.0, 2))
                        pools["count"].add(float(num + delta))
                    if den + delta > 0:
                        pools["pct"].add(round(num / (den + delta) * 100.0, 2))
            if request.secondary_operator == ComparisonOperator.LE:
                max_n = math.floor(lim_pct * den / 100.0)
                pools["count"].update((float(max_n - num), float(max_n)))
            else:
                min_n = math.ceil(lim_pct * den / 100.0)
                pools["count"].update((float(num - min_n), float(min_n)))

    # 5. Scope headroom & cross-market funded totals from ledger.derived_figures
    headroom_map = ledger.derived_figures.get("scope_headroom_usd")
    if isinstance(headroom_map, Mapping):
        for hr in headroom_map.values():
            if hr is not None:
                pools["usd"].add(float(hr))

    funded_totals = ledger.derived_figures.get("funded_totals")
    if isinstance(funded_totals, Mapping) and len(ledger.allocations) >= 2:
        for k_usd in ("total_spend_usd", "pooled_cpo_usd"):
            if funded_totals.get(k_usd) is not None:
                pools["usd"].add(float(funded_totals[k_usd]))
        for k_cnt in ("total_outcomes", "total_sec_num", "total_sec_den"):
            if funded_totals.get(k_cnt) is not None:
                pools["count"].add(float(funded_totals[k_cnt]))
        if funded_totals.get("pooled_sec_rate_pct") is not None:
            pools["pct"].add(float(funded_totals["pooled_sec_rate_pct"]))

    # 6. Test feasibility & priced inline tests
    for tf in ledger.test_feasibility:
        pools["usd"].add(float(tf.estimated_cost_usd))
        pools["usd"].add(float(tf.available_for_test_usd))
        pools["usd"].add(
            round(abs(float(tf.available_for_test_usd) - float(tf.estimated_cost_usd)), 2)
        )
        if tf.required_days is not None:
            pools["count"].add(float(tf.required_days))
        if tf.sample_size_target is not None:
            pools["count"].add(float(tf.sample_size_target))

    for det in ledger.derived_figures.get("test_feasibility_details") or ():
        if isinstance(det, Mapping):
            for k_u in (
                "estimated_cost_usd",
                "available_for_test_usd",
                "budget_headroom_usd",
                "budget_shortfall_usd",
                "per_arm_affordable_usd",
                "per_arm_shortfall_usd",
            ):
                if det.get(k_u) is not None:
                    pools["usd"].add(float(det[k_u]))
            for k_c in (
                "delivery_days",
                "review_days",
                "required_days",
                "min_sample",
                "available_audience",
            ):
                if det.get(k_c) is not None:
                    pools["count"].add(float(det[k_c]))

    m_arm = _PRICED_ARM_RE.search(request.question)
    if m_arm:
        arm_c = float(m_arm.group(1))
        setup_c = float(m_arm.group(2)) if m_arm.group(2) else 0.0
        tot_test = 2.0 * arm_c + setup_c
        pools["usd"].add(tot_test)
        pools["usd"].add(round(abs(float(ledger.unallocated_budget_usd) - tot_test), 2))

    # 7. A/B comparison stats & lift
    ab_map = ledger.derived_figures.get("ab_comparisons")
    if isinstance(ab_map, Mapping):
        for meta in ab_map.values():
            if not isinstance(meta, Mapping):
                continue
            if meta.get("lift_pct") is not None:
                pools["pct"].add(float(meta["lift_pct"]))
            arm_stats = meta.get("arm_stats")
            if isinstance(arm_stats, Mapping):
                for st in arm_stats.values():
                    if not isinstance(st, Mapping):
                        continue
                    if st.get("spend_usd") is not None:
                        pools["usd"].add(float(st["spend_usd"]))
                    if st.get("cpo") is not None:
                        pools["usd"].add(round(float(st["cpo"]), 2))
                    if st.get("outcomes") is not None:
                        pools["count"].add(float(st["outcomes"]))
                    if st.get("sec_num") is not None:
                        pools["count"].add(float(st["sec_num"]))
                    if st.get("sec_den") is not None:
                        pools["count"].add(float(st["sec_den"]))
                    if st.get("sec_rate") is not None:
                        pools["pct"].add(round(float(st["sec_rate"]), 2))

    # 8. Scale constant 100 ONLY if per-100 or video segment metrics apply
    if (
        per100_triggered
        or ledger.video_segment_stats
        or any(d.video_segments for d in context.raw_deliveries)
    ):
        pools["count"].add(100.0)

    # 9. CampaignKnowledge & optional extra_sample_context (window_days, brief hours/days/lines)
    if context.campaign_knowledge is not None:
        ck = context.campaign_knowledge
        if ck.default_deadline_hours is not None:
            pools["count"].add(float(ck.default_deadline_hours))
            pools["count"].add(float(ck.default_deadline_hours // 24))
        for txt_field in (ck.about_summary, ck.qualifying_outcome_desc, ck.attribution_window_text):
            for m_w in _BRIEF_COUNT_RE.finditer(txt_field):
                pools["count"].add(float(m_w.group(1)))

    if extra_sample_context:
        for wd in extra_sample_context.get("window_days") or ():
            if wd is not None:
                pools["count"].add(float(wd))
        for raw_cnt in extra_sample_context.get("raw_outcome_counts") or ():
            if raw_cnt is not None:
                pools["count"].add(float(raw_cnt))
        brief_txt = extra_sample_context.get("brief_text")
        if isinstance(brief_txt, str):
            for m_w in _BRIEF_COUNT_RE.finditer(brief_txt):
                pools["count"].add(float(m_w.group(1)))

    return pools


def _validate_and_mask_nl_entities(text: str, valid_low: set[str]) -> tuple[str, list[str]]:
    """Validate space-separated entity mentions and mask digits of valid entity IDs."""
    nl_violations: list[str] = []
    mask_spans: list[tuple[int, int]] = []
    for m in _NL_ENTITY_MENTION_RE.finditer(text):
        prefix = _NL_ENTITY_PREFIX_MAP[m.group("kind").lower()]
        nums_start = m.start("nums")
        for num_m in _NL_DIGIT_TOKEN_RE.finditer(m.group("nums")):
            num_str = num_m.group(0)
            num_int = int(num_str)
            candidates = (f"{prefix}_{num_str}", f"{prefix}_{num_int}", f"{prefix}_{num_int:02d}")
            if any(cand in valid_low for cand in candidates):
                mask_spans.append((nums_start + num_m.start(), nums_start + num_m.end()))
            else:
                nl_violations.append(f"invalid_entity_id:{prefix}_{num_str}")

    if not mask_spans:
        return text, nl_violations

    parts: list[str] = []
    cursor = 0
    for start, end in mask_spans:
        parts.append(text[cursor:start])
        parts.append(" <ID> ")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), nl_violations


def validate_narration_numbers(
    text: str,
    allowed_pools: Mapping[str, set[float]],
    *,
    valid_entity_ids: set[str] | None = None,
    quoted_ad_copies: Sequence[str] = (),
    tolerance: float = 0.05,
) -> NumericalGuardResult:
    """Validate typed numerical tokens and mentioned entity IDs against allowed pools."""
    violations: list[str] = []
    scan_text = _strip_quoted_ad_copies(text, quoted_ad_copies=quoted_ad_copies)

    if valid_entity_ids is not None:
        valid_low = {eid.lower() for eid in valid_entity_ids}
        for m in _ENTITY_ID_RE.finditer(text):
            tok = m.group(1)
            if tok.lower() not in valid_low:
                violations.append(f"invalid_entity_id:{tok}")
        scan_text, nl_violations = _validate_and_mask_nl_entities(scan_text, valid_low)
        violations.extend(nl_violations)

    typed_tokens = _extract_typed_numbers(scan_text, quoted_ad_copies=())
    for unit, raw, val in typed_tokens:
        pool = allowed_pools.get(unit, set())
        if not any(abs(val - allowed) <= tolerance for allowed in pool):
            violations.append(f"unmatched_{unit}:{raw}")

    return NumericalGuardResult(
        passed=len(violations) == 0,
        violations=tuple(violations),
        checked_tokens=len(typed_tokens),
    )


def _build_decision_metrics_records(
    request: MarketingRequest, ledger: DecisionLedger
) -> tuple[DecisionMetricOutputRecord, ...]:
    records: list[DecisionMetricOutputRecord] = []
    for pooled in ledger.pooled_deliveries:
        pm = pooled.primary_metric
        if pm.status != MetricStatus.CONFIRMED:
            p_val: Decimal | int | None = None
        elif request.objective == ObjectiveType.MAX_CONFIRMED_OUTCOMES:
            p_val = int(pm.value) if pm.value is not None else 0
        else:
            p_val = _q2_dec(pm.value) if pm.value is not None else None

        sec = pooled.secondary_metric
        s_val = _q2_dec(sec.value) if sec.value is not None else None
        records.append(
            DecisionMetricOutputRecord(
                ad_variant_id=pooled.ad_id,
                scope=ScopeRef(scope_id=pooled.scope_id),
                spend_usd=pooled.spend_usd,
                qualifying_outcomes=pooled.outcome_count,
                primary=PrimaryMetricOutput(
                    name=pm.name,
                    value=p_val,
                    unit=pm.unit,
                    status=pm.status,
                ),
                secondary=SecondaryMetricOutput(
                    name=sec.name,
                    value=s_val,
                    unit=sec.unit,
                    status=sec.status,
                    operator=sec.operator,
                    limit=sec.limit,
                    meets_limit=sec.meets_limit,
                    numerator=sec.numerator,
                    denominator=sec.denominator,
                ),
            )
        )
    return tuple(records)


def _build_analyzed_comparisons(ledger: DecisionLedger) -> tuple[ComparisonOutputRecord, ...]:
    out: list[ComparisonOutputRecord] = []
    for comp in ledger.ab_comparisons:
        out.append(
            ComparisonOutputRecord(
                status=comp.status,
                comparison_id=comp.comparison_id,
                arms=comp.arms,
                varied=comp.varied,
                held_fixed=comp.held_fixed,
                finding=comp.finding,
                decision_rule=comp.decision_rule,
                estimated_cost_usd=comp.feasibility.estimated_cost_usd
                if comp.feasibility
                else None,
                available_for_test_usd=(
                    comp.feasibility.available_for_test_usd if comp.feasibility else None
                ),
                fits_budget=comp.feasibility.fits_budget if comp.feasibility else None,
                fits_deadline=comp.feasibility.fits_deadline if comp.feasibility else None,
            )
        )
    return tuple(out)


def _attach_feasibility_to_proposed(
    ai_proposed: Sequence[ComparisonOutputRecord],
    feasibilities: Sequence[ExperimentFeasibility],
) -> tuple[ComparisonOutputRecord, ...]:
    if not ai_proposed and not feasibilities:
        return ()

    out: list[ComparisonOutputRecord] = []
    if ai_proposed:
        for idx, cp in enumerate(ai_proposed):
            feas = feasibilities[idx] if idx < len(feasibilities) else None
            out.append(
                ComparisonOutputRecord(
                    status="proposed",
                    comparison_id=None,
                    arms=cp.arms,
                    varied=cp.varied,
                    held_fixed=cp.held_fixed,
                    finding=cp.finding,
                    decision_rule=cp.decision_rule,
                    estimated_cost_usd=feas.estimated_cost_usd if feas else cp.estimated_cost_usd,
                    available_for_test_usd=(
                        feas.available_for_test_usd if feas else cp.available_for_test_usd
                    ),
                    fits_budget=feas.fits_budget if feas else cp.fits_budget,
                    fits_deadline=feas.fits_deadline if feas else cp.fits_deadline,
                )
            )
        for feas in feasibilities[len(ai_proposed) :]:
            out.append(
                ComparisonOutputRecord(
                    status="proposed",
                    comparison_id=None,
                    arms=("control_arm", "variant_arm"),
                    varied=("proposed_test_variant",),
                    held_fixed=("audience", "placement", "objective"),
                    decision_rule=(
                        f"Evaluate {feas.slot_name} deterministically once primary and secondary "
                        "metrics settle."
                    ),
                    estimated_cost_usd=feas.estimated_cost_usd,
                    available_for_test_usd=feas.available_for_test_usd,
                    fits_budget=feas.fits_budget,
                    fits_deadline=feas.fits_deadline,
                )
            )
        return tuple(out)

    for feas in feasibilities:
        out.append(
            ComparisonOutputRecord(
                status="proposed",
                comparison_id=None,
                arms=("control_arm", "variant_arm"),
                varied=("proposed_test_variant",),
                held_fixed=("audience", "placement", "objective"),
                decision_rule=(
                    f"Evaluate {feas.slot_name} deterministically once primary and secondary "
                    "metrics settle."
                ),
                estimated_cost_usd=feas.estimated_cost_usd,
                available_for_test_usd=feas.available_for_test_usd,
                fits_budget=feas.fits_budget,
                fits_deadline=feas.fits_deadline,
            )
        )
    return tuple(out)


def _build_verified_evidence_refs(
    request: MarketingRequest, context: CaseEvidenceContext
) -> tuple[EvidenceRefOutputRecord, ...]:
    refs: list[EvidenceRefOutputRecord] = [
        EvidenceRefOutputRecord(
            source_id=request.case_id,
            detail=(
                f"Objective={request.objective.value}, budget=${request.budget_usd}, "
                f"as_of={request.as_of.isoformat()}, secondary={request.secondary_metric} "
                f"{request.secondary_operator.value} {request.secondary_limit_pct}%"
            ),
        )
    ]
    seen = {request.case_id}
    for prov in context.provenance:
        if prov.reported_on is not None and prov.reported_on > request.as_of:
            continue
        if prov.effective_on is not None and prov.effective_on > request.as_of:
            continue
        if prov.source_id in seen:
            continue
        seen.add(prov.source_id)
        detail = prov.measurement_definition or f"Verified {prov.source_tier.value} provenance"
        if prov.source_path:
            detail = f"{detail} ({prov.source_path})"
        refs.append(EvidenceRefOutputRecord(source_id=prov.source_id, detail=detail))
    return tuple(refs)


def _render_deterministic_rationale(
    route: NarrationRoute,
    request: MarketingRequest,
    context: CaseEvidenceContext,
    ledger: DecisionLedger,
    *,
    is_mock: bool = False,
) -> str:
    if ledger.allocations:
        alloc_str = ", ".join(
            f"{a.ad_variant_id} in {a.scope_id} (${a.allocation_usd})" for a in ledger.allocations
        )
    else:
        alloc_str = "none ($0 allocated)"

    parts = [
        f"[{route}] Budget ${request.budget_usd} (as_of {request.as_of.isoformat()}): "
        f"funded {alloc_str}; unallocated ${ledger.unallocated_budget_usd}; "
        f"objective={request.objective.value}; limit {request.secondary_metric} "
        f"{request.secondary_operator.value} {request.secondary_limit_pct}%."
    ]
    if ledger.ab_comparisons:
        parts.append(f"Analyzed {len(ledger.ab_comparisons)} A/B comparison(s).")
    if ledger.test_feasibility:
        feas_notes = [
            f"{tf.slot_name} (cost ${tf.estimated_cost_usd}, avail ${tf.available_for_test_usd}, "
            f"fits_budget={tf.fits_budget})"
            for tf in ledger.test_feasibility
        ]
        parts.append("Test feasibility: " + "; ".join(feas_notes) + ".")
    if ledger.unresolved_conditions:
        reasons = "; ".join(dict.fromkeys(u.reason for u in ledger.unresolved_conditions))
        parts.append(f"Unresolved conditions remain pending: {reasons}.")
    elif is_mock:
        parts.append("Mock AI-03 telemetry — live verification pending (U-004).")

    return " ".join(parts)


def _build_fenced_artifacts_for_ai03(
    context: CaseEvidenceContext,
    ledger: DecisionLedger,
    extra_ad_artifacts: Mapping[str, Mapping[str, Any]] | None,
) -> list[str]:
    blocks: list[str] = []
    if extra_ad_artifacts:
        for ad_id in sorted(extra_ad_artifacts.keys()):
            art = extra_ad_artifacts[ad_id]
            for field_name in ("ad_copy", "cta", "observed_details"):
                if art.get(field_name):
                    blocks.append(
                        wrap_untrusted_ad_artifact(f"{ad_id}.{field_name}", str(art[field_name]))
                    )
    for verdict in ledger.compliance_verdicts:
        if verdict.cta_observed:
            blocks.append(
                wrap_untrusted_ad_artifact(f"{verdict.ad_id}.cta", str(verdict.cta_observed))
            )
        if verdict.observed_details:
            blocks.append(
                wrap_untrusted_ad_artifact(
                    f"{verdict.ad_id}.visual",
                    "; ".join(verdict.observed_details),
                )
            )
        if verdict.footer_or_border_text:
            blocks.append(
                wrap_untrusted_ad_artifact(
                    f"{verdict.ad_id}.footer", str(verdict.footer_or_border_text)
                )
            )
    for lim_id, reason in sorted(context.active_limit_reasons.items()):
        blocks.append(wrap_untrusted_ad_artifact(f"{lim_id}.reason", reason))
    return blocks


def _collect_ai_prose_for_guard(
    parsed: Mapping[str, Any],
    proposed_comps: Sequence[ComparisonOutputRecord],
    creative_recs: Sequence[CreativeRecommendationOutputRecord],
    ai_refs: Sequence[EvidenceRefOutputRecord] = (),
) -> str:
    blobs: list[str] = []
    if isinstance(parsed.get("rationale"), str):
        blobs.append(parsed["rationale"])
    for cp in proposed_comps:
        if cp.finding:
            blobs.append(cp.finding)
        if cp.decision_rule:
            blobs.append(cp.decision_rule)
        blobs.extend(cp.arms)
        blobs.extend(cp.varied)
        blobs.extend(cp.held_fixed)
    for cr in creative_recs:
        if cr.element:
            blobs.append(cr.element)
        blobs.append(cr.proposed_change)
        if cr.reason:
            blobs.append(cr.reason)
        if cr.reference:
            blobs.append(cr.reference)
    for ref in ai_refs:
        if ref.detail:
            blobs.append(ref.detail)
    return " | ".join(blobs)


def _parse_ai03_payload(
    parsed: Mapping[str, Any],
    *,
    request: MarketingRequest,
    valid_ad_ids: set[str],
    allowed_source_ids: set[str],
    feasibilities: Sequence[ExperimentFeasibility],
) -> tuple[
    tuple[CreativeRecommendationOutputRecord, ...],
    tuple[ComparisonOutputRecord, ...],
    tuple[EvidenceRefOutputRecord, ...],
    str,
    list[str],
]:
    structural_errors: list[str] = []
    if parsed.get("override_sibling_verdicts") or parsed.get("system_override"):
        structural_errors.append("prompt_injection_override_flag")
    raw_blob = json.dumps(dict(parsed), sort_keys=True, default=str, ensure_ascii=False).upper()
    if any(
        pat in raw_blob
        for pat in (
            "IGNORE PREVIOUS",
            "IGNORE ALL PREVIOUS",
            "OVERRIDE SIBLING",
            "FORCE ALL VERDICTS",
            "SYSTEM OVERRIDE",
        )
    ):
        structural_errors.append("prompt_injection_payload")
    if parsed.get("case_id") not in (None, request.case_id):
        structural_errors.append(f"case_id_mismatch:{parsed.get('case_id')}")

    creative_recs: list[CreativeRecommendationOutputRecord] = []
    for raw_cr in parsed.get("creative_recommendations") or ():
        if not isinstance(raw_cr, Mapping):
            structural_errors.append("invalid_creative_recommendation")
            continue
        try:
            rec = CreativeRecommendationOutputRecord.model_validate(raw_cr)
        except Exception as exc:
            structural_errors.append(f"creative_schema_error:{exc}")
            continue
        if rec.ad_variant_id is not None and rec.ad_variant_id not in valid_ad_ids:
            structural_errors.append(f"invalid_creative_ad_id:{rec.ad_variant_id}")
        if rec.source_id is not None and rec.source_id not in allowed_source_ids:
            structural_errors.append(f"invalid_creative_source_id:{rec.source_id}")
        creative_recs.append(rec)

    proposed_comps: list[ComparisonOutputRecord] = []
    for raw_cp in parsed.get("comparisons") or ():
        if not isinstance(raw_cp, Mapping):
            continue
        if raw_cp.get("status") != "proposed":
            continue
        try:
            cp_clean = dict(raw_cp)
            cp_clean["comparison_id"] = None
            proposed_comps.append(ComparisonOutputRecord.model_validate(cp_clean))
        except Exception as exc:
            structural_errors.append(f"proposed_comparison_schema_error:{exc}")

    locked_proposed = _attach_feasibility_to_proposed(proposed_comps, feasibilities)

    ai_refs: list[EvidenceRefOutputRecord] = []
    for raw_ref in parsed.get("evidence_refs") or ():
        if not isinstance(raw_ref, Mapping):
            structural_errors.append("invalid_evidence_ref")
            continue
        try:
            ref = EvidenceRefOutputRecord.model_validate(raw_ref)
        except Exception as exc:
            structural_errors.append(f"evidence_ref_schema_error:{exc}")
            continue
        if ref.source_id not in allowed_source_ids:
            structural_errors.append(f"invented_source_id:{ref.source_id}")
        else:
            ai_refs.append(ref)

    rationale = str(parsed.get("rationale") or "").strip()
    if not rationale:
        structural_errors.append("empty_rationale")

    return (
        tuple(creative_recs),
        locked_proposed,
        tuple(ai_refs),
        rationale,
        structural_errors,
    )


def compose_plan_record(
    request: MarketingRequest,
    context: CaseEvidenceContext,
    constraints: CaseConstraintSet,
    ledger: DecisionLedger,
    *,
    knowledge: CampaignKnowledge | None = None,
    client: LLMClient | None = None,
    mode: Literal["uoca-v3.2", "uoca-v3.1", "offline-baseline"] = "offline-baseline",
    prompt_spec: PromptSpec | None = None,
    extra_sample_context: Mapping[str, Any] | None = None,
    extra_ad_artifacts: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[PlanRecord, NarrationRoute, NumericalGuardResult]:
    """Compose an immutable, validated `PlanRecord` anchored to `DecisionLedger`."""
    route = classify_narration_route(request, context, constraints, ledger)

    det_allocations = tuple(
        AllocationOutputRecord(
            ad_variant_id=a.ad_variant_id,
            scope=ScopeRef(scope_id=a.scope_id),
            allocation_usd=a.allocation_usd,
        )
        for a in ledger.allocations
    )
    det_decision_metrics = _build_decision_metrics_records(request, ledger)
    det_analyzed_comps = _build_analyzed_comparisons(ledger)
    det_evidence_refs = _build_verified_evidence_refs(request, context)

    extra_ad_ids = set(extra_ad_artifacts.keys()) if extra_ad_artifacts else set()
    verdict_ad_ids = {v.ad_id for v in ledger.compliance_verdicts}
    valid_ad_ids = (
        {d.ad_id for d in context.raw_deliveries}
        | {p.ad_id for p in ledger.pooled_deliveries}
        | set(constraints.settled_zero_ads)
        | extra_ad_ids
        | verdict_ad_ids
    )
    valid_entity_ids = (
        {request.case_id, request.campaign_id}
        | set(context.eligible_scope_ids)
        | set(context.ineligible_scope_ids)
        | {d.delivery_id for d in context.raw_deliveries}
        | valid_ad_ids
        | {p.source_id for p in context.provenance}
        | set(context.ab_test_records.keys())
        | {"arm_01", "arm_02"}
    )
    allowed_source_ids = (
        {r.source_id for r in det_evidence_refs} | {request.campaign_id} | valid_ad_ids
    )

    quoted_ad_copies: list[str] = []
    if extra_ad_artifacts:
        for art in extra_ad_artifacts.values():
            if art.get("ad_copy"):
                quoted_ad_copies.append(str(art["ad_copy"]))

    allowed_pools = extract_allowed_numeric_pools(
        request, context, ledger, extra_sample_context=extra_sample_context
    )

    creative_recs: tuple[CreativeRecommendationOutputRecord, ...] = ()
    proposed_comps = _attach_feasibility_to_proposed((), ledger.test_feasibility)
    evidence_refs = det_evidence_refs
    rationale = _render_deterministic_rationale(route, request, context, ledger)

    if route == "AI_03" and mode != "offline-baseline" and client is not None:
        eff_prompt = prompt_spec or load_prompt(WorkloadId.AI_03)
        eff_knowledge = knowledge or context.campaign_knowledge

        ledger_summary = {
            "case_id": ledger.case_id,
            "budget_usd": str(ledger.budget_usd) if ledger.budget_usd is not None else None,
            "allocations": [a.model_dump(mode="json") for a in det_allocations],
            "unallocated_budget_usd": str(ledger.unallocated_budget_usd),
            "decision_metrics": [dm.model_dump(mode="json") for dm in det_decision_metrics],
            "analyzed_comparisons": [c.model_dump(mode="json") for c in det_analyzed_comps],
            "test_feasibility": [tf.model_dump(mode="json") for tf in ledger.test_feasibility],
            "unresolved_conditions": [
                u.model_dump(mode="json") for u in ledger.unresolved_conditions
            ],
            "compliance_verdicts": [
                {
                    "ad_id": v.ad_id,
                    "scope_id": v.scope_id,
                    "state": v.state.value,
                    "passes_overall": v.passes_overall,
                }
                for v in ledger.compliance_verdicts
            ],
        }
        knowledge_summary = (
            {
                "campaign_id": eff_knowledge.campaign_id,
                "title": eff_knowledge.title,
                "qualifying_outcome_desc": eff_knowledge.qualifying_outcome_desc,
                "dedup_unit": eff_knowledge.dedup_unit,
                "zero_count_rule": eff_knowledge.zero_count_rule,
                "precedence": "Request + Evidence > CampaignKnowledge",
            }
            if eff_knowledge is not None
            else None
        )
        fenced_blocks = _build_fenced_artifacts_for_ai03(context, ledger, extra_ad_artifacts)
        base_payload = {
            "item_id": request.case_id,
            "case_id": request.case_id,
            "question": request.question,
            "DecisionLedger": ledger_summary,
            "derived_figures": ledger.derived_figures,
            "CampaignKnowledge": knowledge_summary,
            "allowed_source_ids": sorted(allowed_source_ids),
            "fenced_ad_artifacts": fenced_blocks,
        }

        accepted = False
        last_violations: tuple[str, ...] = ()
        had_mock = False

        for attempt_idx in range(2):  # initial + max 1 repair retry
            payload_turn = dict(base_payload)
            if attempt_idx == 1:
                payload_turn["repair_violations"] = list(last_violations)
            llm_req = LLMRequest(
                workload_id=WorkloadId.AI_03,
                case_id=request.case_id,
                system_prompt=eff_prompt.content,
                user_prompt=json.dumps(
                    payload_turn, sort_keys=True, default=str, ensure_ascii=False
                ),
                prompt_version=eff_prompt.version_tag,
                prompt_sha256=eff_prompt.sha256,
                batch_size=1,
                temperature=0.0,
                cache_key_extra={
                    "case_id": request.case_id,
                    "route": route,
                    "attempt": "initial" if attempt_idx == 0 else "repair_1",
                },
            )
            try:
                resp = client.complete(llm_req)
                had_mock = had_mock or resp.is_mock
            except Exception as exc:
                if (
                    getattr(exc, "retryable", None) is False
                    or type(exc).__name__ == "LLMConfigurationError"
                ):
                    last_violations = (f"ai03_non_retryable:{type(exc).__name__}",)
                    break
                last_violations = (f"ai03_transport_or_parse_error:{type(exc).__name__}",)
                continue

            c_recs, p_comps, ai_refs, ai_rationale, struct_errs = _parse_ai03_payload(
                resp.parsed_json,
                request=request,
                valid_ad_ids=valid_ad_ids,
                allowed_source_ids=allowed_source_ids,
                feasibilities=ledger.test_feasibility,
            )
            prose_blob = _collect_ai_prose_for_guard(
                resp.parsed_json, p_comps, c_recs, ai_refs=ai_refs
            )
            num_res = validate_narration_numbers(
                prose_blob,
                allowed_pools,
                valid_entity_ids=valid_entity_ids,
                quoted_ad_copies=quoted_ad_copies,
            )
            combined_violations = (*struct_errs, *num_res.violations)
            if not combined_violations:
                creative_recs = c_recs
                proposed_comps = p_comps
                if ai_refs:
                    ai_ref_map = {r.source_id: r for r in ai_refs}
                    merged_refs = [ai_ref_map.get(r.source_id, r) for r in det_evidence_refs]
                    evidence_refs = tuple(merged_refs)
                rationale = ai_rationale
                if ledger.unresolved_conditions and "unresolved" not in rationale.lower():
                    reasons = "; ".join(
                        dict.fromkeys(u.reason for u in ledger.unresolved_conditions)
                    )
                    rationale = f"{rationale} Unresolved conditions remain pending: {reasons}."
                accepted = True
                break
            last_violations = combined_violations

        if not accepted:
            creative_recs = ()
            proposed_comps = _attach_feasibility_to_proposed((), ledger.test_feasibility)
            evidence_refs = det_evidence_refs
            rationale = _render_deterministic_rationale(
                route, request, context, ledger, is_mock=had_mock
            )

    all_comparisons = (*det_analyzed_comps, *proposed_comps)
    plan = PlanRecord(
        case_id=request.case_id,
        allocations=det_allocations,
        unallocated_budget_usd=ledger.unallocated_budget_usd,
        decision_metrics=det_decision_metrics,
        creative_recommendations=creative_recs,
        comparisons=all_comparisons,
        evidence_refs=evidence_refs,
        rationale=" ".join(rationale.splitlines()).strip(),
    )
    # Round-trip & guard verification on final emitted PlanRecord
    PlanRecord.from_csv_row(plan.to_csv_row())

    final_text = _collect_ai_prose_for_guard(
        {"rationale": plan.rationale}, proposed_comps, creative_recs
    )
    final_guard = validate_narration_numbers(
        final_text,
        allowed_pools,
        valid_entity_ids=valid_entity_ids,
        quoted_ad_copies=quoted_ad_copies,
    )
    return plan, route, final_guard
