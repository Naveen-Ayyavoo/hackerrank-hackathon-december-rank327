"""P1.2 Deterministic Campaign Brief Compiler & Advisory Resolver for UOCA-v3.2.

Zero AI calls. Losslessly compiles markdown campaign briefs into immutable
`CampaignKnowledge` contracts with 100% SHA-256 `ExcerptSpan` grounding and
strictly enforces `Request + Evidence > CampaignKnowledge` precedence.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from types import MappingProxyType

from agent.models import CampaignKnowledge, ExcerptSpan, MarketingRequest, ObjectiveType

_MONTH_NUMBERS: Mapping[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_WORD_NUMBERS: Mapping[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
}

_TITLE_RE = re.compile(r"^#\s+(.+?)$", re.MULTILINE)
_CAMPAIGN_ID_RE = re.compile(r"^- \*\*Campaign ID\*\*\s+`([^`]+)`$", re.MULTILINE)
_ABOUT_RE = re.compile(
    r"## What the campaign is about\n\n(.+?)(?=\n\n## Success criteria)", re.DOTALL
)
_PRIMARY_METRIC_RE = re.compile(r"^- \*\*Primary metric\*\*\s+(.+?)$", re.MULTILINE)
_QUALIFYING_OUTCOME_RE = re.compile(r"^- \*\*Qualifying outcome\*\*\s+(.+?)$", re.MULTILINE)
_TOTAL_BUDGET_RE = re.compile(
    r"^- \*\*Total budget\*\*\s+(USD\s+(\d+(?:\.\d+)?)\.?)$", re.MULTILINE
)
_TESTING_ALLOWANCE_RE = re.compile(r"^- \*\*Testing allowance\*\*\s+(.+?)$", re.MULTILINE)
_DECISION_DEADLINE_RE = re.compile(r"^- \*\*Decision deadline\*\*\s+(.+?)$", re.MULTILINE)
_USD_AMOUNT_RE = re.compile(r"USD\s+(\d+(?:\.\d+)?)")
_HARD_CLOSE_RE = re.compile(
    r"closes\s+(?:at\s+[^.]*?\s+)?on\s+(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})",
    re.IGNORECASE,
)

_DEDUP_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"dedup(?:licat)?ed by order id", re.I), "order_id"),
    (re.compile(r"count each new customer once", re.I), "new_customer"),
    (re.compile(r"confirmed claim once|free-gift flow", re.I), "claim"),
    (re.compile(r"each household|eligible household", re.I), "household"),
    (re.compile(r"per person|per eligible person", re.I), "person"),
    (re.compile(r"anchoring-kit|eligible kit request", re.I), "kit_request"),
    (re.compile(r"first completed estimate", re.I), "first_estimate"),
    (re.compile(r"per qualifying company|per company", re.I), "company"),
    (re.compile(r"eligible workspace", re.I), "workspace"),
    (re.compile(r"after an eligible new install", re.I), "install"),
    (re.compile(r"per campaign code", re.I), "campaign_code"),
    (re.compile(r"per eligible business", re.I), "business"),
    (
        re.compile(
            r"per eligible customer|first grocery order|first paid,? delivered eligible app order|"
            r"first order after an attributed new installation",
            re.I,
        ),
        "customer",
    ),
    (re.compile(r"test checkout|small merchants", re.I), "merchant"),
    (re.compile(r"per builder", re.I), "builder"),
    (re.compile(r"per eligible organization", re.I), "organization"),
    (re.compile(r"per eligible developer|developers and maintainers", re.I), "developer"),
    (re.compile(r"first confirmed delivery of the assigned guide", re.I), "download"),
    (re.compile(r"net fulfilled units|featured sku", re.I), "unit"),
    (
        re.compile(r"\bpaid,?\s+fulfilled\b.*?\borders?\b|\borders?\s+paid,\s*fulfilled\b", re.I),
        "order",
    ),
)

_WINDOW_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"within \d+ hours[^.]*\.", re.I),
    re.compile(r"within (?:seven|four|three|two|\d+) days[^.]*\.", re.I),
    re.compile(
        r"(?:after|once|when|through)\s+(?:the\s+)?(?:cancellations? and returns?|"
        r"return(?:/cancel)?|returns? and substitutions?|verification|exercise return|"
        r"attribution and fulfillment|reporting)[^.]*\.?",
        re.I,
    ),
    re.compile(r"[^.]*\b(?:window|hours?|days?|settles?)\b[^.]*\.", re.I),
)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _trimmed_span(
    norm_text: str, field_name: str, match: re.Match[str], group_idx: int = 1
) -> ExcerptSpan:
    start, end = match.span(group_idx)
    raw_slice = norm_text[start:end]
    leading = len(raw_slice) - len(raw_slice.lstrip())
    trailing = len(raw_slice) - len(raw_slice.rstrip())
    clean_start = start + leading
    clean_end = end - trailing
    clean_text = norm_text[clean_start:clean_end]
    return ExcerptSpan(
        field_name=field_name,
        start_char=clean_start,
        end_char=clean_end,
        text=clean_text,
        excerpt_sha256=_sha256_str(clean_text),
    )


def _infer_objective(primary_metric_text: str) -> ObjectiveType:
    low = primary_metric_text.lower()
    if "net contribution" in low:
        return ObjectiveType.NET_VALUE
    if "net fulfilled units" in low:
        return ObjectiveType.MAX_CONFIRMED_OUTCOMES
    return ObjectiveType.COST_PER_OUTCOME


def _extract_dedup_unit(pm_text: str, qo_text: str, about_text: str) -> str:
    primary_scope = f"{pm_text} {qo_text}"
    for pattern, label in _DEDUP_PATTERNS:
        if pattern.search(primary_scope):
            return label
    for pattern, label in _DEDUP_PATTERNS:
        if pattern.search(about_text):
            return label
    raise ValueError(f"Unable to extract dedup_unit from brief: {primary_scope!r}")


def _extract_attribution_window(pm_text: str, qo_text: str) -> str:
    combined = f"{pm_text} {qo_text}"
    hits: list[str] = []
    for pattern in _WINDOW_PATTERNS:
        for match in pattern.finditer(combined):
            snippet = match.group(0).strip()
            if snippet and snippet not in hits:
                hits.append(snippet)
    return " | ".join(hits) if hits else "cutoff_settled_report"


def _parse_deadline_metadata(deadline_text: str, about_text: str) -> tuple[int | None, date | None]:
    low = deadline_text.lower()
    hours: int | None = None
    hours_match = re.search(r"within\s+(\d+)\s*hours?", low)
    if hours_match:
        hours = int(hours_match.group(1))
    else:
        days_match = re.search(r"within\s+(\w+)\s*days?", low)
        if days_match:
            token = days_match.group(1)
            days = _WORD_NUMBERS.get(token, int(token) if token.isdigit() else None)
            if days is not None:
                hours = days * 24

    hard_close: date | None = None
    for candidate in (deadline_text, about_text):
        close_match = _HARD_CLOSE_RE.search(candidate)
        if close_match:
            day_num = int(close_match.group(1))
            mon_num = _MONTH_NUMBERS.get(close_match.group(2).lower())
            year_num = int(close_match.group(3))
            if mon_num is None:
                raise ValueError(f"Unrecognized month name in brief close date: {candidate!r}")
            hard_close = date(year_num, mon_num, day_num)
            break

    return hours, hard_close


def _extract_zero_count_rule(pm_text: str) -> str:
    low = pm_text.lower()
    if re.search(r"leave\s+(?:the\s+)?ratio\s+blank", low):
        return "report_spend_and_zero_outcomes_leave_ratio_blank"
    if "net contribution" in low:
        return "net_contribution_after_spend_no_ratio"
    if "net fulfilled units" in low:
        return "net_fulfilled_units_count_no_ratio"
    return "standard_cpo_unavailable_if_zero"


def _collect_brief_ambiguities(pm_text: str, dd_text: str, attr_window: str) -> tuple[str, ...]:
    ambiguities: list[str] = []
    dd_low = dd_text.lower()
    if "before the next" in dd_low or "before the last" in dd_low or "after the " in dd_low:
        ambiguities.append("deadline_references_external_operational_milestone")
    if ("return" in attr_window.lower() or "settle" in attr_window.lower()) and not re.search(
        r"\d+\s*(?:hours?|days?)", attr_window
    ):
        ambiguities.append("window_duration_not_numerically_stated_in_brief")
    if "cost per" in pm_text.lower() and "blank" not in pm_text.lower():
        ambiguities.append("zero_outcome_display_rule_implicit_in_brief")
    return tuple(ambiguities)


def compile_campaign_brief(rel_path: str, file_sha256: str, raw_text: str) -> CampaignKnowledge:
    """Deterministically compile one markdown campaign brief into `CampaignKnowledge`."""
    norm_text = raw_text.replace("\r\n", "\n")
    raw_bytes = len(raw_text.encode("utf-8"))

    m_title = _TITLE_RE.search(norm_text)
    m_cid = _CAMPAIGN_ID_RE.search(norm_text)
    m_about = _ABOUT_RE.search(norm_text)
    m_pm = _PRIMARY_METRIC_RE.search(norm_text)
    m_qo = _QUALIFYING_OUTCOME_RE.search(norm_text)
    m_tb = _TOTAL_BUDGET_RE.search(norm_text)
    m_ta = _TESTING_ALLOWANCE_RE.search(norm_text)
    m_dd = _DECISION_DEADLINE_RE.search(norm_text)

    matches = {
        "title": m_title,
        "campaign_id": m_cid,
        "about_summary": m_about,
        "default_primary_metric": m_pm,
        "qualifying_outcome_desc": m_qo,
        "default_total_budget_usd": m_tb,
        "default_testing_allowance_desc": m_ta,
        "default_decision_deadline": m_dd,
    }
    missing = [name for name, m in matches.items() if m is None]
    if missing:
        raise ValueError(f"Brief schema mismatch in {rel_path!r}: missing sections {missing}")

    assert m_title is not None and m_cid is not None and m_about is not None
    assert m_pm is not None and m_qo is not None and m_tb is not None
    assert m_ta is not None and m_dd is not None

    spans = {
        "title": _trimmed_span(norm_text, "title", m_title, 1),
        "campaign_id": _trimmed_span(norm_text, "campaign_id", m_cid, 1),
        "about_summary": _trimmed_span(norm_text, "about_summary", m_about, 1),
        "default_primary_metric": _trimmed_span(norm_text, "default_primary_metric", m_pm, 1),
        "qualifying_outcome_desc": _trimmed_span(norm_text, "qualifying_outcome_desc", m_qo, 1),
        "default_total_budget_usd": _trimmed_span(norm_text, "default_total_budget_usd", m_tb, 1),
        "default_testing_allowance_desc": _trimmed_span(
            norm_text, "default_testing_allowance_desc", m_ta, 1
        ),
        "default_decision_deadline": _trimmed_span(norm_text, "default_decision_deadline", m_dd, 1),
    }

    about_text = spans["about_summary"].text
    pm_text = spans["default_primary_metric"].text
    qo_text = spans["qualifying_outcome_desc"].text
    ta_text = spans["default_testing_allowance_desc"].text
    dd_text = spans["default_decision_deadline"].text

    ta_match = _USD_AMOUNT_RE.search(ta_text)
    testing_allowance_usd = Decimal(ta_match.group(1)) if ta_match else None
    deadline_hours, hard_close = _parse_deadline_metadata(dd_text, about_text)
    attr_window = _extract_attribution_window(pm_text, qo_text)

    return CampaignKnowledge(
        campaign_id=spans["campaign_id"].text,
        source_path=rel_path,
        file_sha256=file_sha256,
        raw_bytes=raw_bytes,
        title=spans["title"].text,
        about_summary=about_text,
        default_primary_metric=pm_text,
        default_objective_inferred=_infer_objective(pm_text),
        qualifying_outcome_desc=qo_text,
        default_total_budget_usd=Decimal(m_tb.group(2)),
        default_testing_allowance_desc=ta_text,
        default_testing_allowance_usd=testing_allowance_usd,
        default_decision_deadline=dd_text,
        default_deadline_hours=deadline_hours,
        hard_close_date=hard_close,
        zero_count_rule=_extract_zero_count_rule(pm_text),
        dedup_unit=_extract_dedup_unit(pm_text, qo_text, about_text),
        attribution_window_text=attr_window,
        unresolved_ambiguities=_collect_brief_ambiguities(pm_text, dd_text, attr_window),
        excerpt_spans=spans,
    )


def compile_all_campaign_briefs(
    raw_briefs: Mapping[str, tuple[str, str, str]],
) -> MappingProxyType[str, CampaignKnowledge]:
    """Compile all raw campaign briefs deterministically into an immutable mapping."""
    compiled: dict[str, CampaignKnowledge] = {}
    for expected_cid in sorted(raw_briefs.keys()):
        rel_path, file_sha256, raw_text = raw_briefs[expected_cid]
        knowledge = compile_campaign_brief(rel_path, file_sha256, raw_text)
        if knowledge.campaign_id != expected_cid:
            raise ValueError(
                f"Campaign ID mismatch for {rel_path!r}: "
                f"{knowledge.campaign_id!r} != {expected_cid!r}"
            )
        compiled[expected_cid] = knowledge
    return MappingProxyType(compiled)


def resolve_request_with_knowledge(
    request: MarketingRequest, knowledge: CampaignKnowledge
) -> tuple[MarketingRequest, tuple[str, ...]]:
    """Return advisory conflict warnings while strictly preserving request precedence.

    Never mutates `request.budget_usd`, `request.objective`, or `request.decision_deadline`.
    """
    if request.campaign_id != knowledge.campaign_id:
        raise ValueError(
            f"Campaign ID mismatch: request={request.campaign_id!r} vs "
            f"knowledge={knowledge.campaign_id!r}"
        )

    warnings: list[str] = []
    if (
        knowledge.hard_close_date is not None
        and request.decision_deadline > knowledge.hard_close_date
    ):
        warnings.append(
            "ADVISORY_BRIEF_CLOSE_CONFLICT: "
            f"request.decision_deadline={request.decision_deadline.isoformat()} > "
            f"brief.hard_close_date={knowledge.hard_close_date.isoformat()}"
        )
    if knowledge.hard_close_date is not None and request.as_of > knowledge.hard_close_date:
        warnings.append(
            "ADVISORY_BRIEF_AS_OF_AFTER_CLOSE: "
            f"request.as_of={request.as_of.isoformat()} > "
            f"brief.hard_close_date={knowledge.hard_close_date.isoformat()}"
        )
    if request.budget_usd > knowledge.default_total_budget_usd:
        warnings.append(
            "ADVISORY_BUDGET_EXCEEDS_BRIEF_TOTAL: "
            f"request.budget_usd={request.budget_usd} > "
            f"brief.default_total_budget_usd={knowledge.default_total_budget_usd}"
        )

    return request, tuple(warnings)
