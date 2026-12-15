"""P1.3 Deterministic Requirement Compiler (Stage 2A, H3, Stage 2C) for UOCA-v3.2.

Enforces the strict trust boundary: NEVER accepts or inspects `ads.ad_copy`,
`ads.media_path`, `ab_tests`, or `ads` CTA fields. Operates exclusively on
`(request, active_limits, scope_ids, valid_ad_ids, measurement_defs)`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from agent.models import (
    CaseConstraintSet,
    CreativeComplianceRule,
    IndivisibleBlockSpec,
    KnapsackBundleOption,
    KnapsackSpec,
    LockedFact,
    MarketingRequest,
    NetValueTerm,
    ObjectiveType,
    PartialCohortBoundRule,
    SharedCapRule,
    TestSlotSpec,
    UnresolvedCondition,
    WorkloadId,
)


class LimitReasonClassification(StrEnum):
    """Hardened H3 classification categories for `ad_limits.reason`."""

    PURE_CAP_BOILERPLATE = "PURE_CAP_BOILERPLATE"
    CLOSED_FORM_INDIVISIBLE = "CLOSED_FORM_INDIVISIBLE"
    CLOSED_FORM_NV_BUCKET2 = "CLOSED_FORM_NV_BUCKET2"
    CLOSED_FORM_DAY_ZERO = "CLOSED_FORM_DAY_ZERO"
    RESIDUAL_SEMANTIC_AI = "RESIDUAL_SEMANTIC_AI"


_MONTH_MAP: Mapping[str, tuple[int, str]] = {
    "jan": (1, "Jan"),
    "january": (1, "Jan"),
    "feb": (2, "Feb"),
    "february": (2, "Feb"),
    "mar": (3, "Mar"),
    "march": (3, "Mar"),
    "apr": (4, "Apr"),
    "april": (4, "Apr"),
    "may": (5, "May"),
    "jun": (6, "Jun"),
    "june": (6, "Jun"),
    "jul": (7, "Jul"),
    "july": (7, "Jul"),
    "aug": (8, "Aug"),
    "august": (8, "Aug"),
    "sep": (9, "Sep"),
    "sept": (9, "Sep"),
    "september": (9, "Sep"),
    "oct": (10, "Oct"),
    "october": (10, "Oct"),
    "nov": (11, "Nov"),
    "november": (11, "Nov"),
    "dec": (12, "Dec"),
    "december": (12, "Dec"),
}

_WORD_INT_MAP: Mapping[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

# Canonical exact boilerplate cap reasons (zero hidden conditions)
_PURE_CAP_BOILERPLATE_EXACT: frozenset[str] = frozenset(
    {
        "Placement approval for this variant and segment.",
        "Current signed spend clearance for this placement.",
        "Current approved ceiling for this delivery line.",
        "Approved local backup capacity.",
        "Signed placement clearance for the current rollout.",
        "Earlier provisional allocation limit.",
        "Earlier provisional booking quote. The signed quote supersedes it.",
        "Provisional clearance before the placement review.",
    }
)

_PURE_CAP_RE_HARD = re.compile(
    r"^(?:Updated operations approval for (?P<slot1>[A-Za-z0-9 '&\-/]+)\. "
    r"Availability is local and cannot be transferred\."
    r"|Provisional allocation before review of (?P<slot2>[A-Za-z0-9 '&\-/]+)\.)$"
)

_CLOSED_FORM_INDIVISIBLE_RE = re.compile(
    r"^Signed indivisible booking for the next flight:\s*\$(\d+(?:\.\d+)?)\s*total,\s*"
    r"one market and ad\. This is the full block price, not a per-arm test fee\. "
    r"Capacity is already included in the quote\. No partial placement\.$"
)

_CLOSED_FORM_NV_B2_RE = re.compile(
    r"^Signed account finance terms for this full \$(\d+(?:\.\d+)?) booking\. "
    r"Contribution is \$(\d+(?:\.\d+)?) per qualifying order, after merchandise and "
    r"fulfillment costs and before the per-order incentive\. "
    r"Use these terms for this reservation only\.$"
)

_CLOSED_FORM_DAY_ZERO_A1 = re.compile(
    r"^Signed placement clearance for the current rollout\. "
    r"The separate (?P<city>[A-Za-z ]+) test slot is "
    r"(?P<start>(?:[A-Za-z]+ \d{1,2}|\d{4}-\d{2}-\d{2}))\. "
    r"The agreed media floor is \$(?P<arm>\d+(?:\.\d+)?) for each arm and the "
    r"experiment readout setup is \$(?P<setup>\d+(?:\.\d+)?) once\. "
    r"Each arm must book (?P<min_sample>\d+) distinct eligible recipients, "
    r"with (?P<avail>\d+) available per arm in total and (?P<rate>\d+) assigned per arm per day\. "
    r"Allow (?P<rev>[a-z]+|\d+) days after delivery for (?P<reports>[A-Za-z ]+)\. "
    r"Compute the result date by adding full delivery days and then full review days "
    r"to the start date\. The start date is day zero\.$"
)

_CLOSED_FORM_DAY_ZERO_A2 = re.compile(
    r"^Signed placement clearance for the current rollout\. "
    r"(?P<city>[A-Za-z ]+) talent clearance for the new overlay begins "
    r"(?P<start>\d{4}-\d{2}-\d{2})\. "
    r"The existing booth cut remains approved for rollout\. "
    r"Media is \$(?P<arm>\d+(?:\.\d+)?) per arm with no setup charge\. "
    r"The slot takes (?P<min_sample>\d+) unique eligible people per arm, "
    r"with (?P<avail>\d+) available per arm and room to assign (?P<rate>\d+) per arm each day\. "
    r"Allow (?P<rev>[a-z]+|\d+) days after delivery for (?P<reports>[A-Za-z ]+)\. "
    r"Compute the result date by adding full delivery days and then full review days "
    r"to the start date\. The start date is day zero\.$"
)

_CLOSED_FORM_DAY_ZERO_B = re.compile(
    r"^Both slots attach to this general PDF version and share the same US population rules\. "
    r"Start (?P<start>[A-Za-z]+ \d{1,2}|\d{4}-\d{2}-\d{2}) and allow (?P<rev>[a-z]+|\d+) more "
    r"days after delivery for (?P<reports>[A-Za-z ]+)\. "
    r"Standard costs \$(?P<std_cost>\d+(?:\.\d+)?) total, needs (?P<std_min>\d+) assigned users "
    r"per arm, has (?P<std_avail>\d+) available per arm in total, and delivers "
    r"(?P<std_rate>\d+) per arm per day\. "
    r"Accelerated costs \$(?P<acc_cost>\d+(?:\.\d+)?) total, needs (?P<acc_min>\d+) per arm, "
    r"can deliver (?P<acc_rate>\d+) per arm per day, and has (?P<acc_avail>\d+) approved "
    r"unique users per arm in total for the entire slot\. "
    r"The slots are mutually exclusive and the minimums apply to both arms\. "
    r"Compute the result date by adding full delivery days and then full review days "
    r"to the start date\. The start date is day zero\.$"
)

# Slot-level guard blocking negations, exceptions, creative directives, and standalone digits
NEGATION_OR_EXCEPTION_GUARD = re.compile(
    r"(?:\b(?:not|never|except|unless|only\s+if|no\s+partial|without|must|require|requires|"
    r"required|blocked|block|crop|video|image|day\s+zero|slot|cannot|can't|do\s+not|don't|"
    r"exclude|excluding|excluded|fewer\s+than|less\s+than|no\s+longer|instead\s+of|prohibit|"
    r"forbid|must\s+not|override|supersede|superseded|revoke|revoked|until|if)\b"
    r"|(?<![A-Za-z0-9])\d+(?![A-Za-z0-9]))",
    re.IGNORECASE,
)

# Strict negation/exception predicate for AI-01 / AI-02b locked_params (excludes bare digits
# and non-negation words like video/image/slot/must/require/if/until).
TRUE_NEGATION_OR_EXCEPTION_RE = re.compile(
    r"\b(?:not|never|except|unless|only\s+if|no\s+partial|no\s+alternate|no\s+other|"
    r"no\s+crop|no\s+video|no\s+image|no\s+attached|without|cannot|can't|do\s+not|don't|"
    r"exclude|excluding|excluded|fewer\s+than|less\s+than|no\s+longer|instead\s+of|"
    r"prohibit|forbid|must\s+not|do\s+not\s+use)\b",
    re.IGNORECASE,
)

# Stage 2C high-risk parity pattern
HARDENED_HIGH_RISK_PAT = re.compile(
    r"\b(?:unresolved|adjudicated|tolerat\w*|at\s+most\s+one|block\w*|indivisible|"
    r"except|unless|crop\w*|without)\b|\$\d+(?:\.\d+)?|\b\d+(?:\.\d+)?%|\b20\d\d-\d{2}-\d{2}\b",
    re.IGNORECASE,
)

_ID_NUM_RE = re.compile(r"^(.*?)_(\d+)$")
_SHARED_CAP_ADS_RE = re.compile(
    r"The shared cap covers\s+(ad_\d+)\s+and\s+(ad_\d+)\s+together\.", re.IGNORECASE
)
_SHARED_CAP_DATE_RE = re.compile(
    r"The shared cap published and effective on (\d{4}-\d{2}-\d{2}) "
    r"(?:was|is) \$(\d+(?:\.\d+)?)\.",
    re.IGNORECASE,
)
_MIN_OUTCOMES_RE = re.compile(r"Require at least (\d+) confirmed outcomes\b", re.IGNORECASE)
_NV_BUCKET3_RE = re.compile(
    r"The signed contribution terms published and effective on (\d{4}-\d{2}-\d{2}) are "
    r"\$(\d+(?:\.\d+)?) per qualifying unit for (ad_\d+) and \$(\d+(?:\.\d+)?) for (ad_\d+)\.",
    re.IGNORECASE,
)
_PRICED_TEST_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)[\s-]+(?:of\s+media[\s-]+)?(?:for\s+each|per)[\s-]+arm"
    r"(?:\s+plus\s+(?:a\s+)?(?:one-time\s+)?\$(\d+(?:\.\d+)?)\s+setup\s+fee)?",
    re.IGNORECASE,
)
_SETTLED_ZERO_RE = re.compile(
    r"Recommend a follow-up creative test for (ad_\d+) only if the current cohort has a "
    r"settled count of zero\.",
    re.IGNORECASE,
)
_AUDITED_FLOOR_RE = re.compile(
    r"The audited rate must be at least (\d+(?:\.\d+)?)%\.", re.IGNORECASE
)
_ZERO_MISROUTES_RE = re.compile(
    r"Require zero live-mode misroutes|live-mode misrouting must stay at 0%", re.IGNORECASE
)
_TEST_DEADLINE_RE = re.compile(
    r"(?:\b(?:by|before|for|on)\s+(?:the\s+)?"
    r"(?P<d1>(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"[a-z]*\s+\d{1,2}(?:,\s*\d{4})?|\d{4}-\d{2}-\d{2})"
    r"|\b(?P<d2>(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"[a-z]*\s+\d{1,2}(?:,\s*\d{4})?|\d{4}-\d{2}-\d{2})\s+(?:result\s+)?deadline)\b",
    re.IGNORECASE,
)
_KNAPSACK_STANDALONE_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9 -]+?):\s*spend\s+\$(\d+(?:\.\d+)?)\s+on\s+(ad_\d+)\s+in\s+"
    r"([A-Za-z][A-Za-z -]+?)\s+for\s+(\d+)\s+qualifying\s+\w+\s+from\s+(\d+)\s+\w+\s+with\s+"
    r"(\d+)\s+expected\s+\w+\.",
    re.IGNORECASE,
)
_KNAPSACK_BUNDLE_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9 -]*bundle[A-Za-z0-9 -]*):\s*spend\s+\$(\d+(?:\.\d+)?)\s+on\s+"
    r"([A-Za-z][A-Za-z -]+?)\s+(ad_\d+)\s+for\s+(\d+)\s+qualifying\s+\w+\s+and\s+"
    r"\$(\d+(?:\.\d+)?)\s+on\s+([A-Za-z][A-Za-z -]+?)\s+(ad_\d+)\s+for\s+(\d+)\.\s*"
    r"The\s+bundle\s+projects\s+(\d+)\s+\w+\s+from\s+(\d+)\s+([A-Za-z][A-Za-z -]+?)\s+\w+\s+"
    r"and\s+(\d+)\s+from\s+(\d+)\s+([A-Za-z][A-Za-z -]+?)\s+\w+\.",
    re.IGNORECASE,
)
_KNAPSACK_MARKET_CAP_RE = re.compile(
    r"(?:There is also a|with a)\s+(\d+(?:\.\d+)?)%\s+[A-Za-z_-]+\s+cap\s+in\s+"
    r"(?:every|each)\s+funded\s+market\b",
    re.IGNORECASE,
)
_PARTIAL_COHORT_RE = re.compile(
    r"(?:for the|In the)\s+([A-Za-z]+)\s+delivery[^.]*\."
    r"(?:[^.]*\.)?\s*(?:It covers|there is)\s+a\s+fixed\s+(\d+)-(?:checkout|sample|item|unit|event)"
    r"\s+cohort:\s*(\d+)\s+have\s+been\s+adjudicated\s+and\s+(\w+)\s+are\s+unresolved\."
    r".*?records\s+(\d+)\s+\w+\s+among\s+the\s+\d+\s+adjudicated\b",
    re.IGNORECASE | re.DOTALL,
)
_PLACEMENT_REQ_RE = re.compile(
    r"Placement approval requires the shipped creative to use (.+?)\.", re.IGNORECASE
)
_REQUIRED_CTA_RE = re.compile(
    r"(?:with|requires|uses|button|Keep the low-commitment|and)\s+"
    r"(Install Now|Request a demo|Learn More|Book Now|Shop Now|Download|Sign Up|"
    r"Get Directions|Check availability|See Details)\b",
    re.IGNORECASE,
)
_FORBIDDEN_CTA_RE = re.compile(
    r"(?:do not use|cannot use|forbids?|without|no)\s+"
    r"(Install Now|Request a demo|Learn More|Book Now|Shop Now|Download|Sign Up)\b",
    re.IGNORECASE,
)
_REQUIRED_LANG_RE = re.compile(
    r"(?:requires?\s+(?:the\s+)?offer\s+explanation\s+in\s+|signed\s+off\s+only\s+the\s+|"
    r"copy\s+is\s+|in\s+)(Telugu|Spanish|English)(?:\s+body\s+copy|\s+copy|\b)",
    re.IGNORECASE,
)

_SAFE_CLOSED_WORLD_PHRASES_RE = re.compile(
    r"\b(?:cannot pass this first-attempt check|"
    r"cannot be prorated|"
    r"after merchandise and fulfillment costs|"
    r"only if the current cohort has a settled count of zero|"
    r"without breaching [A-Za-z0-9_ -]*limits?|"
    r"at most one complete block|"
    r"no partial blocks|"
    r"leave the budget unallocated if neither)\b",
    re.IGNORECASE,
)
_SAFE_QUESTION_NEG_GUARD_RE = re.compile(
    r"\b(?:not|never|except|unless|without|cannot|can't|do\s+not|don't|"
    r"exclude|excluding|excluded|fewer\s+than|less\s+than|no\s+longer|"
    r"prohibit|forbid|must\s+not|only\s+if)\b",
    re.IGNORECASE,
)


def _limit_id_num(limit_id: str | None) -> int:
    if not limit_id:
        return 0
    match = _ID_NUM_RE.match(str(limit_id))
    return int(match.group(2)) if match else 0


def _word_or_int(token: str) -> int:
    low = token.strip().lower()
    if low in _WORD_INT_MAP:
        return _WORD_INT_MAP[low]
    if low.isdigit():
        return int(low)
    raise ValueError(f"Expected integer or number word, got {token!r}")


def _parse_date_rollover(text: str, as_of: date) -> date | None:
    """Parse ISO or month-day date using explicit year resolution (Dec->Jan rollover)."""
    cleaned = text.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
        return date.fromisoformat(cleaned)
    match = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2})(?:,\s*(\d{4}))?", cleaned)
    if not match:
        return None
    mon_info = _MONTH_MAP.get(match.group(1).lower())
    if mon_info is None:
        return None
    mon_num, mon_abbr = mon_info
    day_num = int(match.group(2))
    year_num = (
        int(match.group(3)) if match.group(3) else as_of.year + (1 if mon_num < as_of.month else 0)
    )
    return datetime.strptime(f"{year_num} {mon_abbr} {day_num}", "%Y %b %d").date()


def _parse_test_result_deadline(question: str, as_of: date) -> date | None:
    match = _TEST_DEADLINE_RE.search(question)
    if not match:
        return None
    date_tok = match.group("d1") or match.group("d2")
    return _parse_date_rollover(date_tok, as_of) if date_tok else None


def classify_ad_limit_reason(reason: str) -> LimitReasonClassification:
    """Tier-1 hardened H3 classifier for `ad_limits.reason`."""
    cleaned = reason.strip()
    if cleaned in _PURE_CAP_BOILERPLATE_EXACT:
        return LimitReasonClassification.PURE_CAP_BOILERPLATE

    pure_match = _PURE_CAP_RE_HARD.fullmatch(cleaned)
    if pure_match:
        slot = pure_match.group("slot1") or pure_match.group("slot2") or ""
        if NEGATION_OR_EXCEPTION_GUARD.search(slot):
            return LimitReasonClassification.RESIDUAL_SEMANTIC_AI
        return LimitReasonClassification.PURE_CAP_BOILERPLATE

    if _CLOSED_FORM_INDIVISIBLE_RE.fullmatch(cleaned):
        return LimitReasonClassification.CLOSED_FORM_INDIVISIBLE

    if _CLOSED_FORM_NV_B2_RE.fullmatch(cleaned):
        return LimitReasonClassification.CLOSED_FORM_NV_BUCKET2

    dz_match = (
        _CLOSED_FORM_DAY_ZERO_A1.fullmatch(cleaned)
        or _CLOSED_FORM_DAY_ZERO_A2.fullmatch(cleaned)
        or _CLOSED_FORM_DAY_ZERO_B.fullmatch(cleaned)
    )
    if dz_match:
        groups = dz_match.groupdict()
        for key in ("city", "reports"):
            val = groups.get(key)
            if val and NEGATION_OR_EXCEPTION_GUARD.search(val):
                return LimitReasonClassification.RESIDUAL_SEMANTIC_AI
        return LimitReasonClassification.CLOSED_FORM_DAY_ZERO

    return LimitReasonClassification.RESIDUAL_SEMANTIC_AI


def _parse_iso_date_strict(raw: Any) -> date | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        try:
            return date.fromisoformat(cleaned)
        except ValueError:
            return None
    return None


def _deduplicate_active_limits(
    active_limits: Sequence[Mapping[str, Any]], as_of: date
) -> tuple[Mapping[str, Any], ...]:
    filtered: list[Mapping[str, Any]] = []
    for lim in active_limits:
        rep_d = _parse_iso_date_strict(lim.get("reported_on"))
        eff_d = _parse_iso_date_strict(lim.get("effective_on"))
        if rep_d is not None and rep_d > as_of:
            continue
        if eff_d is not None and eff_d > as_of:
            continue
        filtered.append(lim)

    by_pair: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    unkeyed: list[Mapping[str, Any]] = []
    for lim in filtered:
        sid = lim.get("scope_id")
        aid = lim.get("ad_id")
        if sid and aid:
            by_pair.setdefault((str(sid), str(aid)), []).append(lim)
        else:
            unkeyed.append(lim)

    latest = [
        max(
            by_pair[key],
            key=lambda r: (
                (_parse_iso_date_strict(r.get("effective_on")) or date.min),
                (_parse_iso_date_strict(r.get("reported_on")) or date.min),
                _limit_id_num(r.get("limit_id")),
            ),
        )
        for key in sorted(by_pair.keys())
    ]
    latest.extend(unkeyed)
    return tuple(latest)


def _is_creative_text(text: str) -> bool:
    low = text.lower()
    keywords = (
        "placement sign-off",
        "signed trafficking handoff",
        "caption-only",
        "no attached image",
        "accepts exactly one image",
        "swipe inventory",
        "swipe gallery",
        "request a demo",
        "learn more",
        "book now",
        "install now",
        "body copy",
        "top 76%",
        "crop",
        "must run in full",
        "store address",
        "parlour",
        "storefront",
        "artwork",
        "silent graphic cut",
        "live postal booth",
        "mobile video clearance",
        "cost ownership",
        "provider-monitoring",
        "da hong pao",
        "matcha presentations",
        "placement approval requires",
        "trafficking",
        "disclaimer",
    )
    return any(kw in low for kw in keywords)


def _build_creative_rule(
    text: str,
    *,
    source_surface: str,
    target_ad_ids: tuple[str, ...] | None = None,
) -> CreativeComplianceRule:
    low = text.lower()
    req_media_count: int | None = None
    if "send no attached image or video" in low or "caption-only placement" in low:
        req_media_count = 0
    elif "accepts exactly one image" in low:
        req_media_count = 1

    req_cta_match = _REQUIRED_CTA_RE.search(text)
    req_cta = req_cta_match.group(1) if req_cta_match else None

    forb_cta_match = _FORBIDDEN_CTA_RE.search(text)
    forb_cta = (forb_cta_match.group(1),) if forb_cta_match else None
    if forb_cta and req_cta and forb_cta[0].lower() == req_cta.lower():
        forb_cta = None

    lang_match = _REQUIRED_LANG_RE.search(text)
    req_lang = lang_match.group(1).capitalize() if lang_match else None

    forbids_crop = (
        "must run in full" in low
        or "no alternate artwork, crop" in low
        or "production is locked" in low
    )
    allows_crop = (
        "top 76%" in low or "signed placement crop" in low or "only cleared render" in low
    ) and not forbids_crop
    requires_strips = any(
        tok in low
        for tok in (
            "address",
            "store address",
            "border",
            "footer",
            "margin",
            "top 76%",
            "uncropped",
            "storefront",
            "parlour",
        )
    )

    return CreativeComplianceRule(
        target_ad_ids=target_ad_ids,
        requirement_text=text.strip(),
        required_media_count=req_media_count,
        required_cta=req_cta,
        forbidden_cta=forb_cta,
        required_language=req_lang,
        requires_margin_strips=requires_strips,
        allows_crop=allows_crop,
        forbids_crop_full_lock=forbids_crop,
        source_surface=source_surface,  # type: ignore[arg-type]
    )


def _make_primary_slot(
    match: re.Match[str],
    q_deadline: date | None,
    as_of: date,
    setup_usd: Decimal,
    reason: str,
) -> TestSlotSpec:
    start_d = _parse_date_rollover(match.group("start"), as_of)
    if start_d is None:
        raise ValueError(f"Unparseable day_zero start date in {reason!r}")
    arm = Decimal(match.group("arm"))
    return TestSlotSpec(
        slot_name="Primary",
        start_date=start_d,
        total_cost_usd=Decimal("2") * arm + setup_usd,
        min_sample=int(match.group("min_sample")),
        daily_assign_rate=float(match.group("rate")),
        review_days=_word_or_int(match.group("rev")),
        available_audience=int(match.group("avail")),
        test_result_deadline=q_deadline,
    )


def _parse_day_zero_slots(
    reason: str, q_deadline: date | None, as_of: date
) -> tuple[TestSlotSpec, ...]:
    dz_b = _CLOSED_FORM_DAY_ZERO_B.fullmatch(reason)
    if dz_b:
        start_d = _parse_date_rollover(dz_b.group("start"), as_of)
        if start_d is None:
            raise ValueError(f"Unparseable day_zero start date in {reason!r}")
        rev_days = _word_or_int(dz_b.group("rev"))
        return (
            TestSlotSpec(
                slot_name="Standard",
                start_date=start_d,
                total_cost_usd=Decimal(dz_b.group("std_cost")),
                min_sample=int(dz_b.group("std_min")),
                daily_assign_rate=float(dz_b.group("std_rate")),
                review_days=rev_days,
                available_audience=int(dz_b.group("std_avail")),
                test_result_deadline=q_deadline,
            ),
            TestSlotSpec(
                slot_name="Accelerated",
                start_date=start_d,
                total_cost_usd=Decimal(dz_b.group("acc_cost")),
                min_sample=int(dz_b.group("acc_min")),
                daily_assign_rate=float(dz_b.group("acc_rate")),
                review_days=rev_days,
                available_audience=int(dz_b.group("acc_avail")),
                test_result_deadline=q_deadline,
            ),
        )

    dz_a1 = _CLOSED_FORM_DAY_ZERO_A1.fullmatch(reason)
    if dz_a1:
        return (
            _make_primary_slot(dz_a1, q_deadline, as_of, Decimal(dz_a1.group("setup")), reason),
        )

    dz_a2 = _CLOSED_FORM_DAY_ZERO_A2.fullmatch(reason)
    if dz_a2:
        return (_make_primary_slot(dz_a2, q_deadline, as_of, Decimal("0"), reason),)

    return ()


def _parse_knapsack_spec(question: str) -> KnapsackSpec | None:
    standalone_matches = list(_KNAPSACK_STANDALONE_RE.finditer(question))
    bundle_match = _KNAPSACK_BUNDLE_RE.search(question)
    if not standalone_matches and not bundle_match:
        return None

    bundles: list[KnapsackBundleOption] = []
    for idx, sm in enumerate(standalone_matches, start=1):
        opt_label = sm.group(1).strip().lower().replace(" ", "_")
        market = sm.group(4).strip()
        bundles.append(
            KnapsackBundleOption(
                option_id=f"opt_{idx}_{opt_label}",
                legs=((sm.group(3), market, Decimal(sm.group(2))),),
                projected_outcomes=int(sm.group(5)),
                secondary_numerators={market: int(sm.group(7))},
                secondary_denominators={market: int(sm.group(6))},
            )
        )

    if bundle_match:
        mkt1 = bundle_match.group(3).strip()
        mkt2 = bundle_match.group(7).strip()
        umkt1 = bundle_match.group(12).strip()
        umkt2 = bundle_match.group(15).strip()
        bundles.append(
            KnapsackBundleOption(
                option_id="opt_bundle",
                legs=(
                    (bundle_match.group(4), mkt1, Decimal(bundle_match.group(2))),
                    (bundle_match.group(8), mkt2, Decimal(bundle_match.group(6))),
                ),
                projected_outcomes=int(bundle_match.group(5)) + int(bundle_match.group(9)),
                secondary_numerators={
                    umkt1: int(bundle_match.group(10)),
                    umkt2: int(bundle_match.group(13)),
                },
                secondary_denominators={
                    umkt1: int(bundle_match.group(11)),
                    umkt2: int(bundle_match.group(14)),
                },
            )
        )

    mkt_cap_match = _KNAPSACK_MARKET_CAP_RE.search(question)
    market_cap_pct: Decimal | int | None = None
    if mkt_cap_match:
        dec = Decimal(mkt_cap_match.group(1))
        market_cap_pct = int(dec) if dec == dec.to_integral_value() else dec

    return KnapsackSpec(
        bundles=tuple(bundles),
        market_level_secondary_cap_pct=market_cap_pct,
        allow_partial_allocation=False,
    )


def _classify_measurement_definition(mdef: str) -> tuple[str, str]:
    low = mdef.lower()
    if any(
        tok in low
        for tok in (
            "operational dashboard",
            "dashboard placeholder",
            "provisional",
            "incomplete",
            "partial export",
        )
    ):
        return ("tier2_measurement_definition", "tier_2")
    if "planning deck labels" in low:
        return ("funnel_planning_attribution", "funnel")
    if any(tok in low for tok in ("signed", "reconciled", "final")):
        return ("tier1_measurement_definition", "tier_1")
    return ("measurement_definition", "funnel_or_standard")


def _sentence_has_negation_guard(text: str, span_start: int) -> bool:
    left = max(text.rfind(".", 0, span_start), text.rfind("?", 0, span_start))
    sentence_start = left + 1 if left != -1 else 0
    prefix = text[sentence_start:span_start].lower()
    return bool(
        re.search(
            r"\b(?:not|never|except|unless|do\s+not|don't|cannot|fewer\s+than|less\s+than)\b",
            prefix,
        )
    )


def _is_closed_world_det_question(question: str) -> bool:
    """Return True iff question matches a strictly closed-world deterministic pattern."""
    low = question.lower()
    closed_markers = (
        "which creative earns the next $",
        "which additional spend can we actually use",
        "can we commit the last $",
        "where would the next spend be backed by the most efficient qualified delivery",
        "reference extract for this review",
        "the latest performance deck credits",
        "explain which breakdown matters",
        "disagree",
        "reservations are full-budget alternatives",
        "signed contribution terms published and effective",
        "book at most one complete block",
        "audited rate must be at least",
        "only if the current cohort has a settled count of zero",
    )
    if not any(m in low for m in closed_markers):
        return False

    reject_markers = (
        "suggest one idea from the peer creative",
        "placement approval requires",
        "brief for one new",
        "stress-test",
        "explain why",
    )
    if any(m in low for m in reject_markers):
        return False

    cleaned_for_guard = _SAFE_CLOSED_WORLD_PHRASES_RE.sub(" ", low)
    return not _SAFE_QUESTION_NEG_GUARD_RE.search(cleaned_for_guard)


def _extract_shared_caps(
    request: MarketingRequest,
    scope_ids: Sequence[str],
    locked_facts: list[LockedFact],
    shared_caps: list[SharedCapRule],
    unresolved_conditions: list[UnresolvedCondition],
) -> None:
    question = request.question
    sc_ads_match = _SHARED_CAP_ADS_RE.search(question)
    if not sc_ads_match:
        return

    ad_pair = (sc_ads_match.group(1), sc_ads_match.group(2))
    schedule = sorted(
        (date.fromisoformat(m.group(1)), Decimal(m.group(2)))
        for m in _SHARED_CAP_DATE_RE.finditer(question)
    )
    if not schedule:
        unresolved_conditions.append(
            UnresolvedCondition(
                condition_id=f"{request.case_id}_shared_cap_unparsed",
                reason="Shared cap ad pair detected without standard effective schedule.",
                stage="stage_2_compiler",
                source_surface="question",
                requires_workload=WorkloadId.AI_01_Q,
            )
        )
        return

    earliest_eff = schedule[0][0]
    active_entries = [item for item in schedule if item[0] <= request.as_of]
    eff_date, active_cap = active_entries[-1] if active_entries else (earliest_eff, None)
    shared_caps.append(
        SharedCapRule(
            cap_id=f"{request.case_id}_shared_cap_1",
            ad_ids=ad_pair,
            scope_ids=tuple(scope_ids),
            max_spend_usd=active_cap,
            effective_on=eff_date,
            source_surface="question",
            reason=sc_ads_match.group(0),
        )
    )
    locked_facts.append(
        LockedFact(
            fact_type="shared_cap",
            raw_excerpt=sc_ads_match.group(0),
            source_surface="question",
            ad_ids=ad_pair,
            scope_ids=tuple(scope_ids),
            numeric_value=active_cap,
            metadata={
                "earliest_effective_on": earliest_eff.isoformat(),
                "schedule": [
                    {"effective_on": d.isoformat(), "cap_usd": str(v)} for d, v in schedule
                ],
            },
        )
    )


def _extract_net_value_question_terms(
    request: MarketingRequest,
    valid_ad_ids: Sequence[str],
    incentive_cost: Decimal,
    locked_facts: list[LockedFact],
    net_value_terms: list[NetValueTerm],
    unresolved_conditions: list[UnresolvedCondition],
) -> None:
    if request.objective == ObjectiveType.NET_VALUE and request.outcome_value_usd is not None:
        locked_facts.append(
            LockedFact(
                fact_type="net_value_bucket1",
                raw_excerpt=f"outcome_value_usd={request.outcome_value_usd}",
                source_surface="question",
                ad_ids=tuple(sorted(valid_ad_ids)),
                numeric_value=request.outcome_value_usd,
                metadata={"incentive_cost_usd": str(incentive_cost)},
            )
        )
        for aid in sorted(valid_ad_ids):
            net_value_terms.append(
                NetValueTerm(
                    ad_id=aid,
                    scope_id=None,
                    bucket=1,
                    contribution_usd=request.outcome_value_usd,
                    incentive_cost_usd=incentive_cost,
                )
            )

    b3_match = _NV_BUCKET3_RE.search(request.question)
    if not b3_match:
        return

    eff_date = date.fromisoformat(b3_match.group(1))
    terms = (
        (b3_match.group(3), Decimal(b3_match.group(2))),
        (b3_match.group(5), Decimal(b3_match.group(4))),
    )
    locked_facts.append(
        LockedFact(
            fact_type="net_value_bucket3_term",
            raw_excerpt=b3_match.group(0),
            source_surface="question",
            ad_ids=tuple(ad_id for ad_id, _ in terms),
            metadata={
                "effective_on": eff_date.isoformat(),
                "terms": {ad_id: str(val) for ad_id, val in terms},
            },
        )
    )
    if eff_date <= request.as_of:
        for ad_id, val in terms:
            net_value_terms.append(
                NetValueTerm(
                    ad_id=ad_id,
                    scope_id=None,
                    bucket=3,
                    contribution_usd=val,
                    incentive_cost_usd=incentive_cost,
                    effective_on=eff_date,
                )
            )
    else:
        unresolved_conditions.append(
            UnresolvedCondition(
                condition_id=f"{request.case_id}_b3_future_effective",
                reason=(
                    f"Bucket 3 contribution terms effective_on={eff_date} > as_of={request.as_of}"
                ),
                stage="stage_2_compiler",
                source_surface="question",
                requires_workload=WorkloadId.AI_01_Q,
            )
        )


def _compile_active_limits(
    request: MarketingRequest,
    deduped_limits: tuple[Mapping[str, Any], ...],
    incentive_cost: Decimal,
    locked_facts: list[LockedFact],
    indivisible_blocks: list[IndivisibleBlockSpec],
    net_value_terms: list[NetValueTerm],
    test_slots: list[TestSlotSpec],
    creative_rules: list[CreativeComplianceRule],
    unresolved_conditions: list[UnresolvedCondition],
) -> None:
    q_deadline = _parse_test_result_deadline(request.question, request.as_of)
    seen_dz_reasons: set[str] = set()
    for idx, lim in enumerate(deduped_limits):
        reason = str(lim.get("reason") or "").strip()
        if not reason:
            continue
        scope_id = str(lim.get("scope_id") or "")
        ad_id = str(lim.get("ad_id") or "")
        cls = classify_ad_limit_reason(reason)

        if cls == LimitReasonClassification.CLOSED_FORM_INDIVISIBLE:
            m_ind = _CLOSED_FORM_INDIVISIBLE_RE.fullmatch(reason)
            assert m_ind is not None
            blk_size = Decimal(m_ind.group(1))
            if scope_id and ad_id:
                indivisible_blocks.append(
                    IndivisibleBlockSpec(
                        scope_id=scope_id,
                        ad_id=ad_id,
                        block_size_usd=blk_size,
                        max_blocks=1,
                        allow_partial=False,
                        source_surface="ad_limit_reason",
                    )
                )
            locked_facts.append(
                LockedFact(
                    fact_type="indivisible_block",
                    raw_excerpt=reason,
                    source_surface="ad_limit_reason",
                    ad_ids=(ad_id,) if ad_id else (),
                    scope_ids=(scope_id,) if scope_id else (),
                    numeric_value=blk_size,
                )
            )
        elif cls == LimitReasonClassification.CLOSED_FORM_NV_BUCKET2:
            m_b2 = _CLOSED_FORM_NV_B2_RE.fullmatch(reason)
            assert m_b2 is not None
            res_price = Decimal(m_b2.group(1))
            contrib = Decimal(m_b2.group(2))
            if ad_id:
                net_value_terms.append(
                    NetValueTerm(
                        ad_id=ad_id,
                        scope_id=scope_id or None,
                        bucket=2,
                        contribution_usd=contrib,
                        incentive_cost_usd=incentive_cost,
                        effective_on=lim.get("effective_on") or None,
                        reported_on=lim.get("reported_on") or None,
                    )
                )
            locked_facts.append(
                LockedFact(
                    fact_type="net_value_bucket2_term",
                    raw_excerpt=reason,
                    source_surface="ad_limit_reason",
                    ad_ids=(ad_id,) if ad_id else (),
                    scope_ids=(scope_id,) if scope_id else (),
                    numeric_value=contrib,
                    metadata={
                        "reservation_price_usd": str(res_price),
                        "contribution_usd": str(contrib),
                        "incentive_cost_usd": str(incentive_cost),
                    },
                )
            )
        elif cls == LimitReasonClassification.CLOSED_FORM_DAY_ZERO:
            if reason not in seen_dz_reasons:
                seen_dz_reasons.add(reason)
                parsed_slots = _parse_day_zero_slots(reason, q_deadline, request.as_of)
                test_slots.extend(parsed_slots)
                locked_facts.append(
                    LockedFact(
                        fact_type="day_zero_test_slot",
                        raw_excerpt=reason,
                        source_surface="ad_limit_reason",
                        ad_ids=(ad_id,) if ad_id else (),
                        scope_ids=(scope_id,) if scope_id else (),
                        metadata={"slot_count": len(parsed_slots)},
                    )
                )
        elif cls == LimitReasonClassification.RESIDUAL_SEMANTIC_AI:
            is_creative = _is_creative_text(reason)
            if is_creative:
                creative_rules.append(
                    _build_creative_rule(
                        reason,
                        source_surface="ad_limit_reason",
                        target_ad_ids=(ad_id,) if ad_id else None,
                    )
                )
            unresolved_conditions.append(
                UnresolvedCondition(
                    condition_id=f"{request.case_id}_lim_{idx}",
                    reason=f"Residual ad_limit.reason requires AI verification: {reason}",
                    stage="stage_3_media" if is_creative else "stage_2_compiler",
                    blocking=True,
                    source_surface="ad_limit_reason",
                    target_ad_id=ad_id or None,
                    target_scope_id=scope_id or None,
                    requires_workload=(WorkloadId.AI_02A if is_creative else WorkloadId.AI_01_L),
                )
            )


def _compile_question_creative_and_flags(
    request: MarketingRequest,
    creative_rules: list[CreativeComplianceRule],
    unresolved_conditions: list[UnresolvedCondition],
) -> tuple[bool, bool, bool, bool]:
    question = request.question
    q_low = question.lower()

    placement_match = _PLACEMENT_REQ_RE.search(question)
    if placement_match:
        creative_rules.append(
            _build_creative_rule(placement_match.group(0), source_surface="question")
        )
    elif any(
        tok in q_low
        for tok in (
            "signed placement crop",
            "top 76% of the image",
            "must run in full",
            "no alternate artwork, crop",
            "confirmed panchvati copy",
            "storefront image",
        )
    ):
        creative_rules.append(_build_creative_rule(question, source_surface="question"))

    peer_idea = any(
        tok in q_low
        for tok in (
            "suggest one idea from the peer creative",
            "borrow that angle",
            "read the actual peer creative",
            "existing ads and",
        )
    )
    new_brief = any(
        tok in q_low for tok in ("brief for one new still-image ad", "new still-image ad")
    )
    video_edit = any(
        tok in q_low
        for tok in (
            "opening-shot test",
            "opening edit",
            "shorter version",
            "propose one follow-up a/b test",
            "propose a next edit",
            "propose a clean next edit",
            "video edit",
            "opening of a later test",
            "test a single creative edit",
            "booth cut",
            "actual footage",
        )
    )

    if (
        creative_rules
        or peer_idea
        or new_brief
        or video_edit
        or any(
            tok in q_low
            for tok in (
                "nashik receipt pilot",
                "actual footage",
                "actual product image",
                "actual shoe",
                "actual delivered message",
                "check the address visible in the asset",
                "wording on the live ads",
            )
        )
    ):
        unresolved_conditions.append(
            UnresolvedCondition(
                condition_id=f"{request.case_id}_stage3_media",
                reason="Creative, visual, peer-idea, or edit compliance requires Stage 3.",
                stage="stage_3_media",
                blocking=True,
                source_surface="question",
                requires_workload=WorkloadId.AI_02A,
            )
        )

    is_closed_det = _is_closed_world_det_question(question)
    has_untemplated_qual = not is_closed_det or any(
        tok in q_low
        for tok in (
            "explain why",
            "stress-test",
            "suggest ",
            "propose ",
            "what would ",
            "state the planned",
            "what evidence would change",
            "tell the buyer how much room",
        )
    )
    if not is_closed_det:
        unresolved_conditions.append(
            UnresolvedCondition(
                condition_id=f"{request.case_id}_stage2b_question",
                reason="Question requires semantic or qualitative Stage 2B verification.",
                stage="stage_2_compiler",
                blocking=True,
                source_surface="question",
                requires_workload=WorkloadId.AI_01_Q,
            )
        )
    else:
        # Zero-Skip: even closed-world questions remain semantically unverified offline
        # until AI-01-Q runs and confirms no hidden exceptions/clauses.
        unresolved_conditions.append(
            UnresolvedCondition(
                condition_id=f"{request.case_id}_stage2b_question_unverified",
                reason=(
                    "Closed-world question requires Stage 2B (AI-01-Q) semantic "
                    "verification (semantically unverified offline)."
                ),
                stage="stage_2_compiler",
                blocking=True,
                source_surface="question",
                requires_workload=WorkloadId.AI_01_Q,
            )
        )

    return peer_idea, video_edit, new_brief, has_untemplated_qual


def compile_deterministic_constraints(
    request: MarketingRequest,
    active_limits: Sequence[Mapping[str, Any]],
    scope_ids: Sequence[str] = (),
    valid_ad_ids: Sequence[str] = (),
    measurement_defs: Sequence[str] = (),
) -> CaseConstraintSet:
    """Compile non-stripping Stage 2A constraints, H3 classes, and Stage 2B triggers."""
    question = request.question
    q_low = question.lower()
    incentive_cost = request.incentive_cost_usd or Decimal("0")
    deduped_limits = _deduplicate_active_limits(active_limits, request.as_of)

    locked_facts: list[LockedFact] = []
    shared_caps: list[SharedCapRule] = []
    indivisible_blocks: list[IndivisibleBlockSpec] = []
    net_value_terms: list[NetValueTerm] = []
    test_slots: list[TestSlotSpec] = []
    settled_zero_ads: list[str] = []
    creative_rules: list[CreativeComplianceRule] = []
    unresolved_conditions: list[UnresolvedCondition] = []

    _extract_shared_caps(request, scope_ids, locked_facts, shared_caps, unresolved_conditions)

    min_confirmed: int | None = None
    min_out_match = _MIN_OUTCOMES_RE.search(question)
    if min_out_match and not _sentence_has_negation_guard(question, min_out_match.start()):
        min_confirmed = int(min_out_match.group(1))
        locked_facts.append(
            LockedFact(
                fact_type="min_confirmed_outcomes",
                raw_excerpt=min_out_match.group(0),
                source_surface="question",
                numeric_value=min_confirmed,
            )
        )

    if "book at most one complete block" in q_low and "no partial blocks" in q_low:
        locked_facts.append(
            LockedFact(
                fact_type="indivisible_block_directive",
                raw_excerpt=(
                    "Book at most one complete block at its signed amount. No partial blocks."
                ),
                source_surface="question",
            )
        )

    _extract_net_value_question_terms(
        request, valid_ad_ids, incentive_cost, locked_facts, net_value_terms, unresolved_conditions
    )

    priced_match = _PRICED_TEST_RE.search(question)
    if priced_match and not _sentence_has_negation_guard(question, priced_match.start()):
        arm_cost = Decimal(priced_match.group(1))
        setup_fee = Decimal(priced_match.group(2)) if priced_match.group(2) else Decimal("0")
        total_cost = Decimal("2") * arm_cost + setup_fee
        locked_facts.append(
            LockedFact(
                fact_type="priced_creative_test",
                raw_excerpt=priced_match.group(0),
                source_surface="question",
                numeric_value=total_cost,
                metadata={
                    "arm_cost_usd": str(arm_cost),
                    "setup_fee_usd": str(setup_fee),
                    "total_cost_usd": str(total_cost),
                },
            )
        )

    sz_match = _SETTLED_ZERO_RE.search(question)
    if sz_match and not _sentence_has_negation_guard(question, sz_match.start()):
        target_ad = sz_match.group(1)
        settled_zero_ads.append(target_ad)
        locked_facts.append(
            LockedFact(
                fact_type="settled_zero_conditional_test",
                raw_excerpt=sz_match.group(0),
                source_surface="question",
                ad_ids=(target_ad,),
            )
        )

    zero_mis_match = _ZERO_MISROUTES_RE.search(question)
    zero_misroutes = bool(zero_mis_match)
    if zero_mis_match:
        locked_facts.append(
            LockedFact(
                fact_type="zero_misroutes_required",
                raw_excerpt=zero_mis_match.group(0),
                source_surface="question",
                numeric_value=0,
            )
        )

    audit_match = _AUDITED_FLOOR_RE.search(question)
    if audit_match:
        floor_dec = Decimal(audit_match.group(1))
        floor_num: Decimal | int = (
            int(floor_dec) if floor_dec == floor_dec.to_integral_value() else floor_dec
        )
        locked_facts.append(
            LockedFact(
                fact_type="audited_secondary_floor",
                raw_excerpt=audit_match.group(0),
                source_surface="question",
                numeric_value=floor_num,
            )
        )

    knapsack_spec = _parse_knapsack_spec(question)
    if knapsack_spec is not None:
        bundle_ads = tuple(sorted({leg[0] for opt in knapsack_spec.bundles for leg in opt.legs}))
        locked_facts.append(
            LockedFact(
                fact_type="knapsack_fixed_bundles",
                raw_excerpt=question[:160],
                source_surface="question",
                ad_ids=bundle_ads,
                numeric_value=knapsack_spec.market_level_secondary_cap_pct,
                metadata={"bundle_count": len(knapsack_spec.bundles)},
            )
        )

    partial_rule: PartialCohortBoundRule | None = None
    pc_match = _PARTIAL_COHORT_RE.search(question)
    if pc_match:
        lang_hint = pc_match.group(1).strip()
        denom = int(pc_match.group(2))
        adjudicated = int(pc_match.group(3))
        unresolved_cnt = _word_or_int(pc_match.group(4))
        adj_fails = int(pc_match.group(5))
        partial_rule = PartialCohortBoundRule(
            target_language_or_ad_hint=lang_hint,
            cohort_denominator=denom,
            adjudicated_count=adjudicated,
            unresolved_count=unresolved_cnt,
            adjudicated_failures=adj_fails,
            max_extra_per_unresolved=1,
            require_worst_case_within_limit=True,
        )
        locked_facts.append(
            LockedFact(
                fact_type="partial_cohort_bound_rule",
                raw_excerpt=pc_match.group(0),
                source_surface="question",
                numeric_value=adj_fails,
                metadata={
                    "target_language_or_ad_hint": lang_hint,
                    "cohort_denominator": denom,
                    "adjudicated_count": adjudicated,
                    "unresolved_count": unresolved_cnt,
                    "adjudicated_failures": adj_fails,
                },
            )
        )

    _compile_active_limits(
        request,
        deduped_limits,
        incentive_cost,
        locked_facts,
        indivisible_blocks,
        net_value_terms,
        test_slots,
        creative_rules,
        unresolved_conditions,
    )

    for mdef in dict.fromkeys(m.strip() for m in measurement_defs if m and m.strip()):
        fact_type, tier = _classify_measurement_definition(mdef)
        locked_facts.append(
            LockedFact(
                fact_type=fact_type,
                raw_excerpt=mdef,
                source_surface="measurement_definition",
                metadata={"authority_tier": tier},
            )
        )

    peer_idea, video_edit, new_brief, has_untemplated_qual = _compile_question_creative_and_flags(
        request, creative_rules, unresolved_conditions
    )

    return CaseConstraintSet(
        case_id=request.case_id,
        locked_facts=tuple(locked_facts),
        shared_caps=tuple(shared_caps),
        min_confirmed_outcomes=min_confirmed,
        indivisible_blocks=tuple(indivisible_blocks),
        net_value_terms=tuple(net_value_terms),
        knapsack_problem=knapsack_spec,
        partial_cohort_rule=partial_rule,
        test_slots=tuple(test_slots),
        settled_zero_ads=tuple(settled_zero_ads),
        zero_misroutes_required=zero_misroutes,
        creative_compliance_rules=tuple(creative_rules),
        unresolved_conditions=tuple(unresolved_conditions),
        peer_creative_idea_requested=peer_idea,
        video_edit_requested=video_edit,
        new_creative_brief_requested=new_brief,
        has_untemplated_qualitative_subquestion=has_untemplated_qual,
    )


def _collect_referenced_ad_ids(constraint_set: CaseConstraintSet) -> set[str]:
    referenced: set[str] = set()
    for sc in constraint_set.shared_caps:
        referenced.update(sc.ad_ids)
    for ib in constraint_set.indivisible_blocks:
        referenced.add(ib.ad_id)
    for nv in constraint_set.net_value_terms:
        referenced.add(nv.ad_id)
    referenced.update(constraint_set.settled_zero_ads)
    if constraint_set.partial_cohort_rule and constraint_set.partial_cohort_rule.target_ad_id:
        referenced.add(constraint_set.partial_cohort_rule.target_ad_id)
    for cr in constraint_set.creative_compliance_rules:
        if cr.target_ad_ids:
            referenced.update(cr.target_ad_ids)
    for lf in constraint_set.locked_facts:
        referenced.update(lf.ad_ids)
    if constraint_set.knapsack_problem:
        for opt in constraint_set.knapsack_problem.bundles:
            for ad_id, _, _ in opt.legs:
                referenced.add(ad_id)
    return referenced


def _collect_captured_scalars(
    request: MarketingRequest, constraint_set: CaseConstraintSet
) -> tuple[set[Decimal], set[Decimal], set[str]]:
    captured_usd: set[Decimal] = {request.budget_usd}
    if request.outcome_value_usd is not None:
        captured_usd.add(request.outcome_value_usd)
    if request.incentive_cost_usd is not None:
        captured_usd.add(request.incentive_cost_usd)

    captured_pct: set[Decimal] = {Decimal(str(request.secondary_limit_pct))}
    captured_dates: set[str] = {
        request.as_of.isoformat(),
        request.decision_deadline.isoformat(),
    }

    for sc in constraint_set.shared_caps:
        if sc.max_spend_usd is not None:
            captured_usd.add(sc.max_spend_usd)
        if sc.effective_on is not None:
            captured_dates.add(sc.effective_on.isoformat())
    for ib in constraint_set.indivisible_blocks:
        captured_usd.add(ib.block_size_usd)
    for nv in constraint_set.net_value_terms:
        captured_usd.add(nv.contribution_usd)
        if nv.effective_on is not None:
            captured_dates.add(nv.effective_on.isoformat())
    for ts in constraint_set.test_slots:
        captured_usd.add(ts.total_cost_usd)
        captured_dates.add(ts.start_date.isoformat())
        if ts.test_result_deadline is not None:
            captured_dates.add(ts.test_result_deadline.isoformat())
    if constraint_set.knapsack_problem:
        if constraint_set.knapsack_problem.market_level_secondary_cap_pct is not None:
            captured_pct.add(
                Decimal(str(constraint_set.knapsack_problem.market_level_secondary_cap_pct))
            )
        for opt in constraint_set.knapsack_problem.bundles:
            for _, _, leg_usd in opt.legs:
                captured_usd.add(leg_usd)
    for lf in constraint_set.locked_facts:
        if lf.numeric_value is not None:
            val_dec = Decimal(str(lf.numeric_value))
            captured_usd.add(val_dec)
            captured_pct.add(val_dec)
        for k, v in lf.metadata.items():
            if "usd" in k and isinstance(v, str):
                captured_usd.add(Decimal(v))
            if "effective_on" in k and isinstance(v, str):
                captured_dates.add(v)
            if k == "schedule" and isinstance(v, tuple):
                for entry in v:
                    if isinstance(entry, Mapping):
                        if "effective_on" in entry:
                            captured_dates.add(str(entry["effective_on"]))
                        if "cap_usd" in entry:
                            captured_usd.add(Decimal(str(entry["cap_usd"])))

    return captured_usd, captured_pct, captured_dates


def validate_compiled_constraints(
    request: MarketingRequest,
    constraint_set: CaseConstraintSet,
    valid_ad_ids: Sequence[str] = (),
) -> CaseConstraintSet:
    """Stage 2C deterministic validation guards (entity validity + high-risk parity)."""
    if valid_ad_ids:
        valid_set = set(valid_ad_ids)
        bad_ads = sorted(_collect_referenced_ad_ids(constraint_set) - valid_set)
        if bad_ads:
            raise ValueError(
                f"Stage 2C ad_id validation failed for {request.case_id}: "
                f"{bad_ads} not in valid_ad_ids"
            )

    unverified_q_id = f"{request.case_id}_stage2b_question_unverified"
    if any(u.condition_id != unverified_q_id for u in constraint_set.unresolved_conditions):
        return constraint_set

    captured_usd, captured_pct, captured_dates = _collect_captured_scalars(request, constraint_set)
    for match in HARDENED_HIGH_RISK_PAT.finditer(request.question):
        tok = match.group(0)
        low = tok.lower()
        if tok.startswith("$"):
            if Decimal(tok[1:]) not in captured_usd:
                raise ValueError(
                    f"Stage 2C high-risk parity failure ({request.case_id}): "
                    f"uncaptured currency token {tok!r}"
                )
        elif tok.endswith("%"):
            if Decimal(tok[:-1]) not in captured_pct:
                raise ValueError(
                    f"Stage 2C high-risk parity failure ({request.case_id}): "
                    f"uncaptured percentage token {tok!r}"
                )
        elif re.fullmatch(r"20\d\d-\d{2}-\d{2}", tok):
            if tok not in captured_dates:
                raise ValueError(
                    f"Stage 2C high-risk parity failure ({request.case_id}): "
                    f"uncaptured ISO date {tok!r}"
                )
        elif low in ("unresolved", "adjudicated") or low.startswith("tolerat"):
            if constraint_set.partial_cohort_rule is None:
                raise ValueError(
                    f"Stage 2C high-risk parity failure ({request.case_id}): "
                    f"uncaptured cohort-bound token {tok!r}"
                )
        elif low in ("at most one", "indivisible") or low.startswith("block"):
            if not (
                constraint_set.indivisible_blocks
                or constraint_set.knapsack_problem
                or constraint_set.partial_cohort_rule
                or constraint_set.net_value_terms
                or any(
                    lf.fact_type
                    in (
                        "indivisible_block",
                        "indivisible_block_directive",
                        "net_value_bucket1",
                        "net_value_bucket3_term",
                    )
                    for lf in constraint_set.locked_facts
                )
            ):
                raise ValueError(
                    f"Stage 2C high-risk parity failure ({request.case_id}): "
                    f"uncaptured block/indivisible token {tok!r}"
                )
        elif low.startswith("crop"):
            if not constraint_set.creative_compliance_rules and not any(
                lf.fact_type == "priced_creative_test" for lf in constraint_set.locked_facts
            ):
                raise ValueError(
                    f"Stage 2C high-risk parity failure ({request.case_id}): "
                    f"uncaptured crop token {tok!r}"
                )
        elif low in ("except", "unless", "without"):
            if low == "without" and re.search(
                r"\bwithout\s+breaching\s+[A-Za-z0-9_ -]*\s*limits?\b",
                request.question,
                re.IGNORECASE,
            ):
                continue
            if low == "without" and "views-without-conversions" in request.question.lower():
                continue
            raise ValueError(
                f"Stage 2C high-risk parity failure ({request.case_id}): "
                f"unguarded exception token {tok!r} without UnresolvedCondition"
            )

    return constraint_set
