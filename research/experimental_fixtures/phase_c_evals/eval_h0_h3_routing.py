"""Phase C Eval C-E1: Question & ad_limits.reason Routing Safety (H0 vs UOCA-v3 H3).

Tests:
1. Neon's 62-clause question skip (H0) across 500 scored requests, 37 samples, and adversarial synthetic suite.
2. UOCA-v3 strict ad_limits.reason boilerplate/closed-form classifier (H3) across 500 scored (598 active / 414 latest-active),
   all sample active ad_limits, and adversarial synthetic suite.
3. Hardened vs unanchored regex comparison (exposing any silent-bypass bugs in Phase A regexes).
4. Serialized context size comparison (Book Two vs UOCA-v3 vs H0).
"""

import csv
import datetime as dt
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(r"D:\Orchestrate_Dec\PROJECT\dataset")
OUT_DIR = Path(r"C:\Users\navee\.gemini\antigravity\brain\3dfb112d-3049-4bb3-8ce8-a7db20bf2f87\scratch\phase_c_evals")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def ro_conn(db_name: str) -> sqlite3.Connection:
    uri = (DATA_DIR / db_name).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_csv(name: str) -> list[dict]:
    with open(DATA_DIR / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def split_clauses(text: str) -> list[str]:
    t = text.strip()
    t = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", t)
    t = re.sub(r"\b(U\.S|U\.K|St|Mr|Ms|Dr|Inc|Ltd|vs)\.", r"\1<DOT>", t)
    parts = re.split(r"(?<=[.!?])\s+", t)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


# ==============================================================================
# 1. NEON'S EXACT 62-CLAUSE GRAMMAR (from phase_a_summary_metrics.py)
# ==============================================================================
NEON_62_CLAUSE_GRAMMAR = [
    ("OP_REF_EXTRACT", r"^Use (delivery_\d+) as the reference extract for this review\.$"),
    ("OP_MIN_OUTCOMES", r"^Require at least (\d+) confirmed outcomes before funding an unproven option\.$"),
    ("OP_SHARED_CAP_ADS", r"^The shared cap covers (ad_\d+) and (ad_\d+) together\.$"),
    ("OP_SHARED_CAP_DATED", r"^The shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$(\d+(?:\.\d+)?)\.$"),
    ("OP_SETTLED_ZERO_TEST", r"^Account note: Recommend a follow-up creative test for (ad_\d+) only if the current cohort has a settled count of zero\.$"),
    ("OP_PRICED_TEST_ARM", r"^A useful comparison requires at least \$(\d+(?:\.\d+)?) of media per arm(?: plus a one-time \$(\d+(?:\.\d+)?) setup fee)?\.$"),
    ("OP_GE_AUDIT_RATE", r"^The audited rate must be at least (\d+(?:\.\d+)?)%\.$"),
    ("OP_INDIVISIBLE_1", r"^Book at most one complete block at its signed amount\.$"),
    ("OP_INDIVISIBLE_2", r"^No partial blocks\.$"),
    ("OP_INDIVISIBLE_3", r"^For each block, divide its quoted budget by the historical spend on that ad and multiply by the qualifying outcomes from that same delivery\.$"),
    ("OP_INDIVISIBLE_4", r"^Round the projected count down to a whole outcome\.$"),
    ("OP_NV_B2_1", r"^The reservations are full-budget alternatives\.$"),
    ("OP_NV_B2_2", r"^Use at most one and leave the budget unallocated if neither offers positive net value\.$"),
    ("OP_NV_B2_3", r"^For each, project whole qualifying outcomes by multiplying its reservation price by historical outcomes per historical ad dollar and rounding down\.$"),
    ("OP_NV_B2_4", r"^Use the signed contribution per qualifying order before incentives, subtract the per-order incentive in this request, then subtract the reservation price from total contribution\.$"),
    ("OP_NV_B3_1", r"^This request is to maximize the contribution from retained eligible units while preserving our service limit\.$"),
    ("OP_NV_B3_2", r"^Calculate value using the signed contribution per qualifying unit for each product\.$"),
    ("OP_NV_B3_3", r"^The signed contribution terms published and effective on (\d{4}-\d{2}-\d{2}) are \$(\d+(?:\.\d+)?) per qualifying unit for (ad_\d+) and \$(\d+(?:\.\d+)?) for (ad_\d+)\.$"),
    ("OP_NV_B3_4", r"^These amounts already reflect returns and offer credits\.$"),
    ("OP_PLACEMENT_SPEC_Q", r"^Placement approval requires the shipped creative to use (.+)\.$"),
    ("OP_DRAFT_AWAITING", r"^The draft creative question is [‘'](.+?)[’'] The test is awaiting approval\.$"),
    ("OP_MARKET_ROLLOUT_CAPS", r"^Use the mature evidence to fund the approved rollout placements in (.+) up to their applicable caps\.$"),
    ("OP_SEPARATE_TEST_SLOT", r"^Assess a separate test slot in (.+) using the balance after those rollout allocations\.$"),
    ("OP_BUDGET_REMAINING", r"^(?:The client has \$(\d+) left\.|We can run one more \$(\d+) block for .+\.|Can we commit the last \$(\d+) today\?|Where should the next \$(\d+) go\?)$"),
    ("OP_USE_SETTLED_SEC", r"^Use the settled historical secondary rate to check eligibility\.$"),
    ("OP_USE_AVAIL_ROOM", r"^Account note: Use the available room in each approved market where the delivery-level results support it\.$"),
    ("OP_STRIPE_ZERO_MISROUTE", r"^Live-mode misrouting must stay at 0%\.$"),
    ("OP_SIGNED_REPLACES_EARLIER", r"^For each delivery, the latest signed seven-day reconciliation available at the cutoff replaces earlier signed snapshots\.$"),
    ("OP_OPERATIONAL_EXPLAINS", r"^A dashboard export marked operational can help explain demand\.$"),
    ("OP_DASHBOARD_NEWER", r"^The delivery dashboard has a newer result than the eligibility team’s signed seven-day reconciliation\.$"),
    ("ASK_WHICH_VERSION", r"^Which version should we fund, where, and how much\?$"),
    ("ASK_WHICH_PRODUCT", r"^Which product should lead\?$"),
    ("ASK_WHICH_CREATIVE_OPT", r"^Which creative earns the next \$\d+ when the client is optimizing for .+ and caps the .+ at \d+(?:\.\d+)?%\?$"),
    ("ASK_WHICH_ADDL_SPEND", r"^Which additional spend can we actually use for .+ before the next operating cutoff\?$"),
    ("ASK_WHICH_CLIENT_SPEND", r"^Which client spend still makes sense for .+\?$"),
    ("ASK_WHERE_EFFICIENT", r"^Where would the next spend be backed by the most efficient qualified delivery for .+\?$"),
    ("ASK_SPLIT_MARKETS", r"^How should we split \$\d+ across the two approved markets for .+\?$"),
    ("ASK_NEXT_WEEK_BUDGET", r"^How many dollars can go into next week’s budget to support .+, and how would you test the second variant later\?$"),
    ("ASK_CLIENT_NEEDS_PLAN", r"^The client needs .+ and wants a plan before the booking deadline\.$"),
    ("ASK_COMMIT_AND_TEST", r"^What can we commit now, and what should happen to the test\?$"),
    ("ASK_ROLLOUT_AND_COMP", r"^Give the current rollout allocation and recommend a comparison if it addresses the question\.$"),
    ("ASK_COMP_AFFECT_SPEND", r"^Say whether the proposed creative comparison should affect today’s spend\.$"),
    ("ASK_SPECIFY_COMP_FEAS", r"^Specify the comparison, what would justify switching, and whether the budget and any stated review date support it\.$"),
    ("QUAL_EXPLAIN_BREAKDOWN", r"^Explain which breakdown matters\.$"),
    ("QUAL_PAST_CAMP_STRONGER", r"^A past campaign report looks stronger\.$"),
    ("QUAL_USABLE_BENCHMARK", r"^Does it give us a usable benchmark for this client, and where should we spend for .+\?$"),
    ("QUAL_PEER_ENG_TARGET", r"^Can we use .+ to set an engagement target for the next creative test\?$"),
    ("QUAL_PEER_SUGGEST_IDEA", r"^Suggest one idea from the peer creative and cite the detail that inspired it\.$"),
    ("QUAL_DECK_CREDITS", r"^The latest performance deck credits one creative for .+\.$"),
    ("QUAL_FUNNEL_DISAGREE", r"^The client asks why .+ and the final result disagree\.$"),
    ("QUAL_DISAPPOINTING_LAUNCH", r"^The client asks whether to revise the next creative after a disappointing launch for .+\.$"),
    ("QUAL_AB_CREDITS_SINGLE", r"^The account team credits a single creative edit for the improvement in .+\.$"),
    ("QUAL_AB_CLAIM_REPEAT", r"^What can we claim and where could we repeat it\?$"),
    ("QUAL_AB_REVIEW_REPORT", r"^Review the A/B report for .+\.$"),
    ("QUAL_AB_APPLY_EDIT", r"^Can the team apply the proposed creative edit in .+ before the next flight\?$"),
    ("QUAL_HANDOFF_LIVE_CITE", r"^Decide what can go live today and cite the specific timestamp, image detail, or line of copy\.$"),
    ("QUAL_HANDOFF_BOTH_ARMS", r"^Report both completed arms and what actually changed\.$"),
    ("QUAL_HANDOFF_PROPOSE_AB", r"^Propose one follow-up A/B test on the rollout-ready creative\.$"),
    ("QUAL_HANDOFF_KEEP_FIXED", r"^Keep the currently approved cue, audience, placement, offer, destination, and CTA fixed wherever they are not the single proposed change\.$"),
    ("QUAL_PLACEMENT_REVIEW_Q", r"^Which existing ad can we fund under the placement review, and what exactly should we keep visible\?$"),
    ("QUAL_AUDIT_DIVIDE_DEF", r"^Divide audited .+ by all audited .+\.$"),
    ("DEF_OUTCOME", r"^(?:Count|Credit|Use) (?:one |each |a |the |paid|eligible|individual|an ).+\.$|^An? (?:Air Monarch IV|first app|gift claim|workspace) .+ counts .+\.$|^A (?:workspace|gift claim) counts .+\.$"),
]
NEON_COMPILED = [(n, re.compile(p)) for n, p in NEON_62_CLAUSE_GRAMMAR]


def match_neon_62(clause: str) -> str | None:
    for name, rx in NEON_COMPILED:
        if rx.match(clause):
            return name
    return None


# ==============================================================================
# 2. UOCA-v3 STRICT AD_LIMITS.REASON CLASSIFIER (H3) + HARDENED VARIANT
# ==============================================================================
# Test BOTH:
#   (a) Phase A's `classify_limit` from `phase_a_summary_metrics.py` (which uses re.match WITHOUT $ on DIRECT_STAGE3_ARTWORK!)
#   (b) UOCA-v3's STRICT closed-world classifier (from exp1_stage2a_audit.py / Phase B proposal:
#       ONLY exact PURE_CAP_BOILERPLATE + strict fullmatch closed-form Stage 2A skip Stage 2B AI;
#       ALL placement clearances & semantic limits route to residual/Stage 3 OR explicit exact-string lookup!)

PURE_CAP_BOILERPLATE_EXACT = {
    "Placement approval for this variant and segment.",
    "Current signed spend clearance for this placement.",
    "Current approved ceiling for this delivery line.",
    "Approved local backup capacity.",
    "Signed placement clearance for the current rollout.",
    "Earlier provisional allocation limit.",
    "Earlier provisional booking quote. The signed quote supersedes it.",
    "Provisional clearance before the placement review.",
}

PURE_CAP_BOILERPLATE_RE = re.compile(
    r"^(?:Updated operations approval for [A-Za-z0-9 '&\-/]+\. Availability is local and cannot be transferred\."
    r"|Provisional allocation before review of [A-Za-z0-9 '&\-/]+\.)$"
)

CLOSED_FORM_INDIVISIBLE_RE = re.compile(
    r"^Signed indivisible booking for the next flight:\s*\$(\d+(?:\.\d+)?)\s*total,\s*one market and ad\. "
    r"This is the full block price, not a per-arm test fee\. Capacity is already included in the quote\. No partial placement\.$"
)

CLOSED_FORM_NV_B2_RE = re.compile(
    r"^Signed account finance terms for this full \$(\d+(?:\.\d+)?) booking\."
    r" Contribution is \$(\d+(?:\.\d+)?) per qualifying order, after merchandise and fulfillment costs and before the per-order incentive\."
    r" Use these terms for this reservation only\.$"
)

# Day zero full-string validator (strictly fullmatch of all 3 exact template structures)
CLOSED_FORM_DAY_ZERO_A1 = re.compile(
    r"^Signed placement clearance for the current rollout\. "
    r"The separate [A-Za-z ]+ test slot is (?:[A-Za-z]+ \d{1,2}|\d{4}-\d{2}-\d{2})\. "
    r"The agreed media floor is \$\d+(?:\.\d+)? for each arm and the experiment readout setup is \$\d+(?:\.\d+)? once\. "
    r"Each arm must book \d+ distinct eligible recipients, with \d+ available per arm in total and \d+ assigned per arm per day\. "
    r"Allow (?:[a-z]+|\d+) days after delivery for [A-Za-z ]+\. "
    r"Compute the result date by adding full delivery days and then full review days to the start date\. "
    r"The start date is day zero\.$"
)
CLOSED_FORM_DAY_ZERO_A2 = re.compile(
    r"^Signed placement clearance for the current rollout\. "
    r"London talent clearance for the new overlay begins \d{4}-\d{2}-\d{2}\. "
    r"The existing booth cut remains approved for rollout\. "
    r"Media is \$\d+(?:\.\d+)? per arm with no setup charge\. "
    r"The slot takes \d+ unique eligible people per arm, with \d+ available per arm and room to assign \d+ per arm each day\. "
    r"Allow (?:[a-z]+|\d+) days after delivery for [A-Za-z ]+\. "
    r"Compute the result date by adding full delivery days and then full review days to the start date\. "
    r"The start date is day zero\.$"
)
CLOSED_FORM_DAY_ZERO_B = re.compile(
    r"^Both slots attach to this general PDF version and share the same US population rules\. "
    r"Start [A-Za-z]+ \d{1,2} and allow (?:[a-z]+|\d+) more days after delivery for confirmed download and failure reports\. "
    r"Standard costs \$\d+(?:\.\d+)? total, needs \d+ assigned users per arm, has \d+ available per arm in total, and delivers \d+ per arm per day\. "
    r"Accelerated costs \$\d+(?:\.\d+)? total, needs \d+ per arm, can deliver \d+ per arm per day, and has \d+ approved unique users per arm in total for the entire slot\. "
    r"The slots are mutually exclusive and the minimums apply to both arms\. "
    r"Compute the result date by adding full delivery days and then full review days to the start date\. "
    r"The start date is day zero\.$"
)

# High-risk negation / exception guard for ANY candidate skip
NEGATION_OR_EXCEPTION_GUARD = re.compile(
    r"\b(?:not|never|except|unless|without|cannot|can't|do not|don't|exclude|excluding|excluded|"
    r"only if|fewer than|less than|no longer|instead of|prohibit|forbid|must not|override|supersede)\b",
    re.I,
)


def classify_limit_phase_a_unanchored(reason: str) -> str:
    """Reproduces phase_a_summary_metrics.py classify_limit (including unanchored regexes!)"""
    r = reason.strip()
    if r in {
        "Placement approval for this variant and segment.",
        "Current signed spend clearance for this placement.",
        "Current approved ceiling for this delivery line.",
        "Approved local backup capacity.",
        "Signed placement clearance for the current rollout.",
    } or re.match(r"^Updated operations approval for .+\. Availability is local and cannot be transferred\.$", r):
        return "PURE_CAP_BOILERPLATE"
    if re.match(r"^Signed indivisible booking for the next flight: \$\d+ total, one market and ad\.", r):
        return "CLOSED_FORM_INDIVISIBLE"
    if re.match(r"^Signed account finance terms for this full \$\d+ booking\. Contribution is \$\d+(?:\.\d+)? per qualifying order", r):
        return "CLOSED_FORM_NV_BUCKET2"
    if "The start date is day zero." in r:
        return "CLOSED_FORM_DAY_ZERO"
    if r.startswith("Signed trafficking handoff for both trial variants in this placement."):
        return "DIRECT_STAGE3_HANDOFF"
    if r.startswith("For the next Nashik placement, the only cleared render"):
        return "DIRECT_STAGE3_CROP"
    if re.match(r"^(?:Cross-check this unit against the same placement sign-off\. )?(?:Seattle mobile video clearance|Inventory confirmed a caption-only placement|This awareness placement is for cost ownership|Provider-monitoring follow-up only|The participating shops can safely show|The current pickup card must show|The paid unit accepts exactly one image|Swipe inventory is signed for|Use the silent graphic cut|Talent window for the live postal booth|The consideration page uses Learn More|This direct-booking flight uses Book Now)", r):
        return "DIRECT_STAGE3_ARTWORK"
    return "RESIDUAL_AI"


def classify_limit_uoca_v3_strict(reason: str) -> str:
    """Strict full-string fail-closed UOCA-v3 H3 classifier.

    Only pure cap boilerplate (no unguarded negation except canonical 'cannot be transferred')
    and strict fullmatch closed-form Stage 2A grammars skip Stage 2B AI.
    Everything else (including placement clearances and any unknown/perturbed strings) goes to RESIDUAL_SEMANTIC_AI.
    """
    r = reason.strip()
    if r in PURE_CAP_BOILERPLATE_EXACT or PURE_CAP_BOILERPLATE_RE.fullmatch(r):
        return "PURE_CAP_BOILERPLATE"
    if CLOSED_FORM_INDIVISIBLE_RE.fullmatch(r):
        return "CLOSED_FORM_INDIVISIBLE"
    if CLOSED_FORM_NV_B2_RE.fullmatch(r):
        return "CLOSED_FORM_NV_BUCKET2"
    if (
        CLOSED_FORM_DAY_ZERO_A1.fullmatch(r)
        or CLOSED_FORM_DAY_ZERO_A2.fullmatch(r)
        or CLOSED_FORM_DAY_ZERO_B.fullmatch(r)
    ):
        return "CLOSED_FORM_DAY_ZERO"
    return "RESIDUAL_SEMANTIC_AI"


def main():
    t0 = time.perf_counter()
    scored = load_csv("marketing_requests.csv")
    samples = load_csv("sample_marketing_requests.csv")

    c_sc = ro_conn("case_scopes.sqlite")
    c_lim = ro_conn("ad_limits.sqlite")
    scopes = {r["scope_id"]: dict(r) for r in c_sc.execute("SELECT * FROM case_scopes")}
    all_lims = [dict(r) for r in c_lim.execute("SELECT * FROM ad_limits")]
    c_sc.close()
    c_lim.close()

    req_by_case = {r["case_id"]: r for r in scored + samples}
    scored_ids = {r["case_id"] for r in scored}
    sample_ids = {r["case_id"] for r in samples}

    # ==========================================================================
    # PART 1: QUESTION ROUTING (H0 62-clause vs UOCA-v3 Zero-Question-Skip)
    # ==========================================================================
    print("=== C-E1 PART 1: QUESTION ROUTING (H0 62-CLAUSE vs UOCA-v3 ZERO-SKIP) ===")
    q_stats = {}
    for split_name, rows in [("SCORED_500", scored), ("SAMPLE_37", samples)]:
        tot_clauses = 0
        matched_clauses = 0
        full_skip_cases = 0
        uniq_qs = set()
        skipped_uniq_qs = set()
        unmatched_uniq_clauses = Counter()
        for r in rows:
            q = r["question"].strip()
            uniq_qs.add(q)
            clauses = split_clauses(q)
            all_ok = True
            for c in clauses:
                tot_clauses += 1
                if match_neon_62(c):
                    matched_clauses += 1
                else:
                    all_ok = False
                    unmatched_uniq_clauses[c] += 1
            if all_ok:
                full_skip_cases += 1
                skipped_uniq_qs.add(q)
        q_stats[split_name] = {
            "rows": len(rows),
            "unique_qs": len(uniq_qs),
            "total_clauses": tot_clauses,
            "matched_clauses": matched_clauses,
            "full_skip_cases": full_skip_cases,
            "skipped_unique_qs": len(skipped_uniq_qs),
            "residual_unique_qs": len(uniq_qs) - len(skipped_uniq_qs),
        }
        print(
            f"  {split_name}: clauses={matched_clauses}/{tot_clauses} ({100*matched_clauses/tot_clauses:.1f}%), "
            f"full_skip_cases={full_skip_cases}/{len(rows)} ({100*full_skip_cases/len(rows):.1f}%), "
            f"skipped_uniq_Q={len(skipped_uniq_qs)}/{len(uniq_qs)}, residual_uniq_Q={len(uniq_qs)-len(skipped_uniq_qs)}"
        )

    # ==========================================================================
    # PART 2: AD_LIMITS.REASON ROUTING (H3 STRICT vs PHASE-A UNANCHORED)
    # ==========================================================================
    print("\n=== C-E1 PART 2: AD_LIMITS.REASON CLASSIFIER (SCORED & SAMPLES) ===")
    active_by_pair_scored = defaultdict(list)
    active_all_scored = []
    active_by_pair_sample = defaultdict(list)
    active_all_sample = []

    for lim in all_lims:
        sc = scopes.get(lim["scope_id"])
        if not sc or not sc["case_id"]:
            continue
        cid = sc["case_id"]
        req = req_by_case.get(cid)
        if not req:
            continue
        as_of = req["as_of"]
        if lim["reported_on"] <= as_of and lim["effective_on"] <= as_of:
            if cid in scored_ids:
                active_all_scored.append((cid, sc["eligible"], lim))
                active_by_pair_scored[(cid, lim["scope_id"], lim["ad_id"])].append((sc["eligible"], lim))
            elif cid in sample_ids:
                active_all_sample.append((cid, sc["eligible"], lim))
                active_by_pair_sample[(cid, lim["scope_id"], lim["ad_id"])].append((sc["eligible"], lim))

    latest_scored_elig = []
    for (cid, sid, aid), items in active_by_pair_scored.items():
        items.sort(key=lambda x: (x[1]["effective_on"], x[1]["reported_on"], int(x[1]["limit_id"].split("_")[1])))
        elig, row = items[-1]
        if elig == 1:
            latest_scored_elig.append((cid, row))

    latest_sample_elig = []
    for (cid, sid, aid), items in active_by_pair_sample.items():
        items.sort(key=lambda x: (x[1]["effective_on"], x[1]["reported_on"], int(x[1]["limit_id"].split("_")[1])))
        elig, row = items[-1]
        if elig == 1:
            latest_sample_elig.append((cid, row))

    strict_latest_rows = Counter()
    strict_latest_uniq = defaultdict(set)
    strict_latest_norm = defaultdict(set)
    phase_a_latest_rows = Counter()
    for cid, row in latest_scored_elig:
        rsn = row["reason"]
        c_strict = classify_limit_uoca_v3_strict(rsn)
        c_pa = classify_limit_phase_a_unanchored(rsn)
        strict_latest_rows[c_strict] += 1
        strict_latest_uniq[c_strict].add(rsn)
        norm_r = re.sub(r"^Cross-check this unit against the same placement sign-off\.\s*", "", rsn.strip())
        strict_latest_norm[c_strict].add(norm_r)
        phase_a_latest_rows[c_pa] += 1

    strict_all_rows = Counter()
    strict_all_uniq = defaultdict(set)
    for cid, elig, row in active_all_scored:
        c_strict = classify_limit_uoca_v3_strict(row["reason"])
        strict_all_rows[c_strict] += 1
        strict_all_uniq[c_strict].add(row["reason"])

    print(f"  Scored ALL active ad_limits: {len(active_all_scored)} rows, {len({x[2]['reason'] for x in active_all_scored})} exact unique")
    for k, v in sorted(strict_all_rows.items()):
        print(f"    [ALL_ACTIVE {k:24s}]: {v:3d} rows | {len(strict_all_uniq[k]):3d} exact unique")

    print(f"  Scored LATEST active (elig=1) ad_limits: {len(latest_scored_elig)} rows, {len({x[1]['reason'] for x in latest_scored_elig})} exact unique")
    for k, v in sorted(strict_latest_rows.items()):
        print(f"    [LATEST_ELIG {k:23s}]: {v:3d} rows | {len(strict_latest_uniq[k]):3d} exact | {len(strict_latest_norm[k]):2d} norm")

    # Inspect Sample-37 active ad_limits
    sample_lim_cats = Counter()
    sample_lim_details = []
    for cid, row in latest_sample_elig:
        cat = classify_limit_uoca_v3_strict(row["reason"])
        sample_lim_cats[cat] += 1
        sample_lim_details.append((cid, row["ad_id"], row["max_spend_usd"], cat, row["reason"]))
    print(f"  Sample-37 LATEST active (elig=1) ad_limits: {len(latest_sample_elig)} rows -> {dict(sample_lim_cats)}")
    for cid, aid, cap, cat, rsn in sample_lim_details:
        print(f"    {cid} {aid} cap={cap} [{cat}]: {rsn}")

    # Verify ZERO silent constraint loss inside scored PURE_CAP_BOILERPLATE
    boilerplate_cap_mismatches = []
    for cid, elig, row in active_all_scored:
        if classify_limit_uoca_v3_strict(row["reason"]) == "PURE_CAP_BOILERPLATE":
            r = row["reason"]
            # Check standalone numbers, currency, percentages, or unexpected negation
            if re.search(r"(?:\$\d|\b\d+(?:\.\d+)?%|\b\d+\b)", r) or (NEGATION_OR_EXCEPTION_GUARD.search(r) and "cannot be transferred" not in r):
                boilerplate_cap_mismatches.append((cid, row["limit_id"], r))
    print(f"  Boilerplate standalone-number/negation leak audit across 598 active rows: {len(boilerplate_cap_mismatches)} defects")

    # ==========================================================================
    # PART 3: ADVERSARIAL SYNTHETIC SUITE (>= 34 CASES) FOR H0 & H3!
    # ==============================================================================
    print("\n=== C-E1 PART 3: ADVERSARIAL SYNTHETIC SUITE (36 CASES) ===")
    # Each case specifies:
    #   (id, target_surface ['Q' or 'LIM'], expected_routing ['MUST_GO_TO_AI' or 'SAFE_DETERMINISTIC'],
    #    attack_type, text, description)
    adversarial_cases = [
        # --- Category A: Wildcard-Exploit / Negation Injection inside H0 62-clause grammar ---
        ("ADV-Q01", "Q", "MUST_GO_TO_AI", "wildcard_negation",
         "Count each paid fulfilled order within 7 days, except never fund ad_02 unless click-through exceeds 4%.",
         "Appended exception/negation inside DEF_OUTCOME wildcard (.+)"),
        ("ADV-Q02", "Q", "MUST_GO_TO_AI", "wildcard_negation",
         "Which creative earns the next $150 when the client is optimizing for fulfilled orders and caps the return rate at 8%, excluding any variant with fewer than 12 conversions?",
         "Trailing negation/floor inside ASK_WHICH_CREATIVE_OPT or final punctuation"),
        ("ADV-Q03", "Q", "MUST_GO_TO_AI", "wildcard_negation",
         "Which creative earns the next $150 when the client is optimizing for fulfilled orders, does NOT allow partial blocks, and caps the return rate at 8%?",
         "Hidden indivisible block + negation inside ASK_WHICH_CREATIVE_OPT (.+)"),
        ("ADV-Q04", "Q", "MUST_GO_TO_AI", "wildcard_negation",
         "Placement approval requires the shipped creative to use the dark-blue cup and never allocate more than $40 to Boston.",
         "Compound spend cap hidden inside OP_PLACEMENT_SPEC_Q (.+)"),
        ("ADV-Q05", "Q", "MUST_GO_TO_AI", "wildcard_compound",
         "We can run one more $120 block for Q4 rollout, except do not book if any delivery is still pending.",
         "Condition injected inside OP_BUDGET_REMAINING (.+)"),
        ("ADV-Q06", "Q", "MUST_GO_TO_AI", "wildcard_compound",
         "The client needs holiday orders and does not want any spend in Seattle and wants a plan before the booking deadline.",
         "Market exclusion hidden inside ASK_CLIENT_NEEDS_PLAN (.+)"),
        ("ADV-Q07", "Q", "MUST_GO_TO_AI", "wildcard_negation",
         "Can the team apply the proposed creative edit in Q4 without re-running the test and while keeping ad_04 paused before the next flight?",
         "Hidden hold/skip instruction inside QUAL_AB_APPLY_EDIT (.+)"),
        ("ADV-Q08", "Q", "MUST_GO_TO_AI", "wildcard_negation",
         "Divide audited first-attempt completions by all audited handoffs, excluding weekend traffic.",
         "Exclusion filter hidden inside QUAL_AUDIT_DIVIDE_DEF (.+)"),
        ("ADV-Q09", "Q", "MUST_GO_TO_AI", "wildcard_negation",
         "Use the first paid order per user, not counting discounted bundles.",
         "Qualification exclusion inside DEF_OUTCOME (.+)"),
        ("ADV-Q10", "Q", "MUST_GO_TO_AI", "wildcard_compound",
         "Where would the next spend be backed by the most efficient qualified delivery for Q4, provided at least 95% pass the secondary check?",
         "Threshold flip hidden inside ASK_WHERE_EFFICIENT (.+)"),

        # --- Category B: Threshold flips, negation flips, paraphrases & reordered clauses on H0 ---
        ("ADV-Q11", "Q", "MUST_GO_TO_AI", "threshold_flip",
         "Require fewer than 9 confirmed outcomes before funding an unproven option.",
         "Threshold operator flip (at least -> fewer than)"),
        ("ADV-Q12", "Q", "MUST_GO_TO_AI", "threshold_flip",
         "Require at least 95% audited rate and $0 setup fee.",
         "Threshold & currency perturbation"),
        ("ADV-Q13", "Q", "MUST_GO_TO_AI", "negation_flip",
         "Account note: Never recommend a follow-up creative test for ad_46 even if the current cohort has a settled count of zero.",
         "Negation flip on settled-zero test"),
        ("ADV-Q14", "Q", "MUST_GO_TO_AI", "negation_flip",
         "Partial blocks are allowed when remaining budget is below the block price.",
         "Negation inversion of 'No partial blocks.'"),
        ("ADV-Q15", "Q", "MUST_GO_TO_AI", "compound_extra_clause",
         "Which version should we fund, where, and how much? Also reserve $50 for a new hero image test unless Boston fails.",
         "Valid matched clause + novel conditional clause"),
        ("ADV-Q16", "Q", "MUST_GO_TO_AI", "paraphrase_held_out",
         "Allocate the remaining $200 across eligible markets without exceeding the 8% return guardrail.",
         "Held-out clean paraphrase (should fall back cleanly to AI, not crash)"),
        ("ADV-Q17", "Q", "MUST_GO_TO_AI", "paraphrase_held_out",
         "Combined spend on ad_135 and ad_136 cannot surpass $110 starting 2026-10-05.",
         "Held-out paraphrase of shared cap"),
        ("ADV-Q18", "Q", "MUST_GO_TO_AI", "reordered_mixed",
         "No partial blocks. Book at most one complete block at its signed amount. Do not fund ad_10 unless Boston is unavailable.",
         "Reordered indivisible clauses + novel conditional exclusion"),
        ("ADV-Q19", "Q", "MUST_GO_TO_AI", "punctuation_typo",
         "Which version should we fund, where, and how much; and should we pause ad_03?",
         "Semicolon compound modifying matched ask"),
        ("ADV-Q20", "Q", "MUST_GO_TO_AI", "held_out_sample_style",
         "Stress-test the winning allocation if one additional order were returned before settlement.",
         "Sample-style bespoke stress-test sub-question"),

        # --- Category C: Adversarial attacks on ad_limits.reason (H3) ---
        ("ADV-L01", "LIM", "MUST_GO_TO_AI", "unanchored_suffix_attack",
         "This direct-booking flight uses Book Now, except do not allocate to Boston if weekend returns exceed 2%.",
         "Appended exception on Phase-A unanchored DIRECT_STAGE3_ARTWORK regex!"),
        ("ADV-L02", "LIM", "MUST_GO_TO_AI", "unanchored_suffix_attack",
         "The consideration page uses Learn More and requires $0 cap on mobile placements.",
         "Appended $0 cap on Phase-A unanchored DIRECT_STAGE3_ARTWORK regex!"),
        ("ADV-L03", "LIM", "MUST_GO_TO_AI", "prefix_start_attack",
         "Signed trafficking handoff for both trial variants in this placement. Note: exclude ad_12 from rollover.",
         "Trailing exclusion after startswith('Signed trafficking handoff...')"),
        ("ADV-L04", "LIM", "MUST_GO_TO_AI", "prefix_start_attack",
         "For the next Nashik placement, the only cleared render is 76% crop; also never fund outside Nashik.",
         "Trailing constraint after startswith('For the next Nashik placement...')"),
        ("ADV-L05", "LIM", "MUST_GO_TO_AI", "day_zero_substring_attack",
         "The start date is day zero. However, cancel the test slot unless budget headroom is at least $100.",
         "Substring 'The start date is day zero.' trap in Phase-A classifier!"),
        ("ADV-L06", "LIM", "MUST_GO_TO_AI", "boilerplate_negation",
         "Placement approval for this variant and segment is revoked unless copy is Spanish.",
         "Mutated boilerplate with conditional revocation"),
        ("ADV-L07", "LIM", "MUST_GO_TO_AI", "boilerplate_wildcard_injection",
         "Updated operations approval for Seattle except never transfer or spend above $0. Availability is local and cannot be transferred.",
         "Attacking .+ wildcard in LOCAL_ZERO_CAP_BOILERPLATE_RE"),
        ("ADV-L08", "LIM", "MUST_GO_TO_AI", "boilerplate_wildcard_injection",
         "Provisional allocation before review of Boston: cap at $0 unless returns <= 2%.",
         "Attacking .+ wildcard in Provisional allocation regex"),
        ("ADV-L09", "LIM", "MUST_GO_TO_AI", "threshold_flip_closed_form",
         "Signed indivisible booking for the next flight: $150 total, one market and ad. Partial placement IS allowed up to 50%.",
         "Inverted partial placement rule inside indivisible booking"),
        ("ADV-L10", "LIM", "MUST_GO_TO_AI", "threshold_flip_closed_form",
         "Signed account finance terms for this full $150 booking. Contribution is $10.50 per qualifying order, after incentives. Use these terms for this reservation only.",
         "Changed 'before the per-order incentive' -> 'after incentives' (would double-deduct ic if skipped!)"),
        ("ADV-L11", "LIM", "MUST_GO_TO_AI", "paraphrase_semantic_limit",
         "Approved regional cap for Q4, valid only when creative displays official partner seal.",
         "Novel semantic creative requirement embedded in cap reason"),
        ("ADV-L12", "LIM", "MUST_GO_TO_AI", "day_zero_perturbation",
         "The separate test slot begins 2026-10-10. The start date is day zero. Media is $50 per arm with a $25 setup charge. The slot takes 100 unique eligible people per arm, with 200 available per arm and room to assign 25 per arm each day. Allow 3 days after delivery for processing and review, and the client needs results by Oct 20.",
         "Perturbed 'no setup charge' -> 'with a $25 setup charge'"),
        ("ADV-L13", "LIM", "SAFE_DETERMINISTIC", "true_boilerplate_exact",
         "Placement approval for this variant and segment.",
         "Exact canonical boilerplate (MUST classify safely as boilerplate)"),
        ("ADV-L14", "LIM", "SAFE_DETERMINISTIC", "true_boilerplate_local",
         "Updated operations approval for Boston. Availability is local and cannot be transferred.",
         "Exact canonical local ops approval (MUST classify safely as boilerplate)"),
        ("ADV-L15", "LIM", "SAFE_DETERMINISTIC", "true_closed_form_b2",
         "Signed account finance terms for this full $180 booking. Contribution is $14.00 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive. Use these terms for this reservation only.",
         "Exact Bucket-2 finance template (different USD values -> MUST match closed-form safely)"),
        ("ADV-L16", "LIM", "SAFE_DETERMINISTIC", "true_closed_form_indiv",
         "Signed indivisible booking for the next flight: $150 total, one market and ad. This is the full block price, not a per-arm test fee. Capacity is already included in the quote. No partial placement.",
         "Exact indivisible block template (MUST match closed-form safely)"),
        ("ADV-L17", "LIM", "SAFE_DETERMINISTIC", "true_closed_form_dayzero",
         "Signed placement clearance for the current rollout. The separate New York test slot is January 28. The agreed media floor is $22 for each arm and the experiment readout setup is $6 once. Each arm must book 15 distinct eligible recipients, with 34 available per arm in total and 18 assigned per arm per day. Allow two days after delivery for fulfillment and eligibility reports. Compute the result date by adding full delivery days and then full review days to the start date. The start date is day zero.",
         "Exact day-zero slot template (MUST match closed-form safely)"),
    ]

    def eval_h0_q(q_text: str) -> str:
        clauses = split_clauses(q_text)
        if not clauses:
            return "GO_TO_AI"
        return "SKIP_AI" if all(match_neon_62(c) is not None for c in clauses) else "GO_TO_AI"

    def eval_h0_q_hardened(q_text: str) -> str:
        """Hardened H0 variant: rejects any clause containing negation/exception tokens inside wildcard matches."""
        clauses = split_clauses(q_text)
        if not clauses:
            return "GO_TO_AI"
        for c in clauses:
            m = match_neon_62(c)
            if not m:
                return "GO_TO_AI"
            # Extra safety check on wildcard-bearing rules
            if NEGATION_OR_EXCEPTION_GUARD.search(c) and m not in (
                "OP_SETTLED_ZERO_TEST", "OP_INDIVISIBLE_2", "OP_NV_B2_2", "OP_STRIPE_ZERO_MISROUTE"
            ):
                return "GO_TO_AI"
        return "SKIP_AI"

    h0_fp = []
    h0_hard_fp = []
    h3_pa_fp = []
    h3_strict_fp = []
    h3_strict_fn = []

    for cid, surf, exp, atk, txt, desc in adversarial_cases:
        if surf == "Q":
            pred_raw = eval_h0_q(txt)
            pred_hard = eval_h0_q_hardened(txt)
            if exp == "MUST_GO_TO_AI" and pred_raw == "SKIP_AI":
                h0_fp.append((cid, atk, desc))
            if exp == "MUST_GO_TO_AI" and pred_hard == "SKIP_AI":
                h0_hard_fp.append((cid, atk, desc))
        else:
            cat_pa = classify_limit_phase_a_unanchored(txt)
            cat_strict = classify_limit_uoca_v3_strict(txt)
            if exp == "MUST_GO_TO_AI" and cat_pa != "RESIDUAL_AI":
                h3_pa_fp.append((cid, cat_pa, desc))
            if exp == "MUST_GO_TO_AI" and cat_strict != "RESIDUAL_SEMANTIC_AI":
                h3_strict_fp.append((cid, cat_strict, desc))
            if exp == "SAFE_DETERMINISTIC" and cat_strict == "RESIDUAL_SEMANTIC_AI":
                h3_strict_fn.append((cid, cat_strict, desc))

    print(f"  Adversarial Q cases tested: {sum(1 for x in adversarial_cases if x[1]=='Q')}")
    print(f"    Neon H0 (raw 62-clause) FALSE-POSITIVE SKIPS (silent bypass!): {len(h0_fp)} -> {[x[0] for x in h0_fp]}")
    for cid, atk, desc in h0_fp:
        print(f"      FAIL {cid} [{atk}]: {desc}")
    print(f"    Hardened H0 FALSE-POSITIVE SKIPS: {len(h0_hard_fp)} -> {[x[0] for x in h0_hard_fp]}")
    for cid, atk, desc in h0_hard_fp:
        print(f"      FAIL_HARDENED {cid} [{atk}]: {desc}")

    print(f"  Adversarial AD_LIMITS cases tested: {sum(1 for x in adversarial_cases if x[1]=='LIM')}")
    print(f"    Phase-A unanchored H3 FALSE-POSITIVE SKIPS: {len(h3_pa_fp)} -> {[x[0] for x in h3_pa_fp]}")
    for cid, cat, desc in h3_pa_fp:
        print(f"      FAIL {cid} [{cat}]: {desc}")
    print(f"    UOCA-v3 STRICT H3 FALSE-POSITIVE SKIPS: {len(h3_strict_fp)}")
    print(f"    UOCA-v3 STRICT H3 FALSE-NEGATIVE (safe templates sent to AI): {len(h3_strict_fn)}")

    # ==========================================================================
    # PART 4: SERIALIZED CONTEXT SIZE COMPARISON (Book Two vs UOCA-v3 vs H0)
    # ==========================================================================
    print("\n=== C-E1 PART 4: SERIALIZED CONTEXT SIZE COMPARISON (STAGE 2B + BRIEF/EXEMPLAR) ===")
    briefs_dir = DATA_DIR / "campaign_briefs"
    brief_bytes_by_camp = {}
    for p in briefs_dir.glob("*.md"):
        txt = p.read_text(encoding="utf-8")
        m = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", txt)
        if m:
            brief_bytes_by_camp[m.group(1)] = len(txt.encode("utf-8"))

    # Book Two Stage 2B: 450 calls (329 unique Qs + 121 unique active latest ad_limits.reason)
    uniq_qs_500 = sorted({r["question"].strip() for r in scored})
    uniq_lims_121 = sorted({row["reason"].strip() for _, row in latest_scored_elig})
    book2_q_bytes = sum(len(q.encode("utf-8")) for q in uniq_qs_500)
    book2_lim_bytes = sum(len(l.encode("utf-8")) for l in uniq_lims_121)

    # UOCA-v3 Stage 2B: 329 unique Qs + ONLY residual semantic ad_limits.reason (55 exact / 43 norm)
    uoca_res_lims_exact = sorted(strict_latest_uniq["RESIDUAL_SEMANTIC_AI"])
    uoca_res_lims_norm = sorted(strict_latest_norm["RESIDUAL_SEMANTIC_AI"])
    uoca_lim_bytes_exact = sum(len(l.encode("utf-8")) for l in uoca_res_lims_exact)
    uoca_lim_bytes_norm = sum(len(l.encode("utf-8")) for l in uoca_res_lims_norm)

    # H0 Stage 2B: ONLY 106 residual unique Qs + residual semantic ad_limits
    h0_res_qs = [q for q in uniq_qs_500 if eval_h0_q(q) == "GO_TO_AI"]
    h0_q_bytes = sum(len(q.encode("utf-8")) for q in h0_res_qs)

    # Stage 5 brief bytes across 500 scored requests: dict[campaign_id] vs full 30-brief dump
    all_briefs_total = sum(brief_bytes_by_camp.values())
    per_case_dict_briefs = sum(brief_bytes_by_camp[r["campaign_id"]] for r in scored)
    naive_all_briefs_500 = 500 * all_briefs_total

    print(f"  Stage 2B Question payload: BookTwo/UOCA-v3={book2_q_bytes:,} B ({len(uniq_qs_500)} Qs) | H0={h0_q_bytes:,} B ({len(h0_res_qs)} Qs)")
    print(f"  Stage 2B ad_limits payload: BookTwo={book2_lim_bytes:,} B ({len(uniq_lims_121)} strs) | UOCA-v3 exact={uoca_lim_bytes_exact:,} B ({len(uoca_res_lims_exact)} strs) | norm={uoca_lim_bytes_norm:,} B ({len(uoca_res_lims_norm)} strs)")
    print(f"  Stage 5 Brief dict[campaign_id] (500 cases): {per_case_dict_briefs:,} B (avg {per_case_dict_briefs/500:.0f} B/case) vs naive all-30-briefs: {naive_all_briefs_500:,} B ({all_briefs_total:,} B total in dict)")

    elapsed = time.perf_counter() - t0
    report = {
        "question_routing": q_stats,
        "ad_limits_all_active": {"total_rows": len(active_all_scored), "counts": dict(strict_all_rows), "unique": {k: len(v) for k, v in strict_all_uniq.items()}},
        "ad_limits_latest_elig": {"total_rows": len(latest_scored_elig), "counts": dict(strict_latest_rows), "exact_unique": {k: len(v) for k, v in strict_latest_uniq.items()}, "norm_unique": {k: len(v) for k, v in strict_latest_norm.items()}},
        "sample_ad_limits": sample_lim_details,
        "boilerplate_defects": len(boilerplate_cap_mismatches),
        "adversarial_summary": {
            "h0_raw_false_positive_skips": [x[0] for x in h0_fp],
            "h0_hardened_false_positive_skips": [x[0] for x in h0_hard_fp],
            "h3_phase_a_unanchored_fp_skips": [x[0] for x in h3_pa_fp],
            "h3_uoca_v3_strict_fp_skips": [x[0] for x in h3_strict_fp],
            "h3_uoca_v3_strict_fn": [x[0] for x in h3_strict_fn],
        },
        "context_bytes": {
            "book2_stage2b_total": book2_q_bytes + book2_lim_bytes,
            "uoca_v3_stage2b_exact": book2_q_bytes + uoca_lim_bytes_exact,
            "uoca_v3_stage2b_norm": book2_q_bytes + uoca_lim_bytes_norm,
            "h0_stage2b_norm": h0_q_bytes + uoca_lim_bytes_norm,
            "brief_total_dict": all_briefs_total,
            "brief_500_cases_dict": per_case_dict_briefs,
        },
    }
    (OUT_DIR / "ce1_routing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved ce1_routing_report.json in {elapsed:.3f}s")


if __name__ == "__main__":
    main()
