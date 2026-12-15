"""Phase C Eval C-E3: Deterministic A/B Builder (H4), Stage 5 Partition & Composable F22 (H5),
and derived_figures Numeric Guard (H7).

Tests:
1. H4: Deterministic comparisons_json[status="analyzed"] builder on all 96 scored + 2 sample ab_tests.
   - Compares directly against sample_output.csv (case_01, case_32).
   - Verifies pooling (10 clean), contamination (4 inelig), confounding (copy+cta / cta+media / flavor+comp),
     pending (11+), and hunts for counterexamples where ab_tests alone lacks media/visual diff detail.
2. H5: Audits all 252 deterministic Stage 5 candidate cases (Group A + C1..C5 + F09_pending) for hidden
   qualitative sub-questions, and audits all 62 F22 cases for composable rationale feasibility.
3. H7: Runs strict numeric guard against ALL 37 official worked sample_output.csv rows (rationale +
   comparisons_json + creative_recommendations_json) BEFORE vs AFTER derived_figures, listing every unmatched token.
"""

import csv
import datetime as dt
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

GATE_E_DIR = Path(r"C:\Users\navee\.gemini\antigravity\brain\4eb8b5bf-68d6-414b-895c-2e52c0e968d3\scratch\gate_e")
sys.path.insert(0, str(GATE_E_DIR))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from exp1_stage2a_audit import parse_stage2a, zero_res_q_cases
    from exp2_stage1_stage4 import load_db_tables, assemble_case_context, outcome_tier
    from exp5_delta_regression import pool_deliveries_by_ad_scope, solve_case_updated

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


# ==============================================================================
# H4: DETERMINISTIC ANALYZED A/B BUILDER
# ==============================================================================
def extract_ab_varied_and_confounds(rows: list[dict], ads_by_id: dict, deliv_by_id: dict, vids_by_deliv: dict, as_of: str) -> dict:
    """Deterministically inspect varied elements across arms from ab_tests + ads + video_segment_metrics."""
    arms = defaultdict(list)
    for r in rows:
        arms[r["arm_id"]].append(r)
    arm_ids = sorted(arms.keys())
    ce_texts = " ".join(r["changed_element"] for r in rows)
    ce_low = ce_texts.lower()

    # Check structured fields of ads in arm_01 vs arm_02
    arm_ads = {aid: [ads_by_id[deliv_by_id[r["delivery_id"]]["ad_id"]] for r in arows] for aid, arows in arms.items()}
    a1_ad = arm_ads[arm_ids[0]][0]
    a2_ad = arm_ads[arm_ids[1]][0]

    copy_changed = (a1_ad["ad_copy"] or "").strip() != (a2_ad["ad_copy"] or "").strip()
    cta_changed = (a1_ad["cta"] or "").strip() != (a2_ad["cta"] or "").strip()
    media_changed = (a1_ad["media_path"] or "").strip() != (a2_ad["media_path"] or "").strip()

    # Video segment windows per arm
    def arm_vwin(arows):
        wins = set()
        for r in arows:
            vs = [v for v in vids_by_deliv.get(r["delivery_id"], []) if v["reported_on"] <= as_of]
            if vs:
                wins.add((min(v["segment_start_ms"] for v in vs), max(v["segment_end_ms"] for v in vs)))
        return sorted(wins)

    w1 = arm_vwin(arms[arm_ids[0]])
    w2 = arm_vwin(arms[arm_ids[1]])
    vwin_changed = bool(w1 and w2 and w1 != w2)

    varied = []
    # Explicit changed_element signals
    if "attachment changed from video to text only" in ce_low:
        varied.append("video attached versus text only")
    if "product image changed in both cup composition and featured flavor" in ce_low:
        varied.extend(["flavor", "composition"])
    if "added an opening line to the existing ad copy" in ce_low:
        varied.append("opening line of ad copy")
    if "language from english to" in ce_low or "different languages" in ce_low:
        varied.append("ad copy language")
    if "changed the presentation" in ce_low:
        if media_changed:
            varied.append(f"media asset ({a1_ad['media_path']} vs {a2_ad['media_path']})")
        elif vwin_changed:
            varied.append(f"played video segment window ({w1[0][0]}..{w1[0][1]}ms vs {w2[0][0]}..{w2[0][1]}ms)")
        elif not copy_changed and not cta_changed:
            varied.append("presentation (visual/creative asset detail)")
    if "incumbent retains the original first sentence" in ce_low or "the caption adds" in ce_low:
        varied.append("opening sentence of ad copy")
    if cta_changed or "cta difference" in ce_low or "cta changed from" in ce_low:
        c1 = a1_ad["cta"] or "no label"
        c2 = a2_ad["cta"] or "no label"
        varied.append(f"CTA ({c1} vs {c2})")
    if "different advertised pdf edition and destination" in ce_low:
        varied.append("advertised PDF edition and destination")

    # Deduplicate while preserving order
    varied = list(dict.fromkeys(varied))

    # Determine confounding
    confound_reasons = []
    if copy_changed and cta_changed:
        confound_reasons.append("copy+cta")
    if cta_changed and (media_changed or vwin_changed):
        confound_reasons.append("cta+media")
    if "flavor" in varied and "composition" in varied:
        confound_reasons.append("flavor+composition")
    if not varied:
        varied.append(ce_texts[:120])

    # Determine opaque cases where ab_tests changed_element alone doesn't name the exact visual diff
    # (30 F03 presentation-change cases say "The planned comparison changed the presentation..." without describing the visual edit!)
    opaque_presentation_only = "changed the presentation" in ce_low

    return {
        "varied": varied,
        "copy_changed": copy_changed,
        "cta_changed": cta_changed,
        "media_changed": media_changed,
        "vwin_changed": vwin_changed,
        "confounded": bool(confound_reasons),
        "confound_reasons": confound_reasons,
        "opaque_without_visual": opaque_presentation_only,
    }


def extract_held_fixed(rows: list[dict]) -> list[str]:
    """Deterministically parse held_fixed text into clean list of strings."""
    hf_raw = rows[0]["held_fixed"]
    low = hf_raw.lower()
    # Try to parse "Both arms shared X, Y, and Z." or "Design controls and observed settings: X, Y..."
    m = re.search(r"(?:Both arms shared|Design controls and observed settings:)\s*([^.]+)\.", hf_raw)
    if m:
        chunk = m.group(1)
        items = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", chunk) if x.strip()]
        # Clean leading "and "
        cleaned = []
        for it in items:
            it2 = re.sub(r"^and\s+", "", it).strip()
            if it2:
                cleaned.append(it2)
        if cleaned:
            return cleaned
    # Fallback split by comma/period
    parts = [p.strip().rstrip(".") for p in re.split(r"[.;,]", hf_raw) if p.strip()]
    return parts[:8]


def build_analyzed_comparison(comp_id: str, comp_info: dict, req: dict, db: dict, vids_by_deliv: dict) -> dict:
    rows = comp_info["rows"]
    as_of = req["as_of"]
    contaminated = comp_info["contaminated_inelig_scope"]
    arms = defaultdict(list)
    for r in rows:
        arms[r["arm_id"]].append(r)
    arm_ids = sorted(arms.keys())
    assert len(arm_ids) == 2, f"Unexpected arm count for {comp_id}: {arm_ids}"

    # Check multi-delivery assignment_method for contamination or pooling
    am_text = " ".join(r["assignment_method"] for r in rows).lower()
    is_multi_deliv = len(rows) > 2
    pool_eligible = False
    contamination_note = None
    if contaminated:
        if "automatic audience expansion" in am_text:
            contamination_note = "Ineligible refill delivery from general install pool (never used first-install assignment roster)"
        elif "countertop qr" in am_text or "repeat shoppers" in am_text:
            contamination_note = "Supplemental countertop QR refill batch contains repeat shoppers and ineligible scope"
        elif "unlinked roster" in am_text or "returning practice workspaces" in am_text:
            contamination_note = "Retry invitation used unlinked roster of returning workspaces without first-install eligibility"
        elif "legacy crm" in am_text or "household overlap" in am_text:
            contamination_note = "Refill block used legacy CRM household mapping with unresolved household overlap"
        else:
            contamination_note = "Contains ineligible scope delivery; cannot pool across scopes"
    elif is_multi_deliv:
        pool_eligible = True

    # Resolve outcomes & secondary metrics per arm (only eligible deliveries when contaminated, or pooled when clean!)
    from exp2_stage1_stage4 import resolve_outcome, resolve_secondary
    arm_stats = {}
    any_pending = False
    for aid in arm_ids:
        arows = arms[aid]
        # Filter to eligible deliveries for valid decision metrics; track raw vs eligible
        elig_dels = [
            db["deliv_by_id"][r["delivery_id"]]
            for r in arows
            if db["scope_by_id"][db["deliv_by_id"][r["delivery_id"]]["scope_id"]]["eligible"] == 1
        ]
        if not elig_dels:
            elig_dels = [db["deliv_by_id"][r["delivery_id"]] for r in arows]

        # Pool eligible deliveries within arm if pool_eligible (or single delivery)
        total_spend = round(sum(float(d["spend_usd"]) for d in elig_dels), 2)
        outs = [resolve_outcome(db["outs_by_deliv"].get(d["delivery_id"], []), req["success_event"], as_of) for d in elig_dels]
        secs = [resolve_secondary(db["secs_by_deliv"].get(d["delivery_id"], []), req["secondary_metric"], req["secondary_operator"], float(req["secondary_limit_pct"]), as_of) for d in elig_dels]

        if all(o["status"] == "confirmed" for o in outs):
            out_status = "confirmed"
            out_cnt = sum(o["count"] for o in outs)
        elif any(o["status"] == "pending" for o in outs):
            out_status = "pending"
            out_cnt = None
            any_pending = True
        else:
            out_status = "unavailable"
            out_cnt = None

        if all(s["status"] == "confirmed" for s in secs):
            s_num = sum(s["numerator"] for s in secs)
            s_den = sum(s["denominator"] for s in secs)
            s_rate = (s_num / s_den) * 100.0 if s_den else None
            lim_p = float(req["secondary_limit_pct"])
            if s_rate is None:
                sec_status, sec_ok = "unavailable", None
            else:
                sec_status = "confirmed"
                sec_ok = (s_rate <= lim_p + 1e-12) if req["secondary_operator"] == "<=" else (s_rate >= lim_p - 1e-12)
        elif any(s["status"] == "pending" for s in secs):
            sec_status, s_num, s_den, s_rate, sec_ok = "pending", None, None, None, None
            any_pending = True
        else:
            sec_status, s_num, s_den, s_rate, sec_ok = "unavailable", None, None, None, None

        # Also check partial_window caveat on measurement_definition OR question partial cohort
        partial_window = any(
            o["report"] and "partial" in (o["report"]["measurement_definition"] or "").lower()
            for o in outs
        ) or ("unresolved" in req["question"].lower() and "adjudicated" in req["question"].lower())
        cpo = round(total_spend / out_cnt, 2) if (out_status == "confirmed" and out_cnt and out_cnt > 0) else None
        arm_stats[aid] = {
            "deliv_ids": [d["delivery_id"] for d in elig_dels],
            "all_deliv_ids": [r["delivery_id"] for r in arows],
            "spend_usd": total_spend,
            "out_status": out_status,
            "outcomes": out_cnt,
            "cpo": cpo,
            "sec_status": sec_status,
            "sec_num": s_num,
            "sec_den": s_den,
            "sec_rate": round(s_rate, 2) if s_rate is not None else None,
            "sec_ok": sec_ok,
            "partial_window": partial_window,
        }

    vinfo = extract_ab_varied_and_confounds(rows, db["ads_by_id"], db["deliv_by_id"], vids_by_deliv, as_of)
    held_fixed = extract_held_fixed(rows)

    # Compose deterministic finding
    parts = []
    for aid in arm_ids:
        st = arm_stats[aid]
        dlist = "+".join(st["deliv_ids"])
        out_str = f"{st['outcomes']} outcomes (CPO ${st['cpo']:.2f})" if st["cpo"] is not None else (
            f"{st['outcomes']} outcomes" if st["outcomes"] is not None else f"outcomes {st['out_status']}"
        )
        sec_str = f"{st['sec_rate']:.2f}% ({st['sec_num']}/{st['sec_den']}, {'passes' if st['sec_ok'] else 'fails'} {req['secondary_operator']} {req['secondary_limit_pct']}%)" if st["sec_status"] == "confirmed" else f"secondary {st['sec_status']}"
        parts.append(f"{aid} [{dlist}, ${st['spend_usd']:.0f}]: {out_str}; {sec_str}")

    caveats = []
    if contaminated:
        caveats.append(f"CONTAMINATED_INELIG_SCOPE: {contamination_note}; do not pool ineligible refill delivery")
    elif pool_eligible:
        caveats.append("Pooled eligible multi-delivery arm")
    if vinfo["confounded"]:
        caveats.append(f"CONFOUNDED ({', '.join(vinfo['confound_reasons'])}): cannot credit single element alone")
    if any_pending:
        caveats.append("PENDING_RESULT: at least one arm metric is pending at cutoff")
    if any(arm_stats[a]["partial_window"] for a in arm_ids):
        caveats.append("PARTIAL_WINDOW: outcome/secondary observation covers partial cohort")

    # Compute lift when both settled & equal spend
    s1, s2 = arm_stats[arm_ids[0]], arm_stats[arm_ids[1]]
    if s1["outcomes"] and s2["outcomes"] and abs(s1["spend_usd"] - s2["spend_usd"]) < 1e-6:
        hi, lo = max(s1["outcomes"], s2["outcomes"]), min(s1["outcomes"], s2["outcomes"])
        lift_pct = round((hi - lo) / lo * 100.0, 2) if lo > 0 else None
        if lift_pct is not None:
            caveats.append(f"Observed lift={lift_pct:.2f}% at equal ${s1['spend_usd']:.0f} arm spend")

    return {
        "status": "analyzed",
        "comparison_id": comp_id,
        "arms": arm_ids,
        "varied": vinfo["varied"],
        "held_fixed": held_fixed,
        "finding": ". ".join(parts) + (". " + "; ".join(caveats) + "." if caveats else "."),
        "_meta": {
            "arm_stats": arm_stats,
            "contaminated": contaminated,
            "pooled_clean": pool_eligible,
            "confounded": vinfo["confounded"],
            "confound_reasons": vinfo["confound_reasons"],
            "any_pending": any_pending,
            "opaque_without_visual": vinfo["opaque_without_visual"],
        },
    }


# ==============================================================================
# H7: STRICT NUMERIC GUARD (RAW vs DERIVED_FIGURES)
# ==============================================================================
NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])\$?-?\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9_])")
WORD_NUM_MAP = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def extract_numeric_tokens(text: str) -> list[tuple[str, float]]:
    """Extract numeric literals (excluding IDs like ad_12, scope_110, dates 2026-06-07, times 00:03)."""
    # Mask IDs, ISO dates, timestamps, product version strings like Series 12 / Fold8 / 18 Pro / 100% handled carefully
    cleaned = re.sub(r"\b(?:case|ad|scope|delivery|ab-test|arm|ad-limit|outcome-report|secondary-report|video-segment|campaign)_\d+\b", " <ID> ", text)
    cleaned = re.sub(r"\b202\d-\d{2}-\d{2}\b", " <DATE> ", cleaned)
    cleaned = re.sub(r"\b\d{1,2}:\d{2}(?:\.\d+)?\b", " <TIME> ", cleaned)
    # Also mask calendar day numbers right after month names like "Jun 8", "Jan 20", "December 13"
    cleaned = re.sub(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|January|February|March|April|June|July|August|September|October|November|December)\s+\d{1,2}\b", " <MDAY> ", cleaned)
    # Mask model names like "iPhone 18" or "Series 12" or "4-line"
    cleaned = re.sub(r"\b(?:iPhone|Series|Fold)\s*\d+\b", " <MODEL> ", cleaned)
    out = []
    for m in NUM_TOKEN_RE.finditer(cleaned):
        raw = m.group(0)
        val_s = raw.lstrip("$").rstrip("%").replace(",", "")
        try:
            val = float(val_s)
            out.append((raw, val))
        except ValueError:
            pass
    return out


def build_allowed_number_sets(req: dict, ctx: dict, pred: dict, db: dict, vids_by_deliv: dict) -> tuple[set[float], set[float]]:
    """Build (raw_only_nums, raw_plus_derived_nums) for H7 numeric guard evaluation."""
    raw = set()
    # 1. Request fields
    for k in ("budget_usd", "secondary_limit_pct", "outcome_value_usd", "incentive_cost_usd"):
        if req.get(k):
            raw.add(float(req[k]))
    # Numbers directly appearing in the request question & active ad_limits reasons
    for _, v in extract_numeric_tokens(req["question"]):
        raw.add(v)
    for lim in ctx["active_limits"]:
        if lim.get("max_spend_usd") is not None:
            raw.add(float(lim["max_spend_usd"]))
        if lim.get("remaining_capacity") is not None:
            raw.add(float(lim["remaining_capacity"]))
        for _, v in extract_numeric_tokens(lim.get("reason") or ""):
            raw.add(v)

    # 2. Eligible & Ineligible scope raw delivery/outcome/secondary/funnel/video metrics (pre-cutoff)
    as_of = req["as_of"]
    for sc in ctx["elig_scopes"] + ctx["inelig_scopes"]:
        if sc.get("max_spend_usd") is not None:
            raw.add(float(sc["max_spend_usd"]))
        for d in db["delivs_by_scope"].get(sc["scope_id"], []):
            raw.add(float(d["spend_usd"]))
            for o in db["outs_by_deliv"].get(d["delivery_id"], []):
                if o["reported_on"] <= as_of and o["count"] is not None:
                    raw.add(float(o["count"]))
            for s in db["secs_by_deliv"].get(d["delivery_id"], []):
                if s["reported_on"] <= as_of:
                    if s["numerator"] is not None:
                        raw.add(float(s["numerator"]))
                    if s["denominator"] is not None:
                        raw.add(float(s["denominator"]))
                    if s["window_days"] is not None:
                        raw.add(float(s["window_days"]))
            for v in vids_by_deliv.get(d["delivery_id"], []):
                for vk in ("playbacks_at_start", "playbacks_at_end", "cta_clicks", "segment_start_ms", "segment_end_ms"):
                    if v.get(vk) is not None:
                        raw.add(float(v[vk]))

    # 3. Also numbers from any brief for this campaign + peer delivery mentioned in question
    brief_txt = db["briefs"][req["campaign_id"]]["text"]
    for _, v in extract_numeric_tokens(brief_txt):
        raw.add(v)
    for m in re.finditer(r"\b(delivery_\d+)\b", req["question"]):
        did = m.group(1)
        if did in db["deliv_by_id"]:
            raw.add(float(db["deliv_by_id"][did]["spend_usd"]))
            for o in db["outs_by_deliv"].get(did, []):
                if o["count"] is not None:
                    raw.add(float(o["count"]))

    # Now build DERIVED_FIGURES set on top of raw!
    derived = set(raw)
    # A. Allocations & unallocated
    derived.add(float(pred["unallocated_budget_usd"]))
    for a in pred["allocations"]:
        derived.add(float(a["allocation_usd"]))

    # B. Decision metrics & per-delivery derived quantities
    lim_pct = float(req["secondary_limit_pct"])
    ov = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    ic = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else None
    if ov is not None:
        derived.add(round(ov - (ic or 0.0), 2))

    funded_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in pred["allocations"]}
    funded_dms = []
    for dm in pred["decision_metrics"]:
        pv = dm["primary"]["value"]
        sv = dm["secondary"]["value"]
        num = dm["secondary"]["numerator"]
        den = dm["secondary"]["denominator"]
        spend = dm["spend_usd"]
        qout = dm["qualifying_outcomes"]

        if pv is not None:
            derived.add(float(pv))
        if sv is not None:
            derived.add(float(sv))
            # pp cushion / excess
            derived.add(round(abs(lim_pct - sv), 2))
            derived.add(round(100.0 - sv, 2))
        if qout and qout > 0 and spend > 0:
            # Always compute BOTH CPO and per-$100 rate and ROI regardless of primary objective!
            derived.add(round(spend / qout, 2))
            derived.add(round(qout / spend * 100.0, 2))
            if pv is not None:
                derived.add(round(pv / spend, 2))
        if num is not None and den is not None and den > 0:
            # 100 - rate & inverse count (e.g. attendance = den - num)
            derived.add(float(den - num))
            derived.add(round((den - num) / den * 100.0, 2))
            # +1 / -1 stress tests on numerator AND denominator
            for delta in (-1, 1):
                if 0 <= num + delta <= den:
                    derived.add(round((num + delta) / den * 100.0, 2))
                    derived.add(float(num + delta))
                if den + delta > 0:
                    derived.add(round(num / (den + delta) * 100.0, 2))
            # Tolerance count before breaching limit
            if req["secondary_operator"] == "<=":
                max_n = math.floor(lim_pct * den / 100.0)
                derived.add(float(max_n - num))
                derived.add(float(max_n))
            else:
                min_n = math.ceil(lim_pct * den / 100.0)
                derived.add(float(num - min_n))
                derived.add(float(min_n))
        if (dm["ad_variant_id"], dm["scope"]["scope_id"]) in funded_pairs:
            funded_dms.append(dm)

    # C. Also compute CPO / secondary rate for ALL eligible/ineligible raw deliveries (e.g. pending secondary case_04, case_19, case_637!)
    for sc in ctx["elig_scopes"] + ctx["inelig_scopes"]:
        for d in db["delivs_by_scope"].get(sc["scope_id"], []):
            did = d["delivery_id"]
            sp = float(d["spend_usd"])
            for o in db["outs_by_deliv"].get(did, []):
                if o["reported_on"] <= as_of and o["stage"] == "outcome" and o["count"]:
                    derived.add(round(sp / o["count"], 2))
                    derived.add(round(o["count"] / sp * 100.0, 2))
            for s in db["secs_by_deliv"].get(did, []):
                if s["reported_on"] <= as_of and s["numerator"] is not None and s["denominator"]:
                    derived.add(round(s["numerator"] / s["denominator"] * 100.0, 2))

    # D. Cap room per scope (headroom between scope cap and allocated spend)
    alloc_by_scope = defaultdict(int)
    for a in pred["allocations"]:
        alloc_by_scope[a["scope"]["scope_id"]] += a["allocation_usd"]
    for sc in ctx["elig_scopes"]:
        if sc["max_spend_usd"] is not None:
            derived.add(float(int(round(sc["max_spend_usd"])) - alloc_by_scope[sc["scope_id"]]))

    # E. Pooled cross-market totals for funded ads (case_06, case_07!)
    if len(funded_dms) >= 2:
        tot_sp = sum(d["spend_usd"] for d in funded_dms)
        tot_qo = sum(d["qualifying_outcomes"] for d in funded_dms if d["qualifying_outcomes"] is not None)
        derived.add(round(tot_sp, 2))
        derived.add(float(tot_qo))
        if tot_qo > 0:
            derived.add(round(tot_sp / tot_qo, 2))
        if all(d["secondary"]["numerator"] is not None for d in funded_dms):
            tot_n = sum(d["secondary"]["numerator"] for d in funded_dms)
            tot_d = sum(d["secondary"]["denominator"] for d in funded_dms)
            derived.add(float(tot_n))
            derived.add(float(tot_d))
            if tot_d > 0:
                derived.add(round(tot_n / tot_d * 100.0, 2))

    # F. Test feasibility headroom / shortfall (case_636, case_637!)
    if pred.get("test_feasibility"):
        for tf in pred["test_feasibility"]:
            if "estimated_cost_usd" in tf and "available_for_test_usd" in tf:
                c = tf["estimated_cost_usd"]
                av = tf["available_for_test_usd"]
                derived.add(float(c))
                derived.add(float(av))
                derived.add(float(abs(av - c)))

    # G. A/B test lift & equal-spend arm comparisons (case_32!)
    for comp_id, cinfo in ctx["ab_tests"].items():
        built = build_analyzed_comparison(comp_id, cinfo, req, db, vids_by_deliv)
        sts = list(built["_meta"]["arm_stats"].values())
        for st in sts:
            for k in ("spend_usd", "outcomes", "cpo", "sec_rate", "sec_num", "sec_den"):
                if st[k] is not None:
                    derived.add(float(st[k]))
        if len(sts) == 2 and sts[0]["outcomes"] and sts[1]["outcomes"]:
            hi, lo = max(sts[0]["outcomes"], sts[1]["outcomes"]), min(sts[0]["outcomes"], sts[1]["outcomes"])
            if lo > 0:
                derived.add(round((hi - lo) / lo * 100.0, 2))

    # H. video_segment_metrics derived rates & timestamps in seconds (case_34!)
    for d in ctx["deliveries"]:
        for v in vids_by_deliv.get(d["delivery_id"], []):
            p_start = v["playbacks_at_start"] or 0
            if p_start > 0:
                derived.add(round(v["cta_clicks"] / p_start * 100.0, 2))
                derived.add(round(v["playbacks_at_end"] / p_start * 100.0, 2))
            derived.add(round(v["segment_start_ms"] / 1000.0, 1))
            derived.add(round(v["segment_end_ms"] / 1000.0, 1))

    # I. Per-arm test pricing mentioned inline in sample_marketing_requests (case_636/637: "$25 of media per arm" -> $50 total!)
    m_arm = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:of media )?(?:for each|per) arm", req["question"], re.I)
    if m_arm:
        arm_c = float(m_arm.group(1))
        tot_test = 2.0 * arm_c
        derived.add(tot_test)
        derived.add(float(pred["unallocated_budget_usd"]))
        derived.add(abs(float(pred["unallocated_budget_usd"]) - tot_test))

    return raw, derived


def num_in_pool(val: float, pool: set[float], tol: float = 0.021) -> bool:
    return any(abs(val - p) <= tol for p in pool)


def main():
    t0 = time.perf_counter()
    db = load_db_tables()
    scored = load_csv("marketing_requests.csv")
    samples = load_csv("sample_marketing_requests.csv")
    sample_out = {r["case_id"]: r for r in load_csv("sample_output.csv")}

    c_vid = ro_conn("video_segment_metrics.sqlite")
    vids_by_deliv = defaultdict(list)
    for r in c_vid.execute("SELECT * FROM video_segment_metrics"):
        vids_by_deliv[r["delivery_id"]].append(dict(r))
    c_vid.close()

    # ==========================================================================
    # PART 1: H4 DETERMINISTIC ANALYZED A/B BUILDER (96 SCORED + 2 SAMPLES)
    # ==========================================================================
    print("=== C-E3 PART 1: H4 DETERMINISTIC ANALYZED A/B BUILDER (98 COMPARISONS) ===")
    ab_cases_scored = []
    ab_cases_sample = []
    for r in scored + samples:
        ctx = assemble_case_context(r, db)
        if ctx["ab_tests"]:
            for comp_id, cinfo in ctx["ab_tests"].items():
                built = build_analyzed_comparison(comp_id, cinfo, r, db, vids_by_deliv)
                if r["case_id"] in sample_out:
                    ab_cases_sample.append((r, built))
                else:
                    ab_cases_scored.append((r, built))

    print(f"  Evaluated comparisons: scored={len(ab_cases_scored)}, samples={len(ab_cases_sample)}")
    h4_stats = Counter()
    opaque_cases = []
    partial_ab_cases = []
    for r, built in ab_cases_scored:
        m = built["_meta"]
        h4_stats["total"] += 1
        if m["pooled_clean"]: h4_stats["pooled_clean"] += 1
        if m["contaminated"]: h4_stats["contaminated_inelig_scope"] += 1
        if m["confounded"]: h4_stats["confounded"] += 1
        for cr in m["confound_reasons"]: h4_stats[f"confound_{cr}"] += 1
        if m["any_pending"]: h4_stats["pending"] += 1
        if m["opaque_without_visual"]:
            h4_stats["opaque_without_visual"] += 1
            opaque_cases.append((r["case_id"], built["comparison_id"]))
        if any(st["partial_window"] for st in m["arm_stats"].values()):
            partial_ab_cases.append(r["case_id"])

    print(f"  Scored A/B stats: {dict(h4_stats)}")
    print(f"  Opaque presentation-only cases (same copy+media+vwin, needs VisualObservationCard for varied detail!): {len(opaque_cases)} -> {opaque_cases[:8]}")
    print(f"  Partial-window A/B cases: {partial_ab_cases}")

    # Direct comparison against sample_output.csv (case_01, case_32)
    sample_ab_matches = []
    for r, built in ab_cases_sample:
        cid = r["case_id"]
        ora_list = [c for c in json.loads(sample_out[cid]["comparisons_json"]) if c["status"] == "analyzed"]
        assert len(ora_list) == 1
        ora = ora_list[0]
        # Verify numbers present in oracle finding appear in built finding or arm_stats
        ora_nums = [v for _, v in extract_numeric_tokens(ora["finding"])]
        built_nums = {v for _, v in extract_numeric_tokens(built["finding"])} | {float(r["secondary_limit_pct"])}
        missing_nums = [n for n in ora_nums if not num_in_pool(n, built_nums)]
        sample_ab_matches.append({
            "case_id": cid,
            "comp_id_match": built["comparison_id"] == ora["comparison_id"],
            "arms_match": built["arms"] == ora["arms"],
            "varied_pred": built["varied"],
            "varied_oracle": ora["varied"],
            "held_fixed_len": (len(built["held_fixed"]), len(ora["held_fixed"])),
            "missing_oracle_nums": missing_nums,
            "confound_match": built["_meta"]["confounded"] == ("also changed" in ora["finding"].lower() or "both" in ora["finding"].lower()),
        })
        print(f"  Sample {cid} parity: {sample_ab_matches[-1]}")

    # ==========================================================================
    # PART 2: H5 STAGE 5 PARTITION AUDIT (252 DETERMINISTIC vs 62 F22)
    # ==========================================================================
    print("\n=== C-E3 PART 2: H5 STAGE 5 PARTITION & COMPOSABLE F22 AUDIT ===")
    zero_res_ids = {cid for cid, _, _ in zero_res_q_cases}
    part = defaultdict(list)
    f22_subtypes = defaultdict(list)

    for r in scored:
        cid = r["case_id"]
        q = r["question"]
        ql = q.lower()
        ctx = assemble_case_context(r, db)
        cons = parse_stage2a(q, ctx["active_limits"], r["as_of"])

        if cid in zero_res_ids:
            part["A_pure_routine_zero_res"].append(r)
        elif ctx["ab_tests"]:
            if any("signed trafficking handoff" in l["reason"].lower() for l in ctx["active_limits"]):
                part["B_F03_handoff_ab"].append(r)
            elif "nashik receipt pilot" in ql or "storefront image" in ql:
                part["B_F06_amul_ab"].append(r)
            else:
                part["B_F22_standard_ab"].append(r)
                if "unresolved" in ql or "adjudicated" in ql:
                    f22_subtypes["F22_partial_cohort_lang"].append(r)
                elif "spanish" in ql or "telugu" in ql or "language" in ql:
                    f22_subtypes["F22_language_ab"].append(r)
                elif "account team credits a single creative edit" in ql:
                    f22_subtypes["F22_credit_single_edit_repeat"].append(r)
                elif "review the a/b report" in ql:
                    f22_subtypes["F22_review_ab_apply_edit"].append(r)
                elif "use the experiment delivery" in ql or "reconstruct the" in ql or "reconcile the assignment audit" in ql:
                    f22_subtypes["F22_contaminated_or_multideliv_audit"].append(r)
                elif "decide what goes live" in ql or "what the test supports even if" in ql:
                    f22_subtypes["F22_secondary_fail_followup"].append(r)
                elif cid == "case_219":
                    f22_subtypes["F22_case219_seattle_block_audit"].append(r)
                elif cid == "case_355":
                    f22_subtypes["F22_case355_github_reconstruct"].append(r)
                else:
                    f22_subtypes["F22_other"].append(r)
        elif "suggest one idea from the peer creative" in ql:
            part["B_F16_peer_idea"].append(r)
        elif cid == "case_275":
            part["B_F99_new_brief_275"].append(r)
        elif "which existing ad can we fund under the placement review" in ql:
            part["B_F05_placement_review"].append(r)
        elif any(tok in " ".join(l["reason"].lower() for l in ctx["active_limits"]) for tok in ["placement sign-off", "mobile video clearance", "caption-only placement", "cost ownership", "provider-monitoring", "da hong pao with cap only", "both matcha presentations", "paid unit accepts exactly one image", "swipe inventory", "silent graphic cut", "live postal booth", "consideration page uses learn more", "direct-booking flight uses book now"]):
            part["B_F04_artwork_signoff"].append(r)
        elif "only if the current cohort has a settled count of zero" in ql:
            # Split into settled-zero vs pending
            ad_t = cons["settled_zero_ads"][0]
            pooled = pool_deliveries_by_ad_scope(ctx)
            st = [d["outcome"] for d in pooled if d["ad_id"] == ad_t]
            if any(o["status"] == "confirmed" and o["count"] == 0 for o in st):
                part["B_F09_settled_zero_triggers_test"].append(r)
            else:
                part["D_F09_pending_no_test"].append(r)
        elif "a useful comparison requires at least $" in ql or any("day zero" in l["reason"].lower() for l in ctx["active_limits"]) or "draft creative question is" in ql:
            part["B_structured_proposed_test"].append(r)
        elif "reference extract" in ql:
            part["C1_funnel_only_past_extract"].append(r)
        elif "The latest performance deck credits" in q:
            part["C2_deck_attribution"].append(r)
        elif "Explain which breakdown matters" in q:
            part["C3_breakdown_explain"].append(r)
        elif "disagree" in ql:
            part["C4_funnel_vs_outcome_disagree"].append(r)
        else:
            part["C5_numeric_special"].append(r)

    for k, rows in sorted(part.items()):
        print(f"  {k:36s}: {len(rows):3d} cases")

    det_252 = (
        part["A_pure_routine_zero_res"]
        + part["C1_funnel_only_past_extract"]
        + part["C2_deck_attribution"]
        + part["C3_breakdown_explain"]
        + part["C4_funnel_vs_outcome_disagree"]
        + part["C5_numeric_special"]
        + part["D_F09_pending_no_test"]
    )
    print(f"  Total proposed deterministic 252 bucket: {len(det_252)}/500")

    # Hunt for ANY qualitative/creative sub-question counterexamples inside det_252!
    qual_counterexamples = []
    for r in det_252:
        q = r["question"]
        ql = q.lower()
        # Check for unexpected creative/test/why/explain/recommend asks
        hits = re.findall(r"\b(why|explain|creative|edit|propose|recommend|test|brief|peer|compare|disagree|breakdown|credits|benchmark)\b", ql)
        # Inspect unique questions per bucket
        qual_counterexamples.append((r["case_id"], q, hits))

    # Print unique questions in C1..C5 & D_F09 & any A case with qualitative keywords
    print("\n  Auditing EVERY unique question in proposed 252 deterministic cases:")
    for bname in ("A_pure_routine_zero_res", "C1_funnel_only_past_extract", "C2_deck_attribution", "C3_breakdown_explain", "C4_funnel_vs_outcome_disagree", "C5_numeric_special", "D_F09_pending_no_test"):
        uqs = Counter(r["question"] for r in part[bname])
        print(f"    [{bname}: {len(part[bname])} cases, {len(uqs)} unique Qs]")
        for qt, cnt in uqs.most_common(4):
            print(f"      [{cnt:2d}x] {qt[:135]}")

    print("\n  F22_standard_ab (62 cases) subtype breakdown:")
    for stype, rows in sorted(f22_subtypes.items()):
        print(f"    {stype:38s}: {len(rows):2d} cases (ex: {rows[0]['case_id']}: {rows[0]['question'][:110]})")

    # ==========================================================================
    # PART 3: H7 NUMERIC GUARD ON ALL 37 OFFICIAL WORKED SAMPLES
    # ==========================================================================
    print("\n=== C-E3 PART 3: H7 STRICT NUMERIC GUARD ON ALL 37 WORKED SAMPLES ===")
    raw_rejected_cases = []
    derived_rejected_cases = []
    unmatched_raw_tokens = []
    unmatched_derived_tokens = []

    for r in samples:
        cid = r["case_id"]
        ctx = assemble_case_context(r, db)
        cons = parse_stage2a(r["question"], ctx["active_limits"], r["as_of"])
        pred = solve_case_updated(ctx, cons)
        raw_pool, derived_pool = build_allowed_number_sets(r, ctx, pred, db, vids_by_deliv)

        so = sample_out[cid]
        # Check rationale + comparisons_json findings/decision_rule + creative_recommendations_json
        text_blobs = [so["rationale"]]
        for cp in json.loads(so["comparisons_json"]):
            if cp.get("finding"):
                text_blobs.append(cp["finding"])
            if cp.get("decision_rule"):
                text_blobs.append(cp["decision_rule"])
        for cr in json.loads(so["creative_recommendations_json"]):
            if cr.get("proposed_change"):
                text_blobs.append(cr["proposed_change"])

        full_txt = " | ".join(text_blobs)
        toks = extract_numeric_tokens(full_txt)
        miss_raw = [(tok, val) for tok, val in toks if not num_in_pool(val, raw_pool)]
        miss_der = [(tok, val) for tok, val in toks if not num_in_pool(val, derived_pool)]
        if miss_raw:
            raw_rejected_cases.append(cid)
            unmatched_raw_tokens.append((cid, miss_raw, so["rationale"]))
        if miss_der:
            derived_rejected_cases.append(cid)
            unmatched_derived_tokens.append((cid, miss_der, full_txt))

    print(f"  False-positive numeric guard rejections BEFORE derived_figures: {len(raw_rejected_cases)}/37 ({100*len(raw_rejected_cases)/37:.1f}%) -> {raw_rejected_cases}")
    print(f"  False-positive numeric guard rejections AFTER  derived_figures: {len(derived_rejected_cases)}/37 ({100*len(derived_rejected_cases)/37:.1f}%) -> {derived_rejected_cases}")
    for cid, mtoks, txt in unmatched_derived_tokens:
        print(f"    REMAINING UNMATCHED in {cid}: {mtoks} | text={txt[:180]}")

    elapsed = time.perf_counter() - t0
    report = {
        "h4_ab_stats": dict(h4_stats),
        "h4_opaque_without_visual_cases": opaque_cases,
        "h4_partial_window_ab_cases": partial_ab_cases,
        "h4_sample_matches": sample_ab_matches,
        "h5_partition_counts": {k: len(v) for k, v in part.items()},
        "h5_det_252_total": len(det_252),
        "h5_f22_subtypes": {k: len(v) for k, v in f22_subtypes.items()},
        "h7_before_derived_rejections": len(raw_rejected_cases),
        "h7_after_derived_rejections": len(derived_rejected_cases),
        "h7_remaining_unmatched": [(c, m) for c, m, _ in unmatched_derived_tokens],
    }
    (OUT_DIR / "ce3_narration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved ce3_narration_report.json in {elapsed:.3f}s")


if __name__ == "__main__":
    main()
