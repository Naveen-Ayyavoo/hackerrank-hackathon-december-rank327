"""Phase C Eval C-E2: Visual Predicates, VisualObservationCard (H1) & VoI Pruning (H2).

Audits all 85 visual/clearance/peer cases + case_275 + 37 samples:
1. Extracts exact distinct visual predicate taxonomy across all 86 scored cases + visual samples.
2. Compares exact task/VLM counts across all 5 A4 strategies:
   - S1: Rule-coupled per-case VLM (Book Two)
   - S2: Asset-level only (without start_ms, end_ms) -> exact shared-MP4 breakage count
   - S3: Asset-window VisualObservationCard (media_paths, start_ms, end_ms)
   - S4: Asset-window + VoI pruning (H2: skipping $0-cap / secondary-failed / pending ads on non-A/B F04/F05)
   - S5: Deterministic pre-check savings (media_count, CTA, Vietnamese-safe det_lang)
3. Audits H1 omission-bias failure modes across all 33 mirror clearance pairs + F16 + samples.
"""

import csv
import hashlib
import json
import os
import re
import sqlite3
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


def detect_copy_language_vn_safe(copy_text: str) -> str:
    """Vietnamese-safe language detector: refuses to misclassify Vietnamese diacritics as Spanish."""
    if not copy_text:
        return "empty"
    # Telugu Unicode block
    if any("\u0C00" <= ch <= "\u0C7F" for ch in copy_text):
        return "te"
    # Vietnamese-specific characters / diacritics (not in Spanish)
    vn_chars = set("ăâđêôơưĂÂĐÊÔƠƯàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ")
    es_only_chars = set("ñ¿¡")
    # If Vietnamese-distinctive letters (ă, â, đ, ê, ô, ơ, ư or hook/dot-below/tilde vowels) present:
    vn_distinct = set("ăâđêôơưĂÂĐÊÔƠƯảãạằẳẵắặầẩẫấậẻẽẹềểễếệỉĩịỏõọồổỗốộờởỡớợủũụừửữứựỷỹỵ")
    if any(ch in vn_distinct for ch in copy_text):
        return "vi"
    low = " " + re.sub(r"[^\wáéíóúüñ¡¿]+", " ", copy_text.lower()) + " "
    es_words = (" el ", " la ", " los ", " las ", " de ", " del ", " en ", " y ", " con ", " para ", " tu ", " su ", " sin ", " ahora ", " más ", " compra ", " envío ", " gratis ", " solicita ", " aprende ", " reserva ")
    en_words = (" the ", " and ", " with ", " for ", " your ", " our ", " get ", " now ", " learn ", " shop ", " order ", " today ", " book ", " free ", " switch ", " phones ", " keep ")
    es_hits = sum(low.count(w) for w in es_words) + sum(1 for c in copy_text.lower() if c in es_only_chars)
    en_hits = sum(low.count(w) for w in en_words)
    if es_hits >= 2 and es_hits > en_hits:
        return "es"
    if en_hits >= 1 and en_hits > es_hits:
        return "en"
    return "ambiguous"


def main():
    t0 = time.perf_counter()
    scored = load_csv("marketing_requests.csv")
    samples = load_csv("sample_marketing_requests.csv")
    sample_out = {r["case_id"]: r for r in load_csv("sample_output.csv")}
    req_by_case = {r["case_id"]: r for r in scored + samples}

    c_sc = ro_conn("case_scopes.sqlite")
    c_del = ro_conn("delivery_report.sqlite")
    c_ads = ro_conn("ads.sqlite")
    c_lim = ro_conn("ad_limits.sqlite")
    c_ab = ro_conn("ab_tests.sqlite")
    c_out = ro_conn("outcome_reports.sqlite")
    c_sec = ro_conn("secondary_reports.sqlite")
    c_vid = ro_conn("video_segment_metrics.sqlite")

    scopes = {r["scope_id"]: dict(r) for r in c_sc.execute("SELECT * FROM case_scopes")}
    deliveries = {r["delivery_id"]: dict(r) for r in c_del.execute("SELECT * FROM delivery_report")}
    ads = {r["ad_id"]: dict(r) for r in c_ads.execute("SELECT * FROM ads")}
    all_lims = [dict(r) for r in c_lim.execute("SELECT * FROM ad_limits")]
    ab_rows = [dict(r) for r in c_ab.execute("SELECT * FROM ab_tests")]
    out_rows = [dict(r) for r in c_out.execute("SELECT * FROM outcome_reports")]
    sec_rows = [dict(r) for r in c_sec.execute("SELECT * FROM secondary_reports")]
    vid_rows = [dict(r) for r in c_vid.execute("SELECT * FROM video_segment_metrics")]
    for c in (c_sc, c_del, c_ads, c_lim, c_ab, c_out, c_sec, c_vid):
        c.close()

    # Index pre-cutoff records
    outs_by_del = defaultdict(list)
    for o in out_rows:
        outs_by_del[o["delivery_id"]].append(o)
    secs_by_del = defaultdict(list)
    for s in sec_rows:
        secs_by_del[s["delivery_id"]].append(s)
    vids_by_del = defaultdict(list)
    for v in vid_rows:
        d = deliveries[v["delivery_id"]]
        sc = scopes[d["scope_id"]]
        cid = sc["case_id"]
        if cid in req_by_case and v["reported_on"] <= req_by_case[cid]["as_of"]:
            vids_by_del[v["delivery_id"]].append(v)

    dels_by_case = defaultdict(list)
    for d in deliveries.values():
        cid = scopes[d["scope_id"]]["case_id"]
        if cid:
            dels_by_case[cid].append(d)

    ab_by_comp = defaultdict(list)
    for r in ab_rows:
        ab_by_comp[r["comparison_id"]].append(r)
    ab_by_case = defaultdict(list)
    for comp_id, rows in ab_by_comp.items():
        cid = scopes[deliveries[rows[0]["delivery_id"]]["scope_id"]]["case_id"]
        ab_by_case[cid].append((comp_id, rows))

    active_lims_by_pair = defaultdict(list)
    for lim in all_lims:
        cid = scopes[lim["scope_id"]]["case_id"]
        if cid in req_by_case:
            aof = req_by_case[cid]["as_of"]
            if lim["reported_on"] <= aof and lim["effective_on"] <= aof:
                active_lims_by_pair[(cid, lim["scope_id"], lim["ad_id"])].append(lim)
    latest_lims_by_case = defaultdict(list)
    latest_lim_by_pair = {}
    for (cid, sid, aid), rows in active_lims_by_pair.items():
        rows.sort(key=lambda x: (x["effective_on"], x["reported_on"], int(x["limit_id"].split("_")[1])))
        latest_lims_by_case[cid].append(rows[-1])
        latest_lim_by_pair[(cid, sid, aid)] = rows[-1]

    # ==========================================================================
    # PART 1: CLASSIFY ALL 86 VISUAL/CLEARANCE/PEER CASES + SAMPLES
    # ==========================================================================
    f03, f04, f05, f06, f16, f99_275 = [], [], [], [], [], []
    for r in scored:
        cid = r["case_id"]
        ql = r["question"].lower()
        lims = latest_lims_by_case[cid]
        lim_txt = " ".join(l["reason"].lower() for l in lims)
        if "signed trafficking handoff" in lim_txt:
            f03.append(r)
        elif (
            "placement sign-off" in lim_txt
            or "mobile video clearance" in lim_txt
            or "caption-only placement" in lim_txt
            or "cost ownership" in lim_txt
            or "provider-monitoring" in lim_txt
            or "da hong pao with cap only" in lim_txt
            or "both matcha presentations" in lim_txt
            or "paid unit accepts exactly one image" in lim_txt
            or "swipe inventory" in lim_txt
            or "silent graphic cut" in lim_txt
            or "live postal booth" in lim_txt
            or "consideration page uses learn more" in lim_txt
            or "direct-booking flight uses book now" in lim_txt
        ):
            f04.append(r)
        elif "which existing ad can we fund under the placement review" in ql:
            f05.append(r)
        elif "nashik receipt pilot" in ql or "storefront image" in ql:
            f06.append(r)
        elif "suggest one idea from the peer creative" in ql:
            f16.append(r)
        elif cid == "case_275":
            f99_275.append(r)

    print("=== C-E2 PART 1: VISUAL FOOTPRINT VERIFICATION ===")
    print(f"  F03={len(f03)}, F04={len(f04)}, F05={len(f05)}, F06={len(f06)}, F16={len(f16)}, case_275={len(f99_275)} -> TOTAL={len(f03)+len(f04)+len(f05)+len(f06)+len(f16)+len(f99_275)}")

    # Also check ALL 500 cases: are there any OTHER cases with video_segment_metrics or image/creative rules?
    vis_set = {r["case_id"] for r in f03 + f04 + f05 + f06 + f16 + f99_275}
    other_vseg = []
    for r in scored:
        cid = r["case_id"]
        if cid not in vis_set and any(vids_by_del[d["delivery_id"]] for d in dels_by_case[cid]):
            other_vseg.append(cid)
    print(f"  Non-visual scored cases having video_segment_metrics rows: {other_vseg}")

    # Sample cases touching visual/copy/creative
    sample_vis = []
    for r in samples:
        cid = r["case_id"]
        cr = json.loads(sample_out[cid]["creative_recommendations_json"])
        ql = r["question"].lower()
        if cr or any(k in ql for k in ["parlour", "storefront", "video", "image", "cup", "copy", "wording"]):
            sample_vis.append(cid)
    print(f"  Sample visual/copy cases ({len(sample_vis)}): {sample_vis}")

    # ==========================================================================
    # PART 2: EXACT VISUAL PREDICATE TAXONOMY & OMISSION-BIAS AUDIT (H1)
    # ==========================================================================
    # Inspect EVERY requirement text across F03, F04, F05, F06, F16, case_275
    predicate_tags = Counter()
    negative_absence_pairs = []  # mirror pairs / cases where negative/framing/spatial/temporal predicate is the discriminator!
    case_req_records = []

    def analyze_requirement_predicates(cid: str, fam: str, req_txt: str, ad_infos: list[dict]) -> list[str]:
        tl = req_txt.lower()
        tags = []
        # 1. Text / OCR / Language
        if any(k in tl for k in ["labeled", "title card", "presents", "same phones", "salted caramel", "financial services", "secret santa", "postal service", "da hong pao", "kangoo", "e-tech", "headline", "edition name", "qualifier", "monthly price", "nashik", "parbhani", "address"]):
            tags.append("text_ocr_in_media")
        if any(k in tl for k in ["body copy", "telugu", "english", "spanish", "caption", "copy", "wording", "message"]):
            tags.append("copy_or_language")
        # 2. Product / Color / Finish / Count
        if any(k in tl for k in ["dark", "silver", "white", "all-black", "black sku", "green-topped", "cocoa-topped", "matcha", "dark-red", "green-sweater", "purple", "blue open-ear", "swoosh", "finish", "colorway", "one cup", "two", "both matcha", "single served"]):
            tags.append("product_color_finish_count")
        # 3. Location / Address / Border / Spatial Crop
        if any(k in tl for k in ["top 76%", "crop", "address", "storefront", "postal booth", "physical postal service sign", "outside"]):
            tags.append("spatial_border_location")
        # 4. Composition / Framing / Negative / Absence predicates (HIGH OMISSION-BIAS RISK!)
        neg_framing_hits = []
        for pat, label in [
            (r"out of frame", "object_out_of_frame"),
            (r"\bno [‘'\"a-z]+ label|with no ", "absence_of_label"),
            (r"no attached image|caption-only|send no ", "absence_of_media"),
            (r"silent graphic|without sound", "audio_absence_or_silent"),
            (r"do not ship|outside this|cannot substitute|cannot fill|does not satisfy|insufficient|not approved|not the accepted", "negative_exclusion_rule"),
            (r"only the prompt is insufficient|showing generated notes alone|headline-only|caption alone does not", "insufficiency_absence_check"),
            (r"forward-facing|side-on|tilted|open drawers|visibly holding|at an open laptop|populated", "pose_state_framing"),
            (r"visible camera cutout|real hand holding", "detail_presence_framing"),
        ]:
            if re.search(pat, tl):
                neg_framing_hits.append(label)
        if neg_framing_hits:
            tags.append("composition_framing_or_negative_absence")
        # 5. Carousel count / slide order
        if any(k in tl for k in ["exactly one image", "swipe inventory", "8-slide", "gallery", "start on the card", "later dark-red", "stand-alone tile"]):
            tags.append("carousel_count_and_slide_order")
        # 6. Temporal / video window / opening second
        if any(k in tl for k in ["first second", "opening second", "opening shot", "4-second", "maximum", "before introducing", "played portion", "playback window", "served window", "in the cut"]):
            tags.append("video_temporal_or_opening_window")
        # 7. CTA / Destination
        if any(k in tl for k in ["learn more", "book now", "install now", "request a demo", "cta", "button"]):
            tags.append("cta_check")
        return tags, neg_framing_hits

    # Group mirror clearance cases by (campaign_id, objective, budget_usd) or inspect all 86 cases
    for fam_name, rows in [("F03", f03), ("F04", f04), ("F05", f05), ("F06", f06), ("F16", f16), ("F99_275", f99_275)]:
        for r in rows:
            cid = r["case_id"]
            dels = [d for d in dels_by_case[cid] if scopes[d["scope_id"]]["eligible"] == 1]
            ad_infos = []
            for d in dels:
                aid = d["ad_id"]
                ad = ads[aid]
                lim = latest_lim_by_pair.get((cid, d["scope_id"], aid))
                ad_infos.append({
                    "delivery_id": d["delivery_id"],
                    "scope_id": d["scope_id"],
                    "ad_id": aid,
                    "media_path": tuple(p.strip() for p in (ad["media_path"] or "").splitlines() if p.strip()),
                    "ad_copy": ad["ad_copy"] or "",
                    "cta": ad["cta"] or "",
                    "lim": lim,
                    "vsegs": vids_by_del[d["delivery_id"]],
                })
            # Extract requirement text
            if fam_name in ("F03", "F04", "F06"):
                req_txt = " | ".join(sorted({a["lim"]["reason"] for a in ad_infos if a["lim"]})) + " || " + r["question"]
            else:
                req_txt = r["question"]
            tags, neg_hits = analyze_requirement_predicates(cid, fam_name, req_txt, ad_infos)
            for t in tags:
                predicate_tags[t] += 1
            if neg_hits:
                negative_absence_pairs.append((cid, fam_name, r["campaign_id"], neg_hits, req_txt[:160]))
            case_req_records.append((cid, fam_name, r["campaign_id"], tags, neg_hits, ad_infos))

    print("\n=== C-E2 PART 2: VISUAL PREDICATE TAXONOMY (86 VISUAL/PEER/BRIEF CASES) ===")
    for k, v in predicate_tags.most_common():
        print(f"  {k:40s}: {v:3d} cases")
    print(f"  Cases with negative/absence/framing/pose predicates (OMISSION-BIAS RISK): {len(negative_absence_pairs)}/86")
    for cid, fam, camp, nh, rtxt in negative_absence_pairs[:18]:
        print(f"    {cid} ({fam}, {camp}): {nh} -> {rtxt[:110]}...")

    # ==========================================================================
    # PART 3: COMPARE ALL 5 A4 STRATEGIES (EXACT COUNTS + SHARED-MP4 BREAKAGE)
    # ==========================================================================
    print("\n=== C-E2 PART 3: 5 VISUAL STRATEGIES COMPARISON ===")

    # Helper: compute deterministic pre-checks for a (case, ad) requirement
    def can_resolve_deterministically(cid: str, fam: str, ad_info: dict, req_q: str) -> tuple[bool, str]:
        lim_r = (ad_info["lim"]["reason"] if ad_info["lim"] else "").lower()
        ql = req_q.lower()
        txt = lim_r + " " + ql
        mpaths = ad_info["media_path"]
        cta = (ad_info["cta"] or "").strip()
        copy = (ad_info["ad_copy"] or "").strip()

        # 1. Language-only clearance (Flipkart F03 case_388 / case_455)
        if "english body copy" in lim_r or "telugu body copy" in lim_r:
            lang = detect_copy_language_vn_safe(copy)
            if lang in ("en", "te"):
                return True, f"det_lang={lang}"
        # 2. Zero-media caption-only placement (Starbucks F04 case_570, or text-only ads vs media ads)
        if "caption-only placement" in lim_r and "no attached image or video" in lim_r:
            return True, f"det_media_count={len(mpaths)}_cta={cta}"
        # 3. Exact 1-image vs 8-image carousel count check (DailyObjects F04 case_188 vs case_303: ONLY when failing media_count!)
        if "accepts exactly one image" in lim_r and len(mpaths) != 1:
            return True, f"det_media_count_fail({len(mpaths)}!=1)"
        if "swipe inventory" in lim_r and len(mpaths) <= 1:
            return True, f"det_carousel_fail({len(mpaths)}<=1)"
        # 4. Hard CTA mismatch pre-check (if F04 requires a specific CTA and ad's CTA clearly mismatches)
        for req_cta in ("Learn More", "Book Now", "Install Now", "Request a demo"):
            if req_cta.lower() in lim_r and cta and cta.lower() != req_cta.lower():
                return True, f"det_cta_mismatch({cta!r}!={req_cta!r})"
        # 5. Text-only ads in F05 (0 media files!)
        if fam == "F05" and len(mpaths) == 0:
            return True, "det_text_only_no_media"
        return False, "needs_visual"

    # Compute Strategy counts across the 85 cases + case_275:
    # Strategy 1 (Book Two rule-coupled per-case VLM):
    s1_raw_pairs = 0
    s1_after_det = 0
    s1_det_resolved = []

    # Strategy 2 (Asset-level only without start_ms, end_ms):
    s2_unique_assets = set()
    # Check shared-MP4 multi-window breakage: cases where 2 deliveries/ads share the EXACT SAME .mp4 file
    # OR an .mp4 file appears across multiple distinct (start_ms, end_ms) windows in clearance cases!
    mp4_windows_in_case = defaultdict(lambda: defaultdict(set))
    mp4_windows_global = defaultdict(set)

    # Strategy 3 (Asset-window VisualObservationCard (media_paths, start_ms, end_ms)):
    s3_unique_windows = set()
    s3_physical_files = set()

    # Strategy 4 (Asset-window + VoI pruning H2):
    # What if we prune ads that are ALREADY blocked from allocation in non-A/B F04/F05 cases
    # (i.e., $0 cap, secondary-failed, or pending outcome/secondary)?
    s4_kept_windows = set()
    s4_pruned_ads_log = []

    # Strategy 5 (Asset-window + deterministic pre-checks):
    s5_windows_after_det = set()

    # Helper to determine allocation-eligibility of an ad in a case (Stage 1+4 status)
    def ad_stage4_status(cid: str, ad_info: dict) -> dict:
        req = req_by_case[cid]
        as_of = req["as_of"]
        did = ad_info["delivery_id"]
        # Outcome
        pre_o = [o for o in outs_by_del[did] if o["reported_on"] <= as_of and o["stage"] == "outcome" and o["event"] == req["success_event"]]
        t1 = [o for o in pre_o if not any(tok in (o["measurement_definition"] or "").lower() for tok in ("operational dashboard", "dashboard placeholder", "provisional", "incomplete", "partial export"))]
        pool_o = t1 if t1 else pre_o
        o_status = "unavailable"
        o_cnt = None
        if pool_o:
            ch = max(pool_o, key=lambda r: (r["reported_on"], r["report_id"]))
            if ch["count"] is None:
                o_status = "pending"
            else:
                o_status = "confirmed"
                o_cnt = int(ch["count"])
        # Secondary
        pre_s = [s for s in secs_by_del[did] if s["reported_on"] <= as_of and s["metric"] == req["secondary_metric"]]
        s_status = "unavailable"
        s_ok = None
        if pre_s:
            ch_s = max(pre_s, key=lambda r: (r["reported_on"], r["report_id"]))
            if ch_s["numerator"] is None:
                s_status = "pending"
            else:
                rate = (int(ch_s["numerator"]) / int(ch_s["denominator"])) * 100.0
                lim_p = float(req["secondary_limit_pct"])
                s_ok = (rate <= lim_p + 1e-12) if req["secondary_operator"] == "<=" else (rate >= lim_p - 1e-12)
                s_status = "confirmed"
        lim = ad_info["lim"]
        zero_cap = (lim is not None and (lim["max_spend_usd"] == 0 or lim["remaining_capacity"] == 0))
        return {
            "has_ab": cid in ab_by_case,
            "o_status": o_status,
            "o_cnt": o_cnt,
            "s_status": s_status,
            "s_ok": s_ok,
            "zero_cap": zero_cap,
            "blocked": zero_cap or (s_status == "confirmed" and s_ok is False) or (o_status == "pending") or (s_status == "pending"),
        }

    for cid, fam, camp, tags, neg_hits, ad_infos in case_req_records:
        req = req_by_case[cid]
        if fam in ("F03", "F04", "F05", "F06"):
            # Deduplicate per (ad_id) or (ad_id, window) within case
            seen_case_ad = set()
            for ai in ad_infos:
                aid = ai["ad_id"]
                mpaths = ai["media_path"]
                vsegs = ai["vsegs"]
                if vsegs:
                    w_start = min(v["segment_start_ms"] for v in vsegs)
                    w_end = max(v["segment_end_ms"] for v in vsegs)
                else:
                    w_start, w_end = None, None
                if (aid, w_start, w_end) in seen_case_ad:
                    continue
                seen_case_ad.add((aid, w_start, w_end))

                if mpaths:
                    s1_raw_pairs += 1
                    s2_unique_assets.add(mpaths)
                    s3_unique_windows.add((mpaths, w_start, w_end))
                    for p in mpaths:
                        s3_physical_files.add(p)
                        if p.endswith(".mp4"):
                            mp4_windows_in_case[cid][p].add((w_start, w_end))
                            mp4_windows_global[p].add((w_start, w_end))

                    det_ok, det_reason = can_resolve_deterministically(cid, fam, ai, req["question"])
                    if det_ok:
                        s1_det_resolved.append((cid, fam, aid, det_reason))
                    else:
                        s1_after_det += 1
                        s5_windows_after_det.add((mpaths, w_start, w_end))

                    # VoI pruning check (H2): only prune if NOT in A/B test (F04/F05) AND blocked!
                    st = ad_stage4_status(cid, ai)
                    if fam in ("F04", "F05") and (not st["has_ab"]) and st["blocked"]:
                        s4_pruned_ads_log.append((cid, fam, aid, st, (mpaths, w_start, w_end)))
                    else:
                        s4_kept_windows.add((mpaths, w_start, w_end))
                else:
                    # Text-only ad
                    det_ok, det_reason = can_resolve_deterministically(cid, fam, ai, req["question"])
                    if det_ok:
                        s1_det_resolved.append((cid, fam, aid, det_reason))

        elif fam == "F16":
            m = re.search(r"(delivery_\d+)", req["question"])
            if m:
                d = deliveries[m.group(1)]
                ad = ads[d["ad_id"]]
                mpaths = tuple(p.strip() for p in (ad["media_path"] or "").splitlines() if p.strip())
                if mpaths:
                    s1_raw_pairs += 1
                    s1_after_det += 1
                    s2_unique_assets.add(mpaths)
                    s3_unique_windows.add((mpaths, None, None))
                    s4_kept_windows.add((mpaths, None, None))
                    s5_windows_after_det.add((mpaths, None, None))
                    for p in mpaths:
                        s3_physical_files.add(p)

        elif fam == "F99_275":
            # case_275 reviews Renault's existing ads + Ford Pro UK's peer creative (already covered by F04/F16 assets!)
            for ai in ad_infos:
                if ai["media_path"]:
                    s1_raw_pairs += 1
                    s1_after_det += 1
                    s2_unique_assets.add(ai["media_path"])
                    s3_unique_windows.add((ai["media_path"], None, None))
                    s4_kept_windows.add((ai["media_path"], None, None))
                    s5_windows_after_det.add((ai["media_path"], None, None))
                    for p in ai["media_path"]:
                        s3_physical_files.add(p)

    # Compute exact shared-MP4 breakage count under Strategy 2 (asset-level without window)
    broken_shared_mp4_cases = sorted(
        cid for cid, mp_dict in mp4_windows_in_case.items()
        if any(len(wins) >= 2 for wins in mp_dict.values())
    )
    # Also check how many cases use an MP4 that has >=2 distinct windows globally (if cached by asset_id/path alone!)
    broken_global_mp4_cases = sorted(
        cid for cid, mp_dict in mp4_windows_in_case.items()
        if any(len(mp4_windows_global[p]) >= 2 for p in mp_dict)
    )

    print(f"  S1 (Rule-coupled per-case VLM, Book Two): raw_nonempty={s1_raw_pairs}, after_det_precheck={s1_after_det}")
    print(f"  S2 (Asset-level only, NO window): {len(s2_unique_assets)} unique asset tuples -> BREAKS {len(broken_shared_mp4_cases)} same-case shared-MP4 cases ({len(broken_global_mp4_cases)} cases using multi-window MP4s!): {broken_shared_mp4_cases}")
    print(f"  S3 (Asset-window VisualObservationCard): {len(s3_unique_windows)} unique non-empty (media_paths, start_ms, end_ms) across {len(s3_physical_files)} files")
    print(f"  S4 (Asset-window + H2 VoI pruning on non-AB F04/F05): {len(s4_kept_windows)} unique windows (SAVES ONLY {len(s3_unique_windows) - len(s4_kept_windows)} unique windows! pruned_ad_evals={len(s4_pruned_ads_log)})")
    print(f"  S5 (Asset-window + deterministic pre-checks): {len(s5_windows_after_det)} unique windows (det resolved {len(s1_det_resolved)} case-ad evals, eliminating {len(s3_unique_windows) - len(s5_windows_after_det)} unique asset-windows!)")

    print("\n  Deterministic pre-check resolutions:")
    for item in s1_det_resolved:
        print(f"    {item}")

    print("\n  H2 VoI Pruning Audit (which ads were pruned & why, and whether question asks about them!):")
    for cid, fam, aid, st, win in s4_pruned_ads_log:
        q = req_by_case[cid]["question"]
        print(f"    {cid} ({fam}) {aid}: blocked={st['blocked']} (zero_cap={st['zero_cap']}, s_ok={st['s_ok']}, o_st={st['o_status']}, s_st={st['s_status']}) | Q={q[:95]}")

    # Check whether ALL F03 video windows even have non-None start/end vs which F03/F04 cases have multiple segments per delivery!
    multi_seg_delivs = []
    for cid, fam, camp, tags, neg_hits, ad_infos in case_req_records:
        for ai in ad_infos:
            if len(ai["vsegs"]) > 1:
                multi_seg_delivs.append((cid, fam, ai["ad_id"], [(v["segment_start_ms"], v["segment_end_ms"]) for v in ai["vsegs"]]))
    print(f"\n  Deliveries with MULTIPLE video_segment_metrics rows ({len(multi_seg_delivs)}):")
    for item in multi_seg_delivs[:10]:
        print(f"    {item}")

    # Verify all physical media files referenced exist on disk & compute sha256 count
    missing_files = [p for p in s3_physical_files if not (DATA_DIR / p).exists()]
    print(f"\n  Disk verification of {len(s3_physical_files)} referenced media files: missing={len(missing_files)}")

    # Check Sample-37 F06/case_17/case_34/case_32 to see what sample_output says about rejected/excluded ads!
    print("\n  Sample-37 check on whether rejected/zero-cap ads get cited in rationale/creative_recommendations:")
    for cid in ("case_01", "case_17", "case_32", "case_34"):
        so = sample_out[cid]
        print(f"    {cid}: CR={so['creative_recommendations_json'][:160]}")
        print(f"             RAT={so['rationale'][:180]}")

    elapsed = time.perf_counter() - t0
    report = {
        "visual_case_counts": {"F03": len(f03), "F04": len(f04), "F05": len(f05), "F06": len(f06), "F16": len(f16), "case_275": len(f99_275), "total": len(case_req_records)},
        "non_visual_vseg_cases": other_vseg,
        "predicate_taxonomy_counts": dict(predicate_tags),
        "omission_bias_risk_cases": len(negative_absence_pairs),
        "strategy_counts": {
            "S1_book2_raw_nonempty": s1_raw_pairs,
            "S1_book2_after_det": s1_after_det,
            "S2_asset_only_unique": len(s2_unique_assets),
            "S2_broken_same_case_shared_mp4": len(broken_shared_mp4_cases),
            "S2_broken_global_multiwindow_mp4": len(broken_global_mp4_cases),
            "S3_asset_window_card_unique": len(s3_unique_windows),
            "S4_asset_window_plus_voi_unique": len(s4_kept_windows),
            "S4_voi_unique_windows_saved": len(s3_unique_windows) - len(s4_kept_windows),
            "S5_asset_window_plus_det_unique": len(s5_windows_after_det),
            "S5_det_unique_windows_saved": len(s3_unique_windows) - len(s5_windows_after_det),
        },
        "broken_shared_mp4_cases": broken_shared_mp4_cases,
        "voi_pruned_ads": [(x[0], x[1], x[2], x[3]) for x in s4_pruned_ads_log],
        "det_resolved_evals": s1_det_resolved,
        "missing_disk_files": missing_files,
    }
    (OUT_DIR / "ce2_visual_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved ce2_visual_report.json in {elapsed:.3f}s")


if __name__ == "__main__":
    main()
