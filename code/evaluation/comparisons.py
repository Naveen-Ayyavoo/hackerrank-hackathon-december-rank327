"""Check comparison identities, arm evidence and creative references offline."""

import re
from collections import defaultdict


def _norm(value):
    return " ".join(str(value or "").casefold().split())


def _check_finding(item, rows, deliveries, metrics, citations, fail, review):
    """Cross-check prose against the independently validated placement metrics."""
    key = item["comparison_id"]
    finding = _norm(item.get("finding"))
    arms = defaultdict(list)
    for row in rows:
        arms[row["arm_id"]].append(row["delivery_id"])
    if set(item["arms"]) != set(arms):
        fail(f"{key} arm IDs differ from the recorded test")
    if not re.search(r"\d|pending|unavailable|unsettled|unknown", finding):
        fail(f"{key} finding omits both arms' results")

    guardrails, primary = [], []
    for arm, ids in arms.items():
        if len(ids) > 1:
            if any(d not in citations and d not in finding for d in ids):
                fail(f"{key} {arm} omits delivery IDs for a split arm")
            review(f"{key} {arm} verify pooling eligibility and combined counts")
        pairs = {(deliveries[d]["ad_id"], deliveries[d]["scope_id"]) for d in ids}
        if len(pairs) != 1 or not pairs <= metrics.keys():
            review(f"{key} {arm} verify results across placements")
            continue
        metric = metrics[next(iter(pairs))]
        for field, results in (("secondary", guardrails), ("primary", primary)):
            entry = metric[field]
            if entry["status"] == "confirmed" and type(entry["value"]) in (int, float):
                results.append(entry["value"])
            elif entry["status"] == "pending" and not re.search(
                r"pending|unsettled|await|not yet|incomplete|open", finding
            ):
                review(f"{key} {arm} check pending {field} disclosure")

    # Respect the displayed precision. Counts or ratios may replace percentages.
    rates = re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", finding)
    if len(rows) == len(arms) == len(guardrails):
        missing = [v for v in guardrails if not _represented(v, rates)]
        if missing:
            if len(rates) >= len(arms) and not re.search(r"\d\s*(?:/|of|out of)\s*\d", finding):
                fail(f"{key} reported percentages omit secondary values {missing}")
            else:
                review(f"{key} verify secondary counts and percentages")
    numbers = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", finding)
    if any(not _represented(v, numbers) for v in primary):
        review(f"{key} verify primary values or underlying counts in finding")
    review(f"{key} verify attribution, controls and direction of effect")


def _represented(value, tokens):
    for token in tokens:
        precision = len(token.partition(".")[2])
        if abs(float(token) - value) <= 0.5 * 10**-precision + 0.005:
            return True
    return False


def _test_design(item, review, fail):
    arms = [_norm(x) for x in item["arms"]]
    if len(set(arms)) != len(arms) or len(arms) < 2:
        fail("Comparison requires distinct arms")
    if {_norm(x) for x in item["held_fixed"]} & {_norm(x) for x in item["varied"]}:
        fail("Comparison varies a factor also declared fixed")
    if item["status"] == "proposed":
        review("Verify proposed contrast, controls and switch rule against both metrics")


def _proposal_gate(request, plan, db, deliveries, fail, review):
    text = _norm(request.get("question"))
    proposed = [t for t in plan["comparisons_json"] if t["status"] == "proposed"]
    condition = re.search(
        r"test for (ad_\d+) only if the current cohort has a settled count of zero", text
    )
    if condition:
        ad = condition[1]
        scopes = {s["scope_id"] for s in db["case_scopes"] if s["eligible"]}
        relevant = [d for d in deliveries.values() if d["ad_id"] == ad and d["scope_id"] in scopes]
        if not relevant:
            review(f"{ad} no eligible cohort to evaluate conditional test")
            return
        current = max(d["delivery_date"] for d in relevant)
        reports = []
        for d in relevant:
            if d["delivery_date"] != current:
                continue
            visible = (
                row
                for row in db["outcome_reports"]
                if row["delivery_id"] == d["delivery_id"]
                and row["reported_on"] <= request["as_of"]
                and row["stage"] == "outcome"
                and row["event"] == request["success_event"]
            )
            reports.append(max(visible, key=lambda r: r["reported_on"], default=None))
        zero = all(
            row and row["count"] == 0 and (row.get("settles_on") or "") <= request["as_of"]
            for row in reports
        )
        if zero != bool(proposed):
            fail(f"{ad} proposal inconsistent with settled-zero condition")
        return
    if proposed:
        return
    for sentence in re.split(r"[.?!]", text):
        if re.search(
            r"\b(?:propose|recommend|design|give|specify)\b.{0,70}\b(?:test|comparison)\b",
            sentence,
        ):
            if "if " in sentence:
                review("Confirm why conditional comparison was omitted")
            else:
                fail("Explicitly requested test proposal omitted")
            return


def _controls(item, rows, deliveries, ads, fail, review):
    recorded = [ads.get(deliveries[r["delivery_id"]]["ad_id"]) for r in rows]
    if not all(recorded):
        review("Verify catalog identities for compared arms")
        return
    fixed = {_norm(x) for x in item["held_fixed"]}
    changes = []
    for field, labels in (
        ("ad_copy", {"copy", "ad copy", "caption"}),
        ("cta", {"cta", "cta label", "call to action"}),
        ("media_path", {"media", "media asset", "attachment"}),
    ):
        values = {_norm(a[field]) for a in recorded}
        if len(values) > 1:
            changes.append(field)
            if labels & fixed:
                if field == "media_path" and "" not in values:
                    review("Verify identical content across distinct media paths")
                else:
                    fail(f"{item['comparison_id']} held-fixed claim conflicts with {field}")
    if len(changes) > 1 and len(item["varied"]) == 1:
        review(f"Check bundled changes to {', '.join(changes)} before crediting one element")


def _creative(item, ads, segments, owners, citations, fail, review):
    ad = item.get("ad_variant_id")
    source = item.get("source_id")
    if ad is not None and ad not in ads:
        fail("Creative base ad outside campaign catalog")
        return
    if source is not None and source not in citations:
        fail("Creative source absent from evidence references")
    if ad and source and source in owners and owners[source] != ad:
        # A peer source can legitimately inspire a different base ad.
        if source in segments and ads[ad].get("media_path") != ads.get(owners[source], {}).get(
            "media_path"
        ):
            fail(f"{source} belongs to different media than {ad}")
        else:
            review("Verify cross-ad creative reference")
    reference = _norm(item.get("reference"))
    if source in segments:
        segment = segments[source]
        stamps = re.findall(r"(?<!\d)(\d{1,3}):([0-5]\d(?:\.\d+)?)", reference)
        if len(stamps) == 2:
            left, right = [round((int(m) * 60 + float(s)) * 1000) for m, s in stamps]
            if not (
                left < right
                and left < segment["segment_end_ms"]
                and right > segment["segment_start_ms"]
            ):
                fail(f"{source} timestamp range does not overlap cited segment")
        else:
            review(f"{source} verify original video time bounds")
    if ad and reference and re.search(r"\b(?:copy|cta|caption|headline)\b", _norm(item["element"])):
        text = _norm(ads[ad]["ad_copy"]) + " " + _norm(ads[ad]["cta"])
        if reference.strip('“”"') not in text:
            review(f"{ad} verify copy reference against catalog wording")
    review("Verify creative detail and proposed change against original media or copy")


def check(request, plan, db, fail, review):
    """Use case-scoped kickoff rows, with the publication cutoff applied here."""
    cutoff = request["as_of"]
    deliveries = {
        d["delivery_id"]: d for d in db["delivery_report"] if d["delivery_date"] <= cutoff
    }
    ads = {a["ad_id"]: a for a in db["ads"]}
    citations = {r["source_id"] for r in plan["evidence_refs_json"]}
    tests = defaultdict(list)
    for row in db["ab_tests"]:
        if row["reported_on"] <= cutoff and row["delivery_id"] in deliveries:
            tests[row["comparison_id"]].append(row)
    complete = {key for key, rows in tests.items() if len({r["arm_id"] for r in rows}) >= 2}
    metrics = {
        (m["ad_variant_id"], m["scope"]["scope_id"]): m for m in plan["decision_metrics_json"]
    }
    seen = set()
    _proposal_gate(request, plan, db, deliveries, fail, review)
    for item in plan["comparisons_json"]:
        _test_design(item, review, fail)
        if item["status"] != "analyzed":
            continue
        key = item["comparison_id"]
        if key not in complete or key not in citations or key in seen:
            fail("Analyzed comparison unavailable, uncited or duplicated")
            continue
        seen.add(key)
        _controls(item, tests[key], deliveries, ads, fail, review)
        _check_finding(item, tests[key], deliveries, metrics, citations, fail, review)
    for key in sorted(complete - seen):
        fail(f"Missing completed comparison {key}")

    segments = {
        s["segment_report_id"]: s
        for s in db["video_segment_metrics"]
        if s["reported_on"] <= cutoff and s["delivery_id"] in deliveries
    }
    owners = {d: r["ad_id"] for d, r in deliveries.items()}
    owners.update({s: owners[row["delivery_id"]] for s, row in segments.items()})
    owners.update({ad: ad for ad in ads})
    for item in plan["creative_recommendations_json"]:
        _creative(item, ads, segments, owners, citations, fail, review)
