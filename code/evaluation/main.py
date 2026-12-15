"""Offline evaluator. Only the official inputs, output and trace records are trusted as inputs."""

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
HEADER = (
    "case_id allocations_json unallocated_budget_usd decision_metrics_json "
    "creative_recommendations_json comparisons_json evidence_refs_json rationale"
).split()
TABLES = dict(
    case_scopes="scope_id",
    ads="ad_id",
    delivery_report="delivery_id",
    outcome_reports="report_id",
    secondary_reports="report_id",
    ab_tests="comparison_id",
    ad_limits="limit_id",
    video_segment_metrics="segment_report_id",
)


def load(root):
    cases = defaultdict(lambda: {t: [] for t in TABLES})
    scopes, deliveries = {}, {}
    catalog = defaultdict(list)
    for table in TABLES:
        uri = (root / (table + ".sqlite")).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as con:
            con.row_factory = sqlite3.Row
            for record in con.execute(f"SELECT * FROM {table}"):
                row = dict(record)
                if table == "ads":
                    catalog[row["campaign_id"]].append(row)
                    continue
                if table == "case_scopes":
                    cid = scopes[row["scope_id"]] = row["case_id"]
                elif "scope_id" in row:
                    cid = scopes[row["scope_id"]]
                    if table == "delivery_report":
                        deliveries[row["delivery_id"]] = cid
                else:
                    cid = deliveries[row["delivery_id"]]
                cases[cid][table].append(row)
    briefs = {}
    for file in (root / "campaign_briefs").glob("*.md"):
        content = file.read_text(encoding="utf8")
        briefs[re.search(r"campaign_\d+", content)[0]] = content
    peers = cases.pop(None, {t: [] for t in TABLES})
    for ads in catalog.values():
        ids = {x["ad_id"] for x in ads if x["ad_source"] == "peer"}
        ds = [d for d in peers["delivery_report"] if d["ad_id"] in ids]
        scope_ids = {x["scope_id"] for x in ds}
        delivery_ids = {x["delivery_id"] for x in ds}
        for rows in cases.values():
            if any(d["ad_id"] in {x["ad_id"] for x in ads} for d in rows["delivery_report"]):
                for t, items in peers.items():
                    rows[t].extend(
                        x
                        for x in items
                        if x.get("scope_id") in scope_ids or x.get("delivery_id") in delivery_ids
                    )
    return cases, catalog, briefs


def require(ok, why):
    if not ok:
        raise ValueError(why)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def words(x):
    return isinstance(x, str) and bool(x.strip())


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def strict_json(raw):
    def reject(_):
        raise ValueError("non-finite JSON")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def parse(row):
    plan = row.copy()
    require(set(row) == set(HEADER) and words(row["rationale"]), "missing fields or rationale")
    for name in HEADER:
        if name.endswith("_json"):
            raw = row[name]
            value = strict_json(raw)
            require(
                isinstance(value, list) and all(isinstance(x, dict) for x in value),
                name + " schema",
            )
            require(
                not re.search(r"\s", re.sub(r'"(?:[^"\\]|\\.)*"', "", raw)), name + " not compact"
            )
            plan[name] = value
    left = float(row["unallocated_budget_usd"])
    require(number(left) and left >= 0, "invalid remainder")
    plan["unallocated_budget_usd"] = left
    require(plan["evidence_refs_json"], "no evidence")
    for ref in plan["evidence_refs_json"]:
        require(words(ref["source_id"]) and words(ref["detail"]), "empty citation")
    for creative in plan["creative_recommendations_json"]:
        for field in ("source_id", "reference", "reason"):
            require(
                creative.get(field) is None or words(creative[field]), "invalid creative " + field
            )
        require(
            creative["ad_variant_id"] is None or words(creative["ad_variant_id"]), "creative ID"
        )
        require(
            words(creative["element"]) and words(creative["proposed_change"]), "creative fields"
        )
    for test in plan["comparisons_json"]:
        for field in ("arms", "varied", "held_fixed"):
            seq = test[field]
            require(isinstance(seq, list) and seq and all(map(words, seq)), field + " schema")
        require(len(set(test["arms"])) >= 2, "distinct arms required")
        if test["status"] == "analyzed":
            require(words(test["comparison_id"]) and words(test["finding"]), "analysis fields")
        else:
            require(
                test["status"] == "proposed"
                and test["comparison_id"] is None
                and words(test["decision_rule"]),
                "proposal fields",
            )
        for field in ("fits_budget", "fits_deadline"):
            require(field not in test or type(test[field]) is bool, field)
        for field in ("estimated_cost_usd", "available_for_test_usd"):
            require(field not in test or (number(test[field]) and test[field] >= 0), field)
    return plan


def key(x):
    ad, s = x["ad_variant_id"], x["scope"]["scope_id"]
    require(words(ad) and words(s), "invalid placement")
    return ad, s


def visible(row, day):
    return all((row.get(k) or "") <= day for k in ("reported_on", "effective_on", "delivery_date"))


def latest(rows):
    def rank(x):
        definition = (x.get("measurement_definition") or "").lower()
        return (
            "signed review replacing" in definition
            or "signed seven-day reconciliation" in definition,
            x.get("effective_on", ""),
            x["reported_on"],
        )

    return max(rows, key=rank, default=None)


def booking(ad, cap, fail, review):
    """Only decide predicates observable without interpreting visual content."""
    text = cap["reason"].casefold()
    body = ad.get("ad_copy") or ""
    cta = " ".join((ad.get("cta") or "").casefold().split())
    source = cap["limit_id"]
    if "caption-only units" in text and ad.get("media_path"):
        fail(f"{source} excludes media attachments")
    if "install now button" in text and cta != "install now":
        fail(f"{source} requires Install Now")
    if "in telugu body copy" in text and not re.search(r"[\u0c00-\u0c7f]", body):
        fail(f"{source} Telugu script absent from copy")
    if "only the english body copy" in text and re.search(r"[\u0c00-\u0c7f]", body):
        review(f"{source} verify language and mixed-script copy")
    if re.search(r"visible|footage|artwork|legible|screen|render|crop|video slot", text):
        review(f"verify served creative against {source}")


def inspect_metrics(req, plan, db, refs, fail, review):
    import economics

    day = req["as_of"]
    groups = defaultdict(list)
    for d in db["delivery_report"]:
        if visible(d, day):
            groups[d["ad_id"], d["scope_id"]].append(d)
    eligible = {s["scope_id"] for s in db["case_scopes"] if s["eligible"]}
    client = {x["ad_id"] for x in db["ads"] if x["ad_source"] == "campaign"}
    fixed = "fixed booking options" in req["question"].lower()
    funded = set()
    total = 0
    for a in plan["allocations_json"]:
        k = key(a)
        require(
            k not in funded and k[0] in client and k[1] in eligible and (k in groups or fixed),
            f"duplicate or unsupported allocation {k}",
        )
        cap = latest(
            x for x in db["ad_limits"] if (x["ad_id"], x["scope_id"]) == k and visible(x, day)
        )
        if cap:
            booking(next(ad for ad in db["ads"] if ad["ad_id"] == k[0]), cap, fail, review)
            if cap["limit_id"] not in refs:
                review(f"check support for effective limit {cap['limit_id']}")
        funded.add(k)
        amount = a["allocation_usd"]
        require(number(amount) and amount > 0, "invalid amount")
        total += amount
    require(
        abs(total + plan["unallocated_budget_usd"] - float(req["budget_usd"])) < 1e-7,
        "budget does not reconcile",
    )
    seen = set()
    for m in plan["decision_metrics_json"]:
        k = key(m)
        require(
            (k in groups or (fixed and k in funded)) and k not in seen,
            f"unknown or duplicate metric {k}",
        )
        seen.add(k)
        p, s = m["primary"], m["secondary"]
        obj = req["objective"]
        op = req["secondary_operator"]
        limit = float(req["secondary_limit_pct"])
        require(
            p["name"] == obj
            and p["unit"] == ("count" if obj == "max_confirmed_outcomes" else "USD"),
            "primary definition",
        )
        require(
            s["name"] == req["secondary_metric"]
            and s["unit"] == "percent"
            and s["operator"] == op
            and number(s["limit"])
            and s["limit"] == limit,
            "secondary definition",
        )
        for stat in (p, s):
            require(
                stat["status"]
                in ("confirmed", "pending", "unavailable", "partial_window", "projected"),
                "status",
            )
            require(stat["value"] is None or number(stat["value"]), "metric type")
            if stat["status"] in ("pending", "unavailable"):
                require(stat["value"] is None, "pending/undefined value must be null")
        require(s["meets_limit"] is None or type(s["meets_limit"]) is bool, "limit flag type")
        if fixed and p["status"] == "projected":
            require(
                number(p["value"]) and number(s["value"]) and s["status"] == "projected",
                "projection schema",
            )
            review("check projected counts against signed booking")
            continue
        ds = groups[k]
        spend = sum(d["spend_usd"] for d in ds)

        def snapshots(table, ds=ds):
            return [
                latest(
                    x
                    for x in db[table]
                    if x["delivery_id"] == d["delivery_id"]
                    and visible(x, day)
                    and (
                        x["metric"] == req["secondary_metric"]
                        if table == "secondary_reports"
                        else x["stage"] == "outcome" and x["event"] == req["success_event"]
                    )
                )
                for d in ds
            ]

        outcomes = snapshots("outcome_reports")
        rates = snapshots("secondary_reports")
        for records in (outcomes, rates):
            for record in records:
                if record and record["report_id"] not in refs:
                    msg = f"{k} lacks citation {record['report_id']}"
                    (fail if k in funded else review)(msg)

        def aggregate(rows, field):
            if all(x and x[field] is not None and (x["settles_on"] or "") <= day for x in rows):
                return sum(x[field] for x in rows)
            return None

        n = aggregate(outcomes, "count")
        num = aggregate(rates, "numerator")
        den = aggregate(rates, "denominator")
        rate = 100 * num / den if num is not None and den else None
        meets = None if rate is None else (rate <= limit if op == "<=" else rate >= limit)
        value = n
        if obj == "cost_per_outcome":
            value = spend / n if n else None
        elif obj == "net_value" and n is not None:
            cap = latest(
                x for x in db["ad_limits"] if (x["ad_id"], x["scope_id"]) == k and visible(x, day)
            )
            unit = economics.unit_value(req, cap or {}, k[0])
            value = n * unit - spend if unit is not None else None
            if unit is None:
                review(f"{k} contribution terms unresolved")
        for field, expected in (("spend_usd", spend), ("qualifying_outcomes", n)):
            if field in m and (
                m[field] != expected or (expected is not None and not number(m[field]))
            ):
                if len(ds) > 1 and n is None:
                    review(f"{k} partial cohort {field}")
                else:
                    fail(f"{k} {field} expected {expected}")
        for stat, expected, rows in ((p, value, outcomes), (s, rate, rates)):
            status = (
                "confirmed"
                if expected is not None
                else (
                    "pending"
                    if all(rows)
                    and any(
                        x.get("settles_on")
                        and x["settles_on"] > day
                        or x.get("count" if stat is p else "numerator") is None
                        for x in rows
                    )
                    else "unavailable"
                )
            )
            if stat["status"] in ("projected", "partial_window") or (
                stat is p and obj == "net_value" and n is not None and value is None
            ):
                review(f"{k} verify forecast or partial evidence")
            elif stat["status"] != status or (
                expected is not None
                and (stat["value"] is None or abs(stat["value"] - expected) > 0.005001)
            ):
                fail(f"{k} {stat['name']} expected {status} {expected}")
        bound = economics.bounds(req, next(ad for ad in db["ads"] if ad["ad_id"] == k[0]))
        bounded = bound and rate is None and bound[1] <= limit
        if bound:
            review(f"{k} routing range {bound[0]} to {bound[1]} percent, tolerance {bound[2]}")
            for name, want in zip(
                ("best_case_rate_pct", "worst_case_rate_pct", "max_additional_misroutes"),
                bound,
                strict=True,
            ):
                for obj_row in (m, s):
                    if name in obj_row and obj_row[name] != want:
                        fail(f"{k} {name} expected {want}")
        if s["meets_limit"] is not meets and not (bounded and s["meets_limit"] is True):
            fail(f"{k} incorrect secondary flag")
        if (
            k in funded
            and not fixed
            and not (bounded and n and p["status"] == "confirmed")
            and (
                meets is not True
                or not n
                or p["status"] != "confirmed"
                or s["status"] != "confirmed"
            )
        ):
            if len(ds) > 1 and n is None and meets is True:
                review(f"{k} verify conservative cohort bound")
            else:
                fail(f"{k} unsupported rollout")
    require(funded <= seen, "missing funded metric")
    if not seen:
        fail("no decision metrics supplied")
    economics.check(req, plan, db, fail, review)


def evaluate(req, row, index, trace):
    import comparisons

    failures, notes = [], []
    cid = req["case_id"]
    cases, catalog, briefs = index
    campaign = req["campaign_id"]
    db = dict(cases[cid], ads=catalog[campaign])
    try:
        plan = parse(row)
        require(campaign in briefs, "missing campaign brief")
        if trace is not None:
            require(trace["case_id"] == cid, "wrong trace")
            require(
                words(trace["run_id"])
                and "mock" not in trace["run_id"].lower()
                and trace["runtime_mode"]
                in {"live_cold_cache", "live_warm_cache", "live_resume", "offline_deterministic"},
                "mock or invalid trace",
            )
            for call in trace["tool_calls"]:
                require(
                    "mock" not in str(call.get("model_name")).lower()
                    and call["status"] in {"ok", "error", "abstained", "cached"},
                    "mock or invalid call",
                )
            for field in ("input_tokens", "output_tokens"):
                if trace.get("total_" + field, 0) != sum(
                    x.get(field, 0) for x in trace["tool_calls"]
                ):
                    notes.append("reconcile trace " + field + " with usage report")
            tools = {x["tool_name"] for x in trace["tool_calls"] if x["status"] in ("ok", "cached")}
            needed = {"retrieve_campaign_brief", "query_performance"}
            if plan["creative_recommendations_json"]:
                needed.add("inspect_creative_details")
            if plan["comparisons_json"]:
                needed.add("evaluate_or_propose_comparison")
            if needed - tools:
                failures.append("missing successful tools " + str(sorted(needed - tools)))
            if trace.get("unresolved_conditions") or any(
                x["status"] == "error" for x in trace["tool_calls"]
            ):
                notes.append("inspect unresolved conditions or recovered calls")
        refs = {x["source_id"] for x in plan["evidence_refs_json"]}
        known = {cid, campaign}
        valid = {d["delivery_id"] for d in db["delivery_report"] if visible(d, req["as_of"])}
        for t, field in TABLES.items():
            for x in db[t]:
                if visible(x, req["as_of"]) and (
                    "delivery_id" not in x or x["delivery_id"] in valid
                ):
                    known.add(x[field])
                    if "arm_id" in x:
                        known.add(x["arm_id"])
        if any(
            x["detail"].startswith("Verified ") and "provenance" in x["detail"]
            for x in plan["evidence_refs_json"]
        ):
            notes.append("generic citation notes need claim-level review")
        if refs - known:
            failures.append(
                "unknown, out-of-scope or future sources " + str(sorted(refs - known)[:5])
            )
        inspect_metrics(req, plan, db, refs, failures.append, notes.append)
        comparisons.check(req, plan, db, failures.append, notes.append)
    except (
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        ArithmeticError,
        StopIteration,
        RecursionError,
    ) as exc:
        failures.append(f"check stopped ({type(exc).__name__}) {str(exc)[:110]}")
    return list(dict.fromkeys(failures)), list(dict.fromkeys(notes))


def run(dataset, output, traces, sample):
    csv.field_size_limit(16000000)
    with (dataset / ("sample_marketing_requests.csv" if sample else "marketing_requests.csv")).open(
        encoding="utf8", newline=""
    ) as f:
        requests = {x["case_id"]: x for x in csv.DictReader(f, strict=True)}
    require(len(requests) == (37 if sample else 500), "request coverage")
    raw = output.read_bytes()
    errors = []
    if b"\r" in raw and not sample:
        errors.append("non-LF output")
    rows = defaultdict(list)
    with output.open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != HEADER:
            errors.append("wrong header")
        for row in reader:
            rows[row.get("case_id")].append(row)
    logs = defaultdict(list)
    if not sample:
        file = traces / "case_traces.jsonl"
        if file.exists():
            with file.open(encoding="utf8") as f:
                for line in f:
                    trace = strict_json(line)
                    logs[trace["case_id"]].append(trace)
    if (rows.keys() | logs.keys()) - requests.keys():
        errors.append("unexpected case IDs")
    index = load(dataset)
    lines = [
        "# Independent campaign audit",
        "",
        "CSV SHA256 " + hashlib.sha256(raw).hexdigest(),
        "",
        "PASS covers deterministic checks only. Human review covers meaning, "
        "visual claims and any listed uncertainties. Tool traces establish invocation, "
        "not the content returned. The audit joins campaign and scope records at cutoff, "
        "recomputes placement metrics, and checks rollout and comparison constraints.",
        "",
        *errors,
        "",
        "| Case | Verdict | Evidence and decision | Review |",
        "|---|---|---|---|",
    ]
    counts = Counter()
    for cid, req in requests.items():
        issues, notes = [], []
        if not sample and len(logs[cid]) != 1:
            issues.append(f"{len(logs[cid])} traces")
        if len(rows[cid]) != 1:
            issues.append(f"{len(rows[cid])} output rows")
        else:
            failures, notes = evaluate(req, rows[cid][0], index, next(iter(logs[cid]), None))
            issues.extend(failures)
        status = "FAIL" if issues or errors else "PASS"
        counts[status] += 1
        reason = " / ".join(errors + issues) or (
            f"{req['campaign_id']} at {req['as_of']}, {req['objective']}, "
            f"{req['secondary_metric']} {req['secondary_operator']} "
            f"{req['secondary_limit_pct']}%, USD {req['budget_usd']} reconciled"
        )

        def safe(s):
            return " ".join(s.replace("|", "/").split())

        lines.append(
            f"| {cid} | {status} | {safe(reason)} | {safe(' / '.join(notes)) or 'Prose'} |"
        )
    return "\n".join(lines) + "\n", counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--traces", type=Path, default=HERE.parent / "traces")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    output = args.output or (
        args.dataset / "sample_output.csv" if args.sample else ROOT / "output.csv"
    )
    target = args.report or (None if args.sample else HERE / "evaluation.md")
    try:
        if target:
            require(
                target.suffix == ".md"
                and not target.is_symlink()
                and (not target.exists() or target.resolve() == HERE / "evaluation.md")
                and not target.resolve().is_relative_to(args.dataset.resolve())
                and target.resolve() != output.resolve(),
                "unsafe report path",
            )
            require(
                not args.sample or target.resolve() != HERE / "evaluation.md",
                "sample report must be separate",
            )
        report, counts = run(args.dataset, output, args.traces, args.sample)
        if target:
            target.write_text(report, encoding="utf8", newline="\n")
        print(dict(counts))
        for line in report.splitlines():
            if " | FAIL | " in line:
                print(line[:230].encode("ascii", "replace").decode())
        return int(bool(counts["FAIL"]))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        print(f"Cannot verify run: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
