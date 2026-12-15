"""Independent review of spend, comparable alternatives and future test quotes."""

import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from fractions import Fraction
from math import ceil


def unit_value(request, limit, ad_id):
    """Return the signed contribution per unit less any separate incentive."""
    text = request["question"]
    terms = re.search(r"terms published and effective on ([\d-]+)", text, re.I)
    if terms and terms[1] > request["as_of"]:
        text = ""
    price = re.search(
        r"\$(\d+(?:\.\d+)?)(?: per qualifying unit)? for " + re.escape(ad_id) + r"\b", text
    )
    price = price or re.search(r"contribution is \$([\d.]+)", (limit or {}).get("reason", ""), re.I)
    gross = price[1] if price else request.get("outcome_value_usd")
    if gross:
        return float(Fraction(str(gross)) - Fraction(str(request.get("incentive_cost_usd") or 0)))
    return None


def bounds(request, ad):
    """Percent endpoints and remaining error tolerance for a fixed routing audit."""
    text = request["question"]
    if not re.search(r"Spanish variant.{1,3} worst-case", text, re.I):
        return None
    if not re.search(r"\b(prueba|comparte|enlace|pago|cliente)\b", ad.get("ad_copy", ""), re.I):
        return None
    total = re.search(r"fixed (\d+)-checkout cohort", text, re.I)
    audit = re.search(r"records (\d+) misroutes? among the (\d+) adjudicated", text, re.I)
    if not total or not audit:
        return None
    denominator = int(total[1])
    errors, resolved = map(int, audit.groups())
    tolerance = int(denominator * Fraction(request["secondary_limit_pct"]) / 100) - errors
    return (
        errors * 100 / denominator,
        (errors + denominator - resolved) * 100 / denominator,
        tolerance,
    )


def _limits(db, cutoff):
    rows = sorted(db["ad_limits"], key=lambda r: (r["effective_on"], r["reported_on"]))
    return {
        (r["scope_id"], r["ad_id"]): r
        for r in rows
        if max(r["reported_on"], r["effective_on"]) <= cutoff
    }


def _record(rows, delivery, cutoff, **fields):
    def authority(row):
        signed = re.search(
            r"signed (?:review replacing|seven-day reconciliation)",
            row.get("measurement_definition") or "",
            re.I,
        )
        return bool(signed), row["reported_on"]

    current = max(
        (
            r
            for r in rows
            if r["delivery_id"] == delivery
            and r["reported_on"] <= cutoff
            and all(r[k] == v for k, v in fields.items())
        ),
        default=None,
        key=authority,
    )
    return current if current and (current.get("settles_on") or "") <= cutoff else None


def _history(q, db, scopes, chosen, fail):
    """Aggregate only mature histories. Other gates review measurement definitions."""
    minimum = re.search(r"at least (\d+) confirmed outcomes", q["question"], re.I)
    allowed = {
        a["ad_id"]: a
        for a in db["ads"]
        if a["ad_source"] == "campaign" and a["campaign_id"] == q["campaign_id"]
    }
    groups = defaultdict(list)
    for d in db["delivery_report"]:
        key = d["scope_id"], d["ad_id"]
        if key[0] in scopes and key[1] in allowed and d["delivery_date"] <= q["as_of"]:
            groups[key].append(d)
    for key, deliveries in groups.items():
        units, spend, num, den = 0, Fraction(0), 0, 0
        for d in deliveries:
            did = d["delivery_id"]
            out = _record(
                db["outcome_reports"], did, q["as_of"], stage="outcome", event=q["success_event"]
            )
            sec = _record(db["secondary_reports"], did, q["as_of"], metric=q["secondary_metric"])
            bound = bounds(q, allowed[key[1]])
            if bound and not sec:
                if key in chosen and bound[1] > float(q["secondary_limit_pct"]):
                    fail(f"{did} worst-case rate {bound[1]}% exceeds the limit")
                sec = dict(numerator=Fraction(str(bound[1])), denominator=100)
            if "zero live-mode misroutes" in q["question"].lower():
                audit = _record(
                    db["secondary_reports"], did, q["as_of"], metric="live_mode_misrouting_rate"
                )
                if not audit or not audit["denominator"] or audit["numerator"] != 0:
                    if key in chosen:
                        fail(f"{did} lacks clean live-mode audit")
                    break
            if (
                not out
                or out["count"] is None
                or not sec
                or not sec["denominator"]
                or sec["numerator"] is None
            ):
                break
            units += out["count"]
            spend += Fraction(str(d["spend_usd"]))
            num += sec["numerator"]
            den += sec["denominator"]
        else:
            if minimum and units < int(minimum[1]):
                if key in chosen:
                    fail(f"{key} below minimum of {minimum[1]} confirmed outcomes")
                continue
            diff = num * 100 - Fraction(q["secondary_limit_pct"]) * den
            meets = diff <= 0 if q["secondary_operator"] == "<=" else diff >= 0
            if meets and spend > 0 and units > 0:
                yield key, units / spend


def _fixed_options(q, db, scopes, limits, chosen, metrics, fail, review):
    """Enumerate fixed standalone combinations and the exclusive bundled alternative."""
    text = q["question"]
    regions = {s["region"]: s["scope_id"] for s in db["case_scopes"] if s["eligible"]}
    singles = re.findall(
        r"spend \$(\d+) on (ad_\d+) in ([\w ]+) for (\d+) qualifying orders "
        r"from (\d+) installs with (\d+) expected uninstall",
        text,
    )
    bundle = re.findall(r"\$(\d+) on ([\w ]+) (ad_\d+) for (\d+)", text)
    forecasts = re.findall(r"(\d+)(?: uninstalls?)? from (\d+) ([\w ]+?) installs", text)
    counts = {market: (int(total), int(loss)) for loss, total, market in forecasts}
    if (
        len(singles) != 2
        or len(bundle) != 2
        or any(r not in counts or r not in regions for _, r, _, _ in bundle)
        or any(row[2] not in regions for row in singles)
    ):
        review("verify fixed option terms and combined forecast manually")
        return
    standalone = [
        ((regions[region], ad), int(price), int(n), int(total), int(loss))
        for price, ad, region, n, total, loss in singles
    ]
    combined = [
        ((regions[region], ad), int(price), int(n), *counts[region])
        for price, region, ad, n in bundle
    ]
    local = re.search(r"(\d+)% uninstall cap in every funded market", text)
    feasible = [(0, {})]
    selected = {}
    for lines in ([standalone[0]], [standalone[1]], standalone, combined):
        amounts = {key: price for key, price, *_ in lines}
        if sum(amounts.values()) > Fraction(q["budget_usd"]):
            continue
        if any(
            price > scopes[key[0]]
            or (
                limits.get(key, {}).get("max_spend_usd") is not None
                and price > limits[key]["max_spend_usd"]
            )
            for key, price in amounts.items()
        ):
            continue
        if local and any(100 * loss > int(local[1]) * total for *_, total, loss in lines):
            continue
        if 100 * sum(row[4] for row in lines) > Fraction(q["secondary_limit_pct"]) * sum(
            row[3] for row in lines
        ):
            continue
        feasible.append((sum(row[2] for row in lines), amounts))
        if amounts == chosen:
            selected = {key: (units, total, loss) for key, _, units, total, loss in lines}
    optimum = max(score for score, _ in feasible)
    if not any(score == optimum and amounts == chosen for score, amounts in feasible):
        fail(f"unsupported or suboptimal fixed booking, optimum {optimum} qualifying outcomes")
    else:
        review(f"check stated forecast counts against signed booking ({optimum} orders)")
        for metric in metrics:
            key = metric["scope"]["scope_id"], metric["ad_variant_id"]
            if key not in selected:
                continue
            units, total, loss = selected[key]
            primary, secondary = metric["primary"], metric["secondary"]
            if primary["status"] == "projected" and primary["value"] != units:
                fail(f"{key} forecast count should be {units}")
            if secondary["status"] == "projected":
                projected = 100 * loss / total
                if secondary["value"] is None or abs(secondary["value"] - projected) > 0.005001:
                    fail(f"{key} forecast rate should reflect {loss}/{total}")


def _benchmark(q, db, scopes, limits, chosen, shared, shared_cap, metrics, fail, review):
    question = q["question"].lower()
    if "fixed booking options" in question:
        return _fixed_options(q, db, scopes, limits, chosen, metrics, fail, review)
    single = re.search(r"one more \$(\d+) block", question)
    if single and (len(chosen) > 1 or any(x != int(single[1]) for x in chosen.values())):
        fail("one complete block is required for any spend")
    block = "no partial blocks" in question or "full-budget alternatives" in question
    net = q["objective"] == "net_value"
    budget = Fraction(q["budget_usd"])
    if block and len(chosen) > 1:
        fail("only one complete block allowed")
    rates = {}
    sizes = {}
    for key, rate in _history(q, db, scopes, chosen, fail):
        limit = limits.get(key, {})
        cap = limit.get("max_spend_usd")
        if limit.get("remaining_capacity") == 0:
            cap = 0
        if block and (not cap or cap > budget or cap > scopes[key[0]]):
            continue
        amount = Fraction(str(cap)) if cap is not None else budget
        units = int(rate * amount) if block else rate
        if net:
            value = unit_value(q, limit, key[1])
            if value is None:
                review(f"verify unit value for {key}")
                continue
            rates[key] = units * Fraction(str(value)) - (amount if block else 1)
        else:
            rates[key] = units
        sizes[key] = amount
        if block:
            for metric in metrics:
                if (metric["scope"]["scope_id"], metric["ad_variant_id"]) != key:
                    continue
                if metric.get("projected_outcomes", units) != units:
                    fail(f"{key} projected whole outcomes should be {units}")
                primary = metric["primary"]
                if primary["status"] == "projected" and (
                    primary["value"] is None or abs(primary["value"] - float(rates[key])) > 0.005001
                ):
                    fail(f"{key} projected objective should be {float(rates[key]):.2f}")
    if block:
        for key, amount in chosen.items():
            if amount != sizes.get(key):
                fail(f"{key} not a supported full block at the signed price")
        best = max([0, *rates.values()])
        if sum(rates.get(k, 0) for k in chosen) < best or (chosen and best <= 0):
            fail(f"suboptimal indivisible booking, best projected objective {float(best):.2f}")
        return
    # With a single shared group and no scope crossing its boundary the cap
    # hierarchy is nested. Filling highest return first is then exact for
    # the constant-yield relaxation. A visual condition can restrict it.
    remaining = dict(scopes)
    best = Fraction(0)
    for key in sorted(rates, key=rates.get, reverse=True):
        if rates[key] <= 0:
            break
        amount = min(
            sizes[key], remaining[key[0]], budget, shared_cap if key[1] in shared else budget
        )
        remaining[key[0]] -= amount
        if key[1] in shared:
            shared_cap -= amount
        budget -= amount
        best += rates[key] * amount
    actual = sum(rates.get(key, 0) * amount for key, amount in chosen.items())
    if best > actual:
        issue = (
            f"suboptimal at constant historical yield ({float(actual):.3f} vs "
            f"{float(best):.3f} projected), check restrictions"
        )
        uncertain = re.search(
            r"creative|visual|placement review|clearance|audit|artwork|caption|"
            r"screen|video|picture|photo|image|test|opening|handoff|slot|"
            r"crop|footage|copy|pilot|render|shown|specific|eligible unit",
            question,
        )
        if (
            (uncertain and not single)
            or chosen.keys() - rates.keys()
            or any(
                re.search(
                    r"review still open|randomized placement",
                    r.get("measurement_definition") or "",
                    re.I,
                )
                and r["reported_on"] <= q["as_of"]
                for r in db["outcome_reports"]
            )
        ):
            review(issue)
        else:
            fail(issue)


_MONTHS = (
    "January February March April May June July August September October November December"
).split()
_DATE = r"\b(?:\d{4}-\d{2}-\d{2}|(?:" + "|".join(_MONTHS) + r") \d{1,2})\b"


def _day(raw, year):
    if raw[0].isdigit():
        return date.fromisoformat(raw)
    month, day = raw.split()
    return date(int(year), _MONTHS.index(month) + 1, int(day))


def _experiment(q, plan, limits, balance, fail, review):
    question = q["question"]
    notes = " ".join(dict.fromkeys(row["reason"] for row in limits.values()))
    text = question + " " + notes
    arm = re.search(
        r"\$(\d+(?:\.\d+)?)(?: of media)?(?: for each arm| per arm|-per-arm)", text, re.I
    )
    fee = re.search(r"(?:one-time |setup is )\$(\d+(?:\.\d+)?)", text, re.I)
    quotes = {}
    if arm:
        cost = Fraction(arm[1]) * 2 + (Fraction(fee[1]) if fee else 0)
        samples = re.search(
            r"(?:book|takes) (\d+).*?(\d+) available per arm.*?"
            r"(\d+) (?:assigned )?per arm (?:per|each) day",
            notes,
        )
        quotes[cost] = tuple(map(int, samples.groups())) if samples else None
    for kind, cost, n, a, b in re.findall(
        r"(Standard|Accelerated) costs \$(\d+) total, needs (\d+)"
        r"[^.]*(?:has |deliver )(\d+) [^.\d]+(\d+) ",
        notes,
    ):
        available, daily = (a, b) if kind == "Standard" else (b, a)
        quotes[Fraction(cost)] = int(n), int(available), int(daily)
    proposed = [row for row in plan["comparisons_json"] if row.get("status") == "proposed"]
    if quotes and not proposed:
        fail("priced test proposal missing")
    start, deadline = re.search(_DATE, notes), re.search(_DATE, question)
    lag = re.search(r"allow (\d+|one|two|three) (?:more )?days? after delivery", notes, re.I)
    for test in proposed:
        estimate = test.get("estimated_cost_usd")
        if not quotes and estimate is None:
            continue
        if type(estimate) not in (float, int) or estimate < 0:
            fail("missing or invalid test cost")
            continue
        if quotes and estimate not in quotes:
            fail(f"test cost including both arms and fees must match {list(map(float, quotes))}")
        if test.get("available_for_test_usd") != float(balance) or test.get("fits_budget") is not (
            estimate <= balance
        ):
            fail(f"test balance or affordability incorrect, rollout leaves {float(balance):.2f}")
        sample = quotes.get(estimate) or (next(iter(quotes.values())) if len(quotes) == 1 else None)
        if not sample:
            if "fits_deadline" in test and not deadline:
                fail("test deadline claimed without a requested result date")
            continue
        required, available, daily = sample
        if "sample_size_per_arm" in test and test["sample_size_per_arm"] != required:
            fail(f"signed minimum sample is {required} per arm")
        if not any("sample" in k or "per_arm" in k for k in test):
            review(f"verify sample size disclosure ({required} per arm)")
        if "fits_inventory" in test and test["fits_inventory"] is not (required <= available):
            fail("incorrect test inventory feasibility")
        if required > available:
            review(
                f"slot infeasible, verify rejection ({available} available, "
                f"{required} required per arm)"
            )
        if not (start and deadline and lag and daily):
            review("verify test timing from signed terms")
            continue
        year = q["as_of"][:4]
        days = int(lag[1]) if lag[1].isdigit() else {"one": 1, "two": 2, "three": 3}[lag[1].lower()]
        result = _day(start[0], year) + timedelta(days=ceil(required / daily) + days)
        if test.get("fits_deadline") is not (result <= _day(deadline[0], year)):
            fail(f"test deadline incorrect, slot reports {result}")
        for k in (
            "result_date",
            "earliest_result_date",
            "settlement_date",
            "earliest_settled_date",
        ):
            if k in test and test[k] != result.isoformat():
                fail(f"test {k} should be {result}")


def check(request, plan, db, fail, review):
    """Rebuild available constraints from read-only rows for this case."""
    q = request
    budget = Fraction(q["budget_usd"])
    scopes = {
        s["scope_id"]: Fraction(str(s["max_spend_usd"]))
        if s["max_spend_usd"] is not None
        else budget
        for s in db["case_scopes"]
        if s["eligible"]
    }
    limits = _limits(db, q["as_of"])
    chosen, totals = Counter(), Counter()
    for entry in plan["allocations_json"]:
        scope, ad = entry["scope"]["scope_id"], entry["ad_variant_id"]
        amount = Fraction(str(entry["allocation_usd"]))
        chosen[scope, ad] += amount
        totals[scope] += amount
        if scope not in scopes or totals[scope] > scopes[scope]:
            fail(f"{scope} ineligible or exceeds scope cap")
        limit = limits.get((scope, ad), {})
        cap = limit.get("max_spend_usd")
        if limit.get("remaining_capacity") == 0 or (cap is not None and chosen[scope, ad] > cap):
            fail(f"{scope}/{ad} exceeds effective ad cap or capacity")
    balance = budget - sum(totals.values())
    if balance < 0 or balance != Fraction(str(plan["unallocated_budget_usd"])):
        fail("budget does not reconcile to rollout")
    shared = set()
    shared_cap = budget
    group = re.search(r"shared cap covers (ad_\d+) and (ad_\d+)", q["question"], re.I)
    if group:
        shared.update(group.groups())
        current = max(
            (
                (day, Fraction(cap))
                for day, cap in re.findall(
                    r"shared cap published and effective on ([\d-]+) (?:was|is) \$(\d+)",
                    q["question"],
                    re.I,
                )
                if day <= q["as_of"]
            ),
            default=None,
        )
        if current:
            shared_cap = current[1]
            if sum(v for (_, ad), v in chosen.items() if ad in shared) > shared_cap:
                fail(f"shared cap of {shared_cap} exceeded")
        else:
            review("verify shared spend limit")
    _experiment(q, plan, limits, balance, fail, review)
    _benchmark(
        q,
        db,
        scopes,
        limits,
        chosen,
        shared,
        shared_cap,
        plan["decision_metrics_json"],
        fail,
        review,
    )
