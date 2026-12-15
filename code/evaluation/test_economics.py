"""Independent synthetic challenges and official example regressions."""

import csv
import json
import sqlite3
import unittest
from pathlib import Path

if __package__:
    from .economics import bounds, check, unit_value
else:
    from economics import bounds, check, unit_value


class Economics(unittest.TestCase):
    def setUp(self):
        self.q = dict(
            budget_usd="100",
            as_of="2026-01-25",
            question="",
            objective="cost_per_outcome",
            secondary_metric="loss",
            secondary_operator="<=",
            secondary_limit_pct="10",
            success_event="sale",
            campaign_id="brand",
        )
        self.db = dict(
            case_scopes=[dict(scope_id="s", eligible=1, max_spend_usd=100)],
            ads=[],
            delivery_report=[],
            outcome_reports=[],
            secondary_reports=[],
            ad_limits=[],
        )
        for ad, units in (("ad_1", 20), ("ad_2", 10)):
            self.db["ads"].append(dict(ad_id=ad, ad_source="campaign", campaign_id="brand"))
            self.db["delivery_report"].append(
                dict(
                    ad_id=ad,
                    scope_id="s",
                    delivery_id=ad,
                    spend_usd=100,
                    delivery_date="2026-01-01",
                )
            )
            record = dict(delivery_id=ad, reported_on="2026-01-20", settles_on=None)
            self.db["outcome_reports"].append(
                dict(**record, stage="outcome", event="sale", count=units)
            )
            self.db["secondary_reports"].append(
                dict(**record, metric="loss", numerator=1, denominator=10)
            )
        self.plan = dict(comparisons_json=[], decision_metrics_json=[])

    def assess(self, a=100, b=0):
        self.plan["allocations_json"] = [
            dict(scope=dict(scope_id="s"), ad_variant_id=f"ad_{n}", allocation_usd=x)
            for n, x in enumerate((a, b), 1)
            if x
        ]
        self.plan["unallocated_budget_usd"] = 100 - a - b
        errors, warnings = [], []
        check(self.q, self.plan, self.db, errors.append, warnings.append)
        self.warnings = warnings
        return " ".join(errors)

    def limit(self, cap, reason="", date="2026-01-22", ad="ad_1"):
        self.db["ad_limits"].append(
            dict(
                scope_id="s",
                ad_id=ad,
                effective_on=date,
                reported_on="2026-01-21",
                reason=reason,
                max_spend_usd=cap,
            )
        )

    def test_prices_and_shared_limit(self):
        self.q["question"] = (
            "The shared cap covers ad_1 and ad_2 together. "
            "The shared cap published and effective on 2026-01-20 was $95. "
            "The shared cap published and effective on 2026-01-23 is $85."
        )
        self.limit(100, date="2026-02-01")
        self.limit(80)
        self.assertIn("shared", self.assess(80, 20))
        self.assertIn("cap", self.assess(85))
        self.assertEqual(self.assess(80, 5), "")

    def test_dominance_and_threshold(self):
        self.assertIn("optimal", self.assess(0, 100))
        self.assertEqual(self.assess(), "")
        self.q["question"] = "Require at least 12 confirmed outcomes"
        self.assertIn("minimum", self.assess(0, 100))
        self.db["secondary_reports"][0]["numerator"] = 2
        self.assertEqual(self.assess(0), "")

    def test_indivisible(self):
        self.q.update(question="No partial blocks.", objective="max_confirmed_outcomes")
        self.limit(40)
        self.limit(100, ad="ad_2")
        self.assertIn("block", self.assess(40, 60))
        self.assertIn("optimal", self.assess(40))
        self.assertEqual(self.assess(0, 100), "")

    def test_finance(self):
        self.q.update(
            question="The reservations are full-budget alternatives.",
            objective="net_value",
            incentive_cost_usd="1",
        )
        self.limit(100, "Contribution is $5.00 per qualifying order")
        self.limit(100, "Contribution is $12.00 per qualifying order", ad="ad_2")
        self.assertIn("optimal", self.assess())
        self.assertEqual(self.assess(0, 100), "")
        self.q["question"] = "$25 per qualifying unit for ad_2"
        self.assertEqual(unit_value(self.q, {}, "ad_2"), 24)

    def test_timing(self):
        self.limit(
            50,
            "The test slot is January 28. Media is $22 for each arm and setup is $6 once. "
            "Each arm must book 15 distinct eligible recipients, with 34 available per arm in "
            "total and 18 assigned per arm per day. Allow two days after delivery.",
        )
        self.q["question"] = "Can both arms report by January 30?"
        self.assertIn("test", self.assess(50, 50))
        proposal = dict(
            status="proposed",
            estimated_cost_usd=44,
            fits_budget=True,
            available_for_test_usd=50,
            fits_deadline=True,
            sample_size_per_arm=15,
        )
        self.plan["comparisons_json"].append(proposal)
        self.assertIn("deadline", self.assess(50, 50))
        self.assertIn("cost", self.assess(50, 50))
        proposal.update(
            estimated_cost_usd=50, fits_budget=False, available_for_test_usd=0, fits_deadline=False
        )
        self.assertEqual(self.assess(50, 50), "")

    def test_elliptical_price(self):
        self.q.update(
            objective="net_value",
            question=(
                "one more $100 block. The signed contribution terms published and effective "
                "on 2026-01-23 are $9 per qualifying unit for ad_1 and $21 for ad_2."
            ),
        )
        self.assertEqual(unit_value(self.q, {}, "ad_2"), 21)
        self.assertIn("block", self.assess(50, 50))
        self.assertIn("optimal", self.assess())
        self.assertEqual(self.assess(0, 100), "")

    def test_signed_option_projection(self):
        self.db["case_scopes"][0]["region"] = "East"
        self.db["case_scopes"].append(
            dict(region="West", eligible=1, scope_id="w", max_spend_usd=55)
        )
        self.q["question"] = (
            "The signed media plan offers three fixed booking options. "
            "East: spend $50 on ad_1 in East for 8 qualifying orders from 20 installs "
            "with 3 expected uninstalls. West: spend $50 on ad_2 in West for 7 qualifying "
            "orders from 20 installs with 1 expected uninstall. Two-market bundle: spend "
            "$32 on East ad_1 for 7 qualifying orders and $41 on West ad_2 for 6. "
            "The bundle projects 1 uninstall from 12 East installs and 1 from 14 West installs."
        )
        self.assess(50, 50)
        self.plan["allocations_json"][1]["scope"]["scope_id"] = "w"
        errors = []
        check(self.q, self.plan, self.db, errors.append, self.warnings.append)
        self.assertFalse(errors)
        self.q["question"] += " There is also a 12% uninstall cap in every funded market."
        check(self.q, self.plan, self.db, errors.append, self.warnings.append)
        self.assertIn("booking", " ".join(errors))
        self.plan["allocations_json"][0]["allocation_usd"] = 32
        self.plan["allocations_json"][1]["allocation_usd"] = 41
        self.plan["unallocated_budget_usd"] = 27
        errors.clear()
        check(self.q, self.plan, self.db, errors.append, self.warnings.append)
        self.assertFalse(errors)
        self.plan["decision_metrics_json"] = [
            dict(
                ad_variant_id="ad_1",
                scope={"scope_id": "s"},
                primary=dict(status="projected", value=8),
                secondary=dict(status="projected", value=9.5),
            )
        ]
        check(self.q, self.plan, self.db, errors.append, self.warnings.append)
        self.assertIn("forecast count", " ".join(errors))
        self.assertIn("forecast rate", " ".join(errors))

    def test_local_secondary_floor_and_visual_uncertainty(self):
        self.q.update(
            secondary_operator=">=",
            secondary_limit_pct="10",
            question="Require zero live-mode misroutes in the separate review.",
        )
        self.assertIn("audit", self.assess())
        self.q["question"] = "Consider the creative image and choose a treatment."
        self.assertEqual(self.assess(0, 100), "")
        self.assertTrue(any("historical yield" in msg for msg in self.warnings))
        self.limit(100)
        self.db["ad_limits"][0]["remaining_capacity"] = 0
        self.assertIn("capacity", self.assess())
        self.assertIn("scope cap", self.assess(90, 11))
        self.assertIn("budget", self.assess(90, 11))

    def test_slot_inventory(self):
        self.limit(
            60,
            "Start February 22 and allow two more days after delivery. "
            "Standard costs $28 total, needs 24 assigned users per arm, has 30 "
            "available per arm in total, and delivers 12 per arm per day. "
            "Accelerated costs $22 total, needs 16 per arm, can deliver 16 per arm "
            "per day, and has 13 approved unique users per arm in total.",
        )
        self.q["question"] = "Choose the largest slot by February 25."
        self.plan["comparisons_json"] = [
            dict(
                status="proposed",
                estimated_cost_usd=22,
                available_for_test_usd=40,
                fits_budget=True,
                fits_deadline=True,
                fits_inventory=True,
            )
        ]
        self.assertIn("inventory", self.assess(60))
        self.plan["comparisons_json"][0].update(estimated_cost_usd=28)
        self.assertIn("deadline", self.assess(60))

    def test_fixed_audit_bounds(self):
        self.q.update(
            question="Spanish variant's worst-case rate. It covers a fixed "
            "100-checkout cohort: 98 have been adjudicated and two are unresolved. "
            "The audit handoff records 0 misroutes among the 98 adjudicated checkouts.",
            secondary_limit_pct="2",
        )
        ad = self.db["ads"][0]
        ad["ad_copy"] = "Prueba el enlace en modo de prueba."
        self.db["secondary_reports"][0].update(
            settles_on="2026-02-20", denominator=100, numerator=None
        )
        self.db["secondary_reports"][1].update(denominator=100)
        self.assertEqual(bounds(self.q, ad), (0, 2, 2))
        self.assertIsNone(bounds(self.q, self.db["ads"][1]))
        self.assertEqual(self.assess(), "")
        self.q["question"] = self.q["question"].replace("0 misroutes", "1 misroutes")
        self.assertEqual(bounds(self.q, ad), (1, 3, 1))
        self.assertIn("worst", self.assess())
        self.assertEqual(self.assess(0, 100), "")

    def test_signed_supersedes_dashboard(self):
        out = self.db["outcome_reports"][0]
        out["measurement_definition"] = "Signed seven-day reconciliation."
        self.db["outcome_reports"].append(
            dict(
                out,
                count=0,
                reported_on="2026-01-21",
                measurement_definition="Dashboard placeholder.",
            )
        )
        self.assertIn("optimal", self.assess(0, 100))

    def test_worked_examples(self):
        path = Path(__file__).resolve().parents[2] / "dataset"

        def records(name):
            with (path / name).open(encoding="utf-8", newline="") as f:
                return {r["case_id"]: r for r in csv.DictReader(f)}

        data = {}
        for name in self.db:
            con = sqlite3.connect((path / (name + ".sqlite")).as_uri() + "?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            data[name] = list(map(dict, con.execute(f"select * from {name}")))
            con.close()
        answers = records("sample_output.csv")
        for case, request in records("sample_marketing_requests.csv").items():
            with self.subTest(case=case):
                raw = answers[case]
                plan = {k: json.loads(v) if k.endswith("_json") else v for k, v in raw.items()}
                plan["unallocated_budget_usd"] = float(plan["unallocated_budget_usd"])
                ids = {s["scope_id"] for s in data["case_scopes"] if s["case_id"] == case}
                db = {
                    k: [r for r in rows if "scope_id" not in r or r["scope_id"] in ids]
                    for k, rows in data.items()
                }
                errors = []
                check(request, plan, db, errors.append, lambda message: None)
                self.assertFalse(errors, errors)
