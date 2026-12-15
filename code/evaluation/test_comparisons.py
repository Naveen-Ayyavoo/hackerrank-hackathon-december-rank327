"""Regression checks using official worked answers and deliberately broken copies."""

import csv
import json
import sqlite3
import unittest
from contextlib import closing
from copy import deepcopy
from pathlib import Path

if __package__:
    from . import comparisons
else:
    import comparisons

DATA = Path(__file__).resolve().parents[2] / "dataset"


def records(name):
    with (DATA / name).open(encoding="utf8", newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def table(name):
    uri = (DATA / f"{name}.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(f"SELECT * FROM {name}")]


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests = records("sample_marketing_requests.csv")
        cls.answers = records("sample_output.csv")
        cls.tables = {
            name: table(name)
            for name in (
                "case_scopes",
                "delivery_report",
                "ads",
                "ab_tests",
                "outcome_reports",
                "secondary_reports",
                "video_segment_metrics",
            )
        }

    def load(self, cid):
        self.req = self.requests[cid].copy()
        self.plan = {
            k: json.loads(v) if k.endswith("_json") else v for k, v in self.answers[cid].items()
        }
        scopes = [r for r in self.tables["case_scopes"] if r["case_id"] == cid]
        scope_ids = {r["scope_id"] for r in scopes}
        ids = {
            d["delivery_id"] for d in self.tables["delivery_report"] if d["scope_id"] in scope_ids
        }
        self.db = {
            k: [dict(d) for d in rows if d.get("delivery_id") in ids]
            for k, rows in self.tables.items()
        }
        self.db["case_scopes"] = scopes
        self.db["ads"] = [
            a for a in self.tables["ads"] if a["campaign_id"] == self.req["campaign_id"]
        ]

    def run_check(self):
        failures, self.review = [], []
        comparisons.check(self.req, self.plan, self.db, failures.append, self.review.append)
        return " ".join(failures)

    def test_official(self):
        self.assertEqual(37, len(self.answers))
        for cid in self.answers:
            with self.subTest(cid=cid):
                self.load(cid)
                self.assertEqual("", self.run_check())

    def test_arm_integrity(self):
        self.load("case_01")
        item = self.plan["comparisons_json"][0]
        original = deepcopy(item)
        for change in (
            {"arms": ["arm_02", "arm_02"]},
            {"comparison_id": "bogus"},
            {"held_fixed": ["CTA", "video attached versus text only"]},
        ):
            item.update(original | change)
            self.assertTrue(self.run_check(), change)
        item.update(original)
        self.db["ab_tests"][0]["reported_on"] = "2035-01-01"
        self.assertTrue(self.run_check())

    def test_omissions_and_assumptions(self):
        self.load("case_01")
        self.plan["comparisons_json"].pop(0)
        self.assertTrue(self.run_check())
        self.load("case_01")
        self.plan["comparisons_json"][0]["finding"] = "B wins."
        self.assertTrue(self.run_check())
        self.load("case_01")
        self.plan["comparisons_json"][1]["arms"] = ["same", "Same "]
        self.assertTrue(self.run_check())

    def test_wrong_segment(self):
        self.load("case_01")
        creative = self.plan["creative_recommendations_json"][0]
        creative["ad_variant_id"] = "ad_12"
        self.assertTrue(self.run_check())
        creative["ad_variant_id"] = "ad_13"
        creative["reference"] = "00:44-00:55"
        self.assertTrue(self.run_check())

    def test_creative_references(self):
        self.load("case_636")
        creative = self.plan["creative_recommendations_json"][0]
        creative["source_id"] = "ad_999999"
        self.assertTrue(self.run_check())
        creative["source_id"] = "ad_139"
        creative["reference"] = "A fabricated phrase."
        self.assertFalse(self.run_check())
        self.assertTrue(any("copy" in msg for msg in self.review))
        creative["ad_variant_id"] = "fake"
        self.assertTrue(self.run_check())

    def test_misreported_results(self):
        self.load("case_01")
        item = self.plan["comparisons_json"][0]
        item["finding"] = item["finding"].replace("12%", "1%")
        self.assertTrue(self.run_check())

    def test_missing_explicit_proposal(self):
        self.load("case_01")
        self.plan["comparisons_json"].pop()
        self.assertTrue(self.run_check())

    def test_conditional_zero_is_not_pending(self):
        self.load("case_01")
        self.req["question"] = (
            "Recommend a follow-up creative test for ad_13 only if "
            "the current cohort has a settled count of zero."
        )
        rows = [
            r
            for r in self.db["outcome_reports"]
            if r["stage"] == "outcome" and r["delivery_id"] == "delivery_03"
        ]
        rows[0]["count"] = None
        self.assertTrue(self.run_check())
        rows[0]["count"] = 0
        self.assertFalse(self.run_check())
        self.plan["comparisons_json"].pop()
        self.assertTrue(self.run_check())

    def test_split_and_confounding(self):
        self.load("case_01")
        self.db["ab_tests"].append(self.db["ab_tests"][1] | {"delivery_id": "delivery_03"})
        self.assertTrue(self.run_check())
        self.load("case_01")
        self.plan["comparisons_json"][0]["held_fixed"] = ["media asset"]
        self.assertTrue(self.run_check())


if __name__ == "__main__":
    unittest.main()
