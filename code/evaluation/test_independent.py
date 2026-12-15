import csv
import json
import unittest
from pathlib import Path

import main as audit


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "dataset"
        cls.index = audit.load(root)
        with (root / "sample_marketing_requests.csv").open(encoding="utf8") as f:
            cls.requests = {x["case_id"]: x for x in csv.DictReader(f)}
        with (root / "sample_output.csv").open(encoding="utf8") as f:
            cls.rows = list(csv.DictReader(f))

    def check(self, row):
        req = self.requests[row["case_id"]]
        return audit.evaluate(req, row, self.index, None)[0]

    def test_worked(self):
        for row in self.rows:
            with self.subTest(case=row["case_id"]):
                self.assertEqual(self.check(row), [])

    def test_tamper(self):
        for key, path, value in [
            ("allocations", [0, "allocation_usd"], True),
            ("allocations", [0, "allocation_usd"], 56),
            ("allocations", [0, "ad_variant_id"], "ad_13"),
            ("decision_metrics", [0, "primary", "value"], 99),
            ("decision_metrics", [0, "secondary", "meets_limit"], True),
            ("decision_metrics", [3, "secondary", "value"], 0),
            ("evidence_refs", [0, "source_id"], "secondary-report_05"),
            ("evidence_refs", [0, "source_id"], "case_02"),
            ("comparisons", [0, "arms"], ["fake", "other"]),
        ]:
            row = self.rows[0].copy()
            field = key + "_json"
            items = json.loads(row[field])
            obj = items
            for part in path[:-1]:
                obj = obj[part]
            obj[path[-1]] = value
            row[field] = json.dumps(items, separators=(",", ":"))
            with self.subTest(path=path, value=value):
                self.assertTrue(self.check(row))

    def test_invalid(self):
        for data in ["null", "[true]", "[NaN]", "[{}]", "[ { } ]", '[{"a":1,"a":2}]']:
            self.assertTrue(self.check(dict(self.rows[0], decision_metrics_json=data)))

    def test_blank_decision(self):
        row = dict(
            self.rows[0],
            allocations_json="[]",
            decision_metrics_json="[]",
            unallocated_budget_usd="180",
        )
        self.assertTrue(self.check(row))

    def test_mock_trace(self):
        row = self.rows[0]
        calls = [
            {"tool_name": name, "status": "ok"}
            for name in (
                "retrieve_campaign_brief",
                "query_performance",
                "inspect_creative_details",
                "evaluate_or_propose_comparison",
            )
        ]
        trace = dict(case_id=row["case_id"], run_id="mock", tool_calls=calls, runtime_mode="mock")
        self.assertTrue(audit.evaluate(self.requests[row["case_id"]], row, self.index, trace)[0])

    def test_report(self):
        import sys
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.md"
            with patch.object(sys, "argv", ["audit", "--sample", "--report", str(target)]):
                self.assertEqual(audit.main(), 0)
            self.assertEqual(target.read_text(encoding="utf8").count("| PASS |"), 37)
            bad = Path(folder) / "bad.csv"
            bad.write_text("case_id\nunknown\n", encoding="utf8")
            report, counts = audit.run(audit.ROOT / "dataset", bad, Path(folder), False)
            self.assertEqual(counts["FAIL"], 500)
            self.assertIn("wrong header", report)

    def test_source_authority(self):
        old = {
            "measurement_definition": "Signed review replacing the cumulative snapshot",
            "reported_on": "2026-10-10",
            "count": 3,
        }
        dashboard = {
            "measurement_definition": "Dashboard placeholder",
            "reported_on": "2026-10-11",
            "count": 8,
        }
        self.assertEqual(audit.latest([old, dashboard]), old)

    def test_booking(self):
        fail, review = [], []
        audit.booking(
            {"ad_copy": "Order now", "media_path": "clip.mp4", "cta": "Install Now"},
            {"reason": "The next placement takes caption-only units.", "limit_id": "limit_1"},
            fail.append,
            review.append,
        )
        self.assertTrue(fail)
        fail.clear()
        audit.booking(
            {"ad_copy": "Order now", "media_path": "", "cta": "Install Now"},
            {
                "reason": "Requires the offer explanation in Telugu body copy.",
                "limit_id": "limit_2",
            },
            fail.append,
            review.append,
        )
        self.assertTrue(fail)
