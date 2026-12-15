"""Exercise packaging entirely within temporary directories."""

import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import delivery as d


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, name, data):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data.encode())

    def test_secrets_do_not_get_echoed(self):
        for value in [
            "sk-" + "a" * 40,
            "Bearer " + "b" * 30,
            "password=" + "c" * 20,
            "UOCA_API_KEY=" + "x" * 22,
            json.dumps({"token": "j" * 30}),
            "-----BEGIN " + "RSA PRIVATE KEY-----",
            "Cookie: sid=" + "g" * 20,
        ]:
            with self.subTest(kind=value[:3]), self.assertRaises(ValueError) as error:
                d.scan("trace", value.encode())
            self.assertNotIn(value, str(error.exception))

    def test_source_allowlist(self):
        for name in d.SOURCES:
            self.put("code/" + name, "# source\n")
        for name in (
            ".env",
            ".checkpoints/x.jsonl",
            "agent/other.zip",
            "agent/stale.py",
            ".dev_runs/trace.jsonl",
            "__pycache__/x.pyc",
        ):
            self.put("code/" + name, "forbidden")
        self.assertEqual(set(d.sources(self.root)), set(d.SOURCES))
        self.put("code/main.py", "")
        with self.assertRaises(ValueError):
            d.sources(self.root)

    def test_transcript_layout(self):
        self.put(
            "log.txt",
            "SESSION START\nUser Prompt:\na\nAgent Response Summary:\nb\n"
            "Actions:\nc\nContext:\nd\n",
        )
        codex = "agent-trace/codex/rollout-example.jsonl"
        anti = "agent-trace/antigravity/session/.system_generated/logs/transcript.jsonl"
        self.put(codex, '{"type":"event"}\n')
        with self.assertRaises(ValueError):
            d.transcript(self.root)
        self.put(anti, '{"type":"event"}\n')
        with zipfile.ZipFile(io.BytesIO(d.transcript(self.root))) as outer:
            self.assertEqual(set(outer.namelist()), {"log.txt", "agent-trace.zip"})
            with zipfile.ZipFile(io.BytesIO(outer.read("agent-trace.zip"))) as inner:
                self.assertEqual(set(inner.namelist()), {codex, anti})
        self.put("agent-trace/codex/auth.json", "{}")
        with self.assertRaises(ValueError):
            d.transcript(self.root)

    def test_zip_integrity_and_paths(self):
        payload = {"agent/a.py": b"ok"}
        self.assertEqual(d.unpack(d.archive(payload), self.root, payload), None)
        self.assertEqual((self.root / "agent/a.py").read_bytes(), b"ok")
        for bad in ["../escape", "/abs", "C:/x", "bad\\name", "CON", "x:secret"]:
            with self.assertRaises(ValueError):
                d.archive({bad: b"x"})

    report = """
- **Is Mock**: `False`
- **Providers**: provider
- **Models**: model
- **Requests in Run**: 500
- **Model Calls**: 2 (live=2, cache_hits=0, mock=0)
- **Input Tokens**: 600
- **Output Tokens**: 400
- **Total Tokens**: 1000
- **Average Tokens per Request**: 2.0000
- **Estimated Total Cost (USD)**: $0.500000
- **Estimated Cost per Request (USD)**: $0.001000
## Per-Model Breakdown
| provider | `model` | 2 | 0 | 600 | 400 | 1000 | $0.500000 |
"""

    def test_json_contract(self):
        d.json_cell('[{"field":"text with spaces"}]')
        for cell in ("{}", "[1]", '[{"x":NaN}]', '[{"x":1,"x":2}]', "[ {} ]", "[\n{}]"):
            with self.assertRaises(ValueError):
                d.json_cell(cell)

    def test_usage(self):
        report = self.report
        d.usage(report)
        for old, new in [
            ("500\n", "499\n"),
            ("False", "True"),
            ("400\n", "200\n"),
            ("mock=0", "mock=1"),
            ("2.0000", "1.0000"),
            ("0.001000", "0.002000"),
            ("| 2 |", "| 3 |"),
        ]:
            with self.assertRaises(ValueError):
                d.usage(report.replace(old, new))

    def stage_run(self):
        ids = [f"case_{i}" for i in range(500)]
        self.put("dataset/marketing_requests.csv", "case_id\n" + "\n".join(ids) + "\n")
        self.put("dataset/output.csv", "case_id,rationale\n")
        output = "case_id,rationale\n" + "".join(f"{cid},fixture\n" for cid in ids)
        self.put("output.csv", output)
        self.put(
            "code/" + d.EVAL,
            "CSV SHA256 "
            + hashlib.sha256(output.encode()).hexdigest()
            + "\n"
            + "".join(f"| {cid} | PASS | fixture |\n" for cid in ids),
        )
        self.put("code/" + d.USAGE, self.report)
        self.put(
            "code/" + d.TRACE,
            "".join(
                json.dumps(
                    dict(
                        case_id=cid,
                        runtime_mode="live_cold_cache",
                        run_id="synthetic",
                        tool_calls=[{"tool": "fixture"}],
                    )
                )
                + "\n"
                for cid in ids
            ),
        )

    def test_run_coverage(self):
        self.stage_run()
        d.evidence(self.root)
        for name, old, new in [
            ("output.csv", "case_1,", "case_2,"),
            ("output.csv", "fixture", "changed"),
            ("code/" + d.TRACE, "case_1", "case_2"),
            ("code/" + d.TRACE, "live_cold_cache", "offline_deterministic"),
            ("code/" + d.EVAL, "case_1 ", "case_2 "),
            ("code/" + d.EVAL, "PASS", "FAIL"),
        ]:
            file = self.root / name
            before = file.read_text()
            self.put(name, before.replace(old, new, 1))
            with self.subTest(name=name), self.assertRaises(ValueError):
                d.evidence(self.root)
            self.put(name, before)

    def test_release_round_trip(self):
        self.stage_run()
        for name in d.SOURCES:
            self.put("code/" + name, "# source\n")
        self.put("code/requirements.txt", "pip>=1.0.0\n")
        self.put(
            "code/evaluation/main.py",
            "from pathlib import Path\nimport sys\nif '--report' in sys.argv:\n"
            "    Path('reproduced.md').write_bytes("
            "Path('code/evaluation/evaluation.md').read_bytes())",
        )
        self.put(
            "log.txt",
            "SESSION START\nUser Prompt:\nu\nAgent Response Summary:\na\n"
            "Actions:\na\nContext:\nc\n",
        )
        self.put("agent-trace/codex/rollout-fixture.jsonl", '{"test":1}\n')
        self.put(
            "agent-trace/antigravity/session/.system_generated/logs/transcript.jsonl",
            '{"test":1}\n',
        )
        with (
            patch.object(d, "__file__", str(self.root / "code/evaluation/delivery.py")),
            patch.object(d.sys, "argv", ["delivery.py", "--write-reviewed"]),
            redirect_stdout(io.StringIO()),
        ):
            d.main()
        with zipfile.ZipFile(self.root / "code.zip") as z:
            self.assertEqual(set(z.namelist()), set(d.SOURCES) | {d.EVAL, d.TRACE, d.USAGE})
        self.assertTrue(zipfile.is_zipfile(self.root / "chat_transcript.zip"))

    def test_reviewed_failures(self):
        self.stage_run()
        p = self.root / "code" / d.EVAL
        self.put("code/" + d.EVAL, p.read_text().replace("PASS", "FAIL", 1))
        with self.assertRaises(ValueError):
            d.evidence(self.root)
        d.evidence(self.root, True)
        d.publish(self.root, b"code", None)
        self.assertFalse((self.root / "chat_transcript.zip").exists())
        d.publish(self.root, None, b"chat")
        self.assertEqual((self.root / "chat_transcript.zip").read_bytes(), b"chat")

    def test_no_overwrite(self):
        self.put("code.zip", "existing")
        with self.assertRaises(FileExistsError):
            d.publish(self.root, b"code", b"chat")
        self.assertFalse((self.root / "chat_transcript.zip").exists())


if __name__ == "__main__":
    unittest.main()
