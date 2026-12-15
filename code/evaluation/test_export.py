import json
import unittest

import export_sessions as export


class ExportTest(unittest.TestCase):
    def test_redaction(self):
        value = "password=" + "SYNTHETIC" * 3
        blob = json.dumps(dict(content=value, keep="real text")).encode() + b"\n"
        data, n = export.sanitize(blob)
        self.assertGreater(n, 0)
        self.assertNotIn(value.encode(), data)
        self.assertEqual(json.loads(data)["keep"], "real text")
        clean = b'{"x": 1}\n'
        self.assertEqual(export.sanitize(clean), (clean, 0))

    def test_closure(self):
        self.assertFalse(export.closed("codex", {"payload": {"type": "item_completed"}}))
        self.assertTrue(export.closed("codex", {"payload": {"type": "task_complete"}}))

    def test_stage_closed_only(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(export, "ROOT", Path(folder).resolve()),
        ):
            root = export.ROOT
            rel = Path("rollout-test.jsonl")
            source = root / rel
            target = root / "agent-trace" / "codex" / rel
            context = {
                "cwd": root.as_posix(),
                "message": "Independent Evaluator and Delivery Preparation",
            }
            source.write_text(json.dumps(context) + "\n", encoding="utf8")
            export.stage("codex", source, rel, True)
            self.assertFalse(target.exists())
            with source.open("a", encoding="utf8") as f:
                f.write(json.dumps({"payload": {"type": "task_complete"}}) + "\n")
            export.stage("codex", source, rel, False)
            self.assertFalse(target.exists())
            export.stage("codex", source, rel, True)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            export.stage("codex", source, rel, True)
            self.assertEqual((root / "log.txt").read_text().count("staged"), 1)
            target.write_bytes(b"reviewed")
            with self.assertRaises(ValueError):
                export.stage("codex", source, rel, True)
            self.assertEqual(target.read_bytes(), b"reviewed")
