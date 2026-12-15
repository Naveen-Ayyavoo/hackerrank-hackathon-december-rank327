"""Stage only project-matched structured exports. Originals stay untouched."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from delivery import SECRET, require, scan

ROOT = Path(__file__).resolve().parents[2]


def closed(tool, record):
    if tool == "codex":
        return record.get("payload", {}).get("type") == "task_complete"
    return record.get("source") == "MODEL" and record.get("status") == "DONE"


def sanitize(blob):
    count = 0

    def clean(value):
        nonlocal count
        if isinstance(value, str):
            value, n = SECRET.subn("[REDACTED]", value)
            count += n
        elif isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [clean(x) for x in value]
        return value

    lines = []
    for raw in blob.splitlines(keepends=True):
        before = count
        obj = clean(json.loads(raw))
        if count != before:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf8") + b"\n"
        lines.append(raw)
    data = b"".join(lines)
    scan("staged transcript", data)
    return data, count


def candidates():
    base = Path.home()
    sessions = Path(os.environ.get("CODEX_HOME", base / ".codex")) / "sessions"
    for p in sessions.glob("2026/12/1[23]/rollout-*.jsonl"):
        yield "codex", p, Path(p.name)
    for p in (base / ".gemini").glob(
        "antigravity*/brain/*/.system_generated/logs/transcript.jsonl"
    ):
        if p.stat().st_mtime >= datetime(2026, 12, 12).timestamp():
            yield "antigravity", p, p.relative_to(p.parents[3])


def stage(tool, p, rel, write):
    require(not p.is_symlink(), "linked session")
    blob = p.read_bytes()
    text = blob.decode("utf8").lower().replace("\\\\", "/").replace("\\", "/")
    if ROOT.as_posix().lower() not in text:
        return
    if tool == "codex" and "independent evaluator and delivery preparation" not in text:
        return
    if not closed(tool, json.loads(blob.splitlines()[-1])):
        print("Still open or incomplete", rel)
        return
    data, n = sanitize(blob)
    print("Candidate", rel, "redactions", n)
    if not write:
        return
    dest = ROOT / "agent-trace" / tool / rel
    require(dest.resolve() == dest and not dest.is_symlink(), "unsafe trace path")
    require(p.read_bytes() == blob, "session changed during export")
    if dest.exists():
        require(dest.read_bytes() == data, f"stale or previously edited export {rel}")
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        f.write(data)
    with (ROOT / "log.txt").open("a", encoding="utf8", newline="\n") as f:
        f.write(
            f"\n- {datetime.now().astimezone().isoformat()} staged {tool}/{rel.as_posix()}"
            f" with {n} possible credential patterns redacted in the copy only.\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed-codex", action="store_true")
    parser.add_argument("--all-closed", action="store_true", help="Only after all sessions close")
    args = parser.parse_args()
    for tool, p, rel in candidates():
        if args.completed_codex and tool != "codex":
            continue
        stage(tool, p, rel, args.completed_codex or args.all_closed)


if __name__ == "__main__":
    main()
