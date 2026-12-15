"""Local delivery preflight. No production runs, edits to CSV or automatic uploads."""

import argparse
import csv
import hashlib
import io
import json
import ntpath
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

SOURCES = (
    "main.py",
    "README.md",
    ".env.example",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    *(
        f"agent/{name}.py"
        for name in (
            "__init__",
            "ai_compiler",
            "ai_media",
            "api",
            "batching",
            "compiler",
            "composer",
            "evidence",
            "ingestion",
            "knowledge",
            "llm_client",
            "media",
            "models",
            "prompts",
            "solver",
            "tools",
            "usage",
        )
    ),
    *(
        f"prompts/{name}.txt"
        for name in (
            "ai01_l_limit",
            "ai01_q_question",
            "ai02a_visual_card",
            "ai02b_predicate_eval",
            "ai02c_omission_fallback",
            "ai03_plan_composer",
        )
    ),
    "evaluation/main.py",
    "evaluation/economics.py",
    "evaluation/comparisons.py",
)
TRACE = "traces/case_traces.jsonl"
EVAL = "evaluation/evaluation.md"
USAGE = "evaluation/usage_report.md"
SECRET = re.compile(
    r"-----BEGIN (?:\w+ )*PRIVATE KEY-----|"
    r"\b(?:sk-[\w-]{20,}|AIza[\w-]{32,}|gh[pousr]_[\w-]{25,}|github_pat_[\w-]{30,}|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|xox[baprs]-[\w-]{16,}|eyJ[\w-]+\.[\w-]+\.[\w-]+)|"
    r"\bbearer\s+[\w./+=-]{12,}|https?://[^/\s:@]+:[^/\s@]+@|"
    r"""(?:api[_-]?key|password|passwd|secret|token|cookie|authorization)["']?[ \t]*[:=][ \t]*"""
    r"(?!days_match\.group\(|_env_str\(|self\.config\.api_key,)"
    r"""["']?(?!\s*(?:redacted|REDACTED|your[_-]))[a-zA-Z0-9+/_.~=-]{8,}""",
    re.I,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scan(name, data):
    content = data.decode("utf-8")
    require(content.strip() and "\x00" not in content, f"empty or binary file {name}")
    match = SECRET.search(content.replace('\\"', '"'))
    if match:
        line = content.count("\n", 0, match.start()) + 1
        raise ValueError(f"possible credential in {name} near line {line}")
    return content


def read(root, name):
    p = root / name
    require(p.resolve() == root.resolve() / name and p.is_file(), f"missing or linked {name}")
    data = p.read_bytes()
    content = scan(name, data)
    if name.endswith(".env.example"):
        for line in content.splitlines():
            if re.match(r"(?i)^\s*\w*(key|token|password|secret)\s*=", line):
                require(not line.split("=", 1)[1].strip(), "credential template must be blank")
    return data


def sources(root):
    return {name: read(root / "code", name) for name in SOURCES}


def archive(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            require(
                all(
                    re.fullmatch(r"[a-zA-Z0-9_.-]+", part)
                    and not part.endswith(".")
                    and not ntpath.isreserved(part)
                    for part in name.split("/")
                ),
                "unsafe member path",
            )
            z.writestr(name, data)
    with zipfile.ZipFile(buf) as z:
        require(
            z.namelist() == list(files) and all(z.read(k) == v for k, v in files.items()),
            "ZIP readback mismatch",
        )
    return buf.getvalue()


def unpack(blob, target, expected):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        require(z.namelist() == list(expected), "unexpected ZIP layout")
        for key, value in expected.items():
            file = target / key
            require(file.resolve().is_relative_to(target.resolve()), "unsafe target")
            file.parent.mkdir(exist_ok=True, parents=True)
            with file.open("xb") as f:
                f.write(z.read(key))
            require(file.read_bytes() == value, "extracted file mismatch")


def transcript(root):
    log = read(root, "log.txt")
    for key in (
        b"SESSION START",
        b"User Prompt:",
        b"Agent Response Summary:",
        b"Actions:",
        b"Context:",
    ):
        require(key in log, "incomplete log")
    require(b"\r" not in log, "log must use LF")
    files = {}
    for path in sorted((root / "agent-trace").rglob("*")):
        require(not path.is_symlink() and not path.is_junction(), "linked transcript member")
        if path.is_dir():
            continue
        name = path.relative_to(root).as_posix()
        require(
            re.fullmatch(
                r"agent-trace/(?:codex/(?:[\d-]+/)*rollout-[\w-]+\.jsonl|"
                r"antigravity/[\w-]+/\.system_generated/logs/transcript\.jsonl|"
                r"claude-code/(?:[\w-]+/)*[\w-]+\.jsonl|opencode/[\w-]+\.json)",
                name,
            )
            and path.name.lower() not in {"auth.json", "config.json", "settings.json"},
            "unexpected transcript member",
        )
        data = read(root, name)
        for line in data.splitlines() if name.endswith(".jsonl") else [data]:
            record = json.loads(line)
            require(isinstance(record, dict), f"invalid export in {name}")
            scan(name, json.dumps(record, ensure_ascii=False).encode())
        files[name] = data
    for tool in ("codex", "antigravity"):
        require(
            any(name.startswith(f"agent-trace/{tool}/") for name in files),
            f"missing {tool} exports",
        )
    return archive({"log.txt": log, "agent-trace.zip": archive(files)})


def usage(text):
    fields = dict(re.findall(r"^- \*\*(.*?)\*\*: (.+)$", text, re.M))

    def number(key):
        return Decimal(fields[key].removeprefix("$"))

    require(
        fields["Is Mock"] == "`False`" and number("Requests in Run") == 500,
        "expected full measured run",
    )
    counts = re.fullmatch(r"(\d+) \(live=(\d+), cache_hits=(\d+), mock=0\)", fields["Model Calls"])
    require(
        counts and int(counts[2]) > 0 and int(counts[1]) == int(counts[2]) + int(counts[3]),
        "missing or inconsistent live calls",
    )
    tokens = number("Total Tokens")
    cost = number("Estimated Total Cost (USD)")
    require(
        tokens > 0
        and cost >= 0
        and tokens == number("Input Tokens") + number("Output Tokens")
        and abs(tokens / 500 - number("Average Tokens per Request")) <= Decimal(".00005")
        and abs(cost / 500 - number("Estimated Cost per Request (USD)")) <= Decimal(".00000051"),
        "inconsistent totals or averages",
    )
    breakdown = text.split("## Per-Model Breakdown", 1)[-1].split("## ", 1)[0]
    rows = [
        [v.strip() for v in row.split("|")[1:-1]]
        for row in breakdown.splitlines()
        if row.startswith("|") and "`" in row
    ]
    totals = [Decimal(0)] * 6
    require(rows, "missing model breakdown")
    for row in rows:
        require(
            len(row) == 8
            and row[0] in fields["Providers"].split(", ")
            and row[1].strip("`") in fields["Models"].split(", "),
            "unexpected model",
        )
        vals = [Decimal(x.removeprefix("$")) for x in row[2:]]
        require(min(vals) >= 0 and vals[2] + vals[3] == vals[4], "invalid model totals")
        totals = [a + b for a, b in zip(totals, vals, strict=True)]
    require(
        totals[:5]
        == [int(counts[1]), int(counts[3]), number("Input Tokens"), number("Output Tokens"), tokens]
        and abs(totals[5] - cost) <= len(rows) * Decimal(".000001"),
        "per-model mismatch",
    )


def json_cell(value):
    def object_pairs(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
        return dict(pairs)

    def reject(_):
        raise ValueError("nonfinite JSON number")

    parsed = json.loads(value, object_pairs_hook=object_pairs, parse_constant=reject)
    require(
        isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed),
        "expected JSON array of objects",
    )
    quoted = escaped = False
    for ch in value:
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            quoted = not quoted
        elif not quoted and ch.isspace():
            raise ValueError("JSON cells must be compact")
    scan("decoded JSON cell", json.dumps(parsed, ensure_ascii=False, allow_nan=False).encode())


def evidence(root, reviewed=False):
    files = {name: read(root / "code", name) for name in (EVAL, USAGE, TRACE)}
    output = read(root, "output.csv")
    requests = (root / "dataset" / "marketing_requests.csv").read_text(encoding="utf8")
    ids = {r["case_id"] for r in csv.DictReader(io.StringIO(requests))}
    require(len(ids) == 500 and b"\r" not in output, "incomplete inputs or non-LF CSV")
    reader = csv.DictReader(io.StringIO(output.decode("utf8")), strict=True)
    header = (root / "dataset" / "output.csv").read_text(encoding="utf8").splitlines()[0]
    require(reader.fieldnames == header.split(","), "incorrect header")
    cases = Counter()
    for row in reader:
        require(
            None not in row and all(v and v.strip() for v in row.values()), "missing CSV fields"
        )
        for key, value in row.items():
            if key.endswith("_json"):
                json_cell(value)
        cases[row["case_id"]] += 1
    require(cases == Counter(ids), "CSV coverage mismatch")
    require(
        ("CSV SHA256 " + hashlib.sha256(output).hexdigest()).encode() in files[EVAL],
        "report targets a different CSV",
    )
    rows = [json.loads(line) for line in files[TRACE].splitlines()]
    require(Counter(r["case_id"] for r in rows) == Counter(ids), "trace coverage mismatch")
    require(
        all(
            r["tool_calls"] and r["runtime_mode"].startswith("live_") and r["run_id"] for r in rows
        ),
        "missing tools or offline traces",
    )
    verdicts = re.findall(r"^\| (case_\d+) \| (PASS|FAIL) \|", files[EVAL].decode(), re.M)
    require(Counter(cid for cid, _ in verdicts) == Counter(ids), "report coverage mismatch")
    failures = sum(v == "FAIL" for _, v in verdicts)
    if failures:
        print("Deterministic failures:", failures)
        require(reviewed, "review failures before using --allow-reviewed-failures")
    usage(files[USAGE].decode())
    return files, output


def dependencies(path):
    require(sys.version_info[:2] == (3, 13), "use Python 3.13")
    for line in path.read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        spec = re.fullmatch(r"([\w.-]+)>=(\d+\.\d+\.\d+)(?:,<(\d+\.\d+\.\d+))?", line)
        require(spec, "review changed runtime requirement")

        def parts(value):
            return tuple(map(int, value.split(".")))

        installed = parts(version(spec[1]))
        require(
            installed >= parts(spec[2]) and (not spec[3] or installed < parts(spec[3])),
            f"incompatible package {spec[1]}",
        )


def offline(cwd, *args, expected=0):
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in {"SYSTEMROOT", "PATH", "TEMP", "TMP", "HOME", "USERPROFILE", "WINDIR"}
    }
    result = subprocess.run(
        [sys.executable, "-E", "-s", "-B", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        timeout=120,
        check=False,
    )
    require(
        result.returncode == expected, f"offline command failed {args[0]} ({result.returncode})"
    )


def clean_check(root, files, output):
    """Stage, extract into a separate empty tree and reproduce the evaluator report."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        stage = base / "submission-stage"
        for k, data in files.items():
            path = stage / k
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        blob = archive({name: (stage / name).read_bytes() for name in files})
        build = base / "extracted"
        unpack(blob, build / "code", files)
        for path in (build / "code").rglob("*.py"):
            compile(path.read_bytes(), path.name, "exec")
        dependencies(build / "code" / "requirements.txt")
        offline(build, "-m", "pip", "--isolated", "--disable-pip-version-check", "check")
        offline(build, "code/main.py", "--help")
        offline(build, "code/evaluation/main.py", "--help")
        if output is not None:
            (build / "output.csv").write_bytes(output)
            offline(
                build,
                "code/evaluation/main.py",
                "--output",
                "output.csv",
                "--dataset",
                str((root / "dataset").resolve()),
                "--traces",
                "code/traces",
                "--report",
                "reproduced.md",
                expected=int(b" | FAIL | " in files[EVAL]),
            )
            require(
                (build / "reproduced.md").read_bytes() == files[EVAL],
                "extracted evaluator produced different verdicts",
            )
        print("Verified clean extraction:", len(files), "files")
        for name in sorted(files):
            print(name)
        return blob


def publish(root, code, chat):
    paths = {root / "code.zip": code, root / "chat_transcript.zip": chat}
    paths = {p: data for p, data in paths.items() if data is not None}
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("move earlier archives aside first")
    for path, blob in paths.items():
        with path.open("xb") as f:
            f.write(blob)
        require(path.read_bytes() == blob, "archive write mismatch")
        print(path.name, hashlib.sha256(blob).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source-only", action="store_true")
    group.add_argument("--code-only", action="store_true")
    group.add_argument("--write-reviewed", action="store_true")
    group.add_argument("--write-code", action="store_true")
    group.add_argument("--write-chat", action="store_true")
    parser.add_argument("--allow-reviewed-failures", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    reviewed = args.allow_reviewed_failures
    if args.write_chat:
        publish(root, None, transcript(root))
        return
    files = sources(root)
    output = None
    if not args.source_only:
        reports, output = evidence(root, reviewed)
        files.update(reports)
        print("output.csv", hashlib.sha256(output).hexdigest())
    code = clean_check(root, files, output)
    chat = None
    if not (args.source_only or args.code_only or args.write_code):
        chat = transcript(root)
    if args.write_reviewed or args.write_code:
        reports, latest = evidence(root, reviewed)
        require(
            files == {**sources(root), **reports} and output == latest, "run changed during check"
        )
        publish(root, code, chat)
        return
    print("Dry run only. No submission files written.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, ImportError, csv.Error) as exc:
        raise SystemExit(f"Delivery stopped. {exc}") from None
