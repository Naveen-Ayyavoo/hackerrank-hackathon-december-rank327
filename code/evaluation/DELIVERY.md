# December delivery runbook

Run these commands from the checkout root using the project Python 3.13 environment. The preflight uses Python's standard library, checks installed runtime dependencies and runs pip check locally. It never installs packages, invokes the campaign API, edits output.csv, exports active sessions or uploads files. Use only with the trusted local checkout. The extracted CLI help and evaluator run locally without process isolation.

## Before the run is complete

```powershell
.venv\Scripts\python.exe code/evaluation/delivery.py --source-only
```

This dry run makes an allowlisted temporary stage and ZIP in memory, checks every member, extracts under an empty directory as code/, compiles Python sources and invokes both CLIs with --help. It includes the README, entry point, six prompts, agent modules, evaluator modules, dependency files and blank credential template. Development-only tests, delivery tools, caches, environment secrets, checkpoints and kickoff data stay out. Review SOURCES when adding a runtime module or prompt. The source check confirms startup only. Live regeneration is outside this offline check. For live reproduction use the README setup and command in a separate clean project with the supplied dataset/ next to extracted code/.

## After production has closed its files

Use only the unchanged CSV from the submitted production run. Verify its matching scored traces at code/traces/case_traces.jsonl and usage report at code/evaluation/usage_report.md. Check provider rates and that all calls, including retries and any resumed work, are captured. The usage report contains totals and no output digest, so independently confirm its provenance.

```powershell
.venv\Scripts\python.exe code/evaluation/main.py
.venv\Scripts\python.exe code/evaluation/delivery.py --code-only
```

Review all failures and uncertain visual or prose claims. For material errors fix the solution and rerun through its API. Never patch a row. If retaining reviewed honest FAIL verdicts, append --allow-reviewed-failures to the delivery command. This does not change verdicts. Missing coverage, malformed JSON, stale CSV hashes, inconsistent usage, incomplete exports and failed report reproduction remain blockers.

The code check requires all 500 IDs exactly once in each of output, traces and verdicts. It checks the live usage breakdown, scans for common credentials, and reruns the extracted evaluator against the supplied inputs and a byte copy of output.csv. It compares the resulting report byte for byte. After review use --write-code in place of --code-only to write code.zip only. Existing archives must be moved aside first. Keep output.csv separate.

## Export complete development sessions

1. Close each contributing session before copying it, including the final Codex conversation and every related subagent. Follow agent_trace_instructions.md. Use a fresh agent-trace/ directory. Check the checkout path, IDs, conversation content and times. Keep original exports intact.
2. Copy only the selected rollout-*.jsonl files from %USERPROFILE%\.codex\sessions\ or the configured CODEX_HOME sessions tree to agent-trace/codex/. Optional numeric date folders are supported. Include the parent and all related child rollouts.
3. For Antigravity use the matching conversation under %USERPROFILE%\.gemini\antigravity\brain\ or its CLI or IDE equivalent. Retain agent-trace/antigravity/<conversation-id>/.system_generated/logs/transcript.jsonl for each relevant conversation. The allowlist also supports Claude Code JSONL and OpenCode JSON exports in the official tool folders. Review any other formats separately before extending the allowlist.
4. Inspect prompts, tool arguments, outputs, personal data, credentials, cookies, attachments and screenshots by hand. The automatic scan is heuristic. Inspect any flags locally. Redact sensitive material only in staged export copies, retain valid structured records and document omissions, redactions and unavailable history in the append-only UTF-8 LF log.txt. Exclude settings, auth files and unrelated sessions. The helper checks structure and the presence of both tool folders. It cannot establish that all sessions have closed or that every related export was included.
5. After review run the default dry run below. Then use --write-chat to create only chat_transcript.zip if code.zip is already checked. Alternatively use --write-reviewed to create both fresh archives together. The inner agent-trace.zip is built in memory. The two outer entries are log.txt and agent-trace.zip. The helper verifies both ZIP layers by reading each member back.

```powershell
.venv\Scripts\python.exe code/evaluation/delivery.py
.venv\Scripts\python.exe code/evaluation/delivery.py --write-chat
.venv\Scripts\python.exe -m zipfile -t code.zip
.venv\Scripts\python.exe -m zipfile -t chat_transcript.zip
Get-FileHash code.zip,output.csv,chat_transcript.zip
```

Check the three intended files in the challenge UI against the reviewed versions. Keep generated submissions, exports and logs out of Git.

## Offline test evidence

The journeys come from SUBMISSION.md and agent_trace_instructions.md. Development started with the missing delivery module, then caught a stale CSV accepted by the first coverage check. Added digest validation, reviewed failure handling and strict JSON checks. Tests exercise archive readback, path and secret rejection, coverage, totals, stale reports, overwrite protection and a temporary synthetic 500-row packaging round trip with a fixture evaluator. No synthetic artifact is a submission.

```powershell
.venv\Scripts\python.exe -m unittest discover -s code/evaluation -p test_delivery.py
.venv\Scripts\python.exe -m coverage run --data-file=code/evaluation/__pycache__/.coverage-delivery --include=*/evaluation/delivery.py -m unittest discover -s code/evaluation -p test_delivery.py
.venv\Scripts\python.exe -m coverage report --data-file=code/evaluation/__pycache__/.coverage-delivery -m
```

Local verification passed 10 tests at 95% delivery line coverage. Ruff passed. Source extraction verified 32 files. Live execution and final trace completeness still require the production run and closed sessions.

## Checkout-specific export helper

Run this preview to list matching session files and potential credential redactions. It does not write files.

```powershell
.venv\Scripts\python.exe code/evaluation/export_sessions.py
```

The helper selects December 12 and 13 project-matching Antigravity transcripts and this independent Codex task with its subagents. Cross-check the preview against the session inventory. A final model message does not establish that an Antigravity conversation has closed. After closing all contributing sessions and confirming the candidate list, stage the remaining files. Completed Codex subagents already staged by the parent are checked for byte equality. The helper refuses changed copies. It logs redaction counts and preserves original exports.

```powershell
.venv\Scripts\python.exe code/evaluation/export_sessions.py --all-closed
```

Review staged files manually before running delivery.py --write-chat. The scanner conservatively replaces suspected assignments in structured string values. Synthetic keys and source snippets can trigger it. Inspect for personal data, unrecognized secrets and omitted sessions. Keep unrelated sessions out. Check log.txt for any subsequent omissions and document them there.

## Independent evaluation verification

The tests derive from the December output and evaluation contracts. Run from the checkout root.

```powershell
.venv\Scripts\python.exe code/evaluation/main.py --sample
.venv\Scripts\python.exe -m unittest discover -s code/evaluation
.venv\Scripts\ruff.exe check code/evaluation
```

The initial tests failed on the missing evaluator loader. Review then reproduced false acceptance of an empty decision and an explicit mock trace. The booking test failed before placement checks were added. The export tests initially failed on the missing helper. The corrected regression run passed 42 tests, including all 37 worked plans, with 90% aggregate branch-aware coverage including tests. Compilation, Ruff and clean extraction passed. No independent static type checker was available. The sample run does not require scored traces or create a scored report.

| Check | Evidence |
|---|---|
| CSV coverage and schema | test_independent.py checks bad headers, missing cases, malformed JSON, duplicate keys and invalid value types |
| Provenance and metrics | Worked plans and adversarial mutations exercise cross-case IDs, future snapshots, signed revisions, metric tampering, pending counts and flags |
| Allocation and feasibility | test_economics.py checks scope and ad constraints, expected returns, booking options, costs, capacity and timing |
| Comparisons and media | test_comparisons.py checks arms, missing proposals, timestamps, and attribution to the proper asset |
| Delivery and exports | test_delivery.py and test_export.py check isolation, archive layout, trace completeness signals, redaction and overwrite protection |

PASS covers the implemented deterministic checks. It does not certify the factual accuracy of prose, creative interpretation or all free-text pricing and eligibility conditions. An unresolved constraint or an alternative with better historical yield but uncertain creative clearance is reported for review. Scored trace metadata establishes tool invocation, not returned record contents. The evaluator separately reconstructs available evidence from the supplied records.
