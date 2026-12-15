# UOCA-v3.2 — AI Campaign Budget Allocation Agent

**HackerRank Orchestrate · December 2026 | Are the Campaigns Working?**

In the final stretch of the **24-hour HackerRank Orchestrate hackathon**, I built and ran UOCA-v3.2 in just **6 hours and 51 minutes**, placing **#327 out of 4,448 qualified participants (top 7.4%)** with a final score of **73.2/100**. The event attracted **69,771 registrations worldwide**.

UOCA-v3.2 is a deterministic-first, multimodal AI agent that analyzes advertising performance, interprets campaign requirements, evaluates creative eligibility, and recommends defensible budget allocations using evidence available at the decision cutoff.

## Competition results

| Category | Score |
|---|---:|
| Chat transcript | 8.4 / 10 |
| AI judge interview | 25.8 / 30 |
| Output CSV | 20.1 / 30 |
| Code ZIP | 18.9 / 30 |
| **Final score** | **73.2 / 100** |
| **Final rank** | **327 / 4,448 qualified participants** |
| Total registrations worldwide | 69,771 |

Registration source: [HackerRank’s LinkedIn updates, including Aadil Bandukwala’s December 2026 event recap](https://sg.linkedin.com/company/hackerrank). The ranked/qualified count is from the final leaderboard.

### Development timeline

All times are IST (UTC+05:30), taken from the recorded development transcript.

| Milestone | Timestamp |
|---|---|
| Production implementation session began | Dec 13, 2026 · 10:58:14 |
| Deterministic core completed | Dec 13, 2026 · 12:11:26 |
| Offline runtime and AI integration completed | Dec 13, 2026 · 13:14:00 |
| Offline release-candidate verification recorded | Dec 13, 2026 · 14:44:56 |
| Full 500-case live run completed | Dec 13, 2026 · 17:49:05 |
| Final packaging entry | Dec 13, 2026 · 17:49:34 |
| Official submission deadline | Dec 13, 2026 · 18:00 |

The production implementation session to completed live output took **6h 50m 51s** (about 6 hours 51 minutes), including implementation, verification, provider troubleshooting and execution. Earlier problem analysis, architecture design and competition preparation preceded this build interval. The figure represents elapsed time, not measured uninterrupted coding time. The transcript records packaging before the deadline; it does not establish the exact upload timestamp.

## The problem

An advertiser has limited funding, several candidate ads, campaign-specific goals, eligibility requirements, uncertain outcomes, historical reports, and creative assets. A good recommendation must answer more than which ad appears to perform best:

- Which placements qualify under the campaign's rules?
- Which historical observations were available as of the decision date?
- Which performance metric and report have authority?
- How should a fixed budget be allocated under shared caps, discrete costs, capacity and secondary metric limits?
- What funds should remain unallocated when the available evidence does not justify spending?
- What creative changes or controlled experiments should be considered?

The challenge supplied 500 scored requests, 37 worked sample requests, 30 campaign briefs, eight SQLite databases and associated creative media.

## Solution philosophy

**Use AI to interpret ambiguity; use deterministic logic to enforce financial decisions.**

Instead of allowing a language model to directly construct the final allocation, UOCA separates semantic interpretation and visual observation from evidence reduction, economic calculations and budget optimization. A typed decision ledger protects authoritative numeric values during final response composition.

AI-derived interpretations can still affect which candidates become eligible, and therefore the solver's inputs. The separation constrains direct numeric modification; it is not a guarantee that all interpretations or final decisions are correct.

## Architecture

UOCA-v3.2 is implemented as a modular Python monolith orchestrated by the `CampaignAgent` API.

```mermaid
flowchart TD
    A["Campaign request and dataset"] --> B["Ingestion and campaign knowledge"]
    B --> C["Requirement compilation"]
    B --> D["Temporal evidence reduction"]
    C --> E["Creative and visual inspection"]
    D --> F["Deterministic decision engine"]
    E --> F
    F --> G["Decision ledger"]
    G --> H["Guarded plan composition"]
    H --> I["Output CSV and case traces"]
    I --> J["Independent evaluator"]
```

| Component | Implementation | Responsibility |
|---|---|---|
| Dataset ingestion | `agent/ingestion.py` | Read-only SQLite access, campaign briefs, media inventory and referential validation. |
| Campaign knowledge | `agent/knowledge.py` | Compile campaign context with source excerpts and provenance. |
| Requirement compiler | `agent/compiler.py`, `agent/ai_compiler.py` | Extract deterministic facts and interpret qualitative constraints or ad-limit reasons. |
| Evidence reducer | `agent/evidence.py` | Apply report cutoffs, authority and scope rules; aggregate eligible observations. |
| Creative inspection | `agent/media.py`, `agent/ai_media.py` | Deterministic copy/CTA checks, visual inspection, timestamped video sampling and carousel handling. |
| Decision engine | `agent/solver.py` | Candidate valuation, constrained allocation, comparison analysis and experiment feasibility. |
| Plan composer | `agent/composer.py` | Produce recommendations and rationale from the decision ledger; validate AI output and fall back safely where possible. |
| Orchestration and tools | `agent/api.py`, `agent/tools.py` | Run cases, emit tool traces, write output and support checkpoint recovery. |
| Model runtime | `agent/llm_client.py`, `agent/batching.py`, `agent/usage.py` | Transport, structured responses, micro-batching, caching, retries and usage tracking. |
| Independent evaluation | `evaluation/` | Recompute evidence and decision checks without importing the production agent's business logic. |

### Deterministic-first evidence and economics

- Enforce both publication and effective-date cutoffs against each request's `as_of` date.
- Resolve outcome-report authority and preserve missing or pending values instead of treating them as confirmed zero.
- Keep eligible placement scopes distinct from peer or otherwise ineligible evidence.
- Use decimal money arithmetic for allocation and budget conservation.
- Apply campaign, ad, capacity, shared and indivisible-block constraints.
- Evaluate three objective families: lowest cost per outcome, highest confirmed outcome volume and highest net contribution.
- Select the allocation regime appropriate to the supported constraints, including discrete knapsack, indivisible blocks, discrete net-value cases and continuous greedy allocation.
- Evaluate conservative bounds for relevant uncertain secondary metrics rather than assuming favorable pending outcomes.

These are designed control mechanisms, not claims of universal optimality or absence of defects.

### AI workloads

| Workload | Purpose |
|---|---|
| AI-01-Q | Semantic interpretation of marketing requests. |
| AI-01-L | Interpret textual ad-limit constraints. |
| AI-02a | Produce reusable visual observation cards from image/video/carousel evidence. |
| AI-02b | Evaluate required creative predicates with PASS, FAIL or UNRESOLVED results. |
| AI-02c | Targeted recovery for unresolved visual checks. |
| AI-03 | Compose qualitative recommendations and experiment reasoning from the locked decision record. |

The agent uses structured JSON contracts, controlled micro-batching, reusable observations, bounded recovery and deterministic fallbacks. Batch identity checks and untrusted-artifact isolation help contain cross-item contamination and prompt-injection risks. They cannot establish that every model-generated claim is factually accurate.

### Experiment and comparison analysis

Completed A/B comparisons are analyzed using reports available at the cutoff, eligible delivery scopes and evidence of what changed and what was held fixed. Confounded or contaminated comparisons are not treated as clean causal proof.

Proposed experiments are checked against unallocated funding, delivery and setup costs, review timing and decision deadlines. The composer can recommend a controlled change subject to these checks; a model-generated recommendation alone does not authorize spending.

### Traceability

The agent exposes and traces four challenge tools:

- `retrieve_campaign_brief`
- `query_performance`
- `inspect_creative_details`
- `evaluate_or_propose_comparison`

Each scored case has a JSONL trace containing recorded tool calls and unresolved conditions. Trace invocation is useful for auditing but is not independent proof that the interpretation of evidence is correct.

## Submitted production results

The canonical output was generated by a real cold-cache Gemini run through the agent API, not by manually editing CSV rows.

| Metric | Recorded or computed result |
|---|---:|
| Scored requests | 500 |
| Unique output case IDs | 500 |
| Scored case traces | 500 |
| Total proposed allocation | $61,867 |
| Total recorded unallocated funding | $8,269 |
| Total requested funding represented | $70,136 |
| Proposed share allocated | 88.21% |
| Independent deterministic audit | 460 PASS / 40 FAIL |
| Live model calls | 582 |
| Input tokens | 1,530,696 |
| Output tokens | 365,608 |
| Total tokens | 1,896,304 |

Allocation totals are computed directly from the submitted records; they are proposed funding, not money actually spent or a claim that every allocation was valid.

### Model usage

| Model | Calls | Total tokens |
|---|---:|---:|
| Gemini 3.5 Flash Lite (`gemini-3.5-flash-lite`) | 480 | 1,536,587 |
| Gemini 3.1 Flash Lite (`gemini-3.1-flash-lite`) | 102 | 359,717 |
| **Total** | **582** | **1,896,304** |

The recorded mean model-call latency was about 2.05 seconds; total wall-clock execution was also affected by throttling, dependent stages and recovery. The usage report lists an estimated cost of $0 because provider price cards were not configured. That is not an independently verified zero-cost claim.

## Repository structure

The documented layout places the extracted solution under `code/` beside the original competition dataset.

```text
PROJECT/
├── dataset/                     # Original challenge inputs (not bundled)
├── code/
│   ├── main.py                  # Official CLI entry point
│   ├── README.md
│   ├── .env.example
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── agent/
│   ├── prompts/
│   ├── evaluation/
│   │   ├── main.py
│   │   ├── comparisons.py
│   │   ├── economics.py
│   │   ├── evaluation.md
│   │   └── usage_report.md
│   └── traces/
│       └── case_traces.jsonl
├── output.csv
├── code.zip
└── chat_transcript.zip
```

The submitted ZIP contains solution files directly at its root. Extract it into the `code/` directory to reproduce this layout. The competition dataset must be obtained from the authorized kickoff pack; it is intentionally not included in the archive. Development tests were used in the working repository but are not part of the supplied 35-file code ZIP.

## Installation and reproduction

### Prerequisites

- Python 3.13 (as specified in `pyproject.toml`).
- The original HackerRank Orchestrate December challenge dataset.
- An authorized LLM provider key and appropriate text/vision models for live execution, with sufficient quota.
- Python dependencies: Pydantic, PyAV, Pillow, HTTPX, python-dotenv and jsonschema.

From the project root:

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
python -m pip install -r code/requirements.txt
cp code/.env.example .env
```

On Windows PowerShell, activate using `.\.venv\Scripts\Activate.ps1` and copy the template using `Copy-Item code/.env.example .env`.

### Configuration

Populate the local `.env`. Do not commit it or publish API keys.

```dotenv
UOCA_LLM_PROVIDER=gemini
UOCA_API_BASE_URL=
UOCA_API_KEY=
UOCA_TEXT_MODEL=gemini-3.5-flash-lite
UOCA_VLM_MODEL=gemini-3.1-flash-lite
UOCA_MODE=uoca-v3.2
UOCA_MAX_WORKERS=6
UOCA_AI01_MAX_BATCH=8
UOCA_AI02B_MAX_BATCH=4
UOCA_REQUEST_TIMEOUT_SEC=60
UOCA_CACHE_DIR=.cache
UOCA_RATE_LIMIT_RPS=0.0
UOCA_MAX_TOTAL_ATTEMPTS=3
UOCA_AI02B_LIVE_VALIDATED=false
```

The shown model IDs reproduce the recorded provider selection, subject to provider availability. Adjust workers and `UOCA_RATE_LIMIT_RPS` to actual provider limits; 0.0 disables the configured limiter and is not an unlimited-quota setting. Keep the live validation flag false until the selected provider/models pass the relevant live batching capability checks. With this flag false the runtime clamps AI-02b to one item per call; the historical production run used batching after partial live work, so the safer default may require more calls. Do not assume a successful API ping proves the full run is feasible. The runtime also supports OpenAI, Anthropic and OpenAI-compatible providers, but exact parity across providers is not established.

### One-command live reproduction

Use an isolated copy if preserving the archived submission. From the project root, with credentials and capacity configured:

```bash
python code/main.py --mode uoca-v3.2 --cold-cache --output output.csv
```

This invokes `CampaignAgent`, processes the 500 scored requests and writes the output CSV, trace JSONL and run usage report. It can make hundreds of live API calls; provider charges and quota consumption depend on the account. Model responses and fallback behavior can vary, so byte-identical reproduction is not promised.

### Offline baseline

A separate deterministic baseline can run without external model calls. It does not establish semantic or visual equivalence to the live agent.

```bash
python code/main.py --mode offline-baseline --cold-cache --output output_offline.csv --trace-dir code/.dev_runs/offline_traces --usage-report code/.dev_runs/offline_usage.md
```

### Mock integration run

```bash
python code/main.py --mode uoca-v3.2 --mock --cold-cache
```

The mock path isolates its output and telemetry under `code/.dev_runs/`. It checks integration behavior only, not real model quality.

### Run the independent evaluator

```bash
python code/evaluation/main.py
```

The evaluator reads `output.csv` and `code/traces/` against the original dataset. It writes `code/evaluation/evaluation.md` and returns a nonzero exit code when failures are found. Use a separate project copy to retain the historical report.

### Other execution controls

- `--sample` selects the 37 challenge sample requests; use dedicated output, trace and report paths.
- `--limit N` runs a request prefix for development.
- `--mode uoca-v3.1` selects unbatched semantics.
- `--ai02b-max-batch 1` disables AI-02b multi-item batches.
- `--resume --checkpoint PATH` resumes a compatible saved checkpoint; do not combine with `--cold-cache`.
- `--cache-only --cache-dir PATH` reuses valid existing cache entries without network API execution, falling back or abstaining on misses. The original runtime caches are not in the submission.

## Independent verification and development process

The project used a test-driven workflow with Google Antigravity, OpenAI Codex, and specialized planning, TDD, code-review and security-review roles from the configured ECC workflow. I used AI coding assistance for implementation, reviews and independent evaluation while directing architecture choices, constraints, priorities, validation and delivery.

The development transcript records 156 passing offline tests and 4 deselected live tests at the offline release-candidate stage, plus targeted regressions for configuration, batching, evaluator behavior and emergency cache recovery. Those figures are historical test results on their respective source revisions, not a claim that all live gates passed or that this archive includes the test suite.

The clean-room evaluator uses Python's standard library and does not import production decision logic. Its canonical submitted-output report contains 460 PASS and 40 FAIL verdicts. The evaluator checks deterministic properties, including temporal evidence handling, metric math, caps, budget reconciliation and comparison feasibility. Semantic correctness, visual claims and rationale usefulness may need additional review even for a PASS verdict. This audit is distinct from HackerRank's official scoring.

The audited CSV SHA-256 is:

```text
57884f8276a9621b55bbdbcb85cf040e4558f7ac6e6a9038d2192468ae44dfb6
```

## Limitations and what I learned

The hackathon demonstrated that a well-structured agent can still lose quality when resource planning and empirical validation happen too late.

- **Provider capacity:** API quota limits interrupted live validation and made full-run throughput a critical constraint. Not all capability gates were conclusively established before production.
- **Visual and semantic uncertainty:** Structured output validation cannot guarantee that the model correctly reads a frame or interprets a requirement. More extensive labeled evaluation is needed, particularly for false exclusion.
- **Fallback quality:** Deterministic recovery supported completion but sometimes generated generic rationale or incomplete experiment recommendations.
- **Decision conservatism:** Restricting funding when evidence is insufficient can leave funds unallocated; appropriate under hard compliance constraints, but it can sacrifice recoverable opportunity.
- **Independent audit:** Forty cases failed deterministic checks in the canonical report; the agent is a hackathon prototype, not a production-certified financial decision system.
- **Efficiency:** Actual live calls exceeded the pre-run routing estimate. Future revisions should measure provider capacity earlier, benchmark alternatives using the same inputs, improve routing and reuse, and quantify preservation of semantic quality.
- **Reproducibility:** The supplied dataset, selected model capabilities and credentials are external; live behavior may vary. This README does not assert that every command was rerun after the contest.

My strongest evaluated category was the AI judge interview (86% of the available marks), followed by the development transcript (84%). The code and output categories provide the clearest priorities for further improvement.

## Submission artifacts

- `code.zip` — runnable source, prompts, configuration templates, manifests, evaluation and usage reports, scored traces.
- `output.csv` — actual canonical live-run recommendations.
- `chat_transcript.zip` — development log and exported agent transcripts.

This README was expanded after the competition using the submitted source, results, usage report and development record. It describes the historical submission without changing its generated outputs.

## About

Built by **Naveen A**, for the HackerRank Orchestrate December 2026 challenge, using AI-assisted engineering and deterministic optimization.

**Rank #327 / 4,448 qualified participants · 69,771 registrations · 73.2/100 · 500 requests processed.**
