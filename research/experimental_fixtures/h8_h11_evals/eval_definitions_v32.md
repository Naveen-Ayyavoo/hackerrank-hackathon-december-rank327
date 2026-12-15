# UOCA-v3.2 Eval Definitions (`H8..H11` & Section 8 Cross-Experiment Gates)

**Framework:** ECC `eval-harness` (EDD — Eval-Driven Development) + `tdd-guide`  
**Scope:** Offline deterministic validation against `D:\Orchestrate_Dec\PROJECT\dataset\` (`500` scored requests, `37` worked official samples, `8` SQLite DBs read-only `?mode=ro`, `30` campaign briefs, `88` media files) + synthetic adversarial, metamorphic, fault-injection, and clean-room verification suites.  
**Hard Constraints:**
1. Zero files created or modified inside `D:\Orchestrate_Dec\PROJECT\`.
2. All SQLite DBs opened strictly read-only via `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`.
3. `U-004` Honesty: No live LLM/VLM API keys exist; offline measured quantities are tagged `[M]` and token/API projections are tagged `[ESTIMATED — U-004]`.
4. Reliability Bar: Every experiment script runs `3` consecutive trials and MUST achieve **`pass^3 = 1.00`** (`3/3` identical SHA-256 JSON result digests), with **`pass@1 = 1.00`** on all regression/safety gates.

---

## Suite E1 (`eval_h8_batching.py`): `H8` — Safe Micro-Batching

- **Graders:** Deterministic code graders (partition invariants, token cap bounds, zero co-batching constraints) + fault-injection recovery assertions.
- **Task Categories Evaluated (`batch_size in {1, 4, 8, 12}`):**
  1. `AI-01-Q`: `329` unique exact scored questions (compared against `288` Tier-2 slot-canonicalized questions).
  2. `AI-01-L`: `60` exact / `48` normalized residual `ad_limits.reason` strings (post-hardened `H3`).
  3. `AI-02b`: text-based visual predicate evaluation across all `(case, ad, predicate)` pairs from the `86` visual/peer/brief cases (measured both pre- and post-deterministic prechecks).
  4. `AI-03`: `216` Stage 5 conditional narration cases — evaluating both uniform batching over all `216` AND the architect's risk-tiered split (`N=1` for complex/visual/Z/ideation/settled-zero vs `N<=4` for compact structured subset).
  5. Explicit check confirming `AI-02a/c` VLM asset-window calls stay `N=1` unbatched.
- **Capability Evals:**
  - `H8-CAP-1`: Anti-contamination partitioner (round-robin across `campaign_id`, zero same-`campaign_id`, zero same-`asset_sha256`, `max_input_tokens=6000`, `max_output_tokens=4096`) produces exact batch counts, tail/singleton counts, input/output token estimates (`[ESTIMATED — U-004]` for prompt/completion tokens; `[M]` for UTF-8 byte counts), and max per-batch load.
  - `H8-CAP-2`: Batch envelope validator + partial-failure recovery engine (commit valid siblings immediately, retry failed items only, split oversized batches in half, fall back to `N=1`) achieves `100%` item recovery under simulated faults.
- **Regression & Adversarial Fault-Injection Evals (Target: `pass^3 = 1.00`, `10/10` faults caught):**
  - `H8-REG-1`: Same-`campaign_id` co-batching rate = `0%`, same-`asset_sha256` co-batching rate = `0%`, mirror-pair co-batching rate = `0%`, conflicting-campaign-rule co-batching rate = `0%`.
  - `H8-REG-2`: 10-class fault-injection harness (missing `item_id`, duplicate `item_id`, reordered `item_id`s, truncated JSON, cross-case contamination, conflicting campaign rules/mirror-pair attempt, negation/exception drop, parameter mismatch vs `locked_facts`, `<UNTRUSTED_AD_ARTIFACT>` prompt injection targeting sibling verdicts, `finish_reason="length"` partial failure) achieves **`100%` fault detection**, `100%` sibling preservation, `100%` recovery success, and exact retry overhead accounting.

---

## Suite E2 (`eval_h9_campaign_knowledge.py`): `H9` — Campaign-Level Intelligence Reuse

- **Graders:** Exact SHA-256 byte-span round-trip verifier (`raw[start:end]` hash parity) + full 537-case override/impact audit.
- **Capability Evals:**
  - `H9-CAP-1`: Deterministic compiler transforms `30/30` `dataset/campaign_briefs/*.md` into typed `CampaignKnowledge` objects (`source_path`, `file_sha256`, `ExcerptSpan` offsets + excerpt SHA-256, `about_summary`, `default_primary_metric`, `qualifying_outcome_desc`, `default_total_budget_usd`, `default_testing_allowance_desc`, `default_decision_deadline`, `zero_count_rule`, `dedup_unit`, `attribution_window_text`, `unresolved_ambiguities`) with `0` AI extraction calls.
  - `H9-CAP-2`: Quantify exact context byte/token elimination across `500` scored + `37` sample requests (`raw 371.8 KB` repeated vs `22.3 KB` compiled once vs compact per-case grounding slice) and audit all `5` scored questions + `1` sample question containing `"brief"`.
- **Regression Evals (Target: `pass^3 = 1.00`):**
  - `H9-REG-1`: `100%` exact `ExcerptSpan` `raw[start:end]` SHA-256 verification across all `30` briefs (`0` mismatches).
  - `H9-REG-2`: Conflict & precedence test verifying `Request + Pre-cutoff Evidence > CampaignKnowledge` (`budget_usd` overrides `500/500`, `objective` overrides `24/500`, `decision_deadline` overrides, `campaign_04` Dec 20 close, `campaign_03/05/06` windows, `blank if 0` rules) never alters a single Stage 4 operator output across all `537` cases (`0/537` flips) + synthetic conflict tests.

---

## Suite E3 (`eval_h10_semantic_rules.py`): `H10` — Reusable Semantic Rule Compilation

- **Graders:** Exact round-trip reconstruction verifier + adversarial bypass detector (`0%` false-skip tolerance).
- **Tiers Evaluated:**
  - `Tier 1` (Validated `UOCA-v3.1` baseline): Hardened `H3` strict `fullmatch` `ad_limits.reason` + non-stripping Stage 2A `locked_facts` (8 closed-form grammars).
  - `Tier 2` (Strict Slot-Typed Canonical Question Parameterization): Parameterize ONLY closed typed tokens (`ad_\d+`, `scope_\d+`, `delivery_\d+`, `YYYY-MM-DD`, `$USD`, `%`, standalone numbers with unit guard) with ZERO `(.+)` wildcards, exact verbatim non-slot text match, identical negation/conditional fingerprint, and `100%` lossless byte-exact reconstruction across all `500` scored requests.
  - `Tier 3` (Whole-Question Closed-World Pure-Template Compilation — e.g., top exact parameterized pure-template families with ZERO wildcards and ZERO unmatched residual tokens): Measure exact coverage on scored-500 and sample-37 and test for ANY silent bypass.
- **Regression & Adversarial Evals (`>= 65` cases across all 8 Section 6 categories; Target: `pass^3 = 1.00`):**
  1. All `37` official worked examples (`sample_marketing_requests.csv` — `0` false skips/misroutes).
  2. Exact duplicates vs parameterized duplicates.
  3. Semantically equivalent paraphrases (must fail-closed to AI cleanly without silent bypass).
  4. Similar-looking materially different requirements (`$25 per arm` vs `$25 total`, `Parbhani` vs `Nashik`, `cocoa-topped` vs `green-topped`, `>=` vs `<=`).
  5. Negations and exceptions (`not`, `never`, `except`, `unless`, `only if`, `no partial`, `without`).
  6. Changed numerical parameters & unit swaps (`8%` vs `$8`, `0` vs `10`).
  7. Reordered clauses.
  8. Combined/compound constraints & unseen combinations of known requirements.
- **Strict Acceptance Rule:** ANY demonstrated silent bypass of a material requirement -> **REJECT** for that tier/rule class.

---

## Suite E4 (`eval_h11_offline_baseline.py`): `H11` — Deterministic Offline Baseline vs `UOCA-v3.1` vs `UOCA-v3.2`

- **Graders:** Exact Stage 4 parity assertions (`37/37` samples, `500` scored), mutually exclusive execution-state partition (`500/500`, `37/37`), fail-closed abstention invariants.
- **Capability & Regression Evals (Target: `pass^3 = 1.00`):**
  - `H11-CAP-1`: Implement `Config A` (Deterministic Offline Baseline: `0` AI calls; Stage 1 + H9 deterministic briefs + Stage 2A/H3 + Stage 4 4-operator engine + H4 deterministic A/B + deterministic Stage 5 on closed-world routine/C1..C5/F09-pending cases; fail-closed `UNRESOLVED_REQUIRES_AI` abstention whenever visual inspection, residual `ad_limits`, or uncompiled semantic question/ideation is required — NEVER fabricating visual observations or silently dropping requirements).
  - `H11-CAP-2`: Partition all `500` scored and `37` sample requests into the 4 mutually exclusive states (`FULLY_SOLVED_OFFLINE_DET`, `DECISION_SOLVED_NARRATION_REQUIRES_AI`, `ABSTAINED_REQUIRES_VISUAL_AI`, `ABSTAINED_REQUIRES_SEMANTIC_AI`), explicitly flagging Stage 2B question verification exposure on unverified cases.
  - `H11-CAP-3`: Produce side-by-side comparison across `Config A` (Offline Baseline) vs `Config B` (`UOCA-v3.1`) vs `Config C` (`UOCA-v3.2`) covering correctness, requirement coverage, creative grounding, unresolved counts, API calls (`0` `[M]` for Config A vs `[ESTIMATED — U-004]` for B/C), tokens, complexity, and recovery behavior.

---

## Suite E5 (`eval_section8_gates.py`): Section 8 Cross-Experiment Correctness Gates (19/19)

- **Graders:** Both (a) reused verified Phase C/D regression evaluators (`eval_h0_h3_routing.py`, `eval_h1_h2_visual.py`, `eval_h4_h5_h7_narration.py`, `eval_h6_unified_solver.py`, `phase_d_resolution_verify.py`) AND (b) an **independent clean-room verifier** re-reading SQLite (`?mode=ro`) and CSVs directly with zero shared solver helper functions!
- **All 19 Section 8 Correctness Gates (`pass^3 = 1.00` required):**
  1. Official worked-example parity (`37/37`)
  2. Temporal cutoff & future-data leakage (`201/201`)
  3. Source-authority conflicts (`case_164`, `case_323`, `20` placeholders)
  4. Latest-report supersession (`case_189` reopened `NULL`)
  5. Pending, unavailable, and measured-zero distinctions (`10` `count==0`, `pending` vs `0`)
  6. Scope isolation (`208` shared-ad cross-scope, `332` ineligible scopes)
  7. Shared & interacting budget constraints (`18` shared caps + pre-effective `$0` holdback)
  8. Secondary metric thresholds (`10` `>=` floors incl. dual Stripe `case_382/429`)
  9. Indivisible allocations (`10` blocks + `2` knapsack `case_293/442`)
  10. Multi-bucket optimization (`52` `net_value` across Buckets 1–3)
  11. Partial measurement windows (`case_642/643` via `ad_copy` language)
  12. Same-scope pooling (`10/10` eligible multi-delivery, `0` duplicate DM keys)
  13. Confounded A/B comparisons (`24` confounded + `4` contaminated excluded IDs)
  14. Experiment costs & deadline feasibility (`14` priced, `6` day-zero + Dec->Jan rollover, `20` settled-zero)
  15. Creative & video-window grounding (`65` unique asset-windows, `12` shared-MP4 split windows, `19` omission-bias slots)
  16. Evidence citation integrity (`source_id` existence & pre-cutoff check)
  17. Semantic requirement completeness (`HARDENED_HIGH_RISK_PAT`, zero silent bypasses)
  18. Allocation optimality (independent brute-force/LP verification on sample + discrete cases)
  19. Numerical consistency between decisions & narration (`H7` typed numeric guard: `0/37` FP, `12/12` injected hallucinations caught).
