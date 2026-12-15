# Phase C Eval Definitions (`UOCA-v3` & `H0..H7` Validation)

**Framework:** ECC `eval-harness` (EDD — Eval-Driven Development)
**Scope:** Offline deterministic validation against `D:\Orchestrate_Dec\PROJECT\dataset` (`500` scored requests, `37` worked samples, `8` SQLite DBs read-only `?mode=ro`, `30` briefs, `88` media files) + synthetic adversarial/metamorphic/fault-injection suites.
**Live API Constraint (`U-004`):** No live LLM/VLM keys exist in the environment. Offline measured facts are tagged `[M]`; live VLM/LLM call-count projections are tagged `[ESTIMATED — U-004]`.

---

## Suite C-E1: Question & `ad_limits.reason` Routing Safety (`H0`, `H3`)
- **Script:** `eval_h0_h3_routing.py`
- **Graders:** Deterministic code/rule graders
- **Capability Evals:**
  - `CE1-CAP-1`: Measure 62-clause grammar (`H0`) match rate across 500 scored (`329` unique Qs, `2,194` clauses) & 37 samples (`153` clauses).
  - `CE1-CAP-2`: Measure `UOCA-v3` strict `ad_limits.reason` boilerplate + closed-form classifier (`H3`) across all `598` active / `414` latest-active scored rows and all sample `ad_limits` rows.
  - `CE1-CAP-3`: Measure exact serialized prompt/context payload sizes (bytes) under Book Two vs `UOCA-v3` vs `H0`.
- **Regression & Adversarial Evals (Target: `pass^3 = 1.00`):**
  - `CE1-REG-1`: Zero silent skips across all `37` free-form samples (`0/37` skip Stage 2B question AI; `0` non-boilerplate sample `ad_limits` skip AI).
  - `CE1-REG-2`: Adversarial synthetic suite (`N >= 30` cases across paraphrases, negation flips `"not"`/`"except"`/`"never"`/`"no partial"`, threshold flips `"fewer than 9"`/`"at least 95%"`/`"$0"`, compound clauses, reordered sentences, held-out phrasing). **CRITICAL INVARIANT: False-positive silent bypass rate MUST = `0%`.**

---

## Suite C-E2: Visual Predicates, Observation Cards & VoI Pruning (`H1`, `H2`)
- **Script:** `eval_h1_h2_visual.py`
- **Graders:** Deterministic code/rule graders over DB metadata, active limits, questions, `video_segment_metrics`, `ads`, and `sample_output.csv`.
- **Capability Evals:**
  - `CE2-CAP-1`: Exhaustive audit of all `85` visual/clearance/peer cases + `case_275` (`30` F03 + `12` F04 + `20` F05 + `4` F06 + `19` F16 + `1` `case_275`) + `37` samples.
  - `CE2-CAP-2`: Extract complete taxonomy of visual predicates & media formats (text/language, product/color/finish, location/address/border footer, branding, composition/framing/absence, carousel slide count/order, `video_segment_metrics` windows, CTA/copy/media_count).
  - `CE2-CAP-3`: Compare exact unique evaluation counts across all 5 A4 strategies (Book Two per-case, Asset-only, Asset-window `VisualObservationCard`, Asset-window + VoI pruning `H2`, Deterministic pre-checks).
- **Regression & Falsification Evals:**
  - `CE2-REG-1`: Asset-only breakage count on shared-MP4 multi-window cases (must prove exact broken count).
  - `CE2-REG-2`: Omission-bias failure audit (`H1`): enumerate every mirror pair & clearance case discriminated by negative/absence/framing/spatial-crop/temporal-start predicates; verify whether schema-forced card slots + `UNRESOLVED` three-state triggers cover all discriminators.
  - `CE2-REG-3`: VoI pruning safety check (`H2`): measure exact VLM savings when skipping `$0`-cap/secondary-failed/pending ads in non-A/B `F04`/`F05`, AND audit whether any question or sample output explains why the blocked ad failed.

---

## Suite C-E3: Deterministic A/B Builder, Stage 5 Partition & `derived_figures` Guard (`H4`, `H5`, `H7`)
- **Script:** `eval_h4_h5_h7_narration.py`
- **Graders:** Deterministic structural/numeric assertions & counterexample hunters.
- **Capability & Regression Evals:**
  - `CE3-CAP-1` (`H4`): Deterministic `comparisons_json[status="analyzed"]` builder across all `96` scored + `2` sample (`case_01`, `case_32`) comparisons; compare directly with `sample_output.csv` (`case_01`, `case_32`); verify `arms`, `varied`, `held_fixed`, `10` pooled multi-deliv, `4` contaminated, `20` confounded, `11` pending, zero dropped metrics, zero causal overclaims, and hunt for any `ab_tests` counterexamples.
  - `CE3-CAP-2` (`H5`): Hunt all `252` deterministic Stage 5 candidate cases (`Group A 116 + C1..C5 126 + F09_pending 10`) for ANY unaddressed qualitative sub-question; inspect all `62` `F22` + `4` `F06` + `12` `F04` + `74` structured proposed-test cases (`where could we repeat it?`, `translation credit`, `partial_window`, etc.) for composable `F22` verdict.
  - `CE3-CAP-3` (`H7`): Strict numeric guard tested on all `37` official worked `sample_output.csv` rows (`rationale` + `comparisons_json` + `creative_recommendations_json`) BEFORE vs AFTER `derived_figures`. Log every unmatched token honestly.

---

## Suite C-E4: Unified 4-Operator Stage 4 Solver & Fault Injection (`H6`)
- **Script:** `eval_h6_unified_solver.py`
- **Graders:** Exact parity assertions, metamorphic invariants, permutation invariance, fault-detection assertions (`pass^3 = 1.00`).
- **Capability & Regression Evals:**
  - `CE4-CAP-1`: Clean 4-operator prototype (`EvidenceReducer`, `CandidateValuation`, `AllocationProgram`, `TestFeasibilityEvaluator`) run across `37` samples + `500` scored; measure wall-clock runtime across 3 trials.
  - `CE4-REG-1`: `37/37` sample parity (`allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`) + `500/500` parity against verified reference baseline (`exp5_delta_regression.py`).
  - `CE4-REG-2`: `201/201` temporal counterfactuals, `10/10` pooling vs `208` cross-scope isolation, all mirror-pair & special regimes (knapsack, `day_zero` + rollover, indivisible blocks, Bucket 2/3 + synthetic `ic`, `>=` floors + `case_189/382/429`, `17` `$0` caps, `case_82` pre-effective `$0`, `case_642/643` `partial_window`, `10` `count==0`, `case_164/323` Tier 1 > Tier 2).
  - `CE4-REG-3`: Input-order invariance across 3 random shuffles (`pass^3 = 1.00`).
  - `CE4-REG-4`: `>= 8` injected faults (10 faults) — `100%` detection rate required.
