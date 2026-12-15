# UOCA-v3.2 Empirical Validation Report (`H8..H11` & Section 8 Correctness Gates)

**Agent:** `tdd-guide` · **Framework:** ECC `eval-harness` (EDD — Eval-Driven Development)  
**Epistemic Discipline (`U-004`):** No live LLM/VLM API keys exist in the environment (`U-004` blocked). Offline deterministic measurements are tagged **`[M]`**; prompt/completion token counts and live API call-count projections are tagged **`[ESTIMATED — U-004]`**.  
**Hygiene Verified:** `git -C D:\Orchestrate_Dec\PROJECT status --short` confirms **zero** edits to any file in `PROJECT/`; all SQLite DBs were opened strictly read-only (`?mode=ro`).

---

## 1. Suite Artifacts & `pass^3` Determinism (`100%`)

| Artifact | Purpose & Graders | `pass@1` | `pass^3` (`3/3` Identical SHA-256) |
|---|---|---|---|
| [eval_definitions_v32.md](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/eval_definitions_v32.md) | Pre-code EDD definitions, code/rule graders & `pass^3` thresholds | Defined pre-code | N/A |
| [eval_h8_batching.py](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/eval_h8_batching.py) · [JSON](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/h8_batching_report.json) | `H8`: Anti-contamination partitioner (`N=1,4,8,12`) + recovery + 10-class fault injection | PASS (`10/10` faults) | **`8cd67acd0584f904`** (`367.9 / 350.3 / 370.0 ms`) |
| [eval_h9_campaign_knowledge.py](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/eval_h9_campaign_knowledge.py) · [JSON](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/h9_campaign_knowledge_report.json) | `H9`: `30/30` `CampaignKnowledge` compilation, `240/240` SHA-256 span round-trip & override audit | PASS (`30/30`, `0/537` flips) | **`8b077b6111ece03b`** (`280.6 / 252.2 / 301.2 ms`) |
| [eval_h10_semantic_rules.py](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/eval_h10_semantic_rules.py) · [JSON](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/h10_semantic_rules_report.json) | `H10`: Tiers 1/2/3A/3B compilation + `81`-case Section-6 adversarial & held-out suite | PASS (exposures logged) | **`be774ac566feaf2f`** (`620.9 / 617.1 / 597.4 ms`) |
| [eval_h11_offline_baseline.py](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/eval_h11_offline_baseline.py) · [JSON](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/h11_offline_baseline_report.json) | `H11`: Config A (`0` AI) 4-state partition (`500` scored + `37` sample) & Config A vs B vs C comparison | PASS (`37/37` Stage 4) | **`441616fc9b958e9d`** (`222.4 / 161.9 / 160.9 ms`) |
| [eval_section8_gates.py](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/eval_section8_gates.py) · [JSON](file:///C:/Users/navee/.gemini/antigravity/brain/824ef46c-ee2f-4311-b735-add4418eac5a/scratch/h8_h11_evals/section8_gates_report.json) | Section 8: `5/5` Phase C/D script replay + independent clean-room `19/19` gate verifier | PASS (`19/19` + `5/5`) | **`0cfd47e6724d2cbb`** (`105.2 / 92.8 / 95.3 ms`) |

---

## 2. `H8` — Safe Micro-Batching (`eval_h8_batching.py`)

**Anti-Contamination Guarantees Verified `[M]`:** Across every batch size `N in {1, 4, 8, 12}` and all task categories: `0` same-`campaign_id` co-batches, `0` same-`asset_sha256` co-batches, `0` mirror-pair co-batches, `0` conflicting-campaign-rule co-batches, and `0` token-cap breaches (`max_input_tokens=6000`, `max_output_tokens=4096`). **`AI-02a/c` VLM (`67` unique asset-windows) remains strictly `N=1` unbatched.**

| Task Category (Items `[M]`) | `N=1` (Calls / In Tok `[ESTIMATED — U-004]`) | `N=4` (Calls / Tail / In Tok) | `N=8` (Calls / Tail / In Tok) | `N=12` (Calls / Tail / In Tok) | Max Out Tok (`N=12`) | Safe Cap & Disposition |
|---|---:|---:|---:|---:|---:|---|
| **`AI-01-Q` (`329` exact)** | `329` / `273,657` | `83` (`1`s) / `106,377` | `42` (`1`s) / `78,497` | `29` (`1`s) / `69,657` | `1,920` | **ACCEPT WITH CONDITIONS (`N<=8`)** |
| **`AI-01-Q` (`288` Tier-2)** | `288` / `239,095` | `72` (`0`s) / `92,215` | **`37`** (`1`s) / `68,415` | `25` (`1`s) / `60,255` | `1,920` | **ACCEPT WITH CONDITIONS (`N<=8`)** |
| **`AI-01-L` (`60` exact)** | `60` / `38,648` | `16` (`0`s) / `15,768` | `9` (`0`s) / `12,128` | `7` (`0`s) / `11,088` | `1,440` | **ACCEPT WITH CONDITIONS (`N<=8`)** |
| **`AI-01-L` (`48` norm)** | `48` / `31,166` | `12` (`0`s) / `12,446` | **`7`** (`0`s) / `9,846` | `5` (`0`s) / `8,806` | `1,440` | **ACCEPT WITH CONDITIONS (`N<=8`)** |
| **`AI-02b` (`149` all nonempty)** | `149` / `142,935` | `40` (`3`s) / `73,175` | `23` (`3`s) / `62,295` | `17` (`3`s) / `58,455` | `1,680` | **ACCEPT WITH CONDITIONS (`N<=4`)** |
| **`AI-02b` (`138` post-det)** | `138` / `132,566` | **`38`** (`4`s) / `68,566` | `22` (`5`s) / `58,326` | `17` (`5`s) / `55,126` | `1,680` | **ACCEPT WITH CONDITIONS (`N<=4`)** |
| **`AI-03` (`216` uniform)** | `216` / `291,481` | `55` (`1`s) / `143,361` | `28` (`0`s) / `118,521` | `21` (`1`s) / `112,081` | `3,930` (`max_in=5,989`) | **REJECT uniform `N>=4` (near-cap `5,989/3,930` & visual/Z bleed)** |
| **`AI-03` Split: `96` complex (`N=1`) + `120` compact (`N<=4`)** | `96+120=216` / `291,481` | **`96+30=126`** (`0`s) / `208,681` | `96+15=111` / `194,881` | `96+11=107` / `191,201` | `960` (`N=4`) / `2,880` (`N=12`) | **ACCEPT WITH CONDITIONS (`96` complex `N=1`, `120` compact `N<=4`)** |

*Note on `AI-03` split `[M]`:* `96` complex/visual/Z/ideation (`30` F03 handoff + `4` F06 Amul + `12` F04 artwork + `20` F05 placement + `19` F16 peer + `1` `case_275` new brief + `6` F22 complex [`case_52/219/355/541/596/642/643`] + `4` Z [`case_164/323/293/442`]) stay `N=1`, while `120` compact structured (`54` proposed-test + `56` compact F22 + `10` F09 settled-zero) safely batch up to `N<=4`.  
*Note on `AI-02b` counts `[M]`:* Across the `86` visual/peer/brief cases there are `155` unique `(case, ad)` checks (`149` nonempty media, `6` text-only); deterministic prechecks (`det_lang`, `det_media_count`, `det_cta`, `det_text_only`) resolve `17` checks (`11` nonempty + `6` text-only), leaving **`138`** `AI-02b` evaluations.

**10-Class Fault-Injection Harness Results (`[M]`):**
- **Fault detection rate:** **`10/10 (100%)`** (`F01` missing `item_id`, `F02` duplicate `item_id`, `F03` reordered `item_id`s handled via keyed lookup without corruption, `F04` truncated JSON, `F05` cross-case entity leak, `F06` conflicting campaign/mirror bleed + pre-flight partition block, `F07` negation/exception drop, `F08` `locked_facts` parameter mismatch, `F09` `<UNTRUSTED_AD_ARTIFACT>` prompt injection targeting sibling verdicts, `F10` `finish_reason="length"` exhaustion).
- **Valid sibling preservation rate:** **`21/21 (100.0%)`** across all `7` partial-failure batches (3/3 valid siblings committed immediately on pass 1).
- **Recovery success rate:** **`10/10 (100%)`** (`21` total calls under 90% injected-fault stress vs `40` `N=1` baseline calls = **`0.525x`** retry ratio).

---

## 3. `H9` — Campaign-Level Intelligence Reuse (`eval_h9_campaign_knowledge.py`)

- **Deterministic Compilation & Grounding `[M]`:** `30/30` briefs compiled into typed `CampaignKnowledge` contracts with **`0` AI extraction calls** (`30` avoided vs AI brief parsing) and **`240/240` (`100%`) `ExcerptSpan` exact `raw[start:end]` SHA-256 verification** (`30/30` round-trip match). Covers **`500/500`** scored and **`37/37`** sample requests.
- **Exact Byte & Token Savings:**
  - Naive all-30-briefs dump per case (`500x`): `11,420,000 B` CRLF (`11,150,000 B` LF).
  - Raw matched brief per case (`500x`): **`371,758 B` LF** (`380,758 B` CRLF disk) vs **`22,300 B` LF** (`22,840 B` CRLF) compiled once -> **`349,458 B` LF eliminated (`~87,364` est. tokens saved `[ESTIMATED — U-004]`)**.
  - Compact per-case grounding slice (`{campaign_id, source_path, file_sha256_16, dedup_unit, zero_count_rule, attribution_window_text, hard_close_date}`): `9,620 B` total once / `152,144 B` across 500 cases (**`-59.07%`** vs raw per-case).
- **Precedence & Stage 4 Impact Audit `[M]`:**
  - `request.budget_usd != brief.default_total_budget_usd` in **`500/500` scored** and **`37/37` sample** cases (`537/537` hypothetical breaks if brief overrode request).
  - `request.objective != brief.default_objective` in **`24/500` scored** (`0/37` sample; `24/500` hypothetical breaks if brief overrode request).
  - `decision_deadline` overrides in `0/500` scored and `15/37` sample; all `campaign_04` deadlines are `<= 2026-12-15` (before `2026-12-20` close).
  - Under `Request + Pre-cutoff Evidence > CampaignKnowledge`: **`0/537` Stage 4 flips**; `campaign_04/05/06` `"blank if 0"` rule aligns with `case_168` (`ad_28`) and `case_571` (`ad_21`) `count==0 -> unavailable/null`; `4/4` conflict precedence tests pass.
  - All `5` scored questions containing `"brief"` (`case_216, 268, 275, 456, 627`) use brief context solely in Stage 3/5 alignment or ideation, while sample `case_11` (`"NVIDIA's Northeast lead brief"`) refers to an inline account scenario rather than `nvidia.md`.
- **Disposition:** **`ACCEPT`**

---

## 4. `H10` — Reusable Semantic Rule Compilation (`eval_h10_semantic_rules.py`)

Evaluated across `500` scored + `37` samples + **`81`-case Section-6 Adversarial & Held-Out Suite** (spanning all 8 categories: `37` official worked examples + `6` exact/param duplicates + `6` semantic paraphrases + `8` similar-looking materially different rules + `8` negations/exceptions + `6` numeric/unit swaps + `4` reordered clauses + `6` compound constraints):

| Tier / Compiler Class | Scored Coverage `[M]` | Sample-37 Collisions `[M]` | `81`-Case Adversarial Silent Bypasses `[M]` | Critical Finding / Condition | Disposition |
|---|---:|---:|---:|---|---|
| **Tier 1 (`UOCA-v3.1` Hardened `H3` + `Stage 2A`)** | `414 -> 48 norm / 60 exact` limits; `stage2a` locks `8` grammars | `0/10` false limit skips | **`0/9`** limit attacks | Slot-level `NEGATION_OR_EXCEPTION_GUARD` blocks all wildcard injections | **ACCEPT** |
| **Tier 2 (Strict Slot-Typed Canonical Q: `329 -> 288`)** | **`329 -> 288`** (`-41` `AI-01-Q` calls; `41` clusters; `0/537` round-trip failures) | **`0/37`** false hits | **`0/72`** Q attacks | **CRITICAL PROOF:** `case_642` (`0`) vs `case_643` (`1`) share the exact Tier-2 template (`ad_191` vs `ad_107`); MUST re-bind concrete slots at runtime, NEVER cache verdicts | **ACCEPT WITH CONDITIONS** |
| **Tier 3A (`PureClosedWorld_Routine116` / `NoDB_Ext236`, 0 wildcards)** | `116/500` (`58` tmpls) / `236/500` (`133` tmpls) | **`0/37`** | **`0/72`** | Safe ONLY with zero `(.+)` wildcards, zero unmatched residual tokens, and zero DB-dependent `C1`/`F09` assumptions | **ACCEPT WITH CONDITIONS** (keep `AI-01-Q` on Tier-2 `288` or Tier-3A `Routine-116` only) |
| **Tier 3A (`Naive_Ungated_Ext294` incl. `C1`/`F09`)** | `294/500` (`162` tmpls) | `0/37` | **`1/72`** (`S6_CAT2_PARAM_DUP_DELIV`) + `10` `F09` collisions | Same question text encodes `DET_F09_PENDING` (10) AND `AI_F09_SETTLED_ZERO` (10) | **REJECT** |
| **Tier 3B (`Wildcard (.+) H0 Baseline`)** | `365/500` Qs | `0/37` full Qs (`36/153` clauses) | **`14/81`** silent bypasses | Wildcards swallow `"except weekend"`, `"without video"`, `"after incentive"`, etc. | **REJECT** |

---

## 5. `H11` — Deterministic Offline Baseline (`Config A`) vs `UOCA-v3.1` vs `UOCA-v3.2` (`eval_h11_offline_baseline.py`)

### 5.1 Mutually Exclusive `Config A` (`0` AI Calls `[M]`) Execution-State Partition

| Execution State | Scored (`500`) `[M]` | Sample (`37`) `[M]` | Honest Operational Meaning & Stage 2B Exposure |
|---|---:|---:|---|
| **`FULLY_SOLVED_OFFLINE_DET`** | **`284`** (`116` zero-res + `168` `C1..C5/F09`) | **`0`** | Complete Stage 4 + deterministic Stage 5 output with `0` visual/residual-limit dependencies (`Stage 2B` question AI is skipped offline via closed-world match) |
| **`DECISION_SOLVED_NARRATION_REQUIRES_AI`** | **`120`** (`62` F22 + `48` prop-test + `10` F09-zero) | **`0`** | Stage 4 math + `H4` analyzed A/B solved deterministically (`0` residual limits), while Stage 5 prose/test-design & Stage 2B verification require AI |
| **`ABSTAINED_REQUIRES_VISUAL_AI`** | **`86`** (`30` F03 + `12` F04 + `20` F05 + `4` F06 + `19` F16 + `1` `275`) | **`5`** (`case_01, 17, 32, 33, 34`) | Fail-closed `UNRESOLVED_REQUIRES_AI[AI-02]` abstention; **zero** fabricated visual claims |
| **`ABSTAINED_REQUIRES_SEMANTIC_AI`** | **`10`** (`6` day-zero + `4` Z `164/323/293/442`) | **`32`** (uncompiled free-form Qs) | Fail-closed `UNRESOLVED_REQUIRES_AI[AI-01]` abstention on residual limits / bespoke `Z` / uncompiled sample Qs |
| **Stage 4 Math Parity (When Fed Stage 2A)** | `500/500` consistent | **`37/37` (`100%`)** | All `37` worked sample allocations, unallocated USD & decision metrics match oracle |

### 5.2 Side-by-Side Architecture Comparison

| Dimension | `Config A` (Offline Det Baseline) | `Config B` (`UOCA-v3.1` Unbatched) | `Config C` (`UOCA-v3.2` Optimized) |
|---|---|---|---|
| **Total AI Calls (`500` scored)** | **`0` `[M]`** | `798` (`817` w/ `AI-02c` fallback) `[ESTIMATED — U-004]` | **`275` (`294` w/ fallback; `-65.5%`) `[ESTIMATED — U-004]`** |
| **Stage Breakdown** | `0` across all stages `[M]` | `329 Q + 48 L + 67(+19) VLM + 138 2b + 216 S5` `[ESTIMATED — U-004]` | `0 H9 + 37 Q(N<=8) + 7 L(N<=8) + 67(+19) VLM(N=1) + 38 2b(N<=4) + 126 S5(96 N=1 + 30 N<=4)` `[ESTIMATED — U-004]` |
| **Text-Stage Est. Input Tokens** | `0` `[M]` | `728,870` `[ESTIMATED — U-004]` | **`355,508` (`-51.2%`) `[ESTIMATED — U-004]`** |
| **Brief Context Overhead (`500` cases)** | `22,300 B` LF once `[M]` | `22,300–371,758 B` LF `[M]` | `22,300 B` once (`-349,458 B` eliminated) `[M]` |
| **Stage 4 Sample Parity** | **`37/37` `[M]`** | **`37/37` `[M]`** | **`37/37` `[M]`** |
| **Unresolved / Abstained Cases** | `96/500` (`+120` S5 prose), `37/37` sample `[M]` | `0/500` projected `[ESTIMATED — U-004]` | `0/500` projected `[ESTIMATED — U-004]` |
| **Recovery Behavior** | Deterministic abstention | Per-item backoff + jitter | Valid siblings commit; failed subsets halve / `N=1` (`10/10` caught) `[M]` |

---

## 6. Section 8 Cross-Experiment Correctness Gates (`19/19` Clean-Room + `5/5` Replay)

All 5 existing Phase C/D regression scripts ([eval_h0_h3_routing.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_h0_h3_routing.py), [eval_h1_h2_visual.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_h1_h2_visual.py), [eval_h4_h5_h7_narration.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_h4_h5_h7_narration.py), [eval_h6_unified_solver.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_h6_unified_solver.py), [phase_d_resolution_verify.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/phase_d_resolution_verify.py)) replayed with `exit_code=0`, AND the standalone clean-room verifier passed **`19/19` gates** (`pass^3` hash **`0cfd47e6724d2cbb`**):

1. `G01` Official worked-example parity: **`37/37` PASS**
2. `G02` Temporal cutoff & future leakage: **`201/201` PASS** (`133` look-ahead + `68` future-effective, `0` leaks)
3. `G03` Source-authority Tier 1 > Tier 2: **PASS** (`20` placeholders, `case_164`=`23`/`ad_01`, `case_323`=`13`/`ad_05`)
4. `G04` Latest-report supersession: **PASS** (`case_189` `secondary-report_2517` reopened `NULL` -> `pending`, `ad_139` wins)
5. `G05` Pending / unavailable / `count==0` distinctions: **PASS** (`62` NULL outcomes, `77` NULL secs, `10` `count==0`)
6. `G06` Scope isolation: **PASS** (`332` ineligible scopes, `208` shared-ad cross-scope cases, `0` leaks)
7. `G07` Shared & interacting budget caps: **PASS** (`18` shared caps + `case_82` earliest effective `2026-09-29` `$0` holdback)
8. `G08` Secondary metric thresholds: **PASS** (`10` `>=` floors incl. dual Stripe `case_382` `ad_107` & `case_429` `$140` unalloc)
9. `G09` Indivisible allocations: **PASS** (`10` blocks + `2` knapsack `case_293` `$120` / `case_442` `$100`)
10. `G10` Multi-bucket `net_value`: **PASS** (`52` total = `36` B1 + `10` B2 + `6` B3)
11. `G11` Partial measurement windows: **PASS** (`case_642` `ad_191` PASS vs `case_643` `ad_107` via `ad_copy`)
12. `G12` Same-scope pooling: **PASS** (`10/10` eligible multi-delivery, `0` duplicate DM keys across `500`)
13. `G13` Confounded & contaminated A/B: **PASS** (`96` scored A/B, `24` confounded, `4` contaminated excluded IDs)
14. `G14` Experiment costs & deadline feasibility: **PASS** (`14` priced, `6` day-zero + Dec->Jan rollover, `20` settled-zero)
15. `G15` Creative & video-window grounding: **PASS** (`88/88` media files, `65` post-det asset-windows, `12` shared-MP4 split windows, `19` omission-bias cases)
16. `G16` Evidence citation integrity: **PASS** (`752` sample refs = `37` case IDs + `715/715` DB PKs pre-cutoff, `0` future leaks)
17. `G17` Semantic requirement completeness: **PASS** (`0` Tier-1 / Tier-2 / Tier-3A-Routine silent bypasses; `0/16` hardened `H3` limit bypasses)
18. `G18` Allocation optimality: **PASS** (independent clean-room brute-force + KKT marginal-rate verifier across **`537/537`** cases)
19. `G19` Numerical consistency (`H7` typed guard): **PASS** (`0/37` FP rejections, `12/12` injected hallucinations caught)

---

## 7. Final Dispositions (`H8..H11`) & Remaining Gap (`U-004`)

- **`H8` (Safe Micro-Batching):** **`ACCEPT WITH CONDITIONS`** — `AI-01-Q` (`N<=8`), `AI-01-L` (`N<=8`), `AI-02b` (`N<=4` post-det), `AI-03` risk-tiered split ONLY (`96` complex `N=1`, `120` compact `N<=4`; **REJECT** uniform `AI-03` batching); **`AI-02a/c` VLM strictly `N=1`**. Mandatory: round-robin cross-campaign/asset/mirror isolation + `item_id` keyed envelope validator + split/sibling recovery.
- **`H9` (Campaign-Level Intelligence Reuse):** **`ACCEPT`** — `0` AI calls, `240/240` SHA-256 excerpt grounding, `-349,458 B` LF brief reduction, `0/537` Stage 4 flips under `Request + Evidence > CampaignKnowledge`.
- **`H10` (Reusable Semantic Rule Compilation):** **`ACCEPT WITH CONDITIONS` for Tier 1 + Tier 2 (`329 -> 288`) + Tier 3A `Routine-116`** (MUST re-bind slots dynamically at runtime — proven by `case_642` vs `case_643` — and ban `(.+)` wildcards & un-gated `C1`/`F09`); **`REJECT` Tier 3A `Naive_Ungated_Ext` and Tier 3B Wildcard `H0`**.
- **`H11` (Deterministic Offline Baseline `Config A`):** **`ACCEPT` as offline/ablation baseline** (`0` AI calls, `284/500` fully solved offline, `37/37` Stage 4 math parity, clean fail-closed abstention on `86` visual + `10` residual/Z scored cases and `37/37` uncompiled samples).
- **Remaining Open External Dependency (`U-004`):** Live LLM/VLM semantic accuracy, live batch retry rate, and live USD/token spend remain `[ESTIMATED — U-004]` until API keys are supplied.
