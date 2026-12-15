# Phase C — Empirical Validation Report (`UOCA-v3` & `H0..H7`)

**Agent:** `tdd-guide` · **Framework:** ECC `eval-harness` (EDD)
**Live API Constraint (`U-004`):** No live LLM/VLM API keys are available. Offline deterministic checks are tagged `[M]`; projected live LLM/VLM call counts are tagged `[ESTIMATED — U-004]`.
**Hygiene:** Zero files modified in `D:\Orchestrate_Dec\PROJECT\`; all SQLite DBs opened `?mode=ro`.

---

## 1. Eval Definitions & Suite Files (`scratch/phase_c_evals/`)

| Artifact | Purpose & Graders | `pass@1` | `pass^3` |
|---|---|---|---|
| [eval_definitions.md](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_definitions.md) | Capability + Regression eval definitions & deterministic graders for C-E1..C-E4 | Defined pre-code | N/A |
| [eval_h0_h3_routing.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_h0_h3_routing.py) | C-E1: Tests `H0` 62-clause skip + `H3` strict `ad_limits.reason` classifier + 37 adversarial cases | PASS (exposures logged) | `100%` (3/3 identical JSON hash) |
| [eval_h1_h2_visual.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_h1_h2_visual.py) | C-E2: Audits 86 visual/peer/brief cases + 5 A4 strategies + `H1` omission-bias + `H2` VoI pruning | PASS (exposures logged) | `100%` (3/3 identical JSON hash) |
| [eval_h4_h5_h7_narration.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_h4_h5_h7_narration.py) | C-E3: Tests `H4` deterministic A/B builder (98 comps), `H5` 500-case Stage 5 partition & `F22`, `H7` numeric guard (37 samples) | PASS (exposures logged) | `100%` (3/3 identical JSON hash) |
| [eval_h6_unified_solver.py](file:///C:/Users/navee/.gemini/antigravity/brain/3dfb112d-3049-4bb3-8ce8-a7db20bf2f87/scratch/phase_c_evals/eval_h6_unified_solver.py) | C-E4: 4-operator `UOCA-v3` Stage 4 solver (`37/37` samples, `500` scored, `201` temporal, `3x` shuffles, `10` injected faults) | PASS (`100%` checks) | `100%` (3/3 hash match) |

---

## 2. Measured C1 Metrics Table

| Metric | Measured Result `[M]` / Estimate `[ESTIMATED — U-004]` |
|---|---|
| **Scored Requests / Unique Questions** | `500` requests / `329` unique exact questions (`2,194` clauses); `37` sample Qs (`153` clauses) `[M]` |
| **`H0` 62-Clause Grammar Coverage** | Scored: `1,827/2,194` (`83.3%`) clauses, `365/500` (`73.0%`) full cases, `223/329` unique Qs; Sample: `36/153` (`23.5%`) clauses, `0/37` (`0.0%`) full cases `[M]` |
| **`H0` Adversarial Bypass Rate (20 Q cases)** | Raw `H0`: **`9/20` (`45%`)** false-positive silent skips (`ADV-Q01, Q03..Q10`); Hardened `H0`: **`1/20` (`ADV-Q10`)** `[M]` |
| **`H3` `ad_limits.reason` Coverage (414 latest / 598 active)** | Latest-active (`414` rows / `121` exact): `280` boilerplate (`22` uniq) + `20` indivisible (`20` uniq) + `20` Bucket2 (`19` uniq) + `6` day-zero (`5` uniq) + **`88` residual semantic (`55` exact / `43` normalized)**; Sample: `10/10` routed to semantic AI (`0` false skips) `[M]` |
| **`H3` Adversarial Bypass Rate (17 limit cases)** | Phase-A unanchored classifier: **`9/12`** attacks bypassed; **`UOCA-v3` strict `fullmatch` `H3`: `0/12` FP skips, `0/5` FN (`100%` precision/recall)** `[M]` |
| **Serialized Context Size** | Stage 2B Q+Limit bytes: Book Two `163,300 B` (`450` strs) vs `UOCA-v3` `147,056–149,934 B` (`372–384` strs) vs `H0` `71,042 B`; Brief dict `22,300 B` total (`744 B/case` avg = `371,758 B` across 500 vs `11,150,000 B` naive) `[M]` |
| **Visual Footprint & 5 A4 Strategies** | `86` visual/peer/brief cases (`30` F03 + `12` F04 + `20` F05 + `4` F06 + `19` F16 + `case_275`) + `2` knapsack `vseg` cases; `66/66` media files verified on disk (`0` missing). **S1 (Book Two):** `147` raw / `136` after det; **S2 (Asset-only):** `60` tuples (**BREAKS `12` same-case shared-MP4 cases / `14` multi-window cases**); **S3 (Asset-window `VisualObservationCard`):** **`66` unique asset-windows**; **S4 (+ `H2` VoI pruning):** `66` (**`0` unique windows saved**, `1` pruned ad eval `case_513 ad_101`); **S5 (+ det pre-checks):** **`65` unique windows** (`16` `(case, ad)` evals resolved deterministically) `[M]` |
| **`H1` Omission-Bias Risk Predicates** | **`19/86` (`22.1%`)** visual cases rely on negative/absence/framing/pose/border-crop predicates (`"laptop out of frame"`, `"no 'for Financial Services' label"`, `"top 76% crop"`, `"caption-only / no media"`, `"first second"`, `"populated weekly shift schedule vs prompt only"`) `[M]` |
| **`H4` Deterministic `ab_tests` Builder** | `96/96` scored + `2/2` sample (`case_01`, `case_32`): `10` pooled clean, `4` contaminated (`eligible=0`), `24` confounded (`16` `copy+cta`, `8` `cta+media`), `12` pending, `2` `partial_window` (`case_642/643`), `0` missing oracle numbers in `case_01`/`case_32`; **HOWEVER `30/96` (`F03`) have opaque `changed_element` requiring Stage 3A `VisualObservationCard` diff for semantic `varied`** `[M]` |
| **`H5` Stage 5 Partition** | **`288/500`** deterministic-capable (`A 116 + C1 38 + C2 34 + C3 44 + C4 12 + C5 34 + D_F09_pending 10`) vs `212/500` AI-03 (`86` visual/peer/brief + `62` F22 + `54` structured proposed-test + `10` F09 settled-zero); `100%` of `38` `C1` extracts are `('funnel',)` only `[M]` |
| **`H7` `derived_figures` Numeric Guard** | Sample-37 false-positive rejections: **`22/37` (`59.5%`) BEFORE** -> **`0/37` (`0.0%`) AFTER** `derived_figures` `[M]` |
| **`H6` 4-Operator Stage 4 Solver** | Wall-clock across all `537` cases (`3` trials): **`171.42 / 178.12 / 169.59 ms`** (`pass^3` hash match `True`); `37/37` sample parity; `499/500` parity vs `exp5` (`1` upgrade on `case_642` via `PartialCohortBoundRule` fixing `ad_107 -> ad_191`); `201/201` temporal invariance; `10/10` pooling (`0` dup keys); `332` ineligible-scope cases (`208` shared-ad isolated); `0` `$0`-cap breaches; `10/10` `count==0`; `3/3` full-DB+CSV shuffle invariance; `10/10` injected faults caught `[M]` |

---

## 3. Failed Experiments, Counterexamples & Surprising Bugs Uncovered

1. **`H0` 62-Clause Question Skip FAILS Adversarial Safety (`9/20` raw, `1/20` hardened bypasses):**
   Wildcard `(.+)` patterns (`DEF_OUTCOME`, `ASK_WHICH_CREATIVE_OPT`, `OP_PLACEMENT_SPEC_Q`, `ASK_WHERE_EFFICIENT`) silently swallow embedded exceptions (`ADV-Q01..Q09`) and threshold modifiers (`ADV-Q10: "...provided at least 95% pass the secondary check"` even bypasses negation guards).
2. **Phase-A Unanchored `ad_limits` Classifier FAILS Adversarial Safety (`9/12` bypasses):**
   Unanchored `re.match(...)` on `DIRECT_STAGE3_ARTWORK`, `startswith(...)` on handoff/crop, and `"The start date is day zero." in r` allow appended caps/exclusions (`ADV-L01..L05, L07, L09, L10, L12`). Strict `fullmatch` in `UOCA-v3` eliminates `100%` (`0/12` FP skips).
3. **`H2` VoI Pruning FAILS Yield Test (`0` unique VLM calls saved):**
   Across all `32` `F04+F05` non-A/B cases (`64` `(case, ad)` checks), only **1** ad (`case_513 ad_101`, `sec_ok=False`) is metric/cap-blocked, and its asset (`tiramisu-teas-1-02.jpg`) is still needed by `case_101`.
4. **Asset-Only Visual Caching (`S2`) BREAKS `12` Same-Case Shared-MP4 `F03` Cases:**
   (`case_71, 126, 127, 192, 216, 228, 249, 268, 394, 456, 612, 627`) — two ads share the exact same `.mp4` with disjoint `video_segment_metrics` intervals.
5. **`H4` Counterexample (`30/96` Opaque `changed_element`) + Missing `PartialCohortBoundRule` in `exp5` & `case_642` Scope Bug:**
   - `30/96` `ab_tests` (`F03`) only say `"The planned comparison changed the presentation..."` without describing the visual edit; deterministic `varied` must join Stage 3A `VisualObservationCard` diffs.
   - `exp5_delta_regression.py` (`solve_case_updated`) omitted `PartialCohortBoundRule`, misallocating `case_642` to `ad_107` instead of `ad_191` (2% worst-case PASS vs 3% FAIL in `case_643`). Furthermore, `case_642`'s `case_scopes.language` is `'es-US'` for *both* English and Spanish ads, proving `PartialCohortBoundRule` MUST identify the Spanish ad via `ad_copy` language, not `scope.language`!
6. **Bug Exposed in Baseline `exp3_exact_partition.py` (`252` vs `288`):**
   `exp3_exact_partition.py` matched `"retain"` against `"retained"` in `C1/C2/C3`, misrouting `36` cases into `B4_visual` and leaving `14` `Z_unclassified`. True deterministic-eligible Stage 5 count is **`288/500`** (`A 116 + C1..C5 162 + D_F09_pending 10`).

---

## 4. Before-vs-After Comparison

| Dimension | Book Two `Hybrid C+B v2.0` | `UOCA-v3` (Phase C Validated) | `H0` (62-Clause Skip) | `H5-Composable F22` |
|---|---|---|---|---|
| **Stage 2B AI Calls** `[ESTIMATED — U-004]` | `450` (`329` Q + `121` lim) | **`372–384`** (`329` Q + `43–55` res lim) | `149–161` (`106` Q + `43–55` lim) | Same as `UOCA-v3` |
| **Stage 3 VLM Calls** `[ESTIMATED — U-004]` | `~110–135` | **`65` Card + `~0–19` fallback (`65–84` VLM)** (+ `~65–85` tiny text) | Same | Same |
| **Stage 5 AI Calls** `[ESTIMATED — U-004]` | `~258–270` | **`212`** (`178` w/ F14/15 draft templates) | Same | `~150` |
| **Total AI Calls** `[ESTIMATED — U-004]` | `~818–855` | **`~649–680` primary (`~714–765` incl. tiny text)** | `~426–457` (UNSAFE) | `~587–618` (DEGRADED) |
| **Adversarial Skip FP Safety** `[M]` | `0%` (no skip) | **`0/37` samples, `0/12` adv lims (`0%`)** | **FAIL (`9/20` raw, `1/20` hard)** | N/A |
| **Stage 4 Runtime (537 cases)** `[M]` | Multi-branch solver | **`~170–178 ms` (`37/37` parity, `case_642` fixed)** | Same | Same |

---

## 5. Hypothesis Recommendations (`H0..H7`)

- **`H0` (Neon 62-Clause Question Skip):** **REJECT** — Fails adversarial wildcard-injection (`9/20` raw, `1/20` hardened); keep all `329` unique exact questions in `AI-01` (`UOCA-v3`).
- **`H1` (`VisualObservationCard` + Three-State `PASS/FAIL/UNRESOLVED`):** **CONDITIONAL ACCEPT** — Saves ~50% VLM calls (`65` unique asset-windows vs `136–147`), PROVIDED the card schema mandates explicit negative/absence/framing/border-strip/opening-second/carousel-slide slots AND `AI-02b` routes unstated negative predicates to `UNRESOLVED -> AI-02c` (`~0–19` fallbacks).
- **`H2` (VoI Pruning on `F04`/`F05`):** **REJECT** — Saves `0` unique VLM calls (`66 -> 66`) while risking omitted exclusion rationales (`case_513`).
- **`H3` (`ad_limits.reason` Strict Boilerplate/Closed-Form Classifier):** **ACCEPT** — `0/12` adversarial FP bypasses, `0/10` sample skips, `0` leaks across `598` active rows; cuts Stage 2B limits from `121` to `43` norm (`55` exact).
- **`H4` (Deterministic `comparisons_json[analyzed]` Builder):** **CONDITIONAL ACCEPT** — 100% accurate across all `96+2` comparisons for metrics, pooling (`10`), contamination (`4`), confounding (`24`), pending (`12`), `arms`, `held_fixed`, and `66/96` `varied`; MUST join Stage 3A `VisualObservationCard` diffs for `30/96` opaque `F03` presentation changes.
- **`H5` (Stage 5 Deterministic Partition vs Composable `F22`):** **CONDITIONAL ACCEPT (`288` deterministic) / REJECT (`F22` blanket skip)** — Accept deterministic composable prose for `288` non-ideation/structured cases (`116` Group A + `162` C1..C5 + `10` F09_pending); keep `62` `F22` cases in `AI-03` (with `H4` deterministic `comparisons_json[analyzed]` injected) because `>=10` require follow-up/design/partial-cohort/translation reasoning and `30` ask `"where could we repeat it?"`.
- **`H6` (Unified 4-Operator Stage 4 Solver):** **ACCEPT** — `170–178 ms` for `537` cases, `37/37` sample parity, `499/500 + case_642` upgrade, `201/201` temporal, `3/3` shuffle invariance, `10/10` injected faults caught.
- **`H7` (`derived_figures` Numeric Guard):** **ACCEPT** — Eliminates `100%` of false-positive rejections across `sample_output.csv` (`22/37 -> 0/37`).
