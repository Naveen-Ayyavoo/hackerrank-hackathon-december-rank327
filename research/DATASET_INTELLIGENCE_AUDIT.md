# Orchestrate December 2026 — Complete Dataset Intelligence Audit

> **Document Purpose:** Research reference for **Book 1** (problem-understanding, solution ideation, and agent architecture design) for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*). Keep outside `code/` and exclude from `code.zip` unless later explicitly requested.
>
> **Audit Scope & Integrity:** Derived exclusively from direct local inspection of [AGENTS.md](../AGENTS.md), [problem_statement.md](../problem_statement.md), [README.md](../README.md), [SUBMISSION.md](../SUBMISSION.md), [agent_trace_instructions.md](../agent_trace_instructions.md), [dataset/output_json.md](../dataset/output_json.md), all **30** campaign briefs, all **500** scored requests, all **37** sample requests and worked outputs, all **8** SQLite databases, and visual/frame inspection of media assets. All counts and case inventories incorporate the **final consistency audit (Turn 3)**; zero dataset, starter code, or submission files were modified.
>
> **Epistemic Status Tags:**
> - **`[CONFIRMED]`** — Directly verified via SQL/Python query, file inspection, or frame-level visual inspection.
> - **`[INFERRED]`** — Strongly supported by cross-table patterns, sample outputs, and contract rules, though not explicitly stated as a standalone rule.
> - **`[UNRESOLVED]`** — Genuinely missing, unstated, or underspecified in the supplied inputs.

---

## 1. Executive Summary

1. **Eight SQLite databases exist (not seven)** `[CONFIRMED]`: `ab_tests.sqlite`, `ad_limits.sqlite`, `ads.sqlite`, `case_scopes.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, and `video_segment_metrics.sqlite`. Referential integrity is **100% clean** (zero orphaned foreign keys; zero cross-campaign ad leakage).
2. **All 52 `net_value` scored requests are 100% economically solvable** `[CONFIRMED]`: Partitioned across **36** Bucket-1 cases (`outcome_value_usd` in CSV; **0** scored divergences between total `net_value` and `net_value / spend_usd`, with sample `case_12` proving ROI `net_value / spend_usd` is the canonical ranking rule), **10** Bucket-2 cases (active signed `ad_limits.reason` contribution minus CSV `incentive_cost_usd` with explicit floor-projection formula in `question` and future unapproved finance-revision decoys), and **6** Bucket-3 cases (signed per-ad contribution terms directly in `question`).
3. **Temporal integrity spans 201 distinct scored cases** `[CONFIRMED]`: Exactly **133** unique scored cases contain look-ahead (`reported_on > as_of`) records (`ad_limits`: 74, `outcome_reports`: 53, `secondary_reports`: 11, `ab_tests`: 0), and **68** non-overlapping scored cases contain future-effective (`reported_on <= as_of < effective_on`) `ad_limits` rows (**142** `ad_limits` temporal cases total, including **17** active `$0` / `remaining_capacity = 0` local operational blocks). Furthermore, `secondary_reports` exhibits non-monotonic reopened reconciliation (`case_189 → delivery_947 → secondary-report_2517` overrides an earlier settled report with `NULL`).
4. **65 unique scored cases require visual/multimodal inspection** `[CONFIRMED]`: Disjoint union of **46** multimodal placement-clearance cases across **23** mirror pairs (30 `"Signed trafficking handoff"` + 4 Amul Nashik storefront crop/lock + 12 `ad-limit_626..696` artwork/format sign-offs; 0 overlaps) and **19** `peer_creative_idea + benchmark_check` cases (0 overlap with the 46). Filenames and copy actively mislead (e.g., `media/amul/nashik-scooping-parlour-1931441694681199.jpg` displays a **Sambhajinagar, Maharashtra-431136** address in the bottom 24%; 18 video cases share the same `.mp4` file across competing ads at different `video_segment_metrics` timestamp windows).
5. **The 37-case sample omits major scored failure modes** `[CONFIRMED]`: Sample requests contain **0** `incentive_cost_usd` cases, **0** indivisible-block `max_confirmed_outcomes` cases, **0** combinatorial knapsack cases, **0** `day zero` test-feasibility cases, **0** active `$0` local exhaustion caps, **0** contaminated multi-delivery A/B arms, **0** multimodal placement sign-off cases, and miss **23 of 33** scored `secondary_metric` names.
6. **Runtime AI utilization must separate deterministic authority from semantic/visual reasoning** `[INFERRED]`: A **single agent with deterministic SQL/math/optimization tools, on-demand cached multimodal inspection, and an independent deterministic validator** matches the dataset's exact structure while avoiding multi-agent bloat and LLM arithmetic/look-ahead errors.

---

## 2. Complete Dataset Inventory

### 2.1 Files & CSVs `[CONFIRMED]`

| Path | Count | Unique Key | Key Structural Notes |
| --- | ---: | --- | --- |
| `dataset/marketing_requests.csv` | 500 rows | 500 `case_id` | 0 duplicates; 0 overlap with sample; 13 columns |
| `dataset/sample_marketing_requests.csv` | 37 rows | 37 `case_id` | Same 13 columns; covers all 30 campaigns |
| `dataset/sample_output.csv` | 37 rows | 37 `case_id` | 1-to-1 match with sample requests; 8 output columns |
| `dataset/output.csv` | 0 data rows | — | Exact 8-column submission header template |
| `dataset/campaign_briefs/` | 30 `.md` files | 30 `campaign_id` | Filenames are brand slugs (`starbucks.md`), **not** `campaign_XX.md`; `campaign_id` is inside body text (`- **Campaign ID** \`campaign_XX\``) |
| `dataset/media/` | 88 files | — | **60 `.jpg`**, **28 `.mp4`**; 100% referenced by `ads.sqlite` once `\n`-delimited carousel paths are split |

### 2.2 All Eight SQLite Databases `[CONFIRMED]`

| Database (`table`) | Rows | Primary Key | Nulls, Empty Values & Notable Patterns |
| --- | ---: | --- | --- |
| `ads.sqlite` (`ads`) | 221 | `ad_id` (221) | `ad_copy`: 3 NULL; `cta`: 18 NULL; `media_path`: **8 empty** (text-only: 7 Fanout + `ad_12` Starbucks), **6 multi-line `\n`-delimited carousels** (`ad_33`, `ad_36`, `ad_153` [8 slides DailyObjects]; `ad_103`, `ad_104`, `ad_106` [3 slides CHAGEE]); `ad_source`: `campaign` / `peer`; 40 distinct brands across 30 campaigns |
| `case_scopes.sqlite` (`case_scopes`) | 1,239 | `scope_id` (1,239) | 537 distinct non-null `case_id` (500 scored + 37 sample); **45 rows** with `case_id=NULL, eligible=NULL, max_spend_usd=NULL` (100% peer scopes); `eligible=1`: 726 (80 have `max_spend_usd=NULL`), `eligible=0`: 468 (all `max_spend_usd=NULL`); `language=NULL`: 2 rows (`scope_29`, `scope_110` in sample `case_01`); 0 scored cases with 0 eligible scopes |
| `delivery_report.sqlite` (`delivery_report`) | 2,155 | `delivery_id` (2,155) | 1,236 distinct `scope_id` (**3 ineligible scopes have 0 deliveries**: `scope_1457`/`case_639`, `scope_210`/`case_161`, `scope_243`/`case_58`); 2,110 `campaign` + 45 `peer`; `video_starts=NULL`: 1,252; 0 rows with `spend_usd <= 0`, `impressions <= 0`, `clicks > impressions`, or `delivery_date > as_of` |
| `outcome_reports.sqlite` (`outcome_reports`) | 4,571 | `report_id` (4,571) | Covers **100%** of 2,155 deliveries; `stage`: `funnel` (2,289 rows, 41 events) vs `outcome` (2,282 rows, 41 events); `count IS NULL`: **62** rows (exact 1-to-1 match with `settles_on IS NOT NULL`: **62** rows); `count == 0`: 40 rows; `measurement_definition IS NOT NULL`: 522 rows (166 distinct strings) |
| `secondary_reports.sqlite` (`secondary_reports`) | 2,193 | `report_id` (2,193) | 2,096 distinct deliveries (**59 deliveries lack any secondary report**: 42 campaign, 17 peer); `numerator IS NULL`: **77** rows (exact 1-to-1 match with `settles_on IS NOT NULL`: **77** rows); `denominator == 0`: **0** rows; `numerator > denominator`: **0** rows; 61 distinct `metric` names; 7 distinct `window_days` values |
| `ad_limits.sqlite` (`ad_limits`) | 792 | `limit_id` (792) | 324 scopes, 94 ads, 424 unique `(scope_id, ad_id)` pairs (all 424 have deliveries); `remaining_capacity` non-null in **18** rows (1 sample = `12`, 17 scored = `0`); 263 distinct `reason` strings |
| `ab_tests.sqlite` (`ab_tests`) | 210 | `(comparison_id, arm_id, delivery_id)` | **98** distinct `comparison_id` (**96 scored + 2 sample**), 2 arms (`arm_01`, `arm_02`), 210 unique `delivery_id`s; 84 comparisons have 2 rows, 14 have 3 rows (`arm_02` spans 2 deliveries); 0 cross-case comparisons |
| `video_segment_metrics.sqlite` (`video_segment_metrics`) | 594 | `segment_report_id` (594) | 270 distinct deliveries across 43 cases (26 scored, 17 sample, 0 peer) and 75 distinct ads |

---

## 3. Verified Entity-Relationship Map & Cardinalities `[CONFIRMED]`

```mermaid
erDiagram
    CAMPAIGN_BRIEFS ||--o{ MARKETING_REQUESTS : "campaign_id (embedded in brief text)"
    CAMPAIGN_BRIEFS ||--o{ ADS : "campaign_id"
    MARKETING_REQUESTS ||--|{ CASE_SCOPES : "case_id (1..4 scopes/case; NULL = peer)"
    CASE_SCOPES ||--o{ DELIVERY_REPORT : "scope_id (0..5 delivs/scope; 3 elig=0 have 0)"
    ADS ||--|{ DELIVERY_REPORT : "ad_id (1..2 delivs per scope+ad)"
    CASE_SCOPES ||--o{ AD_LIMITS : "scope_id + ad_id (0..3 temporal rows)"
    ADS ||--o{ AD_LIMITS : "ad_id"
    DELIVERY_REPORT ||--|{ OUTCOME_REPORTS : "delivery_id (1..4 rows; funnel & outcome)"
    DELIVERY_REPORT ||--o{ SECONDARY_REPORTS : "delivery_id (0..4 rows; multi-metric & snapshots)"
    DELIVERY_REPORT ||--o| AB_TESTS : "delivery_id (2..3 rows/comparison)"
    DELIVERY_REPORT ||--o{ VIDEO_SEGMENT_METRICS : "delivery_id (0..N timestamp windows)"
```

### Key Join Rules & Structural Exceptions `[CONFIRMED]`
- **Campaign Brief Index:** Parse `- **Campaign ID** \`campaign_XX\`` inside each `dataset/campaign_briefs/*.md` file rather than matching filenames.
- **Peer Scope Path:** Join peers via `ads.campaign_id = request.campaign_id AND ads.ad_source = 'peer'` → `delivery_report.ad_id` → `case_scopes.scope_id` (where `case_id IS NULL`). Never join peers by `case_id`.
- **Multi-Delivery `(scope_id, ad_id)` Pairs (10 pairs):** All 10 (`case_412`, `107`, `457`, `449`, `161`, `565`, `58`, `355`, `638`, `639`) have 2 same-date deliveries representing 2-delivery `arm_02` blocks in `ab_tests`. Four additional 3-row A/B tests (`case_52`, `219`, `541`, `596`) split `arm_02` across one `eligible=1` scope and one `eligible=0` open-prospecting scope.
- **Zero Orphaned FKs & Zero Cross-Campaign Leakage:** Every `scope_id`, `ad_id`, and `delivery_id` resolves cleanly; `ads.campaign_id == request.campaign_id` for 100% of non-peer deliveries.

---

## 4. Campaign Objectives & Measurement Definitions (All 30 Campaigns) `[CONFIRMED]`

| ID | Brand (`brief`) | Product / Service | Target Audience & Markets | Brief Primary Goal | Qualifying Outcome & Dedup Rule | Window / Deadline | Brief Budget / Test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `campaign_01` | IKEA (`ikea.md`) | Free wall-anchoring kit | Adults w/ eligible dresser; NYC, Chicago | Cost/unique kit request | Fulfillment log confirms eligible request; **1x/request** | ≤72h of cutoff | $600 / $300 |
| `campaign_02` | Target (`target.md`) | Featured Apple gifts | Holiday gift shoppers; Twin Cities, Chicago | **Net fulfilled units** | Paid, fulfilled **unit** (order line) net of cancels/returns | Return window settles; ≤72h | $650 / $320 |
| `campaign_03` | Starbucks (`starbucks.md`) | Starbucks app 1st order | Adults w/ iPhones; Seattle, Boston | Cost/1st fulfilled app order | Click→install ≤24h→1st paid order ≤48h→fulfilled; **1x/new customer** | 24h + 48h; ≤48h | $580 / $280 |
| `campaign_04` | Cadbury (`cadbury.md`) | Secret Santa free bar | UK adults at posters; London, W. Midlands | Cost/confirmed gift claim | Eligible QR poster claim confirmed for dispatch; **1x/claim**; blank if 0 | Closes 2026-12-20 23:59 UK | $640 / $320 |
| `campaign_05` | Postman (`postman.md`) | API Sprawl / FinServ PDF | Platform eng/API leads; US, Canada | Cost/unique guide download | Click→intended PDF delivered ≤48h; **1x/person**; blank if 0 | 48h download; ≤72h | $560 / $280 |
| `campaign_06` | AT&T (`att.md`) | 4-line BYOP switch | Households w/ 4 unlocked phones; DFW, Houston | Cost/4-line active household | 4 distinct lines active + transfers complete ≤7d; **1x/household**; blank if 0 | 7d activation; ≤4d | $700 / $350 |
| `campaign_07` | DailyObjects (`dailyobjects.md`) | Stack Leatherette case | Serviceable pin codes; Mumbai, Delhi NCR | Cost/retained case order | Paid, fulfilled compatible order net of cancels/returns; **1x/order** | Return/cancel; ≤48h | $460 / $230 |
| `campaign_08` | Apple (`apple.md`) | iPhone 18 Pro trade-in | Eligible iPhone/Android owners; CA, NY | Cost/completed estimate | First completed estimate for supported device/condition; **1x/first estimate** | Pre-value change; ≤4d | $780 / $390 |
| `campaign_09` | Samsung (`samsung.md`) | Galaxy Z Fold8 switch | Switchers from other brands; CA, TX ZIPs | Cost/retained Fold8 order | Paid, fulfilled Fold8 order net of cancels/returns; **1x/household** | Return/cancel; ≤3d | $620 / $310 |
| `campaign_10` | NVIDIA (`nvidia.md`) | DGX AI factory guide | Infra architects/eng leads; US NE, West Coast | Cost/unique guide download | First confirmed delivery of assigned guide post-click; **1x/person** | Delivery confirmed; ≤3d | $800 / $400 |
| `campaign_11` | Barnes & Noble (`barnes-and-noble.md`) | Calico Critters playsets | Adult gift shoppers; US NE, Midwest | **Net contribution** | Paid, fulfilled playset order after return window; **1x/order** | Return window; ≤3d | $440 / $220 |
| `campaign_12` | Ramp (`ramp.md`) | Token Spend Mgmt demo | Finance/ops leads w/ AI providers; NE, West Coast | Cost/attended demo | Attended demo for featured workflow; **1x/qualifying company** | Attendance settles; ≤4d | $770 / $380 |
| `campaign_13` | Fanout (`fanout.md`) | First 2-channel cross-post | Small marketing teams; US East, Pacific | Cost/1st confirmed cross-post | Scheduled launch post live on both test channels; **1x/workspace** | Posts settle; ≤3d | $560 / $280 |
| `campaign_14` | DraftKings (`draftkings.md`) | Fantasy app 1st open | Eligible adult football fans; US areas | Cost/1st app open | Attributed first app open after eligible new install (ends at open); **1x/install** | Pre-game window; ≤2d | $600 / $300 |
| `campaign_15` | Red Bull (`red-bull.md`) | Festive multipack | Festive shoppers; London, W. Midlands | Cost/verified multipack order | Paid, fulfilled featured-pack order; **1x/order** | Holiday fulfillment; ≤3d | $720 / $360 |
| `campaign_16` | Amul (`amul.md`) | Amul parlour purchase | Nearby shoppers; Parbhani, Nashik | Cost/verified in-store purchase | Paid purchase per campaign code confirmed by receipt; **1x/code** | Receipt confirmed; ≤2d | $450 / $220 |
| `campaign_17` | Renault (`renault.md`) | Kangoo E-Tech test drive | Small fleets/owner-ops; London, W. Midlands | Cost/attended test drive | Attended test drive in featured trim at dealer; **1x/business** | Pre-dealer release; ≤4d | $810 / $420 |
| `campaign_18` | Amazon (`amazon.md`) | First Amazon Grocery basket | New-to-Grocery shoppers; Atlanta, Chicago | Cost/fulfilled 1st basket | Paid, fulfilled first grocery order; **1x/eligible customer** | Orders settle; ≤4d | $640 / $320 |
| `campaign_19` | Flipkart (`flipkart.md`) | First Flipkart app order | New shoppers in serviceable pin codes; Hyd, Pune | Cost/completed 1st app order | First paid, delivered eligible app order post-click; **1x/customer** | Delivery confirmed; ≤3d | $670 / $330 |
| `campaign_20` | Nike (`nike.md`) | Air Monarch IV shoes | Everyday trainer shoppers; CA, NY | Cost/retained order | Paid, fulfilled, retained Air Monarch IV order; **1x/order** | Return window; ≤3d | $540 / $270 |
| `campaign_21` | PUMA (`puma.md`) | First PUMA app order | Mobile shoppers (no prior order); CO, TX | Cost/fulfilled 1st app order | Paid, fulfilled first order after attributed new install; **1x/customer** | Pre-drop expiry; ≤4d | $740 / $370 |
| `campaign_22` | CHAGEE (`chagee.md`) | Matcha & Da Hong Pao teas | Adults near pickup shops; LA, Orange County | Cost/fulfilled drink order | Fulfilled paid order for either featured drink; **deduped by order ID** | Pre-next promo; ≤2d | $480 / $240 |
| `campaign_23` | Stripe (`stripe.md`) | First Payment Link test | Small merchants; US East, Pacific | Cost/completed test checkout | First completed test-mode checkout on assigned link; **1x/merchant** | Test-mode settles; ≤3d | $620 / $310 |
| `campaign_24` | Lovable (`lovable.md`) | First published project | First-time builders; US NE, West Coast | Cost/verified 1st project | First published project w/ verified URL & workflow; **1x/builder** | Checks settle; ≤3d | $600 / $300 |
| `campaign_25` | JBL (`jbl.md`) | Soundgear Clips earbuds | Open-ear earbud shoppers; CA, FL | Cost/retained order | Paid, fulfilled order after return window; **1x/order** | Return window; ≤3d | $570 / $280 |
| `campaign_26` | Bose (`bose.md`) | Coastal Collection audio | Limited-edition buyers; NY, MA | **Net contribution** | Paid, fulfilled featured SKU order net of returns; **1x/order** | Return + stock; ≤3d | $690 / $340 |
| `campaign_27` | Hershey's (`hersheys.md`) | Creme Bars (Caramel/Affogato) | Festive shoppers; US NE, Midwest ZIPs | Cost/retained Creme Bar order | Paid, fulfilled order w/ ≥1 bar net of **returns & substitutions**; **1x/order** | Returns & subs; ≤4d | $620 / $310 |
| `campaign_28` | LinkedIn (`linkedin.md`) | First sandbox LinkedIn ad | B2B marketers at eligible orgs; TX, NY | Cost/verified 1st campaign | First campaign reaches published status in sandbox; **1x/organization** | Publishing settles; ≤3d | $510 / $250 |
| `campaign_29` | Cursor (`cursor.md`) | First agent-change review | Developers; US NE, West Coast | Cost/1st verified review | Assigned change passes starter tests & review submitted; **1x/developer** | Verification window; ≤3d | $660 / $330 |
| `campaign_30` | GitHub (`github.md`) | First Copilot app workflow | Developers/maintainers; US NE, West Coast | Cost/1st verified workflow | First starter workflow after new install verified vs expected output; **1x/developer** | Verification closes; ≤3d | $530 / $260 |

### Request Objective Overrides vs. Campaign Briefs `[CONFIRMED]`
- **500 Scored Request Objectives:** `cost_per_outcome`: **418**, `net_value`: **52**, `max_confirmed_outcomes`: **30**.
- Requests frequently **override** the brief's default objective:
  - `net_value` (52): `campaign_11` (20) and `campaign_26` (20) match their briefs, **plus 2 override requests each** in `campaign_02`, `07`, `18`, `20`, `22`, `27`.
  - `max_confirmed_outcomes` (30): `campaign_02` (18) matches its brief, **plus override requests** in `campaign_03` (4), `campaign_06` (2), `campaign_09` (2), `campaign_17` (2), `campaign_28` (2).
- **Request Budget vs. Brief Budget:** Briefs cite campaign-wide totals ($440–$810) and testing allowances ($220–$420); `marketing_requests.budget_usd` ($120–$215) is the exact remaining budget to reconcile for that request.

---

## 5. Temporal Resolution, Outcome & Secondary Metric Rules `[CONFIRMED]`

### 5.1 Exact Temporal Trap Inventory Across All 500 Scored Requests
- **Look-ahead (`reported_on > as_of`)**: **133** unique scored cases (`ad_limits`: 74, `outcome_reports`: 53, `secondary_reports`: 11, `ab_tests`: 0).
- **Future-effective (`reported_on <= as_of < effective_on`) in `ad_limits`**: **68** unique scored cases (**0** overlap with the 74 future-reported `ad_limits` cases → **142** `ad_limits` temporal cases total).
- **Combined Temporal-Trap Union**: **201** unique scored cases (`133 + 68`, zero overlap).

### 5.2 Outcome Reports (`outcome_reports.sqlite`)
1. **Stage Separation:** Only `stage = 'outcome'` matching `request.success_event` qualifies (0 event mismatches across scored outcome rows); `stage = 'funnel'` provides context only. Exactly **42** scored deliveries lack any `stage = 'outcome'` row (including all 38 past-campaign funnel-only reference extracts) → primary status = `unavailable`, value = `null`.
2. **Exact Pending Invariant:** `count IS NULL` in **62** rows, matching `settles_on IS NOT NULL` in the exact same 62 rows (`"Qualification review still open for this cohort."`).
3. **All 167 Multi-Snapshot `(delivery_id, event)` Pairs:**
   - **Revised before cutoff (83):** Signed reconciliation supersedes earlier cumulative snapshot (e.g., `case_161 → delivery_649`: `outcome-report_1354` [`90`, `09-14`] → `outcome-report_5217` [`83`, `09-25`]).
   - **Pending then settled by cutoff (30):** `NULL` row replaced by settled numeric count on/before `as_of` (e.g., `case_43 → delivery_820`: `outcome-report_1642` → `outcome-report_1643` [`20`]).
   - **Pending at cutoff, settled later (32):** Latest `<= as_of` row is `NULL` (`settles_on > as_of`); final count arrives after `as_of` (e.g., `case_83 → delivery_855`: `outcome-report_1724` [`NULL`] vs future `outcome-report_1725` [`0`, `04-30 > 04-22`]). Must stay `pending` / `null`.
   - **Revised after cutoff — look-ahead trap (22):** Numeric snapshot `<= as_of` restated lower after `as_of` (e.g., `case_59 → delivery_831`: `outcome-report_1666` [`220`, `07-16`] vs future `outcome-report_1669` [`120`, `07-25 > 07-24`]). Must use `220`.
4. **Placeholder & Incomplete-Day Definitions:** 20 rows carry `"Dashboard placeholder. The signed qualifying outcome report controls the decision."` (e.g., `case_58 → outcome-report_1452`); 19 rows carry `"Session denominator for this dashboard. The final day is incomplete."`
5. **Zero Qualifying Outcomes (`count == 0`):** Confirmed in **10** scored cases (`case_55`, `109`, `119`, `124`, `168`, `172`, `281`, `482`, `571`, `578`). Report `qualifying_outcomes = 0`, `primary.value = null`, `primary.status = "unavailable"`.

### 5.3 Secondary Reports (`secondary_reports.sqlite`) & All 10 `>=` Cases
1. **Exact Formula & Cleanliness:** `rate_pct = (numerator / denominator) * 100`. Zero rows with `denominator == 0` or `numerator > denominator`. Missing secondary report (59 deliveries) → `unavailable` / `meets_limit = null`; `numerator == 0` with `denominator > 0` → confirmed `0%`.
2. **Non-Monotonic Reopened Reconciliation (`case_189`):** On `delivery_947` (`ad_140`, `as_of=2026-11-13`), `secondary-report_2518` (`85/98 = 86.73%`, `11-09`) is superseded by `secondary-report_2517` (`NULL/98`, `11-12`, `settles_on=11-18`), with future `secondary-report_2519` (`85/98`, `11-18`). **Rule:** Select the latest snapshot with `reported_on <= as_of` **before** checking `numerator IS NULL`!
3. **All 10 Scored `>=` Cases** (every case carries **two** secondary metrics on eligible deliveries — the campaign's standard failure rate plus the `>=` share audit):

| Case (`campaign`) | Floor Check (`>=`) | Eligible Ad Results at `as_of` | Extra Rule / Trap | Outcome |
| --- | --- | --- | --- | --- |
| `case_76` (`04`) | `approved_poster_share_of_qr_entries >= 88%` | `ad_21`: `90/108 = 83.33%` (FAIL); `ad_23`: `97/110 = 88.18%` (PASS) | `ad_21` future outcome `outcome-report_1713` | Fund `ad_23` |
| `case_189` (`30`) | `correct_practice_org_share_of_workflow_starts >= 82%` | `ad_139`: `50/60 = 83.33%` (PASS); `ad_140`: **PENDING** (`secondary-report_2517`) | Question: defer pending ad, use settled alternative | Fund `ad_139` |
| `case_209` (`12`) | `target_company_share_of_booked_demos >= 80%` | `ad_54`: revised `101/120→93/120 = 77.5%` (FAIL); `ad_55`: `99/120 = 82.5%` (PASS) | `ad_54` future outcome `outcome-report_1969` | Fund `ad_55` |
| `case_349` (`05`) | `intended_audience_share_of_delivered_guides >= 80%` | `ad_24`: `93/120 = 77.5%` (FAIL); `ad_25`: `104/130 = 80.0%` (**EXACT PASS**) | `ad_24` future outcome `outcome-report_2259` | Fund `ad_25` |
| `case_358` (`30`) | `correct_practice_org_share_of_workflow_starts >= 82%` | `ad_139`: `68/87 = 78.16%` (FAIL); `ad_140`: `76/90 = 84.44%` (PASS) | `ad_139` future outcome `outcome-report_2266` | Fund `ad_140` |
| `case_380` (`04`) | `approved_poster_share_of_qr_entries >= 85%` | `ad_21`: `106/120 = 88.33%` (PASS); `ad_23`: revised `107/120→98/120 = 81.67%` (FAIL) | `ad_21` outcome revised pre-cutoff (`126→56`) | Fund `ad_21` |
| `case_382` (`23`) | `first_attempt_assigned_test_link_share >= 95%` | `ad_107`: `95/100 = 95.0%` (**EXACT PASS**); `ad_108`: `91/100 = 91.0%` (FAIL) | **2nd independent gate:** `live_mode_misrouting_rate == 0%` (`0/376` PASS) | Fund `ad_107` |
| `case_389` (`12`) | `target_company_share_of_booked_demos >= 75%` | `ad_54`: `60/80 = 75.0%` (**EXACT PASS**); `ad_55`: `72/100 = 72.0%` (FAIL) | `ad_54` outcome revised pre-cutoff (`75→45`) | Fund `ad_54` |
| `case_429` (`23`) | `first_attempt_assigned_test_link_share >= 94%` | `ad_107`: `93/100 = 93.0%` (FAIL); `ad_108`: `92/100 = 92.0%` (FAIL) | **2nd gate** passes (`0%` misroutes), **neither** clears `>= 94%` | **$0 allocated** (`$140` unallocated) |
| `case_431` (`05`) | `intended_audience_share_of_delivered_guides >= 84%` | `ad_24`: `108/126 = 85.71%` (PASS); `ad_25`: `96/122 = 78.69%` (`02-19`, FAIL) | `ad_25` future revision `secondary-report_2505` (`108/122`, `02-22 > 02-20`) | Fund `ad_24` |

---

## 6. Ad-Limit Constraints & Temporal History Patterns (`ad_limits.sqlite`) `[CONFIRMED]`

All **424** unique `(scope_id, ad_id)` pairs (792 rows) fall cleanly into 230 single-row pairs (100% `rep <= as_of AND eff <= as_of`) and **194** multi-row histories across **5 exact patterns**:

| Pattern | Pairs | Structure vs. `as_of` | Governing Rule & Example |
| --- | ---: | --- | --- |
| **A: Provisional → Signed → Future Revision** | 106 | `(rep≤,eff≤,>0)` → `(rep≤,eff≤,>0)` → `(rep>,eff>,>0)` | Ignore row 3 (look-ahead); signed row 2 supersedes provisional row 1 (`case_50 → scope_287/ad_01`: `ad-limit_09` [$91] → **`ad-limit_10` [$47]** → `ad-limit_11` [$42, future]) |
| **B: Provisional → Updated (>0) → Future-Effective Release** | 51 | `(rep≤,eff≤,>0)` → `(rep≤,eff≤,>0)` → `(rep≤,eff>,>0)` | Ignore row 3 (`effective_on > as_of` despite being reported on `as_of`); use row 2 (`case_115 → ad-limit_155` vs `ad-limit_156`) |
| **C: Provisional → Active `$0` Block → Future-Effective Release** | 17 | `(rep≤,eff≤,>0)` → **`(rep≤,eff≤,0)`** → `(rep≤,eff>,>0)` | **Active `$0` local block** (`remaining_capacity = 0`, *"local and cannot be transferred"*); future release is NOT effective yet! (`case_367 → scope_879/ad_13`: `ad-limit_300` [$130] → **`ad-limit_301` [$0, cap=0]** → `ad-limit_302` [$130, `eff=06-06 > 06-03`]) |
| **D: Provisional Quote → Signed Indivisible Block** | 10 | `(rep≤,eff≤,>0)` → `(rep≤,eff≤,>0)` | Signed indivisible full-block price supersedes provisional quote (`case_63`: `ad-limit_708` [$137] → **`ad-limit_707` [$131]**) |
| **E: Current Signed Finance Terms → Future Next-Cycle Revision** | 10 | `(rep≤,eff≤,>0)` → `(rep>,eff>,>0)` | Use current reservation terms only; ignore unapproved next-cycle revision (`case_59`: **`ad-limit_737` [$9.20]** vs `ad-limit_738` [$11.45, future]) |

- **Canonical Resolution:** Filter `reported_on <= as_of AND effective_on <= as_of`, then take the latest signed/updated row; effective cap = `min(case_scopes.max_spend_usd, active_ad_limit.max_spend_usd)`.
- **All 17 Active `$0` / `remaining_capacity = 0` Scored Cases:** `case_62`, `148`, `191`, `290`, `335`, `367`, `370`, `385`, `423`, `436`, `462`, `473`, `492`, `514`, `557`, `576`, `629`.
- **1 Sample `remaining_capacity` Row:** `case_01 → ad-limit_01` (`max_spend_usd = 55`, `remaining_capacity = 12`). Physical unit of `12` is `[UNRESOLVED]` and unused in `sample_output.csv`.

---

## 7. A/B Testing Validity & Test Feasibility `[CONFIRMED]`

### 7.1 Completed A/B Tests (`ab_tests.sqlite`: 98 Total = 96 Scored + 2 Sample)
- **Sample (2):** `ab-test_01` (`case_01`), `ab-test_32` (`case_32`).
- **Scored (96):**
  - **Clean isolated single-delivery-per-arm comparisons:** 51 (plus 2 sample = 53 total).
  - **Confounded multi-element comparisons (20, all scored):** `16` `copy+cta` (e.g., `ab-test_112`/`case_112`, `ab-test_123`/`case_123`) + `4` `cta+media` (e.g., `ab-test_246`/`case_246`). Valid **only for full-ad comparison**, NOT single-element causal credit.
  - **Clean poolable multi-delivery arm comparisons (9, all scored):** `arm_02` splits across 2 deliveries in the same eligible scope on the same date whose spend sums to `arm_01` (e.g., `ab-test_412`/`case_412`, `ab-test_107`/`case_107`, `ab-test_457`/`case_457`) → pool counts and spend.
  - **Contaminated, non-poolable multi-delivery arm comparisons (4, all scored):** `ab-test_52` (`case_52`), `ab-test_219` (`case_219`), `ab-test_541` (`case_541`), `ab-test_596` (`case_596`). `arm_02`'s second delivery ran in an `eligible=0` open-prospecting scope with unlinked rosters, repeat-shopper/household overlap, or post-assignment pacing (`assignment_method` explicitly documents contamination). **Never pool or grant clean causal credit.**
  - **Multi-delivery arm with unsettled outcomes (1, scored):** `ab-test_58` (`case_58`, `as_of=2026-08-28`: `delivery_698`/`699` both `NULL`, settling `2026-09-01`).
  - **Unsettled/missing secondary metrics (11):** Cannot treat arms with pending/unavailable secondary checks as cleared.

### 7.2 Test Feasibility — All 6 `day zero` Scored Cases (`ad_limits.reason`)
Formula: `delivery_days = ceil(min_sample / daily_assign)`, `result_date = start_date + delivery_days + review_days` (`start_date` is day zero), `test_cost = 2 * arm_media + setup_fee`, `available_for_test = budget_usd - rollout_spend`.

| Case (`as_of`, Target) | Rollout & Balance | Active Slot Terms | Cost / Audience / Timing | Feasible? |
| --- | --- | --- | --- | --- |
| `case_50` (`01-27`, Jan 31) | Budget $166; NYC $47 + CHI $68 = $115 → **$51 left** | Start Jan 28; $22/arm + $6 setup; 15/arm (34 avail, 18/d); 2d review | $50 ≤ $51 (PASS); 34 ≥ 15 (PASS); Jan 28 + 1d + 2d = Jan 31 (PASS) | **YES** |
| `case_88` (`01-27`, Jan 31) | Budget $166; NYC $81 + CHI $68 = $149 → **$17 left** | Same NY slot ($50 total, Jan 31 result) | $50 > $17 (**FAIL budget**) | **NO (budget)** |
| `case_138` (`12-09`, Dec 13) | Budget $181; LON $58 + WM $77 = $135 → **$46 left** | Talent starts **Dec 10**; $23/arm, $0 setup; 19/arm (24 avail, 21/d); 2d review | $46 ≤ $46 (PASS); 24 ≥ 19 (PASS); Dec 10 + 1d + 2d = **Dec 13** (PASS) | **YES** |
| `case_426` (`12-09`, Dec 13) | Same rollout ($135) → **$46 left** | Talent starts **Dec 11**; identical cost/audience/review | $46 ≤ $46; 24 ≥ 19; Dec 11 + 1d + 2d = **Dec 14 > Dec 13** (**FAIL timing**) | **NO (timing)** |
| `case_433` (`02-22`, Feb 25) | Budget $140; US $110 → **$30 left** | Start Feb 22, 2d review. **Std**: $28, 24/arm (30 avail, 12/d). **Accel**: $22, 16/arm (**17** avail, 16/d) | Std: Feb 26 (**FAIL timing**). Accel: $22 ≤ $30, 17 ≥ 16, **Feb 25** (PASS) | **YES (Accelerated)** |
| `case_459` (`02-22`, Feb 25) | Same rollout ($110) → **$30 left** (ignore provisional un-deduped `ad-limit_700` $19 / 28 avail) | Same start/review (`ad-limit_701`). **Std**: Feb 26 (**FAIL timing**). **Accel**: **13 < 16** avail (**FAIL audience**) | Neither mutually exclusive slot passes | **NO (neither slot fits)** |

### 7.3 Question-Priced Creative-Test Cases (14 Scored Requests = 7 Mirror Pairs)
Identical question, budget, and test prices per pair; differing active rollout caps control `fits_budget`:
- `campaign_06` ($32/arm, budget $215): `case_233` (cap $96) vs `case_352` (cap $69)
- `campaign_07` ($20/arm + $16 setup, budget $207): `case_374` (cap $88) vs `case_598` (cap $60)
- `campaign_12` ($24/arm + $12 setup, budget $196): `case_153` (cap $80) vs `case_182` (cap $60)
- `campaign_13` ($24/arm, budget $174): `case_91` (cap $83) vs `case_113` (cap $45)
- `campaign_17` ($28/arm, budget $204): `case_490` (cap $85) vs `case_592` (cap $69)
- `campaign_20` ($27/arm + $6 setup, budget $184): `case_121` (cap $52) vs `case_414` (cap $73)
- `campaign_22` ($27/arm, budget $176): `case_122` (cap $68) vs `case_446` (cap $51)

### 7.4 Conditional Settled-Zero Follow-Up Test Cases (20 Scored Requests = 10 Pairs)
Every question states: *"Account note: Recommend a follow-up creative test for `ad_XX` only if the current cohort has a settled count of zero."*
- **Settled `count == 0` at `as_of` (10 requests — propose follow-up test):** `case_55` (`10`), `case_109` (`13`), `case_119` (`12`), `case_124` (`24`), `case_168` (`06`), `case_172` (`17`), `case_281` (`29`), `case_482` (`22`), `case_571` (`04`), `case_578` (`23`).
- **Pending `NULL` at `as_of` (10 requests — do NOT propose test yet; settles to `0` after cutoff):** `case_83` (`17`), `case_210` (`29`), `case_232` (`22`), `case_235` (`12`), `case_260` (`10`), `case_263` (`13`), `case_366` (`06`), `case_406` (`24`), `case_432` (`04`), `case_525` (`23`).

---

## 8. Peer Evidence & Reference Extract Findings (All 57 `Q_PEER` Scored Cases) `[CONFIRMED]`

All **57** scored requests mentioning `peer`, `competitor`, or `benchmark` specify an exact `delivery_XXXX` reference extract and partition cleanly into **2 subtypes**:

1. **38 Past-Campaign Funnel-Only Reference Extracts** (e.g., `case_46`/`delivery_1963`, `case_57`/`delivery_1967`, `case_73`/`delivery_1988`, `case_99`/`delivery_2004`, `case_133`/`delivery_2031`, `case_140`/`delivery_2035`): All 38 point to `ad_source = 'campaign'` deliveries with **0** `stage='outcome'` rows and **0** `secondary_reports` rows (only `outbound_click` / `landing_page_session`). **Rule:** Reject as a quantitative benchmark; allocate solely on settled eligible client deliveries.
2. **19 Peer Creative-Idea + Benchmark-Check Cases** (`case_68`, `72`, `106`, `131`, `160`, `170`, `176`, `190`, `193`, `229`, `283`, `300`, `331`, `359`, `371`, `377`, `384`, `494`, `601`):
   - **17** point to `ad_source = 'peer'` deliveries across **9 distinct peer brands** (New Balance, Meesho, Anker soundcore, Best Buy, Lindt, Square, Google Pixel, Ford Pro UK, Dunkin'); **2** (`case_190`, `case_193`) point to CHAGEE `ad_102` (`ad_source = 'campaign'`, funnel-only).
   - **Comparability Rule:** **All 19** reference extracts have **0 secondary reports** (`secs = []`), and 15 of 19 either lack outcomes or measure a different product/event (e.g., `fulfilled_garmin_unit` vs Target Apple units; `retained_aeroclip_order` vs JBL Soundgear Clips; `verified_in_store_footwear_sale` vs Nike online retained orders). Even the 4 with matching event names (`case_72`/`331` Meesho, `case_377`/`601` Dunkin') lack secondary safety checks and cite funnel engagement. **Never** transfer engagement/KPI targets for allocation; **do** inspect the referenced creative visually at runtime to propose one grounded creative idea with an exact visual/copy citation.

---

## 9. Creative & Media Investigation Findings `[CONFIRMED]`

### 9.1 Complete Inventory of All 46 Multimodal Placement-Clearance Scored Cases (23 Mirror Pairs, 0 Overlaps)

| Group | Campaign | Mirror Case Pair(s) | Ads / Served Media & Timestamp Window | Visually Verified Ground Truth (Pixels / Frames / Copy) |
| --- | --- | --- | --- | --- |
| **Signed Handoff** (30 cases / 15 pairs) | `01` IKEA | `case_305` vs `409` | `ad_213` (`family-context...jpg`) vs `ad_212` (`wall-anchoring...preview...jpg`) | `ad_213`: written headline *"Anchoring furniture keeps homes safer"* + drill (`305`); `ad_212`: **tilted dresser w/ open drawers** (`409`) |
| | `03` Starbucks | `case_249` vs `394` | Same `scheduled-pickup...mp4` (10.01s): `ad_192` (**0–3.9s**) vs `ad_193` (**0–10.005s**) | `00:02–00:03`: *"Order ahead in the app"* (`ad_192`, ≤4s slot `249`); `00:05–00:06`: **pickup-time selector UI** (`ad_193`, `394`) |
| | `05` Postman | `case_241` vs `579` | `ad_211` (`api-platform-guide...jpg`) vs `ad_210` (`...finserv-guide...jpg`) | Identical layout/icons; book cover subtitle differs: general (`ad_211`, `241`) vs *"for Financial Services"* (`ad_210`, `579`) |
| | `06` AT&T | `case_127` vs `612` | Same `bring-your-phone-video...mp4` (12.01s): `ad_196` (**1.7–5.4s**) vs `ad_197` (**7.2–11.6s**) | `00:01–00:05`: *"Same phones. New plan."* unpriced (`ad_196`, `127`); `00:07–00:11`: **"$25/mo per line for 4 lines"** (`ad_197`, `612`) |
| | `08` Apple | `case_93` vs `454` | `ad_214` (`android-trade-in...jpg`) vs `ad_215` (`iphone-trade-in...jpg`) | `ad_214` = **dark/black iPhone hero** (`93`); `ad_215` = **light silver front-and-back render** (`454`); finish absent from filenames |
| | `09` Samsung | `case_216` vs `456` | Same `fold8-quick-share...mp4` (15.02s): `ad_195` (**0–5.2s**) vs `ad_194` (**7.8–12.0s**) | `00:00`: *"SAMSUNG presents"* cast intro (`ad_195`, `216`); `00:08–00:10`: **Fold8 screen labeled "Quick Share"** (`ad_194`, `456`) |
| | `18` Amazon | `case_391` vs `435` | `ad_221` (`feeding-a-household`, 4.9–10.5s) vs `ad_220` (`fiber-staples`, 4.9–10.5s) | `ad_221` (`00:05–00:10`): **shared family meal table w/ kids** (`391`); `ad_220`: **solo kitchen-counter green-juice sequence** (`435`) |
| | `19` Flipkart | `case_388` vs `455` | `ad_216` vs `ad_217` (shared `apparel-first-order...jpg`, CTA `Shop Now`) | Image is textless black polo photo; body copy is **English** (`ad_216`, `388`) vs **Telugu** (`ad_217`, `455`) |
| | `20` Nike | `case_78` vs `588` | `ad_219` (`on-and-off-field...jpg`) vs `ad_218` (`work...jpg`) | `ad_219` = **white upper + contrasting navy Swoosh** (`78`); `ad_218` = **all-black shoe** (`588`); color absent from filenames |
| | `23` Stripe | `case_376` vs `536` | `ad_205` (`share-a-payment-link`, 21.0–25.8s) vs `ad_204` (`get-paid-without-code`, 20.7–24.5s) | `ad_205` (`00:21–00:25`): **checkout + payment-method list** (`376`); `ad_204` (`00:20–00:24`): **purple Payment Links title card** (`536`) |
| | `24` Lovable | `case_126` vs `228` | Same `tools-that-fit-15s...mp4` (15.02s): `ad_199` (**0–5.2s**) vs `ad_198` (**6.3–11.5s**) | `00:00–00:05`: group-chat shift problem (`ad_199`, `126`); `00:06–00:11`: **populated weekly shift schedule ("This week")** (`ad_198`, `228`) |
| | `25` JBL | `case_71` vs `192` | Same `soundgear-sisters-training...mp4` (53.94s): `ad_200` (**0.4–4.4s**) vs `ad_201` (**31.7–35.8s**) | `00:00–00:04`: forward-facing running + training caption (`ad_200`, `71`); `00:33–00:34`: **side-on close-up of blue clip** (`ad_201`, `192`) |
| | `27` Hershey's | `case_86` vs `397` | `ad_208` (`creme-bars-15s`, 0–3.1s) vs `ad_209` (`creme-bars-6s`, 0–3.1s) | `ad_208` (`00:00`): **train rider holding bar** (`86`); `ad_209` (`00:00`): **legible Salted Caramel Creme isolated pack shot** (`397`) |
| | `29` Cursor | `case_246` vs `379` | `ad_206` (`review-agent-work-faster`, 0–2.9s) vs `ad_207` (`demo-first-review`, 0–3.0s) | `ad_206` (`00:00–00:02`): **green-sweater discussion, laptop out of frame** (`246`); `ad_207`: **presenter at open MacBook** (`379`) |
| | `30` GitHub | `case_268` vs `627` | Same `automate-release-notes...mp4` (11.97s): `ad_202` (**2.7–6.2s**) vs `ad_203` (**8.7–11.6s**) | `00:03–00:05`: **"New automation"** setup modal + Trigger fields (`ad_202`, `268`); `00:10–00:11`: **draft w/ "Highlights"** (`ad_203`, `627`) |
| **Amul Nashik Crop/Lock** (4 cases / 2 pairs) | `16` Amul | `case_52`/`457` (`ad-limit_703..706`), `case_638`/`639` (`question`) | `ad_71`, `ad_167` → `nashik-scooping-parlour-1931441694681199.jpg` | Bottom ~24% prints **"SAMBHAJINAGAR, MAHARASHTRA-431136"** (wrong city!). Top-76% crop clears `case_52`/`457`/`638`; locked full-image rule **blocks `case_639`** ($0 allocated) |
| **Artwork Sign-Offs `ad-limit_626..696`** (12 cases / 6 pairs) | `03` Starbucks | `case_236` vs `570` | `ad_13` (`scheduled-pickup...mp4`) vs `ad_12` (text-only, `media_path=""`) | Mobile video w/ pickup selector (`236`) vs caption-only placement (`570`) |
| | `04` Cadbury | `case_237` vs `614` | `ad_23` (`shushing-santa-10s.mp4`) vs `ad_21` (`jeff-6s.mp4`) | `ad_23` (`00:00`): **silent graphic card w/ gift promise & search line** (`237`); `ad_21` (`00:01`): **live Postal Service booth + purple board** (`614`) |
| | `07` DailyObjects | `case_188` vs `303` | `ad_34` (single `...-03.jpg`) vs `ad_33` (8-slide gallery `...-01`..`-08.jpg`) | `ad_34` (`-03.jpg`): **hand holding dark-red case + camera cutout** (`188`); `ad_33` (`-01.jpg` cover): **multi-colorway fan** + in-hand frame (`303`) |
| | `12` Ramp | `case_75` vs `103` | `ad_54` (`ai-cost-ownership...jpg`, `Learn More`) vs `ad_55` (`ai-spend-visibility...jpg`, `Request a demo`) | `ad_54`: *"See spend by team, project or key"* (`75`); `ad_55`: *"Trace changes by provider and model"* (`103`) |
| | `17` Renault | `case_162` vs `625` | `ad_75` (`discover-kangoo...jpg`, `Learn More`) vs `ad_76` (`kangoo-electric-test-drive...jpg`, `Book Now`) | `ad_75`: generic **"RENAULT KANGOO VAN"** (`162`); `ad_76`: explicit **"RENAULT KANGOO E-TECH ELECTRIC"** (`625`) |
| | `22` CHAGEE | `case_101` vs `513` | `ad_102` (`...-01.jpg`) vs `ad_101` (`...-02.jpg`) | `ad_102`: **single cocoa-topped Da Hong Pao cup + tea inset** (`101`); `ad_101`: **two matcha cups together incl. green-topped cup** (`513`) |

*(Note: Every single one of the 30 Signed Handoff and 12 Artwork Sign-Off cases is flanked in `ad_limits` by a superseded preliminary/unsigned spec AND a future `reported_on > as_of` next-booking decoy with opposite creative requirements.)*

### 9.2 Exact 88-File Media Inspection Accounting `[CONFIRMED]`

| Media Category | Count (`.jpg` / `.mp4`) | Audit Status | Runtime Role |
| --- | ---: | --- | --- |
| **Visually inspected via `read_file` (Turns 1–2)** | **34** (`18` / `16`) | Pixel/frame-verified; covers all key decision assets of all **46** placement-clearance cases (plus CHAGEE `ad_102` used in `case_190`/`193`) | Re-inspected & cached on-demand by submitted agent |
| **Uninspected peer-extract JPEGs for the 19 `peer_creative_idea` cases** | **9** (`9` / `0`) | Disk existence & path integrity verified only (9 peer brands) | **Required on-demand runtime visual inspection** (cached across pairs) |
| **Remaining uninspected eligible DailyObjects carousel slides** (`-02`, `-04`..`-08`) | **6** (`6` / `0`) | Disk existence & `\n` carousel split verified only (`-01` & `-03` visually inspected) | Optional on-demand runtime inspection |
| **Other uninspected peer media (`ads.sqlite` non-extract peers)** | **5** (`5` / `0`) | Disk existence verified only (`9 + 5 = 14` total peer media files) | On-demand runtime only if invoked |
| **Other uninspected campaign / ineligible-scope media** | **34** (`22` / `12`) | Disk existence & exact MP4 duration verified only (includes 8 ineligible-scope assets in clearance cases) | On-demand runtime only when requested |
| **Total `dataset/media/`** | **88** (`60` / `28`) | **100% path/integrity/duration verified (`34 + 54 = 88`)** | — |

---

## 10. Net-Value & Special Optimization Archetypes `[CONFIRMED]`

### 10.1 All 52 Scored `net_value` Cases (3 Complete Buckets, Zero Missing Economics)

| Bucket | Count | Campaign(s) & Exact Case IDs | Financial Input Source & Exact Formula | Edge Cases / Traps |
| --- | ---: | --- | --- | --- |
| **Bucket 1: CSV `outcome_value_usd`** | **36** | `campaign_11` B&N ($26, 18 cases): `case_150`, `177`, `180`, `183`, `199`, `211`, `222`, `273`, `339`, `407`, `451`, `458`, `472`, `557`, `559`, `577`, `589`, `606`<br>`campaign_26` Bose ($42, 18 cases): `case_67`, `81`, `151`, `155`, `212`, `227`, `243`, `285`, `304`, `364`, `399`, `460`, `468`, `474`, `492`, `547`, `591`, `610` | `hist_net_value = outcomes * outcome_value_usd - spend_usd`. Rank by **ROI = `hist_net_value / spend_usd`** (confirmed by sample `case_12`: $5.39/$ vs $4.70/$; **0** scored divergences across all 36 cases) | 6 operational/settlement blockers: `pend_sec` (`case_222`, `399`), `pend_out` (`case_227`, `559`), active `$0` cap (`case_492`, `557`) |
| **Bucket 2: Signed `ad_limits.reason` + CSV `incentive_cost_usd`** | **10** | `07`: `case_245` ($10.50/$7.40, ic=$0.75), `282` ($6.00/$9.40, ic=$0.65)<br>`18`: `case_343` ($6.10/$9.40, ic=$0.80), `626` ($11.60/$6.75, ic=$1.25)<br>`20`: `case_145` ($28.00/$18.00, ic=$2.00), `346` ($17.80/$27.85, ic=$3.00)<br>`22`: `case_59` ($9.20/$6.30, ic=$0.55), `470` ($5.85/$7.10, ic=$0.60)<br>`27`: `case_291` ($5.20/$7.55, ic=$0.65), `518` ($8.15/$6.10, ic=$0.70) | Full-budget mutually exclusive reservations; exact formula in `question`: `floor(price * hist_outcomes / hist_spend) * (signed_contrib - incentive_cost_usd) - price`. Allocate $0 if neither eligible ad has positive net value | Every case has a **future unapproved next-cycle finance revision** in `ad_limits` (`rep > as_of`); `case_59` also has future outcome `outcome-report_1669` |
| **Bucket 3: Signed Per-Ad Terms in `question`** | **6** | `02` Target: `case_36` ($22/$25), `532` ($18/$25)<br>`11` B&N: `case_44` ($22/$25), `569` ($18/$25)<br>`26` Bose: `case_158` ($22/$25), `296` ($18/$25) | Both CSV economic columns blank; `question` provides signed per-ad contribution (already net of returns & offer credits) for a single full-budget block | Must parse per-ad contribution amounts from `question` |

### 10.2 Indivisible Full-Block `max_confirmed_outcomes` Cases (10 Scored Requests)
`case_54`, `63`, `197`, `247`, `307`, `308`, `440`, `477`, `520`, `586` (across `campaign_03`, `06`, `09`, `17`, `28`). Book at most **one** complete block at its signed quote (ignoring superseded provisional quote in `ad_limits`); project whole outcomes via `floor(block_quote / hist_spend * hist_outcomes)` and check settled secondary limit.

### 10.3 Combinatorial Portfolio Knapsack Cases (`case_293` vs. `case_442`, Starbucks)
Budget $120; 3 fixed non-proratable options: Seattle video ($60, `ad_13`, 12 orders, `3/20 = 15%` uninstalls), Boston text ($60, `ad_12`, 8 orders, `1/20 = 5%`), or Two-market bundle ($42 SEA + $58 BOS = $100, 17 orders, `1/12 = 8.33%` SEA, `1/18 = 5.56%` BOS, combined `2/30 = 6.67%`). Active signed Seattle cap = **$62** (`ad-limit_16`/`19`; ignore future June 3 look-ahead cap `$57` in `ad-limit_17`/`20`!):
- **`case_293`** (account-wide 10% cap only): Book **Seattle ($60) + Boston ($60) = $120**, 20 orders, combined `4/40 = 10.0% <= 10%` ($0 unallocated).
- **`case_442`** (adds one sentence: *"There is also a 12% uninstall cap in every funded market"*): Disqualifies standalone Seattle (`15% > 12%`); must book **Two-market bundle ($42 SEA + $58 BOS = $100)**, 17 orders, `$20` unallocated.

---

## 11. Output Contract & Sample-Output Audit Implications `[CONFIRMED]`

Programmatic audit of all **37** worked rows in `dataset/sample_output.csv` confirmed **0** JSON errors, **0** budget-reconciliation failures, **0** ineligible allocations, and **0** scope/ad-cap violations. Key contract implications for implementation:
1. **Strict CSV / JSON Format:** Exact 8-column header, 500 scored rows, UTF-8 LF, single-line compact JSON arrays (`[]` when empty), JSON `null` for pending/unavailable values, numeric `0` for confirmed zero counts.
2. **Budget Rule:** `sum(allocations_json[*].allocation_usd) + unallocated_budget_usd == budget_usd`. Never deduct proposed A/B test costs from `unallocated_budget_usd`.
3. **Richer `decision_metrics_json` Preferred:** Include `spend_usd`, `qualifying_outcomes`, and `secondary.numerator` / `secondary.denominator` (matching newer worked samples `case_636`/`637`).
4. **Contract Fields Absent from Samples (`[UNRESOLVED]` exact optional keys):** `output_json.md` requires `fits_deadline` when a test deadline is given and forecasts/uncertainty fields when requested (`projected` / `partial_window` / `unavailable` statuses), yet none of the 37 worked samples instantiate them. Establish a clean, self-documenting, consistent schema (e.g., `fits_deadline`, `result_date`, `delivery_days`, `review_days`) and verify it in `code/evaluation/main.py`.
5. **Dual Submission Deliverables:** Generate `output.csv` strictly via API (zero manual patching); include `evaluation/evaluation.md` (1 verdict per scored `case_id`), scored agent traces, and measured `evaluation/usage_report.md` (runtime tokens/costs only — never mixed with Antigravity dev tokens) inside `code.zip`; package `log.txt` + `agent-trace.zip` inside `chat_transcript.zip`.

---

## 12. Epistemic Summary & Unresolved Questions

| Category | Verified Items |
| --- | --- |
| **Confirmed Facts (`[CONFIRMED]`)** | 8 SQLite DBs; 0 orphaned FKs; 30 slug-named briefs; 88 media files (34 visually inspected, 54 integrity/duration-verified); 500 scored requests (`418` CPO / `52` net_value [36+10+6] / `30` max_outcomes); Bucket-1 ROI ranking rule (`net_value / spend_usd`, 0 scored divergences); 133 look-ahead + 68 future-effective = 201 temporal-trap cases; 17 active `$0` local caps; 10 `>=` cases (2 dual Stripe checks, 1 reopened-pending `case_189`); 96 scored + 2 sample A/B tests (20 multi-diff, 4 contaminated, 10 clean multi-deliv); 46 multimodal placement-clearance cases (23 pairs) + 19 `peer_creative_idea` cases = 65 visual cases (0 overlap); 38 past-campaign funnel-only extracts; 20 settled-zero conditional tests (10 pairs); 14 question-priced creative tests (7 pairs); 6 `day zero` feasibility cases; 10 indivisible blocks; 2 combinatorial knapsack cases |
| **Strongly Supported Interpretations (`[INFERRED]`)** | Greedy cap-filling allocation order (by lowest CPO or highest ROI) for continuous splits; single agent + deterministic tools + cached on-demand vision + independent validator as the optimal architecture for both 30%/30%/30%/10% scoring and token efficiency |
| **Unresolved / Genuine Gaps (`[UNRESOLVED]`)** | (1) Physical unit of `remaining_capacity = 12` in sample `ad-limit_01` (no impact on scored set where all 17 non-null rows are `0`); (2) Exact preferred auxiliary JSON key names for `fits_deadline` timing breakdown and `projected` forecast uncertainty fields beyond the base `output_json.md` keys; (3) Tie-breaking rule if two eligible ads in the same scope ever tie identically on primary metric |

---

## 13. Implications for Book 1 Research & Agent Design

1. **Architecturally Eliminate Look-Ahead & Arithmetic Errors:** Enforce `reported_on <= as_of` (all tables) and `effective_on <= as_of` (`ad_limits`) inside the deterministic SQL retrieval layer so future records **never enter LLM context**; keep latest-snapshot selection *before* null filtering (`case_189`); give Python deterministic code **final authority** over every metric, boundary check (`<=`/`>=`), floor projection, `day zero` calendar arithmetic, knapsack selection, and budget reconciliation.
2. **Use LLM Reasoning Specifically Where Static Rules Fail:** Deploy a structured LLM Requirement Compiler over `question` + active `ad_limits.reason` to capture heterogeneous free-text rules (all 12 `ad-limit_626..696` sign-offs used different wording than the 30 `"Signed trafficking handoff"` cases; `case_442` flips on one sentence; `case_382`/`429` add a second independent check; `case_55..578` gate tests on settled-zero status), plus LLM causal-attribution review of `ab_tests.assignment_method` and grounded rationale/test-design synthesis.
3. **On-Demand, Timestamp-Bounded, Cached Multimodal Tool:** Invoke vision inspection selectively on the **65** visual-requiring scored cases (46 placement-clearance + 19 peer-idea) plus any explicit creative-edit request; always inspect the exact served image or `video_segment_metrics` played frame window (never whole videos or filenames); cache results by `(media_path, start_ms, end_ms, requirement_hash)` to halve vision cost across mirror pairs.
4. **Independent Validator + 3-Way Ablation for Code ZIP & AI Interview Proof:** Build `code/evaluation/main.py` to test every discovered trap (`case_189`, `367`, `429`, `442`, `459`, `639`, `case_52`/`219`/`541`/`596`, Bucket 2/3 `net_value`, 46 clearance cases) and run controlled ablations (**Deterministic-Only** vs. **+Text LLM** vs. **+Multimodal Vision**) with clean `UsageTracker` instrumentation so every architectural claim is backed by measured accuracy and token/cost data in `evaluation/evaluation.md`, `evaluation/usage_report.md`, and the 30-minute AI interview.
