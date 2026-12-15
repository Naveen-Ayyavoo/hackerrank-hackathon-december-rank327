"""TDD tests for Track A: P1.5 (Unified 4-Operator Decision Engine & Deterministic A/B Analyzer)."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import re
import shutil
import sqlite3
import time
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import pytest
from agent.compiler import compile_deterministic_constraints
from agent.ingestion import RawDatasetSnapshot, load_dataset
from agent.knowledge import compile_all_campaign_briefs
from agent.models import (
    CaseConstraintSet,
    CaseEvidenceContext,
    CheckMode,
    ComparisonOperator,
    ComparisonSummary,
    ComplianceState,
    ConfidenceLevel,
    CreativeComplianceVerdict,
    DecisionLedger,
    DeliveryEvidence,
    EligibleCandidate,
    IndivisibleBlockSpec,
    KnapsackBundleOption,
    KnapsackSpec,
    MarketingRequest,
    MetricStatus,
    MetricValue,
    NetValueTerm,
    ObjectiveType,
    PooledDeliveryResult,
    SecondaryMetricCheck,
    SharedCapRule,
    TestSlotSpec,
    UnresolvedCondition,
    WorkloadId,
)

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"
AGENT_DIR = CODE_DIR / "agent"


@pytest.fixture(scope="module")
def snapshot() -> RawDatasetSnapshot:
    return load_dataset(DATASET_DIR)


@pytest.fixture(scope="module")
def compiled_briefs(snapshot: RawDatasetSnapshot) -> MappingProxyType:
    return compile_all_campaign_briefs(snapshot.raw_briefs)


@pytest.fixture(scope="module")
def sample_expected() -> dict[str, dict[str, str]]:
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _index_raw(snap: RawDatasetSnapshot) -> dict[str, object]:
    scopes_by_case: dict[str, list[dict[str, object]]] = defaultdict(list)
    scope_by_id: dict[str, dict[str, object]] = {}
    for sc in snap.case_scopes:
        row = dict(sc)
        scope_by_id[str(row["scope_id"])] = row
        if row.get("case_id"):
            scopes_by_case[str(row["case_id"])].append(row)

    delivs_by_scope: dict[str, list[dict[str, object]]] = defaultdict(list)
    deliv_by_id: dict[str, dict[str, object]] = {}
    for d in snap.delivery_report:
        row = dict(d)
        deliv_by_id[str(row["delivery_id"])] = row
        delivs_by_scope[str(row["scope_id"])].append(row)

    outs_by_deliv: dict[str, list[dict[str, object]]] = defaultdict(list)
    for o in snap.outcome_reports:
        outs_by_deliv[str(o["delivery_id"])].append(dict(o))

    secs_by_deliv: dict[str, list[dict[str, object]]] = defaultdict(list)
    for s in snap.secondary_reports:
        secs_by_deliv[str(s["delivery_id"])].append(dict(s))

    lims_by_sa: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for lim in snap.ad_limits:
        lims_by_sa[(str(lim["scope_id"]), str(lim["ad_id"]))].append(dict(lim))

    return {
        "scopes_by_case": scopes_by_case,
        "scope_by_id": scope_by_id,
        "delivs_by_scope": delivs_by_scope,
        "deliv_by_id": deliv_by_id,
        "outs_by_deliv": outs_by_deliv,
        "secs_by_deliv": secs_by_deliv,
        "lims_by_sa": lims_by_sa,
    }


def _active_limits_for_request(
    snap: RawDatasetSnapshot, req: MarketingRequest
) -> list[dict[str, object]]:
    aof = req.as_of.isoformat()
    case_sids = {str(s["scope_id"]) for s in snap.case_scopes if s["case_id"] == req.case_id}
    return [
        dict(lim)
        for lim in snap.ad_limits
        if str(lim["scope_id"]) in case_sids
        and lim["reported_on"] <= aof
        and lim["effective_on"] <= aof
    ]


def _copy_shuffled_dataset(tmp_path: Path, seed: int = 777) -> Path:
    rng = random.Random(seed)
    dst = tmp_path / f"shuffled_ds_{seed}"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(DATASET_DIR / "campaign_briefs", dst / "campaign_briefs")
    shutil.copytree(DATASET_DIR / "media", dst / "media")
    (dst / "deliveries.sqlite").write_bytes(b"")

    for csv_name in ("marketing_requests.csv", "sample_marketing_requests.csv"):
        with (DATASET_DIR / csv_name).open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or ())
            rows = list(reader)
        rng.shuffle(rows)
        with (dst / csv_name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    db_names = (
        "ab_tests.sqlite",
        "ad_limits.sqlite",
        "ads.sqlite",
        "case_scopes.sqlite",
        "delivery_report.sqlite",
        "outcome_reports.sqlite",
        "secondary_reports.sqlite",
        "video_segment_metrics.sqlite",
    )
    for db_name in db_names:
        src_con = sqlite3.connect(f"file:{(DATASET_DIR / db_name).as_posix()}?mode=ro", uri=True)
        dst_con = sqlite3.connect(dst / db_name)
        tables = src_con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table'"
        ).fetchall()
        for tbl_name, create_sql in tables:
            dst_con.execute(create_sql)
            rows = src_con.execute(f"SELECT * FROM {tbl_name}").fetchall()
            rng.shuffle(rows)
            if rows:
                placeholders = ",".join("?" for _ in rows[0])
                dst_con.executemany(f"INSERT INTO {tbl_name} VALUES ({placeholders})", rows)
        dst_con.commit()
        dst_con.close()
        src_con.close()
    return dst


def _make_dummy_request(
    *,
    case_id: str = "synth_solver",
    question: str = "Allocate budget deterministically.",
    as_of: date = date(2026, 6, 5),
    decision_deadline: date = date(2026, 6, 10),
    budget_usd: Decimal = Decimal("100"),
    objective: ObjectiveType = ObjectiveType.COST_PER_OUTCOME,
    outcome_value_usd: Decimal | None = None,
    incentive_cost_usd: Decimal | None = None,
    secondary_operator: ComparisonOperator = ComparisonOperator.LE,
    secondary_limit_pct: Decimal | int = 10,
) -> MarketingRequest:
    return MarketingRequest(
        case_id=case_id,
        campaign_id="campaign_01",
        question=question,
        as_of=as_of,
        decision_deadline=decision_deadline,
        budget_usd=budget_usd,
        objective=objective,
        success_event="qualifying_order",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric="return_rate",
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
    )


def _make_synthetic_snapshot(
    *,
    case_id: str,
    ads: tuple[dict[str, object], ...],
    scopes: tuple[dict[str, object], ...],
    deliveries: tuple[dict[str, object], ...],
    outcomes: tuple[dict[str, object], ...],
    secondaries: tuple[dict[str, object], ...],
    ad_limits: tuple[dict[str, object], ...] = (),
    ab_tests: tuple[dict[str, object], ...] = (),
) -> RawDatasetSnapshot:
    return RawDatasetSnapshot(
        ab_tests=tuple(MappingProxyType(r) for r in ab_tests),
        ad_limits=tuple(MappingProxyType(r) for r in ad_limits),
        ads=tuple(MappingProxyType(r) for r in ads),
        case_scopes=tuple(MappingProxyType(r) for r in scopes),
        delivery_report=tuple(MappingProxyType(r) for r in deliveries),
        outcome_reports=tuple(MappingProxyType(r) for r in outcomes),
        secondary_reports=tuple(MappingProxyType(r) for r in secondaries),
        video_segment_metrics=(),
        scored_requests=(),
        sample_requests=(),
        raw_briefs=MappingProxyType({}),
        media_inventory=MappingProxyType({}),
    )


# ---------------------------------------------------------------------------
# 1. Zero-AI Static Guard & Contract Signatures
# ---------------------------------------------------------------------------


class TestSolverStaticAndContracts:
    def test_ast_zero_ai_calls_and_no_hardcoded_answers(self) -> None:
        from agent import solver  # noqa: F401

        solver_path = AGENT_DIR / "solver.py"
        src = solver_path.read_text(encoding="utf-8")
        tree = ast.parse(src)

        forbidden_modules = {
            "openai",
            "anthropic",
            "google",
            "httpx",
            "requests",
            "urllib",
            "sqlite3",
            "subprocess",
            "asyncio",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod.split(".")[0] not in forbidden_modules

        assert re.search(r"\b(?:case|ad|scope)_\d+\b", src) is None
        assert "sample_output" not in src
        assert "marketing_requests" not in src

    def test_all_four_operators_and_top_level_entrypoints_exist(self) -> None:
        from agent.solver import (
            AllocationProgram,
            CandidateValuation,
            EvidenceReducer,
            TestFeasibilityEvaluator,
            analyze_ab_comparisons,
            solve_case,
        )

        assert callable(EvidenceReducer.reduce_case)
        assert callable(CandidateValuation.evaluate)
        assert callable(AllocationProgram.allocate)
        assert callable(TestFeasibilityEvaluator.evaluate)
        assert callable(analyze_ab_comparisons)
        assert callable(solve_case)


# ---------------------------------------------------------------------------
# 2. Gate: 37/37 Official Sample Mathematical Parity
# ---------------------------------------------------------------------------


class TestSampleParity37:
    def test_37_of_37_official_sample_parity(
        self,
        snapshot: RawDatasetSnapshot,
        sample_expected: dict[str, dict[str, str]],
    ) -> None:
        from agent.solver import solve_case

        assert len(snapshot.sample_requests) == 37
        matched = 0
        for req in snapshot.sample_requests:
            ledger = solve_case(req, snapshot)
            assert isinstance(ledger, DecisionLedger)
            assert ledger.case_id == req.case_id

            ora = sample_expected[req.case_id]
            expected_allocs = sorted(
                (
                    item["ad_variant_id"],
                    item["scope"]["scope_id"],
                    Decimal(str(item["allocation_usd"])),
                )
                for item in json.loads(ora["allocations_json"])
            )
            actual_allocs = sorted(
                (a.ad_variant_id, a.scope_id, a.allocation_usd) for a in ledger.allocations
            )
            assert actual_allocs == expected_allocs, (
                f"Allocation mismatch on {req.case_id}: {actual_allocs} != {expected_allocs}"
            )

            expected_unalloc = Decimal(ora["unallocated_budget_usd"])
            assert ledger.unallocated_budget_usd == expected_unalloc, (
                f"Unallocated mismatch on {req.case_id}: "
                f"{ledger.unallocated_budget_usd} != {expected_unalloc}"
            )
            assert ledger.total_allocated_usd + ledger.unallocated_budget_usd == req.budget_usd

            expected_dms = {
                (m["ad_variant_id"], m["scope"]["scope_id"]): m
                for m in json.loads(ora["decision_metrics_json"])
            }
            actual_dms = {(p.ad_id, p.scope_id): p for p in ledger.pooled_deliveries}
            assert set(actual_dms) == set(expected_dms), f"DM keys mismatch on {req.case_id}"

            for key, om in expected_dms.items():
                pm = actual_dms[key]
                assert pm.primary_metric.status.value == om["primary"]["status"]
                assert pm.secondary_metric.status.value == om["secondary"]["status"]
                assert pm.secondary_metric.meets_limit == om["secondary"]["meets_limit"]
                if om["primary"]["value"] is not None:
                    assert pm.primary_metric.value is not None
                    assert float(pm.primary_metric.value) == pytest.approx(
                        float(om["primary"]["value"]), abs=0.02
                    )
                else:
                    assert pm.primary_metric.value is None
                if om["secondary"]["value"] is not None:
                    assert pm.secondary_metric.value is not None
                    assert float(pm.secondary_metric.value) == pytest.approx(
                        float(om["secondary"]["value"]), abs=0.02
                    )
                else:
                    assert pm.secondary_metric.value is None
            matched += 1

        assert matched == 37


# ---------------------------------------------------------------------------
# 3. Gate: 28/28 Discrete Optimality (Independent Brute Force Verification)
# ---------------------------------------------------------------------------


class TestDiscreteOptimality28:
    def test_28_of_28_discrete_optimality_and_high_ic_flips(
        self, snapshot: RawDatasetSnapshot
    ) -> None:
        from agent.solver import AllocationProgram, CandidateValuation, EvidenceReducer, solve_case

        idx = _index_raw(snapshot)
        reqs_by_id = {r.case_id: r for r in snapshot.scored_requests}
        checked = {"knapsack": 0, "indivisible": 0, "bucket2_nv": 0, "bucket3_nv": 0}

        # 1. 2/2 Knapsack (case_293 -> $120 SEA+BOS, case_442 -> $100 bundle + $20 unallocated)
        for cid, exp_allocs, exp_unalloc in (
            (
                "case_293",
                {("ad_13", "scope_291", Decimal("60")), ("ad_12", "scope_292", Decimal("60"))},
                Decimal("0"),
            ),
            (
                "case_442",
                {("ad_13", "scope_293", Decimal("42")), ("ad_12", "scope_294", Decimal("58"))},
                Decimal("20"),
            ),
        ):
            req = reqs_by_id[cid]
            ledger = solve_case(req, snapshot)
            actual = {(a.ad_variant_id, a.scope_id, a.allocation_usd) for a in ledger.allocations}
            assert actual == exp_allocs
            assert ledger.unallocated_budget_usd == exp_unalloc

            # Independent brute-force over KnapsackSpec bundles
            lims = _active_limits_for_request(snapshot, req)
            cons = compile_deterministic_constraints(req, lims)
            ctx = EvidenceReducer.reduce_case(req, snapshot, constraints=cons)
            # Standalone AllocationProgram.allocate without snapshot also resolves Seattle/Boston!
            cands, _ = CandidateValuation.evaluate(ctx, cons)
            standalone_allocs, standalone_unalloc = AllocationProgram.allocate(ctx, cons, cands)
            assert {
                (a.ad_variant_id, a.scope_id, a.allocation_usd) for a in standalone_allocs
            } == exp_allocs
            assert standalone_unalloc == exp_unalloc

            assert cons.knapsack_problem is not None
            reg_to_scope = {
                str(sc["region"]): str(sc["scope_id"])
                for sc in idx["scopes_by_case"][cid]  # type: ignore[index]
                if sc["eligible"] == 1
            }
            pooled_cap = {(p.ad_id, p.scope_id): p.effective_cap_usd for p in ctx.pooled_deliveries}
            bundles = cons.knapsack_problem.bundles
            best_score: tuple[int, Decimal] | None = None
            best_legs: set[tuple[str, str, Decimal]] = set()
            lim_pct = Decimal(str(req.secondary_limit_pct))
            mkt_cap = (
                Decimal(str(cons.knapsack_problem.market_level_secondary_cap_pct))
                if cons.knapsack_problem.market_level_secondary_cap_pct is not None
                else None
            )
            for mask in range(1, 1 << len(bundles)):
                sel = [bundles[i] for i in range(len(bundles)) if (mask >> i) & 1]
                legs = [
                    (ad_id, reg_to_scope[mkt], amt) for opt in sel for ad_id, mkt, amt in opt.legs
                ]
                if len({(a, s) for a, s, _ in legs}) != len(legs):
                    continue
                tot_cost = sum((amt for _, _, amt in legs), Decimal("0"))
                if tot_cost > req.budget_usd:
                    continue
                if any(
                    pooled_cap[(a, s)] is not None and amt > pooled_cap[(a, s)]  # type: ignore[operator]
                    for a, s, amt in legs
                ):
                    continue
                tot_num = sum(v for opt in sel for v in opt.secondary_numerators.values())
                tot_den = sum(v for opt in sel for v in opt.secondary_denominators.values())
                if tot_den <= 0 or Decimal(tot_num) * Decimal("100") > lim_pct * Decimal(tot_den):
                    continue
                mkt_nums: dict[str, int] = defaultdict(int)
                mkt_dens: dict[str, int] = defaultdict(int)
                for opt in sel:
                    for m, v in opt.secondary_numerators.items():
                        mkt_nums[m] += v
                    for m, v in opt.secondary_denominators.items():
                        mkt_dens[m] += v
                if mkt_cap is not None and any(
                    Decimal(mkt_nums[m]) * Decimal("100") > mkt_cap * Decimal(mkt_dens[m])
                    for m in mkt_dens
                    if mkt_dens[m] > 0
                ):
                    continue
                score = (sum(opt.projected_outcomes for opt in sel), -tot_cost)
                if best_score is None or score > best_score:
                    best_score = score
                    best_legs = set(legs)
            assert actual == best_legs
            checked["knapsack"] += 1

        # 2. 10/10 Indivisible Blocks + 10/10 Bucket 2 + 6/6 Bucket 3
        indiv_cases = {
            "case_54",
            "case_63",
            "case_197",
            "case_247",
            "case_307",
            "case_308",
            "case_440",
            "case_477",
            "case_520",
            "case_586",
        }
        b3_sample_req: MarketingRequest | None = None
        for req in snapshot.scored_requests:
            lims = _active_limits_for_request(snapshot, req)
            cons = compile_deterministic_constraints(req, lims)
            if cons.indivisible_blocks:
                assert req.case_id in indiv_cases
                ledger = solve_case(req, snapshot)
                bmap = {(b.ad_id, b.scope_id): b for b in cons.indivisible_blocks}
                cands = {(c.ad_id, c.scope_id): c for c in ledger.eligible_candidates}
                best_opt: tuple[int, Decimal, str, str] | None = None
                for (aid, sid), cand in cands.items():
                    blk = bmap.get((aid, sid))
                    if blk and blk.block_size_usd <= req.budget_usd:
                        if (
                            cand.effective_cap_usd is None
                            or blk.block_size_usd <= cand.effective_cap_usd
                        ):
                            proj = int(
                                (blk.block_size_usd * Decimal(cand.qualifying_outcomes))
                                // cand.spend_usd
                            )
                            cand_key = (proj, -blk.block_size_usd, sid, aid)
                            if best_opt is None or (proj, -blk.block_size_usd) > (
                                best_opt[0],
                                best_opt[1],
                            ):
                                best_opt = cand_key
                assert best_opt is not None
                assert len(ledger.allocations) == 1
                assert ledger.allocations[0].ad_variant_id == best_opt[3]
                assert ledger.allocations[0].scope_id == best_opt[2]
                assert ledger.allocations[0].allocation_usd == -best_opt[1]
                assert ledger.total_allocated_usd + ledger.unallocated_budget_usd == req.budget_usd
                checked["indivisible"] += 1
            elif req.objective == ObjectiveType.NET_VALUE and req.outcome_value_usd is None:
                ledger = solve_case(req, snapshot)
                buckets = {t.bucket for t in cons.net_value_terms}
                assert buckets in ({2}, {3})
                if 3 in buckets and b3_sample_req is None:
                    b3_sample_req = req
                best_nv = Decimal("0")
                best_pair: tuple[str, str, Decimal] | None = None
                for cand in ledger.eligible_candidates:
                    term = next(
                        t
                        for t in cons.net_value_terms
                        if t.ad_id == cand.ad_id
                        and (t.scope_id is None or t.scope_id == cand.scope_id)
                    )
                    price = req.budget_usd
                    if (
                        term.bucket == 2
                        and cand.effective_cap_usd is not None
                        and cand.effective_cap_usd <= req.budget_usd
                    ):
                        price = cand.effective_cap_usd
                    ic = term.incentive_cost_usd
                    proj = int((price * Decimal(cand.qualifying_outcomes)) // cand.spend_usd)
                    nv = Decimal(proj) * (term.contribution_usd - ic) - price
                    if nv > best_nv:
                        best_nv = nv
                        best_pair = (cand.ad_id, cand.scope_id, price)
                if best_pair is None:
                    assert ledger.allocations == ()
                    assert ledger.unallocated_budget_usd == req.budget_usd
                else:
                    assert len(ledger.allocations) == 1
                    alloc = ledger.allocations[0]
                    assert (alloc.ad_variant_id, alloc.scope_id, alloc.allocation_usd) == best_pair
                    assert ledger.unallocated_budget_usd == req.budget_usd - best_pair[2]
                checked["bucket2_nv" if 2 in buckets else "bucket3_nv"] += 1

        assert checked == {"knapsack": 2, "indivisible": 10, "bucket2_nv": 10, "bucket3_nv": 6}
        assert sum(checked.values()) == 28

        # Bucket 2 case_470 explicitly rejects negative net value -> $135 unallocated
        l470 = solve_case(reqs_by_id["case_470"], snapshot)
        assert l470.allocations == ()
        assert l470.unallocated_budget_usd == Decimal("135")

        # Synthetic high-ic flip on Bucket 3 -> flips to $0 allocated (full budget unallocated)!
        assert b3_sample_req is not None
        l_b3_orig = solve_case(b3_sample_req, snapshot)
        assert len(l_b3_orig.allocations) == 1
        b3_high_ic = b3_sample_req.model_copy(update={"incentive_cost_usd": Decimal("200")})
        l_b3_flip = solve_case(b3_high_ic, snapshot)
        assert l_b3_flip.allocations == ()
        assert l_b3_flip.unallocated_budget_usd == b3_high_ic.budget_usd

    def test_synthetic_multi_block_knapsack_and_bucket1_incentive_cost(self) -> None:
        from agent.solver import AllocationProgram, CandidateValuation

        # 1. Non-mutually-exclusive 2^N indivisible blocks (2 blocks fit in $100 budget)
        req_blk = _make_dummy_request(
            case_id="synth_multi_blk",
            question="Book profitable fixed placements.",
            budget_usd=Decimal("100"),
            objective=ObjectiveType.MAX_CONFIRMED_OUTCOMES,
        )
        cands = (
            EligibleCandidate(
                ad_id="ad_a",
                scope_id="scope_1",
                spend_usd=Decimal("50"),
                qualifying_outcomes=10,
                effective_cap_usd=Decimal("60"),
                primary_score=Decimal("0.2"),
            ),
            EligibleCandidate(
                ad_id="ad_b",
                scope_id="scope_2",
                spend_usd=Decimal("40"),
                qualifying_outcomes=12,
                effective_cap_usd=Decimal("50"),
                primary_score=Decimal("0.3"),
            ),
            EligibleCandidate(
                ad_id="ad_c",
                scope_id="scope_3",
                spend_usd=Decimal("80"),
                qualifying_outcomes=15,
                effective_cap_usd=Decimal("90"),
                primary_score=Decimal("0.1875"),
            ),
        )
        cons_blk = CaseConstraintSet(
            case_id="synth_multi_blk",
            indivisible_blocks=(
                IndivisibleBlockSpec(
                    scope_id="scope_1", ad_id="ad_a", block_size_usd=Decimal("60")
                ),
                IndivisibleBlockSpec(
                    scope_id="scope_2", ad_id="ad_b", block_size_usd=Decimal("40")
                ),
                IndivisibleBlockSpec(
                    scope_id="scope_3", ad_id="ad_c", block_size_usd=Decimal("90")
                ),
            ),
        )
        ctx_blk = CaseEvidenceContext(
            request=req_blk,
            eligible_scope_ids=("scope_1", "scope_2", "scope_3"),
        )
        allocs_blk, unalloc_blk = AllocationProgram.allocate(ctx_blk, cons_blk, cands)
        # ad_a ($60 -> 12) + ad_b ($40 -> 12) = 24 outcomes > ad_c ($90 -> 16)!
        assert {(a.ad_variant_id, a.scope_id, a.allocation_usd) for a in allocs_blk} == {
            ("ad_a", "scope_1", Decimal("60")),
            ("ad_b", "scope_2", Decimal("40")),
        }
        assert unalloc_blk == Decimal("0")

        # 2. Bucket 1 net_value subtracts incentive_cost_usd and rejects hist_nv <= 0
        req_b1 = _make_dummy_request(
            case_id="synth_b1_ic",
            budget_usd=Decimal("100"),
            objective=ObjectiveType.NET_VALUE,
            outcome_value_usd=Decimal("10"),
            incentive_cost_usd=Decimal("6"),
        )
        # net/outcome = $4; ad_pos: 15*4 - 40 = +20 (ROI 0.5); ad_neg: 8*4 - 40 = -8 (excluded)
        p_pos = PooledDeliveryResult(
            ad_id="ad_pos",
            scope_id="scope_1",
            pooled_delivery_ids=("d1",),
            spend_usd=Decimal("40"),
            outcome_count=15,
            primary_metric=MetricValue(
                name="net_value", value=Decimal("110"), unit="USD", status=MetricStatus.CONFIRMED
            ),
            secondary_metric=SecondaryMetricCheck(
                name="return_rate",
                value=5.0,
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=10,
                meets_limit=True,
                numerator=1,
                denominator=20,
            ),
        )
        p_neg = PooledDeliveryResult(
            ad_id="ad_neg",
            scope_id="scope_1",
            pooled_delivery_ids=("d2",),
            spend_usd=Decimal("40"),
            outcome_count=8,
            primary_metric=MetricValue(
                name="net_value", value=Decimal("40"), unit="USD", status=MetricStatus.CONFIRMED
            ),
            secondary_metric=SecondaryMetricCheck(
                name="return_rate",
                value=5.0,
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=10,
                meets_limit=True,
                numerator=1,
                denominator=20,
            ),
        )
        ctx_b1 = CaseEvidenceContext(
            request=req_b1,
            eligible_scope_ids=("scope_1",),
            pooled_deliveries=(p_pos, p_neg),
        )
        cands_b1, _ = CandidateValuation.evaluate(ctx_b1, CaseConstraintSet(case_id="synth_b1_ic"))
        assert len(cands_b1) == 1
        assert cands_b1[0].ad_id == "ad_pos"
        assert cands_b1[0].primary_score == Decimal("0.5")


# ---------------------------------------------------------------------------
# 4. Gate: Day-Zero (6/6 + Dec->Jan Rollover), Priced Tests (14+2), Settled-Zero (20)
# ---------------------------------------------------------------------------


class TestFeasibilityAndExperiments:
    def test_day_zero_6_of_6_and_dec_jan_rollover(self, snapshot: RawDatasetSnapshot) -> None:
        from agent.solver import TestFeasibilityEvaluator, solve_case

        reqs_by_id = {r.case_id: r for r in snapshot.scored_requests}

        # case_50: YES (unalloc=51 >= 50, settled=2026-01-31 <= 2026-01-31, aud=34 >= 15)
        l50 = solve_case(reqs_by_id["case_50"], snapshot)
        assert len(l50.test_feasibility) == 1
        f50 = l50.test_feasibility[0]
        assert f50.slot_name == "Primary"
        assert f50.estimated_cost_usd == Decimal("50")
        assert f50.fits_budget is True
        assert f50.fits_deadline is True
        assert f50.earliest_settled_date == date(2026, 1, 31)
        assert l50.derived_figures["test_feasibility_details"][0]["fits_audience"] is True
        assert l50.derived_figures["test_feasibility_details"][0]["overall_feasible"] is True

        # case_88: NO budget (unalloc=17 < 50)
        l88 = solve_case(reqs_by_id["case_88"], snapshot)
        f88 = l88.test_feasibility[0]
        assert f88.available_for_test_usd == Decimal("17")
        assert f88.fits_budget is False
        assert f88.fits_deadline is True
        assert l88.derived_figures["test_feasibility_details"][0][
            "budget_shortfall_usd"
        ] == Decimal("33")
        assert l88.derived_figures["test_feasibility_details"][0]["overall_feasible"] is False

        # case_138: YES (unalloc=46 >= 46, settled=2026-12-13 <= 2026-12-13, aud=24 >= 19)
        l138 = solve_case(reqs_by_id["case_138"], snapshot)
        f138 = l138.test_feasibility[0]
        assert f138.fits_budget is True
        assert f138.fits_deadline is True
        assert f138.earliest_settled_date == date(2026, 12, 13)
        assert l138.derived_figures["test_feasibility_details"][0]["overall_feasible"] is True

        # case_426: NO timing (settled=2026-12-14 > 2026-12-13)
        l426 = solve_case(reqs_by_id["case_426"], snapshot)
        f426 = l426.test_feasibility[0]
        assert f426.fits_budget is True
        assert f426.fits_deadline is False
        assert f426.earliest_settled_date == date(2026, 12, 14)
        assert l426.derived_figures["test_feasibility_details"][0]["overall_feasible"] is False

        # case_433: YES Accelerated (Standard fails timing; Accelerated passes all)
        l433 = solve_case(reqs_by_id["case_433"], snapshot)
        by_slot_433 = {f.slot_name: f for f in l433.test_feasibility}
        det_433 = {d["slot_name"]: d for d in l433.derived_figures["test_feasibility_details"]}
        assert by_slot_433["Standard"].fits_budget is True
        assert by_slot_433["Standard"].fits_deadline is False
        assert by_slot_433["Accelerated"].fits_budget is True
        assert by_slot_433["Accelerated"].fits_deadline is True
        assert det_433["Accelerated"]["fits_audience"] is True
        assert det_433["Accelerated"]["overall_feasible"] is True

        # case_459: NO neither slot fits (Accelerated fails audience 13 < 16)
        l459 = solve_case(reqs_by_id["case_459"], snapshot)
        by_slot_459 = {f.slot_name: f for f in l459.test_feasibility}
        det_459 = {d["slot_name"]: d for d in l459.derived_figures["test_feasibility_details"]}
        assert by_slot_459["Standard"].fits_deadline is False
        assert by_slot_459["Accelerated"].fits_budget is True
        assert by_slot_459["Accelerated"].fits_deadline is True
        assert det_459["Accelerated"]["fits_audience"] is False
        assert det_459["Accelerated"]["audience_shortfall"] == 3
        assert det_459["Accelerated"]["overall_feasible"] is False

        # Synthetic Dec -> Jan rollover test
        syn_req = _make_dummy_request(
            case_id="synth_dec_jan_eval",
            question="Report by Jan 8.",
            as_of=date(2026, 12, 20),
            decision_deadline=date(2026, 12, 23),
            budget_usd=Decimal("100"),
        )
        syn_cons = CaseConstraintSet(
            case_id="synth_dec_jan_eval",
            test_slots=(
                TestSlotSpec(
                    slot_name="BostonJan",
                    start_date=date(2027, 1, 5),
                    total_cost_usd=Decimal("40"),
                    min_sample=15,
                    daily_assign_rate=15,
                    review_days=2,
                    available_audience=30,
                    test_result_deadline=date(2027, 1, 8),
                ),
            ),
        )
        syn_ctx = CaseEvidenceContext(request=syn_req)
        syn_feas = TestFeasibilityEvaluator.evaluate(syn_ctx, syn_cons, Decimal("50"))
        assert len(syn_feas) == 1
        assert syn_feas[0].required_days == 3
        assert syn_feas[0].earliest_settled_date == date(2027, 1, 8)
        assert syn_feas[0].fits_deadline is True
        assert syn_feas[0].fits_budget is True

    def test_14_scored_plus_2_sample_priced_tests_and_20_settled_zero_pairs(
        self, snapshot: RawDatasetSnapshot
    ) -> None:
        from agent.solver import solve_case

        scored_priced = 0
        sample_priced = 0
        for is_sample, reqs in (
            (True, snapshot.sample_requests),
            (False, snapshot.scored_requests),
        ):
            for req in reqs:
                lims = _active_limits_for_request(snapshot, req)
                cons = compile_deterministic_constraints(req, lims)
                priced = [lf for lf in cons.locked_facts if lf.fact_type == "priced_creative_test"]
                if priced:
                    ledger = solve_case(req, snapshot)
                    assert len(ledger.test_feasibility) == 1
                    tf = ledger.test_feasibility[0]
                    arm_c = Decimal(str(priced[0].metadata["arm_cost_usd"]))
                    setup_c = Decimal(str(priced[0].metadata["setup_fee_usd"]))
                    assert tf.estimated_cost_usd == Decimal("2") * arm_c + setup_c
                    assert tf.available_for_test_usd == ledger.unallocated_budget_usd
                    assert tf.fits_budget == (
                        tf.estimated_cost_usd <= ledger.unallocated_budget_usd
                    )
                    assert tf.fits_deadline is None
                    if is_sample:
                        sample_priced += 1
                    else:
                        scored_priced += 1

        assert scored_priced == 14
        assert sample_priced == 2

        # Check exact headroom/shortfall on case_636 & case_637
        sample_by_id = {r.case_id: r for r in snapshot.sample_requests}
        l636 = solve_case(sample_by_id["case_636"], snapshot)
        assert l636.test_feasibility[0].fits_budget is True
        assert l636.derived_figures["test_feasibility_details"][0][
            "budget_headroom_usd"
        ] == Decimal("10")

        l637 = solve_case(sample_by_id["case_637"], snapshot)
        assert l637.test_feasibility[0].fits_budget is False
        assert l637.derived_figures["test_feasibility_details"][0][
            "budget_shortfall_usd"
        ] == Decimal("20")
        assert l637.derived_figures["test_feasibility_details"][0][
            "per_arm_affordable_usd"
        ] == Decimal("15")

        # 20 settled-zero pairs: 10 confirmed-zero trigger follow-up, 10 pending do NOT
        confirmed_zero_cases = []
        pending_zero_cases = []
        for req in snapshot.scored_requests:
            lims = _active_limits_for_request(snapshot, req)
            cons = compile_deterministic_constraints(req, lims)
            if cons.settled_zero_ads:
                ledger = solve_case(req, snapshot)
                ad_t = cons.settled_zero_ads[0]
                sz_info = ledger.derived_figures["settled_zero_followups"][ad_t]
                if sz_info["propose_followup"] is True:
                    confirmed_zero_cases.append(req.case_id)
                    assert len(ledger.test_feasibility) == 1
                    assert ledger.test_feasibility[0].fits_budget is True
                else:
                    pending_zero_cases.append(req.case_id)
                    assert ledger.test_feasibility == ()

        assert len(confirmed_zero_cases) == 10
        assert len(pending_zero_cases) == 10


# ---------------------------------------------------------------------------
# 5. Gate: Secondary Floors (>=), Dual Misroutes, PartialCohort, Compliance, Caps
# ---------------------------------------------------------------------------


class TestGuardrailsCapsAndConservation:
    def test_10_of_10_ge_floors_dual_misroutes_and_partial_cohort(
        self, snapshot: RawDatasetSnapshot
    ) -> None:
        from agent.solver import CandidateValuation, EvidenceReducer, solve_case

        reqs_by_id = {r.case_id: r for r in snapshot.scored_requests}

        # 10/10 >= floor cases
        ge_reqs = [
            r for r in snapshot.scored_requests if r.secondary_operator == ComparisonOperator.GE
        ]
        assert len(ge_reqs) == 10
        for req in ge_reqs:
            ledger = solve_case(req, snapshot)
            assert ledger.total_allocated_usd + ledger.unallocated_budget_usd == req.budget_usd

        # case_382: ad_107 wins (95% >= 95% & 0 live-mode misroutes)
        l382 = solve_case(reqs_by_id["case_382"], snapshot)
        assert len(l382.allocations) == 1
        assert l382.allocations[0].ad_variant_id == "ad_107"
        assert l382.allocations[0].allocation_usd == Decimal("140")

        # case_429: both fail 94% floor -> $140 unallocated
        l429 = solve_case(reqs_by_id["case_429"], snapshot)
        assert l429.allocations == ()
        assert l429.unallocated_budget_usd == Decimal("140")

        # case_189: ad_139 wins (83.33% >= 82%, ad_140 pending)
        l189 = solve_case(reqs_by_id["case_189"], snapshot)
        assert len(l189.allocations) == 1
        assert l189.allocations[0].ad_variant_id == "ad_139"

        # Synthetic non-zero live_mode_misrouting_rate fails closed even if main secondary passes
        req_mis = _make_dummy_request(
            case_id="synth_misroute",
            secondary_operator=ComparisonOperator.GE,
            secondary_limit_pct=90,
        )
        p_bad_mis = PooledDeliveryResult(
            ad_id="ad_m1",
            scope_id="scope_1",
            pooled_delivery_ids=("d1",),
            spend_usd=Decimal("50"),
            outcome_count=10,
            primary_metric=MetricValue(
                name="cost_per_outcome",
                value=Decimal("5"),
                unit="USD",
                status=MetricStatus.CONFIRMED,
            ),
            secondary_metric=SecondaryMetricCheck(
                name="checkout_success_rate",
                value=98.0,
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.GE,
                limit=90,
                meets_limit=True,
                numerator=98,
                denominator=100,
            ),
            extra_secondaries={
                "live_mode_misrouting_rate": SecondaryMetricCheck(
                    name="live_mode_misrouting_rate",
                    value=1.0,
                    status=MetricStatus.CONFIRMED,
                    operator=ComparisonOperator.LE,
                    limit=0,
                    meets_limit=False,
                    numerator=1,
                    denominator=100,
                )
            },
        )
        ctx_mis = CaseEvidenceContext(
            request=req_mis, eligible_scope_ids=("scope_1",), pooled_deliveries=(p_bad_mis,)
        )
        cons_mis = CaseConstraintSet(case_id="synth_misroute", zero_misroutes_required=True)
        cands_mis, _ = CandidateValuation.evaluate(ctx_mis, cons_mis)
        assert cands_mis == ()

        # case_642 (ad_191 PASSES 2% <= 2%) vs case_643 (ad_191 FAILS 3% > 2% -> ad_107 wins)
        l642 = solve_case(reqs_by_id["case_642"], snapshot)
        l643 = solve_case(reqs_by_id["case_643"], snapshot)
        assert len(l642.allocations) == 1 and l642.allocations[0].ad_variant_id == "ad_191"
        assert len(l643.allocations) == 1 and l643.allocations[0].ad_variant_id == "ad_107"

        # min_confirmed_outcomes gate
        req_mo = _make_dummy_request(case_id="synth_min_out")
        p_low = PooledDeliveryResult(
            ad_id="ad_low",
            scope_id="scope_1",
            pooled_delivery_ids=("d1",),
            spend_usd=Decimal("10"),
            outcome_count=5,
            primary_metric=MetricValue(
                name="cost_per_outcome",
                value=Decimal("2"),
                unit="USD",
                status=MetricStatus.CONFIRMED,
            ),
            secondary_metric=SecondaryMetricCheck(
                name="return_rate",
                value=1.0,
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.LE,
                limit=10,
                meets_limit=True,
                numerator=1,
                denominator=100,
            ),
        )
        ctx_mo = CaseEvidenceContext(
            request=req_mo, eligible_scope_ids=("scope_1",), pooled_deliveries=(p_low,)
        )
        cands_mo, _ = CandidateValuation.evaluate(
            ctx_mo, CaseConstraintSet(case_id="synth_min_out", min_confirmed_outcomes=6)
        )
        assert cands_mo == ()

        # Creative compliance gate: fail-closed on FAIL & UNRESOLVED, propagate blocking conds
        v_fail = CreativeComplianceVerdict(
            cache_key="a" * 64,
            ad_id="ad_1",
            scope_id="scope_1",
            check_mode=CheckMode.CLEARANCE,
            state=ComplianceState.FAIL,
            passes_deterministic_checks=False,
            passes_overall=False,
            confidence=ConfidenceLevel.HIGH,
        )
        v_unres = CreativeComplianceVerdict(
            cache_key="b" * 64,
            ad_id="ad_2",
            scope_id=None,
            check_mode=CheckMode.CLEARANCE,
            state=ComplianceState.UNRESOLVED,
            passes_deterministic_checks=True,
            passes_overall=None,
            confidence=ConfidenceLevel.LOW,
            unresolved_conditions=(
                UnresolvedCondition(
                    condition_id="ad_2_crop_unres",
                    reason="Crop check requires VLM.",
                    stage="stage_3_media",
                    blocking=True,
                    target_ad_id="ad_2",
                    requires_workload=WorkloadId.AI_02A,
                ),
            ),
        )
        v_pass = CreativeComplianceVerdict(
            cache_key="c" * 64,
            ad_id="ad_3",
            scope_id="scope_1",
            check_mode=CheckMode.CLEARANCE,
            state=ComplianceState.PASS,
            passes_deterministic_checks=True,
            passes_overall=True,
            confidence=ConfidenceLevel.HIGH,
        )
        p1 = p_low.model_copy(update={"ad_id": "ad_1"})
        p2 = p_low.model_copy(update={"ad_id": "ad_2"})
        p3 = p_low.model_copy(update={"ad_id": "ad_3"})
        ctx_cv = CaseEvidenceContext(
            request=req_mo, eligible_scope_ids=("scope_1",), pooled_deliveries=(p1, p2, p3)
        )
        cands_cv, unres_cv = CandidateValuation.evaluate(
            ctx_cv,
            CaseConstraintSet(case_id="synth_min_out"),
            compliance_verdicts={
                ("ad_1", "scope_1"): v_fail,
                ("ad_2", None): v_unres,
                ("ad_3", "scope_1"): v_pass,
            },
        )
        assert [c.ad_id for c in cands_cv] == ["ad_3"]
        assert cands_cv[0].compliance_verdict == v_pass
        assert any(u.condition_id == "ad_2_crop_unres" and u.blocking for u in unres_cv)

        # Ensure case_38, case_60, case_179 (NULL scope cap) allocate cleanly up to budget/limits
        for cid in ("case_38", "case_60", "case_179"):
            l_null = solve_case(reqs_by_id[cid], snapshot)
            assert l_null.total_allocated_usd == reqs_by_id[cid].budget_usd
            assert l_null.unallocated_budget_usd == Decimal("0")

        # Ensure case_08 & case_19 ($0 scope cap) NEVER allocate to a $0 scope
        sample_by_id = {r.case_id: r for r in snapshot.sample_requests}
        for cid in ("case_08", "case_19"):
            r = sample_by_id[cid]
            l_z = solve_case(r, snapshot)
            ctx_z = EvidenceReducer.reduce_case(r, snapshot)
            zero_scopes = {
                d.scope_id for d in ctx_z.raw_deliveries if d.scope_max_spend_usd == Decimal("0")
            }
            assert zero_scopes
            assert all(a.scope_id not in zero_scopes for a in l_z.allocations)

    def test_pre_effective_shared_cap_zero_holdback_17_remcap0_and_fractional_decimal(
        self, snapshot: RawDatasetSnapshot
    ) -> None:
        from agent.solver import AllocationProgram, solve_case

        reqs_by_id = {r.case_id: r for r in snapshot.scored_requests}
        r82 = reqs_by_id["case_82"]

        # Pre-earliest-effective date (2026-09-28 < 2026-09-29) -> $0 holdback!
        r82_pre = r82.model_copy(update={"as_of": date(2026, 9, 28)})
        l82_pre = solve_case(r82_pre, snapshot)
        assert l82_pre.allocations == ()
        assert l82_pre.unallocated_budget_usd == r82_pre.budget_usd

        # Active shared cap ($110) on actual date (2026-10-06)
        l82_now = solve_case(r82, snapshot)
        assert l82_now.total_allocated_usd == Decimal("110")
        assert l82_now.unallocated_budget_usd == Decimal("15")

        # 17 active remaining_capacity == 0 limits NEVER receive positive allocation across all 537
        zero_remcap_checked = 0
        for req in (*snapshot.sample_requests, *snapshot.scored_requests):
            ledger = solve_case(req, snapshot)
            for p in ledger.pooled_deliveries:
                if p.effective_cap_usd == Decimal("0"):
                    assert all(
                        not (a.ad_variant_id == p.ad_id and a.scope_id == p.scope_id)
                        for a in ledger.allocations
                    )
            aof = req.as_of.isoformat()
            case_sids = {
                str(s["scope_id"]) for s in snapshot.case_scopes if s["case_id"] == req.case_id
            }
            # Count active remaining_capacity == 0 on eligible scopes
            for lim in snapshot.ad_limits:
                if (
                    str(lim["scope_id"]) in case_sids
                    and lim["reported_on"] <= aof
                    and lim["effective_on"] <= aof
                    and lim["remaining_capacity"] == 0
                ):
                    zero_remcap_checked += 1
                    assert all(
                        not (
                            a.ad_variant_id == str(lim["ad_id"])
                            and a.scope_id == str(lim["scope_id"])
                        )
                        for a in ledger.allocations
                    )
        assert zero_remcap_checked == 17

        # Fractional Decimal conservation (never truncated to int!)
        req_frac = _make_dummy_request(case_id="synth_frac", budget_usd=Decimal("100.00"))
        snap_frac = _make_synthetic_snapshot(
            case_id="synth_frac",
            ads=(
                {
                    "ad_id": "ad_f1",
                    "campaign_id": "campaign_01",
                    "ad_copy": "Buy now",
                    "cta": "Shop Now",
                    "media_path": "",
                    "ad_source": "campaign",
                    "brand": "Test",
                },
                {
                    "ad_id": "ad_f2",
                    "campaign_id": "campaign_01",
                    "ad_copy": "Order today",
                    "cta": "Shop Now",
                    "media_path": "",
                    "ad_source": "campaign",
                    "brand": "Test",
                },
            ),
            scopes=(
                {
                    "scope_id": "scope_f1",
                    "case_id": "synth_frac",
                    "country": "US",
                    "region": "Seattle",
                    "audience": "All",
                    "platform": "FB",
                    "channel": "Feed",
                    "device": "Mobile",
                    "os": "iOS",
                    "language": "en",
                    "age_band": "18+",
                    "eligible": 1,
                    "max_spend_usd": 12.34,
                },
                {
                    "scope_id": "scope_f2",
                    "case_id": "synth_frac",
                    "country": "US",
                    "region": "Boston",
                    "audience": "All",
                    "platform": "FB",
                    "channel": "Feed",
                    "device": "Mobile",
                    "os": "iOS",
                    "language": "en",
                    "age_band": "18+",
                    "eligible": 1,
                    "max_spend_usd": 95.00,
                },
            ),
            deliveries=(
                {
                    "delivery_id": "d_f1",
                    "scope_id": "scope_f1",
                    "delivery_date": "2026-06-01",
                    "impressions": 100,
                    "clicks": 10,
                    "interactions": None,
                    "video_starts": None,
                    "spend_usd": 20.0,
                    "ad_id": "ad_f1",
                },
                {
                    "delivery_id": "d_f2",
                    "scope_id": "scope_f2",
                    "delivery_date": "2026-06-01",
                    "impressions": 100,
                    "clicks": 10,
                    "interactions": None,
                    "video_starts": None,
                    "spend_usd": 30.0,
                    "ad_id": "ad_f2",
                },
            ),
            outcomes=(
                {
                    "report_id": "or_f1",
                    "delivery_id": "d_f1",
                    "event": "qualifying_order",
                    "stage": "outcome",
                    "count": 10,
                    "reported_on": "2026-06-02",
                    "settles_on": None,
                    "measurement_definition": "Signed baseline.",
                },
                {
                    "report_id": "or_f2",
                    "delivery_id": "d_f2",
                    "event": "qualifying_order",
                    "stage": "outcome",
                    "count": 10,
                    "reported_on": "2026-06-02",
                    "settles_on": None,
                    "measurement_definition": "Signed baseline.",
                },
            ),
            secondaries=(
                {
                    "report_id": "sr_f1",
                    "delivery_id": "d_f1",
                    "metric": "return_rate",
                    "numerator": 1,
                    "denominator": 20,
                    "window_days": 3,
                    "reported_on": "2026-06-02",
                    "settles_on": None,
                },
                {
                    "report_id": "sr_f2",
                    "delivery_id": "d_f2",
                    "metric": "return_rate",
                    "numerator": 1,
                    "denominator": 20,
                    "window_days": 3,
                    "reported_on": "2026-06-02",
                    "settles_on": None,
                },
            ),
        )
        l_frac = solve_case(req_frac, snap_frac)
        alloc_map = {a.ad_variant_id: a.allocation_usd for a in l_frac.allocations}
        assert alloc_map == {"ad_f1": Decimal("12.34"), "ad_f2": Decimal("87.66")}
        assert l_frac.unallocated_budget_usd == Decimal("0")
        assert sum(alloc_map.values()) + l_frac.unallocated_budget_usd == Decimal("100.00")

        # Also test passes_all_gates=False filtering in AllocationProgram directly
        bad_cand = EligibleCandidate(
            ad_id="ad_bad",
            scope_id="scope_1",
            spend_usd=Decimal("10"),
            qualifying_outcomes=5,
            effective_cap_usd=Decimal("100"),
            primary_score=Decimal("2"),
            passes_all_gates=False,
        )
        allocs_bad, unalloc_bad = AllocationProgram.allocate(
            CaseEvidenceContext(request=req_frac, eligible_scope_ids=("scope_1",)),
            CaseConstraintSet(case_id="synth_frac"),
            (bad_cand,),
        )
        assert allocs_bad == ()
        assert unalloc_bad == Decimal("100.00")


# ---------------------------------------------------------------------------
# 6. Gate: Deterministic A/B Analysis (96 Scored + 2 Sample + Synthetic)
# ---------------------------------------------------------------------------


class TestDeterministicABAnalysis:
    def test_all_98_real_ab_comparisons_and_synthetic_confound(
        self,
        snapshot: RawDatasetSnapshot,
        sample_expected: dict[str, dict[str, str]],
    ) -> None:
        from agent.solver import analyze_ab_comparisons, solve_case

        scored_count = 0
        sample_count = 0
        contam_cases: list[str] = []
        confounded_cases: list[str] = []
        clean_pooled_settled: list[str] = []
        clean_pooled_pending: list[str] = []

        for is_sample, reqs in (
            (True, snapshot.sample_requests),
            (False, snapshot.scored_requests),
        ):
            for req in reqs:
                ledger = solve_case(req, snapshot)
                for comp in ledger.ab_comparisons:
                    assert isinstance(comp, ComparisonSummary)
                    assert comp.status == "analyzed"
                    assert comp.comparison_id is not None
                    assert len(comp.arms) >= 2
                    assert len(comp.varied) >= 1
                    assert len(comp.held_fixed) >= 1
                    assert comp.finding is not None and comp.finding.strip()

                    if is_sample:
                        sample_count += 1
                    else:
                        scored_count += 1

                    if comp.contaminated_ineligible_scope:
                        contam_cases.append(req.case_id)
                        assert len(comp.excluded_delivery_ids) >= 1
                        for ex_id in comp.excluded_delivery_ids:
                            assert ex_id in (comp.finding or "")

                    if comp.confounded:
                        confounded_cases.append(req.case_id)
                        assert len(comp.confound_reasons) >= 1

                # Multi-delivery clean pooling checks (using raw ab_test_records count)
                from agent.solver import EvidenceReducer

                ctx = EvidenceReducer.reduce_case(req, snapshot)
                for comp_id, rec in ctx.ab_test_records.items():
                    if not rec["contaminated_ineligible_scope"] and len(rec["rows"]) > 2:
                        comp = next(c for c in ledger.ab_comparisons if c.comparison_id == comp_id)
                        assert not comp.contaminated_ineligible_scope
                        assert comp.excluded_delivery_ids == ()
                        if "pending" in (comp.finding or "").lower():
                            clean_pooled_pending.append(req.case_id)
                        else:
                            clean_pooled_settled.append(req.case_id)

        assert scored_count == 96
        assert sample_count == 2
        assert sorted(contam_cases) == ["case_219", "case_52", "case_541", "case_596"]
        assert len(confounded_cases) >= 20  # 24 scored + 1 sample = 25 multi-element confounded
        assert len(clean_pooled_settled) == 9
        assert clean_pooled_pending == ["case_58"]

        # Direct sample comparison checks (case_01, case_32)
        sample_by_id = {r.case_id: r for r in snapshot.sample_requests}
        for cid in ("case_01", "case_32"):
            ledger = solve_case(sample_by_id[cid], snapshot)
            assert len(ledger.ab_comparisons) == 1
            comp = ledger.ab_comparisons[0]
            ora_comp = next(
                c
                for c in json.loads(sample_expected[cid]["comparisons_json"])
                if c["status"] == "analyzed"
            )
            assert comp.comparison_id == ora_comp["comparison_id"]
            assert list(comp.arms) == ora_comp["arms"]
            if cid == "case_32":
                assert comp.confounded is True
                assert "flavor+composition" in comp.confound_reasons
                assert "50" in (comp.finding or "")

        # Synthetic explicit changed_element multi-element delimiters (+, ',', ' and ')
        for idx_i, ce_text in enumerate(("copy+cta", "copy, cta", "headline and media")):
            cid = f"synth_ab_{idx_i}"
            req_s = _make_dummy_request(case_id=cid)
            snap_s = _make_synthetic_snapshot(
                case_id=cid,
                ads=(
                    {
                        "ad_id": "ad_a",
                        "campaign_id": "campaign_01",
                        "ad_copy": "Same copy",
                        "cta": "Learn More",
                        "media_path": "",
                        "ad_source": "campaign",
                        "brand": "Test",
                    },
                    {
                        "ad_id": "ad_b",
                        "campaign_id": "campaign_01",
                        "ad_copy": "Same copy",
                        "cta": "Learn More",
                        "media_path": "",
                        "ad_source": "campaign",
                        "brand": "Test",
                    },
                ),
                scopes=(
                    {
                        "scope_id": "sc_a",
                        "case_id": cid,
                        "country": "US",
                        "region": "NY",
                        "audience": "All",
                        "platform": "FB",
                        "channel": "Feed",
                        "device": "Mobile",
                        "os": "iOS",
                        "language": "en",
                        "age_band": "18+",
                        "eligible": 1,
                        "max_spend_usd": 100.0,
                    },
                ),
                deliveries=(
                    {
                        "delivery_id": "del_1",
                        "scope_id": "sc_a",
                        "delivery_date": "2026-06-01",
                        "impressions": 100,
                        "clicks": 10,
                        "interactions": None,
                        "video_starts": None,
                        "spend_usd": 40.0,
                        "ad_id": "ad_a",
                    },
                    {
                        "delivery_id": "del_2",
                        "scope_id": "sc_a",
                        "delivery_date": "2026-06-01",
                        "impressions": 100,
                        "clicks": 10,
                        "interactions": None,
                        "video_starts": None,
                        "spend_usd": 40.0,
                        "ad_id": "ad_b",
                    },
                ),
                outcomes=(
                    {
                        "report_id": "or_1",
                        "delivery_id": "del_1",
                        "event": "qualifying_order",
                        "stage": "outcome",
                        "count": 8,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                        "measurement_definition": "Signed",
                    },
                    {
                        "report_id": "or_2",
                        "delivery_id": "del_2",
                        "event": "qualifying_order",
                        "stage": "outcome",
                        "count": 10,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                        "measurement_definition": "Signed",
                    },
                ),
                secondaries=(
                    {
                        "report_id": "sr_1",
                        "delivery_id": "del_1",
                        "metric": "return_rate",
                        "numerator": 1,
                        "denominator": 20,
                        "window_days": 3,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                    },
                    {
                        "report_id": "sr_2",
                        "delivery_id": "del_2",
                        "metric": "return_rate",
                        "numerator": 1,
                        "denominator": 20,
                        "window_days": 3,
                        "reported_on": "2026-06-02",
                        "settles_on": None,
                    },
                ),
                ab_tests=(
                    {
                        "comparison_id": "ab_s1",
                        "arm_id": "arm_01",
                        "delivery_id": "del_1",
                        "assignment_method": "Randomized",
                        "changed_element": ce_text,
                        "held_fixed": "audience, placement",
                        "reported_on": "2026-06-03",
                    },
                    {
                        "comparison_id": "ab_s1",
                        "arm_id": "arm_02",
                        "delivery_id": "del_2",
                        "assignment_method": "Randomized",
                        "changed_element": ce_text,
                        "held_fixed": "audience, placement",
                        "reported_on": "2026-06-03",
                    },
                ),
            )
            from agent.solver import EvidenceReducer

            ctx_s = EvidenceReducer.reduce_case(req_s, snap_s)
            comps_s = analyze_ab_comparisons(ctx_s, snap_s)
            assert len(comps_s) == 1
            assert comps_s[0].confounded is True
            assert len(comps_s[0].confound_reasons) >= 1


# ---------------------------------------------------------------------------
# 7. Gate: Deep Immutability, Shuffle Invariance & Pass^3 Offline Determinism
# ---------------------------------------------------------------------------


class TestImmutabilityShuffleAndPass3:
    def test_decision_ledger_deep_immutability(self, snapshot: RawDatasetSnapshot) -> None:
        from agent.solver import solve_case

        ledger = solve_case(snapshot.sample_requests[0], snapshot)
        assert isinstance(ledger.allocations, tuple)
        assert isinstance(ledger.derived_figures, MappingProxyType)

        with pytest.raises((TypeError, AttributeError, Exception)):
            ledger.unallocated_budget_usd = Decimal("999")  # type: ignore[misc]
        with pytest.raises((TypeError, AttributeError)):
            ledger.allocations.append(ledger.allocations[0])  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            ledger.derived_figures["tamper"] = 123  # type: ignore[index]

        # Nested mapping inside derived_figures must also be MappingProxyType / immutable!
        per_pl = ledger.derived_figures["per_placement"]
        assert isinstance(per_pl, MappingProxyType)
        with pytest.raises(TypeError):
            per_pl["tamper"] = 1  # type: ignore[index]

    def test_full_pipeline_shuffle_invariance_and_pass3_determinism_all_537(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        from agent.solver import solve_case

        # 1. pass^3 across all 537 cases (500 scored + 37 sample)
        all_reqs = (*snapshot.sample_requests, *snapshot.scored_requests)
        assert len(all_reqs) == 537

        trial_hashes: list[str] = []
        trial_ms: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            payload = {
                req.case_id: solve_case(req, snapshot).model_dump(mode="json") for req in all_reqs
            }
            trial_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            trial_hashes.append(digest)

        assert len(set(trial_hashes)) == 1, f"Non-deterministic pass^3 hashes: {trial_hashes}"
        assert len(trial_hashes[0]) == 64

        # 2. Full P1.1 -> P1.5 shuffle invariance across shuffled SQLite DBs & CSVs
        shuf_dir = _copy_shuffled_dataset(tmp_path, seed=2026)
        shuf_snap = load_dataset(shuf_dir)
        shuf_all = (*shuf_snap.sample_requests, *shuf_snap.scored_requests)
        shuf_payload = {
            req.case_id: solve_case(req, shuf_snap).model_dump(mode="json") for req in shuf_all
        }
        shuf_digest = hashlib.sha256(
            json.dumps(shuf_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert shuf_digest == trial_hashes[0]


# ---------------------------------------------------------------------------
# 8. Edge Paths: Knapsack GE/Caps, Indivisible NetValue, Partial-Window AB, Compliance
# ---------------------------------------------------------------------------


class TestEdgePathsAndCompliancePropagation:
    def test_knapsack_ge_shared_cap_and_net_value_indivisible_blocks(self) -> None:
        from agent.solver import AllocationProgram, CandidateValuation, TestFeasibilityEvaluator

        # 1. Knapsack with GE operator, market cap, zero-cap leg, and shared_cap
        req_k = _make_dummy_request(
            case_id="synth_knap_ge",
            budget_usd=Decimal("100"),
            objective=ObjectiveType.MAX_CONFIRMED_OUTCOMES,
            secondary_operator=ComparisonOperator.GE,
            secondary_limit_pct=80,
        )
        p1 = PooledDeliveryResult(
            ad_id="ad_k1",
            scope_id="scope_1",
            pooled_delivery_ids=("d1",),
            spend_usd=Decimal("50"),
            outcome_count=10,
            primary_metric=MetricValue(
                name="max_confirmed_outcomes",
                value=10,
                unit="count",
                status=MetricStatus.CONFIRMED,
            ),
            secondary_metric=SecondaryMetricCheck(
                name="return_rate",
                value=85.0,
                status=MetricStatus.CONFIRMED,
                operator=ComparisonOperator.GE,
                limit=80,
                meets_limit=True,
                numerator=85,
                denominator=100,
            ),
            effective_cap_usd=Decimal("60"),
        )
        p2 = p1.model_copy(
            update={"ad_id": "ad_k2", "scope_id": "scope_2", "effective_cap_usd": Decimal("0")}
        )
        knap = KnapsackSpec(
            bundles=(
                KnapsackBundleOption(
                    option_id="opt_zero_cap",
                    legs=(("ad_k2", "scope_2", Decimal("40")),),
                    projected_outcomes=50,
                    secondary_numerators={"scope_2": 90},
                    secondary_denominators={"scope_2": 100},
                ),
                KnapsackBundleOption(
                    option_id="opt_fail_mkt",
                    legs=(("ad_k1", "scope_1", Decimal("50")),),
                    projected_outcomes=30,
                    secondary_numerators={"scope_1": 75},
                    secondary_denominators={"scope_1": 100},
                ),
                KnapsackBundleOption(
                    option_id="opt_valid",
                    legs=(("ad_k1", "scope_1", Decimal("55")),),
                    projected_outcomes=15,
                    secondary_numerators={"scope_1": 85},
                    secondary_denominators={"scope_1": 100},
                ),
            ),
            market_level_secondary_cap_pct=80,
        )
        cons_k = CaseConstraintSet(
            case_id="synth_knap_ge",
            knapsack_problem=knap,
            shared_caps=(
                SharedCapRule(
                    cap_id="sh_k",
                    ad_ids=("ad_k1",),
                    scope_ids=("scope_1",),
                    max_spend_usd=Decimal("60"),
                ),
            ),
        )
        ctx_k = CaseEvidenceContext(
            request=req_k,
            eligible_scope_ids=("scope_1", "scope_2"),
            pooled_deliveries=(p1, p2),
        )
        cands_k, _ = CandidateValuation.evaluate(ctx_k, cons_k)
        allocs_k, unalloc_k = AllocationProgram.allocate(ctx_k, cons_k, cands_k)
        assert len(allocs_k) == 1
        assert allocs_k[0].ad_variant_id == "ad_k1"
        assert allocs_k[0].allocation_usd == Decimal("55")
        assert unalloc_k == Decimal("45")

        # 2. NET_VALUE indivisible blocks (Bucket 1 & Bucket 3)
        req_nv_blk = _make_dummy_request(
            case_id="synth_nv_blk",
            question="Book profitable blocks.",
            budget_usd=Decimal("100"),
            objective=ObjectiveType.NET_VALUE,
            outcome_value_usd=Decimal("10"),
            incentive_cost_usd=Decimal("2"),
        )
        c_nv = EligibleCandidate(
            ad_id="ad_nv1",
            scope_id="scope_1",
            spend_usd=Decimal("40"),
            qualifying_outcomes=10,
            effective_cap_usd=Decimal("80"),
            primary_score=Decimal("1"),
        )
        cons_nv_b1 = CaseConstraintSet(
            case_id="synth_nv_blk",
            indivisible_blocks=(
                IndivisibleBlockSpec(
                    scope_id="scope_1", ad_id="ad_nv1", block_size_usd=Decimal("50")
                ),
            ),
        )
        allocs_b1, unalloc_b1 = AllocationProgram.allocate(
            CaseEvidenceContext(request=req_nv_blk, eligible_scope_ids=("scope_1",)),
            cons_nv_b1,
            (c_nv,),
        )
        assert len(allocs_b1) == 1 and allocs_b1[0].allocation_usd == Decimal("50")
        assert unalloc_b1 == Decimal("50")

        req_nv_b3_blk = req_nv_blk.model_copy(update={"outcome_value_usd": None})
        cons_nv_b3 = CaseConstraintSet(
            case_id="synth_nv_blk",
            indivisible_blocks=(
                IndivisibleBlockSpec(
                    scope_id="scope_1", ad_id="ad_nv1", block_size_usd=Decimal("50")
                ),
            ),
            net_value_terms=(
                NetValueTerm(
                    ad_id="ad_nv1",
                    scope_id="scope_1",
                    bucket=3,
                    contribution_usd=Decimal("10"),
                    incentive_cost_usd=Decimal("0"),
                ),
            ),
        )
        allocs_b3, _ = AllocationProgram.allocate(
            CaseEvidenceContext(request=req_nv_b3_blk, eligible_scope_ids=("scope_1",)),
            cons_nv_b3,
            (c_nv,),
        )
        assert len(allocs_b3) == 1

        # 3. Missing extra_secondaries when zero_misroutes_required=True + empty settled_zero
        cons_zm = CaseConstraintSet(
            case_id="synth_zm",
            zero_misroutes_required=True,
            settled_zero_ads=("ad_missing",),
        )
        ctx_zm = CaseEvidenceContext(
            request=_make_dummy_request(case_id="synth_zm"),
            eligible_scope_ids=("scope_1",),
            pooled_deliveries=(p1,),
        )
        cands_zm, _ = CandidateValuation.evaluate(ctx_zm, cons_zm)
        assert cands_zm == ()
        assert TestFeasibilityEvaluator.evaluate(ctx_zm, cons_zm, Decimal("100")) == ()

    def test_solve_case_compliance_propagation_and_partial_window_ab(self) -> None:
        from agent.solver import analyze_ab_comparisons, solve_case

        req = _make_dummy_request(
            case_id="synth_cv_ab",
            budget_usd=Decimal("100"),
            objective=ObjectiveType.COST_PER_OUTCOME,
        )
        snap = _make_synthetic_snapshot(
            case_id="synth_cv_ab",
            ads=(
                {
                    "ad_id": "ad_1",
                    "campaign_id": "campaign_01",
                    "ad_copy": "Original text",
                    "cta": "Learn More",
                    "media_path": "",
                    "ad_source": "campaign",
                    "brand": "Test",
                },
                {
                    "ad_id": "ad_2",
                    "campaign_id": "campaign_01",
                    "ad_copy": "New text",
                    "cta": "Learn More",
                    "media_path": "",
                    "ad_source": "campaign",
                    "brand": "Test",
                },
            ),
            scopes=(
                {
                    "scope_id": "sc_1",
                    "case_id": "synth_cv_ab",
                    "country": "US",
                    "region": "NY",
                    "audience": "All",
                    "platform": "FB",
                    "channel": "Feed",
                    "device": "Mobile",
                    "os": "iOS",
                    "language": "en",
                    "age_band": "18+",
                    "eligible": 1,
                    "max_spend_usd": 80.0,
                },
            ),
            deliveries=(
                {
                    "delivery_id": "del_1",
                    "scope_id": "sc_1",
                    "delivery_date": "2026-06-01",
                    "impressions": 100,
                    "clicks": 10,
                    "interactions": None,
                    "video_starts": None,
                    "spend_usd": 40.0,
                    "ad_id": "ad_1",
                },
                {
                    "delivery_id": "del_2",
                    "scope_id": "sc_1",
                    "delivery_date": "2026-06-01",
                    "impressions": 100,
                    "clicks": 10,
                    "interactions": None,
                    "video_starts": None,
                    "spend_usd": 40.0,
                    "ad_id": "ad_2",
                },
            ),
            outcomes=(
                {
                    "report_id": "or_1",
                    "delivery_id": "del_1",
                    "event": "qualifying_order",
                    "stage": "outcome",
                    "count": 10,
                    "reported_on": "2026-06-02",
                    "settles_on": None,
                    "measurement_definition": "Signed",
                },
                {
                    "report_id": "or_2",
                    "delivery_id": "del_2",
                    "event": "qualifying_order",
                    "stage": "outcome",
                    "count": None,
                    "reported_on": "2026-06-02",
                    "settles_on": None,
                    "measurement_definition": "Signed",
                },
            ),
            secondaries=(
                {
                    "report_id": "sr_1",
                    "delivery_id": "del_1",
                    "metric": "return_rate",
                    "numerator": 1,
                    "denominator": 20,
                    "window_days": 3,
                    "reported_on": "2026-06-02",
                    "settles_on": None,
                },
            ),
            ab_tests=(
                {
                    "comparison_id": "ab_pw",
                    "arm_id": "arm_01",
                    "delivery_id": "del_1",
                    "assignment_method": "Randomized",
                    "changed_element": "copy",
                    "held_fixed": "",
                    "reported_on": "2026-06-03",
                },
                {
                    "comparison_id": "ab_pw",
                    "arm_id": "arm_02",
                    "delivery_id": "del_2",
                    "assignment_method": "Randomized",
                    "changed_element": "copy",
                    "held_fixed": "",
                    "reported_on": "2026-06-03",
                },
            ),
        )
        v_unres_empty = CreativeComplianceVerdict(
            cache_key="d" * 64,
            ad_id="ad_1",
            scope_id="sc_1",
            check_mode=CheckMode.CLEARANCE,
            state=ComplianceState.UNRESOLVED,
            passes_deterministic_checks=True,
            passes_overall=None,
            confidence=ConfidenceLevel.LOW,
        )
        ledger = solve_case(
            req,
            snap,
            constraints=CaseConstraintSet(case_id="synth_cv_ab"),
            compliance_verdicts={("ad_1", "sc_1"): v_unres_empty},
        )
        assert ledger.allocations == ()
        assert ledger.unallocated_budget_usd == Decimal("100")
        assert len(ledger.compliance_verdicts) == 1
        assert any("compliance_unresolved" in u.condition_id for u in ledger.unresolved_conditions)
        assert len(ledger.ab_comparisons) == 1
        assert ledger.ab_comparisons[0].held_fixed == ("unspecified_controls",)

        # Partial-window secondary metric formatting in A/B summary
        ctx_pw = CaseEvidenceContext(
            request=req,
            eligible_scope_ids=("sc_1",),
            raw_deliveries=(
                DeliveryEvidence(
                    delivery_id="del_1",
                    scope_id="sc_1",
                    ad_id="ad_1",
                    eligible_scope=True,
                    spend_usd=Decimal("40"),
                    outcome=MetricValue(
                        name="qualifying_order",
                        value=10,
                        unit="count",
                        status=MetricStatus.CONFIRMED,
                    ),
                    secondary_main=SecondaryMetricCheck(
                        name="return_rate",
                        value=4.0,
                        status=MetricStatus.PARTIAL_WINDOW,
                        operator=ComparisonOperator.LE,
                        limit=10,
                        meets_limit=True,
                        numerator=2,
                        denominator=50,
                    ),
                ),
            ),
            ab_test_records={
                "ab_pw2": {
                    "rows": (
                        {
                            "comparison_id": "ab_pw2",
                            "arm_id": "arm_01",
                            "delivery_id": "del_1",
                            "changed_element": "copy",
                            "held_fixed": "audience",
                        },
                        {
                            "comparison_id": "ab_pw2",
                            "arm_id": "arm_02",
                            "delivery_id": "del_missing",
                            "changed_element": "copy",
                            "held_fixed": "audience",
                        },
                    ),
                    "contaminated_ineligible_scope": False,
                    "excluded_delivery_ids": (),
                }
            },
        )
        comps_pw = analyze_ab_comparisons(ctx_pw, snap)
        assert len(comps_pw) == 1
        assert "partial_window" in (comps_pw[0].finding or "")
