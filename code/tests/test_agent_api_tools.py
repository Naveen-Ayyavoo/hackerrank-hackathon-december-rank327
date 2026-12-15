"""TDD tests for P4.1: Official Traced Tools, CampaignAgent API, and CLI Runner."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx
import pytest
from agent.batching import BatchingPolicy
from agent.compiler import compile_deterministic_constraints
from agent.evidence import compile_case_evidence
from agent.ingestion import RawDatasetSnapshot, load_dataset
from agent.knowledge import compile_all_campaign_briefs
from agent.llm_client import (
    LLMClient,
    LLMConfig,
    LLMConfigurationError,
    MockTransport,
)
from agent.models import (
    OFFICIAL_OUTPUT_COLUMNS,
    CaseTrace,
    CheckMode,
    ComplianceState,
    CreativeComplianceRule,
    EvaluateComparisonInput,
    EvaluateComparisonOutput,
    InspectCreativeInput,
    InspectCreativeOutput,
    MarketingRequest,
    PlanRecord,
    QueryPerformanceInput,
    QueryPerformanceOutput,
    RetrieveBriefInput,
    RetrieveBriefOutput,
    RuntimeMode,
    TestSlotSpec,
    ToolCallTrace,
    WorkloadId,
)
from agent.solver import solve_case
from agent.usage import UsageTracker

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"


@pytest.fixture(scope="module")
def snapshot() -> RawDatasetSnapshot:
    return load_dataset(DATASET_DIR)


@pytest.fixture(scope="module")
def compiled_briefs(snapshot: RawDatasetSnapshot) -> MappingProxyType:
    return compile_all_campaign_briefs(snapshot.raw_briefs)


def _active_limits_for_case(
    snap: RawDatasetSnapshot, req: MarketingRequest
) -> list[dict[str, Any]]:
    aof = req.as_of.isoformat()
    sids = {str(s["scope_id"]) for s in snap.case_scopes if s["case_id"] == req.case_id}
    return [
        dict(lim)
        for lim in snap.ad_limits
        if str(lim["scope_id"]) in sids
        and lim.get("reported_on")
        and str(lim["reported_on"]) <= aof
        and lim.get("effective_on")
        and str(lim["effective_on"]) <= aof
    ]


# ---------------------------------------------------------------------------
# 1. Official Four Traced Tools (`agent/tools.py`)
# ---------------------------------------------------------------------------


class TestCampaignToolkit:
    def test_all_four_official_tools_emit_typed_outputs_and_traces(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        from agent.tools import CampaignToolkit

        req = next(r for r in snapshot.sample_requests if r.case_id == "case_01")
        tracker = UsageTracker(
            run_id="run_tools_test",
            mode=RuntimeMode.LIVE_COLD_CACHE,
            is_mock=True,
        )
        cfg = LLMConfig(
            provider="mock",
            text_model="mock-text",
            vlm_model="mock-vlm",
            cache_dir=tmp_path / "cache",
            cold_cache=True,
        )
        transport = MockTransport(
            handlers={
                WorkloadId.AI_02A: lambda r: {
                    "item_id": json.loads(r.user_prompt)["item_id"],
                    "ad_id": "ad_13",
                    "start_ms": 3000,
                    "end_ms": 4000,
                    "strips_attached": False,
                    "observed_details": ["Phone shot showing Order ahead in the app."],
                    "footer_or_border_text": None,
                    "cited_timestamp_or_region": "00:03.500",
                },
                WorkloadId.AI_02B: lambda r: {
                    "results": [
                        {
                            "item_id": it["item_id"],
                            "status": "ok",
                            "output": {
                                "campaign_id": it["campaign_id"],
                                "ad_id": it["ad_id"],
                                "state": "PASS",
                                "confidence": "high",
                                "cited_evidence": ["Observed phone shot."],
                                "unresolved_reasons": [],
                                "negation_or_exception_preserved": True,
                                "locked_params": it["locked_params"],
                            },
                        }
                        for it in json.loads(r.user_prompt)["items"]
                    ]
                },
            }
        )
        client = LLMClient(cfg, transport, usage_tracker=tracker, base_backoff_sec=0.0)
        toolkit = CampaignToolkit(
            snapshot,
            dataset_dir=DATASET_DIR,
            mode="uoca-v3.2",
            runtime_mode=RuntimeMode.LIVE_COLD_CACHE,
            client=client,
            run_id="run_tools_test",
        )

        # Tool 1: retrieve_campaign_brief
        brief_out = toolkit.retrieve_campaign_brief(
            RetrieveBriefInput(
                case_id=req.case_id,
                campaign_id=req.campaign_id,
                as_of=req.as_of,
            )
        )
        assert isinstance(brief_out, RetrieveBriefOutput)
        assert brief_out.campaign_id == req.campaign_id
        assert brief_out.campaign_knowledge.campaign_id == req.campaign_id
        assert brief_out.provenance.source_id == req.campaign_id

        # Tool 2: query_performance (with scope filtering + include_ineligible toggle)
        perf_elig = toolkit.query_performance(
            QueryPerformanceInput(
                case_id=req.case_id,
                as_of=req.as_of,
                success_event=req.success_event,
                secondary_metric=req.secondary_metric,
                include_ineligible=False,
            )
        )
        assert isinstance(perf_elig, QueryPerformanceOutput)
        assert len(perf_elig.pooled_deliveries) >= 1
        assert all(d.eligible_scope for d in perf_elig.raw_deliveries)

        perf_scope = toolkit.query_performance(
            QueryPerformanceInput(
                case_id=req.case_id,
                as_of=req.as_of,
                success_event=req.success_event,
                secondary_metric=req.secondary_metric,
                scope_ids=("scope_29",),
                include_ineligible=True,
            )
        )
        assert all(p.scope_id == "scope_29" for p in perf_scope.pooled_deliveries)
        assert all(d.scope_id == "scope_29" for d in perf_scope.raw_deliveries)

        # Tool 3: inspect_creative_details (live/mocked video window)
        insp_out = toolkit.inspect_creative_details(
            InspectCreativeInput(
                case_id=req.case_id,
                ad_id="ad_13",
                scope_id="scope_29",
                check_mode=CheckMode.VIDEO_EDIT,
                start_ms=3000,
                end_ms=4000,
                rules=(
                    CreativeComplianceRule(
                        target_ad_ids=("ad_13",),
                        requirement_text="Inspect 00:03-00:04 phone shot.",
                        source_surface="question",
                    ),
                ),
            )
        )
        assert isinstance(insp_out, InspectCreativeOutput)
        assert insp_out.ad_id == "ad_13"
        assert insp_out.observation_card is not None
        assert insp_out.observation_card.start_ms == 3000
        assert insp_out.verdict.state == ComplianceState.UNRESOLVED  # mock honesty!

        # Tool 4: evaluate_or_propose_comparison
        cons = compile_deterministic_constraints(req, _active_limits_for_case(snapshot, req))
        ctx = compile_case_evidence(req, snapshot, constraints=cons)
        ledger = solve_case(req, snapshot, constraints=cons)
        comp_out = toolkit.evaluate_or_propose_comparison(
            EvaluateComparisonInput(
                case_id=req.case_id,
                as_of=req.as_of,
                comparison_id="ab-test_01",
                proposed_arms=("current_opener", "phone_shot_opener"),
                test_slot=TestSlotSpec(
                    slot_name="Seattle_test",
                    start_date=date(2026, 6, 8),
                    total_cost_usd=Decimal("10"),
                    min_sample=5,
                    daily_assign_rate=5,
                    review_days=1,
                    available_audience=20,
                    test_result_deadline=date(2026, 6, 15),
                ),
                available_budget_usd=ledger.unallocated_budget_usd,
            ),
            context=ctx,
            constraints=cons,
            ledger=ledger,
        )
        assert isinstance(comp_out, EvaluateComparisonOutput)
        assert any(c.comparison_id == "ab-test_01" for c in comp_out.comparisons)
        assert any(c.status == "proposed" for c in comp_out.comparisons)
        assert len(comp_out.feasibility) >= 1

        # Verify all 5 tool invocations recorded genuine ToolCallTrace items
        traces = toolkit.traces_for_case(req.case_id)
        assert len(traces) == 5
        assert all(isinstance(t, ToolCallTrace) for t in traces)
        assert [t.tool_name for t in traces] == [
            "retrieve_campaign_brief",
            "query_performance",
            "query_performance",
            "inspect_creative_details",
            "evaluate_or_propose_comparison",
        ]
        assert len({t.call_id for t in traces}) == 5
        assert all(t.latency_ms >= Decimal("0") for t in traces)
        assert traces[3].input_tokens > 0
        assert traces[3].output_tokens > 0
        assert traces[3].estimated_cost_usd == Decimal("0")  # mock honesty!

        case_trace = toolkit.build_case_trace(req.case_id, ledger.unresolved_conditions)
        assert isinstance(case_trace, CaseTrace)
        assert case_trace.total_input_tokens == sum(t.input_tokens for t in traces)
        assert case_trace.total_output_tokens == sum(t.output_tokens for t in traces)

    def test_toolkit_error_paths_record_error_trace(self, snapshot: RawDatasetSnapshot) -> None:
        from agent.tools import CampaignToolkit

        toolkit = CampaignToolkit(snapshot, mode="offline-baseline")
        with pytest.raises(KeyError):
            toolkit.retrieve_campaign_brief(
                RetrieveBriefInput(
                    case_id="case_missing",
                    campaign_id="campaign_9999",
                    as_of=date(2026, 6, 5),
                )
            )
        with pytest.raises(KeyError):
            toolkit.inspect_creative_details(
                InspectCreativeInput(
                    case_id="case_missing",
                    ad_id="ad_99999",
                    check_mode=CheckMode.CLEARANCE,
                )
            )
        traces = toolkit.traces_for_case("case_missing")
        assert len(traces) == 2
        assert all(t.status == "error" for t in traces)


# ---------------------------------------------------------------------------
# 2. CLI Runner Invokes CampaignAgent & Fails Fast Without Live Creds
# ---------------------------------------------------------------------------


class TestCLIRunnerAndGuards:
    def test_cli_strictly_invokes_campaign_agent_never_bypasses(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from agent.api import AgentRunSummary

        import main as cli_main

        init_calls: list[dict[str, Any]] = []
        run_calls: list[tuple[int, Path, bool]] = []

        class _SpyCampaignAgent:
            def __init__(self, dataset_dir: Path, **kwargs: Any) -> None:
                init_calls.append({"dataset_dir": Path(dataset_dir), **kwargs})
                self.snapshot = load_dataset(dataset_dir)

            def run_requests(
                self,
                requests: Any,
                output_csv: Path,
                *,
                resume: bool = False,
            ) -> AgentRunSummary:
                run_calls.append((len(requests), Path(output_csv), resume))
                return AgentRunSummary(
                    run_id="spy_run",
                    mode="uoca-v3.2",
                    is_mock=True,
                    cold_cache=False,
                    resumed_cases=0,
                    executed_cases=len(requests),
                    total_cases=len(requests),
                    output_csv_path=Path(output_csv),
                    trace_dir=None,
                    usage_report_path=None,
                    workload_counts={},
                    unresolved_case_count=0,
                    unresolved_case_ids=(),
                    ai_calls_total=0,
                    wall_clock_ms=1.0,
                    csv_sha256="0" * 64,
                )

        monkeypatch.setattr(cli_main, "CampaignAgent", _SpyCampaignAgent)
        out_csv = tmp_path / "spy_out.csv"
        trace_dir = tmp_path / "spy_traces"
        usage_md = tmp_path / "spy_usage.md"

        rc = cli_main.main(
            [
                "--mode",
                "uoca-v3.2",
                "--mock",
                "--sample",
                "--limit",
                "5",
                "--workers",
                "2",
                "--ai02b-max-batch",
                "1",
                "--output",
                str(out_csv),
                "--trace-dir",
                str(trace_dir),
                "--usage-report",
                str(usage_md),
            ]
        )
        assert rc == 0
        assert len(init_calls) == 1
        assert init_calls[0]["mode"] == "uoca-v3.2"
        assert init_calls[0]["is_mock"] is True
        assert init_calls[0]["workers"] == 2
        assert init_calls[0]["batching_policy"].ai02b_max == 1
        assert run_calls == [(5, out_csv, False)]

    def test_live_mode_fails_fast_without_credentials_and_zero_network_calls(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import main as cli_main

        monkeypatch.setenv("UOCA_DOTENV_DISABLE", "1")
        for env_key in (
            "UOCA_LLM_PROVIDER",
            "UOCA_API_BASE_URL",
            "UOCA_API_KEY",
            "UOCA_TEXT_MODEL",
            "UOCA_VLM_MODEL",
            "UOCA_MODE",
        ):
            monkeypatch.delenv(env_key, raising=False)

        network_attempted = False

        def _forbid_http_post(*args: Any, **kwargs: Any) -> Any:
            nonlocal network_attempted
            network_attempted = True
            raise AssertionError("Live HTTP call MUST NOT occur without credentials")

        monkeypatch.setattr(httpx.Client, "post", _forbid_http_post)

        for mode in ("uoca-v3.2", "uoca-v3.1"):
            with pytest.raises(LLMConfigurationError):
                cli_main.main(
                    [
                        "--mode",
                        mode,
                        "--sample",
                        "--limit",
                        "1",
                        "--output",
                        str(tmp_path / f"{mode}.csv"),
                        "--trace-dir",
                        str(tmp_path / f"{mode}_traces"),
                        "--usage-report",
                        str(tmp_path / f"{mode}_usage.md"),
                    ]
                )
        assert network_attempted is False

    def test_mock_safety_guard_forbids_official_submission_paths(self, tmp_path: Path) -> None:
        from agent.api import CampaignAgent

        import main as cli_main

        official_output = PROJECT_DIR / "output.csv"
        official_usage = CODE_DIR / "evaluation" / "usage_report.md"

        # 1. Direct CampaignAgent guard on official usage_report.md
        with pytest.raises(ValueError, match="mock"):
            CampaignAgent(
                DATASET_DIR,
                mode="uoca-v3.2",
                is_mock=True,
                usage_report_path=official_usage,
            )

        # 2. Direct CampaignAgent guard on repo-root output.csv
        agent = CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            is_mock=True,
            trace_dir=tmp_path / "traces",
            usage_report_path=tmp_path / "usage.md",
        )
        with pytest.raises(ValueError, match="mock"):
            agent.run_requests(agent.snapshot.sample_requests[:1], official_output)

        # 3. CLI --mock safety guard rejects targeting official output.csv or usage_report.md
        with pytest.raises(ValueError, match="mock"):
            cli_main.main(
                [
                    "--mode",
                    "uoca-v3.2",
                    "--mock",
                    "--limit",
                    "1",
                    "--output",
                    str(official_output),
                    "--trace-dir",
                    str(tmp_path / "traces"),
                    "--usage-report",
                    str(tmp_path / "usage.md"),
                ]
            )
        with pytest.raises(ValueError, match="mock"):
            cli_main.main(
                [
                    "--mode",
                    "uoca-v3.2",
                    "--mock",
                    "--limit",
                    "1",
                    "--output",
                    str(tmp_path / "ok.csv"),
                    "--trace-dir",
                    str(tmp_path / "traces"),
                    "--usage-report",
                    str(official_usage),
                ]
            )

    def test_cli_mock_default_paths_isolated_from_official_paths(self) -> None:
        import main as cli_main

        parser = cli_main.build_arg_parser()
        args = parser.parse_args(["--mode", "uoca-v3.2", "--mock"])
        out_p, trace_p, usage_p, ckpt_p = cli_main.resolve_runtime_paths(args)
        assert out_p.resolve() != (PROJECT_DIR / "output.csv").resolve()
        assert usage_p.resolve() != (CODE_DIR / "evaluation" / "usage_report.md").resolve()
        assert ".dev_runs" in out_p.as_posix()
        assert ".dev_runs" in trace_p.as_posix()
        assert ".dev_runs" in usage_p.as_posix()
        assert ckpt_p is None or ".dev_runs" in ckpt_p.as_posix()


# ---------------------------------------------------------------------------
# 3. Full 500-Case End-to-End Offline-Baseline Execution
# ---------------------------------------------------------------------------


class TestOfflineBaseline500Cases:
    def test_offline_baseline_all_500_scored_requests_zero_ai_calls(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        import main as cli_main

        out_csv = tmp_path / "offline_500.csv"
        trace_dir = tmp_path / "offline_traces"
        usage_md = tmp_path / "offline_usage.md"
        ckpt_path = tmp_path / "offline_ckpt.jsonl"

        rc = cli_main.main(
            [
                "--mode",
                "offline-baseline",
                "--workers",
                "4",
                "--output",
                str(out_csv),
                "--trace-dir",
                str(trace_dir),
                "--usage-report",
                str(usage_md),
                "--checkpoint",
                str(ckpt_path),
            ]
        )
        assert rc == 0
        assert out_csv.is_file()
        assert usage_md.is_file()

        raw_bytes = out_csv.read_bytes()
        assert b"\r\n" not in raw_bytes
        text = raw_bytes.decode("utf-8")
        assert not text.startswith("\ufeff")

        with out_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            assert tuple(reader.fieldnames or ()) == OFFICIAL_OUTPUT_COLUMNS
            rows = list(reader)

        assert len(rows) == 500
        expected_ids = [r.case_id for r in snapshot.scored_requests]
        assert [row["case_id"] for row in rows] == expected_ids

        req_by_id = {r.case_id: r for r in snapshot.scored_requests}
        for row in rows:
            plan = PlanRecord.from_csv_row(row)
            req = req_by_id[plan.case_id]
            alloc_sum = sum((a.allocation_usd for a in plan.allocations), Decimal("0"))
            assert alloc_sum + plan.unallocated_budget_usd == req.budget_usd
            assert "unresolved conditions remain pending" in plan.rationale.lower()

        # Traces emitted cleanly for all 500 cases with 0 AI calls / 0 tokens
        trace_files = list(trace_dir.glob("*.jsonl"))
        assert len(trace_files) == 1
        trace_lines = [
            json.loads(line)
            for line in trace_files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(trace_lines) == 500
        unresolved_count = 0
        for t_raw in trace_lines:
            ct = CaseTrace.model_validate(t_raw)
            assert ct.runtime_mode == RuntimeMode.OFFLINE_DETERMINISTIC
            assert ct.total_input_tokens == 0
            assert ct.total_output_tokens == 0
            assert ct.total_estimated_cost_usd == Decimal("0")
            tool_names = {tc.tool_name for tc in ct.tool_calls}
            assert {
                "retrieve_campaign_brief",
                "query_performance",
                "inspect_creative_details",
                "evaluate_or_propose_comparison",
            }.issubset(tool_names)
            assert all(tc.workload_id is None for tc in ct.tool_calls)
            assert ct.unresolved_conditions, (
                f"Offline case {ct.case_id} received unsupported unconditional PASS"
            )
            assert any(
                u.blocking and u.requires_workload == WorkloadId.AI_01_Q
                for u in ct.unresolved_conditions
            )
            unresolved_count += 1

        # Zero-Skip invariant: ALL 500 offline cases MUST be marked semantically unverified!
        assert unresolved_count == 500

        usage_txt = usage_md.read_text(encoding="utf-8")
        assert "**Model Calls**: 0" in usage_txt
        assert "$0.000000" in usage_txt


# ---------------------------------------------------------------------------
# 4. Full 500-Case Mocked End-to-End uoca-v3.2 Execution
# ---------------------------------------------------------------------------


class TestMockedUOCAv32Full500Cases:
    def test_mocked_uoca_v32_all_500_scored_requests_e2e(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        from agent.api import CampaignAgent

        out_csv = tmp_path / "uoca_v32_mock_500.csv"
        trace_dir = tmp_path / "uoca_v32_mock_traces"
        usage_md = tmp_path / "uoca_v32_mock_usage.md"
        ckpt_path = tmp_path / "uoca_v32_mock_ckpt.jsonl"

        agent = CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            cold_cache=True,
            workers=6,
            trace_dir=trace_dir,
            checkpoint_path=ckpt_path,
            usage_report_path=usage_md,
            llm_config=LLMConfig(
                provider="mock",
                text_model="mock-text",
                vlm_model="mock-vlm",
                cache_dir=tmp_path / "cache",
                cold_cache=True,
                max_workers=6,
            ),
            is_mock=True,
        )
        summary = agent.run_requests(snapshot.scored_requests, out_csv)

        assert summary.mode == "uoca-v3.2"
        assert summary.is_mock is True
        assert summary.cold_cache is True
        assert summary.total_cases == 500
        assert summary.executed_cases == 500
        assert summary.resumed_cases == 0
        assert summary.unresolved_case_count > 0
        assert len(summary.unresolved_case_ids) == summary.unresolved_case_count
        assert summary.ai_calls_total > 0

        # All 6 workloads dynamically executed and counted!
        for wid in WorkloadId:
            assert summary.workload_counts.get(wid.value, 0) > 0, (
                f"Expected count > 0 for {wid.value}, got {summary.workload_counts}"
            )

        # Verify UTF-8 LF, exact 500 rows + header, exact order, Decimal precision, null vs 0
        raw_bytes = out_csv.read_bytes()
        assert b"\r\n" not in raw_bytes
        assert summary.csv_sha256 == hashlib.sha256(raw_bytes).hexdigest()

        with out_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            assert tuple(reader.fieldnames or ()) == OFFICIAL_OUTPUT_COLUMNS
            rows = list(reader)

        assert len(rows) == 500
        assert [r["case_id"] for r in rows] == [r.case_id for r in snapshot.scored_requests]
        req_by_id = {r.case_id: r for r in snapshot.scored_requests}
        for row in rows:
            for col in OFFICIAL_OUTPUT_COLUMNS:
                assert "\n" not in row[col] and "\r" not in row[col]
            plan = PlanRecord.from_csv_row(row)
            req = req_by_id[plan.case_id]
            alloc_sum = sum((a.allocation_usd for a in plan.allocations), Decimal("0"))
            assert alloc_sum + plan.unallocated_budget_usd == req.budget_usd

        # Verify authentic CaseTrace JSONL emitted for all 500 cases
        trace_files = list(trace_dir.glob("*.jsonl"))
        assert len(trace_files) == 1
        trace_objs = [
            CaseTrace.model_validate(json.loads(line))
            for line in trace_files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(trace_objs) == 500
        for ct in trace_objs:
            assert ct.runtime_mode == RuntimeMode.LIVE_COLD_CACHE
            names = {tc.tool_name for tc in ct.tool_calls}
            assert {
                "retrieve_campaign_brief",
                "query_performance",
                "inspect_creative_details",
                "evaluate_or_propose_comparison",
            }.issubset(names)

        # Verify mock usage_report.md banner + dynamic counts (no fabricated live USD!)
        usage_txt = usage_md.read_text(encoding="utf-8")
        assert "MOCK / SYNTHETIC TELEMETRY" in usage_txt
        assert "**Is Mock**: `True`" in usage_txt
        assert "$0.000000 (mock/synthetic)" in usage_txt
        for wid in WorkloadId:
            assert f"`{wid.value}`" in usage_txt


# ---------------------------------------------------------------------------
# 5. uoca-v3.1 (N=1) vs uoca-v3.2 (H8 Micro-Batching) & AI-02b Rollback
# ---------------------------------------------------------------------------


class TestVersionModesAndRollback:
    def test_uoca_v31_vs_v32_batching_and_ai02b_rollback(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        from agent.api import CampaignAgent, build_default_mock_transport

        # Multi-campaign slice triggering AI-01-Q, AI-01-L, AI-02a, AI-02b, AI-02c, AI-03
        target_ids = (
            "case_01",
            "case_17",
            "case_52",
            "case_71",
            "case_75",
            "case_188",
            "case_236",
            "case_388",
            "case_595",
        )
        req_map = {r.case_id: r for r in (*snapshot.sample_requests, *snapshot.scored_requests)}
        reqs = tuple(req_map[cid] for cid in target_ids)

        def _run_slice(name: str, mode: str, *, ai02b_max: int = 4) -> tuple[Any, MockTransport]:
            transport = build_default_mock_transport()
            cfg = LLMConfig(
                provider="mock",
                text_model="mock-text",
                vlm_model="mock-vlm",
                cache_dir=tmp_path / f"cache_{name}",
                cold_cache=True,
                ai01_max_batch=1 if mode == "uoca-v3.1" else 8,
                ai02b_max_batch=1 if mode == "uoca-v3.1" else ai02b_max,
            )
            tracker = UsageTracker(
                run_id=f"run_{name}",
                mode=RuntimeMode.LIVE_COLD_CACHE,
                is_mock=True,
            )
            client = LLMClient(cfg, transport, usage_tracker=tracker, base_backoff_sec=0.0)
            policy = BatchingPolicy.for_mode(mode, ai02b_max=ai02b_max, is_mock=True)  # type: ignore[arg-type]
            agent = CampaignAgent(
                DATASET_DIR,
                mode=mode,  # type: ignore[arg-type]
                cold_cache=True,
                workers=2,
                trace_dir=tmp_path / f"traces_{name}",
                usage_report_path=tmp_path / f"usage_{name}.md",
                llm_client=client,
                llm_config=cfg,
                batching_policy=policy,
                is_mock=True,
            )
            summary = agent.run_requests(reqs, tmp_path / f"out_{name}.csv")
            return summary, transport

        sum_v31, tr_v31 = _run_slice("v31", "uoca-v3.1")
        sum_v32, tr_v32 = _run_slice("v32", "uoca-v3.2", ai02b_max=4)
        sum_rb, tr_rb = _run_slice("rb", "uoca-v3.2", ai02b_max=1)

        # uoca-v3.1 MUST force strictly N=1 across EVERY workload!
        assert all(req.batch_size == 1 for req in tr_v31.calls)

        # uoca-v3.2 batches AI-01-Q/L (N<=8) and AI-02b (N<=4) while keeping AI-02a/c/03 N=1!
        v32_q_sizes = [c.batch_size for c in tr_v32.calls if c.workload_id == WorkloadId.AI_01_Q]
        v32_b_sizes = [c.batch_size for c in tr_v32.calls if c.workload_id == WorkloadId.AI_02B]
        assert any(sz > 1 for sz in v32_q_sizes) and max(v32_q_sizes) <= 8
        assert any(sz > 1 for sz in v32_b_sizes) and max(v32_b_sizes) <= 4
        assert all(
            c.batch_size == 1
            for c in tr_v32.calls
            if c.workload_id in (WorkloadId.AI_02A, WorkloadId.AI_02C, WorkloadId.AI_03)
        )
        assert tr_v32.calls_for_workload(WorkloadId.AI_01_Q) < tr_v31.calls_for_workload(
            WorkloadId.AI_01_Q
        )
        assert tr_v32.calls_for_workload(WorkloadId.AI_02B) < tr_v31.calls_for_workload(
            WorkloadId.AI_02B
        )

        # Rollback (--ai02b-max-batch 1) forces AI-02b strictly N=1 while preserving AI-01 batching!
        rb_q_sizes = [c.batch_size for c in tr_rb.calls if c.workload_id == WorkloadId.AI_01_Q]
        rb_b_sizes = [c.batch_size for c in tr_rb.calls if c.workload_id == WorkloadId.AI_02B]
        assert any(sz > 1 for sz in rb_q_sizes)
        assert all(sz == 1 for sz in rb_b_sizes)
        assert tr_rb.calls_for_workload(WorkloadId.AI_02B) == tr_v31.calls_for_workload(
            WorkloadId.AI_02B
        )
        assert sum_rb.workload_counts["AI-02b"] > sum_v32.workload_counts["AI-02b"]


# ---------------------------------------------------------------------------
# 6. Checkpoint / Resume & Cold-Cache Isolation
# ---------------------------------------------------------------------------


class TestResumeAndColdCacheIsolation:
    def test_resume_from_partial_checkpoint_and_reject_corrupt_or_mismatched(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        from agent.api import CampaignAgent, build_default_mock_transport

        reqs = tuple(
            r
            for r in snapshot.sample_requests
            if r.case_id in {"case_01", "case_02", "case_03", "case_17", "case_33"}
        )
        cache_dir = tmp_path / "shared_cache"
        ckpt = tmp_path / "run.jsonl"

        def _make_agent(
            *,
            mode: str = "uoca-v3.2",
            cold_cache: bool = False,
            ai02b_max: int = 4,
            is_mock: bool = True,
            transport: MockTransport | None = None,
        ) -> tuple[CampaignAgent, MockTransport]:
            tr = transport or build_default_mock_transport()
            cfg = LLMConfig(
                provider="mock",
                text_model="mock-text",
                vlm_model="mock-vlm",
                cache_dir=cache_dir,
                cold_cache=cold_cache,
                ai02b_max_batch=ai02b_max,
            )
            client = LLMClient(cfg, tr, base_backoff_sec=0.0)
            ag = CampaignAgent(
                DATASET_DIR,
                mode=mode,  # type: ignore[arg-type]
                cold_cache=cold_cache,
                workers=2,
                trace_dir=tmp_path / "traces",
                checkpoint_path=ckpt,
                usage_report_path=tmp_path / "usage.md",
                llm_client=client,
                llm_config=cfg,
                batching_policy=BatchingPolicy.for_mode(mode, ai02b_max=ai02b_max, is_mock=is_mock),  # type: ignore[arg-type]
                is_mock=is_mock,
            )
            return ag, tr

        # 1. Simulate interrupted run completing first 2 cases into checkpoint
        ag_part, tr_part = _make_agent()
        sum_part = ag_part.run_requests(reqs[:2], tmp_path / "part.csv", resume=False)
        assert sum_part.executed_cases == 2
        assert ckpt.is_file()

        # 2. Resume full 5 cases -> skips first 2, runs remaining 3, 5 unique rows in exact order!
        out_resumed = tmp_path / "resumed.csv"
        ag_res, tr_res = _make_agent()
        sum_res = ag_res.run_requests(reqs, out_resumed, resume=True)
        assert sum_res.resumed_cases == 2
        assert sum_res.executed_cases == 3
        assert sum_res.total_cases == 5
        # Only case_03, case_17, case_33 should ever touch AI-01/02/03 during resume
        for call in tr_res.calls:
            assert "case_01" not in call.case_id
            assert "case_02" not in call.case_id

        with out_resumed.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [r["case_id"] for r in rows] == [r.case_id for r in reqs]

        # 3. Combining --resume and --cold-cache MUST fail cleanly
        ag_cold, _ = _make_agent(cold_cache=True)
        with pytest.raises(ValueError, match="cold-cache|resume"):
            ag_cold.run_requests(reqs, tmp_path / "bad_combo.csv", resume=True)

        # 4. Mismatched mode / ai02b_max fingerprint MUST reject stale checkpoint
        ag_v31, _ = _make_agent(mode="uoca-v3.1", ai02b_max=1)
        with pytest.raises(ValueError, match="fingerprint|mismatch"):
            ag_v31.run_requests(reqs, tmp_path / "mismatch.csv", resume=True)

        # 5. Cold cache bypasses warm disk cache reads AND ignores prior checkpoint
        ag_prime, _ = _make_agent(cold_cache=False)
        ag_prime.run_requests(reqs, tmp_path / "prime.csv", resume=False)

        tr_warm = build_default_mock_transport()
        ag_warm, _ = _make_agent(cold_cache=False, transport=tr_warm)
        sum_warm = ag_warm.run_requests(reqs, tmp_path / "warm.csv", resume=False)
        assert tr_warm.call_count == 0  # warm cache hits everything!
        assert sum_warm.resumed_cases == 0

        tr_cold = build_default_mock_transport()
        ag_cold2, _ = _make_agent(cold_cache=True, transport=tr_cold)
        sum_cold = ag_cold2.run_requests(reqs, tmp_path / "cold.csv", resume=False)
        assert tr_cold.call_count > 0  # cold_cache bypassed disk cache!
        assert sum_cold.resumed_cases == 0
        assert sum_cold.executed_cases == 5

        # 6. Corrupted checkpoint line MUST fail cleanly on resume
        ckpt.write_text(ckpt.read_text(encoding="utf-8") + "{CORRUPT_JSON\n", encoding="utf-8")
        ag_corrupt, _ = _make_agent()
        with pytest.raises(ValueError, match="checkpoint|corrupt"):
            ag_corrupt.run_requests(reqs, tmp_path / "corrupt.csv", resume=True)

    def test_edge_guards_standalone_plan_case_and_synthetic_live_clearing(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        from agent.api import CampaignAgent, build_default_mock_transport
        from agent.llm_client import LLMRequest, RawTransportResponse
        from agent.tools import CampaignToolkit

        import main as cli_main

        # 1. CLI invalid flag bounds (--limit 0, --resume + --cold-cache)
        with pytest.raises(ValueError, match="limit"):
            cli_main.main(["--mode", "offline-baseline", "--limit", "0"])
        with pytest.raises(ValueError, match="cold-cache"):
            cli_main.main(["--mode", "offline-baseline", "--resume", "--cold-cache"])

        # 2. CampaignToolkit synthetic query_performance fallback & precomputed verdict mismatch
        toolkit = CampaignToolkit(snapshot, mode="offline-baseline")
        synth_perf = toolkit.query_performance(
            QueryPerformanceInput(
                case_id="case_unknown_synth",
                as_of=date(2026, 6, 5),
                success_event="qualifying_order",
                secondary_metric="return_rate",
            )
        )
        assert synth_perf.pooled_deliveries == ()

        req17 = next(r for r in snapshot.sample_requests if r.case_id == "case_17")
        cons17 = compile_deterministic_constraints(req17, _active_limits_for_case(snapshot, req17))
        ctx17 = compile_case_evidence(req17, snapshot, constraints=cons17)
        led17 = solve_case(req17, snapshot, constraints=cons17)
        with pytest.raises(ValueError, match="case_id mismatch"):
            toolkit.evaluate_or_propose_comparison(
                EvaluateComparisonInput(case_id="wrong_case", as_of=req17.as_of),
                context=ctx17,
                constraints=cons17,
                ledger=led17,
            )

        # 3. Standalone plan_case in mocked uoca-v3.2 without constraints_override
        ag_standalone = CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            cold_cache=True,
            llm_config=LLMConfig(
                provider="mock",
                text_model="mock-text",
                vlm_model="mock-vlm",
                cache_dir=tmp_path / "sa_cache",
                cold_cache=True,
            ),
            is_mock=True,
        )
        req01 = next(r for r in snapshot.sample_requests if r.case_id == "case_01")
        sa_plan, sa_trace, sa_ledger = ag_standalone.plan_case(req01)
        assert sa_plan.case_id == "case_01"
        assert len(sa_trace.tool_calls) >= 4
        assert sa_ledger.unresolved_conditions  # mock honesty preserved

        # 4. Synthetic non-mock transport (is_mock=False) clears stage_3_media on decisive PASS
        base_mock = build_default_mock_transport()

        class _SyntheticLiveTransport:
            is_mock: bool = False
            provider_name: str = "synthetic-live"
            default_model: str = "synth-live-v1"

            def resolve_model(self, request: LLMRequest) -> str:
                return request.model or self.default_model

            def send(
                self, request: LLMRequest, *, timeout_sec: float = 60.0
            ) -> RawTransportResponse:
                resp = base_mock.send(request, timeout_sec=timeout_sec)
                if request.workload_id == WorkloadId.AI_02B:
                    items = json.loads(request.user_prompt)["items"]
                    payload = {
                        "results": [
                            {
                                "item_id": it["item_id"],
                                "status": "ok",
                                "output": {
                                    "campaign_id": it["campaign_id"],
                                    "ad_id": it["ad_id"],
                                    "state": "PASS",
                                    "confidence": "high",
                                    "cited_evidence": ["Observed verified storefront text."],
                                    "unresolved_reasons": [],
                                    "negation_or_exception_preserved": True,
                                    "locked_params": it["locked_params"],
                                },
                            }
                            for it in items
                        ]
                    }
                    raw_txt = json.dumps(payload, ensure_ascii=False)
                else:
                    raw_txt = resp.raw_text
                return RawTransportResponse(
                    raw_text=raw_txt,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    finish_reason=resp.finish_reason,
                    provider="synthetic-live",
                    model="synth-live-v1",
                    is_mock=False,
                    latency_ms=Decimal("1.0"),
                )

        live_cfg = LLMConfig(
            provider="openai",
            api_key="synth-non-mock-test-only",
            text_model="synth-live-v1",
            vlm_model="synth-live-v1",
            cache_dir=tmp_path / "live_cache",
            cold_cache=True,
        )
        live_client = LLMClient(
            live_cfg,
            _SyntheticLiveTransport(),
            usage_tracker=UsageTracker(
                run_id="synth_live_test",
                mode=RuntimeMode.LIVE_COLD_CACHE,
                is_mock=False,
            ),
        )
        ag_live = CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            cold_cache=True,
            workers=2,
            trace_dir=tmp_path / "live_traces",
            usage_report_path=tmp_path / "live_usage.md",
            llm_client=live_client,
            llm_config=live_cfg,
            is_mock=False,
        )
        # Production unvalidated live agent MUST clamp AI-02b to N=1
        assert ag_live.batching_policy.ai02b_max == 1
        assert ag_live.batching_policy.ai02b_live_validated is False
        live_sum = ag_live.run_requests((req17,), tmp_path / "live_17.csv")
        assert live_sum.is_mock is False
        assert live_sum.unresolved_case_count == 0

        # Controlled probe OR live_validated=True permits AI-02b batching up to 4
        ag_probe = CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            cold_cache=True,
            workers=2,
            trace_dir=tmp_path / "probe_traces",
            usage_report_path=tmp_path / "probe_usage.md",
            llm_client=live_client,
            llm_config=live_cfg,
            is_mock=False,
            controlled_probe=True,
        )
        assert ag_probe.batching_policy.ai02b_max == 4


# ---------------------------------------------------------------------------
# 7. Live Probe Harness Cleanly Skips Offline (0 Paid Calls)
# ---------------------------------------------------------------------------


class TestLiveProbesGating:
    def test_live_probes_skip_cleanly_when_disabled_or_key_unset(self) -> None:
        env = dict(os.environ)
        env["UOCA_RUN_LIVE"] = "0"
        env.pop("UOCA_API_KEY", None)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/test_live_probes.py",
                "-rs",
            ],
            cwd=str(CODE_DIR),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "skipped" in proc.stdout.lower()
        assert "failed" not in proc.stdout.lower()

    def test_live_probe_config_forwarding_cache_and_non_mock_usage_reports_offline(
        self,
        snapshot: RawDatasetSnapshot,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        from agent.api import build_default_mock_transport
        from agent.llm_client import LLMRequest, RawTransportResponse

        import tests.test_live_probes as live_probes

        for key in tuple(os.environ.keys()):
            if key.startswith("UOCA_"):
                monkeypatch.delenv(key, raising=False)

        monkeypatch.setenv("UOCA_DOTENV_DISABLE", "1")
        monkeypatch.setenv("UOCA_RUN_LIVE", "1")
        monkeypatch.setenv("UOCA_LLM_PROVIDER", "openai")
        monkeypatch.setenv("UOCA_API_KEY", "offline-stub-key-not-live")
        monkeypatch.setenv("UOCA_TEXT_MODEL", "stub-text-model")
        monkeypatch.setenv("UOCA_VLM_MODEL", "stub-vlm-model")
        monkeypatch.setenv("UOCA_RATE_LIMIT_RPS", "25.0")
        monkeypatch.setenv("UOCA_REQUEST_TIMEOUT_SEC", "19.5")
        monkeypatch.setenv("UOCA_MAX_TOTAL_ATTEMPTS", "4")

        network_attempted = False

        def _forbid_http_post(*args: Any, **kwargs: Any) -> Any:
            nonlocal network_attempted
            network_attempted = True
            raise AssertionError("Live HTTP call MUST NOT occur in offline probe test")

        monkeypatch.setattr(httpx.Client, "post", _forbid_http_post)

        # 1. _require_live_credentials() preserves UOCA_RATE_LIMIT_RPS & retry/timeout settings
        probe_cfg = live_probes._require_live_credentials()
        assert probe_cfg.rate_limit_rps == 25.0
        assert probe_cfg.timeout_sec == 19.5
        assert probe_cfg.max_total_attempts == 4

        base_mock = build_default_mock_transport()

        def _handle_ai02a(req: LLMRequest) -> dict[str, Any]:
            meta = json.loads(req.user_prompt)
            ad_id = meta["ad_id"]
            if ad_id == "ad_71":
                return {
                    "item_id": meta["item_id"],
                    "ad_id": ad_id,
                    "start_ms": meta.get("start_ms"),
                    "end_ms": meta.get("end_ms"),
                    "strips_attached": bool(meta.get("strips_attached", False)),
                    "observed_details": ["Storefront shows Chhatrapati Sambhajinagar address."],
                    "footer_or_border_text": "Chhatrapati Sambhajinagar",
                    "cited_timestamp_or_region": "bottom_strip",
                }
            if ad_id == "ad_13":
                return {
                    "item_id": meta["item_id"],
                    "ad_id": ad_id,
                    "start_ms": meta.get("start_ms"),
                    "end_ms": meta.get("end_ms"),
                    "strips_attached": bool(meta.get("strips_attached", False)),
                    "observed_details": ["Phone app screen showing order ahead flow."],
                    "footer_or_border_text": None,
                    "cited_timestamp_or_region": "00:03.500",
                }
            if ad_id == "ad_103":
                return {
                    "item_id": meta["item_id"],
                    "ad_id": ad_id,
                    "start_ms": meta.get("start_ms"),
                    "end_ms": meta.get("end_ms"),
                    "strips_attached": bool(meta.get("strips_attached", False)),
                    "observed_details": [
                        "Ordered carousel slides feature matcha oolong tea and tiramisu cup."
                    ],
                    "footer_or_border_text": None,
                    "cited_timestamp_or_region": "slide_0",
                }
            return json.loads(base_mock.send(req).raw_text)

        def _handle_ai02b(req: LLMRequest) -> dict[str, Any]:
            base_payload = json.loads(base_mock.send(req).raw_text)
            items_by_id = {it["item_id"]: it for it in json.loads(req.user_prompt)["items"]}
            updated: list[dict[str, Any]] = []
            for res_item in base_payload["results"]:
                it = items_by_id[res_item["item_id"]]
                ad_id = it["ad_id"]
                card_blob = str(it.get("fenced_visual_card") or "").lower()
                if ad_id == "ad_71" and "sambhajinagar" in card_blob:
                    res_item = {
                        **res_item,
                        "output": {
                            **res_item["output"],
                            "state": "FAIL",
                            "confidence": "high",
                            "cited_evidence": [
                                "Bottom strip shows Chhatrapati Sambhajinagar store address."
                            ],
                            "unresolved_reasons": [],
                        },
                    }
                elif ad_id in {"ad_13", "ad_103"} and '"observed_details": []' not in card_blob:
                    res_item = {
                        **res_item,
                        "output": {
                            **res_item["output"],
                            "state": "PASS",
                            "confidence": "high",
                            "cited_evidence": ["Observed required visual evidence."],
                            "unresolved_reasons": [],
                        },
                    }
                updated.append(res_item)
            return {"results": updated}

        def _handle_ai03(req: LLMRequest) -> dict[str, Any]:
            payload = json.loads(req.user_prompt)
            case_id = str(payload["case_id"])
            ledger = payload["DecisionLedger"]
            budget_usd = ledger.get("budget_usd", "0")
            unalloc = ledger.get("unallocated_budget_usd", "0")
            recs_by_case: dict[str, list[dict[str, Any]]] = {
                "case_01": [
                    {
                        "ad_variant_id": "ad_13",
                        "element": "video",
                        "proposed_change": "Highlight phone order ahead app shot.",
                        "source_id": "case_01",
                    }
                ],
                "case_33": [
                    {
                        "ad_variant_id": "ad_85",
                        "element": "copy",
                        "proposed_change": "Highlight free delivery messaging on ad_85.",
                        "source_id": "case_33",
                    }
                ],
                "case_275": [
                    {
                        "ad_variant_id": None,
                        "element": "brief",
                        "proposed_change": "Create still fleet van creative brief.",
                        "source_id": "case_275",
                    }
                ],
            }
            return {
                "item_id": payload["item_id"],
                "case_id": case_id,
                "creative_recommendations": recs_by_case.get(case_id, []),
                "comparisons": [],
                "evidence_refs": [
                    {
                        "source_id": case_id,
                        "detail": f"Budget ${budget_usd}; unallocated ${unalloc}.",
                    }
                ],
                "rationale": (
                    f"Plan for {case_id}: budget ${budget_usd}, "
                    f"unallocated ${unalloc} (stubbed narrator synthesis)."
                ),
            }

        stub_mock = MockTransport(
            handlers={
                WorkloadId.AI_01_Q: lambda req: json.loads(base_mock.send(req).raw_text),
                WorkloadId.AI_01_L: lambda req: json.loads(base_mock.send(req).raw_text),
                WorkloadId.AI_02A: _handle_ai02a,
                WorkloadId.AI_02B: _handle_ai02b,
                WorkloadId.AI_02C: lambda req: json.loads(base_mock.send(req).raw_text),
                WorkloadId.AI_03: _handle_ai03,
            },
            provider="openai",
            model="stub-text-model",
        )

        transport_calls_by_cfg: list[tuple[LLMConfig, LLMRequest]] = []

        class _StubHttpProviderTransport:
            is_mock: bool = False

            def __init__(self, cfg: LLMConfig) -> None:
                cfg.validate_live_credentials(require_both_models=False)
                self.config = cfg
                self.provider_name = cfg.provider
                self.default_model = cfg.text_model

            def resolve_model(self, request: LLMRequest) -> str:
                return request.model or self.config.model_for_workload(request.workload_id)

            def send(
                self, request: LLMRequest, *, timeout_sec: float = 60.0
            ) -> RawTransportResponse:
                transport_calls_by_cfg.append((self.config, request))
                resp = stub_mock.send(request, timeout_sec=timeout_sec)
                return RawTransportResponse(
                    raw_text=resp.raw_text,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    finish_reason=resp.finish_reason,
                    provider=self.provider_name,
                    model=self.resolve_model(request),
                    is_mock=False,
                    latency_ms=resp.latency_ms,
                )

            def close(self) -> None:
                return None

        captured_clients: list[LLMClient] = []
        real_llm_client_cls = LLMClient

        def _capturing_llm_client(config: LLMConfig, transport: Any, **kwargs: Any) -> LLMClient:
            client = real_llm_client_cls(config, transport, **kwargs)
            captured_clients.append(client)
            return client

        monkeypatch.setattr(live_probes, "HttpProviderTransport", _StubHttpProviderTransport)
        monkeypatch.setattr(live_probes, "LLMClient", _capturing_llm_client)

        report_dir = tmp_path / "probe_reports"
        monkeypatch.setenv("UOCA_LIVE_PROBE_REPORT_DIR", str(report_dir))

        def _assert_non_mock_report(path: Path, *, expected_run_id: str | None = None) -> str:
            assert path.is_file(), f"Expected report file at {path}"
            txt = path.read_text(encoding="utf-8")
            assert "MOCK / SYNTHETIC TELEMETRY" not in txt
            assert "- **Is Mock**: `False`" in txt
            if expected_run_id is not None:
                assert f"- **Run ID**: `{expected_run_id}`" in txt
            return txt

        # 2. Probe 3 forwards config, attaches UsageTracker, and persists report
        p3_tmp = tmp_path / "p3"
        p3_tmp.mkdir()
        live_probes.test_live_probe_vlm_strips_mp4_and_carousel(snapshot, p3_tmp)
        p3_client = captured_clients[-1]
        assert p3_client.config.rate_limit_rps == 25.0
        assert p3_client.config.timeout_sec == 19.5
        assert p3_client.config.max_total_attempts == 4
        assert p3_client.usage_tracker is not None
        assert p3_client.usage_tracker.run_id == "live_probe_3_vlm"
        assert p3_client.usage_tracker.mode == "live_cold_cache"
        assert p3_client.usage_tracker.is_mock is False
        p3_reports = sorted(report_dir.glob("*.md"))
        assert len(p3_reports) == 1
        p3_txt = _assert_non_mock_report(p3_reports[0], expected_run_id="live_probe_3_vlm")
        assert "- **Model Calls**: 0" not in p3_txt

        # Verify tmp_path fallback when UOCA_LIVE_PROBE_REPORT_DIR is unset
        monkeypatch.delenv("UOCA_LIVE_PROBE_REPORT_DIR", raising=False)
        p3_fallback_tmp = tmp_path / "p3_fallback"
        p3_fallback_tmp.mkdir()
        live_probes.test_live_probe_vlm_strips_mp4_and_carousel(snapshot, p3_fallback_tmp)
        fallback_reports = list(p3_fallback_tmp.glob("*.md"))
        assert len(fallback_reports) == 1
        _assert_non_mock_report(fallback_reports[0], expected_run_id="live_probe_3_vlm")

        # 3. Probe 2 forwards config and persists non-mock report
        monkeypatch.setenv("UOCA_LIVE_PROBE_REPORT_DIR", str(report_dir))
        p2_tmp = tmp_path / "p2"
        p2_tmp.mkdir()
        live_probes.test_live_probe_19_omission_bias_ai02b_recall(snapshot, p2_tmp)
        p2_client = captured_clients[-1]
        assert p2_client.config.rate_limit_rps == 25.0
        assert p2_client.config.timeout_sec == 19.5
        assert p2_client.config.max_total_attempts == 4
        p2_reports = [p for p in sorted(report_dir.glob("*.md")) if p not in p3_reports]
        assert len(p2_reports) == 1
        _assert_non_mock_report(p2_reports[0], expected_run_id="live_probe_19_omit")

        # 4. Probe 4 forwards config (keeping max_workers=2) & persists report to REPORT_DIR
        p4_tmp = tmp_path / "p4"
        p4_tmp.mkdir()
        live_probes.test_live_probe_ai03_grounding_and_latency_cost(snapshot, p4_tmp)
        p4_client = captured_clients[-1]
        assert p4_client.config.rate_limit_rps == 25.0
        assert p4_client.config.timeout_sec == 19.5
        assert p4_client.config.max_total_attempts == 4
        assert p4_client.config.max_workers == 2
        p4_reports = [
            p for p in sorted(report_dir.glob("*.md")) if p not in (*p3_reports, *p2_reports)
        ]
        assert len(p4_reports) == 1
        p4_txt = _assert_non_mock_report(p4_reports[0], expected_run_id="live_probe_e2e")
        assert "- **Model Calls**: 0" not in p4_txt

        # 5. Probe 1 with nonexistent UOCA_PROBE1_V32_CACHE_DIR uses tmp_path/cache_v32 + cold
        p1_cold_tmp = tmp_path / "p1_cold"
        p1_cold_tmp.mkdir()
        monkeypatch.setenv("UOCA_PROBE1_V32_CACHE_DIR", str(tmp_path / "does_not_exist"))
        live_probes.test_live_probe_24_stratified_ai01q_parity(snapshot, p1_cold_tmp)

        p1_clients = captured_clients[-2:]
        assert p1_clients[0].config.cache_dir == p1_cold_tmp / "cache_v32"
        assert p1_clients[0].config.cold_cache is True
        assert p1_clients[1].config.cache_dir == p1_cold_tmp / "cache_v31"
        assert p1_clients[1].config.cold_cache is True
        assert p1_clients[1].config.ai01_max_batch == 1
        for c in p1_clients:
            assert c.config.rate_limit_rps == 25.0
            assert c.config.timeout_sec == 19.5
            assert c.config.max_total_attempts == 4

        p1_reports = [
            p
            for p in sorted(report_dir.glob("*.md"))
            if p not in (*p3_reports, *p2_reports, *p4_reports)
        ]
        assert len(p1_reports) == 2
        for rpt in p1_reports:
            _assert_non_mock_report(rpt)

        # 6. Probe 1 with existing UOCA_PROBE1_V32_CACHE_DIR uses warm cache & reuses evidence
        warm_v32_dir = tmp_path / "warm_v32_cache"
        warm_v32_dir.mkdir()
        monkeypatch.setenv("UOCA_PROBE1_V32_CACHE_DIR", str(warm_v32_dir))
        p1_warm_tmp_1 = tmp_path / "p1_warm_1"
        p1_warm_tmp_1.mkdir()
        live_probes.test_live_probe_24_stratified_ai01q_parity(snapshot, p1_warm_tmp_1)

        c_v32_seed = captured_clients[-2]
        assert c_v32_seed.config.cache_dir == warm_v32_dir
        assert c_v32_seed.config.cold_cache is False

        calls_before_reuse = stub_mock.call_count
        p1_warm_tmp_2 = tmp_path / "p1_warm_2"
        p1_warm_tmp_2.mkdir()
        live_probes.test_live_probe_24_stratified_ai01q_parity(snapshot, p1_warm_tmp_2)

        c_v32_reuse = captured_clients[-2]
        assert c_v32_reuse.config.cache_dir == warm_v32_dir
        assert c_v32_reuse.config.cold_cache is False
        assert c_v32_reuse.usage_tracker is not None
        v32_reuse_summary = c_v32_reuse.usage_tracker.summary(24)
        assert v32_reuse_summary["cache_hits"] > 0
        assert v32_reuse_summary["live_calls"] == 0
        # Only client_v31 makes live calls on the second run (24 AI-01-Q + AI-01-L)
        assert stub_mock.call_count - calls_before_reuse == len(
            captured_clients[-1].usage_tracker.records  # type: ignore[union-attr]
        )
        assert all(c._rate_limiter is not None for c in captured_clients)
        assert transport_calls_by_cfg and all(
            cfg.rate_limit_rps == 25.0 for cfg, _ in transport_calls_by_cfg
        )
        assert network_attempted is False

    def test_transient_first_call_transport_wraps_http_provider_transport_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from agent.llm_client import HttpProviderTransport, LLMRequest, TransportError

        import tests.test_live_probes as live_probes

        post_calls = 0

        def _forbid_http_post(*args: Any, **kwargs: Any) -> Any:
            nonlocal post_calls
            post_calls += 1
            raise RuntimeError("offline_http_post_blocked")

        monkeypatch.setattr(httpx.Client, "post", _forbid_http_post)

        cfg = LLMConfig(
            provider="openai",
            api_key="offline-stub-key-not-live",
            text_model="stub-text-model",
            vlm_model="stub-vlm-model",
        )
        transport = HttpProviderTransport(cfg)
        try:
            assert not hasattr(transport, "default_model")
            wrapped = live_probes._TransientFirstCallTransport(transport)
            assert wrapped.is_mock is False
            assert wrapped.provider_name == "openai"
            assert wrapped.default_model == "stub-text-model"

            req_text = LLMRequest(
                workload_id=WorkloadId.AI_01_Q,
                case_id="case_01",
                system_prompt="s",
                user_prompt="u",
            )
            req_vlm = LLMRequest(
                workload_id=WorkloadId.AI_02A,
                case_id="case_01",
                system_prompt="s",
                user_prompt="u",
            )
            assert wrapped.resolve_model(req_text) == "stub-text-model"
            assert wrapped.resolve_model(req_vlm) == "stub-vlm-model"

            with pytest.raises(TransportError) as exc_info:
                wrapped.send(req_text)
            assert exc_info.value.retryable is True
            assert exc_info.value.status_code == 429
            assert post_calls == 0

            with pytest.raises(RuntimeError, match="offline_http_post_blocked"):
                wrapped.send(req_text)
            assert post_calls == 1
        finally:
            transport.close()

        class _TransportWithDefaultModel:
            provider_name = "openai"
            default_model = "explicit-default-model"
            config = cfg

        wrapped_explicit = live_probes._TransientFirstCallTransport(
            _TransportWithDefaultModel()  # type: ignore[arg-type]
        )
        assert wrapped_explicit.default_model == "explicit-default-model"


class TestVerificationLoopApiAndToolFixes:
    def test_zero_orphaned_stage3_media_cases_across_500_scored(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        from agent.api import CampaignAgent

        with CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            trace_dir=tmp_path / "tr_v",
            checkpoint_path=tmp_path / "ck_v.jsonl",
            usage_report_path=tmp_path / "u_v.md",
            is_mock=True,
        ) as ag_chk:
            orphans: list[str] = []
            for req in snapshot.scored_requests:
                cons = ag_chk._compile_det_constraints_for_request(req)
                if any(u.stage == "stage_3_media" for u in cons.unresolved_conditions):
                    ctx = compile_case_evidence(req, snapshot, constraints=cons)
                    tasks = ag_chk._build_visual_tasks_for_case(req, ctx, cons)
                    if not tasks:
                        orphans.append(req.case_id)
            assert orphans == []

    def test_mock_blocks_official_traces_and_isolates_tool_usage(
        self, snapshot: RawDatasetSnapshot, tmp_path: Path
    ) -> None:
        from agent.api import CampaignAgent
        from agent.tools import CampaignToolkit

        # Mock runs must refuse default official code/traces or code/.checkpoints
        with pytest.raises(ValueError, match="mock"):
            CampaignAgent(
                DATASET_DIR,
                mode="uoca-v3.2",
                trace_dir=CODE_DIR / "traces",
                checkpoint_path=tmp_path / "ck.jsonl",
                usage_report_path=tmp_path / "u.md",
                is_mock=True,
            )
        with pytest.raises(ValueError, match="mock"):
            CampaignAgent(
                DATASET_DIR,
                mode="uoca-v3.2",
                trace_dir=tmp_path / "tr",
                checkpoint_path=CODE_DIR / ".checkpoints" / "uoca-v3.2.jsonl",
                usage_report_path=tmp_path / "u.md",
                is_mock=True,
            )

        # CampaignToolkit isolates token/cost attribution strictly by case_id
        tracker = UsageTracker(
            run_id="tool_iso", mode=RuntimeMode.OFFLINE_DETERMINISTIC, is_mock=False
        )
        req01 = next(
            r
            for r in (*snapshot.sample_requests, *snapshot.scored_requests)
            if r.case_id == "case_01"
        )

        def _inject_other_case(_req: Any) -> dict[str, Any]:
            tracker.record_call(
                workload_id=WorkloadId.AI_02A,
                case_id="other_case",
                provider="openai",
                model="other-model",
                is_mock=False,
                attempts=1,
                input_tokens=999999,
                output_tokens=200,
                estimated_cost_usd=Decimal("12.34"),
                latency_ms=Decimal("12.0"),
            )
            return {
                "ad_id": "ad_12",
                "media_kind": "image",
                "observed_details": ["Verified banner."],
                "uncertainty_reasons": [],
            }

        iso_client = LLMClient(
            LLMConfig(
                provider="mock",
                text_model="m",
                vlm_model="m",
                cache_dir=tmp_path / "c",
                cold_cache=True,
            ),
            MockTransport(handlers={WorkloadId.AI_02A: _inject_other_case}),
            usage_tracker=tracker,
        )
        tk = CampaignToolkit(snapshot, dataset_dir=DATASET_DIR, mode="uoca-v3.2", client=iso_client)
        with CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            trace_dir=tmp_path / "tr_ok",
            checkpoint_path=tmp_path / "ck_ok.jsonl",
            usage_report_path=tmp_path / "u_ok.md",
            llm_client=iso_client,
            is_mock=True,
        ) as ag_ctx:
            tk.inspect_creative_details(
                InspectCreativeInput(
                    case_id=req01.case_id,
                    ad_id="ad_12",
                    check_mode=CheckMode.CLEARANCE,
                    rules=(
                        CreativeComplianceRule(
                            target_ad_ids=("ad_12",),
                            requirement_text="Banner must show coffee cup visually.",
                            source_surface="question",
                        ),
                    ),
                )
            )
            traces01 = tk.traces_for_case(req01.case_id)
            assert len(traces01) == 1
            assert ag_ctx.batching_policy.ai02b_max == 4
            assert traces01[0].input_tokens < 999999
            assert traces01[0].estimated_cost_usd == Decimal("0")


class TestDotenvAndLiveValidationIntegration:
    def test_dotenv_discovery_across_cli_campaign_agent_and_live_probes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import agent.llm_client as llm_mod
        from agent.api import CampaignAgent

        import main as cli_main
        import tests.test_live_probes as live_probes

        for key in tuple(os.environ.keys()):
            if key.startswith("UOCA_") or key in {"API_KEY", "LLM_PROVIDER", "TEXT_MODEL"}:
                monkeypatch.delenv(key, raising=False)

        proj_dir = tmp_path / "proj"
        code_dir = proj_dir / "code"
        proj_dir.mkdir()
        code_dir.mkdir()
        monkeypatch.setattr(llm_mod, "_PROJECT_DIR", proj_dir)
        monkeypatch.setattr(llm_mod, "_CODE_DIR", code_dir)

        network_attempted = False

        def _forbid_http_post(*args: Any, **kwargs: Any) -> Any:
            nonlocal network_attempted
            network_attempted = True
            raise AssertionError("HTTP network call MUST NOT occur during config/dotenv tests")

        monkeypatch.setattr(httpx.Client, "post", _forbid_http_post)

        # 1. Fallback to code/.env when repo-root .env is absent
        code_env = code_dir / ".env"
        code_env.write_text(
            "UOCA_LLM_PROVIDER=gemini\n"
            "UOCA_API_KEY=code-fallback-secret-123\n"
            "UOCA_TEXT_MODEL=gemini-2.5-pro\n"
            "UOCA_VLM_MODEL=gemini-2.5-flash\n"
            "UOCA_MODE=uoca-v3.1\n"
            "UOCA_MAX_WORKERS=3\n",
            encoding="utf-8",
            newline="\n",
        )
        with CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            trace_dir=tmp_path / "tr_fb",
            checkpoint_path=tmp_path / "ck_fb.jsonl",
            usage_report_path=tmp_path / "u_fb.md",
            is_mock=False,
        ) as agent_fb:
            assert agent_fb.llm_client is not None
            assert agent_fb.llm_client.config.provider == "gemini"
            assert agent_fb.llm_client.config.api_key == "code-fallback-secret-123"
            assert agent_fb.llm_client.config.text_model == "gemini-2.5-pro"
            assert agent_fb.llm_client.config.vlm_model == "gemini-2.5-flash"
            assert "code-fallback-secret-123" not in repr(agent_fb.llm_client.config)

        # 2. Repo-root .env takes precedence over code/.env across CampaignAgent, CLI, and probes
        root_env = proj_dir / ".env"
        root_env.write_text(
            "UOCA_RUN_LIVE=1\n"
            "UOCA_LLM_PROVIDER=openai\n"
            "UOCA_API_BASE_URL=https://api.example.invalid/v1\n"
            "UOCA_API_KEY=root-secret-456\n"
            "UOCA_TEXT_MODEL=gpt-root-text\n"
            "UOCA_VLM_MODEL=gpt-root-vlm\n"
            "UOCA_MODE=uoca-v3.1\n"
            "UOCA_MAX_WORKERS=2\n"
            "UOCA_REQUEST_TIMEOUT_SEC=25\n"
            "UOCA_RATE_LIMIT_RPS=4.0\n"
            "UOCA_MAX_TOTAL_ATTEMPTS=2\n"
            "UOCA_COLD_CACHE=true\n"
            "UOCA_CACHE_DIR=" + str(tmp_path / "env_cache") + "\n"
            "UOCA_AI02B_LIVE_VALIDATED=false\n",
            encoding="utf-8",
            newline="\n",
        )
        root_bytes_before = root_env.read_bytes()

        # 2a. _require_live_credentials() MUST STILL skip when process UOCA_RUN_LIVE != 1
        with pytest.raises(pytest.skip.Exception):
            live_probes._require_live_credentials()

        # 2b. Direct CampaignAgent loads repo-root .env with process os.environ winning
        monkeypatch.setenv("UOCA_TEXT_MODEL", "gpt-env-override")
        with CampaignAgent(
            DATASET_DIR,
            mode="uoca-v3.2",
            trace_dir=tmp_path / "tr_root",
            checkpoint_path=tmp_path / "ck_root.jsonl",
            usage_report_path=tmp_path / "u_root.md",
            is_mock=False,
        ) as agent_root:
            assert agent_root.llm_client is not None
            assert agent_root.llm_client.config.provider == "openai"
            assert agent_root.llm_client.config.api_key == "root-secret-456"
            assert agent_root.llm_client.config.text_model == "gpt-env-override"
            assert agent_root.llm_client.config.vlm_model == "gpt-root-vlm"
            assert agent_root.llm_client.config.timeout_sec == 25.0
            assert agent_root.llm_client.config.rate_limit_rps == 4.0
            assert agent_root.llm_client.config.max_total_attempts == 2
            assert agent_root.llm_client.config.cold_cache is True
            assert "UOCA_API_KEY" not in os.environ

        # 2c. Programmatic cli_main.main() loads repo-root .env cleanly
        captured_cli: list[dict[str, Any]] = []

        class _CaptureLiveAgent:
            def __init__(self, dataset_dir: Path, **kwargs: Any) -> None:
                captured_cli.append({"dataset_dir": Path(dataset_dir), **kwargs})
                self.snapshot = load_dataset(dataset_dir)

            def run_requests(self, requests: Any, output_csv: Path, *, resume: bool = False) -> Any:
                from agent.api import AgentRunSummary

                return AgentRunSummary(
                    run_id="cli_capture",
                    mode=captured_cli[-1]["mode"],
                    is_mock=False,
                    cold_cache=captured_cli[-1]["cold_cache"],
                    resumed_cases=0,
                    executed_cases=len(requests),
                    total_cases=len(requests),
                    output_csv_path=Path(output_csv),
                    trace_dir=None,
                    usage_report_path=None,
                    workload_counts={},
                    unresolved_case_count=0,
                    unresolved_case_ids=(),
                    ai_calls_total=0,
                    wall_clock_ms=1.0,
                    csv_sha256="0" * 64,
                )

        monkeypatch.setattr(cli_main, "CampaignAgent", _CaptureLiveAgent)
        rc = cli_main.main(
            [
                "--sample",
                "--limit",
                "1",
                "--output",
                str(tmp_path / "cli_out.csv"),
                "--trace-dir",
                str(tmp_path / "cli_traces"),
                "--usage-report",
                str(tmp_path / "cli_usage.md"),
            ]
        )
        assert rc == 0
        assert len(captured_cli) == 1
        assert captured_cli[0]["mode"] == "uoca-v3.1"
        assert captured_cli[0]["workers"] == 2
        assert captured_cli[0]["cold_cache"] is True
        assert captured_cli[0]["llm_config"].api_key == "root-secret-456"
        assert captured_cli[0]["llm_config"].text_model == "gpt-env-override"

        # 2d. _require_live_credentials() succeeds when UOCA_RUN_LIVE=1 in process env
        monkeypatch.setenv("UOCA_RUN_LIVE", "1")
        probe_cfg = live_probes._require_live_credentials()
        assert probe_cfg.provider == "openai"
        assert probe_cfg.api_key == "root-secret-456"
        assert probe_cfg.text_model == "gpt-env-override"
        assert probe_cfg.vlm_model == "gpt-root-vlm"
        assert root_env.read_bytes() == root_bytes_before
        assert network_attempted is False

    def test_missing_live_credentials_fail_closed_before_http_across_all_entrypoints(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import agent.llm_client as llm_mod
        from agent.api import CampaignAgent

        import main as cli_main
        import tests.test_live_probes as live_probes

        for key in tuple(os.environ.keys()):
            if key.startswith("UOCA_") or key in {"API_KEY", "LLM_PROVIDER", "TEXT_MODEL"}:
                monkeypatch.delenv(key, raising=False)

        monkeypatch.setenv("UOCA_DOTENV_DISABLE", "1")
        network_attempted = False

        def _forbid_http_post(*args: Any, **kwargs: Any) -> Any:
            nonlocal network_attempted
            network_attempted = True
            raise AssertionError("HTTP network call MUST NOT occur with invalid credentials")

        monkeypatch.setattr(httpx.Client, "post", _forbid_http_post)

        secret = "sk-do-not-leak-in-errors-555"
        invalid_envs: list[dict[str, str]] = [
            # Missing UOCA_LLM_PROVIDER
            {
                "UOCA_API_KEY": secret,
                "UOCA_TEXT_MODEL": "gpt-t",
                "UOCA_VLM_MODEL": "gpt-v",
            },
            # Missing UOCA_API_KEY
            {
                "UOCA_LLM_PROVIDER": "openai",
                "UOCA_TEXT_MODEL": "gpt-t",
                "UOCA_VLM_MODEL": "gpt-v",
            },
            # Missing UOCA_TEXT_MODEL
            {
                "UOCA_LLM_PROVIDER": "openai",
                "UOCA_API_KEY": secret,
                "UOCA_VLM_MODEL": "gpt-v",
            },
            # Missing UOCA_VLM_MODEL
            {
                "UOCA_LLM_PROVIDER": "openai",
                "UOCA_API_KEY": secret,
                "UOCA_TEXT_MODEL": "gpt-t",
            },
            # Missing UOCA_API_BASE_URL for openai-compatible
            {
                "UOCA_LLM_PROVIDER": "openai-compatible",
                "UOCA_API_KEY": secret,
                "UOCA_TEXT_MODEL": "m-t",
                "UOCA_VLM_MODEL": "m-v",
            },
            # Unprefixed keys only (must NOT be accepted)
            {
                "LLM_PROVIDER": "openai",
                "API_KEY": secret,
                "TEXT_MODEL": "gpt-t",
                "VLM_MODEL": "gpt-v",
            },
        ]

        for idx, env_map in enumerate(invalid_envs):
            for k in (
                "UOCA_LLM_PROVIDER",
                "UOCA_API_BASE_URL",
                "UOCA_API_KEY",
                "UOCA_TEXT_MODEL",
                "UOCA_VLM_MODEL",
                "LLM_PROVIDER",
                "API_KEY",
                "TEXT_MODEL",
                "VLM_MODEL",
            ):
                monkeypatch.delenv(k, raising=False)
            for k, v in env_map.items():
                monkeypatch.setenv(k, v)

            with pytest.raises(LLMConfigurationError) as exc_agent:
                CampaignAgent(
                    DATASET_DIR,
                    mode="uoca-v3.2",
                    trace_dir=tmp_path / f"tr_{idx}",
                    checkpoint_path=tmp_path / f"ck_{idx}.jsonl",
                    usage_report_path=tmp_path / f"u_{idx}.md",
                    is_mock=False,
                )
            assert secret not in str(exc_agent.value)

            with pytest.raises(LLMConfigurationError) as exc_cli:
                cli_main.main(
                    [
                        "--mode",
                        "uoca-v3.2",
                        "--sample",
                        "--limit",
                        "1",
                        "--output",
                        str(tmp_path / f"cli_{idx}.csv"),
                        "--trace-dir",
                        str(tmp_path / f"cli_tr_{idx}"),
                        "--usage-report",
                        str(tmp_path / f"cli_u_{idx}.md"),
                    ]
                )
            assert secret not in str(exc_cli.value)

            monkeypatch.setenv("UOCA_RUN_LIVE", "1")
            try:
                with pytest.raises(LLMConfigurationError) as exc_probe:
                    live_probes._require_live_credentials()
                assert secret not in str(exc_probe.value)
            except pytest.skip.Exception as skip_exc:
                pytest.fail(
                    f"_require_live_credentials must raise LLMConfigurationError, "
                    f"not skip: {skip_exc}"
                )
            monkeypatch.delenv("UOCA_RUN_LIVE", raising=False)

        # Even with .env containing unprefixed keys, UOCA_DOTENV_DISABLE=0 rejects it
        monkeypatch.delenv("UOCA_DOTENV_DISABLE", raising=False)
        for k in (
            "UOCA_LLM_PROVIDER",
            "UOCA_API_BASE_URL",
            "UOCA_API_KEY",
            "UOCA_TEXT_MODEL",
            "UOCA_VLM_MODEL",
            "LLM_PROVIDER",
            "API_KEY",
            "TEXT_MODEL",
            "VLM_MODEL",
        ):
            monkeypatch.delenv(k, raising=False)
        proj_dir = tmp_path / "unpref_proj"
        code_dir = proj_dir / "code"
        proj_dir.mkdir()
        code_dir.mkdir()
        (proj_dir / ".env").write_text(
            f"LLM_PROVIDER=openai\nAPI_KEY={secret}\nTEXT_MODEL=t\nVLM_MODEL=v\n",
            encoding="utf-8",
            newline="\n",
        )
        monkeypatch.setattr(llm_mod, "_PROJECT_DIR", proj_dir)
        monkeypatch.setattr(llm_mod, "_CODE_DIR", code_dir)
        monkeypatch.setenv("UOCA_RUN_LIVE", "1")
        try:
            with pytest.raises(LLMConfigurationError):
                live_probes._require_live_credentials()
        except pytest.skip.Exception as skip_exc:
            pytest.fail(
                f"_require_live_credentials must raise LLMConfigurationError, not skip: {skip_exc}"
            )
        # Explicit llm_config missing vlm_model also fails before any HTTP call
        with pytest.raises(LLMConfigurationError) as exc_explicit_cfg:
            CampaignAgent(
                DATASET_DIR,
                mode="uoca-v3.2",
                llm_config=LLMConfig(provider="openai", api_key=secret, text_model="gpt-t"),
                trace_dir=tmp_path / "tr_exp",
                checkpoint_path=tmp_path / "ck_exp.jsonl",
                usage_report_path=tmp_path / "u_exp.md",
                is_mock=False,
            )
        assert secret not in str(exc_explicit_cfg.value)
        assert network_attempted is False
