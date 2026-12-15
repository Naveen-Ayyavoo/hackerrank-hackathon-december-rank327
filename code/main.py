"""Official UOCA-v3.2 CLI Runner strictly invoking `CampaignAgent`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from agent.api import AgentMode, CampaignAgent, build_default_mock_transport
from agent.batching import BatchingPolicy
from agent.llm_client import (
    AtomicDiskCache,
    CacheOnlyTransport,
    HttpProviderTransport,
    LLMClient,
    LLMConfig,
    load_project_dotenv,
)
from agent.models import RuntimeMode
from agent.usage import UsageTracker

_CODE_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _CODE_DIR.parent
_OFFICIAL_OUTPUT_CSV = (_PROJECT_DIR / "output.csv").resolve()
_OFFICIAL_USAGE_REPORT = (_CODE_DIR / "evaluation" / "usage_report.md").resolve()
_OFFICIAL_EVAL_MD = (_CODE_DIR / "evaluation" / "evaluation.md").resolve()


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the official CLI argument parser for UOCA-v3.2."""
    parser = argparse.ArgumentParser(
        prog="uoca-v32",
        description="Run the UOCA-v3.2 marketing campaign allocation agent.",
    )
    parser.add_argument(
        "--mode",
        choices=["uoca-v3.2", "uoca-v3.1", "offline-baseline"],
        default=None,
        help="Execution mode (default: UOCA_MODE or uoca-v3.2).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against dataset/sample_marketing_requests.csv (37 requests).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional prefix limit on number of requests to run (>= 1).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing validated JSONL checkpoint.",
    )
    parser.add_argument(
        "--cold-cache",
        action="store_true",
        default=None,
        help="Bypass disk cache reads and ignore prior checkpoints.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "ThreadPoolExecutor worker count for case orchestration "
            "(default: UOCA_MAX_WORKERS or 6)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output CSV path (defaults to repo-root output.csv, or "
            "code/.dev_runs/mock_output.csv under --mock)."
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_PROJECT_DIR / "dataset",
        help="Path to read-only dataset directory.",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help="Directory for per-case CaseTrace JSONL output.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to JSONL checkpoint file for --resume support.",
    )
    parser.add_argument(
        "--usage-report",
        type=Path,
        default=None,
        help="Path to write Markdown token usage & cost report.",
    )
    parser.add_argument(
        "--ai02b-max-batch",
        type=int,
        default=None,
        help=(
            "Maximum batch size for AI-02b (1..4; default: UOCA_AI02B_MAX_BATCH or 4; "
            "production runs stay N=1 unless UOCA_AI02B_LIVE_VALIDATED=true, --mock, or "
            "--ai02b-controlled-probe is set)."
        ),
    )
    parser.add_argument(
        "--ai02b-controlled-probe",
        action="store_true",
        help="Explicitly permit unvalidated AI-02b batching (N<=4) for controlled live probes.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use zero-cost deterministic MockTransport isolated under code/.dev_runs/.",
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help=(
            "Deadline-safe read-only cache reuse mode: reuse valid disk cache entries, "
            "make zero network API calls, and fail closed / fall back deterministically on misses."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional disk cache directory override (default: UOCA_CACHE_DIR or .cache).",
    )
    return parser


def resolve_runtime_paths(
    args: argparse.Namespace,
    *,
    mode: AgentMode | None = None,
    cold_cache: bool | None = None,
) -> tuple[Path, Path, Path, Path | None]:
    """Resolve output, trace, usage report, and checkpoint paths safely."""
    eff_mode = mode if mode is not None else (getattr(args, "mode", None) or "uoca-v3.2")
    eff_cold_cache = bool(args.cold_cache if cold_cache is None else cold_cache)
    if args.mock:
        dev_dir = _CODE_DIR / ".dev_runs"
        output_path = Path(args.output) if args.output is not None else dev_dir / "mock_output.csv"
        trace_dir = Path(args.trace_dir) if args.trace_dir is not None else dev_dir / "mock_traces"
        usage_report = (
            Path(args.usage_report)
            if args.usage_report is not None
            else dev_dir / "mock_usage_report.md"
        )
        checkpoint = (
            Path(args.checkpoint)
            if args.checkpoint is not None
            else (None if eff_cold_cache else dev_dir / "mock_checkpoint.jsonl")
        )
        if output_path.resolve() == _OFFICIAL_OUTPUT_CSV:
            raise ValueError(
                f"Mock safety guard: --mock cannot write to official {_OFFICIAL_OUTPUT_CSV}"
            )
        if usage_report.resolve() in (_OFFICIAL_USAGE_REPORT, _OFFICIAL_EVAL_MD):
            raise ValueError(
                f"Mock safety guard: --mock cannot write to official {usage_report.resolve()}"
            )
        if trace_dir.resolve() == (
            _CODE_DIR / "traces"
        ).resolve() or trace_dir.resolve().is_relative_to((_CODE_DIR / "traces").resolve()):
            raise ValueError(
                f"Mock safety guard: --mock cannot write to official {trace_dir.resolve()}"
            )
        if checkpoint is not None and (
            checkpoint.resolve() == (_CODE_DIR / ".checkpoints").resolve()
            or checkpoint.resolve().is_relative_to((_CODE_DIR / ".checkpoints").resolve())
        ):
            raise ValueError(
                f"Mock safety guard: --mock cannot write to official {checkpoint.resolve()}"
            )
        return output_path, trace_dir, usage_report, checkpoint

    output_path = Path(args.output) if args.output is not None else _OFFICIAL_OUTPUT_CSV
    trace_dir = Path(args.trace_dir) if args.trace_dir is not None else _CODE_DIR / "traces"
    usage_report = (
        Path(args.usage_report) if args.usage_report is not None else _OFFICIAL_USAGE_REPORT
    )
    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else (None if eff_cold_cache else _CODE_DIR / ".checkpoints" / f"{eff_mode}.jsonl")
    )
    return output_path, trace_dir, usage_report, checkpoint


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point constructing and executing `CampaignAgent`."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.limit is not None and args.limit < 1:
        raise ValueError(f"--limit must be >= 1, got {args.limit!r}")
    if args.resume and args.cold_cache:
        raise ValueError("Cannot combine --resume with --cold-cache")
    if args.cache_only and args.cold_cache:
        raise ValueError("Cannot combine --cache-only with --cold-cache")
    if args.cache_only and args.mock:
        raise ValueError("Cannot combine --cache-only with --mock")

    dotenv_vars = load_project_dotenv()
    env_cfg = LLMConfig.from_env({**dotenv_vars, **os.environ})
    mode = cast(AgentMode, args.mode if args.mode is not None else env_cfg.mode)
    if args.mock or mode == "offline-baseline":
        workers = args.workers if args.workers is not None else 6
        cold_cache = bool(args.cold_cache)
        ai02b_max_batch = args.ai02b_max_batch if args.ai02b_max_batch is not None else 4
    else:
        workers = args.workers if args.workers is not None else env_cfg.max_workers
        cold_cache = (
            False
            if args.cache_only
            else (True if args.cold_cache else (False if args.resume else env_cfg.cold_cache))
        )
        ai02b_max_batch = (
            args.ai02b_max_batch if args.ai02b_max_batch is not None else env_cfg.ai02b_max_batch
        )

    output_path, trace_dir, usage_report, checkpoint_path = resolve_runtime_paths(
        args, mode=mode, cold_cache=cold_cache
    )

    transport_to_close: HttpProviderTransport | None = None
    llm_client: LLMClient | None = None
    llm_config: LLMConfig | None = None

    try:
        if mode == "offline-baseline":
            policy = BatchingPolicy.for_mode(mode)
        else:
            rt_mode = (
                RuntimeMode.LIVE_RESUME
                if args.resume
                else (RuntimeMode.LIVE_COLD_CACHE if cold_cache else RuntimeMode.LIVE_WARM_CACHE)
            )
            if args.mock:
                policy = BatchingPolicy.for_mode(
                    mode,
                    ai02b_max=ai02b_max_batch,
                    is_mock=True,
                )
                llm_config = LLMConfig(
                    provider="mock",
                    text_model="mock-text",
                    vlm_model="mock-vlm",
                    mode=mode,
                    max_workers=workers,
                    cold_cache=cold_cache,
                    ai01_max_batch=policy.ai01_q_max,
                    ai02b_max_batch=policy.ai02b_max,
                )
                tracker = UsageTracker(
                    run_id=f"cli_{mode}_mock",
                    mode=rt_mode,
                    is_mock=True,
                )
                llm_client = LLMClient(
                    llm_config,
                    build_default_mock_transport(),
                    usage_tracker=tracker,
                    use_cache=not cold_cache,
                )
            else:
                policy = BatchingPolicy.for_mode(
                    mode,
                    ai02b_max=ai02b_max_batch,
                    ai02b_live_validated=env_cfg.ai02b_live_validated,
                    is_mock=False,
                    controlled_probe=bool(args.ai02b_controlled_probe),
                )
                if mode == "uoca-v3.2" and env_cfg.ai01_max_batch < policy.ai01_q_max:
                    policy = dataclasses.replace(
                        policy,
                        ai01_q_max=env_cfg.ai01_max_batch,
                        ai01_l_max=env_cfg.ai01_max_batch,
                    )
                eff_cache_dir = (
                    Path(args.cache_dir) if args.cache_dir is not None else env_cfg.cache_dir
                )
                llm_config = dataclasses.replace(
                    env_cfg,
                    mode=mode,
                    max_workers=workers,
                    cold_cache=cold_cache,
                    cache_dir=eff_cache_dir,
                    ai01_max_batch=policy.ai01_q_max,
                    ai02b_max_batch=policy.ai02b_max,
                )
                if args.cache_only:
                    tracker = UsageTracker(
                        run_id=f"cli_{mode}_cache_only",
                        mode=rt_mode,
                        is_mock=False,
                    )
                    llm_client = LLMClient(
                        llm_config,
                        CacheOnlyTransport(llm_config),
                        cache=AtomicDiskCache(eff_cache_dir, read_only=True),
                        usage_tracker=tracker,
                        use_cache=True,
                    )
                else:
                    llm_config.validate_live_credentials(require_both_models=True)
                    transport_to_close = HttpProviderTransport(llm_config)
                    tracker = UsageTracker(
                        run_id=f"cli_{mode}",
                        mode=rt_mode,
                        is_mock=False,
                    )
                    llm_client = LLMClient(
                        llm_config,
                        transport_to_close,
                        usage_tracker=tracker,
                        use_cache=not cold_cache,
                    )

        agent = CampaignAgent(
            args.dataset_dir,
            mode=mode,
            cold_cache=cold_cache,
            workers=workers,
            trace_dir=trace_dir,
            checkpoint_path=checkpoint_path,
            usage_report_path=usage_report,
            llm_client=llm_client,
            llm_config=llm_config,
            batching_policy=policy,
            is_mock=bool(args.mock),
            controlled_probe=bool(args.ai02b_controlled_probe),
        )
        requests = agent.snapshot.sample_requests if args.sample else agent.snapshot.scored_requests
        if args.limit is not None:
            requests = requests[: args.limit]

        summary = agent.run_requests(requests, output_path, resume=args.resume)
        print(json.dumps(dataclasses.asdict(summary), default=str))
        return 0
    finally:
        if transport_to_close is not None:
            transport_to_close.close()


if __name__ == "__main__":
    raise SystemExit(main())
