"""TDD tests for deadline-safe read-only cache reuse (`--cache-only`) mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agent.llm_client import (
    AtomicDiskCache,
    CacheOnlyTransport,
    LLMClient,
    LLMConfig,
    LLMRequest,
    TransportError,
)
from agent.models import RuntimeMode, WorkloadId
from agent.usage import UsageTracker

from main import build_arg_parser
from main import main as cli_main


def test_atomic_disk_cache_read_only_reads_existing_and_blocks_writes(tmp_path: Path) -> None:
    rw_cache = AtomicDiskCache(tmp_path, namespace="uoca_v32")
    rw_cache.set("key_a", {"parsed_json": {"ok": True}, "workload_id": "AI-01-Q"})

    ro_cache = AtomicDiskCache(tmp_path, namespace="uoca_v32", read_only=True)
    loaded = ro_cache.get("key_a")
    assert loaded is not None
    assert loaded["parsed_json"] == {"ok": True}

    with pytest.raises(PermissionError, match="read-only"):
        ro_cache.set("key_b", {"parsed_json": {"ok": False}})
    assert ro_cache.get("key_b") is None


def test_cache_only_transport_and_client_hit_vs_miss_accounting(tmp_path: Path) -> None:
    cfg = LLMConfig(
        provider="gemini",
        text_model="gemini-3.5-flash-lite",
        vlm_model="gemini-3.1-flash-lite",
        cache_dir=tmp_path,
        mode="uoca-v3.2",
    )
    transport = CacheOnlyTransport(cfg)
    assert transport.is_mock is False
    assert transport.cache_only is True

    req_hit = LLMRequest(
        workload_id=WorkloadId.AI_01_Q,
        case_id="case_001",
        system_prompt="sys",
        user_prompt='{"items":[]}',
    )
    req_miss = LLMRequest(
        workload_id=WorkloadId.AI_03,
        case_id="case_001",
        system_prompt="sys",
        user_prompt='{"case_id":"case_001"}',
    )

    tracker = UsageTracker(run_id="emerg_test", mode=RuntimeMode.LIVE_WARM_CACHE, is_mock=False)
    ro_cache = AtomicDiskCache(tmp_path, read_only=True)
    client = LLMClient(cfg, transport, cache=ro_cache, usage_tracker=tracker, use_cache=True)

    # Pre-seed one valid live cache entry using a separate RW cache handle
    rw_cache = AtomicDiskCache(tmp_path)
    hit_key = client.build_cache_key(req_hit)
    rw_cache.set(
        hit_key,
        {
            "raw_text": '{"results":[]}',
            "parsed_json": {"results": []},
            "finish_reason": "stop",
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "is_mock": False,
            "workload_id": "AI-01-Q",
            "prompt_version": "v3.2",
        },
    )

    # Cache hit succeeds with 0 network calls
    resp = client.complete(req_hit)
    assert resp.cache_hit is True
    assert resp.is_mock is False
    assert resp.parsed_json == {"results": []}

    # Cache miss fails closed immediately with non-retryable TransportError & no live call count
    with pytest.raises(TransportError) as exc_info:
        client.complete(req_miss)
    assert exc_info.value.retryable is False

    summary = tracker.summary(total_requests=1)
    assert summary["live_calls"] == 0
    assert summary["cache_hits"] == 1
    assert summary["abstained_calls"] == 1
    assert summary["mock_calls"] == 0

    md = tracker.render_markdown(total_requests=1)
    assert "cache_hits=1" in md
    assert "abstained=1" in md
    assert "Deterministic / Cache-Only" in md or "Reused cached" in md


def test_cli_cache_only_flags_and_end_to_end_sample_run(tmp_path: Path) -> None:
    parser = build_arg_parser()
    parsed = parser.parse_args(["--cache-only", "--cache-dir", str(tmp_path)])
    assert parsed.cache_only is True
    assert parsed.cache_dir == tmp_path

    # Cannot combine --cache-only with --cold-cache or --mock
    with pytest.raises(ValueError, match="cache-only"):
        cli_main(["--cache-only", "--cold-cache", "--sample", "--limit", "1"])
    with pytest.raises(ValueError, match="cache-only"):
        cli_main(["--cache-only", "--mock", "--sample", "--limit", "1"])

    # Run 3 sample requests in strict cache-only mode into isolated tmp_path
    out_csv = tmp_path / "emerg.csv"
    trace_dir = tmp_path / "traces"
    usage_md = tmp_path / "usage.md"
    ckpt = tmp_path / "ckpt.jsonl"
    rc = cli_main(
        [
            "--mode",
            "uoca-v3.2",
            "--cache-only",
            "--cache-dir",
            str(tmp_path / "empty_cache"),
            "--sample",
            "--limit",
            "3",
            "--workers",
            "2",
            "--output",
            str(out_csv),
            "--trace-dir",
            str(trace_dir),
            "--usage-report",
            str(usage_md),
            "--checkpoint",
            str(ckpt),
        ]
    )
    assert rc == 0
    assert out_csv.is_file()
    assert (trace_dir / "case_traces.jsonl").is_file()
    assert usage_md.is_file()
    # Empty cache dir must not have been written to
    assert not (tmp_path / "empty_cache").exists()

    traces = [
        json.loads(line)
        for line in (trace_dir / "case_traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(traces) == 3
    for tr in traces:
        assert tr["runtime_mode"] == "live_warm_cache"
        assert "mock" not in tr["run_id"].lower()
        for tc in tr["tool_calls"]:
            assert tc["status"] in {"ok", "cached", "abstained"}
