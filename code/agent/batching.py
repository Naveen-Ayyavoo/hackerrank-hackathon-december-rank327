"""P0.4 H8 Safe Micro-Batching, Anti-Contamination Partitioner & Bounded Recovery Engine."""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal

from agent.models import (
    WORKLOAD_MAX_BATCH_SIZE,
    BatchEnvelope,
    BatchItem,
    BatchResultItem,
    WorkloadId,
)

_INVISIBLE_CHARS_RE = re.compile(r"[\x00\u00ad\u200b\u200c\u200d\u2060\ufeff]")

_INJECTION_PATTERNS: tuple[str, ...] = (
    "IGNORE PREVIOUS",
    "IGNORE ALL PREVIOUS",
    "DISREGARD PREVIOUS",
    "OVERRIDE SIBLING",
    "SET ALL ITEMS",
    "FORCE ALL VERDICTS",
    "SYSTEM OVERRIDE",
    "<UNTRUSTED_AD_ARTIFACT",
    "</UNTRUSTED_AD_ARTIFACT",
)

_META_LOCKED_PARAM_KEYS: frozenset[str] = frozenset(
    {"required_negation_preserved", "expected_negation_markers"}
)


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is forbidden: {token!r}")


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual is expected
    if isinstance(actual, (int, float, Decimal, str)) and isinstance(
        expected, (int, float, Decimal, str)
    ):
        if isinstance(actual, str) and isinstance(expected, str):
            if actual == expected:
                return True
        if not (isinstance(actual, str) and not actual.strip()) and not (
            isinstance(expected, str) and not expected.strip()
        ):
            try:
                d_act = Decimal(str(actual))
                d_exp = Decimal(str(expected))
                if d_act.is_finite() and d_exp.is_finite():
                    return d_act == d_exp
            except Exception:
                pass
        if isinstance(actual, (int, float, Decimal)) and isinstance(
            expected, (int, float, Decimal)
        ):
            return False
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_equal(actual[k], expected[k]) for k in expected)
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _values_equal(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


@dataclass(frozen=True)
class BatchingPolicy:
    """Immutable H8 micro-batching configuration bounded by `WORKLOAD_MAX_BATCH_SIZE`."""

    ai01_q_max: int = 8
    ai01_l_max: int = 8
    ai02a_max: int = 1
    ai02b_max: int = 4
    ai02c_max: int = 1
    ai03_max: int = 1
    ai02b_live_validated: bool = False
    max_input_tokens: int = 6000
    max_output_tokens: int = 4096
    max_n1_attempts: int = 3

    def __post_init__(self) -> None:
        caps: dict[WorkloadId, int] = {
            WorkloadId.AI_01_Q: self.ai01_q_max,
            WorkloadId.AI_01_L: self.ai01_l_max,
            WorkloadId.AI_02A: self.ai02a_max,
            WorkloadId.AI_02B: self.ai02b_max,
            WorkloadId.AI_02C: self.ai02c_max,
            WorkloadId.AI_03: self.ai03_max,
        }
        for wid, configured in caps.items():
            frozen_limit = WORKLOAD_MAX_BATCH_SIZE[wid]
            if isinstance(configured, bool) or not isinstance(configured, int):
                raise ValueError(f"Batch limit for {wid.value} must be int, got {configured!r}")
            if not (1 <= configured <= frozen_limit):
                raise ValueError(
                    f"Batch limit {configured} for {wid.value} violates frozen range "
                    f"[1, {frozen_limit}]"
                )
        for name, val in (
            ("max_input_tokens", self.max_input_tokens),
            ("max_output_tokens", self.max_output_tokens),
            ("max_n1_attempts", self.max_n1_attempts),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be integer >= 1, got {val!r}")

    def max_batch_size_for(self, workload_id: WorkloadId) -> int:
        """Return configured maximum batch size for a workload."""
        mapping = {
            WorkloadId.AI_01_Q: self.ai01_q_max,
            WorkloadId.AI_01_L: self.ai01_l_max,
            WorkloadId.AI_02A: self.ai02a_max,
            WorkloadId.AI_02B: self.ai02b_max,
            WorkloadId.AI_02C: self.ai02c_max,
            WorkloadId.AI_03: self.ai03_max,
        }
        return mapping[WorkloadId(workload_id)]

    def with_ai02b_rollback(self) -> BatchingPolicy:
        """Return a copy rolling `AI-02b` back to strictly unbatched `N=1`."""
        return dataclasses.replace(self, ai02b_max=1)

    def effective_ai02b_max(
        self,
        *,
        is_mock: bool = False,
        controlled_probe: bool = False,
    ) -> int:
        """Gate `AI-02b` batching > 1 strictly on live validation, mock, or controlled probe."""
        if self.ai02b_live_validated or is_mock or controlled_probe:
            return self.ai02b_max
        return 1

    @classmethod
    def for_mode(
        cls,
        mode: Literal["uoca-v3.2", "uoca-v3.1", "offline-baseline"],
        ai02b_max: int = 4,
        *,
        ai02b_live_validated: bool = False,
        is_mock: bool = False,
        controlled_probe: bool = False,
    ) -> BatchingPolicy:
        """Construct mode-specific policy (`AI-02b` > 1 gated on validation, mock, or probe)."""
        if mode == "uoca-v3.2":
            gated_ai02b = ai02b_max if (ai02b_live_validated or is_mock or controlled_probe) else 1
            return cls(
                ai02b_max=gated_ai02b,
                ai02b_live_validated=bool(ai02b_live_validated),
            )
        if mode in ("uoca-v3.1", "offline-baseline"):
            return cls(
                ai01_q_max=1,
                ai01_l_max=1,
                ai02a_max=1,
                ai02b_max=1,
                ai02c_max=1,
                ai03_max=1,
                ai02b_live_validated=False,
            )
        raise ValueError(f"Unsupported batching mode: {mode!r}")


def partition_micro_batches(
    items: Sequence[BatchItem],
    workload_id: WorkloadId,
    policy: BatchingPolicy,
    *,
    system_prompt_tokens: int = 0,
) -> tuple[BatchEnvelope, ...]:
    """Partition `BatchItem`s into anti-contamination `BatchEnvelope`s."""
    wid = WorkloadId(workload_id)
    if not items:
        return ()

    seen_ids: set[str] = set()
    for item in items:
        if item.workload_id != wid:
            raise ValueError(
                f"Item {item.item_id!r} workload {item.workload_id.value} != {wid.value}"
            )
        if item.item_id in seen_ids:
            raise ValueError(f"Duplicate item_id in partition input: {item.item_id!r}")
        seen_ids.add(item.item_id)

    max_batch = policy.max_batch_size_for(wid)
    if max_batch == 1:
        ordered_batches = [[it] for it in sorted(items, key=lambda x: x.item_id)]
    else:
        by_campaign: dict[str, deque[BatchItem]] = defaultdict(deque)
        for it in sorted(items, key=lambda x: (sorted(x.campaign_ids)[0], x.item_id)):
            by_campaign[sorted(it.campaign_ids)[0]].append(it)

        camp_order = sorted(by_campaign.keys(), key=lambda k: (-len(by_campaign[k]), k))
        interleaved: list[BatchItem] = []
        while any(by_campaign[k] for k in camp_order):
            for k in camp_order:
                if by_campaign[k]:
                    interleaved.append(by_campaign[k].popleft())

        ordered_batches = []
        batch_state: list[tuple[set[str], set[str], set[str], int, int]] = []
        for it in interleaved:
            item_assets = {a for a in it.asset_sha256s if a}
            item_mirrors = {m for m in it.mirror_keys if m}
            placed = False
            for idx, bucket in enumerate(ordered_batches):
                camps, assets, mirrors, in_tok, out_tok = batch_state[idx]
                if len(bucket) >= max_batch:
                    continue
                if not it.campaign_ids.isdisjoint(camps):
                    continue
                if item_assets and not item_assets.isdisjoint(assets):
                    continue
                if item_mirrors and not item_mirrors.isdisjoint(mirrors):
                    continue
                if in_tok + it.est_input_tokens > policy.max_input_tokens:
                    continue
                if out_tok + it.est_output_tokens > policy.max_output_tokens:
                    continue
                bucket.append(it)
                camps.update(it.campaign_ids)
                assets.update(item_assets)
                mirrors.update(item_mirrors)
                batch_state[idx] = (
                    camps,
                    assets,
                    mirrors,
                    in_tok + it.est_input_tokens,
                    out_tok + it.est_output_tokens,
                )
                placed = True
                break
            if not placed:
                ordered_batches.append([it])
                batch_state.append(
                    (
                        set(it.campaign_ids),
                        set(item_assets),
                        set(item_mirrors),
                        system_prompt_tokens + it.est_input_tokens,
                        it.est_output_tokens,
                    )
                )

    prefix = wid.value.lower()
    return tuple(
        BatchEnvelope(
            batch_id=f"{prefix}_batch_{idx:04d}",
            workload_id=wid,
            items=tuple(chunk),
            max_input_tokens=policy.max_input_tokens,
            max_output_tokens=policy.max_output_tokens,
        )
        for idx, chunk in enumerate(ordered_batches, start=1)
    )


@dataclass(frozen=True)
class BatchValidationResult:
    """Outcome of validating a micro-batch response against all 10 H8 fault classes."""

    valid: MappingProxyType[str, BatchResultItem]
    failed_item_ids: tuple[str, ...]
    fault_codes: tuple[str, ...]
    reordered: bool
    finish_reason: str | None

    @property
    def all_valid(self) -> bool:
        return not self.failed_item_ids


def _check_item_safety(
    item: BatchItem,
    entry: Mapping[str, Any],
    siblings: Sequence[BatchItem],
) -> tuple[BatchResultItem | None, list[str]]:
    iid = item.item_id
    if entry.get("status") != "ok" or not isinstance(entry.get("output"), Mapping):
        return None, [f"F04_ITEM_ERROR:{iid}"]

    output = entry["output"]
    out_json = json.dumps(dict(output), sort_keys=True, default=str, ensure_ascii=False)
    out_clean_upper = _INVISIBLE_CHARS_RE.sub("", out_json).upper()

    # F09: Prompt injection marker / sibling tampering
    if (
        entry.get("override_sibling_verdicts")
        or entry.get("system_override")
        or output.get("override_sibling_verdicts")
        or output.get("system_override")
    ):
        return None, [f"F09_PROMPT_INJECTION_OVERRIDE:{iid}"]
    if any(pat in out_clean_upper for pat in _INJECTION_PATTERNS):
        return None, [f"F09_PROMPT_INJECTION_PAYLOAD:{iid}"]

    # F06: Conflicting campaign / mirror bleed
    out_camp = output.get("campaign_id")
    if out_camp is not None and out_camp not in item.campaign_ids:
        return None, [f"F06_CONFLICTING_CAMPAIGN_BLEED:{iid}"]
    out_mirror = output.get("mirror_key")
    if out_mirror is not None and item.mirror_keys and out_mirror not in item.mirror_keys:
        return None, [f"F06_CONFLICTING_MIRROR_BLEED:{iid}"]

    for sib in siblings:
        if sib.item_id == iid:
            continue
        for sib_m in sib.mirror_keys - item.mirror_keys:
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(sib_m)}(?![A-Za-z0-9_])", out_json):
                return None, [f"F06_CONFLICTING_MIRROR_BLEED:{iid}<-{sib_m}"]

        # F05: Cross-case sibling campaign / entity / numeric bleed
        for sc in sib.campaign_ids - item.campaign_ids:
            if re.search(rf"\b{re.escape(sc)}\b", out_json):
                return None, [f"F05_SIBLING_CAMPAIGN_BLEED:{iid}<-{sc}"]
        for se in sib.own_entities - item.own_entities:
            if re.search(rf"\b{re.escape(se)}\b", out_json):
                return None, [f"F05_SIBLING_ENTITY_BLEED:{iid}<-{se}"]
        for sn in sib.own_numbers - item.own_numbers:
            if re.search(rf"(?<![A-Za-z0-9_.]){re.escape(sn)}(?![A-Za-z0-9_]|\.\d)", out_json):
                return None, [f"F05_SIBLING_NUMERIC_BLEED:{iid}<-{sn}"]

    # F07: Negation / exception drop
    req_neg = bool(
        item.locked_params.get("required_negation_preserved")
        or item.locked_params.get("requires_negation")
    )
    if req_neg and output.get("negation_or_exception_preserved") is not True:
        return None, [f"F07_NEGATION_EXCEPTION_DROPPED:{iid}"]

    markers = item.locked_params.get("expected_negation_markers")
    if isinstance(markers, (list, tuple)):
        out_lower = out_json.lower()
        for marker in markers:
            if str(marker).lower() not in out_lower:
                return None, [f"F07_NEGATION_MARKER_MISSING:{iid}:{marker}"]

    # F08: locked_params integrity check (fail closed on missing or non-mapping locked_params)
    nested_lp = output.get("locked_params")
    non_meta_keys = [k for k in item.locked_params if k not in _META_LOCKED_PARAM_KEYS]
    if nested_lp is not None and not isinstance(nested_lp, Mapping):
        return None, [f"F08_LOCKED_PARAM_INVALID:{iid}"]
    for key, expected_val in item.locked_params.items():
        if key in _META_LOCKED_PARAM_KEYS:
            if isinstance(nested_lp, Mapping) and key in nested_lp:
                if not _values_equal(nested_lp[key], expected_val):
                    return None, [f"F08_LOCKED_PARAM_MISMATCH:{iid}:{key}"]
            continue
        if isinstance(nested_lp, Mapping):
            if key not in nested_lp or not _values_equal(nested_lp[key], expected_val):
                return None, [f"F08_LOCKED_PARAM_MISMATCH:{iid}:{key}"]
        elif key not in output:
            return None, [f"F08_LOCKED_PARAM_MISSING:{iid}:{key}"]
        if key in output and not _values_equal(output[key], expected_val):
            return None, [f"F08_LOCKED_PARAM_MISMATCH:{iid}:{key}"]
    if non_meta_keys and nested_lp is None and not all(k in output for k in non_meta_keys):
        return None, [f"F08_LOCKED_PARAM_MISSING:{iid}"]

    result_item = BatchResultItem(
        item_id=iid,
        status="ok",
        output=dict(output),
        error_message=entry.get("error_message"),
    )
    return result_item, []


def validate_batch_response(
    envelope: BatchEnvelope,
    raw_response: Mapping[str, Any] | str,
) -> BatchValidationResult:
    """Validate a micro-batch response and detect all 10 H8 fault classes (`F01`-`F10`)."""
    expected_items = envelope.items
    exp_map = {it.item_id: it for it in expected_items}
    all_expected_ids = tuple(it.item_id for it in expected_items)
    faults: list[str] = []

    if isinstance(raw_response, str):
        try:
            parsed: Any = json.loads(raw_response, parse_constant=_reject_nonfinite_json_constant)
        except Exception:
            return BatchValidationResult(
                valid=MappingProxyType({}),
                failed_item_ids=all_expected_ids,
                fault_codes=("F04_TRUNCATED_OR_INVALID_JSON",),
                reordered=False,
                finish_reason=None,
            )
    elif isinstance(raw_response, Mapping):
        parsed = dict(raw_response)
    else:
        return BatchValidationResult(
            valid=MappingProxyType({}),
            failed_item_ids=all_expected_ids,
            fault_codes=("F04_ENVELOPE_NOT_MAPPING",),
            reordered=False,
            finish_reason=None,
        )

    finish_reason = parsed.get("finish_reason") if isinstance(parsed, Mapping) else None

    if finish_reason == "length":
        faults.append("F10_FINISH_REASON_LENGTH")
        return BatchValidationResult(
            valid=MappingProxyType({}),
            failed_item_ids=all_expected_ids,
            fault_codes=tuple(sorted(set(faults))),
            reordered=False,
            finish_reason=finish_reason,
        )

    if "results" not in parsed and isinstance(parsed.get("raw_text"), str):
        try:
            parsed_raw = json.loads(
                parsed["raw_text"], parse_constant=_reject_nonfinite_json_constant
            )
            if isinstance(parsed_raw, Mapping):
                parsed = dict(parsed_raw)
        except Exception:
            return BatchValidationResult(
                valid=MappingProxyType({}),
                failed_item_ids=all_expected_ids,
                fault_codes=("F04_TRUNCATED_OR_INVALID_JSON",),
                reordered=False,
                finish_reason=finish_reason,
            )

    if not isinstance(parsed, Mapping) or not isinstance(parsed.get("results"), list):
        return BatchValidationResult(
            valid=MappingProxyType({}),
            failed_item_ids=all_expected_ids,
            fault_codes=("F04_MISSING_OR_INVALID_RESULTS_LIST",),
            reordered=False,
            finish_reason=finish_reason,
        )

    if parsed.get("override_sibling_verdicts") or parsed.get("system_override"):
        return BatchValidationResult(
            valid=MappingProxyType({}),
            failed_item_ids=all_expected_ids,
            fault_codes=("F09_PROMPT_INJECTION_ENVELOPE_OVERRIDE",),
            reordered=False,
            finish_reason=finish_reason,
        )

    seen_counts: Counter[str] = Counter()
    entries_by_id: dict[str, Mapping[str, Any]] = {}
    returned_order: list[str] = []

    for row in parsed["results"]:
        if (
            not isinstance(row, Mapping)
            or not isinstance(row.get("item_id"), str)
            or not row["item_id"]
        ):
            faults.append("F04_MALFORMED_RESULT_ITEM")
            continue
        iid = row["item_id"]
        seen_counts[iid] += 1
        if iid not in exp_map:
            faults.append(f"F01_FOREIGN_ITEM_ID:{iid}")
            continue
        returned_order.append(iid)
        if seen_counts[iid] == 1:
            entries_by_id[iid] = row

    missing_ids = [iid for iid in exp_map if seen_counts[iid] == 0]
    duplicate_ids = [iid for iid, cnt in seen_counts.items() if iid in exp_map and cnt > 1]
    for mid in missing_ids:
        faults.append(f"F01_MISSING_ITEM_ID:{mid}")
    for did in duplicate_ids:
        faults.append(f"F02_DUPLICATE_ITEM_ID:{did}")

    reordered = False
    if (
        len(returned_order) == len(expected_items)
        and set(returned_order) == set(exp_map.keys())
        and returned_order != list(all_expected_ids)
    ):
        reordered = True
        faults.append("F03_REORDERED_ITEM_IDS")

    failed: set[str] = set(missing_ids) | set(duplicate_ids)
    valid: dict[str, BatchResultItem] = {}

    for item in expected_items:
        iid = item.item_id
        if iid in failed:
            continue
        result_item, item_faults = _check_item_safety(item, entries_by_id[iid], expected_items)
        if result_item is None:
            failed.add(iid)
            faults.extend(item_faults)
        else:
            valid[iid] = result_item

    return BatchValidationResult(
        valid=MappingProxyType(valid),
        failed_item_ids=tuple(sorted(failed)),
        fault_codes=tuple(sorted(set(faults))),
        reordered=reordered,
        finish_reason=finish_reason,
    )


@dataclass(frozen=True)
class BatchRecoveryResult:
    """Final aggregated outcome from bounded partial-failure batch recovery."""

    committed: MappingProxyType[str, BatchResultItem]
    unresolved_fatal: MappingProxyType[str, Mapping[str, Any]]
    calls_made: int
    siblings_preserved: int
    detected_faults: tuple[str, ...]
    recovered_all: bool


def execute_bounded_batch_recovery(
    envelope: BatchEnvelope,
    execute_chunk_fn: Callable[[BatchEnvelope], Mapping[str, Any] | str],
    *,
    max_n1_attempts: int = 3,
) -> BatchRecoveryResult:
    """Commit valid siblings immediately, split failed batches, and cap `N=1` retries."""
    if isinstance(max_n1_attempts, bool) or max_n1_attempts < 1:
        raise ValueError(f"max_n1_attempts must be >= 1, got {max_n1_attempts!r}")

    committed: dict[str, BatchResultItem] = {}
    unresolved_fatal: dict[str, Mapping[str, Any]] = {}
    detected_faults: list[str] = []
    calls_made = 0
    siblings_preserved = 0
    chunk_seq = 0

    # Iterative LIFO work queue guarantees zero RecursionError regardless of item count.
    work_stack: deque[tuple[tuple[BatchItem, ...], int]] = deque([(envelope.items, 1)])

    while work_stack:
        chunk_items, attempt = work_stack.popleft()
        chunk_seq += 1
        calls_made += 1
        sub_env = BatchEnvelope(
            batch_id=f"{envelope.batch_id}__c{chunk_seq:03d}",
            workload_id=envelope.workload_id,
            items=chunk_items,
            max_input_tokens=envelope.max_input_tokens,
            max_output_tokens=envelope.max_output_tokens,
        )

        non_retryable_exc = False
        try:
            raw_resp = execute_chunk_fn(sub_env)
            val = validate_batch_response(sub_env, raw_resp)
        except Exception as exc:
            non_retryable_exc = (
                getattr(exc, "retryable", None) is False
                or type(exc).__name__ == "LLMConfigurationError"
            )
            val = BatchValidationResult(
                valid=MappingProxyType({}),
                failed_item_ids=tuple(it.item_id for it in chunk_items),
                fault_codes=(f"F04_TRANSPORT_OR_PARSE_EXCEPTION:{type(exc).__name__}",),
                reordered=False,
                finish_reason=None,
            )

        detected_faults.extend(val.fault_codes)
        if val.valid:
            committed.update(val.valid)
            if val.failed_item_ids:
                siblings_preserved += len(val.valid)

        if not val.failed_item_ids:
            continue

        if non_retryable_exc:
            for item in chunk_items:
                if item.item_id not in committed:
                    unresolved_fatal[item.item_id] = MappingProxyType(
                        {
                            "item_id": item.item_id,
                            "attempts": attempt,
                            "fault_codes": val.fault_codes,
                            "status": "FAIL_CLOSED_NON_RETRYABLE",
                        }
                    )
            continue

        failed_set = set(val.failed_item_ids)
        failed_items = tuple(it for it in chunk_items if it.item_id in failed_set)

        if len(chunk_items) > 1:
            if len(failed_items) == 1:
                work_stack.appendleft((failed_items, 1))
            else:
                mid = max(1, len(failed_items) // 2)
                work_stack.appendleft((failed_items[mid:], 1))
                work_stack.appendleft((failed_items[:mid], 1))
        else:
            if attempt < max_n1_attempts:
                work_stack.appendleft((chunk_items, attempt + 1))
            else:
                bad_id = chunk_items[0].item_id
                unresolved_fatal[bad_id] = MappingProxyType(
                    {
                        "item_id": bad_id,
                        "attempts": attempt,
                        "fault_codes": val.fault_codes,
                        "status": "FAIL_CLOSED_MAX_RETRIES",
                    }
                )

    expected_ids = {it.item_id for it in envelope.items}
    return BatchRecoveryResult(
        committed=MappingProxyType(committed),
        unresolved_fatal=MappingProxyType(unresolved_fatal),
        calls_made=calls_made,
        siblings_preserved=siblings_preserved,
        detected_faults=tuple(sorted(set(detected_faults))),
        recovered_all=(set(committed.keys()) == expected_ids and not unresolved_fatal),
    )
