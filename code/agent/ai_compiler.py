"""P3 Stage 3 AI Requirement Interpretation (`AI-01-Q` & `AI-01-L`) for UOCA-v3.2.

Enforces the strict AI-01 trust boundary: NEVER inspects or passes ad creative
copy, call-to-action strings, media paths, or experiment comparison tables into
`AI-01` prompts. Preserves deterministic `locked_facts`, deduplicates exact
reusable surfaces, batches via H8 (`N <= 8` in `uoca-v3.2`, `N = 1` in `uoca-v3.1`),
rejects contradictions and invalid entity IDs, and fails closed on mock or
failed AI responses.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal

from agent.batching import (
    BatchingPolicy,
    execute_bounded_batch_recovery,
    partition_micro_batches,
)
from agent.compiler import (
    TRUE_NEGATION_OR_EXCEPTION_RE,
    LimitReasonClassification,
    _build_creative_rule,
    _is_creative_text,
    classify_ad_limit_reason,
)
from agent.evidence import resolve_active_ad_limit
from agent.ingestion import RawDatasetSnapshot
from agent.llm_client import LLMClient, LLMRequest
from agent.models import (
    BatchItem,
    CaseConstraintSet,
    CreativeComplianceRule,
    LockedFact,
    MarketingRequest,
    UnresolvedCondition,
    WorkloadId,
)
from agent.prompts import PromptSpec, load_prompt

_AD_ID_RE = re.compile(r"\b(ad_\d+)\b", re.IGNORECASE)
_SCOPE_ID_RE = re.compile(r"\b(scope_\d+)\b", re.IGNORECASE)
_ADVISORY_CREATIVE_PROPOSAL_RE = re.compile(
    r"(?:"
    r"\bpropose\s+(?:a|an|one)\s+(?:[\w-]+\s+){0,5}test\b"
    r"|\bopening[- ]shot\s+test\b"
    r"|\bnew\s+(?:still[- ]image|video|carousel)?\s*ad\b"
    r"|\bbrief\s+for\b"
    r"|\bfollow[- ]up\s+test\b"
    r"|\bborrow\b.{0,40}?\b(?:angle|idea|detail|positioning|theme)\b"
    r"|\bcreative\s+brief\b"
    r")",
    re.IGNORECASE,
)
_MANDATORY_CLEARANCE_WORDING_RE = re.compile(
    r"(?:"
    r"\bmust\b"
    r"|\brequire(?:s|d)?\b"
    r"|\baccepts?\b"
    r"|\bsigned[- ]off\b"
    r"|\bclearance\b"
    r"|\bcannot\b"
    r"|\bforbid(?:s|den)?\b"
    r"|\bonly\b"
    r"|\bno\s+crop\b"
    r"|\bno\s+other\b"
    r"|\bdisqualif\w*\b"
    r"|\bnot\s+allowed\b"
    r"|\bexcluded?\b"
    r")",
    re.IGNORECASE,
)
_NUM_STR_RE = re.compile(r"(?<![A-Za-z0-9_])\$?-?\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9_])")
_LOCKED_PARAM_KEYS: tuple[str, ...] = (
    "min_confirmed_outcomes",
    "budget_usd",
    "secondary_limit_pct",
    "zero_misroutes_required",
    "shared_cap_usd",
    "max_spend_usd",
    "block_size_usd",
    "contribution_usd",
)


@dataclass(frozen=True)
class AICompilationWorkloadPlan:
    """Automatically derived workload counts for `AI-01-Q` and `AI-01-L`."""

    unique_q_items: int
    q_batches: int
    unique_l_items: int
    l_batches: int


@dataclass(frozen=True)
class AICompilationBatchResult:
    """Result of bounded `AI-01-Q` and `AI-01-L` compilation across cases."""

    constraints_by_case: MappingProxyType[str, CaseConstraintSet]
    workload_plan: AICompilationWorkloadPlan
    unresolved_items: tuple[str, ...]
    notes_by_case: MappingProxyType[str, tuple[str, ...]] = MappingProxyType({})


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    return str(obj)


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), default=_json_default, ensure_ascii=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _locked_facts_sha256(locked_facts: Sequence[LockedFact]) -> str:
    payload = [lf.model_dump(mode="json") for lf in locked_facts]
    return _sha256_canonical(payload)


def _extract_entity_tokens(text: str) -> set[str]:
    ads = {m.group(1).lower() for m in _AD_ID_RE.finditer(text)}
    scopes = {m.group(1).lower() for m in _SCOPE_ID_RE.finditer(text)}
    return ads | scopes


def _extract_number_strings(text: str) -> set[str]:
    cleaned = re.sub(r"\b(?:case|ad|scope|delivery|ad-limit)_\d+\b", " ", text, flags=re.I)
    out: set[str] = set()
    for m in _NUM_STR_RE.finditer(cleaned):
        raw = m.group(0).lstrip("$").rstrip("%").replace(",", "")
        if raw and len(raw) >= 2:
            out.add(raw)
    return out


def _effective_ai01_policy(
    policy: BatchingPolicy, mode: Literal["uoca-v3.2", "uoca-v3.1", "offline-baseline"]
) -> BatchingPolicy:
    if mode == "uoca-v3.1":
        return dataclasses.replace(policy, ai01_q_max=1, ai01_l_max=1)
    return policy


def _build_question_locked_params(
    request: MarketingRequest, cons: CaseConstraintSet
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "budget_usd": str(request.budget_usd),
        "secondary_limit_pct": str(request.secondary_limit_pct),
    }
    if cons.min_confirmed_outcomes is not None:
        params["min_confirmed_outcomes"] = cons.min_confirmed_outcomes
    if cons.zero_misroutes_required:
        params["zero_misroutes_required"] = True
    if TRUE_NEGATION_OR_EXCEPTION_RE.search(request.question):
        params["required_negation_preserved"] = True
    return params


def _build_limit_locked_params(lim: Mapping[str, Any], reason: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if lim.get("max_spend_usd") is not None:
        params["max_spend_usd"] = str(Decimal(str(lim["max_spend_usd"])))
    if TRUE_NEGATION_OR_EXCEPTION_RE.search(reason):
        params["required_negation_preserved"] = True
    return params


def _collect_case_entities(
    requests: Sequence[MarketingRequest],
    snapshot: RawDatasetSnapshot,
    det_constraints_by_case: Mapping[str, CaseConstraintSet],
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, list[dict[str, Any]]]]:
    scopes_by_case: dict[str, set[str]] = defaultdict(set)
    scope_to_case: dict[str, str] = {}
    for sc in snapshot.case_scopes:
        cid = sc.get("case_id")
        if cid:
            sid = str(sc["scope_id"])
            scopes_by_case[str(cid)].add(sid)
            scope_to_case[sid] = str(cid)

    ads_by_case: dict[str, set[str]] = defaultdict(set)
    for d in snapshot.delivery_report:
        cid = scope_to_case.get(str(d["scope_id"]))
        if cid:
            ads_by_case[cid].add(str(d["ad_id"]))

    lims_by_csa: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for lim in snapshot.ad_limits:
        cid = scope_to_case.get(str(lim["scope_id"]))
        if cid:
            ads_by_case[cid].add(str(lim["ad_id"]))
            lims_by_csa[(cid, str(lim["scope_id"]), str(lim["ad_id"]))].append(dict(lim))

    # Include campaign-level ad_ids only when deliveries/limits had zero ads for the case
    ads_by_campaign: dict[str, set[str]] = defaultdict(set)
    for ad_row in snapshot.ads:
        ads_by_campaign[str(ad_row["campaign_id"])].add(str(ad_row["ad_id"]))

    req_by_case = {r.case_id: r for r in requests}
    active_lims_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (cid, _sid, _aid), rows in sorted(lims_by_csa.items()):
        req = req_by_case.get(cid)
        if req is None:
            continue
        chosen, _ = resolve_active_ad_limit(rows, req.as_of)
        if chosen is not None:
            active_lims_by_case[cid].append(dict(chosen))

    for req in requests:
        cid = req.case_id
        if not ads_by_case[cid]:
            ads_by_case[cid].update(ads_by_campaign.get(req.campaign_id, set()))
        cons = det_constraints_by_case.get(cid)
        if cons is not None:
            for lf in cons.locked_facts:
                ads_by_case[cid].update(lf.ad_ids)
                scopes_by_case[cid].update(lf.scope_ids)

    return scopes_by_case, ads_by_case, active_lims_by_case


def _execute_ai01_batches(
    items: Sequence[BatchItem],
    workload_id: WorkloadId,
    policy: BatchingPolicy,
    client: LLMClient,
    prompt_spec: PromptSpec,
    cache_keys_by_item: Mapping[str, str],
) -> tuple[dict[str, dict[str, Any]], dict[str, bool], set[str], int]:
    envelopes = partition_micro_batches(
        items,
        workload_id,
        policy,
        system_prompt_tokens=max(1, len(prompt_spec.content) // 4),
    )
    committed_outputs: dict[str, dict[str, Any]] = {}
    item_is_mock: dict[str, bool] = {}
    failed_items: set[str] = set()

    for env in envelopes:

        def _exec_chunk(sub_env: Any) -> Mapping[str, Any]:
            item_payloads = [dict(it.payload) for it in sub_env.items]
            surface_keys = [cache_keys_by_item[it.item_id] for it in sub_env.items]
            user_prompt = json.dumps(
                {"workload": workload_id.value, "items": item_payloads},
                sort_keys=True,
                default=_json_default,
                ensure_ascii=False,
            )
            llm_req = LLMRequest(
                workload_id=workload_id,
                case_id=sub_env.batch_id,
                system_prompt=prompt_spec.content,
                user_prompt=user_prompt,
                prompt_version=prompt_spec.version_tag,
                prompt_sha256=prompt_spec.sha256,
                batch_size=len(sub_env.items),
                max_tokens=sub_env.max_output_tokens,
                temperature=0.0,
                cache_key_extra={
                    "versioned_key": f"v3.2|ai01|{workload_id.value}|"
                    + _sha256_canonical(surface_keys)
                },
            )
            resp = client.complete(llm_req)
            for it in sub_env.items:
                item_is_mock[it.item_id] = resp.is_mock
            if resp.finish_reason == "length" and "finish_reason" not in resp.parsed_json:
                return {"finish_reason": "length", **resp.parsed_json}
            return resp.parsed_json

        rec = execute_bounded_batch_recovery(
            env, _exec_chunk, max_n1_attempts=policy.max_n1_attempts
        )
        for iid, res_item in rec.committed.items():
            if res_item.output is not None:
                committed_outputs[iid] = dict(res_item.output)
        failed_items.update(rec.unresolved_fatal.keys())

    return committed_outputs, item_is_mock, failed_items, len(envelopes)


def _check_contradictions_and_entities(
    output: Mapping[str, Any],
    det_cons: CaseConstraintSet,
    expected_params: Mapping[str, Any],
    valid_ad_ids: set[str],
    valid_scope_ids: set[str],
    *,
    ignored_header_entities: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    out_lp = output.get("locked_params")
    if isinstance(out_lp, Mapping):
        for key in _LOCKED_PARAM_KEYS:
            if key in expected_params and key in out_lp:
                exp_v = expected_params[key]
                act_v = out_lp[key]
                if isinstance(exp_v, bool) or isinstance(act_v, bool):
                    if bool(act_v) is not bool(exp_v):
                        errors.append(f"locked_param_contradiction:{key}")
                else:
                    try:
                        if Decimal(str(act_v)) != Decimal(str(exp_v)):
                            errors.append(f"locked_param_contradiction:{key}")
                    except Exception:
                        errors.append(f"locked_param_contradiction:{key}")

    if det_cons.min_confirmed_outcomes is not None and isinstance(out_lp, Mapping):
        if "min_confirmed_outcomes" in out_lp:
            try:
                if int(out_lp["min_confirmed_outcomes"]) != det_cons.min_confirmed_outcomes:
                    errors.append("contradicts_min_confirmed_outcomes")
            except Exception:
                errors.append("contradicts_min_confirmed_outcomes")

    # Check if AI altered numeric values inside deterministic locked_facts
    det_excerpts = {lf.raw_excerpt for lf in det_cons.locked_facts}
    if det_cons.min_confirmed_outcomes is not None:
        raw_out_facts = output.get("locked_facts")
        if isinstance(raw_out_facts, Sequence) and not isinstance(raw_out_facts, str):
            for entry in raw_out_facts:
                text = str(entry)
                if "confirmed outcomes" in text.lower() and text not in det_excerpts:
                    nums = _extract_number_strings(text)
                    if nums and str(det_cons.min_confirmed_outcomes) not in nums:
                        errors.append("contradicts_locked_fact_min_outcomes")

    if expected_params.get("required_negation_preserved") is True:
        if output.get("negation_or_exception_preserved") is not True:
            errors.append("negation_or_exception_dropped")

    # Entity ID validation (ad_id / scope_id must belong to case)
    ignored = ignored_header_entities or set()
    scan_fields: list[Any] = [
        output.get("original_requirements"),
        output.get("negations"),
        output.get("exceptions"),
        output.get("scope_constraints"),
        output.get("compound_requirements"),
        output.get("predicate_requirements"),
        output.get("creative_compliance_rules"),
    ]
    if not ignored:
        scan_fields.extend(
            [output.get("ad_id"), output.get("scope_id"), output.get("target_ad_ids")]
        )

    blob = json.dumps(scan_fields, default=str, ensure_ascii=False)
    found_ads = {m.group(1).lower() for m in _AD_ID_RE.finditer(blob)}
    found_scopes = {m.group(1).lower() for m in _SCOPE_ID_RE.finditer(blob)}
    valid_ads_low = {a.lower() for a in valid_ad_ids}
    valid_scopes_low = {s.lower() for s in valid_scope_ids}

    for ad_tok in sorted(found_ads):
        if ad_tok not in valid_ads_low:
            errors.append(f"invalid_ad_id:{ad_tok}")
    for sc_tok in sorted(found_scopes):
        if sc_tok not in valid_scopes_low:
            errors.append(f"invalid_scope_id:{sc_tok}")

    return errors


def _is_advisory_question_rule(
    text: str, source_surface: Literal["question", "ad_limit_reason"]
) -> bool:
    """Return True when a question-surface rule is purely an advisory brief/test proposal."""
    if source_surface != "question":
        return False
    return bool(_ADVISORY_CREATIVE_PROPOSAL_RE.search(text)) and not bool(
        _MANDATORY_CLEARANCE_WORDING_RE.search(text)
    )


def _parse_ai_creative_rules(
    output: Mapping[str, Any],
    *,
    source_surface: Literal["question", "ad_limit_reason"],
    default_target_ad_ids: tuple[str, ...] | None = None,
) -> list[CreativeComplianceRule]:
    parsed: list[CreativeComplianceRule] = []
    raw_rules = output.get("creative_compliance_rules")
    if isinstance(raw_rules, Sequence) and not isinstance(raw_rules, (str, bytes)):
        for entry in raw_rules:
            if isinstance(entry, Mapping) and entry.get("requirement_text"):
                req_text = str(entry["requirement_text"]).strip()
                if not req_text or _is_advisory_question_rule(req_text, source_surface):
                    continue
                raw_targets = entry.get("target_ad_ids")
                targets = (
                    tuple(str(t) for t in raw_targets)
                    if isinstance(raw_targets, Sequence) and not isinstance(raw_targets, str)
                    else default_target_ad_ids
                )
                parsed.append(
                    CreativeComplianceRule(
                        target_ad_ids=targets,
                        requirement_text=req_text,
                        required_media_count=entry.get("required_media_count"),
                        required_cta=entry.get("required_cta"),
                        forbidden_cta=(
                            tuple(str(c) for c in entry["forbidden_cta"])
                            if entry.get("forbidden_cta")
                            else None
                        ),
                        required_language=entry.get("required_language"),
                        requires_margin_strips=bool(entry.get("requires_margin_strips", False)),
                        allows_crop=bool(entry.get("allows_crop", False)),
                        forbids_crop_full_lock=bool(entry.get("forbids_crop_full_lock", False)),
                        source_surface=source_surface,
                    )
                )
            elif isinstance(entry, str) and entry.strip():
                req_text = entry.strip()
                if _is_advisory_question_rule(req_text, source_surface):
                    continue
                parsed.append(
                    _build_creative_rule(
                        req_text,
                        source_surface=source_surface,
                        target_ad_ids=default_target_ad_ids,
                    )
                )

    pred_reqs = output.get("predicate_requirements")
    if isinstance(pred_reqs, Sequence) and not isinstance(pred_reqs, (str, bytes)):
        for p_entry in pred_reqs:
            if isinstance(p_entry, str) and p_entry.strip():
                p_clean = p_entry.strip()
                if source_surface == "ad_limit_reason" and not _is_creative_text(p_clean):
                    continue
                if _is_advisory_question_rule(p_clean, source_surface):
                    continue
                parsed.append(
                    _build_creative_rule(
                        p_clean,
                        source_surface=source_surface,
                        target_ad_ids=default_target_ad_ids,
                    )
                )
    return parsed


def compile_requirements_with_ai(
    requests: Sequence[MarketingRequest],
    snapshot: RawDatasetSnapshot,
    *,
    det_constraints_by_case: Mapping[str, CaseConstraintSet],
    client: LLMClient | None,
    policy: BatchingPolicy,
    mode: Literal["uoca-v3.2", "uoca-v3.1", "offline-baseline"],
    prompts: Mapping[WorkloadId, PromptSpec] | None = None,
) -> AICompilationBatchResult:
    """Run Stage 3 bounded `AI-01-Q` / `AI-01-L` interpretation with strict guards."""
    if mode == "offline-baseline" or client is None:
        offline_unresolved = tuple(
            sorted(
                req.case_id
                for req in requests
                if any(
                    u.requires_workload in (WorkloadId.AI_01_Q, WorkloadId.AI_01_L)
                    for u in det_constraints_by_case[req.case_id].unresolved_conditions
                )
            )
        )
        return AICompilationBatchResult(
            constraints_by_case=MappingProxyType(dict(det_constraints_by_case)),
            workload_plan=AICompilationWorkloadPlan(
                unique_q_items=0, q_batches=0, unique_l_items=0, l_batches=0
            ),
            unresolved_items=offline_unresolved,
        )

    eff_policy = _effective_ai01_policy(policy, mode)
    prompt_q = (
        prompts[WorkloadId.AI_01_Q]
        if prompts and WorkloadId.AI_01_Q in prompts
        else load_prompt(WorkloadId.AI_01_Q)
    )
    prompt_l = (
        prompts[WorkloadId.AI_01_L]
        if prompts and WorkloadId.AI_01_L in prompts
        else load_prompt(WorkloadId.AI_01_L)
    )

    scopes_by_case, ads_by_case, active_lims_by_case = _collect_case_entities(
        requests, snapshot, det_constraints_by_case
    )

    # 1. Deduplicate ALL exact reusable AI-01-Q surfaces (Zero-Skip: never skip scored questions)
    q_groups: dict[tuple[str, str, str, str, str, str, str, str], list[MarketingRequest]] = (
        defaultdict(list)
    )
    case_q_key: dict[str, tuple[str, str, str, str, str, str, str, str]] = {}
    for req in requests:
        cons = det_constraints_by_case[req.case_id]
        lf_sha = _locked_facts_sha256(cons.locked_facts)
        q_key = (
            req.question,
            req.as_of.isoformat(),
            req.objective.value,
            req.secondary_metric,
            req.secondary_operator.value,
            str(req.secondary_limit_pct),
            str(req.budget_usd),
            lf_sha,
        )
        q_groups[q_key].append(req)
        case_q_key[req.case_id] = q_key

    q_items: list[BatchItem] = []
    q_key_to_iid: dict[tuple[str, str, str, str, str, str, str, str], str] = {}
    q_iid_to_cache: dict[str, str] = {}
    q_iid_to_params: dict[str, dict[str, Any]] = {}

    for q_key in sorted(q_groups.keys()):
        group_reqs = q_groups[q_key]
        rep_req = group_reqs[0]
        rep_cons = det_constraints_by_case[rep_req.case_id]
        digest = _sha256_canonical(q_key)
        iid = f"ai01q_{digest[:12]}"
        q_key_to_iid[q_key] = iid
        q_iid_to_cache[iid] = f"v3.2|ai01|q|{digest}"

        locked_params = _build_question_locked_params(rep_req, rep_cons)
        q_iid_to_params[iid] = locked_params
        fact_texts = [lf.raw_excerpt for lf in rep_cons.locked_facts]
        own_entities = _extract_entity_tokens(rep_req.question + " " + " ".join(fact_texts))
        own_numbers = _extract_number_strings(
            rep_req.question
            + " "
            + " ".join(fact_texts)
            + f" {rep_req.budget_usd} {rep_req.secondary_limit_pct}"
        )
        payload = {
            "item_id": iid,
            "campaign_id": sorted({r.campaign_id for r in group_reqs})[0],
            "question": rep_req.question,
            "as_of": rep_req.as_of.isoformat(),
            "objective": rep_req.objective.value,
            "secondary_metric": rep_req.secondary_metric,
            "secondary_operator": rep_req.secondary_operator.value,
            "secondary_limit_pct": str(rep_req.secondary_limit_pct),
            "locked_facts": fact_texts,
            "locked_params": locked_params,
        }
        q_items.append(
            BatchItem(
                item_id=iid,
                workload_id=WorkloadId.AI_01_Q,
                campaign_ids=frozenset(r.campaign_id for r in group_reqs),
                mirror_keys=frozenset({f"q_{digest[:16]}"}),
                own_entities=frozenset(own_entities),
                own_numbers=frozenset(own_numbers),
                locked_params=locked_params,
                payload=payload,
                est_input_tokens=max(40, len(json.dumps(payload)) // 4),
                est_output_tokens=320,
            )
        )

    # 2. Deduplicate exact residual AI-01-L surfaces strictly on RESIDUAL_SEMANTIC_AI
    l_groups: dict[tuple[str, str], list[tuple[MarketingRequest, dict[str, Any]]]] = defaultdict(
        list
    )
    for req in requests:
        for lim in active_lims_by_case.get(req.case_id, ()):
            reason = str(lim.get("reason") or "").strip()
            if not reason:
                continue
            if classify_ad_limit_reason(reason) == LimitReasonClassification.RESIDUAL_SEMANTIC_AI:
                cap_key = (
                    str(Decimal(str(lim["max_spend_usd"])))
                    if lim.get("max_spend_usd") is not None
                    else ""
                )
                l_groups[(reason, cap_key)].append((req, lim))

    l_items: list[BatchItem] = []
    l_reason_to_iid: dict[tuple[str, str], str] = {}
    l_iid_to_cache: dict[str, str] = {}
    l_iid_to_params: dict[str, dict[str, Any]] = {}
    l_iid_to_rep_header: dict[str, set[str]] = {}

    for l_key in sorted(l_groups.keys()):
        reason, cap_key = l_key
        entries = l_groups[l_key]
        rep_req, rep_lim = entries[0]
        digest = _sha256_canonical(list(l_key))
        iid = f"ai01l_{digest[:12]}"
        l_reason_to_iid[l_key] = iid
        l_iid_to_cache[iid] = f"v3.2|ai01|l|{digest}"

        locked_params = _build_limit_locked_params(rep_lim, reason)
        l_iid_to_params[iid] = locked_params
        rep_scope = str(rep_lim.get("scope_id") or "")
        rep_ad = str(rep_lim.get("ad_id") or "")
        l_iid_to_rep_header[iid] = {e.lower() for e in (rep_scope, rep_ad) if e}

        own_entities = _extract_entity_tokens(f"{reason} {rep_scope} {rep_ad}")
        own_numbers = _extract_number_strings(f"{reason} {rep_lim.get('max_spend_usd') or ''}")
        payload = {
            "item_id": iid,
            "campaign_id": sorted({r.campaign_id for r, _ in entries})[0],
            "limit_id": str(rep_lim.get("limit_id") or ""),
            "scope_id": rep_scope,
            "ad_id": rep_ad,
            "max_spend_usd": rep_lim.get("max_spend_usd"),
            "reason": reason,
            "locked_facts": [reason],
            "locked_params": locked_params,
        }
        l_items.append(
            BatchItem(
                item_id=iid,
                workload_id=WorkloadId.AI_01_L,
                campaign_ids=frozenset(r.campaign_id for r, _ in entries),
                mirror_keys=frozenset({f"l_{digest[:16]}"}),
                own_entities=frozenset(own_entities),
                own_numbers=frozenset(own_numbers),
                locked_params=locked_params,
                payload=payload,
                est_input_tokens=max(40, len(json.dumps(payload)) // 4),
                est_output_tokens=280,
            )
        )

    # 3. Execute AI-01-Q and AI-01-L micro-batches
    q_outputs, q_mock, q_failed, q_batch_count = _execute_ai01_batches(
        q_items, WorkloadId.AI_01_Q, eff_policy, client, prompt_q, q_iid_to_cache
    )
    l_outputs, l_mock, l_failed, l_batch_count = _execute_ai01_batches(
        l_items, WorkloadId.AI_01_L, eff_policy, client, prompt_l, l_iid_to_cache
    )

    # 4. Validate & merge per case without ever overwriting deterministic locked_facts
    merged_by_case: dict[str, CaseConstraintSet] = dict(det_constraints_by_case)
    notes_by_case: dict[str, tuple[str, ...]] = {}
    unresolved_cases: list[str] = []

    for req in requests:
        cid = req.case_id
        det_cons = det_constraints_by_case[cid]
        valid_ads = ads_by_case.get(cid, set())
        valid_scopes = scopes_by_case.get(cid, set())

        new_rules = list(det_cons.creative_compliance_rules)
        seen_rule_keys = {(r.target_ad_ids, r.requirement_text.strip()) for r in new_rules}
        peer_flag = det_cons.peer_creative_idea_requested
        video_flag = det_cons.video_edit_requested
        brief_flag = det_cons.new_creative_brief_requested
        qual_flag = det_cons.has_untemplated_qualitative_subquestion

        # Preserve non-AI-01 unresolved conditions (e.g. stage_3_media)
        retained_unresolved = [
            u
            for u in det_cons.unresolved_conditions
            if u.requires_workload not in (WorkloadId.AI_01_Q, WorkloadId.AI_01_L)
        ]
        case_unresolved_reasons: list[str] = []
        case_notes: list[str] = []
        case_had_mock = False
        case_had_ai = False

        # Process AI-01-Q for this case
        if cid in case_q_key:
            case_had_ai = True
            iid_q = q_key_to_iid[case_q_key[cid]]
            if iid_q in q_failed or iid_q not in q_outputs:
                case_unresolved_reasons.append(f"AI-01-Q failed closed ({iid_q})")
            else:
                if q_mock.get(iid_q, True):
                    case_had_mock = True
                out_q = q_outputs[iid_q]
                errs_q = _check_contradictions_and_entities(
                    out_q, det_cons, q_iid_to_params[iid_q], valid_ads, valid_scopes
                )
                if errs_q:
                    case_unresolved_reasons.append(
                        f"AI-01-Q validation failed ({', '.join(errs_q)})"
                    )
                else:
                    for rule in _parse_ai_creative_rules(out_q, source_surface="question"):
                        rkey = (rule.target_ad_ids, rule.requirement_text.strip())
                        if rkey not in seen_rule_keys:
                            seen_rule_keys.add(rkey)
                            new_rules.append(rule)
                            if not any(u.stage == "stage_3_media" for u in retained_unresolved):
                                retained_unresolved.append(
                                    UnresolvedCondition(
                                        condition_id=f"{cid}_ai01_stage3_media",
                                        reason=rule.requirement_text,
                                        stage="stage_3_media",
                                        blocking=True,
                                        source_surface="question",
                                        requires_workload=WorkloadId.AI_02A,
                                    )
                                )
                    peer_flag = peer_flag or bool(out_q.get("peer_creative_idea_requested"))
                    video_flag = video_flag or bool(out_q.get("video_edit_requested"))
                    brief_flag = brief_flag or bool(out_q.get("new_creative_brief_requested"))
                    qual_flag = qual_flag or bool(
                        out_q.get("has_untemplated_qualitative_subquestion")
                    )
                    for amb in out_q.get("unresolved_ambiguities") or ():
                        if str(amb).strip():
                            case_unresolved_reasons.append(f"AI-01-Q ambiguity: {amb}")
                    for k_note in (
                        "original_requirements",
                        "compound_requirements",
                        "negations",
                        "exceptions",
                        "scope_constraints",
                    ):
                        for n_item in out_q.get(k_note) or ():
                            if str(n_item).strip():
                                case_notes.append(f"{k_note}: {n_item}")

        # Process AI-01-L for this case
        for lim in active_lims_by_case.get(cid, ()):
            reason = str(lim.get("reason") or "").strip()
            cap_key = (
                str(Decimal(str(lim["max_spend_usd"])))
                if lim.get("max_spend_usd") is not None
                else ""
            )
            l_key = (reason, cap_key)
            if l_key not in l_reason_to_iid:
                continue
            case_had_ai = True
            iid_l = l_reason_to_iid[l_key]
            if iid_l in l_failed or iid_l not in l_outputs:
                case_unresolved_reasons.append(f"AI-01-L failed closed ({iid_l})")
                continue
            if l_mock.get(iid_l, True):
                case_had_mock = True
            out_l = l_outputs[iid_l]
            errs_l = _check_contradictions_and_entities(
                out_l,
                det_cons,
                l_iid_to_params[iid_l],
                valid_ads,
                valid_scopes,
                ignored_header_entities=l_iid_to_rep_header[iid_l],
            )
            if errs_l:
                case_unresolved_reasons.append(f"AI-01-L validation failed ({', '.join(errs_l)})")
                continue

            lim_ad = str(lim.get("ad_id") or "")
            targets = (lim_ad,) if lim_ad else None
            for rule in _parse_ai_creative_rules(
                out_l, source_surface="ad_limit_reason", default_target_ad_ids=targets
            ):
                rkey = (rule.target_ad_ids, rule.requirement_text.strip())
                if rkey not in seen_rule_keys:
                    seen_rule_keys.add(rkey)
                    new_rules.append(rule)
            for k_note in (
                "original_requirements",
                "predicate_requirements",
                "negations",
                "exceptions",
                "scope_constraints",
            ):
                for n_item in out_l.get(k_note) or ():
                    if str(n_item).strip():
                        case_notes.append(f"{k_note}: {n_item}")

        if case_unresolved_reasons:
            retained_unresolved.append(
                UnresolvedCondition(
                    condition_id=f"{cid}_stage2_ai01_unresolved",
                    reason="; ".join(dict.fromkeys(case_unresolved_reasons)),
                    stage="stage_2_compiler",
                    blocking=True,
                    source_surface="question",
                    requires_workload=WorkloadId.AI_01_Q,
                )
            )
            unresolved_cases.append(cid)
        elif case_had_ai and case_had_mock:
            retained_unresolved.append(
                UnresolvedCondition(
                    condition_id=f"{cid}_stage2_ai01_mock_pending",
                    reason="Mock AI-01 response — live semantic verification pending (U-004)",
                    stage="stage_2_compiler",
                    blocking=True,
                    source_surface="question",
                    requires_workload=WorkloadId.AI_01_Q,
                )
            )
            unresolved_cases.append(cid)

        # Deduplicate unresolved_conditions preserving deterministic order
        seen_uids: set[str] = set()
        dedup_unresolved: list[UnresolvedCondition] = []
        for u in retained_unresolved:
            if u.condition_id not in seen_uids:
                seen_uids.add(u.condition_id)
                dedup_unresolved.append(u)

        merged_by_case[cid] = det_cons.model_copy(
            update={
                "locked_facts": det_cons.locked_facts,
                "creative_compliance_rules": tuple(new_rules),
                "unresolved_conditions": tuple(dedup_unresolved),
                "peer_creative_idea_requested": peer_flag,
                "video_edit_requested": video_flag,
                "new_creative_brief_requested": brief_flag,
                "has_untemplated_qualitative_subquestion": qual_flag,
            }
        )
        if case_notes:
            notes_by_case[cid] = tuple(dict.fromkeys(case_notes))

    plan = AICompilationWorkloadPlan(
        unique_q_items=len(q_items),
        q_batches=q_batch_count,
        unique_l_items=len(l_items),
        l_batches=l_batch_count,
    )
    return AICompilationBatchResult(
        constraints_by_case=MappingProxyType(merged_by_case),
        workload_plan=plan,
        unresolved_items=tuple(sorted(set(unresolved_cases))),
        notes_by_case=MappingProxyType(notes_by_case),
    )
