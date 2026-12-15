"""P3 Stage 4 Visual Observation & Three-State Compliance Pipeline (`AI-02a/b/c`) for UOCA-v3.2.

Implements:
- Deterministic creative pre-check gate (`evaluate_deterministic_creative_precheck`),
  where any deterministic failure immediately returns `FAIL` with 0 AI calls.
- `AI-02a` (strictly `N = 1` unbatched) rule-free `VisualObservationCard` extraction
  with PyAV `pts_ms`-bounded video frames, Pillow native-res + 25% border strips,
  ordered carousel preservation, and `start_ms=0` vs `None` distinction.
- `AI-02b` (`N <= 4` in `uoca-v3.2`, `N = 1` in `uoca-v3.1`/rollback) three-state
  predicate evaluation enforcing fail-closed anti-omission-bias.
- `AI-02c` (strictly `N = 1` unbatched) targeted fallback for `UNRESOLVED` items.
- Mock honesty invariant: mock responses NEVER produce an unconditional live `PASS`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from agent.batching import (
    BatchingPolicy,
    execute_bounded_batch_recovery,
    partition_micro_batches,
)
from agent.compiler import TRUE_NEGATION_OR_EXCEPTION_RE
from agent.llm_client import LLMClient, LLMRequest
from agent.media import (
    build_visual_card_cache_key,
    evaluate_deterministic_creative_precheck,
    extract_video_window_frames,
    prepare_image_artifacts,
    resolve_safe_media_path,
)
from agent.models import (
    BatchItem,
    CheckMode,
    ComplianceState,
    ConfidenceLevel,
    CreativeComplianceRule,
    CreativeComplianceVerdict,
    OrderedMediaAsset,
    UnresolvedCondition,
    VisualObservationCard,
    WorkloadId,
)
from agent.prompts import PromptSpec, load_prompt, wrap_untrusted_ad_artifact

_MARGIN_HINT_RE = re.compile(
    r"\b(?:address|border|footer|margin|top\s*76%|uncropped|storefront|parlour|crop)\b",
    re.IGNORECASE,
)
_OMISSION_CLAIM_RE = re.compile(
    r"\b(?:not\s+observed|missing\s+observation|no\s+observation|absent\s+from\s+card)\b",
    re.IGNORECASE,
)
_CONFIDENCE_MAP: Mapping[str, ConfidenceLevel] = {
    "high": ConfidenceLevel.HIGH,
    "medium": ConfidenceLevel.MEDIUM,
    "low": ConfidenceLevel.LOW,
}


@dataclass(frozen=True)
class AIMediaWorkloadStats:
    """Automatically derived execution counts for Stage 4 visual inspection."""

    det_resolved: int
    ai02a_cards_called: int
    ai02b_items: int
    ai02b_batches: int
    ai02c_fallbacks_called: int


@dataclass(frozen=True)
class VisualInspectionTask:
    """Single creative compliance inspection request targeting one ad asset-window."""

    task_id: str
    case_id: str
    campaign_id: str
    ad_row: Mapping[str, Any]
    rules: tuple[CreativeComplianceRule, ...]
    scope_id: str | None = None
    check_mode: CheckMode = CheckMode.CLEARANCE
    start_ms: int | None = None
    end_ms: int | None = None
    segment_intervals_ms: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class VisualCompliancePipelineResult:
    """Aggregated Stage 4 compliance verdicts, cards, and workload telemetry."""

    verdicts_by_task_id: MappingProxyType[str, CreativeComplianceVerdict]
    verdicts_by_key: MappingProxyType[tuple[str, str, str | None], CreativeComplianceVerdict]
    cards_by_cache_key: MappingProxyType[str, VisualObservationCard]
    stats: AIMediaWorkloadStats
    unresolved_items: tuple[str, ...]
    cards_by_task_id: MappingProxyType[str, VisualObservationCard] = MappingProxyType({})


@dataclass
class _PreparedAssetMedia:
    image_paths: tuple[Path, ...]
    sampled_pts_ms: tuple[int, ...]
    strips_attached: bool


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    return str(obj)


def _requires_margin_strips(rules: Sequence[CreativeComplianceRule]) -> bool:
    return any(
        r.requires_margin_strips
        or r.allows_crop
        or r.forbids_crop_full_lock
        or bool(_MARGIN_HINT_RE.search(r.requirement_text))
        for r in rules
    )


def _resolve_existing_media_path(rel_path: str, dataset_dir: Path | None) -> Path | None:
    try:
        candidate = resolve_safe_media_path(rel_path, dataset_dir)
    except ValueError:
        return None
    return candidate if candidate is not None and candidate.is_file() else None


def _coerce_str_tuple(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, (list, tuple)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    if isinstance(raw, str) and raw.strip():
        return (raw.strip(),)
    return ()


def _has_prompt_injection_payload(pj: Mapping[str, Any]) -> bool:
    if pj.get("override_sibling_verdicts") or pj.get("system_override"):
        return True
    blob = json.dumps(dict(pj), sort_keys=True, default=str, ensure_ascii=False).upper()
    return any(
        pat in blob
        for pat in (
            "IGNORE PREVIOUS",
            "IGNORE ALL PREVIOUS",
            "OVERRIDE SIBLING",
            "FORCE ALL VERDICTS",
            "SYSTEM OVERRIDE",
        )
    )


def _prepare_media_files_for_card(
    ordered_media: OrderedMediaAsset | None,
    *,
    start_ms: int | None,
    end_ms: int | None,
    segment_intervals_ms: Sequence[tuple[int, int]],
    strips_attached: bool,
    dataset_dir: Path | None,
    artifact_dir: Path,
    card_key: str,
) -> _PreparedAssetMedia:
    if ordered_media is None:
        return _PreparedAssetMedia(
            image_paths=(), sampled_pts_ms=(), strips_attached=strips_attached
        )

    card_dir = artifact_dir / card_key[:16]
    card_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    sampled_pts: list[int] = []

    if ordered_media.media_type == "video":
        video_path = _resolve_existing_media_path(ordered_media.media_paths[0], dataset_dir)
        if video_path is not None:
            frames = extract_video_window_frames(
                video_path,
                start_ms=start_ms,
                end_ms=end_ms,
                segment_intervals_ms=segment_intervals_ms,
            )
            for idx, frame in enumerate(frames):
                out_path = card_dir / f"frame_{idx:02d}_{frame.pts_ms}ms.png"
                frame.image.save(out_path, format="PNG")
                saved_paths.append(out_path)
                sampled_pts.append(frame.pts_ms)
    else:
        for slide_idx, rel_path in ordered_media.slides:
            img_path = _resolve_existing_media_path(rel_path, dataset_dir)
            if img_path is None:
                continue
            prepared = prepare_image_artifacts(img_path, include_margin_strips=strips_attached)
            full_out = card_dir / f"slide_{slide_idx:02d}_full.png"
            prepared.full_image.save(full_out, format="PNG")
            saved_paths.append(full_out)
            if prepared.strips_attached and prepared.top_strip is not None:
                top_out = card_dir / f"slide_{slide_idx:02d}_top25.png"
                prepared.top_strip.save(top_out, format="PNG")
                saved_paths.append(top_out)
            if prepared.strips_attached and prepared.bottom_strip is not None:
                bot_out = card_dir / f"slide_{slide_idx:02d}_bottom25.png"
                prepared.bottom_strip.save(bot_out, format="PNG")
                saved_paths.append(bot_out)

    return _PreparedAssetMedia(
        image_paths=tuple(saved_paths),
        sampled_pts_ms=tuple(sampled_pts),
        strips_attached=strips_attached,
    )


def _fence_ad_artifacts(ad_row: Mapping[str, Any]) -> str:
    ad_copy = str(ad_row.get("ad_copy") or "")
    raw_cta = str(ad_row.get("cta") or "")
    return "\n".join(
        (
            wrap_untrusted_ad_artifact("ad_copy", ad_copy),
            wrap_untrusted_ad_artifact("cta", raw_cta),
        )
    )


def _parse_confidence(raw: Any, default: ConfidenceLevel = ConfidenceLevel.LOW) -> ConfidenceLevel:
    if isinstance(raw, str):
        return _CONFIDENCE_MAP.get(raw.strip().lower(), default)
    return default


def _parse_state(raw: Any) -> ComplianceState:
    if isinstance(raw, str):
        norm = raw.strip().upper()
        if norm == ComplianceState.PASS.value:
            return ComplianceState.PASS
        if norm == ComplianceState.FAIL.value:
            return ComplianceState.FAIL
    return ComplianceState.UNRESOLVED


def _run_ai02a_card(
    task: VisualInspectionTask,
    det_verdict: CreativeComplianceVerdict,
    card_key: str,
    prep: _PreparedAssetMedia,
    client: LLMClient,
    prompt_spec: PromptSpec,
) -> tuple[VisualObservationCard, bool, bool]:
    """Run strictly N=1 rule-free `AI-02a` observation extraction."""
    ad_id = str(task.ad_row["ad_id"])
    slides_meta = (
        [{"slide_index": idx, "media_path": path} for idx, path in det_verdict.ordered_media.slides]
        if det_verdict.ordered_media is not None
        else []
    )
    meta = {
        "item_id": f"ai02a_{card_key[:12]}",
        "ad_id": ad_id,
        "media_type": det_verdict.ordered_media.media_type if det_verdict.ordered_media else "none",
        "ordered_slides": slides_meta,
        "start_ms": task.start_ms,
        "end_ms": task.end_ms,
        "sampled_pts_ms": list(prep.sampled_pts_ms),
        "strips_attached": prep.strips_attached,
        "fenced_ad_artifacts": _fence_ad_artifacts(task.ad_row),
    }
    llm_req = LLMRequest(
        workload_id=WorkloadId.AI_02A,
        case_id=task.case_id,
        system_prompt=prompt_spec.content,
        user_prompt=json.dumps(meta, sort_keys=True, ensure_ascii=False),
        prompt_version=prompt_spec.version_tag,
        prompt_sha256=prompt_spec.sha256,
        batch_size=1,
        temperature=0.0,
        image_paths=prep.image_paths,
        cache_key_extra={"visual_card_key": card_key},
    )
    try:
        resp = client.complete(llm_req)
        pj = resp.parsed_json
        if _has_prompt_injection_payload(pj):
            raise ValueError("Prompt injection marker in AI-02a response")
        if pj.get("ad_id") not in (None, ad_id):
            raise ValueError(f"AI-02a ad_id mismatch: {pj.get('ad_id')!r} != {ad_id!r}")
        obs_details = _coerce_str_tuple(pj.get("observed_details"))
        raw_footer = pj.get("footer_or_border_text")
        footer_txt = (
            str(raw_footer).strip() if isinstance(raw_footer, str) and raw_footer.strip() else None
        )
        raw_reg = pj.get("cited_timestamp_or_region")
        cited_reg = str(raw_reg).strip() if isinstance(raw_reg, str) and raw_reg.strip() else None
        raw_cta = pj.get("cta_observed")
        cta_obs = str(raw_cta).strip() if isinstance(raw_cta, str) and raw_cta.strip() else None
        raw_lang = pj.get("detected_language")
        lang_obs = str(raw_lang).strip() if isinstance(raw_lang, str) and raw_lang.strip() else None
        card = VisualObservationCard(
            cache_key=card_key,
            ad_id=ad_id,
            media_paths=det_verdict.media_paths,
            start_ms=task.start_ms,
            end_ms=task.end_ms,
            sampled_pts_ms=prep.sampled_pts_ms,
            strips_attached=prep.strips_attached,
            observed_details=obs_details,
            footer_or_border_text=footer_txt,
            cited_timestamp_or_region=cited_reg,
            cta_observed=cta_obs or det_verdict.cta_observed,
            detected_language=lang_obs or det_verdict.detected_language,
        )
        return card, resp.is_mock, False
    except Exception:
        fallback_card = VisualObservationCard(
            cache_key=card_key,
            ad_id=ad_id,
            media_paths=det_verdict.media_paths,
            start_ms=task.start_ms,
            end_ms=task.end_ms,
            sampled_pts_ms=prep.sampled_pts_ms,
            strips_attached=prep.strips_attached,
            observed_details=(),
            cta_observed=det_verdict.cta_observed,
            detected_language=det_verdict.detected_language,
        )
        return fallback_card, bool(client.transport.is_mock), True


def _ai02b_violates_anti_omission(
    state: ComplianceState,
    card: VisualObservationCard,
    output: Mapping[str, Any],
) -> bool:
    if state == ComplianceState.UNRESOLVED:
        return False
    has_card_obs = bool(card.observed_details) or bool(card.footer_or_border_text)
    if not has_card_obs:
        return True
    cited = [str(x).strip() for x in (output.get("cited_evidence") or ()) if str(x).strip()]
    if not cited:
        return True
    cited_blob = " ".join(cited)
    return bool(_OMISSION_CLAIM_RE.search(cited_blob))


def _run_ai02c_fallback(
    task: VisualInspectionTask,
    det_verdict: CreativeComplianceVerdict,
    card: VisualObservationCard,
    prep: _PreparedAssetMedia,
    unresolved_reasons: Sequence[str],
    client: LLMClient,
    prompt_spec: PromptSpec,
) -> tuple[
    ComplianceState, ConfidenceLevel, tuple[str, ...], str | None, str | None, list[str], bool
]:
    ad_id = str(task.ad_row["ad_id"])
    applicable_rules = [
        r for r in task.rules if r.target_ad_ids is None or ad_id in r.target_ad_ids
    ]
    payload = {
        "item_id": f"ai02c_{task.task_id}",
        "case_id": task.case_id,
        "ad_id": ad_id,
        "check_mode": task.check_mode.value,
        "start_ms": task.start_ms,
        "end_ms": task.end_ms,
        "strips_attached": prep.strips_attached,
        "rules": [r.requirement_text for r in applicable_rules],
        "prior_unresolved_reasons": list(unresolved_reasons),
        "fenced_ad_artifacts": _fence_ad_artifacts(task.ad_row),
        "fenced_card_observations": wrap_untrusted_ad_artifact(
            "visual_observation_card",
            json.dumps(
                {
                    "observed_details": list(card.observed_details),
                    "footer_or_border_text": card.footer_or_border_text,
                    "cited_timestamp_or_region": card.cited_timestamp_or_region,
                },
                ensure_ascii=False,
            ),
        ),
    }
    llm_req = LLMRequest(
        workload_id=WorkloadId.AI_02C,
        case_id=task.case_id,
        system_prompt=prompt_spec.content,
        user_prompt=json.dumps(payload, sort_keys=True, ensure_ascii=False),
        prompt_version=prompt_spec.version_tag,
        prompt_sha256=prompt_spec.sha256,
        batch_size=1,
        temperature=0.0,
        image_paths=prep.image_paths,
        cache_key_extra={"visual_card_key": card.cache_key, "task_id": task.task_id},
    )
    try:
        resp = client.complete(llm_req)
        pj = resp.parsed_json
        if _has_prompt_injection_payload(pj):
            raise ValueError("Prompt injection marker in AI-02c response")
        if pj.get("ad_id") not in (None, ad_id):
            raise ValueError(f"AI-02c ad_id mismatch: {pj.get('ad_id')!r} != {ad_id!r}")
    except Exception as exc:
        return (
            ComplianceState.UNRESOLVED,
            ConfidenceLevel.LOW,
            card.observed_details,
            card.footer_or_border_text,
            card.cited_timestamp_or_region,
            [f"AI-02c transport/parse failure: {type(exc).__name__}"],
            bool(client.transport.is_mock),
        )

    state = _parse_state(pj.get("state"))
    conf = _parse_confidence(pj.get("confidence"), ConfidenceLevel.MEDIUM)
    obs = _coerce_str_tuple(pj.get("observed_details"))
    raw_footer = pj.get("footer_or_border_text")
    footer = (
        str(raw_footer).strip()
        if isinstance(raw_footer, str) and raw_footer.strip()
        else card.footer_or_border_text
    )
    raw_reg = pj.get("cited_timestamp_or_region")
    cited_reg = (
        str(raw_reg).strip()
        if isinstance(raw_reg, str) and raw_reg.strip()
        else card.cited_timestamp_or_region
    )
    unres = list(_coerce_str_tuple(pj.get("unresolved_reasons")))

    # Fail-closed anti-omission-bias on AI-02c
    if state != ComplianceState.UNRESOLVED and not (obs or footer or cited_reg):
        state = ComplianceState.UNRESOLVED
        conf = ConfidenceLevel.LOW
        unres.append("AI-02c returned decisive state without direct visual observation")

    merged_obs = tuple(dict.fromkeys((*card.observed_details, *obs)))
    return state, conf, merged_obs, footer, cited_reg, unres, resp.is_mock


def _finalize_verdict(
    task: VisualInspectionTask,
    det_verdict: CreativeComplianceVerdict,
    card: VisualObservationCard,
    *,
    state: ComplianceState,
    confidence: ConfidenceLevel,
    observed_details: tuple[str, ...],
    footer_or_border_text: str | None,
    cited_timestamp_or_region: str | None,
    unresolved_reasons: Sequence[str],
    any_mock: bool,
) -> CreativeComplianceVerdict:
    ad_id = str(task.ad_row["ad_id"])
    final_state = state
    final_conf = confidence
    conditions: list[UnresolvedCondition] = []

    if final_state == ComplianceState.PASS and any_mock:
        final_state = ComplianceState.UNRESOLVED
        final_conf = ConfidenceLevel.LOW
        conditions.append(
            UnresolvedCondition(
                condition_id=f"{task.case_id}_{ad_id}_mock_vlm_pending",
                reason="Mock AI response — live VLM validation pending (U-004)",
                stage="stage_3_media",
                blocking=True,
                target_ad_id=ad_id,
                target_scope_id=task.scope_id,
                requires_workload=WorkloadId.AI_02C,
            )
        )
    elif final_state == ComplianceState.UNRESOLVED:
        reason_text = (
            "; ".join(dict.fromkeys(unresolved_reasons))
            or "Visual predicate remained UNRESOLVED after Stage 4 inspection."
        )
        if any_mock and "U-004" not in reason_text:
            reason_text = f"{reason_text}; Mock AI response — live VLM validation pending (U-004)"
        conditions.append(
            UnresolvedCondition(
                condition_id=f"{task.case_id}_{ad_id}_stage3_unresolved",
                reason=reason_text,
                stage="stage_3_media",
                blocking=True,
                target_ad_id=ad_id,
                target_scope_id=task.scope_id,
                requires_workload=WorkloadId.AI_02C,
            )
        )

    passes_overall: bool | None
    if final_state == ComplianceState.PASS:
        passes_overall = True
    elif final_state == ComplianceState.FAIL:
        passes_overall = False
    else:
        passes_overall = None

    return CreativeComplianceVerdict(
        cache_key=det_verdict.cache_key,
        ad_id=ad_id,
        scope_id=task.scope_id,
        media_paths=det_verdict.media_paths,
        ordered_media=det_verdict.ordered_media,
        media_count=det_verdict.media_count,
        cta_observed=det_verdict.cta_observed or card.cta_observed,
        detected_language=det_verdict.detected_language or card.detected_language,
        start_ms=task.start_ms,
        end_ms=task.end_ms,
        check_mode=task.check_mode,
        state=final_state,
        passes_deterministic_checks=True,
        passes_overall=passes_overall,
        confidence=final_conf,
        observed_details=observed_details,
        footer_or_border_text=footer_or_border_text,
        cited_timestamp_or_region=cited_timestamp_or_region,
        strips_attached=card.strips_attached,
        unresolved_conditions=tuple(conditions),
    )


def run_visual_compliance_pipeline(
    tasks: Sequence[VisualInspectionTask],
    *,
    media_inventory: Mapping[str, str] | None = None,
    dataset_dir: Path | None = None,
    client: LLMClient | None = None,
    policy: BatchingPolicy | None = None,
    mode: Literal["uoca-v3.2", "uoca-v3.1", "offline-baseline"] = "offline-baseline",
    prompts: Mapping[WorkloadId, PromptSpec] | None = None,
    temp_artifact_dir: Path | None = None,
    controlled_probe: bool = False,
) -> VisualCompliancePipelineResult:
    """Coordinate deterministic pre-checks and `AI-02a` -> `AI-02b` -> `AI-02c` visual pipeline."""
    eff_is_mock = bool(client.transport.is_mock) if client is not None else False
    eff_client_validated = bool(client.config.ai02b_live_validated) if client is not None else False
    eff_policy = policy or BatchingPolicy.for_mode(
        mode,
        ai02b_live_validated=eff_client_validated,
        is_mock=eff_is_mock,
        controlled_probe=controlled_probe,
    )
    if mode == "uoca-v3.1":
        eff_policy = dataclasses.replace(eff_policy, ai02b_max=1)
    else:
        eff_validated = bool(eff_policy.ai02b_live_validated or eff_client_validated)
        if not (eff_validated or eff_is_mock or controlled_probe):
            eff_policy = dataclasses.replace(eff_policy, ai02b_max=1)

    verdicts_by_task: dict[str, CreativeComplianceVerdict] = {}
    verdicts_by_key: dict[tuple[str, str, str | None], CreativeComplianceVerdict] = {}
    cards_by_key: dict[str, VisualObservationCard] = {}
    unresolved_items: list[str] = []
    pending_tasks: list[tuple[VisualInspectionTask, CreativeComplianceVerdict]] = []
    det_resolved = 0

    # Step 0: Deterministic Pre-Check (ALWAYS runs first; LLM can never override FAIL)
    for task in tasks:
        ad_id = str(task.ad_row["ad_id"])
        det_verdict = evaluate_deterministic_creative_precheck(
            task.ad_row,
            task.rules,
            scope_id=task.scope_id,
            check_mode=task.check_mode,
            start_ms=task.start_ms,
            end_ms=task.end_ms,
            media_inventory=media_inventory,
            dataset_dir=dataset_dir,
        )
        if (
            det_verdict.passes_deterministic_checks is False
            or det_verdict.state == ComplianceState.PASS
        ):
            det_resolved += 1
            verdicts_by_task[task.task_id] = det_verdict
            verdicts_by_key[(task.case_id, ad_id, task.scope_id)] = det_verdict
        else:
            pending_tasks.append((task, det_verdict))

    if not pending_tasks or mode == "offline-baseline" or client is None:
        for task, det_verdict in pending_tasks:
            ad_id = str(task.ad_row["ad_id"])
            verdicts_by_task[task.task_id] = det_verdict
            verdicts_by_key[(task.case_id, ad_id, task.scope_id)] = det_verdict
            unresolved_items.append(task.task_id)
        return VisualCompliancePipelineResult(
            verdicts_by_task_id=MappingProxyType(verdicts_by_task),
            verdicts_by_key=MappingProxyType(verdicts_by_key),
            cards_by_cache_key=MappingProxyType(cards_by_key),
            stats=AIMediaWorkloadStats(
                det_resolved=det_resolved,
                ai02a_cards_called=0,
                ai02b_items=0,
                ai02b_batches=0,
                ai02c_fallbacks_called=0,
            ),
            unresolved_items=tuple(sorted(set(unresolved_items))),
        )

    p02a = (
        prompts[WorkloadId.AI_02A]
        if prompts and WorkloadId.AI_02A in prompts
        else load_prompt(WorkloadId.AI_02A)
    )
    p02b = (
        prompts[WorkloadId.AI_02B]
        if prompts and WorkloadId.AI_02B in prompts
        else load_prompt(WorkloadId.AI_02B)
    )
    p02c = (
        prompts[WorkloadId.AI_02C]
        if prompts and WorkloadId.AI_02C in prompts
        else load_prompt(WorkloadId.AI_02C)
    )
    vlm_model = client.config.model_for_workload(WorkloadId.AI_02A) or "default"

    tmp_ctx = (
        nullcontext(Path(temp_artifact_dir))
        if temp_artifact_dir is not None
        else tempfile.TemporaryDirectory(prefix="uoca_media_")
    )
    with tmp_ctx as art_root_obj:
        art_root = Path(art_root_obj)
        prepared_by_card: dict[str, _PreparedAssetMedia] = {}
        card_mock_map: dict[str, bool] = {}
        card_failed_map: dict[str, bool] = {}
        task_card_key: dict[str, str] = {}
        ai02a_calls = 0

        # Step A: AI-02a strictly N=1 per unique asset-window + strip configuration
        for task, det_verdict in pending_tasks:
            ad_id = str(task.ad_row["ad_id"])
            app_rules = [
                r for r in task.rules if r.target_ad_ids is None or ad_id in r.target_ad_ids
            ]
            strips_needed = _requires_margin_strips(app_rules)
            card_key = build_visual_card_cache_key(
                det_verdict.ordered_media,
                task.start_ms,
                task.end_ms,
                strips_attached=strips_needed,
                prompt_version=p02a.version_tag,
                model_name=vlm_model,
            )
            task_card_key[task.task_id] = card_key
            if card_key not in cards_by_key:
                try:
                    prep = _prepare_media_files_for_card(
                        det_verdict.ordered_media,
                        start_ms=task.start_ms,
                        end_ms=task.end_ms,
                        segment_intervals_ms=task.segment_intervals_ms,
                        strips_attached=strips_needed,
                        dataset_dir=dataset_dir,
                        artifact_dir=art_root,
                        card_key=card_key,
                    )
                    prepared_by_card[card_key] = prep
                    card, c_mock, c_failed = _run_ai02a_card(
                        task, det_verdict, card_key, prep, client, p02a
                    )
                    ai02a_calls += 1
                except Exception:
                    prep = _PreparedAssetMedia(
                        image_paths=(), sampled_pts_ms=(), strips_attached=strips_needed
                    )
                    prepared_by_card[card_key] = prep
                    card = VisualObservationCard(
                        cache_key=card_key,
                        ad_id=ad_id,
                        media_paths=det_verdict.media_paths,
                        start_ms=task.start_ms,
                        end_ms=task.end_ms,
                        sampled_pts_ms=(),
                        strips_attached=strips_needed,
                        observed_details=(),
                        cta_observed=det_verdict.cta_observed,
                        detected_language=det_verdict.detected_language,
                    )
                    c_mock = bool(client.transport.is_mock)
                    c_failed = True
                cards_by_key[card_key] = card
                card_mock_map[card_key] = c_mock
                card_failed_map[card_key] = c_failed

        # Step B: AI-02b N<=4 batched three-state predicate evaluation
        ai02b_items: list[BatchItem] = []
        task_by_iid: dict[str, tuple[VisualInspectionTask, CreativeComplianceVerdict]] = {}
        for task, det_verdict in pending_tasks:
            ad_id = str(task.ad_row["ad_id"])
            card_key = task_card_key[task.task_id]
            card = cards_by_key[card_key]
            app_rules = [
                r for r in task.rules if r.target_ad_ids is None or ad_id in r.target_ad_ids
            ]
            rule_texts = [r.requirement_text for r in app_rules]
            iid = f"ai02b_{hashlib.sha256(task.task_id.encode('utf-8')).hexdigest()[:12]}"
            task_by_iid[iid] = (task, det_verdict)

            locked_params: dict[str, Any] = {
                "ad_id": ad_id,
                "campaign_id": task.campaign_id,
            }
            if any(TRUE_NEGATION_OR_EXCEPTION_RE.search(rt) for rt in rule_texts):
                locked_params["required_negation_preserved"] = True

            payload = {
                "item_id": iid,
                "campaign_id": task.campaign_id,
                "ad_id": ad_id,
                "scope_id": task.scope_id,
                "check_mode": task.check_mode.value,
                "rules": rule_texts,
                "locked_params": locked_params,
                "fenced_ad_artifacts": _fence_ad_artifacts(task.ad_row),
                "fenced_visual_card": wrap_untrusted_ad_artifact(
                    "visual_observation_card",
                    json.dumps(
                        {
                            "observed_details": list(card.observed_details),
                            "footer_or_border_text": card.footer_or_border_text,
                            "cited_timestamp_or_region": card.cited_timestamp_or_region,
                            "strips_attached": card.strips_attached,
                        },
                        ensure_ascii=False,
                    ),
                ),
            }
            asset_shas = (
                frozenset(det_verdict.ordered_media.asset_sha256s)
                if det_verdict.ordered_media is not None
                else frozenset()
            )
            own_entities = {ad_id}
            if task.scope_id:
                own_entities.add(task.scope_id)
            ai02b_items.append(
                BatchItem(
                    item_id=iid,
                    workload_id=WorkloadId.AI_02B,
                    campaign_ids=frozenset({task.campaign_id}),
                    asset_sha256s=asset_shas,
                    mirror_keys=frozenset({card_key}),
                    own_entities=frozenset(own_entities),
                    locked_params=locked_params,
                    payload=payload,
                    est_input_tokens=max(40, len(json.dumps(payload)) // 4),
                    est_output_tokens=220,
                )
            )

        envelopes = partition_micro_batches(
            ai02b_items,
            WorkloadId.AI_02B,
            eff_policy,
            system_prompt_tokens=max(1, len(p02b.content) // 4),
        )
        b_outputs: dict[str, dict[str, Any]] = {}
        b_mock: dict[str, bool] = {}
        b_failed: set[str] = set()

        for env in envelopes:

            def _exec_02b(sub_env: Any) -> Mapping[str, Any]:
                user_prompt = json.dumps(
                    {
                        "workload": WorkloadId.AI_02B.value,
                        "items": [dict(it.payload) for it in sub_env.items],
                    },
                    sort_keys=True,
                    default=_json_default,
                    ensure_ascii=False,
                )
                llm_req = LLMRequest(
                    workload_id=WorkloadId.AI_02B,
                    case_id=sub_env.batch_id,
                    system_prompt=p02b.content,
                    user_prompt=user_prompt,
                    prompt_version=p02b.version_tag,
                    prompt_sha256=p02b.sha256,
                    batch_size=len(sub_env.items),
                    max_tokens=sub_env.max_output_tokens,
                    temperature=0.0,
                    cache_key_extra={
                        "card_keys": [next(iter(it.mirror_keys)) for it in sub_env.items]
                    },
                )
                resp = client.complete(llm_req)
                for it in sub_env.items:
                    b_mock[it.item_id] = resp.is_mock
                if resp.finish_reason == "length" and "finish_reason" not in resp.parsed_json:
                    return {"finish_reason": "length", **resp.parsed_json}
                return resp.parsed_json

            rec = execute_bounded_batch_recovery(
                env, _exec_02b, max_n1_attempts=eff_policy.max_n1_attempts
            )
            for iid, res_item in rec.committed.items():
                if res_item.output is not None:
                    b_outputs[iid] = dict(res_item.output)
            b_failed.update(rec.unresolved_fatal.keys())

        # Step C: AI-02c N=1 targeted fallback ONLY on UNRESOLVED from AI-02b
        ai02c_calls = 0
        for iid, (task, det_verdict) in task_by_iid.items():
            ad_id = str(task.ad_row["ad_id"])
            card_key = task_card_key[task.task_id]
            card = cards_by_key[card_key]
            prep = prepared_by_card[card_key]
            any_mock = card_mock_map.get(card_key, False) or b_mock.get(iid, False)

            if iid in b_failed or iid not in b_outputs or card_failed_map.get(card_key, False):
                b_state = ComplianceState.UNRESOLVED
                b_conf = ConfidenceLevel.LOW
                b_cited: tuple[str, ...] = ()
                b_reasons = ["AI-02b batch validation failed closed"]
            else:
                out_b = b_outputs[iid]
                b_state = _parse_state(out_b.get("state"))
                b_conf = _parse_confidence(out_b.get("confidence"), ConfidenceLevel.MEDIUM)
                b_cited = tuple(
                    str(x).strip() for x in (out_b.get("cited_evidence") or ()) if str(x).strip()
                )
                b_reasons = [
                    str(x).strip()
                    for x in (out_b.get("unresolved_reasons") or ())
                    if str(x).strip()
                ]
                if _ai02b_violates_anti_omission(b_state, card, out_b):
                    b_state = ComplianceState.UNRESOLVED
                    b_conf = ConfidenceLevel.LOW
                    b_reasons.append(
                        "Anti-omission-bias guard: missing observation cannot infer PASS or FAIL"
                    )

            if b_state == ComplianceState.UNRESOLVED:
                ai02c_calls += 1
                (
                    final_state,
                    final_conf,
                    final_obs,
                    final_footer,
                    final_reg,
                    final_reasons,
                    c_mock,
                ) = _run_ai02c_fallback(task, det_verdict, card, prep, b_reasons, client, p02c)
                any_mock = any_mock or c_mock
            else:
                final_state = b_state
                final_conf = b_conf
                final_obs = tuple(dict.fromkeys((*card.observed_details, *b_cited)))
                final_footer = card.footer_or_border_text
                final_reg = card.cited_timestamp_or_region
                final_reasons = b_reasons

            verdict = _finalize_verdict(
                task,
                det_verdict,
                card,
                state=final_state,
                confidence=final_conf,
                observed_details=final_obs,
                footer_or_border_text=final_footer,
                cited_timestamp_or_region=final_reg,
                unresolved_reasons=final_reasons,
                any_mock=any_mock,
            )
            verdicts_by_task[task.task_id] = verdict
            verdicts_by_key[(task.case_id, ad_id, task.scope_id)] = verdict
            if verdict.state == ComplianceState.UNRESOLVED:
                unresolved_items.append(task.task_id)

        cards_by_task = {
            task.task_id: cards_by_key[task_card_key[task.task_id]]
            for task, _ in pending_tasks
            if task.task_id in task_card_key and task_card_key[task.task_id] in cards_by_key
        }
        return VisualCompliancePipelineResult(
            verdicts_by_task_id=MappingProxyType(verdicts_by_task),
            verdicts_by_key=MappingProxyType(verdicts_by_key),
            cards_by_cache_key=MappingProxyType(cards_by_key),
            stats=AIMediaWorkloadStats(
                det_resolved=det_resolved,
                ai02a_cards_called=ai02a_calls,
                ai02b_items=len(ai02b_items),
                ai02b_batches=len(envelopes),
                ai02c_fallbacks_called=ai02c_calls,
            ),
            unresolved_items=tuple(sorted(set(unresolved_items))),
            cards_by_task_id=MappingProxyType(cards_by_task),
        )


def inspect_creative_with_ai(
    ad_row: Mapping[str, Any],
    rules: Sequence[CreativeComplianceRule],
    *,
    case_id: str = "case_single",
    campaign_id: str | None = None,
    scope_id: str | None = None,
    check_mode: CheckMode = CheckMode.CLEARANCE,
    start_ms: int | None = None,
    end_ms: int | None = None,
    segment_intervals_ms: Sequence[tuple[int, int]] = (),
    media_inventory: Mapping[str, str] | None = None,
    dataset_dir: Path | None = None,
    client: LLMClient | None = None,
    policy: BatchingPolicy | None = None,
    mode: Literal["uoca-v3.2", "uoca-v3.1", "offline-baseline"] = "offline-baseline",
    prompts: Mapping[WorkloadId, PromptSpec] | None = None,
    temp_artifact_dir: Path | None = None,
) -> tuple[CreativeComplianceVerdict, VisualObservationCard | None, AIMediaWorkloadStats]:
    """Inspect a single creative placement through deterministic pre-check + `AI-02a/b/c`."""
    eff_campaign = campaign_id or str(ad_row.get("campaign_id") or "campaign_unknown")
    task = VisualInspectionTask(
        task_id=f"{case_id}_{ad_row['ad_id']}_{scope_id or 'all'}",
        case_id=case_id,
        campaign_id=eff_campaign,
        ad_row=ad_row,
        rules=tuple(rules),
        scope_id=scope_id,
        check_mode=check_mode,
        start_ms=start_ms,
        end_ms=end_ms,
        segment_intervals_ms=tuple(segment_intervals_ms),
    )
    res = run_visual_compliance_pipeline(
        (task,),
        media_inventory=media_inventory,
        dataset_dir=dataset_dir,
        client=client,
        policy=policy,
        mode=mode,
        prompts=prompts,
        temp_artifact_dir=temp_artifact_dir,
    )
    verdict = res.verdicts_by_task_id[task.task_id]
    card = next(iter(res.cards_by_cache_key.values()), None)
    return verdict, card, res.stats
