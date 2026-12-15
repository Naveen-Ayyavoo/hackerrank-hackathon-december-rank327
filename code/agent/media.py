"""P1.4 Deterministic Media Pipeline & Creative Compliance Pre-Checks for UOCA-v3.2.

Provides order-preserving carousel/media asset construction, collision-free SHA-256
cache keys, Vietnamese-safe language detection, PyAV timestamp-bounded video frame
extraction, Pillow native-resolution + 25% border-strip preparation, and fail-closed
deterministic creative pre-checks.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import av
from PIL import Image

from agent.models import (
    CheckMode,
    ComplianceState,
    ConfidenceLevel,
    CreativeComplianceRule,
    CreativeComplianceVerdict,
    OrderedMediaAsset,
    UnresolvedCondition,
    WorkloadId,
)

# Vietnamese-distinctive letters and tone-stacked characters (excluded from Spanish)
_VIETNAMESE_DISTINCT_CHARS: frozenset[str] = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "ảãạằẳẵắặầẩẫấậ"
    "ẢÃẠẰẲẴẮẶẦẨẪẤẬ"
    "ẻẽẹềểễếệ"
    "ẺẼẸỀỂỄẾỆ"
    "ỉĩịỈĨỊ"
    "ỏõọồổỗốộờởỡớợ"
    "ỎÕỌỒỔỖỐỘỜỞỠỚỢ"
    "ủũụừửữứự"
    "ỦŨỤỪỬỮỨỰ"
    "ỷỹỵỶỸỴ"
)
_VIETNAMESE_COMBINING_MARKS: frozenset[str] = frozenset("\u0306\u0309\u031b\u0323\u0303")

_SPANISH_ONLY_CHARS: frozenset[str] = frozenset("ñ¿¡Ñ")
_SPANISH_ACCENT_CHARS: frozenset[str] = frozenset("áéíóúüÁÉÍÓÚÜ")

_SPANISH_WORDS: frozenset[str] = frozenset(
    {
        "ahora",
        "al",
        "aprende",
        "cliente",
        "como",
        "compra",
        "comprar",
        "con",
        "de",
        "del",
        "el",
        "en",
        "enlace",
        "envío",
        "es",
        "esta",
        "este",
        "gratis",
        "la",
        "las",
        "lo",
        "los",
        "más",
        "modo",
        "nuestra",
        "nuestro",
        "pago",
        "para",
        "por",
        "primer",
        "primera",
        "proceso",
        "prueba",
        "reserva",
        "si",
        "sin",
        "solicita",
        "son",
        "su",
        "tienes",
        "tu",
        "tus",
        "una",
        "unas",
        "uno",
        "unos",
        "y",
    }
)

_ENGLISH_WORDS: frozenset[str] = frozenset(
    {
        "all",
        "and",
        "app",
        "are",
        "at",
        "before",
        "book",
        "by",
        "can",
        "check",
        "collection",
        "discover",
        "edition",
        "first",
        "for",
        "free",
        "from",
        "get",
        "give",
        "headphones",
        "health",
        "how",
        "in",
        "is",
        "it",
        "keep",
        "learn",
        "limited",
        "more",
        "new",
        "now",
        "of",
        "on",
        "or",
        "order",
        "our",
        "phones",
        "save",
        "see",
        "shop",
        "start",
        "switch",
        "that",
        "the",
        "their",
        "they",
        "this",
        "to",
        "today",
        "try",
        "use",
        "ways",
        "what",
        "when",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_LANGUAGE_NAME_TO_CODE: Mapping[str, str] = {
    "en": "en",
    "english": "en",
    "es": "es",
    "spanish": "es",
    "te": "te",
    "telugu": "te",
    "vi": "vi",
    "vietnamese": "vi",
}

_TRAFFICKING_BOILERPLATE_RE = re.compile(
    r"(?:Cross-check this unit against the same placement sign-off\.\s*"
    r"|Signed trafficking handoff for both trial variants in this placement\.\s*"
    r"|The approved package uses the delivered ad and its associated asset, caption, and CTA\.\s*"
    r"|Check the media as served\.\s*"
    r"|A preview master is available for production reference\.\s*)",
    re.IGNORECASE,
)

_NON_DETERMINISTIC_INSPECTION_RE = re.compile(
    r"\b(?:artwork|visual|visuals|pixel|pixels|crop|cropped|uncropped|border|footer|"
    r"margin|margins|address|storefront|parlour|video|footage|frame|frames|"
    r"opening\s+shot|opening\s+second|first\s+second|timestamp|played\s+portion|"
    r"served\s+window|in\s+the\s+cut|silent\s+graphic|poster|photo|picture|render|"
    r"colorway|colour|cup|matcha|da\s+hong\s+pao|camera\s+cutout|real\s+hand|holding|"
    r"drawer|laptop|booth|sign|title\s+card|cover|label|swipe|gallery|8-slide|"
    r"stand-alone\s+tile|must\s+show|show\s+(?:a|the|both|an)|"
    r"semantic|wording|meaning|tone|angle|promise\s+in\s+copy|caption\s+to\s+ask|"
    r"ask\s+how|explicitly\s+use|ownership\s+breakdown|peer\s+creative|borrow|"
    r"video\s+edit|opening\s+edit|follow-up\s+a/b|new\s+still|"
    r"(?:inspect|verify|check)\s+(?:the\s+)?(?:image|media|video|visual|copy|wording|text|pixels|frames?))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedVideoFrame:
    """Single decoded video frame bounded to a specific millisecond timestamp."""

    pts_ms: int
    timestamp_str: str
    width: int
    height: int
    image: Image.Image


@dataclass(frozen=True)
class PreparedImageArtifacts:
    """Prepared native-resolution (up to `max_side_px`) image and optional 25% margin strips."""

    full_image: Image.Image
    top_strip: Image.Image | None
    bottom_strip: Image.Image | None
    strips_attached: bool
    original_size: tuple[int, int]
    rendered_size: tuple[int, int]


def _validate_window_bounds(start_ms: int | None, end_ms: int | None) -> None:
    if start_ms is not None:
        if isinstance(start_ms, bool) or not isinstance(start_ms, int) or start_ms < 0:
            raise ValueError(f"start_ms must be a non-negative integer or None, got {start_ms!r}")
    if end_ms is not None:
        if isinstance(end_ms, bool) or not isinstance(end_ms, int) or end_ms < 0:
            raise ValueError(f"end_ms must be a non-negative integer or None, got {end_ms!r}")
    if start_ms is not None and end_ms is not None and end_ms < start_ms:
        raise ValueError(f"end_ms ({end_ms}) cannot precede start_ms ({start_ms})")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_timestamp_ms(pts_ms: int) -> str:
    mins, rem_ms = divmod(pts_ms, 60_000)
    return f"{mins:02d}:{rem_ms / 1000.0:06.3f}"


def parse_ordered_media_paths(raw_media_path: str | None) -> tuple[str, ...]:
    """Split newline-separated media paths while preserving exact slide order `0..N-1`."""
    if not raw_media_path:
        return ()
    return tuple(part.strip() for part in raw_media_path.splitlines() if part.strip())


def resolve_safe_media_path(rel_path: str, dataset_dir: Path | None) -> Path | None:
    """Resolve `rel_path` strictly inside `dataset_dir` (rejecting traversal/symlinks)."""
    if not isinstance(rel_path, str):
        return None
    cleaned = rel_path.strip()
    if not cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid media path: {rel_path!r}")
    p_rel = Path(cleaned)
    if p_rel.is_absolute() or ".." in p_rel.parts:
        raise ValueError(f"Unsafe media_path traversal rejected: {rel_path!r}")

    base = Path(dataset_dir).resolve() if dataset_dir is not None else Path.cwd().resolve()
    candidate = (base / p_rel).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"Media path escapes base directory: {rel_path!r}")
    return candidate


def build_ordered_media_asset(
    ad_id: str,
    raw_media_path: str | None,
    media_inventory: Mapping[str, str] | None = None,
    dataset_dir: Path | None = None,
) -> OrderedMediaAsset | None:
    """Construct an `OrderedMediaAsset` preserving slide indices and SHA-256 digests."""
    paths = parse_ordered_media_paths(raw_media_path)
    if not paths:
        return None

    resolved_shas: list[str] = []
    all_resolved = True
    for rel_path in paths:
        safe_p = resolve_safe_media_path(rel_path, dataset_dir)
        if media_inventory is not None and rel_path in media_inventory:
            resolved_shas.append(media_inventory[rel_path])
        elif dataset_dir is not None:
            if safe_p is None or not safe_p.is_file():
                raise FileNotFoundError(
                    f"Media file not found on disk: {Path(dataset_dir) / rel_path}"
                )
            resolved_shas.append(_sha256_file(safe_p))
        elif safe_p is not None and safe_p.is_file():
            resolved_shas.append(_sha256_file(safe_p))
        else:
            all_resolved = False

    media_type: Literal["image", "video", "carousel"]
    if len(paths) > 1:
        media_type = "carousel"
    elif paths[0].lower().endswith(".mp4"):
        media_type = "video"
    else:
        media_type = "image"

    return OrderedMediaAsset(
        ad_id=ad_id,
        media_paths=paths,
        slide_indices=tuple(range(len(paths))),
        asset_sha256s=tuple(resolved_shas) if all_resolved else (),
        media_type=media_type,
    )


def normalize_cta(cta: str | None) -> str:
    """Normalize CTA text by stripping, collapsing internal whitespace, and lowercasing."""
    if not cta:
        return ""
    return " ".join(cta.split()).lower()


def detect_ad_language(ad_copy: str | None) -> str:
    """Detect ad copy language (`en`, `es`, `te`, `vi`, or `ambiguous`) with Vietnamese guard."""
    if not ad_copy or not ad_copy.strip():
        return "ambiguous"

    if any(ch in _VIETNAMESE_COMBINING_MARKS for ch in ad_copy):
        return "vi"

    text = unicodedata.normalize("NFC", ad_copy)
    if any("\u0c00" <= ch <= "\u0c7f" for ch in text):
        return "te"

    if any(ch in _VIETNAMESE_DISTINCT_CHARS for ch in text):
        return "vi"

    non_latin_alpha = sum(1 for ch in text if ch.isalpha() and ord(ch) > 0x024F)
    if non_latin_alpha >= 3:
        return "ambiguous"

    tokens = re.findall(r"[A-Za-záéíóúüñÁÉÍÓÚÜÑ]+", text.lower())
    es_score = (
        sum(1 for tok in tokens if tok in _SPANISH_WORDS)
        + 2 * sum(1 for ch in text if ch in _SPANISH_ONLY_CHARS)
        + sum(1 for ch in text if ch in _SPANISH_ACCENT_CHARS)
    )
    en_score = sum(1 for tok in tokens if tok in _ENGLISH_WORDS)

    if es_score >= 2 and es_score > en_score:
        return "es"
    if en_score >= 1 and en_score > es_score:
        return "en"
    return "ambiguous"


def build_visual_card_cache_key(
    ordered_media: OrderedMediaAsset | None,
    start_ms: int | None,
    end_ms: int | None,
    strips_attached: bool,
    prompt_version: str = "v3.2",
    model_name: str = "deterministic",
) -> str:
    """Build 64-char SHA-256 key sensitive to slide order and `start_ms=0` vs `None`."""
    _validate_window_bounds(start_ms, end_ms)
    slides_payload: list[list[Any]] = []
    if ordered_media is not None:
        shas = ordered_media.asset_sha256s
        for idx, path in ordered_media.slides:
            sha = shas[idx] if shas else ""
            slides_payload.append([idx, path, sha])

    payload = {
        "slides": slides_payload,
        "start_ms": -1 if start_ms is None else start_ms,
        "end_ms": -1 if end_ms is None else end_ms,
        "strips_attached": int(bool(strips_attached)),
        "prompt_version": prompt_version,
        "model_name": model_name,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_compliance_verdict_cache_key(
    card_key: str,
    check_mode: CheckMode,
    media_count: int,
    normalized_cta: str,
    ad_copy: str,
    detected_language: str,
    rules_fingerprint: str,
    prompt_version: str = "v3.2",
    model_name: str = "deterministic",
) -> str:
    """Build deterministic 64-char SHA-256 cache key for a compliance verdict."""
    payload = {
        "card_key": card_key,
        "check_mode": CheckMode(check_mode).value,
        "media_count": int(media_count),
        "normalized_cta": normalized_cta,
        "ad_copy": ad_copy,
        "detected_language": detected_language,
        "rules_fingerprint": rules_fingerprint,
        "prompt_version": prompt_version,
        "model_name": model_name,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _compute_rules_fingerprint(rules: Sequence[CreativeComplianceRule]) -> str:
    serialized = [r.model_dump(mode="json") for r in rules]
    raw = json.dumps(serialized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _rule_needs_non_deterministic_inspection(rule: CreativeComplianceRule) -> bool:
    if rule.requires_margin_strips or rule.allows_crop or rule.forbids_crop_full_lock:
        return True
    has_any_det = any(
        (
            rule.required_media_count is not None,
            rule.required_cta is not None,
            bool(rule.forbidden_cta),
            rule.required_language is not None,
        )
    )
    if not has_any_det:
        return True
    cleaned_text = _TRAFFICKING_BOILERPLATE_RE.sub(" ", rule.requirement_text)
    return bool(_NON_DETERMINISTIC_INSPECTION_RE.search(cleaned_text))


def evaluate_deterministic_creative_precheck(
    ad_row: Mapping[str, Any],
    rules: Sequence[CreativeComplianceRule],
    *,
    scope_id: str | None = None,
    check_mode: CheckMode = CheckMode.CLEARANCE,
    start_ms: int | None = None,
    end_ms: int | None = None,
    media_inventory: Mapping[str, str] | None = None,
    dataset_dir: Path | None = None,
) -> CreativeComplianceVerdict:
    """Apply fail-closed deterministic creative checks before any visual/AI evaluation."""
    _validate_window_bounds(start_ms, end_ms)
    ad_id = str(ad_row["ad_id"])
    raw_media_path = ad_row.get("media_path")
    raw_cta = ad_row.get("cta")
    ad_copy = str(ad_row.get("ad_copy") or "")

    ordered_media = build_ordered_media_asset(
        ad_id,
        raw_media_path,
        media_inventory=media_inventory,
        dataset_dir=dataset_dir,
    )
    media_paths = ordered_media.media_paths if ordered_media is not None else ()
    media_count = len(media_paths)
    norm_cta = normalize_cta(raw_cta)
    detected_lang = detect_ad_language(ad_copy)

    applicable_rules = tuple(
        r for r in rules if r.target_ad_ids is None or ad_id in r.target_ad_ids
    )
    card_key = build_visual_card_cache_key(ordered_media, start_ms, end_ms, strips_attached=False)
    rules_fp = _compute_rules_fingerprint(applicable_rules)
    verdict_key = build_compliance_verdict_cache_key(
        card_key=card_key,
        check_mode=check_mode,
        media_count=media_count,
        normalized_cta=norm_cta,
        ad_copy=ad_copy,
        detected_language=detected_lang,
        rules_fingerprint=rules_fp,
    )

    det_failures: list[str] = []
    needs_ai_reasons: list[str] = []

    if check_mode in (CheckMode.PEER_IDEA, CheckMode.VIDEO_EDIT):
        needs_ai_reasons.append(f"check_mode={check_mode.value} requires AI inspection")

    for rule in applicable_rules:
        if rule.required_media_count is not None and media_count != rule.required_media_count:
            det_failures.append(
                f"media_count={media_count} != required_media_count={rule.required_media_count}"
            )
        if rule.required_cta is not None:
            exp_cta = normalize_cta(rule.required_cta)
            if norm_cta != exp_cta:
                det_failures.append(f"cta={norm_cta!r} != required_cta={exp_cta!r}")
        if rule.forbidden_cta:
            forb_set = {normalize_cta(c) for c in rule.forbidden_cta}
            if norm_cta in forb_set:
                det_failures.append(f"cta={norm_cta!r} matches forbidden_cta")
        if rule.required_language is not None:
            raw_lang = rule.required_language.strip().lower()
            exp_lang = _LANGUAGE_NAME_TO_CODE.get(raw_lang, raw_lang)
            if detected_lang == "ambiguous":
                needs_ai_reasons.append(
                    f"ambiguous detected_language for required_language={rule.required_language!r}"
                )
            elif detected_lang != exp_lang:
                det_failures.append(
                    f"detected_language={detected_lang!r} != required_language={exp_lang!r}"
                )
        if _rule_needs_non_deterministic_inspection(rule):
            needs_ai_reasons.append(rule.requirement_text)

    if det_failures:
        return CreativeComplianceVerdict(
            cache_key=verdict_key,
            ad_id=ad_id,
            scope_id=scope_id,
            media_paths=media_paths,
            ordered_media=ordered_media,
            media_count=media_count,
            cta_observed=raw_cta,
            detected_language=detected_lang,
            start_ms=start_ms,
            end_ms=end_ms,
            check_mode=check_mode,
            state=ComplianceState.FAIL,
            passes_deterministic_checks=False,
            passes_overall=False,
            confidence=ConfidenceLevel.HIGH,
            observed_details=tuple(det_failures),
            strips_attached=False,
            unresolved_conditions=(),
        )

    if needs_ai_reasons:
        dedup_reasons = tuple(dict.fromkeys(needs_ai_reasons))
        cond = UnresolvedCondition(
            condition_id=f"{ad_id}_stage3_media",
            reason="; ".join(dedup_reasons),
            stage="stage_3_media",
            blocking=True,
            source_surface=applicable_rules[0].source_surface if applicable_rules else None,
            target_ad_id=ad_id,
            target_scope_id=scope_id,
            requires_workload=WorkloadId.AI_02A,
        )
        return CreativeComplianceVerdict(
            cache_key=verdict_key,
            ad_id=ad_id,
            scope_id=scope_id,
            media_paths=media_paths,
            ordered_media=ordered_media,
            media_count=media_count,
            cta_observed=raw_cta,
            detected_language=detected_lang,
            start_ms=start_ms,
            end_ms=end_ms,
            check_mode=check_mode,
            state=ComplianceState.UNRESOLVED,
            passes_deterministic_checks=True,
            passes_overall=None,
            confidence=ConfidenceLevel.LOW,
            observed_details=dedup_reasons,
            strips_attached=False,
            unresolved_conditions=(cond,),
        )

    return CreativeComplianceVerdict(
        cache_key=verdict_key,
        ad_id=ad_id,
        scope_id=scope_id,
        media_paths=media_paths,
        ordered_media=ordered_media,
        media_count=media_count,
        cta_observed=raw_cta,
        detected_language=detected_lang,
        start_ms=start_ms,
        end_ms=end_ms,
        check_mode=check_mode,
        state=ComplianceState.PASS,
        passes_deterministic_checks=True,
        passes_overall=True,
        confidence=ConfidenceLevel.HIGH,
        observed_details=("deterministic_prechecks_passed",),
        strips_attached=False,
        unresolved_conditions=(),
    )


def _decode_video_range(
    container: Any,
    video_stream: Any,
    seek_ms: int | None,
    end_ms: int | None,
) -> list[tuple[int, Any]]:
    if seek_ms is not None:
        container.seek(seek_ms * 1000, backward=True, any_frame=False)
    decoded: list[tuple[int, Any]] = []
    time_base = float(video_stream.time_base)
    for frame in container.decode(video_stream):
        if frame.pts is not None:
            pts_ms = int(round(float(frame.pts) * time_base * 1000.0))
        elif frame.time is not None:
            pts_ms = int(round(float(frame.time) * 1000.0))
        else:
            pts_ms = 0
        decoded.append((pts_ms, frame))
        if end_ms is not None and pts_ms > end_ms:
            break
    return decoded


def extract_video_window_frames(
    video_path: Path,
    start_ms: int | None = None,
    end_ms: int | None = None,
    segment_intervals_ms: Sequence[tuple[int, int]] = (),
    max_uniform_frames: int = 5,
) -> tuple[ExtractedVideoFrame, ...]:
    """Decode and sample timestamp-bounded frames from a video via PyAV."""
    _validate_window_bounds(start_ms, end_ms)
    if isinstance(max_uniform_frames, bool) or max_uniform_frames <= 0:
        raise ValueError(f"max_uniform_frames must be positive, got {max_uniform_frames!r}")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    seek_ms = max(0, start_ms - 500) if start_ms is not None else None
    w_start = 0 if start_ms is None else start_ms

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"Video file contains no video streams: {path}")
        video_stream = container.streams.video[0]
        decoded = _decode_video_range(container, video_stream, seek_ms, end_ms)
        if seek_ms is not None and seek_ms > 0 and decoded and decoded[0][0] > w_start:
            decoded = _decode_video_range(container, video_stream, 0, end_ms)

        if not decoded:
            return ()

        in_window = [
            (pts_ms, frame)
            for pts_ms, frame in decoded
            if pts_ms >= w_start and (end_ms is None or pts_ms <= end_ms)
        ]

        if not in_window:
            center_ms = (w_start + end_ms) / 2.0 if end_ms is not None else float(w_start)
            nearest = min(decoded, key=lambda item: (abs(item[0] - center_ms), item[0]))
            in_window = [nearest]

        selected: list[tuple[int, Any]] = []
        if segment_intervals_ms:
            for seg_s, seg_e in segment_intervals_ms:
                eff_s = max(w_start, seg_s)
                eff_e = min(end_ms, seg_e) if end_ms is not None else seg_e
                if eff_e < eff_s:
                    continue
                seg_pool = [item for item in in_window if eff_s <= item[0] <= eff_e]
                pool = seg_pool if seg_pool else in_window
                mid_ms = (eff_s + eff_e) / 2.0
                chosen = min(pool, key=lambda item: (abs(item[0] - mid_ms), item[0]))
                selected.append(chosen)
            if not selected:
                selected = [in_window[len(in_window) // 2]]
        else:
            count = len(in_window)
            if count <= max_uniform_frames:
                selected = list(in_window)
            elif max_uniform_frames == 1:
                selected = [in_window[count // 2]]
            else:
                idxs = [
                    round(i * (count - 1) / (max_uniform_frames - 1))
                    for i in range(max_uniform_frames)
                ]
                seen_idx: set[int] = set()
                for idx in idxs:
                    if idx not in seen_idx:
                        seen_idx.add(idx)
                        selected.append(in_window[idx])

        results: list[ExtractedVideoFrame] = []
        for pts_ms, frame in selected:
            pil_img = frame.to_image()
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            width, height = pil_img.size
            results.append(
                ExtractedVideoFrame(
                    pts_ms=pts_ms,
                    timestamp_str=_format_timestamp_ms(pts_ms),
                    width=width,
                    height=height,
                    image=pil_img,
                )
            )
        return tuple(results)


def prepare_image_artifacts(
    image_path: Path,
    max_side_px: int = 1600,
    include_margin_strips: bool = False,
) -> PreparedImageArtifacts:
    """Prepare native-resolution image (capped at `max_side_px`) and optional 25% margin strips."""
    if isinstance(max_side_px, bool) or max_side_px <= 0:
        raise ValueError(f"max_side_px must be a positive integer, got {max_side_px!r}")

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path, formats=("PNG", "JPEG", "WEBP", "GIF")) as raw:
        img = raw.convert("RGB") if raw.mode != "RGB" else raw.copy()

    orig_w, orig_h = img.size
    max_dim = max(orig_w, orig_h)
    if max_dim > max_side_px:
        scale = max_side_px / float(max_dim)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        rendered = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        rendered = img

    ren_w, ren_h = rendered.size
    if include_margin_strips:
        strip_h = max(1, int(round(ren_h * 0.25)))
        top_strip = rendered.crop((0, 0, ren_w, strip_h))
        bottom_strip = rendered.crop((0, ren_h - strip_h, ren_w, ren_h))
        strips_attached = True
    else:
        top_strip = None
        bottom_strip = None
        strips_attached = False

    return PreparedImageArtifacts(
        full_image=rendered,
        top_strip=top_strip,
        bottom_strip=bottom_strip,
        strips_attached=strips_attached,
        original_size=(orig_w, orig_h),
        rendered_size=(ren_w, ren_h),
    )
