"""P0.3 Versioned Prompt Contracts and Untrusted Artifact Fencing for UOCA-v3.2."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from agent.models import WorkloadId

_DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

WORKLOAD_PROMPT_FILES: MappingProxyType[WorkloadId, str] = MappingProxyType(
    {
        WorkloadId.AI_01_Q: "ai01_q_question.txt",
        WorkloadId.AI_01_L: "ai01_l_limit.txt",
        WorkloadId.AI_02A: "ai02a_visual_card.txt",
        WorkloadId.AI_02B: "ai02b_predicate_eval.txt",
        WorkloadId.AI_02C: "ai02c_omission_fallback.txt",
        WorkloadId.AI_03: "ai03_plan_composer.txt",
    }
)

_VERSION_LINE_RE = re.compile(r"^PROMPT_VERSION:\s*(\S+)\s*$", re.MULTILINE)
_AI01_FORBIDDEN_RE = re.compile(
    r"(?:ad_copy|media_path|untrusted_ad_artifact|\bcta\b)",
    re.IGNORECASE,
)
_INVISIBLE_CHARS_RE = re.compile(r"[\x00\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_FENCE_BREAKOUT_RE = re.compile(
    r"<\s*(?:/\s*)?UNTRUSTED_AD_ARTIFACT\b",
    re.IGNORECASE,
)


class PromptValidationError(ValueError):
    """Raised when a prompt template fails trust-boundary or schema validation."""


@dataclass(frozen=True)
class PromptSpec:
    """Immutable loaded prompt contract with deterministic version and SHA-256 digest."""

    workload_id: WorkloadId
    filename: str
    version_tag: str
    sha256: str
    content: str


def wrap_untrusted_ad_artifact(label: str, text: str) -> str:
    """Wrap ad copy/CTA/media-derived text in `<UNTRUSTED_AD_ARTIFACT>` fences safely.

    Escapes any embedded `<UNTRUSTED_AD_ARTIFACT` or `</UNTRUSTED_AD_ARTIFACT` tags
    (including case, whitespace, or zero-width obfuscations) to prevent fence breakout.
    """
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Untrusted artifact label must be a non-empty string")
    if not isinstance(text, str):
        raise TypeError(f"Untrusted artifact text must be a str, got {type(text).__name__}")

    clean_label = re.sub(r'[\r\n"<>]+', "_", label.strip())
    stripped = _INVISIBLE_CHARS_RE.sub("", text)
    escaped = _FENCE_BREAKOUT_RE.sub(
        lambda m: (
            "&lt;/UNTRUSTED_AD_ARTIFACT" if "/" in m.group(0) else "&lt;UNTRUSTED_AD_ARTIFACT"
        ),
        stripped,
    )
    return f'<UNTRUSTED_AD_ARTIFACT label="{clean_label}">\n{escaped}\n</UNTRUSTED_AD_ARTIFACT>'


def _validate_prompt_trust_boundary(workload_id: WorkloadId, content: str) -> None:
    if not content.strip():
        raise PromptValidationError(f"Prompt template for {workload_id.value} must not be empty")

    if workload_id in (WorkloadId.AI_01_Q, WorkloadId.AI_01_L):
        match = _AI01_FORBIDDEN_RE.search(content)
        if match:
            raise PromptValidationError(
                f"AI-01 trust boundary violation in {workload_id.value}: "
                f"forbidden reference {match.group(0)!r}"
            )
        for required in ("item_id", "locked_facts"):
            if required not in content:
                raise PromptValidationError(
                    f"Prompt {workload_id.value} missing required token {required!r}"
                )
        return

    if "<UNTRUSTED_AD_ARTIFACT>" not in content or "</UNTRUSTED_AD_ARTIFACT>" not in content:
        raise PromptValidationError(
            f"Prompt {workload_id.value} must define <UNTRUSTED_AD_ARTIFACT> fencing instructions"
        )

    required_tokens: dict[WorkloadId, tuple[str, ...]] = {
        WorkloadId.AI_02A: ("N=1", "VisualObservationCard"),
        WorkloadId.AI_02B: ("PASS", "FAIL", "UNRESOLVED", "item_id"),
        WorkloadId.AI_02C: ("N=1", "UNRESOLVED"),
        WorkloadId.AI_03: ("N=1", "DecisionLedger", "derived_figures", "CampaignKnowledge"),
    }
    for tok in required_tokens.get(workload_id, ()):
        if tok not in content:
            raise PromptValidationError(
                f"Prompt {workload_id.value} missing required invariant token {tok!r}"
            )

    if workload_id == WorkloadId.AI_02B and "missing observation" not in content.lower():
        raise PromptValidationError(
            "Prompt AI-02b must explicitly state anti-omission-bias rule for missing observation"
        )


def load_prompt(workload_id: WorkloadId, prompts_dir: Path | None = None) -> PromptSpec:
    """Load, validate, and checksum one workload prompt template."""
    wid = WorkloadId(workload_id)
    filename = WORKLOAD_PROMPT_FILES[wid]
    base_dir = Path(prompts_dir) if prompts_dir is not None else _DEFAULT_PROMPTS_DIR
    path = base_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found for {wid.value}: {path}")

    raw = path.read_text(encoding="utf-8")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    _validate_prompt_trust_boundary(wid, normalized)

    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    ver_match = _VERSION_LINE_RE.search(normalized)
    declared = ver_match.group(1) if ver_match else f"uoca-v3.2-{wid.value.lower()}"
    version_tag = f"{declared}+{digest[:12]}"

    return PromptSpec(
        workload_id=wid,
        filename=filename,
        version_tag=version_tag,
        sha256=digest,
        content=normalized,
    )


def load_all_prompts(
    prompts_dir: Path | None = None,
) -> MappingProxyType[WorkloadId, PromptSpec]:
    """Load and trust-validate all six frozen UOCA-v3.2 workload prompt templates."""
    loaded = {wid: load_prompt(wid, prompts_dir=prompts_dir) for wid in WorkloadId}
    return MappingProxyType(loaded)
