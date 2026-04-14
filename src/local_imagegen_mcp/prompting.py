from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PromptPackage:
    mode: Literal["generate", "edit"]
    final_prompt: str


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    return _SPACE_RE.sub(" ", value).strip()


def _rewrite_request_as_english(raw_request: str) -> str:
    request = _clean_text(raw_request)
    if not request:
        raise ValueError("The image request cannot be empty.")

    if _CJK_RE.search(request):
        return (
            "Translate the following user request into fluent English and render it faithfully. "
            "Preserve every concrete object, action, mood, and composition cue from this original request: "
            f"{request}"
        )

    return request


def build_prompt(
    *,
    mode: Literal["generate", "edit"],
    raw_request: str,
    style_hint: str | None = None,
    avoid: str | None = None,
    reference_guidance: str | None = None,
) -> PromptPackage:
    english_request = _rewrite_request_as_english(raw_request)
    style_hint = _clean_text(style_hint)
    avoid = _clean_text(avoid)
    reference_guidance = _clean_text(reference_guidance)

    parts = []
    if mode == "generate":
        parts.append("Create a polished, high-quality single image.")
    else:
        parts.append(
            "Edit the provided reference image while preserving scene coherence, lighting, and identity unless the request explicitly changes them."
        )

    parts.append("Use strong composition, natural detail, and clean visual storytelling.")
    parts.append(f"Primary request: {english_request}")

    if reference_guidance:
        parts.append(f"Reference image guidance: {reference_guidance}")

    if style_hint:
        parts.append(f"Style guidance: {style_hint}")

    if avoid:
        parts.append(f"Avoid: {avoid}")

    return PromptPackage(mode=mode, final_prompt=" ".join(parts))
