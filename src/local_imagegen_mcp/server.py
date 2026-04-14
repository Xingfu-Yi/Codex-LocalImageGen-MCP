from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP, Image
from pydantic import Field

from .prompting import build_prompt
from .runtime import ImageGenerationRuntime, RenderResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ImageGenerationRuntime(PROJECT_ROOT)


def _summarize_result(action: str, request: str, result: RenderResult) -> str:
    plan = result.execution_plan
    lines = [
        f"{action} completed.",
        f"Original request: {request}",
        f"Final English prompt: {result.prompt}",
        f"Output path: {result.output_path}",
        f"Seed: {result.seed}",
        f"Image size: {result.width}x{result.height}",
        f"Inference steps: {result.num_inference_steps}",
        f"Execution device: {plan.device}",
        f"Offload mode: {plan.offload_mode}",
    ]

    if plan.cuda_index is not None:
        lines.append(f"GPU free memory: {plan.free_gb:.2f} GiB / {plan.total_gb:.2f} GiB")

    if result.source_image_path is not None:
        lines.append(f"Reference image: {result.source_image_path}")

    return "\n".join(lines)


def create_server() -> FastMCP:
    mcp = FastMCP(
        name="LocalImageGen",
        instructions=(
            "Use generate_image for text-to-image work and edit_image for edits based on a reference image. "
            "The server rewrites requests into an English production prompt and returns both text summary and image content."
        ),
    )

    @mcp.tool(
        name="generate_image",
        description="Generate an image from a natural-language request and return the rendered image.",
        structured_output=False,
    )
    def generate_image(
        request: Annotated[str, Field(description="The user's image request. Chinese or English are both accepted.")],
        width: Annotated[int, Field(description="Target width in pixels. It will be aligned to a multiple of 16.", ge=256, le=2048)] = 1024,
        height: Annotated[int, Field(description="Target height in pixels. It will be aligned to a multiple of 16.", ge=256, le=2048)] = 1024,
        num_inference_steps: Annotated[int, Field(description="Number of denoising steps.", ge=1, le=50)] = 4,
        seed: Annotated[int | None, Field(description="Optional random seed for reproducibility.")] = None,
        style_hint: Annotated[str | None, Field(description="Optional extra style guidance.")] = None,
        avoid: Annotated[str | None, Field(description="Optional things to avoid in the result.")] = None,
    ) -> Any:
        prompt = build_prompt(
            mode="generate",
            raw_request=request,
            style_hint=style_hint,
            avoid=avoid,
        )
        result = RUNTIME.render(
            prompt=prompt.final_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            seed=seed,
        )
        return [
            _summarize_result("Generation", request, result),
            Image(path=result.output_path),
        ]

    @mcp.tool(
        name="edit_image",
        description="Edit a local image according to a natural-language request and return the updated image.",
        structured_output=False,
    )
    def edit_image(
        image_path: Annotated[str, Field(description="Absolute or project-relative path to the input image.")],
        request: Annotated[str, Field(description="What should be changed in the image.")],
        width: Annotated[int, Field(description="Target width in pixels. It will be aligned to a multiple of 16.", ge=256, le=2048)] = 1024,
        height: Annotated[int, Field(description="Target height in pixels. It will be aligned to a multiple of 16.", ge=256, le=2048)] = 1024,
        num_inference_steps: Annotated[int, Field(description="Number of denoising steps.", ge=1, le=50)] = 4,
        seed: Annotated[int | None, Field(description="Optional random seed for reproducibility.")] = None,
        style_hint: Annotated[str | None, Field(description="Optional extra style guidance.")] = None,
        avoid: Annotated[str | None, Field(description="Optional things to avoid in the result.")] = None,
        reference_guidance: Annotated[str | None, Field(description="Optional reminder about what must stay unchanged from the source image.")] = None,
    ) -> Any:
        prompt = build_prompt(
            mode="edit",
            raw_request=request,
            style_hint=style_hint,
            avoid=avoid,
            reference_guidance=reference_guidance,
        )
        result = RUNTIME.render(
            prompt=prompt.final_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            seed=seed,
            source_image_path=image_path,
        )
        return [
            _summarize_result("Edit", request, result),
            Image(path=result.output_path),
        ]

    return mcp


mcp = create_server()
