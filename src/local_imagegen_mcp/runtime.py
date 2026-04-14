from __future__ import annotations

import gc
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from modelscope import Flux2KleinKVPipeline
from PIL import Image as PILImage

_GIB = 1024**3


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def _align_dimension(value: int) -> int:
    clamped = max(256, min(2048, int(value)))
    remainder = clamped % 16
    if remainder == 0:
        return clamped
    lower = clamped - remainder
    upper = lower + 16
    return upper if (clamped - lower) >= (upper - clamped) else lower


@dataclass(frozen=True)
class RuntimeConfig:
    model_id: str
    output_dir: Path
    offload_threshold_gb: float
    sequential_offload_threshold_gb: float
    force_device: str | None
    force_offload: str | None

    @classmethod
    def from_env(cls, project_root: Path) -> "RuntimeConfig":
        output_dir = os.getenv("LOCAL_IMAGEGEN_OUTPUT_DIR")
        return cls(
            model_id=os.getenv("LOCAL_IMAGEGEN_MODEL", "black-forest-labs/FLUX.2-klein-9b-kv"),
            output_dir=Path(output_dir).expanduser() if output_dir else project_root / "outputs",
            offload_threshold_gb=_env_float("LOCAL_IMAGEGEN_OFFLOAD_THRESHOLD_GB", 20.0),
            sequential_offload_threshold_gb=_env_float("LOCAL_IMAGEGEN_SEQUENTIAL_OFFLOAD_THRESHOLD_GB", 12.0),
            force_device=os.getenv("LOCAL_IMAGEGEN_FORCE_DEVICE"),
            force_offload=os.getenv("LOCAL_IMAGEGEN_FORCE_OFFLOAD"),
        )


@dataclass(frozen=True)
class ExecutionPlan:
    device: str
    cuda_index: int | None
    free_bytes: int
    total_bytes: int
    offload_mode: Literal["none", "model", "sequential"]
    torch_dtype_name: str

    @property
    def free_gb(self) -> float:
        return self.free_bytes / _GIB

    @property
    def total_gb(self) -> float:
        return self.total_bytes / _GIB

    @property
    def torch_dtype(self) -> torch.dtype:
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping[self.torch_dtype_name]


@dataclass(frozen=True)
class RenderResult:
    output_path: Path
    prompt: str
    seed: int
    width: int
    height: int
    num_inference_steps: int
    execution_plan: ExecutionPlan
    source_image_path: Path | None


class ImageGenerationRuntime:
    def __init__(self, project_root: Path):
        self._config = RuntimeConfig.from_env(project_root)
        self._lock = threading.RLock()
        self._pipe: Flux2KleinKVPipeline | None = None
        self._loaded_signature: tuple[str, str, str, str] | None = None

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    def render(
        self,
        *,
        prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        seed: int | None,
        source_image_path: str | None = None,
    ) -> RenderResult:
        actual_width = _align_dimension(width)
        actual_height = _align_dimension(height)
        actual_seed = seed if seed is not None else secrets.randbelow(2**31)
        plan = self._pick_execution_plan()
        source_image = self._load_source_image(source_image_path)

        with self._lock:
            pipe = self._ensure_pipeline(plan)
            generator_device = plan.device if plan.cuda_index is not None else "cpu"
            generator = torch.Generator(device=generator_device).manual_seed(actual_seed)
            result = pipe(
                prompt=prompt,
                image=source_image,
                height=actual_height,
                width=actual_width,
                num_inference_steps=num_inference_steps,
                generator=generator,
            )
            output_path = self._next_output_path("edit" if source_image_path else "generate", actual_seed)
            result.images[0].save(output_path)

        if source_image is not None:
            source_image.close()

        return RenderResult(
            output_path=output_path,
            prompt=prompt,
            seed=actual_seed,
            width=actual_width,
            height=actual_height,
            num_inference_steps=num_inference_steps,
            execution_plan=plan,
            source_image_path=Path(source_image_path).expanduser().resolve() if source_image_path else None,
        )

    def _pick_execution_plan(self) -> ExecutionPlan:
        force_device = (self._config.force_device or "").strip()
        force_offload = (self._config.force_offload or "").strip().lower()

        if force_device:
            return self._plan_for_forced_device(force_device, force_offload)

        if not torch.cuda.is_available():
            return ExecutionPlan(
                device="cpu",
                cuda_index=None,
                free_bytes=0,
                total_bytes=0,
                offload_mode="none",
                torch_dtype_name="float32",
            )

        candidates = []
        for index in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            candidates.append((index, free_bytes, total_bytes))

        index, free_bytes, total_bytes = max(candidates, key=lambda item: item[1])
        offload_mode = self._decide_offload_mode(free_bytes, force_offload)

        return ExecutionPlan(
            device=f"cuda:{index}",
            cuda_index=index,
            free_bytes=free_bytes,
            total_bytes=total_bytes,
            offload_mode=offload_mode,
            torch_dtype_name="bfloat16" if torch.cuda.is_bf16_supported() else "float16",
        )

    def _plan_for_forced_device(self, force_device: str, force_offload: str) -> ExecutionPlan:
        normalized = force_device.lower()
        if normalized == "cpu":
            return ExecutionPlan(
                device="cpu",
                cuda_index=None,
                free_bytes=0,
                total_bytes=0,
                offload_mode="none",
                torch_dtype_name="float32",
            )

        if not normalized.startswith("cuda:"):
            raise ValueError("LOCAL_IMAGEGEN_FORCE_DEVICE must be 'cpu' or 'cuda:N'.")

        index = int(normalized.split(":", 1)[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested GPU {force_device} is not available.")

        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        return ExecutionPlan(
            device=f"cuda:{index}",
            cuda_index=index,
            free_bytes=free_bytes,
            total_bytes=total_bytes,
            offload_mode=self._decide_offload_mode(free_bytes, force_offload),
            torch_dtype_name="bfloat16" if torch.cuda.is_bf16_supported() else "float16",
        )

    def _decide_offload_mode(self, free_bytes: int, force_offload: str) -> Literal["none", "model", "sequential"]:
        if force_offload in {"sequential", "model"}:
            return force_offload

        free_gb = free_bytes / _GIB
        if free_gb < self._config.sequential_offload_threshold_gb:
            return "sequential"
        if free_gb < self._config.offload_threshold_gb:
            return "model"
        return "none"

    def _ensure_pipeline(self, plan: ExecutionPlan) -> Flux2KleinKVPipeline:
        signature = (
            self._config.model_id,
            plan.device,
            plan.offload_mode,
            plan.torch_dtype_name,
        )
        if self._pipe is not None and self._loaded_signature == signature:
            return self._pipe

        self._release_pipeline()

        pipe = Flux2KleinKVPipeline.from_pretrained(
            self._config.model_id,
            torch_dtype=plan.torch_dtype,
        )

        if plan.cuda_index is None:
            pipe.to("cpu")
        elif plan.offload_mode == "sequential":
            pipe.enable_sequential_cpu_offload(gpu_id=plan.cuda_index)
        elif plan.offload_mode == "model":
            pipe.enable_model_cpu_offload(gpu_id=plan.cuda_index)
        else:
            pipe.to(plan.device)

        self._pipe = pipe
        self._loaded_signature = signature
        return pipe

    def _release_pipeline(self) -> None:
        if self._pipe is None:
            return
        self._pipe = None
        self._loaded_signature = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_source_image(self, source_image_path: str | None) -> PILImage.Image | None:
        if not source_image_path:
            return None

        path = Path(source_image_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Input image does not exist: {path}")

        image = PILImage.open(path)
        return image.convert("RGB")

    def _next_output_path(self, prefix: str, seed: int) -> Path:
        self._config.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        return self._config.output_dir / f"{prefix}-{timestamp}-{seed}.png"
