"""Unified ExplainabilityEngine reusing TITAN's inference registry, cache, and PostgreSQL."""
from __future__ import annotations

import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from configs.explainability_config import ExplainabilityConfig
from configs.inference_config import InferenceConfig
from src.explainability.artifacts import DEFAULT_EXPLAINABILITY_ROOT, save_explanation_artifacts
from src.explainability.gradcam import compute_gradcam, safe_normalize_map
from src.explainability.gradcam_plus_plus import compute_gradcam_plus_plus
from src.explainability.integrated_gradients import compute_integrated_gradients
from src.explainability.occlusion import compute_occlusion
from src.explainability.quality_metrics import deletion_insertion_auc
from src.explainability.saliency import compute_saliency
from src.explainability.visualization import denormalize_image, save_explanation_visuals
from src.inference.image_preprocessing import ImagePreprocessor
from src.inference.model_cache import ModelCache
from src.inference.prediction_analysis import PredictionAnalyzer


class ExplainabilityEngine:
    """Architecture-aware XAI orchestrator reusable by CLI and FastAPI."""

    def __init__(self, cache: ModelCache | None = None, repository: Any = None) -> None:
        self.cache = cache if cache is not None else ModelCache()
        self.repository = repository

    def _run_method(
        self,
        config: ExplainabilityConfig,
        model: Any,
        tensor: Any,
        memory_layout: str,
    ) -> dict[str, Any]:
        if config.method == "gradcam":
            return compute_gradcam(
                model,
                config.model_name,
                tensor,
                target_class=config.target_class,
                target_layer=config.target_layer,
                memory_layout=memory_layout,
            )
        if config.method == "gradcam_plus_plus":
            return compute_gradcam_plus_plus(
                model,
                config.model_name,
                tensor,
                target_class=config.target_class,
                target_layer=config.target_layer,
                memory_layout=memory_layout,
            )
        if config.method == "saliency":
            return compute_saliency(
                model,
                tensor,
                target_class=config.target_class,
                signed=config.saliency_signed,
                memory_layout=memory_layout,
            )
        if config.method == "integrated_gradients":
            return compute_integrated_gradients(
                model,
                tensor,
                target_class=config.target_class,
                steps=config.ig_steps,
                baseline_mode=config.ig_baseline,
                internal_batch_size=config.internal_batch_size,
                memory_layout=memory_layout,
            )
        if config.method == "occlusion":
            return compute_occlusion(
                model,
                tensor,
                target_class=config.target_class,
                patch_size=config.occlusion_patch,
                stride=config.occlusion_stride,
                baseline_mode=config.occlusion_baseline,
                internal_batch_size=config.internal_batch_size,
                memory_layout=memory_layout,
            )
        raise ValueError(f"Unsupported attribution method: {config.method}")

    def explain(
        self,
        config: ExplainabilityConfig,
        image_source: Path | str | bytes,
        *,
        prediction_id: str | None = None,
        output_dir: Path | None = None,
        persist_repository: Any = None,
    ) -> dict[str, Any]:
        """Generate an explanation, optional quality metrics, artifacts, and DB record."""
        if not isinstance(config, ExplainabilityConfig):
            raise TypeError("Expected ExplainabilityConfig")

        inf_cfg = InferenceConfig(
            model_name=config.model_name,
            experiment_id=config.experiment_id,
            device=config.device,
            checkpoint=config.checkpoint,
            precision=config.precision,
            thermal_limit_c=config.thermal_limit_c,
            min_free_vram_mib=config.min_free_vram_mib,
            allow_partial=config.allow_partial,
        )
        preprocessor = ImagePreprocessor(inf_cfg)
        tensor, image_meta = preprocessor.preprocess(image_source)
        analyzer = PredictionAnalyzer.from_dataset(inf_cfg)

        explanation_id = str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        run_dir = (
            Path(output_dir)
            if output_dir is not None
            else DEFAULT_EXPLAINABILITY_ROOT / config.experiment_id / explanation_id
        )

        cuda = config.device != "cpu"
        if cuda:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable (no silent CPU fallback).")
            from src.profiling.gpu_monitor import build_gpu_monitor

            monitor_ctx = build_gpu_monitor(inf_cfg, output_dir=run_dir / "telemetry")
        else:
            monitor_ctx = nullcontext(None)

        peak_vram_mib: float | None = None
        start = time.perf_counter()

        with monitor_ctx as monitor:
            guard = (lambda _cfg: monitor.check_safety()) if monitor is not None else None
            if cuda:
                device = torch.device(config.device)
                torch.cuda.init()
                torch.cuda.set_device(device)
                _ = torch.empty(0, device=device)
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            with self.cache.acquire(inf_cfg, gpu_guard=guard, exclusive=True) as loaded:
                memory_layout = str(loaded.metadata.get("memory_layout", "contiguous"))
                attr_result = self._run_method(config, loaded.model, tensor, memory_layout)

                quality_metrics: dict[str, Any] | None = None
                if config.compute_quality:
                    quality_metrics = deletion_insertion_auc(
                        loaded.model,
                        tensor,
                        attr_result["raw_attribution"],
                        int(attr_result["target_class"]),
                        steps=config.quality_steps,
                        baseline_mode=config.ig_baseline,
                        memory_layout=memory_layout,
                    )
                    if "convergence_delta" in attr_result:
                        quality_metrics["convergence_delta"] = attr_result["convergence_delta"]

                ckpt_meta = dict(loaded.metadata)

            if cuda:
                torch.cuda.synchronize(device)
                peak_vram_mib = round(float(torch.cuda.max_memory_allocated(device) / (2**20)), 3)
                if monitor is not None:
                    monitor.check_safety()

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        pred_idx = int(attr_result["predicted_class_index"])
        target_idx = int(attr_result["target_class"])
        pred_name = analyzer.fine_names[pred_idx]
        target_name = analyzer.fine_names[target_idx]

        raw_map = attr_result["raw_attribution"]
        norm_map = safe_normalize_map(raw_map, mode=config.normalization)

        method_params: dict[str, Any] = {
            "normalization": config.normalization,
            "overlay_opacity": config.overlay_opacity,
        }
        if config.method == "integrated_gradients":
            method_params.update(
                ig_steps=config.ig_steps,
                ig_baseline=config.ig_baseline,
                internal_batch_size=config.internal_batch_size,
                convergence_delta=attr_result.get("convergence_delta"),
            )
        elif config.method == "occlusion":
            method_params.update(
                occlusion_patch=config.occlusion_patch,
                occlusion_stride=config.occlusion_stride,
                occlusion_baseline=config.occlusion_baseline,
                windows_evaluated=attr_result.get("windows_evaluated"),
            )
        elif config.method == "saliency":
            method_params["saliency_signed"] = config.saliency_signed
        elif config.method in ("gradcam", "gradcam_plus_plus"):
            method_params["layer_grid"] = attr_result.get("layer_grid")
            method_params["gradient_norm"] = attr_result.get("gradient_norm")

        record: dict[str, Any] = {
            "explanation_id": explanation_id,
            "prediction_id": prediction_id,
            "created_at": created_at,
            "model_name": config.model_name,
            "experiment_id": config.experiment_id,
            "device": config.device,
            "method": config.method,
            "target_class": target_idx,
            "target_class_name": target_name,
            "predicted_class_index": pred_idx,
            "predicted_class_name": pred_name,
            "confidence": float(attr_result["confidence"]),
            "target_layer": attr_result.get("target_layer"),
            "latency_ms": latency_ms,
            "peak_vram_mib": peak_vram_mib,
            "checkpoint_metadata": ckpt_meta,
            "method_parameters": method_params,
            "quality_metrics": quality_metrics,
            "image": image_meta,
            "artifacts": {},
        }

        if config.export_artifacts:
            img_rgb = denormalize_image(
                tensor.cpu().numpy(),
                preprocessor.mean.numpy(),
                preprocessor.std.numpy(),
            )
            title = f"{config.model_name} | {config.method} | target={target_name} ({target_idx}) | pred={pred_name} ({record['confidence']:.1%})"
            visuals = save_explanation_visuals(
                run_dir,
                img_rgb,
                norm_map,
                title=title,
                opacity=config.overlay_opacity,
            )
            record["artifacts"] = save_explanation_artifacts(
                run_dir,
                raw_map,
                record,
                visual_paths=visuals,
            )

        persisted = False
        if config.persist_to_db:
            repo = persist_repository if persist_repository is not None else self.repository
            if repo is None:
                from src.database.repositories.explanation_repository import ExplanationRepository
                from src.database.session import create_session_factory

                repo = ExplanationRepository(create_session_factory(role="app"))
            saved = repo.create(record)
            persisted = True
            record["explanation_id"] = saved["explanation_id"]

        record["persisted"] = persisted
        return record
