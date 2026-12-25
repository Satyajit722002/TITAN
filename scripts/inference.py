"""Unified Production Inference & Explainability CLI for Project TITAN.

Reuses existing inference, caching, benchmarking, PostgreSQL repository, and
explainability services without duplicating model logic.

Exit codes:
    0 - Success
    1 - Runtime, persistence, safety, or benchmark parity failure
    2 - Invalid arguments or configuration
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.inference_config import InferenceConfig, SUPPORTED_MODELS
from src.inference.image_preprocessing import ImagePreprocessor
from src.inference.inference_benchmark import benchmark as run_benchmark
from src.inference.model_cache import CachedInferenceService, ModelCache
from src.inference.model_registry import ModelRegistry
from src.inference.prediction_analysis import PredictionAnalyzer
from src.inference.prediction_history import PredictionHistory

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _emit(payload: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
    elif isinstance(payload, dict):
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(payload)


def _collect_image_paths(paths: list[str] | None, directory: str | None) -> list[Path]:
    collected: list[Path] = []
    if paths:
        for p in paths:
            fp = Path(p)
            if not fp.is_file():
                raise FileNotFoundError(f"Image file not found: {fp}")
            collected.append(fp.resolve())
    if directory:
        dp = Path(directory)
        if not dp.is_dir():
            raise FileNotFoundError(f"Image directory not found: {dp}")
        dir_images = sorted(
            p.resolve()
            for p in dp.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not dir_images:
            raise ValueError(f"No supported images ({sorted(IMAGE_EXTENSIONS)}) found in {dp}")
        collected.extend(dir_images)
    if not collected:
        raise ValueError("Provide at least one image path or --dir.")
    return collected


def _write_json_artifact(output_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    target.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str), encoding="utf-8")
    return target


def _gpu_context(config: InferenceConfig, telemetry_dir: Path):
    if config.device == "cpu":
        return nullcontext(None)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False (no silent CPU fallback).")
    from src.profiling.gpu_monitor import build_gpu_monitor

    return build_gpu_monitor(config, output_dir=telemetry_dir)


def _cmd_models(args: argparse.Namespace) -> int:
    registry = ModelRegistry()
    rows = registry.list_models()
    by_arch: dict[str, dict[str, Any]] = {}
    for name in SUPPORTED_MODELS:
        exps = [r for r in rows if r["model_name"] == name]
        ready = [r for r in exps if r["inference_ready"]]
        by_arch[name] = {
            "model_name": name,
            "total_experiments": len(exps),
            "ready_experiments": len(ready),
            "pilot_or_incomplete": len(exps) - len(ready),
            "best_ready_accuracy": max((r["best_accuracy"] for r in ready if r["best_accuracy"] is not None), default=None),
        }
    _emit({"supported_models": list(SUPPORTED_MODELS), "summary": list(by_arch.values())}, as_json=args.json)
    return 0


def _cmd_experiments(args: argparse.Namespace) -> int:
    registry = ModelRegistry()
    rows = registry.list_models()
    if args.model:
        rows = [r for r in rows if r["model_name"] == args.model]
    if args.ready_only:
        rows = [r for r in rows if r["inference_ready"]]
    _emit({"count": len(rows), "experiments": rows}, as_json=args.json)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    config = InferenceConfig(
        model_name=args.model,
        experiment_id=args.experiment_id,
        device=args.device,
        checkpoint=args.checkpoint,
        top_k=args.top_k,
        confidence_threshold=args.confidence_threshold,
        allow_partial=args.allow_partial,
    )
    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    cache = ModelCache()
    service = CachedInferenceService(cache)
    analyzer = PredictionAnalyzer.from_dataset(config)
    telemetry_dir = (
        Path(args.output_dir) / "telemetry"
        if args.output_dir
        else PROJECT_ROOT / "outputs/inference/cli_telemetry" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )

    try:
        with _gpu_context(config, telemetry_dir) as monitor:
            guard = (lambda _cfg: monitor.check_safety()) if monitor is not None else None
            raw = service.predict(config, image_path, gpu_guard=guard)
            if monitor is not None:
                monitor.check_safety()
        analyzed = analyzer.analyze(raw)

        persisted = False
        persistence_record = None
        if args.persist:
            history = PredictionHistory()
            persistence_record = history.save(config, analyzer, raw)
            persisted = True

        result: dict[str, Any] = {
            "status": "ok",
            "prediction": analyzed,
            "persisted": persisted,
            "prediction_id": persistence_record["prediction_id"] if persistence_record else None,
        }
        if args.output_dir:
            artifact = _write_json_artifact(Path(args.output_dir), "prediction.json", result)
            result["artifact_path"] = str(artifact)
        _emit(result, as_json=args.json)
        return 0
    finally:
        cache.clear()


def _cmd_batch(args: argparse.Namespace) -> int:
    config = InferenceConfig(
        model_name=args.model,
        experiment_id=args.experiment_id,
        device=args.device,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        top_k=args.top_k,
        confidence_threshold=args.confidence_threshold,
        allow_partial=args.allow_partial,
    )
    image_paths = _collect_image_paths(args.images, args.dir)

    cache = ModelCache()
    service = CachedInferenceService(cache)
    analyzer = PredictionAnalyzer.from_dataset(config)
    telemetry_dir = (
        Path(args.output_dir) / "telemetry"
        if args.output_dir
        else PROJECT_ROOT / "outputs/inference/cli_telemetry" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )

    try:
        with _gpu_context(config, telemetry_dir) as monitor:
            guard = (lambda _cfg: monitor.check_safety()) if monitor is not None else None
            raw = service.predict_batch(config, image_paths, gpu_guard=guard)
            if monitor is not None:
                monitor.check_safety()
        analyzed = analyzer.analyze_batch(raw)

        persisted = False
        prediction_ids: list[str] = []
        if args.persist:
            history = PredictionHistory()
            saved = history.save_batch(config, analyzer, raw)
            persisted = True
            prediction_ids = [r["prediction_id"] for r in saved]

        result: dict[str, Any] = {
            "status": "ok",
            "samples": analyzed["samples"],
            "batches": analyzed["batches"],
            "forward_latency_ms": analyzed["forward_latency_ms"],
            "throughput_img_s": analyzed["throughput_img_s"],
            "persisted": persisted,
            "prediction_ids": prediction_ids,
            "predictions": analyzed["predictions"],
            "checkpoint_metadata": analyzed["checkpoint_metadata"],
        }
        if args.output_dir:
            artifact = _write_json_artifact(Path(args.output_dir), "batch_predictions.json", result)
            result["artifact_path"] = str(artifact)
        _emit(result, as_json=args.json)
        return 0
    finally:
        cache.clear()


def _cmd_benchmark(args: argparse.Namespace) -> int:
    config = InferenceConfig(
        model_name=args.model,
        experiment_id=args.experiment_id,
        device=args.device,
        allow_partial=args.allow_partial,
    )
    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT / "outputs/inference/benchmarks" / args.experiment_id / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = ModelCache()
    service = CachedInferenceService(cache)
    try:
        if config.device == "cpu":
            result = run_benchmark(
                config,
                image_path,
                service,
                warmup=args.warmup,
                iterations=args.iterations,
                sizes=args.batch_sizes,
            )
        else:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available (no silent CPU fallback).")
            from src.profiling.gpu_monitor import build_gpu_monitor

            with build_gpu_monitor(config, output_dir=out_dir / "telemetry") as monitor:
                device = torch.device(config.device)
                torch.cuda.init()
                torch.cuda.set_device(device)
                _ = torch.empty(0, device=device)
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                result = run_benchmark(
                    config,
                    image_path,
                    service,
                    guard=lambda _cfg: monitor.check_safety(),
                    warmup=args.warmup,
                    iterations=args.iterations,
                    sizes=args.batch_sizes,
                )
                result["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / (2**20)
                result["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / (2**20)
                monitor.check_safety()

        summary_path = _write_json_artifact(out_dir, "benchmark_summary.json", result)
        result["output_dir"] = str(out_dir)
        result["summary_path"] = str(summary_path)
        _emit(result, as_json=args.json)
        return 0 if result["status"] == "completed" else 1
    finally:
        cache.clear()


def _cmd_history(args: argparse.Namespace) -> int:
    history = PredictionHistory()
    if args.prediction_id:
        record = history.get(args.prediction_id)
        if record is None:
            _emit({"status": "not_found", "prediction_id": args.prediction_id}, as_json=args.json)
            return 1
        _emit({"status": "ok", "prediction": record}, as_json=args.json)
        return 0

    rows = history.list_predictions(
        model_name=args.model,
        experiment_id=args.experiment_id,
        start_time=args.start_time,
        end_time=args.end_time,
        latency_scope=args.latency_scope,
        confidence_category=args.confidence_category,
        limit=args.limit,
        offset=args.offset,
    )
    total = history.count(
        model_name=args.model,
        experiment_id=args.experiment_id,
        start_time=args.start_time,
        end_time=args.end_time,
        latency_scope=args.latency_scope,
        confidence_category=args.confidence_category,
    )
    _emit(
        {
            "status": "ok",
            "total": total,
            "returned": len(rows),
            "limit": args.limit,
            "offset": args.offset,
            "predictions": rows,
        },
        as_json=args.json,
    )
    return 0


def _cmd_health(args: argparse.Namespace) -> int:
    import torch
    from src.database.health import check_database_health

    cuda_available = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"available": cuda_available}
    if cuda_available:
        free_b, total_b = torch.cuda.mem_get_info(0)
        gpu_info.update(
            device_name=torch.cuda.get_device_name(0),
            free_vram_mib=round(free_b / (2**20), 2),
            total_vram_mib=round(total_b / (2**20), 2),
        )

    registry = ModelRegistry()
    experiments = registry.list_models()
    ready_count = sum(1 for e in experiments if e["inference_ready"])

    stats_path = PROJECT_ROOT / "outputs/datasets/dataset_statistics.json"
    meta_path = PROJECT_ROOT / "data/raw/cifar100/cifar-100-python/meta"

    db_health = check_database_health(role="app")
    migration_status = "unknown"
    try:
        from configs.database_config import load_database_config
        from src.database.engine import create_db_engine, dispose_engine
        from sqlalchemy import text

        adm_cfg = load_database_config(role="admin")
        adm_engine = create_db_engine(adm_cfg, role="admin", pool_size=1, max_overflow=0)
        try:
            with adm_engine.connect() as conn:
                rev = conn.execute(text("SELECT version_num FROM titan.alembic_version LIMIT 1")).scalar_one_or_none()
                migration_status = str(rev) if rev else "unmigrated"
        finally:
            dispose_engine(adm_engine)
    except Exception:
        migration_status = "unavailable"

    payload = {
        "healthy": bool(db_health["healthy"] and stats_path.is_file() and meta_path.is_file() and ready_count > 0),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": str(torch.__version__),
        "gpu": gpu_info,
        "dataset": {
            "statistics_available": stats_path.is_file(),
            "cifar100_meta_available": meta_path.is_file(),
        },
        "models": {
            "supported": list(SUPPORTED_MODELS),
            "discovered_experiments": len(experiments),
            "ready_experiments": ready_count,
        },
        "database": db_health,
        "alembic_revision": migration_status,
    }
    _emit(payload, as_json=args.json)
    return 0 if payload["healthy"] else 1


def _cmd_explain(args: argparse.Namespace) -> int:
    from configs.explainability_config import ExplainabilityConfig
    from src.explainability.engine import ExplainabilityEngine

    cfg = ExplainabilityConfig(
        model_name=args.model,
        experiment_id=args.experiment_id,
        checkpoint=args.checkpoint,
        device=args.device,
        method=args.method,
        target_class=args.target_class,
        target_layer=args.target_layer,
        ig_steps=args.ig_steps,
        internal_batch_size=args.internal_batch_size,
        occlusion_patch=args.occlusion_patch,
        occlusion_stride=args.occlusion_stride,
        persist_to_db=args.persist,
        compute_quality=args.quality,
        allow_partial=args.allow_partial,
    )
    engine = ExplainabilityEngine()
    result = engine.explain(cfg, Path(args.image), prediction_id=args.prediction_id, output_dir=Path(args.output_dir) if args.output_dir else None)
    _emit(result, as_json=args.json)
    return 0


def _cmd_compare_explanations(args: argparse.Namespace) -> int:
    from src.explainability.comparison import compare_explanations

    result = compare_explanations(
        image_path=Path(args.image),
        convnext_experiment_id=args.convnext_experiment_id,
        swin_experiment_id=args.swin_experiment_id,
        method=args.method,
        target_class=args.target_class,
        device=args.device,
        compute_quality=args.quality,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    _emit(result, as_json=args.json)
    return 0


def _cmd_explanation_history(args: argparse.Namespace) -> int:
    from src.database.repositories.explanation_repository import ExplanationRepository
    from src.database.session import create_session_factory

    repo = ExplanationRepository(create_session_factory(role="app"))
    if args.explanation_id:
        row = repo.get_by_id(args.explanation_id)
        if row is None:
            _emit({"status": "not_found", "explanation_id": args.explanation_id}, as_json=args.json)
            return 1
        _emit({"status": "ok", "explanation": row}, as_json=args.json)
        return 0
    rows = repo.list_explanations(
        model_name=args.model,
        experiment_id=args.experiment_id,
        method=args.method,
        prediction_id=args.prediction_id,
        limit=args.limit,
        offset=args.offset,
    )
    total = repo.count(
        model_name=args.model,
        experiment_id=args.experiment_id,
        method=args.method,
        prediction_id=args.prediction_id,
    )
    _emit({"status": "ok", "total": total, "returned": len(rows), "explanations": rows}, as_json=args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inference.py",
        description="TITAN Unified Production Inference & Explainability CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("models", help="List supported architectures and readiness summary.")
    p_models.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_models.set_defaults(func=_cmd_models)

    p_exps = sub.add_parser("experiments", help="Discover training experiments and checkpoint availability.")
    p_exps.add_argument("--model", choices=SUPPORTED_MODELS, default=None)
    p_exps.add_argument("--ready-only", action="store_true", help="Show only finished inference-ready experiments.")
    p_exps.add_argument("--json", action="store_true")
    p_exps.set_defaults(func=_cmd_experiments)

    p_pred = sub.add_parser("predict", help="Run single-image inference.")
    p_pred.add_argument("--model", choices=SUPPORTED_MODELS, required=True)
    p_pred.add_argument("--experiment-id", required=True)
    p_pred.add_argument("--checkpoint", choices=("best",), default="best")
    p_pred.add_argument("--image", required=True)
    p_pred.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p_pred.add_argument("--top-k", type=int, default=5)
    p_pred.add_argument("--confidence-threshold", type=float, default=0.5)
    p_pred.add_argument("--output-dir", default=None)
    p_pred.add_argument("--persist", action="store_true", help="Persist prediction to PostgreSQL.")
    p_pred.add_argument("--allow-partial", action="store_true")
    p_pred.add_argument("--json", action="store_true")
    p_pred.set_defaults(func=_cmd_predict)

    p_batch = sub.add_parser("batch", help="Run chunked batch inference.")
    p_batch.add_argument("--model", choices=SUPPORTED_MODELS, required=True)
    p_batch.add_argument("--experiment-id", required=True)
    p_batch.add_argument("--checkpoint", choices=("best",), default="best")
    p_batch.add_argument("--images", nargs="+", default=None)
    p_batch.add_argument("--dir", default=None, help="Directory containing image files.")
    p_batch.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p_batch.add_argument("--batch-size", type=int, default=16)
    p_batch.add_argument("--top-k", type=int, default=5)
    p_batch.add_argument("--confidence-threshold", type=float, default=0.5)
    p_batch.add_argument("--output-dir", default=None)
    p_batch.add_argument("--persist", action="store_true", help="Persist batch atomically to PostgreSQL.")
    p_batch.add_argument("--allow-partial", action="store_true")
    p_batch.add_argument("--json", action="store_true")
    p_batch.set_defaults(func=_cmd_batch)

    p_bench = sub.add_parser("benchmark", help="Run cold/warm inference benchmark.")
    p_bench.add_argument("--model", choices=SUPPORTED_MODELS, required=True)
    p_bench.add_argument("--experiment-id", required=True)
    p_bench.add_argument("--image", required=True)
    p_bench.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p_bench.add_argument("--warmup", type=int, default=5)
    p_bench.add_argument("--iterations", type=int, default=20)
    p_bench.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    p_bench.add_argument("--output-dir", default=None)
    p_bench.add_argument("--allow-partial", action="store_true")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_hist = sub.add_parser("history", help="Query PostgreSQL prediction history.")
    p_hist.add_argument("--prediction-id", default=None)
    p_hist.add_argument("--model", choices=SUPPORTED_MODELS, default=None)
    p_hist.add_argument("--experiment-id", default=None)
    p_hist.add_argument("--start-time", default=None)
    p_hist.add_argument("--end-time", default=None)
    p_hist.add_argument("--latency-scope", choices=("image", "batch"), default=None)
    p_hist.add_argument("--confidence-category", choices=("low", "moderate", "high"), default=None)
    p_hist.add_argument("--limit", type=int, default=100)
    p_hist.add_argument("--offset", type=int, default=0)
    p_hist.add_argument("--json", action="store_true")
    p_hist.set_defaults(func=_cmd_history)

    p_health = sub.add_parser("health", help="Check runtime environment, GPU, models, dataset, and PostgreSQL health.")
    p_health.add_argument("--json", action="store_true")
    p_health.set_defaults(func=_cmd_health)

    p_exp = sub.add_parser("explain", help="Generate an explanation artifact for an image prediction.")
    p_exp.add_argument("--model", choices=SUPPORTED_MODELS, required=True)
    p_exp.add_argument("--experiment-id", required=True)
    p_exp.add_argument("--checkpoint", choices=("best",), default="best")
    p_exp.add_argument("--image", required=True)
    p_exp.add_argument("--method", choices=("gradcam", "gradcam_plus_plus", "saliency", "integrated_gradients", "occlusion"), default="gradcam")
    p_exp.add_argument("--target-class", type=int, default=None)
    p_exp.add_argument("--target-layer", default=None)
    p_exp.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p_exp.add_argument("--ig-steps", type=int, default=32)
    p_exp.add_argument("--internal-batch-size", type=int, default=8)
    p_exp.add_argument("--occlusion-patch", type=int, default=8)
    p_exp.add_argument("--occlusion-stride", type=int, default=4)
    p_exp.add_argument("--prediction-id", default=None)
    p_exp.add_argument("--output-dir", default=None)
    p_exp.add_argument("--persist", action="store_true")
    p_exp.add_argument("--quality", action="store_true")
    p_exp.add_argument("--allow-partial", action="store_true")
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=_cmd_explain)

    p_cmp = sub.add_parser("compare-explanations", help="Compare explanations between ConvNeXt Tiny and Swin Tiny.")
    p_cmp.add_argument("--image", required=True)
    p_cmp.add_argument("--convnext-experiment-id", required=True)
    p_cmp.add_argument("--swin-experiment-id", required=True)
    p_cmp.add_argument("--method", choices=("gradcam", "gradcam_plus_plus", "saliency", "integrated_gradients", "occlusion"), default="gradcam")
    p_cmp.add_argument("--target-class", type=int, default=None)
    p_cmp.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p_cmp.add_argument("--quality", action="store_true")
    p_cmp.add_argument("--output-dir", default=None)
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare_explanations)

    p_eh = sub.add_parser("explanation-history", help="Query PostgreSQL explanation history.")
    p_eh.add_argument("--explanation-id", default=None)
    p_eh.add_argument("--model", choices=SUPPORTED_MODELS, default=None)
    p_eh.add_argument("--experiment-id", default=None)
    p_eh.add_argument("--method", default=None)
    p_eh.add_argument("--prediction-id", default=None)
    p_eh.add_argument("--limit", type=int, default=100)
    p_eh.add_argument("--offset", type=int, default=0)
    p_eh.add_argument("--json", action="store_true")
    p_eh.set_defaults(func=_cmd_explanation_history)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print(json.dumps({"status": "interrupted", "error": "Execution interrupted by user."}), file=sys.stderr)
        return 130
    except (ValueError, FileNotFoundError, TypeError) as exc:
        print(json.dumps({"status": "invalid_input", "error": str(exc)}), file=sys.stderr)
        return 2
    except Exception as exc:
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
