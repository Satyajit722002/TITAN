"""Phase 13.12 & Phase 14.12 consolidated real-model verification runner.

Uses bounded workloads safe for the NVIDIA Quadro T1000 (4 GB VRAM).
Never trains models, modifies checkpoints, or alters raw datasets.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.explainability_config import ExplainabilityConfig
from configs.inference_config import InferenceConfig
from src.database.repositories.explanation_repository import ExplanationRepository
from src.database.session import create_session_factory
from src.explainability.comparison import compare_explanations
from src.explainability.engine import ExplainabilityEngine
from src.inference.inference_benchmark import benchmark as run_benchmark
from src.inference.model_cache import CachedInferenceService, ModelCache
from src.inference.prediction_analysis import PredictionAnalyzer
from src.inference.prediction_history import PredictionHistory
from src.profiling.gpu_monitor import build_gpu_monitor

CONV_EXP = "convnext_tiny_20261218T200724_6d91e57b"
SWIN_EXP = "swin_tiny_20261218T211614_a8df7492"
CONV_SMALL_PILOT = "convnext_small_20261218T203124_527d991b"
SWIN_SMALL_PILOT = "swin_small_20261218T212719_49386c1d"


def _export_sample_image(dest: Path) -> tuple[Path, int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw_root = PROJECT_ROOT / "data/raw/cifar100/cifar-100-python"
    with (raw_root / "meta").open("rb") as f:
        meta = pickle.load(f, encoding="latin1")
    with (raw_root / "test").open("rb") as f:
        test = pickle.load(f, encoding="latin1")
    pixels = test["data"][0].reshape(3, 32, 32).transpose(1, 2, 0)
    label_idx = int(test["fine_labels"][0])
    label_name = str(meta["fine_label_names"][label_idx])
    Image.fromarray(pixels).save(dest)
    return dest, label_idx, label_name


def _verify_cpu_gpu_parity(model_name: str, exp_id: str, img_path: Path, tel_dir: Path) -> dict[str, Any]:
    cache = ModelCache()
    service = CachedInferenceService(cache)
    try:
        cpu_cfg = InferenceConfig(model_name, exp_id, device="cpu")
        cpu_res = service.predict(cpu_cfg, img_path)
        cache.clear()

        gpu_cfg = InferenceConfig(model_name, exp_id, device="cuda:0")
        with build_gpu_monitor(gpu_cfg, output_dir=tel_dir) as monitor:
            gpu_res = service.predict(gpu_cfg, img_path, gpu_guard=lambda _c: monitor.check_safety())
            monitor.check_safety()

        max_prob_delta = max(abs(a - b) for a, b in zip(cpu_res["probabilities"], gpu_res["probabilities"]))
        return {
            "model_name": model_name,
            "experiment_id": exp_id,
            "cpu_class": cpu_res["predicted_class_index"],
            "gpu_class": gpu_res["predicted_class_index"],
            "cpu_confidence": round(cpu_res["confidence"], 6),
            "gpu_confidence": round(gpu_res["confidence"], 6),
            "max_probability_delta": max_prob_delta,
            "parity_pass": (cpu_res["predicted_class_index"] == gpu_res["predicted_class_index"]) and max_prob_delta <= 1e-4,
            "checkpoint_metadata": gpu_res["checkpoint_metadata"],
        }
    finally:
        cache.clear()


def _run_gpu_benchmark(model_name: str, exp_id: str, img_path: Path, out_dir: Path) -> dict[str, Any]:
    cfg = InferenceConfig(model_name, exp_id, device="cuda:0")
    cache = ModelCache()
    service = CachedInferenceService(cache)
    try:
        with build_gpu_monitor(cfg, output_dir=out_dir / "telemetry") as monitor:
            device = torch.device("cuda:0")
            torch.cuda.init()
            torch.cuda.set_device(device)
            _ = torch.empty(0, device=device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            result = run_benchmark(
                cfg,
                img_path,
                service,
                guard=lambda _c: monitor.check_safety(),
                warmup=3,
                iterations=10,
                sizes=(1, 4, 8, 16),
            )
            result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / (2**20), 3)
            result["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / (2**20), 3)
            monitor.check_safety()
        # Extract max sampled GPU temperature from telemetry CSV if present
        temps = []
        for csv_path in (out_dir / "telemetry").glob("*.csv"):
            with csv_path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("temperature_c"):
                        temps.append(float(row["temperature_c"]))
        result["max_temperature_c"] = max(temps) if temps else None
        return result
    finally:
        cache.clear()


def main() -> int:
    inf_ver_dir = PROJECT_ROOT / "outputs/inference/verification"
    xai_ver_dir = PROJECT_ROOT / "outputs/explainability/verification"
    inf_ver_dir.mkdir(parents=True, exist_ok=True)
    xai_ver_dir.mkdir(parents=True, exist_ok=True)

    sample_path, true_idx, true_name = _export_sample_image(
        inf_ver_dir / "sample_inputs/cifar100_test_0000.png"
    )
    ts = datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------
    # Phase 13.12: Real Inference Verification & GPU Benchmarks
    # ------------------------------------------------------------
    print("[1/5] Verifying CPU vs CUDA parity on ConvNeXt Tiny & Swin Tiny...")
    parity = {
        "convnext_tiny": _verify_cpu_gpu_parity("convnext_tiny", CONV_EXP, sample_path, inf_ver_dir / "telemetry_parity_conv"),
        "swin_tiny": _verify_cpu_gpu_parity("swin_tiny", SWIN_EXP, sample_path, inf_ver_dir / "telemetry_parity_swin"),
    }

    print("[2/5] Running bounded CUDA benchmarks (warmup=3, iter=10, batches=1,4,8,16)...")
    benchmarks = {
        "convnext_tiny": _run_gpu_benchmark("convnext_tiny", CONV_EXP, sample_path, inf_ver_dir / "bench_convnext_tiny"),
        "swin_tiny": _run_gpu_benchmark("swin_tiny", SWIN_EXP, sample_path, inf_ver_dir / "bench_swin_tiny"),
    }

    print("[3/5] Checking pilot model compatibility (CPU only, labeled pilot)...")
    pilots: dict[str, Any] = {}
    for mname, eid in [("convnext_small", CONV_SMALL_PILOT), ("swin_small", SWIN_SMALL_PILOT)]:
        cache = ModelCache()
        service = CachedInferenceService(cache)
        try:
            pcfg = InferenceConfig(mname, eid, device="cpu", allow_partial=True)
            pres = service.predict(pcfg, sample_path)
            pilots[mname] = {
                "experiment_id": eid,
                "status": "pilot_compatible_not_fully_trained",
                "predicted_class_index": pres["predicted_class_index"],
                "epoch": pres["checkpoint_metadata"]["epoch"],
                "training_finished": pres["checkpoint_metadata"]["training_finished"],
            }
        finally:
            cache.clear()

    print("[4/5] Verifying live PostgreSQL prediction persistence (titan_app)...")
    history = PredictionHistory()
    cache = ModelCache()
    service = CachedInferenceService(cache)
    try:
        conv_cfg = InferenceConfig("convnext_tiny", CONV_EXP, device="cuda:0")
        analyzer = PredictionAnalyzer.from_dataset(conv_cfg)
        with build_gpu_monitor(conv_cfg, output_dir=inf_ver_dir / "telemetry_db_pred") as monitor:
            raw_pred = service.predict(conv_cfg, sample_path, gpu_guard=lambda _c: monitor.check_safety())
        t0 = time.perf_counter()
        saved_pred = history.save(conv_cfg, analyzer, raw_pred)
        db_write_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        fetched = history.get(saved_pred["prediction_id"])
        db_verify = {
            "backend": "postgresql",
            "prediction_id": saved_pred["prediction_id"],
            "write_latency_ms": db_write_ms,
            "roundtrip_exact_match": fetched == saved_pred,
            "total_predictions_in_db": history.count(),
        }
    finally:
        cache.clear()

    inf_report = {
        "generated_at": ts,
        "sample_image": str(sample_path),
        "sample_true_label_index": true_idx,
        "sample_true_label_name": true_name,
        "environment": {
            "python": sys.version.split()[0],
            "pytorch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "parity": parity,
        "benchmarks": benchmarks,
        "pilot_compatibility": pilots,
        "database_persistence_check": db_verify,
        "production_approved": False,
        "status": "verified_with_bounded_benchmarks",
    }
    (inf_ver_dir / "final_inference_verification.json").write_text(
        json.dumps(inf_report, indent=2, allow_nan=False, default=str), encoding="utf-8"
    )

    csv_path = inf_ver_dir / "benchmark_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "batch_size", "end_to_end_p50_ms", "end_to_end_p95_ms", "forward_p50_ms", "throughput_img_s", "max_prob_delta", "parity_pass"])
        for mname, bdata in benchmarks.items():
            for row in bdata["batches"]:
                writer.writerow([
                    mname,
                    row["batch_size"],
                    round(row["end_to_end"]["median_ms"], 3),
                    round(row["end_to_end"]["p95_ms"], 3),
                    round(row["forward"]["median_ms"], 3),
                    round(row["throughput_img_s"], 2),
                    row["max_probability_delta"],
                    row["parity_pass"],
                ])

    md_lines = [
        "# TITAN — Phase 13.12 Final Inference Verification Report",
        "",
        f"- **Generated:** {ts}",
        f"- **GPU:** {inf_report['environment']['gpu']}",
        f"- **PyTorch / CUDA:** {inf_report['environment']['pytorch']} / {inf_report['environment']['cuda']}",
        f"- **Sample Image:** `{sample_path.name}` (true label: `{true_name}`, index `{true_idx}`)",
        "",
        "## CPU vs CUDA Parity",
        "| Model | Experiment | CPU Class | GPU Class | Max Prob Delta | Pass |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for mname, p in parity.items():
        md_lines.append(f"| {mname} | {p['experiment_id']} | {p['cpu_class']} | {p['gpu_class']} | {p['max_probability_delta']:.2e} | {p['parity_pass']} |")
    md_lines += [
        "",
        "## Bounded CUDA Benchmarks",
        "| Model | Cold Start (ms) | Warm E2E P50 (ms) | Warm Fwd P50 (ms) | Peak Alloc (MiB) | Peak Resv (MiB) | Max Temp (C) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mname, b in benchmarks.items():
        md_lines.append(
            f"| {mname} | {b['cold_start_ms']:.2f} | {b['warm_end_to_end']['median_ms']:.2f} | "
            f"{b['warm_forward']['median_ms']:.2f} | {b['peak_allocated_mib']:.2f} | "
            f"{b['peak_reserved_mib']:.2f} | {b.get('max_temperature_c')} |"
        )
    md_lines += [
        "",
        f"## PostgreSQL Persistence Check",
        f"- Prediction ID: `{db_verify['prediction_id']}`",
        f"- Write latency: `{db_verify['write_latency_ms']} ms`",
        f"- Roundtrip match: `{db_verify['roundtrip_exact_match']}`",
        f"- Production approved: `false` (verification checks only; deployment hardening belongs to later phases).",
    ]
    (inf_ver_dir / "final_inference_verification.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------
    # Phase 14.12: Real GPU Explainability Verification
    # ------------------------------------------------------------
    print("[5/5] Running real GPU Explainable AI verification & cross-architecture comparison...")
    xai_engine = ExplainabilityEngine()
    xai_results: dict[str, Any] = {}
    exp_repo = ExplanationRepository(create_session_factory(role="app"))
    persisted_exp_id: str | None = None

    for mname, eid in [("convnext_tiny", CONV_EXP), ("swin_tiny", SWIN_EXP)]:
        xai_results[mname] = {}
        for method in ("gradcam", "gradcam_plus_plus", "saliency", "integrated_gradients", "occlusion"):
            persist_flag = (mname == "convnext_tiny" and method == "gradcam")
            cfg = ExplainabilityConfig(
                model_name=mname,
                experiment_id=eid,
                device="cuda:0",
                method=method,
                ig_steps=16,
                internal_batch_size=8,
                occlusion_patch=8,
                occlusion_stride=8,
                compute_quality=(method in ("gradcam", "gradcam_plus_plus", "integrated_gradients")),
                quality_steps=6,
                persist_to_db=persist_flag,
            )
            res = xai_engine.explain(
                cfg,
                sample_path,
                prediction_id=saved_pred["prediction_id"] if persist_flag else None,
                output_dir=xai_ver_dir / mname / method,
                persist_repository=exp_repo if persist_flag else None,
            )
            if persist_flag:
                persisted_exp_id = res["explanation_id"]
            xai_results[mname][method] = {
                "explanation_id": res["explanation_id"],
                "target_layer": res["target_layer"],
                "target_class": res["target_class"],
                "target_class_name": res["target_class_name"],
                "predicted_class_name": res["predicted_class_name"],
                "confidence": round(res["confidence"], 4),
                "latency_ms": res["latency_ms"],
                "peak_vram_mib": res["peak_vram_mib"],
                "quality_metrics": res["quality_metrics"],
                "persisted": res["persisted"],
                "artifacts": res["artifacts"],
            }
        xai_engine.cache.clear()

    cmp_res = compare_explanations(
        sample_path,
        CONV_EXP,
        SWIN_EXP,
        method="gradcam",
        target_class=saved_pred["predicted_class_index"],
        device="cuda:0",
        compute_quality=True,
        output_dir=xai_ver_dir / "comparison_shared_target",
    )

    xai_report = {
        "generated_at": ts,
        "sample_image": str(sample_path),
        "sample_true_label_name": true_name,
        "persisted_explanation_id": persisted_exp_id,
        "linked_prediction_id": saved_pred["prediction_id"],
        "methods": xai_results,
        "cross_architecture_comparison": {
            "comparison_mode": cmp_res["comparison_mode"],
            "shared_target_class": cmp_res["shared_target_class"],
            "attribution_cosine_similarity": cmp_res["attribution_cosine_similarity"],
            "output_dir": cmp_res["output_dir"],
        },
        "total_explanations_in_db": exp_repo.count(),
    }
    (xai_ver_dir / "final_xai_verification.json").write_text(
        json.dumps(xai_report, indent=2, allow_nan=False, default=str), encoding="utf-8"
    )

    xmd = [
        "# TITAN — Phase 14.12 Final Explainable AI Verification Report",
        "",
        f"- **Generated:** {ts}",
        f"- **Sample Image:** `{sample_path.name}` (true label: `{true_name}`)",
        f"- **Persisted Explanation ID:** `{persisted_exp_id}` (linked to prediction `{saved_pred['prediction_id']}`)",
        f"- **Shared-target Cosine Similarity (ConvNeXt vs Swin Grad-CAM):** `{cmp_res['attribution_cosine_similarity']}`",
        "",
        "## Real GPU Attribution Measurements",
        "| Model | Method | Target Layer | Latency (ms) | Peak VRAM (MiB) | Del AUC | Ins AUC | Persisted |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for mname, methods in xai_results.items():
        for meth, r in methods.items():
            qm = r["quality_metrics"] or {}
            xmd.append(
                f"| {mname} | {meth} | `{r['target_layer']}` | {r['latency_ms']:.1f} | "
                f"{r['peak_vram_mib']:.1f} | {qm.get('deletion_auc', 'n/a')} | "
                f"{qm.get('insertion_auc', 'n/a')} | {r['persisted']} |"
            )
    (xai_ver_dir / "final_xai_verification.md").write_text("\n".join(xmd) + "\n", encoding="utf-8")

    print("VERIFICATION COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
