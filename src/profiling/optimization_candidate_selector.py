
from __future__ import annotations

import argparse
import json
import math

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "profiling"
    / "optimization_comparison"
)

MODELS = (
    "convnext_tiny",
    "convnext_small",
    "swin_tiny",
    "swin_small",
)

REQUIRED_REPORTS = (
    "optimizer",
    "precision",
    "memory_layout",
    "batch_size",
    "activation_checkpoint",
    "end_to_end",
)

THERMAL_LIMIT = 80
MIN_FREE_VRAM = 512


class OptimizationCandidateSelector:

    def __init__(self, evidence_path=None):

        self.evidence_path = (
            Path(evidence_path)
            if evidence_path
            else self.discover_evidence()
        )

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")

        self.output_dir = (
            OUTPUT_ROOT
            / "candidate_selection"
            / timestamp
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.evidence = {}
        self.candidates = []
        self.decisions = []
        self.warnings = []

    # -----------------------------------------
    # Evidence discovery
    # -----------------------------------------

    @staticmethod
    def discover_evidence():

        files = sorted(
            OUTPUT_ROOT.rglob(
                "consolidated_benchmark_reports.json"
            ),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )

        for path in files:

            summary_path = (
                path.parent
                / "optimization_evidence_summary.json"
            )

            if not summary_path.exists():
                continue

            summary = json.loads(
                summary_path.read_text(
                    encoding="utf-8-sig"
                )
            )

            if (
                summary.get("status") == "completed"
                and summary.get("available_reports") == 24
            ):
                return path

        raise FileNotFoundError(
            "No complete 24-report evidence set found. "
            "Run optimization_report_reader.py first."
        )

    def load_evidence(self):

        self.evidence = json.loads(
            self.evidence_path.read_text(
                encoding="utf-8-sig"
            )
        )

        for model in MODELS:

            reports = self.evidence.get(model)

            if not isinstance(reports, dict):
                raise ValueError(
                    f"Missing architecture: {model}"
                )

            for report_type in REQUIRED_REPORTS:

                if report_type not in reports:
                    raise ValueError(
                        f"Missing report: "
                        f"{model}/{report_type}"
                    )

    # -----------------------------------------
    # Metric normalization
    # -----------------------------------------

    @staticmethod
    def number(row, *keys):

        for key in keys:

            value = row.get(key)

            if isinstance(value, bool):
                continue

            if isinstance(value, (int, float)):

                if math.isfinite(value):
                    return float(value)

        return None

    @staticmethod
    def metric_rows(report):

        metrics = report.get("metrics")

        if isinstance(metrics, list):

            return [
                row for row in metrics
                if isinstance(row, dict)
            ]

        if isinstance(metrics, dict):

            rows = []

            for name, values in metrics.items():

                if isinstance(values, dict):

                    rows.append({
                        "name": name,
                        **values,
                    })

            return rows

        return []

    @classmethod
    def throughput(cls, row):

        return cls.number(
            row,
            "images_per_second",
            "training_images_per_second",
            "median_images_per_second",
            "median_training_images_per_second",
            "throughput_images_per_second",
            "median_throughput",
        )

    @classmethod
    def memory(cls, row):

        return cls.number(
            row,
            "peak_allocated_mib",
            "training_peak_allocated_mib",
            "peak_training_allocated_mib",
            "maximum_peak_allocated_mib",
            "max_peak_allocated_mib",
        )

    @classmethod
    def speedup(cls, row):

        return cls.number(
            row,
            "training_speedup",
            "throughput_speedup",
            "speedup",
        )

    @staticmethod
    def eligible(row):

        eligibility_fields = (
            "eligible",
            "eligible_for_selection",
        )

        values = [
            row[key]
            for key in eligibility_fields
            if key in row
        ]

        return bool(values) and all(
            value is True
            for value in values
        )

    @staticmethod
    def identify(row, *keys):

        for key in keys:

            value = row.get(key)

            if isinstance(value, str):
                return value.lower()

        return ""

    @staticmethod
    def numerical_passed(report):

        original = report.get(
            "original_report", {}
        )

        for key in (
            "numerical_comparison",
            "numerical_result",
            "numerical_validation",
        ):

            result = original.get(key)

            if isinstance(result, list):

                if len(result) != 1:
                    continue

                result = result[0]

            if isinstance(result, dict):

                for field in (
                    "passed",
                    "numerical_passed",
                    "numerical_screen_passed",
                    "screen_passed",
                    "comparison_passed",
                ):

                    if isinstance(
                        result.get(field), bool
                    ):
                        return result[field]

                if result.get("status") == "passed":
                    return True

        return False

    # -----------------------------------------
    # Decision tracking
    # -----------------------------------------

    def record_decision(
        self,
        model,
        component,
        selected,
        reason,
        report=None,
    ):

        self.decisions.append({
            "model": model,
            "component": component,
            "selected": selected,
            "reason": reason,
            "source": (
                report.get("source", "")
                if report else ""
            ),
        })

    # -----------------------------------------
    # Optimizer selection
    # -----------------------------------------

    def select_optimizer(self, model, report):

        rows = self.metric_rows(report)

        candidates = []

        for row in rows:

            name = self.identify(
                row,
                "implementation",
                "optimizer",
                "name",
            )

            speedup = self.speedup(row)

            if (
                name in ("foreach", "fused")
                and self.eligible(row)
                and speedup is not None
                and speedup >= 1.05
            ):

                candidates.append(
                    (speedup, name)
                )

        selected = (
            max(candidates)[1]
            if candidates
            else "standard"
        )

        self.record_decision(
            model,
            "optimizer",
            selected,
            "Eligible measured speedup >= 1.05x"
            if candidates
            else "Retained standard AdamW",
            report,
        )

        return selected

    # -----------------------------------------
    # Precision selection
    # -----------------------------------------

    def select_precision(self, model, report):

        performance = "fp32"
        memory_efficient = "fp32"

        numerical_passed = (
            self.numerical_passed(report)
        )

        for row in self.metric_rows(report):

            name = self.identify(
                row,
                "precision",
                "name",
            )

            if name not in (
                "amp_fp16",
                "fp16",
                "amp",
            ):
                continue

            skipped = self.number(
                row,
                "skipped_updates",
                "total_skipped_updates",
            )

            speedup = self.speedup(row)

            reduction = self.number(
                row,
                "allocated_memory_reduction_pct",
                "memory_reduction_pct",
                "memory_savings_pct",
            )

            safe = (
                numerical_passed
                and self.eligible(row)
                and skipped == 0
            )

            if (
                safe
                and speedup is not None
                and speedup >= 1.05
            ):
                performance = "amp_fp16"

            if (
                safe
                and reduction is not None
                and reduction >= 15
            ):
                memory_efficient = "amp_fp16"

        self.record_decision(
            model,
            "performance_precision",
            performance,
            "Numerical, update and speed screening",
            report,
        )

        self.record_decision(
            model,
            "memory_precision",
            memory_efficient,
            "Numerical, update and memory screening",
            report,
        )

        return performance, memory_efficient

    # -----------------------------------------
    # Memory layout selection
    # -----------------------------------------

    def select_layout(self, model, report):

        selected = "contiguous"

        numerical_passed = (
            self.numerical_passed(report)
        )

        for row in self.metric_rows(report):

            name = self.identify(
                row,
                "layout",
                "memory_layout",
                "name",
            )

            speedup = self.speedup(row)

            overhead = self.number(
                row,
                "allocated_memory_change_pct",
                "allocated_memory_overhead_pct",
                "memory_overhead_pct",
            )

            if (
                name == "channels_last"
                and numerical_passed
                and self.eligible(row)
                and speedup is not None
                and speedup >= 1.05
                and overhead is not None
                and overhead <= 10
            ):

                selected = "channels_last"

        self.record_decision(
            model,
            "memory_layout",
            selected,
            "Numerical, speed and memory screening",
            report,
        )

        return selected

    # -----------------------------------------
    # Batch-size selection
    # -----------------------------------------

    def select_batch_sizes(self, model, report):

        candidates = []

        for row in self.metric_rows(report):

            batch = self.number(
                row, "batch_size"
            )

            throughput = self.throughput(row)

            memory = self.memory(row)

            free = self.number(
                row,
                "minimum_free_vram_mib",
                "min_free_vram_mib",
            )

            temperature = self.number(
                row,
                "maximum_temperature_c",
                "max_temperature_c",
            )

            if (
                not self.eligible(row)
                or batch is None
                or throughput is None
                or memory is None
                or free is None
                or temperature is None
            ):
                continue

            if (
                batch < 1
                or not batch.is_integer()
                or throughput <= 0
                or memory <= 0
                or free < MIN_FREE_VRAM
                or temperature >= THERMAL_LIMIT
            ):
                continue

            candidates.append({
                "batch_size": int(batch),
                "throughput": throughput,
                "memory_mib": memory,
            })

        if not candidates:

            self.warnings.append(
                f"{model}: No batch-size rows passed "
                "strict metric screening. Using "
                "batch size 4 as an unvalidated fallback."
            )

            return {
                "performance": 4,
                "balanced": 4,
                "memory_efficient": 4,
            }

        fastest = max(
            candidates,
            key=lambda row: row["throughput"],
        )

        near_fastest = [
            row for row in candidates
            if row["throughput"]
            >= fastest["throughput"] * 0.95
        ]

        balanced = min(
            near_fastest,
            key=lambda row: (
                row["batch_size"],
                row["memory_mib"],
            ),
        )

        memory_efficient = min(
            candidates,
            key=lambda row: (
                row["memory_mib"],
                -row["throughput"],
            ),
        )

        selected = {
            "performance":
                fastest["batch_size"],
            "balanced":
                balanced["batch_size"],
            "memory_efficient":
                memory_efficient["batch_size"],
        }

        for profile, batch in selected.items():

            self.record_decision(
                model,
                f"{profile}_batch_size",
                batch,
                "Measured eligible batch-size candidate",
                report,
            )

        return selected

    # -----------------------------------------
    # Activation checkpointing selection
    # -----------------------------------------

    def select_checkpointing(self, model, report):

        selected = False

        numerical_passed = (
            self.numerical_passed(report)
        )

        for row in self.metric_rows(report):

            name = self.identify(
                row,
                "mode",
                "checkpoint_mode",
                "checkpointing",
                "configuration",
                "name",
            )

            is_checkpointed = (
                name in (
                    "checkpoint",
                    "checkpointed",
                    "activation_checkpoint",
                    "checkpointing",
                    "non_reentrant",
                )
                or row.get("checkpointing") is True
            )

            if not is_checkpointed:
                continue

            reduction = self.number(
                row,
                "memory_reduction_pct",
                "allocated_memory_reduction_pct",
                "memory_saved_pct",
            )

            retained = self.number(
                row,
                "throughput_retained_pct",
            )

            if (
                numerical_passed
                and self.eligible(row)
                and reduction is not None
                and retained is not None
                and reduction >= 15
                and retained >= 80
            ):

                selected = True

        self.record_decision(
            model,
            "activation_checkpointing",
            selected,
            "Memory reduction >= 15%, throughput "
            "retained >= 80%, numerical screen passed",
            report,
        )

        return selected

    # -----------------------------------------
    # DataLoader selection
    # -----------------------------------------

    def select_dataloader(self, model, report):

        candidates = []

        for row in self.metric_rows(report):

            throughput = self.throughput(row)

            workers = self.number(
                row, "workers", "num_workers"
            )

            pinned = row.get("pin_memory")

            if (
                not self.eligible(row)
                or throughput is None
                or throughput <= 0
                or workers is None
                or workers < 0
                or not workers.is_integer()
                or not isinstance(pinned, bool)
            ):
                continue

            if (
                pinned
                and row.get("actually_pinned")
                is not True
            ):
                continue

            candidates.append({
                "workers": int(workers),
                "pin_memory": pinned,
                "throughput": throughput,
            })

        if not candidates:

            self.warnings.append(
                f"{model}: No eligible DataLoader "
                "metrics recognized. Using baseline."
            )

            return {
                "workers": 0,
                "pin_memory": False,
                "persistent_workers": False,
                "prefetch_factor": None,
            }

        fastest = max(
            row["throughput"]
            for row in candidates
        )

        practical = [
            row for row in candidates
            if row["throughput"] >= fastest * 0.95
        ]

        selected = min(
            practical,
            key=lambda row: (
                row["workers"],
                -row["throughput"],
            ),
        )

        workers = selected["workers"]

        result = {
            "workers": workers,
            "pin_memory": selected["pin_memory"],
            "persistent_workers": workers > 0,
            "prefetch_factor": (
                2 if workers > 0 else None
            ),
        }

        self.record_decision(
            model,
            "dataloader",
            json.dumps(result),
            "Fewest workers retaining at least "
            "95% of fastest measured throughput",
            report,
        )

        return result

    # -----------------------------------------
    # Configuration construction
    # -----------------------------------------

    def build_candidate(
        self,
        model,
        profile,
        optimizer,
        precision,
        layout,
        batch_size,
        checkpointing,
        loader,
    ):

        return {
            "candidate_id": f"{model}_{profile}",
            "model_name": model,
            "profile": profile,
            "optimizer": optimizer,
            "precision": precision,
            "memory_layout": layout,
            "batch_size": batch_size,
            "activation_checkpointing": checkpointing,
            **loader,
            "device": "cuda:0",
            "thermal_limit_c": THERMAL_LIMIT,
            "min_free_vram_mib": MIN_FREE_VRAM,
            "validation_status": "pending",
            "production_approved": False,
        }

    def select_model_candidates(self, model):

        reports = self.evidence[model]

        optimizer = self.select_optimizer(
            model, reports["optimizer"]
        )

        performance_precision, memory_precision = (
            self.select_precision(
                model, reports["precision"]
            )
        )

        layout = self.select_layout(
            model, reports["memory_layout"]
        )

        batches = self.select_batch_sizes(
            model, reports["batch_size"]
        )

        checkpointing = (
            self.select_checkpointing(
                model,
                reports["activation_checkpoint"],
            )
        )

        loader = self.select_dataloader(
            model, reports["end_to_end"]
        )

        baseline_loader = {
            "workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "prefetch_factor": None,
        }

        profiles = [
            self.build_candidate(
                model,
                "baseline",
                "standard",
                "fp32",
                "contiguous",
                4,
                False,
                baseline_loader,
            ),
            self.build_candidate(
                model,
                "performance",
                optimizer,
                performance_precision,
                layout,
                batches["performance"],
                False,
                loader,
            ),
            self.build_candidate(
                model,
                "memory_efficient",
                "standard",
                memory_precision,
                "contiguous",
                batches["memory_efficient"],
                checkpointing,
                loader,
            ),
            self.build_candidate(
                model,
                "balanced",
                optimizer,
                performance_precision,
                layout,
                batches["balanced"],
                False,
                loader,
            ),
        ]

        self.candidates.extend(profiles)

    # -----------------------------------------
    # Remove duplicate configurations
    # -----------------------------------------

    def build_validation_queue(self):

        queue = []
        signatures = {}

        fields = (
            "model_name",
            "optimizer",
            "precision",
            "memory_layout",
            "batch_size",
            "activation_checkpointing",
            "workers",
            "pin_memory",
            "persistent_workers",
            "prefetch_factor",
        )

        for candidate in self.candidates:

            signature = tuple(
                candidate[field]
                for field in fields
            )

            if signature in signatures:

                existing = signatures[signature]

                existing["equivalent_profiles"].append(
                    candidate["profile"]
                )

                continue

            item = {
                **candidate,
                "equivalent_profiles": [
                    candidate["profile"]
                ],
            }

            signatures[signature] = item

            queue.append(item)

        return queue

    # -----------------------------------------
    # Export reports
    # -----------------------------------------

    def export_json(self, filename, data):

        path = self.output_dir / filename

        path.write_text(
            json.dumps(
                data,
                indent=4,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    def generate_reports(self):

        queue = self.build_validation_queue()

        pd.DataFrame(
            self.candidates
        ).to_csv(
            self.output_dir
            / "optimization_candidates.csv",
            index=False,
        )

        pd.DataFrame(
            self.decisions
        ).to_csv(
            self.output_dir
            / "selection_decisions.csv",
            index=False,
        )

        pd.DataFrame(
            queue
        ).to_csv(
            self.output_dir
            / "combined_validation_queue.csv",
            index=False,
        )

        self.export_json(
            "optimization_candidates.json",
            self.candidates,
        )

        self.export_json(
            "combined_validation_queue.json",
            queue,
        )

        summary = {
            "status": "completed",
            "evidence_source":
                str(self.evidence_path),
            "architecture_count": len(MODELS),
            "generated_candidates":
                len(self.candidates),
            "unique_validation_candidates":
                len(queue),
            "duplicate_candidates_removed":
                len(self.candidates) - len(queue),
            "combined_validation_completed": False,
            "production_configuration_approved": False,
            "warnings": self.warnings,
            "selection_policies": {
                "minimum_speedup": 1.05,
                "minimum_memory_reduction_pct": 15,
                "checkpoint_throughput_retained_pct": 80,
                "practical_throughput_retained_pct": 95,
                "thermal_limit_c": THERMAL_LIMIT,
                "min_free_vram_mib": MIN_FREE_VRAM,
            },
            "notes": [
                "Candidates are not validated combinations.",
                "Missing numerical evidence causes "
                "conservative fallback.",
                "Individual speedups are not multiplied.",
                "Individual memory savings are not added.",
                "Different batch sizes change training "
                "optimization dynamics.",
                "Combined GPU validation is required.",
                "No production configuration is modified.",
            ],
        }

        self.export_json(
            "candidate_selection_summary.json",
            summary,
        )

        return summary

    # -----------------------------------------
    # Central execution
    # -----------------------------------------

    def run(self):

        print("\n" + "=" * 75)
        print("TITAN - OPTIMIZATION CANDIDATE SELECTOR")
        print("=" * 75)

        self.load_evidence()

        for model in MODELS:

            print(f"\nSelecting candidates: {model}")

            self.select_model_candidates(model)

        summary = self.generate_reports()

        frame = pd.DataFrame(
            self.candidates
        )

        columns = [
            "model_name",
            "profile",
            "optimizer",
            "precision",
            "memory_layout",
            "batch_size",
            "activation_checkpointing",
            "workers",
        ]

        print(
            frame[columns].to_string(
                index=False
            )
        )

        print("\n" + "=" * 75)
        print("CANDIDATE SELECTION SUMMARY")
        print("=" * 75)

        print(
            "Generated candidates:",
            summary["generated_candidates"],
        )

        print(
            "Unique validation candidates:",
            summary["unique_validation_candidates"],
        )

        print(
            "Duplicates removed:",
            summary["duplicate_candidates_removed"],
        )

        print(
            "Warnings:",
            len(self.warnings),
        )

        for warning in self.warnings:

            print(f"[WARNING] {warning}")

        print(
            "Combined GPU validation: PENDING"
        )

        print(
            "Production approval: FALSE"
        )

        print(
            "Status:",
            summary["status"],
        )

        print(
            f"\nOutput directory:\n"
            f"{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN Optimization Candidate Selector"
        )
    )

    parser.add_argument(
        "--evidence",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    selector = OptimizationCandidateSelector(
        evidence_path=args.evidence
    )

    selector.run()


if __name__ == "__main__":

    main()
