
from __future__ import annotations

import html
import json
import os
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote


def atomic_write_text(path, content):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            file.write(content)
            file.flush()

            os.fsync(file.fileno())

        os.replace(
            temporary_path,
            path,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


class ReportGenerator:

    def __init__(
        self,
        experiment_id,
        output_root,
    ):

        self.experiment_id = experiment_id

        self.output_dir = (
            Path(output_root)
            / experiment_id
            / "consolidated"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    @staticmethod
    def escape(value):

        return html.escape(
            str(value),
            quote=True,
        )

    @staticmethod
    def format_value(value):

        if value is None:
            return "Unavailable"

        if isinstance(value, bool):
            return "Yes" if value else "No"

        if isinstance(value, float):
            return f"{value:.6g}"

        return str(value)

    def render_table(self, values):

        rows = []

        for key, value in values.items():

            if isinstance(
                value,
                (dict, list, tuple),
            ):
                continue

            label = key.replace(
                "_",
                " ",
            ).title()

            rows.append(
                "<tr>"
                f"<th>{self.escape(label)}</th>"
                f"<td>{self.escape(self.format_value(value))}</td>"
                "</tr>"
            )

        return (
            "<table>"
            + "".join(rows)
            + "</table>"
        )

    def render_metrics(self, values):

        cards = []

        for label, value in values.items():

            cards.append(
                '<div class="metric">'
                f'<div class="label">{self.escape(label)}</div>'
                f'<div class="value">'
                f'{self.escape(self.format_value(value))}'
                "</div>"
                "</div>"
            )

        return (
            '<div class="metric-grid">'
            + "".join(cards)
            + "</div>"
        )

    def relative_url(self, path):

        path = Path(path).resolve()

        relative = os.path.relpath(
            path,
            self.output_dir.resolve(),
        )

        return quote(
            Path(relative).as_posix(),
            safe="/",
        )

    def render_dashboard(self, summary):

        files = summary.get(
            "generated_files",
            [],
        )

        sections = []

        for filename in files:

            path = Path(filename)

            if not path.is_file():
                continue

            if not path.name.endswith(
                "_dashboard.png"
            ):
                continue

            url = self.escape(
                self.relative_url(path)
            )

            sections.append(
                '<div class="dashboard">'
                f'<a href="{url}" target="_blank" '
                'rel="noopener">'
                f'<img src="{url}" '
                'loading="lazy" '
                'alt="Analytics dashboard">'
                "</a>"
                "</div>"
            )

        return "".join(sections)

    def render_findings(self, summary):

        findings = summary.get(
            "findings",
            summary.get("diagnostics", []),
        )

        blocks = []

        for finding in findings:

            if not isinstance(finding, dict):
                continue

            severity = finding.get(
                "severity",
                "info",
            )

            css_class = (
                "warning"
                if severity == "warning"
                else "info"
            )

            category = finding.get(
                "category",
                severity,
            )

            message = finding.get(
                "message",
                "",
            )

            recommendation = finding.get(
                "recommendation",
                "",
            )

            blocks.append(
                f'<div class="finding {css_class}">'
                f'<strong>{self.escape(category)}</strong>'
                f'<p>{self.escape(message)}</p>'
                f'<p>{self.escape(recommendation)}</p>'
                "</div>"
            )

        return "".join(blocks)

    def render_module(
        self,
        module_name,
        module_result,
    ):

        status = module_result.get(
            "status",
            "unknown",
        )

        duration = module_result.get(
            "duration_seconds",
            0,
        )

        title = module_name.replace(
            "_",
            " ",
        ).title()

        parts = [
            '<section class="section">',
            f"<h2>{self.escape(title)}</h2>",
            '<p class="muted">'
            f"Status: {self.escape(status)} | "
            f"Duration: {duration:.2f} seconds"
            "</p>",
        ]

        if status != "completed":

            error = module_result.get(
                "error",
                "Module did not complete.",
            )

            parts.append(
                '<div class="finding warning">'
                f"{self.escape(error)}"
                "</div>"
            )

        else:

            summary = module_result.get(
                "summary",
                {},
            )

            parts.append(
                self.render_table(summary)
            )

            for key, value in summary.items():

                if not isinstance(value, dict):
                    continue

                if not value:
                    continue

                title = key.replace(
                    "_",
                    " ",
                ).title()

                parts.append(
                    f"<h3>{self.escape(title)}</h3>"
                )

                parts.append(
                    self.render_table(value)
                )

                for subkey, subvalue in value.items():

                    if isinstance(subvalue, dict):

                        parts.append(
                            "<h4>"
                            f"{self.escape(subkey)}"
                            "</h4>"
                        )

                        parts.append(
                            self.render_table(
                                subvalue
                            )
                        )

            parts.append(
                self.render_findings(summary)
            )

            parts.append(
                self.render_dashboard(summary)
            )

            notes = summary.get("notes", [])

            if notes:

                parts.append("<h3>Notes</h3><ul>")

                for note in notes:

                    parts.append(
                        f"<li>{self.escape(note)}</li>"
                    )

                parts.append("</ul>")

        parts.append("</section>")

        return "".join(parts)

    def build_html(self, report):

        overview = report["experiment_overview"]

        model = overview.get(
            "model_name",
            "unknown",
        )

        cards = self.render_metrics({
            "Model": model,

            "Experiment status":
                overview.get("status"),

            "Completed epochs":
                overview.get("completed_epochs"),

            "Planned epochs":
                overview.get("planned_epochs"),

            "Best validation accuracy (%)":
                overview.get(
                    "best_validation_accuracy"
                ),

            "Analytics status":
                report["analytics_status"],

            "Completed modules":
                report["completed_modules"],

            "Failed modules":
                report["failed_modules"],
        })

        sections = "".join(
            self.render_module(
                name,
                result,
            )
            for name, result
            in report["modules"].items()
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>TITAN - Experiment Analytics</title>

<style>

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    background: #f1f5f9;
    color: #0f172a;
    font-family: Arial, sans-serif;
    line-height: 1.6;
}}

header {{
    background: #0f172a;
    color: white;
    padding: 36px;
}}

header h1 {{
    margin: 0;
    font-size: 32px;
    letter-spacing: 3px;
}}

header p {{
    color: #cbd5e1;
    overflow-wrap: anywhere;
}}

main {{
    max-width: 1400px;
    margin: auto;
    padding: 24px;
}}

.metric-grid {{
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(210px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
}}

.metric {{
    background: white;
    padding: 20px;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}}

.label {{
    color: #64748b;
    font-size: 13px;
}}

.value {{
    font-size: 22px;
    font-weight: bold;
    overflow-wrap: anywhere;
}}

.section {{
    background: white;
    padding: 24px;
    margin-bottom: 24px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}}

h2 {{
    margin-top: 0;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 12px;
}}

table {{
    width: 100%;
    border-collapse: collapse;
    margin: 16px 0;
}}

th, td {{
    text-align: left;
    padding: 10px;
    border-bottom: 1px solid #e2e8f0;
    overflow-wrap: anywhere;
}}

th {{
    width: 45%;
    color: #475569;
    font-weight: normal;
}}

.dashboard {{
    margin-top: 24px;
}}

.dashboard img {{
    display: block;
    width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
}}

.finding {{
    padding: 14px;
    margin: 12px 0;
    border-left: 4px solid #2563eb;
    background: #f8fafc;
}}

.finding.warning {{
    border-left-color: #dc2626;
}}

.muted {{
    color: #64748b;
}}

footer {{
    text-align: center;
    color: #64748b;
    padding: 24px;
}}

</style>
</head>

<body>

<header>
    <h1>TITAN</h1>
    <h2>Deep Learning Experiment Analytics</h2>
    <p>{self.escape(self.experiment_id)}</p>
    <p>Generated: {self.escape(report["generated_at"])}</p>
</header>

<main>

{cards}

<section class="section">
    <h2>Experiment Overview</h2>
    {self.render_table(overview)}
</section>

{sections}

<section class="section">
    <h2>Report Information</h2>

    <p>
        This report analyzes recorded experiment data.
        It does not initiate model training.
    </p>

    <p>
        Validation results are not independent
        held-out test results.
    </p>

    <p>
        <a href="consolidated_report.json">
            Open machine-readable JSON report
        </a>
    </p>
</section>

</main>

<footer>
    TITAN | Deep Learning Engineering Platform
</footer>

</body>
</html>
"""

    def generate(
        self,
        experiment_overview,
        module_results,
        duration_seconds,
    ):

        completed = sum(
            result.get("status") == "completed"
            for result in module_results.values()
        )

        failed = sum(
            result.get("status") == "failed"
            for result in module_results.values()
        )

        skipped = sum(
            result.get("status") == "skipped"
            for result in module_results.values()
        )

        if failed or skipped:

            analytics_status = (
                "partial"
                if completed
                else "failed"
            )

        else:

            analytics_status = "completed"

        report = {
            "report_version": 1,

            "experiment_id":
                self.experiment_id,

            "generated_at":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "analytics_status":
                analytics_status,

            "experiment_overview":
                experiment_overview,

            "total_modules":
                len(module_results),

            "completed_modules":
                completed,

            "failed_modules":
                failed,

            "skipped_modules":
                skipped,

            "analysis_duration_seconds":
                duration_seconds,

            "modules":
                module_results,
        }

        json_path = (
            self.output_dir
            / "consolidated_report.json"
        )

        html_path = (
            self.output_dir
            / "consolidated_report.html"
        )

        atomic_write_text(
            json_path,
            json.dumps(
                report,
                indent=4,
                allow_nan=False,
                ensure_ascii=False,
            ),
        )

        atomic_write_text(
            html_path,
            self.build_html(report),
        )

        print(f"[SAVED] {json_path}")
        print(f"[SAVED] {html_path}")

        return {
            "report": report,
            "json_path": str(json_path),
            "html_path": str(html_path),
        }
