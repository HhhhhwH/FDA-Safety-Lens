from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.models import ChartArtifact


class VisualizationTool:
    def __init__(self, chart_root: str | Path = "outputs/charts") -> None:
        self.chart_root = Path(chart_root)

    def create(self, run_id: str, mode: str, analysis: dict[str, Any]) -> list[ChartArtifact]:
        out_dir = self.chart_root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        charts = [
            self._trend(out_dir, run_id, mode, analysis),
            self._top_bar(out_dir, run_id, mode, analysis),
            self._summary_card(out_dir, run_id, mode, analysis),
        ]
        return [chart for chart in charts if chart is not None]

    def _trend(self, out_dir: Path, run_id: str, mode: str, analysis: dict[str, Any]) -> ChartArtifact:
        key = "recalls_by_year" if mode in {"food", "device_recall"} else "reports_by_year"
        data = analysis.get(key) or []
        fig, ax = plt.subplots(figsize=(8, 3.8))
        if data:
            years = [d["year"] for d in data]
            counts = [d["count"] for d in data]
            ax.plot(years, counts, marker="o", color="#176B87", linewidth=2)
            ax.fill_between(years, counts, color="#176B87", alpha=0.12)
        ax.set_title("Reports by Year" if key == "reports_by_year" else "Recalls by Year")
        ax.set_xlabel("Year")
        ax.set_ylabel("Records")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        filename = "yearly_trend.png"
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        return ChartArtifact(title="Time Trend", kind="line", filename=filename, url=f"/api/artifacts/{run_id}/{filename}")

    def _top_bar(self, out_dir: Path, run_id: str, mode: str, analysis: dict[str, Any]) -> ChartArtifact:
        if mode == "drug":
            title, key = "Top Adverse Reactions", "top_reactions"
        elif mode in {"food", "device_recall"}:
            title, key = "Top Recall Reasons", "top_recall_reasons"
        else:
            title, key = "Top Manufacturers", "top_manufacturers"
        data = (analysis.get(key) or [])[:10]
        fig, ax = plt.subplots(figsize=(8, 4.6))
        if data:
            labels = [str(d["label"])[:56] for d in reversed(data)]
            counts = [d["count"] for d in reversed(data)]
            ax.barh(labels, counts, color="#DA6C2F")
        ax.set_title(title)
        ax.set_xlabel("Count in returned records")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        filename = "top_bar.png"
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        return ChartArtifact(title=title, kind="bar", filename=filename, url=f"/api/artifacts/{run_id}/{filename}")

    def _summary_card(self, out_dir: Path, run_id: str, mode: str, analysis: dict[str, Any]) -> ChartArtifact:
        total = analysis.get("total_records", 0)
        total_matches = analysis.get("total_matches")
        if mode == "drug":
            top = (analysis.get("top_reactions") or [{"label": "N/A"}])[0]["label"]
            second_label = "Serious reports"
            second_value = analysis.get("serious_count", 0)
        elif mode in {"food", "device_recall"}:
            top = (analysis.get("classification_distribution") or [{"label": "N/A"}])[0]["label"]
            second_label = "Top class"
            second_value = top
        else:
            top = (analysis.get("event_type_distribution") or [{"label": "N/A"}])[0]["label"]
            second_label = "Top event"
            second_value = top
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.text(0.02, 0.82, "FDA Safety Lens Summary", fontsize=18, fontweight="bold", color="#14213D")
        ax.text(0.02, 0.55, f"Returned records: {total}", fontsize=14)
        ax.text(0.02, 0.34, f"Total matches: {total_matches if total_matches is not None else 'N/A'}", fontsize=14)
        ax.text(0.52, 0.55, f"{second_label}: {second_value}", fontsize=14)
        ax.text(0.52, 0.34, f"Primary category: {str(top)[:42]}", fontsize=14)
        ax.text(0.02, 0.1, "Counts describe public openFDA records, not risk or incidence.", fontsize=10, color="#5B6470")
        filename = "summary_card.png"
        fig.savefig(out_dir / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return ChartArtifact(title="Summary Card", kind="summary", filename=filename, url=f"/api/artifacts/{run_id}/{filename}")

