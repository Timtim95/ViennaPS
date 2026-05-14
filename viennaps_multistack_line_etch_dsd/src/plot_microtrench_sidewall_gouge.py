from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _latest_sample_file(metric_dir: Path) -> Path | None:
    files = sorted(metric_dir.glob("step_*_pcm_endpoint_samples.csv"))
    return files[-1] if files else None


def _finite_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def plot_sidewall_gouge(summary_csv: Path, output_png: Path, ranking_csv: Path | None = None) -> dict[str, Path]:
    summary = pd.read_csv(summary_csv)
    if summary.empty:
        raise ValueError(f"Summary CSV has no rows: {summary_csv}")

    rows_for_plot: list[dict[str, object]] = []
    for _, row in summary.iterrows():
        run_dir = Path(str(row.get("run_dir", "")))
        window_id = str(row.get("strongest_microtrench_window_id", "")).strip()
        if not run_dir.exists() or not window_id:
            continue
        sample_file = _latest_sample_file(run_dir / "metric_extractors")
        if sample_file is None:
            continue
        with sample_file.open(newline="") as handle:
            samples = [sample for sample in csv.DictReader(handle) if sample.get("window_id") == window_id]
        if not samples:
            continue
        xs = [_finite_float(sample.get("x_nm")) for sample in samples]
        recess = [_finite_float(sample.get("silicon_recess_nm")) for sample in samples]
        if not xs or not recess:
            continue
        x_center = (min(xs) + max(xs)) / 2.0
        rows_for_plot.append(
            {
                "case_id": str(row.get("case_id", "")),
                "window_id": window_id,
                "x_relative_nm": [x - x_center for x in xs],
                "silicon_recess_nm": recess,
                "sidewall_gouge_nm": _finite_float(
                    row.get("strongest_sidewall_gouge_nm", row.get("strongest_microtrench_depth_nm"))
                ),
                "edge_recess_nm": _finite_float(row.get("strongest_microtrench_edge_recess_nm")),
                "center_recess_nm": _finite_float(row.get("strongest_microtrench_center_recess_nm")),
            }
        )

    if not rows_for_plot:
        raise ValueError("No plottable sidewall-gouge traces found.")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=150)
    for item in rows_for_plot:
        label = f"{item['case_id']}: {item['sidewall_gouge_nm']:.2f} nm"
        ax.plot(item["x_relative_nm"], item["silicon_recess_nm"], marker="o", ms=3, lw=1.3, label=label)
    ax.set_xlabel("x relative to strongest window center (nm)")
    ax.set_ylabel("silicon recess (nm)")
    ax.set_title("Sidewall-adjacent gouge / microtrench diagnostic")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)

    if ranking_csv is None:
        ranking_csv = output_png.with_name("sidewall_gouge_ranking.csv")
    ranking = pd.DataFrame(
        [
            {
                "case_id": item["case_id"],
                "window_id": item["window_id"],
                "sidewall_gouge_nm": item["sidewall_gouge_nm"],
                "edge_recess_nm": item["edge_recess_nm"],
                "center_recess_nm": item["center_recess_nm"],
            }
            for item in rows_for_plot
        ]
    ).sort_values("sidewall_gouge_nm", ascending=False)
    ranking.to_csv(ranking_csv, index=False)
    return {"plot_png": output_png, "ranking_csv": ranking_csv}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot native sidewall-adjacent gouge traces from a microtrench sweep.")
    parser.add_argument("--summary", type=Path, required=True, help="microtrench_regime_summary.csv path.")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--ranking", type=Path, default=None, help="Optional ranking CSV path.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    output = args.output or args.summary.with_name("sidewall_gouge_diagnostic.png")
    outputs = plot_sidewall_gouge(args.summary, output, args.ranking)
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
