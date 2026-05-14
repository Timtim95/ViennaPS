from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from io_utils import ensure_directory


ROOT = Path(__file__).resolve().parents[1]


def _save_line_plot(df: pd.DataFrame, x_col: str, y_col: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df[x_col], df[y_col], marker="o")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_scatter_plot(df: pd.DataFrame, x_col: str, y_col: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df[x_col], df[y_col])
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def create_plots(summary_path: Path) -> Path:
    df = pd.read_csv(summary_path)
    plots_dir = ensure_directory(summary_path.parent / "plots")
    if df.empty:
        raise ValueError(f"Summary file contains no completed runs: {summary_path}")

    _save_line_plot(df, "run_id", "process_score", "Process Score by Run", plots_dir / "process_score_by_run.png")
    _save_line_plot(df, "run_id", "silicon_recess_max_nm", "Silicon Recess Max by Run", plots_dir / "silicon_recess_max_by_run.png")
    _save_line_plot(df, "run_id", "sidewall_angle_deg", "Sidewall Angle by Run", plots_dir / "sidewall_angle_by_run.png")
    _save_line_plot(df, "run_id", "oxide_clear_pct", "Oxide Clear by Run", plots_dir / "oxide_clear_pct_by_run.png")

    mask_loss_series = df["SiARC_loss_nm"] + df["SOC_loss_nm"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["run_id"], mask_loss_series, marker="o")
    ax.set_xlabel("run_id")
    ax.set_ylabel("mask_loss_nm")
    ax.set_title("Mask Loss by Run")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "mask_loss_by_run.png", dpi=150)
    plt.close(fig)

    _save_scatter_plot(df, "RF_power", "oxide_clear_pct", "RF Power vs Oxide Clear", plots_dir / "RF_power_vs_oxide_clear.png")
    _save_scatter_plot(df, "bias", "silicon_recess_max_nm", "Bias vs Silicon Gouge", plots_dir / "bias_vs_silicon_gouge.png")
    _save_scatter_plot(df, "Ar", "silicon_recess_max_nm", "Ar vs Silicon Gouge", plots_dir / "Ar_vs_silicon_gouge.png")
    _save_scatter_plot(df, "CHF3_CF4_ratio", "sidewall_angle_deg", "CHF3/CF4 Ratio vs Sidewall Angle", plots_dir / "CHF3_CF4_ratio_vs_sidewall_angle.png")
    _save_scatter_plot(df, "pressure_mTorr", "sidewall_angle_deg", "Pressure vs Sidewall Angle", plots_dir / "pressure_vs_sidewall_angle.png")
    _save_scatter_plot(df, "process_score", "gouge_risk_score", "Process Score vs Gouge Risk", plots_dir / "pairwise_tradeoff_score_vs_gouge.png")

    return plots_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate matplotlib plots from summary metrics.")
    parser.add_argument("--summary", type=str, default=str(ROOT / "results" / "summary_metrics.csv"))
    args = parser.parse_args()
    plots_dir = create_plots(Path(args.summary))
    print(f"Plots saved to {plots_dir}")


if __name__ == "__main__":
    main()
