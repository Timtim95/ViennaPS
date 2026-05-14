from __future__ import annotations

import argparse
import traceback
from pathlib import Path

import pandas as pd

from io_utils import ensure_directory, save_dataframe
from run_single_case import run_case


ROOT = Path(__file__).resolve().parents[1]


def run_sweep(design_path: Path, output_root: Path, results_dir: Path, use_viennaps: str | bool = "auto", plot: bool = False) -> dict[str, Path]:
    ensure_directory(output_root)
    ensure_directory(results_dir)

    design_df = pd.read_csv(design_path)
    summary_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, object]] = []

    for _, row in design_df.iterrows():
        run_id_value = int(row["run_id"])
        run_folder = output_root / f"run_{run_id_value:03d}"
        recipe = {
            "N2": float(row["N2"]),
            "CHF3_CF4_ratio": float(row["CHF3_CF4_ratio"]),
            "RF_power": float(row["RF_power"]),
            "pressure_mTorr": float(row["pressure_mTorr"]),
            "Ar": float(row["Ar"]),
            "bias": float(row["bias"]),
        }
        try:
            result = run_case(
                recipe=recipe,
                run_id=f"{run_id_value:03d}",
                output_dir=run_folder,
                use_viennaps=use_viennaps,
                plot=plot,
            )
            summary_rows.append(result["metrics"])
            print(f"Run {run_id_value:03d} completed.")
        except Exception as exc:
            failure_rows.append(
                {
                    "run_id": run_id_value,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"Run {run_id_value:03d} failed: {exc}")

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values("run_id")
    summary_path = results_dir / "summary_metrics.csv"
    save_dataframe(summary_df, summary_path)

    ranked_df = summary_df.sort_values("process_score", ascending=False) if not summary_df.empty else summary_df
    ranked_path = results_dir / "ranked_profiles.csv"
    save_dataframe(ranked_df, ranked_path)

    failed_df = pd.DataFrame(failure_rows, columns=["run_id", "error", "traceback"])
    failed_path = results_dir / "failed_runs.csv"
    save_dataframe(failed_df, failed_path)

    return {
        "summary_metrics": summary_path,
        "ranked_profiles": ranked_path,
        "failed_runs": failed_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full multistack line etch sweep.")
    parser.add_argument("--design", type=str, default=str(ROOT / "designs" / "dsd_17_runs.csv"))
    parser.add_argument("--output-root", type=str, default=str(ROOT / "runs"))
    parser.add_argument("--results", type=str, default=str(ROOT / "results"))
    parser.add_argument("--use-viennaps", type=str, default="auto", choices=["true", "false", "auto"])
    parser.add_argument("--plot", type=str, default="false", choices=["true", "false"])
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    outputs = run_sweep(
        design_path=Path(args.design),
        output_root=Path(args.output_root),
        results_dir=Path(args.results),
        use_viennaps=args.use_viennaps,
        plot=args.plot.lower() == "true",
    )
    print(f"Summary saved to {outputs['summary_metrics']}")
    print(f"Ranked profiles saved to {outputs['ranked_profiles']}")
    print(f"Failure log saved to {outputs['failed_runs']}")


if __name__ == "__main__":
    main()
