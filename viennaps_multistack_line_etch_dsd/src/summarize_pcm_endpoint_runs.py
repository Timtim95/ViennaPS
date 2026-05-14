from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import ensure_directory, save_dataframe, write_text


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {path}")
    return data


def _find_endpoint_run_roots(root: Path) -> list[Path]:
    return sorted(path.parent for path in root.rglob("pcm_endpoint_summary.yaml"))


def summarize_endpoint_runs(run_roots: list[Path], output_dir: Path) -> dict[str, Path]:
    output_dir = ensure_directory(output_dir)
    summary_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []

    for run_root in run_roots:
        summary_path = run_root / "pcm_endpoint_summary.yaml"
        timeline_path = run_root / "pcm_endpoint_timeline.csv"
        window_path = run_root / "pcm_endpoint_window_timeline.csv"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing endpoint summary: {summary_path}")
        if not timeline_path.exists():
            raise FileNotFoundError(f"Missing endpoint timeline: {timeline_path}")
        if not window_path.exists():
            raise FileNotFoundError(f"Missing endpoint window timeline: {window_path}")

        summary = _load_yaml(summary_path)
        scores = summary.get("transport_scores") or {}
        process = summary.get("process") or {}
        outputs = summary.get("outputs") or {}
        final_flux = outputs.get("final_flux_outputs") or {}
        timeline_df = pd.read_csv(timeline_path)
        final_step = int(timeline_df.iloc[-1]["step_index"])
        window_df = pd.read_csv(window_path)
        final_windows = window_df[window_df["step_index"].astype(int) == final_step]

        case_label = str(summary.get("case_id", run_root.name))
        run_label = run_root.name
        summary_rows.append(
            {
                "run_label": run_label,
                "case_id": case_label,
                "layout_id": summary.get("layout_id"),
                "mode": summary.get("mode"),
                "process_model_name": summary.get("process_model_name"),
                "process_apply_called": bool(summary.get("process_apply_called", False)),
                "calculate_flux_called": bool(summary.get("calculate_flux_called", False)),
                "passivationFlux": process.get("passivationFlux"),
                "ionFlux": process.get("ionFlux"),
                "etchantFlux": process.get("etchantFlux"),
                "meanEnergy_eV": process.get("meanEnergy_eV"),
                "sigmaEnergy_eV": process.get("sigmaEnergy_eV"),
                "first_si_exposure_time_s": summary.get("first_si_exposure_time_s"),
                "final_process_time_s": summary.get("final_process_time_s"),
                "oxide_etch_rate_A_per_s_mean_window": summary.get("oxide_etch_rate_A_per_s_mean_window"),
                "final_oxide_clear_pct_mean_window": summary.get("final_oxide_clear_pct_mean_window"),
                "final_oxide_clear_pct_max_window": summary.get("final_oxide_clear_pct_max_window"),
                "final_oxide_remaining_mean_nm": summary.get("final_oxide_remaining_mean_nm"),
                "final_oxide_remaining_min_nm": summary.get("final_oxide_remaining_min_nm"),
                "final_silicon_recess_max_nm": summary.get("final_silicon_recess_max_nm"),
                "dense_to_open_oxide_removed_delta_nm": scores.get("dense_to_open_oxide_removed_delta_nm"),
                "dense_to_iso_oxide_removed_delta_nm": scores.get("dense_to_iso_oxide_removed_delta_nm"),
                "geometry_loading_divergence_score": scores.get("geometry_loading_divergence_score"),
                "dense_iso_ionEnhanced_divergence": scores.get("dense_iso_ionEnhanced_divergence"),
                "polymer_divergence": scores.get("polymer_divergence"),
                "bottom_to_sidewall_ionEnhanced_ratio": scores.get("bottom_to_sidewall_ionEnhanced_ratio"),
                "confidence_score": scores.get("confidence_score"),
                "surface_pvd": outputs.get("endpoint_surface_timeseries"),
                "volume_pvd": outputs.get("endpoint_volume_timeseries"),
                "final_surface_vtp": outputs.get("final_surface_vtp"),
                "final_volume_vtu": outputs.get("final_volume_vtu"),
                "final_flux_vtp": final_flux.get("flux_mesh_vtp"),
                "summary_yaml": str(summary_path.resolve()),
            }
        )

        for group, group_df in final_windows.groupby("group"):
            group_rows.append(
                {
                    "run_label": run_label,
                    "case_id": case_label,
                    "layout_id": summary.get("layout_id"),
                    "group": str(group),
                    "passivationFlux": process.get("passivationFlux"),
                    "final_process_time_s": summary.get("final_process_time_s"),
                    "oxide_remaining_mean_nm": float(group_df["oxide_remaining_mean_nm"].mean()),
                    "oxide_remaining_min_nm": float(group_df["oxide_remaining_min_nm"].min()),
                    "oxide_removed_mean_nm": float(group_df["oxide_removed_mean_nm"].mean()),
                    "oxide_clear_pct_mean": float(group_df["oxide_clear_pct"].mean()),
                    "silicon_recess_max_nm": float(group_df["silicon_recess_max_nm"].max()),
                    "metric_confidence_mean": float(group_df["metric_confidence"].mean()),
                }
            )

    summary_csv = output_dir / "pcm_endpoint_summary_comparison.csv"
    by_group_csv = output_dir / "pcm_endpoint_by_group_comparison.csv"
    save_dataframe(pd.DataFrame(summary_rows), summary_csv)
    save_dataframe(pd.DataFrame(group_rows), by_group_csv)
    write_text(
        "\n".join(
            [
                "# Native PCM Endpoint Comparison",
                "",
                "Generated from `pcm_endpoint_summary.yaml`, `pcm_endpoint_timeline.csv`, and `pcm_endpoint_window_timeline.csv` files.",
                "All included runs are expected to be native ViennaPS `Process.apply()` outputs.",
                "",
                f"- summary: {summary_csv.resolve()}",
                f"- by_group: {by_group_csv.resolve()}",
            ]
        )
        + "\n",
        output_dir / "README.md",
    )
    return {"summary_csv": summary_csv, "by_group_csv": by_group_csv}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize native PCM endpoint runs.")
    parser.add_argument(
        "--run-root",
        action="append",
        default=[],
        help="Endpoint run directory. May be repeated. If omitted, scans runs/native_pcm_endpoint.",
    )
    parser.add_argument(
        "--scan-root",
        type=str,
        default=str(ROOT / "runs" / "native_pcm_endpoint"),
        help="Root scanned when no --run-root values are provided.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "results" / "pcm_transport" / "endpoint_comparison"),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_roots = [Path(value) for value in args.run_root]
    if not run_roots:
        run_roots = _find_endpoint_run_roots(Path(args.scan_root))
    outputs = summarize_endpoint_runs(run_roots, Path(args.output_dir))
    print(f"Endpoint comparison summary: {outputs['summary_csv']}")
    print(f"Endpoint comparison by group: {outputs['by_group_csv']}")


if __name__ == "__main__":
    main()
