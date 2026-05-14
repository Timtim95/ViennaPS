from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .io_utils import ensure_directory, load_yaml, save_dataframe, write_yaml
except ImportError:  # pragma: no cover
    from io_utils import ensure_directory, load_yaml, save_dataframe, write_yaml


SUMMARY_OBSERVABLES = {
    "first_si_exposure_time_s": ("endpoint", "s"),
    "overetch_stop_time_s": ("endpoint", "s"),
    "final_process_time_s": ("endpoint", "s"),
    "final_oxide_clear_pct_mean_window": ("oxide_clear", "pct"),
    "final_oxide_clear_pct_max_window": ("oxide_clear", "pct"),
    "final_oxide_remaining_mean_nm": ("oxide_remaining", "nm"),
    "final_oxide_remaining_min_nm": ("oxide_remaining", "nm"),
    "final_silicon_recess_max_nm": ("silicon_recess", "nm"),
    "final_microtrench_depth_max_nm": ("microtrench", "nm"),
    "final_microtrench_depth_mean_nm": ("microtrench", "nm"),
    "final_microtrench_confidence_mean": ("microtrench_confidence", "fraction"),
    "oxide_etch_rate_A_per_s_mean_window": ("etch_rate", "A/s"),
}


def calibration_observables_from_summary(summary: dict[str, Any], *, case_id: str = "") -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    transport_scores = summary.get("transport_scores", {}) or {}
    metric_confidence = float(transport_scores.get("metric_confidence_score", 1.0) or 1.0)
    case = case_id or str(summary.get("case_id", ""))

    for key, (category, units) in SUMMARY_OBSERVABLES.items():
        value = summary.get(key)
        rows.append(
            {
                "case_id": case,
                "observable_class": "calibration",
                "observable": key,
                "category": category,
                "value": value,
                "units": units,
                "confidence": metric_confidence if value is not None else 0.0,
                "source": "pcm_endpoint_summary.yaml",
                "interpretation_status": "geometry_or_endpoint_calibration_observable",
            }
        )

    for label, length_nm in (summary.get("final_material_surface_lengths_nm", {}) or {}).items():
        rows.append(
            {
                "case_id": case,
                "observable_class": "calibration",
                "observable": f"final_material_surface_length_{label}_nm",
                "category": "material_surface_length",
                "value": length_nm,
                "units": "nm",
                "confidence": metric_confidence,
                "source": "native surface mesh material line lengths",
                "interpretation_status": "geometry_calibration_observable",
            }
        )

    return pd.DataFrame(rows)


def window_calibration_observables(window_timeline_csv: Path | str, *, case_id: str = "") -> pd.DataFrame:
    path = Path(window_timeline_csv)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame()
    final_step = df["step_index"].max() if "step_index" in df.columns else None
    final_df = df[df["step_index"] == final_step].copy() if final_step is not None else df.copy()
    rows: list[dict[str, Any]] = []
    for row in final_df.itertuples(index=False):
        row_dict = row._asdict()
        window_id = str(row_dict.get("window_id", "unknown"))
        group = str(row_dict.get("group", "unknown"))
        role = str(row_dict.get("role", "unknown"))
        confidence = float(row_dict.get("metric_confidence", 0.5) or 0.5)
        for column, units in [
            ("oxide_remaining_mean_nm", "nm"),
            ("oxide_remaining_min_nm", "nm"),
            ("oxide_removed_mean_nm", "nm"),
            ("oxide_clear_pct", "pct"),
            ("silicon_recess_mean_nm", "nm"),
            ("silicon_recess_max_nm", "nm"),
            ("silicon_recess_edge_mean_nm", "nm"),
            ("silicon_recess_edge_max_nm", "nm"),
            ("silicon_recess_center_mean_nm", "nm"),
            ("silicon_recess_center_max_nm", "nm"),
            ("microtrench_depth_nm", "nm"),
            ("microtrench_edge_to_center_ratio", "ratio"),
            ("microtrench_confidence", "fraction"),
        ]:
            if column not in row_dict:
                continue
            rows.append(
                {
                    "case_id": case_id,
                    "observable_class": "calibration_window",
                    "observable": column,
                    "category": "window_geometry_endpoint",
                    "window_id": window_id,
                    "group": group,
                    "role": role,
                    "value": row_dict[column],
                    "units": units,
                    "confidence": confidence,
                    "source": str(path.resolve()),
                    "interpretation_status": "sampled_native_geometry_calibration_observable",
                }
            )
    return pd.DataFrame(rows)


def write_calibration_observable_outputs(run_dir: Path | str, *, case_id: str = "") -> dict[str, str]:
    run_path = Path(run_dir)
    summary_path = run_path / "pcm_endpoint_summary.yaml"
    summary = load_yaml(summary_path)
    case = case_id or str(summary.get("case_id", run_path.name))
    output = ensure_directory(run_path / "calibration_observables")
    summary_df = calibration_observables_from_summary(summary, case_id=case)

    window_csv = summary.get("outputs", {}).get("pcm_endpoint_window_timeline_csv")
    window_df = window_calibration_observables(window_csv, case_id=case) if window_csv else pd.DataFrame()
    combined = pd.concat([summary_df, window_df], ignore_index=True) if not window_df.empty else summary_df

    summary_out = output / "calibration_observables.csv"
    manifest_out = output / "calibration_observables_manifest.yaml"
    save_dataframe(combined, summary_out)
    write_yaml(
        {
            "mode": "calibration_observables",
            "case_id": case,
            "source_summary_yaml": str(summary_path.resolve()),
            "outputs": {"calibration_observables_csv": str(summary_out.resolve())},
            "guardrails": [
                "Calibration observables are measured from native geometry summaries.",
                "They are separate from transport observables used for physics auditing.",
                "Use these for calibration against SEM/CD/endpoint/OES-derived measurements.",
            ],
        },
        manifest_out,
    )
    return {
        "calibration_observables_csv": str(summary_out.resolve()),
        "calibration_observables_manifest_yaml": str(manifest_out.resolve()),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standardize calibration/profile observables from native endpoint outputs.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--case-id", type=str, default="")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    outputs = write_calibration_observable_outputs(args.run_dir, case_id=args.case_id)
    print("Calibration observables written:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
