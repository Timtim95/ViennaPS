from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from io_utils import ensure_directory, save_dataframe, write_text


ROOT = Path(__file__).resolve().parents[1]


def load_profile_points(path: Path | str) -> pd.DataFrame:
    input_path = Path(path)
    if input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path)
        if "x_nm" not in df.columns or "z_nm" not in df.columns:
            raise ValueError(f"Profile CSV must include x_nm and z_nm columns: {input_path}")
        if "point_order" not in df.columns:
            df["point_order"] = list(range(len(df)))
        return df[["point_order", "x_nm", "z_nm"]].copy()

    if input_path.suffix.lower() == ".vtp":
        tree = ET.parse(input_path)
        root = tree.getroot()
        points_node = root.find(".//Points/DataArray")
        if points_node is None or points_node.text is None:
            raise ValueError(f"Could not locate point coordinates in VTP file: {input_path}")
        values = [float(value) for value in points_node.text.split()]
        point_array = np.asarray(values, dtype=float).reshape(-1, 3)
        return pd.DataFrame(
            {
                "point_order": list(range(len(point_array))),
                "x_nm": point_array[:, 0],
                "z_nm": -point_array[:, 1],
            }
        )

    raise ValueError(f"Unsupported profile format: {input_path}")


def infer_z_tolerance(df: pd.DataFrame) -> float:
    z_values = np.sort(df["z_nm"].dropna().unique())
    if len(z_values) < 2:
        return 1.0
    diffs = np.diff(z_values)
    positive = diffs[diffs > 1e-9]
    if len(positive) == 0:
        return 1.0
    return float(max(0.5, min(2.0, np.median(positive))))


def build_wall_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["z_nm", "left_x_nm", "right_x_nm", "width_nm"])
    working = df.copy()
    z_tolerance = infer_z_tolerance(working)
    working["z_bin_nm"] = np.round(working["z_nm"] / z_tolerance) * z_tolerance
    grouped = working.groupby("z_bin_nm").agg(left_x_nm=("x_nm", "min"), right_x_nm=("x_nm", "max")).reset_index()
    grouped = grouped.rename(columns={"z_bin_nm": "z_nm"})
    grouped["width_nm"] = grouped["right_x_nm"] - grouped["left_x_nm"]
    return grouped.sort_values("z_nm").reset_index(drop=True)


def summarize_profile(df: pd.DataFrame, silicon_top_nm: float) -> dict[str, Any]:
    wall_table = build_wall_table(df)
    if wall_table.empty:
        return {
            "wall_table": wall_table,
            "top_cd_nm": np.nan,
            "bottom_cd_nm": np.nan,
            "sidewall_angle_deg": np.nan,
            "silicon_recess_nm": np.nan,
            "bow_nm": np.nan,
        }

    top_row = wall_table.iloc[0]
    bottom_row = wall_table.iloc[-1]
    top_cd_nm = float(top_row["width_nm"])
    bottom_cd_nm = float(bottom_row["width_nm"])

    z = wall_table["z_nm"].to_numpy(dtype=float)
    left_x = wall_table["left_x_nm"].to_numpy(dtype=float)
    right_x = wall_table["right_x_nm"].to_numpy(dtype=float)

    left_fit = np.polyfit(z, left_x, deg=1) if len(z) >= 2 else [0.0, float(left_x[0])]
    right_fit = np.polyfit(z, right_x, deg=1) if len(z) >= 2 else [0.0, float(right_x[0])]
    avg_slope = 0.5 * (abs(float(left_fit[0])) + abs(float(right_fit[0])))
    sidewall_angle_deg = float(90.0 - math.degrees(math.atan(avg_slope)))

    left_linear = np.polyval(left_fit, z)
    right_linear = np.polyval(right_fit, z)
    bow_nm = float(max(np.max(np.abs(left_x - left_linear)), np.max(np.abs(right_x - right_linear))))
    silicon_recess_nm = float(max(0.0, float(wall_table["z_nm"].max()) - silicon_top_nm))

    return {
        "wall_table": wall_table,
        "top_cd_nm": top_cd_nm,
        "bottom_cd_nm": bottom_cd_nm,
        "sidewall_angle_deg": sidewall_angle_deg,
        "silicon_recess_nm": silicon_recess_nm,
        "bow_nm": bow_nm,
    }


def sidewall_rms_error_nm(sim_wall_table: pd.DataFrame, measured_wall_table: pd.DataFrame) -> float:
    if sim_wall_table.empty or measured_wall_table.empty:
        return float("nan")
    z_min = max(float(sim_wall_table["z_nm"].min()), float(measured_wall_table["z_nm"].min()))
    z_max = min(float(sim_wall_table["z_nm"].max()), float(measured_wall_table["z_nm"].max()))
    if z_max <= z_min:
        return float("nan")

    grid = np.linspace(z_min, z_max, 200)
    sim_left = np.interp(grid, sim_wall_table["z_nm"], sim_wall_table["left_x_nm"])
    sim_right = np.interp(grid, sim_wall_table["z_nm"], sim_wall_table["right_x_nm"])
    meas_left = np.interp(grid, measured_wall_table["z_nm"], measured_wall_table["left_x_nm"])
    meas_right = np.interp(grid, measured_wall_table["z_nm"], measured_wall_table["right_x_nm"])
    residuals = np.concatenate((sim_left - meas_left, sim_right - meas_right))
    return float(np.sqrt(np.mean(residuals**2)))


def compare_profiles(sim_df: pd.DataFrame, measured_df: pd.DataFrame, silicon_top_nm: float) -> dict[str, float | pd.DataFrame]:
    sim_summary = summarize_profile(sim_df, silicon_top_nm=silicon_top_nm)
    measured_summary = summarize_profile(measured_df, silicon_top_nm=silicon_top_nm)
    if sim_summary["wall_table"].empty or measured_summary["wall_table"].empty:
        return {
            "sidewall_rms_error_nm": float("nan"),
            "bottom_cd_error_nm": float("nan"),
            "top_cd_error_nm": float("nan"),
            "sidewall_angle_error_deg": float("nan"),
            "silicon_recess_error_nm": float("nan"),
            "bow_error_nm": float("nan"),
            "profile_similarity_score": float("nan"),
            "sim_wall_table": sim_summary["wall_table"],
            "measured_wall_table": measured_summary["wall_table"],
        }
    sidewall_rms = sidewall_rms_error_nm(sim_summary["wall_table"], measured_summary["wall_table"])

    bottom_cd_error = float(sim_summary["bottom_cd_nm"] - measured_summary["bottom_cd_nm"])
    top_cd_error = float(sim_summary["top_cd_nm"] - measured_summary["top_cd_nm"])
    sidewall_angle_error = float(sim_summary["sidewall_angle_deg"] - measured_summary["sidewall_angle_deg"])
    silicon_recess_error = float(sim_summary["silicon_recess_nm"] - measured_summary["silicon_recess_nm"])
    bow_error = float(sim_summary["bow_nm"] - measured_summary["bow_nm"])

    normalized_error = 0.0
    for value, scale in [
        (abs(sidewall_rms), 20.0),
        (abs(bottom_cd_error), 20.0),
        (abs(top_cd_error), 20.0),
        (abs(sidewall_angle_error), 5.0),
        (abs(silicon_recess_error), 10.0),
        (abs(bow_error), 20.0),
    ]:
        if not np.isnan(value):
            normalized_error += value / scale
    profile_similarity_score = float(100.0 / (1.0 + normalized_error))

    return {
        "sidewall_rms_error_nm": float(sidewall_rms),
        "bottom_cd_error_nm": bottom_cd_error,
        "top_cd_error_nm": top_cd_error,
        "sidewall_angle_error_deg": sidewall_angle_error,
        "silicon_recess_error_nm": silicon_recess_error,
        "bow_error_nm": bow_error,
        "profile_similarity_score": profile_similarity_score,
        "sim_wall_table": sim_summary["wall_table"],
        "measured_wall_table": measured_summary["wall_table"],
    }


def create_overlay_plot(sim_df: pd.DataFrame, measured_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    if sim_df.empty or measured_df.empty:
        ax.text(0.5, 0.5, "One or both profile inputs are empty.", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.plot(sim_df["x_nm"], sim_df["z_nm"], label="simulated")
        ax.plot(measured_df["x_nm"], measured_df["z_nm"], label="measured")
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("z (nm, positive downward)")
        ax.set_title("Simulated vs Measured Profile Overlay")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_profile_comparison(sim_path: Path, measured_path: Path, output_dir: Path, silicon_top_nm: float) -> dict[str, Path]:
    ensure_directory(output_dir)
    sim_df = load_profile_points(sim_path)
    measured_df = load_profile_points(measured_path)
    comparison = compare_profiles(sim_df, measured_df, silicon_top_nm=silicon_top_nm)

    create_overlay_plot(sim_df, measured_df, output_dir / "overlay_profile.png")
    metrics_df = pd.DataFrame(
        [
            {
                "sidewall_rms_error_nm": comparison["sidewall_rms_error_nm"],
                "bottom_cd_error_nm": comparison["bottom_cd_error_nm"],
                "top_cd_error_nm": comparison["top_cd_error_nm"],
                "sidewall_angle_error_deg": comparison["sidewall_angle_error_deg"],
                "silicon_recess_error_nm": comparison["silicon_recess_error_nm"],
                "bow_error_nm": comparison["bow_error_nm"],
                "profile_similarity_score": comparison["profile_similarity_score"],
            }
        ]
    )
    save_dataframe(metrics_df, output_dir / "profile_error_metrics.csv")

    notes = "\n".join(
        [
            "Profile comparison notes",
            "",
            f"Simulated input: {sim_path}",
            f"Measured input: {measured_path}",
            f"Silicon top reference for recess comparison: {silicon_top_nm} nm",
            "Assumption: wall widths are extracted by binning points in z and taking left/right extrema at each depth.",
            "Profile similarity score uses a simple normalized error aggregation and should be treated as a ranking aid, not a validation certificate.",
        ]
    )
    write_text(notes, output_dir / "profile_comparison_notes.txt")
    return {
        "overlay": output_dir / "overlay_profile.png",
        "metrics": output_dir / "profile_error_metrics.csv",
        "notes": output_dir / "profile_comparison_notes.txt",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a simulated line-opening cross-section against a digitized SEM or profile trace.")
    parser.add_argument("--sim", type=str, required=True, help="Simulated profile CSV or VTP path.")
    parser.add_argument("--measured", type=str, required=True, help="Measured or digitized profile CSV path.")
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "results" / "profile_comparison"))
    parser.add_argument("--silicon-top-nm", type=float, default=370.0)
    args = parser.parse_args()

    outputs = run_profile_comparison(
        sim_path=Path(args.sim),
        measured_path=Path(args.measured),
        output_dir=Path(args.output_dir),
        silicon_top_nm=float(args.silicon_top_nm),
    )
    print(f"Overlay written to {outputs['overlay']}")
    print(f"Metrics written to {outputs['metrics']}")


if __name__ == "__main__":
    main()
