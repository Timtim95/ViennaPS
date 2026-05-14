from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from io_utils import load_yaml, save_dataframe


FACTOR_ORDER = [
    "N2",
    "CHF3_CF4_ratio",
    "RF_power",
    "pressure_mTorr",
    "Ar",
    "bias",
]


FALLBACK_CODED_MATRIX = [
    [0, 0, 0, 0, 0, 0],
    [-1, -1, -1, -1, -1, -1],
    [-1, -1, 1, 1, 1, 1],
    [-1, 1, -1, 1, 1, -1],
    [-1, 1, 1, -1, -1, 1],
    [1, -1, -1, 1, -1, 1],
    [1, -1, 1, -1, 1, -1],
    [1, 1, -1, -1, 1, 1],
    [1, 1, 1, 1, -1, -1],
    [-1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, -1],
    [0, -1, 0, 0, 1, 0],
    [0, 1, 0, 0, -1, 0],
    [0, 0, -1, 1, 0, 0],
    [0, 0, 1, -1, 0, 0],
    [0, 0, 0, -1, 1, 0],
    [0, 0, 0, 1, -1, 0],
]


def map_coded_to_real(coded_value: int, factor_cfg: dict[str, float]) -> float:
    mapping = {
        -1: factor_cfg["low"],
        0: factor_cfg["center"],
        1: factor_cfg["high"],
    }
    return float(mapping[int(coded_value)])


def generate_design() -> pd.DataFrame:
    sweep_cfg = load_yaml(ROOT / "config" / "sweep_factors.yaml")
    factors = sweep_cfg["factors"]
    rows: list[dict[str, float | int]] = []

    for run_index, coded_row in enumerate(FALLBACK_CODED_MATRIX, start=1):
        row: dict[str, float | int] = {"run_id": run_index}
        for factor_name, coded_value in zip(FACTOR_ORDER, coded_row):
            row[factor_name] = map_coded_to_real(coded_value, factors[factor_name])
            row[f"coded_{factor_name}"] = int(coded_value)
        rows.append(row)

    df = pd.DataFrame(rows)
    validate_design(df, factors, target_runs=int(sweep_cfg["design"]["target_runs"]))
    return df


def validate_design(df: pd.DataFrame, factors: dict[str, dict[str, float]], target_runs: int) -> None:
    required_columns = ["run_id", *FACTOR_ORDER, *[f"coded_{name}" for name in FACTOR_ORDER]]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Design is missing required columns: {missing}")

    if len(df) != target_runs:
        raise ValueError(f"Expected exactly {target_runs} runs, found {len(df)}")

    for factor_name in FACTOR_ORDER:
        allowed_real_values = {
            float(factors[factor_name]["low"]),
            float(factors[factor_name]["center"]),
            float(factors[factor_name]["high"]),
        }
        if not set(df[factor_name].astype(float).tolist()).issubset(allowed_real_values):
            raise ValueError(f"Factor {factor_name} contains real values outside its allowed low/center/high levels.")

        observed_coded = set(df[f"coded_{factor_name}"].astype(int).tolist())
        if observed_coded != {-1, 0, 1}:
            raise ValueError(f"Factor {factor_name} does not represent all coded levels -1, 0, +1.")

    center_mask = (df[[f"coded_{name}" for name in FACTOR_ORDER]] == 0).all(axis=1)
    if center_mask.sum() < 1:
        raise ValueError("Design must include at least one center run.")


def main() -> None:
    output_path = ROOT / "designs" / "dsd_17_runs.csv"
    df = generate_design()
    save_dataframe(df, output_path)
    print(f"Saved DSD-style custom screening matrix with {len(df)} runs to {output_path}")


if __name__ == "__main__":
    main()
