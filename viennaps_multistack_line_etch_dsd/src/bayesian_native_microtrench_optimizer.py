from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from calibration_observables import write_calibration_observable_outputs
from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml
from plot_microtrench_sidewall_gouge import plot_sidewall_gouge
from run_native_pcm_endpoint_case import run_native_pcm_endpoint_case
from transport_observables import write_transport_outputs_from_run_dir


@dataclass(frozen=True)
class ParamSpec:
    name: str
    low: float
    high: float
    kind: str = "continuous"


PARAMETERS: tuple[ParamSpec, ...] = (
    ParamSpec("ionFlux", 24.0, 58.0),
    ParamSpec("etchantFlux", 48.0, 90.0),
    ParamSpec("passivationFlux", 0.05, 1.40),
    ParamSpec("meanEnergy_eV", 90.0, 180.0),
    ParamSpec("sigmaEnergy_eV", 2.0, 18.0),
    ParamSpec("ionExponent", 35.0, 340.0),
    ParamSpec("max_reflections", 0.0, 8.0, "integer"),
    ParamSpec("silicon_beta_p", 0.12, 0.40),
    ParamSpec("silicon_Eth_sp", 7.0, 20.0),
    ParamSpec("overetch_fraction", 0.20, 1.35),
)


def _finite(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _candidate_to_dict(vector: np.ndarray) -> dict[str, float]:
    candidate: dict[str, float] = {}
    for spec, value in zip(PARAMETERS, vector):
        if spec.kind == "integer":
            candidate[spec.name] = float(int(round(float(value))))
        else:
            candidate[spec.name] = float(value)
    return candidate


def _clip_candidate(candidate: dict[str, float]) -> dict[str, float]:
    clipped: dict[str, float] = {}
    for spec in PARAMETERS:
        value = min(spec.high, max(spec.low, float(candidate[spec.name])))
        if spec.kind == "integer":
            value = float(int(round(value)))
        clipped[spec.name] = value
    return clipped


def _case_config(base_config: dict[str, Any], candidate: dict[str, float], args: argparse.Namespace) -> dict[str, Any]:
    geometry: dict[str, Any] = {}
    if args.grid_delta_nm is not None:
        geometry["grid_delta_nm"] = float(args.grid_delta_nm)
    if args.domain_width_nm is not None:
        geometry["domain_width_nm"] = float(args.domain_width_nm)

    overrides: dict[str, Any] = {
        "process": {
            "ionFlux": candidate["ionFlux"],
            "etchantFlux": candidate["etchantFlux"],
            "passivationFlux": candidate["passivationFlux"],
            "meanEnergy_eV": candidate["meanEnergy_eV"],
            "sigmaEnergy_eV": candidate["sigmaEnergy_eV"],
            "ionExponent": candidate["ionExponent"],
        },
        "solver": {
            "rays_per_point": int(args.rays_per_point),
            "max_reflections": int(candidate["max_reflections"]),
        },
        "materials": {
            "OXIDE": {"beta_p": 0.10, "Eth_sp": 12.0},
            "SILICON": {
                "beta_p": candidate["silicon_beta_p"],
                "Eth_sp": candidate["silicon_Eth_sp"],
            },
            "SOC": {"beta_p": min(0.36, candidate["silicon_beta_p"] * 1.10), "Eth_sp": 12.0},
            "SIARC": {"beta_p": min(0.32, candidate["silicon_beta_p"] * 0.90), "Eth_sp": 10.0},
        },
    }
    if geometry:
        overrides["geometry"] = geometry
    if args.num_threads is not None:
        overrides["solver"]["num_threads"] = int(args.num_threads)
    if args.flux_engine is not None:
        overrides["solver"]["flux_engine"] = str(args.flux_engine)
    return deep_merge_dicts(base_config, overrides)


def _read_candidate_from_run(run_dir: Path) -> dict[str, float] | None:
    config_path = run_dir / "native_pcm_config.yaml"
    summary_path = run_dir / "pcm_endpoint_summary.yaml"
    if not config_path.exists() or not summary_path.exists():
        return None
    config = load_yaml(config_path)
    summary = load_yaml(summary_path)
    process = config.get("process", {})
    solver = config.get("solver", {})
    silicon = config.get("materials", {}).get("SILICON", {})
    candidate = {
        "ionFlux": _finite(process.get("ionFlux")),
        "etchantFlux": _finite(process.get("etchantFlux")),
        "passivationFlux": _finite(process.get("passivationFlux")),
        "meanEnergy_eV": _finite(process.get("meanEnergy_eV")),
        "sigmaEnergy_eV": _finite(process.get("sigmaEnergy_eV")),
        "ionExponent": _finite(process.get("ionExponent")),
        "max_reflections": _finite(solver.get("max_reflections"), 1.0),
        "silicon_beta_p": _finite(silicon.get("beta_p")),
        "silicon_Eth_sp": _finite(silicon.get("Eth_sp")),
        "overetch_fraction": _finite(summary.get("overetch_fraction")),
    }
    if any(not math.isfinite(value) for value in candidate.values()):
        return None
    return _clip_candidate(candidate)


def _objective_from_row(row: pd.Series, max_recess_nm: float) -> float:
    sidewall = _finite(row.get("strongest_sidewall_gouge_nm", row.get("strongest_microtrench_depth_nm")), 0.0)
    recess = _finite(row.get("final_silicon_recess_max_nm"), 0.0)
    clear_pct = _finite(row.get("final_oxide_clear_pct_max_window"), 0.0)
    confidence = _finite(row.get("strongest_microtrench_confidence"), _finite(row.get("final_microtrench_confidence_mean"), 0.0))
    penalty = 0.0
    if clear_pct < 95.0:
        penalty += (95.0 - clear_pct) * 0.20
    if recess > max_recess_nm:
        penalty += (recess - max_recess_nm) * 0.10
    if confidence < 0.75:
        penalty += (0.75 - confidence) * 10.0
    return float(sidewall - penalty)


def load_observations(seed_summaries: list[Path], max_recess_nm: float) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in seed_summaries if path.exists()]
    if not frames:
        return pd.DataFrame()
    summary = pd.concat(frames, ignore_index=True)
    rows: list[dict[str, Any]] = []
    for _, row in summary.iterrows():
        run_dir = Path(str(row.get("run_dir", "")))
        candidate = _read_candidate_from_run(run_dir)
        if candidate is None:
            continue
        record = {**candidate}
        record.update(
            {
                "case_id": str(row.get("case_id", "")),
                "run_dir": str(run_dir.resolve()),
                "sidewall_gouge_nm": _finite(row.get("strongest_sidewall_gouge_nm", row.get("strongest_microtrench_depth_nm")), 0.0),
                "final_silicon_recess_max_nm": _finite(row.get("final_silicon_recess_max_nm"), 0.0),
                "final_oxide_clear_pct_max_window": _finite(row.get("final_oxide_clear_pct_max_window"), 0.0),
                "objective": _objective_from_row(row, max_recess_nm=max_recess_nm),
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def _vectorize(df: pd.DataFrame) -> np.ndarray:
    return df[[spec.name for spec in PARAMETERS]].astype(float).to_numpy()


def _sample_candidates(rng: np.random.Generator, n: int) -> pd.DataFrame:
    columns: dict[str, np.ndarray] = {}
    for spec in PARAMETERS:
        if spec.kind == "integer":
            columns[spec.name] = rng.integers(int(spec.low), int(spec.high) + 1, size=n).astype(float)
        else:
            columns[spec.name] = rng.uniform(spec.low, spec.high, size=n)
    return pd.DataFrame(columns)


def _sample_from_ranges(rng: np.random.Generator, n: int, ranges: dict[str, tuple[float, float]]) -> pd.DataFrame:
    columns: dict[str, np.ndarray] = {}
    for spec in PARAMETERS:
        low, high = ranges.get(spec.name, (spec.low, spec.high))
        low = max(spec.low, float(low))
        high = min(spec.high, float(high))
        if spec.kind == "integer":
            columns[spec.name] = rng.integers(int(round(low)), int(round(high)) + 1, size=n).astype(float)
        else:
            columns[spec.name] = rng.uniform(low, high, size=n)
    return pd.DataFrame(columns)


def _sample_local_around_best(rng: np.random.Generator, observations: pd.DataFrame, n: int, top_k: int) -> pd.DataFrame:
    if observations.empty:
        return _sample_candidates(rng, n)
    ranked = observations.sort_values("objective", ascending=False).head(max(1, top_k)).reset_index(drop=True)
    centers = _vectorize(ranked)
    weights = ranked["objective"].astype(float).to_numpy()
    weights = weights - np.nanmin(weights) + 1.0
    weights = weights / weights.sum()
    selected = rng.choice(np.arange(len(centers)), size=n, replace=True, p=weights)
    lows = np.array([spec.low for spec in PARAMETERS], dtype=float)
    highs = np.array([spec.high for spec in PARAMETERS], dtype=float)
    spans = highs - lows
    # Tighter around known high-value regimes, but still wide enough to learn.
    sigma = spans * np.array([0.10, 0.12, 0.16, 0.10, 0.12, 0.10, 0.22, 0.16, 0.14, 0.14], dtype=float)
    samples = centers[selected] + rng.normal(0.0, sigma, size=(n, len(PARAMETERS)))
    samples = np.clip(samples, lows, highs)
    df = pd.DataFrame(samples, columns=[spec.name for spec in PARAMETERS])
    for spec in PARAMETERS:
        if spec.kind == "integer":
            df[spec.name] = df[spec.name].round().astype(float)
    return df


def _sample_physics_biased_candidates(rng: np.random.Generator, observations: pd.DataFrame, n: int) -> pd.DataFrame:
    """Mixture sampler biased toward physically plausible microtrench regimes.

    The prior is intentionally about experiment selection only. It does not alter
    ViennaPS geometry or inject a notch; native Process.apply() remains the only
    profile evolution path.
    """

    n_global = max(1, int(0.20 * n))
    n_directional = max(1, int(0.35 * n))
    n_low_poly = max(1, int(0.15 * n))
    n_local = max(1, n - n_global - n_directional - n_low_poly)

    directional_prior = {
        "ionFlux": (34.0, 55.0),
        "etchantFlux": (50.0, 78.0),
        "passivationFlux": (0.18, 0.95),
        "meanEnergy_eV": (120.0, 165.0),
        "sigmaEnergy_eV": (2.0, 7.0),
        "ionExponent": (170.0, 340.0),
        "max_reflections": (0.0, 8.0),
        "silicon_beta_p": (0.14, 0.28),
        "silicon_Eth_sp": (8.0, 16.0),
        "overetch_fraction": (0.55, 1.20),
    }
    low_poly_prior = {
        "ionFlux": (30.0, 50.0),
        "etchantFlux": (58.0, 88.0),
        "passivationFlux": (0.05, 0.45),
        "meanEnergy_eV": (110.0, 155.0),
        "sigmaEnergy_eV": (3.0, 10.0),
        "ionExponent": (80.0, 240.0),
        "max_reflections": (0.0, 8.0),
        "silicon_beta_p": (0.16, 0.34),
        "silicon_Eth_sp": (7.0, 14.0),
        "overetch_fraction": (0.55, 1.25),
    }

    frames = [
        _sample_candidates(rng, n_global),
        _sample_from_ranges(rng, n_directional, directional_prior),
        _sample_from_ranges(rng, n_low_poly, low_poly_prior),
        _sample_local_around_best(rng, observations, n_local, top_k=4),
    ]
    return pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)


def _normalized_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lows = np.array([spec.low for spec in PARAMETERS], dtype=float)
    highs = np.array([spec.high for spec in PARAMETERS], dtype=float)
    scale = np.maximum(highs - lows, 1.0e-9)
    return np.sqrt(np.sum(((a[:, None, :] - b[None, :, :]) / scale) ** 2, axis=2))


def propose_next_candidates(
    observations: pd.DataFrame,
    n_candidates: int,
    candidate_pool_size: int,
    random_seed: int,
    xi: float,
    min_distance: float,
    candidate_mode: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    if candidate_mode == "physics_biased":
        pool = _sample_physics_biased_candidates(rng, observations, candidate_pool_size)
    elif candidate_mode == "uniform":
        pool = _sample_candidates(rng, candidate_pool_size)
    else:
        raise ValueError(f"Unknown candidate mode: {candidate_mode}")
    if observations.empty or len(observations) < 3:
        pool["acquisition"] = rng.random(len(pool))
        return pool.sort_values("acquisition", ascending=False).head(n_candidates).reset_index(drop=True)

    x_obs = _vectorize(observations)
    y_obs = observations["objective"].astype(float).to_numpy()
    x_pool = _vectorize(pool)

    distances = _normalized_distance(x_pool, x_obs).min(axis=1)
    pool = pool[distances >= min_distance].copy()
    x_pool = _vectorize(pool)
    if pool.empty:
        raise RuntimeError("No candidates remain after duplicate-distance filtering.")

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_obs)
    x_eval = scaler.transform(x_pool)
    kernel = ConstantKernel(1.0, (0.1, 10.0)) * Matern(length_scale=np.ones(x_train.shape[1]), nu=2.5) + WhiteKernel(
        noise_level=1.0e-3, noise_level_bounds=(1.0e-6, 1.0)
    )
    model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=8, random_state=random_seed)
    model.fit(x_train, y_obs)
    mu, sigma = model.predict(x_eval, return_std=True)
    best = float(np.max(y_obs))
    improvement = mu - best - xi
    z = np.divide(improvement, sigma, out=np.zeros_like(improvement), where=sigma > 1.0e-12)
    expected_improvement = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    expected_improvement = np.maximum(expected_improvement, 0.0)

    pool["predicted_objective_mean"] = mu
    pool["predicted_objective_std"] = sigma
    pool["acquisition"] = expected_improvement
    return pool.sort_values("acquisition", ascending=False).head(n_candidates).reset_index(drop=True)


def _summary_row(
    case_id: str,
    candidate: dict[str, float],
    run_dir: Path,
    summary: dict[str, Any],
    transport_outputs: dict[str, str],
    calibration_outputs: dict[str, str],
    max_recess_nm: float,
) -> dict[str, Any]:
    timeline = pd.read_csv(summary["outputs"]["pcm_endpoint_window_timeline_csv"])
    final_step = int(timeline["step_index"].max()) if not timeline.empty else -1
    final_df = timeline[timeline["step_index"] == final_step].copy() if final_step >= 0 else pd.DataFrame()
    if final_df.empty:
        strongest: dict[str, Any] = {}
    else:
        strongest = final_df.sort_values(
            ["microtrench_depth_nm", "microtrench_confidence", "oxide_clear_pct"],
            ascending=[False, False, False],
        ).iloc[0].to_dict()

    row = {
        "case_id": case_id,
        "mode": summary.get("mode"),
        "process_apply_called": bool(summary.get("process_apply_called", False)),
        "calculate_flux_called": bool(summary.get("calculate_flux_called", False)),
        "final_process_time_s": summary.get("final_process_time_s"),
        "first_si_exposure_time_s": summary.get("first_si_exposure_time_s"),
        "oxide_etch_rate_A_per_s_mean_window": summary.get("oxide_etch_rate_A_per_s_mean_window"),
        "final_oxide_clear_pct_max_window": summary.get("final_oxide_clear_pct_max_window"),
        "final_silicon_recess_max_nm": summary.get("final_silicon_recess_max_nm"),
        "final_microtrench_depth_max_nm": summary.get("final_microtrench_depth_max_nm"),
        "final_sidewall_gouge_max_nm": summary.get("final_microtrench_depth_max_nm"),
        "final_microtrench_confidence_mean": summary.get("final_microtrench_confidence_mean"),
        "strongest_microtrench_window_id": strongest.get("window_id", ""),
        "strongest_microtrench_group": strongest.get("group", ""),
        "strongest_microtrench_depth_nm": strongest.get("microtrench_depth_nm", float("nan")),
        "strongest_sidewall_gouge_nm": strongest.get("microtrench_depth_nm", float("nan")),
        "strongest_microtrench_edge_recess_nm": strongest.get("silicon_recess_edge_max_nm", float("nan")),
        "strongest_microtrench_center_recess_nm": strongest.get("silicon_recess_center_mean_nm", float("nan")),
        "strongest_microtrench_oxide_clear_pct": strongest.get("oxide_clear_pct", float("nan")),
        "strongest_microtrench_confidence": strongest.get("microtrench_confidence", float("nan")),
        "run_dir": str(run_dir.resolve()),
        **candidate,
        **transport_outputs,
        **calibration_outputs,
    }
    row["objective"] = _objective_from_row(pd.Series(row), max_recess_nm=max_recess_nm)
    return row


def run_bo(args: argparse.Namespace) -> dict[str, Path]:
    results_dir = ensure_directory(args.results)
    output_root = ensure_directory(args.output_root)
    base_config = load_yaml(args.config)
    seed_summaries = [Path(path) for path in args.seed_summary]
    observations = load_observations(seed_summaries, max_recess_nm=float(args.max_silicon_recess_nm))
    save_dataframe(observations, results_dir / "bo_observations_initial.csv")

    new_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for iteration in range(int(args.max_iterations)):
        current = pd.concat([observations, pd.DataFrame(new_rows)], ignore_index=True)
        proposals = propose_next_candidates(
            current,
            n_candidates=1,
            candidate_pool_size=int(args.candidate_pool_size),
            random_seed=int(args.random_seed) + iteration,
            xi=float(args.xi),
            min_distance=float(args.min_normalized_distance),
            candidate_mode=str(args.candidate_mode),
        )
        proposals.insert(0, "iteration", iteration + 1)
        save_dataframe(proposals, results_dir / f"bo_proposals_iter_{iteration + 1:03d}.csv")
        proposal = _clip_candidate(proposals.iloc[0].to_dict())
        case_id = f"bo_iter_{iteration + 1:03d}"
        run_dir = ensure_directory(output_root / case_id)
        config = _case_config(base_config, proposal, args)
        config_path = run_dir / "native_pcm_config.yaml"
        write_yaml(config, config_path)
        write_yaml(
            {
                "case_id": case_id,
                "mode": "bayesian_native_microtrench_followup",
                "geometry_forcing": False,
                "fallback_emulator_used": False,
                "objective": "maximize native sidewall-adjacent silicon gouge / microtrench depth",
                "candidate": proposal,
                "acquisition": {
                    "method": "GaussianProcessRegressor + expected_improvement",
                    "xi": float(args.xi),
                    "candidate_pool_size": int(args.candidate_pool_size),
                    "candidate_mode": str(args.candidate_mode),
                },
            },
            run_dir / "bo_case_definition.yaml",
        )
        try:
            summary = run_native_pcm_endpoint_case(
                config_path=config_path,
                output_dir=run_dir,
                case_id=None,
                layout_id=str(args.layout_id),
                chunk_time_s=float(args.chunk_time_s),
                max_time_s=float(args.max_time_s),
                overetch_fraction=float(proposal["overetch_fraction"]),
                rays_per_point=None,
                max_reflections=None,
                num_threads=None,
                flux_engine=None,
                x_samples_per_window=int(args.x_samples_per_window),
                mask_samples_per_feature=int(args.mask_samples_per_feature),
                oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
                flux_every_step=False,
                final_flux=True,
                save_hull=not bool(args.no_hull_export),
                save_volume=not bool(args.no_volume_export),
                silicon_buffer_nm=args.silicon_buffer_nm,
            )
            transport_outputs = write_transport_outputs_from_run_dir(run_dir, case_id=case_id)
            calibration_outputs = write_calibration_observable_outputs(run_dir, case_id=case_id)
            new_rows.append(
                _summary_row(
                    case_id=case_id,
                    candidate=proposal,
                    run_dir=run_dir,
                    summary=summary,
                    transport_outputs=transport_outputs,
                    calibration_outputs=calibration_outputs,
                    max_recess_nm=float(args.max_silicon_recess_nm),
                )
            )
            save_dataframe(pd.DataFrame(new_rows), results_dir / "bo_completed_runs_partial.csv")
        except Exception as exc:
            failures.append({"case_id": case_id, "error": str(exc), "run_dir": str(run_dir.resolve())})
            save_dataframe(pd.DataFrame(failures), results_dir / "failures.csv")
            if args.stop_on_failure:
                break

    completed = pd.DataFrame(new_rows)
    combined = pd.concat([observations, completed], ignore_index=True)
    completed_csv = results_dir / "bo_completed_runs.csv"
    combined_csv = results_dir / "bo_observations_combined.csv"
    failures_csv = results_dir / "failures.csv"
    save_dataframe(completed, completed_csv)
    save_dataframe(combined, combined_csv)
    save_dataframe(pd.DataFrame(failures), failures_csv)

    # Keep a summary-compatible table for the reusable sidewall-gouge plotter.
    plot_source = results_dir / "bo_plot_summary.csv"
    plot_rows = []
    for _, row in completed.iterrows():
        plot_rows.append(row.to_dict())
    save_dataframe(pd.DataFrame(plot_rows), plot_source)
    if plot_rows:
        plot_sidewall_gouge(
            plot_source,
            results_dir / "sidewall_gouge_diagnostic.png",
            results_dir / "sidewall_gouge_ranking.csv",
        )

    manifest = {
        "mode": "bayesian_native_microtrench_optimizer",
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "geometry_forcing": False,
        "fallback_emulator_used": False,
        "optimizer": "Gaussian process expected improvement",
        "candidate_mode": str(args.candidate_mode),
        "objective": "sidewall-adjacent silicon gouge / microtrench depth with clear/confidence/recess penalties",
        "seed_summaries": [str(path.resolve()) for path in seed_summaries],
        "outputs": {
            "completed_csv": str(completed_csv.resolve()),
            "combined_csv": str(combined_csv.resolve()),
            "failures_csv": str(failures_csv.resolve()),
        },
    }
    write_yaml(manifest, results_dir / "bo_manifest.yaml")
    write_text(
        "\n".join(
            [
                "mode: bayesian_native_microtrench_optimizer",
                f"seed_observations: {len(observations)}",
                f"completed_iterations: {len(completed)}",
                f"failures: {len(failures)}",
                f"combined_csv: {combined_csv.resolve()}",
            ]
        )
        + "\n",
        results_dir / "bo_log.txt",
    )
    return {"completed_csv": completed_csv, "combined_csv": combined_csv, "failures_csv": failures_csv}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bayesian optimizer for native ViennaPS sidewall-gouge microtrench experiments.")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "native_pcm_transport.yaml")
    parser.add_argument(
        "--seed-summary",
        type=Path,
        nargs="+",
        default=[ROOT / "results" / "native_microtrench_amplification" / "isolated80_grid2_overetch80" / "microtrench_regime_summary.csv"],
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "native_microtrench_bo")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "native_microtrench_bo")
    parser.add_argument("--layout-id", type=str, default="microtrench_isolated80")
    parser.add_argument("--grid-delta-nm", type=float, default=2.0)
    parser.add_argument("--domain-width-nm", type=float, default=1200.0)
    parser.add_argument("--chunk-time-s", type=float, default=8.0)
    parser.add_argument("--max-time-s", type=float, default=240.0)
    parser.add_argument("--rays-per-point", type=int, default=80)
    parser.add_argument("--x-samples-per-window", type=int, default=81)
    parser.add_argument("--mask-samples-per-feature", type=int, default=13)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    parser.add_argument("--silicon-buffer-nm", type=float, default=10.0)
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--candidate-pool-size", type=int, default=2048)
    parser.add_argument("--candidate-mode", choices=["uniform", "physics_biased"], default="physics_biased")
    parser.add_argument("--random-seed", type=int, default=1337)
    parser.add_argument("--xi", type=float, default=0.25)
    parser.add_argument("--min-normalized-distance", type=float, default=0.18)
    parser.add_argument("--max-silicon-recess-nm", type=float, default=85.0)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--flux-engine", type=str, default=None)
    parser.add_argument("--no-hull-export", action="store_true")
    parser.add_argument("--no-volume-export", action="store_true", default=True)
    parser.add_argument("--stop-on-failure", action="store_true")
    return parser


def main() -> None:
    outputs = run_bo(build_arg_parser().parse_args())
    print("Bayesian native microtrench optimization complete:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
