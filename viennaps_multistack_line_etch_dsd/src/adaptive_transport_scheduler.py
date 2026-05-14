from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import ensure_directory, save_dataframe, write_text, write_yaml
from pcm_transport_characterization_suite import run_pcm_transport_characterization
from run_native_explicit_line_case import viennaps_required


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_summary(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected summary mapping at {path}")
    return data


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _run_plan_entry(
    *,
    run_root: Path,
    config_path: Path,
    run_index: int,
    entry: dict[str, Any],
    x_samples_per_window: int,
    oxide_clear_threshold_nm: float,
) -> dict[str, Any]:
    run_id = str(entry["run_id"])
    output_dir = ensure_directory(run_root / run_id)
    summary = run_pcm_transport_characterization(
        config_path=config_path,
        output_dir=output_dir,
        case_id=str(entry.get("case_id", "baseline")),
        layout_id=entry.get("layout_id"),
        duration_s=float(entry["duration_s"]),
        rays_per_point=int(entry["rays_per_point"]) if entry.get("rays_per_point") is not None else None,
        max_reflections=int(entry["max_reflections"]) if entry.get("max_reflections") is not None else None,
        x_samples_per_window=int(entry.get("x_samples_per_window", x_samples_per_window)),
        oxide_clear_threshold_nm=float(oxide_clear_threshold_nm),
    )
    scores = summary.get("transport_scores", {})
    return {
        "run_index": int(run_index),
        "run_id": run_id,
        "phase": str(entry.get("phase", "")),
        "reason": str(entry.get("reason", "")),
        "case_id": summary.get("case_id", entry.get("case_id", "")),
        "layout_id": summary.get("layout_id", entry.get("layout_id", "")),
        "duration_s": float(summary.get("duration_s", entry["duration_s"])),
        "rays_per_point": int(summary.get("solver", {}).get("rays_per_point", entry.get("rays_per_point", 0))),
        "max_reflections": int(summary.get("solver", {}).get("max_reflections", entry.get("max_reflections", -1))),
        "process_apply_called": bool(summary.get("process_apply_called", False)),
        "calculate_flux_called": bool(summary.get("calculate_flux_called", False)),
        "oxide_etch_rate_A_per_s": _finite(summary.get("oxide_etch_rate_A_per_s_mean_window")),
        "oxide_clear_pct": _finite(summary.get("oxide_clear_pct_mean_window")),
        "silicon_recess_max_nm": _finite(summary.get("silicon_recess_max_nm")),
        "dense_iso_ionEnhanced_divergence": _finite(scores.get("dense_iso_ionEnhanced_divergence")),
        "polymer_divergence": _finite(scores.get("polymer_divergence")),
        "bottom_to_sidewall_ionEnhanced_ratio": _finite(scores.get("bottom_to_sidewall_ionEnhanced_ratio")),
        "dense_oxide_removed_mean_nm": _finite(scores.get("dense_oxide_removed_mean_nm")),
        "iso_oxide_removed_mean_nm": _finite(scores.get("iso_oxide_removed_mean_nm")),
        "open_field_oxide_removed_mean_nm": _finite(scores.get("open_field_oxide_removed_mean_nm")),
        "dense_to_iso_oxide_removed_delta_nm": _finite(scores.get("dense_to_iso_oxide_removed_delta_nm")),
        "dense_to_open_oxide_removed_delta_nm": _finite(scores.get("dense_to_open_oxide_removed_delta_nm")),
        "geometry_loading_divergence_score": _finite(scores.get("geometry_loading_divergence_score")),
        "confidence_score": _finite(scores.get("confidence_score")),
        "signal_score": _finite(scores.get("signal_score")),
        "novelty_score": _finite(scores.get("novelty_score")),
        "summary_yaml": str((output_dir / "pcm_case_summary.yaml").resolve()),
        "surface_timeseries_pvd": str(Path(summary["outputs"]["surface_timeseries_pvd"]).resolve()),
        "post_flux_mesh_vtp": str(Path(summary["outputs"]["post_flux_mesh_vtp"]).resolve()),
        "final_surface_vtp": str(Path(summary["outputs"]["final_surface_vtp"]).resolve()),
        "final_volume_vtu": str(Path(summary["outputs"]["final_volume_vtu"]).resolve()),
    }


def _next_entry_from_history(history: list[dict[str, Any]], base_duration_s: float) -> dict[str, Any] | None:
    last = history[-1]
    confidence = _finite(last.get("confidence_score"))
    signal = _finite(last.get("signal_score"))
    polymer = _finite(last.get("polymer_divergence"))
    dense_iso = _finite(last.get("dense_iso_ionEnhanced_divergence"))
    bottom_sidewall = _finite(last.get("bottom_to_sidewall_ionEnhanced_ratio"))
    geometry_loading = _finite(last.get("geometry_loading_divergence_score"))
    dense_open_delta = _finite(last.get("dense_to_open_oxide_removed_delta_nm"))
    completed_ids = {str(row["run_id"]) for row in history}

    if confidence < 0.60 and "metric_validation" not in completed_ids:
        return {
            "run_id": "metric_validation",
            "phase": "extractor_validation",
            "reason": "Confidence below 0.60; increase rays and sampling before physics branching.",
            "case_id": "baseline",
            "layout_id": "representative_mix",
            "duration_s": min(base_duration_s, 3.0),
            "rays_per_point": 100,
            "max_reflections": 1,
            "x_samples_per_window": 31,
        }

    if bottom_sidewall > 3.0 and "reflection_zero" not in completed_ids:
        return {
            "run_id": "reflection_zero",
            "phase": "reflection_sweep",
            "reason": "Ion-enhanced field/sidewall contrast is strong; test no-reflection transport response.",
            "case_id": "baseline",
            "layout_id": "representative_mix",
            "duration_s": base_duration_s,
            "rays_per_point": 100,
            "max_reflections": 0,
        }

    if bottom_sidewall > 3.0 and "reflection_four" not in completed_ids:
        return {
            "run_id": "reflection_four",
            "phase": "reflection_sweep",
            "reason": "Pair the no-reflection case with a higher-reflection case for native redistribution sensitivity.",
            "case_id": "baseline",
            "layout_id": "representative_mix",
            "duration_s": base_duration_s,
            "rays_per_point": 100,
            "max_reflections": 4,
        }

    if polymer > 0.25 and "passivation_high" not in completed_ids:
        return {
            "run_id": "passivation_high",
            "phase": "polymer_sweep",
            "reason": "Polymer divergence is strong; test higher passivation flux.",
            "case_id": "high_passivation",
            "layout_id": "representative_mix",
            "duration_s": base_duration_s,
            "rays_per_point": 100,
            "max_reflections": 1,
        }

    if (dense_iso > 0.08 or geometry_loading > 0.10 or dense_open_delta > 5.0) and "pitch_refinement" not in completed_ids:
        return {
            "run_id": "pitch_refinement",
            "phase": "pitch_refinement",
            "reason": "Dense/iso transport or geometry-loading divergence is above threshold; run focused pitch-refinement layout.",
            "case_id": "baseline",
            "layout_id": "pitch_refinement",
            "duration_s": base_duration_s,
            "rays_per_point": 100,
            "max_reflections": 1,
        }

    if signal < 0.20 and "high_rays_confirmation" not in completed_ids:
        return {
            "run_id": "high_rays_confirmation",
            "phase": "resolution_confirmation",
            "reason": "Transport signal is weak but stable; increase rays once before stopping.",
            "case_id": "baseline",
            "layout_id": "representative_mix",
            "duration_s": base_duration_s,
            "rays_per_point": 1000,
            "max_reflections": 1,
        }

    return None


def _self_review(history: list[dict[str, Any]], stop_reason: str) -> str:
    lines = [
        "# Overnight/Active Native PCM Transport Self-Review",
        "",
        "This review is generated from native ViennaPS `Process.apply()` and `Process.calculateFlux()` outputs only.",
        "No fallback emulator or geometry forcing is used.",
        "",
        "## Completed Runs",
    ]
    for row in history:
        lines.extend(
            [
                f"- `{row['run_id']}`: phase={row['phase']}, rate={row['oxide_etch_rate_A_per_s']:.3f} A/s, "
                f"confidence={row['confidence_score']:.3f}, signal={row['signal_score']:.3f}, "
                f"dense_iso_flux={row['dense_iso_ionEnhanced_divergence']:.3f}, "
                f"loading={row.get('geometry_loading_divergence_score', 0.0):.3f}, "
                f"dense_to_open_delta={row.get('dense_to_open_oxide_removed_delta_nm', 0.0):.2f} nm, "
                f"polymer={row['polymer_divergence']:.3f}",
            ]
        )
    lines.extend(
        [
            "",
            "## Critique",
            "- Emergence check: transport signals come from native flux fields, but field names remain operational observables rather than verified physical units.",
            "- Metric trust: confidence-aware region extraction is active; low-confidence cases should branch to validation before physics sweeps.",
            "- Physics caution: no ARDE, loading, charging, taper, or bow correction terms were added.",
            "- ML caution: outputs are suitable as native transport observability artifacts, not calibrated training truth yet.",
            "",
            "## Stop Reason",
            stop_reason,
        ]
    )
    return "\n".join(lines) + "\n"


def run_adaptive_scheduler(
    *,
    config_path: Path,
    output_root: Path,
    max_runs: int,
    smoke_duration_s: float,
    base_duration_s: float,
    smoke_rays: int,
    x_samples_per_window: int,
    oxide_clear_threshold_nm: float,
) -> dict[str, Any]:
    module = viennaps_required()
    version = getattr(module, "__version__", "unknown")
    output_root = ensure_directory(output_root)
    state_csv = output_root / "scheduler_state.csv"
    review_md = output_root / "overnight_self_review.md"
    write_yaml(
        {
            "mode": "native_viennaps_adaptive_transport_scheduler",
            "viennaps_version": version,
            "config_path": str(config_path.resolve()),
            "max_runs": int(max_runs),
            "guardrails": [
                "No fallback emulator.",
                "No geometry forcing.",
                "No automatic 3D launch.",
                "Flux values are operational native observables until semantics are verified.",
            ],
        },
        output_root / "scheduler_manifest.yaml",
    )

    history: list[dict[str, Any]] = []
    stop_reason = "max_runs reached"
    entry: dict[str, Any] | None = {
        "run_id": "pcm_smoke",
        "phase": "pcm_smoke",
        "reason": "Initial representative PCM native smoke run.",
        "case_id": "baseline",
        "layout_id": "representative_mix",
        "duration_s": float(smoke_duration_s),
        "rays_per_point": int(smoke_rays),
        "max_reflections": 1,
        "x_samples_per_window": int(x_samples_per_window),
    }

    for run_index in range(int(max_runs)):
        if entry is None:
            stop_reason = "decision tree found no higher-information next run"
            break
        try:
            row = _run_plan_entry(
                run_root=output_root,
                config_path=config_path,
                run_index=run_index,
                entry=entry,
                x_samples_per_window=x_samples_per_window,
                oxide_clear_threshold_nm=oxide_clear_threshold_nm,
            )
        except Exception as exc:
            stop_reason = f"hard failure in {entry.get('run_id')}: {exc}"
            error_row = {
                "run_index": run_index,
                "run_id": str(entry.get("run_id")),
                "phase": str(entry.get("phase")),
                "reason": str(entry.get("reason")),
                "failed": True,
                "error": str(exc),
            }
            history.append(error_row)
            break
        history.append(row)
        save_dataframe(pd.DataFrame(history), state_csv)
        write_text(_self_review(history, stop_reason="scheduler still running"), review_md)
        entry = _next_entry_from_history(history, base_duration_s=base_duration_s)

    save_dataframe(pd.DataFrame(history), state_csv)
    write_text(_self_review(history, stop_reason=stop_reason), review_md)
    summary = {
        "mode": "native_viennaps_adaptive_transport_scheduler",
        "run_count": len(history),
        "stop_reason": stop_reason,
        "scheduler_state_csv": str(state_csv.resolve()),
        "overnight_self_review_md": str(review_md.resolve()),
        "output_root": str(output_root.resolve()),
    }
    write_yaml(summary, output_root / "scheduler_summary.yaml")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a deterministic native ViennaPS adaptive PCM transport scheduler.")
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "native_pcm_transport.yaml"))
    parser.add_argument("--output-root", type=str, default=str(ROOT / "results" / f"overnight_transport_{_timestamp()}"))
    parser.add_argument("--max-runs", type=int, default=4)
    parser.add_argument("--smoke-duration-s", type=float, default=1.0)
    parser.add_argument("--base-duration-s", type=float, default=6.0)
    parser.add_argument("--smoke-rays", type=int, default=20)
    parser.add_argument("--x-samples-per-window", type=int, default=11)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = run_adaptive_scheduler(
        config_path=Path(args.config),
        output_root=Path(args.output_root),
        max_runs=int(args.max_runs),
        smoke_duration_s=float(args.smoke_duration_s),
        base_duration_s=float(args.base_duration_s),
        smoke_rays=int(args.smoke_rays),
        x_samples_per_window=int(args.x_samples_per_window),
        oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
    )
    print(f"Adaptive native scheduler completed: {summary['run_count']} runs")
    print(f"State: {summary['scheduler_state_csv']}")
    print(f"Review: {summary['overnight_self_review_md']}")


if __name__ == "__main__":
    main()
