from __future__ import annotations

import os
from typing import Any


def _as_positive_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text == "auto":
        return max(1, os.cpu_count() or 1)
    try:
        parsed = int(float(text))
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _gpu_available(module: Any) -> bool:
    try:
        return bool(module.gpuAvailable())
    except Exception:
        return False


def configure_viennaps_runtime(module: Any, solver_cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply process-global ViennaPS runtime controls.

    ViennaPS exposes these controls at module scope, so this helper keeps the
    settings auditable and avoids scattering resource policy across runners.
    """

    requested_threads = solver_cfg.get("num_threads", os.environ.get("VIENNAPS_NUM_THREADS", "auto"))
    applied_threads = _as_positive_int(requested_threads)
    warnings: list[str] = []
    if applied_threads is not None and hasattr(module, "setNumThreads"):
        try:
            module.setNumThreads(int(applied_threads))
        except Exception as exc:  # pragma: no cover - depends on local bindings
            warnings.append(f"setNumThreads({applied_threads}) failed: {exc}")
            applied_threads = None

    return {
        "num_threads_requested": str(requested_threads),
        "num_threads_applied": applied_threads,
        "cpu_count_visible": int(os.cpu_count() or 1),
        "gpu_available": _gpu_available(module),
        "warnings": warnings,
    }


def resolve_flux_engine(module: Any, solver_cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    requested = str(solver_cfg.get("flux_engine", "AUTO")).strip().upper()
    gpu_available = _gpu_available(module)
    warnings: list[str] = []

    if requested in {"AUTO_GPU_IF_AVAILABLE", "GPU_IF_AVAILABLE"}:
        resolved = "GPU_TRIANGLE" if gpu_available else "CPU_TRIANGLE"
    elif requested.startswith("GPU_") and not gpu_available:
        resolved = "CPU_TRIANGLE"
        warnings.append(f"Requested {requested}, but ViennaPS reports gpuAvailable=False; using CPU_TRIANGLE.")
    else:
        resolved = requested or "AUTO"

    return resolved, {
        "flux_engine_requested": requested,
        "flux_engine_resolved": resolved,
        "gpu_available": gpu_available,
        "warnings": warnings,
    }


def apply_process_flux_engine(process: Any, module: Any, solver_cfg: dict[str, Any]) -> dict[str, Any]:
    resolved, info = resolve_flux_engine(module, solver_cfg)
    process.setFluxEngineType(module.util.convertFluxEngineType(resolved))
    return info


def runtime_metadata(module: Any, solver_cfg: dict[str, Any]) -> dict[str, Any]:
    thread_info = configure_viennaps_runtime(module, solver_cfg)
    _, flux_info = resolve_flux_engine(module, solver_cfg)
    warnings = list(thread_info.pop("warnings", [])) + list(flux_info.pop("warnings", []))
    return {**thread_info, **flux_info, "warnings": warnings}
