# Best Current Native Etch Simulation Package

This package is the GitHub-facing index for the strongest current ViennaPS etch simulations in this workspace. It does not duplicate the heavy VTK output directories. Instead, it points to the existing `runs/` and `results/` artifacts that should be kept together if this package is archived, pushed with Git LFS, or attached to a GitHub Release.

## What Is Included

- Representative native 2D PCM line-tone endpoint run with surface, hull, and volume PVD time series.
- Selected native DSD endpoint confirmations, including center, aggressive, and safer landing cases.
- Native microtrench and sidewall-adjacent gouge stress cases from the amplified isolated-80 nm study.
- Native Bayesian-optimization microtrench candidates that produced the strongest sidewall-adjacent silicon recess signal so far.
- True native `ps.d3.Process.apply()` short 3D line etch with surface, hull, volume, stripped geometry, and oxide LER outputs.
- A 2D-native-to-3D-extruded visualization of the representative low-energy PCM endpoint time series.

## Important Provenance

- Native 2D endpoint and DSD cases use `ps.d2.FluorocarbonEtching`, `ps.d2.Process`, and native `process.apply()`.
- True 3D short etch uses `ps.d3.FluorocarbonEtching`, `ps.d3.Process`, and native `process.apply()`.
- The 3D extruded representative case is a visualization extrusion of native 2D process states. It is useful for ParaView presentation, but it is not a true `d3.Process.apply()` evolution.
- Recipe-to-plasma mapping, selectivity priors, and material response parameters remain calibration-prior layers, not validated reactor-scale plasma prediction.
- Microtrench/gouge stress cases are intentionally high-sputter, low-passivation regimes used to demonstrate that sidewall-adjacent gouge can emerge from native ViennaPS transport/evolution settings.

## Start Here In ParaView

Open these first:

- Safe native DSD endpoint with volume animation: `runs/native_campaigns/six_hour_100A_20260513_active/phase4_selected_confirmations/run_008/geometry_outputs/pcm_endpoint_volume_timeseries.pvd`
- Representative native 2D PCM endpoint: `runs/native_pcm_endpoint/representative_mix_low_energy/geometry_outputs/pcm_endpoint_volume_timeseries.pvd`
- Strong native microtrench stress case: `runs/native_microtrench_bo/physics_biased_batch001/bo_iter_002/geometry_outputs/pcm_endpoint_surface_timeseries.pvd`
- True native 3D short etch: `runs/native_pcm_3d_ler/short_etch_smoke/geometry_outputs/native_3d_volume_timeseries.pvd`
- 2D-native-to-3D extruded visualization: `runs/native_pcm_endpoint/representative_mix_low_energy_3d_extruded_surface_hull/geometry_outputs/pcm_endpoint_3d_surface_timeseries.pvd`

See [paraview_quickstart.md](paraview_quickstart.md) for viewing notes and [selected_artifacts.csv](selected_artifacts.csv) for the full artifact index.

## Current Best Signals

- Controlled endpoint landing: DSD confirmation `run_008` reached first Si exposure at `108 s`, stopped at `124.2 s`, with oxide etch rate near `8.95 A/s` and max silicon recess near `6.25 nm`.
- Center endpoint behavior: DSD confirmation `run_001` reached first Si exposure at `96 s`, stopped at `110.4 s`, with oxide etch rate near `9.91 A/s` and max silicon recess near `10.37 nm`.
- Aggressive DSD behavior: DSD confirmation `run_005` reached first Si exposure at `60 s`, stopped at `69 s`, with oxide etch rate near `16.63 A/s` and max silicon recess near `17.07 nm`.
- Strong sidewall-adjacent gouge: BO `bo_iter_002` produced `25.96 nm` sidewall-adjacent gouge in the isolated 80 nm stress geometry, but with severe silicon recess. Treat this as a stress/failure-regime microtrench signal, not a target process.
- True 3D short etch: `short_etch_smoke` completed native `d3.Process.apply()` for `12 s`, exported surface/hull/volume PVDs, and measured stripped oxide LER from the native 3D mesh.

## GitHub Handling

For GitHub, keep this documentation in the repo and store large VTK artifacts deliberately:

- Use Git LFS or GitHub Releases for `*.vtp`, `*.vtu`, and large `runs/` folders.
- Keep each selected `geometry_outputs/` directory intact because each `.pvd` file references sibling timestep files.
- Do not copy a `.pvd` alone and expect ParaView animation to work.
- Use `stage_selected_artifacts.ps1` to collect the selected run folders into a release-staging directory when needed.

## Reproduction Entry Points

- Native PCM endpoint single case: `src/run_native_pcm_endpoint_case.py`
- Native DSD endpoint sweep: `src/run_native_dsd_pcm_sweep.py`
- Native microtrench regime sweep: `src/run_native_microtrench_regime_sweep.py`
- Native microtrench Bayesian optimizer: `src/bayesian_native_microtrench_optimizer.py`
- True native 3D line etch and LER: `src/run_native_pcm_3d_ler_case.py`
- 2D-native-to-3D extrusion: `src/extrude_native_pcm_endpoint_to_3d.py`
