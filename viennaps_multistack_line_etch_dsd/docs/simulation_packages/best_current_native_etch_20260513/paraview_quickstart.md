# ParaView Quickstart

## What A PVD Is

A `.pvd` file is a ParaView time-series collection file. It points to a sequence of sibling `.vtp` or `.vtu` files. Open the `.pvd`, not just a single timestep file, when you want animation.

Keep the whole `geometry_outputs/` folder together. If the `.pvd` is moved without its referenced timestep files, the animation will not load.

## Recommended Views

1. Open one of the package `.pvd` files in ParaView.
2. Press `Apply`.
3. Use the animation controls to move through timesteps.
4. Color by material arrays when available. Common names are `Material`, `MaterialIds`, `material`, or similar ViennaPS-exported fields.
5. For 2D surface traces, use `Surface With Edges` or increase line width for inspection.
6. For volume outputs, open `*_volume_timeseries.pvd`; these use `.vtu` volume meshes and are best for seeing material regions.
7. For hull outputs, open `*_hull_timeseries.pvd`; these are useful for clean outside-shape inspection.

## If You Want A Line-Like 3D View

The native 2D endpoint profile is a cross-section through a long line. For presentation, use either:

- The prepared extrusion: `runs/native_pcm_endpoint/representative_mix_low_energy_3d_extruded_surface_hull/geometry_outputs/pcm_endpoint_3d_surface_timeseries.pvd`
- ParaView `Linear Extrusion` on a selected 2D source. The filter requires an active selected input in the Pipeline Browser before it can be applied.

Do not relabel a 2D extrusion as true 3D process evolution. The true native 3D process example is:

`runs/native_pcm_3d_ler/short_etch_smoke/geometry_outputs/native_3d_surface_timeseries.pvd`

## Suggested Opening Order

1. `runs/native_pcm_endpoint/representative_mix_low_energy/geometry_outputs/pcm_endpoint_volume_timeseries.pvd`
2. `runs/native_campaigns/six_hour_100A_20260513_active/phase4_selected_confirmations/run_008/geometry_outputs/pcm_endpoint_volume_timeseries.pvd`
3. `runs/native_microtrench_bo/physics_biased_batch001/bo_iter_002/geometry_outputs/pcm_endpoint_surface_timeseries.pvd`
4. `runs/native_pcm_3d_ler/short_etch_smoke/geometry_outputs/native_3d_volume_timeseries.pvd`
5. `runs/native_pcm_endpoint/representative_mix_low_energy_3d_extruded_surface_hull/geometry_outputs/pcm_endpoint_3d_surface_timeseries.pvd`

## Interpretation Guardrails

- Native 2D and true native 3D cases come from ViennaPS `Process.apply()`.
- The BO microtrench cases are stress-regime probes for sidewall-adjacent gouge, not calibrated safe process recommendations.
- The 3D LER run includes controlled seeded roughness. It is not yet a predictive plasma-driven roughness-growth model.
- Chemistry, selectivity, and recipe-to-plasma mappings are calibration priors until compared to your measured etch-rate, endpoint, SEM, CD, OES, and silicon-recess data.
