# viennaps_multistack_line_etch_dsd

`viennaps_multistack_line_etch_dsd` is a reusable 2D multilayer line-etch screening framework for a pre-opened SiARC/SOC hardmask stack over oxide on silicon. ViennaPS is the preferred feature-scale topography backend when a compatible Python API is available. A deterministic numpy fallback emulator is included so the study still runs end-to-end when direct ViennaPS geometry or process calls are not yet wired up for this stack.

This repository is an engineering screening model, not a first-principles plasma reactor solver. It keeps the model components explicit:

- `IEDF` = surrogate ion energy distribution function
- `IADF` = surrogate ion angular distribution function
- `charging` = surrogate risk or correction term
- `chemistry` = empirical or calibration-driven model
- `profile evolution` = ViennaPS topography simulation when available, otherwise a labeled fallback profile emulator

## Line Representation

This project is for a line etch, not an isolated trench study. The default geometry is now an `80 nm protected line` with exposed field on both sides, represented as a `2D cross-section` through a long line feature. The profile is assumed to be translationally invariant along the line axis. In cross-section, any line-space pattern can look trench-like unless the surface is plotted as a full topography trace, so the intended interpretation is:

- long patterned line feature
- 2D slice normal to the line direction
- no finite line-end effects in this version

In ParaView, the exported `.vtp` files should therefore be read as line-profile cross-sections. If you want a more line-like visual, open the `.vtp` and apply ParaView's `Linear Extrusion` filter along the out-of-plane axis.

## What The Framework Does

- Builds a 2D hardmask-opened oxide line-etch geometry.
- Generates a 17-run DSD-style custom screening matrix for 6 factors.
- Converts recipe factors into surrogate plasma and profile-driving parameters.
- Evolves the oxide profile through clear and controlled overetch.
- Tracks oxide clear, taper, bow, mask erosion, silicon recess, microtrench tendency, and surrogate charging and gouge risk.
- Exports run-level IEDF and IADF files, profile files, metrics tables, and summary plots.
- Adds a calibration-prior layer for literature priors, user etch-rate data, digitized SEM profiles, and future OES features.
- Adds a traceable physics-prior layer for material metadata, SRIM/TRIM sputter-yield tables, reduced plasma-state files, and surface-kinetics priors.
- Adds observational surface-state and physics-confidence interfaces so future polymer, fluorination, charging, sheath, LXCat, CRANE, and RePlaChem integrations have explicit attachment points without forcing geometry.

## What The Framework Does Not Do

- It does not solve reactor-scale gas chemistry.
- It does not include a self-consistent RF sheath model.
- It does not implement true dielectric charging physics.
- It is not validated until it has been compared against real process results for the target flow.

## Why ViennaPS Is Used

ViennaPS is intended as the feature-scale topography engine because it is designed for level-set profile evolution, fabrication process modeling, and ray-based transport workflows. This project isolates ViennaPS-specific behavior in [src/viennaps_adapter.py](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/src/viennaps_adapter.py) so the study logic can survive binding differences across versions. If the required API is unavailable or incomplete, the framework clearly labels outputs as `fallback_emulator` results rather than overstating them as native ViennaPS physical predictions.

The current `native proof` path for real ViennaPS etch evolution is [src/run_native_oxide_only_proof.py](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/src/run_native_oxide_only_proof.py). It uses `ps.Domain`, `ps.d2.FluorocarbonEtching`, `ps.d2.Process`, and `process.apply()` to generate a one-material oxide line-space proof before reintroducing full multilayer selectivity.

## Stack Geometry

Internal geometry uses `z = 0 nm` at the top of the SiARC and positive `z` downward.

- SiARC hardmask: `30 nm`
- SOC hardmask: `220 nm`
- Oxide target: `120 nm`
- Silicon landing buffer: `200 nm`
- Total hardmask thickness: `250 nm`
- Default protected line width: `80 nm`
- Default domain width: `800 nm`

Inside the protected line:

- `0 to 30 nm` = `SIARC`
- `30 to 250 nm` = `SOC`

Everywhere:

- `250 to 370 nm` = `OXIDE`
- `370 nm+` = `SILICON`

Outside the protected line, the SiARC and SOC are already patterned away, so the blanket oxide field is exposed for etching.

## Factor Table

| Factor | Low | Center | High |
| --- | ---: | ---: | ---: |
| `N2` | 0 | 10 | 20 |
| `CHF3_CF4_ratio` | 0.75 | 1.25 | 1.75 |
| `RF_power` | 500 | 600 | 700 |
| `pressure_mTorr` | 20 | 25 | 30 |
| `Ar` | 20 | 55 | 100 |
| `bias` | 10 | 55 | 100 |

The sweep uses a deterministic `DSD-style custom screening matrix` saved to [designs/dsd_17_runs.csv](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/designs/dsd_17_runs.csv). It is suitable for early emulator development, but it is not claimed to be a canonical mathematical DSD.

## Using Open-Source Data As Priors

- Literature values initialize the model as priors, not as final truth.
- User etch rates calibrate oxide, silicon, and mask-rate behavior.
- User SEM or digitized profile outcomes calibrate taper, bow, gouge, and microtrench response.
- User OES data calibrate endpoint behavior and plasma-state features.
- The model should be retrained whenever new real process data become available.

The `data_sources/` folder is intentionally template-first. It does not fabricate public numerical data. Instead, it provides seed search topics, registry structure, extraction templates, and ingestion utilities for a later literature pass or user data import.

## Tool-Aligned Gas Recipe Schemas

Gas recipes are represented separately from reduced plasma state and native ViennaPS process inputs:

- [config/gas_recipe_schema.yaml](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/config/gas_recipe_schema.yaml) defines gases, pressure, power, bias, temperature, backside helium, derived recipe features, and mapping targets.
- [config/tool_capability_priors.yaml](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/config/tool_capability_priors.yaml) records public tool-capability priors from manufacturer and facility pages.
- [config/plasma_state_schema.yaml](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/config/plasma_state_schema.yaml) remains the bridge from recipe/tool state toward species proxies and native ViennaPS inputs.

Public tool specifications are used as capability bounds and provenance, not as proof that a recipe is calibrated. Local tool manuals, installed MFC ranges, endpoint traces, etch rates, SEM/CD, and OES data should override public priors whenever available.

## Repository Layout

```text
viennaps_multistack_line_etch_dsd/
|- README.md
|- requirements.txt
|- run_center_case.ps1
|- run_sweep.ps1
|- config/
|- data_sources/
|- designs/
|- src/
|- runs/
|- results/
`- notebooks/
```

## Current Native Simulation Package

The current GitHub-facing package for the best native 2D, DSD, microtrench, true 3D, and ParaView time-series artifacts is:

[docs/simulation_packages/best_current_native_etch_20260513/README.md](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/docs/simulation_packages/best_current_native_etch_20260513/README.md)

It indexes the selected `.pvd`, `.vtp`, and `.vtu` outputs without duplicating heavy VTK data into docs. Use the package manifest when archiving these runs through Git LFS or GitHub Releases.

## How To Run

From the project root:

```powershell
python src/inspect_viennaps_api.py
python designs/generate_dsd.py
python src/run_single_case.py --run-id center --output-dir runs/run_center --use-viennaps auto --plot true
python src/run_sweep.py --design designs/dsd_17_runs.csv --output-root runs --results results
python src/plot_results.py --summary results/summary_metrics.csv
```

Native ViennaPS proof-of-physics examples:

```powershell
python src/run_native_oxide_only_proof.py --case-id baseline --output-dir runs/native_oxide_only_proof/baseline
python src/run_native_oxide_only_sensitivity.py --output-root runs/native_oxide_only_sensitivity --results results/native_oxide_only_sensitivity
```

Native transport diagnostics:

```powershell
python src/probe_native_flux_fields.py --case-id baseline --output-dir runs/native_flux_probe/baseline --apply-step-s 2.0
python src/validate_native_chunk_equivalence.py --case-id baseline --output-dir runs/native_chunk_equivalence/baseline --total-time-s 24 --chunk-time-s 6
python src/audit_native_transport_semantics.py --case-id baseline --output-dir results/transport_audits/native_flux_semantics_baseline
python src/transport_observables.py --run-dir runs/native_pcm_endpoint/representative_mix_low_energy
python src/calibration_observables.py --run-dir runs/native_pcm_endpoint/representative_mix_low_energy
python src/run_native_angular_reflection_sweep.py --max-time-s 36 --rays-per-point 20 --results results/native_transport_observability/angular_reflection_sweep
```

The flux probe uses native `Process.calculateFlux()` and writes flux meshes plus CSV summaries for fields such as `ionSputterFlux`, `ionEnhancedFlux`, `etchantFlux`, `polyFlux`, `MaterialIds`, and `Normals` when exposed by the local ViennaPS build. The chunk-equivalence test compares one long `Process.apply()` against repeated shorter `Process.apply()` calls on the same domain, so endpoint-style runs can be checked for hidden coverage or polymer-state reset artifacts before they are trusted.

The transport-semantics audit varies one knob at a time and records response ratios, histograms, and bottom/sidewall region summaries. Treat these outputs as operational diagnostics, not verified physical units: early audit results indicate that some native flux arrays behave like normalized spatial transport fields rather than direct absolute-rate magnitudes.

`transport_observables.py` and `calibration_observables.py` intentionally split native transport fields from profile/endpoint quantities. Use transport observables to understand what ViennaPS is calculating, and use calibration observables to compare against SEM, CD, endpoint, silicon recess, OES, or LER data. The angular/reflection sweep varies native inputs such as `ionExponent`, `sigmaEnergy`, `maxReflections`, `passivationFlux`, and `meanEnergy` while keeping the no-geometry-forcing guardrail.

Calibration-prior and ingestion examples:

```powershell
python src/data_ingestion.py --etch-data data_sources/extracted_etch_data_template.csv --summary
python src/fit_surrogate_coefficients.py --etch-data data_sources/extracted_etch_data_template.csv --base-config config/model_coefficients.yaml
python src/compare_profile_to_sem.py --sim runs/run_001/final_profile.csv --measured data_sources/user_profile_001.csv
```

Physics-prior examples:

```powershell
python src/material_database.py --summary --validate
python src/srim_data_index.py --paths-config config/external_data_paths.yaml --output-dir results/physics_priors/srim_index --print-candidates
python src/srim_trim_workflow.py --targets config/srim_trim_targets.yaml --output-dir results/physics_priors/srim_trim_requests --write-run-matrix --write-trim-inputs
python src/sputter_yield.py --srim-csv data/srim/srim_yield_template.csv --summary --validate
python src/plasma_state.py --from-native-config config/native_pcm_transport.yaml --output results/physics_priors/baseline/plasma_state_prior.yaml
python src/surface_kinetics.py --from-native-config config/native_pcm_transport.yaml --material SiO2 --suggest-native-adjustment
python src/physics_prior_audit.py --output-dir results/physics_priors/baseline
python src/surface_state.py --run-dir runs/native_pcm_endpoint/representative_mix_low_energy
python src/chemistry_interfaces.py --write-placeholder results/physics_priors/baseline/offline_chemistry_placeholder.yaml --validate
python src/selectivity_calibration.py --summary-csv results/native_dsd_pcm_20ray/native_dsd_summary.csv --output-dir results/native_dsd_pcm_20ray/selectivity_calibration
```

Native DSD runs can also write per-run physics-prior artifacts without changing the ViennaPS process:

```powershell
python src/run_native_dsd_pcm_sweep.py --design designs/dsd_17_runs.csv --output-root runs/native_dsd_pcm_20ray --results results/native_dsd_pcm_20ray --write-physics-priors
```

The physics-prior layer is intentionally not a replacement for native ViennaPS. It separates:

- `material_database.yaml`: material identities, nominal densities, native ViennaPS material aliases, fluorocarbon-model priors, sputter-table links, and chemistry notes
- `external_data_paths.yaml`: local workstation roots such as `C:\SRIM Outputs` and `C:\Data` for explicit scanning/import
- `data/srim/*.csv`: traceable SRIM/TRIM, measured ion-beam, or literature sputter-yield tables
- `plasma_state.py`: reduced species/flux state separated from recipe knobs
- `surface_kinetics.py`: reduced competitive chemistry priors for neutral etch, ion enhancement, sputter, and passivation
- `surface_state.py`: observational surface-state proxies derived from native transport outputs, not geometry forcing
- `physics_confidence.py`: standardized confidence metadata for priors, imported model outputs, fitted parameters, and measured values
- `chemistry_interfaces.py`: offline/import adapter scaffolds for LXCat, CRANE, RePlaChem, OES, and future sheath or charging priors

SRIM/TRIM inputs are used only as ballistic sputter priors. They do not model fluorocarbon chemical etching, polymer passivation, charging, radical generation, or sheath physics. LXCat, CRANE, RePlaChem, OES, and user metrology should eventually feed the plasma-state and surface-kinetics layers, while ViennaPS remains the feature-scale transport and geometry engine.

`srim_trim_workflow.py` writes a traceable Ar+ angle-energy request matrix and per-case `TRIM.IN` deck templates for SiO2, Si/a-Si, SOC, SiARC, and polymer effective targets. It intentionally does not fabricate yields or launch SRIM by default. After real SRIM/TRIM outputs are generated and converted to the canonical schema, import them into `data/srim/generated/` and use `sputter_yield.py` to interpolate or fit conservative ViennaPS sputter priors.

`selectivity_calibration.py` converts native endpoint/DSD summaries into proxy selectivity observables. Current silicon selectivity is derived from oxide removed versus measured native silicon recess after landing. SiARC/SOC selectivity is available for runs created after mask-thickness observability was added, via `pcm_mask_timeline.csv`. These values are calibration priors, not validated selectivity truth.

The surface-state layer is intentionally observational in this version. It exports proxies such as `polymer_surface_fraction`, `fluorinated_fraction`, `adsorbed_neutral_fraction`, `ion_activated_fraction`, and `local_passivation_thickness_proxy_nm` from native transport fields. It also reserves placeholders for charging/sheath correction and surface temperature. These values explain and calibrate native results; they do not alter `Process.apply()` geometry.

Convenience wrappers:

```powershell
.\run_center_case.ps1
.\run_sweep.ps1
```

## Output Interpretation

- `initial_profile.vtp` and `final_profile.vtp` are lightweight profile exports.
- these `.vtp` files are 2D line-opening cross-sections, not closed 3D trench bodies
- `initial_profile.csv` and `final_profile.csv` store polyline coordinates for quick overlays or profile comparison.
- `iedf.csv` and `iadf.csv` store the surrogate distribution tables used for that run.
- `profile_metrics.csv` stores the one-row metrics summary for a single case.
- [results/summary_metrics.csv](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/results/summary_metrics.csv) aggregates successful sweep runs.
- [results/ranked_profiles.csv](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/results/ranked_profiles.csv) ranks completed runs by `process_score`.
- `results/calibration/` stores interpretable fit outputs and heuristic surrogate coefficient overrides.
- `results/profile_comparison/` stores simulated-versus-measured profile overlays and error metrics.
- `runs/native_oxide_only_proof/` and `results/native_oxide_only_sensitivity/` store the current native ViennaPS proof cases built directly from `Process.apply()` output.

Metric conventions:

- `center_depth_nm` is measured from `z = 0 nm` at the top of the SiARC to the deepest connected open point at the centerline.
- `sidewall_angle_deg` is reported as `90 - angle_from_vertical`, so values near `90 deg` are more vertical.
- `bottom_cd_nm` is measured near the oxide/silicon landing interface.
- `top_cd_nm` is measured near the top opening region inside the hardmask.
- Native oxide-only proof metrics use line-tone naming:
  - `line_width_top_nm` is the protected line width at the top surface.
  - `line_width_bottom_nm` is evaluated near the bottom of the current etched shoulder using `bottom_width_fraction_of_depth` from the native proof config.
  - `line_width_field_floor_nm` is the full width at the field-floor intersection and is more sensitive to rounded feet.
  - `oxide_etch_rate_A_per_s` is the measured field-oxide removal rate in angstrom per second for that proof run.

## Calibration Workflow

- Update [config/material_rates.yaml](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/config/material_rates.yaml) to tune baseline oxide, mask, and silicon rates.
- Update [config/model_coefficients.yaml](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/config/model_coefficients.yaml) to tune the surrogate IEDF, IADF, charging, sputter, and passivation behavior.
- Populate [data_sources/public_data_registry.csv](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/data_sources/public_data_registry.csv) and the extraction templates with real public or user data.
- Populate [data/srim/srim_yield_template.csv](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/data/srim/srim_yield_template.csv) or a copied SRIM table with traceable angle/energy sputter-yield data.
- Update [config/material_database.yaml](/C:/ViennaPS-src/viennaps_multistack_line_etch_dsd/config/material_database.yaml) when film-specific composition, density, sticking, or sputter information becomes available.
- Compare simulated outputs against SEM profiles, CD data, oxide clear timing, silicon gouge, OES behavior, and endpoint observations.
- Refit coefficients as calibration data becomes available.

## Scientific Behavior Expectations

For the center recipe:

- oxide should clear or nearly clear
- mask erosion should be nonzero but not catastrophic
- sidewalls should show slight taper
- silicon gouge should remain limited during `15%` overetch

Expected directional trends:

- high `bias` plus high `Ar` plus low pressure plus CF4-rich ratio should increase bottom clear, gouge risk, microtrenching, and mask sputter
- high `CHF3_CF4_ratio` with moderate `N2` should increase passivation and sidewall protection while slowing oxide clear
- high pressure should broaden the surrogate IADF and increase taper or bow tendency
- high RF should increase ion flux proxy, etch-rate proxy, and charging-risk proxy

## Limitations

- no reactor-scale plasma chemistry
- no true self-consistent RF sheath model
- no true dielectric charging solver unless future ViennaPS or local extensions provide it
- no SRIM/TRIM sputter data are fabricated; checked-in SRIM tables are templates until populated from traceable sources
- reduced plasma-state and surface-kinetics modules are priors/interfaces, not a reactor-scale chemistry solver
- surface-state outputs are observational proxies and do not represent a solved transient surface-reaction system yet
- CRANE/MOOSE, LXCat, RePlaChem, OES, charging, and sheath support are import/interface scaffolds only unless explicitly calibrated later
- surrogate plasma inputs are calibration-oriented proxies, not direct physical predictions
- public or literature data are priors only and may not match the final tool or stack
- fallback emulator outputs are profile emulator results, not validated native ViennaPS process simulations
- native proof runs are still calibrated topography studies, not validated reactor-scale predictions

## Future Hooks

The code leaves room for future additions such as GDS import, 3D trench or hole extensions, SEM calibration, Bayesian optimization, GP surrogates, OES-informed endpoint tuning, real IEDF import, and separate SiARC or SOC open-etch chemistry modules.
