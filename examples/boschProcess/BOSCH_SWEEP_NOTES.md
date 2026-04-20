# Bosch Sweep Notes

This note captures the recent 2D Bosch preview calibration work in
`boschProcessSimulateAdvanced.py`.

## Current preview driver

- Script: `examples/boschProcess/boschProcessSimulateAdvanced.py`
- Units: micrometers and seconds
- Geometry: `trenchWidth=0.55 um`, `maskHeight=0.65 um`, `maskTaperAngle=0`
- Numerics: `gridDelta=0.02`, `raysPerPoint=900`, dynamic aspect-ratio tracking enabled

## Preview recipes

- Low-taper preview:
  `examples/boschProcess/configBoschPhysical20LowTaperPreview.txt`
- Reduced-necking preview:
  `examples/boschProcess/configBoschPhysical20LowNeckPreview.txt`

The reduced-necking preview lowers passivation carryover, strengthens the
bottom-clear step, and lengthens the anisotropic etch pulse.

## Measured geometry after 20 cycles

Measurements were extracted from the saved `cycle_020_after_etch.vtp`
surface using the same scanline logic used by the simulation driver.

| Recipe | Depth (um) | Opening (um) | Throat (um) | Bottom (um) | AR by throat | Taper from vertical (deg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low taper | 1.6315 | 0.6513 | 0.3567 | 0.3667 | 4.57 | 4.99 |
| Low neck | 1.7586 | 0.6730 | 0.4176 | 0.4176 | 4.21 | 4.15 |

## Interpretation

- The reduced-necking recipe etched deeper than the earlier low-taper preview.
- The throat stayed wider, so the trench is less pinched.
- Aspect ratio by throat width dropped slightly because the throat is more open.
- The new result is a better calibration point for "deeper with less necking",
  even though it is not yet a high-scallop Bosch profile.

## Output files

- New preview surface:
  `examples/boschProcess/runs/physical20_low_neck_preview/surfaces/final_with_polymer.vtp`
- New preview volume:
  `examples/boschProcess/runs/physical20_low_neck_preview/final_with_polymer_volume.vtu`

## Run command

```powershell
cd C:\ViennaPS-src
& 'C:\Users\lundt\PycharmProjects\ViennaPS\.venv\Scripts\Activate.ps1'
python .\examples\boschProcess\boschProcessSimulateAdvanced.py .\examples\boschProcess\configBoschPhysical20LowNeckPreview.txt
```

## Next target

The next iteration should preserve the wider throat while pushing deeper
bottom advance and increasing cycle contrast enough to form more pronounced
Bosch scallops.
