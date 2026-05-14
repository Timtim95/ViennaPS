# SRIM/TRIM Sputter Yield Inputs

This folder stores sputter-yield tables exported from SRIM/TRIM, measured ion-beam sputter data, or vetted literature values.

The simulator must not invent SRIM results. The checked-in template is intentionally empty apart from headers. Populate rows only from a traceable source and keep the source fields filled.

Expected use:

1. Run SRIM/TRIM angle and energy sweeps offline for a projectile/target pair such as `Ar+` on `SiO2`.
2. Convert the output into `srim_yield_template.csv` format.
3. Use `python src/sputter_yield.py --srim-csv data/srim/your_table.csv --summary` to validate coverage.
4. Use the interpolation API to compute `Y(material, projectile, energy_eV, incidence_angle_deg)`.
5. Fit or map the table into native ViennaPS sputter parameters only as a calibrated prior.

Important limitations:

- SRIM provides ballistic sputter/recoil physics, not fluorocarbon chemical etch kinetics.
- SRIM does not model polymer passivation, charging, radical chemistry, or sheath dynamics.
- Mixed targets such as SOC and SiARC require measured composition or a documented effective-mixture assumption.
