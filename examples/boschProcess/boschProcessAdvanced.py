from argparse import ArgumentParser
from pathlib import Path
import math
import sys

import viennaps as ps


ANGSTROM_CUBED_TO_UM = (1.0e-8 ** 3) * 1.0e4
ATOM_FLUX_TO_MODEL_FLUX = 1.0e-15
GPU_ENGINES = {
    ps.FluxEngineType.GPU_DISK,
    ps.FluxEngineType.GPU_LINE,
    ps.FluxEngineType.GPU_TRIANGLE,
}


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def get_value(params, key, default=None):
    return params[key] if key in params else default


def get_string(params, key, default):
    return str(get_value(params, key, default)).strip()


def prefixed_key(prefix, key):
    return f"{prefix}{key[0].upper()}{key[1:]}"


def get_prefixed_value(params, prefix, key, default=None):
    if prefix:
        stage_key = prefixed_key(prefix, key)
        if stage_key in params:
            return params[stage_key]
    return get_value(params, key, default)


def lerp(start, end, fraction):
    return float(start) + (float(end) - float(start)) * fraction


def ramp_value(params, fraction, keys, default=None, scale=1.0):
    for key in keys:
        if key is None:
            continue

        start_key = f"{key}Start"
        end_key = f"{key}End"

        if start_key in params or end_key in params:
            start_value = get_value(params, start_key, get_value(params, end_key, default))
            end_value = get_value(params, end_key, start_value)
            if start_value is None:
                break
            return scale * lerp(start_value, end_value, fraction)

        if key in params:
            return scale * float(params[key])

    if default is None:
        raise KeyError(f"Missing required parameter. Tried keys: {keys}")
    return scale * float(default)


def maybe_legacy_velocity(params, coefficient_key, flux_key):
    if coefficient_key not in params or flux_key not in params:
        return None
    return (
        float(params[coefficient_key])
        * float(params[flux_key])
        * ANGSTROM_CUBED_TO_UM
    )


def angle_in_radians(params, degree_keys, radian_keys, default):
    for key in radian_keys:
        if key in params:
            return float(params[key])
    for key in degree_keys:
        if key in params:
            return math.radians(float(params[key]))
    return default


def make_material_value_map(values, default=1.0):
    material_map = ps.MaterialValueMap()
    material_map.setDefault(default)
    for material, value in values.items():
        material_map.set(material, float(value))
    return material_map


def material_map_get(material_map, material, default=None):
    if hasattr(material_map, "getDefault"):
        try:
            return material_map.get(material)
        except Exception:
            return default
    if hasattr(material_map, "get"):
        return material_map.get(material, default)
    return default


def material_map_set(material_map, material, value):
    if hasattr(material_map, "set"):
        material_map.set(material, float(value))
        return
    material_map[material] = float(value)


def configure_units(params):
    ps.Length.setUnit(get_string(params, "lengthUnit", "um"))
    ps.Time.setUnit(get_string(params, "timeUnit", "second"))


def configure_logging(params):
    level_name = get_string(params, "logLevel", "ERROR").upper()
    level = getattr(ps.LogLevel, level_name, ps.LogLevel.ERROR)
    ps.Logger.setLogLevel(level)


def feature_opening_width(params):
    feature_type = get_string(params, "featureType", "hole").lower()
    if feature_type == "trench":
        return float(get_value(params, "trenchWidth", 0.0))
    return 2.0 * float(get_value(params, "holeRadius", 0.0))


def estimate_polymer_budget(params, fraction):
    deposition = deposition_settings(params, fraction)
    breakthrough = breakthrough_settings(params, fraction)
    cleanup = cleanup_settings(params, fraction)

    deposited = deposition["time"] * (
        abs(deposition["neutral_velocity"]) + abs(deposition["ion_velocity"])
    )

    removed = 0.0
    if breakthrough["enabled"]:
        removed += breakthrough["time"] * (
            abs(breakthrough["poly_directional"]) + abs(breakthrough["poly_isotropic"])
        )
    if cleanup["enabled"]:
        removed += cleanup["time"] * (
            abs(cleanup["poly_directional"]) + abs(cleanup["poly_isotropic"])
        )

    return deposited, removed, deposited - removed


def print_recipe_sanity(params):
    opening = feature_opening_width(params)
    if opening <= 0.0:
        return

    start_dep, start_remove, start_net = estimate_polymer_budget(params, 0.0)
    end_dep, end_remove, end_net = estimate_polymer_budget(params, 1.0)

    print("-" * 72)
    print(f"Feature opening: {opening:.4f} um")
    print(
        "Cycle budget start:"
        f" deposit={start_dep:.4f} um,"
        f" pre-etch clear={start_remove:.4f} um,"
        f" net polymer={start_net:.4f} um"
    )
    print(
        "Cycle budget end:"
        f" deposit={end_dep:.4f} um,"
        f" pre-etch clear={end_remove:.4f} um,"
        f" net polymer={end_net:.4f} um"
    )

    warnings = []
    if start_dep > 0.25 * opening or end_dep > 0.25 * opening:
        warnings.append("Deposition per cycle is large relative to the opening width.")
    if start_net > 0.10 * opening or end_net > 0.10 * opening:
        warnings.append(
            "Net polymer budget before the main etch is high enough to risk pinch-off."
        )
    if get_string(params, "featureType", "hole").lower() == "trench" and as_bool(
        get_value(params, "halfTrench", False)
    ):
        warnings.append(
            "halfTrench=true is a symmetry optimization; surface renders will include the symmetry/domain wall."
        )
    if get_string(params, "featureType", "hole").lower() == "hole":
        hole_shape = get_string(params, "holeShape", "Full").lower()
        if hole_shape != "full":
            warnings.append(
                f"holeShape={hole_shape.capitalize()} uses symmetry reduction; the render will show only part of the hole."
            )

    for warning in warnings:
        print(f"WARNING: {warning}")


def resolve_flux_engine(params, use_gpu):
    if "fluxEngine" in params:
        try:
            engine = ps.util.convertFluxEngineType(str(params["fluxEngine"]))
        except Exception:
            legacy_map = {
                "AUTO": ps.FluxEngineType.AUTO,
                "CD": ps.FluxEngineType.CPU_DISK,
                "CT": ps.FluxEngineType.CPU_TRIANGLE,
                "GD": ps.FluxEngineType.GPU_DISK,
                "GL": ps.FluxEngineType.GPU_LINE,
                "GT": ps.FluxEngineType.GPU_TRIANGLE,
                "CPU_DISK": ps.FluxEngineType.CPU_DISK,
                "CPU_TRIANGLE": ps.FluxEngineType.CPU_TRIANGLE,
                "GPU_DISK": ps.FluxEngineType.GPU_DISK,
                "GPU_LINE": ps.FluxEngineType.GPU_LINE,
                "GPU_TRIANGLE": ps.FluxEngineType.GPU_TRIANGLE,
            }
            engine = legacy_map[get_string(params, "fluxEngine", "AUTO").upper()]
    else:
        engine = ps.FluxEngineType.GPU_TRIANGLE if use_gpu else ps.FluxEngineType.CPU_TRIANGLE

    if engine in GPU_ENGINES and not ps.gpuAvailable():
        print("GPU flux engine requested, but no GPU build is available. Falling back to CPU_TRIANGLE.")
        return ps.FluxEngineType.CPU_TRIANGLE
    return engine


def build_geometry(params):
    geometry = ps.d3.Domain(
        gridDelta=float(params["gridDelta"]),
        xExtent=float(params["xExtent"]),
        yExtent=float(params["yExtent"]),
    )

    feature_type = get_string(params, "featureType", "hole").lower()
    mask_height = float(get_value(params, "maskHeight", 0.0))
    mask_taper = float(get_value(params, "maskTaperAngle", get_value(params, "taperAngle", 0.0)))

    if feature_type == "trench":
        ps.d3.MakeTrench(
            domain=geometry,
            trenchWidth=float(params["trenchWidth"]),
            trenchDepth=float(get_value(params, "initialTrenchDepth", 0.0)),
            trenchTaperAngle=float(get_value(params, "trenchTaperAngle", 0.0)),
            maskHeight=mask_height,
            maskTaperAngle=mask_taper,
            halfTrench=as_bool(get_value(params, "halfTrench", False)),
        ).apply()
        return geometry

    shape_map = {
        "full": ps.HoleShape.FULL,
        "half": ps.HoleShape.HALF,
        "quarter": ps.HoleShape.QUARTER,
    }
    hole_shape_key = get_string(params, "holeShape", "Full").lower()
    hole_shape = shape_map[hole_shape_key]

    ps.d3.MakeHole(
        domain=geometry,
        holeRadius=float(params["holeRadius"]),
        holeDepth=float(get_value(params, "initialHoleDepth", 0.0)),
        holeTaperAngle=float(get_value(params, "holeTaperAngle", 0.0)),
        maskHeight=mask_height,
        maskTaperAngle=mask_taper,
        holeShape=hole_shape,
    ).apply()
    return geometry


def build_advection_params(params, prefix):
    adv = ps.AdvectionParameters()
    adv.timeStepRatio = float(get_prefixed_value(params, prefix, "timeStepRatio", 0.2))
    adv.calculateIntermediateVelocities = as_bool(
        get_prefixed_value(params, prefix, "calculateIntermediateVelocities", False)
    )
    adv.adaptiveTimeStepping = as_bool(
        get_prefixed_value(params, prefix, "adaptiveTimeStepping", False)
    )
    adv.checkDissipation = as_bool(get_prefixed_value(params, prefix, "checkDissipation", False))
    adv.ignoreVoids = as_bool(get_prefixed_value(params, prefix, "ignoreVoids", False))
    adv.velocityOutput = as_bool(get_prefixed_value(params, prefix, "velocityOutput", False))

    if get_prefixed_value(params, prefix, "adaptiveTimeStepSubdivisions") is not None:
        adv.adaptiveTimeStepSubdivisions = int(
            get_prefixed_value(params, prefix, "adaptiveTimeStepSubdivisions")
        )
    if get_prefixed_value(params, prefix, "dissipationAlpha") is not None:
        adv.dissipationAlpha = float(get_prefixed_value(params, prefix, "dissipationAlpha"))
    if get_prefixed_value(params, prefix, "spatialScheme") is not None:
        adv.spatialScheme = ps.util.convertSpatialScheme(
            str(get_prefixed_value(params, prefix, "spatialScheme"))
        )
    if get_prefixed_value(params, prefix, "integrationScheme") is not None:
        adv.integrationScheme = ps.util.convertIntegrationScheme(
            str(get_prefixed_value(params, prefix, "integrationScheme"))
        )
    if get_prefixed_value(params, prefix, "temporalScheme") is not None:
        adv.temporalScheme = ps.util.convertTemporalScheme(
            str(get_prefixed_value(params, prefix, "temporalScheme"))
        )
    return adv


def build_coverage_params(params, prefix):
    coverage = ps.CoverageParameters()
    coverage.maxIterations = int(get_prefixed_value(params, prefix, "coverageMaxIterations", 25))
    coverage.tolerance = float(get_prefixed_value(params, prefix, "coverageTolerance", 1.0e-4))
    return coverage


def build_ray_params(params, prefix):
    ray = ps.RayTracingParameters()
    ray.raysPerPoint = int(get_prefixed_value(params, prefix, "raysPerPoint", 1500))

    if get_prefixed_value(params, prefix, "diskRadius") is not None:
        ray.diskRadius = float(get_prefixed_value(params, prefix, "diskRadius"))
    if get_prefixed_value(params, prefix, "maxBoundaryHits") is not None:
        ray.maxBoundaryHits = int(get_prefixed_value(params, prefix, "maxBoundaryHits"))
    if get_prefixed_value(params, prefix, "maxReflections") is not None:
        ray.maxReflections = int(get_prefixed_value(params, prefix, "maxReflections"))
    if get_prefixed_value(params, prefix, "minNodeDistanceFactor") is not None:
        ray.minNodeDistanceFactor = float(
            get_prefixed_value(params, prefix, "minNodeDistanceFactor")
        )
    if get_prefixed_value(params, prefix, "rngSeed") is not None:
        ray.rngSeed = int(get_prefixed_value(params, prefix, "rngSeed"))
    if get_prefixed_value(params, prefix, "smoothingNeighbors") is not None:
        ray.smoothingNeighbors = int(get_prefixed_value(params, prefix, "smoothingNeighbors"))

    ray.ignoreFluxBoundaries = as_bool(
        get_prefixed_value(params, prefix, "ignoreFluxBoundaries", False)
    )
    ray.useRandomSeeds = as_bool(get_prefixed_value(params, prefix, "useRandomSeeds", False))
    return ray


def configure_transport_process(process, params, prefix, flux_engine, intermediate_path=None):
    process.setParameters(build_advection_params(params, prefix))
    process.setParameters(build_coverage_params(params, prefix))
    process.setParameters(build_ray_params(params, prefix))
    process.setFluxEngineType(flux_engine)
    if intermediate_path is not None:
        Path(intermediate_path).mkdir(parents=True, exist_ok=True)
        process.setIntermediateOutputPath(str(intermediate_path))


def configure_directional_process(process, params, prefix):
    process.setParameters(build_advection_params(params, prefix))


def make_material_rate_dict(rate_map):
    return {material: float(rate) for material, rate in rate_map.items() if float(rate) != 0.0}


def deposition_settings(params, fraction):
    legacy_ion_velocity = maybe_legacy_velocity(params, "alphaDep", "Flux_ionD")
    legacy_neutral_velocity = maybe_legacy_velocity(params, "betaDep", "Flux_neuD")
    return {
        "time": ramp_value(params, fraction, ["depTime"], default=3.0),
        "neutral_velocity": ramp_value(
            params,
            fraction,
            ["depositionNeutralVelocity"],
            default=legacy_neutral_velocity if legacy_neutral_velocity is not None else 0.0,
        ),
        "ion_velocity": ramp_value(
            params,
            fraction,
            ["depositionIonVelocity"],
            default=legacy_ion_velocity if legacy_ion_velocity is not None else 0.0,
        ),
        "sticking": ramp_value(
            params,
            fraction,
            ["depositionNeutralSticking", "stickingDep"],
            default=0.1,
        ),
        "ion_exponent": ramp_value(
            params,
            fraction,
            ["depositionIonExponent", "ionSourceExponent"],
            default=300.0,
        ),
        "theta_r_min": ramp_value(params, fraction, ["depositionThetaRMinDeg"], default=0.0),
        "theta_r_max": ramp_value(params, fraction, ["depositionThetaRMaxDeg"], default=90.0),
        "min_angle": ramp_value(params, fraction, ["depositionMinAngleDeg"], default=80.0),
        "b_sp": ramp_value(params, fraction, ["depositionBSp"], default=-1.0),
        "mean_energy": ramp_value(params, fraction, ["depositionMeanEnergy"], default=0.0),
        "sigma_energy": ramp_value(params, fraction, ["depositionSigmaEnergy"], default=0.0),
        "threshold_energy": ramp_value(
            params, fraction, ["depositionThresholdEnergy"], default=0.0
        ),
        "inflect_angle": ramp_value(
            params, fraction, ["depositionInflectAngleDeg"], default=89.0
        ),
        "n_l": ramp_value(params, fraction, ["depositionNL"], default=10.0),
    }


def breakthrough_settings(params, fraction):
    return {
        "enabled": as_bool(get_value(params, "enableBreakthrough", False)),
        "time": ramp_value(params, fraction, ["breakthroughTime"], default=0.0),
        "poly_directional": ramp_value(
            params, fraction, ["breakthroughPolyDirectionalRate"], default=0.0
        ),
        "poly_isotropic": ramp_value(
            params, fraction, ["breakthroughPolyIsotropicRate"], default=0.0
        ),
        "si_directional": ramp_value(
            params, fraction, ["breakthroughSiDirectionalRate"], default=0.0
        ),
        "si_isotropic": ramp_value(
            params, fraction, ["breakthroughSiIsotropicRate"], default=0.0
        ),
        "mask_directional": ramp_value(
            params, fraction, ["breakthroughMaskDirectionalRate"], default=0.0
        ),
        "mask_isotropic": ramp_value(
            params, fraction, ["breakthroughMaskIsotropicRate"], default=0.0
        ),
    }


def cleanup_settings(params, fraction):
    return {
        "enabled": as_bool(get_value(params, "enableCleanup", False)),
        "time": ramp_value(params, fraction, ["cleanupTime"], default=0.0),
        "poly_directional": ramp_value(
            params, fraction, ["cleanupPolyDirectionalRate"], default=0.0
        ),
        "poly_isotropic": ramp_value(
            params, fraction, ["cleanupPolyIsotropicRate"], default=0.0
        ),
        "si_directional": ramp_value(
            params, fraction, ["cleanupSiDirectionalRate"], default=0.0
        ),
        "si_isotropic": ramp_value(
            params, fraction, ["cleanupSiIsotropicRate"], default=0.0
        ),
        "mask_directional": ramp_value(
            params, fraction, ["cleanupMaskDirectionalRate"], default=0.0
        ),
        "mask_isotropic": ramp_value(
            params, fraction, ["cleanupMaskIsotropicRate"], default=0.0
        ),
    }


def legacy_etch_settings(params, fraction):
    legacy_flux_ion = float(get_value(params, "Flux_ionE", 0.0))
    legacy_flux_neutral = float(get_value(params, "Flux_neuE", 0.0))
    legacy_ion_poly = maybe_legacy_velocity(params, "alphaPoly", "Flux_ionE")
    legacy_ion_si = maybe_legacy_velocity(params, "alphaSubs", "Flux_ionE")
    legacy_ion_mask = maybe_legacy_velocity(params, "alphaMask", "Flux_ionE")
    legacy_neutral_poly = maybe_legacy_velocity(params, "betaPoly", "Flux_neuE")
    legacy_neutral_si = maybe_legacy_velocity(params, "betaSubs", "Flux_neuE")
    legacy_neutral_mask = maybe_legacy_velocity(params, "betaMask", "Flux_neuE")
    return {
        "time": ramp_value(params, fraction, ["etchTime"], default=8.0),
        "neutral_sticking": make_material_value_map(
            {
                ps.Material.Si: ramp_value(
                    params, fraction, ["stickingEtchSubs", "betaESi"], default=0.7
                ),
                ps.Material.Mask: ramp_value(
                    params, fraction, ["stickingEtchMask", "betaEMask"], default=0.02
                ),
                ps.Material.Polymer: ramp_value(
                    params, fraction, ["stickingEtchPoly", "betaEPolymer"], default=0.02
                ),
            }
        ),
        "ion_exponent": ramp_value(
            params,
            fraction,
            ["etchIonExponent", "ionExponent", "ionSourceExponent"],
            default=500.0,
        ),
        "theta_r_min": ramp_value(params, fraction, ["thetaRMinDeg"], default=70.0),
        "theta_r_max": ramp_value(params, fraction, ["thetaRMaxDeg"], default=90.0),
        "min_angle": ramp_value(params, fraction, ["ionMinAngleDeg"], default=80.0),
        "b_sp": ramp_value(params, fraction, ["etchIonBSp"], default=-1.0),
        "mean_energy": ramp_value(params, fraction, ["meanEnergy"], default=100.0),
        "sigma_energy": ramp_value(params, fraction, ["sigmaEnergy"], default=10.0),
        "threshold_energy": ramp_value(params, fraction, ["etchThresholdEnergy"], default=0.0),
        "inflect_angle": ramp_value(params, fraction, ["ionInflectAngleDeg"], default=89.0),
        "n_l": ramp_value(params, fraction, ["ionNL"], default=10.0),
        "ion_poly": ramp_value(
            params,
            fraction,
            ["etchIonVelocityPoly"],
            default=legacy_ion_poly if legacy_ion_poly is not None and legacy_flux_ion > 0 else 0.0,
        ),
        "ion_si": ramp_value(
            params,
            fraction,
            ["etchIonVelocitySi", "etchIonVelocitySubstrate"],
            default=legacy_ion_si if legacy_ion_si is not None and legacy_flux_ion > 0 else 0.0,
        ),
        "ion_mask": ramp_value(
            params,
            fraction,
            ["etchIonVelocityMask"],
            default=legacy_ion_mask if legacy_ion_mask is not None and legacy_flux_ion > 0 else 0.0,
        ),
        "neutral_poly": ramp_value(
            params,
            fraction,
            ["etchNeutralVelocityPoly"],
            default=legacy_neutral_poly
            if legacy_neutral_poly is not None and legacy_flux_neutral > 0
            else 0.0,
        ),
        "neutral_si": ramp_value(
            params,
            fraction,
            ["etchNeutralVelocitySi", "etchNeutralVelocitySubstrate"],
            default=legacy_neutral_si
            if legacy_neutral_si is not None and legacy_flux_neutral > 0
            else 0.0,
        ),
        "neutral_mask": ramp_value(
            params,
            fraction,
            ["etchNeutralVelocityMask"],
            default=legacy_neutral_mask
            if legacy_neutral_mask is not None and legacy_flux_neutral > 0
            else 0.0,
        ),
    }


def build_sf6c4f8_parameters(params, fraction):
    model_params = ps.d3.SF6C4F8Etching.defaultParameters()

    default_ion_flux = get_value(params, "Flux_ionE")
    default_etchant_flux = get_value(params, "Flux_neuE")

    model_params.ionFlux = ramp_value(
        params,
        fraction,
        ["etchIonFlux", "ionFlux"],
        default=(float(default_ion_flux) * ATOM_FLUX_TO_MODEL_FLUX)
        if default_ion_flux is not None
        else model_params.ionFlux,
    )
    model_params.etchantFlux = ramp_value(
        params,
        fraction,
        ["etchantFlux"],
        default=(float(default_etchant_flux) * ATOM_FLUX_TO_MODEL_FLUX)
        if default_etchant_flux is not None
        else model_params.etchantFlux,
    )
    model_params.passivationFlux = 0.0
    model_params.etchStopDepth = float(get_value(params, "etchStopDepth", -sys.float_info.max))

    material_map_set(
        model_params.beta_E,
        ps.Material.Si,
        ramp_value(
            params,
            fraction,
            ["betaESi", "stickingEtchSubs"],
            default=material_map_get(model_params.beta_E, ps.Material.Si),
        ),
    )
    material_map_set(
        model_params.beta_E,
        ps.Material.Mask,
        ramp_value(
            params,
            fraction,
            ["betaEMask", "stickingEtchMask"],
            default=material_map_get(model_params.beta_E, ps.Material.Mask),
        ),
    )
    material_map_set(
        model_params.beta_E,
        ps.Material.Polymer,
        ramp_value(
            params,
            fraction,
            ["betaEPolymer", "stickingEtchPoly"],
            default=material_map_get(model_params.beta_E, ps.Material.Polymer),
        ),
    )

    if "rateFactorSi" in params:
        material_map_set(model_params.rateFactors, ps.Material.Si, float(params["rateFactorSi"]))
    if "rateFactorMask" in params:
        material_map_set(
            model_params.rateFactors,
            ps.Material.Mask,
            float(params["rateFactorMask"]),
        )
    if "rateFactorPolymer" in params:
        material_map_set(
            model_params.rateFactors,
            ps.Material.Polymer,
            float(params["rateFactorPolymer"]),
        )

    field_map = [
        (model_params.Mask, "rho", ["maskRho"]),
        (model_params.Mask, "Eth_sp", ["maskEthSp"]),
        (model_params.Mask, "A_sp", ["maskASp"]),
        (model_params.Mask, "B_sp", ["maskBSp"]),
        (model_params.Polymer, "rho", ["polymerRho"]),
        (model_params.Polymer, "Eth_sp", ["polymerEthSp"]),
        (model_params.Polymer, "A_sp", ["polymerASp"]),
        (model_params.Polymer, "B_sp", ["polymerBSp"]),
        (model_params.Polymer, "a1", ["polymerA1"]),
        (model_params.Polymer, "a2", ["polymerA2"]),
        (model_params.Polymer, "a3", ["polymerA3"]),
        (model_params.Polymer, "a4", ["polymerA4"]),
        (model_params.Substrate, "rho", ["substrateRho"]),
        (model_params.Substrate, "Eth_sp", ["substrateEthSp"]),
        (model_params.Substrate, "Eth_ie", ["substrateEthIe"]),
        (model_params.Substrate, "A_sp", ["substrateASp"]),
        (model_params.Substrate, "B_sp", ["substrateBSp"]),
        (model_params.Substrate, "A_ie", ["substrateAIe"]),
        (model_params.Substrate, "B_ie", ["substrateBIe"]),
        (model_params.Substrate, "k_sigma", ["substrateKSigma"]),
        (model_params.Substrate, "beta_sigma", ["substrateBetaSigma"]),
        (model_params.Passivation, "Eth_ie", ["passivationEthIe"]),
        (model_params.Passivation, "A_ie", ["passivationAIe"]),
    ]

    for target, attribute, keys in field_map:
        for key in keys:
            if key in params:
                setattr(target, attribute, float(params[key]))
                break

    model_params.Polymer.usePolyCosThetaYield = as_bool(
        get_value(
            params,
            "polymerUsePolyCosThetaYield",
            getattr(model_params.Polymer, "usePolyCosThetaYield", False),
        )
    )

    model_params.Ions.meanEnergy = ramp_value(
        params, fraction, ["meanEnergy"], default=model_params.Ions.meanEnergy
    )
    model_params.Ions.sigmaEnergy = ramp_value(
        params, fraction, ["sigmaEnergy"], default=model_params.Ions.sigmaEnergy
    )
    model_params.Ions.exponent = ramp_value(
        params,
        fraction,
        ["etchIonExponent", "ionExponent", "ionSourceExponent"],
        default=model_params.Ions.exponent,
    )
    model_params.Ions.inflectAngle = angle_in_radians(
        params,
        ["ionInflectAngleDeg", "etchIonInflectAngleDeg"],
        ["ionInflectAngleRad", "etchIonInflectAngleRad"],
        model_params.Ions.inflectAngle,
    )
    model_params.Ions.minAngle = angle_in_radians(
        params,
        ["ionMinAngleDeg", "etchIonMinAngleDeg"],
        ["ionMinAngleRad", "etchIonMinAngleRad"],
        model_params.Ions.minAngle,
    )
    model_params.Ions.thetaRMin = angle_in_radians(
        params,
        ["thetaRMinDeg", "etchThetaRMinDeg"],
        ["thetaRMinRad", "etchThetaRMinRad"],
        model_params.Ions.thetaRMin,
    )
    model_params.Ions.thetaRMax = angle_in_radians(
        params,
        ["thetaRMaxDeg", "etchThetaRMaxDeg"],
        ["thetaRMaxRad", "etchThetaRMaxRad"],
        model_params.Ions.thetaRMax,
    )
    if "ionNL" in params:
        model_params.Ions.n_l = float(params["ionNL"])
    elif "etchIonNL" in params:
        model_params.Ions.n_l = float(params["etchIonNL"])

    return model_params


def build_deposition_process(geometry, params, fraction, use_gpu_backend, flux_engine, intermediate_path):
    settings = deposition_settings(params, fraction)
    if settings["time"] <= 0:
        return None, settings

    model_namespace = ps.d3.gpu if use_gpu_backend else ps.d3
    model = model_namespace.MultiParticleProcess()
    model.addNeutralParticle(settings["sticking"], "neutralFlux")
    model.addIonParticle(
        settings["ion_exponent"],
        settings["theta_r_min"],
        settings["theta_r_max"],
        settings["min_angle"],
        settings["b_sp"],
        settings["mean_energy"],
        settings["sigma_energy"],
        settings["threshold_energy"],
        settings["inflect_angle"],
        settings["n_l"],
        "ionFlux",
    )

    ion_velocity = settings["ion_velocity"]
    neutral_velocity = settings["neutral_velocity"]

    def rate_function(fluxes, material):
        return fluxes[1] * ion_velocity + fluxes[0] * neutral_velocity

    model.setRateFunction(rate_function)
    process = ps.d3.Process(geometry, model, settings["time"])
    configure_transport_process(process, params, "dep", flux_engine, intermediate_path)
    return process, settings


def build_directional_rate_process(
    geometry,
    params,
    prefix,
    settings,
    flux_engine,
    intermediate_path=None,
):
    if not settings["enabled"] or settings["time"] <= 0:
        return None

    directional_rates = make_material_rate_dict(
        {
            ps.Material.Polymer: settings["poly_directional"],
            ps.Material.Si: settings["si_directional"],
            ps.Material.Mask: settings["mask_directional"],
        }
    )
    isotropic_rates = make_material_rate_dict(
        {
            ps.Material.Polymer: settings["poly_isotropic"],
            ps.Material.Si: settings["si_isotropic"],
            ps.Material.Mask: settings["mask_isotropic"],
        }
    )

    processes = []

    if directional_rates:
        sticking = float(get_prefixed_value(params, prefix, "sticking", 1.0))
        source_exponent = float(
            get_prefixed_value(
                params,
                prefix,
                "sourceExponent",
                get_value(params, "ionSourceExponent", 1000.0),
            )
        )

        directional_model = ps.d3.SingleParticleProcess(
            directional_rates,
            sticking,
            source_exponent,
        )
        directional_model.setPrimaryDirection([0.0, 0.0, -1.0])
        directional_process = ps.d3.Process(geometry, directional_model, settings["time"])
        configure_transport_process(
            directional_process,
            params,
            prefix,
            flux_engine,
            intermediate_path,
        )
        processes.append(directional_process)

    if isotropic_rates:
        isotropic_model = ps.d3.IsotropicProcess(isotropic_rates, 0.0)
        isotropic_process = ps.d3.Process(geometry, isotropic_model, settings["time"])
        configure_directional_process(isotropic_process, params, prefix)
        processes.append(isotropic_process)

    if not processes:
        return None

    return processes


def build_etch_process(geometry, params, fraction, use_gpu_backend, flux_engine, intermediate_path):
    etch_mode = get_string(params, "etchModel", "sf6c4f8").lower()

    if etch_mode == "legacy":
        settings = legacy_etch_settings(params, fraction)
        model_namespace = ps.d3.gpu if use_gpu_backend else ps.d3
        model = model_namespace.MultiParticleProcess()
        model.addNeutralParticle(settings["neutral_sticking"], 1.0, "neutralFlux")
        model.addIonParticle(
            settings["ion_exponent"],
            settings["theta_r_min"],
            settings["theta_r_max"],
            settings["min_angle"],
            settings["b_sp"],
            settings["mean_energy"],
            settings["sigma_energy"],
            settings["threshold_energy"],
            settings["inflect_angle"],
            settings["n_l"],
            "ionFlux",
        )

        ion_poly = settings["ion_poly"]
        ion_si = settings["ion_si"]
        ion_mask = settings["ion_mask"]
        neutral_poly = settings["neutral_poly"]
        neutral_si = settings["neutral_si"]
        neutral_mask = settings["neutral_mask"]

        def rate_function(fluxes, material):
            if material == ps.Material.Mask:
                return fluxes[1] * ion_mask + fluxes[0] * neutral_mask
            if material == ps.Material.Polymer:
                return fluxes[1] * ion_poly + fluxes[0] * neutral_poly
            if material == ps.Material.Si:
                return fluxes[1] * ion_si + fluxes[0] * neutral_si
            return 0.0

        model.setRateFunction(rate_function)
        process = ps.d3.Process(geometry, model, settings["time"])
        configure_transport_process(process, params, "etch", flux_engine, intermediate_path)
        return process, etch_mode, settings

    sf6c4f8_params = build_sf6c4f8_parameters(params, fraction)
    process_time = ramp_value(params, fraction, ["etchTime"], default=8.0)
    model = ps.d3.SF6C4F8Etching(sf6c4f8_params)
    process = ps.d3.Process(geometry, model, process_time)
    configure_transport_process(process, params, "etch", flux_engine, intermediate_path)
    settings = {
        "time": process_time,
        "ion_flux": sf6c4f8_params.ionFlux,
        "etchant_flux": sf6c4f8_params.etchantFlux,
        "mean_energy": sf6c4f8_params.Ions.meanEnergy,
        "sigma_energy": sf6c4f8_params.Ions.sigmaEnergy,
        "ion_exponent": sf6c4f8_params.Ions.exponent,
    }
    return process, etch_mode, settings


def ensure_output_dirs(root_path, write_hulls, write_intermediate):
    root_path.mkdir(parents=True, exist_ok=True)
    surface_dir = root_path / "surfaces"
    surface_dir.mkdir(exist_ok=True)

    hull_dir = None
    if write_hulls:
        hull_dir = root_path / "hulls"
        hull_dir.mkdir(exist_ok=True)

    intermediate_dir = None
    if write_intermediate:
        intermediate_dir = root_path / "intermediate"
        intermediate_dir.mkdir(exist_ok=True)

    return surface_dir, hull_dir, intermediate_dir


def save_surface(geometry, path, add_interfaces=True):
    geometry.saveSurfaceMesh(str(path), add_interfaces)


def save_hull(geometry, path, bottom_extension):
    geometry.saveHullMesh(str(path), bottom_extension)


def maybe_save_state(
    geometry,
    surface_dir,
    hull_dir,
    cycle_index,
    stage,
    save_every,
    bottom_extension,
):
    if save_every <= 0:
        return
    if (cycle_index + 1) % save_every != 0:
        return

    stem = f"cycle_{cycle_index + 1:03d}_{stage}"
    save_surface(geometry, surface_dir / f"{stem}.vtp")
    if hull_dir is not None:
        save_hull(geometry, hull_dir / stem, bottom_extension)


def print_cycle_header(cycle_index, num_cycles):
    print("-" * 72)
    print(f"Cycle {cycle_index + 1}/{num_cycles}")


def print_deposition_summary(settings):
    print(
        "  Deposition:"
        f" t={settings['time']:.3f},"
        f" v_n={settings['neutral_velocity']:.4e} um/s,"
        f" v_i={settings['ion_velocity']:.4e} um/s,"
        f" ionExp={settings['ion_exponent']:.1f}"
    )


def print_breakthrough_summary(settings):
    if not settings["enabled"] or settings["time"] <= 0:
        return
    print(
        "  Breakthrough:"
        f" t={settings['time']:.3f},"
        f" poly=({settings['poly_directional']:.4e}, {settings['poly_isotropic']:.4e}),"
        f" si=({settings['si_directional']:.4e}, {settings['si_isotropic']:.4e})"
    )


def print_cleanup_summary(settings):
    if not settings["enabled"] or settings["time"] <= 0:
        return
    print(
        "  Cleanup:"
        f" t={settings['time']:.3f},"
        f" poly=({settings['poly_directional']:.4e}, {settings['poly_isotropic']:.4e}),"
        f" si=({settings['si_directional']:.4e}, {settings['si_isotropic']:.4e})"
    )


def print_etch_summary(mode, settings):
    if mode == "legacy":
        print(
            "  Etch (legacy):"
            f" t={settings['time']:.3f},"
            f" Si=({settings['ion_si']:.4e}, {settings['neutral_si']:.4e}),"
            f" Poly=({settings['ion_poly']:.4e}, {settings['neutral_poly']:.4e}),"
            f" ionExp={settings['ion_exponent']:.1f}"
        )
        return

    print(
        "  Etch (SF6/C4F8):"
        f" t={settings['time']:.3f},"
        f" ionFlux={settings['ion_flux']:.2f},"
        f" etchantFlux={settings['etchant_flux']:.2f},"
        f" E={settings['mean_energy']:.1f} +/- {settings['sigma_energy']:.1f} eV,"
        f" ionExp={settings['ion_exponent']:.1f}"
    )


def apply_stage(process, geometry, clean_stray_points):
    if process is None:
        return
    if isinstance(process, (list, tuple)):
        for single_process in process:
            single_process.apply()
            if clean_stray_points:
                geometry.removeStrayPoints()
        return
    process.apply()
    if clean_stray_points:
        geometry.removeStrayPoints()


def main():
    parser = ArgumentParser(
        prog="boschProcessAdvanced",
        description=(
            "Run a multi-stage Bosch DRIE recipe with configurable deposition, "
            "breakthrough, cleanup, and SF6/C4F8 or legacy etch physics."
        ),
    )
    parser.add_argument("filename", help="Path to the ViennaPS config file")
    parser.add_argument(
        "--cycles",
        type=int,
        default=None,
        help="Override numCycles from the config file",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override outputDir from the config file",
    )
    args = parser.parse_args()

    ps.setDimension(3)

    params = ps.readConfigFile(args.filename)
    configure_units(params)
    configure_logging(params)

    if "numThreads" in params:
        ps.setNumThreads(int(params["numThreads"]))

    allow_gpu = as_bool(get_value(params, "useGPU", True))
    use_gpu_backend = allow_gpu and ps.gpuAvailable()
    flux_engine = resolve_flux_engine(params, use_gpu_backend)

    geometry = build_geometry(params)
    geometry.duplicateTopLevelSet(ps.Material.Polymer)

    output_root = Path(str(args.output_dir).strip()) if args.output_dir else Path(
        get_string(params, "outputDir", "advancedBoschRun")
    )
    write_hulls = as_bool(get_value(params, "writeHullMeshes", False))
    write_intermediate = as_bool(get_value(params, "writeIntermediateProcessData", False))
    surface_dir, hull_dir, intermediate_dir = ensure_output_dirs(
        output_root, write_hulls, write_intermediate
    )

    hull_bottom_extension = float(get_value(params, "hullBottomExtension", 0.05))
    save_every = int(get_value(params, "saveEvery", 1))
    clean_stray_points = as_bool(get_value(params, "cleanupStrayPoints", True))
    num_cycles = int(args.cycles if args.cycles is not None else params["numCycles"])

    save_surface(geometry, surface_dir / "initial.vtp")
    if hull_dir is not None:
        save_hull(geometry, hull_dir / "initial", hull_bottom_extension)

    print(f"Output directory: {output_root.resolve()}")
    print(f"Flux engine: {flux_engine.name}")
    print(f"GPU backend enabled: {use_gpu_backend}")
    print(f"Cycles: {num_cycles}")
    print_recipe_sanity(params)

    for cycle_index in range(num_cycles):
        fraction = 0.0 if num_cycles <= 1 else cycle_index / float(num_cycles - 1)
        print_cycle_header(cycle_index, num_cycles)

        deposition_process, dep_settings = build_deposition_process(
            geometry,
            params,
            fraction,
            use_gpu_backend and flux_engine in GPU_ENGINES,
            flux_engine,
            intermediate_dir / f"cycle_{cycle_index + 1:03d}" / "deposition"
            if intermediate_dir is not None
            else None,
        )
        breakthrough = breakthrough_settings(params, fraction)
        breakthrough_process = build_directional_rate_process(
            geometry,
            params,
            "breakthrough",
            breakthrough,
            flux_engine,
            intermediate_dir / f"cycle_{cycle_index + 1:03d}" / "breakthrough"
            if intermediate_dir is not None
            else None,
        )
        cleanup = cleanup_settings(params, fraction)
        cleanup_process = build_directional_rate_process(
            geometry,
            params,
            "cleanup",
            cleanup,
            flux_engine,
            intermediate_dir / f"cycle_{cycle_index + 1:03d}" / "cleanup"
            if intermediate_dir is not None
            else None,
        )
        etch_process, etch_mode, etch_settings = build_etch_process(
            geometry,
            params,
            fraction,
            use_gpu_backend and flux_engine in GPU_ENGINES,
            flux_engine,
            intermediate_dir / f"cycle_{cycle_index + 1:03d}" / "etch"
            if intermediate_dir is not None
            else None,
        )

        print_deposition_summary(dep_settings)
        print_breakthrough_summary(breakthrough)
        print_etch_summary(etch_mode, etch_settings)
        print_cleanup_summary(cleanup)

        maybe_save_state(
            geometry,
            surface_dir,
            hull_dir,
            cycle_index,
            "pre",
            save_every,
            hull_bottom_extension,
        )

        print("    applying deposition")
        apply_stage(deposition_process, geometry, clean_stray_points)
        maybe_save_state(
            geometry,
            surface_dir,
            hull_dir,
            cycle_index,
            "after_dep",
            save_every,
            hull_bottom_extension,
        )

        if breakthrough_process is not None:
            print("    applying breakthrough")
            apply_stage(breakthrough_process, geometry, clean_stray_points)
            maybe_save_state(
                geometry,
                surface_dir,
                hull_dir,
                cycle_index,
                "after_breakthrough",
                save_every,
                hull_bottom_extension,
            )

        print("    applying etch")
        apply_stage(etch_process, geometry, clean_stray_points)
        maybe_save_state(
            geometry,
            surface_dir,
            hull_dir,
            cycle_index,
            "after_etch",
            save_every,
            hull_bottom_extension,
        )

        if cleanup_process is not None:
            print("    applying cleanup")
            apply_stage(cleanup_process, geometry, clean_stray_points)
            maybe_save_state(
                geometry,
                surface_dir,
                hull_dir,
                cycle_index,
                "after_cleanup",
                save_every,
                hull_bottom_extension,
            )

    save_surface(geometry, surface_dir / "final.vtp")
    if hull_dir is not None:
        save_hull(geometry, hull_dir / "final", hull_bottom_extension)
    geometry.saveVolumeMesh(str(output_root / "final_volume"))

    print("-" * 72)
    print("Finished.")
    print(f"Final surface: {(surface_dir / 'final.vtp').resolve()}")
    print(f"Final volume:  {(output_root / 'final_volume.vtu').resolve()}")


if __name__ == "__main__":
    main()
