from argparse import ArgumentParser
from pathlib import Path
import math
import sys

import viennaps as ps


def get_value(params, key, default=None):
    return params[key] if key in params else default


def get_string(params, key, default=""):
    value = get_value(params, key, default)
    if value is None:
        return ""
    return str(value).strip()


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def ramp_value(params, base_key, fraction, default):
    start_key = f"{base_key}Start"
    end_key = f"{base_key}End"
    if start_key in params or end_key in params:
        start = float(get_value(params, start_key, get_value(params, end_key, default)))
        end = float(get_value(params, end_key, start))
        return start + (end - start) * fraction
    if base_key in params:
        return float(params[base_key])
    return float(default)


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


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_direction(dim):
    direction = [0.0, 0.0, 0.0]
    direction[dim - 1] = -1.0
    return direction


def configure_units(params):
    ps.Length.setUnit(get_string(params, "lengthUnit", "um"))
    ps.Time.setUnit(get_string(params, "timeUnit", "second"))


def configure_logging(params):
    level_name = get_string(params, "logLevel", "ERROR").upper()
    level = getattr(ps.LogLevel, level_name, ps.LogLevel.ERROR)
    ps.Logger.setLogLevel(level)


def resolve_flux_engine(params):
    if "fluxEngine" not in params:
        return None
    try:
        return ps.util.convertFluxEngineType(get_string(params, "fluxEngine", "CT"))
    except Exception:
        legacy = {
            "AUTO": ps.FluxEngineType.AUTO,
            "CD": ps.FluxEngineType.CPU_DISK,
            "CT": ps.FluxEngineType.CPU_TRIANGLE,
        }
        return legacy[get_string(params, "fluxEngine", "CT").upper()]


def build_advection_params(params):
    adv = ps.AdvectionParameters()
    adv.timeStepRatio = float(get_value(params, "timeStepRatio", 0.2))
    adv.calculateIntermediateVelocities = as_bool(
        get_value(params, "calculateIntermediateVelocities", False)
    )
    adv.adaptiveTimeStepping = as_bool(get_value(params, "adaptiveTimeStepping", False))
    if "spatialScheme" in params:
        adv.spatialScheme = ps.util.convertSpatialScheme(get_string(params, "spatialScheme"))
    if "temporalScheme" in params:
        adv.temporalScheme = ps.util.convertTemporalScheme(get_string(params, "temporalScheme"))
    return adv


def build_coverage_params(params):
    coverage = ps.CoverageParameters()
    coverage.maxIterations = int(get_value(params, "coverageMaxIterations", 15))
    coverage.tolerance = float(get_value(params, "coverageTolerance", 1.0e-4))
    return coverage


def build_ray_params(params):
    ray = ps.RayTracingParameters()
    ray.raysPerPoint = int(get_value(params, "raysPerPoint", 800))
    if "maxBoundaryHits" in params:
        ray.maxBoundaryHits = int(params["maxBoundaryHits"])
    if "maxReflections" in params:
        ray.maxReflections = int(params["maxReflections"])
    if "smoothingNeighbors" in params:
        ray.smoothingNeighbors = int(params["smoothingNeighbors"])
    return ray


def configure_process(process, adv_params, coverage_params, ray_params, flux_engine):
    process.setParameters(adv_params)
    process.setParameters(coverage_params)
    process.setParameters(ray_params)
    if flux_engine is not None:
        process.setFluxEngineType(flux_engine)


def build_geometry(params):
    geometry = ps.Domain(
        gridDelta=float(params["gridDelta"]),
        xExtent=float(params["xExtent"]),
        yExtent=float(params["yExtent"]),
    )
    ps.MakeTrench(
        domain=geometry,
        trenchWidth=float(params["trenchWidth"]),
        trenchDepth=float(get_value(params, "initialTrenchDepth", 0.0)),
        maskHeight=float(params["maskHeight"]),
        maskTaperAngle=float(get_value(params, "maskTaperAngle", 0.0)),
        halfTrench=as_bool(get_value(params, "halfTrench", False)),
    ).apply()
    return geometry


def scanline_width(nodes, lines, y_value):
    intersections = []
    eps = 1.0e-12
    for start_idx, end_idx in lines:
        p0 = nodes[start_idx]
        p1 = nodes[end_idx]
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])

        if abs(y1 - y0) < eps:
            if abs(y_value - y0) < eps:
                intersections.extend([x0, x1])
            continue

        if (y0 <= y_value <= y1) or (y1 <= y_value <= y0):
            t = (y_value - y0) / (y1 - y0)
            if -eps <= t <= 1.0 + eps:
                intersections.append(x0 + t * (x1 - x0))

    if not intersections:
        return None

    left_candidates = [x for x in intersections if x <= 0.0]
    right_candidates = [x for x in intersections if x >= 0.0]
    if not left_candidates or not right_candidates:
        return None

    left_x = max(left_candidates)
    right_x = min(right_candidates)
    width = right_x - left_x
    if width <= 0.0:
        return None
    return width


def measure_trench_state(domain, params, initial_surface_y, initial_width):
    mesh = domain.getSurfaceMesh()
    nodes = mesh.getNodes()
    lines = mesh.getLines()
    if not nodes or not lines:
        return None

    ys = [float(node[1]) for node in nodes]
    bottom_y = min(ys)
    depth = max(0.0, initial_surface_y - bottom_y)

    grid_delta = float(params["gridDelta"])
    probe_depth = float(get_value(params, "measurementProbeDepth", 2.0 * grid_delta))
    sample_count = max(4, int(get_value(params, "measurementSamples", 24)))

    top_probe_y = initial_surface_y - max(0.5 * grid_delta, probe_depth)
    opening_width = scanline_width(nodes, lines, top_probe_y)
    if opening_width is None:
        opening_width = initial_width

    throat_width = opening_width
    bottom_probe_y = bottom_y + max(0.5 * grid_delta, probe_depth)
    if depth > 2.0 * probe_depth:
        start_y = min(top_probe_y, initial_surface_y - 0.5 * grid_delta)
        end_y = max(bottom_probe_y, bottom_y + 0.5 * grid_delta)
        if start_y > end_y:
            for sample_index in range(sample_count):
                if sample_count == 1:
                    sample_y = 0.5 * (start_y + end_y)
                else:
                    fraction = sample_index / float(sample_count - 1)
                    sample_y = start_y + (end_y - start_y) * fraction
                width = scanline_width(nodes, lines, sample_y)
                if width is not None:
                    throat_width = min(throat_width, width)

    bottom_width = scanline_width(nodes, lines, bottom_probe_y)
    if bottom_width is None:
        bottom_width = throat_width

    min_width_floor = float(get_value(params, "minimumTrackedWidth", grid_delta))
    throat_width = max(throat_width, min_width_floor)
    opening_width = max(opening_width, min_width_floor)
    bottom_width = max(bottom_width, min_width_floor)

    aspect_ratio = depth / throat_width if throat_width > 0.0 else 0.0
    return {
        "depth": depth,
        "opening_width": opening_width,
        "throat_width": throat_width,
        "bottom_width": bottom_width,
        "aspect_ratio": aspect_ratio,
    }


def compute_cycle_factors(params, cycle_index, num_cycles, geometry_state=None):
    fraction = 0.0 if num_cycles <= 1 else cycle_index / float(num_cycles - 1)
    use_dynamic_ar = as_bool(get_value(params, "useDynamicAspectRatio", True))
    if use_dynamic_ar and geometry_state is not None:
        aspect_ratio = float(geometry_state["aspect_ratio"])
    else:
        aspect_ratio = ramp_value(params, "aspectRatio", fraction, 0.0)

    neutral_factor = max(
        float(get_value(params, "minNeutralFactor", 0.0)),
        math.exp(-float(get_value(params, "neutralTransportDecay", 0.0)) * aspect_ratio),
    )
    ion_factor = max(
        float(get_value(params, "minIonFactor", 0.0)),
        math.exp(-float(get_value(params, "ionTransportDecay", 0.0)) * aspect_ratio),
    )
    residence_factor = 1.0
    residence_gain = float(get_value(params, "residenceGain", 0.0))
    residence_sat = float(get_value(params, "residenceSaturationAR", 1.0))
    if residence_gain != 0.0 and residence_sat > 0.0:
        residence_factor += residence_gain * (
            1.0 - math.exp(-aspect_ratio / residence_sat)
        )

    morphlex = ramp_value(params, "morphlexCompensation", fraction, 1.0)
    passivation_trim = ramp_value(params, "passivationTrim", fraction, 1.0)

    return {
        "fraction": fraction,
        "aspect_ratio": aspect_ratio,
        "depth": None if geometry_state is None else geometry_state["depth"],
        "opening_width": None if geometry_state is None else geometry_state["opening_width"],
        "throat_width": None if geometry_state is None else geometry_state["throat_width"],
        "bottom_width": None if geometry_state is None else geometry_state["bottom_width"],
        "neutral_factor": neutral_factor,
        "ion_factor": ion_factor,
        "residence_factor": residence_factor,
        "morphlex": morphlex,
        "passivation_trim": passivation_trim,
    }


def build_cycle_recipe(params, factors):
    fraction = factors["fraction"]

    dep_time = ramp_value(params, "depTime", fraction, 1.2)
    dep_rate = ramp_value(params, "depRate", fraction, 0.01) * factors["passivation_trim"]
    dep_sticking = ramp_value(params, "depStickingProbability", fraction, 0.08)
    dep_source_exponent = ramp_value(params, "depSourceExponent", fraction, 1.0)

    clear_time = ramp_value(params, "clearTime", fraction, 1.2)
    clear_poly_rate = (
        ramp_value(params, "clearPolyRate", fraction, -0.015)
        * factors["ion_factor"]
        * factors["morphlex"]
    )
    clear_si_rate = (
        ramp_value(params, "clearSiRate", fraction, -0.0015)
        * factors["ion_factor"]
        * factors["morphlex"]
    )
    clear_mask_rate = (
        ramp_value(params, "clearMaskRate", fraction, 0.0)
        * factors["ion_factor"]
        * factors["morphlex"]
    )
    clear_sticking = ramp_value(params, "clearStickingProbability", fraction, 1.0)
    clear_source_exponent = ramp_value(params, "clearSourceExponent", fraction, 1200.0)

    etch_time = ramp_value(params, "etchTime", fraction, 1.2)
    ion_flux = (
        ramp_value(params, "etchIonFlux", fraction, 8.0)
        * factors["ion_factor"]
        * factors["morphlex"]
    )
    etchant_flux = (
        ramp_value(params, "etchantFlux", fraction, 1200.0)
        * factors["neutral_factor"]
        * factors["residence_factor"]
    )
    mean_energy = (
        ramp_value(params, "meanEnergy", fraction, 120.0)
        * (0.65 + 0.35 * factors["ion_factor"])
        * factors["morphlex"]
    )
    sigma_energy = ramp_value(params, "sigmaEnergy", fraction, 10.0)
    ion_exponent = ramp_value(params, "etchIonExponent", fraction, 900.0)
    ion_exponent *= 0.85 + 0.15 * factors["ion_factor"]

    return {
        "dep_time": dep_time,
        "dep_rate": dep_rate,
        "dep_sticking": dep_sticking,
        "dep_source_exponent": dep_source_exponent,
        "clear_time": clear_time,
        "clear_poly_rate": clear_poly_rate,
        "clear_si_rate": clear_si_rate,
        "clear_mask_rate": clear_mask_rate,
        "clear_sticking": clear_sticking,
        "clear_source_exponent": clear_source_exponent,
        "etch_time": etch_time,
        "ion_flux": ion_flux,
        "etchant_flux": etchant_flux,
        "mean_energy": mean_energy,
        "sigma_energy": sigma_energy,
        "ion_exponent": ion_exponent,
    }


def build_deposition_model(recipe):
    return ps.SingleParticleProcess(
        rate=recipe["dep_rate"],
        stickingProbability=recipe["dep_sticking"],
        sourceExponent=recipe["dep_source_exponent"],
    )


def build_clear_model(recipe, direction):
    model = ps.SingleParticleProcess(
        materialRates={
            ps.Material.Polymer: recipe["clear_poly_rate"],
            ps.Material.Si: recipe["clear_si_rate"],
            ps.Material.Mask: recipe["clear_mask_rate"],
        },
        stickingProbability=recipe["clear_sticking"],
        sourceExponent=recipe["clear_source_exponent"],
    )
    model.setPrimaryDirection(direction)
    return model


def build_etch_model(params, recipe, fraction):
    model_params = ps.SF6C4F8Etching.defaultParameters()
    model_params.ionFlux = recipe["ion_flux"]
    model_params.etchantFlux = recipe["etchant_flux"]
    model_params.passivationFlux = 0.0
    model_params.etchStopDepth = float(get_value(params, "etchStopDepth", -sys.float_info.max))

    material_map_set(
        model_params.beta_E,
        ps.Material.Si,
        ramp_value(
            params,
            "betaESi",
            fraction,
            material_map_get(model_params.beta_E, ps.Material.Si, 0.7),
        ),
    )
    material_map_set(
        model_params.beta_E,
        ps.Material.Mask,
        ramp_value(
            params,
            "betaEMask",
            fraction,
            material_map_get(model_params.beta_E, ps.Material.Mask, 0.02),
        ),
    )
    material_map_set(
        model_params.beta_E,
        ps.Material.Polymer,
        ramp_value(
            params,
            "betaEPolymer",
            fraction,
            material_map_get(model_params.beta_E, ps.Material.Polymer, 0.02),
        ),
    )

    field_map = [
        (model_params.Mask, "rho", "maskRho"),
        (model_params.Mask, "Eth_sp", "maskEthSp"),
        (model_params.Mask, "A_sp", "maskASp"),
        (model_params.Mask, "B_sp", "maskBSp"),
        (model_params.Polymer, "rho", "polymerRho"),
        (model_params.Polymer, "Eth_sp", "polymerEthSp"),
        (model_params.Polymer, "A_sp", "polymerASp"),
        (model_params.Polymer, "B_sp", "polymerBSp"),
        (model_params.Polymer, "a1", "polymerA1"),
        (model_params.Polymer, "a2", "polymerA2"),
        (model_params.Polymer, "a3", "polymerA3"),
        (model_params.Polymer, "a4", "polymerA4"),
        (model_params.Substrate, "rho", "substrateRho"),
        (model_params.Substrate, "Eth_sp", "substrateEthSp"),
        (model_params.Substrate, "Eth_ie", "substrateEthIe"),
        (model_params.Substrate, "A_sp", "substrateASp"),
        (model_params.Substrate, "B_sp", "substrateBSp"),
        (model_params.Substrate, "A_ie", "substrateAIe"),
        (model_params.Substrate, "B_ie", "substrateBIe"),
        (model_params.Substrate, "k_sigma", "substrateKSigma"),
        (model_params.Substrate, "beta_sigma", "substrateBetaSigma"),
    ]
    for target, attribute, key in field_map:
        if key in params:
            setattr(target, attribute, float(params[key]))

    model_params.Polymer.usePolyCosThetaYield = as_bool(
        get_value(params, "polymerUsePolyCosThetaYield", False)
    )

    model_params.Ions.meanEnergy = recipe["mean_energy"]
    model_params.Ions.sigmaEnergy = recipe["sigma_energy"]
    model_params.Ions.exponent = recipe["ion_exponent"]
    model_params.Ions.inflectAngle = math.radians(
        float(get_value(params, "ionInflectAngleDeg", 89.0))
    )
    model_params.Ions.minAngle = math.radians(float(get_value(params, "ionMinAngleDeg", 78.0)))
    model_params.Ions.thetaRMin = math.radians(float(get_value(params, "thetaRMinDeg", 72.0)))
    model_params.Ions.thetaRMax = math.radians(float(get_value(params, "thetaRMaxDeg", 88.0)))
    model_params.Ions.n_l = float(get_value(params, "ionNL", 10.0))

    return ps.SF6C4F8Etching(model_params)


def save_surface(domain, directory, name, add_interfaces=False):
    domain.saveSurfaceMesh(
        str(directory / f"{name}.vtp"), addInterfaces=add_interfaces
    )


def save_final_outputs(domain, output_dir, surfaces_dir, export_stripped=True):
    save_surface(domain, surfaces_dir, "final_with_polymer")
    save_surface(domain, surfaces_dir, "final_with_polymer_interfaces", add_interfaces=True)
    domain.saveVolumeMesh(str(output_dir / "final_with_polymer"))

    if not export_stripped:
        return

    stripped = ps.Domain()
    stripped.deepCopy(domain)
    if ps.Material.Polymer in stripped.getMaterialsInDomain():
        stripped.removeMaterial(ps.Material.Polymer)
        stripped.removeStrayPoints()
    save_surface(stripped, surfaces_dir, "final_stripped")
    save_surface(
        stripped,
        surfaces_dir,
        "final_stripped_interfaces",
        add_interfaces=True,
    )
    stripped.saveVolumeMesh(str(output_dir / "final_stripped"))


def print_cycle_summary(cycle_index, num_cycles, factors, recipe):
    print("-" * 72)
    print(
        f"Cycle {cycle_index + 1}/{num_cycles}"
        f" | ARproxy={factors['aspect_ratio']:.2f}"
        f" | ion={factors['ion_factor']:.3f}"
        f" | neutral={factors['neutral_factor']:.3f}"
        f" | residence={factors['residence_factor']:.3f}"
        f" | morphlex={factors['morphlex']:.3f}"
    )
    if factors["depth"] is not None:
        print(
            "  Geometry:"
            f" depth={factors['depth']:.4f} um,"
            f" throat={factors['throat_width']:.4f} um,"
            f" opening={factors['opening_width']:.4f} um,"
            f" bottom={factors['bottom_width']:.4f} um"
        )
    print(
        "  Deposition:"
        f" t={recipe['dep_time']:.2f}s,"
        f" rate={recipe['dep_rate']:.4f} um/s,"
        f" thickness~{recipe['dep_rate'] * recipe['dep_time']:.4f} um"
    )
    print(
        "  Clear:"
        f" t={recipe['clear_time']:.2f}s,"
        f" poly={recipe['clear_poly_rate']:.4f} um/s,"
        f" si={recipe['clear_si_rate']:.4f} um/s,"
        f" exp={recipe['clear_source_exponent']:.1f}"
    )
    print(
        "  Main etch:"
        f" t={recipe['etch_time']:.2f}s,"
        f" ionFlux={recipe['ion_flux']:.2f},"
        f" etchantFlux={recipe['etchant_flux']:.2f},"
        f" E={recipe['mean_energy']:.1f} +/- {recipe['sigma_energy']:.1f} eV,"
        f" ionExp={recipe['ion_exponent']:.1f}"
    )


def main():
    parser = ArgumentParser(
        prog="boschProcessSimulateAdvanced",
        description=(
            "Run an advanced 2D Bosch cycle model with persistent polymer, "
            "directional bottom clear, SF6/C4F8 etch, and aspect-ratio-dependent ramps."
        ),
    )
    parser.add_argument("-D", "-DIM", dest="dim", type=int, default=2)
    parser.add_argument("filename", help="Path to config file")
    parser.add_argument("--cycles", type=int, default=None)
    args = parser.parse_args()

    if args.dim != 2:
        raise ValueError("boschProcessSimulateAdvanced is intended for 2D runs.")

    ps.setDimension(args.dim)
    params = ps.readConfigFile(args.filename)

    configure_units(params)
    configure_logging(params)

    if "numThreads" in params:
        ps.setNumThreads(int(params["numThreads"]))

    geometry = build_geometry(params)
    output_dir = ensure_dir(Path(get_string(params, "outputDir", "boschSimulateAdvanced")))
    surfaces_dir = ensure_dir(output_dir / "surfaces")

    direction = build_direction(args.dim)
    num_cycles = int(args.cycles if args.cycles is not None else params["numCycles"])
    save_every = int(get_value(params, "saveEvery", 1))
    persistent_polymer = as_bool(get_value(params, "persistentPolymerLayer", True))
    strip_each_cycle = as_bool(get_value(params, "stripPolymerEachCycle", False))

    adv_params = build_advection_params(params)
    coverage_params = build_coverage_params(params)
    ray_params = build_ray_params(params)
    flux_engine = resolve_flux_engine(params)

    if persistent_polymer:
        geometry.duplicateTopLevelSet(ps.Material.Polymer)

    initial_surface_y = float(get_value(params, "initialSurfaceY", 0.0))
    initial_width = float(get_value(params, "initialOpeningWidth", params["trenchWidth"]))

    save_surface(geometry, surfaces_dir, "initial")

    print(f"Output directory: {output_dir.resolve()}")
    print(f"Persistent polymer layer: {persistent_polymer}")
    print(f"Cycles: {num_cycles}")

    for cycle_index in range(num_cycles):
        if not persistent_polymer:
            geometry.duplicateTopLevelSet(ps.Material.Polymer)

        geometry_state = measure_trench_state(
            geometry, params, initial_surface_y, initial_width
        )
        factors = compute_cycle_factors(params, cycle_index, num_cycles, geometry_state)
        recipe = build_cycle_recipe(params, factors)
        print_cycle_summary(cycle_index, num_cycles, factors, recipe)

        dep_process = ps.Process(geometry, build_deposition_model(recipe), recipe["dep_time"])
        configure_process(dep_process, adv_params, coverage_params, ray_params, flux_engine)
        print("    applying Dep")
        dep_process.apply()
        geometry.removeStrayPoints()
        if save_every > 0 and ((cycle_index + 1) % save_every == 0 or cycle_index == 0):
            save_surface(geometry, surfaces_dir, f"cycle_{cycle_index + 1:03d}_after_dep")

        clear_process = ps.Process(geometry, build_clear_model(recipe, direction), recipe["clear_time"])
        configure_process(clear_process, adv_params, coverage_params, ray_params, flux_engine)
        print("    applying Etch1")
        clear_process.apply()
        geometry.removeStrayPoints()
        if save_every > 0 and ((cycle_index + 1) % save_every == 0 or cycle_index == 0):
            save_surface(geometry, surfaces_dir, f"cycle_{cycle_index + 1:03d}_after_clear")

        etch_process = ps.Process(
            geometry,
            build_etch_model(params, recipe, factors["fraction"]),
            recipe["etch_time"],
        )
        configure_process(etch_process, adv_params, coverage_params, ray_params, flux_engine)
        print("    applying Etch2")
        etch_process.apply()
        geometry.removeStrayPoints()
        if save_every > 0 and ((cycle_index + 1) % save_every == 0 or cycle_index == 0):
            save_surface(geometry, surfaces_dir, f"cycle_{cycle_index + 1:03d}_after_etch")

        if strip_each_cycle:
            geometry.removeTopLevelSet()
            geometry.removeStrayPoints()
            if save_every > 0 and ((cycle_index + 1) % save_every == 0 or cycle_index == 0):
                save_surface(geometry, surfaces_dir, f"cycle_{cycle_index + 1:03d}_after_strip")

    export_stripped = as_bool(get_value(params, "exportStrippedFinal", True))
    save_final_outputs(geometry, output_dir, surfaces_dir, export_stripped)
    print("-" * 72)
    print(f"Finished. Results written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
