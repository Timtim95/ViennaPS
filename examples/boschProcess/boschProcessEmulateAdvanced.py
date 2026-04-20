from argparse import ArgumentParser
from pathlib import Path
import math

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


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_direction(dim):
    direction = [0.0, 0.0, 0.0]
    direction[dim - 1] = -1.0
    return direction


def compute_cycle_factors(params, cycle_index, num_cycles, estimated_depth):
    fraction = 0.0 if num_cycles <= 1 else cycle_index / float(num_cycles - 1)
    trench_width = float(params["trenchWidth"])
    aspect_ratio = estimated_depth / max(trench_width, 1.0e-9)

    neutral_decay = float(get_value(params, "neutralTransportDecay", 0.0))
    ion_decay = float(get_value(params, "ionEnergyDecay", 0.0))
    residence_gain = float(get_value(params, "residenceGain", 0.0))
    residence_sat = float(get_value(params, "residenceSaturationAR", 1.0))

    transport_factor = max(
        float(get_value(params, "minTransportFactor", 0.0)),
        math.exp(-neutral_decay * aspect_ratio),
    )
    ion_factor = max(
        float(get_value(params, "minIonFactor", 0.0)),
        math.exp(-ion_decay * aspect_ratio),
    )
    residence_factor = 1.0
    if residence_gain != 0.0 and residence_sat > 0.0:
        residence_factor += residence_gain * (
            1.0 - math.exp(-aspect_ratio / residence_sat)
        )

    morphlex_factor = ramp_value(params, "morphlexCompensation", fraction, 1.0)
    passivation_trim = ramp_value(params, "passivationTrim", fraction, 1.0)

    return {
        "fraction": fraction,
        "aspect_ratio": aspect_ratio,
        "transport_factor": transport_factor,
        "ion_factor": ion_factor,
        "residence_factor": residence_factor,
        "morphlex_factor": morphlex_factor,
        "passivation_trim": passivation_trim,
    }


def build_cycle_recipe(params, factors):
    fraction = factors["fraction"]

    dep_time = ramp_value(params, "depTime", fraction, 1.2)
    dep_rate = (
        ramp_value(params, "depositionRate", fraction, 0.02)
        * factors["passivation_trim"]
    )
    dep_sticking = ramp_value(params, "depositionStickingProbability", fraction, 0.05)
    dep_source_exponent = ramp_value(params, "depositionSourceExponent", fraction, 1.0)

    clear_time = ramp_value(params, "clearTime", fraction, 1.2)
    clear_poly_rate = (
        ramp_value(params, "clearPolyRate", fraction, -0.02)
        * factors["ion_factor"]
        * factors["morphlex_factor"]
    )
    clear_si_rate = (
        ramp_value(params, "clearSiRate", fraction, -0.003)
        * factors["ion_factor"]
        * factors["morphlex_factor"]
    )
    clear_sticking = ramp_value(params, "clearStickingProbability", fraction, 1.0)
    clear_source_exponent = ramp_value(params, "clearSourceExponent", fraction, 1200.0)
    clear_min_exponent = float(get_value(params, "clearMinExponent", 200.0))
    clear_source_exponent = max(
        clear_min_exponent,
        clear_source_exponent * (0.5 + 0.5 * factors["ion_factor"]),
    )

    etch2_time = ramp_value(params, "etch2Time", fraction, 1.2)
    etch2_si_rate = (
        ramp_value(params, "etch2SiRate", fraction, -0.04)
        * factors["transport_factor"]
        * factors["residence_factor"]
        * factors["morphlex_factor"]
    )
    etch2_polymer_loss_rate = (
        ramp_value(params, "etch2PolymerLossRate", fraction, 0.0)
        * factors["ion_factor"]
        * factors["morphlex_factor"]
    )

    return {
        "dep_time": dep_time,
        "dep_rate": dep_rate,
        "dep_sticking": dep_sticking,
        "dep_source_exponent": dep_source_exponent,
        "clear_time": clear_time,
        "clear_poly_rate": clear_poly_rate,
        "clear_si_rate": clear_si_rate,
        "clear_sticking": clear_sticking,
        "clear_source_exponent": clear_source_exponent,
        "etch2_time": etch2_time,
        "etch2_si_rate": etch2_si_rate,
        "etch2_polymer_loss_rate": etch2_polymer_loss_rate,
    }


def estimate_depth_increment(recipe):
    clear_depth = max(0.0, -recipe["clear_si_rate"]) * recipe["clear_time"]
    etch2_depth = max(0.0, -recipe["etch2_si_rate"]) * recipe["etch2_time"]
    return clear_depth + etch2_depth


def print_cycle_summary(cycle_index, num_cycles, factors, recipe):
    print("-" * 72)
    print(
        f"Cycle {cycle_index + 1}/{num_cycles}"
        f" | AR~{factors['aspect_ratio']:.2f}"
        f" | ion={factors['ion_factor']:.3f}"
        f" | transport={factors['transport_factor']:.3f}"
        f" | residence={factors['residence_factor']:.3f}"
        f" | morphlex={factors['morphlex_factor']:.3f}"
    )
    print(
        "  Deposition:"
        f" t={recipe['dep_time']:.2f}s,"
        f" rate={recipe['dep_rate']:.4f} um/s,"
        f" thickness~{recipe['dep_rate'] * recipe['dep_time']:.4f} um"
    )
    print(
        "  Etch1 clear:"
        f" t={recipe['clear_time']:.2f}s,"
        f" poly={recipe['clear_poly_rate']:.4f} um/s,"
        f" si={recipe['clear_si_rate']:.4f} um/s,"
        f" exp={recipe['clear_source_exponent']:.1f}"
    )
    print(
        "  Etch2 isotropic:"
        f" t={recipe['etch2_time']:.2f}s,"
        f" si={recipe['etch2_si_rate']:.4f} um/s,"
        f" polyLoss={recipe['etch2_polymer_loss_rate']:.4f} um/s"
    )


def save_surface(domain, directory, name):
    domain.saveSurfaceMesh(str(directory / f"{name}.vtp"), addInterfaces=True)


def main():
    parser = ArgumentParser(
        prog="boschProcessEmulateAdvanced",
        description=(
            "Run an advanced Bosch emulation with three-step cycles, "
            "cycle ramps, and aspect-ratio-dependent transport heuristics."
        ),
    )
    parser.add_argument("-D", "-DIM", dest="dim", type=int, default=2)
    parser.add_argument("filename", help="Path to config file")
    parser.add_argument(
        "--cycles",
        type=int,
        default=None,
        help="Override numCycles from the config file",
    )
    args = parser.parse_args()

    ps.setDimension(args.dim)
    ps.Logger.setLogLevel(ps.LogLevel.ERROR)

    params = ps.readConfigFile(args.filename)
    if "numThreads" in params:
        ps.setNumThreads(int(params["numThreads"]))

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

    output_dir = ensure_dir(Path(get_string(params, "outputDir", "boschEmulateAdvanced")))
    surfaces_dir = ensure_dir(output_dir / "surfaces")

    num_cycles = int(args.cycles if args.cycles is not None else params["numCycles"])
    save_every = int(get_value(params, "saveEvery", 1))
    remove_polymer = as_bool(get_value(params, "ashAfterEachCycle", True))

    estimated_depth = float(get_value(params, "initialTrenchDepth", 0.0))
    direction = make_direction(args.dim)

    save_surface(geometry, surfaces_dir, "initial")

    initial_etch2_time = float(get_value(params, "initialEtch2Time", 0.0))
    if initial_etch2_time > 0.0:
        initial_model = ps.IsotropicProcess(
            {ps.Material.Si: float(get_value(params, "initialEtch2SiRate", -0.02))},
            0.0,
        )
        ps.Process(geometry, initial_model, initial_etch2_time).apply()
        geometry.removeStrayPoints()
        estimated_depth += max(0.0, -float(get_value(params, "initialEtch2SiRate", -0.02))) * initial_etch2_time
        save_surface(geometry, surfaces_dir, "after_initial_etch")

    for cycle_index in range(num_cycles):
        factors = compute_cycle_factors(params, cycle_index, num_cycles, estimated_depth)
        recipe = build_cycle_recipe(params, factors)
        print_cycle_summary(cycle_index, num_cycles, factors, recipe)

        geometry.duplicateTopLevelSet(ps.Material.Polymer)

        dep_model = ps.SingleParticleProcess(
            rate=recipe["dep_rate"],
            stickingProbability=recipe["dep_sticking"],
            sourceExponent=recipe["dep_source_exponent"],
        )
        clear_model = ps.SingleParticleProcess(
            materialRates={
                ps.Material.Polymer: recipe["clear_poly_rate"],
                ps.Material.Si: recipe["clear_si_rate"],
            },
            stickingProbability=recipe["clear_sticking"],
            sourceExponent=recipe["clear_source_exponent"],
        )
        clear_model.setPrimaryDirection(direction)
        etch2_rates = {ps.Material.Si: recipe["etch2_si_rate"]}
        if recipe["etch2_polymer_loss_rate"] != 0.0:
            etch2_rates[ps.Material.Polymer] = recipe["etch2_polymer_loss_rate"]
        etch2_model = ps.IsotropicProcess(etch2_rates, 0.0)

        print("    applying Dep")
        ps.Process(geometry, dep_model, recipe["dep_time"]).apply()
        if save_every > 0 and ((cycle_index + 1) % save_every == 0 or cycle_index == 0):
            save_surface(geometry, surfaces_dir, f"cycle_{cycle_index + 1:03d}_after_dep")

        print("    applying Etch1")
        ps.Process(geometry, clear_model, recipe["clear_time"]).apply()
        geometry.removeStrayPoints()
        if save_every > 0 and ((cycle_index + 1) % save_every == 0 or cycle_index == 0):
            save_surface(geometry, surfaces_dir, f"cycle_{cycle_index + 1:03d}_after_clear")

        print("    applying Etch2")
        ps.Process(geometry, etch2_model, recipe["etch2_time"]).apply()
        geometry.removeStrayPoints()
        if save_every > 0 and ((cycle_index + 1) % save_every == 0 or cycle_index == 0):
            save_surface(geometry, surfaces_dir, f"cycle_{cycle_index + 1:03d}_after_etch2")

        estimated_depth += estimate_depth_increment(recipe)

        if remove_polymer:
            geometry.removeTopLevelSet()
            geometry.removeStrayPoints()
            if save_every > 0 and ((cycle_index + 1) % save_every == 0 or cycle_index == 0):
                save_surface(geometry, surfaces_dir, f"cycle_{cycle_index + 1:03d}_after_ash")

    save_surface(geometry, surfaces_dir, "final")
    geometry.saveVolumeMesh(str(output_dir / "final_volume"))

    print("-" * 72)
    print(f"Finished. Results written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
