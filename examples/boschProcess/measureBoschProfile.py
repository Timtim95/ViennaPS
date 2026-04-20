from argparse import ArgumentParser
from pathlib import Path
import json
import math

import vtk
import viennaps as ps


def get_value(params, key, default=None):
    return params[key] if key in params else default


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


def load_surface(path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    poly = reader.GetOutput()
    if poly.GetNumberOfPoints() == 0:
        raise RuntimeError(f"No points found in {path}")
    return poly


def get_nodes_and_lines(poly):
    points = poly.GetPoints()
    nodes = [points.GetPoint(i) for i in range(points.GetNumberOfPoints())]

    lines = []
    cell_array = poly.GetLines()
    cell_array.InitTraversal()
    id_list = vtk.vtkIdList()
    while cell_array.GetNextCell(id_list):
        if id_list.GetNumberOfIds() >= 2:
            for index in range(id_list.GetNumberOfIds() - 1):
                lines.append((id_list.GetId(index), id_list.GetId(index + 1)))

    if not lines:
        raise RuntimeError(f"No line cells found in {path}")

    return nodes, lines


def measure_profile(vtp_path, params, mask_height, trench_width):
    poly = load_surface(vtp_path)
    nodes, lines = get_nodes_and_lines(poly)

    ys = [float(node[1]) for node in nodes]
    bottom_y = min(ys)
    depth = max(0.0, mask_height - bottom_y)

    grid_delta = float(params["gridDelta"])
    probe_depth = float(get_value(params, "measurementProbeDepth", 2.0 * grid_delta))
    sample_count = max(4, int(get_value(params, "measurementSamples", 24)))

    top_probe_y = mask_height - max(0.5 * grid_delta, probe_depth)
    opening_width = scanline_width(nodes, lines, top_probe_y)
    if opening_width is None:
        opening_width = trench_width

    throat_width = opening_width
    bottom_probe_y = bottom_y + max(0.5 * grid_delta, probe_depth)
    if depth > 2.0 * probe_depth:
        start_y = min(top_probe_y, mask_height - 0.5 * grid_delta)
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

    taper_deg = 0.0
    if depth > 0.0:
        taper_deg = math.degrees(
            math.atan(max(0.0, (opening_width - bottom_width) / 2.0) / depth)
        )

    return {
        "file": str(vtp_path),
        "points": poly.GetNumberOfPoints(),
        "lines": poly.GetNumberOfLines(),
        "mask_height": mask_height,
        "trench_width": trench_width,
        "depth": depth,
        "opening_width": opening_width,
        "throat_width": throat_width,
        "bottom_width": bottom_width,
        "aspect_ratio": depth / throat_width if throat_width > 0.0 else 0.0,
        "taper_deg_from_vertical": taper_deg,
        "bottom_y": bottom_y,
        "top_probe_y": top_probe_y,
        "bottom_probe_y": bottom_probe_y,
    }


def main():
    parser = ArgumentParser(
        prog="measureBoschProfile",
        description="Measure Bosch trench geometry from a saved .vtp surface.",
    )
    parser.add_argument("vtp", help="Path to the saved VTP surface")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the ViennaPS config file used for the run",
    )
    parser.add_argument(
        "--mask-height",
        type=float,
        default=None,
        help="Override maskHeight from the config",
    )
    parser.add_argument(
        "--trench-width",
        type=float,
        default=None,
        help="Override trenchWidth from the config",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print results as JSON",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    vtp_path = Path(args.vtp).resolve()

    params = ps.readConfigFile(str(config_path))
    mask_height = float(args.mask_height) if args.mask_height is not None else float(params["maskHeight"])
    trench_width = (
        float(args.trench_width) if args.trench_width is not None else float(params["trenchWidth"])
    )

    results = measure_profile(vtp_path, params, mask_height, trench_width)

    if args.json:
        print(json.dumps(results, indent=2))
        return

    print(f"File: {results['file']}")
    print(f"Points: {results['points']}")
    print(f"Lines: {results['lines']}")
    print(f"Depth: {results['depth']:.4f} um")
    print(f"Opening width: {results['opening_width']:.4f} um")
    print(f"Throat width: {results['throat_width']:.4f} um")
    print(f"Bottom width: {results['bottom_width']:.4f} um")
    print(f"Aspect ratio: {results['aspect_ratio']:.4f}")
    print(f"Taper from vertical: {results['taper_deg_from_vertical']:.4f} deg")
    print(f"Bottom y: {results['bottom_y']:.4f} um")


if __name__ == "__main__":
    main()
