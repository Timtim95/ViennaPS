from __future__ import annotations

import inspect
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import ensure_directory, write_text


def safe_signature(obj: object) -> str:
    try:
        return str(inspect.signature(obj))
    except Exception:
        return "signature unavailable"


def main() -> None:
    results_dir = ensure_directory(ROOT / "results")
    report_path = results_dir / "viennaps_api_report.txt"
    lines: list[str] = []

    try:
        import viennaps as vps  # type: ignore

        lines.append(f"ViennaPS module: {vps}")
        lines.append(f"ViennaPS file: {getattr(vps, '__file__', 'unknown')}")
        lines.append(f"ViennaPS version: {getattr(vps, '__version__', getattr(vps, 'version', 'unknown'))}")

        keywords = [
            "process",
            "etch",
            "deposit",
            "material",
            "domain",
            "writer",
            "reader",
            "mask",
            "ray",
            "flux",
            "model",
        ]

        for name in sorted(dir(vps)):
            lower = name.lower()
            if any(keyword in lower for keyword in keywords):
                try:
                    obj = getattr(vps, name)
                    lines.append(f"{name}: {type(obj)} | {safe_signature(obj)}")
                except Exception as exc:
                    lines.append(f"{name}: inspection failed | {exc}")
    except Exception as exc:
        lines.append("ViennaPS import failed.")
        lines.append(f"Import error: {exc}")
        lines.append("Install guidance: `pip install ViennaPS` and verify the Python binding matches your interpreter.")

    text = "\n".join(lines)
    print(text)
    write_text(text, report_path)
    print(f"\nSaved API report to {report_path}")


if __name__ == "__main__":
    main()
