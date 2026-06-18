"""Script 2 of 4 — Reproduce Fig. 1.

Thin wrapper that calls the canonical figure-generation script
make_fig1_baryonic_density_spiral_tracers.py with fixed parameters.

Output: figures/fig1_baryonic_density_spiral_tracers.png

Requirements:
  - Imig+2025 3D density (loaded inside make_fig1_*)
  - fig2c_weighted_hybrid_baryon_band.csv  (baryonic calibration)
  - Reid+2019 spiral arm data              (overlaid as tracers)
"""

from __future__ import annotations
import importlib, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def main() -> None:
    print("Script 2 — Reproduce Fig. 1 (baryonic density + spiral tracers)")
    mod = importlib.import_module("make_fig1_baryonic_density_spiral_tracers")
    if hasattr(mod, "main"):
        mod.main()
    else:
        print("  Warning: make_fig1_baryonic_density_spiral_tracers has no main(); "
              "executing module-level code via import.")
    out = ROOT / "figures" / "fig1_baryonic_density_spiral_tracers.png"
    if out.exists():
        print(f"  Output: {out.relative_to(ROOT)}")
    else:
        print("  Output file not found — check make_fig1_* for the actual output path.")


if __name__ == "__main__":
    main()
