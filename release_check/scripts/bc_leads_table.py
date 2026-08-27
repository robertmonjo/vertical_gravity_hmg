"""Compute BC p16/p50/p84 and per-draw leads from mc100_chi2_all_models_bc.csv.

Usage
-----
  python scripts/bc_leads_table.py --nbar-dirs outputs/bc_nbar1 outputs/bc_nbar2 outputs/bc_nbar3 outputs/bc_nbar4
  python scripts/bc_leads_table.py   # uses defaults above

Reads mc100_chi2_all_models_bc.csv from each directory, computes per-draw
model that achieves minimum chi2_nu, counts leads, and prints a LaTeX-ready
table row for each model.
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

NBAR_LABELS = ["MI", "MI+LW", "MI+LW+B2", "MI+LW+B2+MM"]

# Display order and labels matching main.tex Table 3
MODEL_ORDER = [
    ("baryonic",          "Baryonic Newtonian"),
    ("mond_simple",       "QUMOND Simple"),
    ("mond_standard",     "QUMOND Standard"),
    ("mond_rar",          "QUMOND MLS"),
    ("veg_fixed",         "VEG original"),
    ("veg_free",          "VEG free"),
    ("fr_screened",       r"$f(\mathcal{R})$ screened"),
    ("refracted_gravity", "ReG"),
    ("cdm_nfw",           "CDM-NFW"),
    ("cdm_einasto",       "CDM-Einasto"),
    ("hmg_k1",            "HMG (This Work)"),
]


def load_summary(csv_path: Path) -> dict[str, list[float]]:
    """Return {model_key: [chi2_nu per draw]}."""
    by_model: dict[str, list[float]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_model[row["model_key"]].append(float(row["chi2_nu"]))
    return dict(by_model)


def compute_leads(all_models: dict[str, list[float]]) -> dict[str, int]:
    """Count how many draws each model achieves minimum chi2_nu."""
    keys = list(all_models.keys())
    n_draws = len(next(iter(all_models.values())))
    leads: dict[str, int] = {k: 0 for k in keys}
    for i in range(n_draws):
        vals = {k: all_models[k][i] for k in keys if len(all_models[k]) > i}
        best_key = min(vals, key=vals.__getitem__)
        leads[best_key] += 1
    return leads


def fmt_cell(p50: float, p16: float, p84: float, leads: int) -> str:
    lo, hi = p50 - p16, p84 - p50
    if p50 >= 10:
        s = f"${p50:.0f}^{{+{hi:.0f}}}_{{-{lo:.0f}}}$"
    elif p50 >= 3:
        s = f"${p50:.2f}^{{+{hi:.2f}}}_{{-{lo:.2f}}}$"
    else:
        s = f"${p50:.3f}^{{+{hi:.3f}}}_{{-{lo:.3f}}}$"
    if leads > 0:
        s += f"\\ ({leads})"
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nbar-dirs", nargs="+", default=None,
                        help="Output directories in nbar order")
    args = parser.parse_args()

    if args.nbar_dirs:
        dirs = [Path(d) for d in args.nbar_dirs]
    else:
        dirs = [ROOT / f"outputs/bc_nbar{n}" for n in [1, 2, 3, 4]]

    # Load data
    all_data: list[dict[str, list[float]]] = []
    for d in dirs:
        p = d / "mc100_chi2_all_models_bc.csv"
        if not p.exists():
            print(f"  WARNING: {p} not found — skipping", file=sys.stderr)
            all_data.append({})
            continue
        all_data.append(load_summary(p))
        print(f"  Loaded {p}: {sum(len(v) for v in all_data[-1].values())} draws", flush=True)

    # Compute leads per nbar
    leads_per_nbar = [compute_leads(d) if d else {} for d in all_data]

    # Print table
    print("\n=== BC chi2_nu table (p16/p50/p84, leads) ===")
    header = "Model".ljust(28) + "  ".join(f"{'nbar'+str(i+1):>28}" for i in range(len(dirs)))
    print(header)
    print("-" * (28 + 30 * len(dirs)))

    for key, label in MODEL_ORDER:
        cells = []
        for i, d in enumerate(all_data):
            if key not in d or not d[key]:
                cells.append("---")
                continue
            vals = np.array(d[key])
            p16, p50, p84 = np.percentile(vals, [16, 50, 84])
            leads = leads_per_nbar[i].get(key, 0)
            cells.append(fmt_cell(p50, p16, p84, leads))
        print(f"{label:<28}" + "  ".join(f"{c:>28}" for c in cells))

    # Print LaTeX rows
    print("\n=== LaTeX rows (paste into Table 3) ===")
    for key, label in MODEL_ORDER:
        cells = []
        for i, d in enumerate(all_data):
            if key not in d or not d[key]:
                cells.append("---")
                continue
            vals = np.array(d[key])
            p16, p50, p84 = np.percentile(vals, [16, 50, 84])
            leads = leads_per_nbar[i].get(key, 0)
            cells.append(fmt_cell(p50, p16, p84, leads))
        print(f"{label} & " + " & ".join(cells) + r" \\")


if __name__ == "__main__":
    main()
