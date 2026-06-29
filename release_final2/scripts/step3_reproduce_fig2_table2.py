"""Step 3 — Reproduce Fig. 2 and Table 2 for release_final2.

release_final2 uses four INDIVIDUAL baryonic mass models (no kernel ensemble):
  mcgaugh_imig  — McGaugh2018 + Imig2025 stellar disc + gas
  lian_wang     — Wang2026 (RC) + Lian2022 (disc)
  de_salas      — de Salas 2019 model B2
  mcmillan      — McMillan 2017

Fig. 2 shows model predictions for the DEFAULT config (mcgaugh_imig) with all
four baryonic families overlaid as dotted lines for comparison.

Usage
-----
  python scripts/step3_reproduce_fig2_table2.py
  python scripts/step3_reproduce_fig2_table2.py --config lian_wang
  python scripts/step3_reproduce_fig2_table2.py --no-figure
  python scripts/step3_reproduce_fig2_table2.py --all-configs
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.chi2 import N_PRIMARY
from vgrav.figures import plot_fig2

CONFIGS = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
CONFIG_LABELS = {
    "mcgaugh_imig": "McGaugh/Imig (McGaugh2018 + Imig2025)",
    "lian_wang":    "Wang/Lian (Wang2026 + Lian2022)",
    "de_salas":     "de Salas 2019 B2",
    "mcmillan":     "McMillan 2017",
}

FIGS = ROOT / "figs"

MODEL_SPECS = [
    ("baryonic",          "Baryonic Newtonian",    0, "qcopula"),
    ("veg_fixed",         "VEG fixed a_EG",        0, "qcopula"),
    ("veg_free",          "VEG free a_EG",          1, "qcopula"),
    ("hmg_k1",            "HMG (This Work)",        1, "qcopula"),
    ("fr_screened",       "f(R) screened",          2, "qcopula"),
    ("refracted_gravity", "Refracted Gravity",      2, "qcopula"),
    ("cdm_nfw",           "CDM NFW",                2, "qcopula"),
    ("cdm_einasto",       "CDM Einasto",            3, "qcopula"),
    ("stvg",              "STVG",                   2, "qcopula"),
    ("qumond_simple",     "QUMOND simple",          0, "qcopula"),
    ("qumond_standard",   "QUMOND standard",        0, "qcopula"),
    ("qumond_mls",        "QUMOND MLS/RAR",         0, "qcopula"),
]
N_DRAWS = 100


def _read_chi2_from_csv(path: Path) -> np.ndarray:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    chi2_row = rows[-1]
    draw_idx = [i for i, h in enumerate(header) if h.startswith("b")]
    return np.array([float(chi2_row[i]) for i in draw_idx])


def _build_chi2_summary(outputs_dir: Path) -> list[dict]:
    rows_out = []
    for key, name, k, source in MODEL_SPECS:
        rad_p = outputs_dir / f"model_{key}_radial.csv"
        vert_p = outputs_dir / f"model_{key}_vertical.csv"
        if not rad_p.exists() or not vert_p.exists():
            continue
        chi2_r = _read_chi2_from_csv(rad_p)
        chi2_z = _read_chi2_from_csv(vert_p)
        n = min(len(chi2_r), len(chi2_z))
        dof = N_PRIMARY - k
        for i in range(n):
            chi2_tot = chi2_r[i] + chi2_z[i]
            rows_out.append({
                "draw_id":       i + 1,
                "draw_label":    f"b{i+1}",
                "model_key":     key,
                "model_name":    name,
                "k":             k,
                "source":        source,
                "dof":           dof,
                "chi2_radial":   f"{chi2_r[i]:.4f}",
                "chi2_vertical": f"{chi2_z[i]:.4f}",
                "chi2_total":    f"{chi2_tot:.4f}",
                "chi2_nu":       f"{chi2_tot / dof:.4f}",
                "chi2_nu_rad":   f"{chi2_r[i] / dof:.4f}",
                "chi2_nu_vert":  f"{chi2_z[i] / dof:.4f}",
            })
    return rows_out


def _write_chi2_summary(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Written: {path.name}  ({len(rows)} rows)")


def _print_table2(rows: list[dict], config: str) -> None:
    model_chi2: dict[str, list] = defaultdict(list)
    model_k: dict[str, int] = {}
    model_name: dict[str, str] = {}
    for row in rows:
        key = row["model_key"]
        model_chi2[key].append(float(row["chi2_nu"]))
        model_k[key] = int(row["k"])
        model_name[key] = row["model_name"]

    label = CONFIG_LABELS.get(config, config)
    print(f"\n{'='*72}")
    print(f"  Table 2 — chi2_nu  [{label}]")
    print(f"  N_PRIMARY = {N_PRIMARY}  (152 radial + 44 vertical obs points)")
    print(f"  chi2_nu = chi2_total / (N_PRIMARY - k),  seed = 20260607")
    print(f"{'-'*72}")
    print(f"  {'Model':<32} {'k':>3}  {'p16':>7} {'p50':>7} {'p84':>7}")
    print(f"{'-'*72}")
    order = [s[0] for s in MODEL_SPECS]
    for key in order:
        if key not in model_chi2:
            continue
        arr = sorted(model_chi2[key])
        n = len(arr)
        p16 = arr[int(round(0.16 * n))]
        p50 = (arr[49] + arr[50]) / 2 if n == 100 else np.median(arr)
        p84 = arr[int(round(0.84 * n))]
        print(f"  {model_name[key]:<32} {model_k[key]:>3}  {p16:7.3f} {p50:7.3f} {p84:7.3f}")
    print(f"{'='*72}\n")


def _ensure_baryon_band(config: str, outputs_dir: Path, data_dir: Path) -> None:
    """Copy the per-config baryon_band.csv to outputs_dir.parent/data/ for plot_fig2."""
    band_src_candidates = [
        data_dir / f"baryon_band_{config}.csv",
        data_dir / "baryon_band_nfam1.csv",   # fallback for mcgaugh_imig
        data_dir / "baryon_band.csv",
    ]
    expected_dir = outputs_dir.parent / "data"
    expected_dir.mkdir(exist_ok=True)
    dst = expected_dir / "baryon_band.csv"
    if not dst.exists():
        for src in band_src_candidates:
            if src.exists():
                shutil.copy(src, dst)
                break
    # Also copy baryonic_target_band.csv
    tband = data_dir / "baryonic_target_band.csv"
    if tband.exists() and not (expected_dir / "baryonic_target_band.csv").exists():
        shutil.copy(tband, expected_dir / "baryonic_target_band.csv")


def _run_config(config: str, no_figure: bool = False) -> None:
    outputs_dir = ROOT / "outputs" / config
    data_dir = ROOT / "data"
    if not outputs_dir.exists():
        print(f"  outputs/{config}/ not found — skip.")
        return

    print(f"\n  Config: {config}  [{CONFIG_LABELS.get(config, config)}]")
    rows = _build_chi2_summary(outputs_dir)
    if not rows:
        print(f"  No model CSVs found in outputs/{config}/. Run step1 + step2 first.")
        return

    chi2_path = outputs_dir / "mc100_chi2_all_models.csv"
    _write_chi2_summary(rows, chi2_path)
    _print_table2(rows, config)

    if not no_figure:
        _ensure_baryon_band(config, outputs_dir, data_dir)
        FIGS.mkdir(exist_ok=True)
        obs_path = data_dir / "fig2_observational_data.csv"
        if not obs_path.exists():
            obs_path = data_dir / "fig2_observational_catalog.csv"
        fig_path = FIGS / f"fig2_{config}.png"
        try:
            import matplotlib.pyplot as plt
            fig = plot_fig2(outputs_dir, obs_path=obs_path, output_path=fig_path, dpi=220)
            plt.close(fig)
        except Exception as e:
            print(f"  Figure generation failed: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", choices=CONFIGS, default="mcgaugh_imig",
                        help="Baryonic config (default: mcgaugh_imig)")
    parser.add_argument("--all-configs", action="store_true",
                        help="Process all four configs sequentially")
    parser.add_argument("--no-figure", action="store_true",
                        help="Skip Fig. 2 generation")
    args = parser.parse_args()

    print("Step 3 — Fig. 2 + Table 2")
    if args.all_configs:
        for cfg in CONFIGS:
            _run_config(cfg, no_figure=args.no_figure)
    else:
        _run_config(args.config, no_figure=args.no_figure)
    print("\nStep 3 complete.")


if __name__ == "__main__":
    main()
