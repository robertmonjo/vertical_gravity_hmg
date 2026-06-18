"""Script 3 of 4 — Reproduce Fig. 2 and Table 2.

For each of the 11 gravity models, writes two CSVs (radial + vertical)
with columns [R_kpc (or R_kpc, z_kpc), b1..b100] and chi2 as the last row.
Then renders Fig. 2 (calls make_fig2_consolidated.py) and writes Table 2.

Outputs (22 prediction CSVs + 1 chi2 summary + 1 figure):
  outputs/model_baryonic_radial.csv / _vertical.csv
  outputs/model_qumond_simple_radial.csv / _vertical.csv
  outputs/model_qumond_standard_radial.csv / _vertical.csv
  outputs/model_qumond_mls_radial.csv / _vertical.csv   [old stochastic ensemble]
  outputs/model_stvg_radial.csv / _vertical.csv
  outputs/model_cdm_nfw_radial.csv / _vertical.csv
  outputs/model_cdm_einasto_radial.csv / _vertical.csv
  outputs/model_hmg_k1_radial.csv / _vertical.csv
  outputs/model_fr_screened_radial.csv / _vertical.csv
  outputs/model_refracted_gravity_radial.csv / _vertical.csv
  outputs/model_emergent_gravity_radial.csv / _vertical.csv
  outputs/mc100_chi2_all_models.csv
  outputs/fig2_observational_data.csv
  figures/fig2_consolidated.png  (via make_fig2_consolidated.py)

Data sources:
  qcopula CSVs  : fig2c_weighted_hybrid_mc100_fig2b_NN_{radial,vertical}.csv
                  models: baryonic, qumond_simple, qumond_standard, stvg,
                          cdm_nfw, cdm_einasto, hmg_anis_s (k=2)
  old stochastic: fig2_consolidated_mc100_NNN_radial.csv (QUMOND_rar_3D = MLS)
  NPZ mc100     : fig2b_new_models_mc100_cache.npz
                  models: fr_screened, refracted_gravity, emergent_gravity
  NPZ HMG k=1  : fig2c_hmg_common_s_mc100_curves.npz

Notes:
  - QUMOND MLS uses the old stochastic baryonic ensemble (different from the
    other 10 models which use the qcopula ensemble). Chi2 values are not
    directly comparable across ensembles; MLS is included for completeness.
  - Emergent Gravity is the Verlinde fixed-a_EG variant (k=0, a_EG=cH0/6).
    The free-a_EG variant (k=1) is in fig2b_new_models_fig2_consolidated_cache.npz
    (old stochastic ensemble) and is not included here.
"""

from __future__ import annotations
import csv, importlib, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import reproduce_utils as RU

OUT = ROOT / "outputs"
N_DRAWS = 100

# ── Model registry ─────────────────────────────────────────────────────────────
# key, display_name, k (free parameters), source tag
MODELS = [
    ("baryonic",          "Baryonic (Newtonian)",          0, "qcopula"),
    ("qumond_simple",     "QUMOND Simple 3D",               0, "qcopula"),
    ("qumond_standard",   "QUMOND Standard 3D",             0, "qcopula"),
    ("qumond_mls",        "QUMOND MLS (RAR) 3D",            0, "old_stochastic"),
    ("stvg",              "STVG",                           1, "qcopula"),
    ("cdm_nfw",           "CDM NFW",                        2, "qcopula"),
    ("cdm_einasto",       "CDM Einasto",                    3, "qcopula"),
    ("hmg_k1",            "HMG k=1 (common s)",             1, "npz_hmg"),
    ("fr_screened",       "f(R) screened",                  2, "npz_fig2b"),
    ("refracted_gravity", "Refracted Gravity",              2, "npz_fig2b"),
    ("emergent_gravity",  "Emergent Gravity (fixed a_EG)",  0, "npz_fig2b"),
]

# Column names in qcopula CSVs
QCOPULA_COL = {
    "baryonic":        "Baryonic_3D",
    "qumond_simple":   "QUMOND simple 3D",
    "qumond_standard": "QUMOND standard 3D",
    "stvg":            "STVG",
    "cdm_nfw":         "CDM NFW",
    "cdm_einasto":     "CDM Einasto",
}

# Column names in old stochastic CSVs
OLD_STOCH_COL = {
    "qumond_mls": "QUMOND_rar_3D",
}

# Keys in fig2b NPZ (rad_KEY and vert_KEY)
NPZ_FIG2B_KEY = {
    "fr_screened":       "fR_screened",
    "refracted_gravity": "Refracted_Gravity",
    "emergent_gravity":  "Emergent_Gravity",
}


# ── Loaders ───────────────────────────────────────────────────────────────────

def _read_qcopula_col(col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return r_src (1038,), rad (100,1038), rv (44,), zv (44,), vert (100,44)."""
    rad_list, vert_list = [], []
    r_src = rv_src = zv_src = None
    for draw_id in range(1, N_DRAWS + 1):
        tag = f"fig2b_{draw_id:02d}"
        rad_path  = OUT / f"fig2c_weighted_hybrid_mc100_{tag}_radial.csv"
        vert_path = OUT / f"fig2c_weighted_hybrid_mc100_{tag}_vertical.csv"

        with open(rad_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if r_src is None:
            r_src = np.array([float(r["R_kpc"]) for r in rows])
        rad_list.append(np.array([float(r[col]) for r in rows]))

        with open(vert_path, newline="", encoding="utf-8") as fh:
            rows_v = list(csv.DictReader(fh))
        if rv_src is None:
            rv_src = np.array([float(r["R_kpc"]) for r in rows_v])
            zv_src = np.array([float(r["z_kpc"]) for r in rows_v])
        vert_list.append(np.array([float(r[col]) for r in rows_v]))

    return r_src, np.array(rad_list), rv_src, zv_src, np.array(vert_list)


def _read_old_stoch_col(col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load from fig2_consolidated_mc100_NNN_* (old stochastic ensemble)."""
    rad_list, vert_list = [], []
    r_src = rv_src = zv_src = None
    for draw_id in range(1, N_DRAWS + 1):
        nnn = f"{draw_id:03d}"
        rad_path  = OUT / f"fig2_consolidated_mc100_{nnn}_radial.csv"
        vert_path = OUT / f"fig2_consolidated_mc100_{nnn}_vertical.csv"

        with open(rad_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if r_src is None:
            r_src = np.array([float(r["R_kpc"]) for r in rows])
        rad_list.append(np.array([float(r[col]) for r in rows]))

        with open(vert_path, newline="", encoding="utf-8") as fh:
            rows_v = list(csv.DictReader(fh))
        if rv_src is None:
            rv_src = np.array([float(r["R_kpc"]) for r in rows_v])
            zv_src = np.array([float(r["z_kpc"]) for r in rows_v])
        vert_list.append(np.array([float(r[col]) for r in rows_v]))

    return r_src, np.array(rad_list), rv_src, zv_src, np.array(vert_list)


def _read_npz_fig2b(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load from fig2b_new_models_mc100_cache.npz."""
    d = np.load(OUT / "fig2b_new_models_mc100_cache.npz")
    r_src  = d["r_line"]                  # (1038,)
    rad    = d[f"rad_{key}"]              # (100, 1038)
    vert   = d[f"vert_{key}"]             # (100, 44)
    chi2_r = d[f"stat_{key}_chi_r"]       # (100,)
    chi2_z = d[f"stat_{key}_chi_z"]       # (100,)
    # rv/zv are the same 44 obs points for all NPZ models
    _, (rv, zv, _, _, _) = RU.load_observations()
    return r_src, rad, rv, zv, vert, chi2_r, chi2_z


def _read_npz_hmg() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load HMG k=1 curves from fig2c_hmg_common_s_mc100_curves.npz."""
    d = np.load(OUT / "fig2c_hmg_common_s_mc100_curves.npz")
    r_src = d["R_kpc"]            # (1038,)
    rad   = d["radial"]           # (100, 1038)
    rv    = d["R_vertical_kpc"]   # (44,)
    zv    = d["z_vertical_kpc"]   # (44,)
    vert  = d["vertical"]         # (100, 44)
    return r_src, rad, rv, zv, vert


# ── Observational data CSV ────────────────────────────────────────────────────

def _write_observational_csv(out_path: Path) -> None:
    """Write fig2_observational_data.csv with all data used in Fig. 2.

    Radial constraints (152 points in chi2 fit, up to 157 in catalog):
      type=radial | dataset | source_paper | tracer | method |
      R_kpc | vc_kms | sigma_kms | in_chi2_fit

    Vertical constraints (44 points, all in chi2 fit):
      type=vertical | dataset | source_paper | tracer | method |
      R_kpc | z_kpc | Phi_kms2 | sigma_Phi_kms2 | sigma_z_kpc | in_chi2_fit

    The in_chi2_fit column distinguishes model-independent (True, 152 points)
    from model-dependent tracers (Watkins 2019, Deason 2021, Bird 2022)
    that are shown in the figure but excluded from the chi2 statistic.
    """
    # Ensure observations loaded (needed for N_PRIMARY)
    RU.load_observations()

    radial_cat = ROOT / "data" / "fig2_observational_catalog.csv"
    vert_cat   = ROOT / "data" / "wang2026_vertical_potential.csv"

    FIELDS = [
        "type", "dataset", "source_paper", "tracer", "method",
        "R_kpc", "z_kpc",
        "vc_kms", "sigma_vc_kms",
        "Phi_kms2", "sigma_Phi_kms2", "sigma_z_kpc",
        "in_chi2_fit",
    ]

    rows_out = []

    # Radial
    with open(radial_cat, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("plotted", "").strip().lower() != "true":
                continue
            R  = float(row["R_kpc"])
            vc = float(row["vc_kms"])
            sig = float(row.get("sigma_total_kms") or row.get("sigma_v_kms") or 0)
            # used_in_fit=true marks the 157 model-independent fit points;
            # 152 of these enter chi2 (exclude_model_dependent handled in collect_radial_fit_constraints)
            in_fit = row.get("used_in_fit", "false").strip().lower() == "true"
            rows_out.append({
                "type":          "radial",
                "dataset":       row.get("dataset", ""),
                "source_paper":  row.get("source_paper", ""),
                "tracer":        row.get("tracer", ""),
                "method":        row.get("method", ""),
                "R_kpc":         f"{R:.6g}",
                "z_kpc":         "",
                "vc_kms":        f"{vc:.6g}",
                "sigma_vc_kms":  f"{sig:.6g}",
                "Phi_kms2":      "",
                "sigma_Phi_kms2":"",
                "sigma_z_kpc":   "",
                "in_chi2_fit":   str(in_fit),
            })

    # Vertical
    with open(vert_cat, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows_out.append({
                "type":          "vertical",
                "dataset":       "Wang2026_vertical",
                "source_paper":  "Wang et al. 2026",
                "tracer":        "Gaia phase-space spiral",
                "method":        "vertical oscillation frequency",
                "R_kpc":         row["R_kpc"],
                "z_kpc":         row["z_kpc"],
                "vc_kms":        "",
                "sigma_vc_kms":  "",
                "Phi_kms2":      row["Phi_kms2"],
                "sigma_Phi_kms2":row["sigma_Phi_kms2"],
                "sigma_z_kpc":   row["sigma_z_kpc"],
                "in_chi2_fit":   "True",
            })

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows_out)

    n_rad_fit  = sum(1 for r in rows_out if r["type"] == "radial" and r["in_chi2_fit"] == "True")
    n_rad_plot = sum(1 for r in rows_out if r["type"] == "radial")
    n_vert     = sum(1 for r in rows_out if r["type"] == "vertical")
    print(f"\nWritten: {out_path.name}")
    print(f"  Radial : {n_rad_fit} in chi2 fit  ({n_rad_plot} plotted total)")
    print(f"  Vertical: {n_vert} (all in chi2 fit)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Script 3 — Reproduce Fig. 2 and Table 2")
    RU.load_observations()
    r_grid  = RU.make_radial_grid()
    rz_grid = RU.make_vertical_grid()
    print(f"  Radial grid  : {len(r_grid)} points")
    print(f"  Vertical grid: {len(rz_grid)} obs points")
    print(f"  N_PRIMARY={RU.N_PRIMARY} (N_rad={RU.N_OBS_RAD}, N_vert={RU.N_OBS_VERT})")

    # Build (R,z)->index lookup for rz_grid
    rz_index = {(rz_grid[i, 0], rz_grid[i, 1]): i for i in range(len(rz_grid))}

    chi2_all_rows: list[dict] = []  # for mc100_chi2_all_models.csv

    for key, display, k, source in MODELS:
        print(f"\n  [{key}]  source={source}  k={k}")

        # ── load raw arrays ──
        chi2_r_stored = chi2_z_stored = None

        if source == "qcopula":
            col = QCOPULA_COL[key]
            r_src, rad, rv_src, zv_src, vert = _read_qcopula_col(col)

        elif source == "old_stochastic":
            col = OLD_STOCH_COL[key]
            r_src, rad, rv_src, zv_src, vert = _read_old_stoch_col(col)
            print(f"    Note: {key} uses old stochastic ensemble (not qcopula)")

        elif source == "npz_fig2b":
            npz_key = NPZ_FIG2B_KEY[key]
            r_src, rad, rv_src, zv_src, vert, chi2_r_stored, chi2_z_stored = \
                _read_npz_fig2b(npz_key)

        elif source == "npz_hmg":
            r_src, rad, rv_src, zv_src, vert = _read_npz_hmg()

        # ── interpolate radial to canonical grid ──
        rad_interp = np.array([np.interp(r_grid, r_src, rad[j]) for j in range(N_DRAWS)])

        # ── reorder vertical to match sorted rz_grid ──
        # Build per-draw vert arrays aligned to rz_grid
        vert_out = np.zeros((N_DRAWS, len(rz_grid)))
        for j in range(N_DRAWS):
            for i in range(len(rv_src)):
                key_rz = (rv_src[i], zv_src[i])
                if key_rz in rz_index:
                    vert_out[j, rz_index[key_rz]] = vert[j, i]

        # ── compute chi2 per draw ──
        chi2_r_list = []
        chi2_z_list = []

        for j in range(N_DRAWS):
            if chi2_r_stored is not None:
                c2r = float(chi2_r_stored[j])
                c2z = float(chi2_z_stored[j])
            else:
                c2r = RU.chi2_radial_val(rad[j], r_src)
                c2z = RU.chi2_vertical_val(vert[j], rv_src, zv_src)
            chi2_r_list.append(c2r)
            chi2_z_list.append(c2z)

        # ── summary stats ──
        chi2_tot = [chi2_r_list[j] + chi2_z_list[j] for j in range(N_DRAWS)]
        chi2_nu_arr = [RU.chi2_nu(chi2_tot[j], k) for j in range(N_DRAWS)]
        pcts = np.percentile(chi2_nu_arr, [16, 50, 84])
        print(f"    chi2_nu: p16={pcts[0]:.3f}  p50={pcts[1]:.3f}  p84={pcts[2]:.3f}")

        # ── write radial CSV ──
        out_rad = OUT / f"model_{key}_radial.csv"
        RU.write_radial_csv(out_rad, r_grid, list(rad_interp), chi2_r_list)

        # ── write vertical CSV ──
        out_vert = OUT / f"model_{key}_vertical.csv"
        RU.write_vertical_csv(out_vert, rz_grid, list(vert_out), chi2_z_list)

        print(f"    -> {out_rad.name}   ({len(r_grid)+1} rows)")
        print(f"    -> {out_vert.name} ({len(rz_grid)+1} rows)")

        # ── accumulate for chi2 summary ──
        for j in range(N_DRAWS):
            chi2_all_rows.append({
                "draw_id":      j + 1,
                "draw_label":   f"b{j+1}",
                "model_key":    key,
                "model_name":   display,
                "k":            k,
                "source":       source,
                "dof":          RU.N_PRIMARY - k,
                "chi2_radial":  chi2_r_list[j],
                "chi2_vertical":chi2_z_list[j],
                "chi2_total":   chi2_tot[j],
                "chi2_nu":      chi2_nu_arr[j],
            })

    # ── write chi2 summary CSV ──
    chi2_path = OUT / "mc100_chi2_all_models.csv"
    fieldnames = ["draw_id", "draw_label", "model_key", "model_name",
                  "k", "source", "dof",
                  "chi2_radial", "chi2_vertical", "chi2_total", "chi2_nu"]
    with open(chi2_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(chi2_all_rows)
    print(f"\nWritten: {chi2_path.name}  ({len(chi2_all_rows)} rows = "
          f"{N_DRAWS} draws x {len(MODELS)} models)")

    # ── write observational data CSV ──
    _write_observational_csv(OUT / "fig2_observational_data.csv")

    # ── render Fig. 2 ──
    print("\nRendering Fig. 2 (calling make_fig2_consolidated.py)...")
    try:
        mod = importlib.import_module("make_fig2_consolidated")
        if hasattr(mod, "main"):
            mod.main()
        print("  Fig. 2 rendered.")
    except Exception as exc:
        print(f"  Warning: could not render Fig. 2: {exc}")

    # ── print Table 2 summary ──
    print("\nTable 2 summary (chi2_nu p16/p50/p84):")
    print(f"  {'Model':<35} {'k':>2}  {'p16':>6}  {'p50':>6}  {'p84':>6}")
    print("  " + "-" * 60)
    for key, display, k, source in MODELS:
        vals = [r["chi2_nu"] for r in chi2_all_rows
                if r["model_key"] == key]
        p16, p50, p84 = np.percentile(vals, [16, 50, 84])
        note = " *" if source == "old_stochastic" else ""
        print(f"  {display:<35} {k:>2}  {p16:>6.3f}  {p50:>6.3f}  {p84:>6.3f}{note}")
    print("  * old stochastic ensemble (not qcopula — not directly comparable)")


if __name__ == "__main__":
    main()
