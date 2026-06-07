"""Re-weight fig3c draws with a radius-dependent Gaussian prior.

No new model fitting — all 100 per-draw CSVs already exist.

Weight (radial):
  For each draw i, invert the band quantile function to get u_i(R),
  then score against a radius-dependent tolerance:
    sigma_w(R) = SIGMA_W_BASE * frac_width(R) / median(frac_width)
    frac_width(R) = (hybrid_p84 - hybrid_p16) / (2 * hybrid_center)
  Score:
    score_i = mean_R[ (u_i(R) - 0.5)^2 / sigma_w(R)^2 ]  (log-R weighted)
    w_i = exp(-0.5 * score_i)

Effect: draws that deviate from the median where the band is NARROW
(inner R, Wang/Lian downweighted, tight band) are penalised more than
draws that deviate where the band is WIDE (outer R, genuine inter-author
spread). Integration restricted to R_MIN–R_MAX (observed data range).

Overwrites:
  outputs/fig3c_stochastic_mc100_radial_percentiles.csv
  outputs/fig3c_stochastic_mc100_vertical_percentiles.csv
  outputs/fig3c_stochastic_mc100_target_percentiles.csv
  outputs/fig3c_stochastic_mc100_stats_summary.csv
  figures/fig3c_common_baryon_radial_vertical.png
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fig3b_baryonic_envelope_models import read_table
from build_fig3c_stochastic_mc100 import N_DRAWS, PREFIX, generate_targets

OUT    = ROOT / "outputs"
BAND   = OUT / "fig2c_weighted_hybrid_baryon_band.csv"

SIGMA_W_BASE = 0.15   # sigma at the median-width radius (same reference as global version)
R_MIN        = 2.0    # kpc — lower bound of integration range
R_MAX        = 60.0   # kpc — upper bound (rotation-curve data range)

PERCENTILES = [5, 16, 50, 84, 95]

# Per-draw CSV column name → percentile CSV column name
RAW_TO_COL = {
    "Baryonic_3D":        "Baryonic_reconstructed",
    "QUMOND simple 3D":   "QUMOND_simple_3D",
    "QUMOND standard 3D": "QUMOND_standard_3D",
    "STVG":               "STVG",
    "CDM NFW":            "CDM_NFW",
    "CDM Einasto":        "CDM_Einasto",
    "HMG anis. s>1":      "HMG_anis_s1",
}
MODEL_COLS = list(RAW_TO_COL)


# ---------------------------------------------------------------------------
# Weighted quantile
# ---------------------------------------------------------------------------

def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles) -> np.ndarray:
    """Weighted quantile via sorted-CDF interpolation."""
    sorter = np.argsort(values)
    sv  = values[sorter]
    sw  = weights[sorter]
    cdf = np.cumsum(sw); cdf /= cdf[-1]
    return np.interp(np.asarray(quantiles) / 100.0, cdf, sv)


# ---------------------------------------------------------------------------
# Radius-dependent weight computation
# ---------------------------------------------------------------------------

def _invert_band_quantile(V: np.ndarray, q05, q16, q50, q84, q95) -> np.ndarray:
    """Map velocity values to [0,1] quantile levels via the 5-point band.

    V : (N_draws, n_r) — baryonic velocities
    Returns u : (N_draws, n_r) — quantile levels in [0, 1]
    """
    bp_u = np.array([0.05, 0.16, 0.50, 0.84, 0.95])
    bp_v = np.vstack([q05, q16, q50, q84, q95])  # (5, n_r)
    u = np.empty_like(V)
    for j in range(V.shape[1]):
        u[:, j] = np.interp(V[:, j], bp_v[:, j], bp_u, left=0.0, right=1.0)
    return u


def compute_radial_weights(radial_baryons: np.ndarray, band) -> tuple:
    """Compute per-draw weights using radius-dependent Gaussian scoring.

    Parameters
    ----------
    radial_baryons : (N_draws, n_r) baryonic velocity array
    band           : structured array from fig2c_weighted_hybrid_baryon_band.csv

    Returns
    -------
    w          : (N_draws,) normalised weights
    sigma_w    : (n_r_masked,) sigma_w profile in the integration range
    frac_width : (n_r_masked,) fractional band width in the integration range
    r_masked   : (n_r_masked,) radius array in the integration range
    """
    r = band["R_kpc"]
    mask = (r >= R_MIN) & (r <= R_MAX)
    r_m  = r[mask]

    q05 = band["hybrid_p5"][mask]
    q16 = band["hybrid_p16"][mask]
    q50 = band["hybrid_center"][mask]
    q84 = band["hybrid_p84"][mask]
    q95 = band["hybrid_p95"][mask]

    # Fractional 1-sigma width → radius-dependent tolerance
    frac_width = (q84 - q16) / (2.0 * np.maximum(q50, 1.0))
    ref_width  = np.median(frac_width)
    sigma_w    = SIGMA_W_BASE * frac_width / ref_width   # (n_r_masked,)

    # Invert quantile map for the baryonic draws
    V = radial_baryons[:, mask]                          # (N, n_masked)
    u = _invert_band_quantile(V, q05, q16, q50, q84, q95)

    # Log-R integration weights (uniform in log R → each octave equally important)
    dlogR = np.gradient(np.log(r_m))
    dlogR /= dlogR.sum()

    # Score: ⟨(u − 0.5)² / σ_w²⟩_logR
    dev2   = (u - 0.5) ** 2 / sigma_w[np.newaxis, :] ** 2  # (N, n_masked)
    scores = np.average(dev2, axis=1, weights=dlogR)         # (N,)

    w = np.exp(-0.5 * scores)
    w /= w.sum()
    return w, sigma_w, frac_width, r_m


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------

def write_percentiles_weighted(path, coordinate, arrays_by_col, weights,
                                percentiles=PERCENTILES):
    header = list(coordinate)
    for col in arrays_by_col:
        header.extend(f"{col}_p{p}" for p in percentiles)
    n_pts = len(next(iter(coordinate.values())))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for i in range(n_pts):
            row = [coordinate[k][i] for k in coordinate]
            for arr in arrays_by_col.values():
                row.extend(weighted_quantile(arr[:, i], weights, percentiles))
            writer.writerow(f"{float(x):.9g}" for x in row)


def update_stats_summary(weights):
    rows = list(csv.DictReader(
        (OUT / f"{PREFIX}_summary.csv").open(encoding="utf-8")
    ))
    all_models = sorted(set(r["model"] for r in rows))
    with (OUT / f"{PREFIX}_stats_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["model", "quantity", "p5", "p16", "p50", "p84", "p95"])
        for model in all_models:
            model_rows = sorted(
                [r for r in rows if r["model"] == model],
                key=lambda r: r["scenario"],
            )
            for quantity in ("chi2_radial", "chi2_vertical", "chi2_total", "chi2_nu"):
                values = np.array([float(r[quantity]) for r in model_rows])
                pcts = weighted_quantile(values, weights, PERCENTILES)
                writer.writerow([model, quantity,
                                  *[f"{x:.9g}" for x in pcts]])


# ---------------------------------------------------------------------------
# Per-draw CSV loader
# ---------------------------------------------------------------------------

def load_per_draw_csvs():
    radial_lists = {c: [] for c in MODEL_COLS}
    vert_lists   = {c: [] for c in MODEL_COLS}
    r_line = rv = zv = None

    for draw_id in range(1, N_DRAWS + 1):
        scenario = f"fig3c_{draw_id:03d}"

        with (OUT / f"{PREFIX}_{scenario}_radial.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if r_line is None:
            r_line = np.array([float(r["R_kpc"]) for r in rows])
        for col in MODEL_COLS:
            radial_lists[col].append(np.array([float(r[col]) for r in rows]))

        with (OUT / f"{PREFIX}_{scenario}_vertical.csv").open(encoding="utf-8") as fh:
            vrows = list(csv.DictReader(fh))
        if rv is None:
            rv = np.array([float(r["R_kpc"]) for r in vrows])
            zv = np.array([float(r["z_kpc"]) for r in vrows])
        for col in MODEL_COLS:
            vert_lists[col].append(np.array([float(r[col]) for r in vrows]))

        if draw_id % 25 == 0:
            print(f"  loaded {draw_id}/{N_DRAWS}")

    radial_data = {c: np.asarray(v) for c, v in radial_lists.items()}
    vert_data   = {c: np.asarray(v) for c, v in vert_lists.items()}
    return r_line, rv, zv, radial_data, vert_data


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    band = read_table(BAND)

    # --- load per-draw data ---
    print("Loading per-draw CSVs...")
    r_line, rv, zv, radial_data, vert_data = load_per_draw_csvs()

    # --- radius-dependent weights ---
    radial_baryons = radial_data["Baryonic_3D"]  # (N, n_r)
    w, sigma_w, frac_width, r_masked = compute_radial_weights(radial_baryons, band)

    eff_n = 1.0 / np.sum(w ** 2)
    print(f"\nRadius-dependent weighting  [R={R_MIN:.0f}–{R_MAX:.0f} kpc]")
    print(f"  sigma_w_base = {SIGMA_W_BASE}   ref_width = {np.median(frac_width)*100:.1f}%")
    print(f"  sigma_w range: [{sigma_w.min():.3f}, {sigma_w.max():.3f}]")
    print(f"  Effective N = {eff_n:.1f} / {N_DRAWS}")

    # Print sigma_w at key radii
    print("\n  R(kpc) | frac_width | sigma_w")
    for rs in [3, 5, 8, 12, 20, 30, 50]:
        i = np.argmin(np.abs(r_masked - rs))
        print(f"  {rs:5.0f}  |   {frac_width[i]*100:5.1f}%   |  {sigma_w[i]:.3f}")

    # Show top/bottom 5 draws by weight
    order = np.argsort(w)
    print("\n  Lowest-weight draws:")
    for idx in order[:5]:
        print(f"    draw {idx+1:3d}  w={w[idx]:.5f}")
    print("  Highest-weight draws:")
    for idx in order[-5:][::-1]:
        print(f"    draw {idx+1:3d}  w={w[idx]:.5f}")

    # --- target draws (re-generate; same seed → deterministic) ---
    targets, _low, _high = generate_targets(band, r_line)
    target_arr = np.asarray([tv for _, tv, _ in targets])

    # --- radial percentiles ---
    rad_by_col = {RAW_TO_COL[c]: radial_data[c] for c in MODEL_COLS}
    write_percentiles_weighted(
        OUT / f"{PREFIX}_radial_percentiles.csv",
        {"R_kpc": r_line}, rad_by_col, w,
    )
    print("\n  radial_percentiles.csv done")

    # --- vertical percentiles ---
    vert_by_col = {RAW_TO_COL[c]: vert_data[c] for c in MODEL_COLS}
    write_percentiles_weighted(
        OUT / f"{PREFIX}_vertical_percentiles.csv",
        {"R_kpc": rv, "z_kpc": zv}, vert_by_col, w,
    )
    print("  vertical_percentiles.csv done")

    # --- target percentiles ---
    write_percentiles_weighted(
        OUT / f"{PREFIX}_target_percentiles.csv",
        {"R_kpc": r_line}, {"Baryonic_target": target_arr}, w,
    )
    print("  target_percentiles.csv done")

    # --- stats summary ---
    update_stats_summary(w)
    print("  stats_summary.csv done")

    # --- regenerate figure ---
    print("\nRegenerating figure...")
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "make_fig3c_common_baryon_radial_vertical.py")],
        capture_output=True, text=True, cwd=str(SCRIPTS),
    )
    if result.stdout:
        print(result.stdout.strip())
    if result.returncode != 0:
        print("STDERR:", result.stderr[-3000:])
        sys.exit(1)
    print("Done.")


if __name__ == "__main__":
    main()
