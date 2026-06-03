import csv
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"


K_BY_MODEL = {
    "Simple MOND": 2,
    "Standard MOND": 2,
    "RAR MOND": 2,
    "STVG": 2,
    "CDM NFW": 4,
    "CDM Einasto": 5,
    "HMG anisotropic (This Work)": 2,
}


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def vertical_model_derivative(vert_rows, pred_rows, model):
    groups = {}
    for i, row in enumerate(vert_rows):
        groups.setdefault(float(row["R_kpc"]), []).append(i)
    deriv = np.zeros(len(vert_rows), dtype=float)
    for _R, idxs in groups.items():
        idxs = sorted(idxs, key=lambda i: float(vert_rows[i]["z_kpc"]))
        z = np.array([float(vert_rows[i]["z_kpc"]) for i in idxs])
        phi = np.array([float(pred_rows[i][model]) for i in idxs])
        if len(idxs) == 1:
            dphi = np.array([0.0])
        else:
            dphi = np.gradient(phi, z, edge_order=1)
        for i, val in zip(idxs, dphi):
            deriv[i] = abs(float(val))
    return deriv


def main():
    rot = read_csv(DATA / "wang2026_rotation_curve.csv")
    vert = read_csv(DATA / "wang2026_vertical_potential.csv")
    pred_rot = read_csv(OUT / "reproduced_fig1_rotation_curves.csv")
    pred_vert = read_csv(OUT / "reproduced_fig1_vertical_curves.csv")
    models = [name for name in pred_rot[0] if name != "R_kpc"]
    n = len(rot) + len(vert)

    rows = []
    for model in models:
        k = K_BY_MODEL.get(model, 0)
        chi_r = 0.0
        log_r = 0.0
        for obs, pred in zip(rot, pred_rot):
            sigma = float(obs["sigma_total_kms"])
            resid = float(obs["vc_kms"]) - float(pred[model])
            chi_r += (resid / sigma) ** 2
            log_r += math.log(2.0 * math.pi * sigma * sigma)

        kz = vertical_model_derivative(vert, pred_vert, model)
        chi_z = 0.0
        log_z = 0.0
        for i, (obs, pred) in enumerate(zip(vert, pred_vert)):
            sigma_phi = float(obs["sigma_Phi_kms2"])
            sigma_z = float(obs["sigma_z_kpc"])
            sigma_eff = math.sqrt(sigma_phi * sigma_phi + (kz[i] * sigma_z) ** 2)
            resid = float(obs["Phi_kms2"]) - float(pred[model])
            chi_z += (resid / sigma_eff) ** 2
            log_z += math.log(2.0 * math.pi * sigma_eff * sigma_eff)

        chi = chi_r + chi_z
        minus2lnl = chi + log_r + log_z
        bic = minus2lnl + k * math.log(n)
        rows.append(
            {
                "model": model,
                "k": k,
                "N": n,
                "chi2_radial": chi_r,
                "chi2_vertical": chi_z,
                "chi2_total": chi,
                "chi2_nu": chi / max(n - k, 1),
                "minus2lnL": minus2lnl,
                "BIC": bic,
            }
        )

    best_bic = min(r["BIC"] for r in rows)
    path = OUT / "paper_style_stats.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        fields = ["model", "k", "N", "chi2_radial", "chi2_vertical", "chi2_total", "chi2_nu", "minus2lnL", "BIC", "delta_BIC"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            r = dict(r)
            r["delta_BIC"] = r["BIC"] - best_bic
            writer.writerow({key: (f"{r[key]:.8g}" if isinstance(r[key], float) else r[key]) for key in fields})

    for r in rows:
        print(
            f"{r['model']}: chi2_nu={r['chi2_nu']:.3f} "
            f"chi2=({r['chi2_radial']:.2f}+{r['chi2_vertical']:.2f})={r['chi2_total']:.2f} "
            f"BIC={r['BIC']:.2f} dBIC={r['BIC']-best_bic:.2f}"
        )
    print(path)


if __name__ == "__main__":
    main()

