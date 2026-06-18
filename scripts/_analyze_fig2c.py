"""Quick analysis of fig2c HMG k=1 qcopula draws."""
import csv, numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"

hmg = []
with open(OUT / "fig2c_hmg_common_s_mc100_detail.csv") as f:
    for row in csv.DictReader(f):
        hmg.append({"scenario": row["scenario"], "label": row["label"],
                    "s": float(row["s"]), "chi2_nu": float(row["chi2_nu"]),
                    "chi2_radial": float(row["chi2_radial"]),
                    "chi2_vertical": float(row["chi2_vertical"])})

ein_vals = []
with open(OUT / "fig2_consolidated_mc100_summary.csv") as f:
    for row in csv.DictReader(f):
        if row["model"] == "CDM Einasto":
            ein_vals.append(float(row["chi2_nu"]))
ein_vals = np.array(ein_vals)
ein_p16 = float(np.percentile(ein_vals, 16))
ein_p50 = float(np.percentile(ein_vals, 50))
ein_p84 = float(np.percentile(ein_vals, 84))

hmg_chi2 = np.array([r["chi2_nu"] for r in hmg])
hmg_s    = np.array([r["s"]       for r in hmg])

print("=== HMG k=1 (fig2c, qcopula draws) ===")
print(f"N draws: {len(hmg)}")
print(f"chi2_nu: min={hmg_chi2.min():.3f}  p16={np.percentile(hmg_chi2,16):.3f}  "
      f"p50={np.percentile(hmg_chi2,50):.3f}  p84={np.percentile(hmg_chi2,84):.3f}  max={hmg_chi2.max():.3f}")
print(f"s:       min={hmg_s.min():.3f}  p16={np.percentile(hmg_s,16):.3f}  "
      f"p50={np.percentile(hmg_s,50):.3f}  p84={np.percentile(hmg_s,84):.3f}  max={hmg_s.max():.3f}")

print(f"\n=== CDM Einasto (main pipeline) ===")
print(f"chi2_nu: min={ein_vals.min():.3f}  p16={ein_p16:.3f}  p50={ein_p50:.3f}  "
      f"p84={ein_p84:.3f}  max={ein_vals.max():.3f}")

beats_p50 = sorted([r for r in hmg if r["chi2_nu"] < ein_p50], key=lambda r: r["chi2_nu"])
beats_p16 = [r for r in hmg if r["chi2_nu"] < ein_p16]

print(f"\n=== HMG draws beating CDM Einasto p50 ({ein_p50:.3f}) ===")
print(f"Count: {len(beats_p50)}/100")
for r in beats_p50:
    print(f"  {r['scenario']:8s}  label={r['label']:15s}  s={r['s']:.3f}  chi2_nu={r['chi2_nu']:.3f}")

print(f"\n=== HMG draws beating CDM Einasto p16 ({ein_p16:.3f}) ===")
print(f"Count: {len(beats_p16)}/100")

s_beats = np.array([r["s"] for r in beats_p50])
s_loses = np.array([r["s"] for r in hmg if r["chi2_nu"] >= ein_p50])
print(f"\n=== s value: winning vs losing draws ===")
print(f"Winning (chi2_nu < p50 Einasto): s mean={s_beats.mean():.3f}  std={s_beats.std():.3f}  "
      f"range=[{s_beats.min():.3f}, {s_beats.max():.3f}]")
print(f"Losing  (chi2_nu >= p50 Einasto): s mean={s_loses.mean():.3f}  std={s_loses.std():.3f}  "
      f"range=[{s_loses.min():.3f}, {s_loses.max():.3f}]")

print(f"\nAll s values (fig2c vs main pipeline):")
print(f"  fig2c HMG s:  mean={hmg_s.mean():.3f}  std={hmg_s.std():.3f}")

print("\n=== Top 5 best HMG draws (lowest chi2_nu) ===")
best5 = sorted(hmg, key=lambda r: r["chi2_nu"])[:5]
for r in best5:
    print(f"  {r['scenario']:8s}  s={r['s']:.3f}  chi2_nu={r['chi2_nu']:.3f}  "
          f"chi2_r={r['chi2_radial']:.1f}  chi2_z={r['chi2_vertical']:.1f}")

print("\n=== Worst 5 HMG draws (highest chi2_nu) ===")
worst5 = sorted(hmg, key=lambda r: r["chi2_nu"], reverse=True)[:5]
for r in worst5:
    print(f"  {r['scenario']:8s}  s={r['s']:.3f}  chi2_nu={r['chi2_nu']:.3f}  "
          f"chi2_r={r['chi2_radial']:.1f}  chi2_z={r['chi2_vertical']:.1f}")
