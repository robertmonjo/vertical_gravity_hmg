"""AIC/BIC draw-by-draw comparison: CDM Einasto (k=3) vs HMG k=1 (k=1)."""
import csv, math, numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"
N = 196  # 152 radial + 44 vertical
K_EIN = 3
K_HMG = 1

rows = []
with open(OUT / "qcopula_mc100_einasto_vs_hmg_detail.csv") as f:
    for row in csv.DictReader(f):
        rows.append({k: float(v) if k not in ("scenario", "winner") else v
                     for k, v in row.items()})

lnN = math.log(N)

chi2_ein   = np.array([r["chi2_total_einasto"] for r in rows])
chi2_hmg   = np.array([r["chi2_total_hmg_k1"]  for r in rows])
chi2nu_ein = np.array([r["chi2_nu_einasto"]     for r in rows])
chi2nu_hmg = np.array([r["chi2_nu_hmg_k1"]      for r in rows])

aic_ein = chi2_ein + 2 * K_EIN   # +6
aic_hmg = chi2_hmg + 2 * K_HMG  # +2
bic_ein = chi2_ein + K_EIN * lnN  # +3*ln(196)=+15.83
bic_hmg = chi2_hmg + K_HMG * lnN  # +1*ln(196)= +5.28

delta_chi2nu = chi2nu_hmg - chi2nu_ein  # >0 Einasto wins
delta_aic    = aic_hmg    - aic_ein     # <0 HMG wins
delta_bic    = bic_hmg    - bic_ein     # <0 HMG wins

n_chi2nu_hmg = int(np.sum(delta_chi2nu < 0))
n_aic_hmg    = int(np.sum(delta_aic    < 0))
n_bic_hmg    = int(np.sum(delta_bic    < 0))

print(f"ln(N=196) = {lnN:.4f}")
print(f"AIC penalty: Einasto +{2*K_EIN}  HMG +{2*K_HMG}  (difference: +4 for Einasto)")
print(f"BIC penalty: Einasto +{K_EIN*lnN:.2f}  HMG +{K_HMG*lnN:.2f}  (difference: +{(K_EIN-K_HMG)*lnN:.2f} for Einasto)")
print()
print(f"=== HMG wins by criterion ===")
print(f"  chi2_nu (chi2/(N-k)):  {n_chi2nu_hmg}/100")
print(f"  AIC:                   {n_aic_hmg}/100")
print(f"  BIC:                   {n_bic_hmg}/100")

# Draws that flip from Einasto->HMG when moving chi2_nu -> AIC/BIC
flips_to_hmg_aic = [i+1 for i in range(100)
                    if delta_chi2nu[i] > 0 and delta_aic[i] < 0]
flips_to_hmg_bic = [i+1 for i in range(100)
                    if delta_chi2nu[i] > 0 and delta_bic[i] < 0]
flips_from_hmg_aic = [i+1 for i in range(100)
                      if delta_chi2nu[i] < 0 and delta_aic[i] > 0]

print(f"\n  Draws that flip Einasto->HMG when using AIC (instead of chi2_nu): {flips_to_hmg_aic}")
print(f"  Draws that flip Einasto->HMG when using BIC (instead of chi2_nu): {flips_to_hmg_bic}")
print(f"  Draws that flip HMG->Einasto when using AIC (instead of chi2_nu): {flips_from_hmg_aic}")

print(f"\n=== Distribution of delta_AIC (HMG - Einasto) ===")
print(f"  p16={np.percentile(delta_aic,16):+.1f}  p50={np.percentile(delta_aic,50):+.1f}  "
      f"p84={np.percentile(delta_aic,84):+.1f}")
print(f"\n=== Distribution of delta_BIC (HMG - Einasto) ===")
print(f"  p16={np.percentile(delta_bic,16):+.1f}  p50={np.percentile(delta_bic,50):+.1f}  "
      f"p84={np.percentile(delta_bic,84):+.1f}")

# Draws where AIC strongly favours HMG (delta_AIC < -10)
strong_hmg = [(i+1, delta_aic[i], chi2nu_hmg[i], chi2nu_ein[i])
              for i in range(100) if delta_aic[i] < -10]
strong_hmg.sort(key=lambda x: x[1])
print(f"\n  Draws with delta_AIC < -10 (strong HMG preference): {len(strong_hmg)}")
for draw, da, hn, en in strong_hmg:
    print(f"    draw {draw:3d}  delta_AIC={da:+.1f}  chi2nu_HMG={hn:.3f}  chi2nu_Ein={en:.3f}")
