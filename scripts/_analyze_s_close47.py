"""s-value distribution for the 47 'close' realizations (ratio < 1.10)."""
import csv, numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"

rows = []
with open(OUT / "qcopula_mc100_einasto_vs_hmg_detail.csv") as f:
    for row in csv.DictReader(f):
        rows.append({k: float(v) if k not in ("scenario", "winner") else v
                     for k, v in row.items()})

s    = np.array([r["s_hmg"]          for r in rows])
hmg  = np.array([r["chi2_nu_hmg_k1"] for r in rows])
ein  = np.array([r["chi2_nu_einasto"] for r in rows])
ratio = hmg / ein

# Groups
close   = ratio < 1.10   # 47 draws
wins    = ratio < 1.00   # 31 draws
neartie = (ratio >= 1.00) & (ratio < 1.10)  # 16 draws
losing  = ratio >= 1.10  # 53 draws

def report(label, mask):
    sv = s[mask]
    n  = mask.sum()
    pcts = [5, 16, 50, 84, 95]
    line = "  ".join(f"p{p}={np.percentile(sv,p):.3f}" for p in pcts)
    above25 = (sv > 2.5).sum()
    above23 = (sv > 2.3).sum()
    print(f"\n=== {label} (n={n}) ===")
    print(f"  s: min={sv.min():.3f}  {line}  max={sv.max():.3f}")
    print(f"  mean={sv.mean():.3f}  std={sv.std():.3f}")
    print(f"  s > 2.5: {above25}/{n}")
    print(f"  s > 2.3: {above23}/{n}")

report("All 100 realizations",          np.ones(100, dtype=bool))
report("Close (ratio < 1.10, n=47)",    close)
report("  HMG wins (ratio < 1.00, n=31)", wins)
report("  Near-tie (1.00 <= ratio < 1.10, n=16)", neartie)
report("Losing (ratio >= 1.10, n=53)",   losing)

# Threshold scan
print("\n=== How many of 47 close draws have s above threshold? ===")
for thresh in [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6]:
    print(f"  s > {thresh:.1f}: {(s[close] > thresh).sum()}/47")
