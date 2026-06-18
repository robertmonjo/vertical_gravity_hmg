"""Script 4 of 4 — HMG competitive-realization analysis.

Reads the chi2 summary produced by Script 3 (mc100_chi2_all_models.csv)
and the per-draw HMG fitting detail (fig2c_hmg_common_s_mc100_detail.csv)
to characterize the 100 qcopula realizations in terms of the HMG/Einasto
chi2_nu ratio and the fitted anisotropy parameter s.

Outputs:
  outputs/hmg_competitive_analysis.csv
      Columns: draw_id, s_hmg, chi2_nu_einasto, chi2_nu_hmg_k1,
               ratio_hmg_einasto, winner, close_10pct

  Terminal: percentile table, s-distribution for close realizations.

Definition of 'close': ratio_hmg_einasto < 1.10 (HMG within 10% of CDM Einasto).
"""

from __future__ import annotations
import csv, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "outputs"


def _pct_str(arr: np.ndarray, pcts=(5, 16, 50, 84, 95)) -> str:
    return "  ".join(f"p{p}={np.percentile(arr, p):.3f}" for p in pcts)


def main() -> None:
    print("Script 4 — HMG competitive-realization analysis")

    # ── load chi2 summary ──
    chi2_path = OUT / "mc100_chi2_all_models.csv"
    if not chi2_path.exists():
        raise FileNotFoundError(
            f"{chi2_path.name} not found. Run reproduce_fig2_table2.py first.")

    ein_chi2: dict[int, float] = {}
    hmg_chi2: dict[int, float] = {}
    with open(chi2_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            did = int(row["draw_id"])
            key = row["model_key"]
            nu  = float(row["chi2_nu"])
            if key == "cdm_einasto":
                ein_chi2[did] = nu
            elif key == "hmg_k1":
                hmg_chi2[did] = nu

    n_draws = len(ein_chi2)
    if not ein_chi2 or not hmg_chi2:
        raise ValueError("cdm_einasto or hmg_k1 not found in chi2 summary.")

    # ── load fitted s per draw ──
    s_detail_path = OUT / "fig2c_hmg_common_s_mc100_detail.csv"
    s_map: dict[int, float] = {}
    if s_detail_path.exists():
        with open(s_detail_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                # scenario = "fig2b_NN" -> draw_id = int(NN)
                try:
                    did = int(row["scenario"].split("_")[-1])
                    s_map[did] = float(row["s"])
                except (KeyError, ValueError):
                    pass

    # ── compute ratio and classify ──
    draw_ids = sorted(ein_chi2.keys())
    ratio = np.array([hmg_chi2[d] / ein_chi2[d] for d in draw_ids])
    s_arr = np.array([s_map.get(d, float("nan")) for d in draw_ids])
    winner = ["HMG" if r < 1.0 else "CDM Einasto" for r in ratio]
    close = ratio < 1.10

    # ── write output CSV ──
    out_path = OUT / "hmg_competitive_analysis.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["draw_id", "draw_label", "s_hmg",
                    "chi2_nu_cdm_einasto", "chi2_nu_hmg_k1",
                    "ratio_hmg_einasto", "winner", "close_10pct"])
        for i, d in enumerate(draw_ids):
            w.writerow([
                d, f"b{d}",
                f"{s_arr[i]:.4f}" if not np.isnan(s_arr[i]) else "",
                f"{ein_chi2[d]:.4f}",
                f"{hmg_chi2[d]:.4f}",
                f"{ratio[i]:.4f}",
                winner[i],
                "yes" if close[i] else "no",
            ])
    print(f"Written: {out_path.name}  ({n_draws} rows)")

    # ── report ──
    n_close = int(close.sum())
    n_win   = int((ratio < 1.0).sum())
    print(f"\nRealizations where HMG wins (ratio < 1.00): {n_win}/{n_draws}")
    print(f"Realizations close (ratio < 1.10)         : {n_close}/{n_draws}")
    print(f"Realizations HMG >= 2x worse (ratio > 2.0): {int((ratio > 2.0).sum())}/{n_draws}")

    def _report(label: str, mask: np.ndarray) -> None:
        sv  = s_arr[mask]
        rv  = ratio[mask]
        n   = mask.sum()
        print(f"\n--- {label} (n={n}) ---")
        print(f"  s    : {_pct_str(sv)}")
        print(f"  ratio: {_pct_str(rv)}")
        print(f"  s > 2.5: {(sv > 2.5).sum()}/{n}")
        print(f"  s > 2.3: {(sv > 2.3).sum()}/{n}")

    all_mask   = np.ones(n_draws, dtype=bool)
    win_mask   = ratio < 1.00
    close_mask = close
    lose_mask  = ~close

    _report("All realizations",          all_mask)
    _report("Close (ratio < 1.10)",      close_mask)
    _report("  HMG wins (ratio < 1.00)", win_mask)
    _report("  Near-tie (1.00-1.10)",    close_mask & ~win_mask)
    _report("Losing (ratio >= 1.10)",    lose_mask)

    print("\n--- s threshold scan for 'close' realizations ---")
    for thresh in [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6]:
        print(f"  s > {thresh:.1f}: {(s_arr[close] > thresh).sum()}/{n_close}")


if __name__ == "__main__":
    main()
