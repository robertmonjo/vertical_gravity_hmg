"""Orchestrate release_final2: clean + step1 + step2 for all baryonic configs.

Usage
-----
  # Re-run everything (clean + Poisson step1 + fast step2):
  python scripts/run_all.py --clean --approx --no-stvg

  # Only specific configs:
  python scripts/run_all.py --clean --approx --no-stvg --configs lian_wang de_salas

  # Full QUMOND solver (slow, ~6h per config):
  python scripts/run_all.py --clean

  # Skip clean (resume if step1/step2 partially done):
  python scripts/run_all.py --approx --no-stvg

  # Only step1 (Poisson baryonic CSVs):
  python scripts/run_all.py --clean --step1-only
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

CONFIGS = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
CONFIGS_NEED_STEP1 = ["lian_wang", "de_salas", "mcmillan"]
CONFIG_BAND_CSV: dict[str, str] = {}  # overrides for band CSV filename (unused currently)


def run(cmd: list[str], cwd: Path = ROOT) -> int:
    print(f"\n  $ {' '.join(str(c) for c in cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=str(cwd))
    return result.returncode


def clean_config(cfg: str) -> None:
    out_dir = ROOT / "outputs" / cfg
    if not out_dir.exists():
        return
    csv_files = list(out_dir.glob("*.csv"))
    if csv_files:
        print(f"  [{cfg}] Deleting {len(csv_files)} stale CSV files...", flush=True)
        for f in csv_files:
            f.unlink()
    else:
        print(f"  [{cfg}] No CSVs to delete.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=None,
                        help="Which configs to process (default: lian_wang de_salas mcmillan)")
    parser.add_argument("--clean", action="store_true",
                        help="Delete existing CSV outputs before re-running")
    parser.add_argument("--step1-only", action="store_true",
                        help="Run only step1 (skip step2)")
    parser.add_argument("--no-stvg", action="store_true",
                        help="Skip STVG in step2")
    parser.add_argument("--approx", action="store_true",
                        help="QUMOND algebraic proxy instead of full 3D solver")
    args = parser.parse_args()

    # Default: only the three configs that need re-running (not mcgaugh_imig)
    configs = args.configs or CONFIGS_NEED_STEP1

    py = sys.executable

    # ── Step 0: Ensure baryon band CSVs exist ─────────────────────────────────
    bands_ok = all(
        (ROOT / "data" / f"baryon_band_{c}.csv").exists()
        for c in configs
    )
    if not bands_ok:
        print("Building individual baryon band CSVs...")
        rc = run([py, str(SCRIPTS / "make_individual_baryon_bands.py")])
        if rc != 0:
            print("ERROR: make_individual_baryon_bands.py failed.")
            sys.exit(rc)

    # ── Clean stale outputs ────────────────────────────────────────────────────
    if args.clean:
        print("\n=== Cleaning stale outputs ===")
        for cfg in configs:
            clean_config(cfg)

    # ── Step 1: Build baryonic MC100 draws (Poisson solver) ───────────────────
    print("\n=== Step 1: Baryonic MC100 (Poisson solver) ===")
    for cfg in configs:
        if cfg not in CONFIGS_NEED_STEP1:
            print(f"\n[{cfg}] step1 — using pre-copied outputs from release_final nfam1")
            continue
        out_rad = ROOT / "outputs" / cfg / "mc100_baryonic_radial.csv"
        if out_rad.exists():
            print(f"\n[{cfg}] step1 — already done (mc100_baryonic_radial.csv exists)")
            continue
        print(f"\n[{cfg}] step1 — building MC100 draws with Poisson solver ...")
        rc = run([py, str(SCRIPTS / "step1_build_baryonic_mc100.py"),
                  "--config", cfg, "--full"])
        if rc != 0:
            print(f"ERROR: step1 failed for {cfg}")
            sys.exit(rc)

    if args.step1_only:
        print("\nstep1-only mode: done.")
        return

    # ── Step 2: Fit all gravity models ────────────────────────────────────────
    print("\n=== Step 2: Gravity model fits ===")
    step2_script = SCRIPTS / "step2_fit_all_models.py"
    for cfg in configs:
        out_dir  = ROOT / "outputs" / cfg
        band_csv = ROOT / "data" / CONFIG_BAND_CSV.get(cfg, f"baryon_band_{cfg}.csv")
        cmd = [
            py, str(step2_script),
            "--config", cfg,
            "--full",
            "--outdir",      str(out_dir),
            "--baryon-band", str(band_csv),
        ]
        if args.no_stvg:
            cmd.append("--no-stvg")
        if args.approx:
            cmd.append("--approx")

        print(f"\n[{cfg}] step2 — fitting all models...")
        rc = run(cmd)
        if rc != 0:
            print(f"WARNING: step2 returned non-zero for {cfg} (rc={rc})")

    print("\nrun_all.py done.")


if __name__ == "__main__":
    main()
