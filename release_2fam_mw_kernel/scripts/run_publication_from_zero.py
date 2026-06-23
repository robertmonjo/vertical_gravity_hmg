"""Run the manuscript-faithful publication pipeline from source inputs.

This is the publication-default route for `release2`.

It intentionally does not use the simplified radial-template reconstruction
implemented in `step1_build_baryonic_mc100.py`.  That older path is now a
diagnostic only.  The present runner executes the canonical project scripts
that build the five-family baryonic ensemble and then fit the gravity models
with the solvers used in the manuscript.

By default the runner removes generated cache files before execution, so the
results are rebuilt rather than silently loaded from previous runs.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


RELEASE2 = Path(__file__).resolve().parents[1]
PROJECT = RELEASE2.parent
SCRIPTS = PROJECT / "scripts"
OUT = PROJECT / "outputs"
REL_OUT = RELEASE2 / "outputs"
LOG_DIR = RELEASE2 / "logs"


CANONICAL_STEPS = [
    (
        "Build five-family baryonic source curves",
        SCRIPTS / "build_multiauthor_baryonic_families.py",
    ),
    (
        "Build weighted-hybrid baryonic band",
        SCRIPTS / "build_weighted_hybrid_baryon_band.py",
    ),
    (
        "Build MC100 common-baryon model fits",
        SCRIPTS / "build_fig2c_weighted_hybrid_models.py",
    ),
    (
        "Fit HMG common-s branch on the same MC100 family",
        SCRIPTS / "fit_hmg_common_s_mc100.py",
    ),
    (
        "Fit VEG/ReG/f(R)/emergent branches",
        SCRIPTS / "make_fig2b_consolidated.py",
    ),
    (
        "Assemble Table/Fig. 2 CSV products",
        SCRIPTS / "reproduce_fig2_table2.py",
    ),
]


CACHE_FILES = [
    OUT / "fig2b_new_models_fig2_consolidated_cache.npz",
    OUT / "fig2_consolidated_hmg_common_s_mc100_curves.npz",
]


SNAPSHOT_PATTERNS = [
    "fig2c_weighted_hybrid_baryon_band.csv",
    "fig2c_weighted_hybrid_mc100_*",
    "fig2_consolidated_hmg_common_s_mc100_*",
    "fig2b_new_models_fig2_consolidated_*",
    "model_*_radial.csv",
    "model_*_vertical.csv",
    "mc100_chi2_all_models.csv",
    "fig2_observational_data.csv",
]


def _run_step(label: str, script: Path) -> None:
    if not script.exists():
        raise FileNotFoundError(script)
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"{script.stem}.log"
    err_path = LOG_DIR / f"{script.stem}.err"
    print(f"\n== {label}")
    print(f"   script: {script}")
    print(f"   log   : {log_path}")
    with log_path.open("w", encoding="utf-8") as out, err_path.open("w", encoding="utf-8") as err:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(PROJECT),
            stdout=out,
            stderr=err,
            text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Step failed ({proc.returncode}): {label}\n"
            f"See {log_path} and {err_path}"
        )


def _remove_generated_caches() -> None:
    for path in CACHE_FILES:
        if path.exists():
            print(f"Removing generated cache: {path}")
            path.unlink()


def _snapshot_outputs() -> None:
    REL_OUT.mkdir(exist_ok=True)
    copied = 0
    for pattern in SNAPSHOT_PATTERNS:
        for src in OUT.glob(pattern):
            if src.is_file():
                shutil.copy2(src, REL_OUT / src.name)
                copied += 1
    figure = PROJECT / "figures" / "fig2_consolidated.png"
    if figure.exists():
        figure_dir = RELEASE2 / "figs"
        figure_dir.mkdir(exist_ok=True)
        shutil.copy2(figure, figure_dir / "fig2_reproduced.png")
    print(f"\nCopied {copied} regenerated output files to {REL_OUT}")


def _write_manifest() -> None:
    manifest = RELEASE2 / "PUBLICATION_PIPELINE_MANIFEST.md"
    lines = [
        "# Publication pipeline manifest",
        "",
        "This file is generated/updated by `scripts/run_publication_from_zero.py`.",
        "",
        "## Canonical steps",
        "",
    ]
    for index, (label, script) in enumerate(CANONICAL_STEPS, start=1):
        lines.append(f"{index}. `{script.relative_to(PROJECT)}` — {label}")
    lines.extend(
        [
            "",
            "## Policy",
            "",
            "- Default route: regenerate from source scripts and correct solvers.",
            "- Generated caches are removed unless `--allow-cache` is passed.",
            "- The simplified radial-template release2 Step 1 is diagnostic only.",
            "- Output snapshots in `release2/outputs` are copies of regenerated",
            "  project outputs, not independent data sources.",
            "",
        ]
    )
    manifest.write_text("\n".join(lines), encoding="utf-8")
    print(f"Updated {manifest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-cache",
        action="store_true",
        help="Allow cache reuse for debugging. Not valid for a clean publication rerun.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the canonical steps without running them.",
    )
    args = parser.parse_args()

    print("Publication-faithful release2 pipeline")
    print(f"Project : {PROJECT}")
    print(f"Release2: {RELEASE2}")

    _write_manifest()
    if args.dry_run:
        for label, script in CANONICAL_STEPS:
            print(f"- {label}: {script}")
        return

    if not args.allow_cache:
        _remove_generated_caches()

    for label, script in CANONICAL_STEPS:
        _run_step(label, script)

    _snapshot_outputs()
    print("\nPublication pipeline completed.")


if __name__ == "__main__":
    main()

