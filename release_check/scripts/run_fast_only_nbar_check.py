from __future__ import annotations
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
OUT = ROOT / 'outputs'
PY = sys.executable
NBARS = [1,2,3,4]

def run(cmd, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8', buffering=1) as fh:
        fh.write('$ ' + ' '.join(map(str, cmd)) + '\n')
        fh.flush()
        proc = subprocess.run([PY] + [str(x) for x in cmd], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise SystemExit(f'FAILED rc={proc.returncode}: {log_path}')

for nbar in NBARS:
    outdir = OUT / f'nbar{nbar}'
    outdir.mkdir(parents=True, exist_ok=True)
    band = ROOT / 'data' / f'baryon_band_nbar{nbar}.csv'
    print(f'=== nbar={nbar}: rebuild baryon band ===', flush=True)
    run([SCRIPTS/'rebuild_baryon_band.py', '--nbar', nbar, '--outfile', band], outdir/'run_rebuild.log')
    print(f'=== nbar={nbar}: step1 MC100 baryons ===', flush=True)
    run([SCRIPTS/'step1_build_baryonic_mc100.py', '--full', '--outdir', outdir, '--baryon-band', band], outdir/'run_step1.log')
    print(f'=== nbar={nbar}: step2 FAST models only ===', flush=True)
    run([
        SCRIPTS/'step2_fit_all_models.py', '--full', '--outdir', outdir,
        '--models',
        'baryonic,veg_fixed,veg_free,hmg_k1,cdm_nfw,cdm_einasto,fr_screened,refracted_gravity',
    ], outdir/'run_step2_fast.log')
    print(f'=== nbar={nbar}: step3 summary ===', flush=True)
    run([SCRIPTS/'step3_reproduce_fig2_table2.py', '--output-dir', outdir, '--no-figure'], outdir/'run_step3.log')
    print(f'=== nbar={nbar}: done ===', flush=True)
print('ALL_FAST_DONE', flush=True)
