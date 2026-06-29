from __future__ import annotations
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
OUT = ROOT / 'outputs'
PY = sys.executable
MODELS = ['qumond_simple', 'qumond_standard', 'qumond_mls']
NBARS = [1, 2, 3, 4]
MAX_WORKERS = 4

def model_done(outdir: Path, model: str) -> bool:
    return (outdir / f'model_{model}_radial.csv').exists() and (outdir / f'model_{model}_vertical.csv').exists()

def launch(nbar: int, model: str):
    outdir = OUT / f'nbar{nbar}'
    outdir.mkdir(parents=True, exist_ok=True)
    band = ROOT / 'data' / f'baryon_band_nbar{nbar}.csv'
    log = outdir / f'run_step2_{model}.log'
    err = outdir / f'run_step2_{model}.err'
    fh = log.open('w', encoding='utf-8', buffering=1)
    eh = err.open('w', encoding='utf-8', buffering=1)
    cmd = [PY, str(SCRIPTS/'step2_fit_all_models.py'), '--full', '--outdir', str(outdir), '--baryon-band', str(band), '--models', model]
    fh.write('$ ' + ' '.join(cmd) + '\n')
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=eh)
    return proc, fh, eh, nbar, model, log, err

jobs = [(n, m) for n in NBARS for m in MODELS]
running = []
completed = []
failed = []
while jobs or running:
    while jobs and len(running) < MAX_WORKERS:
        nbar, model = jobs.pop(0)
        outdir = OUT / f'nbar{nbar}'
        if model_done(outdir, model):
            print(f'SKIP existing nbar={nbar} {model}', flush=True)
            completed.append((nbar, model))
            continue
        item = launch(nbar, model)
        running.append(item)
        print(f'LAUNCHED nbar={nbar} {model} pid={item[0].pid}', flush=True)
    time.sleep(20)
    still = []
    for proc, fh, eh, nbar, model, log, err in running:
        rc = proc.poll()
        if rc is None:
            still.append((proc, fh, eh, nbar, model, log, err))
        else:
            fh.close(); eh.close()
            if rc == 0:
                print(f'DONE nbar={nbar} {model}', flush=True)
                completed.append((nbar, model))
            else:
                print(f'FAILED nbar={nbar} {model} rc={rc} log={log} err={err}', flush=True)
                failed.append((nbar, model, rc))
    running = still
if failed:
    raise SystemExit(f'FAILED TASKS: {failed}')
print('QUMOND_ALL_DONE', flush=True)
# Rebuild summaries/figures for every nbar now that QUMOND exists.
for nbar in NBARS:
    outdir = OUT / f'nbar{nbar}'
    log = outdir / 'run_step3_after_qumond.log'
    with log.open('w', encoding='utf-8', buffering=1) as fh:
        cmd = [PY, str(SCRIPTS/'step3_reproduce_fig2_table2.py'), '--output-dir', str(outdir), '--no-figure']
        fh.write('$ ' + ' '.join(cmd) + '\n')
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc:
            raise SystemExit(f'step3 failed nbar={nbar}; see {log}')
        print(f'STEP3_DONE nbar={nbar}', flush=True)
print('QUMOND_SUMMARIES_DONE', flush=True)
