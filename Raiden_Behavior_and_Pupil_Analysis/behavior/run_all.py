"""Run the released behavioral analyses from only the files in the ZIP."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parent
STEPS=[
    ('','python','analyze_behavior.py'),
    ('','R','verify_behavior.R'),
    ('','python','rerun_rt_v3.py'),
    ('','R','verify_rt_v3.R'),
    ('','python','extreme_trial_audit/audit.py'),
    ('matched_baseline_accuracy','R','run.R'),
    ('matched_baseline_accuracy','R','compare_baseline_effects.R'),
    ('recognition_dprime','python','run_dprime.py'),
    ('recognition_dprime','R','verify_dprime.R'),
    ('recognition_dprime/subset_sensitivity','R','run.R'),
    ('recognition_dprime/sparse_condition_sensitivity','R','run.R'),
]

def main():
    rscript=shutil.which('Rscript')
    if not rscript: sys.exit('Install R and make Rscript available on PATH.')
    if (ROOT/'results_v2').exists() or (ROOT/'results_v3').exists():
        sys.exit('Output folders already exist. Run from a fresh ZIP extraction.')
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    for sub,language,script in STEPS:
        p=subprocess.run([sys.executable if language=='python' else rscript,script],cwd=ROOT/sub,env=env,capture_output=True,text=True)
        if p.returncode: sys.exit(f'{Path(sub)/script} failed:\n{p.stdout}\n{p.stderr}')
        print(f'PASS {Path(sub)/script}',flush=True)
    files=sorted((ROOT/'reference').rglob('*.csv'))
    for ref in files:
        rel=ref.relative_to(ROOT/'reference')
        expected=pd.read_csv(ref)
        got=pd.read_csv(ROOT/rel)[list(expected)]
        pd.testing.assert_frame_equal(got,expected,check_exact=False,atol=1e-8,rtol=1e-8,obj=str(rel))
    print(f'PASS: {len(STEPS)} scripts ran and {len(files)} result tables matched the references.')

if __name__=='__main__': main()
