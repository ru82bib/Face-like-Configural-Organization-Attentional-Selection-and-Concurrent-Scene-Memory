"""Run the bundled analyses; optionally regenerate pupil features from authorized HDF inputs."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import pandas as pd

HERE=Path(__file__).resolve().parent
PUPIL=HERE/'pupil'
KEYS={'model_results_python.csv':['mask','clustering','term','family'],
      'model_results_R.csv':['mask','clustering','term','family'],
      'condition_support_python.csv':['cell'],'condition_support_R.csv':['cell'],
      'model_diagnostics.csv':['mask','interaction']}

def run(cmd,env):
    p=subprocess.run(cmd,cwd=HERE,env=env,capture_output=True,text=True)
    if p.returncode: sys.exit(f'{Path(cmd[1]).name} failed:\n{p.stdout}\n{p.stderr}')
    return p.stdout

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--project-root',type=Path,help='Optional authorized project root for raw pupil re-extraction')
    a.add_argument('--output',type=Path,help='New output directory (required for raw mode)')
    args=a.parse_args(); r=shutil.which('Rscript')
    if not r: a.error('Install R and make Rscript available on PATH')
    for pkg in ('jsonlite','digest'):
        run([r,'-e',f'if(!requireNamespace("{pkg}",quietly=TRUE)) stop("Install R package {pkg}")'],os.environ)
    root=args.project_root.resolve() if args.project_root else None
    if root and not args.output: a.error('--project-root requires a new --output directory on approved storage')
    out=args.output.resolve() if args.output else HERE/'rerun'
    if out.exists(): a.error('Output directory already exists; choose a fresh path')
    if root and (out.is_relative_to(HERE) or not out.is_relative_to(root/'results')):
        a.error('Put raw-mode output under the authorized project results folder, outside the released bundle')
    out.mkdir(parents=True,mode=0o700)
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    # The behavior runner writes into its own analysis directory. Copy it so release inputs stay unchanged.
    b=out/'behavior'; shutil.copytree(HERE/'behavior',b)
    print(run([sys.executable,str(b/'run_all.py')],env),end='',flush=True)
    modeldir=out/'pupil'
    if root:
        f=out/'reextracted_features'
        print(run([sys.executable,str(PUPIL/'extract_pupil.py'),str(root),str(f)],env),end='',flush=True)
        bd=root/'results/raiden_behavior_20261201/results_v2'
    else:
        f=PUPIL/'data'; bd=HERE/'behavior/data'
    argv=[str(bd),str(f),str(modeldir)]
    run([sys.executable,str(PUPIL/'analyze_pupil.py'),*argv],env)
    run([r,str(PUPIL/'analyze_pupil.R'),*argv],env)
    for name,key in KEYS.items():
        expected=pd.read_csv(PUPIL/'reference'/name).sort_values(key).reset_index(drop=True)
        values=pd.read_csv(modeldir/name).sort_values(key).reset_index(drop=True)
        pd.testing.assert_frame_equal(values[expected.columns],expected,check_exact=False,atol=2e-6,rtol=1e-8,obj=name)
    print(f'PASS: both pupil model implementations ran; {len(KEYS)} pupil tables matched.',flush=True)

if __name__=='__main__': main()
