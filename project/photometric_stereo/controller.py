"""One GPU worker, verification -> synthetic -> wait for validated data -> real."""
import json, os, subprocess, time, traceback
from pathlib import Path
ROOT=Path('/data/comp9602_ps_20261017')
python=str(ROOT/'runtime/bin/python')
release=ROOT/'release_v2'
env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}
def status(stage,**more):
    # This live status file is generated exclusively by this controller.
    (ROOT/'controller_v2_status.json').write_text(json.dumps({'stage':stage,'pid':os.getpid(),'time':time.strftime('%Y-%m-%d %H:%M:%S'),**more},indent=2))
    print(stage,flush=True)
def run(args): subprocess.run([python,*args],cwd=release,env=env,check=True)
try:
    status('verification')
    run(['verify_scipy.py',str(ROOT/'verification_v2.json')])
    status('synthetic_running')
    run(['experiment.py','synthetic','--out',str(ROOT/'runs/synthetic_v2')])
    status('waiting_for_data')
    while not (ROOT/'data/READY.json').exists(): time.sleep(5)
    status('real_validation_then_test_running')
    run(['experiment.py','real','--data',str(ROOT/'data/pmsData'),'--out',str(ROOT/'runs/real_v2')])
    status('complete')
except Exception as e:
    status('failed',error=str(e)); traceback.print_exc(); raise
