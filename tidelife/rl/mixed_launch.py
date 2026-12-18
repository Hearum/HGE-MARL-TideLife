"""Schedule independent processes on idle sa1 cards. Every stage gets a fresh log."""
import os,subprocess as sp,sys,time,pathlib,itertools,concurrent.futures,json,queue
from pathlib import Path
out,stage=sys.argv[1:3]
arm_list=sys.argv[3:]
seeds=[103,211,307,419,523,631,743,857]
def gpus():
    cmd=['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    return [s.split(', ') for s in sp.check_output(cmd,text=True).strip().splitlines()]
devices=gpus()
ids=[i for i,m,u in devices if int(m)<200 and int(u)<5]
if not ids:raise RuntimeError('no free cards')
base=Path(out)
base.mkdir(exist_ok=True,parents=True)
log=base/stage
log.mkdir(exist_ok=False)
(log/'devices.json').write_text(json.dumps(devices))
jobs=queue.Queue()
train=stage.startswith('train')
for a,s in itertools.product(arm_list,seeds):
    jobs.put((a,s))
def worker(gpu):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    while True:
        try:arm,seed=jobs.get_nowait()
        except queue.Empty:return
        name=f'{arm}-{seed}'
        if not any(j==gpu and int(m)<200 for j,m,u in gpus()):raise RuntimeError('busy')
        print('start',gpu,name,time.time(),flush=True)
        cmd=['rl/mixed_train.py',out,arm,str(seed)] if train else ['rl/mixed_eval.py',out,stage,arm,str(seed)]
        if stage.startswith('verify'):cmd[0]='rl/mixed_verify.py'
        if stage.startswith('direct'):cmd[0]='rl/mixed_direct.py'
        if stage.startswith('example'):cmd[0]='rl/mixed_example.py'
        with (log/(name+'.log')).open('w') as f:
            sp.run(['python3','-B',*cmd],env=env,stdout=f,stderr=sp.STDOUT,check=True)
        print('done',gpu,name,time.time(),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:list(pool.map(worker,ids))
print('all-finished',flush=True)
