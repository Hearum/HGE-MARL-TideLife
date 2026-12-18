import os,subprocess as sp,sys,time,pathlib,itertools,concurrent.futures
out=pathlib.Path(sys.argv[1])
extra='--a2c' in sys.argv
diag='--diagnostic' in sys.argv
confirm='--confirm' in sys.argv
if confirm and diag:raise ValueError('separate experiments')
if not diag:out.mkdir(parents=True,exist_ok=False)
def gpus():
    cmd=['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    return [s.split(', ') for s in sp.check_output(cmd,text=True).strip().splitlines()]
dev=gpus()
(out/('extra-devices.csv' if diag else 'devices.csv')).write_text('\n'.join(','.join(s) for s in dev))
ids=[i for i,m,u in dev if int(m)<200 and int(u)<5]
if not ids:raise RuntimeError('no available GPU')
jobs=list(itertools.product([523,631,743,857] if confirm else [103,211,307,419],['hge','mappo','ptr','ippo']))
if extra:jobs=[(s,'a2c') for s in [103,211,307,419,523,631,743,857]]
def worker(i):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids[i],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for seed,arm in jobs[i::len(ids)]:
        name=arm+'-'+str(seed)+('-extra' if diag else '')
        if not any(j==ids[i] and int(m)<200 for j,m,u in gpus()):raise RuntimeError('busy')
        print('start',ids[i],name,time.time(),flush=True)
        with (out/(name+'.log')).open('w') as f:
            script=['rl/shoal_a2c.py'] if extra else ['rl/shoal.py','--arm',arm,*sys.argv[2:]]
            sp.run(['python3','-B',*script,'--seed',str(seed),'--out',str(out)],env=env,stdout=f,stderr=sp.STDOUT,check=True)
        print('done',name,time.time(),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
    list(pool.map(worker,range(len(ids))))
if diag or confirm or extra:
    print('all-finished');sys.exit(0)
jobs=[(0,k) for k in ('hge','mappo','ptr','ippo','rules')]
with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
    list(pool.map(worker,range(min(len(ids),len(jobs)))))
print('all-finished')
