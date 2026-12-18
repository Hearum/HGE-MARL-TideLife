import os,subprocess as sp,sys,time,pathlib,itertools,concurrent.futures
out=pathlib.Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=False)
def gpus():
    cmd=['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    return [s.split(', ') for s in sp.check_output(cmd,text=True).strip().splitlines()]
dev=gpus()
(out/'devices.csv').write_text('\n'.join(','.join(s) for s in dev))
ids=[i for i,m,u in dev if int(m)<200 and int(u)<5]
if not ids:raise RuntimeError('no available GPU')
arms=['a2c','a2cSelf','ippoSelf'] if '--extra' in sys.argv else ['hge','mappo','ptr','ippo','hgeSelf','mappoSelf']
jobs=list(itertools.product([103,211,307,419],arms))
def worker(i):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids[i],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for seed,arm in jobs[i::len(ids)]:
        name=arm+'-'+str(seed)
        if not any(j==ids[i] and int(m)<200 for j,m,u in gpus()):raise RuntimeError('busy')
        print('start',ids[i],name,time.time(),flush=True)
        with (out/(name+'.log')).open('w') as f:
            sp.run(['python3','-B','rl/reef_train.py','--arm',arm,'--seed',str(seed),'--out',str(out)],env=env,stdout=f,stderr=sp.STDOUT,check=True)
        print('done',name,time.time(),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
    list(pool.map(worker,range(len(ids))))
print('all-finished')
