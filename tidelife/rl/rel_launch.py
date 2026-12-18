"""One process per available sa1 card, grouped by training seed."""
import os,sys,json,subprocess as sp,concurrent.futures,queue,itertools,time
from pathlib import Path
from mixed_env import SEEDS

def cards():
    info=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    allowed=os.getenv('CUDA_VISIBLE_DEVICES')
    return [(i,g,int(m),int(u)) for i,g,m,u in (x.split(', ') for x in info.strip().splitlines()) if allowed is None or any(x in allowed.split(',') for x in (i,g))]

def run(root,stage,arms):
    devices=cards()
    active=[g for i,g,m,u in devices if m<200 and u<5]
    assert active
    task=stage.split('-')[0]
    entry={'train':'train','hard':'train','eval':'eval','direct':'direct','check':'check','probe':'probe'}[task]
    folder=Path(root)/stage;folder.mkdir(parents=True,exist_ok=False)
    (folder/'devices.json').write_text(json.dumps(devices))
    jobs=queue.Queue()
    for a,s in itertools.product(arms,SEEDS):jobs.put((a,s))
    def worker(gpu):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        while True:
            try:arm,s=jobs.get_nowait()
            except queue.Empty:return
            assert any(g==gpu and m<200 for i,g,m,u in cards())
            print('start',gpu,arm,s,time.time(),flush=True)
            with (folder/f'{arm}-{s}.log').open('w') as out:
                sp.run(['python3','-uB',f'rl/rel_{entry}.py',root,stage,arm,str(s)],stdout=out,stderr=sp.STDOUT,env=env,check=True)
            print('done',gpu,arm,s,time.time(),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(active)) as pool:
        list(pool.map(worker,active))
    print('all finished',flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])
