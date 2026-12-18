"""Train one fresh policy with paired seed, independent simulator and identical batch schedule."""
from pathlib import Path
import hashlib,json,sys,time,os,torch
from rel_env import world,SEEDS,T
from rel_models import SocialJoint,SocialLocal,ENCODERS,ARMS
from mixed_eval import sha
SOURCES='rel_env rel_models rel_train mixed_env mixed_joint mixed_local coord hge'.split()
def source():
    return {k:sha(Path(__file__).parent/(k+'.py')) for k in SOURCES}
def keys(s,j):return [10000000+s*1000+2*j+i for i in range(2)]
def run(root,arm,s,condition='mix',updates=100,batch=64,device='cuda'):
    torch.manual_seed(s)
    trainer=(SocialJoint if arm in ENCODERS else SocialLocal)(arm,device)
    # Reset after model construction. Same exploration and shuffle RNG in each family.
    torch.manual_seed(s+1021)
    p=root/f'{arm}-{s}';p.mkdir(exist_ok=False,parents=True)
    meta=dict(s=s,arm=arm,condition=condition,updates=updates,batch=batch,source=source(),
              params=sum(t.numel() for t in trainer.model.parameters()),gpu=os.getenv('CUDA_VISIBLE_DEVICES'))
    print(meta['arm'],s,meta['params'],flush=True)
    start=time.perf_counter()
    with (p/'curve.jsonl').open('w') as f:
        for j in range(updates):
            codes=keys(s,j)
            waves=[world(n,batch,k,condition,device) for n,k in zip((4,8),codes)]
            result=trainer.update(waves,j/updates)
            result.update(keys=codes,j=j,elapsed=time.perf_counter()-start)
            print(json.dumps(result,allow_nan=False),file=f,flush=True)
            if j%20==0 or j==updates-1:print(result,flush=True)
    torch.save(dict(actor=trainer.model.state_dict(),critic=trainer.vf.state_dict() if arm in ARMS else None,
               optim=trainer.optim.state_dict()),p/'final.pt')
    meta['sha']=sha(p/'final.pt')
    (p/'meta.json').write_text(json.dumps(meta))
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    folder,stage,arm,s=sys.argv[1:]
    run(Path(folder),arm,int(s),'111' if stage.startswith('hard') else 'mix')
