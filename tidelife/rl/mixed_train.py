"""Fresh final checkpoints with equal numbers of on-environment decisions."""
from pathlib import Path
import sys,json,time,torch,hashlib
from mixed_env import tide,SEEDS,T
from mixed_local import Local,ARMS
def run(out,arm,s,device='cuda',updates=100,batch=64):
    variable=Path(out).name.startswith('parcel')
    torch.manual_seed(s)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if arm in ARMS:trainer=Local(arm,device)
    else:
        from mixed_joint import Joint
        trainer=Joint(arm,device,variable)
    p=Path(out)/f'{arm}-{s}';p.mkdir(parents=True,exist_ok=False)
    cfg=dict(variable=variable,seed=s,arm=arm,device=device,updates=updates,batch=batch,waves=T,worlds=2*batch*updates,
             params=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad))
    (p/'config.json').write_text(json.dumps(cfg))
    start=time.monotonic()
    with (p/'progress.jsonl').open('w') as f:
        for j in range(updates):
            keys=[5000000+1000*s+2*j+i for i in range(2)]
            worlds=[tide(n,batch,k,device,variable=variable) for n,k in zip((4,8),keys)]
            rec=trainer.update(worlds,j/updates)
            rec.update(update=j+1,keys=keys,elapsed=time.monotonic()-start)
            print(json.dumps(rec,allow_nan=False),file=f,flush=True)
            if (j+1)%20==0:print(rec,flush=True)
    torch.save(dict(actor=trainer.model.state_dict(),critic=trainer.vf.state_dict() if arm in ARMS else None,
                    optimizer=trainer.optim.state_dict()),p/'final.pt')
    (p/'actor.json').write_text(json.dumps({k:t.tolist() for k,t in trainer.model.state_dict().items()},allow_nan=False))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
