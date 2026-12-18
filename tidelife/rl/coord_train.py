"""Train candidate policies using the original food simulator, returns and PPO budget."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from hge import Social,OBS,K
from shoal import episode,T
from coord import MatchPolicy
def train(out,arm,seed,updates=80,batch=64,device='cuda'):
    start=time.monotonic()
    torch.manual_seed(seed)
    mode,backbone=arm.split('_')
    if mode not in ('plain','learn','energy','prior','predict') or backbone not in ('hge','ptr','ippo','mappo'):
        raise ValueError(arm)
    core=Social(backbone).to(device)
    central=backbone!='ippo'
    vf=nn.Sequential(nn.Linear(OBS+16*central+16*core.hge,64),nn.LayerNorm(64),nn.SiLU(),
                     nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1+8*core.hge)).to(device)
    model=MatchPolicy(core,mode).to(device)
    def calc(x,c):
        z,bl,f=model(x)
        feats=[x]+([c] if central else [])+([f] if core.hge else [])
        return z.log_softmax(-1),bl,vf(torch.cat(feats,1))
    optim=torch.optim.Adam([*model.parameters(),*vf.parameters()],lr=.003,eps=1e-5)
    root=Path(out)/f'{arm}-{seed}'
    root.mkdir(parents=True,exist_ok=False)
    initial=hashlib.sha256(json.dumps(core.export()).encode()).hexdigest()
    cfg=dict(arm=arm,seed=seed,updates=updates,batch=batch,ticks=T,device=device,coreInit=initial,
             params=sum(p.numel() for p in model.parameters()))
    (root/'config.json').write_text(json.dumps(cfg))
    for j in range(updates):
        batches=[episode(model,n,batch,1000000+seed*1000+2*j+i,device,True) for i,n in enumerate((4,8))]
        x,c,l,a,old,ret=[torch.cat(v) for v in zip(*batches)]
        with torch.no_grad():
            log0,_,v0=calc(x,c)
            pred=v0[:,0]
            err=(log0.gather(1,a[:,None]).flatten()-old).abs().max().item()
            if not err < .0002:raise ValueError(('rollout probability mismatch',arm,seed,j,err))
            adv=ret-pred
            adv=(adv-adv.mean())/(adv.std()+1e-6)
        for g in optim.param_groups:g['lr']=.003*(1-.85*j/updates)
        for epoch in range(4):
            for ib,r in enumerate(torch.randperm(len(x),device=device).chunk(4)):
                logp,bl,vq=calc(x[r],c[r])
                pi=logp.exp()
                lp=logp.gather(1,a[r,None]).flatten()

                ratio=(lp-old[r]).exp()
                obj=torch.minimum(adv[r]*ratio,adv[r]*ratio.clamp(.8,1.2)).mean()
                vl=(vq[:,0]-ret[r]).square().mean()
                ent=-(pi*logp).sum(1).mean()
                loss=.1*vl-obj-.008*ent
                if core.hge:
                    mask=x[r,-K:]
                    aux=(mask*bce(bl,l[r],reduction='none').mean(-1)).sum()/mask.sum()
                    aq=vq[:,1:]
                    q=vq[:,0]+aq.gather(1,a[r,None]).flatten()-(pi.detach()*aq).sum(1)
                    loss=loss+.025*(q-ret[r]).square().mean()+max(.04,.25-.35*j/updates)*aux
                if mode=='predict':loss=loss+.25*model.priority_loss(x[r],l[r])
                optim.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),.5);nn.utils.clip_grad_norm_(vf.parameters(),.5)
                optim.step()
        if not torch.isfinite(loss):raise ValueError('loss not finite')
        row=dict(update=j+1,events=len(x),ret=ret.mean().item(),entropy=ent.item(),lpError=err,
                 elapsed=time.monotonic()-start)
        with (root/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (j+1)%10==0:print(arm,seed,row,flush=True)
    torch.save(dict(actor=model.state_dict(),critic=vf.state_dict(),adam=optim.state_dict()),root/'final.pt')
    (root/'actor.json').write_text(json.dumps({k:v.tolist() for k,v in model.state_dict().items()},allow_nan=False))
    if mode=='plain':(root/'plain.json').write_text(json.dumps(core.export(),allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('arm');p.add_argument('seed',type=int)
    p.add_argument('--updates',type=int,default=80)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    train(**vars(p.parse_args()))
