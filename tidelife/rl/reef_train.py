from hge import Social,OBS,K
"""Shared decentralized actors, per-tick Monte Carlo returns and four JS environment workers."""
import pathlib as pl,json,argparse,time,tempfile,subprocess
import torch, numpy as np
from torch import nn
from torch.distributions import Categorical
root=pl.Path(__file__).resolve().parents[1]
specs=((8,8,6,36),(9,12,3,0),(10,12,2,0),(16,16,2,0))
class Head(nn.Module):
    def __init__(self,k):
        super().__init__()
        i,h,o,m=specs[k]
        self.i,self.m=i,m
        self.actor=nn.Sequential(nn.Linear(i,h),nn.Tanh(),nn.Linear(h,o))
        with torch.no_grad():
            self.actor[2].weight.mul_(.13)
            self.actor[2].bias.zero_()
    def forward(self,x):
        w=self.actor(x[:,:self.i])
        if self.m:
            w=(w[:,None,:]*x[:,self.i:self.i+self.m].reshape(-1,6,6)).sum(-1)
        return w
    def export(self):
        a,_,b=self.actor
        def flat(x):return (x.T if x.ndim>1 else x).detach().contiguous().reshape(-1).cpu().tolist()
        return dict(w=flat(a.weight),b=flat(a.bias),v=flat(b.weight),d=flat(b.bias))
def update_social(rows,step,steps,central,individual,actor,critic,adam,device,a2c=False):
    # Include every same-clan candidate in the group objective, even if it was not selected.
    ret=rows[:,0] if individual else rows[:,0]+rows[:,1]
    x=rows[:,4:4+OBS+central*8]
    label=rows[:,4+OBS+8:4+OBS+8+2*K].reshape(-1,K,2)
    acts=rows[:,2].long();old=rows[:,3]
    def f(inp):
        logits,b,h=actor(inp)
        dist=Categorical(logits=logits)
        vq=critic(torch.cat((inp,h),-1) if actor.hge else inp)
        return dist,b,vq
    with torch.no_grad():
        dist,_,vq=f(x)
        err=(dist.log_prob(acts)-old).abs().max().item()
        if not err<.0002:raise ValueError(('social implementation mismatch',err))
        adv=ret-vq[:,0]
        adv=(adv-adv.mean())/(adv.std()+1e-6)
    beta=.25*max(.16,1-.84*step/(steps*.6))
    for epoch in range(1 if a2c else 4):
        for ids in torch.randperm(len(x),device=device).chunk(1 if a2c else 4):
            obs=x[ids];dist,b,vq=f(obs)
            lp=dist.log_prob(acts[ids]);ratio=(lp-old[ids]).exp()
            pg=(lp*adv[ids] if a2c else torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids])).mean()
            val=(vq[:,0]-ret[ids]).square().mean()
            ent=dist.entropy().mean()
            loss=.5*val-pg-.008*ent
            if actor.hge:
                valid=obs[:,OBS-K:OBS]
                l=nn.functional.binary_cross_entropy_with_logits(b,label[ids],reduction='none')
                aux=(l.mean(-1)*valid).sum()/valid.sum()
                aq=vq[:,1:]
                q=vq[:,0]+aq.gather(1,acts[ids,None]).flatten()-(dist.probs.detach()*aq).sum(1)
                loss=loss+beta*aux+.12*(q-ret[ids]).square().mean()
            adam.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),.5);nn.utils.clip_grad_norm_(critic.parameters(),.5)
            adam.step()
    if not torch.isfinite(loss):raise ValueError('invalid loss')
    return dict(n=len(x),err=err,entropy=ent.item(),valueLoss=val.item(),ret=ret.mean().item(),
                belief=aux.item() if actor.hge else None)
def run(opt):
    torch.set_num_threads(1)
    torch.manual_seed(opt.seed);device=opt.device
    torch.backends.cuda.matmul.allow_tf32=False
    central=not opt.arm.startswith(('ippo','a2c'))
    individual=opt.arm.endswith('Self')
    actors=nn.ModuleList(Head(i) for i in range(3)).to(device)
    critics=nn.ModuleList(nn.Sequential(nn.Linear(i+m+8*central,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,1))
                          for i,_,_,m in specs[:3]).to(device)
    social=Social(opt.arm).to(device)
    sv=nn.Sequential(nn.Linear(OBS+central*8+16*social.hge,64),nn.LayerNorm(64),nn.SiLU(),
        nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1+(K+1)*social.hge)).to(device)
    params=nn.ModuleList([actors,critics,social,sv])
    adam=torch.optim.Adam(params.parameters(),lr=.006,eps=1e-5)
    export=lambda:[a.export() for a in actors]+[None,social.export()]
    a2c=opt.arm.startswith('a2c')
    start=time.monotonic()
    path=pl.Path(opt.out)/(opt.arm+'-'+str(opt.seed))
    path.mkdir(parents=True,exist_ok=False)
    (path/'config.json').write_text(json.dumps(vars(opt)))
    (path/'init.json').write_text(json.dumps(export()))
    envs=[subprocess.Popen(['node',str(root/'rl/reef_roll.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
          for _ in range(4)]
    scratch=tempfile.TemporaryDirectory(dir='/dev/shm' if pl.Path('/dev/shm').exists() else None)
    try:
        for update in range(opt.updates):
            t=time.monotonic();model=export()
            files=[pl.Path(scratch.name)/str(j) for j in range(4)]
            worlds=[]
            for j,(e,climate) in enumerate(zip(envs,['clear','murky','famine','dark'])):
                s=100000+opt.seed*1000+4*update+j
                worlds.append(s)
                e.stdin.write(json.dumps(dict(model=model,seed=s,climate=climate,ticks=opt.ticks,players=4 if (j+update)%2==0 else 8,file=str(files[j])))+'\n')
                e.stdin.flush()
            reports=[];batches=[[] for _ in range(4)]
            for j,e in enumerate(envs):
                info=json.loads(e.stdout.readline());reports.append(info)
                arr=np.fromfile(files[j],dtype='float32');files[j].unlink();ptr=0
                for k,n in enumerate(info['sizes']):
                    width=OBS+12+3*K if k==3 else specs[k][0]+specs[k][3]+12
                    batches[k].append(arr[ptr:ptr+n*width].reshape(n,width));ptr+=n*width
                assert ptr==len(arr)
            t1=time.monotonic();logs=[]
            lr=(.027 if a2c else .006)*(1-.8*update/opt.updates)
            for group in adam.param_groups:group['lr']=lr
            for k,data in enumerate(batches):
                rows=torch.tensor(np.concatenate(data),device=device)
                if k==3:
                    logs.append(update_social(rows,update,opt.updates,central,individual,social,sv,adam,device,a2c))
                    continue
                target=rows[:,0]
                x=rows[:,4:] if central else rows[:,4:-8]
                actions=rows[:,2].long();old=rows[:,3]
                actor,critic=actors[k],critics[k]
                with torch.no_grad():
                    check=Categorical(logits=actor(x)).log_prob(actions)
                    err=(old-check).abs().max().item()
                    if not err<.0002:raise ValueError(('log probability mismatch',k,err))
                    adv=target-critic(x).flatten()
                    adv=(adv-adv.mean())/(adv.std()+1e-6)
                for epoch in range(1 if a2c else 4):
                    for ids in torch.randperm(len(x),device=device).chunk(1 if a2c else 4):
                        inp=x[ids];dist=Categorical(logits=actor(inp))
                        lp=dist.log_prob(actions[ids]);ratio=(lp-old[ids]).exp()
                        pg=(lp*adv[ids] if a2c else torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids])).mean()
                        val=(critic(inp).flatten()-target[ids]).square().mean()
                        ent=dist.entropy().mean()
                        loss=.5*val-pg-.008*ent
                        adam.zero_grad(set_to_none=True);loss.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(),.5)
                        nn.utils.clip_grad_norm_(critic.parameters(),.5)
                        adam.step()
                if not torch.isfinite(loss):raise ValueError('invalid loss')
                logs.append(dict(n=len(x),err=err,entropy=ent.item(),valueLoss=val.item(),ret=target.mean().item()))
            rec=dict(hist=[a['hist'] for a in reports],mates=[a['mates'] for a in reports],update=update+1,seeds=worlds,lr=lr,heads=logs,counts=[a['end']['alive'] for a in reports],
                     life=[a['end']['rmst'] for a in reports],roll=t1-t,elapsed=time.monotonic()-start)
            print(json.dumps(rec),flush=True)
            with (path/'progress.jsonl').open('a') as log:log.write(json.dumps(rec)+'\n')
            if update+1==opt.updates or (update+1)%10==0:
                (path/('actor-%03d.json'%(update+1))).write_text(json.dumps(export(),allow_nan=False))
        torch.save(dict(social=social.state_dict(),sv=sv.state_dict(),actors=actors.state_dict(),critics=critics.state_dict(),adam=adam.state_dict()),path/'final.pt')
        (path/'actor.json').write_text(json.dumps(export(),allow_nan=False))
    finally:
        for e in envs:e.stdin.close()
        for e in envs:e.wait()
        scratch.cleanup()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=103)
    p.add_argument('--arm',choices=['ippo','a2c','a2cSelf','ippoSelf','mappo','ptr','hge','mappoSelf','hgeSelf'],default='hge')
    p.add_argument('--updates',type=int,default=36);p.add_argument('--ticks',type=int,default=240)
    p.add_argument('--device',default='cuda');p.add_argument('--out',default='runs/rl')
    run(p.parse_args())
