"""Simultaneous transfer task with fixed 4/8-agent teams. No shaping for giving."""
import argparse, csv, pathlib, json, time
from hge import Social, OBS, K
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce, pad

T=24
RUNS=[103,211,307,419]
ARMS=['hge','ptr','mappo','ippo']
def weather(n,b,seed,device):
    rng=torch.Generator(device=device).manual_seed(seed)
    def draw(*shape):return torch.rand(shape,generator=rng,device=device)
    e=1.3+.8*draw(b,n)
    high=draw(b,n)<.5
    need=.58+.30*high.float()
    hint=(draw(b,n)<torch.where(high,.72,.28)).float()
    patch=draw(T,b,n).argsort(-1)<n//2
    food=patch.float()*1.52
    idx=torch.arange(n,device=device).view(1,1,n)
    perm=(draw(T,b,n,n)+torch.eye(n,device=device)*2).argsort(-1)[...,:n-1]
    reroute=draw(T,b,n,n).masked_fill(torch.eye(n,device=device).bool(),-2)
    return e,high,need,hint,food,idx,perm,reroute

def step_logits(actor,x):
    if isinstance(actor,list):
        return torch.stack([a(x[i::4])[0] for i,a in enumerate(actor)],1).flatten(0,1)
    return actor(x)[0]

@torch.no_grad()
def episode(actor,n,b,seed,device,train=False,probe='normal',trace=None):
    e,high,need,hint,food,idx,order,u=weather(n,b,seed,device)
    independent=torch.Generator(device=device).manual_seed(4000000+seed)
    prev=torch.zeros((b,n,12),device=device)
    past=prev.clone()
    incoming=outgoing=total=sent=overflow=torch.zeros_like(e)
    one=torch.ones_like(e)
    rows=[]
    for t in range(T):
        live=e>0
        pre=(e+food[t])*live
        can=live & (pre>1.20) & (live.sum(1,keepdim=True)>1)
        perm=order[t]
        def gather(a):
            return a[torch.arange(b,device=device)[:,None,None],perm]
        valid=gather(live)
        peers=live[:,None,:] & (idx!=idx.transpose(1,2))
        lucky=u[t].masked_fill(~peers,-3).argmax(-1)
        if probe=='pass':
            target=lucky;give=can & False
        elif probe=='lowest':
            target=pre[:,None,:].expand(-1,n,-1).masked_fill(~peers,100).argmin(-1)
            give=can & (pre.gather(1,target)<.9) & (pre>1.64)
        elif probe=='random':
            target=lucky;give=can & (pre>1.64)
        else:
            now=torch.stack((pre/3,e/3,food[t]/2,need,hint,incoming/4,outgoing,
                             one*(t/T),one*(n/8),live.float(),can.float(),one),-1)
            public=now.clone()
            public[...,3]=0 # only self observes its drain directly
            seq=gather(torch.cat((past,public),-1))*valid[...,None]
            x=torch.cat((prev,now,pad(seq.flatten(-2),(0,24*(8-n))),
                         pad(valid.float(),(0,8-n))),-1).view(-1,OBS)
            prev=now;past=public
            z=step_logits(actor,x)
            if train:
                lp=z.log_softmax(-1)
                a=(lp-torch.empty_like(lp).exponential_().log()).argmax(-1)
                ctx=pad(torch.cat((pre/3,need),1),(0,16-2*n))
                labels=pad(torch.stack((gather(high).float(),gather(pre<=need).float()),-1),(0,0,0,8-n))
            elif probe=='sample':
                a=(z-torch.empty_like(z).exponential_(generator=independent).log()).argmax(-1)
            else:
                a=z.argmax(-1)
            take=a.view(b,n)
            give=can & (take>0)
            target=perm.gather(2,(take-1).clamp(0,n-2)[...,None]).squeeze(-1)
            if probe=='shuffle':target=lucky
        outgoing=give.float()
        if probe=='refund':
            # Contention rule at settlement only. One randomly chosen offer is paid per recipient.
            priority=torch.rand(e.shape,generator=independent,device=device).masked_fill(~give,-1)
            best=torch.full_like(e,-1).scatter_reduce_(1,target,priority,reduce='amax')
            outgoing=(give & (priority==best.gather(1,target))).float()
        incoming=torch.zeros_like(e).scatter_add_(1,target,outgoing)
        sent=sent+outgoing
        overflow=overflow+(incoming-1).clamp_min(0)
        e=((pre-.72*outgoing+.67*incoming).clamp_max(2.4)-need).clamp_min(0)*live
        if trace is not None:
            trace.append(dict(before=pre[0].tolist(),after=e[0].tolist(),cost=need[0].tolist(),
                              target=torch.where(outgoing.bool(),target+1,0)[0].tolist()))
        total=total+(e>0)
        if train:
            rows.append((x,ctx[:,None].expand(-1,n,-1).reshape(b*n,16),
                labels.view(-1,K,2),can.flatten(),a,lp.gather(1,a[:,None]).flatten(),(e>0).float().mean(1)))
    if train:
        x,c,l,m,a,lp,rew=[torch.stack(k) for k in zip(*rows)]
        for j in range(T-2,-1,-1):rew[j]+=.985*rew[j+1]
        ret=rew[:,:,None].expand(-1,-1,n).reshape(T,-1)
        return tuple(z[m] for z in (x,c,l,a,lp,ret))
    return torch.stack((total.mean(1),(e>0).float().mean(1),(e>0).all(1).float(),
                        sent.sum(1),overflow.sum(1)),1)

def train_one(opt):
    d=opt.device
    torch.manual_seed(opt.seed)
    model=Social(opt.arm).to(d)
    central=opt.arm!='ippo'
    vf=nn.Sequential(nn.Linear(OBS+16*central+16*model.hge,64),nn.LayerNorm(64),nn.SiLU(),
                     nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1+8*model.hge)).to(d)
    optim=torch.optim.Adam([*model.parameters(),*vf.parameters()],lr=.003,eps=1e-5)
    def calc(x,c):
        z,bl,f=model(x)
        feats=[x]+([c] if central else [])+([f] if model.hge else [])
        return z.log_softmax(-1),bl,vf(torch.cat(feats,1))
    start=time.time()
    path=pathlib.Path(opt.out)/(opt.arm+'-'+str(opt.seed))
    path.mkdir(parents=True,exist_ok=False)
    (path/'config.json').write_text(json.dumps(vars(opt)))
    for j in range(opt.updates):
        batch=[episode(model,n,opt.batch,1000000+opt.seed*1000+2*j+i,d,True) for i,n in enumerate((4,8))]
        x,c,l,a,old,ret=[torch.cat(v) for v in zip(*batch)]
        with torch.no_grad():
            pred=calc(x,c)[2][:,0]
            adv=ret-pred
            adv=(adv-adv.mean())/(adv.std()+1e-6)
        for g in optim.param_groups:g['lr']=.003*(1-.85*j/opt.updates)
        for _ in range(4):
            for r in torch.randperm(len(x),device=d).chunk(4):
                logp,bl,vq=calc(x[r],c[r])
                pi=logp.exp()
                lp=logp.gather(1,a[r,None]).flatten()
                ratio=(lp-old[r]).exp()
                obj=torch.minimum(adv[r]*ratio,adv[r]*ratio.clamp(.8,1.2)).mean()
                vl=(vq[:,0]-ret[r]).square().mean()
                ent=-(pi*logp).sum(1).mean()
                loss=.1*vl-obj-.008*ent
                if model.hge:
                    mask=x[r,-K:]
                    aux=(mask*bce(bl,l[r],reduction='none').mean(-1)).sum()/mask.sum()
                    aq=vq[:,1:]
                    q=vq[:,0]+aq.gather(1,a[r,None]).flatten()-(pi.detach()*aq).sum(1)
                    loss=loss+.025*(q-ret[r]).square().mean()+max(.04,.25-.35*j/opt.updates)*aux
                optim.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),.5);nn.utils.clip_grad_norm_(vf.parameters(),.5)
                optim.step()
        if not torch.isfinite(loss):raise ValueError('invalid loss')
        row=dict(update=j+1,events=len(x),ret=ret.mean().item(),entropy=ent.item(),elapsed=time.time()-start)
        print(json.dumps(row),flush=True)
        with (path/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    torch.save(dict(actor=model.state_dict(),critic=vf.state_dict(),adam=optim.state_dict()),path/'final.pt')
    (path/'actor.json').write_text(json.dumps(model.export(),allow_nan=False))
    if opt.confirm:
        evaluate(opt,path,model,('normal','sample'))
        return
    evaluate(opt,path,model,('normal','shuffle') if opt.arm in ('hge','mappo') else ('normal',))

def evaluate(opt,path,model,probes):
    with (path/('extra.csv' if opt.diagnostic else 'scores.csv')).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['arm','train','probe','players','world','steps','alive','allAlive','transfers','overlap'])
        for n in (4,8):
            for probe in probes:
                for k in range(8):
                    z=episode(model,n,128,(79001 if opt.confirm else 59001)+100*n+k,opt.device,False,probe)
                    for i,x in enumerate(z.cpu().tolist()):
                        writer.writerow([opt.arm,opt.seed,probe,n,128*k+i,*x])

def extra(opt):
    path=pathlib.Path(opt.out)/(opt.arm+'-0')
    path.mkdir(parents=True,exist_ok=False)
    opt.seed=0
    if opt.arm=='rules':
        evaluate(opt,path,None,('pass','lowest','random'))
    else:
        mix=[]
        for s in RUNS:
            a=Social(opt.arm).to(opt.device)
            a.load_state_dict(torch.load(path.parent/(opt.arm+'-'+str(s))/'final.pt',map_location=opt.device,weights_only=True)['actor'])
            mix.append(a)
        evaluate(opt,path,mix,('mix',))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--confirm',action='store_true')
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--arm',choices=ARMS+['rules'],required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--updates',type=int,default=80)
    p.add_argument('--out',required=True);p.add_argument('--device',default='cuda')
    opt=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if opt.diagnostic:
        path=pathlib.Path(opt.out)/(opt.arm+'-'+str(opt.seed))
        a=Social(opt.arm).to(opt.device)
        a.load_state_dict(torch.load(path/'final.pt',map_location=opt.device,weights_only=True)['actor'])
        evaluate(opt,path,a,('sample','refund'))
    elif opt.seed:train_one(opt)
    else:extra(opt)
