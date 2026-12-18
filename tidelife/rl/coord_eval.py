"""Paired greedy and stochastic reruns. Outcomes and diagnostics use the unchanged shoal rules."""
import torch, csv, sys, json, hashlib, os
from pathlib import Path
from torch.nn.functional import pad
from hge import Social,OBS,K
from coord import MatchPolicy,public_view,opposite_rank
from shoal import weather,T
COLS=['steps','alive','allAlive','transfers','overlap','atRisk','missed','shortfall','spilled','avoidable','rescued','suicide','opportunities','repeatedWhenMissed']
def checksum(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def old_root(s):
    return Path('runs/shoal-v1' if s<500 else 'runs/shoal-check')
def load(out,arm,seed,device):
    if arm=='rule':return None,None
    if arm in ('mappo','ptr','ippo','hge','a2c'):
        root=Path('runs/shoal-a2c') if arm=='a2c' else old_root(seed)
        model=Social('ippo' if arm=='a2c' else arm)
        name=arm
    else:
        root=Path(out)
        name=arm.removeprefix('off_')
        mode,core=name.split('_')
        model=MatchPolicy(Social(core),mode)
        model.disable=arm.startswith('off_')
    path=root/f'{name}-{seed}'/'final.pt'
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['actor'])
    return model.to(device).eval(),checksum(path)

def energy_rule(x,n):
    # Same actor view. Match public energy ranks and transfer only across a surplus gap.
    public,mask=public_view(x)
    e=public[:,:,12]*3
    affinity=opposite_rank(e,mask,False)
    best=affinity.argmax(-1)
    peer=e.gather(1,best[:,None]+1).squeeze(-1)
    give=(affinity.amax(1)>0)&(e[:,0]-.72>x[:,15])&(e[:,0]-peer>.72)
    return (best+1)*give.long()

@torch.no_grad()
def evaluate(model,n,b,seed,device,pick='normal'):
    e,high,need,hint,food,idx,order,u=weather(n,b,seed,device)
    rng=torch.Generator(device=device).manual_seed(4000000+seed)
    prev=torch.zeros((b,n,12),device=device)
    past=prev.clone()
    incoming=outgoing=total=torch.zeros_like(e)
    one=torch.ones_like(e)
    stat=torch.zeros(b,len(COLS)-3,device=device)
    for t in range(T):
        live=e>0
        pre=(e+food[t])*live
        can=live & (pre>1.20) & (live.sum(1,keepdim=True)>1)
        perm=order[t]
        def gather(a):
            return a[torch.arange(b,device=device)[:,None,None],perm]
        valid=gather(live)
        now=torch.stack((pre/3,e/3,food[t]/2,need,hint,incoming/4,outgoing,
                         one*(t/T),one*(n/8),live.float(),can.float(),one),-1)
        public=now.clone()
        public[...,3]=0
        seq=gather(torch.cat((past,public),-1))*valid[...,None]
        x=torch.cat((prev,now,pad(seq.flatten(-2),(0,24*(8-n))),
                     pad(valid.float(),(0,8-n))),-1).view(-1,OBS)
        prev=now;past=public
        if model is None:
            a=energy_rule(x,n)
        else:
            z=model(x)[0]
            if pick=='sample':
                z=z-torch.empty_like(z).exponential_(generator=rng).log()
            a=z.argmax(-1)
        take=a.view(b,n)
        give=can & (take>0)
        target=perm.gather(2,(take-1).clamp(0,n-2)[...,None]).squeeze(-1)
        outgoing=give.float()
        incoming=torch.zeros_like(e).scatter_add_(1,target,outgoing)
        raw=pre-.72*outgoing+.67*incoming
        e=(raw.clamp_max(2.4)-need).clamp_min(0)*live
        total=total+(e>0)
        # Diagnostics computed AFTER actions. No private need or future reward reaches the actor.
        risk=live & (pre<=need)
        missed=risk & (incoming==0)
        repeat=(incoming-1).clamp_min(0)
        short=risk & (e==0)
        # How many repeat transfers could be removed while still keeping the recipient alive?
        dispensable=torch.minimum(repeat,((raw-need)/.67).ceil().sub(1).clamp_min(0))
        stat+=torch.stack([outgoing.sum(1),repeat.sum(1),risk.sum(1),missed.sum(1),short.sum(1),
            (raw-2.4).clamp_min(0).sum(1),dispensable.sum(1),(risk&(e>0)).sum(1),
            (give&(e==0)).sum(1),can.sum(1),repeat.sum(1)*missed.any(1)],1)
    return torch.cat((torch.stack((total.mean(1),(e>0).float().mean(1),(e>0).all(1).float()),1),stat),1)

def archived(arm,seed):
    root=Path('runs/shoal-a2c') if arm=='a2c' else old_root(seed)
    records={}
    for f in (root/f'{arm}-{seed}').glob('*.csv'):
        with f.open() as h:
            for r in csv.DictReader(h):
                k=r['probe'],int(r['players']),int(r['world'])
                if k[0] in ('normal','sample'):
                    assert k not in records
                    records[k]=list(map(float,[r[x] for x in COLS[:5]]))
    assert len(records)==4096,(arm,seed,len(records))
    return records

def job(out,stage,arm,s):
    model,sha=load(out,arm,s,'cuda')
    target=Path(out)/stage/f'{arm}-{s}.csv'
    sources=['coord.py','coord_train.py','coord_eval.py','shoal.py','hge.py']
    meta=dict(arm=arm,seed=s,sha=sha,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
              code={k:checksum(Path(__file__).parent/k) for k in sources})
    old=archived(arm,s) if arm in ('mappo','ippo','a2c','ptr','hge') else None
    total=0
    with target.with_suffix('.part').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['arm','train','panel','players','pick','world','key',*COLS])
        for panel,base in [('replay',59001 if s<500 else 79001),('heldout',99001)]:
            for n in [4,8]:
                for pick in ['normal','sample']:
                    vals=[]
                    for k in range(8):
                        key=base+100*n+k
                        z=evaluate(model,n,128,key,'cuda',pick).cpu()
                        vals.append(z)
                        for i,v in enumerate(z.tolist()):
                            if old is not None and panel=='replay':
                                assert v[:5]==old.pop((pick,n,k*128+i)),(arm,s,n,k,i,pick)
                            writer.writerow([arm,s,panel,n,pick,k*128+i,key,*v])
                            total+=1
                    arr=torch.cat(vals).mean(0)
                    print(panel,n,pick,round(arr[0].item(),3),round((arr[4]/arr[3]).item(),4),
                          round((arr[6]/arr[5]).item(),4),flush=True)
    assert not old and total==8192
    meta.update(rows=total,verified=4096 if old is not None else 0)
    target.with_suffix('.json').write_text(json.dumps(meta))
    target.with_suffix('.part').rename(target)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    job(*sys.argv[1:4],int(sys.argv[4]))
