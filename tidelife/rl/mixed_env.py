"""TideLife: repeated rescue decisions. Simulator keys are independent of policy RNG."""
import torch
from torch.nn.functional import pad
from hge import OBS,K

T=24
SEEDS=(103,211,307,419,523,631,743,857)
def distributed(values,targets,width):
    # Fixed left-to-right reduction. Avoid atomic floating-point updates into
    # the same slot, particularly for 3 givers straddling a warp boundary.
    ids=torch.arange(width,device=values.device)[None,:]
    return sum(values[:,i:i+1]*(targets[:,i:i+1]==ids) for i in range(values.shape[1]))

def tide(n,b,seed,device='cuda',shift=False,paired=False,variable=False,doubles=False):
    """Each world has T fresh foraging groups. All observations precede all actions.
    Internal indexing puts suppliers first for vectorization. Agents see shuffled peers.
    Patterns control the experiment and never enter policy/critic features.
    """
    if n not in (4,6,8):raise ValueError(n)
    d=n//2
    rng=torch.Generator(device=device).manual_seed(seed)
    def draw(*shape):return torch.rand(shape,generator=rng,device=device)
    def batch(width):
        z=draw(b,1 if paired else T,width)
        return z.expand(-1,T,-1).reshape(b*T,width)
    B=b*T
    # Every world has a shuffled sequence of distributed, concentrated and mixed waves.
    patterns={2:[[1,1],[2,0]],3:[[1,1,1],[3,0,0],[2,1,0]],
              4:[[1,1,1,1],[4,0,0,0],[3,1,0,0],[2,1,1,0],[2,2,0,0]]}
    profile=torch.tensor(patterns[d],device=device,dtype=torch.float32)
    order=draw(b,T).argsort(-1)
    t=order.flatten()
    if d==2:mode=t%2
    elif d==3:mode=t%3
    else:
        # 8 spread, 8 single, 4 triple+single, 4 double+two singles.
        mode=torch.where(t<16,t%2,2+(t%2))
    if (shift or doubles) and n==8:mode=torch.where(mode>=2,4,mode)
    reorder=batch(d).argsort(1)
    impact=profile[mode].gather(1,reorder)
    high=batch(n)<.5
    need=.58+.30*high.float()
    hint=(batch(n)<torch.where(high,.72,.28)).float()
    can=(torch.arange(n,device=device)<d)[None,:].expand(B,-1)
    rank=batch(n).argsort(1).argsort(1).float()/(n-1)
    # Energy debt may be repaid until the common end of the wave. Donors
    # still pay a fee for sending, and may pass or choose ANY other member.
    start=.91+.235*batch(n)
    patch=can*(.86+.48*batch(n))
    shock=pad(impact*.67,(d,0))
    parcel=can.float()*.67
    if variable:
        # Random pressure with a feasible witness. Permuting the multiset of
        # parcel sizes into shocks keeps pressure fixed across the paired switch.
        # The permutation and its assignment are discarded before observations.
        start=.92+.05*batch(n)
        parcel=pad(.43+.79*batch(d),(0,d))
        supply=parcel[:,:d].gather(1,batch(d).argsort(1))
        slot=(torch.arange(d,device=device)[None,:,None]>=impact.cumsum(1)[:,None,:]).sum(2)
        amounts=distributed(supply,slot,d)
        shock=pad(amounts+.03*(2*batch(d)-1),(d,0))
    if shift:
        start=.75+.57*batch(n)
    pre=start+patch-shock
    ones=torch.ones_like(pre)
    # Pre-wave and current observations. Never give the policy a mode or a quota.
    def obs(e,food):
        return torch.stack([e/3,start/3,food/2,need,hint,rank,parcel if variable else ones*0,ones*0,ones*(n/8),ones,can.float(),ones],2)
    personal=torch.cat([obs(start,ones*0),obs(pre,patch)],2)
    public=personal.clone()
    public[:,:,3]=0;public[:,:,15]=0
    idx=torch.arange(d,device=device)
    local_order=batch(d*n).reshape(B,d,n)
    local_order[:,idx,idx]=2.
    perm=local_order.argsort(-1)[:,:,:n-1]
    def gather(a):return a[torch.arange(B,device=device)[:,None,None],perm]
    x=torch.cat((personal[:,:d],pad(gather(public).flatten(2),(0,24*(8-n))),
                 pad(ones[:,None,:n-1].expand(-1,d,-1),(0,8-n))),-1)
    ctx=pad(torch.cat([pre/3,need],1),(0,16-2*n))
    label=pad(torch.stack([gather(high).float(),gather(pre<=need).float()],-1),(0,0,0,8-n))
    assert x.shape==(B,d,OBS)
    return dict(n=n,d=d,public=public,x=x,perm=perm,ctx=ctx,label=label,pre=pre,need=need,mode=mode,parcel=parcel,variable=variable)

def counts(target,n):
    # Self index is the pass action. Each donor transfers at most once.
    B,d=target.shape
    paid=(target!=torch.arange(d,device=target.device)[None,:]).float()
    received=paid.new_zeros((B,n)).scatter_add_(1,target,paid)
    return received,pad(paid,(0,n-d))

def settle(w,target):
    income,paid=counts(target,w['n'])
    if w['variable']:
        gifts=w['parcel'][:,:w['d']]*paid[:,:w['d']]
        gain=distributed(gifts,target,w['n'])
    else:gain=.67*income
    energy=w['pre']+gain-.72*paid-w['need']
    alive=(energy>0).float()
    return alive.mean(1),alive,income,paid

def to_target(w,action):
    target=w['perm'].gather(2,(action-1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return torch.where(action>0,target,torch.arange(w['d'],device=action.device)[None,:])

def diagnostics(w,target):
    # Required quantities are derived AFTER settlement for auditing, never actor inputs.
    r,alive,inc,paid=settle(w,target)
    debt=(w['need']-w['pre'])
    required=torch.where(debt>=0,torch.floor(debt/.67)+1,0)
    if w['variable']:
        # Smallest potential coalition in isolation. May differ from the size
        # of a member's allocation in a successful joint plan.
        upto=w['parcel'][:,:w['d']].sort(1,descending=True).values.cumsum(1)
        required=(debt>=0).float()+(debt[:,:,None]>=upto[:,None,:]).sum(2)
    risk=required>0
    heavy=required>=2
    single=required==1
    fields=[r,alive.amin(1),paid.sum(1),risk.sum(1),(risk*alive).sum(1),
            heavy.sum(1),(heavy*alive).sum(1),single.sum(1),(single*alive).sum(1),
            (inc-required).clamp_min(0).sum(1),inc.amax(1),(inc>0).sum(1),
            ((inc==required).all(1)).float(),(required.sum(1)<=w['d']).float()]
    return torch.stack(fields,1)
METRICS=['survival','complete','sent','atRisk','rescued','heavy','heavySaved','single','singleSaved','excess','largest','covered','exact','feasible']
