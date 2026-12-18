"""TideLife. Separate private observations from the latent social environment."""
import torch
from torch.nn.functional import pad
from mixed_env import tide,T,SEEDS,to_target,distributed,counts
from hge import OBS
# Bit order in outputs is local vision, hidden metabolism, moving partnerships.
CONDITIONS=tuple(format(i,'03b') for i in range(8))
SLOTS=(1,2,7,8)

def world(n,b,key,condition='mix',device='cuda',double=False,turnover=.30):
    """Persistent roles and social ties, fresh endowments every round.
    The same seed implies the same shocks and innovations in all eight cells.
    """
    w=tide(n,b,key,device,variable=True,doubles=double)
    d=n//2
    rng=torch.Generator(device=device).manual_seed(key+23000000)
    def draw(*shape):return torch.rand(*shape,generator=rng,device=device)
    if condition=='mix':
        # Exactly 1/8 for each cell per training batch, assignment independent of state.
        assert b%8==0
        cell=torch.arange(b,device=device).remainder(8)[draw(b).argsort()]
    else:
        assert condition in CONDITIONS
        cell=torch.full((b,),int(condition,2),device=device)
    # Keep all latent draws aligned between mixed and fixed training.
    if condition!='mix':draw(b)
    local=(cell&4)!=0
    hidden=(cell&2)!=0
    moving=(cell&1)!=0
    m=b*T
    high=draw(b,1,n)<.5
    high=high.expand(b,T,n).reshape(m,n)
    need=.58+.30*high.float()
    # Directed reliability resamples from the same stationary distribution.
    innovations=draw(b,T,n,d)<.70
    redraw=(draw(b,T,n,d)<turnover)&moving[:,None,None,None]
    index=torch.arange(T,device=device).view(1,T,1,1)
    source=(redraw.long()*index).cummax(1).values
    good=innovations.gather(1,source)
    changed=torch.cat([torch.zeros_like(good[:,:1]),good[:,1:]!=good[:,:-1]],1)
    good=good.reshape(m,n,d)
    strength=.45+.55*good.float()
    # Sensors. One public noisy sign per pair and per metabolism. Never reveal the tie.
    link_hint=torch.logical_xor(good,draw(m,n,d)<.18).float()
    hint=torch.logical_xor(high,draw(m,n)<.28).float()
    # Each observer sees a private, independently sampled subset of the recipients.
    mask=draw(m,d,d).argsort(2).argsort(2)<((d+1)//2)
    limited=local.repeat_interleave(T).view(m,1,1)
    visible=pad(mask|~limited,(d,0),value=True)
    show_need=(~hidden).repeat_interleave(T)[:,None]
    ids=torch.arange(n,device=device)
    can=(ids<d).float().expand(m,-1)
    data=need*show_need
    # Keep the historic blank feature at position 15 available for MatchPolicy.
    # Use stable randomly populated slots instead of ranking by any need-related field.
    features=w['pre'].new_zeros(m,n,12)
    features[:,:,0]=w['pre']/3
    features[:,:,list(SLOTS[:d])]=link_hint
    features[:,:,4]=hint
    features[:,:,5]=ids.float()/(n-1)
    features[:,:,6]=w['parcel']
    features[:,:,9]=1.
    features[:,:,10]=can
    features[:,:,11]=data
    def lag(t):
        x=t.reshape(b,T,*t.shape[1:])
        return torch.cat((torch.zeros_like(x[:,:1]),x[:,:-1]),1).reshape_as(t)
    # Per-observer views. Absence is explicitly encoded by the visibility channel.
    now=features[:,None].expand(m,d,n,12).clone()
    now[:,:,:,0]*=visible
    now[:,:,:,9]=visible
    views=torch.cat([lag(now),now],-1)
    # The sender's own metabolism is observable in local policies only, as in mixed.
    idx=torch.arange(d,device=device)
    own=views[:,idx,idx].clone()
    own[:,:,15]=need[:,:d]
    own[:,:,3]=lag(need)[:,:d]
    rows=torch.arange(m,device=device)[:,None,None]
    perm=w['perm']
    partners=views[rows,idx[None,:,None],perm]
    x=torch.cat((own,pad(partners.flatten(2),(0,24*(8-n))),
                 pad(can.new_ones(m,d,n-1),(0,8-n))),2)
    label=pad(torch.stack([high[rows,perm].float(),(w['pre']<=need)[rows,perm].float()],-1),(0,0,0,8-n))
    ctx=pad(torch.cat([w['pre']/3,need],1),(0,16-2*n))
    assert x.shape==(m,d,OBS)
    return dict(n=n,d=d,views=views,x=x,ctx=ctx,label=label,perm=perm,cell=cell,
                pre=w['pre'],parcel=w['parcel'],need=need,strength=strength,
                changed=changed.reshape(m,n,d),mode=w['mode'])

def settle(w,act):
    n,d=w['n'],w['d']
    _,paid=counts(act,n)
    strength=w['strength'].gather(1,act[:,None,:]).squeeze(1)
    gift=w['parcel'][:,:d]*paid[:,:d]*strength
    gain=distributed(gift,act,n)
    alive=(w['pre']+gain-.72*paid-w['need']>0).float()
    return alive.mean(1),alive

def local_plan(net,w,noise=None):
    from mixed_local import local_choice
    return local_choice(net,w,noise)

def coordinate(plans):
    # No pooling or messages. Only i's own coordinate of its private plan is sent.
    return plans.diagonal(dim1=1,dim2=2).contiguous()
