"""Learn a joint action value from scalar team outcomes. No urgency or quota labels."""
from functools import lru_cache
import torch
from torch import nn
from hge import Social,D
from mixed_env import counts,settle

JOINT=['joint_hge','joint_ptr','joint_mlp']
@lru_cache(maxsize=9)
def catalogue(n,device):
    """All legal simultaneous decisions, including pass, giving to donors and duplicate transfers."""
    d=n//2
    ids=torch.arange(n**d,device=device)[:,None]
    code=(ids//(n**torch.arange(d,device=device))[None,:])%n
    incoming,paid=counts(code,n)
    # A contributor may send 0 or 1 and a recipient may get any number of offers.
    key=(incoming*2+paid).long()
    mapping=nn.functional.one_hot(key,num_classes=10).flatten(1).float().T.contiguous()
    return code,mapping

def canonical(public):
    # Index suppliers & non-suppliers by public random badge within each set.
    tag=public[:,:,17]
    order=(tag+2*(1-public[:,:,22])).argsort(1)
    return public.gather(1,order.unsqueeze(-1).expand_as(public)),order

def unpermute(order,plan):
    d=plan.shape[1]
    return torch.zeros_like(plan).scatter_(1,order[:,:d],order.gather(1,plan))

class TeamValue(nn.Module):
    """HGE peer GRU and attention, with a shared joint-action value readout.
    The action encoding contains counts only. State-dependent utilities are
    unconstrained MLP outputs and are supervised only after pooling the team.
    """
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.rel=arm=='joint_hge'
        if arm!='joint_mlp':
            core=Social('hge' if self.rel else 'ptr')
            for name in ['pEnc','pI','pH']+(['qkv','proj','ln1','ln2','ff1','ff2'] if self.rel else []):
                setattr(self,name,getattr(core,name))
        nin=12+(D if arm!='joint_mlp' else 0)+(D if self.rel else 0)
        self.node=nn.Linear(nin,48)
        self.action=nn.Linear(2,48,bias=False)
        self.read=nn.Sequential(nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1),nn.Sigmoid())
        keys=torch.arange(10)
        self.register_buffer('codes',torch.stack((keys//2,keys%2),-1).float())
    def choices(self,n,device):return catalogue(n,device)
    def encode(self,public):
        b,n,_=public.shape
        features=[public[:,:,12:]]
        if self.arm!='joint_mlp':
            p=Social.recurrent(self,'p',public.reshape(-1,2,12)).reshape(b,n,D)
            features.append(p)
            if self.rel:
                q,k,v=[y.transpose(1,2) for y in self.qkv(p).reshape(b,n,3,4,2).unbind(2)]
                attn=((q@k.transpose(-2,-1))*(2**-.5)).softmax(-1)
                y=self.ln1(p+self.proj((attn@v).transpose(1,2).reshape(b,n,D)))
                features.append(self.ln2(y+self.ff2(nn.functional.silu(self.ff1(y)))))
        return self.node(torch.cat(features,-1))
    def forward(self,public,actual):
        # One bandit transition gives exactly one scalar target. Neither the
        # environment's energy equation nor member survival labels appear here.
        return self.read(self.encode(public)+self.action(actual)).squeeze(-1).mean(1)
    def table(self,public):
        emb=self.encode(public)
        return self.read(emb[:,:,None,:]+self.action(self.codes)[None,None,:,:]).squeeze(-1)
    @torch.no_grad()
    def plan(self,public,independent=False):
        n=public.shape[1];d=n//2
        state,order=canonical(public)
        code,mat=self.choices(n,public.device)
        values=self.table(state).flatten(1)
        if independent:
            # Counterfactual ablation: choose locally, assuming no other offers.
            grid=torch.arange(d,device=public.device)
            choices=grid[None,None,:].expand(d,n,d).clone()
            choices[grid,:,grid]=torch.arange(n,device=public.device)[None,:]
            keys=(choices*(n**grid)).sum(-1)
            scores=values@mat[:,keys.flatten()]
            plan=scores.reshape(-1,d,n).argmax(-1)
        else:
            plan=code[(values@mat).argmax(1)]
        return unpermute(order,plan)

def edges(target,n):
    d=target.shape[1]
    ids=torch.arange(d,device=target.device)[None,:]
    sent=(target!=ids).float()
    graph=nn.functional.one_hot(target,n)*sent[:,:,None]
    return torch.cat((graph.transpose(1,2),nn.functional.pad(sent,(0,n-d))[:,:,None]),2)

@lru_cache(maxsize=9)
def subset_catalogue(n,device):
    d=n//2
    plan,_=catalogue(n,device)
    edge=edges(plan,n)
    powers=2**torch.arange(d,device=device)
    key=2*(edge[:,:,:d].long()*powers).sum(2)+edge[:,:,d].long()
    width=2**(d+1)
    lookup=nn.functional.one_hot(key,num_classes=width).flatten(1).float().T.contiguous()
    labels=torch.arange(width,device=device)
    # All possible subsets of incoming edges and both possible outgoing flags.
    edge_sets=torch.cat([((labels[:,None]//2//powers)%2),(labels%2)[:,None]],1).float()
    return plan,lookup,edge_sets

class ParcelValue(TeamValue):
    """Condition the learned value of each member on the set of givers.
    Edge messages depend on public parcel size only. No recipient quota,
    energy cost or threshold is supplied to the value network.
    """
    def __init__(self,arm):
        super().__init__(arm)
        self.message=nn.Sequential(nn.Linear(1,12),nn.SiLU(),nn.Linear(12,8))
        self.action=nn.Linear(9,48,bias=False)
    def choices(self,n,device):return subset_catalogue(n,device)[:2]
    def messages(self,public,edge):
        d=public.shape[1]//2
        m=self.message(public[:,:d,18:19])
        return torch.cat((edge[:,:,:d]@m,edge[:,:,d:]),2)
    def forward(self,public,actual):
        action=self.action(self.messages(public,actual))
        return self.read(self.encode(public)+action).squeeze(-1).mean(1)
    def table(self,public):
        b,n,_=public.shape
        ids=subset_catalogue(n,public.device)[2][None].expand(b,-1,-1)
        action=self.action(self.messages(public,ids))
        return self.read(self.encode(public)[:,:,None,:]+action[:,None,:,:]).squeeze(-1)

class Joint:
    def __init__(self,arm,device,variable=False):
        self.device=device
        self.model=(ParcelValue(arm) if variable else TeamValue(arm)).to(device)
        self.optim=torch.optim.Adam(self.model.parameters(),lr=.004,eps=1e-5)
    @torch.no_grad()
    def collect(self,w,frac):
        x=w['public'];b,n,_=x.shape
        greedy=self.model.plan(x)
        uniform=torch.randint(n,greedy.shape,device=self.device)
        # Epsilon greedy exploration is independent of state. Unchosen options
        # are never queried in the simulator.
        explore=torch.rand((b,1),device=self.device)<(.90-.80*frac)
        act=torch.where(explore,uniform,greedy)
        target=settle(w,act)[0]
        if w['variable']:return x,edges(act,n),target
        incoming,paid=counts(act,n)
        return x,torch.stack((incoming,paid),-1),target
    def update(self,worlds,frac):
        batches=[self.collect(w,frac) for w in worlds]
        for g in self.optim.param_groups:g['lr']=.004*(1-.85*frac)
        for epoch in range(4):
            chunks=[torch.randperm(len(x),device=self.device).chunk(4) for x,_,_ in batches]
            for ids in zip(*chunks):
                mse=[]
                for (x,a,y),r in zip(batches,ids):
                    score=self.model(x[r],a[r])
                    mse.append((score-y[r]).square().mean())
                loss=sum(mse)/2
                self.optim.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(),.5);self.optim.step()
        assert torch.isfinite(loss)
        return dict(loss=loss.item(),train=sum(y.mean().item() for x,a,y in batches)/2,error=None)
