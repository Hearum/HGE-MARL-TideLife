"""Paired encoders, common incoming-edge head, same joint catalogue and outcome target."""
import torch
from torch import nn
from torch.nn import functional as F
from mixed_local import Local,ARMS
from mixed_joint import ParcelValue,edges,subset_catalogue,Joint
from rel_env import SLOTS,coordinate,settle,to_target
from hge import OBS,K,D,Social

# legacy baselines preserve the previous parcel-only head.
ENCODERS=['rel_hge','mlp_size','rel_ptr','rel_mlp','mlp_pool','joint_hge','joint_mlp','joint_ptr']
LEGACY={'joint_hge','joint_ptr','joint_mlp'}

class RelationValue(ParcelValue):
    def __init__(self,arm):
        # identical head dimensions for HGE, matched MLP and pooled MLP
        base={'rel_hge':'joint_hge','rel_ptr':'joint_ptr'}.get(arm,'joint_mlp')
        super().__init__(base)
        self.kind=arm
        if arm in ('mlp_size','mlp_pool'):
            width=28
            self.encoder=nn.Sequential(nn.Linear(24,width),nn.SiLU(),nn.Linear(width,16))
            self.node=nn.Linear(28,48)
        self.message=nn.Sequential(nn.Linear(3,12),nn.SiLU(),nn.Linear(12,8))
        # Equal initial head weights for equal-sized layers across paired models.
        self.action=nn.Linear(9,48,bias=False)
        seed=torch.initial_seed()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+319)
            for module in (self.read,self.action,self.message,self.node):
                for layer in module.modules():
                    if isinstance(layer,nn.Linear):layer.reset_parameters()
    def encode(self,x):
        if self.kind not in ('mlp_size','mlp_pool'):return super().encode(x)
        z=self.encoder(x)
        if self.kind=='mlp_pool':
            z=torch.cat((z[:,:,:8],z[:,:,8:].mean(1,keepdim=True).expand(-1,x.shape[1],-1)),2)
        return self.node(torch.cat((x[:,:,12:],z),2))
    def links(self,x):
        b,n,_=x.shape
        d=n//2
        slots=SLOTS[:d]
        amount=x[:,:d,18][:,None,:].expand(b,n,d)
        return self.message(torch.stack([amount,x[:,:,list(slots)],x[:,:,[12+i for i in slots]]],-1))
    def messages(self,x,edge):
        incoming=(self.links(x)*edge[:,:,:-1,None]).sum(2)
        return torch.cat([incoming,edge[:,:,-1:]],2)
    def table(self,x):
        b,n,_=x.shape
        ids=subset_catalogue(n,x.device)[2]
        msg=ids[None,None,:,:-1]@self.links(x)
        pay=ids[None,None,:,-1:].expand(b,n,-1,-1)
        action=self.action(torch.cat([msg,pay],-1))
        return self.read(self.encode(x)[:,:,None,:]+action).squeeze(-1)

def model(arm):
    if arm in LEGACY:return ParcelValue(arm)
    if arm not in ENCODERS:raise ValueError(arm)
    return RelationValue(arm)

def plans(net,w):
    b,d,n,f=w['views'].shape
    return net.plan(w['views'].flatten(0,1)).reshape(b,d,d)

class SocialLocal(Local):
    @torch.no_grad()
    def collect(self,w):
        x=w['x'].reshape(-1,OBS);d=w['d']
        logp=self.model(x)[0].log_softmax(-1)
        a=(logp-torch.empty_like(logp).exponential_().log()).argmax(-1)
        r=settle(w,to_target(w,a.reshape(-1,d)))[0]
        return (x,w['ctx'].repeat_interleave(d,0),w['label'].reshape(-1,K,2),a,
                logp.gather(1,a[:,None]).flatten(),r.repeat_interleave(d))

class SocialJoint(Joint):
    def __init__(self,arm,device):
        self.device=device
        self.model=model(arm).to(device)
        self.optim=torch.optim.Adam(self.model.parameters(),lr=.004,eps=1e-5)
    @torch.no_grad()
    def collect(self,w,frac):
        b,d,n,f=w['views'].shape
        greedy=coordinate(plans(self.model,w))
        uniform=torch.randint(n,greedy.shape,device=self.device)
        explore=torch.rand((b,1),device=self.device)<(.90-.80*frac)
        act=torch.where(explore,uniform,greedy)
        target=settle(w,act)[0]
        # Train on a uniformly picked local view and the actual joint action.
        # One scalar, one sample per wave, regardless of crew size.
        observer=torch.randint(d,(b,),device=self.device)
        x=w['views'][torch.arange(b,device=self.device),observer]
        return x,edges(act,n),target
