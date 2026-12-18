"""A decentralized public ordering for the simultaneous TideLife allocation task."""
import torch
from torch import nn
from hge import Social,OBS,K

def public_view(x):
    """The same public fields for self and other members. Never use another's private drain."""
    seq=x[:,:OBS-K].reshape(-1,K+1,24).clone()
    seq[:,:,3]=0
    seq[:,:,15]=0
    mask=torch.cat((x.new_ones((len(x),1)),x[:,OBS-K:OBS]),1)
    return seq*mask.unsqueeze(-1),mask

def opposite_rank(score,live,soft_train,surrogate=None):
    # Rank zero is the first member. Exact ties share the midrank, independent of slot order.
    gap=score[:,:,None]-score[:,None,:]
    below=(gap>0).float()+.5*(gap==0).float()
    if soft_train:
        # Smooth derivative, discrete ranks in the forward pass. No inference temperature.
        g=gap if surrogate is None else surrogate[:,:,None]-surrogate[:,None,:]
        s=torch.sigmoid(g/.15)
        below=below+(s-s.detach())
    ranks=(below*live[:,None,:]).sum(2)-.5
    mismatch=(ranks[:,:1]+ranks[:,1:]-(live.sum(1,keepdim=True)-1)).abs()
    # Linear tent score with a straight-through gradient for non-neighbours.
    affinity=(1-mismatch).clamp_min(0)
    if soft_train:
        proxy=torch.exp(-mismatch)
        affinity=affinity+(proxy-proxy.detach())
    return affinity*live[:,1:]

class MatchPolicy(nn.Module):
    """Augment one previously blank partner feature. No action is disallowed or forced."""
    def __init__(self,core,mode):
        super().__init__()
        self.core=core
        self.mode=mode
        self.disable=False
        if mode in ('learn','predict'):
            self.order=nn.Sequential(nn.Linear(24,16),nn.Tanh(),nn.Linear(16,1,bias=False))
    @torch.no_grad()
    def stable_order(self,seq):
        # Sorting amplifies tiny GEMM rounding differences. Compute the hard
        # decision at double precision and quantize to a fixed public scale.
        layer1,_,layer2=self.order
        h=nn.functional.linear(seq.double(),layer1.weight.double(),layer1.bias.double()).tanh()
        logits=nn.functional.linear(h,layer2.weight.double()).squeeze(-1)
        if self.mode=='predict':
            # Expected energy before aid, up to a common 0.58 drain.
            logits=seq[:,:,12].double()*3-.30*logits.sigmoid()
        return (logits*1e7).round()
    def affinity(self,x):
        seq,active=public_view(x)
        if self.mode in ('energy','prior'):
            return opposite_rank(seq[:,:,12],active,False)
        score=self.stable_order(seq)
        if self.mode=='predict' or not torch.is_grad_enabled():
            return opposite_rank(score,active,False)
        # The exploratory policy-only variant backpropagates through soft ranks.
        raw=self.order(seq).squeeze(-1)
        count=active.sum(1,keepdim=True)
        centered=raw-(raw*active).sum(1,keepdim=True)/count
        scale=((centered.square()*active).sum(1,keepdim=True)/count+1e-5).sqrt()
        return opposite_rank(score,active,True,centered/scale)
    def forward(self,x):
        if self.mode=='plain' or self.disable:return self.core(x)
        z=x[:,:OBS].clone()
        match=self.affinity(z)
        z[:,39:OBS-K:24]=3*match
        logits,belief,hidden=self.core(z)
        if self.mode in ('prior','predict'):
            # Apply the same prior in PPO, in rollouts, and during evaluation.
            # A high enough local score can override the pairing. Passing is free.
            logits=torch.cat((logits[:,:1],logits[:,1:]-4.0*(1-match)),1)
        return logits,belief,hidden
    def priority_loss(self,x,labels):
        seq,live=public_view(x)
        high_logit=self.order(seq[:,1:]).squeeze(-1)
        loss=nn.functional.binary_cross_entropy_with_logits(high_logit,labels[:,:,0],reduction='none')
        return (loss*live[:,1:]).sum()/live[:,1:].sum().clamp_min(1)

