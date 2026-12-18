"""Unmodified HGE / pointer / flat heads on the mixed task, with matched PPO or A2C."""
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from hge import Social,OBS,K
from coord import MatchPolicy
from mixed_env import tide,to_target,settle
ARMS=['hge','predict_hge','ptr','predict_ptr','mappo','ippo','a2c','predict_mappo']
def make(arm):
    core='ippo' if arm=='a2c' else arm.removeprefix('predict_')
    return MatchPolicy(Social(core),'predict' if arm.startswith('predict_') else 'plain')

@torch.no_grad()
def local_choice(model,w,noise=None):
    x=w['x']
    logits=model(x.reshape(-1,OBS))[0].reshape(*x.shape[:2],K+1)
    if noise is not None:logits=logits+noise
    return to_target(w,logits.argmax(-1))

class Local:
    def __init__(self,arm,device):
        self.device=device
        self.model=make(arm).to(device)
        self.central=arm not in ('ippo','a2c')
        self.a2c=arm=='a2c'
        self.hge=self.model.core.hge
        self.vf=nn.Sequential(nn.Linear(OBS+16*self.central+16*self.hge,64),nn.LayerNorm(64),nn.SiLU(),
                 nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1+8*self.hge)).to(device)
        self.lr=.0135 if self.a2c else .003
        self.optim=torch.optim.Adam([*self.model.parameters(),*self.vf.parameters()],lr=self.lr,eps=1e-5)
    def calc(self,x,c):
        z,bl,f=self.model(x)
        feats=[x]+([c] if self.central else [])+([f] if self.hge else [])
        return z.log_softmax(-1),bl,self.vf(torch.cat(feats,1))
    @torch.no_grad()
    def collect(self,w):
        x=w['x'].reshape(-1,OBS);d=w['d']
        logp=self.model(x)[0].log_softmax(-1)
        a=(logp-torch.empty_like(logp).exponential_().log()).argmax(-1)
        r=settle(w,to_target(w,a.reshape(-1,d)))[0]
        return (x,w['ctx'].repeat_interleave(d,0),w['label'].reshape(-1,K,2),a,
                logp.gather(1,a[:,None]).flatten(),r.repeat_interleave(d))
    def update(self,worlds,frac):
        x,c,l,a,old,ret=[torch.cat(v) for v in zip(*[self.collect(w) for w in worlds])]
        with torch.no_grad():
            log0,_,v0=self.calc(x,c)
            err=(log0.gather(1,a[:,None]).flatten()-old).abs().max().item()
            assert err<.0002,err
            adv=ret-v0[:,0]
            adv=(adv-adv.mean())/(adv.std()+1e-6)
        for g in self.optim.param_groups:g['lr']=self.lr*(1-.85*frac)
        for _ in range(1 if self.a2c else 4):
            for r in torch.randperm(len(x),device=self.device).chunk(1 if self.a2c else 4):
                logp,bl,vq=self.calc(x[r],c[r])
                pi=logp.exp()
                lp=logp.gather(1,a[r,None]).flatten()
                ratio=(lp-old[r]).exp()
                obj=(lp*adv[r] if self.a2c else torch.minimum(adv[r]*ratio,adv[r]*ratio.clamp(.8,1.2))).mean()
                loss=.5*(vq[:,0]-ret[r]).square().mean()-obj+.005*(pi*logp).sum(1).mean()
                if self.hge:
                    mask=x[r,-K:]
                    aux=(mask*bce(bl,l[r],reduction='none').mean(-1)).sum()/mask.sum()
                    aq=vq[:,1:]
                    q=vq[:,0]+aq.gather(1,a[r,None]).flatten()-(pi.detach()*aq).sum(1)
                    loss=loss+.12*(q-ret[r]).square().mean()+max(.04,.25-.35*frac)*aux
                if self.model.mode=='predict':loss=loss+.25*self.model.priority_loss(x[r],l[r])
                self.optim.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(),.5);nn.utils.clip_grad_norm_(self.vf.parameters(),.5)
                self.optim.step()
        assert torch.isfinite(loss)
        return dict(loss=loss.item(),train=ret.mean().item(),error=err)
