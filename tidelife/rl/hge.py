"""HGE-MARL for simultaneous requests. See HGEMARL in sts2_real/algos/train_real.py.
Shared local recurrence, relational attention, detached belief-conditioned pointer,
privileged training-only centered Q. The shoal is a single continuous episode."""
import torch
from torch import nn
from torch.nn.functional import silu
K,D,X,P=7,8,12,12
OBS=2*X+K*P*2+K
def dense(module):
    return [a.detach().cpu().reshape(-1).tolist() for a in (module.weight,module.bias)]
class Social(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.hge=arm.startswith('hge')
        self.flatnet=not self.hge and arm!='ptr'
        if self.flatnet:
            self.flat=nn.Linear(OBS,48);self.mid=nn.Linear(48,24);self.last=nn.Linear(24,K+1)
            nn.init.orthogonal_(self.last.weight,.01);nn.init.zeros_(self.last.bias)
            return
        for key,dim in [('s',X),('p',P)]:
            setattr(self,key+'Enc',nn.Linear(dim,D))
            setattr(self,key+'I',nn.Linear(D,D*3))
            setattr(self,key+'H',nn.Linear(D,D*3))
        if self.hge:
            self.qkv=nn.Linear(D,3*D);self.proj=nn.Linear(D,D)
            self.ln1=nn.LayerNorm(D);self.ln2=nn.LayerNorm(D)
            self.ff1=nn.Linear(D,2*D);self.ff2=nn.Linear(2*D,D)
            self.belief=nn.Linear(D,2)
        self.fuse=nn.Linear(2*D,16);self.pointer=nn.Linear(16+D+P+2,16)
        self.out=nn.Linear(16,1);setattr(self,'pass',nn.Linear(16,1))
        for layer in (self.out,getattr(self,'pass')):
            nn.init.orthogonal_(layer.weight,.01);nn.init.zeros_(layer.bias)
    def export(self):return {k:dense(m) for k,m in self.named_children()}
    def recurrent(self,key,x):
        enc=getattr(self,key+'Enc');inp=getattr(self,key+'I');hid=getattr(self,key+'H')
        h=torch.zeros_like(x[:,0,:D])
        for v in inp(silu(enc(x))).unbind(1):
            i,j,k=v.chunk(3,-1);r,z,n=hid(h).chunk(3,-1)
            g=torch.sigmoid(j+z)
            h=g*h+(1-g)*torch.tanh(k+torch.sigmoid(i+r)*n)
        return h
    def forward(self,x):
        obs=x[:,:OBS];mask=obs[:,-K:].bool()
        valid=torch.cat((torch.ones_like(mask[:,:1]),mask),1)
        if self.flatnet:
            logits=self.last(silu(self.mid(silu(self.flat(obs)))))
            return logits.masked_fill(~valid,-1e9),None,None
        B=len(x);seq=obs[:,2*X:-K].reshape(B*K,2,P)
        me=self.recurrent('s',obs[:,:2*X].reshape(B,2,X))
        p=self.recurrent('p',seq).reshape(B,K,D)
        if self.hge:
            q,k,v=[t.transpose(1,2) for t in self.qkv(p).reshape(B,K,3,4,2).unbind(2)]
            scores=(q@k.transpose(-2,-1))*(2**-.5)
            attn=scores.masked_fill(~mask[:,None,None,:],-1e9).softmax(-1)
            p=self.ln1(p+self.proj((attn@v).transpose(1,2).reshape(B,K,D)))
            p=self.ln2(p+self.ff2(silu(self.ff1(p))))
            bl=self.belief(p)
            feat=bl.detach().sigmoid()
        else:
            bl=None;feat=x.new_zeros((B,K,2))
        avg=(p*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        z=silu(self.fuse(torch.cat((me,avg),-1)))
        ptr=torch.cat((z[:,None].expand(-1,K,-1),p,seq[:,1].reshape(B,K,P),feat),-1)
        scores=self.out(silu(self.pointer(ptr))).squeeze(-1)
        logits=torch.cat((getattr(self,'pass')(z),scores),-1)
        return logits.masked_fill(~valid,-1e9),bl,z
