"""Additional controls. Distill a greedy autoregressive pointer on existing training inputs only.
No joint candidates, teacher, true needs, mode, rule or simulator calls at student inference.
"""
import sys,os,time,json
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from mixed_env import tide,T,diagnostics,to_target
from mixed_eval import N,B,tape,per_world,suite,sha,load_model
from mixed_joint import canonical,unpermute
from coord_eval import energy_rule
from hge import OBS

class Attention(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.qkv=nn.Linear(h,3*h)
        self.out=nn.Linear(h,h)
        self.norm=nn.LayerNorm(h)
        self.ff=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,h))
        self.last=nn.LayerNorm(h)
    def forward(self,x):
        b,n,h=x.shape
        q,k,v=[z.transpose(1,2) for z in self.qkv(x).reshape(b,n,3,4,h//4).unbind(2)]
        y=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,h)
        x=self.norm(x+self.out(y))
        return self.last(x+self.ff(x))

class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.msg=nn.Sequential(nn.Linear(12,16),nn.SiLU(),nn.Linear(16,8))
        self.head=nn.Sequential(nn.Linear(12+12+8+2,48),nn.SiLU(),nn.Linear(48,48),
                                Attention(48),Attention(48),nn.Linear(48,1))
    def forward(self,x,actions,steps):
        b,n,_=x.shape
        d=n//2
        nodes=x[:,:,12:]
        # Condition only on actions BEFORE the current query. Each step can select
        # any member, including the current speaker (pass) and earlier recipients.
        members=torch.arange(n,device=x.device)
        past=(members[None,:]<steps[:,None])
        self_mask=(members[None,:]==steps[:,None])
        edges=(actions.unsqueeze(-1)==members[None,None,:]) & (members[None,:d,None]!=members[None,None,:])
        msg=self.msg(nodes[:,:d])
        incoming=(edges[:,None]&past[None,:,:d,None]).float().transpose(-1,-2)@msg[:,None]
        a=nodes[:,None].expand(-1,len(steps),-1,-1)
        q=nodes[:,steps,None].expand(-1,-1,n,-1)
        flags=torch.stack((past,self_mask),2)[None].expand(b,-1,-1,-1)
        inputs=torch.cat([a,q,incoming,flags],-1)
        return self.head(inputs.flatten(0,1)).reshape(b,len(steps),n)
    @torch.no_grad()
    def plan(self,public):
        x,order=canonical(public)
        b,n,_=x.shape
        chosen=torch.zeros((b,n//2),device=x.device,dtype=torch.long)
        for i,step in enumerate(torch.arange(n//2,device=x.device).split(1)):
            chosen[:,i]=self(x,chosen,step)[:,0].argmax(-1)
        return unpermute(order,chosen)

@torch.no_grad()
def data(root,s,variable,device):
    teacher=load_model(root,'joint_hge',s,variable,device)
    bank=[]
    for i,n in enumerate((4,8)):
        xs=[];ys=[]
        for j in range(100):
            k=5000000+s*1000+j*2+i
            pub=tide(n,64,k,device,variable=variable)['public']
            act=teacher.plan(pub)
            x,order=canonical(pub)
            y=order.argsort(1).gather(1,act.gather(1,order[:,:n//2]))
            assert torch.equal(unpermute(order,y),act)
            xs.append(x);ys.append(y)
        bank.append((torch.cat(xs),torch.cat(ys),torch.arange(n//2,device=device)))
    return bank

def train(root,s,variable,device):
    start=time.monotonic()
    sets=data(root,s,variable,device)
    torch.manual_seed(s)
    net=Pointer().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.001)
    size=len(sets[0][0])
    epochs=6
    hist=[]
    for e in range(epochs):
        batches=[torch.randperm(size,device=device).split(512) for _ in sets]
        total=0
        for j,indices in enumerate(zip(*batches)):
            for g in opt.param_groups:g['lr']=.0025*(1-.94*(e+j/len(batches[0]))/epochs)
            loss=0
            for (a,t,ids),idx in zip(sets,indices):
                y=t[idx]
                z=net(a[idx],y,ids)
                loss=loss+.5*F.cross_entropy(z.flatten(0,1),y.flatten())
            total=total+loss.detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        hist.append((total/len(batches[0])).item())
        print(root,s,e+1,hist[-1],time.monotonic()-start,flush=True)
    return net.eval(),hist,time.monotonic()-start

def rule(w):
    return to_target(w,energy_rule(w['x'].reshape(-1,OBS),w['n']).reshape(-1,w['d']))

@torch.no_grad()
def evaluate(root,out,s,variable,device,net,hist,sec):
    ref=json.loads((root/'eval'/f'{s}.json').read_text())
    scores={}
    for block,n,modes in suite():
        raw=[]
        bufs={'direct':[],'energy_rule':[]}
        for j in range(N//B):
            w,key=tape(block,n,modes,j,variable,device)
            raw.append(torch.cat([w['x'].flatten(1),w['pre'],w['need'],w['parcel'],
                     w['perm'].flatten(1).float(),w['mode'][:,None].float()],1))
            for a,act in [('direct',net.plan(w['public'])),('energy_rule',rule(w))]:
                bufs[a].append(per_world(diagnostics(w,act),modes,w['mode']))
        import hashlib
        name=f'{block}_{n}'
        assert hashlib.sha256(torch.cat(raw).cpu().numpy().tobytes()).hexdigest()==ref['states'][name]
        for a,vs in bufs.items():scores[name+'__'+a]=torch.cat(vs).cpu().numpy()
    x=tape('standard',8,[0,1,2,3],0,variable,device)[0]['public']
    for _ in range(3):net.plan(x)
    torch.cuda.synchronize()
    begin=time.perf_counter()
    for _ in range(20):net.plan(x)
    torch.cuda.synchronize()
    ms=1000*(time.perf_counter()-begin)/20
    file=out/f'{s}.pt'
    torch.save(net.state_dict(),file)
    assert sha(root/f'joint_hge-{s}'/'final.pt')==ref['weights']['joint_hge']
    info=dict(seed=s,variable=variable,sha=sha(file),teacher=ref['weights']['joint_hge'],states=ref['states'],
              seconds=sec,params=sum(p.numel() for p in net.parameters()),batch_ms=ms,
              gpu=os.environ['CUDA_VISIBLE_DEVICES'],ce=hist)
    np.savez_compressed(out/f'{s}.npz',**scores)
    (out/f'{s}.json').write_text(json.dumps(info,allow_nan=False))
    print('8p',float(scores['standard_8__direct'][:,0,1].mean()),ms,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    root,stage,_,s=sys.argv[1:]
    s=int(s);root=Path(root);variable=root.name.startswith('parcel')
    model,hist,sec=train(root,s,variable,'cuda')
    evaluate(root,root/stage,s,variable,'cuda',model,hist,sec)
