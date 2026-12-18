"""Common exogenous tapes, paired shocks and behavior diagnostics for mixed cooperation."""
from pathlib import Path
import torch,sys,time,json,hashlib,os
import numpy as np
from mixed_env import tide,diagnostics,T,SEEDS,METRICS
from mixed_local import ARMS,make,local_choice
from mixed_joint import JOINT,TeamValue,ParcelValue
from hge import K

N=1024
B=64
MODES=['split','focus','mixed','mixedB','double']
def suite():
    for n in (4,6,8):
        yield 'standard',n,list(range(2 if n==4 else 3 if n==6 else 4))
        yield 'switch',n,list(range(2 if n==4 else 3 if n==6 else 4))
    yield 'unseen',8,[4]
    yield 'stress',8,[0,1,4]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def project(w,idx):
    return {k:v[idx] if isinstance(v,torch.Tensor) else v for k,v in w.items()}
def tape(block,n,modes,j,variable,device):
    seed=8000000+int(variable)*500000+['standard','switch','unseen','stress'].index(block)*10000+n*100+j
    w=tide(n,B,seed,device,shift=block=='stress',paired=block=='switch',variable=variable,doubles=block=='unseen')
    if block=='switch':
        # One copy per distinct shock configuration (same group and same public tags).
        group=w['mode'].view(B,T)
        select=torch.stack([(group==m).int().argmax(-1) for m in modes],1)
        w=project(w,(select+torch.arange(B,device=device)[:,None]*T).flatten())
    elif block=='unseen':w=project(w,w['mode']==4)
    return w,seed
def load_model(root,a,s,variable,device):
    p=root/f'{a}-{s}'/'final.pt'
    model=((ParcelValue(a) if variable else TeamValue(a)) if a in JOINT else make(a))
    model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['actor'])
    return model.to(device).eval()
def per_world(v,modes,code):
    x=v.view(B,-1,len(METRICS))
    select=code.view(B,-1)
    # The actual number of waves per group differs by stratum.
    split=[x[select==m].view(B,-1,len(METRICS)).mean(1) for m in modes]
    return torch.stack([x.mean(1),*split],1)
@torch.no_grad()
def judge(path,stage,s,device='cuda'):
    root=Path(path);variable=root.name.startswith('parcel')
    out=root/stage
    arms=ARMS+JOINT
    actors={a:load_model(root,a,s,variable,device) for a in arms}
    files={a:sha(root/f'{a}-{s}'/'final.pt') for a in arms}
    results={};timing={};signatures={};keys=[]
    for block,n,modes in suite():
        name=f'{block}_{n}'
        store={};raw=[]
        for j in range(N//B):
            w,key=tape(block,n,modes,j,variable,device)
            keys.append(key)
            # Full simulator inputs, public states, candidate orders and hidden truth.
            raw.append(torch.cat([w['x'].flatten(1),w['pre'],w['need'],w['parcel'],
                    w['perm'].flatten(1).float(),w['mode'][:,None].float()],1))
            noise=-torch.empty((*w['x'].shape[:2],K+1),device=device).exponential_(
                        generator=torch.Generator(device=device).manual_seed(key+1000000)).log()
            for arm,actor in actors.items():
                choices=([('greedy',actor.plan(w['public']))] if arm in JOINT else
                    [('greedy',local_choice(actor,w)),('sample',local_choice(actor,w,noise))])
                if arm=='joint_hge':
                    choices.append(('alone',actor.plan(w['public'],True)))
                for policy,target in choices:
                    v=diagnostics(w,target)
                    key0=arm+'__'+policy
                    agg=per_world(v,modes,w['mode'])
                    store.setdefault(key0,[]).append(agg)
        signatures[name]=hashlib.sha256(torch.cat(raw).cpu().numpy().tobytes()).hexdigest()
        for arm,vals in store.items():
            v=torch.cat(vals)
            assert v.shape==(N,len(modes)+1,len(METRICS)) and torch.isfinite(v).all()
            results[name+'__'+arm]=v.cpu().numpy()
        if block=='standard' and n==8:
            print(s,name,{a:round(results[name+'__'+a+'__greedy'][:,0,1].mean().item(),4) for a in arms},flush=True)
    # Same 64*24 configurations for GPU batch timing. Includes enumeration for joint methods.
    w,_=tape('standard',8,[0,1,2,3],0,variable,device)
    for a in ['joint_hge','joint_ptr','joint_mlp','hge','predict_hge','ptr','mappo']:
        policy=actors[a]
        def step():return policy.plan(w['public']) if a in JOINT else local_choice(policy,w)
        for i in range(3):step()
        torch.cuda.synchronize()
        t=time.perf_counter()
        for i in range(20):step()
        torch.cuda.synchronize()
        timing[a]=(time.perf_counter()-t)*1000/20
    meta=dict(seed=s,variable=variable,keys=keys,states=signatures,ms=timing,weights=files,
              gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),sources={p.name:sha(p) for p in Path(__file__).parent.glob('mixed*.py') if p.name in ('mixed_env.py','mixed_joint.py','mixed_local.py','mixed_eval.py','mixed_train.py')})
    np.savez_compressed(out/f'{s}.npz',**results)
    (out/f'{s}.json').write_text(json.dumps(meta))
if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    judge(sys.argv[1],sys.argv[2],int(sys.argv[4]))
