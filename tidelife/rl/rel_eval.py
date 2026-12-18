"""Paired local execution. The privileged optimum is computed strictly for auditing."""
from pathlib import Path
import numpy as np
import torch,sys,time,json,os,hashlib
from rel_env import world,CONDITIONS,T,SEEDS,coordinate,settle,to_target
from rel_models import ENCODERS,ARMS,plans,model
from rel_train import source
from mixed_eval import sha
from mixed_local import make,local_choice
from mixed_direct import Pointer
from mixed_joint import subset_catalogue
from coord_eval import energy_rule
from hge import OBS,K
B=64
N=1024
FULL=ENCODERS+ARMS+['direct']
HARD=['rel_hge','mlp_size','mlp_pool','rel_ptr','rel_mlp']
METRICS=['complete','survival','rescued','atRisk','unanimous','sent','good','oracle','optimal_survival']
PROBES=['rel_hge','mlp_size','mlp_pool','rel_ptr','rel_mlp','joint_hge','joint_mlp','direct']
# For shared-view diagnostics, take observer 0, not the union or the best observer.
def suite(hard=False):
    for c in (('111',) if hard else CONDITIONS):yield c,8,c,False,.30,0
    for n in (4,6):yield f'size{n}',n,'111',False,.30,n
    yield 'double',8,'111',True,.30,10
    yield 'fast',8,'111',False,.80,11

def tape(cfg,j,device='cuda'):
    name,n,c,double,p,k=cfg
    key=16000000+100*k+j
    return world(n,B,key,c,device,double,p),key

def load(root,arm,s,device):
    p=root/f'{arm}-{s}'
    meta=json.loads((p/'meta.json').read_text())
    assert meta['arm']==arm and meta['s']==s and meta['source']==source()
    assert sha(p/'final.pt')==meta['sha']
    net=Pointer() if arm=='direct' else make(arm) if arm in ARMS else model(arm)
    net.load_state_dict(torch.load(p/'final.pt',map_location='cpu',weights_only=True)['actor'])
    return net.to(device).eval(),meta['sha']

def optimum(w):
    # Offline upper bound only. Same left-to-right summation and settlement as the simulator.
    n,d=w['n'],w['d']
    _,matrix,flags=subset_catalogue(n,w['pre'].device)
    gain=sum((w['parcel'][:,i,None]*w['strength'][:,:,i])[:,:,None]*flags[None,None,:,i] for i in range(d))
    alive=(w['pre'][:,:,None]+gain-.72*flags[None,None,:,-1]-w['need'][:,:,None]>0).float()
    return (alive.flatten(1)@matrix).amax(1)/n

def metric(w,act,opt,consensus):
    r,alive=settle(w,act)
    risk=w['pre']<=w['need']
    sent=(act!=torch.arange(w['d'],device=act.device)[None,:])
    good=w['strength'].gather(1,act[:,None,:]).squeeze(1)==1
    return torch.stack([alive.amin(1),r,(risk*alive).sum(1),risk.sum(1),consensus,
                        sent.sum(1),(good&sent).sum(1),(opt==1).float(),opt],1)
def average(z,selected):
    return z.reshape(B,-1,z.shape[1]).mean(1) if selected is None else z[selected].reshape(B,-1,z.shape[1]).mean(1)

def actions(w,actors,noise,name,hard):
    zero=w['pre'].new_zeros(len(w['pre']))
    for arm,net in actors.items():
        if arm in ARMS:
            yield arm,local_choice(net,w),zero
            if name=='111':yield arm+'@sample',local_choice(net,w,noise),zero
        else:
            allplans=plans(net,w)
            agree=(allplans==allplans[:,:1]).flatten(1).all(1).float()
            yield arm,coordinate(allplans),agree
            if name=='111' and arm in PROBES:
                yield arm+'@shared',allplans[:,0],agree
    if not hard:
        a=energy_rule(w['x'].reshape(-1,OBS),w['n']).reshape(-1,w['d'])
        yield 'rule',to_target(w,a),zero

def digest(state,w):
    for k in ('views','x','perm','pre','need','strength','mode','parcel','changed'):
        x=w[k]
        # Include every byte of the actors' actual inputs and simulator truth.
        state.update(x.cpu().numpy().tobytes())

@torch.no_grad()
def execute(root,stage,s,hard=False,device='cuda'):
    arms=HARD if hard else FULL
    actors={};weights={}
    for a in arms:actors[a],weights[a]=load(root,a,s,device)
    scores={};states={};keys={};checks={}
    for cfg in suite(hard):
        name=cfg[0]
        begin=time.monotonic()
        store={};signature=hashlib.sha256()
        keys[name]=[]
        diag=[]
        for j in range(N//B):
            w,key=tape(cfg,j,device)
            keys[name].append(key)
            digest(signature,w)
            opt=optimum(w)
            noise=-torch.empty((*w['x'].shape[:2],K+1),device=device).exponential_(
                generator=torch.Generator(device=device).manual_seed(key+2000000)).log()
            select={'all':w['mode']==4 if name=='double' else None}
            if name=='111':
                for i,k in enumerate(['split','focus','three_one','two_one_one']):select[k]=(w['mode']==i)
            for a,act,consensus in actions(w,actors,noise,name,hard):
                z=metric(w,act,opt,consensus)
                for part,mask in select.items():
                    if part!='all' and '@' in a:continue
                    store.setdefault(name+'__'+part+'__'+a,[]).append(average(z,mask))
            d=w['d']
            diag.append(torch.stack([(w['strength'][:,d:]==1).float().mean(),
                w['changed'][:,d:].reshape(B,T,d,d)[:,1:].float().mean(),
                w['views'][:,:,d:,21].mean(),(w['views'][:,:,d:,23]>0).float().mean()]))
        for k,rows in store.items():
            x=torch.cat(rows).cpu().numpy()
            assert x.shape==(N,len(METRICS)) and np.isfinite(x).all()
            assert (x[:,0]<=x[:,7]+1e-6).all() and (x[:,1]<=x[:,8]+1e-6).all()
            scores[k]=x
        states[name]=signature.hexdigest()
        checks[name]=torch.stack(diag).mean(0).cpu().tolist()
        print(s,name,round(time.monotonic()-begin,2),{a:round(float(scores[name+'__all__'+a][:,0].mean()),4) for a in arms},flush=True)
    out=root/stage
    np.savez_compressed(out/f'{s}.npz',**scores)
    meta=dict(s=s,hard=hard,keys=keys,weights=weights,states=states,checks=checks,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
              sha=sha(out/f'{s}.npz'),eval=sha(__file__))
    (out/f'{s}.json').write_text(json.dumps(meta,allow_nan=False))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    root,stage,which,s=sys.argv[1:]
    execute(Path(root),stage,int(s),which=='hard')
