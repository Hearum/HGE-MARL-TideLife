"""Post-hoc attention ablation. Keep the GRU, projection, normalization, FFN and scoring head.
Initialize both Q and K at zero so QK and the gradients to both remain exactly zero.
"""
import torch,os,json,sys,time,hashlib
import numpy as np
from pathlib import Path
from rel_train import keys,source
from rel_env import world,SEEDS,settle,coordinate
from rel_models import SocialJoint,plans
from rel_eval import suite,tape,load,digest,N,T,B,sha
from rel_analysis import OUT,bootstrap,compare
from reef_analysis import write
from hge import D

@torch.no_grad()
def make_uniform(net):
    for t in (net.qkv.weight,net.qkv.bias):t[:2*D].zero_()

def train(folder,s):
    torch.manual_seed(s)
    agent=SocialJoint('rel_hge','cuda')
    make_uniform(agent.model)
    torch.manual_seed(s+1021)
    start=time.monotonic()
    with (folder/f'{s}.jsonl').open('w') as f:
        for j in range(100):
            codes=keys(s,j)
            waves=[world(n,64,k,'mix','cuda') for n,k in zip((4,8),codes)]
            rec=agent.update(waves,j/100)
            rec.update(j=j,keys=codes,seconds=time.monotonic()-start)
            print(json.dumps(rec,allow_nan=False),file=f,flush=True)
            if j%20==0:print(j,rec['train'],rec['seconds'],flush=True)
    net=agent.model.eval()
    for t in (net.qkv.weight,net.qkv.bias):assert torch.count_nonzero(t[:2*D])==0
    torch.save(net.state_dict(),folder/f'{s}.pt')
    return net

@torch.no_grad()
def evaluate(root,folder,s,net):
    from copy import deepcopy
    hge,_=load(root,'rel_hge',s,'cuda')
    forced=deepcopy(hge)
    make_uniform(forced)
    actors={'uniform':net,'force_test':forced,'trained':hge}
    ref=np.load(root/'eval'/f'{s}.npz')
    meta=json.loads((root/'eval'/f'{s}.json').read_text())
    arrays={}
    for cfg in suite():
        name=cfg[0]
        state=hashlib.sha256()
        buf={k:[] for k in actors}
        for j in range(N//B):
            w,_=tape(cfg,j)
            digest(state,w)
            for a,m in actors.items():
                r,alive=settle(w,coordinate(plans(m,w)))
                v=torch.stack([alive.amin(1),r],1)
                if name=='double':v=v[w['mode']==4]
                buf[a].append(v.reshape(B,-1,2).mean(1))
        assert state.hexdigest()==meta['states'][name]
        for a,lst in buf.items():
            arrays[name+'__'+a]=torch.cat(lst).cpu().numpy()
        assert np.allclose(arrays[name+'__trained'],ref[name+'__all__rel_hge'][:,:2],rtol=0,atol=1e-7)
    np.savez_compressed(folder/f'{s}.npz',**arrays)
    (folder/f'{s}.json').write_text(json.dumps(dict(seed=s,gpu=os.environ['CUDA_VISIBLE_DEVICES'],source=source(),
          sha=sha(folder/f'{s}.pt'),audit=sha(folder/f'{s}.npz'),script=sha(__file__))))
    print(s,{k:round(float(v[:,0].mean()),4) for k,v in arrays.items() if k.startswith('111')})

def finish(folder):
    weights=bootstrap()
    archive={};models={};log=[];rows=[];metadata=[]
    for s in SEEDS:
        info=json.loads((folder/f'{s}.json').read_text())
        assert info['seed']==s and info['sha']==sha(folder/f'{s}.pt') and info['audit']==sha(folder/f'{s}.npz')
        assert info['source']==source() and info['script']==sha(__file__)
        metadata.append(info)
        rec=[json.loads(k) for k in (folder/f'{s}.jsonl').read_text().splitlines()]
        assert len(rec)==100
        for j,r in enumerate(rec):
            assert r['j']==j and r['keys']==keys(s,j)
            log.append(dict(seed=s,j=j,loss=r['loss'],ret=r['train'],elapsed=r['seconds']))
        models[str(s)]=torch.load(folder/f'{s}.pt',map_location='cpu',weights_only=True)
        for t in ('qkv.weight','qkv.bias'):assert torch.count_nonzero(models[str(s)][t][:2*D])==0
        with np.load(folder/f'{s}.npz') as z:
            assert len(z.files)==36
            for k in z.files:archive.setdefault(k,[]).append(z[k])
    archive={k:np.stack(v).astype(float) for k,v in archive.items()}
    for cfg in suite():
        name=cfg[0]
        for i,m in enumerate(('complete','survival')):
            h=100*archive[name+'__trained'][:,:,i]
            for a in ['uniform','force_test']:
                z=100*archive[name+'__'+a][:,:,i]
                rows.append(dict(panel=name,metric=m,control=a,hge=h.mean(),base=z.mean(),**compare(weights,h-z)))
                if name=='111':print(rows[-1])
    write(OUT/'attention.csv',rows)
    write(OUT/'attention_learning.csv',log)
    np.savez_compressed(OUT/'attention.npz',**archive)
    (OUT/'attention-audit.json').write_text(json.dumps(metadata))
    torch.save(models,OUT/'attention-actors.pt')
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if len(sys.argv)==2:finish(Path(sys.argv[1]))
    else:
        root=Path(sys.argv[1]);folder=root/sys.argv[2];s=int(sys.argv[4])
        evaluate(root,folder,s,train(folder,s))
