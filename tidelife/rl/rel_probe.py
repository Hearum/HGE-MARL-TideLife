"""Post-hoc signal and communication probes with frozen actors, checked against primary replay."""
from pathlib import Path
import os,sys,json,time,hashlib
import numpy as np
import torch
from rel_env import SLOTS,coordinate,settle,SEEDS
from rel_eval import B,N,T,tape,suite,load,digest,plans
from rel_analysis import bootstrap,compare,OUT
from reef_analysis import write
SELECT=['rel_hge','mlp_size','mlp_pool','rel_ptr','rel_mlp','joint_hge','joint_mlp']
TRIALS=['private','one_view','share_seen','shuffle_links','shuffle_hint','shuffle_history']

def edit(views,trial):
    # Same draw and settlement, change only the specified sensor readings.
    if trial=='private':return views
    if trial=='one_view':return views[:,:1].expand_as(views)
    x=views.clone()
    if trial=='share_seen':
        for i in (0,12):
            seen=views[:,:,:,i+9]
            best=seen.argmax(1,keepdim=True)
            x[:,:,:,i]=views[:,:,:,i].gather(1,best)
            x[:,:,:,i+9]=seen.amax(1,keepdim=True)
    else:
        # Same time within a distinct independent world. Transplant both frames
        # together when scrambling one sensor, retaining its temporal correlation.
        cols={'shuffle_links':list(SLOTS)+[k+12 for k in SLOTS],
              'shuffle_hint':[4,16],'shuffle_history':list(range(12))}[trial]
        x[:,:,:,cols]=views[:,:,:,cols].roll(T,0)
    return x

@torch.no_grad()
def run(root,stage,s):
    cfg=next(c for c in suite() if c[0]=='111')
    models={a:load(root,a,s,'cuda')[0] for a in SELECT}
    ref=np.load(root/'eval'/f'{s}.npz')
    meta=json.loads((root/'eval'/f'{s}.json').read_text())
    rows={}
    checks=hashlib.sha256()
    for j in range(N//B):
        w,_=tape(cfg,j)
        digest(checks,w)
        for trial in TRIALS:
            v=edit(w['views'],trial)
            for a,net in models.items():
                act=coordinate(plans(net,{'views':v}))
                r,alive=settle(w,act)
                m=torch.stack([alive.amin(1),r],1).reshape(B,T,2).mean(1)
                rows.setdefault(a+'__'+trial,[]).append(m)
    assert checks.hexdigest()==meta['states']['111']
    arrays={k:torch.cat(v).cpu().numpy() for k,v in rows.items()}
    for a in SELECT:
        for trial,suffix in [('private',''),('one_view','@shared')]:
            x=arrays[a+'__'+trial]
            y=ref['111__all__'+a+suffix][:,:2]
            assert np.allclose(x,y,atol=1e-7,rtol=0),(a,s,trial,np.abs(x-y).max())
    np.savez_compressed(root/stage/f'{s}.npz',**arrays)
    print('verified',s,len(arrays))

def finish(folder):
    w=bootstrap()
    packs=[np.load(folder/f'{s}.npz') for s in SEEDS]
    assert len(list(folder.glob('*.npz')))==8
    z={k:np.stack([p[k] for p in packs]).astype(float) for k in packs[0].files}
    assert len(z)==len(SELECT)*len(TRIALS)
    np.savez_compressed(OUT/'probes.npz',**z)
    records=[]
    for m,name in enumerate(['complete','survival']):
        for trial in TRIALS:
            for a in SELECT:
                x=z[a+'__'+trial][:,:,m]*100
                y=z[a+'__private'][:,:,m]*100
                h=z['rel_hge__'+trial][:,:,m]*100
                delta=compare(w,x-y)
                gap=compare(w,h-x)
                records.append(dict(arm=a,trial=trial,metric=name,percent=x.mean(),private=y.mean(),
                    change_pp=delta['pp'],lo=delta['lo'],hi=delta['hi'],HGE_gap=gap['pp'],gap_lo=gap['lo'],gap_hi=gap['hi']))
    write(OUT/'probes.csv',records)
    for r in records:
        if r['arm'] in ('rel_hge','mlp_size','mlp_pool') and r['metric']=='complete':
            print(r['arm'],r['trial'],round(r['percent'],3),round(r['change_pp'],3))
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if len(sys.argv)==2:finish(Path(sys.argv[1]))
    else:run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[4]))
