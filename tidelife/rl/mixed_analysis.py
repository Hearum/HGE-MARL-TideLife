"""Audit all jobs and create paired results on the common exogenous tapes."""
from pathlib import Path
import os,sys,csv,json,hashlib,itertools,statistics
import numpy as np
from mixed_eval import N,B,T,SEEDS,ARMS,JOINT,MODES,METRICS,suite,sha
from reef_analysis import write,dump

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=Path(os.environ.get('MIXED_RESULTS',ROOT/'results/mixed'))
cfgs=[(a,'greedy') for a in ARMS+JOINT]+[(a,'sample') for a in ARMS]+[('joint_hge','alone')]
def score(z):
    v=z.reshape(-1,len(METRICS)).mean(0)
    ratio=lambda a,b:float(v[a]/v[b]) if v[b] else None
    return dict(survival=float(v[0]),complete=float(v[1]),rescue=ratio(4,3),heavySave=ratio(6,5),
                singleSave=ratio(8,7),sent=float(v[2]),largest=float(v[10]),covered=float(v[11]))
def paired(data,common,w,v):
    main=data['joint_hge','greedy']
    out=[]
    for (a,p),b in data.items():
        if p=='greedy' and a=='joint_hge':continue
        diff=(main-b)*100
        mu=diff.mean()
        sample=((v@diff.T)*w).sum(1)
        lo,hi=np.quantile(sample,[.025,.975])
        assert np.isfinite(sample).all()
        out.append(dict(**common,baseline=a,pick=p,ours_pct=100*main.mean(),base_pct=100*b.mean(),pp=mu,
                        lo=lo,hi=hi,wins=int((diff.mean(1)>1e-7).sum())))
    return out

def main(paths):
    rng=np.random.default_rng(1216)
    w=rng.multinomial(8,np.ones(8)/8,4096)/8
    v=rng.multinomial(N,np.ones(N)/N,4096)/N
    OUT.mkdir(parents=True,exist_ok=True)
    table=[];byseed=[];comparisons=[];train=[];timing=[];checks=[];audit={};actors={}
    for path in paths:
        root=Path(path);variable=root.name.startswith('parcel')
        env='variable' if variable else 'equal'
        ep=root/'eval'
        allkeys={f'{k}_{n}__{a}__{p}' for k,n,m in suite() for a,p in cfgs}
        assert len(list(ep.glob('*.npz')))==len(SEEDS)
        states={};tapes=set();trained=set();devices=set()
        packs=[];archive={}
        for s in SEEDS:
            meta=json.loads((ep/f'{s}.json').read_text())
            assert meta['seed']==s and meta['variable']==variable
            devices.add(meta['gpu'])
            assert len(set(meta['keys']))==len(meta['keys'])==len(list(suite()))*(N//B)
            tapes.update(meta['keys'])
            for f,h in meta['sources'].items():assert sha(HERE/f)==h
            for k,h in meta['states'].items():assert states.setdefault(k,h)==h
            for a,ms in meta['ms'].items():timing.append(dict(env=env,arm=a,seed=s,eightPlayerFrames=B*T,batch_ms=ms))
            for a in ARMS+JOINT:
                d=root/f'{a}-{s}'
                cfg=json.loads((d/'config.json').read_text())
                assert (cfg['arm'],cfg['seed'],cfg['batch'],cfg['updates'],cfg['waves'])==(a,s,64,100,24)
                assert bool(cfg.get('variable',False))==variable
                assert sha(d/'final.pt')==meta['weights'][a]
                logs=[json.loads(line) for line in (d/'progress.jsonl').read_text().splitlines()]
                assert [r['update'] for r in logs]==list(range(1,101))
                for j,row in enumerate(logs):
                    assert row['keys']==[5000000+s*1000+2*j+i for i in (0,1)]
                    trained.update(row['keys'])
                    assert row['error'] is None or row['error']<.0002
                    train.append(dict(env=env,arm=a,seed=s,step=j+1,**{k:row[k] for k in ['loss','train','error','elapsed']}))
                checks.append(dict(env=env,arm=a,seed=s,params=cfg['params'],frames=cfg['worlds']*T,seconds=logs[-1]['elapsed'],sha=meta['weights'][a]))
                if a in JOINT:actors[f'{env}-{a}-{s}']=json.loads((d/'actor.json').read_text())
            pack=np.load(ep/f'{s}.npz')
            assert set(pack.files)==allkeys and len(pack.files)==len(allkeys)
            packs.append(pack)
        assert len(trained)==1600 and trained.isdisjoint(tapes) and len(tapes)==len(list(suite()))*(N//B)
        for block,n,modes in suite():
            mats={};bkey=f'{block}_{n}'
            for a,p in cfgs:
                k=f'{bkey}__{a}__{p}'
                z=np.stack([x[k] for x in packs])
                assert z.shape==(8,N,len(modes)+1,len(METRICS)) and np.isfinite(z).all()
                assert (z[:,:,:,:2]>=0).all() and (z[:,:,:,:2]<=1).all()
                assert (z[:,:,:,4]<=z[:,:,:,3]+1e-5).all() and (z[:,:,:,2]<=n//2).all()
                if block!='stress':
                    if block=='switch':assert np.array_equal(z[:,:,1:,1],(z[:,:,1:,3]==z[:,:,1:,4]).astype(float))
                    assert (z[:,:,:,0]>=.5).all()
                assert np.allclose(z[:,:,:,0],1-(z[:,:,:,3]-z[:,:,:,4])/n,atol=1e-5)
                mats[a,p]=z.astype(float)
                archive[k]=z[:,:,:,:2]
            for i,m in enumerate([-1,*modes]):
                label='all' if m==-1 else MODES[m]
                common=dict(env=env,block=block,n=n,condition=label)
                for (a,p),z in mats.items():
                    x=z[:,:,i]
                    metrics=score(x)
                    sc=dict(**common,arm=a,pick=p,**metrics)
                    table.append(sc)
                    if i==0:
                        for seed,sub in zip(SEEDS,x):
                            byseed.append(dict(**common,arm=a,pick=p,seed=seed,**score(sub)))
                if i==0 or (block=='standard' and n==8):
                    comparisons+=paired({key:z[:,:,i,1] for key,z in mats.items()},dict(**common,metric='complete'),w,v)
                if block=='standard' and i==0:
                    comparisons+=paired({key:z[:,:,i,0] for key,z in mats.items()},dict(**common,metric='survival'),w,v)
            if block=='switch':
                common=dict(env=env,block=block,n=n,condition='all_patterns')
                sub={k:(z[:,:,0,1]==1).astype(float) for k,z in mats.items()}
                for (a,p),z in sub.items():
                    table.append(dict(**common,arm=a,pick=p,complete=float(z.mean())))
                comparisons+=paired(sub,dict(**common,metric='switch'),w,v)
        for pack in packs:pack.close()
        np.savez_compressed(OUT/f'{env}.npz',**archive)
        audit[env]=dict(arms=cfgs,seeds=SEEDS,perSeed=N,states=states,devices=sorted(devices),
             heldout_keys=sorted(tapes),train_keys=len(trained),sources=meta['sources'],
             dimensions=['train','world','condition','metric'],metrics=['survival','complete'],
             conditions={f'{k}_{n}':['all']+[MODES[i] for i in ms] for k,n,ms in suite()})
    write(OUT/'summary.csv',table);write(OUT/'paired.csv',comparisons);write(OUT/'by_seed.csv',byseed)
    write(OUT/'learning.csv',train);write(OUT/'timing.csv',timing);write(OUT/'checkpoints.csv',checks)
    dump(OUT/'actors.json',actors);dump(OUT/'audit.json',audit)
    for line in table:
        if line['n']==8 and line['pick']=='greedy' and line['condition'] in ['all','all_patterns'] and line['block']!='switch' and line['arm'] in ('joint_hge','hge','predict_hge','joint_ptr','joint_mlp'):
            print(line['env'],line['block'],line['arm'],round(line['complete'],4),round(line['survival'],4))
    print('verified',len(checks),'checkpoints and',len(comparisons),'paired differences')
if __name__=='__main__':main(sys.argv[1:])
