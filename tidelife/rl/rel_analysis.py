"""Audit all views and training records, export checkpoints and paired contrasts.
Run with OPENBLAS_NUM_THREADS=1. Bootstrap units are seed and whole 24-round world.
"""
from pathlib import Path
import os,json,csv,sys,hashlib,itertools
import numpy as np
import torch
import rel_eval
from rel_eval import HARD,FULL,ARMS,PROBES,SEEDS,METRICS,N,T,B,suite,CONDITIONS
from rel_train import keys,source
from mixed_eval import sha
from reef_analysis import write,dump
OUT=Path(os.environ.get('REL_RESULTS',Path(__file__).resolve().parents[1]/'results/relations'))
R=4096
def bootstrap():
    g=np.random.default_rng(20261216)
    return g.multinomial(8,np.ones(8)/8,R)/8,g.multinomial(N,np.ones(N)/N,R)/N

def compare(weights,delta):
    rows,cols=weights
    assert delta.shape==(8,N)
    sample=((cols@delta.T)*rows).sum(1)
    lo,hi=np.quantile(sample,[.025,.975])
    return dict(pp=float(delta.mean()),lo=float(lo),hi=float(hi),wins=int((delta.mean(1)>1e-6).sum()),
                minSeed=float(delta.mean(1).min()),maxSeed=float(delta.mean(1).max()))

def stats(t,arm):
    v=t.reshape(-1,len(METRICS)).mean(0)
    return dict(complete=v[0],survival=v[1],rescue=v[2]/v[3],oracle=v[7],optimal_survival=v[8],
                solved_if_possible=v[0]/v[7] if v[7] else None,
                plans_agree=v[4] if arm.split('@')[0] not in ARMS+['rule'] else None,
                sent=v[5],good_fraction=v[6]/v[5] if v[5] else None)

def expected(name,hard):
    arms=HARD if hard else FULL+['rule']
    groups={'all':arms.copy()}
    if name=='111':
        if not hard:groups['all']+=[a+'@sample' for a in ARMS]
        groups['all']+=[a+'@shared' for a in PROBES if a in arms]
        for k in ('split','focus','three_one','two_one_one'):groups[k]=arms
    return groups

def run(folder,hard,weights,common):
    train='specialist' if hard else 'general'
    arms=HARD if hard else FULL
    evaldir=folder/'eval'
    rows=[];byseed=[];pair=[];check=[];curves=[];allnet={};info=[];data={};snap={}
    training=set();test=set()
    assert len(list(evaldir.glob('*.npz')))==8
    files={f'{cfg[0]}__{part}__{a}' for cfg in suite(hard) for part,al in expected(cfg[0],hard).items() for a in al}
    for s in SEEDS:
        public=json.loads((evaldir/f'{s}.json').read_text())
        assert public['s']==s and public['hard']==hard and public['eval']==sha(rel_eval.__file__)
        assert sha(evaldir/f'{s}.npz')==public['sha']
        for name,h in public['states'].items():assert common.setdefault(name,h)==h
        for name,codes in public['keys'].items():
            assert len(set(codes))==len(codes)==N//B
            test.update(codes)
        info.append(public)
        for arm in arms:
            d=folder/f'{arm}-{s}'
            m=json.loads((d/'meta.json').read_text())
            assert (m['arm'],m['s'],m['source'])==(arm,s,source())
            assert sha(d/'final.pt')==m['sha']==public['weights'][arm]
            allnet[f'{arm}-{s}']=torch.load(d/'final.pt',map_location='cpu',weights_only=True)['actor']
            if arm=='direct':
                assert m['teacher']==public['weights']['rel_hge'] and len(m['ce'])==6
                seconds=m['seconds']
            else:
                assert m['condition']==('111' if hard else 'mix')
                assert m['batch']==64 and m['updates']==100
                log=[json.loads(line) for line in (d/'curve.jsonl').read_text().splitlines()]
                assert len(log)==100
                for j,r in enumerate(log):
                    assert r['j']==j and r['keys']==keys(s,j)
                    training.update(r['keys'])
                    assert r['error'] is None or r['error']<.0002
                    curves.append(dict(train=train,arm=arm,seed=s,j=j,loss=r['loss'],ret=r['train'],elapsed=r['elapsed']))
                seconds=log[-1]['elapsed']
            check.append(dict(train=train,arm=arm,seed=s,params=m['params'],seconds=seconds,sha=m['sha'],gpu=m['gpu']))
        with np.load(evaldir/f'{s}.npz') as pack:
            assert set(pack.files)==files and len(pack.files)==len(files)
            for key in pack.files:
                z=pack[key]
                assert z.shape==(N,len(METRICS)) and np.isfinite(z).all()
                assert (z[:,:2]>=0).all() and (z[:,:2]<=1).all()
                assert (z[:,0]<=z[:,7]+1e-6).all() and (z[:,1]<=z[:,8]+1e-6).all()
                assert (z[:,2]<=z[:,3]+1e-6).all()
                data.setdefault(key,[]).append(z)
    assert len(training)==1600 and training.isdisjoint(test) and len(test)==5*N//B
    assert len(check)==len(arms)*8
    for key,lst in data.items():
        data[key]=np.stack(lst)
    scores={}
    for cfg in suite(hard):
        name,n,c=cfg[:3]
        for part,al in expected(name,hard).items():
            root=dict(train=train,panel=name,n=n,cell=c,pattern=part)
            tab={a:data[name+'__'+part+'__'+a].astype(float) for a in al}
            if 'rule' in tab:assert np.array_equal(tab['rule'],np.broadcast_to(tab['rule'][0],tab['rule'].shape))
            ref=tab['rel_hge']
            for a,t in tab.items():
                assert np.array_equal(t[:,:,[3,7,8]],ref[:,:,[3,7,8]])
                assert np.allclose(t[:,:,1],1-(t[:,:,3]-t[:,:,2])/n,atol=2e-6)
                if c[0]=='0' and a not in ARMS+['rule']:assert (t[:,:,4]==1).all()
                rows.append(dict(**root,arm=a,**stats(t,a)))
                for s,z in zip(SEEDS,t):byseed.append(dict(**root,arm=a,seed=s,**stats(z,a)))
                if a=='rel_hge':continue
                for i in (0,1):
                    left=ref[:,:,i]*100
                    right=t[:,:,i]*100
                    pair.append(dict(**root,method='rel_hge',baseline=a,metric=METRICS[i],
                        left=left.mean(),right=right.mean(),**compare(weights,left-right)))
            if name=='111' and part=='all':
                more=[('rel_hge@shared',a+'@shared') for a in ('mlp_size','mlp_pool','rel_ptr','rel_mlp')]
                more.extend((a+'@shared',a) for a in ['rel_hge','mlp_size','mlp_pool','rel_ptr','rel_mlp'])
                if not hard:more.extend([('joint_hge','joint_mlp'),('mlp_size','rel_mlp'),('predict_hge','hge')])
                for a,b in more:
                    for i in (0,1):
                        left=tab[a][:,:,i]*100;right=tab[b][:,:,i]*100
                        pair.append(dict(**root,method=a,baseline=b,metric=METRICS[i],
                           left=left.mean(),right=right.mean(),**compare(weights,left-right)))
            if part=='all':scores[name]={a:t[:,:,:2]*100 for a,t in tab.items()}
    if not hard:
        # Same physical tapes across masks, same privileged attainable set if turnover is unchanged.
        for c in CONDITIONS:
            z=data[c+'__all__rel_hge']
            ref=data['00'+c[-1]+'__all__rel_hge']
            assert np.array_equal(ref[:,:,[3,7,8]],z[:,:,[3,7,8]])
    np.savez_compressed(OUT/(train+'.npz'),**data)
    torch.save(allnet,OUT/(train+'-actors.pt'))
    dump(OUT/(train+'-audit.json'),dict(seeds=SEEDS,train_keys=len(training),test_keys=sorted(test),
        metrics=METRICS,shape=['seed','world','metric'],source=source(),evaluations=info))
    return (rows,byseed,pair,check,curves),scores

def main(general,specialist):
    OUT.mkdir(parents=True,exist_ok=True)
    weights=bootstrap()
    common={}
    g,grid=run(Path(general),False,weights,common)
    h,hold=run(Path(specialist),True,weights,common)
    for file,x,y in zip(('summary','by_seed','paired','checkpoints','learning'),g,h):
        write(OUT/(file+'.csv'),x+y)
    effects=[]
    for b in ['mlp_size','mlp_pool','rel_ptr','rel_mlp']:
        for i,m in enumerate(METRICS[:2]):
            advantage=lambda tab,k:tab[k]['rel_hge'][:,:,i]-tab[k][b][:,:,i]
            for pos,factor in enumerate(['local','hidden','moving']):
                off='111'[:pos]+'0'+'111'[pos+1:]
                a=advantage(grid,'111');z=advantage(grid,off)
                effects.append(dict(baseline=b,metric=m,factor=factor,on=a.mean(),off=z.mean(),**compare(weights,a-z)))
            a=advantage(hold,'111');z=advantage(grid,'111')
            effects.append(dict(baseline=b,metric=m,factor='specialist',on=a.mean(),off=z.mean(),**compare(weights,a-z)))
    write(OUT/'interactions.csv',effects)
    print('validated',len(g[3])+len(h[3]),'checkpoints,',len(g[2])+len(h[2]),'comparisons')
    for row in g[2]+h[2]:
        if row['panel']=='111' and row['pattern']=='all' and row['metric']=='complete' and row['method']=='rel_hge' and '@' not in row['baseline']:
            print(row['train'],row['baseline'],*[round(row[k],3) for k in ('left','right','pp','lo','hi')],row['wins'])

if __name__=='__main__':main(*sys.argv[1:])
