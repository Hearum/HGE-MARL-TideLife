"""Audit exact seed coverage and produce paired comparisons for decentralized allocation."""
import numpy as np
import json, csv, hashlib,sys,gzip
from pathlib import Path
from statistics import mean
from reef_analysis import write, dump, sha
HERE=Path(__file__).resolve().parent
SEEDS=[103,211,307,419,523,631,743,857]
NEW=['learn_hge','energy_hge','learn_ptr','learn_mappo','plain_hge','energy_ptr','predict_hge','prior_hge','predict_ptr','predict_mappo']
ARMS=['predict_hge','hge','ptr','mappo','ippo','a2c','rule','prior_hge','predict_ptr','predict_mappo','energy_hge','learn_hge','off_predict_hge','learn_mappo','learn_ptr','energy_ptr']
FIELDS='steps alive allAlive transfers overlap atRisk missed shortfall spilled avoidable rescued suicide opportunities repeatedWhenMissed'.split()
PANELS=['replay','heldout']
PLAYS=['normal','sample']
SIZES=[4,8]
def path_for(root,arm,s):
    if arm=='rule':return None
    if arm in ('mappo','ptr','ippo','hge','a2c'):
        d='shoal-a2c' if arm=='a2c' else 'shoal-v1' if s<500 else 'shoal-check'
        return root.parent/d/f'{arm}-{s}'/'final.pt'
    return root/(arm.removeprefix('off_')+'-'+str(s))/'final.pt'

def train_check(root,dest):
    logs=[];actors={};initial={};stats=[]
    for a in NEW:
        for s in SEEDS:
            path=root/f'{a}-{s}'
            cfg=json.loads((path/'config.json').read_text())
            assert (cfg['arm'],cfg['seed'],cfg['batch'],cfg['ticks'],cfg['updates'])==(a,s,64,24,80)
            assert initial.setdefault((a.split('_')[1],s),cfg['coreInit'])==cfg['coreInit']
            if a=='plain_hge':
                assert (path/'plain.json').read_bytes()==path_for(root,'hge',s).with_name('actor.json').read_bytes()
            history=list(map(json.loads,(path/'progress.jsonl').read_text().splitlines()))
            assert [r['update'] for r in history]==list(range(1,81)) and all(r['events']>0 for r in history)
            for row in history:logs.append(dict(arm=a,train=s,**row))
            stats.append(dict(**cfg,maxErr=max(r['lpError'] for r in history),
                              sha=sha((path/'final.pt').read_bytes()),elapsed=history[-1]['elapsed']))
            if a=='predict_hge':actors[str(s)]=json.loads((path/'actor.json').read_text())
    assert max(z['lpError'] for z in logs)<.0002
    write(dest/'training.csv',logs);write(dest/'checkpoints.csv',stats)
    dump(dest/'actors.json',actors)
    return max(z['lpError'] for z in logs if z['arm']=='predict_hge')
def read_result(path,s,arm):
    with path.open() as f:
        header=f.readline().strip().split(',')
        assert header==['arm','train','panel','players','pick','world','key',*FIELDS]
        lines=f.readlines()
    assert len(lines)==8192
    for j in range(8):
        panel=PANELS[j//4]
        p=SIZES[(j//2)%2]
        pick=PLAYS[j%2]
        base=(99001 if panel=='heldout' else (59001 if s<500 else 79001))+100*p
        expected=f'{arm},{s},{panel},{p},{pick},'
        for i,line in enumerate(lines[j*1024:j*1024+1024]):
            assert line.startswith(expected+f'{i},{base+i//128},'), (path,j,i,line[:50])
    z=np.loadtxt(lines,usecols=range(7,len(header)),delimiter=',',dtype='float64')
    assert np.isfinite(z).all()
    assert (z>=0).all() and (z[:,0]<=24).all() and (z[:,2]<=z[:,1]).all() and (z[:,1]<=1).all()
    assert (z[:,3]<=z[:,12]).all() and (z[:,4]<=z[:,3]).all() and (z[:,9]<=z[:,4]).all()
    assert (z[:,6]<=z[:,7]).all() and (z[:,5]==z[:,7]+z[:,10]).all()
    return z.reshape(2,2,2,1024,-1)
def aggregate(z):
    m=z.reshape(-1,len(FIELDS)).mean(0)
    return dict(n=z.reshape(-1,len(FIELDS)).shape[0],**dict(zip(FIELDS,m.tolist())),
                repeat_rate=float(m[4]/m[3]),miss_rate=float(m[6]/m[5]),at_risk_mortality=float(m[7]/m[5]),
                sent_rate=float(m[3]/m[12]),repeat_spare_rate=float(m[9]/m[3]))
def comparisons(mats,n,pick):
    # Independent bootstrap of training seeds and held-out worlds. Pair all methods and
    # preserve common worlds across all 8 policies. New panel only (replay has two seed sets).
    rng=np.random.default_rng(1216)
    a,b=8,1024
    w=rng.multinomial(a,np.full(a,1/a),8192)/a
    v=rng.multinomial(b,np.full(b,1/b),8192)/b
    rows=[]
    for ref in ['predict_hge','prior_hge','predict_ptr','predict_mappo']:
        for arm in (ARMS[1:] if ref=='predict_hge' else [dict(prior_hge='hge',predict_ptr='ptr',predict_mappo='mappo')[ref]]):
            x,y=mats[ref],mats[arm]
            diff=x[:,:,0]-y[:,:,0]
            assert diff.shape==(8,1024)
            sample=((v@diff.T)*w).sum(1)
            lo,hi=np.quantile(sample,[.025,.975])
            d=float(diff.mean())
            ag,bg=aggregate(x),aggregate(y)
            rows.append(dict(players=n,pick=pick,model=ref,baseline=arm,mean=ag['steps'],baseline_mean=bg['steps'],
                delta=d,relative_pct=100*d/bg['steps'],ci95_lo=lo,ci95_hi=hi,
                train_wins=int((diff.mean(1)>0).sum()),repeat_pp=100*(ag['repeat_rate']-bg['repeat_rate']),
                miss_pp=100*(ag['miss_rate']-bg['miss_rate']),alive_pp=100*(ag['alive']-bg['alive']),
                all_alive_pp=100*(ag['allAlive']-bg['allAlive'])))
    return rows
def main():
    root=Path(sys.argv[1]);dest=HERE.parent/'results/coord'
    dest.mkdir(parents=True,exist_ok=True)
    err=train_check(root,dest)
    print('training checked, max rollout error for primary',err,flush=True)
    records={};gpus=set();checks=0
    stage=root/'eval-main'
    reused=(root/'controls').exists()
    fixed=['hge','ptr','mappo','ippo','a2c','rule','prior_hge','energy_hge','energy_ptr']
    audit_source={}
    for arm in ARMS:
        reuse=reused and arm in fixed
        run_stage=root/'controls/eval-main' if reuse else stage
        source_dir=root/'controls/src' if reuse else HERE
        tmp=[]
        for seed in SEEDS:
            p=run_stage/f'{arm}-{seed}.csv'
            m=json.loads(p.with_suffix('.json').read_text())
            assert (m['arm'],m['seed'],m['rows'])==(arm,seed,8192)
            for name,h in m['code'].items():
                assert sha((source_dir/name).read_bytes())==h
                if name in ('coord_eval.py','shoal.py','hge.py'):assert sha((HERE/name).read_bytes())==h
            assert audit_source.setdefault(arm,m['code'])==m['code']
            if arm!='rule':assert sha(path_for(root,arm,seed).read_bytes())==m['sha']
            checks+=m['verified']
            gpus.add(m['gpu'])
            tmp.append(read_result(p,seed,arm))
        records[arm]=np.stack(tmp)
    assert checks==5*8*4096
    assert len(list(stage.glob('*.csv')))==len(SEEDS)*(len(ARMS)-len(fixed)*int(reused))
    for k in ['rule']:
        assert np.array_equal(records[k][0,1],records[k][-1,1])
        assert np.array_equal(records[k][:,:,:,0],records[k][:,:,:,1])
    paired=[];byseed=[];summary=[]
    for ip,panel in enumerate(PANELS):
        for j,n in enumerate(SIZES):
            for k,pick in enumerate(PLAYS):
                mats={a:z[:,ip,j,k] for a,z in records.items()}
                for arm,z in mats.items():
                    meta=dict(panel=panel,players=n,pick=pick,arm=arm)
                    for s,m in zip(SEEDS,z):byseed.append(dict(**meta,train=s,**aggregate(m)))
                    groups={'all':z} if ip==1 else {'first':z[:4],'check':z[4:]}
                    for block,t in groups.items():
                        summary.append(dict(**meta,block=block,**aggregate(t)))
                if ip==1:paired.extend(comparisons(mats,n,pick))
    count=sum(z.size//len(FIELDS) for z in records.values())
    dump(dest/'audit.json',dict(arms=ARMS,seeds=SEEDS,players=SIZES,picks=PLAYS,metrics=FIELDS,
         dimensions=['train','panel','players','pick','world','metric'],panels=PANELS,
         worldsPerCell=1024,allRows=count,oldExact=checks,originalActorsIdentical=8,trainingBudgetEach=80*64*2*24,
         maxPrimaryError=err,devices=sorted(gpus),codeByArm=audit_source,reusedArms=fixed if reused else []))
    write(dest/'summary.csv',summary);write(dest/'by_seed.csv',byseed);write(dest/'paired.csv',paired)
    np.savez_compressed(dest/'worlds.npz',**{a:v.astype('float32') for a,v in records.items()})
    for v in summary:
        if v['panel']=='heldout' and v['arm'] in ARMS[:10]:
            print(v['players'],v['pick'],v['arm'],*[round(v[q],4) for q in ['steps','repeat_rate','miss_rate','alive','allAlive']])
    print('done',count,'exact previous outcomes',checks,'devices',len(gpus))
if __name__=='__main__':main()
