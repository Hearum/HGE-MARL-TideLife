"""Paired summaries for simultaneous teams evaluated on identical food and physiology."""
from reef_analysis import paired, base, trains, write, dump, sha
from pathlib import Path
import json, csv, sys, numpy as np

check='--confirm' in sys.argv
if check:trains=[523,631,743,857]
dest=base/('results/shoal-check' if check else 'results/shoal')
dest.mkdir(parents=True,exist_ok=True)
runs=Path(sys.argv[1])
arms=['hge','mappo','ippo','ptr']
modes={a:(a,trains,'normal') for a in arms}
for a in arms:
    if check:
        modes[a+'sample']=(a,trains,'sample')
        continue
    modes[a+'Mix']=(a,[0],'mix')
    for k in ['sample','refund']+(['shuffle'] if a in ['hge','mappo'] else []):
        modes[a+k]=(a,trains,k)
for k in ([] if check else ['pass','random','lowest']):modes[k]=('rules',[0],k)
metrics=['steps','alive','allAlive','transfers','overlap']
data={}
rows=[]
learning=[]
actors={}
for path in sorted(runs.glob('*-*')):
    if not path.is_dir():continue
    a,r=path.name.split('-')
    s=int(r)
    if s:
        cfg=json.loads((path/'config.json').read_text())
        assert bool(cfg.get('confirm'))==check
        assert (cfg['arm'],cfg['seed'],cfg['updates'],cfg['batch'])==(a,s,80,64)
        log=[json.loads(v) for v in (path/'progress.jsonl').read_text().splitlines()]
        assert [x['update'] for x in log]==list(range(1,81))
        learning.extend(dict(arm=a,train=s,**v) for v in log)
        actors[path.name]=json.loads((path/'actor.json').read_text())
    for file in (['scores.csv','extra.csv'] if s and not check else ['scores.csv']):
        with (path/file).open() as f:
            for row in csv.DictReader(f):
                n,i=int(row['players']),int(row['world'])
                key=(n,a,s,row['probe'],i)
                assert key not in data and row['arm']==a and row['train']==r
                v=[float(row[m]) for m in metrics]
                assert 0<=v[0]<=24 and 0<=v[2]<=v[1]<=1 and 0<=v[4]<=v[3]<=24*n
                if row['probe']=='pass': assert v[3]==0
                if row['probe']=='refund':assert v[4]==0
                data[key]=v
                rows.append(row)
assert len(actors)==16
summary={}
for n in (4,8):
    group={}
    mats={}
    for m,(a,runs_,k) in modes.items():
        z=np.array([[data.pop((n,a,r,k,i)) for i in range(1024)] for r in runs_])
        mats[m]=z[:,:,0]
        stats=dict(zip(metrics,z.mean((0,1)).tolist()))
        stats.update(n=z.shape[0]*z.shape[1],byTrain=z[:,:,0].mean(1).tolist(),
                     duplicate=stats['overlap']/stats['transfers'] if stats['transfers'] else None)
        group[m]=stats
    for m,(a,runs_,k) in modes.items():
        ref='hge' if k in ('normal','pass','random','lowest') else 'hgeMix' if k=='mix' else a
        if m!=ref:group[m].update(ref=ref,diff=paired(mats[ref]-mats[m]))
        if k in ('sample','refund') and a!='hge':
            group[m]['headToHead']=paired(mats['hge'+k]-mats[m])
    summary[str(n)]=group
assert not data
dump(dest/'summary.json',dict(n=len(rows),data=summary,
    engine=sha((base/'rl/shoal.py').read_bytes()+(base/'rl/hge.py').read_bytes())))
write(dest/'learning.csv',learning)
write(dest/'worlds.csv',rows)
dump(dest/'actors.json',actors)
print('verified',len(rows),'teams')
for k,v in summary.items():
    print(k)
    for m,r in v.items():
        print(m,*[round(r[p],3) for p in ('steps','alive','transfers','overlap')],
              *[round(val,2) for val in list(r.get('headToHead',r.get('diff',{})).values())[:3]])
