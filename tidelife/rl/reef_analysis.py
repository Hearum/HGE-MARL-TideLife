"""Validate a complete factorial design before publishing. Python 3 + NumPy."""
import csv, itertools, hashlib, json, sys
from pathlib import Path
from statistics import mean
import numpy as np

base=Path(__file__).resolve().parents[1]
trains=[103,211,307,419]
tests=list(range(41001,41009))
waters=['clear','murky','famine','dark']
arms=['hge','mappo','ippo','ptr','hgeSelf','mappoSelf']
def sha(x):return hashlib.sha256(x).hexdigest()
def write(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
def dump(path,x):path.write_text(json.dumps(x,allow_nan=False,separators=(',',':'))+'\n')
from functools import lru_cache
@lru_cache(maxsize=2)
def weights(a,b):
    rng=np.random.default_rng(1216)
    return rng.multinomial(a,np.ones(a)/a,8192)/a,rng.multinomial(b,np.ones(b)/b,8192)/b

def paired(diff):
    """Resample both axes independently while preserving cell and treatment pairing."""
    delta=diff.mean()
    a,b=diff.shape
    w,v=weights(a,b)
    sample=np.einsum('ij,jk,ik->i',w,diff,v)
    assert np.isfinite(sample).all()
    lo,hi=np.quantile(sample,[.025,.975])
    return dict(delta=float(delta),lo=float(lo),hi=float(hi),byTrain=diff.mean(1).tolist())

def main():
    runs,folder=map(Path,sys.argv[1:3])
    probes=Path(sys.argv[3]) if len(sys.argv)>3 else None
    ticks=240 if probes else 3600
    dest=base/('results/reef' if probes else 'results/reef-long')
    dest.mkdir(parents=True,exist_ok=True)
    actors,files,training,worlds,states={}, {},[],{},{}
    seeds=set()
    for r in trains:
        init={}
        for arm in arms:
            name=f'{arm}-{r}'
            p=runs/name
            config=json.loads((p/'config.json').read_text())
            assert config['arm']==arm and config['seed']==r and config['updates']==36 and config['ticks']==240
            raw=(p/'actor.json').read_bytes()
            actors[name]=json.loads(raw)
            files[arm,r]=sha(raw)
            init[arm]=json.loads((p/'init.json').read_text())
            assert init[arm][:3]==init['hge'][:3]
            if arm.endswith('Self'):assert init[arm]==init[arm[:-4]]
            logs=[json.loads(s) for s in (p/'progress.jsonl').read_text().splitlines()]
            assert [u['update'] for u in logs]==list(range(1,37))
            for j,u in enumerate(logs):
                assert u['seeds']==[100000+1000*r+4*j+i for i in range(4)]
                seeds.update(u['seeds'])
                assert all(not sum(h[4:]) for i,h in enumerate(u['hist']) if (i+j)%2==0)
                assert sum(map(sum,u['hist']))==u['heads'][3]['n']
                training.append(dict(arm=arm,train=r,update=j+1,steps=960,decisions=sum(v['n'] for v in u['heads']),
                    offers=u['heads'][3]['n'],multi=sum(sum(h[2:]) for h in u['hist']),
                    maxErr=max(v['err'] for v in u['heads']),rmst=mean(u['life']),population=mean(u['counts']),
                    entropy=u['heads'][3]['entropy'],elapsed=u['elapsed']))
    assert len(seeds)==576 and not seeds.intersection(tests)
    err=max(v['maxErr'] for v in training)
    assert err<.0002
    engine=sha(b''.join((base/p).read_bytes() for p in ['ecology.mjs','six.mjs','reef.mjs']))
    settings=list(itertools.product([4,8],waters,tests))
    expected={(p,w,s,a,t,'main') for p,w,s in settings for a in arms for t in trains+([0] if a in ['hge','mappo'] else [])}
    if probes:
        expected.update((p,w,s,a,t,k) for p,w,s in settings for a in ['hge','mappo'] for t in trains for k in ['noGive','noSeek'])
    for d in ([folder,probes] if probes else [folder]):
        for path in sorted(d.glob('*.json')):
            v=json.loads(path.read_text())
            p,w,s,a,t,k=v['players'],v['climate'],v['seed'],v['arm'],v['run'],v.get('probe','main')
            key=p,w,s,a,t,k
            assert (d==folder)==(k=='main')
            assert key in expected and key not in worlds,key
            assert v.get('ticks',3600)==ticks and v['engine']==engine and v['sha']==[files[a,r] for r in ([t] if t else trains)]
            assert states.setdefault(s,v['signature'])==v['signature']
            assert not sum(v['hist'][p:]) and v['snap'][-1][5]==v['alive']
            assert v['short']['rmst']==v['rmst']
            assert sum(v['hist'])==sum(v['mates'])==sum(v['actions']['give'])
            assert v['actions']['give'][1]==v['alert']+v['aid']==sum(v['actions'][k][1] for k in ('kin','out'))
            if k=='noGive':assert v['actions']['give'][1]==0
            if k=='noSeek':assert v['actions']['seek'][1]==v['warned']==v['receive']==0
            worlds[key]=v
    assert expected==set(worlds),(len(expected),len(worlds),list(expected-set(worlds))[:3])
    assert len(set(states.values()))==len(tests)
    fields='players climate seed arm run alive rmst at120 birth dead eaten aid alert receive warned extinct pop signature'.split()
    def record(v):
        a=v['actions']
        return {**{k:v[k] for k in fields},'probe':v.get('probe','main'),'families':v['found'][-1],
                'offers':sum(v['hist']),'give':a['give'][1],'asked':a['seek'][1],'kin':a['kin'][1],'other':a['out'][1],
                **{f'candidates{i}':v['hist'][i] for i in range(1,8)},**{f'kinCandidates{i}':v['mates'][i] for i in range(8)},
                **{f't{(i+1)*ticks//10}':a[5] for i,a in enumerate(v['snap'])}}
    def aggregate(group):
        hist=np.array([v['hist'] for v in group]).sum(0)
        mates=np.array([v['mates'] for v in group]).sum(0)
        acts={k:np.array([v['actions'][k] for v in group]).sum(0) for k in ('kin','out','give','seek','guard','share')}
        def fraction(a,b):return float(a/b) if b else None
        def rate(k):return fraction(acts[k][1],sum(acts[k]))
        return dict(n=len(group),curve=[520]+[mean(v['snap'][j][5] for v in group) for j in range(10)],
            hist=hist.tolist(),mates=mates.tolist(),avgPeers=fraction(hist@np.arange(8),hist.sum()),
            multi=fraction(sum(hist[2:]),hist.sum()),twoKin=fraction(sum(mates[2:]),hist.sum()),
            full=fraction(sum(v['hist'][v['players']-1] for v in group),hist.sum()),
            families=mean(v['found'][-1] for v in group),loss=sum(v['alive']==0 for v in group),
            giveRate=rate('give'),seekRate=rate('seek'),kinRate=rate('kin'),outRate=rate('out'),
            kin=float(acts['kin'][1]/len(group)),other=float(acts['out'][1]/len(group)),sent=float(acts['give'][1]/len(group)),
            zero=sum(v['actions']['give'][1]==0 for v in group),
            **{k:mean(v[k] for v in group) for k in ['alive','rmst','at120','birth','dead','alert','aid','receive','warned','eaten']})
    design={a:(a,trains,'main') for a in arms}
    for a in ['hge','mappo']:
        design[a+'XP']=(a,[0],'main')
        if probes:
            for k in ['noGive','noSeek']:design[a+k]=(a,trains,k)
    data={}
    for cap in ['all',4,8]:
        data[str(cap)]={}
        for env in ['all']+waters:
            selected=[(p,w) for p in [4,8] for w in waters if cap in ('all',p) and env in ('all',w)]
            subset={m:[[[worlds[p,w,s,a,t,k] for p,w in selected] for s in tests] for t in runs_]
                    for m,(a,runs_,k) in design.items()}
            out={}
            for m,rows in subset.items():
                out[m]=aggregate([v for row in rows for col in row for v in col])
                ref=('mappo' if m.startswith('mappo') and 'no' in m else 'hgeSelf' if m=='mappoSelf' else
                     'hgeXP' if m.endswith('XP') else 'hge')
                if m==ref:continue
                def cell(method,metric):
                    return np.array([[mean(v[metric] for v in col) for col in row] for row in subset[method]])
                out[m]['ref']=ref
                out[m]['diff']={k:paired(cell(ref,k)-cell(m,k)) for k in ['alive','rmst']}
            data[str(cap)][env]=out
    write(dest/'worlds.csv',[record(worlds[k]) for k in sorted(worlds)])
    write(dest/'learning.csv',training)
    dump(dest/'actors.json',actors)
    dump(dest/'summary.json',dict(engine=engine,ticks=ticks,n=len(worlds),maxErr=err,trainingSeeds=trains,
        tests=tests,trainSteps=34560,decisions=sum(v['decisions'] for v in training),data=data))
    print('ok',ticks,len(worlds),'error',err)
if __name__=='__main__':main()
