"""Validate paired test coverage, export all checkpoints for replay and summarize crossed seeds."""
from pathlib import Path
import sys, hashlib, json, csv, statistics, itertools, random
from statistics import mean
BASE=Path(__file__).resolve().parents[1]
dest=BASE/'results/six'
dest.mkdir(parents=True,exist_ok=True)
trains=[103,211,307,419]
tests=list(range(31001,31009))
climates=['clear','murky','famine','dark']
algos=['a2c','ippo','mappo','pair']
fixed=['solo','open','kin','reciprocal','rider']
def write(name,items):
    with (dest/name).open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(items[0]))
        writer.writeheader();writer.writerows(items)
def dump(name,value):
    (dest/name).write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
def sha(x):return hashlib.sha256(x).hexdigest()
runs=Path(sys.argv[1])
models,files,learning={}, {},[]
envseeds=set()
for r in trains:
    start=sha((runs/f'pair-{r}/init.json').read_bytes())
    for a in algos+['init']:
        d=runs/f'{"pair" if a=="init" else a}-{r}'
        assert sha((d/'init.json').read_bytes())==start
        raw=(d/('init.json' if a=='init' else 'actor.json')).read_bytes()
        files[r,a]=sha(raw)
        models[f'{a}-{r}']=json.loads(raw)
        if a=='init':continue
        info=json.loads((d/'config.json').read_text())
        assert info['arm']==a and info['seed']==r and info['ticks']==240 and info['updates']==36
        series=[json.loads(l) for l in (d/'progress.jsonl').read_text().splitlines()]
        assert [u['update'] for u in series]==list(range(1,37))
        for j,u in enumerate(series):
            assert u['seeds']==list(range(100000+r*1000+4*j,100000+r*1000+4*j+4))
            envseeds.update(u['seeds'])
            learning.append(dict(arm=a,train=r,update=j+1,worlds=4,steps=960,decisions=sum(x['n'] for x in u['heads']),
                maxErr=max(x['err'] for x in u['heads']),rmst=mean(u['life']),population=mean(u['counts']),
                elapsed=u['elapsed']))
assert not set(tests)&envseeds and len(envseeds)==576
assert max(x['maxErr'] for x in learning)<.0002
write('learning.csv',learning)
dump('actors.json',models)
print('verified training decisions',sum(x['decisions'] for x in learning),'max error',max(x['maxErr'] for x in learning))
if len(sys.argv)<3:sys.exit()
code=sha((BASE/'ecology.mjs').read_bytes()+(BASE/'six.mjs').read_bytes())
rows={};states={}
if len(sys.argv)!=4:raise ValueError('train directory, main directory, probe directory required')
for p in itertools.chain(Path(sys.argv[2]).glob('*.json'),Path(sys.argv[3]).glob('*.json')):
    z=json.loads(p.read_text())
    a,r,c,seed,control=(z[k] for k in ('model','run','climate','seed','control'))
    assert code==z['code'] and z['sha']==files.get((r,a))
    states.setdefault(seed,set()).add(z['signature'])
    assert z['alive']==520+z['birth']-z['dead']==z['snap'][-1][-1]
    assert z['rmst']==z['rm']/520 and z['rmst']<=240 and (z['alive']==0)==bool(z['extinct'])
    assert len(z['snap'])==10 and all(len(t)==6 for t in z['snap'])
    assert z['aid']+z['alert']==z['actions']['give'][1] or control!='learn'
    name=a if control=='learn' else ('native.' if a=='native' else 'swap.')+control
    name=z.get('mask',name)
    key=(name,r,c,seed)
    assert key not in rows
    out={k:v for k,v in z.items() if k not in ['actions','actionsAt240','snap','found','short','sha','code','mask']}
    out['arm']=name
    for t,arr in enumerate(z['snap']):out[f'y{t+1}']=arr[5]
    for k in ['seek','kin','out','guard','share','give']:
        for pre,records in [('',z['actions']),('early_',z['actionsAt240'])]:
            out[pre+k+'Yes']=records[k][1]
            out[pre+k+'Total']=sum(records[k])
    for i,val in enumerate(z['actions']['sym']):out['sym'+str(i)]=val
    rows[key]=out
arms=['pair','mappo','ippo','a2c','init']+['swap.'+n for n in fixed]+['native.'+n for n in fixed]
arms+=['noGive','noTag','noHistory']
def runs_for(a):return [0] if a.startswith('native.') else trains
target={(a,r,c,s) for a in arms for r in runs_for(a) for c,s in itertools.product(climates,tests)}
assert set(rows)==target and len(rows)==1824,(len(rows),list(target-set(rows))[:6])
assert len(states)==8 and all(len(v)==1 for v in states.values())
write('worlds.csv',[rows[k] for k in sorted(rows)])
report=dict(engine=code,main=1440,probes=384,train=trains,seeds=tests,worlds=len(rows),perModel=34560,
            learned=sum(x['decisions'] for x in learning),data={})
rng=random.Random(941)
# Crossed training seeds and held-out world seeds. The four climates are fixed strata.
resamples=[(rng.choices(range(4),k=4),rng.choices(range(8),k=8)) for _ in range(3000)]
def paired(a,b,env,metric):
    x=[[mean(rows['pair',r,c,s][metric]-rows[b,r if not b.startswith('native.') else 0,c,s][metric] for c in env) for s in tests] for r in trains]
    d=[sum(row)/8 for row in x]
    draws=sorted(sum(x[i][j] for i in train for j in test)/32 for train,test in resamples)
    return dict(delta=mean(d),lo=draws[75],hi=draws[2924],seedDelta=d)
for c in ['all']+climates:
    env=climates if c=='all' else [c]
    data=report['data'][c]={}
    for a in arms:
        obs=[rows[a,r,k,s] for r in runs_for(a) for k,s in itertools.product(env,tests)]
        g=data[a]={field:mean(z[field] for z in obs) for field in ['rmst','s120','count240','alive','alert','aid','receive','warned','birth','ownBorn','share10','personTime','families10']}
        g['n']=len(obs);g['loss']=sum(bool(z['extinct']) for z in obs)
        g['survival']=mean(z['extinct'] or 3600 for z in obs)
        g['curve']=[520]+[mean(row['y'+str(i)] for row in obs) for i in range(1,11)]
        for pref in ('','early_'):
            for k in ['seek','kin','out','guard','share','give']:
                total=sum(row[pref+k+'Total'] for row in obs)
                g[pref+k+'Rate']=sum(row[pref+k+'Yes'] for row in obs)/total if total else None
        g['ends']=[mean(row['alive'] for row in obs if row['run']==r) for r in runs_for(a)]
        if a!='pair':
            g['diff']={k:paired('pair',a,env,k) for k in ('rmst','alive')}
        if c=='all' or a in ('pair','mappo','swap.kin','native.kin'):
            print(c,a,*(round(g[k],2) for k in ('rmst','alive','loss','alert','aid','families10')), [round(g[k]*100,2) if g[k]!=None else '-' for k in ('kinRate','outRate','seekRate')])
dump('summary.json',report)
