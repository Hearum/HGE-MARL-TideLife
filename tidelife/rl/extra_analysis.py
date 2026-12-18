"""Validate the additional TideLife controls without altering the original summaries."""
from reef_analysis import base, trains, tests, waters, sha, write, dump
from pathlib import Path
import csv,json,sys,itertools
out=base/'results/extra'
out.mkdir(exist_ok=True,parents=True)
root,test,teams=map(Path,sys.argv[1:4])
arms=['a2c','a2cSelf','ippoSelf']
learning=[]
actors={}
hashes={}
for r in trains:
    init={}
    for a in arms:
        p=root/f'{a}-{r}'
        cfg=json.loads((p/'config.json').read_text())
        assert (cfg['seed'],cfg['arm'],cfg['updates'],cfg['ticks'])==(r,a,36,240)
        init[a]=json.loads((p/'init.json').read_text())
        assert init['a2c']==init[a]
        raw=(p/'actor.json').read_bytes()
        actors['reef-'+p.name]=json.loads(raw)
        hashes[a,r]=sha(raw)
        log=[json.loads(x) for x in (p/'progress.jsonl').read_text().splitlines()]
        assert [v['update'] for v in log]==list(range(1,37))
        for j,v in enumerate(log):
            assert v['seeds']==[100000+1000*r+4*j+i for i in range(4)]
            err=max(h['err'] for h in v['heads'])
            assert err<.0002
            learning.append(dict(task='reef',arm=a,train=r,update=j+1,decisions=sum(h['n'] for h in v['heads']),elapsed=v['elapsed']))
with (base/'results/reef/worlds.csv').open() as f:
    states={int(v['seed']):v['signature'] for v in csv.DictReader(f)}
engine=json.loads((base/'results/reef/summary.json').read_text())['engine']
expected=set(itertools.product(arms,trains,tests,waters,[4,8]))
rows=[]
for file in sorted(test.glob('*.json')):
    v=json.loads(file.read_text())
    a,r,s,w,n=v['arm'],v['run'],v['seed'],v['climate'],v['players']
    expected.remove((a,r,s,w,n))
    assert v['ticks']==240 and v['sha']==[hashes[a,r]] and states[s]==v['signature'] and v['engine']==engine
    rows.append({k:v[k] for k in 'players climate seed arm run alive rmst birth dead eaten aid alert receive warned extinct signature probe'.split()})
assert not expected
write(out/'reef.csv',rows)
rows=[]
seeds=trains+[523,631,743,857]
expected=set(itertools.product(seeds,[4,8],['normal','sample'],range(1024)))
for r in seeds:
    p=teams/f'a2c-{r}'
    config=json.loads((p/'config.json').read_text())
    assert (config['seed'],config['arm'],config['updates'],config['batch'],config['confirm'])==(r,'a2c',80,64,r>=500)
    actors['team-'+p.name]=json.loads((p/'actor.json').read_text())
    log=[json.loads(x) for x in (p/'progress.jsonl').read_text().splitlines()]
    assert [v['update'] for v in log]==list(range(1,81))
    for j,v in enumerate(log):
        learning.append(dict(task='team',arm='a2c',train=r,update=j+1,decisions=v['events'],elapsed=v['elapsed']))
    with (p/'scores.csv').open() as f:
        for v in csv.DictReader(f):
            assert v['train']==str(r) and v['arm']=='a2c' and 0<=float(v['steps'])<=24
            expected.remove((r,int(v['players']),v['probe'],int(v['world'])))
            rows.append(v)
assert not expected
write(out/'team.csv',rows)
write(out/'learning.csv',learning)
dump(out/'actors.json',actors)
print('verified 768 reef and',len(rows),'fixed-team runs')
