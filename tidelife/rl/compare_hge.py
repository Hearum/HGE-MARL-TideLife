"""Generate the pairwise HGE report from archived and newly evaluated scores."""
from reef_analysis import base, trains, tests, waters, write, paired
import numpy as np
import itertools, csv, json
from collections import defaultdict

dest=base/'results'
rows=[]
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def add(task,setting,metric,model,other,h,b,unit,runs,ci=None):
    delta=h-b
    if ci:assert abs(delta-ci['delta'])<1e-7
    def fmt(x):return round(float(x),6)
    rows.append(dict(task=task,protocol=setting,metric=metric,ours=model,baseline=other,
                     ours_mean=fmt(h),base_mean=fmt(b),delta=fmt(delta),delta_unit=unit,
                     relative_pct=fmt(100*delta/b) if b and unit!='pp' else '',
                     ci95_lo=fmt(ci['lo']) if ci else '',ci95_hi=fmt(ci['hi']) if ci else '',train_seeds=runs))

data=defaultdict(dict)
for r in read(base.parent/'hge-marl/results/comparison.csv'):
    t,p,k=r['task'],r['source'],r['metric']
    if t.startswith('v74'):continue
    if p=='archive_gpu' or p=='archive_zeroed_eval' or (p=='retrained_gpu' and t=='sts2_real_v2'):
        if int(r['count'])==3:data[t,p,k][r['arm']]=float(r['mean'])
for (t,p,k),d in data.items():
    for a,x in d.items():
        if a!='hge_marl':add(t,p,k,'hge_marl',a,d['hge_marl'],x,'pp' if k in ['clr','win_pct'] else 'points',3)

short=read(dest/'reef/worlds.csv')+read(dest/'extra/reef.csv')
grid={(int(v['players']),v['climate'],int(v['run']),int(v['seed']),v['arm'],v['probe']):v for v in short}
assert len(grid)==len(short)==3456
for n in [4,8]:
    for w in ['all']+waters:
        env=waters if w=='all' else [w]
        for key,unit in [('alive','individuals'),('rmst','ticks')]:
            def matrix(a,probe='main',runs=trains):
                return np.array([[[float(grid[n,c,r,s,a,probe][key]) for c in env] for s in tests] for r in runs]).mean(2)
            for suffix in ['','Self']:
                h=matrix('hge'+suffix)
                for arm in (['mappo','ippo','a2c'] if suffix else ['mappo','ippo','a2c','ptr']):
                    b=matrix(arm+suffix)
                    add(f'reef-{n}-{w}','individual' if suffix else 'group',key,'hge'+suffix,arm+suffix,h.mean(),b.mean(),unit,4,paired(h-b))
            if w=='all':
                for k in ('noGive','noSeek'):
                    h=matrix('hge');b=matrix('hge',k)
                    add(f'reef-{n}-{w}','intervention',key,'hge',k,h.mean(),b.mean(),unit,4,paired(h-b))
                h=matrix('hge',runs=[0]);b=matrix('mappo',runs=[0])
                add(f'reef-{n}-{w}','mix',key,'hge','mappo',h.mean(),b.mean(),unit,4,paired(h-b))

teamdata=read(dest/'extra/team.csv')
for folder,training in [('shoal',trains),('shoal-check',[523,631,743,857])]:
    d=read(dest/folder/'worlds.csv')+[v for v in teamdata if int(v['train']) in training]
    bycell={(v['arm'],int(v['players']),v['probe'],int(v['train']),int(v['world'])):float(v['steps']) for v in d}
    assert len(bycell)==len(d)
    for n in [4,8]:
        def block(a,k,runs=training):
            return np.array([[bycell[a,n,k,t,i] for i in range(1024)] for t in runs])
        for k in ('normal','sample'):
            h=block('hge',k)
            for arm in ('mappo','ippo','a2c','ptr'):
                b=block(arm,k)
                add(f'{folder}-{n}',k,'life','hge',arm,h.mean(),b.mean(),'ticks',4,paired(h-b))
        if folder=='shoal':
            for k in ['pass','random','lowest','shuffle']:
                h=block('hge','normal')
                b=block('hge',k) if k=='shuffle' else block('rules',k,[0])
                add(f'{folder}-{n}','normal','life','hge',k,h.mean(),b.mean(),'ticks',4,paired(h-b))
            h=block('hge','mix',[0]);b=block('mappo','mix',[0])
            add(f'{folder}-{n}','mix','life','hge','mappo',h.mean(),b.mean(),'ticks',4,paired(h-b))

assert len(set(tuple(row[k] for k in ['task','protocol','metric','baseline']) for row in rows))==len(rows)
write(dest/'hge_comparison.csv',rows)
for row in rows:
    if row['task'].startswith('shoal-check') or ('-all' in row['task'] and row['metric']=='alive') or row['task'].startswith('sts2') and row['baseline']=='ippo':
        print(row['task'],row['protocol'],row['baseline'],*[round(row[k],3) for k in ('ours_mean','base_mean','delta')],row['relative_pct'],row['ci95_lo'],row['ci95_hi'])
print('verified',len(rows),'comparisons')
