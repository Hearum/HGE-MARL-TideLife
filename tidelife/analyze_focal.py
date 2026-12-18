"""Post-hoc, paired interventions on the focal group, reusing the mixed control."""
from pathlib import Path
from itertools import product
from statistics import mean, median
import sys, csv, json, random
from analyze import save

dest=Path(__file__).resolve().parent/'results'
base=json.loads((dest/'summary.json').read_text())
n=base['seeds']
seeds=range(7181,7181+n)
with (dest/'worlds.csv').open() as f:
    controls={(int(x['seed']),x['climate']):x for x in csv.DictReader(f) if x['policy']=='mixed'}
with (dest/'clans.csv').open() as f:
    kin={(int(x['seed']),x['climate']):x for x in csv.DictReader(f) if x['clan']=='kin'}
rows={}
for file in sorted(Path(sys.argv[1]).glob('*.jsonl')):
    for line in file.read_text().splitlines():
        z=json.loads(line)
        k=z['seed'],z['climate'],z['policy']
        assert k not in rows and z['signature']==controls[k[:2]]['signature'] and z['hash']==base['hash']
        assert z['tick']==3600 and z['alive']==z['counts'][-1] and z['alive']==520+z['birth']-z['dead']
        if z['policy']=='rider':
            assert z['alert']==z['aid']==0
        z.update({'year'+str(i):v for i,v in enumerate(z.pop('counts'))})
        rows[k]=z
assert set(rows)==set(product(seeds,('clear','murky'),('rider','open')))
save(dest/'focal.csv',[rows[i] for i in sorted(rows)])
r=random.Random(7181)
resamples=[r.choices(range(n),k=n) for _ in range(4000)]
out={}
for c in ('clear','murky'):
    out[c]={}
    for p in ('kin','rider','open'):
        arr=[kin[s,c] if p=='kin' else rows[s,c,p] for s in seeds]
        out[c][p]=record={}
        for field in ('rmst','alive','personTime'):
            values=[float(z[field]) for z in arr]
            ds=[float(kin[s,c][field])-v for s,v in zip(seeds,values)]
            boot=sorted(sum(ds[i] for i in b)/n for b in resamples)
            record[field]=dict(avg=mean(values),median=median(values),diff=mean(ds),lo=boot[100],hi=boot[3899],wins=sum(d>0 for d in ds))
        record['extinct']=sum(bool(int(z['extinct'])) for z in arr)
        print(c,p,record['alive'],round(record['rmst']['avg'],2),record['extinct'])
base['focal']={'extra':len(rows),'seeds':n,'data':out}
(dest/'summary.json').write_text(json.dumps(base,indent=2)+'\n')
