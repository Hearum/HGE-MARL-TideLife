"""Aggregate independent worlds. Paired differences always use one observation per seed."""
import argparse, csv, hashlib, json, random
from pathlib import Path
from statistics import mean, stdev
from itertools import product

ROOT = Path(__file__).resolve().parent
CLIMATES = ('clear', 'murky', 'famine', 'dark')
POLICIES = ('solo','open','kin','reciprocal','food','watch','mixed')
CLANS = ('solo','open','kin','reciprocal','rider')
def save(path, rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def aggregate(source,dest,count):
    dest.mkdir(exist_ok=True,parents=True)
    sha=hashlib.sha256((ROOT/'ecology.mjs').read_bytes()).hexdigest()
    seeds=range(7181,7181+count)
    by,grp,curves={}, {}, []
    for file in sorted(source.glob('part-*.json')):
        val=json.loads(file.read_text())
        assert val['codeHash']==sha, 'engine changed'
        for result in val['raw']:
            row=result['row']
            k=(row['seed'],row['climate'],row['policy'])
            assert k not in by and row['tick']==row['end']==(3600 if k[-1]=='mixed' else 1440)
            by[k]=row
            assert len(result['groups'])==5
            for name,g in zip(CLANS,result['groups']):
                assert g['alive']==520+g['birth']-g['dead'] and (g['extinct']>0)==(g['alive']==0)
                assert 0<=g['rmst']<=240
                if k[-1]=='mixed':
                    grp[k[:2]+(name,)]={'seed':k[0],'climate':k[1],'clan':name,**g}
            assert [u[0] for u in result['short']]==[240,*range(360,row['end']+1,360)]
            for u in result['short']:
                curves.append(dict(zip(['seed','climate','policy','tick','a','b','pred','scav','sym','mutual','drain',*CLANS],(*k,*u))))
    assert set(by)==set(product(seeds,CLIMATES,POLICIES))
    assert set(grp)==set(product(seeds,CLIMATES,CLANS))
    for s in seeds:
        assert len({by[s,c,p]['signature'] for c,p in product(CLIMATES,POLICIES)})==1
        for x,y in [('clear','murky'),('famine','dark')]:
            for p in ('solo','food'):
                assert all(v==by[s,y,p][key] for key,v in by[s,x,p].items() if key!='climate')
    save(dest/'worlds.csv',[by[i] for i in sorted(by)])
    save(dest/'clans.csv',[grp[i] for i in sorted(grp)])
    save(dest/'seasons.csv',curves)
    rng=random.Random(1216)
    samples=[rng.choices(range(count),k=count) for _ in range(4000)]
    def estimate(v):
        boot=sorted(sum(v[i] for i in b)/count for b in samples)
        return dict(avg=mean(v),lo=boot[100],hi=boot[3899],sd=round(stdev(v),10),positive=sum(x>0 for x in v))
    report={'worlds':len(by),'seeds':count,'steps':sum(x['end'] for x in by.values()),'hash':sha,'data':{}}
    for c in CLIMATES:
        data=report['data'][c]={'mixed':{},'pure':{},'diff':{}}
        for p in POLICIES:
            trials=[by[s,c,p] for s in seeds]
            rec=data['pure'][p]={k:mean(r[k] for r in trials) for k in ('rmst','s120','time','host','aid','alerts','returned','kills','generation','birth')}
            rec['delta']=estimate([by[s,c,p]['rmst']-by[s,c,'solo']['rmst'] for s in seeds])
            rec['lost']={k:sum(r[k]==0 for r in trials) for k in ('a','b','pred','scav','sym')}
        for p in CLANS:
            trials=[grp[s,c,p] for s in seeds]
            rec=data['mixed'][p]={k:mean(r[k] for r in trials) for k in ('rmst','alive','personTime','birth','aid','receive','alert','warned','returned','refused','eaten')}
            rec['lifespan']=mean(r['extinct'] or 3600 for r in trials)
            rec['tide']=[520]+[mean(r[p] for r in curves if r['climate']==c and r['policy']=='mixed' and r['tick']==t) for t in range(360,3601,360)]
            rec['extinctions']=sum(bool(r['extinct']) for r in trials)
            rec['delta']=estimate([grp[s,c,p]['rmst']-grp[s,c,'solo']['rmst'] for s in seeds])
            rec['totalDelta']=estimate([grp[s,c,p]['personTime']-grp[s,c,'solo']['personTime'] for s in seeds])
        for x,y in [('open','reciprocal'),('open','watch'),('open','food')]:
            data['diff'][x+'-'+y]=estimate([by[s,c,x]['rmst']-by[s,c,y]['rmst'] for s in seeds])
        print(c,[(k,round(v['rmst'],1),tuple(round(v['delta'][d],2) for d in ('avg','lo','hi'))) for k,v in data['pure'].items()])
        print('mixed',[(k,round(v['rmst'],1),round(v['alive']),v['extinctions']) for k,v in data['mixed'].items()])
    (dest/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('verified',report['worlds'],'worlds',report['steps'],'steps')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--count',type=int,default=32)
    args=p.parse_args()
    aggregate(args.source,args.out,args.count)
