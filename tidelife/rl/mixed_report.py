"""Join all results by key. Rebuild comparison tables locally using only the standard library."""
from pathlib import Path
import csv,json,os,statistics
base=Path(__file__).resolve().parents[1]
folder=Path(os.environ.get('MIXED_RESULTS',base/'results/mixed'))
def load(name):
    with (folder/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def merge(first,second,dest,keys):
    rows=load(first)+load(second)
    for r in rows:r.setdefault('pick','greedy')
    assert len({tuple(r[k] for k in keys) for r in rows})==len(rows)
    with (folder/(dest+'.csv')).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
    return rows

labels=dict(joint_hge='HGE 联合评分',hge='原版 HGE',predict_hge='上一版 HGE',ptr='共享打分简版',
            predict_ptr='简版加旧配对',mappo='MAPPO',ippo='IPPO',a2c='A2C',predict_mappo='MAPPO 加旧配对',
            joint_ptr='简版编码器联合评分',joint_mlp='MLP 联合评分',direct='蒸馏直接策略',energy_rule='旧能量规则')
summary=merge('summary','controls','all_summary','env block n condition arm pick'.split())
paired=merge('paired','controls_paired','all_paired','env block n condition metric baseline pick'.split())
F={(r['env'],r['block'],r['n'],r['condition'],r['arm'],r['pick']):r for r in summary}
P={(r['env'],r['block'],r['n'],r['condition'],r['metric'],r['baseline'],r['pick']):r for r in paired}
def val(a,n=8,c='all',b='standard',e='variable',m='complete',p='greedy'):
    return f"{float(F[e,b,str(n),c,a,p][m])*100:.2f}"
def delta(a,b='standard',c='all',metric='complete'):
    if a=='joint_hge':return '—'
    d=P['variable',b,'8',c,metric,a,'greedy']
    return f"{float(d['pp']):+.2f} [{float(d['lo']):+.2f}, {float(d['hi']):+.2f}]"
md=['# 混合救助任务的完整对照','',
    '除特别注明外，数值为百分比。差值为 HGE 联合评分减该行，单位是百分点，方括号为 95% 配对区间。直接策略使用了蒸馏，旧能量规则无训练。','']
def table(title,head,rows):
    md.extend(['## '+title,'','| '+' | '.join(head)+' |','|---|'+'---:|'*(len(head)-1)])
    for row in rows:
        assert len(row)==len(head)
        md.append('| '+' | '.join(row)+' |')
    md.append('')
table('每轮全员存活率',['方法','等量 8 人','不等量 4 人','不等量 6 人','不等量 8 人','不等量 8 人差值'],
      [[lab,val(a,e='equal'),*[val(a,n) for n in [4,6,8]],delta(a)] for a,lab in labels.items()])
table('不等量 8 人的缺口组合与获救情况',['方法','分散 1+1+1+1','集中 4','混合 3+1','混合 2+1+1','个体存活','濒危获救'],
      [[lab,*[val(a,c=c) for c in ['split','focus','mixed','mixedB']],val(a,m='survival'),val(a,m='rescue')] for a,lab in labels.items()])
for e,name in [('variable','不等量'),('equal','等量')]:
    table(name+'任务的切换与泛化',['方法','4 人两种全过','6 人三种全过','8 人四种全过','8 人新组合 2+2','8 人初值偏移'],
          [[lab,*[val(a,n,'all_patterns','switch',e) for n in (4,6,8)],val(a,b='unseen',e=e),val(a,b='stress',e=e)] for a,lab in labels.items()])
table('不等量 8 人局部策略的动作选择',['方法','最高分全员存活','采样全员存活','最高分个体存活','采样个体存活'],
      [[labels[a],val(a),val(a,p='sample'),val(a,m='survival'),val(a,m='survival',p='sample')] for a in labels if ('variable','standard','8','all',a,'sample') in F])
time=load('timing')
control=json.loads((folder/'controls_info.json').read_text())['variable']
params={r['arm']:int(r['params']) for r in load('checkpoints') if r['env']=='variable'}
params['direct']=control[0]['params']
timings={a:[float(r['batch_ms']) for r in time if r['arm']==a and r['env']=='variable'] for a in labels}
timings['direct']=[r['batch_ms'] for r in control]
table('不等量 8 人执行开销',['方法','策略或评分器参数量','1,536 个状态的批处理毫秒数'],
      [[labels[a],f'{params[a]:,}',f'{statistics.median(timings[a]):.3f}'] for a in labels if timings[a]])
md+=['耗时取各训练种子的批处理均值的中位数。已预热，联合方案的静态索引已缓存。没有计入生成环境的时间。','']
(folder/'TABLES.md').write_text('\n'.join(md)+'\n')
print('checked',len(summary),'results and',len(paired),'paired comparisons')
