"""Rebuild the reader-facing tables from audited CSV using the Python standard library."""
from pathlib import Path
import os,csv
root=Path(os.environ.get('REL_RESULTS',Path(__file__).resolve().parents[1]/'results/relations'))
def read(name):
    with (root/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def index(name,keys):
    d=read(name)
    tab={tuple(r[k] for k in keys.split()):r for r in d}
    assert len(tab)==len(d)
    return tab
s=index('summary','train panel pattern arm')
p=index('paired','train panel pattern method baseline metric')
probes=index('probes','trial arm metric')
params={r['arm']:int(r['params']) for r in read('checkpoints')}
names={'rel_hge':'HGE 关系评分','mlp_size':'同规模 MLP','mlp_pool':'同规模 MLP 加均值池化','rel_mlp':'小型 MLP','rel_ptr':'循环编码简版',
       'joint_hge':'上轮 HGE 联合评分','joint_mlp':'上轮 MLP 联合评分','joint_ptr':'上轮简版联合评分',
       'hge':'原版 HGE','predict_hge':'上轮配对 HGE','ptr':'共享打分简版','predict_ptr':'配对简版',
       'mappo':'MAPPO','ippo':'IPPO','a2c':'A2C','predict_mappo':'配对 MAPPO','direct':'蒸馏直接策略','rule':'能量规则'}
main=list(names)[:5]
def cell(a,k='111',t='general',part='all',m='complete'):
    r=s[t,k,part,a][m]
    return f'{100*float(r):.2f}' if r else '—'
def diff(a,k='111',t='general',part='all',m='complete'):
    if a=='rel_hge':return '—'
    r=p[t,k,part,'rel_hge',a,m]
    return f"{float(r['pp']):+.2f} [{float(r['lo']):+.2f}, {float(r['hi']):+.2f}]"
doc=['# 潮生局部观测与动态关系实验数据','',
     '比率以百分数表示。差值取 HGE 关系评分减该行方法，单位为百分点。方括号内为配对 95% 区间。所有数值按未舍入结果计算。','']
def table(title,header,lines):
    doc.extend(['## '+title,'','| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)])
    for row in lines:
        assert len(row)==len(header)
        doc.append('| '+' | '.join(row)+' |')
    doc.append('')
for train,label,arms in [('general','八种条件混合训练',list(names)),('specialist','只在三项全开时训练',main)]:
    table(label+'，8 人三项全开测试',['方法','参数量','全员存活','个体存活','濒危获救','全员差值','个体差值'],
        [[names[a],f"{params[a]:,}" if a in params else '—',*[cell(a,t=train,m=m) for m in ('complete','survival','rescue')],
          diff(a,t=train),diff(a,t=train,m='survival')] for a in arms])
conditions={'000':'视野全、需求可见、静态','001':'只加动态关系','010':'只隐藏需求','011':'隐藏需求和动态关系',
            '100':'只限制视野','101':'局部观测和动态关系','110':'局部观测和隐藏需求','111':'三项全开'}
for m,lab in [('complete','全员存活'),('survival','个体存活')]:
    table('同一组模型在 8 种条件的'+lab,['条件','HGE','匹配 MLP','池化 MLP','小型 MLP','循环简版','HGE 对匹配 MLP','真值上限'],
          [[v,*[cell(a,k,m=m) for a in main],diff('mlp_size',k,m=m),cell('rel_hge',k,m='oracle' if m=='complete' else 'optimal_survival')] for k,v in conditions.items()])
table('各版本的全员存活率与迁移测试',['方法','4 人','6 人留出','8 人','8 人留出 2+2','8 人高频变化'],
      [[names[a],*[cell(a,k) for k in ('size4','size6','111','double','fast')]] for a in names])
table('8 人按压力来源划分的全员存活率',['方法','分散 1+1+1+1','集中 4','混合 3+1','混合 2+1+1','可全救时成功','选择强合作边'],
      [[names[a],*[cell(a,part=q) for q in ('split','focus','three_one','two_one_one')],cell(a,m='solved_if_possible'),cell(a,m='good_fraction')] for a in names])
table('8 人局部策略的选择方式',['方法','取最高分时全员存活','采样时全员存活','取最高分时个体存活','采样时个体存活'],
      [[names[a],cell(a),cell(a+'@sample'),cell(a,m='survival'),cell(a+'@sample',m='survival')] for a in names if ('general','111','all',a+'@sample') in s])
for m,lab in [('complete','全员存活'),('survival','个体存活')]:
    table('固定权重后改变观测的'+lab,['方法','各自观察','共用单人视野','共享所见','错配合作信号','错配代谢线索','错配上一轮观测'],
          [[names[a],*[f"{float(probes[q,a,m]['percent']):.2f}" for q in ('private','one_view','share_seen','shuffle_links','shuffle_hint','shuffle_history')]] for a in list(names)[:7]])
attention=read('attention')
panels={**conditions,'size4':'4 人','size6':'6 人留出','double':'留出组合 2+2','fast':'高频变化'}
table('均匀注意力消融的全员存活率',['条件','HGE','从零训练均匀注意力','HGE 差值','仅测试时固定为均匀权重'],
      [[lab,*[f"{float(attention_row[k]):.2f}" for k in ('hge','base')],
        f"{float(attention_row['pp']):+.2f} [{float(attention_row['lo']):+.2f}, {float(attention_row['hi']):+.2f}]",
        f"{float(next(r['base'] for r in attention if r['panel']==key and r['metric']=='complete' and r['control']=='force_test')):.2f}"]
       for key,lab in panels.items() for attention_row in attention if attention_row['panel']==key and attention_row['metric']=='complete' and attention_row['control']=='uniform'])
doc.extend(['各自观察为主结果。共享所见只合并实际看到的能量，不填补所有人都看不到的能量。错配实验从另一独立世界的同一时间点搬来指定信号。','',
            '配对结果见 [paired.csv](paired.csv)，逐种子结果见 [by_seed.csv](by_seed.csv)，信号对照见 [probes.csv](probes.csv)。',''])
(root/'TABLES.md').write_text('\n'.join(doc))
