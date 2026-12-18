"""Rebuild the human-readable result tables from the audited CSV files."""
from pathlib import Path
import csv,json
root=Path(__file__).resolve().parents[1]
d=root/'results/coord'
def rows(name):
    with (d/name).open() as f:return list(csv.DictReader(f))
data={(int(r['players']),r['pick'],r['arm'],r['block']):r for r in rows('all_summary.csv')}
paired={(int(r['players']),r['pick'],r['model'],r['baseline']):r for r in rows('all_paired.csv')}
def val(n,k,a,metric='steps',block='all'):return float(data[n,k,a,block][metric])
def relation(n,k,b='hge',a='predict_hge'):return paired[n,k,a,b]
def fmt(x):return f'{float(x):.2f}'
def pct(x):return f'{100*float(x):.1f}%'
def ci(v):return f"[{fmt(v['ci95_lo'])}, {fmt(v['ci95_hi'])}]"
def increase(v):return f"{float(v['delta']):+.2f}（{float(v['relative_pct']):+.1f}%）"
def stat(n,k,arms):return '|'.join(fmt(val(n,k,a)) for a in arms)
def change(n,k,col,formatting):
    return ' → '.join(formatting(val(n,k,a,col)) for a in ('hge','predict_hge'))
def table(head,items):
    return '\n'.join(['|'+head+'|','|---|'+'---:|'*head.count('|')]+['|'+s+'|' for s in items])
settings=[(n,k,str(n)+' 人 · '+j) for n in (4,6,8) for k,j in [('normal','最高分'),('sample','采样')]]
names={'predict_hge':'新版 HGE','hge':'原版 HGE','ptr':'共享打分简版','mappo':'MAPPO','ippo':'IPPO','a2c':'A2C','rule':'能量配对规则','prior_hge':'能量排序与分工偏置','predict_ptr':'简版加相同分工','predict_mappo':'MAPPO 加相同分工','energy_hge':'仅增加能量配对特征','learn_hge':'仅靠 PPO 学习排序','off_predict_hge':'新版关闭配对特征及偏置'}
def result(n,k,desc):
    v=relation(n,k)
    return f"{desc}|{stat(n,k,['predict_hge','hge','mappo','ippo','a2c','ptr','rule'])}|{increase(v)}|{ci(v)}"
def status(n,k,desc):
    return desc+'|'+'|'.join(change(n,k,col,f) for col,f in [('repeat_rate',pct),('miss_rate',pct),('alive',pct),('allAlive',pct),('transfers',fmt)])
def contrasts(n,k,desc):
    arms=['mappo','ippo','a2c']
    best=max(arms,key=lambda a:val(n,k,a))
    r=relation(n,k,best)
    return f"{desc}|{names[best]}|{increase(r)}|{ci(r)}|{increase(relation(n,k,'rule'))}|{increase(relation(n,k,'predict_ptr'))}|{increase(relation(n,k,'predict_mappo'))}"
def detail(a):
    v=relation(8,'normal',a) if a!='predict_hge' else None
    dif=f"{float(v['delta']):+.2f} {ci(v)}" if v else '—'
    return names[a]+'|'+fmt(val(8,'normal',a))+'|'+dif+'|'+pct(val(8,'normal',a,'repeat_rate'))+'|'+pct(val(8,'normal',a,'miss_rate'))+'|'+fmt(val(8,'sample',a))
def old(n,k,desc):
    return desc+'|'+'|'.join(fmt(val(n,k,a,'steps',b)) for b in ('first','check') for a in ('hge','predict_hge'))
r8=relation(8,'normal')
text=f"""# HGE-MARL 多人分工实验

[全部方法](results/coord/all_summary.csv) · [配对差值与区间](results/coord/all_paired.csv) · [逐训练种子](results/coord/all_by_seed.csv) · [模型实现](rl/coord.py) · [训练记录](results/coord/training.csv)

## 结论

8 人同时取最高分动作时，人均存活由 **{change(8,'normal','steps',fmt)} 步**，相对原版 **{increase(r8)}**。同轮重复转移比例由 {change(8,'normal','repeat_rate',pct)}，濒危未获助比例由 {change(8,'normal','miss_rate',pct)}。8 个配对训练种子中有 {r8['train_wins']} 个在存活时长上超过原版。

## 各队伍规模的结果

同一行所有网络采用同样的行动方式。指标为每名初始成员平均活过的轮数，满分 24。训练只用 4 人和 8 人。6 人完全不更新权重，单独使用新的测试世界。其余两种规模也使用与前一轮不同的留出世界。配对差值由未舍入数计算。

"""
text+=table('固定小队|新版 HGE|原版 HGE|MAPPO|IPPO|A2C|共享打分简版|能量规则|对原版增益|95% 差值区间',[result(*s) for s in settings])
text+="""

### 与其他基线的差距

常规方法取 MAPPO、IPPO、A2C 中人均存活最高者。能量配对是额外的手写规则，和神经网络分列。后两列给较简单的模型同样的排序预测和动作偏置，衡量 HGE 主干本身多带来多少。

"""
text+=table('固定小队|最强常规方法|对它的增益|95% 差值区间|对能量规则|对简版加分工|对 MAPPO 加分工',[contrasts(*s) for s in settings])
text+="""

### 救助是否覆盖了更多成员

左边为原版，右边为新版。重复比例按所有转移合并，一位成员在同轮收到的第二份及以后均计入。对方可能确实需要多份，因此同时报告濒危未获助比例。濒危指进食后若无人帮忙就无法支付本轮代谢的存活成员，未获助指本轮收到零份。两种策略下的濒危集合不同。该指标只在动作结算后计算，不作为输入或训练奖励。

"""
text+=table('固定小队|重复比例|濒危未获助|末轮个体存活率|全员活到末轮|每队转移总数',[status(*s) for s in settings])
text+="""

### 8 人分解

差值按新版减对应对照，方括号为 95% 配对区间。中间三项为各自从零训练的版本。关闭配对指仅在评测时去掉新特征与偏置，会产生输入分布变化，不能单独作为因果证据。

"""
order=['predict_hge','hge','learn_hge','energy_hge','prior_hge','off_predict_hge','rule','ptr','predict_ptr','mappo','predict_mappo','ippo','a2c']
text+=table('方法|最高分步数|新版相对该行的步数差|重复比例|濒危未获助|采样步数',[detail(a) for a in order])
text+=f"""

在同一分工机制下，8 人取最高分时，完整 HGE 相对简版的差为 {increase(relation(8,'normal','predict_ptr'))}，区间 {ci(relation(8,'normal','predict_ptr'))}。给简版自身加入分工，提升 {increase(relation(8,'normal','ptr','predict_ptr'))}。给 MAPPO 加入同一机制，提升 {increase(relation(8,'normal','mappo','predict_mappo'))}。因此，比较原版与新版时应把共享机制的贡献单列。

## 回到原测试世界

两批各用上一次的四个训练种子与 1,024 个世界。它们用于与原记录直接核对，不与上面的新世界合并。原版 HGE、简版、MAPPO、IPPO、A2C 的 163,840 条既有结果均逐条核对存活步数、末轮存活率、全员存活、转移数和重复数。

"""
text+=table('固定小队|首批原版|首批新版|复核原版|复核新版',[old(*s) for s in settings if s[0]!=6])
text+="""

## 算法和实验边界

1. 每位成员从自己和同伴的两次公开观测中，独立估计每个个体的高代谢概率。排序器在给自己打分时也屏蔽自身的私有代谢率，避免从不同视角排出不同顺序。真实类型取自原本已有的辅助训练标签，行动时不读取其他成员的私有代谢率。
2. 以当前能量减去高代谢概率乘 0.30 得到排序分。0.30 是本环境两档代谢的已知差值，固定的共同消耗不影响名次。能量余量最高的优先照顾最低者，第二高优先照顾第二低者。并列采用平均名次，不读座位编号。每位成员都能看到其余存活成员的公开信息，独立作出决定，无通信或集中裁决。
3. 配对程度为 max(0, 1 − |自己名次 + 对方名次 − 存活人数 − 1|)，名次从 1 开始。它作为一个特征进入原策略。对完全不匹配的目标，动作分数减 4，部分匹配线性插值。拒绝动作分数不变，仍可选择其他对象。保留原环境对多份食物的叠加和能量上限。只优化团队存活，不奖励分散、不惩罚重复。能量规则则直接以当前能量配对，能量差大于 0.72 且施助者能支付代谢时才转移。
4. 原版有 2,620 个策略参数，新版 3,036 个。新增 416 个参数用于公开需求预测，采用权重 0.25 的二元交叉熵。只增加配对特征的版本不加动作偏置。能量排序加偏置版不预测消耗。训练延续原版 PPO 和固定潮汐环境，每种方法每个种子 80 次更新，每次 64 个四人队和 64 个八人队，各 24 步。每个模型共 245,760 个队伍环境步。训练种子为 103、211、307、419、523、631、743、857。比较匹配了环境步数，未匹配墙钟时间或参数量。
5. 每种人数独立评测 1,024 个新世界，所有方法和训练种子共享食物序列、初始状态和候选排列。同一行动方式内也共享抽样随机键。每个神经方法每格 8,192 局。确定性手写规则只有 1,024 个不同世界，按同一世界与每个模型配对。区间对训练种子和世界交叉重采样 8,192 次，无多重比较校正。开发时曾观察旧世界、验证世界和早期模型，属于探索性改进。额外 6 人测试在设计确定后加入。
6. 在 sa1 共动用 8 张 RTX 4090，修正精度后的训练批次启动时有一张卡仍显示利用率，分配了 7 张。原始训练器的 8 个 HGE 模型重跑后，导出策略逐字节相同。初版实现浮点并列名次有时随批量发生变化。最终版以双精度计算排序分并量化到 10⁻⁷，对所有学习排序的版本重训，逐动作核对 PPO 更新前的对数概率。沿用未涉及该计算的原始对照。没有重新训练星际、花火、爬塔或六族开放生态。本任务的前提是成员可以共同观察所有存活队友的公开状态，局部视野、隐藏成员和敌对关系仍需另测。

## 复跑

在 sa1 的 /home/shm/experiments/tidelife-1216 使用已保存的 runs/shoal-v1、runs/shoal-check、runs/shoal-a2c 原基线。重算本次结果使用 runs/coord-v2。全新训练可先执行 sh rl/coord_run.sh runs/coord-fresh，然后使用新目录执行六人评测和汇总。

~~~sh
python3 -B rl/coord_test.py
OPENBLAS_NUM_THREADS=1 python3 -B rl/coord_analysis.py runs/coord-v2
# 仅在新目录首次进行六人评测时执行下一行
# python3 -B rl/coord_launch.py runs/coord-fresh eval-transfer all
OPENBLAS_NUM_THREADS=1 python3 -B rl/coord_transfer.py runs/coord-v2
python3 -B rl/coord_report.py
python3 -B rl/coord_replay.py --device cuda
~~~

[导出策略](results/coord/actors.json) · [训练检查点指纹](results/coord/checkpoints.csv) · [4 人和 8 人数据说明](results/coord/audit.json) · [6 人数据说明](results/coord/transfer_audit.json)。每局数值压缩在同目录的 worlds.npz 和 transfer_worlds.npz，按方法键读取。完整优化器与模型检查点在 sa1 的 runs/coord-v2 下。
"""
(root/'COORDINATION.md').write_text(text)
