# HGE-MARL × TideLife

**从实体关系建模到局部观测下的联合协作：复现、基准与方法归因**

本仓库合并归档同事的 HGE-MARL 代码及后续 TideLife 多智能体协作研究，包含原始源码、修复副本、训练与评测脚本、汇总结果、配对比较和论文式中文报告。

> 当前为未发表研究的私有技术归档，不是同行评审论文，也不声称在所有公开基准上达到 SOTA。

## 阅读入口

- **[完整论文式研究报告](docs/RESEARCH_REPORT_ZH.md)**：motivation、研究问题、方法演进、实验协议、结果、消融与局限。
- **[统一 Benchmark 结果表](docs/BENCHMARKS.md)**：各任务的指标、最强有效对照、绝对提升和相对提升。
- **[归档完整性及测试记录](docs/VALIDATION.md)**：源码哈希、单测、全新克隆模拟与边界。
- **[大文件及原始实验位置](docs/ARTIFACTS.md)**：未纳入 Git 的权重、数组和日志如何查找。
- **[代码来源说明](NOTICE.md)**：同事原始代码、后续修复、新实验和第三方代码的区别。

## 核心发现

1. **HGE-MARL 的原始能力得到复现。** 在项目内统一复评协议下，HGE 在 SMAX、Hanabi 和四人 StS2 模拟器上优于对应常规基线；SMAX 与 Hanabi 的完整重训还复现了存档权重哈希。
2. **多人协作的主要失败不只是“选错目标”，而是独立决策造成联合计划冲突。** 原版 HGE 在 8 人救助中出现重复施助，并在需要集中、分工及二者混合时表现不稳定。
3. **联合评分与搜索解决了混合协作分配，但提升不能全部归给 HGE。** 8 人不等量救助中，HGE 联合评分达到 97.45% 全员存活率，原版为 40.24%；然而同样使用联合搜索的普通 MLP 达到 98.12%。
4. **局部观测下，跨成员信息聚合比 HGE 的习得注意力更关键。** 最难条件下 HGE 为 10.75%，同规模逐人 MLP 为 6.88%，均值池化 MLP 为 10.69%；固定均匀注意力的 HGE 仍有 10.57%。
5. **通信是最明显的后续提升空间。** 冻结策略后，仅共享成员实际看到的信息，HGE 的全员存活率由 10.75% 提高到 32.47%。该结果是诊断性干预，不是已经训练完成的通信算法。

## 仓库结构

```text
hge-marl/
  original/       # 同事提供的原始源码和报告材料
  work/           # 独立运行副本及已说明的修复
  repro/          # 复评、重训、审计与复现脚本
  jobs/           # 小型任务证据和指标
  results/        # 统一复评表、逐种子结果、哈希与诊断
  reference/      # 原报告及原始图

tidelife/
  rl/             # HGE 适配、分工、联合评分、关系评分及训练评测
  tests/          # 生态、回放与不变量测试
  results/        # 汇总 CSV、逐种子结果、配对区间和审计记录
  public/         # 可视化界面
  *.md            # 各阶段完整实验报告

docs/
  RESEARCH_REPORT_ZH.md
  BENCHMARKS.md
  VALIDATION.md
  ARTIFACTS.md
```

## 轻量复核

以下命令不需要重新训练：

```bash
# HGE 源码、图和汇总指标完整性
cd hge-marl
python3 -B repro/validate_local.py
cd ..

# Git 克隆即可运行的生态引擎测试
node --test tidelife/tests/ecology.test.mjs
```

安装 PyTorch 后，还可在 `tidelife/` 中运行：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/rel_test.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/mixed_test.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/coord_test.py
```

完整生态回放测试、从零训练及公测环境复评见各子项目文档。大权重与 NumPy 数组默认不纳入 Git，具体位置和保留策略见 `docs/ARTIFACTS.md`。
