# HGE-MARL × TideLife

**面向多智能体协作的异构实体关系建模与自适应联合决策——课程项目**

本仓库包含课程项目的完整代码、实验结果、中文报告和答辩 PPT 大纲。项目围绕异构实体编码、关系注意力、信念预测、双尺度信用分配、需求感知分工、联合动作价值学习和动态关系建模展开，并在 SMAX、Hanabi、StS2 与 TideLife 多场景中完成实验。

## 阅读入口

- **[潮生 TideLife 仿生实验](tidelife/README.md)**。在捕食、旱季和资源竞争下，分食和预警能让个体活得更久吗？[下载离线观测站](https://github.com/Hearum/HGE-MARL-TideLife/raw/refs/heads/main/tidelife/TideLife.html) 后用浏览器打开，选择「五族实验」查看 896 个主实验世界和 128 个单族干预世界。要观察模拟过程，点击「新建世界」，选择「五族共栖」。

- **[多游戏可视化回放观测站](visualization/README.md)**：统一展示 SMAX、Hanabi、StS2 和 TideLife，支持播放、逐帧和事件跳转。
- **[完整原始实验结果](https://github.com/Hearum/HGE-MARL-TideLife/releases/tag/complete-experiments-20261219)**：HGE-MARL 与 TideLife 的完整日志、权重、数组、评测输出及 SHA-256 校验文件。
- **[课程项目完整报告](docs/RESEARCH_REPORT_ZH.md)**：Motivation、问题定义、总体框架、核心公式、实验设置、结果与总结。
- **[课程答辩 PPT 大纲](docs/COURSE_PRESENTATION_OUTLINE_ZH.md)**：16 页正文，包含每页内容、公式、图表和讲述重点。
- **[Benchmark 结果总表](docs/BENCHMARKS.md)**：主要方法、评价指标和提升幅度。
- **[代码与结果校验](docs/VALIDATION.md)**：源码、单元测试和结果一致性检查。
- **[大文件及实验产物位置](docs/ARTIFACTS.md)**：权重、数组和原始日志的保存位置。

## 项目核心成果

1. **统一实体关系策略框架。** 通过异构实体编码、GRU 历史状态、关系注意力和共享实体指针动作头，实现多对象环境下的目标选择与协作决策。
2. **隐藏信息与长程规划。** 使用显式信念预测推断伙伴类型、手牌和需求，使用双尺度信用分配同时学习当前操作和未来关卡规划。
3. **需求感知软分工。** 8 人平均存活步数由 11.88 提高到 **22.19**，重复施助由 **56.7%** 降至 **7.0%**。
4. **自适应联合协作。** 联合动作价值学习在 8 人不等量混合救助中达到 **97.45%** 全员存活率，未见 `2+2` 组合达到 **97.63%**。
5. **多场景实验验证。** SMAX 固定图胜率 **99.93%**，Hanabi 自博弈 **17.47**，StS2 通关率 **46.81%**，复杂关系场景全员存活率 **10.75%**。

## 仓库结构

```text
hge-marl/
  original/       # 原始版本源码与实验材料
  work/           # 运行与评测修复版本
  repro/          # 训练、评测和复现脚本
  jobs/           # 任务记录与指标
  results/        # 逐种子结果、汇总表和校验信息
  reference/      # 项目原始报告与实验图

tidelife/
  rl/             # 实体关系策略、软分工、联合评分和关系增强
  tests/          # 生态、模型与回放测试
  results/        # 汇总结果、逐种子数据和配对比较
  public/         # TideLife 可视化界面
  *.md            # 各阶段实验记录

docs/
  RESEARCH_REPORT_ZH.md
  COURSE_PRESENTATION_OUTLINE_ZH.md
  BENCHMARKS.md
  VALIDATION.md
  ARTIFACTS.md

visualization/
  index.html      # 多游戏统一界面
  app.mjs         # 真实回放与交互逻辑
  style.css       # 响应式视觉样式
  server.mjs      # 本地静态服务
```

## 启动多游戏可视化

```bash
node visualization/server.mjs
```

浏览器打开 <http://127.0.0.1:8750/>。无需安装前端依赖。

- **SMAX：**56 帧战场位置、血量、移动和攻击目标线，可点击单位检查状态；
- **Hanabi：**60 回合提示、弃牌和出牌，动态烟花、令牌与可打性预测；
- **StS2：**8 层、48 个事件，展示队伍状态、关键操作和遗物分配；
- **TideLife：**嵌入完整生态模拟器，支持缩放、个体查看和族群选择。

空格播放或暂停，左右方向键逐帧切换，时间轴支持拖动和 0.5×–4× 速度调节。

## 快速复核

```bash
# HGE-MARL 源码、实验图和汇总指标
cd hge-marl
python3 -B repro/validate_local.py
cd ..

# TideLife 生态引擎、策略回放和数据校验
node --test tidelife/tests/*.test.mjs
```

安装 PyTorch 后，可在 `tidelife/` 中运行：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/rel_test.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/mixed_test.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/coord_test.py
```

完整训练与评测命令见各子项目文档。大权重与 NumPy 数组不纳入 Git，保存位置见 `docs/ARTIFACTS.md`。
