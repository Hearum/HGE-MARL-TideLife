# 在 sa1 复跑 HGE-MARL

本次接手的项目根目录为 `sa1:/home/shm/experiments/hge-marl-1216`。使用 `ssh sa1` 对应的 `shm` 账号即可。后续操作无需同事账号或 sudo。原始模型、编译产物和运行环境留在服务器，Mac 只保留源码、小型结果、日志和交接材料。

## 查结果

在 Mac 的本项目目录运行以下命令。第一条只核对本地证据，其余命令只读远端。

```bash
python3 -B repro/validate_local.py
ssh sa1 'cd ~/experiments/hge-marl-1216 && python3 -B repro/status.py'
ssh sa1 'cd ~/experiments/hge-marl-1216 && cat results/coverage.json'
```

- `original/` 保存同事的归档。服务器快照还包含 JAX 环境、V72 的 CEM 权重和各模型检查点。SMAX 的两个输出目录都要保留。首图种子 1 在两处的权重字节相同，两个并行目录中的 summary 均不足以覆盖三种子。
- `work/` 是运行副本。JAX 改用相对路径导入随项目附带的 JaxMARL 0.1.0。虚拟环境自身列出的同名包是 0.0.7，启动时以 vendor 为准。Hanabi 只改了冻结评测的终局读取。StS2 在每次整局 reset 之前把状态内存清零。V74 编译使用 V72 的三个源文件，评测还需要十份 CEM 参数表。
- `jobs/<名称>/` 保存每项实验的日志、命令、起止时间和退出码。带模型训练的目录有权重和逐轮汇总，带模型复评的目录有逐测试键数据。分开输出防止多个种子争写同一个 summary。
- `results/` 包含小型汇总、程序和权重的 SHA-256、构建和对照测试记录。原始报告和图保存在 `reference/`，图中的旧标注也原样保留。
- `jax-env/bin/python` 使用本项目内的 CPython 3.11.16 和从原环境复制的包。JAX、jaxlib 0.5.3，Flax 0.10.2，Optax 0.2.4，NumPy 1.26.4。PyTorch 使用 `/usr/bin/python3` 3.10.12，torch 2.6.0+cu124，NumPy 2.2.4，g++ 11.4。可选 Warp 插件未安装，训练使用的是 JAX CUDA 后端。
- 本机 `repro/fetch.sh` 只拉取本次命名目录的小型证据，运行中可传 `--partial`。它会先在服务器核验已完成的逐局记录并更新 CSV。新一轮实验需要另设目录和下载目标。

## 复算、核验和复图

以下命令在 sa1 项目根目录执行。前两条只需 CPU。第三条将已停止的可选旧版对照和已完成的主要任务分列。末条将原报告图写到运行副本，不会更改同事的图。

```bash
cd /home/shm/experiments/hge-marl-1216
python3 -B repro/audit_bundle.py original/final_report_bundle/all_metrics.json
bash repro/test_env.sh
python3 -B repro/collect.py --partial
jax-env/bin/python -B work/final_report_bundle/generate_figures.py
```

`repro/collect.py` 对照预期任务、种子、训练更新数、逐局索引、终止标志和重新计算的均值。JAX 逐局索引用评测 PRNG 键与批内行号共同定位。StS2 用连续的 2,048 个键。V74 单席结果是三个伙伴组在同一键上的均值。覆盖文件中的行数包含成对比较、不同模型和重复后端，不能当成独立统计样本数。样本标准差按种子计算。共享权重或牌局的跨种子组合也不独立。

## 在新目录单独重跑

在 sa1 上运行。准备脚本要求目标不存在，会重新编译两个 C++ 环境并验证源码和产物哈希。原始归档与环境仅通过符号链接共享。

```bash
cd /home/shm/experiments/hge-marl-1216
dest=$HOME/experiments/hge-$(date +%Y%m%d-%H%M%S)
bash repro/setup.sh "$dest"
cd "$dest"
nvidia-smi
```

按当时的预约、分配和空闲情况选卡。下面各条是独立的单卡示例，第一列参数为物理卡号。job.sh 解析成 UUID，检查显存和计算进程，为每个实验新建目录。已有同名输出时退出。示例中的 0 请按实际情况选择。

```bash
bash repro/job.sh 0 eval-hanabi jax repro/eval_jax.py hanabi
bash repro/job.sh 0 eval-3s5z jax repro/eval_jax.py 3s5z_vs_3s6z
bash repro/job.sh 0 eval-smacv2 jax repro/eval_jax.py smacv2_10_units
bash repro/job.sh 0 eval-sts2-clean torch repro/eval_torch.py sts2 --as-trained
bash repro/job.sh 0 eval-sts2-fixed torch repro/eval_torch.py sts2
bash repro/job.sh 0 eval-v74 torch repro/eval_torch.py v74
bash repro/job.sh 0 eval-v74-scale torch repro/eval_torch.py scale
bash repro/job.sh 0 3s5z-s0 3s5z_vs_3s6z 0
bash repro/job.sh 0 smacv2-s0 smacv2_10_units 0
bash repro/job.sh 0 hanabi-s0 hanabi 0
bash repro/job.sh 0 sts2-s0 sts2 0
```

`--as-trained` 复用原训练脚本评测时的模块状态，全程禁用梯度，不做参数更新。省略时采用 `net.eval()`。Hanabi 跨种子测试将四席分别分配给种子下标 `[s, s+1, s+2, s] mod 3`，同一组合和自博弈共用 `99999+s`。三个独立模型覆盖四个座位，其中两个座位共用一个模型。SMAX 使用 `55555+s`。脚本里的 0、1、2 对应真实训练种子 103、211、307。

## 全量训练队列

仅在新的工作目录且 0–7 号卡均空闲可用时执行。队列固定使用 8 卡，每卡同时只有一个进程，退出码非零的任务不会被当作成功。它安排两张 SMAX 地图、Hanabi 和 StS2 的 HGE 各三种子，以及相同修复下的 StS2 IPPO 三种子。在等待其余训练时安排同事 JAX 权重、StS2 和 V74 追加评测。follow.sh 等待依赖后复评重训权重。

```bash
nohup bash repro/queue.sh >logs/queue.log 2>&1 </dev/null &
nohup bash repro/follow.sh >logs/follow.log 2>&1 </dev/null &
python3 -B repro/status.py
```

为量化旧代码在未初始化缓冲区下的表现，曾开始历史对照，随后按评审方向提前停止。要在上述两条队列都已启动的新目录复测，可运行 `nohup bash repro/legacy.sh >logs/legacy.log 2>&1 </dev/null &`。它等待对应的 GPU 空闲后，直接使用原训练入口和三个种子，输出到新目录，再在统一清零的环境里重新测试。历史对照不能保证相同内存和浮点轨迹。

本次训练日志里的 Hanabi `EVAL` 已修复，训练轨迹诊断项 `tr_ep` 仍受自动重置影响，没有用于学习或报告成绩。未来在新目录运行 `git apply repro/hanabi-logging.patch` 即可同时修复这个诊断项。该补丁用上一步状态及当步奖励计算终局分，已在 256 局对照中验证公式。应用后源码哈希会改变。

初始的 V74、StS2 存档对照和 JAX 的独立 CPU 检查是本次取证的额外工作，不随训练队列重复。未初始化的历史对照只保留原结果。本次 `primary_complete=true` 表示主实验完整，`complete=false` 记录主动停止的可选对照。新目录可以用 `python3 -B repro/collect.py --partial` 查看覆盖范围，缺失的历史对照会单列。若某个任务因 GPU 被占用而跳过，待有空闲卡后用同名任务补跑。请勿删除旧证据来绕过重名检查。
