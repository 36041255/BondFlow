# 定制 HighFold 本地部署与 n15 验证

**最新状态（2026-10-29）：已迁入完整远程筛选源码与科学参数，替代下文早期“仅迁移环境/调度、旧版评分仍保留”的状态。当前配置和验证见[完整筛选迁移报告](2026-10-29-complete-screening-migration.md)。早期测试结果作为历史记录保留。**

部署日期：2026-10-28。范围是独立 HighFold/ColabFold 环境及其与现有筛选函数的连接；没有覆盖本地设计配置或替换 Rosetta 筛选源码。

## 安装位置与来源

| 内容 | 路径/版本 |
|---|---|
| 新 Conda 环境 | `/home/xjt/.conda/envs/HighFold` |
| 资源根目录 | `/home/xjt/HighFold2` |
| 项目兼容路径 | `/home/xjt/BondFlow/HighFold2`，链接到上述资源根目录 |
| 环境兼容路径 | `/home/xjt/HighFold2/localcolabfold/colabfold-conda`，链接到新环境 |
| 实际定制 Python 源码快照 | `/home/xjt/HighFold2/installed-custom/{colabfold,alphafold}` |
| 仓库源码副本 | `/home/xjt/HighFold2/HighFold` |
| 模型参数入口 | `/home/xjt/HighFold2/localcolabfold/colabfold/params` |
| 共享完整参数本体 | `/data/public/AF2/params` |
| 来源/依赖/校验清单 | `/home/xjt/HighFold2/migration` |

环境从本地 afdesign 独立克隆后，安装远程实际版本的预测依赖，再覆盖远程 **实际安装的** colabfold/alphafold 代码。175 个源码及数据文件逐一通过 SHA256 校验；官方同版本包不能代替这份快照。原 afdesign、analysis 和 BondFlow 环境均保留。

主要版本：Python3.10.20、ColabFold1.5.5、AlphaFold-ColabFold2.3.11、JAX/JAXlib及CUDA插件0.5.3、dm-haiku0.0.14、TensorFlow CPU2.20.0、NumPy2.2.6、Biopython1.85、OpenMM8.2.0、PDBFixer1.12.0。MMseqs2为18.8cc5c，HH-suite3.3.0，Kalign2为2.04。

公共目录已有完整15份参数（monomer、pTM、multimer_v3各5份，NPZ合计5,587,937,914字节），均在n15通过ZIP CRC检查并记录SHA256，使用链接接入；未重复下载或复制。没有迁移大规模MSA数据库，单序列筛选不需要它。

`migration/pip-check.txt`保留5项上游ColabFold依赖声明冲突，涉及Biopython、Haiku、importlib-metadata、NumPy和Pandas。这些安装版本对齐远程实际运行版本，保留原始包元数据，不通过修改元数据隐藏警告。兼容性以本次真实运行覆盖的路径为证据。

## 启动入口适配

新环境的`bin/colabfold_batch`增加两项本地适配，原始入口保存在`migration/colabfold_batch.original`：

1. 没有显式`--data`时补入资源根目录，解决原定制包依赖当前目录`./colabfold`的问题。显式`--data`优先。
2. 将本地筛选函数传入的`XLA_CLIENT_MEM_FRACTION`转换为定制包使用的`XLA_PYTHON_CLIENT_MEM_FRACTION`。JAX0.5.3不接受两个变量同时存在，而定制包会自动补入旧变量；首次集成测试因此回退CPU，失败证据单独保留。适配仅在环境入口完成，模型源码保持原始校验值。

直接调用Python API时，仍应显式传入`data_dir`并确保JAX显存变量不重复。在n15的V100上，本地项目函数默认显存比例0.1无法加载3模型，集成测试显式设置`XLA_CLIENT_MEM_FRACTION=0.8`后通过；这是单任务设置，不能直接用于同卡多进程。

Amber松弛还需要一项兼容修补：远程定制`alphafold/relax/amber_minimize.py`把最小化容差标成能量单位，OpenMM8.2要求力单位。真实测试先复现100次尝试失败，打开INFO日志定位单位错误后，将容差改为原数值乘`kcal/mol/nm`。补丁位于`migration/openmm8-tolerance.patch`，仅影响可选Amber松弛，不改变预测模型。原始快照175/175文件仍与来源一致；安装目录174/175一致，唯一差异为上述修补，逐文件记录见`migration/installed-source-manifest.json`。

## 测试输入与命令

测试根目录：`/home/xjt/BondFlow/outputs/highfold_n15_smoke_20261028`。

从用户指定的`MC4R/condition_MC4R5/post_refine`抽取结构0、1、3的A链，均为10残基；原始复合物未改动。`inputs/manifest.json`记录输入路径、SHA256、序列及检测到的拓扑。三个样本均未检测到首尾成环；结构3几何检测到1–9、3–10两对二硫键，其中原PDB显式LINK包含1–9。

所有计算测试在n15执行，使用Tesla V100 16GB的物理GPU1。GPU0当时报告Unknown Error，未使用。备份服务器只用于读取、校验来源信息及传输。

普通预测：三个样本、`single_sequence`、`alphafold2_ptm`、3模型、3次recycle、seed0、关闭首尾成环、不传二硫键，接近远程当前禁用二硫键约束的设置。额外对结构3传入`--disulfide-bond-pairs 1 9 3 10`验证定制路径；这两个设置的结果应分别解读。

完整命令保存在测试目录`run_predictions.sh`。可参考以下方式运行新的任务：

```bash
conda activate HighFold
export CUDA_VISIBLE_DEVICES=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export TF_FORCE_UNIFIED_MEMORY=0
unset XLA_CLIENT_MEM_FRACTION
colabfold_batch input.fasta new_output_dir \
  --msa-mode single_sequence --model-type alphafold2_ptm \
  --num-models 3 --num-recycle 3 --random-seed 0 --no-head-to-tail
```

首尾成环需显式改为`--head-to-tail`；二硫键序号从1开始，配对参数之后接一个命名选项，避免其`nargs='+'`吞入输入路径。定制CLI默认开启首尾成环，线性肽应显式关闭。

## 已取得的预测结果

PLDDT取rank1 PDB的CA B-factor均值；scRMSD调用本地项目原函数，以N/CA/C/O主链原子拟合，单位Å。

| 设置 | 结构编号 | PLDDT | scRMSD |
|---|---:|---:|---:|
| 不传二硫键 | 0 | 66.065 | 2.822 |
| 不传二硫键 | 1 | 73.618 | 4.726 |
| 不传二硫键 | 3 | 75.319 | 3.338 |
| 显式二硫键1–9、3–10 | 3 | 68.222 | 3.425 |

这些结果证明相应预测路径能执行，不代表候选达到筛选门槛。二硫键位置编码也不保证预测结构严格形成指定化学键。

本地原有`run_highfold_for_sequence`通过原`conda run -p`路径启动、默认参数定位、GPU预测及rank1解析，结构0得到PLDDT66.065、scRMSD2.822466，与直接CLI的PLDDT相同、scRMSD相差约0.000015Å。集成脚本明确断言日志含`Running on GPU`，不以CPU回退作为通过证据。

其他检查：

- 新环境JAX GPU JIT成功；线性、首尾环与二硫键位置编码数值断言通过，见`runtime.json`。
- MMseqs2实际建小数据库、Kalign实际对齐两条序列、HHsearch帮助入口通过。
- OpenMM列出Reference/CPU/CUDA/OpenCL；CUDA简单势能测试得到1.0 kJ/mol。
- 修补后对结构0预测结果执行真实CUDA Amber松弛，首次迭代成功，能量从1375.29降至24.61 kcal/mol，残基违规数0；输出`amber_relaxed_sample0.pdb`。这不替代项目Rosetta FastRelax测试。
- 四组CLI预测与额外一组项目集成共输出15个预测PDB，指标见`metrics.csv`，运行日志与失败诊断均保留。
- 最终产物核验在n15退出码0，`verification.json`为PASS；输入SHA256不变、有效预测PDB数为9+3+3、指标5行、15份权重入口齐全、来源与安装文件校验一致。验证脚本为`verify_artifacts.py`。

## 范围与复现限制

本次验证不等于远程完整新版Rosetta筛选管线已迁移。远程与本地的筛选阈值、LINK处理及PyRosetta版本差异仍见[筛选对比报告](2026-10-28-remote-screening-comparison.md)。没有在备份服务器重新预测同一输入，因而不能主张逐项分数或通过名单与远程一致。

首尾成环目前用定制位置编码的数值断言验证；三个原始样本均不是自然首尾环输入。MSA大数据库搜索、multimer实际预测及完整Rosetta FastRelax/能量/SAP筛选不属于上述短肽单序列测试的覆盖范围。更改约束、MSA或模型版本后应使用新的输出目录，避免旧缓存掩盖变化。

部署依赖清单保存在`migration/environment.yml`、`pip-freeze.txt`及`conda-explicit.txt`；重建时仍必须覆盖定制源码、应用OpenMM补丁并安装本地启动入口，仅靠环境导出文件不能恢复定制行为。

## 多节点 CPU 筛选入口（2026-10-29 更新）

入口为 `BondFlow/experiment/analysis/run_knottin_pipeline.sh`。在 n15 提交一次：

```bash
ssh n15
sbatch /home/xjt/BondFlow/BondFlow/experiment/analysis/run_knottin_pipeline.sh
```

默认使用 Slurm heterogeneous job 同时申请以下两组资源，不申请 GPU：

| 资源组 | 分区 | 节点数 | 每节点 CPU | 每节点内存 |
|---|---|---:|---:|---:|
| 0 | V100 | 5 | 16 | 64G |
| 1 | A100 | 1 | 32 | 128G |

共 6 节点、112 CPU。不固定节点名，由调度器选择可用节点；当前 A100 可用节点为 n7。两个资源组须一起获得资源，排队时用 `squeue -u xjt` 查看实际状态；test-only 预测开始日期曾出现明显异常，不能据此承诺启动时间。脚本不设置时间上限。需要改变节点数时，修改脚本两个资源组各自的 `#SBATCH --nodes`，保持每节点 16/32 CPU；勿沿用旧单节点的 `--partition/--nodelist/--cpus-per-task` 覆盖命令。

默认输入为 `BondFlow/experiment/cyclize/MC4R/condition_MC4R5/post_refine`。输出改为 `outputs/MC4R5_screening/job_<作业ID>`，避免多批结果覆盖。可指定新的空输出目录：

```bash
INPUT_DIR=/path/to/post_refine OUTPUT_DIR=/path/to/new_results \
  sbatch /home/xjt/BondFlow/BondFlow/experiment/analysis/run_knottin_pipeline.sh
```

`THRESHOLDS`、`CHAIN`、`MSA_MODE`、`NUM_RECYCLE`、`NUM_SAMPLES` 可通过环境变量覆盖。默认门槛仍为本地原配置：Binding_Energy≤-40、SAP_total≤35、PLDDT≥70、scRMSD≤3、dslf_fa13≤-1、target_chain_Energy_per_Res≤10，3 模型、3 recycle、single_sequence。该改动迁移多节点编排，并未引入远程新增的科学指标与阈值。

下游 `knottin_distributed.py` 先生成一份排序输入清单，按 CPU 数量分配互不重叠的分片（每个 A100 节点约为每个 V100 节点两倍输入）。输入结构及匹配的 bond TXT 通过软链接放入各分片目录，原有 `knottin_pipeline.py` / `energy.py` 仅扫描本分片，避免每节点重复计算全部能量。每节点一个 Slurm task；能量阶段使用 16/32 个进程，HighFold 每节点一个 CPU 预测任务。CPU affinity 限定实际可用 CPU，强制 `CUDA_VISIBLE_DEVICES=""`、`JAX_PLATFORMS=cpu`。

两个 `srun` 并行启动，任一组失败会取消另一组并以非零状态退出。全部任务退出后统一校验每个输入的能量、松弛结构及有限数值指标，拒绝重复/缺失行、无效指标和过期完成标记，然后合并。通过结构按精确名称复制，避免名字 0 匹配到 10。主要产物：

- `manifest.json`：输入来源、大小/修改时间、分片、CPU 和筛选参数。
- `shards/0000/worker.log` 等：节点独立运行日志和全部中间产物。
- `all_metrics.csv`、`energy_results/Energy_results.csv`：完整汇总。
- `passed_structures.csv`、`passed/original/`、`passed/relaxed/`：通过名单和结构。
- 根目录 `COMPLETE.json`：只有整批校验成功后产生；没有该标记的目录应视为未完成。现有非空输出目录不会自动覆盖或作为新任务复用。

### Slurm 版本兼容依赖

实际混合作业发现 V100 客户端/slurmd 为 25.11.4，而 n7 为 24.11.1；25.11 客户端向 n7 启动 step 返回 `Zero Bytes were transmitted or received`，发生在 Python worker 运行之前。通过 A100 短诊断作业读取 n7 系统客户端及插件，在共享目录部署独立的 **13 MiB** 兼容包：

- `/home/xjt/.local/opt/slurm-24.11.1/bin/srun`：n7 的 24.11.1 客户端。
- `lib/`：同版本插件和 libslurmfull。
- `slurm.conf`：n15 当时的 configless 配置快照，追加本包 `PluginDir`。
- `compat-bin/srun`：只为此调用设置匹配配置/库路径，再 exec 客户端。
- `deployment.json`：来源、版本及文件 SHA256。

正式脚本默认使用该 `compat-bin/srun`，可用 `SRUN_EXE` 指定另一个已验证的兼容客户端。系统 Slurm 服务没有调整。仅复制 Git 仓库无法恢复此外部依赖；迁移机器时需一起保留该包。集群配置改变后，应重新读取当前 `/run/slurm/conf/slurm.conf` 更新快照并保留隔离的 `PluginDir`；集群版本统一后再重新测试系统客户端。

### 本次验证

测试目录：`outputs/knottin_multinode_smoke_20261029/`。12 项针对性回归通过，包括权重分片、bond sidecar、空分片、漏算/重复/NaN 拒绝、两组失败传播及 A100 提前失败取消 V100。正式 5×16 + 1×32 脚本已在 n15 通过 `sbatch --test-only`；未提交全量 MC4R5 筛选。

作业 125471 在 n11、n12、n7 验证兼容客户端的跨节点启动及完整汇总：7 个**模拟评分输入**，分片 2/2/3，CPU affinity 分别严格限制为 16/16/32，7 行汇总、6 个通过结构。该项验证调度与结果编排，不作为科学评分证据。初次 125464 的 n7 启动失败已如实保留日志。最终正式代码的缩小版（仅将 V100 节点数由 5 改为 2，并限制测试时间）作业 125475 同样在三节点成功，自动使用默认兼容客户端并验证更新后的监控/预检。`verify_artifacts.py` 在 n15 核对分片、指标覆盖、CPU affinity、精确结构复制、真实样本产物及兼容包 SHA256，`verification.json` 为 PASS。

作业 125466 在 n15 用原始完整复合物 `final_refined_structure_0.pdb` 从零运行 Rosetta FastRelax、能量、SAP、CPU HighFold（3 模型/3 recycle）与汇总，4 分 28 秒完成；`real_results/COMPLETE.json` 为 1 evaluated / 0 passed。主要结果：Binding_Energy=-5.8947、SAP_total=15.1280、PLDDT=65.783、scRMSD=2.91037Å、dslf_fa13=0、目标链每残基能量=0.6125。未达到现有门槛属于正常筛选结果。FastRelax 随机性及使用松弛后参考结构会影响分数，不能据此宣称与远程历史名单逐项一致。
