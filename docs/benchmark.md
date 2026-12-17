# 环肽 benchmark

统一入口整合原有 BondFlow、AFCycDesign、RFdiffusion + LigandMPNN、DiffPepBuilder 脚本，并加入现代 APCyc bundle、CP-Composer 和可选的 BoltzGen `peptide-anything` 适配器。FuncBind 已从评估入口和模型注册中移除。模型在各自环境运行，评估通过 JSONL manifest 连接。

配置在 `BondFlow/config/benchmark/cyclic_peptide.yaml`。项目代码仍在当前仓库，模型代码、权重和缓存默认位于共享目录 `/home/public/BondFlow`。APCyc、HighFold4 和 CP-Composer 使用用户 Conda 环境目录；BoltzGen 使用系统 Conda 环境 `/home/miniconda3/miniconda3/envs/BoltzGen`。路径由 `BONDFLOW_SHARED_ROOT`、`BONDFLOW_CONDA_ROOT`、`BONDFLOW_BOLTZGEN_CONDA_ROOT` 和 `BONDFLOW_CONDA_EXE` 覆盖，其他用户只需调整环境目录即可复用共享资源。修改 `run.datasets`、`run.models`、各模型参数以及 `metrics` 即可选择实验。

BondFlow benchmark 默认使用 `inference_step: 200` 和 `sidechain_refine_steps: 50`。后者只作用于 benchmark 生成配置；普通 `BondFlow/sample.py` 配置未设置时仍使用 100 步。可在 `models.bondflow` 中修改这两个值，或直接给旧版批处理脚本传 `--inference-step`、`--sidechain-refine-steps` 覆盖。

一键 benchmark 的二级结构统计默认优先使用 DSSP，合并为 H（H/G/I）、E（E/B）、C（其余）三类；评估环境需要安装 `dssp` 或 `mkdssp`。DSSP 失败或未返回肽链分类时保留原有 φ/ψ 近似回退。修改仅对新启动的评估生效；已有结果需重新评估 `composition` 后才会更新。

无 guidance 对照使用 `BondFlow/config/benchmark/cyclic_peptide_bondflow_unguided.yaml`；随机位点对照使用 `BondFlow/config/benchmark/cyclic_peptide_bondflow_random_sites.yaml`。两者均关闭全部 guidance，并保留 200 步采样、50 步侧链精修及每靶点 10 条设计。随机位点组的 `models.bondflow.random_bond_sites: {count: 1, min_sequence_separation: 4, seed: 20261205}` 对全部靶点的每条设计均匀抽取一对序列位置差至少为 4 的残基主体节点；固定这条连接及其他肽内非连接，不固定氨基酸或化学键型，不把 N/C 端功能节点当作残基主体。每条的实际配置和计划位于 `configs/tasks/<target>/design_XXX.yaml` 和 `.sites.json`；manifest 的 `planned_site_pairs` 与实际化学键分开保存。`Site_Constraint_Declared_Success` 检查输出是否声明了指定连接，`Site_Constraint_Realized_Success` 检查该连接是否通过统一闭环验证；后者缺失验证时留空，生成失败时计 0。该位点对照不包含强制首尾环化条件。

```bash
export BONDFLOW_SHARED_ROOT=/home/public/BondFlow
export BONDFLOW_CONDA_ROOT="$HOME/.conda/envs"
export BONDFLOW_BOLTZGEN_CONDA_ROOT=/home/miniconda3/miniconda3/envs
export BONDFLOW_CONDA_EXE=/home/miniconda3/miniconda3/bin/conda
export BONDFLOW_ANALYSIS_PYTHON="$HOME/.conda/envs/analysis/bin/python"
```

```bash
conda activate BondFlow
python -m BondFlow.experiment.model_eval.run_benchmark \
  --config BondFlow/config/benchmark/cyclic_peptide.yaml
```

首次使用可以检查资源或打印将执行的生成命令：

```bash
python -m BondFlow.experiment.model_eval.setup_benchmark \
  --config BondFlow/config/benchmark/cyclic_peptide.yaml --check
python -m BondFlow.experiment.model_eval.run_benchmark \
  --config BondFlow/config/benchmark/cyclic_peptide.yaml --dry-run
```

`--dry-run` 不启动模型，不创建实验输出。`--check` 返回 2 表示尚有资源缺失。

## 安装与当前资源

共享源码和权重位于 `/home/public/BondFlow/external/`，BoltzGen 缓存也位于该目录；这些大文件不进入 Git。APCyc、BoltzGen、HighFold4 和 CP-Composer 使用独立 Conda 环境。统一安装入口为：

```bash
python -m BondFlow.experiment.model_eval.setup_benchmark \
  --config BondFlow/config/benchmark/cyclic_peptide.yaml --download-pdb
```

可重复使用 `--component apcyc`、`--component cp_composer`、`--component boltzgen`、`--component highfold4` 选择要安装的组件。BoltzGen 默认在 `run.models` 中，安装入口会创建环境并预下载适用于 `peptide-anything` 的 checkpoint；首次生成仍会按需初始化 ESMFold2 运行时。

APCyc 使用共享的 `/home/public/BondFlow/external/APCyc/weights/apcyc-base.pt`，已通过官方 `apcyc.checkpoint.load_bundle` 的严格 state-dict 加载（337 个 tensor），并记录 SHA256。权重目录由 Git 忽略。setup 会复用现有权重，不触发 Hugging Face 请求；缺失权重时仍可按 [官方仓库](https://huggingface.co/qiaoqian0214/APCyc) 授权后用 `HF_TOKEN` 下载。APCyc 通过现代 `apcyc.sample` API 生成，之后由 CPSea 做物理闭环；旧 `api.run` runner 保留独立调用。本机 `5lso` 的 1+8 条生成 smoke 中模型均能采样，但 0/9 条通过严格化学闭环检查，当前结果不能视作有效设计，详情见实现报告。

CP-Composer 官方 checkpoint 已下载并校验，位于共享 `/home/public/BondFlow/external/CP-Composer`；运行环境路径由 `models.cp_composer.python` 配置。首尾环化、二硫键均完成真实采样和闭环测试。适配器在每条设计开始前选择端点，在该条扩散采样期间保持约束固定；二硫键条件还在解码前固定所需 Cys，之后调用官方 idealize 和标准 CHARMM 闭环。失败但可解析的结构仍以 `status: ok` 进入独立指标，`closure_status: failed` 单独报告闭环失败。没有结构的尝试为 `status: failed`。

BoltzGen 已加入默认 `run.models`。如需单独检查或运行其他模型，可在配置中移除它。默认配置会通过清华 PyPI 镜像安装 CLI，并使用 `https://hf-mirror.com` 下载模型：

```yaml
run:
  models: [bondflow, boltzgen]
```

```bash
python -m BondFlow.experiment.model_eval.setup_benchmark \
  --config BondFlow/config/benchmark/cyclic_peptide.yaml --component boltzgen
python -m BondFlow.experiment.model_eval.run_benchmark \
  --config BondFlow/config/benchmark/cyclic_peptide.yaml
```

安装器会创建独立的 Python 3.12 Conda 环境、安装 PyPI `boltzgen` 包并下载 design-adherence/diverse、folding、inverse-fold checkpoints。`models.boltzgen.cache_dir` 控制 Boltz 与 Hugging Face 缓存位置。首次真正的 `peptide-anything` 运行还会自动建立 ESMFold2 隔离运行时并下载约 33 GB 权重；该运行时要求兼容 CUDA 13 的 NVIDIA 驱动。`setup_benchmark --check` 会检查 CLI 和 GPU 选择。

适配器支持线性肽、首尾环肽、二硫键和异肽键。每个 target 从参考复合物选取目标受体链与结合位点，设计肽长度取参考肽链长度；未设置 `topology` 时按 `head_tail` 处理。可以给一个模型配置 `topology_plan`，把本次 `num_designs` 分配给多个拓扑；所有配额之和必须等于 `num_designs`。每个拓扑展开为独立单设计约束任务，计划拓扑和实际拓扑分别写入 manifest：

```yaml
models:
  cp_composer:
    num_designs: 8
    topology_plan:
      - {topology: head_tail, num_designs: 4}
      - {topology: disulfide, num_designs: 4}
  boltzgen:
    num_designs: 8
    budget: 8
    topology_plan:
      - {topology: head_tail, num_designs: 3}
      - {topology: disulfide, num_designs: 3}
      - {topology: isopeptide, num_designs: 2}
```

配额是每个 target 的**尝试数**，不保证每类成功闭环。CP-Composer 的配额总数必须等于 `num_designs`；BoltzGen 在混合模式下要求 `budget == num_designs`，避免筛选消除某类配额。移除 `topology_plan` 可恢复原先单拓扑模式及独立的 BoltzGen 中间候选/最终筛选数量设置。修改候选总数时要同步修改计划中的数量。

二硫键位置在没有显式 `bonds` 时按种子逐条独立采样，序号差至少为 3，并固定为 Cys；异肽键采样 Lys NZ 到 Asp/Asn CG，在 BoltzGen 序列模板中固定两端残基，再提供原子级成键约束。相同 seed、target、拓扑和设计索引会得到相同位置，独立抽样允许重复位点。首尾环肽固定连接第一位 N 与末位 C。BoltzGen 的侧链环化每条启动独立规格运行，会增加进程及模型加载时间，这些开销会计入生成速度。

`planned_topology` / `planned_bonds` 记录计划；`topology_type` 记录输出声明的成键类型（可包含多种键型），不代表闭环几何已通过。生成 manifest 中的 `closure_status` 仅记录模型后处理诊断，评估结果中另存为 `model_closure_status`。失败尝试不会补成别的类型，也不会被静默丢弃。

目前可强制分配的适配器只有 CP-Composer 和 BoltzGen。APCyc 自主预测 head-tail/disulfide/isopeptide；DiffPepBuilder 尝试二硫键并可能回退线性；这些模型按实际输出统计。BondFlow、AFcycDesign 和 RFdiffusion/MPNN 的现有接口未接入多拓扑配额。给这些模型设置 `topology_plan` 会明确报错。

二硫键也可显式给出肽链内、从 1 开始编号的 SG-SG 端点：

```yaml
datasets:
  highfold_cycpep:
    cases:
      5lso:
        peptide_chain: D
        receptor_chains: [B]
        topology: disulfide
        bonds:
          - {res1: 1, atom1: SG, res2: 4, atom2: SG, type: disulfide}
```

单拓扑时可继续使用数据集 `cases.<target>.bonds` 或模型 `bonds`；混合模式要把固定 `bonds` 放到对应的 `topology_plan` 条目内，避免参考结构的一种键型污染其他生成类型。省略计划条目的 `bonds` 时随机采样。BoltzGen 异肽键已通过官方规格解析检查，最终生成与化学闭环尚未完成实测验证；HighFold4 当前不支持异肽键，相关 scRMSD/PLDDT 会标为不支持，其他可计算指标继续运行。内酯及其他键型尚未接入。

HighFold4 官方公开源码缺少 polymer bond 特征接口。安装器把固定版本的官方补丁接入固定版本 AlphaFold3，并补充仅支持标准氨基酸单链的成键特征转换，关闭未公开的 cyclic-offset 功能。使用官方 AF3 权重中已有的 bond embedding 参数；无新增随机模型参数。共享 `/home/public/BondFlow/external/HighFold4/highfold4_provenance.json` 记录源码补丁、参数及真实测试通过的拓扑。指标应报告为 **HighFold4 + BondFlow polymer compatibility patch**。当前线性、首尾环化和二硫键均完成真实单体推理；其他键型返回 `unsupported`。HighFold4 预测的成键几何仍可能不合理，高 PLDDT 不能作为闭环成功的证明。

Foldseek 的本地 PDB 2022-09-28 mmCIF 快照已转换为数据库，前缀为 `/home/public/BondFlow/external/foldseek/pdb_2022_09_28/pdb`。配置中的 `database_version` 固定记录该快照日期；该数据库不是实时 PDB 发布，因此跨实验时应保持版本一致。Novelty 查询固定提取肽链 qTM，不使用复合物整体 TM。

## 数据集接口

每个数据集提供 `benchmark_dir`，其中一个 PDB/mmCIF 对应一个 target，文件名去掉扩展名就是 `target_id`。新增数据集只需增加配置：

```yaml
run:
  datasets: [highfold_cycpep, second_dataset]
datasets:
  second_dataset:
    benchmark_dir: /data/second/complexes
    targets: [case1, case2]       # 可选子集
    cases:
      case1:
        peptide_chain: C         # 参考结构的肽链
        receptor_chains: [A, B]
        design_peptide_chain: B  # 导入旧设计时的肽链，可选
```

显式链设置优先。未提供链时保留旧流程的最短氨基酸链选择，并在 manifest 中记录 `chain_selection`。APCyc 和 CP-Composer 目前生成输入支持 PDB；通用导入及评估支持 PDB/mmCIF。多受体链在模型条件中合并，输出恢复原始受体链后再闭环，避免跨链伪肽键。

CP-Composer 可使用 `models.cp_composer.topology: head_tail` 或 `disulfide`，也可用上面的 `topology_plan` 混合生成。单拓扑模式下可提供固定的肽内端点，例如数据集 `cases.case1.bonds`：

```yaml
bonds:
  - {res1: 1, atom1: SG, res2: 4, atom2: SG, type: disulfide}
```

位置均为肽链内从 1 开始的序号。序列及闭环拓扑会在输出中校验。CP-Composer 的发布权重有肽长上限，适配器根据 checkpoint 的位置嵌入大小检查并报错。

## 只生成或评估既有结果

```bash
# 只生成
python -m BondFlow.experiment.model_eval.run_benchmark --config CONFIG.yaml --stage generate
# 只评估并汇总
python -m BondFlow.experiment.model_eval.run_benchmark --config CONFIG.yaml --stage evaluate --stage aggregate
# 只重新汇总已有指标
python -m BondFlow.experiment.model_eval.run_benchmark --config CONFIG.yaml --stage aggregate
```

旧结果通过 `datasets.<id>.design_roots.<model>` 接入：

```yaml
design_roots:
  bondflow: {root: /data/existing/bondflow}
  cp_composer: {manifest: /data/existing/composer.jsonl}
```

目录模式识别 `<root>/<target_id>/.../*.pdb` 或文件名前缀 `<target_id>_...`；用 `models.<id>.design_subdir` 限制 `post_refine` 等结果目录。对于其他布局，推荐显式 manifest，避免文件名猜测。

每行 manifest 示例：

```json
{"target_id":"case1","design_id":"d0","structure_path":"case1/d0.pdb","peptide_chain":"B","sequence":"ACGGC","bonds":[{"res1":1,"atom1":"N","res2":5,"atom2":"C","type":"head_tail"}],"topology_status":"known","status":"ok"}
```

`structure_path` 相对于 manifest 所在目录。系统补齐 `dataset_id`、`model_id` 和参考结构路径，并校验序列、链及 ID 唯一性。无成键元数据且无明确成键证据时，拓扑为 `unknown`；不会当成线性肽。显式 `bonds: []` 表示已知线性拓扑。

## 指标和结果

正式和 smoke 配置默认运行 HighFold4 肽链单体复预测，关闭复合物复预测（`metrics.complex_self_consistency: false`）。需要单独测试复合物时，将该项的 `false` 替换为 `metrics.self_consistency` 下的 HighFold4 参数，并按需调整 `timeout_seconds` 等运行参数。

每个 dataset/model 生成阶段会先列出该数据集的全部靶点和设计任务，再由共享 GPU 池动态派发；一个任务完成后，该卡立即取队列中的下一项，不预先把靶点切给固定 GPU。所有模型统一采用“一条设计 = 一个 GPU 队列任务”：BondFlow 每个任务把 `num_designs` 固定为 1，AFCycDesign、DiffPepBuilder、APCyc、RFdiffusion+MPNN、CP-Composer 和 BoltzGen 也分别处理一条设计。CP-Composer/BoltzGen 的拓扑配额仍按计划展开成独立任务，二硫键和异肽键的随机成键位置按设计种子固定。这样每条设计都有独立的任务开始/结束时间，可以比较单条延迟；模型加载和进程启动仍会计入对应任务。可派发任务少于 GPU 数时，多余 GPU 保持空闲，不会制造额外设计。当前 benchmark 入口仍按配置顺序逐个运行 dataset/model；每个 runner 内的全部目标共享该轮 GPU 队列。

CPU 指标在每轮 dataset/model 评估中共用 `resources.cpu_workers` 个加权任务槽，该轮所有靶点和设计的评分任务都进入同一池：参考结构能量、逐设计 TM/闭环/组成、逐设计 Rosetta 能量、两种 Foldseek Novelty 和两两 TM。Foldseek 搜索使用 CPU，不需要 GPU；每项任务按各自配置的 `threads` 计槽，两种 Novelty 使用同一 PDB 数据库时仍是独立检索任务。依赖未就绪的 pairwise TM 等待对应结构的肽链提取，其余任务照常占用空闲槽。槽释放后会立即接下一个当前可运行任务，例如 Foldseek 结束后由评分补位。FastRelax 仍在各自的 Rosetta 能量任务中执行。HighFold4 单体和可选复合物任务则使用独立 GPU 队列，每卡同时一条，空闲后接下一条。

- **Peptide_Novelty**：从完整结构提取设计肽链，执行 Foldseek `easy-search`，输出 `query,target,qtmscore,qlen`。只对肽链结构检索，qTM 按查询肽长归一化。每条设计取最高 qTM，模型汇总 `1 - mean(max qTM)`，越高越新颖。
- **Complex_Peptide_Novelty**：对完整蛋白–肽复合物执行 `easy-multimersearch`，仍只取 manifest 映射的肽链 `qtmscore`，不使用复合物整体分数或受体链分数；使用同一公式独立汇总，可用于与复合物检索方法比较。
- 在 YAML 中，`metrics.novelty` 配置肽链单独检索，`metrics.complex_novelty` 配置复合物检索；两项分别设置为 `false` 可单独关闭。结果表同时保留兼容列 `Novelty`，它等于 `Peptide_Novelty`。
- 两项 Novelty 都默认使用 Foldseek `--alignment-type 2` 和 `--tmscore-threshold 0.0`。`ignore_same_id: true` 会从结果中排除 target 名称中可识别为该设计参考 PDB ID 的命中。搜索无命中或所有命中均被排除时记为 null/`no_hit`，不直接设为 Novelty=1；链映射不明或搜索失败记为 null/`error`。短肽的常规预筛选可能漏掉结构相似命中，可按需设置 `exhaustive: true` 做敏感性检查，代价是对大库逐结构比对更慢。
- **Training_Novelty**：配置 `training_db` 后，对 BondFlow 使用肽链单独搜索训练集数据库，单独输出，避免与 PDB Novelty 混合。
- **结构多样性**：同一模型、同一靶点的设计肽链两两用 USalign 比较，取双向归一化 TM-score 的均值，再计算 `Ligand_Diversity_MeanPairTM = 1 - mean(pairwise TM-score)`，越高越多样。没有有效结构对时为空，全部骨架相同时为 0。模型汇总列 `Ligand_Diversity_MeanPairTM_target_mean` 对有有效值的靶点等权平均。旧表中的 `Ligand_Diversity_MeanPairTM_minus1` 是相反数；重新评估、聚合和配套 notebook 读取旧表时会转换，新输出使用正向列。
- **肽链参考集结构指标**：`metrics.peptide_reference` 使用每行一个肽链的 manifest（默认 `/data/xjt/BondFlow/peptide_fromPDB_20261202/manifest.jsonl`），从源 mmCIF 按 manifest 指定的链提取肽链；当 manifest 的 `chain_id_namespace` 是 `label_asym_id` 时，自动使用对应的 `auth_chain_id` 访问文件。随后用 Foldseek `easy-search` 以参考肽为 query、生成肽为 target。`ShortPeptide_PDB_Coverage_at_<qTM>` 是达到 qTM 阈值的参考肽比例，`ShortPeptide_PDB_Matching_qTM` 是参考肽到生成集的平均最高 qTM。默认阈值为 0.5、0.6、0.7；结构比较不包含受体链。`deduplicate: sequence_topology` 可避免重复序列/拓扑重复计权，`exclude_same_pdb_id: true` 排除与 benchmark 输入 PDB 相同的参考条目。
- **肽链拓扑指标**：同一参考 manifest 的 `bonds` 和 `topology_type` 用于 CS-GED。`Topology_Novelty_CS_GED` 是生成肽到参考拓扑的平均最近邻距离，越高越新；`Topology_Coverage_CS_GED_at_<δ>` 是参考拓扑被生成拓扑覆盖的比例，越高越好；`Topology_Matching_CS_GED` 是参考到生成的平均最近邻距离，越低越好；`Topology_Diversity_MeanPairCSGED` 和 `Topology_Diversity_Entropy_at_<δ>` 衡量生成拓扑多样性。主列是 micro（按样本数加权），对应的 `_Macro` 列对拓扑类型等权；各类型还有独立列。linear 数量过多时不能只看 micro。拓扑阈值默认 0.1、0.2、0.3，权重记录在 `reference_metrics.json`。
- **统一边匹配（`cs_ged_unified_edges_v2`）**：首尾 N–C 键与二硫键、异肽键、内酯键一起参与最小代价匹配，不再另外施加首尾环状态差异惩罚。单边替换代价为 `w_geometry × spacing差异 + w_bond_type × 类型不一致 + w_bond_role × 官能团角色不一致`；未匹配边的插入或删除代价统一为 1。总距离为 `(w_length × |L1-L2|/max(L1,L2) + 最小边编辑代价) / (w_length + max(边数1,边数2,1))`，其中边数包括首尾键。首尾环的序列起点可循环重编号，首尾键始终表示当前起点处的整条主链闭合边（spacing 为 `(0,1,0)`），侧链交联随起点平移；所有合法起点组合取最小值，包括长度不同的比较。原子与残基的对应关系随重编号保留。默认权重仍为 `0.20/0.45/0.25/0.10`，权重会先归一化，属于自定义参数。旧公式的拓扑数值需要重算；JSON 中 `topology.distance_version` 和汇总列 `Topology_Distance_Version` 区分距离版本。
- 参考集没有 lactone 记录，lactone 的同类型 Coverage 为 `unavailable`；isopeptide 只有一条参考记录，相关值标记 `low_support`。未知拓扑、失败结构和无命中保留状态，不转换为 0。该参考评估只比较肽链与肽链，不计算复合物 Novelty、结合位点 Coverage 或 Rosetta 结合能。
- **scRMSD / PLDDT**：HighFold4 输入仅含肽序列和成键拓扑，单链、空 MSA、空 templates，不输入靶蛋白或生成坐标。按预测器最高 `ranking_score` 选取输出，再严格检查同序列、完整 Cα 原子，计算去平移、去旋转的 Cα Kabsch RMSD（Å）及 Cα PLDDT 均值（0–100）。未知/不支持拓扑、资源缺失、预测失败有独立状态和 null。
- **HighFold4 scRMSD 通过率**：按拓扑使用固定阈值：`linear <= 3.0 Å`、`head_tail <= 1.0 Å`、`disulfide <= 2.0 Å`，组合的 `disulfide+head_tail <= 2.0 Å`。`HF4_scRMSD_Pass_Rate_Micro` 为所有 HighFold4 支持拓扑的 `passed / supported`，`HF4_scRMSD_Pass_Rate_Macro` 为有样本拓扑通过率的等权平均；`HF4_scRMSD_Valid_Rate` 单独报告有限 RMSD 的比例。异肽键、内酯键等不支持拓扑不进入分母，并保留对应的零计数列；不再计算端到端通过率或 RMSD CDF。
- **complex_scRMSD / complex_PLDDT**：设置 `metrics.complex_self_consistency` 后，HighFold4 接收生成复合物的受体链与肽链序列，以及肽内拓扑；受体内二硫键从 `benchmark_path` 中按受体序列精确匹配后提取，只传 SG-SG 键拓扑。MSA 和模板保持关闭，预测输入不包含任何结构坐标。若参考结构缺失或没有精确匹配的受体链，复合物指标记为失败，不静默忽略受体拓扑。取最高 `ranking_score` 的预测，以受体所有 Cα 原子拟合刚体变换并应用到预测肽链，再计算肽链 Cα 姿态 RMSD（Å）；`complex_PLDDT` 是预测肽链 Cα PLDDT 均值（0–100）。这与不含靶蛋白的单体 scRMSD 分开报告；拓扑不支持或推理失败时仅复合物指标为 null，其他指标继续计算。HighFold 使用标准 padded bucket（256、512、768 等）；可用 `buckets` 显式覆盖，或用 `bucket_size` 指定最低 bucket，避免长靶点退化为动态精确尺寸。首次启用复合物指标前需运行 HighFold4 的多链 smoke 验证。
- **闭环**：所有模型用同一份 `evaluation.link_csv` 对生成结构做肽链内部的键长、键角和二面角检查。有成键清单时逐条检查声明的受支持环化边，只有全部边通过才记为 `Cyclization_Success=1`；部分通过也记为失败。`Closure_Edge_Passed`、`Closure_Edge_Total` 和 `Closure_Edge_Pass_Rate` 同时报告边级结果。未知成键类型不计入闭环成功判断；没有清单时从坐标推断，但由于没有声明边，边级闭环率标为 unavailable。评估表的 `closure_status` 和汇总 `closure_n_*` 均来自设计级检查（`passed`、`failed`、`not_run` 或 `error`）；后处理诊断归入 `model_closure_*`。通过表示所有声明的受支持环化边均符合几何规则。
- 原有 TM、成键、氨基酸/二级结构分布和 PyRosetta 界面结合能仍调用原评估脚本；manifest 指定的肽链和肽内键传入该脚本。正式和 smoke 配置均默认 `metrics.energy: {relax: true}`，先对设计和参考复合物运行 FastRelax，再计算界面 dG。需要跳过松弛时可显式设置 `metrics.energy: {relax: false}`。该 dG 是 Rosetta 评分单位（REU），不是实验 kcal/mol。`evaluation.python` 默认指向 analysis 环境，可用 `BONDFLOW_ANALYSIS_PYTHON` 覆盖，`setup_benchmark --check` 会验证其中的 PyRosetta 导入。
- **相对于参考结合肽的 Rosetta 界面 ΔG 改善量**按同一靶点的 `Benchmark_Binding_Energy_dG - Binding_Energy_dG` 计算。逐条结果的 `Binding_Energy_Improvement_vs_Ref` 以 REU 为单位，正值代表设计的界面评分更低。模型汇总的同名列是所有有效设计的平均改善量，`Binding_Energy_Improvement_vs_Ref_n_valid` 是有两项有效评分的设计数，`Binding_Energy_Better_Than_Ref_Rate` 是其中改善量大于零的比例。缺少任一评分时，逐条结果留空。
- **生成速度**：所有模型在统一入口实际生成时自动计时，无需新增 YAML 选项。每个数据集、每个模型记录一次完整生成流程的墙钟耗时，输出以下字段。

| 生成速度字段 | 含义 |
| --- | --- |
| `generation_wall_seconds` | 调用模型 runner 至返回的总耗时（秒） |
| `generation_seconds_per_design` | 总耗时 / 已生成结构数（秒/条，越低越快） |
| `generation_task_seconds_mean` | 单设计 GPU 任务耗时的平均值（秒/条，包含该任务的启动、加载、采样和内置后处理） |
| `generation_task_seconds_median` | 单设计 GPU 任务耗时的中位数（秒/条） |
| `generation_designs_per_hour` | 已生成结构数 × 3600 / 总耗时（条/小时，越高越快） |
| `generation_n_generated` / `generation_n_records` | 本次计时对应的已生成结构数 / 结果记录数，后者包含失败或缺失候选 |
| `generation_gpu_ids` / `generation_configured_gpu_count` | 该 runner 配置的 GPU ID 和数量；动态队列会按可用任务数使用这些 GPU |
| `generation_timing_status` | `measured` 完整生成、`partial` 部分或全部候选失败、`failed` 生成进程异常、`imported` 导入旧结果、`unavailable` 无匹配计时 |

计时包含 runner 内的输入预处理、进程启动、模型加载、采样以及该模型内置的闭环、优化和导出步骤；不包含安装/下载、缓存校验、统一 manifest 归一化及独立的 Foldseek、HighFold4、TM、能量评估。`generation_seconds_per_design` 是整批墙钟耗时的并发摊销吞吐，`generation_task_seconds_mean/median` 是单设计任务延迟；两者都要结合 GPU 数量解读。闭环失败但已输出结构的 APCyc 候选计入生成数；失败尝试消耗的时间保留在分子中，需结合失败数解读。没有生成结构时，秒/条为空，每小时生成数为 0；计时时长为 0 时两项速度均为空。

计时写入 `<dataset>/<model>/generation_timing.json`，并关联该次 manifest 的哈希；汇总在模型 `summary.csv` 和根目录 `run_summary.csv`。缓存命中保留原始生成计时，`run_status.json` 的 `generation_execution` 显示 `cached`，不会记录缓存读取速度。纯导入结果和旧版本无计时的结果显示空速度；聚合时发现 manifest 与计时不匹配也显示空值。新生成会归档旧计时。需要重新测量时使用新的 `--output-root`。比较模型速度应使用相同目标、候选数量、硬件和并行设置，同时记录各模型的生成/闭环参数。

输出目录：

```text
outputs/cyclic_benchmark/
  resolved_config.yaml
  provenance.json
  run_status.json
  run_summary.csv
  <dataset>/<model>/
    manifest.jsonl
    generation_timing.json    # 一次实际生成的总耗时、输出数和 GPU 配置
    reference_metrics.json    # 肽链结构/拓扑参考集 Novelty、Coverage、Matching、Diversity
    design_metrics.jsonl
    design_metrics.csv
    summary.csv
    existing/                 # 原有评估表
    metrics/<target>/<design>/ # Foldseek 原始检索、HighFold4 输入输出及日志
```

汇总包含候选总数、已生成/生成失败数、各指标有效样本数，以及闭环和拓扑状态计数。`planned_topology_n_<type>` 是计划尝试数，`topology_type_n_<type>` 是输出声明类型计数；失败缺失结构计入 unknown。manifest 的 `status: ok` 表示结构已生成，`topology_status` 表示拓扑可信度。闭环失败但结构存在的候选仍进入可计算的 TM、Bond/Cyclization、Novelty、组成和重折叠指标；拓扑不合法或未知时，依赖拓扑的 scRMSD/PLDDT 会标为 unsupported。闭环失败率作为结果报告，不会使整个模型运行失败。缺失值不参与均值。没有结构的尝试或指标运行错误仍会令最终退出码为 1，详情见 `run_status.json`。

缓存同时检查配置、结构/成键文件、适配器与外部源码/权重/数据库身份，以及输出文件哈希。资源路径相同而内容变化会失效；大型 Foldseek 数据库记录文件大小/mtime 和声明版本，正式实验应冻结数据库。指标失败后不会永久缓存失败；配置变更后旧汇总会存入 `history/`。HighFold4 重跑使用新预测目录并归档旧输出。不同实验建议使用不同 `run.output_root` 或 `--output-root`。

## 验证

```bash
conda run -n analysis python -m pytest \
  BondFlow/tests/test_benchmark_work_pools.py \
  BondFlow/tests/test_benchmark_topologies.py \
  BondFlow/tests/test_boltzgen_benchmark.py \
  BondFlow/tests/test_benchmark_timing.py \
  BondFlow/tests/test_benchmark_energy_config.py \
  BondFlow/tests/test_benchmark_workflow.py \
  BondFlow/tests/test_benchmark_metrics.py \
  BondFlow/tests/test_apcyc_benchmark_runner.py \
  BondFlow/tests/test_bondflow_benchmark_refinement.py \
  BondFlow/tests/test_cp_composer_benchmark.py \
  BondFlow/tests/test_diffpepbuilder_benchmark.py \
  BondFlow/tests/test_highfold4_benchmark.py \
  BondFlow/tests/test_legacy_benchmark_chains.py \
  -q -k 'not test_setup_rejects_corrupt_existing_decompressed_weights'

conda run -n HighFold4 python -m pytest \
  BondFlow/tests/test_highfold4_benchmark.py::test_setup_rejects_corrupt_existing_decompressed_weights -q
```

这些测试不要求模型权重或 GPU；HighFold4 安装器测试需使用包含 `zstandard` 的 HighFold4 环境。实际安装和推理证据见 `docs/reports/2026-11-16-benchmark-implementation.md`；多拓扑采样的真实小测见 [2026-11-18 验证报告](reports/2026-11-18-benchmark-topology-quotas.md)。单元测试通过不等同于所有外部模型已可运行。
