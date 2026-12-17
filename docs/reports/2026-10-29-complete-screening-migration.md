# 远程完整筛选迁移与本地配置

本次迁移完整的远程科学筛选实现及其默认参数，包括 `knottin_pipeline.py`、`energy.py`、`evaluate_knottins.py` 和一致的 `calc_sap.py`。保留本地 CPU-only 的 V100 16 CPU/节点、A100 32 CPU/节点及分片汇总。此前只有环境/调度迁移的状态已被本次更新替代。

## 来源与备份

归档目录：`/home/xjt/BondFlow/outputs/knottin_full_migration_20261029/`。

- `remote_original/`：此前 2026-10-28 只读获取的远程源码原件。
- `local_before/`：本次替换前的本地代码，便于恢复。
- `source_manifest.json`：远程原件 SHA256、安装文件 SHA256、函数差异及规则文件来源。
- `local_adaptations.patch`：远程原件到本地安装文件的适配差异。
- `retained_local_rosetta_params/`：仓库原有 SERX/THRX/TYRX 残基参数备份。

当前 `127.0.0.1:2222` 连接被拒绝，因此使用已保存且 SHA256 与当时快照匹配的源码，没有声称拉取了服务器当前最新版本。`BondFlow/config/link.csv` 与远程快照逐字一致。快照不含三个残基 params 的内容，所以保留本地原有文件并记录 SHA256，尚未核对其与远程逐字一致。

## 科学设置

启动脚本保留远程的完整科学配置与参数构建块，可在脚本中直接查看各项开关。默认设置：

```json
{"Binding_Energy": -40, "SAP_total": 35, "PLDDT": 80, "scRMSD": 3, "dslf_fa13": -1, "target_chain_Energy_per_Res": 10, "Disulfide_Bonds": 0, "Amide_Bonds": 0, "Lactone_Bonds": 0, "Covalent_Bonds": 2, "Hydrogen_Bonds_Inter_Chain": 0, "Hydrogen_Bonds_Intra_Target_Chain": 0, "Hydrogen_Bonds_Total": 0, "Rg_Calpha": 50}
```

比较方向与远程代码一致：PLDDT、成键数、氢键数为下限；Binding_Energy、SAP、RMSD、dslf、目标链每残基能量和 Rg 为上限。PackStat/fa_dun 默认提取但不在默认阈值中。

| 配置 | 默认行为 |
|---|---|
| HighFold 二硫键约束 | 禁用；检测/统计二硫键的功能保留 |
| HighFold 头尾环化 | 依结构检测，未强制禁用 |
| MSA | single_sequence，清空外部 MSA 参数 |
| 模型/recycle | 3 / 3 |
| LINK 几何约束 | 采用远程自动识别及完整角度/二面角实现 |
| 约束权重/二面角 sigma | 1 / 20°，relax 时启用 |
| Binding_Energy | 按远程选项，在评分副本移除链间 LINK 几何约束，保留化学拓扑 |
| 新指标 | PackStat、侧链成键残基 fa_dun、链间二硫键能量、氢键、Rg、LINK 分类计数 |
| 无链间二硫键 | 对应能量记为远程默认惩罚 1000000 |
| 复合物 HighFold | 功能完整迁入，默认关闭；启用时校验六项 confidence 输出 |
| relaxed 复用 | 远程 resume-from-relaxed 能力和开关保留；全新目录首次运行仍执行 FastRelax |

`RUN_COMPLEX_HIGHFOLD`、`COMPLEX_RECEPTOR_CHAINS`、`COMPLEX_ONLY_MISSING`、`RECOMPUTE_COMPLEX_HIGHFOLD`，以及各提取/约束开关均可通过环境变量覆盖。`NO_DISULFIDE_CONSTRAINTS=false` 可恢复预测时传入二硫键配对，但这将偏离远程当前默认设置。

## 本地适配

没有删去远程原生多节点、可选 complex、MSA、LINK、checkpoint 和评分功能。适配包括：

1. 明确本地项目根和 Conda 可执行路径，避免依赖远程目录与登录 shell 激活。
2. 氢键总数使用 `HBondSet.nhbonds()`；本地 PyRosetta 2026.4 不支持原实现的 `len(HBondSet)`，原写法会异常后退回全零。本地理想螺旋单测与真实 HBondSet 总数一致。
3. 外层混合资源分片器设 `BOND_FLOW_EXTERNAL_SHARD=1`，使每个独立输入/输出分片不再触发远程内部 Slurm 二次分片。直接调用 pipeline 时仍保留原生远程多节点逻辑。
4. 远程固定 24 个 HighFold 并发、每任务 2 线程，改为按本地申请自动计算：V100 8 并发、A100 16 并发，每任务 2 CPU；进程池为每个 worker 绑定互不重叠的 CPU affinity。能量阶段仍为每节点 16/32 进程。可设置 `JOBS_PER_GPU` 和 `HIGHFOLD_CPU_THREADS`，超过核数的组合会拒绝运行。
5. 汇总额外校验全部输入覆盖、有限指标和所请求的 PackStat/链间能量等输出。缺失、NaN、重复行或失败节点不发布整批完成标记。fa_dun 仅对检测到成键侧链的残基定义；没有相关残基时沿用远程缺失值语义。
6. 清除原文件历史尾空格，未改相应语义。

HighFold 使用已部署的独立 `/home/xjt/.conda/envs/HighFold` 和完整模型权重；Rosetta 使用 `/home/xjt/.conda/envs/analysis`。PyRosetta 本地为 2026.4、原远程为 2025.45；FastRelax/PackStat 有随机性，因此完整流程迁移不等于历史分数、通过名单逐项相同。可选 complex 的实际 multimer 推理、外部 MSA 搜索和所有化学闭环类型未由本次三个 MC4R 样本全部覆盖。

## 提交与结果

在 n15 提交一次：

```bash
sbatch /home/xjt/BondFlow/BondFlow/experiment/analysis/run_knottin_pipeline.sh
```

默认同时申请 V100 5 节点×16 CPU/64G，A100 1 节点×32 CPU/128G，不申请 GPU。输入仍为 MC4R5/post_refine。输出为 `outputs/MC4R5_screening/job_<ID>/`，包含 `manifest.json`、`shards/*/worker.log`、`all_metrics.csv`、`passed_structures.csv`、通过结构和根目录 `COMPLETE.json`。默认拒绝覆盖非空输出目录；需要单分片断点恢复可通过 `knottin_distributed.py worker` 重新运行原分片，再执行 `merge`，不能更改原清单的参数/分组。

本集群 Slurm V100 25.11.4、n7 24.11.1 的兼容处理继续使用 `/home/xjt/.local/opt/slurm-24.11.1/compat-bin/srun`，详情见[部署报告](2026-10-28-highfold-local-deployment.md)。

## 验证记录

n15 上 21 项针对性回归全部通过，无跳过：覆盖完整远程参数转发、氢键 API、禁用预测二硫键约束、CPU affinity、分片覆盖、所有新增阈值方向、缺失 PackStat/complex 指标拒绝、失败传播。记录为归档目录的 `regression.log`。正式 5+1 节点的脚本通过 `sbatch --test-only`，没有提交全量 MC4R5。

真实小规模作业为 **125735**：3 个完整复合物（MC4R 0、1、3），新空输出目录，n15 16 CPU 处理 1 个、n7 32 CPU 处理 2 个。原备份服务器没有运行计算。结果记录见同目录 `results/` 和 `slurm_full_smoke.125735.*`。

作业 125735 两个资源组均为 `COMPLETED / ExitCode=0`，总耗时 **6 分 56 秒**。汇总为 **3 evaluated / 0 passed**；全部三个样本 PLDDT 低于 80，因此零通过符合配置。

| MC4R 样本 | Binding_Energy | PLDDT | scRMSD Å | Packstat | 总氢键 | Rg Å | Covalent_Bonds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | -47.898 | 65.918 | 3.015 | 0.5415 | 257 | 5.128 | 0 |
| 1 | -45.872 | 73.335 | 5.078 | 0.5714 | 263 | 5.347 | 0 |
| 3 | -28.072 | 75.956 | 3.287 | 0.5765 | 265 | 4.673 | 1 |

结构 3 实际添加 10 项交联几何约束，距离/角度/二面角 sigma 为远程实现的 0.15Å/15°/20°；fa_dun_total=14.5328，目标链 dslf_fa13=-2.1714。`NumSS=2` 而 `Covalent_Bonds=1` 是远程原有语义：前者按 SG 距离检测，后者按 relaxed PDB 的 LINK 记录统计，不能用几何检测的二硫键数替代该筛选列。

`verify_artifacts.py` 在 n15 检查原始/安装源码 SHA256、规则/残基文件哈希、全部远程阈值相等、三个输入覆盖、新指标有限性、无二次 Slurm 分片、CPU-only、HighFold 8/16 并发与每任务 2 CPU、3 模型/3 recycle 日志。`verification.json` 为 PASS。`update_source_manifest.py` 另外用排除 docstring 的 AST 比较，确认没有删除远程函数，全部函数变化属于明确列出的本地适配。源代码独立审查未发现关键迁移遗漏；可选 complex 六指标的完整性检查已按审查意见补齐。
