# Knottin 多节点 CPU 筛选实施计划

**Goal:** 一次 sbatch 同时申请 V100 每节点 16 CPU 与 A100 每节点 32 CPU，分片运行既有筛选并完整汇总。

**Architecture:** 参考远程 srun + rank 分片。使用 Slurm heterogeneous job 的两个资源组；共享输入清单按 CPU 比例分配，节点独立输入软链接和输出目录。两个 srun 都成功后，协调任务检查全部完成标记、CSV 覆盖率与指标，再原子写入汇总和完成标记，避免远程固定等待时间及共享目录竞争。

**Tech Stack:** Bash, Slurm, Python 标准库，既有 analysis / HighFold 环境。

## 约束
- CPU-only，不申请 GPU；V100 默认 5 节点 ×16 CPU，A100 默认 1 节点 ×32 CPU。
- 不修改设计、评分定义、阈值；不运行全量 204800 结构。
- 原备份服务器仅只读；计算测试使用本地工作节点。
- 保留用户修改及无关工作区状态，不提交 git。

## Task 1: 分片与汇总
- [x] 在 tests/test_knottin_distributed.py 描述：权重 1:2 分配、每个输入恰好一次、sidecar 保留、空分片、拒绝重复名字、漏指标/失败标记禁止汇总。
- [x] 运行测试确认缺少功能导致失败。
- [x] 新建 BondFlow/experiment/analysis/knottin_distributed.py：prepare / worker / merge 三个子命令。prepare 创建唯一 manifest；worker 用 SLURM_PROCID+组偏移选择输入，限制 CPU affinity，运行原 pipeline，校验全部输出后写完成标记；merge 校验全部分片、合并 CSV 并按精确结构名复制通过结构。
- [x] 用标准库 unittest 验证；用真实小目录和 CSV 检查可重现失败。

## Task 2: Slurm 启动
- [x] 更新 tests/test_run_knottin_slurm.py：两个资源组、不同 CPU 数、srun 任务偏移、任一组失败不合并。
- [x] 改 run_knottin_pipeline.sh：heterogeneous SBATCH；一次 prepare、并发两个 srun（每节点一个任务、CPU绑定）、等待全部退出，再 merge。默认输出 job_ID 隔离；保留 dry run。
- [x] bash -n、unittest、n15 sbatch --test-only。

## Task 3: 集成验证与文档
- [x] 在 n15 用小样本验证 worker 科学流程，记录耗时和产物；补充小规模调度/分片集成验证。
- [x] 更新部署报告、findings.md、progress.md 和 task_plan.md，写明提交命令、默认节点数、输出及失败行为。
- [x] 检查 git diff 与回归结果，准确报告已验证范围。
