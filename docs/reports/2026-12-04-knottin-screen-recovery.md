# Knottin 筛选恢复记录

更新时间：2026-12-04 22:14 HKT。代码位于本地 main 工作区，未创建新工作区，未提交 Git commit。

## 当前结果

job_155302 尚未整体完成。已验证原始 89,600 条输入及五节点、每节点 32 CPU 的分片配置，保留原 manifest 和科学计算参数。

第 0 分片已完成验证并写入 COMPLETE.json：17,920 条记录，17,914 条成功，6 条明确失败，2 条候选。其余四个分片仍需续跑，根目录没有整体 COMPLETE.json。

失败清单：BondFlow/experiment/cyclize/MC1R/condition_MC1R_eval/job_155302/shards/0000/failed_structures.csv。
候选清单：同目录 passed_structures.csv。

| 候选 | PLDDT | scRMSD | Binding_Energy |
|---|---:|---:|---:|
| final_refined_structure_75095 | 83.7421 | 2.7129 | -41.1229 |
| final_refined_structure_8540 | 83.5363 | 2.3859 | -59.6403 |

## 修复与验证

明确的单结构错误会写入失败清单并排除出候选；分片和整体标记分别记录 evaluated / succeeded / failed / passed。有明确失败时标记状态为 complete_with_failures。最终发布仍要求完整覆盖，拒绝重复记录、未知输入、输入变动和没有错误说明的缺失或非有限指标。

续跑使用原 manifest，跳过已验证完成的分片，复用能量检查点、有效 relaxed 结构和 HighFold 目录中的预测。已记录的能量失败不会反复运行 Rosetta。空 relaxed 文件不会被当作成功缓存；新的 relaxed 输出通过临时文件完整写入后才替换目标文件。SAP 错误保留到汇总结果；旧候选表可以重新过滤，已被排除的候选副本会在合并时移除。

40 项测试通过（含实际 analysis 环境的科学检查与宏环能量回归）。Python、Shell 语法及空白检查通过；独立审查提出的两处恢复边界问题均已修复。

## 提交续跑

目前没有提交新 Slurm 作业。n4 没有 sbatch、squeue 或 salloc；本地兼容客户端仅有 srun。通过 BatchMode SSH 访问 n15 被拒绝（publickey,password），因此无法从当前会话获得可用的提交入口。没有在 n4 上直接启动完整计算。

在有 sbatch 权限的集群入口执行：

```bash
sbatch --export=ALL,RESUME_OUTPUT_DIR=/home/xjt/BondFlow/BondFlow/experiment/cyclize/MC1R/condition_MC1R_eval/job_155302 \
  /home/xjt/BondFlow/BondFlow/experiment/analysis/run_knottin_pipeline.sh
```

保留 5 个节点和每节点 32 CPU。新 Slurm 作业号的日志写入 outputs/slurm_mc1r5_screen.<新作业号>.out / .err，计算结果继续写入 job_155302。该命令已完成脚本 dry run；完整 resume 校验已使用真实 manifest 验证。
