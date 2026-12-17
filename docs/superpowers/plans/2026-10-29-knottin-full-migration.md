# 完整远程筛选迁移

目标：以用户要求的远程完整knottin筛选实现替换本地旧评分代码，科学开关/阈值与已保存远程run_knottin_pipeline.sh一致，同时保持CPU-only混合分区资源。

已授权直接实施；不再重复询问方案。不创建git提交、不改设计配置。原始远程快照和本地现状分别归档，记录哈希与逐项适配差异。

- [x] 备份run_knottin_pipeline.sh、knottin_pipeline.py、energy.py、evaluate_knottins.py及所有迁入依赖；归档远程原件并校验来源SHA256。
- [x] 写失败测试：远程全部阈值/标志通过dry-run、HBondSet.nhbonds兼容、完整指标能力、外部coordinator不得二次按Slurm分片、Rg/链间能量/IPAE阈值方向正确。
- [x] 完整复制远程knottin_pipeline.py、energy.py、evaluate_knottins.py和一致的calc_sap.py、link.csv及rosetta_params。仅适配显式本地Conda路径、项目根、氢键API和coordinator模式；保留原生远程多节点路径用于独立调用。
- [x] run_knottin_pipeline.sh采用远程全部科学设置与参数块，包括可选complex功能；分片/汇总仍由已验证的混合资源coordinator执行。每节点并发数/线程按16/32CPU受控，记录与远程24并发配置的资源差异。
- [x] 为每个HighFold子进程限制CPU affinity，使并发不超节点总16/32CPU；更新coordinator的方向、可选指标完整性检查与子进程模式。
- [x] n15验证PyRosetta氢键、PackStat、LINK分类/Rg与迁移参数解析，回归测试先红后绿。
- [x] n15小规模全新输出运行完整评分（MC4R样本0、3），记录真实能量/新增指标/约束/HighFold预测开关，跨节点小任务验证调度与分片。
- [x] 对照远程原件生成patch和SHA256，独立复审并修复重要问题；更新报告和提交用法。
