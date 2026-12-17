"""
DiffPepBuilder: De Novo 设计脚本与批处理管线（占位实现）。

本目录提供：
- run_diffpepbuilder_benchmark.sh: 批跑入口（多 GPU 并行）
- design_de_novo_diffpepbuilder.py: Python 管线，做 case 切分、任务并行与输出组织

注意：实际的“DiffPepBuilder”模型调用需在 `_run_single_design` 内对接。
"""

