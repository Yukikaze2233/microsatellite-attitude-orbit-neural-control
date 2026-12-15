# 实验追踪与训练归档总台账（EXPERIMENTS）

> 本文件由 `microsat_ipac.core.experiment` 根据 `experiments/registry.jsonl` 自动同步生成。
> 每次运行 `scripts/train_rl.py` 与 `scripts/run_benchmark.py --link-experiment` 均自动归档配置快照、训练日志、评测汇总并更新下表。

## 1. 训练实验总览

| 实验编号 (`run_id`) | 状态 | 算法 | Seed | 决策步 / 物理步 | 最佳阶段 | 最佳评测回报 | S1 位置 (m) | S3 位置 (m) | S4-ECI 位置 (m) | S4 FOV (%) | 耗时 (min) | Git | 备注 |
| :--- | :---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `exp_20261216_0401_v1_sac_residual_v2_s42` | completed | sac_residual_v2 | 42 | 30,000 / 150,000 | 2 | 3733.0 | 1.087 | 4.040 | 1.708 | 99.8 | 24.9 | `3690b3c` | v1 首版双速率 SO(3) 等变残差 SAC（Stage 0->1->2 通关，S4-ECI 零样本 1.708m 反超 PD/SMC） |

## 2. 单次实验归档结构规范

每次实验在 `experiments/<run_id>/` 下保留轻量可复现档案（纳入 Git 版本管理）：

- `config_resolved.yaml`：合并继承链后的完整物理与超参数快照；
- `run_meta.json`：实验编号、起止时间、耗时、Git SHA、CLI 参数、软硬件环境与评测摘要；
- `train.log`：完整终端双写训练日志（含课程晋级与每轮评测输出）；
- `metrics.jsonl`：逐回合与逐轮评测结构化指标流；
- `benchmark/summary.{md,csv,json}`：四方基准评测三线表与原始数值。

大体积训练断点（`train_checkpoint.pt`）与 300 DPI 图片存于本地 `results/` 与 Windows 归档目录；发行推理权重（`< 350 KB`）归档于 `checkpoints/release/`。
