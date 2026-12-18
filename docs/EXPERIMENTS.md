# 实验追踪与训练归档总台账（EXPERIMENTS）

> 本文件由 `microsat_ipac.core.experiment` 根据 `experiments/registry.jsonl` 自动同步生成。
> 每次运行 `scripts/train_rl.py` 与 `scripts/run_benchmark.py --link-experiment` 均自动归档配置快照、训练日志、评测汇总并更新下表。

## 1. 训练实验总览

| 实验编号 (`run_id`) | 状态 | 算法 | Seed | 决策步 / 物理步 | 最佳阶段 | 最佳评测回报 | S1 位置 (m) | S3 位置 (m) | S4-ECI 位置 (m) | S4 FOV (%) | 耗时 (min) | Git | 备注 |
| :--- | :---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `exp_20261216_0401_v1_sac_residual_v2_s42` | completed | sac_residual_v2 | 42 | 30,000 / 150,000 | 2 | 3733.0 | 1.087 | 4.040 | 1.708 | 99.8 | 24.9 | `3690b3c` | v1 首版双速率 SO(3) 等变残差 SAC（Stage 0->1->2 通关，S4-ECI 零样本 1.708m 反超 PD/SMC） |
| `exp_20261215_212327_v1_td3_td3_residual_s42` | completed | td3_residual | 42 | 30,000 / 150,000 | 2 | 3605.3 | 1.413 | 4.225 | 2.015 | 99.8 | 23.4 | `dddbda4` | 横向对比：18维双速率残差 TD3（与 sac_residual_v2 同构课程/归一化/步数） |
| `exp_20261215_212322_v1_1_refine_sac_residual_v2_s42` | completed | sac_residual_v2 | 42 | 55,000 / 275,000 | 2 | 3746.6 | — | — | — | — | 23.7 | `dddbda4` | v1.1 Stage2 稳态零点精炼（35%有限规避静默尾段 + actor_lr=1e-4，续训30k->55k） |
| `exp_20261215_213344_v1_direct_sac_direct_s42` | completed | sac_direct | 42 | 30,000 / 150,000 | 1 | 1550.4 | 1.304 | 4.622 | 2.297 | 99.7 | 18.1 | `dddbda4` | 架构消融：15维无PD基线端到端直驱 SAC（公平复用双速率/归一化/课程，验证残差融合与18维机动估计必要性） |
| `exp_20261215_215120_v1_2_eq_anchor_sac_residual_v2_s42` | completed | sac_residual_v2 | 42 | 63,000 / 315,000 | 2 | 3738.3 | 0.925 | 3.973 | 1.684 | 99.8 | 6.9 | `dddbda4` | v1.2 平衡点保零正则精调（eq_anchor_weight=2.0, 续训55k->63k，消除稳态残余零偏） |
| `exp_20261215_223147_v2_stage3_eci_sac_residual_v2_stage3_eci_s42` | completed | sac_residual_v2_stage3_eci | 42 | 78,000 / 390,000 | 2 | 3717.9 | 0.978 | 3.987 | 1.693 | 99.8 | 17.3 | `69fa3b4` | Stage 3 渐进高保真迁移微调：真实双星 ECI+J2 轨道 + 随机星敏/雷达/陀螺噪测 + 35%推力衰减容错 + 动作平滑强化 (63k->78k) |
| `exp_20261218_173638_v3_p0_phaseA_sac_residual_v3_s42` | completed | sac_residual_v3 | 42 | 45,000 / 225,000 | 2 | 4349.3 | — | — | — | — | 55.2 | `af0641c` | P0三件套 Phase A LVLH Stage 0-2 (CA-KF + CAPS + 双头解耦 + 门控姿态权威) |
| `exp_20261218_173643_v3_p0_phaseA_sac_residual_v3_s2026` | completed | sac_residual_v3 | 2026 | 45,000 / 225,000 | 2 | 4505.5 | — | — | — | — | 55.5 | `af0641c` | P0三件套 Phase A LVLH Stage 0-2 (CA-KF + CAPS + 双头解耦 + 门控姿态权威) |
| `exp_20261218_173640_v3_p0_phaseA_sac_residual_v3_s101` | completed | sac_residual_v3 | 101 | 45,000 / 225,000 | 2 | 4526.7 | — | — | — | — | 56.2 | `af0641c` | P0三件套 Phase A LVLH Stage 0-2 (CA-KF + CAPS + 双头解耦 + 门控姿态权威) |
| `exp_20261218_183246_v3_p0_phaseB_eci_sac_residual_v3_stage45_eci_s42` | completed | sac_residual_v3_stage45_eci | 42 | 90,000 / 450,000 | 3 | 4705.6 | 0.939 | 3.925 | 1.657 | 99.8 | 70.3 | `af0641c` | P0三件套 Phase B Dual-ECI Stage 3-5 抗噪+中途故障+标称锚定+帕累托择优 |
| `exp_20261218_183303_v3_p0_phaseB_eci_sac_residual_v3_stage45_eci_s2026` | completed | sac_residual_v3_stage45_eci | 2026 | 90,000 / 450,000 | 3 | 4341.5 | 1.083 | 4.121 | 1.856 | 99.8 | 70.7 | `af0641c` | P0三件套 Phase B Dual-ECI Stage 3-5 抗噪+中途故障+标称锚定+帕累托择优 |
| `exp_20261218_183348_v3_p0_phaseB_eci_sac_residual_v3_stage45_eci_s101` | completed | sac_residual_v3_stage45_eci | 101 | 90,000 / 450,000 | 3 | 4605.8 | 1.067 | 4.039 | 1.756 | 99.8 | 70.9 | `af0641c` | P0三件套 Phase B Dual-ECI Stage 3-5 抗噪+中途故障+标称锚定+帕累托择优 |

## 2. 单次实验归档结构规范

每次实验在 `experiments/<run_id>/` 下保留轻量可复现档案（纳入 Git 版本管理）：

- `config_resolved.yaml`：合并继承链后的完整物理与超参数快照；
- `run_meta.json`：实验编号、起止时间、耗时、Git SHA、CLI 参数、软硬件环境与评测摘要；
- `train.log`：完整终端双写训练日志（含课程晋级与每轮评测输出）；
- `metrics.jsonl`：逐回合与逐轮评测结构化指标流；
- `benchmark/summary.{md,csv,json}`：四方基准评测三线表与原始数值。

大体积训练断点（`train_checkpoint.pt`）与 300 DPI 图片存于本地 `results/` 与 Windows 归档目录；发行推理权重（`< 350 KB`）归档于 `checkpoints/release/`。
