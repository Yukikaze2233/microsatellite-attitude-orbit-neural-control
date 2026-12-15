# 微纳卫星姿轨一体化神经网络控制平台（`microsat_ipac`）

> 南京理工大学本科毕业设计《基于神经网络的微纳卫星姿轨一体化控制研究》官方仿真与智能控制工程仓库。

## 1. 课题与技术路线概览

本工程面向 **12U / 16.0 kg** 近地圆轨道（$h_0 = 500\ \mathrm{km}$）**近距离非合作机动目标持续在轨观测双星系统**，遵循**高内聚、低耦合、模板化可复用、零冗余**架构原则：

- **双星规避与“先简后真”递进底座**：前期基于虚拟参考圆轨道 LVLH 精确非线性 Battin 相对动力学（`MicroSatPlant`）高效预训练与标定，后期一键切换至地心惯性系（ECI）双星全非线性二体＋$J_2$ 真实轨道引擎（`DualEciPlant`）；目标星支持分段脉冲、蛇形变轨与基于相对几何的规则反应式主动躲避（$0.005\text{--}0.018\ \mathrm{m/s^2}$）。
- **光学视场约束与无作弊状态感知**：追踪星在三轴推力（$\pm 0.5\ \mathrm{N}$）与微飞轮力矩（$\pm 0.02\ \mathrm{N\cdot m}$）硬饱和及有效观测距离带 $[20, 200]\ \mathrm{m}$ 下，将目标持续保持于载荷视场锥（$\theta_{\mathrm{FOV}}=15^\circ$）内；控制器严禁偷读目标真实规避推力，仅通过滑窗估计器输出 18 维无量纲耦合状态。
- **离线残差强化学习与黄金四方对照**：以物理 PD 为稳定基线叠加轻量级残差 SAC/TD3（三阶段“无约束→少约束→全约束”课程递进，出口预留 `SafetyFilter` / CBF-RTA 扩展钩子），同平台公平对比解耦 PD、光滑滑模 SMC、OSQP-MPC 及纯端到端 RL。

全部架构文档与环境配置说明统一归档于 **`docs/`**：
- 文档总索引：[docs/README.md](./docs/README.md)
- 六层 DAG 架构蓝图：[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- WSL2 Docker 容器与云端 GPU 指南：[docs/DEV_ENVIRONMENT.md](./docs/DEV_ENVIRONMENT.md)

## 2. 快速开始（WSL2 Docker 容器）

```bash
docker compose up -d dev
docker compose exec -T dev pytest -q
docker compose exec -T dev ruff check microsat_ipac tests
docker compose exec -T dev mypy --strict microsat_ipac
```

## 3. 里程碑进度（M0 → M5）

| 状态 | 里程碑 | 核心交付与验收门禁 |
| :---: | :--- | :--- |
| [x] | **M0 工程脚手架与配置真源** | 仓库骨架、`pyproject.toml`、分层 YAML 与强类型 `config_loader`（`v0.0-scaffold`） |
| [x] | **M1 6-DOF 物理底座与 TRIAD 制导** | `core`、`dynamics`、`guidance` 与 46 项物理守恒单测全绿（`v0.1-physics-verified`） |
| [x] | **M1.5 & M2 v2 规避/ECI 底座与经典基线** | 18 维无作弊滑窗估计、多模式规避、`DualEciPlant`、模板基类 + PD/SMC/OSQP-MPC 与 57 项全测（`v0.2-m2-baselines`） |
| [x] | **M3 渐进课程 RL 环境与显式 FOV 奖励** | Gymnasium 6-DOF 观测环境、三阶段课程调度、领域随机化与 62 项全测（`v0.3-envs-verified`） |
| [x] | **M4 离线残差 SAC/TD3 与云端训练管线** | 轻量 `2×256` Zero-Init SAC/TD3、双轨安全 `.pt` 归档、`PolicyController`、`train_rl.py`/`infer_policy.py`/`cloud_train.sh` |
| [x] | **M5 黄金四方评测与 300 DPI 论文出图** | S1–S4 多工况基准引擎、FOV 保持率/脱锁重捕时间统计、单线程测速、300 DPI 中文论文图与 77 项全测（`v0.4-train-eval-ready`） |
