# 项目技术文档索引（`docs/`）

本目录集中归档《基于神经网络的微纳卫星姿轨一体化控制研究》仿真工程的全部架构蓝图、模块契约与开发环境文档，保持仓库根目录精简整洁。

| 文档 | 核心内容 |
| :--- | :--- |
| [ARCHITECTURE.md](./ARCHITECTURE.md) | 六层单向无环（DAG）架构总蓝图、物理/坐标符号冻结、模块接口协议与 M0–M5 里程碑门禁 |
| [DEV_ENVIRONMENT.md](./DEV_ENVIRONMENT.md) | WSL2 + Docker 容器日常开发指南、VS Code Dev Container 连接步骤与云端 Linux GPU 租卡迁移说明 |

## 当前已落地模块速查

- **Layer 0 `core/`**：类型别名（含 `Obs15`/`Obs18`）、标量在前 Hamilton 四元数、不可变物理与光学视场配置（`ObservationConfig`：15° FOV + `[20, 200] m` 距离带）、唯一误差真源、18 维无作弊目标机动滑窗估计器（`SlidingWindowAccelEstimator`）、统一 `Protocol`（含 `EvasionPolicy` 与预留 `SafetyFilter`）、泛型注册表与分层 YAML 加载器。
- **Layer 1A `dynamics/`**：RK4 积分器、Battin 无抵消相对轨道动力学、含轨道旋转耦合的刚体姿态动力学、空间摄动、积木化目标规避策略族（`evasion.py`：分段脉冲 / 蛇形 / 规则反应式）、虚拟 LVLH 底座（`MicroSatPlant`）、**“先简后真”真实 ECI 双星验证底座（`DualEciPlant`）** 与精确 ZOH 线性化（`linearization.py`）。
- **Layer 1B `guidance/`**：悬停 / 50 m×100 m 2:1 C-W 椭圆 / 空间圆参考轨迹与解析无差分 TRIAD 目标视线指向制导。
- **Layer 2 `controllers/`**：零冗余模板基类 `BaseController`（统一误差真源 + 可插拔 `SafetyFilter` 钩子 + 硬饱和裁剪）与注册工厂化的 `PDController`、`SMCController`（光滑 `tanh` 边界层）、`MPCController`（OSQP 凝缩箱式 QP + 移位热启动）。
- **Layer 3 `envs/`**：Gymnasium 6-DOF 观测环境（`MicroSatEnv`，支持残差/直驱、15/18 维与 LVLH/ECI 双底座无缝切换）、625× 无量纲化 + 显式 FOV 奖惩 `CompositeReward`、三阶段课程自动晋级 `CurriculumScheduler`、±15% 域随机化 `DomainRandomizer` 与 YAML 工厂 `make_env_from_config`。
- **Layer 4 `training/`**：可复用 `MLPBackbone`、Zero-Init `SquashedGaussianActor` / `DeterministicActor`、可选 LayerNorm `TwinQCritic`、`ReplayBuffer`、`SACAgent`/`TD3Agent`、双轨安全 `.pt` 检查点（约 292 KB `weights_only=True`）、注册控制器 `PolicyController`、`OffPolicyTrainer` 及 `scripts/{train_rl.py,infer_policy.py,cloud_train.sh}`。
- **Layer 5 `evaluation/`**：四项硬指标 + 15° FOV 保持率/脱锁重捕时间 `metrics.py`、黄金四方统一引擎 `BenchmarkRunner`（兼容 LVLH/ECI 与配对 MC 种子）、300 DPI 中文出版级绘图器 `PaperPlotter` 及 `scripts/run_benchmark.py`。
