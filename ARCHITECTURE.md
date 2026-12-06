# 微纳卫星姿轨一体化控制（`microsat_ipac`）终极软件架构与施工蓝图

> **课题名称**：南京理工大学本科毕业设计《基于神经网络的微纳卫星姿轨一体化控制研究》  
> **工程根目录**：`D:\毕设\04_仿真工程\`  
> **运行技术栈**：Python 3.13 + NumPy 2.x + SciPy 1.14+ + PyTorch 2.5+（RTX 4060 8 GB 训练 / CPU 单线程推理）+ Gymnasium 1.0+ + OSQP + Matplotlib + PyYAML  
> **唯一数学与需求基线**：严格对齐 `D:\毕设\01_开题报告\开题报告终稿_文字审阅版.md` 表 1（12U / 16.0 kg 微纳星）、式 (1)–(5)、图 1、黄金四方对照与表 2（14 周五阶段节点：`2026-12-10` 至 `2027-06-04`）。  
> **文档定位**：经跨层接口审校与冲突清零后的**唯一施工规范（Single Source of Truth）**；后续全部代码、YAML、测试与论文图表均以此文档为冻结契约。

---

## 1. 跨层接口冲突清零与统一规范契约

经交叉审计底层物理/经典控制设计方案与上层 RL/评测管线设计方案，共排查并彻底清零 **12 项跨层接口分歧与隐蔽隐患**，确立全局唯一规范：

| 序号 | 排查出的冲突 / 隐患 | 统一后的唯一规范契约 | 消除的工程/物理风险 |
| :---: | :--- | :--- | :--- |
| **C1** | **层间循环依赖**：`controllers/rl_policy.py` 若反向导入 `envs/normalizer.py` 与 `training/checkpoint.py`，破坏单向无环约束 | ① 将无状态纯 NumPy `StateNormalizer` 与 `compose_command` 下沉至 **`core/normalizer.py`**；② 将依赖 PyTorch 的 `PolicyController` 归位至 **`training/policy_controller.py`** 并用 `core.registry` 注册为 `"rl_policy"` | 实现严格 6 层单向无环 DAG；经典控制器层（M1–M2）**零 PyTorch 依赖**，可独立测试 |
| **C2** | **角速度误差坐标系混用**：上层曾误写 `omega_e = state.omega - ref.omega_d`（混用本体系 $\mathcal{F}_b$ 与期望系 $\mathcal{F}_d$）且四元数误差参数反序 | 冻结 `core/models.py: compute_tracking_error(state, ref) -> TrackingError` 为全系统唯一误差入口，统一 $\boldsymbol{q}_e = \boldsymbol{q}_d^* \otimes \boldsymbol{q}_{ob}$ ($q_{e0}\ge 0$) 与 $\boldsymbol{\omega}_e = \boldsymbol{\omega}_b - \boldsymbol{C}_e^\top \boldsymbol{\omega}_d$ | 根除工况二（$110^\circ$ 大角初偏）下的角速度投影错误与正负号分歧 |
| **C3** | **`State6DOF` 字段名不统一**：`q_ob`/`omega_b` vs `q`/`omega` | 统一冻结为 **`r_o`, `v_o`, `q_ob`, `omega_b`**（显式携带坐标系语义：$\mathcal{F}_b\to\mathcal{F}_o$ 与 $\boldsymbol{\omega}_{bi}^b$） | 消除轨道系/本体系/惯性系语义混淆 |
| **C4** | **`MicroSatConfig` 与 `ControlCommand` 属性/方法漂移**：`mass_kg` vs `mass`、`to_vec6()` vs `as_vec6()`、`u_max_vec6` vs `u_max_vec` | 统一归口 `core/config.py`：`MicroSatConfig.mass_kg`、`MicroSatConfig.u_max_vec6`（转发 `actuators.u_max_vec6`）；`ControlCommand.to_vec6()` / `from_vec6(u, limits)` | 杜绝运行期 `AttributeError` |
| **C5** | **双速率 ZOH 循环与步长配置重复**：`MicroSatPlant` 与 `MicroSatEnv` 各写一套 `n_substeps` 循环；`dt_phys`/`dt_ctrl` 重复定义 | `SimTimingConfig` 唯一归属 `MicroSatConfig.timing`；`MicroSatPlant`（实现 `Plant` Protocol）唯一负责 `step_control(state, cmd, t)` 双速率推进；`MicroSatEnv` 与 `BenchmarkRunner` 共用之 | 杜绝训练与评测物理步进漂移；并用整型步数 `t = k * dt_ctrl` 彻底消除浮点累加误差 |
| **C6** | **`DisturbanceModel` 签名不一致**：`(t, state, config, cmd)` vs `(state, t)`，且外扰随机化传可变 dict | 冻结 `evaluate(self, t, state, config, cmd) -> DisturbanceOutput` 与 `reset(self, rng=None)`；`DomainRandomizer` 直接返回不可变 `EpisodeSample(sat_cfg, init_state, disturbance)` 并经 `plant.configure(...)` 注入 | 原生支持真实惯量重力梯度与未来推力偏心耦合力矩 $\boldsymbol{r}_{cm}\times\boldsymbol{F}_b$，零状态污染 |
| **C7** | **`GuidanceLaw` 方法名与参数序分歧**：`compute_reference(t, state)` vs `evaluate(state, t)` | 冻结 `GuidanceLaw` Protocol：`reset(rng=None)`、`nominal_initial_state() -> State6DOF`、`compute_reference(t, state) -> ReferencePose` | 训练环境与基准评测共用标称初值与动态 TRIAD 制导 |
| **C8** | **注册表位置与 `PolicyController` 构造签名不对齐**：`controllers/registry.py` vs `core/registry.py`；`PolicyController` 缺 `sat_cfg` 与 `name` | 统一在 `core/registry.py` 提供泛型 `Registry[T]` 与 `build_controller(name, sat_cfg, params)`；`PolicyController` 实现完整 `Controller` Protocol 并校验 `.pt` 内 `u_max` 与 `sat_cfg` 一致 | 全部 5(+1) 类控制器实现 100% 同构构造与多态评测 |
| **C9** | **饱和标志位丢失**：`compose_command` 返回裸 `Vec6` 导致 RL 路径未记录 `force_saturated`/`torque_saturated` | `compose_command(u_base, du_nn, alpha, limits)` 直接返回经 `.clip(limits)` 的 `ControlCommand` | PD/SMC/MPC/RL 四类控制器饱和占比统计口径 100% 一致 |
| **C10** | **数学模块名与类型别名分歧**：`core/quaternion.py` vs `core/math_utils.py`；`Vec4` vs `Quat4` | 冻结模块名 **`core/quaternion.py`**；PEP 695 统一采用 **`Quat4`**（并集 `Vec3`, `Vec6`, `Vec13`, `Mat3`, `Mat4x3`, `Obs15`, `Act6`） | 语义自解释且全仓导入路径唯一 |
| **C11** | **推力/力矩 625× 平方量纲失衡**：直接算 $\|\boldsymbol{u}_{\text{cmd}}\|^2$ 时 $(0.5/0.02)^2=625$ 导致飞轮力矩无惩罚 | `CompositeReward` 对式 (5) 能耗与平滑项统一按执行器上限无量纲化：$\tilde{\boldsymbol{u}}=\boldsymbol{u}_{\text{cmd}}\oslash\boldsymbol{u}_{\max}\in[-1,1]^6$ | 彻底避免飞轮力矩高频抖振，同时与式 (5) 对角加权范数数学等价 |
| **C12** | **YAML 键名与目录层级不统一**：`L0/V0/Omega0` 混用大小写；`base_microsat.yaml` vs `satellites/*.yaml` | 统一小写 `snake_case` 与 dataclass 字段 1:1 对应；顶层 `configs/satellites/microsat_12u.yaml` + `configs/base.yaml` `_base_` 继承 | `dict -> dataclass` 零手动字段映射，换构型仅改 1 个 YAML |

---

## 2. 参考仓库反模式审计与结构性避坑对照表

针对 `Simulating-Satellite-Attitude-Control-Algorithms-in-Python-main`（LRO 3-DOF 纯姿态、7 个 `.ipynb`、0 个 `.py`/class/单测）的深度审计结果，我们在新架构中以**结构性约束**彻底封堵其全部反模式，并升级吸收其 4 项合理工程意识：

| 参考仓库反模式与实证缺陷 | 物理 / 学术危害 | 新架构结构性防护机制 |
| :--- | :--- | :--- |
| **12× 复制粘贴漂移**：`rk4_step` / 四元数乘法重复 12 次，导致 PID 角速度上限 `0.00269` vs MPC `0.002269`（差 18.6%），PID 优化器漏加力矩限幅 | 跨控制器基准静默失公，论文对比结论失效 | 单一真源 `core/` + 冻结 `MicroSatConfig` + `_base_` YAML 继承；所有 5(+1) 控制器强制共享同一 `ActuatorLimits` 与 `MicroSatPlant` |
| **RK4 子步内嵌有状态 PID + 原地 `+=`**：每步调 5 次 `pid_control`，`integral_error` 隐式放大 **5× $K_i$**，中点差分畸变且忽略 `omega`，日志力矩与实际施加力矩不一致 | 控制律与论文数学模型完全不符，产生虚假仿真结果 | **严格分离积分器与控制器**：`Integrator.step()` 严禁调用任何控制器；`MicroSatPlant.step_control()` 采用外部 ZOH 步进，控制律仅在每个 $\Delta t_{\text{ctrl}}$ 边界计算 1 次 |
| **MPC 抗扰上帝视角（Oracle Leakage）**：`MPC_External_Disturbance` 预测模型直接读入真实 `disturbance_torque` | 物理不可实现，属于严重实验作弊 | **Plant-Model Mismatch by Construction**：`Controller.compute(state, ref, t)` 刻意不传入真实 `MicroSatConfig` 与 `DisturbanceModel`，控制器仅持有标称 `nominal_cfg` |
| **缺失四元数双覆盖防退绕**：未按 $\mathrm{sign}(q_{e0})$ 翻转，MPC 用 `1 - dot(q, q_d)` | 大角度或长时绕飞触发 $360^\circ$“绕远路”退绕与代价跳变 | `core/quaternion.py: quat_error` 强制 $q_{e0}\ge 0$ 且 $\phi_e\in[0,\pi]$，由单测 `T4` 永久守卫 |
| **时间轴漂移与稳态假阳性**：`np.linspace(0,2000,2000)` 实步长 `1.0005 s` 却传 `dt=1`；仅凭 $\|\bar{\omega}\|$ 误报 `99.05 s` 稳态 | 时间轴缩放失真、调节时间指标造假 | 整型步数推算 $t_k = k\cdot\Delta t_{\text{ctrl}}$；`evaluation/metrics.py` 采用**末端反向扫描联合驻留判据**（位置+指向+角速率三条件同时满足）+ 固定后 20% 稳态窗 |
| **冷启动黑盒 SLSQP + 每次导数重算 `inv(J)`**：单步优化约 $1.2\times 10^5$ 次冗余矩阵求逆，对不可微 $\ell_2$ 范数求梯度 | 仿真耗时长达数十分钟且 MPC 基准虚弱不公 | `MicroSatConfig.__post_init__` 预计算只读 `inv_inertia`；`MPCController` 复用 `dynamics/linearization.py` + **OSQP 稀疏凸 QP + 移位热启动** |
| **过时语法与坏死代码**：`np.math.factorial`（NumPy 2.0 已删）、未定义变量 `w`、消旋优化器误差反号恒返 `False`、缺失 CSV | Python 3.13 直接崩溃，实验完全不可复现 | `pyproject.toml` 锁 Python 3.13 + NumPy 2.x；`ruff`（含 `NPY` 规则）+ `mypy --strict` + 6 项物理守恒 `pytest` 门禁；`results/` 与 `checkpoints/release/` 确定性落盘 |

> **升级吸收的 4 项有效实践**：① 正交化「控制器 × 工况」矩阵 → 升级为 YAML 驱动的 `4 工况 × 5(+1) 控制器 + S3 20 组 Monte-Carlo`；② 仿真 CSV 与绘图分离 → 升级为 `.npz/.json/.csv` 落盘与独立 `PaperPlotter` 3 秒重绘；③ 多 Seed 置信带与约束红线标注 → 升级为均值±标准差阴影带与 `±0.5 N / ±0.02 N·m / 1°` 指标红线；④ 透明纯 NumPy 物理核心 → 升级为 Battin 消抵消精确非线性轨道 + 解析 TRIAD 角速度的高速可测内核。

---

## 3. 统一数学基线（100% 对齐开题报告表 1 与式 1–5）

- **坐标系与标称参数（表 1）**：目标星 LVLH 系 $\mathcal{F}_o$（$\hat{\boldsymbol{x}}_o$ 径向 R、$\hat{\boldsymbol{y}}_o$ 沿迹 V、$\hat{\boldsymbol{z}}_o$ 法向 H），轨道高度 $h_0=500\ \mathrm{km}$，$R_t=6878.137\ \mathrm{km}$，$n=1.1068\times 10^{-3}\ \mathrm{rad/s}$，$\boldsymbol{\omega}_o^o=[0,0,n]^\top$。追踪星 12U 标称质量 $m_0=16.0\ \mathrm{kg}$，惯量 $\boldsymbol{J}_0=\mathrm{diag}(0.16, 0.20, 0.24)\ \mathrm{kg\cdot m^2}$（支持小非对角惯量积与 $\pm 15\%$ 摄动），硬饱和 $F_{\max}=0.5\ \mathrm{N}$、$\tau_{\max}=0.02\ \mathrm{N\cdot m}$，光学载荷视轴约定为 $+\hat{\boldsymbol{x}}_b=[1,0,0]^\top$。
- **四元数与旋转矩阵**：Hamilton 标量在前单位四元数 $\boldsymbol{q}_{ob}=[q_0,\boldsymbol{q}_v^\top]^\top$，表示**本体系 $\mathcal{F}_b\to$ 轨道系 $\mathcal{F}_o$**（$\boldsymbol{v}^o=\boldsymbol{C}_{ob}(\boldsymbol{q}_{ob})\boldsymbol{v}^b$），$\boldsymbol{C}_{ob}=(q_0^2-\|\boldsymbol{q}_v\|^2)\boldsymbol{I}_3+2\boldsymbol{q}_v\boldsymbol{q}_v^\top+2q_0[\boldsymbol{q}_v]_\times$，DCM 转四元数统一使用无奇异 Shepperd 四分支法。
- **13 维精确耦合动力学（式 1–2）**：状态 $\boldsymbol{y}=[\boldsymbol{r}_o^\top,\boldsymbol{v}_o^\top,\boldsymbol{q}_{ob}^\top,(\boldsymbol{\omega}_{bi}^b)^\top]^\top\in\mathbb{R}^{13}$。轨道引力差采用与式 (1) 代数恒等的 **Battin 消抵消形式**避免 5 位有效数字截断；姿态运动学严格保留轨道旋转耦合项 $\boldsymbol{\omega}_{bo}^b=\boldsymbol{\omega}_b-\boldsymbol{C}_{ob}^\top\boldsymbol{\omega}_o^o$（保证无外力矩时惯性角动量与转动动能严格守恒），每步 $0.05\ \mathrm{s}$ RK4 后强制归一化 $\|\boldsymbol{q}_{ob}\|=1$。
- **TRIAD 实时指向与解析角速度（式 3）**：$\hat{\boldsymbol{t}}_1=-\boldsymbol{r}_o/\|\boldsymbol{r}_o\|$，辅助轴 $\hat{\boldsymbol{h}}_o=[0,0,1]^\top$（若 $\|\hat{\boldsymbol{t}}_1\times\hat{\boldsymbol{h}}_o\|<10^{-6}$ 确定性切换备用轴 $[1,0,0]^\top$），直接由 $(\boldsymbol{r}_o,\boldsymbol{v}_o)$ 解析导出 $\dot{\boldsymbol{C}}_{od}$ 与 $\boldsymbol{\omega}_d^d=\mathrm{vee}(\boldsymbol{C}_{od}^\top\dot{\boldsymbol{C}}_{od})+\boldsymbol{C}_{od}^\top\boldsymbol{\omega}_o^o$（零数值差分噪声）。
- **统一误差、残差控制律与无量纲稠密奖励（式 4–5）**：
  - $\boldsymbol{s}_t = [\boldsymbol{e}_r/L_0,\ \boldsymbol{e}_v/V_0,\ \boldsymbol{q}_{ev},\ \boldsymbol{\omega}_e/\Omega_0,\ \boldsymbol{u}_{\mathrm{LOS}}^b]^\top\in\mathbb{R}^{15}$（$L_0=50\ \mathrm{m}, V_0=0.5\ \mathrm{m/s}, \Omega_0=0.2\ \mathrm{rad/s}$）；
  - $\boldsymbol{u}_{\mathrm{cmd}}=\mathrm{clip}(\boldsymbol{u}_{\mathrm{base}}+\boldsymbol{\alpha}\odot\Delta\boldsymbol{u}_{\mathrm{NN}}, -\boldsymbol{u}_{\max}, \boldsymbol{u}_{\max})$（`RESIDUAL` 模式注入 `PDController` + $\boldsymbol{\alpha}=[0.25\ \mathrm{N}\times 3, 0.01\ \mathrm{N\cdot m}\times 3]$；`DIRECT` 消融模式设 `base_controller=None` 且 $\boldsymbol{\alpha}=\boldsymbol{u}_{\max}$，**零代码复制**）；
  - $r_t = w_r e^{-k_r\|\boldsymbol{e}_r\|} + w_\theta e^{-k_\theta\theta_{\mathrm{err}}} - w_v\|\boldsymbol{e}_v\| - w_\omega\|\boldsymbol{\omega}_e\| - w_u\|\tilde{\boldsymbol{u}}_{\mathrm{cmd}}\|^2 - w_{\Delta u}\|\Delta\tilde{\boldsymbol{u}}_{\mathrm{cmd}}\|^2$，其中 $\theta_{\mathrm{err}}=\arccos(\mathrm{clip}((\boldsymbol{u}_{\mathrm{LOS}}^b)_x,-1,1))$。

---

## 4. 现代 Python 3.13 架构全景

### 4.1 严格 6 层单向无环（DAG）架构图

> **依赖铁律**：箭头表示**允许的静态 `import` 方向（高层 → 低层）**。严禁任何同层互引（如 `dynamics ↔ guidance`）或反向向上引用。

```mermaid
flowchart TD
    L5["Layer 5 · evaluation/ (metrics, timing, storage, runner, plots, tables)"]
    L4["Layer 4 · training/ (networks, replay_buffer, sac, td3, checkpoint, policy_controller, logger, trainer)"]
    L3["Layer 3 · envs/ (microsat_env, rewards, randomizer, curriculum, factory)"]
    L2["Layer 2 · controllers/ (pd, smc, mpc — 纯经典/优化控制，零 Torch 依赖)"]
    L1A["Layer 1A · dynamics/ (integrators, orbital, attitude, disturbances, plant, linearization)"]
    L1B["Layer 1B · guidance/ (trajectories, pointing, coupled_guidance)"]
    L0["Layer 0 · core/ (types, quaternion, config, models, protocols, normalizer, registry, config_loader, seed)"]

    L5 --> L4
    L5 --> L2
    L5 --> L1A
    L5 --> L1B
    L5 --> L0

    L4 --> L3
    L4 --> L2
    L4 --> L0

    L3 --> L2
    L3 --> L1A
    L3 --> L1B
    L3 --> L0

    L2 --> L1A
    L2 --> L0

    L1A --> L0
    L1B --> L0
```

### 4.2 完整工程目录树（`D:\毕设\04_仿真工程\`）

```text
D:\毕设\04_仿真工程\
├── .gitignore                             # 忽略 results/、中间权重与缓存，精准放行 checkpoints/release/*.pt
├── pyproject.toml                         # PEP 735 依赖组 + hatchling + ruff + mypy(--strict) + pytest
├── README.md                              # 环境安装、测试、训练、一键评测与出图复现指南
├── configs/
│   ├── satellites/
│   │   └── microsat_12u.yaml              # 表 1 唯一物理真源（16 kg、J0、500 km、0.5 N / 0.02 N·m）
│   ├── base.yaml                          # _base_: microsat_12u.yaml + 默认双速率 timing + normalizer
│   ├── controllers/
│   │   ├── pd.yaml                        # 轨道 C-W 前馈 PD + 四元数姿态 PD（对照组①与残差基线共享）
│   │   ├── smc.yaml                       # tanh 边界层饱和滑模参数
│   │   └── mpc.yaml                       # OSQP 预测时域 Np、Q/R 权重与热启动参数
│   ├── scenarios/
│   │   ├── s1_nominal_flyaround.yaml      # 工况一：标称悬停与 50 m×100 m 2:1 椭圆绕飞
│   │   ├── s2_large_error_sat.yaml        # 工况二：大位姿初偏 + 0.5 N / 0.02 N·m 深度硬饱和
│   │   ├── s3_robustness_dr.yaml          # 工况三：J2 + 重力梯度 + 突加阶跃外扰 + ±15% 惯量质量摄动
│   │   └── s4_target_maneuver.yaml        # 工况四：目标星机动加速（TargetManeuverDisturbance）
│   ├── algo/
│   │   ├── sac_residual.yaml              # 主方案：PD 基线 + 2×256 残差 SAC（Zero-Init + 4 阶段课程 + DR）
│   │   ├── td3_residual.yaml              # 横向对比：PD 基线 + 2×256 残差 TD3
│   │   └── sac_direct.yaml                # 消融方案：6 行继承覆写 mode=direct、zero_init_output=false
│   └── benchmarks/
│       └── golden_matrix.yaml             # 4 工况 × 5(+1) 控制器矩阵、S3 20 组 MC 与单线程测速配置
├── src/
│   └── microsat_ipac/
│       ├── __init__.py
│       ├── py.typed                       # PEP 561 强类型包声明
│       ├── core/                          # [Layer 0] 零内部依赖
│       │   ├── types.py                   # PEP 695 type 别名与 WGS-84 常量
│       │   ├── quaternion.py              # SO(3) 纯函数库（Shepperd、防退绕 quat_error、axis_angle_to_quat）
│       │   ├── config.py                  # OrbitConfig/ActuatorLimits/SimTimingConfig/MicroSatConfig/NormalizerConfig
│       │   ├── models.py                  # State6DOF/ReferencePose/TrackingError/ControlCommand/DisturbanceOutput
│       │   ├── protocols.py               # Integrator/DisturbanceModel/Plant/GuidanceLaw/Controller/RewardFunction
│       │   ├── normalizer.py              # 式 (4) StateNormalizer 与 compose_command（训练-推理零偏差共享）
│       │   ├── registry.py                # 泛型 Registry[T]、@register_controller、build_controller
│       │   ├── config_loader.py           # _base_ 递归合并 + CLI dot-override + 配置快照导出
│       │   └── seed.py                    # SeedSequence 5 路隔离随机种子管理器
│       ├── dynamics/                      # [Layer 1A] 仅依赖 core/
│       │   ├── integrators.py             # RK4Integrator（默认）、EulerIntegrator
│       │   ├── orbital.py                 # 式 (1) Battin 消抵消非线性相对轨道 + cw_natural_accel
│       │   ├── attitude.py                # 式 (2) 含 -C_ob^T*omega_o 耦合的四元数运动学与刚体欧拉动力学
│       │   ├── disturbances.py            # Zero/J2/GravityGradient/PeriodicExternal/TargetManeuver/Composite
│       │   ├── plant.py                   # MicroSatPlant（唯一双速率 ZOH 推进、入口硬限幅、子步四元数归一）
│       │   └── linearization.py           # linearize_6dof_discrete（expm 精确 ZOH 离散化，供 MPC 复用）
│       ├── guidance/                      # [Layer 1B] 仅依赖 core/
│       │   ├── trajectories.py            # StationKeeping / CWEllipse(50m×100m) / SpaceCircle
│       │   ├── pointing.py                # 式 (3) TriadLOSPointing（无差分解析 omega_d + 极点安全回退）
│       │   └── coupled_guidance.py        # CoupledLOSGuidance（组合轨道与指向，含 nominal_initial_state）
│       ├── controllers/                   # [Layer 2] 仅依赖 core/ + dynamics/
│       │   ├── __init__.py                # 导入触发 pd/smc/mpc 自动注册
│       │   ├── pd.py                      # @register_controller("pd") 对照组① + 残差 RL 基线零重复复用
│       │   ├── smc.py                     # @register_controller("smc") tanh 边界层 6-DOF 饱和滑模
│       │   └── mpc.py                     # @register_controller("mpc") OSQP 稀疏凸 QP + 移位热启动
│       ├── envs/                          # [Layer 3] 依赖 core/ + dynamics/ + guidance/ + controllers/
│       │   ├── microsat_env.py            # MicroSatEnv(gym.Env[Obs15, Act6]) 依赖注入 + match/case 双模式
│       │   ├── rewards.py                 # 式 (5) CompositeReward（无量纲化能耗 + 分项拆解日志）
│       │   ├── randomizer.py              # DomainRandomizer（±15% 质量 + SPD/三角不等式惯量 + 初偏/外扰）
│       │   ├── curriculum.py              # 4 阶段（S0→S3）双条件自动晋级 CurriculumScheduler
│       │   └── factory.py                 # 由 YAML 一键装配环境（支持单环境与 VectorEnv）
│       ├── training/                      # [Layer 4] 依赖 core/ + controllers/ + envs/
│       │   ├── __init__.py                # 导入触发 rl_policy 自动注册
│       │   ├── networks.py                # 2×256 Actor/Critic MLP、Zero-Init 残差头、纯推理 InferenceActor
│       │   ├── replay_buffer.py           # 预分配 float32 环形缓冲区（1e6 转移 ≈ 152 MB，pin_memory）
│       │   ├── sac.py                     # 最大熵 SAC（自动温度 α + 截断双 Q）
│       │   ├── td3.py                     # 延迟双 Q TD3（目标策略平滑）
│       │   ├── checkpoint.py              # 双轨 .pt 契约（weights_only=True 安全序列化/反序列化）
│       │   ├── policy_controller.py       # @register_controller("rl_policy") 统一推理适配器
│       │   ├── logger.py                  # JSONL + TensorBoard 双通道轻量日志
│       │   └── trainer.py                 # 统一训练主循环、定期验证、课程推进与早停归档
│       └── evaluation/                    # [Layer 5] 顶层编排与后处理
│           ├── metrics.py                 # 4 大论文指标 + 反向扫描联合驻留调节时间 + MC 聚合
│           ├── timing.py                  # CPU 单线程 + 50 步预热 + perf_counter_ns() 公平测速
│           ├── storage.py                 # .npz 轨迹与 .json/.csv 指标规范落盘/读取
│           ├── runner.py                  # BenchmarkRunner（4 工况 × 5(+1) 控制器全自动矩阵）
│           ├── plots.py                   # PaperPlotter（纯读落盘数据，300 DPI PDF+PNG，Okabe-Ito 色板）
│           └── tables.py                  # 一键导出论文 LaTeX / Markdown 三线对比表
├── scripts/                               # 极薄 CLI 入口（严禁写业务逻辑，每脚本 ≤ 60 行）
│   ├── train_rl.py                        # 启动 SAC/TD3 残差或直驱消融训练
│   ├── run_benchmark.py                   # 运行黄金四方矩阵与 S3 Monte-Carlo 落盘
│   ├── plot_paper_figures.py              # 3 秒重绘全套论文图与三线表（零仿真重跑）
│   └── verify_checkpoint.py               # 校验 .pt Schema、体积(~285 KB)、CPU 单步延迟与闭环烟雾
├── tests/
│   ├── physics/                           # 硬核物理守恒与数学自洽测试（@pytest.mark.physics，T1–T6）
│   │   ├── test_conservation_and_orbit.py # T1 刚体角动量/动能守恒、T2 2:1 椭圆整圈闭合
│   │   ├── test_triad_and_quaternion.py   # T3 TRIAD 指向/解析角速度、T4 防退绕最短路径
│   │   └── test_plant_and_baselines.py    # T5 饱和/双速率/雅可比核对、T6 PD/SMC/MPC 闭环与确定性
│   ├── test_env_and_dr.py                 # Residual/Direct 零复制切换、SPD 惯量校验、terminated/truncated
│   ├── test_training_smoke.py             # 10 步 SAC/TD3 更新 + 双轨 .pt 往返一致性 + 零偏差校验
│   └── test_benchmark_e2e.py              # 短时域端到端评测 + 落盘 + 出图烟雾测试
├── checkpoints/
│   └── release/                           # Git 追踪：仅归档最终交付 ~285 KB best_actor.pt（3 份）
└── results/                               # Git 忽略：训练日志、断点权重、评测轨迹与临时图表
```

### 4.3 关键 Python 3.13 代码契约片段（唯一施工蓝本）

#### ① PEP 695 类型别名、冻结配置与不可变领域模型（`core/types.py`、`core/config.py`、`core/models.py`）

```python
# src/microsat_ipac/core/types.py
from __future__ import annotations

from collections.abc import Callable
import numpy as np
from numpy.typing import NDArray

type Vec3 = NDArray[np.float64]        # (3,)
type Quat4 = NDArray[np.float64]       # (4,) 标量在前单位四元数 [q0, q1, q2, q3]
type Vec6 = NDArray[np.float64]        # (6,) [Fx, Fy, Fz, taux, tauy, tauz]
type Vec13 = NDArray[np.float64]       # (13,) [r_o(3), v_o(3), q_ob(4), omega_b(3)]
type Mat3 = NDArray[np.float64]        # (3, 3)
type Mat4x3 = NDArray[np.float64]      # (4, 3)
type Obs15 = NDArray[np.float32]       # (15,) 归一化神经网络状态
type Act6 = NDArray[np.float32]        # (6,)  [-1, 1]^6 归一化动作
type DynamicsRHS = Callable[[float, Vec13], Vec13]

MU_EARTH: float = 3.986004418e14       # m^3 / s^2
R_EARTH: float = 6_378_137.0           # m
J2_EARTH: float = 1.08262668e-3        # -
```

```python
# src/microsat_ipac/core/config.py（关键不可变配置契约，字段与 YAML 全小写 1:1 映射）
@dataclass(frozen=True, slots=True)
class OrbitConfig:
    altitude_m: float = 500_000.0; inclination_rad: float = math.radians(97.4)
    arg_lat0_rad: float = 0.0; mu: float = MU_EARTH; r_earth: float = R_EARTH
    @property
    def radius_m(self) -> float: return self.r_earth + self.altitude_m
    @property
    def mean_motion(self) -> float: return math.sqrt(self.mu / (self.radius_m ** 3))

@dataclass(frozen=True, slots=True)
class ActuatorLimits:
    force_max_n: float = 0.5; torque_max_nm: float = 0.02
    @property
    def u_max_vec6(self) -> Vec6:
        return np.array([self.force_max_n] * 3 + [self.torque_max_nm] * 3, dtype=np.float64)

@dataclass(frozen=True, slots=True)
class SimTimingConfig:
    dt_phys: float = 0.05; dt_ctrl: float = 0.20
    substeps: int = field(init=False)  # __post_init__ 强校验整除关系

@dataclass(frozen=True, slots=True)
class NormalizerConfig:
    l0_m: float = 50.0; v0_mps: float = 0.5; omega0_rad_s: float = 0.2; obs_clip: float = 10.0

@dataclass(frozen=True, slots=True)
class MicroSatConfig:
    mass_kg: float = 16.0
    inertia: Mat3 = field(default_factory=lambda: np.diag([0.16, 0.20, 0.24]).astype(np.float64))
    orbit: OrbitConfig = field(default_factory=OrbitConfig)
    actuators: ActuatorLimits = field(default_factory=ActuatorLimits)
    timing: SimTimingConfig = field(default_factory=SimTimingConfig)
    inv_inertia: Mat3 = field(init=False, repr=False)  # __post_init__ 校验 SPD + 只读缓存
    @property
    def u_max_vec6(self) -> Vec6: return self.actuators.u_max_vec6
    def with_perturbation(self, mass_scale: float = 1.0, inertia_scale: float | Vec3 = 1.0,
                          offdiag_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> MicroSatConfig: ...
```

```python
# src/microsat_ipac/core/models.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from microsat_ipac.core.config import ActuatorLimits
from microsat_ipac.core.quaternion import quat_error, quat_normalize, quat_to_dcm
from microsat_ipac.core.types import Quat4, Vec3, Vec6, Vec13


@dataclass(frozen=True, slots=True)
class State6DOF:
    r_o: Vec3        # LVLH 相对位置 [m]
    v_o: Vec3        # LVLH 相对速度 [m/s]
    q_ob: Quat4      # 本体系->轨道系单位四元数 [q0, q1, q2, q3]
    omega_b: Vec3    # 本体系投影惯性角速度 omega_bi^b [rad/s]

    def to_array(self) -> Vec13:
        return np.concatenate((self.r_o, self.v_o, self.q_ob, self.omega_b))

    @classmethod
    def from_array(cls, y: Vec13) -> State6DOF:
        return cls(y[0:3].copy(), y[3:6].copy(), quat_normalize(y[6:10]), y[10:13].copy())


@dataclass(frozen=True, slots=True)
class ReferencePose:
    r_d: Vec3; v_d: Vec3; a_d: Vec3
    q_d: Quat4; omega_d: Vec3; alpha_d: Vec3


@dataclass(frozen=True, slots=True)
class TrackingError:
    """全系统唯一误差真源：供 PD / SMC / MPC / StateNormalizer / CompositeReward / Metrics 共用。"""
    e_r: Vec3; e_v: Vec3; q_e: Quat4; omega_e: Vec3
    u_los_b: Vec3; pointing_err_rad: float


@dataclass(frozen=True, slots=True)
class ControlCommand:
    force_b: Vec3
    torque_b: Vec3
    force_saturated: bool = False
    torque_saturated: bool = False

    def to_vec6(self) -> Vec6:
        return np.concatenate((self.force_b, self.torque_b))

    def clip(self, limits: ActuatorLimits) -> ControlCommand:
        f = np.clip(self.force_b, -limits.force_max_n, limits.force_max_n)
        t = np.clip(self.torque_b, -limits.torque_max_nm, limits.torque_max_nm)
        return ControlCommand(
            force_b=f,
            torque_b=t,
            force_saturated=bool(np.any(np.abs(self.force_b) > limits.force_max_n)),
            torque_saturated=bool(np.any(np.abs(self.torque_b) > limits.torque_max_nm)),
        )

    @classmethod
    def from_vec6(cls, u: Vec6, limits: ActuatorLimits | None = None) -> ControlCommand:
        cmd = cls(np.asarray(u[0:3], dtype=np.float64), np.asarray(u[3:6], dtype=np.float64))
        return cmd.clip(limits) if limits is not None else cmd


@dataclass(frozen=True, slots=True)
class DisturbanceOutput:
    force_accel_o: Vec3; torque_b: Vec3

    def __add__(self, other: DisturbanceOutput) -> DisturbanceOutput:
        return DisturbanceOutput(self.force_accel_o + other.force_accel_o, self.torque_b + other.torque_b)


def compute_tracking_error(state: State6DOF, ref: ReferencePose) -> TrackingError:
    e_r = state.r_o - ref.r_d
    e_v = state.v_o - ref.v_d
    q_e = quat_error(ref.q_d, state.q_ob)                  # 强制 q_e[0] >= 0 防退绕
    omega_e = state.omega_b - quat_to_dcm(q_e).T @ ref.omega_d
    r_norm = float(np.linalg.norm(state.r_o))
    u_los_o = -state.r_o / r_norm if r_norm > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_los_b = quat_to_dcm(state.q_ob).T @ u_los_o
    pointing_err = float(np.arccos(np.clip(u_los_b[0], -1.0, 1.0)))
    return TrackingError(e_r, e_v, q_e, omega_e, u_los_b, pointing_err)
```

#### ② 核心 `Protocol`、泛型注册表与零偏差归一化器（`core/protocols.py`、`core/registry.py`、`core/normalizer.py`）

```python
# src/microsat_ipac/core/protocols.py
from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np
from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import (
    ControlCommand, DisturbanceOutput, ReferencePose, State6DOF, TrackingError,
)
from microsat_ipac.core.types import DynamicsRHS, Vec6, Vec13


@runtime_checkable
class Integrator(Protocol):
    def step(self, rhs: DynamicsRHS, t: float, y: Vec13, dt: float) -> Vec13: ...


@runtime_checkable
class DisturbanceModel(Protocol):
    def reset(self, rng: np.random.Generator | None = None) -> None: ...
    def evaluate(
        self, t: float, state: State6DOF, config: MicroSatConfig, cmd: ControlCommand
    ) -> DisturbanceOutput: ...


@runtime_checkable
class Plant(Protocol):
    """统一物理被控对象：唯一封装双速率 ZOH 推进、入口硬饱和与每子步四元数单位化。"""
    @property
    def config(self) -> MicroSatConfig: ...
    def configure(
        self, sat_cfg: MicroSatConfig, disturbance: DisturbanceModel | None = None
    ) -> None: ...
    def step_control(self, state: State6DOF, cmd: ControlCommand, t: float) -> tuple[State6DOF, float]: ...


@runtime_checkable
class GuidanceLaw(Protocol):
    def reset(self, rng: np.random.Generator | None = None) -> None: ...
    def nominal_initial_state(self) -> State6DOF: ...
    def compute_reference(self, t: float, state: State6DOF) -> ReferencePose: ...


@runtime_checkable
class RewardFunction(Protocol):
    """式 (5) 稠密奖励协议：直接消费唯一真源 TrackingError 与归一化控制量。"""
    def compute(
        self, err: TrackingError, u_cmd: Vec6, prev_u_cmd: Vec6, is_first_step: bool
    ) -> tuple[float, dict[str, float]]: ...


@runtime_checkable
class Controller(Protocol):
    """全控制器统一多态契约（不含真实 sat_cfg，从架构上封堵工况三作弊）。"""
    @property
    def name(self) -> str: ...
    def reset(self) -> None: ...
    def compute(self, state: State6DOF, ref: ReferencePose, t: float) -> ControlCommand: ...
```

```python
# src/microsat_ipac/core/registry.py & core/normalizer.py（核心片段）
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any
import numpy as np
from microsat_ipac.core.config import ActuatorLimits, MicroSatConfig, NormalizerConfig
from microsat_ipac.core.models import (
    ControlCommand, ReferencePose, State6DOF, TrackingError, compute_tracking_error,
)
from microsat_ipac.core.protocols import Controller
from microsat_ipac.core.types import Obs15, Vec6

type ControllerFactory = Callable[[MicroSatConfig, Mapping[str, Any]], Controller]
_CONTROLLERS: dict[str, ControllerFactory] = {}


def register_controller(name: str) -> Callable[[type[Controller]], type[Controller]]:
    key = name.strip().lower()
    def _decorator(cls: type[Controller]) -> type[Controller]:
        if key in _CONTROLLERS:
            raise ValueError(f"Controller '{key}' is already registered.")
        _CONTROLLERS[key] = lambda sat_cfg, params: cls(sat_cfg=sat_cfg, **params)  # type: ignore[call-arg]
        return cls
    return _decorator


def build_controller(
    name: str, sat_cfg: MicroSatConfig, params: Mapping[str, Any] | None = None
) -> Controller:
    key = name.strip().lower()
    if key not in _CONTROLLERS:
        raise KeyError(f"Unknown controller '{key}'. Registered: {sorted(_CONTROLLERS)}")
    return _CONTROLLERS[key](sat_cfg, params or {})


class StateNormalizer:
    """训练(MicroSatEnv)与推理(PolicyController)共享的式 (4) 15 维特征构造器。"""
    def __init__(self, cfg: NormalizerConfig) -> None:
        self.cfg = cfg

    def transform_error(self, err: TrackingError) -> Obs15:
        obs = np.concatenate((
            err.e_r / self.cfg.l0_m,
            err.e_v / self.cfg.v0_mps,
            err.q_e[1:4],
            err.omega_e / self.cfg.omega0_rad_s,
            err.u_los_b,
        )).astype(np.float32)
        return np.clip(obs, -self.cfg.obs_clip, self.cfg.obs_clip)

    def transform(self, state: State6DOF, ref: ReferencePose) -> Obs15:
        return self.transform_error(compute_tracking_error(state, ref))


def compose_command(
    u_base: Vec6, du_nn: Vec6, alpha: Vec6, limits: ActuatorLimits
) -> ControlCommand:
    """式 (4) 残差叠加与硬饱和裁剪，同步记录力/力矩饱和标志位。"""
    return ControlCommand.from_vec6(u_base + alpha * du_nn, limits=limits)
```

#### ③ 现代 `match/case` 模式分发与无环 `PolicyController`（`envs/microsat_env.py`、`training/policy_controller.py`）

```python
# src/microsat_ipac/envs/microsat_env.py（双模式切换核心片段）
from enum import StrEnum

class ControlMode(StrEnum):
    RESIDUAL = "residual"
    DIRECT = "direct"

# 在 MicroSatEnv.__init__ 中使用 Python 3.13 结构化模式匹配：
match (env_cfg.mode, base_controller):
    case (ControlMode.RESIDUAL, None):
        raise ValueError("RESIDUAL mode requires a non-None base_controller (e.g. PDController).")
    case (ControlMode.DIRECT, ctrl) if ctrl is not None:
        raise ValueError("DIRECT ablation mode must pass base_controller=None.")
    case (ControlMode.RESIDUAL, _):
        self._alpha = np.array([env_cfg.alpha_force] * 3 + [env_cfg.alpha_torque] * 3, dtype=np.float64)
    case (ControlMode.DIRECT, None):
        self._alpha = nominal_sat_cfg.u_max_vec6.copy()
```

```python
# src/microsat_ipac/training/policy_controller.py（位于 Layer 4，零循环依赖）
@register_controller("rl_policy")
class PolicyController:
    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        checkpoint_path: str | Path,
        *,
        base_controller: Controller | None = None,
        device: str = "cpu",
        display_name: str | None = None,
    ) -> None:
        bundle = load_actor_bundle(Path(checkpoint_path), device=device)
        if not np.allclose(bundle.u_max, sat_cfg.u_max_vec6, rtol=1e-6, atol=1e-9):
            raise ValueError("Checkpoint u_max mismatches current MicroSatConfig.actuators!")
        self._sat_cfg = sat_cfg
        self._name = display_name or f"{bundle.mode}_{bundle.algorithm}"
        self._actor = bundle.actor.to(device).eval()
        self._normalizer = StateNormalizer(NormalizerConfig(**bundle.normalizer_cfg))
        self._alpha = bundle.alpha.copy()
        self._obs_buf = torch.empty((1, 15), dtype=torch.float32, device=device)

        match (bundle.mode, base_controller):
            case (_, ctrl) if ctrl is not None:
                self._base_ctrl: Controller | None = ctrl
            case ("residual", None):
                base_spec = bundle.base_controller_spec
                self._base_ctrl = build_controller(base_spec["name"], sat_cfg, base_spec["params"])
            case ("direct", None):
                self._base_ctrl = None
            case _:
                raise ValueError(f"Unsupported policy mode: {bundle.mode}")

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        if self._base_ctrl is not None:
            self._base_ctrl.reset()

    def compute(self, state: State6DOF, ref: ReferencePose, t: float) -> ControlCommand:
        self._obs_buf[0].copy_(torch.from_numpy(self._normalizer.transform(state, ref)))
        with torch.inference_mode():
            du_nn = self._actor(self._obs_buf).squeeze(0).cpu().numpy().astype(np.float64)
        u_base = (
            self._base_ctrl.compute(state, ref, t).to_vec6()
            if self._base_ctrl is not None else np.zeros(6, dtype=np.float64)
        )
        return compose_command(u_base, du_nn, self._alpha, self._sat_cfg.actuators)
```

#### ④ 双轨 `.pt` 契约、5 路种子隔离与轻量化训练架构

- **自研精简模块化 PyTorch SAC/TD3（~400 行）**：免除 SB3 对 Python 3.13 / NumPy 2.x 的中间层兼容风险；原生支持残差模式 **末层近零初始化（Zero-Init：输出层权重 $\mathcal{U}(-10^{-3},10^{-3})$、偏置 `0`，SAC `log_std` 偏置 `-2.0`）**，保证第 0 步从稳定 PD 基线平滑起飞；精确区分 Gymnasium `terminated`（违约碰撞/逃逸/翻滚扣惩罚）与 `truncated`（达 200 s 时域正常 bootstrap）。
- **双轨 `.pt` 安全归档（PyTorch 2.6+ `weights_only=True` 全兼容）**：
  - `best_actor.pt`（**~285 KB**，71,430 个 `float32` 参数，`checkpoints/release/` Git 追踪）：仅存纯 `InferenceActor` 权重 + `schema_version="1.0"`、`algorithm`、`mode`、`network_spec`、`normalizer_cfg`、`control_cfg`（含 `alpha`/`u_max`/`base_controller_spec`）、展开后的 `config_snapshot`、`provenance`（git commit/Python/PyTorch/seed）与 `eval_metrics`。
  - `train_checkpoint.pt`（~3.5 MB，`results/` Git 忽略）：增补 Critic/Target/Optimizer/温度 $\alpha$/`global_step`/`curriculum_stage`/`rng_states`，支持断点续训。
- **确定性 5 路种子隔离（`core/seed.py`）**：`np.random.SeedSequence(root_seed).spawn(5)` 独立派生 `train_env_rng`、`eval_env_rng`、`agent_rng`、`buffer_rng`、`python_random`，杜绝全局 `np.random.seed()` 交叉污染。

#### ⑤ 黄金四方评测、公平测速与 2 阶段解耦出图

- **矩阵规模**：4 工况（`S1` 标称悬停/2:1 绕飞、`S2` 大初偏深度饱和、`S3` $J_2$/重力梯度/突加阶跃/$\pm 15\%$ 摄动 + `N=20` Monte-Carlo、`S4` 目标机动加速）× 5(+1) 控制器（`pd` / `smc` / `mpc` / `direct_sac` / `residual_sac` / `residual_td3`）。
- **四大定量指标 + 公平测速协议**：① 位置精度（$\mathrm{RMSE}_r$, 后 20% 稳态 $e_{r,\mathrm{ss}}$ [m]）；② 载荷指向精度（$\mathrm{RMSE}_\theta$, $\theta_{\mathrm{ss}}$, $\theta_{\mathrm{p95}}$ [$^\circ$]）；③ 控制消耗（$\Delta v$ [m/s] 含 $L_1$ 推进剂口径、$E_\tau$ [$\mathrm{N^2\cdot m^2\cdot s}$]）；④ 实时性（**CPU 单线程 `torch.set_num_threads(1)` + 50 步预热 + `time.perf_counter_ns()` 仅包裹 `controller.compute()`**，输出 `mean/p95/p99 ms` 及 `speedup_vs_mpc`）。辅以反向扫描联合驻留调节时间 $t_s$ 与饱和占比。
- **数据—绘图彻底解耦**：`run_benchmark.py` 落盘只读 `results/benchmarks/<run_id>/{benchmark_manifest.json, metrics_summary.csv, mc_robustness_s3.csv, trajectories/*.npz}`；`plot_paper_figures.py` 纯读落盘文件 **3 秒重绘** 6 张 300 DPI 矢量 PDF/PNG 论文图与 LaTeX/Markdown 三线表（全局锁定色盲友好 Okabe-Ito 配色、宋体/思源宋体 + Times New Roman）。

#### ⑥ `pyproject.toml` 与 `.gitignore` 核心约束

- `pyproject.toml`：`requires-python = ">=3.13"`，`hatchling` 打包 `src/microsat_ipac`；核心依赖 `numpy>=2.1,<3.0`、`scipy>=1.14`、`torch>=2.5`、`gymnasium>=1.0`、`pyyaml>=6.0.2`、`matplotlib>=3.9`、`osqp>=0.6.7`；`[project.optional-dependencies] dev`（兼容 `pip install -e ".[dev]"` 与 `uv`）含 `pytest`、`ruff`（`select = ["E","F","I","UP","B","SIM","NPY","RUF","PIE"]`）、`mypy`（`strict = true`）、`tensorboard`；注册 `physics` / `slow` / `gpu` 三个 pytest marker。
- `.gitignore`：忽略 `.venv/`、`__pycache__/`、`results/`、`*.npz`、`*.csv`、`*.tfevents*` 与默认 `*.pt`，末尾以 `!checkpoints/release/*.pt` 精准放行论文交付权重。
- **分层 YAML 继承示例（`core/config_loader.py` 递归合并 `_base_` + CLI `--override`）**：
  - `configs/algo/sac_residual.yaml` 仅声明 `_base_: [../base.yaml, ../controllers/pd.yaml]` 及 `env` / `reward` / `agent` / `train` 增量键（全小写 `snake_case`，如 `normalizer.l0_m: 50.0`、`timing.dt_phys: 0.05`、`timing.dt_ctrl: 0.20`）；
  - 消融配置 `configs/algo/sac_direct.yaml` 仅需 **3 行**即可实现 100% 公平切换：`_base_: [./sac_residual.yaml]`、`env: {mode: direct}`、`agent: {zero_init_output: false}`。

### 4.4 重构演进弹性清单

| 演进 / 答辩临时加测需求 | 需改动文件数 | 精确改动位置 | 100% 零改动免回归模块 |
| :--- | :---: | :--- | :--- |
| **1. 切换数值积分器**（RK4 → 自适应 Dopri5 / 辛积分器） | **1 个类 + 1 行 YAML** | `dynamics/integrators.py` 新增实现 `Integrator.step()` 的类；YAML 切换 `integrator` | `core/`、`orbital.py`、`attitude.py`、`plant.py`、`guidance/`、`controllers/`、`envs/`、`training/`、`evaluation/` |
| **2. 更换微纳星构型**（12U / 16 kg → 6U / 8 kg 或 3U / 4 kg） | **0 个 Python 文件**（1 个 YAML） | 新增 `configs/satellites/microsat_6u.yaml` 覆写质量、惯量、饱和上限；`MPC` 经 `linearization.py` 自动重算矩阵 | 全部 `src/` 源码 100% 零改动 |
| **3. 增减空间摄动或推力偏心耦合力矩**（大气阻力 / SRP / $\boldsymbol{r}_{cm}\times\boldsymbol{F}_b$） | **1 个类 + 1 条配置** | `dynamics/disturbances.py` 新增实现 `DisturbanceModel` 的类（已预留 `cmd` 入参），加入 `CompositeDisturbance` | `MicroSatPlant`、`Integrator`、`GuidanceLaw`、全部 `Controller`、`MicroSatEnv` |
| **4. 切换/新增控制或 RL 算法**（SAC ↔ TD3 ↔ PPO / 新增终端滑模 FTSMC） | **1 个新文件 + 1 行导入/分支** | 经典算法：`controllers/<algo>.py` + `@register_controller`；RL 算法：`training/ppo.py` 实现 `RLAgent` Protocol 并在 `trainer.py` `match/case` 增加 1 分支 | `core/`、`dynamics/`、`guidance/`、`envs/`、`BenchmarkRunner`、`PaperPlotter` |
| **5. 修改论文图表样式/布局/字号/配色** | **1 个文件（3 秒重绘）** | 仅改 `evaluation/plots.py`（或 `tables.py`），重跑 `scripts/plot_paper_figures.py --run-dir ...` | 全部仿真、MPC 求解与 RL 训练数据无需重跑 |

---

## 5. 按毕设任务书预测的 M0→M5 施工路线图与排期表

严格映射开题报告 **表 2 五阶段 14 周节点（`2026-12-10` 至 `2027-06-04`）**，全周期拆解为 **M0 → M5** 六个工程里程碑，前置物理验证先行、步步锁死验收门禁。

### 5.1 关键路径依赖图与施工顺序论证

```mermaid
flowchart LR
    M0["M0 脚手架与契约 (12/10-01/10, v0.1, 与翻译并行)"]
    M1["M1 物理底座与单测 (01/10-02/02, v0.2)"]
    M2["M2 经典基线与算法骨架 (02/03-02/28, v0.3)"]
    M3["M3 RL环境与课程训练 (03/01-03/31, v0.4)"]
    M4["M4 黄金四方评测与出图 (04/01-04/15, v0.9)"]
    M5["M5 归档封版与论文答辩 (04/16-06/04, v1.0)"]

    M0 --> M1 --> M2 --> M3 --> M4 --> M5
```

> **为什么必须严格遵循「M1 物理底座 + 单测 → M2 经典基线 PD/SMC/MPC → M3 RL 环境与课程训练 → M4 黄金评测与出图」的先后依赖？**
> 1. **先物理与守恒单测（M1）**：若四元数运动学漏掉 $-\boldsymbol{C}_{ob}^\top\boldsymbol{\omega}_o^o$、或 TRIAD 存在差分抖动、或 RK4 漂移，后续 RL 策略会利用数值漏洞产生“虚假高分（Reward Hacking）”，导致第 3–4 章全部返工。必须用 T1–T5 数学/守恒硬测锁死真值底座。
> 2. **再经典基线 PD/SMC/MPC（M2）**：残差 RL 的核心前提是底层物理基线 $\boldsymbol{u}_{\text{base}}$（`PDController`）先整定稳定并冻结 `pd.yaml`——若 PD 未定型就开训 RL，后期调 PD 会使已训 `.pt` 权重全部作废；同时先拿到 PD/SMC/MPC 在 S1–S4 的定量基线，才能科学校准式 (5) 奖励权重与验收标杆。
> 3. **再 RL 环境与课程训练（M3）**：在冻结底座与冻结 PD 基线上，先做 `test_env_and_dr.py` 与 `test_training_smoke.py` 验证梯度、零初始化、防退绕与 `terminated/truncated` 语义，再上 RTX 4060 跑 4 阶段课程与多 Seed 消融，避免“盲训两天发现奖励符号写反”。
> 4. **最后黄金四方评测与论文出图（M4）**：冻结 `checkpoints/release/*.pt` 后，用同一套 `BenchmarkRunner` 一次性产出全工况落盘数据与 300 DPI 论文图表，确保论文中所有数字、曲线与表格 100% 同源一致。

### 5.2 M0 → M5 逐阶段详细施工、工时、门禁、风险与论文章节映射表

| 里程碑 & 表 2 阶段 | 日期窗口 & Git 分支/Tag | 核心施工步骤（按序执行） | 预计工时 & RTX 4060 算力 | 硬核验收门禁（合并 `main` 必过） | 主要风险 & 兜底预案 | 直接映射论文章节 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M0**<br>工程脚手架与契约冻结<br>*（对应表 2 第 1 阶段）* | `2026-12-10`<br>↓<br>`2027-01-10`<br>`feat/m0-scaffold`<br>`v0.1-scaffold` | 1. 初始化 `D:\毕设\04_仿真工程\` Git 仓库、`pyproject.toml`、`.gitignore` 与 Python 3.13 虚拟环境<br>2. 编写整个 `core/`（`types`, `quaternion`, `config`, `models`, `protocols`, `normalizer`, `registry`, `config_loader`, `seed`）<br>3. 编写 `configs/satellites/microsat_12u.yaml` 与 `base.yaml`<br>4. **主线并行**：完成 ≥3000 汉字英文文献翻译与开题材料提交 | **代码**：6–8 h<br>**翻译**：12–16 h<br>**GPU**：0 h | `pip install -e ".[dev]"` 成功；`ruff check`、`mypy --strict src` 零报错；`core/quaternion.py` 与 `config_loader` 基础单测 100% 绿灯；**英文译文 ≥ 3000 汉字按期提交** | **风险**：翻译耗时挤占编码或反之<br>**兜底**：第 1 阶段**翻译为绝对红线**，M0 仅做轻量纯 `core/` 骨架，可随时顺延 3 天进阶段 2 初 | **第 1 章**（绪论与文献综述）<br>**第 4 章 4.1 节**（平台软件架构设计）<br>**附件**：外文文献译文 |
| **M1**<br>6-DOF 物理底座与 TRIAD 制导<br>*（对应表 2 第 2 阶段前半）* | `2027-01-10`<br>↓<br>`2027-02-02`<br>`feat/m1-physics`<br>`v0.2-physics-verified` | 1. 实现 `dynamics/`: `integrators.py`(RK4)、`orbital.py`(Battin)、`attitude.py`、5 类 `disturbances.py`、`plant.py`、`linearization.py`<br>2. 实现 `guidance/`: `trajectories.py`(悬停/2:1 椭圆/空间圆)、`pointing.py`(解析 TRIAD)、`coupled_guidance.py`<br>3. 编写并跑通物理守恒单测 **T1–T5** | **代码**：24–30 h<br>**GPU**：0 h | `pytest -m physics`（T1–T5）**100% 通过**：<br>• T1 动能/角动量漂移 $<10^{-9}$、$\|\|\boldsymbol{q}\|-1\|<10^{-14}$<br>• T2 2:1 椭圆整圈漂移 $<10^{-2}\ \mathrm{m}$、轴比 $2.000\pm 10^{-4}$<br>• T3 TRIAD 指向 $<10^{-10}\ \mathrm{rad}$、解析 $\boldsymbol{\omega}_d$ 差 $<10^{-8}$<br>• T4 防退绕无绕远路<br>• T5 限幅/双速率/雅可比差 $<10^{-6}$ | **风险**：$J_2$ 差分相减或极点奇异触发数值抖动<br>**兜底**：$J_2$ 启用一阶梯度张量形式；TRIAD 在 $\|\hat{\boldsymbol{t}}_1\times\hat{\boldsymbol{h}}_o\|<10^{-6}$ 切换备用轴 $[1,0,0]^\top$ 并加 T3 回归覆盖 | **第 2 章**（微纳星 6-DOF 非线性姿轨耦合动力学、空间摄动与 TRIAD 实时指向建模，含式 1–3 与开环物理验证图） |
| **M2**<br>经典/优化基线与 RL 算法骨架<br>*（对应表 2 第 2 阶段后半）* | `2027-02-03`<br>↓<br>`2027-02-28`<br>`feat/m2-baselines`<br>`v0.3-classic-baselines` | 1. 实现 `controllers/`: `pd.py`、`smc.py`、`mpc.py`(OSQP 稀疏热启动)，完成 `pd/smc/mpc.yaml` 增益整定与 **T6** 闭环单测<br>2. 编写 `envs/` 全部模块（`microsat_env`, `rewards`, `randomizer`, `curriculum`, `factory`）与 `training/` 核心算法代码（`networks`, `replay_buffer`, `sac`, `td3`, `checkpoint`, `policy_controller`, `trainer`）<br>3. 跑通 `test_env_and_dr.py` 与 `test_training_smoke.py` | **代码**：32–40 h<br>**GPU**：~0.5 h（烟雾测试） | `pytest -m "not slow"`（含 T1–T6、env/DR、10 步 SAC/TD3 烟雾）全绿；`ruff` + `mypy --strict` 零告警；T6 标称初偏闭环 120 s 内 PD/SMC/MPC 均达 $\|\boldsymbol{e}_r\|<0.2\ \mathrm{m}$、$\theta_{\mathrm{err}}<0.5^\circ$；`PD` 独立输出与残差 $\Delta\boldsymbol{u}_{\mathrm{NN}}=0$ 逐比特一致 | **风险**：OSQP 在大角度非线性下偶发不可行或超时<br>**兜底**：OSQP 开启软约束松弛与移位热启动，非最优状态安全回退限幅解并计数；如 $N_p=25$ 偏慢可调 $N_p=15$ 保持 $3\ \mathrm{s}$ 时域 | **第 3 章前半**（物理基线 PD、饱和 SMC 与线性化 MPC 设计）<br>**第 3 章后半**（残差 RL 算法框架与网络结构设计，按期满足表 2 阶段 2 节点） |
| **M3**<br>课程训练、域随机化与消融冻结<br>*（对应表 2 第 3 阶段前中段）* | `2027-03-01`<br>↓<br>`2027-03-31`<br>`feat/m3-rl-training`<br>`v0.4-rl-trained` | 1. 先在 Stage 0/1 做短程（100k 步）奖励权重与残差权威 $\boldsymbol{\alpha}$ 网格调参<br>2. 正式执行 4 阶段课程（S0→S3）+ $\pm 15\%$ DR 完整训练（每组 500k–1M 步 × 3 种子 `42/101/2026`）：① `sac_residual`（主方案）、② `td3_residual`（对比）、③ `sac_direct`（消融）<br>3. 编写 `scripts/verify_checkpoint.py`，筛选并冻结最优权重至 `checkpoints/release/*.pt` | **调参/分析**：25–35 h<br>**RTX 4060 实测估算**：单次 500k 步约 **15–20 min**；3 算法 × 3 种子（9 轮）≈ **2.5–4 h**，含 3 轮奖励调参总计 **8–12 GPU·h** | `verify_checkpoint.py` 100% 通过：3 份 `.pt` 均 $\le 320\ \mathrm{KB}$、`weights_only=True` 安全加载、CPU 单线程推理 $<0.5\ \mathrm{ms/step}$；Stage 3 验证集上 `residual_sac` 违约率 $<2\%$、稳态 $\theta_{\mathrm{ss}}<0.5^\circ$ 且在 S2/S3/S4 全面优于纯 `pd` 与 `direct_sac` | **风险 1**：`direct_sac` 在大初偏全发散难以对比 → 这恰是开题报告预期论证的“纯零起点 DRL 探索困难”结论，记录真实曲线即可<br>**风险 2**：`residual_sac` 在 S2 饱和区微抖或 S3 稳态有残差 → 调大 `w_du`、微调 $\boldsymbol{\alpha}\in[0.3,0.6]\boldsymbol{u}_{\max}$、或在 Stage 2 增加积分窗口/降低学习率至 `1e-4` | **第 3 章**（训练策略、课程晋级与域随机化超参表）<br>**第 4 章 4.2 节**（多 Seed 训练收敛曲线 Fig 5 与消融对比分析） |
| **M4**<br>黄金四方自动化评测与 300 DPI 出图<br>*（对应表 2 第 3 阶段末段）* | `2027-04-01`<br>↓<br>`2027-04-15`<br>`feat/m4-benchmark`<br>`v0.9-benchmark-complete` | 1. 实现 `evaluation/`（`metrics`, `timing`, `storage`, `runner`, `plots`, `tables`）与 `scripts/run_benchmark.py`、`plot_paper_figures.py`<br>2. 运行 `golden_matrix.yaml`：4 工况 × 5(+1) 控制器 + S3 `N=20` Monte-Carlo + CPU 单线程测速<br>3. 一键导出全套 6+ 张 300 DPI PDF/PNG 论文插图与 LaTeX/Markdown 三线对比表 | **代码/制图**：20–26 h<br>**CPU 评测**：全矩阵 + 20 组 MC 仅约 **2–4 min**；调图重绘 **< 5 s/次** | `test_benchmark_e2e.py` 全绿；`metrics_summary.csv` 无 `NaN`；定量兑现论文核心主张：① S2/S3/S4 精度与能耗优于 PD/SMC；② 单步 CPU 耗时较 MPC **加速 $\ge 10\times$**（目标 $0.05\sim 0.15\ \mathrm{ms}$ vs MPC $1.5\sim 5\ \mathrm{ms}$）；③ 全套图满足 300 DPI 与字号/配色统一规范 | **风险**：某单工况（如 S4 极端机动）下 SMC 抖振或 MPC 指标过强导致对比叙事失焦<br>**兜底**：同步展示**四维帕累托权衡**（Fig 6：精度 vs $\Delta v$ vs 单步耗时），MPC 即使精度接近也在实时性上落后 1–2 个数量级，严格契合开题立意 | **第 4 章 4.3–4.6 节**（S1–S4 四工况对比曲线 Fig 1–4、S3 Monte-Carlo 盒图、帕累托测速图 Fig 6 与定量三线总表） |
| **M5**<br>归档封版、论文撰写与毕业答辩<br>*（对应表 2 第 4–5 阶段）* | `2027-04-16`<br>↓<br>`2027-06-04`<br>`release/v1.0`<br>`v1.0-thesis-final` | 1. **阶段 4（04/16–05/20）**：洁净环境复现校验（新 venv 一键装包+验权重+重绘全图）；完善 `README.md`；基于冻结产物撰写论文第 1–5 章、排版与查重<br>2. **阶段 5（05/21–06/04）**：依据评阅/导师意见快速补跑消融或重绘插图；封版 `v1.0-thesis-final`；制作答辩 PPT 并准备现场秒级运行演示 | **论文与归档**：60–80 h<br>**答辩打磨**：16–20 h<br>**GPU**：按需 0–2 h（补实验预留） | 洁净机器 3 条命令全量复现论文图表；`ruff + mypy + pytest` 全绿；提交毕业设计任务书要求的全部 4 项成果（完整源码+说明、YAML+`best_actor.pt`、图表与指标表、查重通过论文定稿与答辩 PPT） | **风险**：评阅老师临时要求补做“6U 构型泛化”或“改图配色/加局部放大框”<br>**兜底**：得益于第 4.4 节重构弹性，换图样式改 1 文件 3 秒完成，加 6U 构型仅加 1 个 YAML 零改代码，半天内从容交付 | **全文定稿**（第 1–5 章 + 结论展望 + 附录代码/配置清单）与**最终毕业答辩** |

### 5.3 当前阶段（表 2 第 1 阶段：`2026-12-10` — `2027-01-10`）与英文文献翻译并行节奏建议

开题报告终稿已完成，当前至 `2027-01-10` 的最高优先级交付物是 **≥3000 汉字的高相关英文文献翻译**（提交审核红线），同时最适合顺手完成轻量级的 **M0 脚手架**：

1. **外文文献选篇建议（一举两得，直接反哺论文第 2–4 章术语）**：
   - **首选**：`[13]` Djebko et al., *LeLaR: The First In-Orbit Demonstration of an AI-Based Satellite Attitude Controller* (IEEE Access, 2026) — 篇幅适中、涵盖百 KB 轻量 MLP、$\pm 15\%$ 惯量域随机化、防退绕与星上实时部署，术语与本课题高度重合；
   - **备选**：`[10]` Dunlap et al. (AIAA 2024, 12 kg 微纳星 6-DOF 绕飞光学巡检 + 2×256 MLP RL) 或 `[17]` Johannink et al. (ICRA 2019, 残差强化学习开山之作)。
2. **推荐 4 周并行节奏（70% 精力保翻译 + 30% 精力落地 M0）**：
   - **Week 1（12/10–12/17）**：选定英文原文并拆分为 3 段，完成前 50% 专业翻译（建立中英专业术语对照表：LVLH / TRIAD / anti-unwinding / domain randomization / residual RL）；同步用 2 小时初始化 `D:\毕设\04_仿真工程\` 仓库、`pyproject.toml` 与 Python 3.13 环境。
   - **Week 2（12/18–12/25）**：完成剩余 50% 翻译与通读润色，确保纯中文译文 ≥ 3500 汉字（留足 500 字安全冗余）且公式/图表排版规范；同步用 3 小时编写 `core/` 不可变契约与 `core/quaternion.py`。
   - **Week 3（12/26–01/03）**：对照原文逐句核校翻译并请导师预审；同步用 3 小时补齐 `core/normalizer.py`、`config_loader.py`、`seed.py` 与 `configs/satellites/microsat_12u.yaml`，打上 `v0.1-scaffold` Tag。
   - **Week 4（01/04–01/10）**：正式提交开题报告与英文译文，按需提前启动 `M1` 的 `dynamics/orbital.py` 与 `attitude.py`，以零技术债平滑切入阶段 2 编码冲刺。

---

## 6. 施工前终审检查清单（Ready-to-Code Checklist）

- [x] **零循环依赖**：6 层 DAG（`core` → `dynamics`/`guidance` → `controllers` → `envs` → `training` → `evaluation`）逐文件验证无反向导入。
- [x] **零训练-推理偏差**：`core/normalizer.py`、`core/models.py: compute_tracking_error` 与 `controllers/pd.py` 在训练、评测、经典对照三端物理同源。
- [x] **零学术作弊隐患**：`Controller.compute()` 隔离真实摄动与扰动真值；全控制器共享同一 `ActuatorLimits` 与 `MicroSatPlant`；CPU 单线程 + 50 步预热 + `perf_counter_ns()` 保证测速公信力。
- [x] **零参考仓库技术债**：封堵 12× 粘贴漂移、RK4 内嵌有状态 PID 致 5× $K_i$、缺防退绕、Oracle Leakage、冷启动 SLSQP 与 NumPy 2.0 废弃 API。
- [x] **全周期节点对齐**：M0→M5 严格锁死表 2 的 `2026-12-10` 至 `2027-06-04` 全部 5 阶段交付物与论文第 2–5 章映射。
