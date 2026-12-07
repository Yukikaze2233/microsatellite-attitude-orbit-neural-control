# 微纳卫星姿轨一体化神经网络控制平台（`microsat_ipac`）

> 南京理工大学本科毕业设计《基于神经网络的微纳卫星姿轨一体化控制研究》官方仿真与控制工程仓库（GitHub: `microsatellite-attitude-orbit-neural-control`）。

## 1. 课题简介

本工程面向 **12U / 16.0 kg** 近地圆轨道（$h_0 = 500\ \mathrm{km}$）服务微纳卫星近距离绕飞观测与空间目标持续指向任务，构建全非线性六自由度姿轨耦合数值仿真与智能控制平台：

- **物理底座**：Battin 消抵消精确非线性相对轨道动力学 + 含轨道旋转耦合的无奇异单位四元数刚体姿态动力学 + 无数值差分噪声的解析 TRIAD 实时目标视线（LOS）指向制导 + 推力（$0.5\ \mathrm{N}$）与微飞轮力矩（$0.02\ \mathrm{N\cdot m}$）双速率硬饱和建模。
- **核心算法**：以带 C-W 前馈的经典解耦 PD 为物理基线，叠加 $2\times 256$ 轻量级残差神经网络（主方案 `SAC-Residual`、横向对比 `TD3-Residual`），结合 4 阶段课程学习与 $\pm 15\%$ 质量/惯量领域随机化。
- **黄金四方对照**：在 4 类递进工况（`S1` 标称悬停/2:1 椭圆绕飞、`S2` 大初偏深度饱和、`S3` $J_2$/重力梯度/周期+突加外扰/$\pm 15\%$ 摄动 20 组蒙特卡洛、`S4` 目标星机动加速）下，与传统 PD、饱和滑模（SMC）、稀疏 OSQP-MPC 及纯零起点直驱 `SAC-Direct` 消融基线开展同平台公平定量评估。

完整架构契约、接口规范与施工门禁请参阅唯一施工蓝图：[ARCHITECTURE.md](./ARCHITECTURE.md)。

---

## 2. 六层单向无环（DAG）架构概览

本仓库采用 `src/microsat_ipac/` 布局，严格遵守**高层 → 低层单向导入**约束，确保底层物理与经典控制层零 PyTorch 依赖、训练与推理零归一化偏差：

| 层级 | 模块路径 | 核心职责 | 允许依赖 |
| :---: | :--- | :--- | :--- |
| **Layer 0** | `src/microsat_ipac/core/` | 类型别名、单位四元数工具、冻结物理配置、领域模型、Protocol、归一化器、注册表、分层 YAML 加载器、随机种子 | 仅第三方科学库 |
| **Layer 1A** | `src/microsat_ipac/dynamics/` | RK4 积分器、非线性相对轨道、姿态动力学、空间摄动、双速率 `MicroSatPlant`、离散线性化 | `core` |
| **Layer 1B** | `src/microsat_ipac/guidance/` | 悬停 / 50 m×100 m 2:1 椭圆 / 空间圆参考轨迹、解析 TRIAD 指向与耦合制导 | `core` |
| **Layer 2** | `src/microsat_ipac/controllers/` | 经典与优化基线控制器：`PD`、`SMC`、`OSQP-MPC`（零 PyTorch 依赖） | `core`, `dynamics` |
| **Layer 3** | `src/microsat_ipac/envs/` | Gymnasium 6-DOF 仿真环境（残差/直驱零复制双模式）、无量纲奖励、领域随机化、课程调度 | `core`, `dynamics`, `guidance`, `controllers` |
| **Layer 4** | `src/microsat_ipac/training/` | 轻量化自研 PyTorch SAC / TD3、Zero-Init 残差网络、双轨 `.pt` 安全归档、`PolicyController` | `core`, `controllers`, `envs` |
| **Layer 5** | `src/microsat_ipac/evaluation/` | 四维定量指标、CPU 单线程公平测速、数据落盘、自动基准矩阵与 300 DPI 论文出图/三线表 | `core`, `dynamics`, `guidance`, `controllers`, `training` |

配置文件统一由 `configs/` 分层继承管理：

- `configs/base_microsat.yaml`：开题报告表 1 基准物理参数真源；
- `configs/scenarios/s1_nominal.yaml` ～ `s4_maneuver.yaml`：四类标准工况配置；
- `configs/algo/{pd,smc,mpc,sac_residual,td3_residual,sac_direct}.yaml`：六类控制器与 RL 算法配置。

---

## 3. 环境安装（Python 3.13 + RTX 4060 CUDA）

### 3.1 创建并激活虚拟环境（Windows PowerShell）

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3.2 安装核心运行依赖与开发工具

```powershell
# 方式 A（推荐，pip 25.1+ / uv 支持 PEP 735 dependency-groups）
pip install -e . --group dev

# 方式 B（兼容所有 pip 版本）
pip install -e ".[dev]"
```

### 3.3 单独安装 RTX 4060 CUDA 版 PyTorch（M3 阶段训练前必装）

> **重要说明**：`pyproject.toml` 刻意不声明裸 `torch` 强依赖，避免普通 `pip install -e .` 从默认 PyPI 安装 CPU-only 版本或覆盖现有 CUDA 环境。请从 PyTorch 官方 CUDA 源单独安装（RTX 4060 Ada 架构推荐 CUDA 12.6 / 12.8）：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 验证 GPU 与 CUDA 可用性
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

---

## 4. 开发里程碑进度表（M0 → M5）

严格映射开题报告表 2 的五阶段 14 周计划（`2026-12-10` 至 `2027-06-04`）：

| 状态 | 里程碑 | 计划窗口 | 核心交付与验收门禁 |
| :---: | :--- | :--- | :--- |
| [x] | **M0 工程脚手架与配置真源** | 2026-12-10 ～ 2027-01-10 | 仓库布局、`pyproject.toml`、`.gitignore`、分层 YAML、强类型 `config_loader` 与 M0 冒烟单测（`v0.0-scaffold`） |
| [x] | **M1 6-DOF 物理底座与 TRIAD 制导** | 2027-01-10 ～ 2027-02-02 | `core` 数学/契约补全、`dynamics`、`guidance` 与 T1–T5 物理守恒单测 46/46 全绿（`v0.1-physics-verified`） |
| [ ] | **M2 经典基线与 RL 算法骨架** | 2027-02-03 ～ 2027-02-28 | PD / SMC / OSQP-MPC 整定与 T6 单测、`envs` 与 `training` 10 步训练烟雾测试 |
| [ ] | **M3 课程训练、域随机化与消融冻结** | 2027-03-01 ～ 2027-03-31 | 云端 GPU 租卡 / CUDA 4 阶段课程 + ±15% DR 多 Seed 训练，归档 `checkpoints/release/*.pt` |
| [ ] | **M4 黄金四方评测与 300 DPI 出图** | 2027-04-01 ～ 2027-04-15 | 4 工况 × 5(+1) 控制器 + S3 20 组 MC + CPU 单线程测速、全套论文图表与三线表 |
| [ ] | **M5 归档封版与论文答辩** | 2027-04-16 ～ 2027-06-04 | 洁净环境一键复现验证、论文定稿查重与答辩演示 |

---

## 5. 测试与代码质量检查

```powershell
# M0 冒烟单元测试（零 pytest 依赖也可直接运行）
python tests/test_m0_scaffold.py

# 使用 pytest 运行测试套件
pytest
pytest -m physics
pytest -m "not slow"

# 代码规范检查与格式化检查（Ruff）
ruff check src tests
ruff format --check src tests

# 严格静态类型检查（Mypy strict）
mypy --strict src
```
