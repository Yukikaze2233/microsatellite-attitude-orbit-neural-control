"""Layer 1A 六自由度耦合动力学线性化与精确 ZOH 离散化模块（供 M2 OSQP-MPC 复用）。

12 维误差状态与 6 维控制增量定义（严格对齐 `core/models.py: compute_tracking_error`）：
- 误差状态 dx = [e_r(3), e_v(3), theta_e(3), omega_e(3)]^T ∈ R^12：
  * e_r = r_o - r_ref
  * e_v = v_o - v_ref
  * q_e = q_ref^{-1} ⊗ q_ob（q_e0 >= 0），theta_e ≈ 2 q_ev ∈ R^3（小角度旋转矢量 [rad]）
  * omega_e = omega_b - C_e^T @ omega_ref（跨系旋转对齐的角速度误差 [rad/s]）
- 控制增量 du = [dF_b(3), dtau_b(3)]^T ∈ R^6。

线性化结果：
- 轨道块为精确 Clohessy-Wiltshire 矩阵，并包含非零参考推力姿态耦合项 `-(1/m) C_ref [F_ref]_x`；
- 姿态块为小角度误差动力学矩阵，完整保留陀螺耦合与旋转对齐项；
- 离散化采用 Van Loan (1978) 18×18 增广矩阵指数，内置纯 NumPy Higham (2005)
  Scaling-and-Squaring Padé(6,6) 实现 `expm_pure`（精度 < 1e-14），若环境装有 SciPy
  亦可通过 `use_scipy=True` 可选调用 `scipy.linalg.expm`。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import State6DOF
from microsat_ipac.core.quaternion import (
    axis_angle_to_quat,
    quat_error,
    quat_mul,
    quat_normalize,
    quat_to_dcm,
    skew,
)
from microsat_ipac.core.types import Quat4, Vec3

_scipy_expm: Callable[[NDArray[np.float64]], Any] | None
try:  # 可选 SciPy 加速/对照入口；无 SciPy 时 100% 退回纯 NumPy Padé(6,6)
    from scipy.linalg import expm as _raw_scipy_expm

    _scipy_expm = _raw_scipy_expm
except ImportError:
    _scipy_expm = None

type Vec12 = NDArray[np.float64]
type Mat12 = NDArray[np.float64]
type Mat12x6 = NDArray[np.float64]

# Higham (2005) Table 2.3：Padé(6,6) 达到 IEEE-754 float64 机器精度的 1-范数缩放阈值
_THETA_6: float = 0.2539398330063230
# Padé(6,6) 整数放大系数 b_k = (12 - k)! 6! / (k! (6 - k)! 6!)
_PADE6_COEFFS: tuple[float, ...] = (
    665280.0,
    332640.0,
    75600.0,
    10080.0,
    840.0,
    42.0,
    1.0,
)

__all__ = [
    "Mat12",
    "Mat12x6",
    "Vec12",
    "error_from_states",
    "expm_pure",
    "linearize_6dof_continuous",
    "linearize_6dof_discrete",
    "state_from_error",
]


def expm_pure(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """纯 NumPy Scaling-and-Squaring Padé(6,6) 矩阵指数（Higham 2005，精度 < 1e-14）。

    Args:
        matrix: 实数方阵 `A ∈ R^{n×n}`。

    Returns:
        矩阵指数 `exp(A) ∈ R^{n×n}`（`float64`）。
    """
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expm_pure 输入必须为二维方阵，实际形状为 {a.shape}。")
    if not bool(np.all(np.isfinite(a))):
        raise ValueError("expm_pure 输入矩阵包含 NaN 或 Inf。")

    n = a.shape[0]
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)

    norm_1 = float(np.linalg.norm(a, ord=1))
    if norm_1 == 0.0:
        return np.eye(n, dtype=np.float64)

    # Scaling 阶段：令 ||A / 2^s||_1 <= _THETA_6
    s = max(0, math.ceil(math.log2(norm_1 / _THETA_6))) if norm_1 > _THETA_6 else 0
    x = a / (2.0**s) if s > 0 else a

    eye = np.eye(n, dtype=np.float64)
    x2 = x @ x
    x4 = x2 @ x2
    x6 = x4 @ x2

    b0, b1, b2, b3, b4, b5, b6 = _PADE6_COEFFS
    u = x @ (b5 * x4 + b3 * x2 + b1 * eye)
    v = b6 * x6 + b4 * x4 + b2 * x2 + b0 * eye

    # 求解 (V - U) R = (V + U)
    r = np.linalg.solve(v - u, v + u)

    # Squaring 阶段：重复平方 s 次
    for _ in range(s):
        r = r @ r

    return np.asarray(r, dtype=np.float64)


def error_from_states(state: State6DOF, state_ref: State6DOF) -> Vec12:
    """从实际状态与参考状态提取 12 维误差矢量 `[e_r, e_v, theta_e, omega_e]`。

    其中 `theta_e` 为最短路径误差旋转矢量（与 `2 * q_ev` 一阶等价，且对大角度仍精确可逆），
    `omega_e = state.omega_b - C_e^T @ state_ref.omega_b` 与 `compute_tracking_error` 完全同源。
    """
    e_r = state.r_o - state_ref.r_o
    e_v = state.v_o - state_ref.v_o

    q_e = quat_error(state_ref.q_ob, state.q_ob)
    qv = q_e[1:4]
    qv_norm = float(np.linalg.norm(qv))
    if qv_norm < 1e-12:
        theta_e = 2.0 * qv
    else:
        angle = 2.0 * math.atan2(qv_norm, float(q_e[0]))
        theta_e = (angle / qv_norm) * qv

    c_e = quat_to_dcm(q_e)
    omega_e = state.omega_b - (c_e.T @ state_ref.omega_b)
    return np.concatenate((e_r, e_v, theta_e, omega_e)).astype(np.float64, copy=False)


def state_from_error(state_ref: State6DOF, dx: Vec12) -> State6DOF:
    """`error_from_states` 的精确逆映射：在参考状态上施加 12 维误差增量构造 `State6DOF`。"""
    err = np.asarray(dx, dtype=np.float64)
    if err.shape != (12,):
        raise ValueError(f"误差向量 dx 形状必须为 (12,)，实际为 {err.shape}。")

    e_r = err[0:3]
    e_v = err[3:6]
    theta_e = err[6:9]
    omega_e = err[9:12]

    theta_norm = float(np.linalg.norm(theta_e))
    if theta_norm < 1e-12:
        q_e = quat_normalize(np.array([1.0, 0.5 * theta_e[0], 0.5 * theta_e[1], 0.5 * theta_e[2]]))
    else:
        q_e = axis_angle_to_quat(theta_e / theta_norm, theta_norm)

    q_ob = quat_normalize(quat_mul(state_ref.q_ob, q_e))
    c_e = quat_to_dcm(q_e)
    omega_b = (c_e.T @ state_ref.omega_b) + omega_e

    return State6DOF(
        r_o=state_ref.r_o + e_r,
        v_o=state_ref.v_o + e_v,
        q_ob=q_ob,
        omega_b=omega_b,
    )


def linearize_6dof_continuous(
    config: MicroSatConfig,
    q_ref: Quat4 | None = None,
    omega_ref: Vec3 | None = None,
    force_ref_b: Vec3 | None = None,
    torque_ref_b: Vec3 | None = None,
    *,
    alpha_ref: Vec3 | None = None,
) -> tuple[Mat12, Mat12x6]:
    """计算 12 维误差状态 `[e_r, e_v, theta_e, omega_e]` 的连续时间线性化矩阵 `(A_c, B_c)`。

    线性化模型：
        dx_dot = A_c @ dx + B_c @ du
    其中：
    - 轨道子块为精确 C-W 矩阵，且当 `force_ref_b != 0` 时含姿态-推力耦合块
      `A_c[3:6, 6:9] = -(1 / m) C_ref [F_ref]_x`；
    - 姿态运动学子块 `A_c[6:9, 9:12] = I_3`（精确匹配 `omega_e = omega_b - C_e^T omega_ref`）；
    - 姿态动力学子块由欧拉方程线性化导出：
      `M_w = -J^{-1} ([w_ref]_x J - [J w_ref]_x)`，
      `A_c[9:12, 6:9] = M_w [w_ref]_x - [alpha_ref]_x`，
      `A_c[9:12, 9:12] = M_w - [w_ref]_x`；
    - 输入矩阵 `B_c[3:6, 0:3] = (1 / m) C_ref`，`B_c[9:12, 3:6] = J^{-1}`。

    Args:
        config: 卫星物理参数配置。
        q_ref: 参考姿态四元数 `q_ob_ref`（默认单位四元数 `[1, 0, 0, 0]`）。
        omega_ref: 参考惯性角速度在本体系投影 `omega_bi_ref^b` [rad/s]（默认零）。
        force_ref_b: 参考本体系推力 `F_ref_b` [N]（默认零）。
        torque_ref_b: 参考本体系力矩 `tau_ref_b` [N·m]（默认零）。
        alpha_ref: 可选外部参考角加速度 [rad/s^2]；为 None 时由参考力矩与欧拉方程自动计算。

    Returns:
        `(A_c, B_c)` 元组，形状分别为 `(12, 12)` 与 `(12, 6)`。
    """
    q_r = (
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if q_ref is None
        else quat_normalize(np.asarray(q_ref, dtype=np.float64))
    )
    w_r = (
        np.zeros(3, dtype=np.float64)
        if omega_ref is None
        else np.asarray(omega_ref, dtype=np.float64)
    )
    f_r = (
        np.zeros(3, dtype=np.float64)
        if force_ref_b is None
        else np.asarray(force_ref_b, dtype=np.float64)
    )
    tau_r = (
        np.zeros(3, dtype=np.float64)
        if torque_ref_b is None
        else np.asarray(torque_ref_b, dtype=np.float64)
    )

    if w_r.shape != (3,) or f_r.shape != (3,) or tau_r.shape != (3,):
        raise ValueError(
            "omega_ref、force_ref_b 与 torque_ref_b 形状必须均为 (3,)，"
            f"实际为 {w_r.shape}、{f_r.shape}、{tau_r.shape}。"
        )

    n = config.orbit.mean_motion
    n2 = n * n
    inv_m = 1.0 / config.mass_kg
    c_ref = quat_to_dcm(q_r)
    j_mat = config.inertia
    j_inv = config.inv_inertia

    a_c = np.zeros((12, 12), dtype=np.float64)
    b_c = np.zeros((12, 6), dtype=np.float64)

    # 1. 精确 C-W 相对轨道线性化块
    a_c[0:3, 3:6] = np.eye(3, dtype=np.float64)
    a_c[3, 0] = 3.0 * n2
    a_c[5, 2] = -n2
    a_c[3, 4] = 2.0 * n
    a_c[4, 3] = -2.0 * n

    # 2. 本体系推力旋转耦合块：delta(C_ob F_b / m) = (1/m) C_ref (dF_b - [F_ref]_x theta_e)
    a_c[3:6, 6:9] = -inv_m * (c_ref @ skew(f_r))
    b_c[3:6, 0:3] = inv_m * c_ref

    # 3. 姿态误差运动学块：theta_e_dot = omega_e
    a_c[6:9, 9:12] = np.eye(3, dtype=np.float64)

    # 4. 刚体欧拉误差动力学块
    j_w = j_mat @ w_r
    skew_w = skew(w_r)
    m_omega = -j_inv @ (skew_w @ j_mat - skew(j_w))

    if alpha_ref is None:
        a_ref = j_inv @ (tau_r - np.cross(w_r, j_w))
    else:
        a_ref = np.asarray(alpha_ref, dtype=np.float64)
        if a_ref.shape != (3,):
            raise ValueError(f"alpha_ref 形状必须为 (3,)，实际为 {a_ref.shape}。")

    a_c[9:12, 6:9] = (m_omega @ skew_w) - skew(a_ref)
    a_c[9:12, 9:12] = m_omega - skew_w
    b_c[9:12, 3:6] = j_inv

    return a_c, b_c


def linearize_6dof_discrete(
    config: MicroSatConfig,
    dt: float | None = None,
    q_ref: Quat4 | None = None,
    omega_ref: Vec3 | None = None,
    force_ref_b: Vec3 | None = None,
    torque_ref_b: Vec3 | None = None,
    *,
    alpha_ref: Vec3 | None = None,
    use_scipy: bool = False,
) -> tuple[Mat12, Mat12x6]:
    """使用增广矩阵指数法计算 12 维误差动力学的精确零阶保持（ZOH）离散化 `(A_d, B_d)`。

    通过 Van Loan (1978) 18×18 增广矩阵指数：
        exp([[A_c, B_c], [0, 0]] * dt) = [[A_d, B_d], [0, I_6]]
    原生兼容奇异 `A_c`，无矩阵求逆病态风险。

    Args:
        config: 卫星物理参数配置。
        dt: 离散采样周期 [s]（默认 `config.timing.dt_ctrl`）。
        q_ref: 参考姿态四元数（默认单位四元数）。
        omega_ref: 参考惯性角速度在本体系投影 [rad/s]（默认零）。
        force_ref_b: 参考本体系推力 [N]（默认零）。
        torque_ref_b: 参考本体系力矩 [N·m]（默认零）。
        alpha_ref: 可选参考角加速度 [rad/s^2]。
        use_scipy: 若为 True 且环境安装了 `scipy`，优先调用 `scipy.linalg.expm`；
            否则使用内置纯 NumPy `expm_pure`。

    Returns:
        `(A_d, B_d)` 元组，形状分别为 `(12, 12)` 与 `(12, 6)`。
    """
    step_dt = config.timing.dt_ctrl if dt is None else float(dt)
    if not math.isfinite(step_dt) or step_dt < 0.0:
        raise ValueError(f"离散采样步长 dt 必须为有限非负数，实际为 {step_dt}。")

    a_c, b_c = linearize_6dof_continuous(
        config=config,
        q_ref=q_ref,
        omega_ref=omega_ref,
        force_ref_b=force_ref_b,
        torque_ref_b=torque_ref_b,
        alpha_ref=alpha_ref,
    )
    if step_dt == 0.0:
        return np.eye(12, dtype=np.float64), np.zeros((12, 6), dtype=np.float64)

    aug = np.zeros((18, 18), dtype=np.float64)
    aug[0:12, 0:12] = a_c * step_dt
    aug[0:12, 12:18] = b_c * step_dt

    if use_scipy and _scipy_expm is not None:
        exp_aug = np.asarray(_scipy_expm(aug), dtype=np.float64)
    else:
        exp_aug = expm_pure(aug)

    a_d = exp_aug[0:12, 0:12].copy()
    b_d = exp_aug[0:12, 12:18].copy()
    return a_d, b_d
