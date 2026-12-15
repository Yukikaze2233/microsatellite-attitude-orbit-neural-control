"""Layer 1A 刚体姿态运动学与欧拉动力学模块（对齐开题报告式 (2)）。

坐标系与符号约定：
- 单位四元数 `q_ob = [q0, q1, q2, q3]`（标量在前 Hamilton 约定），对应旋转矩阵
  `C_ob = quat_to_dcm(q_ob)`，将本体系 F_b 矢量映射至 LVLH 轨道系 F_o（v_o = C_ob @ v_b）；
- 状态角速度 `omega_b` 为星体相对惯性系的角速度在本体系中的投影 omega_bi^b [rad/s]；
- 轨道系相对惯性系角速度在轨道系中为 omega_o = [0, 0, n]^T，故星体相对轨道系的角速度
  在本体系投影为 omega_bo^b = omega_bi^b - C_ob^T @ omega_o；
- 四元数运动学：q_dot_ob = 0.5 * Xi(q_ob) @ omega_bo^b；
- 刚体欧拉动力学：omega_dot_b = J^{-1} (tau_b + tau_d - omega_b × (J omega_b))，
  严格复用 `MicroSatConfig.inv_inertia` 预计算只读缓存，绝不在导数中重复矩阵求逆。
"""

from __future__ import annotations

import math

import numpy as np

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.quaternion import quat_normalize, quat_to_dcm, quat_xi_matrix
from microsat_ipac.core.types import Mat3, Quat4, Vec3

__all__ = [
    "angular_momentum_body",
    "angular_momentum_inertial",
    "attitude_derivatives",
    "lvlh_to_inertial_dcm",
    "rotational_kinetic_energy",
]


def attitude_derivatives(
    q_ob: Quat4,
    omega_b: Vec3,
    torque_b: Vec3,
    disturbance_torque_b: Vec3,
    config: MicroSatConfig,
    *,
    omega_o_override: Vec3 | None = None,
) -> tuple[Quat4, Vec3]:
    """计算式 (2) 含轨道旋转耦合的姿态四元数与角速度一阶时间导数。

    Args:
        q_ob: 本体系至 LVLH 轨道系单位四元数 `[q0, q1, q2, q3]`。
        omega_b: 星体相对惯性系角速度在本体系投影 `omega_bi^b` [rad/s]。
        torque_b: 三轴飞轮控制力矩 `tau_b` [N·m]。
        disturbance_torque_b: 本体系空间干扰力矩 `tau_d` [N·m]。
        config: 卫星物理参数配置（复用 `inertia`、`inv_inertia` 与 `orbit.omega_o`）。

    Returns:
        `(q_dot, omega_dot)` 元组，分别为四元数导数 `(4,)` 与角加速度 `(3,)` [rad/s^2]。
    """
    q_unit = quat_normalize(np.asarray(q_ob, dtype=np.float64))
    w_b = np.asarray(omega_b, dtype=np.float64)
    tau_c = np.asarray(torque_b, dtype=np.float64)
    tau_d = np.asarray(disturbance_torque_b, dtype=np.float64)

    if w_b.shape != (3,) or tau_c.shape != (3,) or tau_d.shape != (3,):
        raise ValueError(
            "omega_b、torque_b 与 disturbance_torque_b 形状必须均为 (3,)，"
            f"实际分别为 {w_b.shape}、{tau_c.shape}、{tau_d.shape}。"
        )

    c_ob = quat_to_dcm(q_unit)
    omega_o = config.orbit.omega_o if omega_o_override is None else omega_o_override
    # 星体相对 LVLH 系的角速度在本体系投影：omega_bo^b = omega_bi^b - C_ob^T omega_o
    omega_bo_b = w_b - (c_ob.T @ omega_o)
    q_dot = 0.5 * (quat_xi_matrix(q_unit) @ omega_bo_b)

    # 刚体欧拉动力学：omega_dot = J^{-1} (tau_b + tau_d - omega_b × (J omega_b))
    h_b = config.inertia @ w_b
    gyroscopic = np.cross(w_b, h_b)
    omega_dot = config.inv_inertia @ (tau_c + tau_d - gyroscopic)
    return q_dot, omega_dot


def rotational_kinetic_energy(omega_b: Vec3, inertia: Mat3) -> float:
    """计算刚体转动动能 `T_rot = 0.5 * omega_b^T J omega_b` [J]。

    Args:
        omega_b: 星体惯性角速度在本体系投影 `omega_bi^b` [rad/s]。
        inertia: 3×3 转动惯量矩阵 `J` [kg·m^2]。

    Returns:
        转动动能标量 [J]。
    """
    w = np.asarray(omega_b, dtype=np.float64)
    j_mat = np.asarray(inertia, dtype=np.float64)
    if w.shape != (3,) or j_mat.shape != (3, 3):
        raise ValueError(f"输入维度错误：omega_b={w.shape}, inertia={j_mat.shape}。")
    return float(0.5 * np.dot(w, j_mat @ w))


def angular_momentum_body(omega_b: Vec3, inertia: Mat3) -> Vec3:
    """计算本体系下的刚体角动量矢量 `H_b = J omega_bi^b` [N·m·s]。"""
    w = np.asarray(omega_b, dtype=np.float64)
    j_mat = np.asarray(inertia, dtype=np.float64)
    if w.shape != (3,) or j_mat.shape != (3, 3):
        raise ValueError(f"输入维度错误：omega_b={w.shape}, inertia={j_mat.shape}。")
    return np.asarray(j_mat @ w, dtype=np.float64)


def lvlh_to_inertial_dcm(orbit_theta: float) -> Mat3:
    """构造 LVLH 轨道系至轨道面惯性系的旋转矩阵 `C_io(theta)`。

    LVLH 绕公共轨道法向 +H (+z) 轴以角速度 n 正向旋转，轨道相位角 theta = theta_0 + n t：
        C_io(theta) = [[cos(theta), -sin(theta), 0],
                       [sin(theta),  cos(theta), 0],
                       [0,           0,          1]]
    满足 dC_io/dt = C_io [omega_o]_x。
    """
    theta = float(orbit_theta)
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def angular_momentum_inertial(
    q_ob: Quat4,
    omega_b: Vec3,
    inertia: Mat3,
    orbit_theta: float = 0.0,
) -> Vec3:
    """计算轨道面惯性系下的总角动量矢量 `H_i = C_io(theta) C_ob(q_ob) J omega_bi^b` [N·m·s]。

    当外力矩与干扰力矩均为零且 `orbit_theta = n * t` 时，`H_i` 的三个分量与模长均严格守恒。

    Args:
        q_ob: 本体系至 LVLH 轨道系单位四元数。
        omega_b: 星体惯性角速度在本体系投影 `omega_bi^b` [rad/s]。
        inertia: 3×3 转动惯量矩阵 `J` [kg·m^2]。
        orbit_theta: 目标星圆轨道转过的相位角 `n * t` [rad]，默认 0.0。

    Returns:
        惯性系投影的总角动量矢量 `H_i` [N·m·s]。
    """
    c_io = lvlh_to_inertial_dcm(orbit_theta)
    c_ob = quat_to_dcm(quat_normalize(np.asarray(q_ob, dtype=np.float64)))
    h_b = angular_momentum_body(omega_b, inertia)
    return np.asarray(c_io @ (c_ob @ h_b), dtype=np.float64)
