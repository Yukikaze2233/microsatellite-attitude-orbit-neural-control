"""Layer 1A 非线性相对轨道动力学模块（对齐开题报告式 (1) 与 Battin 无抵消算法）。

坐标系约定（目标星 LVLH / R-V-H 右手旋转系）：
- R 轴（x_o）：沿目标星地心矢径向外，目标星地心矢径 R_t = [R_0, 0, 0]^T [m]；
- V 轴（y_o）：沿目标星轨道切向速度方向；
- H 轴（z_o）：沿目标星轨道角动量法向（R × V = H）；
- 轨道系相对惯性系角速度 omega_o = [0, 0, n]^T [rad/s]，n = sqrt(mu / R_0^3)。
"""

from __future__ import annotations

import math

import numpy as np

from microsat_ipac.core.config import OrbitConfig
from microsat_ipac.core.types import Vec3

__all__ = [
    "battin_gravity_diff_accel",
    "cw_natural_accel",
    "nonlinear_relative_accel",
]


def battin_gravity_diff_accel(r_o: Vec3, orbit: OrbitConfig) -> Vec3:
    """使用 Battin 无抵消公式计算两体相对引力差加速度。

    与直接相减完全代数恒等，但彻底消除了 6878 km 量级与百米级相对位置相减造成的
    约 5 位有效数字灾难性抵消（保持全 IEEE-754 float64 机器精度）：

        a_grav_rel = -mu * ((R_t + r_o) / ||R_t + r_o||^3 - R_t / ||R_t||^3)
                   = -(mu / R_0^3) * (r_o + f(q_B) * (R_t + r_o))

    其中：
        q_B = r_o · (r_o + 2 R_t) / R_0^2 = (x * (2 R_0 + x) + y^2 + z^2) / R_0^2
        s   = (1 + q_B)^(3/2) = (||R_t + r_o|| / R_0)^3
        f(q_B) = 1 / s - 1 = -q_B * (3 + 3 q_B + q_B^2) / (s * (1 + s))

    Args:
        r_o: 追踪星在 LVLH 系的相对位置矢量 `[x, y, z]` [m]。
        orbit: 目标星参考圆轨道参数。

    Returns:
        LVLH 系下的两体引力差加速度矢量 [m/s^2]。

    Raises:
        ValueError: 若 `||R_t + r_o|| <= 0`（追踪星位置奇异重合于地心）。
    """
    r = np.asarray(r_o, dtype=np.float64)
    if r.shape != (3,):
        raise ValueError(f"r_o 形状必须为 (3,)，实际为 {r.shape}。")

    r0 = orbit.radius_m
    x = float(r[0])
    y = float(r[1])
    z = float(r[2])

    # q_B = (2 R_0 x + x^2 + y^2 + z^2) / R_0^2，先做 2*R_0 + x 避免大数平方损失
    q_b = (x * (2.0 * r0 + x) + y * y + z * z) / (r0 * r0)
    one_plus_q = 1.0 + q_b
    if one_plus_q <= 0.0:
        raise ValueError(
            f"追踪星地心半径平方系数 1 + q_B = {one_plus_q:.6e} <= 0，位置奇异。"
        )

    ratio = math.sqrt(one_plus_q)
    s = ratio * one_plus_q  # (1 + q_B)^(3/2)
    f_qb = -q_b * (3.0 + 3.0 * q_b + q_b * q_b) / (s * (1.0 + s))

    # mu / R_0^3 = n^2，保留原始 mu / r0^3 避免开方再平方的舍入误差
    mu_over_r0_cubed = orbit.mu / (r0 * r0 * r0)
    r_chaser_x = r0 + x

    return np.array(
        [
            -mu_over_r0_cubed * (x + f_qb * r_chaser_x),
            -mu_over_r0_cubed * (y + f_qb * y),
            -mu_over_r0_cubed * (z + f_qb * z),
        ],
        dtype=np.float64,
    )


def nonlinear_relative_accel(
    r_o: Vec3,
    v_o: Vec3,
    orbit: OrbitConfig,
    force_o_over_m: Vec3 | None = None,
    disturbance_accel_o: Vec3 | None = None,
) -> Vec3:
    """计算式 (1) 精确非线性相对轨道加速度 `r_ddot_o` [m/s^2]。

    动力学方程（LVLH R-V-H 系）：
        r_ddot_o = -2 omega_o × v_o - omega_o × (omega_o × r_o)
                   + a_grav_rel(r_o) + force_o_over_m + disturbance_accel_o

    其中：
        -2 omega_o × v_o = [2 n v_y, -2 n v_x, 0]^T
        -omega_o × (omega_o × r_o) = [n^2 x, n^2 y, 0]^T

    Args:
        r_o: LVLH 相对位置 `[x, y, z]` [m]。
        v_o: LVLH 相对速度 `[vx, vy, vz]` [m/s]。
        orbit: 目标星参考圆轨道参数。
        force_o_over_m: 经姿态旋转至 LVLH 系的控制比力 `C_ob(q) F_b / m` [m/s^2]，默认零。
        disturbance_accel_o: LVLH 系集总摄动加速度 `f_d` [m/s^2]，默认零。

    Returns:
        LVLH 相对加速度 `r_ddot_o` [m/s^2]。
    """
    r = np.asarray(r_o, dtype=np.float64)
    v = np.asarray(v_o, dtype=np.float64)
    if r.shape != (3,) or v.shape != (3,):
        raise ValueError(f"r_o 与 v_o 形状必须均为 (3,)，实际为 {r.shape} 与 {v.shape}。")

    n = orbit.mean_motion
    n2 = n * n

    a_grav = battin_gravity_diff_accel(r, orbit)
    # 科氏项 -2 omega_o × v_o 与离心项 -omega_o × (omega_o × r_o)
    accel = np.array(
        [
            2.0 * n * float(v[1]) + n2 * float(r[0]) + float(a_grav[0]),
            -2.0 * n * float(v[0]) + n2 * float(r[1]) + float(a_grav[1]),
            float(a_grav[2]),
        ],
        dtype=np.float64,
    )

    if force_o_over_m is not None:
        f_ctrl = np.asarray(force_o_over_m, dtype=np.float64)
        if f_ctrl.shape != (3,):
            raise ValueError(f"force_o_over_m 形状必须为 (3,)，实际为 {f_ctrl.shape}。")
        accel = accel + f_ctrl

    if disturbance_accel_o is not None:
        f_dist = np.asarray(disturbance_accel_o, dtype=np.float64)
        if f_dist.shape != (3,):
            raise ValueError(f"disturbance_accel_o 形状必须为 (3,)，实际为 {f_dist.shape}。")
        accel = accel + f_dist

    return accel


def cw_natural_accel(r_o: Vec3, v_o: Vec3, n: float) -> Vec3:
    """计算精确 Clohessy-Wiltshire（C-W）线性自然相对加速度 [m/s^2]。

    C-W 方程（LVLH R-V-H 系）：
        x_ddot =  3 n^2 x + 2 n y_dot
        y_ddot = -2 n x_dot
        z_ddot = -n^2 z

    Args:
        r_o: LVLH 相对位置 `[x, y, z]` [m]。
        v_o: LVLH 相对速度 `[vx, vy, vz]` [m/s]。
        n: 参考圆轨道平均角速度 [rad/s]。

    Returns:
        C-W 线性自然相对加速度矢量 [m/s^2]。
    """
    r = np.asarray(r_o, dtype=np.float64)
    v = np.asarray(v_o, dtype=np.float64)
    if r.shape != (3,) or v.shape != (3,):
        raise ValueError(f"r_o 与 v_o 形状必须均为 (3,)，实际为 {r.shape} 与 {v.shape}。")

    n_val = float(n)
    n2 = n_val * n_val
    return np.array(
        [
            3.0 * n2 * float(r[0]) + 2.0 * n_val * float(v[1]),
            -2.0 * n_val * float(v[0]),
            -n2 * float(r[2]),
        ],
        dtype=np.float64,
    )
