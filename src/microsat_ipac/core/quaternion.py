"""标量在前 Hamilton 单位四元数与 SO(3) 姿态代数纯 NumPy 工具库。

坐标系与旋转约定（与 ARCHITECTURE.md 第 3 节严格一致）：
- 四元数统一采用标量在前 Hamilton 格式 ``q = [q0, q1, q2, q3]``（``q0`` 为标量部，``q_v = [q1, q2, q3]`` 为矢量部）。
- ``q_ob`` 表示由卫星本体系 ``F_b`` 到目标 LVLH 轨道系 ``F_o`` 的姿态旋转：
  ``v_o = C_ob(q_ob) @ v_b``，``v_b = C_ob(q_ob).T @ v_o``。
- 旋转矩阵公式：``C_ob(q) = (q0^2 - ||q_v||^2) I_3 + 2 q_v q_v^T + 2 q0 [q_v]_x``，
  满足严格同态 ``C_ob(p ⊗ q) = C_ob(p) @ C_ob(q)``。
- 运动学关系：``q_dot_ob = 0.5 * Xi(q_ob) @ omega_bo_b``，其中
  ``omega_bo_b = omega_bi_b - C_ob.T @ omega_o``。
- 姿态误差：``q_e = q_d^{-1} ⊗ q_ob`` 且强制 ``q_e[0] >= 0``（最短路径防退绕），
  对应 ``C_e = C_ob(q_e) = C_od.T @ C_ob``，从而 ``omega_e = omega_b - C_e.T @ omega_d``。
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from microsat_ipac.core.types import Mat3, Mat4x3, Quat4, Vec3

_NORM_EPS: float = 1e-15


def _as_vec3(v: ArrayLike, name: str = "vector") -> Vec3:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} 必须具有形状 (3,)，实际为 {arr.shape}。")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} 包含 NaN 或 Inf。")
    return arr


def _as_quat4(q: ArrayLike, name: str = "quaternion") -> Quat4:
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"{name} 必须具有形状 (4,)，实际为 {arr.shape}。")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} 包含 NaN 或 Inf。")
    return arr


def _canonicalize_sign(q: Quat4) -> Quat4:
    """将单位四元数规范化至唯一半球（优先保证 q0 >= 0，q0 == 0 时保证首个非零元为正）。"""
    if float(q[0]) < -_NORM_EPS:
        return -q
    if abs(float(q[0])) <= _NORM_EPS:
        for idx in range(1, 4):
            val = float(q[idx])
            if val < -_NORM_EPS:
                return -q
            if val > _NORM_EPS:
                break
        out = q.copy()
        out[0] = 0.0
        return out
    return q


def skew(v: ArrayLike) -> Mat3:
    """构造三维矢量对应的反对称叉乘矩阵 ``[v]_x``，满足 ``skew(v) @ u == np.cross(v, u)``。"""
    vec = _as_vec3(v, "v")
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def vee(mat: ArrayLike) -> Vec3:
    """从 3×3 反对称矩阵提取三维轴矢量（取反对称部分以消除微小对称数值残差）。"""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"mat 必须具有形状 (3, 3)，实际为 {arr.shape}。")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("mat 包含 NaN 或 Inf。")
    return np.array(
        [
            0.5 * (float(arr[2, 1]) - float(arr[1, 2])),
            0.5 * (float(arr[0, 2]) - float(arr[2, 0])),
            0.5 * (float(arr[1, 0]) - float(arr[0, 1])),
        ],
        dtype=np.float64,
    )


def quat_normalize(q: ArrayLike, *, canonical: bool = False) -> Quat4:
    """归一化四元数为单位四元数；默认保持符号连续，``canonical=True`` 时强制 ``q0 >= 0``。"""
    arr = _as_quat4(q, "q")
    norm = float(np.linalg.norm(arr))
    if norm <= _NORM_EPS:
        raise ValueError(f"四元数模长过小 ({norm:.3e})，无法归一化。")
    unit: Quat4 = (arr / norm).astype(np.float64, copy=False)
    return _canonicalize_sign(unit) if canonical else unit


def quat_align_hemisphere(q: ArrayLike, reference: ArrayLike) -> Quat4:
    """使四元数与参考四元数位于同一半球（``dot(q, reference) >= 0``），消除双覆盖跳变。"""
    q_unit = quat_normalize(q)
    ref_arr = _as_quat4(reference, "reference")
    if float(np.dot(q_unit, ref_arr)) < 0.0:
        return -q_unit
    return q_unit


def quat_conj(q: ArrayLike) -> Quat4:
    """计算四元数共轭 ``q^* = [q0, -q1, -q2, -q3]``。"""
    arr = _as_quat4(q, "q")
    return np.array(
        [float(arr[0]), -float(arr[1]), -float(arr[2]), -float(arr[3])],
        dtype=np.float64,
    )


def quat_inv(q: ArrayLike) -> Quat4:
    """计算四元数逆 ``q^{-1} = q^* / ||q||^2``（对单位四元数与共轭恒等）。"""
    arr = _as_quat4(q, "q")
    norm_sq = float(np.dot(arr, arr))
    if norm_sq <= _NORM_EPS**2:
        raise ValueError("零四元数不可求逆。")
    return quat_conj(arr) / norm_sq


def quat_mul(p: ArrayLike, q: ArrayLike) -> Quat4:
    """计算标量在前 Hamilton 四元数乘法 ``p ⊗ q``，满足 ``C_ob(p ⊗ q) == C_ob(p) @ C_ob(q)``。"""
    pa = _as_quat4(p, "p")
    qa = _as_quat4(q, "q")
    p0, p1, p2, p3 = float(pa[0]), float(pa[1]), float(pa[2]), float(pa[3])
    q0, q1, q2, q3 = float(qa[0]), float(qa[1]), float(qa[2]), float(qa[3])
    return np.array(
        [
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
            p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
            p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
        ],
        dtype=np.float64,
    )


def quat_to_dcm(q: ArrayLike) -> Mat3:
    """将单位四元数 ``q_ob`` 映射为本体系到轨道系方向余弦矩阵 ``C_ob``（``v_o = C_ob @ v_b``）。"""
    qn = quat_normalize(q)
    q0, q1, q2, q3 = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    q00 = q0 * q0
    q11 = q1 * q1
    q22 = q2 * q2
    q33 = q3 * q3
    q12 = q1 * q2
    q13 = q1 * q3
    q23 = q2 * q3
    q01 = q0 * q1
    q02 = q0 * q2
    q03 = q0 * q3
    return np.array(
        [
            [q00 + q11 - q22 - q33, 2.0 * (q12 - q03), 2.0 * (q13 + q02)],
            [2.0 * (q12 + q03), q00 - q11 + q22 - q33, 2.0 * (q23 - q01)],
            [2.0 * (q13 - q02), 2.0 * (q23 + q01), q00 - q11 - q22 + q33],
        ],
        dtype=np.float64,
    )


def dcm_to_quat(
    dcm: ArrayLike,
    *,
    canonical: bool = True,
    reference: ArrayLike | None = None,
) -> Quat4:
    """使用无奇异 Shepperd 四分支法将方向余弦矩阵 ``C_ob`` 转换为标量在前单位四元数 ``q_ob``。"""
    c = np.asarray(dcm, dtype=np.float64)
    if c.shape != (3, 3):
        raise ValueError(f"dcm 必须具有形状 (3, 3)，实际为 {c.shape}。")
    if not bool(np.all(np.isfinite(c))):
        raise ValueError("dcm 包含 NaN 或 Inf。")

    c00, c01, c02 = float(c[0, 0]), float(c[0, 1]), float(c[0, 2])
    c10, c11, c12 = float(c[1, 0]), float(c[1, 1]), float(c[1, 2])
    c20, c21, c22 = float(c[2, 0]), float(c[2, 1]), float(c[2, 2])
    trace = c00 + c11 + c22

    # Shepperd 四分支选取最大对角/迹组合以保证被开方项 >= 1.0，彻底避免小除数奇异
    candidates = (trace, c00, c11, c22)
    branch = int(np.argmax(candidates))

    match branch:
        case 0:
            s = 2.0 * math.sqrt(max(1.0 + trace, 0.0))
            raw = np.array(
                [0.25 * s, (c21 - c12) / s, (c02 - c20) / s, (c10 - c01) / s],
                dtype=np.float64,
            )
        case 1:
            s = 2.0 * math.sqrt(max(1.0 + c00 - c11 - c22, 0.0))
            raw = np.array(
                [(c21 - c12) / s, 0.25 * s, (c01 + c10) / s, (c02 + c20) / s],
                dtype=np.float64,
            )
        case 2:
            s = 2.0 * math.sqrt(max(1.0 + c11 - c00 - c22, 0.0))
            raw = np.array(
                [(c02 - c20) / s, (c01 + c10) / s, 0.25 * s, (c12 + c21) / s],
                dtype=np.float64,
            )
        case _:
            s = 2.0 * math.sqrt(max(1.0 + c22 - c00 - c11, 0.0))
            raw = np.array(
                [(c10 - c01) / s, (c02 + c20) / s, (c12 + c21) / s, 0.25 * s],
                dtype=np.float64,
            )

    q_unit = quat_normalize(raw, canonical=False)
    if reference is not None:
        return quat_align_hemisphere(q_unit, reference)
    return _canonicalize_sign(q_unit) if canonical else q_unit


def quat_xi_matrix(q: ArrayLike) -> Mat4x3:
    """构造 4×3 四元数运动学映射矩阵 ``Xi(q)``，满足 ``q_dot = 0.5 * Xi(q) @ omega_bo_b``。"""
    arr = _as_quat4(q, "q")
    q0, q1, q2, q3 = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    return np.array(
        [
            [-q1, -q2, -q3],
            [q0, -q3, q2],
            [q3, q0, -q1],
            [-q2, q1, q0],
        ],
        dtype=np.float64,
    )


def quat_error(q_d: ArrayLike, q_ob: ArrayLike) -> Quat4:
    """计算最短路径姿态误差四元数 ``q_e = q_d^{-1} ⊗ q_ob``，强制 ``q_e[0] >= 0`` 防退绕。"""
    qd_unit = quat_normalize(q_d)
    qob_unit = quat_normalize(q_ob)
    q_e = quat_normalize(quat_mul(quat_conj(qd_unit), qob_unit), canonical=False)
    if float(q_e[0]) < 0.0:
        q_e = -q_e
    return q_e


def quat_angle_error(q_d: ArrayLike, q_ob: ArrayLike) -> float:
    """计算 ``q_d`` 与 ``q_ob`` 之间的最短旋转角误差 ``phi_e in [0, pi]`` [rad]。"""
    q_e = quat_error(q_d, q_ob)
    vec_norm = float(np.linalg.norm(q_e[1:4]))
    scalar = max(float(q_e[0]), 0.0)
    return 2.0 * math.atan2(vec_norm, scalar)


def axis_angle_to_quat(axis: ArrayLike, angle_rad: float, *, canonical: bool = False) -> Quat4:
    """由旋转轴矢量与右手法则旋转角 [rad] 构造单位四元数。"""
    if not math.isfinite(angle_rad):
        raise ValueError(f"旋转角必须为有限实数，实际为 {angle_rad}。")
    vec = _as_vec3(axis, "axis")
    if abs(angle_rad) <= _NORM_EPS:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm <= _NORM_EPS:
        raise ValueError("非零旋转角对应的旋转轴模长不能为零。")
    unit_axis = vec / norm
    half = 0.5 * angle_rad
    sin_half = math.sin(half)
    q = np.array(
        [
            math.cos(half),
            sin_half * float(unit_axis[0]),
            sin_half * float(unit_axis[1]),
            sin_half * float(unit_axis[2]),
        ],
        dtype=np.float64,
    )
    return quat_normalize(q, canonical=canonical)


def euler_zyx_to_quat(
    roll_rad: float,
    pitch_rad: float,
    yaw_rad: float,
    *,
    canonical: bool = True,
) -> Quat4:
    """由 Z-Y-X 内旋欧拉角（yaw-pitch-roll，单位 rad）构造单位四元数 ``q_ob``。"""
    for val, label in ((roll_rad, "roll_rad"), (pitch_rad, "pitch_rad"), (yaw_rad, "yaw_rad")):
        if not math.isfinite(val):
            raise ValueError(f"{label} 必须为有限实数，实际为 {val}。")
    cr, sr = math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad)
    cp, sp = math.cos(0.5 * pitch_rad), math.sin(0.5 * pitch_rad)
    cy, sy = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)
    q = np.array(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ],
        dtype=np.float64,
    )
    return quat_normalize(q, canonical=canonical)


def quat_rotate_vec(q_ob: ArrayLike, v_b: ArrayLike) -> Vec3:
    """将本体系矢量 ``v_b`` 经 ``C_ob(q_ob)`` 旋转至轨道系 ``v_o``。"""
    return quat_to_dcm(q_ob) @ _as_vec3(v_b, "v_b")


def quat_rotate_vec_inv(q_ob: ArrayLike, v_o: ArrayLike) -> Vec3:
    """将轨道系矢量 ``v_o`` 经 ``C_ob(q_ob).T`` 旋转至本体系 ``v_b``。"""
    return quat_to_dcm(q_ob).T @ _as_vec3(v_o, "v_o")


__all__ = [
    "axis_angle_to_quat",
    "dcm_to_quat",
    "euler_zyx_to_quat",
    "quat_align_hemisphere",
    "quat_angle_error",
    "quat_conj",
    "quat_error",
    "quat_inv",
    "quat_mul",
    "quat_normalize",
    "quat_rotate_vec",
    "quat_rotate_vec_inv",
    "quat_to_dcm",
    "quat_xi_matrix",
    "skew",
    "vee",
]
