"""式 (3) 解析 TRIAD 目标视线（LOS）指向解算器：零数值差分计算 C_od、q_d、omega_d 与 alpha_d。

物理与坐标系严格约定：
- 主指向轴：光学载荷视轴（默认 ``+x_b = [1, 0, 0]^T``）对准目标视线 ``t1 = -r_o / ||r_o||``；
- 辅助参考轴：轨道法向 ``h_o = [0, 0, 1]^T``，当 ``||h_o x t1|| < collinear_tol`` 时
  确定性回退至正交备用轴（默认 ``[1, 0, 0]^T``），杜绝极点除零奇异；
- 右手 TRIAD 基底：``t2 = (a_aux x t1) / ||a_aux x t1||``，``t3 = t1 x t2``，
  ``C_od = [t1, t2, t3] @ R_mount``（满足 ``v_o = C_od @ v_d`` 且 ``C_od @ boresight_b == t1``）；
- 期望角速度 ``omega_d`` 定义为期望本体系相对惯性系的角速度在期望本体系投影 ``omega_di^d``：
  ``omega_do^d = vee(C_od.T @ C_od_dot)``，``omega_d = omega_do^d + C_od.T @ omega_o``，
  严格满足 ``q_d_dot = 0.5 * Xi(q_d) @ (omega_d - C_od.T @ omega_o)``；
- 期望角加速度 ``alpha_d`` 定义为 ``d(omega_di^d)/dt``：
  ``alpha_d = vee(C_od_dot.T @ C_od_dot + C_od.T @ C_od_ddot) + C_od_dot.T @ omega_o``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from microsat_ipac.core.config import OrbitConfig
from microsat_ipac.core.quaternion import axis_angle_to_quat, dcm_to_quat, quat_to_dcm, vee
from microsat_ipac.core.types import Mat3, Quat4, Vec3


def _unit_vec3(v: ArrayLike, name: str) -> Vec3:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} 必须为有限的 3 维矢量。")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError(f"{name} 模长不能为零。")
    out: Vec3 = (arr / norm).astype(np.float64, copy=False)
    out.setflags(write=False)
    return out


def _as_vec3(v: ArrayLike, name: str) -> Vec3:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} 必须为有限的 3 维矢量。")
    return arr


def _unit_vector_derivatives(
    w: Vec3,
    w_dot: Vec3,
    w_ddot: Vec3,
) -> tuple[Vec3, Vec3, Vec3]:
    """解析计算单位矢量 ``u = w / ||w||`` 及其一阶、二阶时间导数 ``(u, u_dot, u_ddot)``。"""
    s = float(np.linalg.norm(w))
    if s <= 1e-12:
        raise ValueError(f"矢量模长过小 ({s:.3e})，无法计算单位化导数。")
    inv_s = 1.0 / s
    u = w * inv_s
    s_dot = float(np.dot(u, w_dot))
    u_dot = (w_dot - s_dot * u) * inv_s
    s_ddot = float(np.dot(u_dot, w_dot) + np.dot(u, w_ddot))
    u_ddot = (w_ddot - s_ddot * u - 2.0 * s_dot * u_dot) * inv_s
    return u, u_dot, u_ddot


def _build_boresight_mount_dcm(boresight_b: Vec3) -> Mat3:
    """构造常值安装矩阵 ``R_mount in SO(3)``，使 ``R_mount @ boresight_b == [1, 0, 0]^T``。"""
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    dot_val = float(np.dot(boresight_b, e1))
    if dot_val > 1.0 - 1e-12:
        out = np.eye(3, dtype=np.float64)
        out.setflags(write=False)
        return out
    if dot_val < -1.0 + 1e-12:
        out = np.diag([-1.0, -1.0, 1.0]).astype(np.float64)
        out.setflags(write=False)
        return out
    axis = np.cross(boresight_b, e1)
    angle = math.atan2(float(np.linalg.norm(axis)), dot_val)
    rm = quat_to_dcm(axis_angle_to_quat(axis, angle))
    rm.setflags(write=False)
    return rm


def _choose_orthogonal_fallback(aux_unit: Vec3) -> Vec3:
    """为任意主辅助轴构造确定性正交备用轴（对默认 ``[0, 0, 1]`` 返回 ``[1, 0, 0]``）。"""
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(aux_unit, e1))) < 0.9:
        cand = e1 - float(np.dot(e1, aux_unit)) * aux_unit
        return _unit_vec3(cand, "fallback_axis_o")
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cand = e2 - float(np.dot(e2, aux_unit)) * aux_unit
    return _unit_vec3(cand, "fallback_axis_o")


@dataclass(frozen=True, slots=True)
class PointingSolution:
    """TRIAD 解析指向解算结果。"""

    c_od: Mat3
    q_d: Quat4
    omega_d: Vec3
    alpha_d: Vec3
    used_fallback: bool = False

    def __post_init__(self) -> None:
        c_copy = np.array(self.c_od, dtype=np.float64, copy=True)
        q_copy = np.array(self.q_d, dtype=np.float64, copy=True)
        w_copy = np.array(self.omega_d, dtype=np.float64, copy=True)
        a_copy = np.array(self.alpha_d, dtype=np.float64, copy=True)
        c_copy.setflags(write=False)
        q_copy.setflags(write=False)
        w_copy.setflags(write=False)
        a_copy.setflags(write=False)
        object.__setattr__(self, "c_od", c_copy)
        object.__setattr__(self, "q_d", q_copy)
        object.__setattr__(self, "omega_d", w_copy)
        object.__setattr__(self, "alpha_d", a_copy)
        object.__setattr__(self, "used_fallback", bool(self.used_fallback))


class TriadLOSPointing:
    """式 (3) 解析 TRIAD 实时目标视线指向解算器。"""

    __slots__ = (
        "_aux_axis_o",
        "_boresight_b",
        "_collinear_tol",
        "_fallback_axis_o",
        "_omega_o",
        "_r_mount",
        "mean_motion",
    )

    def __init__(
        self,
        mean_motion: float | None = None,
        boresight_b: ArrayLike = (1.0, 0.0, 0.0),
        auxiliary_axis_o: ArrayLike = (0.0, 0.0, 1.0),
        fallback_axis_o: ArrayLike | None = None,
        collinear_tol: float = 1e-6,
    ) -> None:
        n_val = OrbitConfig().mean_motion if mean_motion is None else float(mean_motion)
        if not math.isfinite(n_val) or n_val < 0.0:
            raise ValueError(f"mean_motion 必须为非负有限实数，实际为 {n_val}。")
        if not math.isfinite(collinear_tol) or collinear_tol <= 0.0 or collinear_tol >= 0.5:
            raise ValueError(f"collinear_tol 必须位于 (0, 0.5)，实际为 {collinear_tol}。")

        self.mean_motion: float = n_val
        self._omega_o: Vec3 = np.array([0.0, 0.0, n_val], dtype=np.float64)
        self._omega_o.setflags(write=False)
        self._boresight_b: Vec3 = _unit_vec3(boresight_b, "boresight_b")
        self._r_mount: Mat3 = _build_boresight_mount_dcm(self._boresight_b)
        self._aux_axis_o: Vec3 = _unit_vec3(auxiliary_axis_o, "auxiliary_axis_o")

        if fallback_axis_o is None:
            self._fallback_axis_o: Vec3 = _choose_orthogonal_fallback(self._aux_axis_o)
        else:
            fb = _unit_vec3(fallback_axis_o, "fallback_axis_o")
            if float(np.linalg.norm(np.cross(self._aux_axis_o, fb))) < 0.1:
                raise ValueError("fallback_axis_o 不能与 auxiliary_axis_o 近共线。")
            self._fallback_axis_o = fb

        self._collinear_tol: float = float(collinear_tol)

    @property
    def boresight_b(self) -> Vec3:
        """光学有效载荷视轴在本体系中的单位方向矢量。"""
        return self._boresight_b

    @property
    def auxiliary_axis_o(self) -> Vec3:
        """主辅助参考轴（LVLH 系单位矢量）。"""
        return self._aux_axis_o

    @property
    def fallback_axis_o(self) -> Vec3:
        """共线奇异时的备用辅助轴（LVLH 系单位矢量）。"""
        return self._fallback_axis_o

    @classmethod
    def from_orbit(
        cls,
        orbit: OrbitConfig,
        *,
        boresight_b: ArrayLike = (1.0, 0.0, 0.0),
        auxiliary_axis_o: ArrayLike = (0.0, 0.0, 1.0),
        fallback_axis_o: ArrayLike | None = None,
        collinear_tol: float = 1e-6,
    ) -> TriadLOSPointing:
        """由 ``OrbitConfig`` 构造 TRIAD 指向解算器。"""
        return cls(
            mean_motion=orbit.mean_motion,
            boresight_b=boresight_b,
            auxiliary_axis_o=auxiliary_axis_o,
            fallback_axis_o=fallback_axis_o,
            collinear_tol=collinear_tol,
        )

    def compute(
        self,
        r_o: ArrayLike,
        v_o: ArrayLike | None = None,
        a_o: ArrayLike | None = None,
        *,
        reference_quat: ArrayLike | None = None,
    ) -> PointingSolution:
        """由 LVLH 相对位置、速度、加速度解析解算 ``(C_od, q_d, omega_d, alpha_d)``。"""
        r = _as_vec3(r_o, "r_o")
        v = np.zeros(3, dtype=np.float64) if v_o is None else _as_vec3(v_o, "v_o")
        a = np.zeros(3, dtype=np.float64) if a_o is None else _as_vec3(a_o, "a_o")

        # 1. 目标视线主轴 t1 = -r / ||r|| 及其解析一/二阶导数
        t1, t1_dot, t1_ddot = _unit_vector_derivatives(-r, -v, -a)

        # 2. 检测与主辅助轴共线度，必要时确定性切换正交备用轴
        m_primary = np.cross(self._aux_axis_o, t1)
        if float(np.linalg.norm(m_primary)) >= self._collinear_tol:
            aux = self._aux_axis_o
            m = m_primary
            used_fallback = False
        else:
            aux = self._fallback_axis_o
            m = np.cross(aux, t1)
            used_fallback = True

        # 3. 次轴 t2 = (aux x t1) / ||aux x t1|| 及其解析一/二阶导数
        m_dot = np.cross(aux, t1_dot)
        m_ddot = np.cross(aux, t1_ddot)
        t2, t2_dot, t2_ddot = _unit_vector_derivatives(m, m_dot, m_ddot)

        # 4. 右手第三轴 t3 = t1 x t2 及其解析一/二阶导数
        t3 = np.cross(t1, t2)
        t3_dot = np.cross(t1_dot, t2) + np.cross(t1, t2_dot)
        t3_ddot = (
            np.cross(t1_ddot, t2)
            + 2.0 * np.cross(t1_dot, t2_dot)
            + np.cross(t1, t2_ddot)
        )

        # 5. 组装 C_od、C_od_dot、C_od_ddot（右乘常值载荷安装阵 R_mount）
        c_triad = np.column_stack((t1, t2, t3))
        c_triad_dot = np.column_stack((t1_dot, t2_dot, t3_dot))
        c_triad_ddot = np.column_stack((t1_ddot, t2_ddot, t3_ddot))

        c_od = c_triad @ self._r_mount
        c_od_dot = c_triad_dot @ self._r_mount
        c_od_ddot = c_triad_ddot @ self._r_mount

        # 6. Shepperd 无奇异转四元数
        q_d = dcm_to_quat(c_od, canonical=True, reference=reference_quat)

        # 7. 解析期望惯性角速度 omega_d = omega_do^d + C_od^T @ omega_o
        omega_do_d = vee(c_od.T @ c_od_dot)
        omega_d = omega_do_d + c_od.T @ self._omega_o

        # 8. 解析期望惯性角加速度 alpha_d = d(omega_do^d)/dt + C_od_dot^T @ omega_o
        alpha_do_d = vee(c_od_dot.T @ c_od_dot + c_od.T @ c_od_ddot)
        alpha_d = alpha_do_d + c_od_dot.T @ self._omega_o

        return PointingSolution(
            c_od=c_od,
            q_d=q_d,
            omega_d=omega_d,
            alpha_d=alpha_d,
            used_fallback=used_fallback,
        )


__all__ = [
    "PointingSolution",
    "TriadLOSPointing",
]
