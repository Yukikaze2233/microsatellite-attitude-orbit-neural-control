"""不可变六自由度核心领域模型与全系统唯一姿轨跟踪误差真源。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from microsat_ipac.core.config import ActuatorLimits
from microsat_ipac.core.quaternion import quat_error, quat_normalize, quat_to_dcm
from microsat_ipac.core.types import Quat4, Vec3, Vec6, Vec13

_DEFAULT_BORESIGHT_B: Vec3 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_DEFAULT_BORESIGHT_B.setflags(write=False)


def _frozen_vec(arr: ArrayLike, expected_len: int, name: str) -> Vec3:
    out = np.array(arr, dtype=np.float64, copy=True)
    if out.shape != (expected_len,):
        raise ValueError(f"{name} 必须具有形状 ({expected_len},)，实际为 {out.shape}。")
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} 包含 NaN 或 Inf。")
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True)
class State6DOF:
    """微纳卫星六自由度瞬时物理状态（13 维）。

    字段坐标系语义冻结如下：
    - ``r_o``: 追踪星相对目标星位置矢量，在 LVLH 轨道系 ``F_o`` 投影 [m]
    - ``v_o``: 追踪星相对目标星速度矢量，在 LVLH 轨道系 ``F_o`` 投影 [m/s]
    - ``q_ob``: 本体系 ``F_b`` 到 LVLH 轨道系 ``F_o`` 的标量在前单位四元数 ``[q0, q1, q2, q3]``
    - ``omega_b``: 追踪星相对惯性系的角速度 ``omega_bi^b``，在本体系 ``F_b`` 投影 [rad/s]
    """

    r_o: Vec3
    v_o: Vec3
    q_ob: Quat4
    omega_b: Vec3

    def __post_init__(self) -> None:
        object.__setattr__(self, "r_o", _frozen_vec(self.r_o, 3, "State6DOF.r_o"))
        object.__setattr__(self, "v_o", _frozen_vec(self.v_o, 3, "State6DOF.v_o"))
        object.__setattr__(self, "q_ob", _frozen_vec(self.q_ob, 4, "State6DOF.q_ob"))
        object.__setattr__(self, "omega_b", _frozen_vec(self.omega_b, 3, "State6DOF.omega_b"))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, State6DOF):
            return NotImplemented
        return (
            bool(np.array_equal(self.r_o, other.r_o))
            and bool(np.array_equal(self.v_o, other.v_o))
            and bool(np.array_equal(self.q_ob, other.q_ob))
            and bool(np.array_equal(self.omega_b, other.omega_b))
        )

    def to_array(self) -> Vec13:
        """拼接为 13 维连续状态矢量 ``[r_o(3), v_o(3), q_ob(4), omega_b(3)]``。"""
        return np.concatenate((self.r_o, self.v_o, self.q_ob, self.omega_b))

    @classmethod
    def from_array(cls, y: ArrayLike) -> State6DOF:
        """由 13 维状态矢量还原不可变 ``State6DOF``，并自动单位化四元数。"""
        arr = np.asarray(y, dtype=np.float64)
        if arr.shape != (13,):
            raise ValueError(f"状态矢量 y 必须具有形状 (13,)，实际为 {arr.shape}。")
        return cls(
            r_o=arr[0:3].copy(),
            v_o=arr[3:6].copy(),
            q_ob=quat_normalize(arr[6:10]),
            omega_b=arr[10:13].copy(),
        )


@dataclass(frozen=True, slots=True)
class ReferencePose:
    """制导层输出的期望六自由度参考位姿、速度、加速度及期望惯性角速度/角加速度。

    约定：
    - ``r_d, v_d, a_d``: 期望相对位置/速度/加速度，在 LVLH 轨道系 ``F_o`` 投影
    - ``q_d``: 期望本体系 ``F_d`` 到 LVLH 轨道系 ``F_o`` 的单位四元数
    - ``omega_d``: 期望本体系相对惯性系的角速度 ``omega_di^d``，在 ``F_d`` 投影 [rad/s]
    - ``alpha_d``: 期望惯性角加速度 ``d(omega_di^d)/dt``，在 ``F_d`` 投影 [rad/s^2]
    """

    r_d: Vec3
    v_d: Vec3
    a_d: Vec3
    q_d: Quat4
    omega_d: Vec3
    alpha_d: Vec3

    def __post_init__(self) -> None:
        object.__setattr__(self, "r_d", _frozen_vec(self.r_d, 3, "ReferencePose.r_d"))
        object.__setattr__(self, "v_d", _frozen_vec(self.v_d, 3, "ReferencePose.v_d"))
        object.__setattr__(self, "a_d", _frozen_vec(self.a_d, 3, "ReferencePose.a_d"))
        object.__setattr__(self, "q_d", _frozen_vec(self.q_d, 4, "ReferencePose.q_d"))
        object.__setattr__(self, "omega_d", _frozen_vec(self.omega_d, 3, "ReferencePose.omega_d"))
        object.__setattr__(self, "alpha_d", _frozen_vec(self.alpha_d, 3, "ReferencePose.alpha_d"))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReferencePose):
            return NotImplemented
        return (
            bool(np.array_equal(self.r_d, other.r_d))
            and bool(np.array_equal(self.v_d, other.v_d))
            and bool(np.array_equal(self.a_d, other.a_d))
            and bool(np.array_equal(self.q_d, other.q_d))
            and bool(np.array_equal(self.omega_d, other.omega_d))
            and bool(np.array_equal(self.alpha_d, other.alpha_d))
        )


@dataclass(frozen=True, slots=True)
class TrackingError:
    """全系统唯一误差真源：供 PD / SMC / MPC / StateNormalizer / CompositeReward / Metrics 共用。"""

    e_r: Vec3
    e_v: Vec3
    q_e: Quat4
    omega_e: Vec3
    u_los_b: Vec3
    pointing_err_rad: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "e_r", _frozen_vec(self.e_r, 3, "TrackingError.e_r"))
        object.__setattr__(self, "e_v", _frozen_vec(self.e_v, 3, "TrackingError.e_v"))
        object.__setattr__(self, "q_e", _frozen_vec(self.q_e, 4, "TrackingError.q_e"))
        object.__setattr__(self, "omega_e", _frozen_vec(self.omega_e, 3, "TrackingError.omega_e"))
        object.__setattr__(self, "u_los_b", _frozen_vec(self.u_los_b, 3, "TrackingError.u_los_b"))
        err_val = float(self.pointing_err_rad)
        if not math.isfinite(err_val):
            raise ValueError(f"TrackingError.pointing_err_rad 必须为有限实数，实际为 {err_val}。")
        object.__setattr__(self, "pointing_err_rad", err_val)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrackingError):
            return NotImplemented
        return (
            bool(np.array_equal(self.e_r, other.e_r))
            and bool(np.array_equal(self.e_v, other.e_v))
            and bool(np.array_equal(self.q_e, other.q_e))
            and bool(np.array_equal(self.omega_e, other.omega_e))
            and bool(np.array_equal(self.u_los_b, other.u_los_b))
            and self.pointing_err_rad == other.pointing_err_rad
        )


@dataclass(frozen=True, slots=True)
class ControlCommand:
    """六自由度执行器控制指令（本体系三轴推力 [N] 与三轴飞轮力矩 [N·m] + 硬饱和标志位）。"""

    force_b: Vec3
    torque_b: Vec3
    force_saturated: bool = False
    torque_saturated: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "force_b", _frozen_vec(self.force_b, 3, "ControlCommand.force_b"))
        object.__setattr__(
            self, "torque_b", _frozen_vec(self.torque_b, 3, "ControlCommand.torque_b")
        )
        object.__setattr__(self, "force_saturated", bool(self.force_saturated))
        object.__setattr__(self, "torque_saturated", bool(self.torque_saturated))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ControlCommand):
            return NotImplemented
        return (
            bool(np.array_equal(self.force_b, other.force_b))
            and bool(np.array_equal(self.torque_b, other.torque_b))
            and self.force_saturated == other.force_saturated
            and self.torque_saturated == other.torque_saturated
        )

    def to_vec6(self) -> Vec6:
        """返回 6 维控制指令矢量 ``[Fx, Fy, Fz, taux, tauy, tauz]``。"""
        return np.concatenate((self.force_b, self.torque_b))

    def clip(self, limits: ActuatorLimits) -> ControlCommand:
        """按执行器对称硬饱和上限裁剪推力与力矩，并保留/置位饱和标志位。"""
        f_clipped = np.clip(self.force_b, -limits.force_max_n, limits.force_max_n)
        t_clipped = np.clip(self.torque_b, -limits.torque_max_nm, limits.torque_max_nm)
        f_sat = bool(self.force_saturated or np.any(np.abs(self.force_b) > limits.force_max_n))
        t_sat = bool(self.torque_saturated or np.any(np.abs(self.torque_b) > limits.torque_max_nm))
        return ControlCommand(
            force_b=f_clipped,
            torque_b=t_clipped,
            force_saturated=f_sat,
            torque_saturated=t_sat,
        )

    @classmethod
    def from_vec6(cls, u: ArrayLike, limits: ActuatorLimits | None = None) -> ControlCommand:
        """由 6 维矢量构造 ``ControlCommand``，可选同步执行硬饱和限幅。"""
        arr = np.asarray(u, dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"控制矢量 u 必须具有形状 (6,)，实际为 {arr.shape}。")
        cmd = cls(force_b=arr[0:3], torque_b=arr[3:6])
        return cmd.clip(limits) if limits is not None else cmd

    @classmethod
    def zero(cls) -> ControlCommand:
        """构造零推力、零力矩控制指令。"""
        zeros = np.zeros(3, dtype=np.float64)
        return cls(force_b=zeros, torque_b=zeros)


@dataclass(frozen=True, slots=True)
class DisturbanceOutput:
    """空间环境外扰与摄动输出（轨道系相对加速度 [m/s^2] + 本体系外扰力矩 [N·m]）。"""

    force_accel_o: Vec3
    torque_b: Vec3

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "force_accel_o",
            _frozen_vec(self.force_accel_o, 3, "DisturbanceOutput.force_accel_o"),
        )
        object.__setattr__(
            self, "torque_b", _frozen_vec(self.torque_b, 3, "DisturbanceOutput.torque_b")
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DisturbanceOutput):
            return NotImplemented
        return bool(np.array_equal(self.force_accel_o, other.force_accel_o)) and bool(
            np.array_equal(self.torque_b, other.torque_b)
        )

    def __add__(self, other: DisturbanceOutput) -> DisturbanceOutput:
        if not isinstance(other, DisturbanceOutput):
            return NotImplemented
        return DisturbanceOutput(
            force_accel_o=self.force_accel_o + other.force_accel_o,
            torque_b=self.torque_b + other.torque_b,
        )

    @classmethod
    def zero(cls) -> DisturbanceOutput:
        """构造零摄动加速度与零外扰力矩输出。"""
        zeros = np.zeros(3, dtype=np.float64)
        return cls(force_accel_o=zeros, torque_b=zeros)


def compute_tracking_error(
    state: State6DOF,
    ref: ReferencePose,
    boresight_b: ArrayLike | None = None,
) -> TrackingError:
    """全系统唯一姿轨耦合跟踪误差真源。

    严格执行跨坐标系旋转对齐与防退绕规范：
    - ``e_r = r_o - r_d``，``e_v = v_o - v_d``；
    - ``q_e = q_d^{-1} ⊗ q_ob``（强制 ``q_e[0] >= 0`` 最短路径）；
    - ``omega_e = omega_b - C_ob(q_e).T @ omega_d``（消除本体系与期望系混用）；
    - ``u_los_b = C_ob(q_ob).T @ (-r_o / ||r_o||)``；
    - 载荷光轴指向角误差采用 ``atan2(||b x u_los_b||, b . u_los_b)`` 保持小角 1e-16 精度。
    """
    e_r = state.r_o - ref.r_d
    e_v = state.v_o - ref.v_d
    q_e = quat_error(ref.q_d, state.q_ob)
    c_e = quat_to_dcm(q_e)
    omega_e = state.omega_b - c_e.T @ ref.omega_d

    r_norm = float(np.linalg.norm(state.r_o))
    if r_norm > 1e-9:
        u_los_o = -state.r_o / r_norm
    else:
        u_los_o = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_los_b = quat_to_dcm(state.q_ob).T @ u_los_o

    if boresight_b is None:
        b_unit = _DEFAULT_BORESIGHT_B
    else:
        b_arr = np.asarray(boresight_b, dtype=np.float64)
        if b_arr.shape != (3,) or not bool(np.all(np.isfinite(b_arr))):
            raise ValueError("boresight_b 必须为有限的 3 维矢量。")
        b_norm = float(np.linalg.norm(b_arr))
        if b_norm <= 1e-12:
            raise ValueError("boresight_b 模长不能为零。")
        b_unit = b_arr / b_norm

    cross_norm = float(np.linalg.norm(np.cross(b_unit, u_los_b)))
    dot_val = float(np.dot(b_unit, u_los_b))
    pointing_err_rad = math.atan2(cross_norm, dot_val)

    return TrackingError(
        e_r=e_r,
        e_v=e_v,
        q_e=q_e,
        omega_e=omega_e,
        u_los_b=u_los_b,
        pointing_err_rad=pointing_err_rad,
    )


__all__ = [
    "ControlCommand",
    "DisturbanceOutput",
    "ReferencePose",
    "State6DOF",
    "TrackingError",
    "compute_tracking_error",
]
