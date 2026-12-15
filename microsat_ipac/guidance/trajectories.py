"""Layer 1B 相对轨道参考轨迹库：悬停、50 m×100 m 2:1 解析 C-W 椭圆、空间圆与目标机动轨迹。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from microsat_ipac.core.config import OrbitConfig
from microsat_ipac.core.types import Vec3


def _frozen_vec3(v: ArrayLike, name: str) -> Vec3:
    arr = np.array(v, dtype=np.float64, copy=True)
    if arr.shape != (3,):
        raise ValueError(f"{name} 必须具有形状 (3,)，实际为 {arr.shape}。")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} 包含 NaN 或 Inf。")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class TrajectorySample:
    """参考相对轨道在时刻 ``t`` 的位置、速度、加速度与加加速度（jerk）解析采样。"""

    r_d: Vec3
    v_d: Vec3
    a_d: Vec3
    j_d: Vec3

    def __post_init__(self) -> None:
        object.__setattr__(self, "r_d", _frozen_vec3(self.r_d, "TrajectorySample.r_d"))
        object.__setattr__(self, "v_d", _frozen_vec3(self.v_d, "TrajectorySample.v_d"))
        object.__setattr__(self, "a_d", _frozen_vec3(self.a_d, "TrajectorySample.a_d"))
        object.__setattr__(self, "j_d", _frozen_vec3(self.j_d, "TrajectorySample.j_d"))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrajectorySample):
            return NotImplemented
        return (
            bool(np.array_equal(self.r_d, other.r_d))
            and bool(np.array_equal(self.v_d, other.v_d))
            and bool(np.array_equal(self.a_d, other.a_d))
            and bool(np.array_equal(self.j_d, other.j_d))
        )


@runtime_checkable
class OrbitalTrajectory(Protocol):
    """相对轨道参考轨迹协议：给定仿真时刻 ``t`` [s]，返回解析运动学采样。"""

    def evaluate(self, t: float) -> TrajectorySample: ...


class StationKeepingTrajectory:
    """LVLH 轨道系定点悬停参考轨迹（位置恒定，各阶导数恒为零）。"""

    __slots__ = ("_position_o", "_zero")

    def __init__(self, position_o_m: ArrayLike = (-50.0, 0.0, 0.0)) -> None:
        self._position_o: Vec3 = _frozen_vec3(position_o_m, "position_o_m")
        zero = np.zeros(3, dtype=np.float64)
        zero.setflags(write=False)
        self._zero: Vec3 = zero

    @property
    def position_o_m(self) -> Vec3:
        """定点悬停目标位置矢量 [m]。"""
        return self._position_o

    def evaluate(self, t: float) -> TrajectorySample:
        """返回时刻 ``t`` 的定点悬停参考采样。"""
        if not math.isfinite(t):
            raise ValueError(f"时刻 t 必须为有限实数，实际为 {t}。")
        return TrajectorySample(
            r_d=self._position_o,
            v_d=self._zero,
            a_d=self._zero,
            j_d=self._zero,
        )


class CWEllipseTrajectory:
    """50 m × 100 m 2:1 解析自然 Clohessy-Wiltshire 闭合绕飞椭圆轨迹。

    在 R-V-H 右手 LVLH 坐标系下（``omega_o = [0, 0, n]^T``），严格满足无漂移自然 C-W 方程：
    - ``x_d(t) = a * cos(n * t + phi_0)``
    - ``y_d(t) = -2 * a * sin(n * t + phi_0) + y_c``
    - ``z_d(t) = z_m * sin(n * t + psi_0)``
    并精确提供一阶速度 ``v_d``、二阶加速度 ``a_d`` 与三阶加加速度 ``j_d`` 解析导数。
    """

    __slots__ = (
        "mean_motion",
        "out_of_plane_m",
        "phase_rad",
        "semi_minor_m",
        "y_center_m",
        "z_phase_rad",
    )

    def __init__(
        self,
        mean_motion: float | None = None,
        semi_minor_m: float = 50.0,
        out_of_plane_m: float = 0.0,
        phase_rad: float = 0.0,
        z_phase_rad: float = 0.0,
        y_center_m: float = 0.0,
        semi_major_m: float | None = None,
    ) -> None:
        n_val = OrbitConfig().mean_motion if mean_motion is None else float(mean_motion)
        if not math.isfinite(n_val) or n_val <= 0.0:
            raise ValueError(f"mean_motion 必须为有限正数，实际为 {n_val}。")
        a_val = float(semi_minor_m)
        if not math.isfinite(a_val) or a_val <= 0.0:
            raise ValueError(f"semi_minor_m 必须为有限正数，实际为 {a_val}。")
        if semi_major_m is not None:
            b_val = float(semi_major_m)
            if not math.isclose(b_val, 2.0 * a_val, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    f"自然 C-W 绕飞椭圆必须满足 2:1 轴比（semi_major_m == 2 * semi_minor_m），"
                    f"实际收到 semi_minor_m={a_val}, semi_major_m={b_val}。"
                )
        for val, label in (
            (out_of_plane_m, "out_of_plane_m"),
            (phase_rad, "phase_rad"),
            (z_phase_rad, "z_phase_rad"),
            (y_center_m, "y_center_m"),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{label} 必须为有限实数，实际为 {val}。")

        self.mean_motion: float = n_val
        self.semi_minor_m: float = a_val
        self.out_of_plane_m: float = float(out_of_plane_m)
        self.phase_rad: float = float(phase_rad)
        self.z_phase_rad: float = float(z_phase_rad)
        self.y_center_m: float = float(y_center_m)

    @property
    def semi_major_m(self) -> float:
        """沿迹方向半长轴 ``2 * a`` [m]。"""
        return 2.0 * self.semi_minor_m

    @property
    def period_s(self) -> float:
        """绕飞周期 ``2*pi / n`` [s]。"""
        return 2.0 * math.pi / self.mean_motion

    @classmethod
    def from_orbit(
        cls,
        orbit: OrbitConfig,
        *,
        semi_minor_m: float = 50.0,
        out_of_plane_m: float = 0.0,
        phase_rad: float = 0.0,
        z_phase_rad: float = 0.0,
        y_center_m: float = 0.0,
    ) -> CWEllipseTrajectory:
        """由参考轨道配置构造自然 2:1 C-W 绕飞椭圆轨迹。"""
        return cls(
            mean_motion=orbit.mean_motion,
            semi_minor_m=semi_minor_m,
            out_of_plane_m=out_of_plane_m,
            phase_rad=phase_rad,
            z_phase_rad=z_phase_rad,
            y_center_m=y_center_m,
        )

    def evaluate(self, t: float) -> TrajectorySample:
        """解析计算时刻 ``t`` 的位置、速度、加速度与加加速度。"""
        if not math.isfinite(t):
            raise ValueError(f"时刻 t 必须为有限实数，实际为 {t}。")
        n = self.mean_motion
        n2 = n * n
        n3 = n2 * n
        a = self.semi_minor_m
        zm = self.out_of_plane_m

        theta = n * t + self.phase_rad
        ct, st = math.cos(theta), math.sin(theta)
        theta_z = n * t + self.z_phase_rad
        cz, sz = math.cos(theta_z), math.sin(theta_z)

        r_d = np.array([a * ct, -2.0 * a * st + self.y_center_m, zm * sz], dtype=np.float64)
        v_d = np.array([-a * n * st, -2.0 * a * n * ct, zm * n * cz], dtype=np.float64)
        a_d = np.array([-a * n2 * ct, 2.0 * a * n2 * st, -zm * n2 * sz], dtype=np.float64)
        j_d = np.array([a * n3 * st, 2.0 * a * n3 * ct, -zm * n3 * cz], dtype=np.float64)
        return TrajectorySample(r_d=r_d, v_d=v_d, a_d=a_d, j_d=j_d)


class SpaceCircleTrajectory:
    """三维空间圆绕飞轨迹（默认倾角 60° 对应自然 C-W 等距空间圆 GCO；90° 可过极点）。

    轨迹由轨道平面内两个正交单位基矢量 ``(u_hat, w_hat)`` 构造：
    ``r_d(t) = center + R * (cos(omega*t + phi_0) * u_hat + sin(omega*t + phi_0) * w_hat)``，
    全程严格保持 ``||r_d(t) - center|| == R``。
    """

    __slots__ = (
        "_center_o",
        "_u_hat",
        "_w_hat",
        "ascending_node_rad",
        "inclination_rad",
        "omega_rad_s",
        "phase_rad",
        "radius_m",
    )

    def __init__(
        self,
        radius_m: float = 50.0,
        omega_rad_s: float | None = None,
        inclination_rad: float = math.pi / 3.0,
        ascending_node_rad: float = 0.0,
        phase_rad: float = 0.0,
        center_o_m: ArrayLike = (0.0, 0.0, 0.0),
    ) -> None:
        r_val = float(radius_m)
        if not math.isfinite(r_val) or r_val <= 0.0:
            raise ValueError(f"radius_m 必须为有限正数，实际为 {r_val}。")
        w_val = OrbitConfig().mean_motion if omega_rad_s is None else float(omega_rad_s)
        if not math.isfinite(w_val) or w_val <= 0.0:
            raise ValueError(f"omega_rad_s 必须为有限正数，实际为 {w_val}。")
        for val, label in (
            (inclination_rad, "inclination_rad"),
            (ascending_node_rad, "ascending_node_rad"),
            (phase_rad, "phase_rad"),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{label} 必须为有限实数，实际为 {val}。")

        self.radius_m: float = r_val
        self.omega_rad_s: float = w_val
        self.inclination_rad: float = float(inclination_rad)
        self.ascending_node_rad: float = float(ascending_node_rad)
        self.phase_rad: float = float(phase_rad)
        self._center_o: Vec3 = _frozen_vec3(center_o_m, "center_o_m")

        ci, si = math.cos(self.inclination_rad), math.sin(self.inclination_rad)
        co, so = math.cos(self.ascending_node_rad), math.sin(self.ascending_node_rad)
        self._u_hat: Vec3 = _frozen_vec3([ci * co, ci * so, si], "u_hat")
        self._w_hat: Vec3 = _frozen_vec3([so, -co, 0.0], "w_hat")

    @property
    def period_s(self) -> float:
        """空间圆绕飞周期 ``2*pi / omega`` [s]。"""
        return 2.0 * math.pi / self.omega_rad_s

    def evaluate(self, t: float) -> TrajectorySample:
        """解析计算时刻 ``t`` 的空间圆位置、速度、加速度与加加速度。"""
        if not math.isfinite(t):
            raise ValueError(f"时刻 t 必须为有限实数，实际为 {t}。")
        w = self.omega_rad_s
        w2 = w * w
        w3 = w2 * w
        r = self.radius_m
        theta = w * t + self.phase_rad
        ct, st = math.cos(theta), math.sin(theta)

        u = self._u_hat
        wh = self._w_hat
        r_d = self._center_o + r * (ct * u + st * wh)
        v_d = r * w * (-st * u + ct * wh)
        a_d = -r * w2 * (ct * u + st * wh)
        j_d = r * w3 * (st * u - ct * wh)
        return TrajectorySample(r_d=r_d, v_d=v_d, a_d=a_d, j_d=j_d)


class TargetManeuverTrajectory:
    """工况四目标星机动分段加速叠加参考轨迹（支持分段常值加速与 ``C^3`` 升余弦平滑斜坡）。"""

    __slots__ = (
        "_accel_o",
        "base_trajectory",
        "maneuver_duration_s",
        "maneuver_start_s",
        "smooth_ramp_s",
    )

    def __init__(
        self,
        base_trajectory: OrbitalTrajectory | None = None,
        maneuver_start_s: float = 40.0,
        maneuver_duration_s: float = 30.0,
        maneuver_accel_o: ArrayLike = (0.004, 0.008, -0.003),
        smooth_ramp_s: float = 0.0,
    ) -> None:
        if not math.isfinite(maneuver_start_s) or maneuver_start_s < 0.0:
            raise ValueError(f"maneuver_start_s 必须为非负有限实数，实际为 {maneuver_start_s}。")
        if not math.isfinite(maneuver_duration_s) or maneuver_duration_s <= 0.0:
            raise ValueError(
                f"maneuver_duration_s 必须为有限正数，实际为 {maneuver_duration_s}。"
            )
        if not math.isfinite(smooth_ramp_s) or smooth_ramp_s < 0.0:
            raise ValueError(f"smooth_ramp_s 必须为非负有限实数，实际为 {smooth_ramp_s}。")
        if smooth_ramp_s > 0.5 * maneuver_duration_s:
            raise ValueError(
                f"smooth_ramp_s ({smooth_ramp_s}) 不能超过 maneuver_duration_s/2 "
                f"({0.5 * maneuver_duration_s})。"
            )

        self.base_trajectory: OrbitalTrajectory = (
            base_trajectory if base_trajectory is not None else CWEllipseTrajectory()
        )
        self.maneuver_start_s: float = float(maneuver_start_s)
        self.maneuver_duration_s: float = float(maneuver_duration_s)
        self._accel_o: Vec3 = _frozen_vec3(maneuver_accel_o, "maneuver_accel_o")
        self.smooth_ramp_s: float = float(smooth_ramp_s)

    def _maneuver_scalars(self, tau: float) -> tuple[float, float, float, float]:
        """计算标量机动剖面及其一/二/三阶解析积分 ``(r_s, v_s, a_s, j_s)``。"""
        tm = self.maneuver_duration_s
        if tau <= 0.0:
            return 0.0, 0.0, 0.0, 0.0

        tr = self.smooth_ramp_s
        if tr == 0.0:
            if tau <= tm:
                return 0.5 * tau * tau, tau, 1.0, 0.0
            u = tau - tm
            return 0.5 * tm * tm + tm * u, tm, 0.0, 0.0

        wr = math.pi / tr
        inv_wr = 1.0 / wr
        inv_wr2 = inv_wr * inv_wr
        t_flat = tm - 2.0 * tr

        # 第 1 段端值（tau = tr）
        v1 = 0.5 * tr
        r1 = 0.25 * tr * tr - inv_wr2
        if tau <= tr:
            a_s = 0.5 * (1.0 - math.cos(wr * tau))
            j_s = 0.5 * wr * math.sin(wr * tau)
            v_s = 0.5 * tau - 0.5 * inv_wr * math.sin(wr * tau)
            r_s = 0.25 * tau * tau - 0.5 * inv_wr2 * (1.0 - math.cos(wr * tau))
            return r_s, v_s, a_s, j_s

        # 第 2 段端值（tau = tm - tr）
        v2 = v1 + t_flat
        r2 = r1 + v1 * t_flat + 0.5 * t_flat * t_flat
        if tau <= tm - tr:
            u = tau - tr
            return r1 + v1 * u + 0.5 * u * u, v1 + u, 1.0, 0.0

        # 第 3 段端值（tau = tm）
        v3 = v2 + 0.5 * tr
        r3 = r2 + v2 * tr + 0.25 * tr * tr + inv_wr2
        if tau <= tm:
            u = tau - (tm - tr)
            a_s = 0.5 * (1.0 + math.cos(wr * u))
            j_s = -0.5 * wr * math.sin(wr * u)
            v_s = v2 + 0.5 * u + 0.5 * inv_wr * math.sin(wr * u)
            r_s = r2 + v2 * u + 0.25 * u * u + 0.5 * inv_wr2 * (1.0 - math.cos(wr * u))
            return r_s, v_s, a_s, j_s

        u = tau - tm
        return r3 + v3 * u, v3, 0.0, 0.0

    def evaluate(self, t: float) -> TrajectorySample:
        """返回基础轨道叠加机动剖面后的解析运动学采样。"""
        if not math.isfinite(t):
            raise ValueError(f"时刻 t 必须为有限实数，实际为 {t}。")
        base = self.base_trajectory.evaluate(t)
        r_s, v_s, a_s, j_s = self._maneuver_scalars(t - self.maneuver_start_s)
        acc = self._accel_o
        return TrajectorySample(
            r_d=base.r_d + r_s * acc,
            v_d=base.v_d + v_s * acc,
            a_d=base.a_d + a_s * acc,
            j_d=base.j_d + j_s * acc,
        )


__all__ = [
    "CWEllipseTrajectory",
    "OrbitalTrajectory",
    "SpaceCircleTrajectory",
    "StationKeepingTrajectory",
    "TargetManeuverTrajectory",
    "TrajectorySample",
]
