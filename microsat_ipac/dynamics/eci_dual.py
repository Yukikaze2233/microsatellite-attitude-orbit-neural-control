"""Layer 1A “先简后真”第二阶段：地心惯性系（ECI）双星全非线性真实轨道验证底座。

严格实现与 ``MicroSatPlant`` 完全一致的 ``core.protocols.Plant`` 协议，支持由 YAML/工厂
一键切换，上层控制器（PD/SMC/MPC/残差 RL）与制导律零代码修改：
- 追踪星与机动目标星各自在 ECI 惯性系中独立按二体引力 + 地球 J2 摄动 + 各自推力积分；
- 目标星规避策略（``EvasionPolicy``）产生的 LVLH 规避加速度经瞬时 LVLH→ECI 旋转施加于目标星；
- 追踪星本体推力经 ``C_eci_o @ C_ob(q) @ F_b / m`` 施加于追踪星，并复用 ``attitude_derivatives``
  与精确瞬时轨道系角速度 ``omega_o`` 同步演化姿态与角速度；
- 每步末将双星 ECI 状态按精确输运定理投影回目标星瞬时 LVLH 系 ``State6DOF``。
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from microsat_ipac.core.config import MicroSatConfig, OrbitConfig
from microsat_ipac.core.models import ControlCommand, State6DOF
from microsat_ipac.core.protocols import DisturbanceModel, EvasionPolicy
from microsat_ipac.core.quaternion import (
    quat_align_hemisphere,
    quat_normalize,
    quat_to_dcm,
)
from microsat_ipac.core.types import Mat3, Vec3
from microsat_ipac.dynamics.attitude import attitude_derivatives
from microsat_ipac.dynamics.disturbances import ZeroDisturbance
from microsat_ipac.dynamics.evasion import NullEvasion

__all__ = [
    "DualEciPlant",
    "circular_orbit_eci_state",
    "eci_gravity_j2_accel",
    "lvlh_frame_from_eci",
]

type Vec19 = NDArray[np.float64]


def eci_gravity_j2_accel(r_eci: Vec3, orbit: OrbitConfig, *, enable_j2: bool = True) -> Vec3:
    """计算 ECI 地心惯性系下的二体引力 + 地球 J2 扁率摄动加速度 [m/s^2]。"""
    r2 = float(np.dot(r_eci, r_eci))
    r = math.sqrt(r2)
    if r <= 0.0:
        raise ValueError("ECI 地心矢径模长必须大于 0。")
    r3 = r2 * r
    accel = (-orbit.mu / r3) * r_eci
    if enable_j2 and orbit.j2 != 0.0:
        z = float(r_eci[2])
        z2_over_r2 = (z * z) / r2
        coeff = -1.5 * orbit.j2 * orbit.mu * (orbit.r_earth**2) / (r2 * r3)
        j2_vec = np.array(
            [
                r_eci[0] * (1.0 - 5.0 * z2_over_r2),
                r_eci[1] * (1.0 - 5.0 * z2_over_r2),
                r_eci[2] * (3.0 - 5.0 * z2_over_r2),
            ],
            dtype=np.float64,
        )
        accel = accel + coeff * j2_vec
    return accel


def circular_orbit_eci_state(orbit: OrbitConfig, t: float = 0.0) -> tuple[Vec3, Vec3]:
    """生成与 ``OrbitConfig`` 倾角及初始纬度幅角一致的标称参考圆轨道 ECI 位置与速度。"""
    r0 = orbit.radius_m
    v0 = r0 * orbit.mean_motion
    u = orbit.arg_lat0_rad + orbit.mean_motion * float(t)
    ci, si = math.cos(orbit.inclination_rad), math.sin(orbit.inclination_rad)
    cu, su = math.cos(u), math.sin(u)

    r_eci = np.array([r0 * cu, r0 * su * ci, r0 * su * si], dtype=np.float64)
    v_eci = np.array([-v0 * su, v0 * cu * ci, v0 * cu * si], dtype=np.float64)
    return r_eci, v_eci


def lvlh_frame_from_eci(r_t: Vec3, v_t: Vec3) -> tuple[Mat3, Vec3]:
    """由目标星瞬时 ECI 位速构造 LVLH→ECI 旋转矩阵 ``C_eci_o`` 与轨道系惯性角速度（ECI 投影）。

    LVLH 基矢（R-V-H 右手系）：``R_hat = r_t / ||r_t||``，``H_hat = (r_t × v_t) / ||h||``，
    ``V_hat = H_hat × R_hat``，满足 ``v_eci = C_eci_o @ v_o``。
    """
    r_norm = float(np.linalg.norm(r_t))
    h_vec = np.cross(r_t, v_t)
    h_norm = float(np.linalg.norm(h_vec))
    if r_norm <= 0.0 or h_norm <= 0.0:
        raise ValueError("目标星 ECI 轨道退化，无法构造瞬时 LVLH 坐标系。")

    r_hat = r_t / r_norm
    h_hat = h_vec / h_norm
    v_hat = np.cross(h_hat, r_hat)
    c_eci_o = np.column_stack((r_hat, v_hat, h_hat))
    omega_o_eci = h_vec / (r_norm * r_norm)
    return c_eci_o, omega_o_eci


def _rk4_step_vec19(rhs: object, t: float, y: Vec19, dt: float) -> Vec19:
    # 独立轻量 RK4（面向 19 维双星增广状态，避免污染 13 维单星 Integrator 签名）
    assert callable(rhs)
    k1 = rhs(t, y)
    k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = rhs(t + dt, y + dt * k3)
    return np.asarray(y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), dtype=np.float64)


class DualEciPlant:
    """地心惯性系（ECI）双星全非线性 6-DOF 物理被控对象（实现 ``Plant`` 协议）。"""

    def __init__(
        self,
        config: MicroSatConfig | None = None,
        disturbance: DisturbanceModel | None = None,
        evasion: EvasionPolicy | None = None,
        *,
        enable_j2: bool = True,
    ) -> None:
        self._config: MicroSatConfig = config if config is not None else MicroSatConfig()
        self._disturbance: DisturbanceModel = (
            disturbance if disturbance is not None else ZeroDisturbance()
        )
        self._evasion: EvasionPolicy = evasion if evasion is not None else NullEvasion()
        self._enable_j2: bool = bool(enable_j2)
        self._y19: Vec19 | None = None
        self._synced_t: float | None = None
        self._last_applied_command: ControlCommand | None = None

    @property
    def config(self) -> MicroSatConfig:
        return self._config

    @property
    def evasion(self) -> EvasionPolicy:
        return self._evasion

    @property
    def last_applied_command(self) -> ControlCommand | None:
        return self._last_applied_command

    @property
    def target_eci(self) -> tuple[Vec3, Vec3] | None:
        """返回目标星当前 ECI 位置与速度（副本），便于真实轨道轨迹分析与出图。"""
        if self._y19 is None:
            return None
        return self._y19[6:9].copy(), self._y19[9:12].copy()

    @property
    def chaser_eci(self) -> tuple[Vec3, Vec3] | None:
        """返回追踪星当前 ECI 位置与速度（副本）。"""
        if self._y19 is None:
            return None
        return self._y19[0:3].copy(), self._y19[3:6].copy()

    def configure(
        self,
        sat_cfg: MicroSatConfig,
        disturbance: DisturbanceModel | None = None,
        evasion: EvasionPolicy | None = None,
    ) -> None:
        """重新配置卫星物理参数、外扰与目标规避策略，并重置 ECI 内部缓存。"""
        self._config = sat_cfg
        if disturbance is not None:
            self._disturbance = disturbance
        if evasion is not None:
            self._evasion = evasion
        self._y19 = None
        self._synced_t = None
        self._last_applied_command = None

    def reset_orbit(
        self,
        initial_rel_state: State6DOF,
        t0: float = 0.0,
        target_eci_init: tuple[Vec3, Vec3] | None = None,
    ) -> None:
        """由目标星初始 ECI 轨道与双星初始相对状态初始化 19 维真实轨道状态。"""
        if target_eci_init is None:
            r_t, v_t = circular_orbit_eci_state(self._config.orbit, t0)
        else:
            r_t = np.array(target_eci_init[0], dtype=np.float64, copy=True)
            v_t = np.array(target_eci_init[1], dtype=np.float64, copy=True)

        c_eci_o, omega_o_eci = lvlh_frame_from_eci(r_t, v_t)
        dr_eci = c_eci_o @ initial_rel_state.r_o
        r_c = r_t + dr_eci
        v_c = v_t + c_eci_o @ initial_rel_state.v_o + np.cross(omega_o_eci, dr_eci)

        self._y19 = np.concatenate(
            (r_c, v_c, r_t, v_t, quat_normalize(initial_rel_state.q_ob), initial_rel_state.omega_b)
        )
        self._synced_t = float(t0)

    def _relative_state_from_y19(self, y: Vec19) -> State6DOF:
        r_c, v_c, r_t, v_t = y[0:3], y[3:6], y[6:9], y[9:12]
        q_ob = quat_normalize(y[12:16])
        omega_b = y[16:19]
        c_eci_o, omega_o_eci = lvlh_frame_from_eci(r_t, v_t)
        dr_eci = r_c - r_t
        dv_eci = v_c - v_t
        r_o = c_eci_o.T @ dr_eci
        v_o = c_eci_o.T @ (dv_eci - np.cross(omega_o_eci, dr_eci))
        return State6DOF(r_o=r_o, v_o=v_o, q_ob=q_ob, omega_b=omega_b)

    def _rhs19(self, t: float, y: Vec19, cmd_applied: ControlCommand) -> Vec19:
        r_c, v_c, r_t, v_t = y[0:3], y[3:6], y[6:9], y[9:12]
        q_ob = quat_normalize(y[12:16])
        omega_b = y[16:19]

        c_eci_o, omega_o_eci = lvlh_frame_from_eci(r_t, v_t)
        rel_state = self._relative_state_from_y19(y)

        # 目标星真实 ECI 动力学（地球二体 + 可选 J2 + 规避机动加速度）
        a_evade_o = self._evasion.accel_o(t, rel_state, self._config)
        a_t_eci = (
            eci_gravity_j2_accel(r_t, self._config.orbit, enable_j2=self._enable_j2)
            + c_eci_o @ a_evade_o
        )

        # 追踪星真实 ECI 动力学（地球二体 + 可选 J2 + 姿态耦合推力 + 额外外扰）
        dist = self._disturbance.evaluate(t, rel_state, self._config, cmd_applied)
        c_ob = quat_to_dcm(q_ob)
        a_ctrl_o = (c_ob @ cmd_applied.force_b) / self._config.mass_kg
        a_c_eci = (
            eci_gravity_j2_accel(r_c, self._config.orbit, enable_j2=self._enable_j2)
            + c_eci_o @ (a_ctrl_o + dist.force_accel_o)
        )

        # 精确瞬时 LVLH 轨道角速度（含出面加速度引起的轨道面进动项）
        h_vec = np.cross(r_t, v_t)
        h_norm = float(np.linalg.norm(h_vec))
        r_t_norm = float(np.linalg.norm(r_t))
        h_hat = h_vec / h_norm
        omega_ox = (r_t_norm / h_norm) * float(np.dot(a_t_eci, h_hat))
        omega_oz = float(np.linalg.norm(omega_o_eci))
        omega_o_lvlh = np.array([omega_ox, 0.0, omega_oz], dtype=np.float64)

        q_dot, omega_dot = attitude_derivatives(
            q_ob=q_ob,
            omega_b=omega_b,
            torque_b=cmd_applied.torque_b,
            disturbance_torque_b=dist.torque_b,
            config=self._config,
            omega_o_override=omega_o_lvlh,
        )
        return np.concatenate((v_c, a_c_eci, v_t, a_t_eci, q_dot, omega_dot))

    def _ensure_synced(self, state: State6DOF, t: float) -> Vec19:
        if self._y19 is None or self._synced_t is None or abs(float(t) - self._synced_t) > 1e-9:
            self.reset_orbit(state, t0=float(t))
        assert self._y19 is not None
        return self._y19

    def _advance_one_substep(
        self, y: Vec19, t: float, dt: float, cmd_applied: ControlCommand
    ) -> Vec19:
        q_prev = y[12:16].copy()
        y_next = _rk4_step_vec19(
            lambda t_cur, y_cur: self._rhs19(t_cur, y_cur, cmd_applied),
            t,
            y,
            dt,
        )
        y_next[12:16] = quat_align_hemisphere(y_next[12:16], q_prev)
        return y_next

    def step_control(
        self,
        state: State6DOF,
        cmd: ControlCommand,
        t: float,
    ) -> tuple[State6DOF, float]:
        """实现 ``Plant.step_control``：单控制周期双速率 ZOH 硬饱和真实 ECI 推进。"""
        y = self._ensure_synced(state, t)
        cmd_applied = cmd.clip(self._config.actuators)
        self._last_applied_command = cmd_applied

        t0 = float(t)
        dt_phys = self._config.timing.dt_phys
        for k in range(self._config.timing.substeps):
            y = self._advance_one_substep(y, t0 + k * dt_phys, dt_phys, cmd_applied)

        t_next = t0 + self._config.timing.dt_ctrl
        self._y19 = y
        self._synced_t = t_next
        return self._relative_state_from_y19(y), t_next
