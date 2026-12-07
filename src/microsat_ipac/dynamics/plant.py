"""Layer 1A 物理被控对象模块：`MicroSatPlant`（全系统唯一双速率 ZOH 推进引擎）。

核心架构职责（严守 ARCHITECTURE.md C5 与反模式防护）：
1. 实现 `core.protocols.Plant` 协议，供 `MicroSatEnv` 与 `BenchmarkRunner` 共享；
2. 在 `step_control(state, cmd, t)` 入口处唯一执行硬饱和裁剪 `cmd.clip(config.actuators)`，
   并在整个控制周期 `dt_ctrl` 内严格零阶保持（ZOH）——控制器绝不进入 RK4 物理子步；
3. 内部按 `substeps = config.timing.substeps`（`round(dt_ctrl / dt_phys)`）循环推进，
   采用整型步号 `t + k * dt_phys` 彻底消除浮点累加时间漂移；
4. 每个物理子步结束后强制单位四元数归一化并保持符号连续性（`dot(q_next, q_prev) >= 0`）；
5. 同时提供无控自由演化（`simulate_free`）与细粒度物理子步记录（`step_control_with_substeps`）。
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, State6DOF
from microsat_ipac.core.protocols import DisturbanceModel, Integrator
from microsat_ipac.core.quaternion import quat_align_hemisphere, quat_normalize, quat_to_dcm
from microsat_ipac.core.types import Vec13
from microsat_ipac.dynamics.attitude import attitude_derivatives
from microsat_ipac.dynamics.disturbances import ZeroDisturbance
from microsat_ipac.dynamics.integrators import RK4Integrator
from microsat_ipac.dynamics.orbital import nonlinear_relative_accel

__all__ = ["MicroSatPlant"]

_ZERO_VEC3 = np.zeros(3, dtype=np.float64)
_ZERO_CMD = ControlCommand(force_b=_ZERO_VEC3, torque_b=_ZERO_VEC3)


class MicroSatPlant:
    """微纳卫星 6-DOF 姿轨耦合非线性物理被控对象（双速率 ZOH 推进引擎）。"""

    def __init__(
        self,
        config: MicroSatConfig | None = None,
        disturbance: DisturbanceModel | None = None,
        integrator: Integrator | None = None,
    ) -> None:
        self._config: MicroSatConfig = config if config is not None else MicroSatConfig()
        self._disturbance: DisturbanceModel = (
            disturbance if disturbance is not None else ZeroDisturbance()
        )
        self._integrator: Integrator = integrator if integrator is not None else RK4Integrator()
        self._last_applied_command: ControlCommand | None = None

    @property
    def config(self) -> MicroSatConfig:
        """当前生效的物理参数配置（支持域随机化后注入的真实摄动配置）。"""
        return self._config

    @property
    def disturbance(self) -> DisturbanceModel:
        """当前生效的空间环境摄动/外扰模型。"""
        return self._disturbance

    @property
    def integrator(self) -> Integrator:
        """当前使用的数值积分器（默认 4 阶 RK4）。"""
        return self._integrator

    @property
    def last_applied_command(self) -> ControlCommand | None:
        """最近一次 `step_control` / `step_physics` 经硬饱和裁剪后的实际施加控制指令。"""
        return self._last_applied_command

    def configure(
        self,
        sat_cfg: MicroSatConfig,
        disturbance: DisturbanceModel | None = None,
    ) -> None:
        """重新注入卫星物理参数与摄动模型（供 DomainRandomizer 在 reset 时调用）。"""
        self._config = sat_cfg
        if disturbance is not None:
            self._disturbance = disturbance
        self._last_applied_command = None

    def dynamics_rhs(self, t: float, y: Vec13, cmd_applied: ControlCommand) -> Vec13:
        """计算 13 维耦合非线性动力学右端导数 `y_dot = f(t, y, cmd_applied)`。

        Args:
            t: 当前物理仿真时刻 [s]。
            y: 13 维状态向量 `[r_o(3), v_o(3), q_ob(4), omega_b(3)]`。
            cmd_applied: 已限幅的本体系控制推力与飞轮力矩指令。

        Returns:
            13 维状态时间导数 `[v_o(3), a_o(3), q_dot(4), omega_dot(3)]`。
        """
        arr = np.asarray(y, dtype=np.float64)
        r_o = arr[0:3]
        v_o = arr[3:6]
        q_ob = quat_normalize(arr[6:10])
        omega_b = arr[10:13]

        state = State6DOF(r_o=r_o, v_o=v_o, q_ob=q_ob, omega_b=omega_b)
        dist = self._disturbance.evaluate(t, state, self._config, cmd_applied)

        c_ob = quat_to_dcm(q_ob)
        force_o_over_m = (c_ob @ cmd_applied.force_b) / self._config.mass_kg

        a_o = nonlinear_relative_accel(
            r_o=r_o,
            v_o=v_o,
            orbit=self._config.orbit,
            force_o_over_m=force_o_over_m,
            disturbance_accel_o=dist.force_accel_o,
        )
        q_dot, omega_dot = attitude_derivatives(
            q_ob=q_ob,
            omega_b=omega_b,
            torque_b=cmd_applied.torque_b,
            disturbance_torque_b=dist.torque_b,
            config=self._config,
        )
        return np.concatenate((v_o, a_o, q_dot, omega_dot))

    def _advance_one_substep(
        self,
        y: Vec13,
        t: float,
        dt: float,
        cmd_applied: ControlCommand,
    ) -> Vec13:
        """执行单个物理子步，并在步末强制四元数单位化与半球符号连续性。"""
        q_prev = y[6:10].copy()
        y_next = self._integrator.step(
            lambda t_cur, y_cur: self.dynamics_rhs(t_cur, y_cur, cmd_applied),
            t,
            y,
            dt,
        )
        y_proj = np.array(y_next, dtype=np.float64, copy=True)
        y_proj[6:10] = quat_align_hemisphere(y_proj[6:10], q_prev)
        return y_proj

    def step_physics(
        self,
        state: State6DOF,
        cmd: ControlCommand,
        t: float,
        dt: float | None = None,
    ) -> tuple[State6DOF, float, ControlCommand]:
        """推进单个物理积分步长 `dt`（默认 `config.timing.dt_phys`）。

        Returns:
            `(next_state, t_next, cmd_applied)`。
        """
        step_dt = self._config.timing.dt_phys if dt is None else float(dt)
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError(f"物理步长 dt 必须为有限正数，实际为 {step_dt}。")

        cmd_applied = cmd.clip(self._config.actuators)
        self._last_applied_command = cmd_applied

        y_next = self._advance_one_substep(state.to_array(), float(t), step_dt, cmd_applied)
        return State6DOF.from_array(y_next), float(t) + step_dt, cmd_applied

    def step_control_with_substeps(
        self,
        state: State6DOF,
        cmd: ControlCommand,
        t: float,
    ) -> tuple[State6DOF, float, ControlCommand, tuple[float, ...], tuple[State6DOF, ...]]:
        """执行一个完整控制周期 `dt_ctrl` 的双速率 ZOH 推进，并记录全部物理子步轨迹。

        Args:
            state: 当前控制周期起始 6-DOF 状态。
            cmd: 控制器输出的原始控制指令（入口处统一执行硬饱和裁剪并 ZOH 保持）。
            t: 当前控制周期起始时刻 [s]。

        Returns:
            `(next_state, t_next, cmd_applied, substep_times, substep_states)`，
            其中 `substep_times` 与 `substep_states` 长度均为 `config.timing.substeps`。
        """
        cmd_applied = cmd.clip(self._config.actuators)
        self._last_applied_command = cmd_applied

        t0 = float(t)
        dt_phys = self._config.timing.dt_phys
        substeps = self._config.timing.substeps

        y = state.to_array()
        sub_times: list[float] = []
        sub_states: list[State6DOF] = []

        for k in range(substeps):
            t_sub = t0 + k * dt_phys
            y = self._advance_one_substep(y, t_sub, dt_phys, cmd_applied)
            t_end = t0 + (k + 1) * dt_phys
            sub_times.append(t_end)
            sub_states.append(State6DOF.from_array(y))

        t_next = t0 + self._config.timing.dt_ctrl
        return sub_states[-1], t_next, cmd_applied, tuple(sub_times), tuple(sub_states)

    def step_control(
        self,
        state: State6DOF,
        cmd: ControlCommand,
        t: float,
    ) -> tuple[State6DOF, float]:
        """实现 `Plant.step_control` 协议：执行单控制周期 `dt_ctrl` 的双速率 ZOH 推进。

        Args:
            state: 当前 6-DOF 状态。
            cmd: 控制器输出指令（入口硬饱和裁剪并在全部物理子步内保持 ZOH）。
            t: 当前仿真时刻 [s]。

        Returns:
            `(next_state, t_next)` 元组。
        """
        cmd_applied = cmd.clip(self._config.actuators)
        self._last_applied_command = cmd_applied

        t0 = float(t)
        dt_phys = self._config.timing.dt_phys
        substeps = self._config.timing.substeps

        y = state.to_array()
        for k in range(substeps):
            y = self._advance_one_substep(y, t0 + k * dt_phys, dt_phys, cmd_applied)

        return State6DOF.from_array(y), t0 + self._config.timing.dt_ctrl

    def simulate_free(
        self,
        initial_state: State6DOF,
        duration_s: float,
        *,
        t0: float = 0.0,
        dt: float | None = None,
        record_every: int = 1,
    ) -> tuple[NDArray[np.float64], list[State6DOF]]:
        """零控制输入下的自由演化推进（支持非整倍周期尾部精确对齐与按物理子步采样）。

        Args:
            initial_state: 初始 6-DOF 状态。
            duration_s: 总仿真时长 [s]（必须 >= 0）。
            t0: 起始时刻 [s]，默认 0.0。
            dt: 物理积分步长 [s]，默认 `config.timing.dt_phys`。
            record_every: 每隔多少个物理子步记录一次轨迹点（默认 1，首尾时刻始终记录）。

        Returns:
            `(times, states)` 元组，`times` 为 `float64` 一维数组，`states` 为对应 `State6DOF` 列表。
        """
        dur = float(duration_s)
        if not math.isfinite(dur) or dur < 0.0:
            raise ValueError(f"duration_s 必须为有限非负数，实际为 {duration_s}。")
        if record_every < 1:
            raise ValueError(f"record_every 必须 >= 1，实际为 {record_every}。")

        step_dt = self._config.timing.dt_phys if dt is None else float(dt)
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError(f"物理步长 dt 必须为有限正数，实际为 {step_dt}。")

        start_t = float(t0)
        self._last_applied_command = _ZERO_CMD

        times: list[float] = [start_t]
        states: list[State6DOF] = [initial_state]
        if dur == 0.0:
            return np.asarray(times, dtype=np.float64), states

        n_full = int(math.floor(dur / step_dt))
        rem = dur - n_full * step_dt
        if rem < 1e-12 * max(1.0, step_dt):
            rem = 0.0

        y = initial_state.to_array()
        for k in range(n_full):
            t_cur = start_t + k * step_dt
            y = self._advance_one_substep(y, t_cur, step_dt, _ZERO_CMD)
            if (k + 1) % record_every == 0:
                times.append(start_t + (k + 1) * step_dt)
                states.append(State6DOF.from_array(y))

        t_end = start_t + dur
        if rem > 0.0:
            y = self._advance_one_substep(y, start_t + n_full * step_dt, rem, _ZERO_CMD)
            times.append(t_end)
            states.append(State6DOF.from_array(y))
        elif times[-1] < t_end - 1e-15:
            times.append(t_end)
            states.append(State6DOF.from_array(y))

        return np.asarray(times, dtype=np.float64), states
