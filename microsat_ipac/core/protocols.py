"""Layer 0 全系统结构化子类型接口协议（`typing.Protocol`）。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import (
    ControlCommand,
    DisturbanceOutput,
    ReferencePose,
    State6DOF,
    TrackingError,
)
from microsat_ipac.core.types import DynamicsRHS, Vec3, Vec6, Vec13


@runtime_checkable
class Integrator(Protocol):
    """无状态常微分方程单步数值积分器协议（严禁在子步内调用控制器）。"""

    def step(self, rhs: DynamicsRHS, t: float, y: Vec13, dt: float) -> Vec13: ...


@runtime_checkable
class DisturbanceModel(Protocol):
    """可组合空间环境摄动与外部扰动模型协议。"""

    def reset(self, rng: np.random.Generator | None = None) -> None: ...

    def evaluate(
        self,
        t: float,
        state: State6DOF,
        config: MicroSatConfig,
        cmd: ControlCommand,
    ) -> DisturbanceOutput: ...


@runtime_checkable
class Plant(Protocol):
    """统一 6-DOF 物理被控对象：唯一封装双速率 ZOH 推进、入口硬饱和与子步四元数单位化。"""

    @property
    def config(self) -> MicroSatConfig: ...

    def configure(
        self,
        sat_cfg: MicroSatConfig,
        disturbance: DisturbanceModel | None = None,
    ) -> None: ...

    def step_control(
        self,
        state: State6DOF,
        cmd: ControlCommand,
        t: float,
    ) -> tuple[State6DOF, float]: ...


@runtime_checkable
class GuidanceLaw(Protocol):
    """姿轨耦合参考轨迹与光学载荷目标视线指向制导律协议。"""

    def reset(self, rng: np.random.Generator | None = None) -> None: ...

    def nominal_initial_state(self) -> State6DOF: ...

    def compute_reference(self, t: float, state: State6DOF) -> ReferencePose: ...


@runtime_checkable
class RewardFunction(Protocol):
    """式 (5) 无量纲稠密奖励函数协议：直接消费唯一误差真源与归一化控制量。"""

    def compute(
        self,
        err: TrackingError,
        u_cmd: Vec6,
        prev_u_cmd: Vec6,
        is_first_step: bool,
    ) -> tuple[float, dict[str, float]]: ...


@runtime_checkable
class EvasionPolicy(Protocol):
    """非合作目标星轨道规避策略协议（输出 LVLH 轨道系规避加速度 a_t [m/s^2]）。"""

    def reset(self, rng: np.random.Generator | None = None) -> None: ...

    def accel_o(self, t: float, state: State6DOF, config: MicroSatConfig) -> Vec3: ...


@runtime_checkable
class SafetyFilter(Protocol):
    """控制器出口可插拔运行时安全滤波器协议（预留给未来 CBF-RTA 扩展）。"""

    def reset(self) -> None: ...

    def filter(
        self,
        state: State6DOF,
        ref: ReferencePose,
        cmd_des: ControlCommand,
        t: float,
    ) -> ControlCommand: ...


@runtime_checkable
class Controller(Protocol):
    """全控制器统一多态契约（刻意不传入真实摄动配置与外扰，从结构上封堵工况三作弊）。"""

    @property
    def name(self) -> str: ...

    def reset(self) -> None: ...

    def compute(self, state: State6DOF, ref: ReferencePose, t: float) -> ControlCommand: ...


__all__ = [
    "Controller",
    "DisturbanceModel",
    "EvasionPolicy",
    "GuidanceLaw",
    "Integrator",
    "Plant",
    "RewardFunction",
    "SafetyFilter",
]
