"""Layer 1A 非合作目标星模块化轨道规避策略族与扰动适配器。

严格实现 ``core.protocols.EvasionPolicy`` 协议，支持积木式组合并同时服务于：
1. 前期简化阶段（``MicroSatPlant``）：经 ``EvasionDisturbance`` 适配为 ``DisturbanceModel``，
   按式 (1) 以 ``-a_t(t)`` 注入相对轨道动力学；
2. 后期真实轨道阶段（``DualEciPlant``）：直接将 ``a_t(t)`` 经瞬时 LVLH→ECI 旋转施加于目标星。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, DisturbanceOutput, State6DOF
from microsat_ipac.core.protocols import EvasionPolicy
from microsat_ipac.core.types import Vec3

__all__ = [
    "CompositeEvasion",
    "EvasionDisturbance",
    "NullEvasion",
    "PulseWindow",
    "PulsedEvasion",
    "RuleBasedReactiveEvasion",
    "WeavingEvasion",
]

_ZERO3: Vec3 = np.zeros(3, dtype=np.float64)
_ZERO3.setflags(write=False)


def _clip_norm(vec: Vec3, max_norm: float) -> Vec3:
    norm = float(np.linalg.norm(vec))
    if norm > max_norm > 0.0:
        return (vec * (max_norm / norm)).astype(np.float64, copy=False)
    return vec


def _vec3_frozen(values: ArrayLike, name: str) -> Vec3:
    arr = np.array(values, dtype=np.float64, copy=True)
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"参数 '{name}' 必须为有限的 (3,) 矢量。")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class PulseWindow:
    """单段脉冲/定常变轨时间窗定义（LVLH 轨道系加速度 [m/s^2]）。"""

    start_s: float
    duration_s: float
    accel_o: Vec3

    def __post_init__(self) -> None:
        if self.duration_s < 0.0 or not math.isfinite(self.start_s + self.duration_s):
            raise ValueError("PulseWindow 时间参数必须有限且 duration_s >= 0。")
        object.__setattr__(self, "accel_o", _vec3_frozen(self.accel_o, "PulseWindow.accel_o"))

    def is_active(self, t: float) -> bool:
        return self.start_s <= t <= self.start_s + self.duration_s


@dataclass(frozen=True, slots=True)
class NullEvasion:
    """无规避机动策略（课程阶段 0 与标称伴随工况）。"""

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def accel_o(self, t: float, state: State6DOF, config: MicroSatConfig) -> Vec3:
        del t, state, config
        return _ZERO3


@dataclass(frozen=True, slots=True)
class PulsedEvasion:
    """分段脉冲/定常轨道规避策略（课程阶段 1 与开环机动基准）。"""

    windows: tuple[PulseWindow, ...]
    max_accel_mps2: float = 0.018

    def __post_init__(self) -> None:
        if self.max_accel_mps2 <= 0.0:
            raise ValueError("max_accel_mps2 必须大于 0。")
        object.__setattr__(self, "windows", tuple(self.windows))

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def accel_o(self, t: float, state: State6DOF, config: MicroSatConfig) -> Vec3:
        del state, config
        total = np.zeros(3, dtype=np.float64)
        for win in self.windows:
            if win.is_active(t):
                total += win.accel_o
        return _clip_norm(total, self.max_accel_mps2)


@dataclass(slots=True)
class WeavingEvasion:
    """多轴连续蛇形/正弦规避策略（支持 reset 时随机化初相以增强离线 RL 泛化）。"""

    amplitude_o: Sequence[float] | Vec3 = (0.006, 0.010, 0.004)
    freq_rad_s: Sequence[float] | Vec3 = (0.04, 0.03, 0.05)
    start_s: float = 0.0
    end_s: float | None = None
    max_accel_mps2: float = 0.018
    randomize_phase: bool = False
    _amp: Vec3 = field(init=False, repr=False)
    _freq: Vec3 = field(init=False, repr=False)
    _phase: Vec3 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_accel_mps2 <= 0.0:
            raise ValueError("max_accel_mps2 必须大于 0。")
        self._amp = _vec3_frozen(self.amplitude_o, "WeavingEvasion.amplitude_o")
        self._freq = _vec3_frozen(self.freq_rad_s, "WeavingEvasion.freq_rad_s")
        self._phase = np.zeros(3, dtype=np.float64)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        if self.randomize_phase and rng is not None:
            self._phase = rng.uniform(0.0, 2.0 * math.pi, size=3).astype(np.float64)
        else:
            self._phase = np.zeros(3, dtype=np.float64)

    def accel_o(self, t: float, state: State6DOF, config: MicroSatConfig) -> Vec3:
        del state, config
        if t < self.start_s or (self.end_s is not None and t > self.end_s):
            return _ZERO3
        tau = t - self.start_s
        raw = self._amp * np.sin(self._freq * tau + self._phase)
        return _clip_norm(raw, self.max_accel_mps2)


@dataclass(slots=True)
class RuleBasedReactiveEvasion:
    """基于相对几何的规则反应式躲避观测策略（课程阶段 2 与工况 S4 主动对抗）。

    当追踪星距离小于 ``trigger_range_m`` 时，目标星沿“垂向脱离视线 + 径向拉远”复合方向
    施加受控规避加速度（幅值严格约束在 ``[accel_min_mps2, accel_max_mps2]`` 包络内），
    在保证物理可达（低于追踪星最大加速度 0.03125 m/s^2）前提下迫使追踪星协同调姿变轨。
    """

    accel_min_mps2: float = 0.005
    accel_max_mps2: float = 0.015
    trigger_range_m: float = 180.0
    cross_weight: float = 0.75
    retreat_weight: float = 0.65
    start_s: float = 0.0
    end_s: float | None = None
    switch_period_s: float = 45.0
    _sign: float = field(init=False, default=1.0, repr=False)

    def __post_init__(self) -> None:
        if not (0.0 <= self.accel_min_mps2 <= self.accel_max_mps2):
            raise ValueError("规避加速度包络必须满足 0 <= accel_min_mps2 <= accel_max_mps2。")
        if self.trigger_range_m <= 0.0 or self.switch_period_s <= 0.0:
            raise ValueError("trigger_range_m 与 switch_period_s 必须大于 0。")

    def reset(self, rng: np.random.Generator | None = None) -> None:
        if rng is not None:
            self._sign = 1.0 if float(rng.random()) >= 0.5 else -1.0
        else:
            self._sign = 1.0

    def accel_o(self, t: float, state: State6DOF, config: MicroSatConfig) -> Vec3:
        del config
        if t < self.start_s or (self.end_s is not None and t > self.end_s):
            return _ZERO3
        r_rel = state.r_o  # r_c - r_t
        dist = float(np.linalg.norm(r_rel))
        if dist > self.trigger_range_m or dist < 1e-6:
            return _ZERO3

        # 远离追踪星方向：-r_rel / ||r_rel||（即从追踪星指向目标星）
        u_retreat = -r_rel / dist
        # 垂直于视线的横向甩脱方向（周期翻转符号模拟变向躲避）
        h_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        cross_dir = np.cross(h_axis, u_retreat)
        c_norm = float(np.linalg.norm(cross_dir))
        if c_norm < 1e-6:
            cross_dir = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), u_retreat)
            c_norm = float(np.linalg.norm(cross_dir))
        u_cross = cross_dir / c_norm

        slot = math.floor((t - self.start_s) / self.switch_period_s)
        phase_sign = self._sign * (1.0 if slot % 2 == 0 else -1.0)
        direction = self.retreat_weight * u_retreat + (phase_sign * self.cross_weight) * u_cross
        d_norm = float(np.linalg.norm(direction))
        if d_norm < 1e-12:
            return _ZERO3

        # 越接近追踪星规避强度越高，线性插值于 [accel_min, accel_max]
        proximity = max(0.0, min(1.0, 1.0 - dist / self.trigger_range_m))
        mag = self.accel_min_mps2 + proximity * (self.accel_max_mps2 - self.accel_min_mps2)
        return (direction * (mag / d_norm)).astype(np.float64, copy=False)


@dataclass(frozen=True, slots=True)
class CompositeEvasion:
    """不可变规避策略组合器，统一施加物理总加速度包络限幅。"""

    policies: tuple[EvasionPolicy, ...]
    max_accel_mps2: float = 0.018

    def __post_init__(self) -> None:
        if self.max_accel_mps2 <= 0.0:
            raise ValueError("max_accel_mps2 必须大于 0。")
        object.__setattr__(self, "policies", tuple(self.policies))

    def reset(self, rng: np.random.Generator | None = None) -> None:
        for policy in self.policies:
            policy.reset(rng)

    def accel_o(self, t: float, state: State6DOF, config: MicroSatConfig) -> Vec3:
        total = np.zeros(3, dtype=np.float64)
        for policy in self.policies:
            total += policy.accel_o(t, state, config)
        return _clip_norm(total, self.max_accel_mps2)


@dataclass(frozen=True, slots=True)
class EvasionDisturbance:
    """适配器：将任意 ``EvasionPolicy`` 转为 ``DisturbanceModel``（以 ``-a_t`` 注入相对轨道）。"""

    policy: EvasionPolicy

    def reset(self, rng: np.random.Generator | None = None) -> None:
        self.policy.reset(rng)

    def evaluate(
        self,
        t: float,
        state: State6DOF,
        config: MicroSatConfig,
        cmd: ControlCommand,
    ) -> DisturbanceOutput:
        del cmd
        a_t = self.policy.accel_o(t, state, config)
        return DisturbanceOutput(
            force_accel_o=(-a_t).astype(np.float64, copy=False),
            torque_b=_ZERO3,
        )
