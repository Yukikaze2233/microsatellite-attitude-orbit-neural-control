"""Layer 1A 空间环境摄动与外扰模型族（严格实现 `DisturbanceModel` 协议）。

包含 6 个高内聚、可自由组合的摄动类：
- `ZeroDisturbance`：零摄动标称模型；
- `J2RelativeDisturbance`：基于目标星轨道倾角 i 与纬度幅角 u(t) = u_0 + n t 的 J_2 差分相对摄动
  （默认采用无抵消一阶梯度张量形式 G_J2(R_t) @ r_o，对称且严格无迹，零相减有效数字损失）；
- `GravityGradientDisturbance`：刚体重力梯度力矩 tau_gg = (3 mu / R^3) r_hat_b × (J r_hat_b)；
- `PeriodicExternalDisturbance`：正弦/余弦周期复合外扰力加速度与力矩 + 可选时间窗阶跃/脉冲 + 随机相位；
- `TargetManeuverDisturbance`：工况四目标星机动加速度 -a_target(t) 在 LVLH 系的等效相对加速度；
- `CompositeDisturbance`：不可变组合器，叠加任意多个 `DisturbanceModel`。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, DisturbanceOutput, State6DOF
from microsat_ipac.core.protocols import DisturbanceModel
from microsat_ipac.core.quaternion import quat_normalize, quat_to_dcm
from microsat_ipac.core.types import J2_EARTH, Vec3

type TargetAccelFn = Callable[[float], Vec3]

__all__ = [
    "CompositeDisturbance",
    "GravityGradientDisturbance",
    "J2RelativeDisturbance",
    "PeriodicExternalDisturbance",
    "TargetAccelFn",
    "TargetManeuverDisturbance",
    "ZeroDisturbance",
]


def _as_vec3(values: Sequence[float] | Vec3, name: str) -> Vec3:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"参数 '{name}' 形状必须为 (3,)，实际为 {arr.shape}。")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"参数 '{name}' 包含非有限数值。")
    arr = arr.copy()
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class ZeroDisturbance:
    """零摄动模型（用于标称工况与物理守恒检验）。"""

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def evaluate(
        self,
        t: float,
        state: State6DOF,
        config: MicroSatConfig,
        cmd: ControlCommand,
    ) -> DisturbanceOutput:
        del t, state, config, cmd
        return DisturbanceOutput.zero()


@dataclass(frozen=True, slots=True)
class J2RelativeDisturbance:
    """地球 J_2 扁率摄动引起的 LVLH 相对差分加速度模型。

    在目标星 LVLH（R-V-H）系中，地球北极单位矢量随纬度幅角 u(t) = u_0 + n t 演化为：
        k_hat_o(t) = [sin(i) sin(u), sin(i) cos(u), cos(i)]^T

    默认采用无抵消一阶梯度张量形式（消除了 6878 km 级两体 J_2 相减截断误差）：
        Delta a_J2 = G_J2(R_t) @ r_o
        G_J2(R_t)  = -(3/2) (J_2 mu R_E^2 / R_0^5) * [
            (1 - 5 s^2) I_3 + (35 s^2 - 5) u_hat u_hat^T
            - 10 s (u_hat k_hat^T + k_hat u_hat^T) + 2 k_hat k_hat^T
        ]
    其中 u_hat = [1, 0, 0]^T，s = k_hat · u_hat = sin(i) sin(u)。
    该张量严格对称且满足调和势拉普拉斯条件 tr(G_J2) == 0。

    Attributes:
        j2_override: 可选覆盖 `config.orbit.j2` 的 J_2 系数；None 时读取轨道配置。
        use_exact_diff: 若为 True 则改用直接差分 `a_J2(R_t + r_o) - a_J2(R_t)`（供精度对照）。
    """

    j2_override: float | None = None
    use_exact_diff: bool = False

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    @staticmethod
    def _j2_point_accel(r_vec: Vec3, k_hat: Vec3, coeff: float) -> Vec3:
        r2 = float(np.dot(r_vec, r_vec))
        r = math.sqrt(r2)
        if r <= 0.0:
            raise ValueError("地心矢径模长必须大于 0。")
        r5 = r2 * r2 * r
        z_proj = float(np.dot(k_hat, r_vec))
        sin_lat_sq = (z_proj * z_proj) / r2
        return (-coeff / r5) * ((1.0 - 5.0 * sin_lat_sq) * r_vec + 2.0 * z_proj * k_hat)

    def evaluate(
        self,
        t: float,
        state: State6DOF,
        config: MicroSatConfig,
        cmd: ControlCommand,
    ) -> DisturbanceOutput:
        del cmd
        orbit = config.orbit
        j2 = (
            float(self.j2_override)
            if self.j2_override is not None
            else float(getattr(orbit, "j2", J2_EARTH))
        )
        if j2 == 0.0:
            return DisturbanceOutput.zero()

        r0 = orbit.radius_m
        inc = orbit.inclination_rad
        u_lat = orbit.arg_lat0_rad + orbit.mean_motion * float(t)

        sin_i = math.sin(inc)
        cos_i = math.cos(inc)
        sin_u = math.sin(u_lat)
        cos_u = math.cos(u_lat)

        k_hat = np.array([sin_i * sin_u, sin_i * cos_u, cos_i], dtype=np.float64)
        coeff = 1.5 * j2 * orbit.mu * (orbit.r_earth * orbit.r_earth)

        r_o = np.asarray(state.r_o, dtype=np.float64)
        if self.use_exact_diff:
            r_t = np.array([r0, 0.0, 0.0], dtype=np.float64)
            accel_o = self._j2_point_accel(r_t + r_o, k_hat, coeff) - self._j2_point_accel(
                r_t, k_hat, coeff
            )
        else:
            # 一阶梯度张量 G_J2(R_t) @ r_o，u_hat = [1, 0, 0]^T，s = k_hat[0]
            s = float(k_hat[0])
            s2 = s * s
            k_dot_r = float(np.dot(k_hat, r_o))
            x = float(r_o[0])
            scale = -coeff / (r0**5)

            # 展开张量与 r_o 乘积，避免构造 3x3 临时外积矩阵
            term = (1.0 - 5.0 * s2) * r_o + (2.0 * k_dot_r - 10.0 * s * x) * k_hat
            term[0] += (35.0 * s2 - 5.0) * x - 10.0 * s * k_dot_r
            accel_o = scale * term

        return DisturbanceOutput(
            force_accel_o=np.asarray(accel_o, dtype=np.float64),
            torque_b=np.zeros(3, dtype=np.float64),
        )


@dataclass(frozen=True, slots=True)
class GravityGradientDisturbance:
    """刚体重力梯度力矩模型。

    公式：
        tau_gg = (3 mu / R^3) * r_hat_b × (J r_hat_b)
    其中 R_o = R_t + r_o 为追踪星地心矢径在 LVLH 系投影，
    r_hat_b = C_ob^T (R_o / ||R_o||) 为其在本体系中的单位方向矢量。
    """

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def evaluate(
        self,
        t: float,
        state: State6DOF,
        config: MicroSatConfig,
        cmd: ControlCommand,
    ) -> DisturbanceOutput:
        del t, cmd
        orbit = config.orbit
        r_geo_o = np.array(
            [
                orbit.radius_m + float(state.r_o[0]),
                float(state.r_o[1]),
                float(state.r_o[2]),
            ],
            dtype=np.float64,
        )
        r_norm = float(np.linalg.norm(r_geo_o))
        if r_norm <= 0.0:
            raise ValueError("追踪星地心矢径模长必须严格大于 0。")

        r_hat_o = r_geo_o / r_norm
        c_ob = quat_to_dcm(quat_normalize(np.asarray(state.q_ob, dtype=np.float64)))
        r_hat_b = c_ob.T @ r_hat_o

        factor = 3.0 * orbit.mu / (r_norm**3)
        tau_gg = factor * np.cross(r_hat_b, config.inertia @ r_hat_b)
        return DisturbanceOutput(
            force_accel_o=np.zeros(3, dtype=np.float64),
            torque_b=np.asarray(tau_gg, dtype=np.float64),
        )


@dataclass(slots=True)
class PeriodicExternalDisturbance:
    """正弦/余弦周期复合外扰力加速度与外扰力矩（含可选时间窗突加阶跃/脉冲与随机相位）。

    周期波形：
        d(t) = bias + amp * (0.7 * sin(w * t + phi) + 0.3 * cos(2 * w * t + phi))
    在 `step_start_s` 定义的时间窗内叠加阶跃/脉冲分量。
    """

    force_accel_amp_o: Sequence[float] | Vec3 = (1.0e-3, 1.0e-3, 1.0e-3)
    force_accel_bias_o: Sequence[float] | Vec3 = (0.0, 0.0, 0.0)
    torque_amp_b: Sequence[float] | Vec3 = (5.0e-4, 5.0e-4, 5.0e-4)
    torque_bias_b: Sequence[float] | Vec3 = (0.0, 0.0, 0.0)
    force_freq_rad_s: Sequence[float] | Vec3 = (0.05, 0.07, 0.03)
    torque_freq_rad_s: Sequence[float] | Vec3 = (0.06, 0.08, 0.04)
    phase_force_rad: Sequence[float] | Vec3 = (0.0, 0.0, 0.0)
    phase_torque_rad: Sequence[float] | Vec3 = (0.0, 0.0, 0.0)
    step_start_s: float | None = None
    step_duration_s: float | None = None
    step_force_accel_o: Sequence[float] | Vec3 = (0.0, 0.0, 0.0)
    step_torque_b: Sequence[float] | Vec3 = (0.0, 0.0, 0.0)
    randomize_phase: bool = True

    _f_amp: Vec3 = field(init=False, repr=False)
    _f_bias: Vec3 = field(init=False, repr=False)
    _t_amp: Vec3 = field(init=False, repr=False)
    _t_bias: Vec3 = field(init=False, repr=False)
    _f_freq: Vec3 = field(init=False, repr=False)
    _t_freq: Vec3 = field(init=False, repr=False)
    _base_phase_f: Vec3 = field(init=False, repr=False)
    _base_phase_t: Vec3 = field(init=False, repr=False)
    _phase_f: Vec3 = field(init=False, repr=False)
    _phase_t: Vec3 = field(init=False, repr=False)
    _step_f: Vec3 = field(init=False, repr=False)
    _step_t: Vec3 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._f_amp = _as_vec3(self.force_accel_amp_o, "force_accel_amp_o")
        self._f_bias = _as_vec3(self.force_accel_bias_o, "force_accel_bias_o")
        self._t_amp = _as_vec3(self.torque_amp_b, "torque_amp_b")
        self._t_bias = _as_vec3(self.torque_bias_b, "torque_bias_b")
        self._f_freq = _as_vec3(self.force_freq_rad_s, "force_freq_rad_s")
        self._t_freq = _as_vec3(self.torque_freq_rad_s, "torque_freq_rad_s")
        self._base_phase_f = _as_vec3(self.phase_force_rad, "phase_force_rad")
        self._base_phase_t = _as_vec3(self.phase_torque_rad, "phase_torque_rad")
        self._phase_f = self._base_phase_f.copy()
        self._phase_t = self._base_phase_t.copy()
        self._step_f = _as_vec3(self.step_force_accel_o, "step_force_accel_o")
        self._step_t = _as_vec3(self.step_torque_b, "step_torque_b")

        if self.step_duration_s is not None and self.step_duration_s < 0.0:
            raise ValueError(f"step_duration_s 不能为负，实际为 {self.step_duration_s}。")

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """重置周期扰动相位：提供 `rng` 且 `randomize_phase=True` 时在 `[0, 2*pi)` 随机采样。"""
        if rng is not None and self.randomize_phase:
            self._phase_f = rng.uniform(0.0, 2.0 * math.pi, size=3).astype(np.float64)
            self._phase_t = rng.uniform(0.0, 2.0 * math.pi, size=3).astype(np.float64)
        else:
            self._phase_f = self._base_phase_f.copy()
            self._phase_t = self._base_phase_t.copy()

    def _in_step_window(self, t: float) -> bool:
        if self.step_start_s is None:
            return False
        if t < self.step_start_s:
            return False
        if self.step_duration_s is None:
            return True
        return t < (self.step_start_s + self.step_duration_s)

    def evaluate(
        self,
        t: float,
        state: State6DOF,
        config: MicroSatConfig,
        cmd: ControlCommand,
    ) -> DisturbanceOutput:
        del state, config, cmd
        t_val = float(t)

        arg_f = self._f_freq * t_val + self._phase_f
        arg_t = self._t_freq * t_val + self._phase_t
        force_accel = self._f_bias + self._f_amp * (
            0.7 * np.sin(arg_f) + 0.3 * np.cos(2.0 * arg_f)
        )
        torque = self._t_bias + self._t_amp * (
            0.7 * np.sin(arg_t) + 0.3 * np.cos(2.0 * arg_t)
        )

        if self._in_step_window(t_val):
            force_accel = force_accel + self._step_f
            torque = torque + self._step_t

        return DisturbanceOutput(
            force_accel_o=np.asarray(force_accel, dtype=np.float64),
            torque_b=np.asarray(torque, dtype=np.float64),
        )


@dataclass(frozen=True, slots=True)
class TargetManeuverDisturbance:
    """工况四：目标星机动加速度在追踪星相对运动中的等效摄动 `-a_target(t)`。

    若目标星在 LVLH 系产生机动加速度 `a_target(t)` [m/s^2]，则追踪星相对加速度方程
    受到等效外扰加速度 `f_d = -a_target(t)`，外扰力矩为零。

    支持两种构造方式：
    - 提供自定义函数 `accel_fn(t) -> a_target(t)`；
    - 或使用内置参数化时间窗阶跃/正弦机动模型（`target_accel_o`、`start_s`、`duration_s`）。
    """

    target_accel_o: Sequence[float] | Vec3 = (0.0, 2.0e-3, 0.0)
    start_s: float = 0.0
    duration_s: float | None = None
    sin_amp_o: Sequence[float] | Vec3 = (0.0, 0.0, 0.0)
    sin_freq_rad_s: float = 0.0
    accel_fn: TargetAccelFn | None = None

    _a_const: Vec3 = field(init=False, repr=False)
    _a_sin: Vec3 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.duration_s is not None and self.duration_s < 0.0:
            raise ValueError(f"duration_s 不能为负，实际为 {self.duration_s}。")
        object.__setattr__(self, "_a_const", _as_vec3(self.target_accel_o, "target_accel_o"))
        object.__setattr__(self, "_a_sin", _as_vec3(self.sin_amp_o, "sin_amp_o"))

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def _is_active(self, t: float) -> bool:
        if t < self.start_s:
            return False
        if self.duration_s is None:
            return True
        return t < (self.start_s + self.duration_s)

    def evaluate(
        self,
        t: float,
        state: State6DOF,
        config: MicroSatConfig,
        cmd: ControlCommand,
    ) -> DisturbanceOutput:
        del state, config, cmd
        t_val = float(t)

        if self.accel_fn is not None:
            a_target = np.asarray(self.accel_fn(t_val), dtype=np.float64)
            if a_target.shape != (3,):
                raise ValueError(f"accel_fn(t) 返回形状必须为 (3,)，实际为 {a_target.shape}。")
            return DisturbanceOutput(
                force_accel_o=-a_target,
                torque_b=np.zeros(3, dtype=np.float64),
            )

        if not self._is_active(t_val):
            return DisturbanceOutput.zero()

        tau = t_val - self.start_s
        a_target = self._a_const + self._a_sin * math.sin(self.sin_freq_rad_s * tau)
        return DisturbanceOutput(
            force_accel_o=np.asarray(-a_target, dtype=np.float64),
            torque_b=np.zeros(3, dtype=np.float64),
        )


@dataclass(frozen=True, slots=True)
class CompositeDisturbance:
    """不可变摄动组合器：线性叠加任意多个 `DisturbanceModel` 实例。"""

    models: tuple[DisturbanceModel, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", tuple(self.models))

    @classmethod
    def of(cls, *models: DisturbanceModel) -> CompositeDisturbance:
        """便捷变参构造器：`CompositeDisturbance.of(d1, d2, ...)`。"""
        return cls(models=models)

    def __len__(self) -> int:
        return len(self.models)

    def __iter__(self) -> Iterator[DisturbanceModel]:
        return iter(self.models)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        for model in self.models:
            model.reset(rng)

    def evaluate(
        self,
        t: float,
        state: State6DOF,
        config: MicroSatConfig,
        cmd: ControlCommand,
    ) -> DisturbanceOutput:
        total = DisturbanceOutput.zero()
        for model in self.models:
            total = total + model.evaluate(t, state, config, cmd)
        return total
