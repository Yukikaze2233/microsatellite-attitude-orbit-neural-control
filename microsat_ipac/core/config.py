"""不可变物理、执行器、仿真时序与归一化器配置契约（无缝桥接 M0 `config_loader.py`）。"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from microsat_ipac.core.config_loader import (
    ConfigValidationError,
    PhysicalConfig,
    load_config,
    parse_physical_config,
    validate_inertia_matrix,
)
from microsat_ipac.core.types import J2_EARTH, MU_EARTH, R_EARTH, Mat3, Vec3, Vec6


def _check_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigValidationError(
            f"参数 '{name}' 必须为数值类型，实际为 {type(value).__name__}。"
        )
    out = float(value)
    if not math.isfinite(out):
        raise ConfigValidationError(f"参数 '{name}' 必须为有限实数，实际为 {out}。")
    return out


def _check_positive(value: float, name: str) -> float:
    out = _check_finite(value, name)
    if out <= 0.0:
        raise ConfigValidationError(f"参数 '{name}' 必须严格大于 0，实际为 {out}。")
    return out


def _check_non_negative(value: float, name: str) -> float:
    out = _check_finite(value, name)
    if out < 0.0:
        raise ConfigValidationError(f"参数 '{name}' 不能为负数，实际为 {out}。")
    return out


@dataclass(frozen=True, slots=True)
class OrbitConfig:
    """参考圆轨道不可变配置（默认对齐表 1：500 km 太阳同步近地圆轨道）。"""

    altitude_m: float = 500_000.0
    inclination_rad: float = math.radians(97.4)
    arg_lat0_rad: float = 0.0
    mu: float = MU_EARTH
    r_earth: float = R_EARTH
    j2: float = J2_EARTH

    def __post_init__(self) -> None:
        altitude_m = _check_positive(self.altitude_m, "orbit.altitude_m")
        inclination_rad = _check_finite(self.inclination_rad, "orbit.inclination_rad")
        if not (0.0 <= inclination_rad <= math.pi):
            raise ConfigValidationError(
                f"参数 'orbit.inclination_rad' 必须位于 [0, pi]，实际为 {inclination_rad}。"
            )
        arg_lat0_rad = _check_finite(self.arg_lat0_rad, "orbit.arg_lat0_rad")
        mu = _check_positive(self.mu, "orbit.mu")
        r_earth = _check_positive(self.r_earth, "orbit.r_earth")
        j2 = _check_non_negative(self.j2, "orbit.j2")

        object.__setattr__(self, "altitude_m", altitude_m)
        object.__setattr__(self, "inclination_rad", inclination_rad)
        object.__setattr__(self, "arg_lat0_rad", arg_lat0_rad)
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "r_earth", r_earth)
        object.__setattr__(self, "j2", j2)

    @property
    def altitude_km(self) -> float:
        """参考轨道高度 [km]。"""
        return self.altitude_m / 1000.0

    @property
    def radius_m(self) -> float:
        """参考圆轨道地心半径 ``R_t = R_earth + h_0`` [m]。"""
        return self.r_earth + self.altitude_m

    @property
    def mean_motion(self) -> float:
        """参考圆轨道平均角速度 ``n = sqrt(mu / R_t^3)`` [rad/s]。"""
        return math.sqrt(self.mu / (self.radius_m**3))

    @property
    def orbital_period_s(self) -> float:
        """参考圆轨道周期 ``T = 2*pi / n`` [s]。"""
        return 2.0 * math.pi / self.mean_motion

    @property
    def inclination_deg(self) -> float:
        """轨道倾角 [deg]。"""
        return math.degrees(self.inclination_rad)

    @property
    def omega_o(self) -> Vec3:
        """LVLH 轨道系相对惯性系的角速度矢量 ``[0, 0, n]^T`` [rad/s]（R×V=H 右手系）。"""
        return np.array([0.0, 0.0, self.mean_motion], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ActuatorLimits:
    """三轴微推力器与微飞轮对称硬饱和上限配置。"""

    force_max_n: float = 0.5
    torque_max_nm: float = 0.02

    def __post_init__(self) -> None:
        force_max = _check_positive(self.force_max_n, "actuators.force_max_n")
        torque_max = _check_positive(self.torque_max_nm, "actuators.torque_max_nm")
        object.__setattr__(self, "force_max_n", force_max)
        object.__setattr__(self, "torque_max_nm", torque_max)

    @property
    def u_max_vec6(self) -> Vec6:
        """六维执行器对称上限矢量 ``[F_max, F_max, F_max, tau_max, tau_max, tau_max]``。"""
        return np.array(
            [self.force_max_n] * 3 + [self.torque_max_nm] * 3,
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class SimTimingConfig:
    """双速率 ZOH 仿真步长契约（强校验 ``dt_ctrl`` 为 ``dt_phys`` 整数倍）。"""

    dt_phys: float = 0.05
    dt_ctrl: float = 0.20
    substeps: int = field(init=False)

    def __post_init__(self) -> None:
        dt_phys = _check_positive(self.dt_phys, "timing.dt_phys")
        dt_ctrl = _check_positive(self.dt_ctrl, "timing.dt_ctrl")
        if dt_ctrl < dt_phys:
            raise ConfigValidationError(
                f"控制周期 dt_ctrl ({dt_ctrl}) 不能小于物理积分步长 dt_phys ({dt_phys})。"
            )
        substeps = round(dt_ctrl / dt_phys)
        if substeps < 1 or not math.isclose(
            substeps * dt_phys, dt_ctrl, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ConfigValidationError(
                f"控制周期 dt_ctrl ({dt_ctrl}) 必须为物理步长 dt_phys ({dt_phys}) 的整数倍。"
            )
        object.__setattr__(self, "dt_phys", dt_phys)
        object.__setattr__(self, "dt_ctrl", dt_ctrl)
        object.__setattr__(self, "substeps", substeps)


@dataclass(frozen=True, slots=True)
class NormalizerConfig:
    """式 (4) 15/18 维归一化状态特征尺度与裁剪阈值配置。"""

    l0_m: float = 50.0
    v0_mps: float = 0.5
    omega0_rad_s: float = 0.2
    a0_mps2: float = 0.02
    obs_clip: float = 10.0

    def __post_init__(self) -> None:
        l0_m = _check_positive(self.l0_m, "normalizer.l0_m")
        v0_mps = _check_positive(self.v0_mps, "normalizer.v0_mps")
        omega0_rad_s = _check_positive(self.omega0_rad_s, "normalizer.omega0_rad_s")
        a0_mps2 = _check_positive(self.a0_mps2, "normalizer.a0_mps2")
        obs_clip = _check_positive(self.obs_clip, "normalizer.obs_clip")
        object.__setattr__(self, "l0_m", l0_m)
        object.__setattr__(self, "v0_mps", v0_mps)
        object.__setattr__(self, "omega0_rad_s", omega0_rad_s)
        object.__setattr__(self, "a0_mps2", a0_mps2)
        object.__setattr__(self, "obs_clip", obs_clip)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> NormalizerConfig:
        """由 YAML 映射表构造 ``NormalizerConfig``。"""
        return cls(
            l0_m=data.get("l0_m", 50.0),
            v0_mps=data.get("v0_mps", 0.5),
            omega0_rad_s=data.get("omega0_rad_s", 0.2),
            a0_mps2=data.get("a0_mps2", 0.02),
            obs_clip=data.get("obs_clip", 10.0),
        )


@dataclass(frozen=True, slots=True)
class ObservationConfig:
    """式 (3) 光学载荷视场锥（FOV）与有效观测距离带几何约束配置（单一真源）。"""

    fov_half_angle_deg: float = 15.0
    range_min_m: float = 20.0
    range_max_m: float = 200.0

    def __post_init__(self) -> None:
        fov_deg = _check_positive(self.fov_half_angle_deg, "observation.fov_half_angle_deg")
        if fov_deg >= 180.0:
            raise ConfigValidationError(
                f"参数 'observation.fov_half_angle_deg' 必须小于 180°，实际为 {fov_deg}。"
            )
        r_min = _check_positive(self.range_min_m, "observation.range_min_m")
        r_max = _check_positive(self.range_max_m, "observation.range_max_m")
        if r_min >= r_max:
            raise ConfigValidationError(
                f"有效观测距离下限 ({r_min}) 必须严格小于上限 ({r_max})。"
            )
        object.__setattr__(self, "fov_half_angle_deg", fov_deg)
        object.__setattr__(self, "range_min_m", r_min)
        object.__setattr__(self, "range_max_m", r_max)

    @property
    def fov_half_angle_rad(self) -> float:
        """光学载荷视场半角 [rad]。"""
        return math.radians(self.fov_half_angle_deg)

    def is_in_fov(self, pointing_err_rad: float) -> bool:
        """判断当前视线指向误差是否位于视场锥内。"""
        return float(pointing_err_rad) <= self.fov_half_angle_rad

    def is_in_range(self, range_m: float) -> bool:
        """判断当前星间距离是否位于有效观测距离带内。"""
        r_val = float(range_m)
        return self.range_min_m <= r_val <= self.range_max_m

    def is_observed(self, pointing_err_rad: float, range_m: float) -> bool:
        """同时满足视场角与有效观测距离带约束时返回 True。"""
        return self.is_in_fov(pointing_err_rad) and self.is_in_range(range_m)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ObservationConfig:
        """由 YAML 映射表构造 ``ObservationConfig``。"""
        return cls(
            fov_half_angle_deg=data.get("fov_half_angle_deg", 15.0),
            range_min_m=data.get("range_min_m", 20.0),
            range_max_m=data.get("range_max_m", 200.0),
        )


def _default_inertia() -> Mat3:
    return np.diag([0.16, 0.20, 0.24]).astype(np.float64)


@dataclass(frozen=True, slots=True)
class MicroSatConfig:
    """微纳卫星 6-DOF 仿真核心不可变物理配置（预计算只读 ``inv_inertia`` 缓存）。"""

    mass_kg: float = 16.0
    inertia: Mat3 = field(default_factory=_default_inertia)
    orbit: OrbitConfig = field(default_factory=OrbitConfig)
    actuators: ActuatorLimits = field(default_factory=ActuatorLimits)
    timing: SimTimingConfig = field(default_factory=SimTimingConfig)
    payload_boresight_b: tuple[float, float, float] = (1.0, 0.0, 0.0)
    name: str = "microsat_12u"
    inv_inertia: Mat3 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mass_kg = _check_positive(self.mass_kg, "spacecraft.mass_kg")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigValidationError("参数 'spacecraft.name' 必须为非空字符串。")

        valid_inertia = validate_inertia_matrix(self.inertia)
        inv_inertia = np.linalg.inv(valid_inertia).astype(np.float64, copy=False)
        inv_inertia.setflags(write=False)

        if len(self.payload_boresight_b) != 3:
            raise ConfigValidationError(
                "参数 'spacecraft.payload_boresight_b' 必须为长度为 3 的单位矢量。"
            )
        boresight = tuple(
            _check_finite(comp, f"spacecraft.payload_boresight_b[{idx}]")
            for idx, comp in enumerate(self.payload_boresight_b)
        )
        b_norm = math.sqrt(boresight[0] ** 2 + boresight[1] ** 2 + boresight[2] ** 2)
        if not math.isclose(b_norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ConfigValidationError(
                f"参数 'spacecraft.payload_boresight_b' 必须为单位矢量，实际模长为 {b_norm:.6f}。"
            )

        object.__setattr__(self, "mass_kg", mass_kg)
        object.__setattr__(self, "inertia", valid_inertia)
        object.__setattr__(self, "inv_inertia", inv_inertia)
        object.__setattr__(self, "payload_boresight_b", boresight)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MicroSatConfig):
            return NotImplemented
        return (
            self.name == other.name
            and self.mass_kg == other.mass_kg
            and self.orbit == other.orbit
            and self.actuators == other.actuators
            and self.timing == other.timing
            and self.payload_boresight_b == other.payload_boresight_b
            and bool(np.array_equal(self.inertia, other.inertia))
        )

    @property
    def u_max_vec6(self) -> Vec6:
        """转发执行器 6 维对称硬饱和上限矢量。"""
        return self.actuators.u_max_vec6

    @property
    def boresight_b(self) -> Vec3:
        """光学有效载荷视轴在本体系中的单位方向矢量（float64 (3,)）。"""
        return np.array(self.payload_boresight_b, dtype=np.float64)

    def with_perturbation(
        self,
        mass_scale: float = 1.0,
        inertia_scale: float | Vec3 | Sequence[float] = 1.0,
        offdiag_delta: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> MicroSatConfig:
        """返回施加质量/惯量比例摄动与对称非对角惯量积摄动后的全新不可变配置。

        三轴矢量缩放采用保正定对称合同变换 ``D @ J @ D``（``D = diag(sqrt(s))``），
        同时重新校验 SPD 与刚体主矩三角不等式并刷新只读 ``inv_inertia`` 缓存。
        """
        m_scale = _check_positive(mass_scale, "mass_scale")
        new_mass = self.mass_kg * m_scale

        if isinstance(inertia_scale, bool):
            raise ConfigValidationError("参数 'inertia_scale' 不能为布尔值。")
        if isinstance(inertia_scale, int | float):
            s_val = _check_positive(float(inertia_scale), "inertia_scale")
            j_perturbed = np.array(self.inertia * s_val, dtype=np.float64, copy=True)
        else:
            s_arr = np.asarray(inertia_scale, dtype=np.float64)
            if s_arr.shape != (3,):
                raise ConfigValidationError(
                    f"矢量形式 'inertia_scale' 形状必须为 (3,)，实际为 {s_arr.shape}。"
                )
            if not bool(np.all(np.isfinite(s_arr))) or bool(np.any(s_arr <= 0.0)):
                raise ConfigValidationError(
                    f"矢量形式 'inertia_scale' 所有分量必须为有限正数，实际为 {s_arr.tolist()}。"
                )
            diag_sqrt = np.diag(np.sqrt(s_arr))
            j_perturbed = (diag_sqrt @ self.inertia @ diag_sqrt).astype(np.float64, copy=True)

        if len(offdiag_delta) != 3:
            raise ConfigValidationError(
                "参数 'offdiag_delta' 必须为三元组 (d_xy, d_xz, d_yz)，"
                f"实际长度为 {len(offdiag_delta)}。"
            )
        d_xy = _check_finite(offdiag_delta[0], "offdiag_delta[0]")
        d_xz = _check_finite(offdiag_delta[1], "offdiag_delta[1]")
        d_yz = _check_finite(offdiag_delta[2], "offdiag_delta[2]")
        j_perturbed[0, 1] += d_xy
        j_perturbed[1, 0] += d_xy
        j_perturbed[0, 2] += d_xz
        j_perturbed[2, 0] += d_xz
        j_perturbed[1, 2] += d_yz
        j_perturbed[2, 1] += d_yz

        return MicroSatConfig(
            mass_kg=new_mass,
            inertia=j_perturbed,
            orbit=self.orbit,
            actuators=self.actuators,
            timing=self.timing,
            payload_boresight_b=self.payload_boresight_b,
            name=self.name,
        )

    @classmethod
    def from_physical_config(cls, phys: PhysicalConfig) -> MicroSatConfig:
        """由既有 M0 `config_loader.PhysicalConfig` 无缝桥接构造 `MicroSatConfig`。"""
        orbit = OrbitConfig(
            altitude_m=phys.orbit.altitude_m,
            inclination_rad=phys.orbit.inclination_rad,
            arg_lat0_rad=phys.orbit.arg_lat0_rad,
            mu=phys.orbit.mu,
            r_earth=phys.orbit.r_earth,
            j2=phys.orbit.j2,
        )
        actuators = ActuatorLimits(
            force_max_n=phys.actuators.force_max_n,
            torque_max_nm=phys.actuators.torque_max_nm,
        )
        timing = SimTimingConfig(
            dt_phys=phys.simulation.dt_physics,
            dt_ctrl=phys.simulation.dt_control,
        )
        return cls(
            mass_kg=phys.spacecraft.mass_kg,
            inertia=phys.spacecraft.inertia,
            orbit=orbit,
            actuators=actuators,
            timing=timing,
            payload_boresight_b=phys.spacecraft.payload_boresight_b,
            name=phys.spacecraft.name,
        )

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        *,
        overrides: Mapping[str, Any] | None = None,
    ) -> MicroSatConfig:
        """加载分层 YAML 配置文件并解析为强类型不可变 `MicroSatConfig`。"""
        merged = load_config(config_path, overrides=overrides)
        if "simulation" in merged:
            return cls.from_physical_config(parse_physical_config(merged))

        # 兼容直接使用 timing.{dt_phys, dt_ctrl} 段落的配置文件
        sc_sec = merged.get("spacecraft", {})
        orb_sec = merged.get("orbit", {})
        act_sec = merged.get("actuators", {})
        tim_sec = merged.get("timing", {})
        if not isinstance(sc_sec, Mapping) or not isinstance(orb_sec, Mapping):
            raise ConfigValidationError("YAML 缺少合法的 spacecraft 或 orbit 配置段。")
        if not isinstance(act_sec, Mapping) or not isinstance(tim_sec, Mapping):
            raise ConfigValidationError("YAML 缺少合法的 actuators 或 timing 配置段。")

        inc_rad = (
            float(orb_sec["inclination_rad"])
            if "inclination_rad" in orb_sec
            else math.radians(float(orb_sec.get("inclination_deg", 97.4)))
        )
        raw_boresight = sc_sec.get("payload_boresight_b", (1.0, 0.0, 0.0))
        if (
            not isinstance(raw_boresight, Sequence)
            or isinstance(raw_boresight, str | bytes | bytearray)
            or len(raw_boresight) != 3
        ):
            raise ConfigValidationError("参数 'spacecraft.payload_boresight_b' 必须为 3 元序列。")
        boresight = (
            float(raw_boresight[0]),
            float(raw_boresight[1]),
            float(raw_boresight[2]),
        )
        return cls(
            mass_kg=sc_sec.get("mass_kg", 16.0),
            inertia=np.asarray(sc_sec.get("inertia", _default_inertia()), dtype=np.float64),
            orbit=OrbitConfig(
                altitude_m=orb_sec.get("altitude_m", 500_000.0),
                inclination_rad=inc_rad,
                arg_lat0_rad=orb_sec.get("arg_lat0_rad", 0.0),
                mu=orb_sec.get("mu", MU_EARTH),
                r_earth=orb_sec.get("r_earth", R_EARTH),
                j2=orb_sec.get("j2", J2_EARTH),
            ),
            actuators=ActuatorLimits(
                force_max_n=act_sec.get("force_max_n", 0.5),
                torque_max_nm=act_sec.get("torque_max_nm", 0.02),
            ),
            timing=SimTimingConfig(
                dt_phys=tim_sec.get("dt_phys", tim_sec.get("dt_physics", 0.05)),
                dt_ctrl=tim_sec.get("dt_ctrl", tim_sec.get("dt_control", 0.20)),
            ),
            payload_boresight_b=boresight,
            name=sc_sec.get("name", "microsat_12u"),
        )


__all__ = [
    "ActuatorLimits",
    "MicroSatConfig",
    "NormalizerConfig",
    "ObservationConfig",
    "OrbitConfig",
    "SimTimingConfig",
]
