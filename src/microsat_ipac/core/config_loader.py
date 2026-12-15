"""分层 YAML 配置加载器与强类型物理参数校验视图。"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

type ConfigDict = dict[str, Any]
type Mat3 = NDArray[np.float64]
type Vec6 = NDArray[np.float64]

__all__ = [
    "ActuatorParams",
    "ConfigCycleError",
    "ConfigDict",
    "ConfigError",
    "ConfigValidationError",
    "Mat3",
    "OrbitParams",
    "PhysicalConfig",
    "SimulationParams",
    "SpacecraftParams",
    "Vec6",
    "apply_dotted_overrides",
    "deep_merge",
    "load_config",
    "load_physical_config",
    "parse_physical_config",
    "validate_inertia_matrix",
]


class ConfigError(ValueError):
    """配置加载或校验失败时的基础异常。"""


class ConfigCycleError(ConfigError):
    """检测到 YAML `_base_` 循环继承时抛出的异常。"""


class ConfigValidationError(ConfigError):
    """配置结构缺失或物理参数违反自洽约束时抛出的异常。"""


def _ensure_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigValidationError(
            f"参数 '{name}' 必须为数值类型，实际为 {type(value).__name__}。"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ConfigValidationError(f"参数 '{name}' 必须为有限实数，实际为 {result}。")
    return result


def _ensure_positive_float(value: Any, name: str) -> float:
    result = _ensure_finite_float(value, name)
    if result <= 0.0:
        raise ConfigValidationError(f"参数 '{name}' 必须严格大于 0，实际为 {result}。")
    return result


def _ensure_non_negative_float(value: Any, name: str) -> float:
    result = _ensure_finite_float(value, name)
    if result < 0.0:
        raise ConfigValidationError(f"参数 '{name}' 不能为负数，实际为 {result}。")
    return result


def _ensure_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigValidationError(f"参数 '{name}' 必须为整数，实际为 {type(value).__name__}。")
    if value < 0:
        raise ConfigValidationError(f"参数 '{name}' 不能为负数，实际为 {value}。")
    return value


def _require_mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    if key not in parent:
        raise ConfigValidationError(f"缺少必需的配置段 '{key}'。")
    section = parent[key]
    if not isinstance(section, Mapping):
        raise ConfigValidationError(
            f"配置段 '{key}' 必须为映射表，实际为 {type(section).__name__}。"
        )
    return section


def _require_key(section: Mapping[str, Any], key: str, section_name: str) -> Any:
    if key not in section:
        raise ConfigValidationError(f"配置段 '{section_name}' 缺少必需键 '{key}'。")
    return section[key]


def validate_inertia_matrix(inertia: ArrayLike, *, sym_atol: float = 1e-12) -> Mat3:
    """校验 3×3 转动惯量矩阵的对称性、严格正定性（SPD）及特征值刚体三角不等式。"""
    try:
        arr = np.array(inertia, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError("转动惯量矩阵无法转换为 float64 数值数组。") from exc

    if arr.shape != (3, 3):
        raise ConfigValidationError(f"转动惯量矩阵形状必须为 (3, 3)，实际为 {arr.shape}。")
    if not bool(np.all(np.isfinite(arr))):
        raise ConfigValidationError("转动惯量矩阵包含 NaN 或 Inf 非法数值。")
    if not bool(np.allclose(arr, arr.T, rtol=0.0, atol=sym_atol)):
        raise ConfigValidationError(f"转动惯量矩阵必须对称（atol={sym_atol}）。")

    # 在已通过对称校验的前提下计算实对称特征值（升序排列：I_1 <= I_2 <= I_3）
    eigvals = np.linalg.eigvalsh(0.5 * (arr + arr.T))
    if float(eigvals[0]) <= 0.0:
        raise ConfigValidationError(
            f"转动惯量矩阵必须严格正定（SPD），实际特征值为 {eigvals.tolist()}。"
        )
    if float(eigvals[0] + eigvals[1]) <= float(eigvals[2]):
        raise ConfigValidationError(
            "转动惯量主矩不满足刚体物理三角不等式 (I_1 + I_2 > I_3)，"
            f"实际特征值为 {eigvals.tolist()}。"
        )

    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class SpacecraftParams:
    """微纳卫星本体质量与转动惯量强类型不可变视图。"""

    mass_kg: float
    inertia: Mat3
    name: str = "microsat_12u"
    payload_boresight_b: tuple[float, float, float] = (1.0, 0.0, 0.0)
    inv_inertia: Mat3 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mass = _ensure_positive_float(self.mass_kg, "spacecraft.mass_kg")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigValidationError("参数 'spacecraft.name' 必须为非空字符串。")
        valid_inertia = validate_inertia_matrix(self.inertia)
        inv_inertia = np.linalg.inv(valid_inertia).astype(np.float64, copy=False)
        inv_inertia.setflags(write=False)

        if len(self.payload_boresight_b) != 3:
            raise ConfigValidationError(
                "参数 'spacecraft.payload_boresight_b' 必须为 3 维单位矢量。"
            )
        boresight = tuple(
            _ensure_finite_float(comp, f"spacecraft.payload_boresight_b[{idx}]")
            for idx, comp in enumerate(self.payload_boresight_b)
        )
        norm = math.sqrt(boresight[0] ** 2 + boresight[1] ** 2 + boresight[2] ** 2)
        if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ConfigValidationError(
                f"参数 'spacecraft.payload_boresight_b' 必须为单位矢量，实际模长为 {norm:.6f}。"
            )

        object.__setattr__(self, "mass_kg", mass)
        object.__setattr__(self, "inertia", valid_inertia)
        object.__setattr__(self, "inv_inertia", inv_inertia)
        object.__setattr__(self, "payload_boresight_b", boresight)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpacecraftParams):
            return NotImplemented
        return (
            self.name == other.name
            and self.mass_kg == other.mass_kg
            and self.payload_boresight_b == other.payload_boresight_b
            and bool(np.array_equal(self.inertia, other.inertia))
        )


@dataclass(frozen=True, slots=True)
class OrbitParams:
    """参考圆轨道强类型不可变视图。"""

    altitude_m: float
    mu: float
    r_earth: float
    j2: float
    inclination_deg: float = 97.4
    arg_lat0_rad: float = 0.0

    def __post_init__(self) -> None:
        altitude_m = _ensure_positive_float(self.altitude_m, "orbit.altitude_m")
        mu = _ensure_positive_float(self.mu, "orbit.mu")
        r_earth = _ensure_positive_float(self.r_earth, "orbit.r_earth")
        j2 = _ensure_non_negative_float(self.j2, "orbit.j2")
        inclination_deg = _ensure_finite_float(self.inclination_deg, "orbit.inclination_deg")
        if not (0.0 <= inclination_deg <= 180.0):
            raise ConfigValidationError(
                f"参数 'orbit.inclination_deg' 必须位于 [0, 180] 度，实际为 {inclination_deg}。"
            )
        arg_lat0_rad = _ensure_finite_float(self.arg_lat0_rad, "orbit.arg_lat0_rad")

        object.__setattr__(self, "altitude_m", altitude_m)
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "r_earth", r_earth)
        object.__setattr__(self, "j2", j2)
        object.__setattr__(self, "inclination_deg", inclination_deg)
        object.__setattr__(self, "arg_lat0_rad", arg_lat0_rad)

    @property
    def altitude_km(self) -> float:
        """参考轨道高度 [km]。"""
        return self.altitude_m / 1000.0

    @property
    def radius_m(self) -> float:
        """参考圆轨道地心半径 R_t [m]。"""
        return self.r_earth + self.altitude_m

    @property
    def mean_motion(self) -> float:
        """参考圆轨道平均角速度 n [rad/s]。"""
        return math.sqrt(self.mu / (self.radius_m**3))

    @property
    def orbital_period_s(self) -> float:
        """参考圆轨道周期 [s]。"""
        return 2.0 * math.pi / self.mean_motion

    @property
    def inclination_rad(self) -> float:
        """轨道倾角 [rad]。"""
        return math.radians(self.inclination_deg)


@dataclass(frozen=True, slots=True)
class ActuatorParams:
    """三轴微推力器与微飞轮对称硬饱和上限强类型不可变视图。"""

    force_max_n: float
    torque_max_nm: float

    def __post_init__(self) -> None:
        force_max_n = _ensure_positive_float(self.force_max_n, "actuators.force_max_n")
        torque_max_nm = _ensure_positive_float(self.torque_max_nm, "actuators.torque_max_nm")
        object.__setattr__(self, "force_max_n", force_max_n)
        object.__setattr__(self, "torque_max_nm", torque_max_nm)

    @property
    def u_max_vec6(self) -> Vec6:
        """6 维执行器对称上限矢量 [Fx, Fy, Fz, taux, tauy, tauz]。"""
        return np.array(
            [self.force_max_n] * 3 + [self.torque_max_nm] * 3,
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class SimulationParams:
    """双速率数值积分与仿真时序强类型不可变视图。"""

    integrator: str
    dt_physics: float
    dt_control: float
    duration_s: float
    seed: int
    substeps: int = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.integrator, str) or not self.integrator.strip():
            raise ConfigValidationError("参数 'simulation.integrator' 必须为非空字符串。")
        dt_physics = _ensure_positive_float(self.dt_physics, "simulation.dt_physics")
        dt_control = _ensure_positive_float(self.dt_control, "simulation.dt_control")
        duration_s = _ensure_positive_float(self.duration_s, "simulation.duration_s")
        seed = _ensure_non_negative_int(self.seed, "simulation.seed")

        if dt_control < dt_physics:
            raise ConfigValidationError(
                f"控制周期 dt_control ({dt_control}) 不能小于物理步长 dt_physics ({dt_physics})。"
            )
        substeps = round(dt_control / dt_physics)
        if substeps < 1 or not math.isclose(
            substeps * dt_physics, dt_control, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ConfigValidationError(
                f"控制周期 dt_control ({dt_control}) 必须为 dt_physics ({dt_physics}) 的整数倍。"
            )

        object.__setattr__(self, "integrator", self.integrator.strip().lower())
        object.__setattr__(self, "dt_physics", dt_physics)
        object.__setattr__(self, "dt_control", dt_control)
        object.__setattr__(self, "duration_s", duration_s)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "substeps", substeps)


@dataclass(frozen=True, slots=True)
class PhysicalConfig:
    """汇总卫星本体、轨道、执行器与仿真时序的不可变物理配置聚合视图。"""

    spacecraft: SpacecraftParams
    orbit: OrbitParams
    actuators: ActuatorParams
    simulation: SimulationParams


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> ConfigDict:
    """递归深合并两份配置映射，返回全新字典且不修改任何输入对象。"""
    merged: ConfigDict = copy.deepcopy(dict(base))
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(existing, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_dotted_overrides(
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> ConfigDict:
    """按点分键路径（如 `simulation.seed`）覆写配置，返回全新字典。"""
    updated: ConfigDict = copy.deepcopy(dict(config))
    for dotted_key, value in overrides.items():
        if not isinstance(dotted_key, str) or not dotted_key.strip():
            raise ConfigValidationError("覆写键路径必须为非空字符串。")
        parts = dotted_key.split(".")
        if any(not part for part in parts):
            raise ConfigValidationError(f"非法的点分覆写路径：'{dotted_key}'。")

        cursor: ConfigDict = updated
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if nxt is None:
                new_node: ConfigDict = {}
                cursor[part] = new_node
                cursor = new_node
            elif isinstance(nxt, dict):
                cursor = nxt
            else:
                raise ConfigValidationError(
                    f"覆写路径 '{dotted_key}' 的中间节点 '{part}' 不是映射表。"
                )
        cursor[parts[-1]] = copy.deepcopy(value)
    return updated


def _parse_base_entries(raw_base: Any, source_path: Path) -> list[str]:
    if isinstance(raw_base, str):
        if not raw_base.strip():
            raise ConfigValidationError(
                f"配置文件 '{source_path}' 的 '_base_' 字段不能为空白字符串。"
            )
        return [raw_base]
    if isinstance(raw_base, Sequence) and not isinstance(raw_base, bytes | bytearray):
        entries: list[str] = []
        for item in raw_base:
            if not isinstance(item, str) or not item.strip():
                raise ConfigValidationError(
                    f"配置文件 '{source_path}' 的 '_base_' 列表项必须为非空字符串。"
                )
            entries.append(item)
        return entries
    raise ConfigValidationError(
        f"配置文件 '{source_path}' 的 '_base_' 字段必须为字符串或字符串列表。"
    )


def _collect_layers_postorder(
    resolved_path: Path,
    chain: tuple[Path, ...],
    visited: set[Path],
    layers: list[ConfigDict],
) -> None:
    """按后序 DFS 收集去重后的原始配置差量层，既防循环继承又避免菱形多继承回写。"""
    if resolved_path in chain:
        cycle_path = " -> ".join(str(p) for p in (*chain, resolved_path))
        raise ConfigCycleError(f"检测到 YAML '_base_' 循环继承：{cycle_path}")
    if resolved_path in visited:
        return
    if not resolved_path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{resolved_path}")

    raw_doc: Any = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw_doc, dict):
        raise ConfigValidationError(
            f"配置文件 '{resolved_path}' 根节点必须为 YAML 映射表，"
            f"实际为 {type(raw_doc).__name__}。"
        )

    current: ConfigDict = copy.deepcopy(raw_doc)
    raw_base = current.pop("_base_", None)
    if raw_base is not None:
        next_chain = (*chain, resolved_path)
        for base_ref in _parse_base_entries(raw_base, resolved_path):
            base_path = (resolved_path.parent / base_ref).resolve()
            _collect_layers_postorder(base_path, next_chain, visited, layers)

    visited.add(resolved_path)
    layers.append(current)


def load_config(
    config_path: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> ConfigDict:
    """加载指定 YAML 配置并按后序拓扑合并全部 `_base_` 继承链，防循环与菱形覆盖。"""
    resolved = Path(config_path).resolve()
    visited: set[Path] = set()
    layers: list[ConfigDict] = []
    _collect_layers_postorder(resolved, (), visited, layers)

    merged: ConfigDict = {}
    for layer in layers:
        merged = deep_merge(merged, layer)
    if overrides:
        return apply_dotted_overrides(merged, overrides)
    return merged


def parse_physical_config(config: Mapping[str, Any]) -> PhysicalConfig:
    """将合并后的 YAML 字典解析并强校验为不可变物理参数视图集合。"""
    sc_sec = _require_mapping(config, "spacecraft")
    orbit_sec = _require_mapping(config, "orbit")
    act_sec = _require_mapping(config, "actuators")
    sim_sec = _require_mapping(config, "simulation")

    raw_boresight = sc_sec.get("payload_boresight_b", (1.0, 0.0, 0.0))
    if (
        not isinstance(raw_boresight, Sequence)
        or isinstance(raw_boresight, str | bytes | bytearray)
        or len(raw_boresight) != 3
    ):
        raise ConfigValidationError("参数 'spacecraft.payload_boresight_b' 必须为长度为 3 的序列。")
    boresight = (
        _ensure_finite_float(raw_boresight[0], "spacecraft.payload_boresight_b[0]"),
        _ensure_finite_float(raw_boresight[1], "spacecraft.payload_boresight_b[1]"),
        _ensure_finite_float(raw_boresight[2], "spacecraft.payload_boresight_b[2]"),
    )

    spacecraft = SpacecraftParams(
        name=sc_sec.get("name", "microsat_12u"),
        mass_kg=_require_key(sc_sec, "mass_kg", "spacecraft"),
        inertia=_require_key(sc_sec, "inertia", "spacecraft"),
        payload_boresight_b=boresight,
    )
    orbit = OrbitParams(
        altitude_m=_require_key(orbit_sec, "altitude_m", "orbit"),
        mu=_require_key(orbit_sec, "mu", "orbit"),
        r_earth=_require_key(orbit_sec, "r_earth", "orbit"),
        j2=_require_key(orbit_sec, "j2", "orbit"),
        inclination_deg=orbit_sec.get("inclination_deg", 97.4),
        arg_lat0_rad=orbit_sec.get("arg_lat0_rad", 0.0),
    )
    actuators = ActuatorParams(
        force_max_n=_require_key(act_sec, "force_max_n", "actuators"),
        torque_max_nm=_require_key(act_sec, "torque_max_nm", "actuators"),
    )
    simulation = SimulationParams(
        integrator=_require_key(sim_sec, "integrator", "simulation"),
        dt_physics=_require_key(sim_sec, "dt_physics", "simulation"),
        dt_control=_require_key(sim_sec, "dt_control", "simulation"),
        duration_s=_require_key(sim_sec, "duration_s", "simulation"),
        seed=_require_key(sim_sec, "seed", "simulation"),
    )

    return PhysicalConfig(
        spacecraft=spacecraft,
        orbit=orbit,
        actuators=actuators,
        simulation=simulation,
    )


def load_physical_config(
    config_path: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> PhysicalConfig:
    """加载 YAML 配置并直接返回经物理自洽校验的强类型 `PhysicalConfig`。"""
    return parse_physical_config(load_config(config_path, overrides=overrides))
