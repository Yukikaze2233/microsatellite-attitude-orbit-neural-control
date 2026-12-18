"""Layer 5 黄金四方统一评测引擎（单套闭环驱动 PD / SMC / MPC / RL 与 LVLH / Dual-ECI 双底座）。

核心架构保障：
- 零 PyTorch 硬依赖：评测经典控制器（``pd`` / ``smc`` / ``mpc``）时不导入 ``torch`` 或
  ``microsat_ipac.training``；仅在加载 ``rl_policy`` 检查点时按需延迟导入；
- 零作弊隔离：控制器始终只接收标称 ``MicroSatConfig``，真实质量/惯量摄动与多源外扰仅注入
  ``Plant``，且多控制器在同一种子下经历完全一致的随机化配对样本；
- 公平测速：可选轻量预热后，仅用 ``time.perf_counter()`` 精确包裹 ``controller.compute(...)``。
"""

from __future__ import annotations

import importlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# 导入 Layer 2 controllers 以确保 pd / smc / mpc 完成全局注册（零 PyTorch 依赖）
import microsat_ipac.controllers as _controllers  # noqa: F401
from microsat_ipac.controllers.base import BaseController
from microsat_ipac.controllers.cbf_safety_filter import build_safety_filter
from microsat_ipac.core.config import ActuatorLimits, MicroSatConfig, ObservationConfig
from microsat_ipac.core.config_loader import (
    ConfigValidationError,
    load_config,
    parse_physical_config,
)
from microsat_ipac.core.models import ControlCommand, State6DOF, compute_tracking_error
from microsat_ipac.core.protocols import Controller, DisturbanceModel, EvasionPolicy, Plant
from microsat_ipac.core.quaternion import axis_angle_to_quat, euler_zyx_to_quat, quat_mul
from microsat_ipac.core.registry import build_controller
from microsat_ipac.dynamics.disturbances import (
    CompositeDisturbance,
    GravityGradientDisturbance,
    J2RelativeDisturbance,
    PeriodicExternalDisturbance,
    TargetManeuverDisturbance,
    ZeroDisturbance,
)
from microsat_ipac.dynamics.eci_dual import DualEciPlant
from microsat_ipac.dynamics.evasion import (
    CompositeEvasion,
    EvasionDisturbance,
    NullEvasion,
    PulsedEvasion,
    PulseWindow,
    RuleBasedReactiveEvasion,
    WeavingEvasion,
)
from microsat_ipac.dynamics.plant import MicroSatPlant
from microsat_ipac.evaluation.metrics import (
    BenchmarkSummaryRow,
    EpisodeMetrics,
    aggregate_episode_metrics,
    compute_episode_metrics,
)
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance

__all__ = [
    "BenchmarkMatrixResult",
    "BenchmarkRunner",
    "ControllerSpec",
    "EpisodeResult",
    "EpisodeTrace",
    "ScenarioMetadata",
]

_DEFAULT_CONFIGS_DIR: Path = Path(__file__).resolve().parents[2] / "configs"


@dataclass(frozen=True, slots=True)
class ControllerSpec:
    """控制器构建规格（统一封装经典控制器与按需延迟加载的 RL 策略检查点）。"""

    name: str
    kind: str = ""
    params: Mapping[str, Any] | None = None
    checkpoint_path: Path | None = None
    device: str = "cpu"
    safety_filter: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ControllerSpec.name 不能为空。")
        resolved_kind = self.kind.strip().lower() if self.kind.strip() else (
            "rl_policy" if self.checkpoint_path is not None else self.name.strip().lower()
        )
        object.__setattr__(self, "kind", resolved_kind)
        if self.checkpoint_path is not None:
            object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))

    @classmethod
    def from_name(
        cls,
        name: str,
        *,
        params: Mapping[str, Any] | None = None,
        safety_filter: str | None = None,
    ) -> ControllerSpec:
        """由经典控制器注册名（``pd`` / ``smc`` / ``mpc``）构造规格。"""
        clean = name.strip().lower()
        return cls(name=clean, kind=clean, params=params, safety_filter=safety_filter)

    @classmethod
    def from_checkpoint(
        cls,
        name: str,
        checkpoint_path: str | Path,
        *,
        device: str = "cpu",
        safety_filter: str | None = None,
    ) -> ControllerSpec:
        """由发行推理权重 ``.pt`` 构造 ``rl_policy`` 规格。"""
        return cls(
            name=name.strip(),
            kind="rl_policy",
            checkpoint_path=Path(checkpoint_path),
            device=device,
            safety_filter=safety_filter,
        )


@dataclass(frozen=True, slots=True)
class EpisodeTrace:
    """单回合闭环仿真时序轨迹容器（供指标计算、落盘与 300 DPI 论文画图器消费）。"""

    controller_name: str
    scenario_id: str
    t: NDArray[np.float64]
    r_o: NDArray[np.float64]
    pos_err_m: NDArray[np.float64]
    pointing_err_deg: NDArray[np.float64]
    range_m: NDArray[np.float64]
    force_b: NDArray[np.float64]
    torque_b: NDArray[np.float64]
    is_observed: NDArray[np.bool_]
    r_d: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    cpu_ms: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    seed: int = 42


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """单回合完整评测输出（时序轨迹 + 不可变定量指标真源）。"""

    trace: EpisodeTrace
    metrics: EpisodeMetrics


@dataclass(frozen=True, slots=True)
class ScenarioMetadata:
    """场景静态元信息（供出图标题、视场约束线与饱和上限标注复用）。"""

    scenario_id: str
    scenario_name: str
    orbit_model: str
    duration_s: float
    monte_carlo_runs: int
    obs_cfg: ObservationConfig
    limits: ActuatorLimits


@dataclass(frozen=True, slots=True)
class BenchmarkMatrixResult:
    """多工况 × 多控制器评测矩阵聚合结果。"""

    rows: list[BenchmarkSummaryRow]
    traces_by_scenario: dict[str, dict[str, EpisodeTrace]]
    scenarios: dict[str, ScenarioMetadata]


def _corrupt_state(
    state: State6DOF,
    noise_cfg: Mapping[str, Any],
    rng: np.random.Generator,
) -> State6DOF:
    """为闭环导航量测叠加可复现高斯传感器噪声（控制器仅见噪声量测，物理与指标仍用真值）。"""
    if not noise_cfg or not bool(noise_cfg.get("enabled", True)):
        return state
    pos_std = float(noise_cfg.get("pos_std_m", 0.0))
    vel_std = float(noise_cfg.get("vel_std_mps", 0.0))
    att_std_rad = math.radians(float(noise_cfg.get("att_std_deg", 0.0)))
    omega_std = float(noise_cfg.get("omega_std_rad_s", 0.0))
    if pos_std <= 0.0 and vel_std <= 0.0 and att_std_rad <= 0.0 and omega_std <= 0.0:
        return state

    r_meas = state.r_o + (rng.normal(0.0, pos_std, size=3) if pos_std > 0.0 else 0.0)
    v_meas = state.v_o + (rng.normal(0.0, vel_std, size=3) if vel_std > 0.0 else 0.0)
    if att_std_rad > 0.0:
        axis = rng.normal(size=3)
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        q_meas = quat_mul(state.q_ob, axis_angle_to_quat(axis, float(rng.normal(0.0, att_std_rad))))
    else:
        q_meas = state.q_ob
    w_meas = state.omega_b + (rng.normal(0.0, omega_std, size=3) if omega_std > 0.0 else 0.0)
    return State6DOF(r_o=r_meas, v_o=v_meas, q_ob=q_meas, omega_b=w_meas)


def _apply_actuator_fault(
    cmd: ControlCommand,
    fault_cfg: Mapping[str, Any],
    t_cur: float,
    limits: ActuatorLimits,
) -> ControlCommand:
    """按工况配置在指定时刻注入推力器/飞轮效能衰减故障（对所有控制器盲注入）。"""
    if not fault_cfg or not bool(fault_cfg.get("enabled", True)):
        return cmd
    start_s = float(fault_cfg.get("start_s", 0.0))
    if t_cur < start_s:
        return cmd
    f_scale = np.asarray(_as_vec3_tuple(fault_cfg.get("force_scale"), (1.0, 1.0, 1.0)))
    t_scale = np.asarray(_as_vec3_tuple(fault_cfg.get("torque_scale"), (1.0, 1.0, 1.0)))
    return ControlCommand(
        force_b=cmd.force_b * f_scale,
        torque_b=cmd.torque_b * t_scale,
        force_saturated=cmd.force_saturated,
        torque_saturated=cmd.torque_saturated,
    ).clip(limits)


def _as_vec3_tuple(raw: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if raw is None:
        return default
    if isinstance(raw, int | float) and not isinstance(raw, bool):
        val = float(raw)
        return (val, val, val)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"期望 3 维数值向量，实际形状为 {arr.shape}。")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _sample_perturbed_config(
    nominal_cfg: MicroSatConfig,
    pert_cfg: Mapping[str, Any],
    rng: np.random.Generator,
) -> MicroSatConfig:
    """依据 YAML ``perturbation`` 段为单次 MC 回合采样保正定（SPD）真实质量与惯量配置。"""
    m_range = pert_cfg.get("mass_scale_range", [1.0, 1.0])
    j_range = pert_cfg.get("inertia_scale_range", [1.0, 1.0])
    off_ratio = float(pert_cfg.get("offdiag_perturbation_ratio", 0.0))

    m_lo, m_hi = float(m_range[0]), float(m_range[1])
    j_lo, j_hi = float(j_range[0]), float(j_range[1])
    if (
        math.isclose(m_lo, 1.0)
        and math.isclose(m_hi, 1.0)
        and math.isclose(j_lo, 1.0)
        and math.isclose(j_hi, 1.0)
        and math.isclose(off_ratio, 0.0)
    ):
        return nominal_cfg

    for _ in range(16):
        m_scale = float(rng.uniform(m_lo, m_hi))
        j_scales = rng.uniform(j_lo, j_hi, size=3)
        off_scale = abs(off_ratio) * 0.01
        offdiag = (
            float(rng.uniform(-off_scale, off_scale)),
            float(rng.uniform(-off_scale, off_scale)),
            float(rng.uniform(-off_scale, off_scale)),
        )
        try:
            return nominal_cfg.with_perturbation(
                mass_scale=m_scale,
                inertia_scale=j_scales,
                offdiag_delta=offdiag,
            )
        except ConfigValidationError:
            continue
    return nominal_cfg


def _build_initial_state(
    guidance: CoupledLOSGuidance,
    scenario_cfg: Mapping[str, Any],
) -> State6DOF:
    """在标称参考初态上叠加 YAML ``scenario.initial_error`` 位姿与速度初始偏差。"""
    nom = guidance.nominal_initial_state(0.0)
    err_sec = scenario_cfg.get("initial_error")
    if not isinstance(err_sec, Mapping):
        return nom

    dr = np.asarray(err_sec.get("position_o_m", (0.0, 0.0, 0.0)), dtype=np.float64)
    dv = np.asarray(err_sec.get("velocity_o_mps", (0.0, 0.0, 0.0)), dtype=np.float64)
    euler_deg = _as_vec3_tuple(err_sec.get("attitude_euler_deg"), (0.0, 0.0, 0.0))
    domega = np.asarray(err_sec.get("omega_b_rad_s", (0.0, 0.0, 0.0)), dtype=np.float64)

    q_pert = euler_zyx_to_quat(
        math.radians(euler_deg[0]),
        math.radians(euler_deg[1]),
        math.radians(euler_deg[2]),
    )
    return State6DOF(
        r_o=nom.r_o + dr,
        v_o=nom.v_o + dv,
        q_ob=quat_mul(nom.q_ob, q_pert),
        omega_b=nom.omega_b + domega,
    )


def _build_evasion_policy(
    evasion_cfg: Mapping[str, Any],
    rng: np.random.Generator,
) -> EvasionPolicy:
    """根据 YAML ``evasion`` 配置段装配目标星主动规避策略。"""
    if not evasion_cfg:
        return NullEvasion()

    mode = str(evasion_cfg.get("mode", "none")).strip().lower()
    a_min = float(evasion_cfg.get("accel_min_mps2", 0.005))
    a_max = float(evasion_cfg.get("accel_max_mps2", 0.015))
    trig_range = float(evasion_cfg.get("trigger_range_m", 180.0))
    start_s = float(evasion_cfg.get("start_s", 30.0))
    switch_period_s = float(evasion_cfg.get("switch_period_s", 45.0))

    policy: EvasionPolicy
    match mode:
        case "none" | "null":
            policy = NullEvasion()
        case "pulsed":
            dur = float(evasion_cfg.get("duration_s", 30.0))
            accel = _as_vec3_tuple(evasion_cfg.get("accel_o_mps2"), (0.004, 0.008, -0.003))
            policy = PulsedEvasion(
                windows=(PulseWindow(start_s, dur, np.asarray(accel, dtype=np.float64)),),
                max_accel_mps2=a_max,
            )
        case "weaving":
            policy = WeavingEvasion(
                amplitude_o=(0.45 * a_max, 0.65 * a_max, 0.35 * a_max),
                start_s=start_s,
                max_accel_mps2=a_max,
                randomize_phase=bool(evasion_cfg.get("randomize_phase", False)),
            )
        case "reactive":
            policy = RuleBasedReactiveEvasion(
                accel_min_mps2=a_min,
                accel_max_mps2=a_max,
                trigger_range_m=trig_range,
                start_s=start_s,
                switch_period_s=switch_period_s,
            )
        case "reactive_mixed":
            reactive = RuleBasedReactiveEvasion(
                accel_min_mps2=a_min,
                accel_max_mps2=0.85 * a_max,
                trigger_range_m=trig_range,
                start_s=start_s,
                switch_period_s=switch_period_s,
            )
            weaving = WeavingEvasion(
                amplitude_o=(0.25 * a_max, 0.35 * a_max, 0.20 * a_max),
                start_s=start_s,
                max_accel_mps2=a_max,
                randomize_phase=bool(evasion_cfg.get("randomize_phase", True)),
            )
            policy = CompositeEvasion((reactive, weaving), max_accel_mps2=a_max)
        case _:
            raise ValueError(f"不支持的目标规避模式 '{mode}'。")

    policy.reset(rng)
    return policy


def _build_disturbance_model(
    dist_cfg: Mapping[str, Any],
    plant_cfg: MicroSatConfig,
    evasion: EvasionPolicy,
    *,
    is_dual_eci: bool,
    rng: np.random.Generator,
) -> DisturbanceModel:
    """由 YAML ``disturbances`` 配置组装复合空间环境摄动与外扰模型（防止 ECI 下 J2 重复计入）。"""
    models: list[DisturbanceModel] = []
    if bool(dist_cfg.get("enable_j2", False)) and not is_dual_eci:
        models.append(J2RelativeDisturbance())

    if bool(dist_cfg.get("enable_gravity_gradient", False)):
        models.append(GravityGradientDisturbance())

    enable_periodic = bool(dist_cfg.get("enable_periodic_external", False))
    enable_step = bool(dist_cfg.get("enable_step_disturbance", False))
    if enable_periodic or enable_step:
        mass = plant_cfg.mass_kg
        f_amp_n = (
            _as_vec3_tuple(dist_cfg.get("periodic_force_amp_n"), (0.008, 0.008, 0.006))
            if enable_periodic
            else (0.0, 0.0, 0.0)
        )
        t_amp_nm = (
            _as_vec3_tuple(dist_cfg.get("periodic_torque_amp_nm"), (0.0008, 0.0008, 0.0006))
            if enable_periodic
            else (0.0, 0.0, 0.0)
        )
        freq = _as_vec3_tuple(dist_cfg.get("periodic_freq_rad_s"), (0.05, 0.05, 0.05))

        step_start: float | None = None
        step_dur: float | None = None
        step_f_accel = (0.0, 0.0, 0.0)
        step_t_nm = (0.0, 0.0, 0.0)
        if enable_step:
            step_start = float(dist_cfg.get("step_start_s", 60.0))
            step_dur = float(dist_cfg.get("step_duration_s", 20.0))
            sf_n = _as_vec3_tuple(dist_cfg.get("step_force_n"), (0.03, -0.02, 0.015))
            step_f_accel = (sf_n[0] / mass, sf_n[1] / mass, sf_n[2] / mass)
            step_t_nm = _as_vec3_tuple(dist_cfg.get("step_torque_nm"), (0.002, -0.0015, 0.001))

        ext = PeriodicExternalDisturbance(
            force_accel_amp_o=(f_amp_n[0] / mass, f_amp_n[1] / mass, f_amp_n[2] / mass),
            torque_amp_b=t_amp_nm,
            force_freq_rad_s=freq,
            torque_freq_rad_s=freq,
            step_start_s=step_start,
            step_duration_s=step_dur,
            step_force_accel_o=step_f_accel,
            step_torque_b=step_t_nm,
            randomize_phase=True,
        )
        ext.reset(rng)
        models.append(ext)

    if bool(dist_cfg.get("enable_target_maneuver", False)) and (
        isinstance(evasion, NullEvasion) or "target_maneuver_accel_o_mps2" in dist_cfg
    ):
        models.append(
            TargetManeuverDisturbance(
                target_accel_o=_as_vec3_tuple(
                    dist_cfg.get("target_maneuver_accel_o_mps2"), (0.004, 0.008, -0.003)
                ),
                start_s=float(dist_cfg.get("target_maneuver_start_s", 40.0)),
                duration_s=float(dist_cfg.get("target_maneuver_duration_s", 30.0)),
            )
        )

    if not is_dual_eci and not isinstance(evasion, NullEvasion):
        models.append(EvasionDisturbance(evasion))

    return CompositeDisturbance(tuple(models)) if models else ZeroDisturbance()


def _build_rl_policy_controller(
    nominal_cfg: MicroSatConfig,
    *,
    checkpoint_path: Path,
    name: str | None = None,
    device: str = "cpu",
) -> Controller:
    """按需延迟加载 Layer 4 神经网络策略控制器，保证经典评测路径零 PyTorch 导入。"""
    try:
        torch_mod = importlib.import_module("torch")
        policy_mod = importlib.import_module("microsat_ipac.training.policy_controller")
    except ImportError as exc:
        raise RuntimeError(
            "加载 rl_policy 检查点需要 PyTorch 及 microsat_ipac.training 模块支持。"
        ) from exc

    if device.strip().lower() == "cpu":
        torch_mod.set_num_threads(1)

    ctrl = policy_mod.PolicyController(
        sat_cfg=nominal_cfg,
        checkpoint_path=checkpoint_path,
        device=device,
        name=name,
    )
    if not isinstance(ctrl, Controller):
        raise TypeError(f"PolicyController 实例未实现 Controller 协议: {type(ctrl).__name__}")
    return ctrl


class BenchmarkRunner:
    """黄金四方统一闭环评测引擎：一套仿真循环公平评测 PD / SMC / MPC / 残差 RL。"""

    def __init__(
        self,
        *,
        configs_dir: str | Path | None = None,
        warmup_steps: int = 5,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps 不能为负，实际为 {warmup_steps}。")
        self._configs_dir: Path = (
            Path(configs_dir).resolve() if configs_dir is not None else _DEFAULT_CONFIGS_DIR
        )
        self._warmup_steps: int = int(warmup_steps)

    @property
    def configs_dir(self) -> Path:
        return self._configs_dir

    def resolve_scenario_path(self, scenario: str | Path) -> Path:
        """将场景短名（如 ``s1_nominal``）或 YAML 文件路径解析为绝对路径。"""
        raw = Path(scenario)
        if raw.is_file():
            return raw.resolve()
        stem = str(scenario).strip()
        if stem.endswith((".yaml", ".yml")):
            candidate = self._configs_dir / "scenarios" / stem
        else:
            candidate = self._configs_dir / "scenarios" / f"{stem}.yaml"
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"找不到场景配置文件 '{scenario}'（已检索：{candidate}）。")

    def load_scenario_metadata(
        self,
        scenario: str | Path,
        *,
        duration_s: float | None = None,
        orbit_model: str | None = None,
    ) -> ScenarioMetadata:
        """加载场景元信息（工况名、轨道底座类型、视场约束与饱和上限）。"""
        cfg_dict = load_config(self.resolve_scenario_path(scenario))
        phys = parse_physical_config(cfg_dict)
        sc_sec: Mapping[str, Any] = cfg_dict.get("scenario", {})
        resolved_id = str(sc_sec.get("id", Path(scenario).stem))
        resolved_name = str(sc_sec.get("name", resolved_id))
        resolved_orbit = (
            str(sc_sec.get("orbit_model", "lvlh")).strip().lower()
            if orbit_model is None
            else orbit_model.strip().lower()
        )
        return ScenarioMetadata(
            scenario_id=resolved_id,
            scenario_name=resolved_name,
            orbit_model=resolved_orbit,
            duration_s=float(duration_s if duration_s is not None else phys.simulation.duration_s),
            monte_carlo_runs=max(1, int(sc_sec.get("monte_carlo_runs", 1))),
            obs_cfg=ObservationConfig.from_mapping(cfg_dict.get("observation", {})),
            limits=ActuatorLimits(
                force_max_n=phys.actuators.force_max_n,
                torque_max_nm=phys.actuators.torque_max_nm,
            ),
        )

    def _load_classic_params(self, kind: str) -> Mapping[str, Any]:
        algo_yaml = self._configs_dir / "algo" / f"{kind}.yaml"
        if not algo_yaml.is_file():
            return {}
        cfg_dict = load_config(algo_yaml)
        algo_sec = cfg_dict.get("algo", {})
        if isinstance(algo_sec, Mapping):
            params = algo_sec.get("params", {})
            if isinstance(params, Mapping):
                return params
        return {}

    def build_controller(
        self,
        spec: str | ControllerSpec | Controller,
        nominal_cfg: MicroSatConfig,
        *,
        obs_cfg: ObservationConfig | None = None,
    ) -> tuple[str, Controller]:
        """由控制器短名、``ControllerSpec`` 或已构造实例解析 ``(display_name, controller)``。"""
        if isinstance(spec, Controller):
            return spec.name, spec
        ctrl_spec = ControllerSpec.from_name(spec) if isinstance(spec, str) else spec

        if ctrl_spec.kind == "rl_policy" or ctrl_spec.checkpoint_path is not None:
            if ctrl_spec.checkpoint_path is None:
                raise ValueError(
                    f"控制器 '{ctrl_spec.name}' 为 rl_policy 但未提供 checkpoint_path。"
                )
            ctrl = _build_rl_policy_controller(
                nominal_cfg,
                checkpoint_path=ctrl_spec.checkpoint_path,
                name=ctrl_spec.name,
                device=ctrl_spec.device,
            )
        else:
            params = (
                ctrl_spec.params
                if ctrl_spec.params is not None
                else self._load_classic_params(ctrl_spec.kind)
            )
            ctrl = build_controller(ctrl_spec.kind, nominal_cfg, params)

        if ctrl_spec.safety_filter is not None:
            if not isinstance(ctrl, BaseController):
                raise TypeError(
                    f"控制器 '{ctrl_spec.name}' 非 BaseController 子类，无法挂载安全滤子。"
                )
            ctrl.set_safety_filter(
                build_safety_filter(ctrl_spec.safety_filter, nominal_cfg, obs_cfg=obs_cfg)
            )
        return ctrl_spec.name, ctrl

    def _assemble_episode(
        self,
        cfg_dict: Mapping[str, Any],
        *,
        seed: int,
        orbit_model: str | None = None,
    ) -> tuple[MicroSatConfig, Plant, CoupledLOSGuidance, State6DOF, ObservationConfig]:
        phys = parse_physical_config(cfg_dict)
        nominal_cfg = MicroSatConfig.from_physical_config(phys)
        obs_cfg = ObservationConfig.from_mapping(cfg_dict.get("observation", {}))

        sc_sec: Mapping[str, Any] = cfg_dict.get("scenario", {})
        dist_sec: Mapping[str, Any] = cfg_dict.get("disturbances", {})
        pert_sec: Mapping[str, Any] = cfg_dict.get("perturbation", {})
        evasion_sec: Mapping[str, Any] = cfg_dict.get("evasion", {})

        resolved_orbit = (
            str(sc_sec.get("orbit_model", "lvlh")).strip().lower()
            if orbit_model is None
            else orbit_model.strip().lower()
        )
        is_dual_eci = resolved_orbit in {"dual_eci", "eci"}
        if not is_dual_eci and resolved_orbit not in {"lvlh", "virtual_lvlh"}:
            raise ValueError(
                f"不支持的 orbit_model '{resolved_orbit}'，可选 'lvlh' 或 'dual_eci'。"
            )

        rng = np.random.default_rng(seed)
        guidance_sec = dict(cfg_dict.get("guidance", {}))
        guidance_sec.setdefault("use_state_los", True)
        guidance = CoupledLOSGuidance.from_config(nominal_cfg, guidance_sec)
        guidance.reset(rng)

        initial_state = _build_initial_state(guidance, sc_sec)
        plant_cfg = _sample_perturbed_config(nominal_cfg, pert_sec, rng)
        evasion = _build_evasion_policy(evasion_sec, rng)
        disturbance = _build_disturbance_model(
            dist_sec,
            plant_cfg,
            evasion,
            is_dual_eci=is_dual_eci,
            rng=rng,
        )

        plant: Plant
        if is_dual_eci:
            enable_j2 = bool(dist_sec.get("enable_j2", True))
            eci_plant = DualEciPlant(
                config=plant_cfg,
                disturbance=disturbance,
                evasion=evasion,
                enable_j2=enable_j2,
            )
            eci_plant.reset_orbit(initial_state, t0=0.0)
            plant = eci_plant
        else:
            plant = MicroSatPlant(config=plant_cfg, disturbance=disturbance)

        return nominal_cfg, plant, guidance, initial_state, obs_cfg

    def run_episode(
        self,
        controller: Controller | str | ControllerSpec,
        scenario: str | Path,
        *,
        seed: int | None = None,
        duration_s: float | None = None,
        orbit_model: str | None = None,
    ) -> EpisodeResult:
        """在指定工况与随机种子下运行单回合闭环仿真并返回轨迹与全量定量指标。"""
        scenario_path = self.resolve_scenario_path(scenario)
        cfg_dict = load_config(scenario_path)
        phys = parse_physical_config(cfg_dict)
        sc_sec: Mapping[str, Any] = cfg_dict.get("scenario", {})
        scenario_id = str(sc_sec.get("id", scenario_path.stem))

        run_seed = int(phys.simulation.seed if seed is None else seed)
        run_duration = float(phys.simulation.duration_s if duration_s is None else duration_s)
        if not math.isfinite(run_duration) or run_duration <= 0.0:
            raise ValueError(f"duration_s 必须为有限正数，实际为 {run_duration}。")

        nominal_cfg, plant, guidance, initial_state, obs_cfg = self._assemble_episode(
            cfg_dict,
            seed=run_seed,
            orbit_model=orbit_model,
        )
        ctrl_name, ctrl_inst = self.build_controller(controller, nominal_cfg, obs_cfg=obs_cfg)

        dt_ctrl = nominal_cfg.timing.dt_ctrl
        n_steps = max(1, round(run_duration / dt_ctrl))
        active_limits = plant.config.actuators

        # 轻量预热（消除首次矩阵/JIT/算子冷启动毛刺，不计入正式耗时）
        if self._warmup_steps > 0:
            ctrl_inst.reset()
            ref0 = guidance.compute_reference(0.0, initial_state)
            for _ in range(self._warmup_steps):
                _ = ctrl_inst.compute(initial_state, ref0, 0.0)

        ctrl_inst.reset()
        state = initial_state
        noise_sec: Mapping[str, Any] = cfg_dict.get("sensor_noise", {})
        fault_sec: Mapping[str, Any] = cfg_dict.get("actuator_fault", {})
        sensor_rng = np.random.default_rng(run_seed + 10_007)

        t_arr = np.empty(n_steps, dtype=np.float64)
        r_o_arr = np.empty((n_steps, 3), dtype=np.float64)
        r_d_arr = np.empty((n_steps, 3), dtype=np.float64)
        pos_err_arr = np.empty(n_steps, dtype=np.float64)
        pt_err_arr = np.empty(n_steps, dtype=np.float64)
        range_arr = np.empty(n_steps, dtype=np.float64)
        force_arr = np.empty((n_steps, 3), dtype=np.float64)
        torque_arr = np.empty((n_steps, 3), dtype=np.float64)
        obs_arr = np.empty(n_steps, dtype=np.bool_)
        cpu_arr = np.empty(n_steps, dtype=np.float64)
        f_sat_arr = np.empty(n_steps, dtype=np.bool_)
        t_sat_arr = np.empty(n_steps, dtype=np.bool_)

        for k in range(n_steps):
            t_cur = k * dt_ctrl
            meas_state = _corrupt_state(state, noise_sec, sensor_rng)
            ref = guidance.compute_reference(t_cur, meas_state)

            # 严格只计 controller.compute(...) 单步耗时，保证 PD / SMC / MPC / NN 测速公平
            t_start = time.perf_counter()
            cmd = ctrl_inst.compute(meas_state, ref, t_cur)
            cpu_arr[k] = (time.perf_counter() - t_start) * 1000.0

            cmd_clipped = cmd.clip(active_limits)
            cmd_applied = _apply_actuator_fault(cmd_clipped, fault_sec, t_cur, active_limits)
            next_state, _ = plant.step_control(state, cmd_applied, t_cur)
            t_next = (k + 1) * dt_ctrl

            ref_next = guidance.compute_reference(t_next, next_state)
            err_next = compute_tracking_error(
                next_state, ref_next, boresight_b=nominal_cfg.boresight_b
            )

            pos_err = float(np.linalg.norm(err_next.e_r))
            pt_deg = math.degrees(err_next.pointing_err_rad)
            rng_m = float(np.linalg.norm(next_state.r_o))

            t_arr[k] = t_next
            r_o_arr[k] = next_state.r_o
            r_d_arr[k] = ref_next.r_d
            pos_err_arr[k] = pos_err
            pt_err_arr[k] = pt_deg
            range_arr[k] = rng_m
            force_arr[k] = cmd_applied.force_b
            torque_arr[k] = cmd_applied.torque_b
            obs_arr[k] = obs_cfg.is_observed(err_next.pointing_err_rad, rng_m)
            f_sat_arr[k] = cmd.force_saturated or bool(
                np.any(np.abs(cmd_applied.force_b) >= active_limits.force_max_n - 1e-6)
            )
            t_sat_arr[k] = cmd.torque_saturated or bool(
                np.any(np.abs(cmd_applied.torque_b) >= active_limits.torque_max_nm - 1e-6)
            )
            state = next_state

        trace = EpisodeTrace(
            controller_name=ctrl_name,
            scenario_id=scenario_id,
            t=t_arr,
            r_o=r_o_arr,
            r_d=r_d_arr,
            pos_err_m=pos_err_arr,
            pointing_err_deg=pt_err_arr,
            range_m=range_arr,
            force_b=force_arr,
            torque_b=torque_arr,
            is_observed=obs_arr,
            cpu_ms=cpu_arr,
            seed=run_seed,
        )
        metrics = compute_episode_metrics(
            pos_err_m=pos_err_arr,
            pointing_err_deg=pt_err_arr,
            range_m=range_arr,
            force_b=force_arr,
            torque_b=torque_arr,
            cpu_ms=cpu_arr,
            dt_ctrl=dt_ctrl,
            mass_kg=plant.config.mass_kg,
            limits=active_limits,
            obs_cfg=obs_cfg,
            is_observed=obs_arr,
            force_saturated=f_sat_arr,
            torque_saturated=t_sat_arr,
        )
        return EpisodeResult(trace=trace, metrics=metrics)

    def run_scenario(
        self,
        controllers: Sequence[str | ControllerSpec | Controller],
        scenario: str | Path,
        *,
        duration_s: float | None = None,
        seeds: Sequence[int] | None = None,
        max_mc_runs: int | None = None,
        orbit_model: str | None = None,
    ) -> tuple[list[BenchmarkSummaryRow], dict[str, EpisodeTrace]]:
        """在单个场景上评测任意控制器列表（自动处理 ``s3_robust_dr`` 多组配对 MC 种子）。"""
        if not controllers:
            raise ValueError("controllers 不能为空。")

        scenario_path = self.resolve_scenario_path(scenario)
        cfg_dict = load_config(scenario_path)
        phys = parse_physical_config(cfg_dict)
        meta = self.load_scenario_metadata(
            scenario_path, duration_s=duration_s, orbit_model=orbit_model
        )

        if seeds is not None:
            run_seeds = [int(s) for s in seeds]
        else:
            mc_count = meta.monte_carlo_runs
            if max_mc_runs is not None:
                mc_count = min(mc_count, max(1, int(max_mc_runs)))
            base_seed = int(phys.simulation.seed)
            run_seeds = [base_seed + idx for idx in range(mc_count)]

        rows: list[BenchmarkSummaryRow] = []
        traces: dict[str, EpisodeTrace] = {}
        for ctrl in controllers:
            ep_metrics: list[EpisodeMetrics] = []
            first_trace: EpisodeTrace | None = None
            for run_seed in run_seeds:
                res = self.run_episode(
                    ctrl,
                    scenario_path,
                    seed=run_seed,
                    duration_s=duration_s,
                    orbit_model=orbit_model,
                )
                ep_metrics.append(res.metrics)
                if first_trace is None:
                    first_trace = res.trace

            assert first_trace is not None
            mean_m, std_m = aggregate_episode_metrics(ep_metrics)
            ctrl_label = first_trace.controller_name
            traces[ctrl_label] = first_trace
            rows.append(
                BenchmarkSummaryRow(
                    scenario_id=meta.scenario_id,
                    scenario_name=meta.scenario_name,
                    controller=ctrl_label,
                    metrics=mean_m,
                    n_runs=len(run_seeds),
                    metrics_std=std_m if len(run_seeds) > 1 else None,
                )
            )
        return rows, traces

    def run_matrix(
        self,
        controllers: Sequence[str | ControllerSpec | Controller],
        scenarios: Sequence[str | Path],
        *,
        duration_s: float | None = None,
        max_mc_runs: int | None = None,
        orbit_model: str | None = None,
    ) -> BenchmarkMatrixResult:
        """执行多工况 × 多控制器统一基准矩阵评测。"""
        if not scenarios:
            raise ValueError("scenarios 不能为空。")

        all_rows: list[BenchmarkSummaryRow] = []
        traces_by_scenario: dict[str, dict[str, EpisodeTrace]] = {}
        metas: dict[str, ScenarioMetadata] = {}
        for sc in scenarios:
            meta = self.load_scenario_metadata(
                sc, duration_s=duration_s, orbit_model=orbit_model
            )
            sc_rows, sc_traces = self.run_scenario(
                controllers,
                sc,
                duration_s=duration_s,
                max_mc_runs=max_mc_runs,
                orbit_model=orbit_model,
            )
            all_rows.extend(sc_rows)
            traces_by_scenario[meta.scenario_id] = sc_traces
            metas[meta.scenario_id] = meta

        return BenchmarkMatrixResult(
            rows=all_rows,
            traces_by_scenario=traces_by_scenario,
            scenarios=metas,
        )
