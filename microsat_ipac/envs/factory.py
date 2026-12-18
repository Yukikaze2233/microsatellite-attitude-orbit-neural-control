"""Layer 3 配置驱动仿真环境工厂：按分层 YAML 一键装配 LVLH / ECI 与残差/直驱环境。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

import microsat_ipac.controllers as _controllers  # noqa: F401
from microsat_ipac.core.config import MicroSatConfig, NormalizerConfig, ObservationConfig
from microsat_ipac.core.config_loader import load_config, parse_physical_config
from microsat_ipac.core.normalizer import StateNormalizer
from microsat_ipac.core.protocols import Controller, Plant, SafetyFilter
from microsat_ipac.core.registry import build_controller
from microsat_ipac.dynamics.eci_dual import DualEciPlant
from microsat_ipac.dynamics.plant import MicroSatPlant
from microsat_ipac.envs.curriculum import (
    CurriculumScheduler,
    default_v2_curriculum,
    default_v3_curriculum,
)
from microsat_ipac.envs.microsat_env import MicroSatEnv
from microsat_ipac.envs.randomizer import DomainRandomizer
from microsat_ipac.envs.rewards import CompositeReward, RewardWeights
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance

__all__ = ["make_env_from_config"]


def make_env_from_config(
    config: str | Path | Mapping[str, Any],
    *,
    orbit_model: str | None = None,
    residual_mode: bool | None = None,
    obs_dim: int | None = None,
    initial_stage: int = 0,
    enable_curriculum: bool | None = None,
    enable_randomizer: bool | None = None,
    auto_promote_curriculum: bool = False,
    action_repeat: int | None = None,
    safety_filter: SafetyFilter | None = None,
) -> MicroSatEnv:
    """由 YAML 路径或已合并字典构建完整配置好的 ``MicroSatEnv`` 实例。"""
    cfg_dict: Mapping[str, Any] = (
        load_config(config) if isinstance(config, str | Path) else config
    )
    phys = parse_physical_config(cfg_dict)
    sat_cfg = MicroSatConfig.from_physical_config(phys)

    norm_cfg = NormalizerConfig.from_mapping(cfg_dict.get("normalizer", {}))
    obs_cfg = ObservationConfig.from_mapping(cfg_dict.get("observation", {}))
    algo_sec: Mapping[str, Any] = cfg_dict.get("algo", {})
    net_sec: Mapping[str, Any] = algo_sec.get("network", {})
    train_sec: Mapping[str, Any] = algo_sec.get("train", {})
    scenario_sec: Mapping[str, Any] = cfg_dict.get("scenario", {})

    resolved_residual = (
        bool(algo_sec.get("residual_mode", True)) if residual_mode is None else bool(residual_mode)
    )
    resolved_obs_dim = int(net_sec.get("obs_dim", 18)) if obs_dim is None else int(obs_dim)
    resolved_orbit = (
        str(scenario_sec.get("orbit_model", "lvlh")).strip().lower()
        if orbit_model is None
        else orbit_model.strip().lower()
    )

    plant: Plant
    match resolved_orbit:
        case "lvlh" | "virtual_lvlh":
            plant = MicroSatPlant(config=sat_cfg)
        case "dual_eci" | "eci":
            plant = DualEciPlant(config=sat_cfg, enable_j2=True)
        case _:
            raise ValueError(
                f"不支持的 orbit_model '{resolved_orbit}'，可选 'lvlh' 或 'dual_eci'。"
            )

    guidance_sec = dict(cfg_dict.get("guidance", {}))
    guidance_sec.setdefault("use_state_los", True)
    guidance = CoupledLOSGuidance.from_config(sat_cfg, guidance_sec)

    base_ctrl: Controller | None = None
    alpha_vec6: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None
    if resolved_residual:
        base_name = str(algo_sec.get("base_controller", "pd") or "pd")
        base_ctrl = build_controller(base_name, sat_cfg)
        f_alpha = float(algo_sec.get("alpha_force_n", 0.5 * sat_cfg.actuators.force_max_n))
        t_alpha = float(algo_sec.get("alpha_torque_nm", 0.5 * sat_cfg.actuators.torque_max_nm))
        alpha_vec6 = np.array([f_alpha] * 3 + [t_alpha] * 3, dtype=np.float64)

    reward_weights = RewardWeights.from_mapping(algo_sec.get("reward"))
    reward_fn = CompositeReward(limits=sat_cfg.actuators, weights=reward_weights, obs_cfg=obs_cfg)

    use_curr = (
        bool(train_sec.get("curriculum_enabled", True))
        if enable_curriculum is None
        else bool(enable_curriculum)
    )
    use_dr = (
        bool(train_sec.get("domain_randomization_enabled", True))
        if enable_randomizer is None
        else bool(enable_randomizer)
    )
    curr_profile = str(train_sec.get("curriculum_profile", "v2")).strip().lower()
    stages = (
        default_v3_curriculum() if curr_profile in {"v3", "v3_eci"} else default_v2_curriculum()
    )
    curriculum = (
        CurriculumScheduler(stages=stages, initial_stage=initial_stage) if use_curr else None
    )
    randomizer = DomainRandomizer(sat_cfg) if (use_dr and use_curr) else None

    max_steps = max(1, round(phys.simulation.duration_s / phys.simulation.dt_control))
    resolved_repeat = (
        int(train_sec.get("action_repeat", 1)) if action_repeat is None else int(action_repeat)
    )
    fault_start_raw = train_sec.get("actuator_fault_start_s_range", (0.0, 0.0))
    fault_start_range = (float(fault_start_raw[0]), float(fault_start_raw[1]))
    att_min_raw = algo_sec.get("att_alpha_min_nm")
    return MicroSatEnv(
        nominal_cfg=sat_cfg,
        plant=plant,
        guidance=guidance,
        reward_fn=reward_fn,
        normalizer=StateNormalizer(norm_cfg),
        obs_cfg=obs_cfg,
        base_controller=base_ctrl,
        residual_mode=resolved_residual,
        alpha_vec6=alpha_vec6,
        obs_dim=resolved_obs_dim,
        max_steps=max_steps,
        action_repeat=resolved_repeat,
        curriculum=curriculum,
        randomizer=randomizer,
        auto_promote_curriculum=auto_promote_curriculum,
        safety_filter=safety_filter,
        estimator_type=str(algo_sec.get("estimator_type", "ema_diff")),
        estimator_alpha_ema=float(algo_sec.get("estimator_alpha_ema", 0.35)),
        estimator_q_accel=float(algo_sec.get("estimator_q_accel", 1.5e-5)),
        estimator_r_pos=float(algo_sec.get("estimator_r_pos", 2.5e-3)),
        estimator_r_vel=float(algo_sec.get("estimator_r_vel", 2.5e-5)),
        estimator_tau_s=float(algo_sec.get("estimator_tau_s", 20.0)),
        att_alpha_min_nm=float(att_min_raw) if att_min_raw is not None else None,
        att_alpha_gate_deg=float(algo_sec.get("att_alpha_gate_deg", 10.0)),
        nominal_anchor_prob=float(train_sec.get("nominal_anchor_prob", 0.0)),
        obs_noise_enabled=bool(train_sec.get("obs_noise_enabled", False)),
        obs_noise_zero_prob=float(train_sec.get("obs_noise_zero_prob", 0.0)),
        obs_noise_pos_std_m=float(train_sec.get("obs_noise_pos_std_m", 0.05)),
        obs_noise_vel_std_mps=float(train_sec.get("obs_noise_vel_std_mps", 0.005)),
        obs_noise_att_std_deg=float(train_sec.get("obs_noise_att_std_deg", 0.05)),
        obs_noise_omega_std_rad_s=float(train_sec.get("obs_noise_omega_std_rad_s", 0.0005)),
        actuator_fault_prob=float(train_sec.get("actuator_fault_prob", 0.0)),
        actuator_fault_scale_min=float(train_sec.get("actuator_fault_scale_min", 0.75)),
        actuator_fault_start_s_range=fault_start_range,
    )
