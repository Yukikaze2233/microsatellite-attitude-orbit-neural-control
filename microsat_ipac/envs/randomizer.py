"""Layer 3 领域随机化器（±15% 质量/惯量 SPD 采样、初偏、多源外扰与多模式目标规避生成）。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from microsat_ipac.core.config import ActuatorLimits, MicroSatConfig
from microsat_ipac.core.config_loader import ConfigValidationError
from microsat_ipac.core.models import State6DOF
from microsat_ipac.core.protocols import DisturbanceModel, EvasionPolicy, GuidanceLaw
from microsat_ipac.core.quaternion import axis_angle_to_quat, quat_mul
from microsat_ipac.dynamics.disturbances import (
    CompositeDisturbance,
    GravityGradientDisturbance,
    J2RelativeDisturbance,
    PeriodicExternalDisturbance,
    ZeroDisturbance,
)
from microsat_ipac.dynamics.evasion import (
    CompositeEvasion,
    EvasionDisturbance,
    NullEvasion,
    PulsedEvasion,
    PulseWindow,
    RuleBasedReactiveEvasion,
    WeavingEvasion,
)
from microsat_ipac.envs.curriculum import CurriculumStage

__all__ = [
    "DomainRandomizer",
    "EpisodeSample",
]


@dataclass(frozen=True, slots=True)
class EpisodeSample:
    """单回合不可变随机化采样包（严格遵循 C6 契约，零状态泄露）。"""

    sat_cfg: MicroSatConfig
    initial_state: State6DOF
    disturbance: DisturbanceModel
    evasion: EvasionPolicy


class DomainRandomizer:
    """按课程阶段采样不可变 ``EpisodeSample``，同时兼容 ``MicroSatPlant`` 与 ``DualEciPlant``。"""

    def __init__(
        self,
        nominal_cfg: MicroSatConfig,
        *,
        unconstrained_limit_scale: float = 10.0,
    ) -> None:
        if unconstrained_limit_scale < 1.0:
            raise ValueError("unconstrained_limit_scale 必须 >= 1.0。")
        self._nominal_cfg = nominal_cfg
        self._unconstrained_scale = float(unconstrained_limit_scale)

    def _sample_sat_cfg(
        self,
        stage: CurriculumStage,
        rng: np.random.Generator,
    ) -> MicroSatConfig:
        base = self._nominal_cfg
        # 阶段 0 无约束模式放宽执行器硬限幅（不改变控制器自身感知到的标称上限）
        if not stage.enable_saturation:
            wide = ActuatorLimits(
                force_max_n=base.actuators.force_max_n * self._unconstrained_scale,
                torque_max_nm=base.actuators.torque_max_nm * self._unconstrained_scale,
            )
            base = MicroSatConfig(
                mass_kg=base.mass_kg,
                inertia=base.inertia,
                orbit=base.orbit,
                actuators=wide,
                timing=base.timing,
                payload_boresight_b=base.payload_boresight_b,
                name=base.name,
            )

        m_ratio = stage.mass_perturbation_ratio
        j_ratio = stage.inertia_perturbation_ratio
        if m_ratio <= 0.0 and j_ratio <= 0.0:
            return base

        for _ in range(16):
            m_scale = float(rng.uniform(1.0 - m_ratio, 1.0 + m_ratio))
            j_scales = rng.uniform(1.0 - j_ratio, 1.0 + j_ratio, size=3)
            off_scale = j_ratio * 0.01
            offdiag = (
                float(rng.uniform(-off_scale, off_scale)),
                float(rng.uniform(-off_scale, off_scale)),
                float(rng.uniform(-off_scale, off_scale)),
            )
            try:
                return base.with_perturbation(
                    mass_scale=m_scale,
                    inertia_scale=j_scales,
                    offdiag_delta=offdiag,
                )
            except ConfigValidationError:
                continue
        return base.with_perturbation(mass_scale=1.0, inertia_scale=1.0)

    def _sample_initial_state(
        self,
        guidance: GuidanceLaw,
        stage: CurriculumStage,
        rng: np.random.Generator,
    ) -> State6DOF:
        nom = guidance.nominal_initial_state()
        dr = rng.uniform(-stage.pos_err_max_m, stage.pos_err_max_m, size=3)
        dv = rng.uniform(-stage.vel_err_max_mps, stage.vel_err_max_mps, size=3)

        axis = rng.normal(size=3)
        a_norm = float(np.linalg.norm(axis))
        axis = axis / a_norm if a_norm > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        angle_rad = math.radians(float(rng.uniform(0.0, stage.att_err_max_deg)))
        q_pert = axis_angle_to_quat(axis, angle_rad)
        domega = rng.uniform(-stage.omega_err_max_rad_s, stage.omega_err_max_rad_s, size=3)

        return State6DOF(
            r_o=nom.r_o + dr,
            v_o=nom.v_o + dv,
            q_ob=quat_mul(nom.q_ob, q_pert),
            omega_b=nom.omega_b + domega,
        )

    def _sample_evasion(
        self,
        stage: CurriculumStage,
        rng: np.random.Generator,
    ) -> EvasionPolicy:
        mode = stage.evasion_mode
        a_max = stage.evasion_accel_max_mps2
        if mode == "none" or a_max <= 0.0:
            return NullEvasion()

        if mode == "pulsed":
            start = float(rng.uniform(15.0, 60.0))
            dur = float(rng.uniform(20.0, 50.0))
            direction = rng.normal(size=3)
            direction /= max(float(np.linalg.norm(direction)), 1e-9)
            mag = float(rng.uniform(0.5 * a_max, a_max))
            return PulsedEvasion(
                windows=(PulseWindow(start, dur, direction * mag),),
                max_accel_mps2=a_max,
            )

        if mode == "weaving":
            weaving = WeavingEvasion(
                amplitude_o=(0.45 * a_max, 0.65 * a_max, 0.35 * a_max),
                start_s=float(rng.uniform(10.0, 40.0)),
                max_accel_mps2=a_max,
                randomize_phase=True,
            )
            weaving.reset(rng)
            return weaving

        # reactive_mixed：反应式 + 蛇形组合，35% 概率采用有限规避窗口以兼顾静默稳态零点标定
        end_s: float | None = (
            float(rng.uniform(80.0, 125.0)) if float(rng.random()) < 0.35 else None
        )
        reactive = RuleBasedReactiveEvasion(
            accel_min_mps2=min(0.005, 0.4 * a_max),
            accel_max_mps2=0.85 * a_max,
            start_s=float(rng.uniform(10.0, 35.0)),
            end_s=end_s,
            switch_period_s=float(rng.uniform(30.0, 60.0)),
        )
        weaving = WeavingEvasion(
            amplitude_o=(0.25 * a_max, 0.35 * a_max, 0.2 * a_max),
            start_s=float(rng.uniform(15.0, 45.0)),
            end_s=end_s,
            max_accel_mps2=a_max,
            randomize_phase=True,
        )
        comp = CompositeEvasion((reactive, weaving), max_accel_mps2=a_max)
        comp.reset(rng)
        return comp

    def sample(
        self,
        guidance: GuidanceLaw,
        stage: CurriculumStage,
        rng: np.random.Generator,
        *,
        embed_evasion_in_disturbance: bool = True,
    ) -> EpisodeSample:
        """采样单回合完整物理配置、初始状态、空间外扰与目标规避策略。"""
        sat_cfg = self._sample_sat_cfg(stage, rng)
        init_state = self._sample_initial_state(guidance, stage, rng)
        evasion = self._sample_evasion(stage, rng)

        dist_models: list[DisturbanceModel] = []
        if stage.enable_disturbances:
            dist_models.append(J2RelativeDisturbance())
            dist_models.append(GravityGradientDisturbance())
            ext = PeriodicExternalDisturbance(
                force_accel_amp_o=(4.0e-4, 4.0e-4, 3.0e-4),
                torque_amp_b=(6.0e-4, 6.0e-4, 4.0e-4),
                randomize_phase=True,
            )
            ext.reset(rng)
            dist_models.append(ext)

        if embed_evasion_in_disturbance and not isinstance(evasion, NullEvasion):
            dist_models.append(EvasionDisturbance(evasion))

        disturbance: DisturbanceModel = (
            CompositeDisturbance(tuple(dist_models)) if dist_models else ZeroDisturbance()
        )
        return EpisodeSample(
            sat_cfg=sat_cfg,
            initial_state=init_state,
            disturbance=disturbance,
            evasion=evasion,
        )
