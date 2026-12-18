"""Layer 3 统一 6-DOF 姿轨一体化观测 Gymnasium 仿真环境（残差/直驱零冗余双模式）。"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from microsat_ipac.core.config import MicroSatConfig, NormalizerConfig, ObservationConfig
from microsat_ipac.core.models import (
    ControlCommand,
    ReferencePose,
    State6DOF,
    TrackingError,
    compute_tracking_error,
)
from microsat_ipac.core.normalizer import (
    AccelEstimator,
    StateNormalizer,
    build_accel_estimator,
    compose_command,
    effective_alpha,
)
from microsat_ipac.core.protocols import Controller, GuidanceLaw, Plant, SafetyFilter
from microsat_ipac.core.quaternion import axis_angle_to_quat, quat_mul
from microsat_ipac.core.types import Vec6
from microsat_ipac.dynamics.disturbances import ZeroDisturbance
from microsat_ipac.dynamics.eci_dual import DualEciPlant
from microsat_ipac.dynamics.evasion import NullEvasion
from microsat_ipac.envs.curriculum import CurriculumScheduler, CurriculumStage
from microsat_ipac.envs.randomizer import DomainRandomizer, EpisodeSample
from microsat_ipac.envs.rewards import CompositeReward

__all__ = ["MicroSatEnv"]


class MicroSatEnv(gym.Env[NDArray[Any], NDArray[Any]]):
    """微纳卫星 6-DOF 姿轨一体化观测与规避跟踪环境（支持残差/直驱、15/18 维与 LVLH/ECI 双底座）。"""

    def __init__(
        self,
        *,
        nominal_cfg: MicroSatConfig,
        plant: Plant,
        guidance: GuidanceLaw,
        reward_fn: CompositeReward,
        normalizer: StateNormalizer | None = None,
        obs_cfg: ObservationConfig | None = None,
        base_controller: Controller | None = None,
        residual_mode: bool = True,
        alpha_vec6: Vec6 | None = None,
        obs_dim: int = 18,
        max_steps: int = 1000,
        action_repeat: int = 1,
        max_pos_err_m: float = 250.0,
        curriculum: CurriculumScheduler | None = None,
        randomizer: DomainRandomizer | None = None,
        auto_promote_curriculum: bool = False,
        safety_filter: SafetyFilter | None = None,
        estimator_type: str = "ema_diff",
        estimator_alpha_ema: float = 0.35,
        estimator_q_accel: float = 1.5e-5,
        estimator_r_pos: float = 2.5e-3,
        estimator_r_vel: float = 2.5e-5,
        estimator_tau_s: float = 20.0,
        att_alpha_min_nm: float | None = None,
        att_alpha_gate_deg: float = 10.0,
        nominal_anchor_prob: float = 0.0,
        obs_noise_enabled: bool = False,
        obs_noise_zero_prob: float = 0.0,
        obs_noise_pos_std_m: float = 0.05,
        obs_noise_vel_std_mps: float = 0.005,
        obs_noise_att_std_deg: float = 0.05,
        obs_noise_omega_std_rad_s: float = 0.0005,
        actuator_fault_prob: float = 0.0,
        actuator_fault_scale_min: float = 0.75,
        actuator_fault_start_s_range: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        super().__init__()
        self.metadata = {"render_modes": []}
        if obs_dim not in {15, 18}:
            raise ValueError(f"obs_dim 仅支持 15 或 18，实际为 {obs_dim}。")
        if max_steps < 1 or action_repeat < 1 or max_pos_err_m <= 0.0:
            raise ValueError("max_steps / action_repeat 必须 >= 1 且 max_pos_err_m 必须 > 0。")

        match residual_mode:
            case True:
                if base_controller is None:
                    raise ValueError("残差模式 (residual_mode=True) 必须注入 base_controller。")
                default_alpha = 0.5 * nominal_cfg.u_max_vec6
                alpha = (
                    default_alpha
                    if alpha_vec6 is None
                    else np.array(alpha_vec6, dtype=np.float64)
                )
            case False:
                alpha = (
                    nominal_cfg.u_max_vec6.copy()
                    if alpha_vec6 is None
                    else np.array(alpha_vec6, dtype=np.float64)
                )

        if alpha.shape != (6,):
            raise ValueError(f"alpha_vec6 必须为 (6,) 矢量，实际为 {alpha.shape}。")

        self._nominal_cfg = nominal_cfg
        self._plant = plant
        self._guidance = guidance
        self._reward_fn = reward_fn
        self._normalizer = (
            normalizer if normalizer is not None else StateNormalizer(NormalizerConfig())
        )
        self._obs_cfg = obs_cfg if obs_cfg is not None else ObservationConfig()
        self._base_controller = base_controller
        self._residual_mode = bool(residual_mode)
        self._alpha: Vec6 = alpha.astype(np.float64, copy=True)
        self._obs_dim = int(obs_dim)
        self._max_steps = int(max_steps)
        self._action_repeat = int(action_repeat)
        self._max_pos_err_m = float(max_pos_err_m)
        self._curriculum = curriculum
        self._randomizer = randomizer
        self._auto_promote = bool(auto_promote_curriculum)
        self._safety_filter = safety_filter
        self._estimator: AccelEstimator = build_accel_estimator(
            estimator_type,
            nominal_cfg,
            alpha_ema=estimator_alpha_ema,
            q_accel=estimator_q_accel,
            r_pos=estimator_r_pos,
            r_vel=estimator_r_vel,
            tau_s=estimator_tau_s,
        )
        self._att_alpha_min_nm: float | None = (
            float(att_alpha_min_nm) if att_alpha_min_nm is not None else None
        )
        self._att_alpha_gate_deg: float = float(att_alpha_gate_deg)
        self._nominal_anchor_prob: float = float(nominal_anchor_prob)
        self._obs_noise_enabled = bool(obs_noise_enabled)
        self._obs_noise_zero_prob: float = float(obs_noise_zero_prob)
        self._obs_noise_max = (
            float(obs_noise_pos_std_m),
            float(obs_noise_vel_std_mps),
            math.radians(float(obs_noise_att_std_deg)),
            float(obs_noise_omega_std_rad_s),
        )
        self._act_fault_prob = float(actuator_fault_prob)
        self._act_fault_min = float(actuator_fault_scale_min)
        self._act_fault_start_range = (
            float(actuator_fault_start_s_range[0]),
            float(actuator_fault_start_s_range[1]),
        )
        self._ep_noise_scale: float = 0.0
        self._ep_force_scale = np.ones(3, dtype=np.float64)
        self._ep_fault_start_s: float = 0.0
        self._ep_is_nominal_anchor: bool = False

        clip_val = float(self._normalizer.cfg.obs_clip)
        self.observation_space = spaces.Box(
            low=-clip_val, high=clip_val, shape=(self._obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )

        # 回合运行时状态（由 reset 初始化）
        self._rng: np.random.Generator = np.random.default_rng(42)
        self._state: State6DOF = guidance.nominal_initial_state()
        self._ref: ReferencePose = guidance.compute_reference(0.0, self._state)
        self._step_idx: int = 0
        self._prev_u_cmd: Vec6 = np.zeros(6, dtype=np.float64)
        self._active_stage: CurriculumStage | None = None
        self._ep_pos_sq_sum: float = 0.0
        self._ep_pt_sq_sum: float = 0.0
        self._ep_obs_hits: int = 0
        self._ep_delta_v: float = 0.0
        self._ep_torque_energy: float = 0.0
        self._ep_pos_errs: list[float] = []
        self._ep_pt_errs: list[float] = []

    @property
    def curriculum(self) -> CurriculumScheduler | None:
        return self._curriculum

    @property
    def plant(self) -> Plant:
        return self._plant

    @property
    def current_state(self) -> State6DOF:
        return self._state

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def action_repeat(self) -> int:
        return self._action_repeat

    def _build_obs(self, err: TrackingError) -> NDArray[np.float32]:
        if self._obs_dim == 18:
            return self._normalizer.transform_error_18(err, a_hat_t=self._estimator.estimate)
        return self._normalizer.transform_error(err)

    def _measure_state(self, state: State6DOF) -> State6DOF:
        """若启用训练期导航量测噪声，按当前回合采样噪声强度生成带噪量测状态。"""
        s = self._ep_noise_scale
        if s <= 0.0:
            return state
        p_std, v_std, a_std, w_std = (v * s for v in self._obs_noise_max)
        r_m = state.r_o + (self._rng.normal(0.0, p_std, size=3) if p_std > 0.0 else 0.0)
        v_m = state.v_o + (self._rng.normal(0.0, v_std, size=3) if v_std > 0.0 else 0.0)
        if a_std > 0.0:
            axis = self._rng.normal(size=3)
            norm = float(np.linalg.norm(axis))
            axis = axis / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            angle = float(self._rng.normal(0.0, a_std))
            q_m = quat_mul(state.q_ob, axis_angle_to_quat(axis, angle))
        else:
            q_m = state.q_ob
        w_m = state.omega_b + (self._rng.normal(0.0, w_std, size=3) if w_std > 0.0 else 0.0)
        return State6DOF(r_o=r_m, v_o=v_m, q_ob=q_m, omega_b=w_m)

    def _apply_episode_sample(self, sample: EpisodeSample) -> None:
        if isinstance(self._plant, DualEciPlant):
            self._plant.configure(sample.sat_cfg, sample.disturbance, sample.evasion)
            self._plant.reset_orbit(sample.initial_state, t0=0.0)
        else:
            self._plant.configure(sample.sat_cfg, sample.disturbance)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options if options is not None else {}
        if self._curriculum is not None and "stage_index" in opts:
            self._curriculum.set_stage(int(opts["stage_index"]))

        self._guidance.reset(self._rng)
        if self._base_controller is not None:
            self._base_controller.reset()
        if self._safety_filter is not None:
            self._safety_filter.reset()
        self._estimator.reset()

        self._active_stage = (
            self._curriculum.current_stage if self._curriculum is not None else None
        )

        force_anchor = bool(opts.get("force_nominal_anchor", False))
        self._ep_is_nominal_anchor = force_anchor or (
            self._nominal_anchor_prob > 0.0
            and self._active_stage is not None
            and self._active_stage.stage_id >= 1
            and float(self._rng.random()) < self._nominal_anchor_prob
        )

        if "initial_state" in opts and isinstance(opts["initial_state"], State6DOF):
            init_state = opts["initial_state"]
            if isinstance(self._plant, DualEciPlant):
                self._plant.reset_orbit(init_state, t0=0.0)
        elif self._ep_is_nominal_anchor:
            # 标称静默锚定回合（零噪、零故障、零规避、小初偏），防止高难度迁移遗忘 S1 稳态精度
            nom_st = self._guidance.nominal_initial_state()
            dr = self._rng.uniform(-2.5, 2.5, size=3)
            dv = self._rng.uniform(-0.02, 0.02, size=3)
            axis = self._rng.normal(size=3)
            axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
            q_pert = axis_angle_to_quat(axis, math.radians(float(self._rng.uniform(0.0, 8.0))))
            dw = self._rng.uniform(-0.008, 0.008, size=3)
            init_state = State6DOF(
                r_o=nom_st.r_o + dr,
                v_o=nom_st.v_o + dv,
                q_ob=quat_mul(nom_st.q_ob, q_pert),
                omega_b=nom_st.omega_b + dw,
            )
            anchor_sample = EpisodeSample(
                sat_cfg=self._nominal_cfg,
                initial_state=init_state,
                disturbance=ZeroDisturbance(),
                evasion=NullEvasion(),
            )
            self._apply_episode_sample(anchor_sample)
        elif self._randomizer is not None and self._active_stage is not None:
            is_eci = isinstance(self._plant, DualEciPlant)
            sample = self._randomizer.sample(
                self._guidance,
                self._active_stage,
                self._rng,
                embed_evasion_in_disturbance=not is_eci,
            )
            self._apply_episode_sample(sample)
            init_state = sample.initial_state
        else:
            init_state = self._guidance.nominal_initial_state()
            if isinstance(self._plant, DualEciPlant):
                self._plant.reset_orbit(init_state, t0=0.0)

        self._state = init_state
        self._step_idx = 0
        self._prev_u_cmd = np.zeros(6, dtype=np.float64)
        self._ep_pos_sq_sum = 0.0
        self._ep_pt_sq_sum = 0.0
        self._ep_obs_hits = 0
        self._ep_delta_v = 0.0
        self._ep_torque_energy = 0.0
        self._ep_pos_errs.clear()
        self._ep_pt_errs.clear()
        # 标称锚定回合强制零噪零故障；其余回合支持双峰噪声与中途突发推力衰减故障
        if self._ep_is_nominal_anchor:
            self._ep_noise_scale = 0.0
            self._ep_force_scale = np.ones(3, dtype=np.float64)
            self._ep_fault_start_s = 0.0
        else:
            if "force_noise_scale" in opts:
                self._ep_noise_scale = float(opts["force_noise_scale"])
            elif not self._obs_noise_enabled:
                self._ep_noise_scale = 0.0
            elif self._obs_noise_zero_prob > 0.0:
                self._ep_noise_scale = (
                    0.0
                    if float(self._rng.random()) < self._obs_noise_zero_prob
                    else float(self._rng.uniform(0.3, 1.3))
                )
            else:
                self._ep_noise_scale = float(self._rng.uniform(0.0, 1.0))

            if self._act_fault_prob > 0.0 and float(self._rng.random()) < self._act_fault_prob:
                self._ep_force_scale = self._rng.uniform(self._act_fault_min, 1.0, size=3)
                lo, hi = self._act_fault_start_range
                self._ep_fault_start_s = float(self._rng.uniform(lo, hi)) if hi > lo else lo
            else:
                self._ep_force_scale = np.ones(3, dtype=np.float64)
                self._ep_fault_start_s = 0.0

        meas0 = self._measure_state(self._state)
        self._estimator.update(0.0, meas0, applied_cmd=None)
        self._ref = self._guidance.compute_reference(0.0, meas0)
        err_meas0 = compute_tracking_error(
            meas0, self._ref, boresight_b=self._nominal_cfg.boresight_b
        )
        err_true0 = compute_tracking_error(
            self._state, self._ref, boresight_b=self._nominal_cfg.boresight_b
        )
        info: dict[str, Any] = {
            "t_s": 0.0,
            "curriculum_stage": self._active_stage.stage_id if self._active_stage else -1,
            "pos_err_m": float(np.linalg.norm(err_true0.e_r)),
            "pointing_err_deg": math.degrees(err_true0.pointing_err_rad),
            "range_m": float(np.linalg.norm(self._state.r_o)),
        }
        return self._build_obs(err_meas0), info

    def step(
        self,
        action: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        act_arr = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if act_arr.shape != (6,):
            raise ValueError(f"动作维度必须为 (6,)，实际为 {act_arr.shape}。")

        dt_ctrl = self._nominal_cfg.timing.dt_ctrl
        active_limits = self._plant.config.actuators
        fov_scale = (
            self._active_stage.fov_shaping_scale if self._active_stage is not None else 1.0
        )

        total_reward = 0.0
        substeps = 0
        terminated = False
        truncated = False
        err_obs: TrackingError | None = None
        pos_err_m = 0.0
        pt_err_deg = 0.0
        range_m = 0.0
        in_fov = False
        in_range = False
        is_observed = False
        cmd = ControlCommand.zero()
        reward_terms: dict[str, float] = {}
        t_next = self._step_idx * dt_ctrl

        # 双速率分层循环：外环残差保持 action_repeat 步，内环 PD 与 RK4 仍按 5 Hz / 20 Hz 推进
        for _ in range(self._action_repeat):
            t_cur = self._step_idx * dt_ctrl
            meas_cur = self._measure_state(self._state)
            match self._residual_mode:
                case True:
                    assert self._base_controller is not None
                    u_base = self._base_controller.compute(meas_cur, self._ref, t_cur).to_vec6()
                case False:
                    u_base = np.zeros(6, dtype=np.float64)

            if self._att_alpha_min_nm is not None:
                err_meas_cur = compute_tracking_error(
                    meas_cur, self._ref, boresight_b=self._nominal_cfg.boresight_b
                )
                alpha_cur = effective_alpha(
                    self._alpha,
                    err_meas_cur.pointing_err_rad,
                    att_alpha_min_nm=self._att_alpha_min_nm,
                    att_alpha_gate_deg=self._att_alpha_gate_deg,
                )
            else:
                alpha_cur = self._alpha

            cmd = compose_command(
                u_base, act_arr, alpha_cur, active_limits, q_ob=meas_cur.q_ob
            )
            if self._safety_filter is not None:
                cmd = self._safety_filter.filter(meas_cur, self._ref, cmd, t_cur).clip(
                    active_limits
                )

            fault_active = (
                self._act_fault_prob > 0.0
                and not self._ep_is_nominal_anchor
                and t_cur >= self._ep_fault_start_s
            )
            cmd_phys = (
                ControlCommand(
                    force_b=cmd.force_b * self._ep_force_scale,
                    torque_b=cmd.torque_b,
                    force_saturated=cmd.force_saturated,
                    torque_saturated=cmd.torque_saturated,
                ).clip(active_limits)
                if fault_active
                else cmd
            )
            next_state, _ = self._plant.step_control(self._state, cmd_phys, t_cur)
            self._step_idx += 1
            substeps += 1
            t_next = self._step_idx * dt_ctrl
            self._state = next_state

            meas_next = self._measure_state(self._state)
            self._estimator.update(t_next, meas_next, applied_cmd=cmd)
            self._ref = self._guidance.compute_reference(t_next, meas_next)
            err_obs = compute_tracking_error(
                meas_next, self._ref, boresight_b=self._nominal_cfg.boresight_b
            )
            err_true = compute_tracking_error(
                self._state, self._ref, boresight_b=self._nominal_cfg.boresight_b
            )

            pos_err_m = float(np.linalg.norm(err_true.e_r))
            pt_err_deg = math.degrees(err_true.pointing_err_rad)
            range_m = float(np.linalg.norm(self._state.r_o))
            in_fov = self._obs_cfg.is_in_fov(err_true.pointing_err_rad)
            in_range = self._obs_cfg.is_in_range(range_m)
            is_observed = in_fov and in_range

            u_cmd_vec = cmd.to_vec6()
            step_reward, reward_terms = self._reward_fn.compute(
                err_true,
                u_cmd_vec,
                self._prev_u_cmd,
                is_first_step=(self._step_idx == 1),
                range_m=range_m,
                fov_shaping_scale=fov_scale,
            )
            self._prev_u_cmd = u_cmd_vec

            self._ep_pos_sq_sum += pos_err_m * pos_err_m
            self._ep_pt_sq_sum += pt_err_deg * pt_err_deg
            self._ep_pos_errs.append(pos_err_m)
            self._ep_pt_errs.append(pt_err_deg)
            if is_observed:
                self._ep_obs_hits += 1
            self._ep_delta_v += (
                float(np.linalg.norm(cmd_phys.force_b)) / self._plant.config.mass_kg * dt_ctrl
            )
            self._ep_torque_energy += float(np.dot(cmd_phys.torque_b, cmd_phys.torque_b)) * dt_ctrl

            diverged = (not math.isfinite(pos_err_m)) or pos_err_m > self._max_pos_err_m
            terminated = bool(diverged)
            if diverged:
                step_reward -= self._reward_fn.weights.diverge_penalty
                reward_terms["r_diverge"] = -self._reward_fn.weights.diverge_penalty
                reward_terms["total"] = step_reward

            total_reward += step_reward
            truncated = (not terminated) and (self._step_idx >= self._max_steps)
            if terminated or truncated:
                break

        assert err_obs is not None
        info: dict[str, Any] = {
            "t_s": t_next,
            "substeps": substeps,
            "pos_err_m": pos_err_m,
            "pointing_err_deg": pt_err_deg,
            "range_m": range_m,
            "in_fov": in_fov,
            "in_range": in_range,
            "is_observed": is_observed,
            "force_saturated": cmd.force_saturated,
            "torque_saturated": cmd.torque_saturated,
            "reward_terms": reward_terms,
            "curriculum_stage": self._active_stage.stage_id if self._active_stage else -1,
        }

        if terminated or truncated:
            n_steps = max(1, self._step_idx)
            ep_pos_rmse = math.sqrt(self._ep_pos_sq_sum / n_steps)
            ep_pt_rmse = math.sqrt(self._ep_pt_sq_sum / n_steps)
            ep_fov_ret = self._ep_obs_hits / n_steps
            tail_n = max(1, int(0.2 * len(self._ep_pos_errs)))
            ep_pos_steady = (
                float(np.mean(self._ep_pos_errs[-tail_n:])) if self._ep_pos_errs else 0.0
            )
            ep_pt_p95 = (
                float(np.percentile(self._ep_pt_errs, 95.0)) if self._ep_pt_errs else 0.0
            )
            info["episode_pos_rmse_m"] = ep_pos_rmse
            info["episode_pos_steady_m"] = ep_pos_steady
            info["episode_pointing_rmse_deg"] = ep_pt_rmse
            info["episode_pointing_p95_deg"] = ep_pt_p95
            info["episode_fov_retention"] = ep_fov_ret
            info["episode_delta_v_mps"] = self._ep_delta_v
            info["episode_torque_energy"] = self._ep_torque_energy
            if (
                self._auto_promote
                and self._curriculum is not None
                and not self._ep_is_nominal_anchor
            ):
                promoted = self._curriculum.record_episode(
                    pos_rmse_m=ep_pos_rmse,
                    pointing_rmse_deg=ep_pt_rmse,
                    fov_retention=ep_fov_ret,
                )
                info["curriculum_promoted"] = promoted

        return self._build_obs(err_obs), float(total_reward), terminated, truncated, info
