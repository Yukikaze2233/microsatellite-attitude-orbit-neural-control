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
    SlidingWindowAccelEstimator,
    StateNormalizer,
    compose_command,
)
from microsat_ipac.core.protocols import Controller, GuidanceLaw, Plant, SafetyFilter
from microsat_ipac.core.types import Vec6
from microsat_ipac.dynamics.eci_dual import DualEciPlant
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
        estimator_alpha_ema: float = 0.35,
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
        self._estimator = SlidingWindowAccelEstimator(nominal_cfg, alpha_ema=estimator_alpha_ema)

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

        if "initial_state" in opts and isinstance(opts["initial_state"], State6DOF):
            init_state = opts["initial_state"]
            if isinstance(self._plant, DualEciPlant):
                self._plant.reset_orbit(init_state, t0=0.0)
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

        self._estimator.update(0.0, self._state, applied_cmd=None)
        self._ref = self._guidance.compute_reference(0.0, self._state)
        err = compute_tracking_error(
            self._state, self._ref, boresight_b=self._nominal_cfg.boresight_b
        )
        info: dict[str, Any] = {
            "t_s": 0.0,
            "curriculum_stage": self._active_stage.stage_id if self._active_stage else -1,
            "pos_err_m": float(np.linalg.norm(err.e_r)),
            "pointing_err_deg": math.degrees(err.pointing_err_rad),
            "range_m": float(np.linalg.norm(self._state.r_o)),
        }
        return self._build_obs(err), info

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
        err: TrackingError | None = None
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
            match self._residual_mode:
                case True:
                    assert self._base_controller is not None
                    u_base = self._base_controller.compute(self._state, self._ref, t_cur).to_vec6()
                case False:
                    u_base = np.zeros(6, dtype=np.float64)

            cmd = compose_command(
                u_base, act_arr, self._alpha, active_limits, q_ob=self._state.q_ob
            )
            if self._safety_filter is not None:
                cmd = self._safety_filter.filter(self._state, self._ref, cmd, t_cur).clip(
                    active_limits
                )

            next_state, _ = self._plant.step_control(self._state, cmd, t_cur)
            self._step_idx += 1
            substeps += 1
            t_next = self._step_idx * dt_ctrl
            self._state = next_state

            self._estimator.update(t_next, self._state, applied_cmd=cmd)
            self._ref = self._guidance.compute_reference(t_next, self._state)
            err = compute_tracking_error(
                self._state, self._ref, boresight_b=self._nominal_cfg.boresight_b
            )

            pos_err_m = float(np.linalg.norm(err.e_r))
            pt_err_deg = math.degrees(err.pointing_err_rad)
            range_m = float(np.linalg.norm(self._state.r_o))
            in_fov = self._obs_cfg.is_in_fov(err.pointing_err_rad)
            in_range = self._obs_cfg.is_in_range(range_m)
            is_observed = in_fov and in_range

            u_cmd_vec = cmd.to_vec6()
            step_reward, reward_terms = self._reward_fn.compute(
                err,
                u_cmd_vec,
                self._prev_u_cmd,
                is_first_step=(self._step_idx == 1),
                range_m=range_m,
                fov_shaping_scale=fov_scale,
            )
            self._prev_u_cmd = u_cmd_vec

            self._ep_pos_sq_sum += pos_err_m * pos_err_m
            self._ep_pt_sq_sum += pt_err_deg * pt_err_deg
            if is_observed:
                self._ep_obs_hits += 1
            self._ep_delta_v += (
                float(np.linalg.norm(cmd.force_b)) / self._plant.config.mass_kg * dt_ctrl
            )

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

        assert err is not None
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
            info["episode_pos_rmse_m"] = ep_pos_rmse
            info["episode_pointing_rmse_deg"] = ep_pt_rmse
            info["episode_fov_retention"] = ep_fov_ret
            info["episode_delta_v_mps"] = self._ep_delta_v
            if self._auto_promote and self._curriculum is not None:
                promoted = self._curriculum.record_episode(
                    pos_rmse_m=ep_pos_rmse,
                    pointing_rmse_deg=ep_pt_rmse,
                    fov_retention=ep_fov_ret,
                )
                info["curriculum_promoted"] = promoted

        return self._build_obs(err), float(total_reward), terminated, truncated, info
