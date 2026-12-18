"""Layer 4 神经网络策略控制器适配器（实现统一 ``Controller`` 协议，训练-推理零偏差）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import microsat_ipac.controllers as _controllers  # noqa: F401
from microsat_ipac.controllers.base import BaseController
from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, ReferencePose, State6DOF, TrackingError
from microsat_ipac.core.normalizer import (
    AccelEstimator,
    StateNormalizer,
    build_accel_estimator,
    compose_command,
    effective_alpha,
)
from microsat_ipac.core.protocols import Controller, SafetyFilter
from microsat_ipac.core.registry import build_controller, register_controller
from microsat_ipac.core.types import Vec6
from microsat_ipac.training.checkpoint import ReleaseMetadata, load_release_actor
from microsat_ipac.training.networks import PolicyActor, obs_to_tensor

__all__ = ["PolicyController"]


@register_controller("rl_policy")
class PolicyController(BaseController):
    """封装离线训练完成的轻量级 Actor（SAC/TD3）为标准 ``Controller`` 控制器。

    核心保障：
    - 直接复用 ``core/normalizer.py`` 的 ``StateNormalizer``、``SlidingWindowAccelEstimator``
      与 ``compose_command``，确保训练与部署推理零归一化偏差；
    - 继承 ``BaseController``，自动享有出口硬饱和裁剪与可插拔 ``SafetyFilter``（CBF-RTA）钩子。
    """

    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        *,
        checkpoint_path: str | Path | None = None,
        actor: PolicyActor | None = None,
        metadata: ReleaseMetadata | None = None,
        base_controller: Controller | None = None,
        device: str = "cpu",
        name: str | None = None,
        safety_filter: SafetyFilter | None = None,
    ) -> None:
        self._device = torch.device(device)
        if checkpoint_path is not None:
            loaded_actor, meta = load_release_actor(checkpoint_path, device=self._device)
            self._actor: PolicyActor = loaded_actor
            self._meta = meta
        elif actor is not None and metadata is not None:
            self._actor = actor.to(self._device)
            self._actor.eval()
            self._meta = metadata
        else:
            raise ValueError("必须提供 checkpoint_path，或同时提供 (actor, metadata)。")

        if self._meta.obs_dim not in {15, 18}:
            raise ValueError(f"仅支持 15 或 18 维观测，权重元数据为 {self._meta.obs_dim}。")
        if len(self._meta.alpha_vec6) != 6:
            raise ValueError(f"alpha_vec6 长度必须为 6，实际为 {len(self._meta.alpha_vec6)}。")

        resolved_name = name or (
            f"{self._meta.algorithm}_residual"
            if self._meta.residual_mode
            else f"{self._meta.algorithm}_direct"
        )
        super().__init__(sat_cfg, name=resolved_name, safety_filter=safety_filter)

        if self._meta.residual_mode:
            if base_controller is not None:
                self._base_ctrl: Controller | None = base_controller
            else:
                base_name = self._meta.base_controller or "pd"
                self._base_ctrl = build_controller(base_name, sat_cfg)
        else:
            self._base_ctrl = None

        self._alpha: Vec6 = np.asarray(self._meta.alpha_vec6, dtype=np.float64)
        self._normalizer = StateNormalizer(self._meta.to_normalizer_config())
        self._estimator: AccelEstimator = build_accel_estimator(
            self._meta.estimator_type,
            sat_cfg,
            q_accel=self._meta.estimator_q_accel,
            r_pos=self._meta.estimator_r_pos,
            r_vel=self._meta.estimator_r_vel,
            tau_s=self._meta.estimator_tau_s,
        )
        self._action_repeat: int = max(1, int(self._meta.action_repeat))
        self._step_idx: int = 0
        self._cached_delta_u: Vec6 = np.zeros(6, dtype=np.float64)
        self._last_cmd: ControlCommand | None = None

    @property
    def metadata(self) -> ReleaseMetadata:
        return self._meta

    def reset(self) -> None:
        super().reset()
        if self._base_ctrl is not None:
            self._base_ctrl.reset()
        self._estimator.reset()
        self._step_idx = 0
        self._cached_delta_u = np.zeros(6, dtype=np.float64)
        self._last_cmd = None

    def _compute_raw(
        self,
        state: State6DOF,
        ref: ReferencePose,
        err: TrackingError,
        t: float,
    ) -> ControlCommand:
        if self._meta.obs_dim == 18:
            a_hat_t = self._estimator.update(t, state, applied_cmd=self._last_cmd)
            obs = self._normalizer.transform_error_18(err, a_hat_t=a_hat_t)
        else:
            obs = self._normalizer.transform_error(err)

        # 严格对齐训练期双速率 ZOH 保持节拍（action_repeat=5 时外环 1 Hz 刷新，内环 PD 仍 5 Hz）
        if self._step_idx % self._action_repeat == 0:
            obs_t = obs_to_tensor(obs, self._device).unsqueeze(0)
            with torch.no_grad():
                delta_arr = self._actor.act_deterministic(obs_t).squeeze(0).cpu().numpy()
            self._cached_delta_u = np.asarray(delta_arr, dtype=np.float64)
        self._step_idx += 1

        if self._meta.residual_mode:
            assert self._base_ctrl is not None
            u_base = self._base_ctrl.compute(state, ref, t).to_vec6()
        else:
            u_base = np.zeros(6, dtype=np.float64)

        alpha_cur = effective_alpha(
            self._alpha,
            err.pointing_err_rad,
            att_alpha_min_nm=self._meta.att_alpha_min_nm,
            att_alpha_gate_deg=self._meta.att_alpha_gate_deg,
        )
        q_frame = state.q_ob if self._meta.force_frame == "lvlh" else None
        return compose_command(
            u_base, self._cached_delta_u, alpha_cur, self._sat_cfg.actuators, q_ob=q_frame
        )

    def compute(self, state: State6DOF, ref: ReferencePose, t: float) -> ControlCommand:
        """执行统一前向推理与可选安全滤波，并记录最终实际施加指令供滑窗估计器使用。"""
        cmd = super().compute(state, ref, t)
        self._last_cmd = cmd
        return cmd
