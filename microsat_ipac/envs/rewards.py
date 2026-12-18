"""Layer 3 式 (5) 无量纲多目标稠密奖励函数（含 625× 量纲平衡与显式光学视场 FOV 保持项）。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from microsat_ipac.core.config import ActuatorLimits, ObservationConfig
from microsat_ipac.core.models import TrackingError
from microsat_ipac.core.types import Vec6

__all__ = [
    "CompositeReward",
    "RewardWeights",
]


@dataclass(frozen=True, slots=True)
class RewardWeights:
    """式 (5) 多目标稠密奖励权重配置（全正实数/非负实数）。"""

    w_r: float = 2.0
    k_r: float = 0.1
    w_theta: float = 2.0
    k_theta: float = 2.0
    w_theta_fine: float = 0.0
    k_theta_fine: float = 18.0
    w_v: float = 0.2
    w_omega: float = 0.5
    w_u: float = 0.05
    w_du: float = 0.02
    w_fov_bonus: float = 0.5
    w_fov_penalty: float = 1.0
    w_range_penalty: float = 0.5
    diverge_penalty: float = 20.0
    fov_margin_shaping: bool = False

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> RewardWeights:
        if data is None:
            return cls()
        return cls(
            w_r=float(data.get("w_r", 2.0)),
            k_r=float(data.get("k_r", 0.1)),
            w_theta=float(data.get("w_theta", 2.0)),
            k_theta=float(data.get("k_theta", 2.0)),
            w_theta_fine=float(data.get("w_theta_fine", 0.0)),
            k_theta_fine=float(data.get("k_theta_fine", 18.0)),
            w_v=float(data.get("w_v", 0.2)),
            w_omega=float(data.get("w_omega", 0.5)),
            w_u=float(data.get("w_u", 0.05)),
            w_du=float(data.get("w_du", 0.02)),
            w_fov_bonus=float(data.get("w_fov_bonus", 0.5)),
            w_fov_penalty=float(data.get("w_fov_penalty", 1.0)),
            w_range_penalty=float(data.get("w_range_penalty", 0.5)),
            diverge_penalty=float(data.get("diverge_penalty", 20.0)),
            fov_margin_shaping=bool(data.get("fov_margin_shaping", False)),
        )


class CompositeReward:
    """式 (5) 多目标无量纲稠密奖励实现（满足 ``core.protocols.RewardFunction``）。

    核心特性：
    - 能耗与指令平滑项严格按执行器上限无量纲化 ``u_tilde = u_cmd / u_max ∈ [-1, 1]^6``，
      彻底消除推力（0.5 N）与飞轮力矩（0.02 N·m）之间的 ``625×`` 平方量纲失衡；
    - 显式融合光学载荷视场锥（FOV 半角 15°）与有效观测距离带 ``[20, 200] m`` 奖惩项
      ``r_FOV``，并支持课程调度因子 ``fov_shaping_scale ∈ [0, 1]`` 平滑渐进开启。
    """

    __slots__ = ("_inv_u_max", "_obs_cfg", "_weights")

    def __init__(
        self,
        limits: ActuatorLimits | None = None,
        weights: RewardWeights | None = None,
        obs_cfg: ObservationConfig | None = None,
    ) -> None:
        act = limits if limits is not None else ActuatorLimits()
        self._inv_u_max: Vec6 = (1.0 / act.u_max_vec6).astype(np.float64, copy=False)
        self._weights: RewardWeights = weights if weights is not None else RewardWeights()
        self._obs_cfg: ObservationConfig = obs_cfg if obs_cfg is not None else ObservationConfig()

    @property
    def weights(self) -> RewardWeights:
        return self._weights

    @property
    def obs_cfg(self) -> ObservationConfig:
        return self._obs_cfg

    def compute(
        self,
        err: TrackingError,
        u_cmd: Vec6,
        prev_u_cmd: Vec6,
        is_first_step: bool,
        *,
        range_m: float | None = None,
        fov_shaping_scale: float = 1.0,
    ) -> tuple[float, dict[str, float]]:
        """计算单步总奖励与各分项拆解字典。"""
        w = self._weights
        pos_norm = float(np.linalg.norm(err.e_r))
        vel_norm = float(np.linalg.norm(err.e_v))
        omega_norm = float(np.linalg.norm(err.omega_e))
        theta_err = float(err.pointing_err_rad)

        r_pos = w.w_r * math.exp(-w.k_r * pos_norm)
        r_att = w.w_theta * math.exp(-w.k_theta * theta_err)
        if w.w_theta_fine > 0.0:
            r_att += w.w_theta_fine * math.exp(-w.k_theta_fine * theta_err)
        r_vel = -w.w_v * vel_norm
        r_omega = -w.w_omega * omega_norm

        u_tilde = np.asarray(u_cmd, dtype=np.float64) * self._inv_u_max
        r_energy = -w.w_u * float(np.dot(u_tilde, u_tilde))

        if is_first_step:
            r_smooth = 0.0
        else:
            prev_tilde = np.asarray(prev_u_cmd, dtype=np.float64) * self._inv_u_max
            du_tilde = u_tilde - prev_tilde
            r_smooth = -w.w_du * float(np.dot(du_tilde, du_tilde))

        # 显式光学视场锥（FOV）与有效观测距离带保持项 r_FOV
        r_fov = 0.0
        scale = max(0.0, float(fov_shaping_scale))
        if scale > 0.0:
            fov_rad = self._obs_cfg.fov_half_angle_rad
            in_fov = theta_err <= fov_rad
            in_range = True if range_m is None else self._obs_cfg.is_in_range(range_m)

            if in_fov and in_range:
                if w.fov_margin_shaping:
                    margin = max(0.0, 1.0 - theta_err / max(fov_rad, 1e-6))
                    r_fov += w.w_fov_bonus * (0.5 + 0.5 * margin)
                else:
                    r_fov += w.w_fov_bonus
            else:
                if not in_fov:
                    excess_rad = theta_err - fov_rad
                    r_fov -= w.w_fov_penalty * (1.0 + excess_rad / max(fov_rad, 1e-6))
                if range_m is not None and not in_range:
                    if range_m < self._obs_cfg.range_min_m:
                        gap = (self._obs_cfg.range_min_m - range_m) / self._obs_cfg.range_min_m
                    else:
                        gap = (range_m - self._obs_cfg.range_max_m) / self._obs_cfg.range_max_m
                    r_fov -= w.w_range_penalty * (1.0 + gap)
            r_fov *= scale

        total = r_pos + r_att + r_vel + r_omega + r_energy + r_smooth + r_fov
        terms = {
            "r_pos": r_pos,
            "r_att": r_att,
            "r_vel": r_vel,
            "r_omega": r_omega,
            "r_energy": r_energy,
            "r_smooth": r_smooth,
            "r_fov": r_fov,
            "total": total,
        }
        return total, terms
