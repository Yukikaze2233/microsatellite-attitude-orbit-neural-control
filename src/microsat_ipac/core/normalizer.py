"""式 (4) 15 维状态归一化器与残差/直驱统一控制指令合成函数（训练-推理零偏差共享）。"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from microsat_ipac.core.config import ActuatorLimits, NormalizerConfig
from microsat_ipac.core.models import (
    ControlCommand,
    ReferencePose,
    State6DOF,
    TrackingError,
    compute_tracking_error,
)
from microsat_ipac.core.types import Obs15


class StateNormalizer:
    """将唯一误差真源 ``TrackingError`` 映射为式 (4) 15 维 ``float32`` 归一化状态。

    特征排列冻结为：
    ``[e_r / L0 (3), e_v / V0 (3), q_ev (3), omega_e / Omega0 (3), u_los_b (3)]``，
    最终逐维裁剪至 ``[-obs_clip, obs_clip]``。
    """

    __slots__ = ("_clip", "_inv_l0", "_inv_omega0", "_inv_v0", "cfg")

    def __init__(self, cfg: NormalizerConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else NormalizerConfig()
        self._inv_l0: float = 1.0 / self.cfg.l0_m
        self._inv_v0: float = 1.0 / self.cfg.v0_mps
        self._inv_omega0: float = 1.0 / self.cfg.omega0_rad_s
        self._clip: float = self.cfg.obs_clip

    def transform_error(self, err: TrackingError) -> Obs15:
        """将 ``TrackingError`` 映射为裁剪后的 ``float32 (15,)`` 观测矢量。"""
        obs_f64 = np.concatenate(
            (
                err.e_r * self._inv_l0,
                err.e_v * self._inv_v0,
                err.q_e[1:4],
                err.omega_e * self._inv_omega0,
                err.u_los_b,
            )
        )
        clipped = np.clip(obs_f64, -self._clip, self._clip)
        return clipped.astype(np.float32, copy=False)

    def transform(
        self,
        state: State6DOF,
        ref: ReferencePose,
        boresight_b: ArrayLike | None = None,
    ) -> Obs15:
        """由当前状态与参考位姿直接计算 15 维归一化观测（内部复用 ``compute_tracking_error``）。"""
        return self.transform_error(
            compute_tracking_error(state, ref, boresight_b=boresight_b)
        )


def compose_command(
    u_base: ArrayLike,
    delta_u_nn: ArrayLike,
    alpha: ArrayLike,
    limits: ActuatorLimits,
) -> ControlCommand:
    """式 (4) 物理基线与残差神经网络指令叠加，并经执行器硬饱和限幅记录饱和标志位。

    ``u_cmd = clip(u_base + alpha * delta_u_nn, -u_max, u_max)``。
    直驱消融模式仅需传入 ``u_base = zeros(6)`` 且 ``alpha = u_max``，零代码分叉。
    """
    base_arr = np.asarray(u_base, dtype=np.float64)
    delta_arr = np.asarray(delta_u_nn, dtype=np.float64)
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    for arr, name in (
        (base_arr, "u_base"),
        (delta_arr, "delta_u_nn"),
        (alpha_arr, "alpha"),
    ):
        if arr.shape != (6,):
            raise ValueError(f"{name} 必须具有形状 (6,)，实际为 {arr.shape}。")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} 包含 NaN 或 Inf。")

    total = base_arr + alpha_arr * delta_arr
    return ControlCommand.from_vec6(total, limits=limits)


__all__ = [
    "StateNormalizer",
    "compose_command",
]
