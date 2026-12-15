"""式 (4) 15/18 维状态归一化器、无作弊目标机动滑窗估计器与统一指令合成函数。"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from microsat_ipac.core.config import ActuatorLimits, MicroSatConfig, NormalizerConfig
from microsat_ipac.core.models import (
    ControlCommand,
    ReferencePose,
    State6DOF,
    TrackingError,
    compute_tracking_error,
)
from microsat_ipac.core.quaternion import quat_to_dcm
from microsat_ipac.core.types import Obs15, Obs18, Quat4, Vec3

_ZERO_ACCEL: Vec3 = np.zeros(3, dtype=np.float64)
_ZERO_ACCEL.setflags(write=False)


class SlidingWindowAccelEstimator:
    """信息非完备条件下的目标星相对机动加速度滑窗估计器（严禁读取真实规避推力）。

    仅利用星上历史相对位速量测与追踪星标称动力学残差：
        ``a_t_raw ≈ a_cw(r, v) + C_ob(q) @ F_b / m_0 - (v_k - v_{k-1}) / dt``
    经指数滑动平均（EMA）平滑与物理幅值限幅输出 ``a_hat_t ∈ R^3`` [m/s^2]。
    """

    __slots__ = (
        "_alpha_ema",
        "_estimate",
        "_max_accel",
        "_prev_cmd",
        "_prev_state",
        "_prev_t",
        "_sat_cfg",
    )

    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        *,
        alpha_ema: float = 0.35,
        max_accel_mps2: float = 0.05,
    ) -> None:
        if not (0.0 < alpha_ema <= 1.0):
            raise ValueError(f"alpha_ema 必须位于 (0, 1]，实际为 {alpha_ema}。")
        if max_accel_mps2 <= 0.0:
            raise ValueError(f"max_accel_mps2 必须大于 0，实际为 {max_accel_mps2}。")
        self._sat_cfg = sat_cfg
        self._alpha_ema = float(alpha_ema)
        self._max_accel = float(max_accel_mps2)
        self._prev_t: float | None = None
        self._prev_state: State6DOF | None = None
        self._prev_cmd: ControlCommand | None = None
        self._estimate: Vec3 = np.zeros(3, dtype=np.float64)

    @property
    def estimate(self) -> Vec3:
        """返回当前估计的目标相对机动加速度 ``a_hat_t``（副本，防止外部篡改）。"""
        return self._estimate.copy()

    def reset(self) -> None:
        """清空历史量测与滤波器状态。"""
        self._prev_t = None
        self._prev_state = None
        self._prev_cmd = None
        self._estimate = np.zeros(3, dtype=np.float64)

    def update(self, t: float, state: State6DOF, applied_cmd: ControlCommand | None = None) -> Vec3:
        """输入当前时刻量测并更新目标机动估计（``applied_cmd`` 为上一周期施加的追踪星指令）。"""
        t_cur = float(t)
        if self._prev_state is not None and self._prev_t is not None:
            dt = t_cur - self._prev_t
            if dt > 1e-9:
                # 中点 C-W 标称加速度 + 追踪星已知标称推力加速度
                r_mid = 0.5 * (self._prev_state.r_o + state.r_o)
                v_mid = 0.5 * (self._prev_state.v_o + state.v_o)
                n = self._sat_cfg.orbit.mean_motion
                a_cw = np.array(
                    [
                        3.0 * n * n * r_mid[0] + 2.0 * n * v_mid[1],
                        -2.0 * n * v_mid[0],
                        -n * n * r_mid[2],
                    ],
                    dtype=np.float64,
                )
                cmd_used = applied_cmd if applied_cmd is not None else self._prev_cmd
                if cmd_used is not None:
                    c_prev = quat_to_dcm(self._prev_state.q_ob)
                    c_cur = quat_to_dcm(state.q_ob)
                    a_ctrl = (
                        0.5 * (c_prev @ cmd_used.force_b + c_cur @ cmd_used.force_b)
                        / self._sat_cfg.mass_kg
                    )
                else:
                    a_ctrl = _ZERO_ACCEL

                a_meas = (state.v_o - self._prev_state.v_o) / dt
                a_t_raw = (a_cw + a_ctrl) - a_meas
                norm_raw = float(np.linalg.norm(a_t_raw))
                if norm_raw > self._max_accel:
                    a_t_raw = a_t_raw * (self._max_accel / norm_raw)
                self._estimate = (
                    (1.0 - self._alpha_ema) * self._estimate + self._alpha_ema * a_t_raw
                )

        self._prev_t = t_cur
        self._prev_state = state
        if applied_cmd is not None:
            self._prev_cmd = applied_cmd
        return self._estimate.copy()


class StateNormalizer:
    """将唯一误差真源 ``TrackingError`` 映射为 15 维或 18 维 ``float32`` 归一化状态。

    特征排列冻结为：
    - 15 维：``[e_r / L0 (3), e_v / V0 (3), q_ev (3), omega_e / Omega0 (3), u_los_b (3)]``
    - 18 维：在 15 维基础上追加 ``a_hat_t / A0 (3)``（目标相对机动加速度滑窗估计）
    最终逐维裁剪至 ``[-obs_clip, obs_clip]``。
    """

    __slots__ = ("_clip", "_inv_a0", "_inv_l0", "_inv_omega0", "_inv_v0", "cfg")

    def __init__(self, cfg: NormalizerConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else NormalizerConfig()
        self._inv_l0: float = 1.0 / self.cfg.l0_m
        self._inv_v0: float = 1.0 / self.cfg.v0_mps
        self._inv_omega0: float = 1.0 / self.cfg.omega0_rad_s
        self._inv_a0: float = 1.0 / self.cfg.a0_mps2
        self._clip: float = self.cfg.obs_clip

    def _base_obs15_f64(self, err: TrackingError) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return np.concatenate(
            (
                err.e_r * self._inv_l0,
                err.e_v * self._inv_v0,
                err.q_e[1:4],
                err.omega_e * self._inv_omega0,
                err.u_los_b,
            )
        )

    def transform_error(self, err: TrackingError) -> Obs15:
        """将 ``TrackingError`` 映射为裁剪后的 ``float32 (15,)`` 观测矢量。"""
        clipped = np.clip(self._base_obs15_f64(err), -self._clip, self._clip)
        return clipped.astype(np.float32, copy=False)

    def transform_error_18(
        self,
        err: TrackingError,
        a_hat_t: ArrayLike | None = None,
    ) -> Obs18:
        """将 ``TrackingError`` 与目标机动估计映射为 ``float32 (18,)`` 耦合观测矢量。"""
        if a_hat_t is None:
            a_scaled = _ZERO_ACCEL
        else:
            a_arr = np.asarray(a_hat_t, dtype=np.float64)
            if a_arr.shape != (3,) or not bool(np.all(np.isfinite(a_arr))):
                raise ValueError(f"a_hat_t 必须为有限的 (3,) 矢量，实际形状为 {a_arr.shape}。")
            a_scaled = a_arr * self._inv_a0
        obs_f64 = np.concatenate((self._base_obs15_f64(err), a_scaled))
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

    def transform_18(
        self,
        state: State6DOF,
        ref: ReferencePose,
        a_hat_t: ArrayLike | None = None,
        boresight_b: ArrayLike | None = None,
    ) -> Obs18:
        """由当前状态、参考位姿与目标机动估计直接计算 18 维归一化观测。"""
        return self.transform_error_18(
            compute_tracking_error(state, ref, boresight_b=boresight_b),
            a_hat_t=a_hat_t,
        )


def compose_command(
    u_base: ArrayLike,
    delta_u_nn: ArrayLike,
    alpha: ArrayLike,
    limits: ActuatorLimits,
    *,
    q_ob: Quat4 | None = None,
) -> ControlCommand:
    """式 (4) 物理基线与残差神经网络指令叠加，并经执行器硬饱和限幅记录饱和标志位。

    当传入当前星体相对轨道系姿态四元数 ``q_ob`` 时，平动残差 ``delta_u_nn[:3]`` 在
    LVLH 轨道系表达并经精确运动学 ``C_ob^T @ (alpha_F * delta_F_o)`` 旋入星体系，
    与观测 ``[e_r, e_v, a_hat_t]`` 严格保持 SO(3) 坐标等变；力矩残差保持在星体系。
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

    scaled_delta = alpha_arr * delta_arr
    if q_ob is not None:
        c_bo = quat_to_dcm(q_ob).T
        scaled_delta = np.concatenate((c_bo @ scaled_delta[:3], scaled_delta[3:6]))

    total = base_arr + scaled_delta
    return ControlCommand.from_vec6(total, limits=limits)


__all__ = [
    "SlidingWindowAccelEstimator",
    "StateNormalizer",
    "compose_command",
]
