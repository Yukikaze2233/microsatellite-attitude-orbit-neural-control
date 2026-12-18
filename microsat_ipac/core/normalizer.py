"""式 (4) 15/18 维状态归一化器、无作弊目标机动估计器（滑窗/CA-KF）与统一指令合成函数。"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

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
from microsat_ipac.core.types import Obs15, Obs18, Quat4, Vec3, Vec6

_ZERO_ACCEL: Vec3 = np.zeros(3, dtype=np.float64)
_ZERO_ACCEL.setflags(write=False)
_EYE3 = np.eye(3, dtype=np.float64)
_EYE3.setflags(write=False)
_H_CA = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
_H_CA.setflags(write=False)


@runtime_checkable
class AccelEstimator(Protocol):
    """无作弊目标相对机动加速度估计器统一协议（滑窗 EMA / 9 维 Singer CA-KF）。"""

    @property
    def estimate(self) -> Vec3: ...

    def reset(self) -> None: ...

    def update(
        self, t: float, state: State6DOF, applied_cmd: ControlCommand | None = None
    ) -> Vec3: ...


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


class KalmanAccelEstimator:
    """信息非完备条件下的 9 维 Singer 常加速度卡尔曼滤波估计器（CA-KF，严禁读取真值）。

    三轴按 3×3 块对角解耦，每轴维护状态 ``x_i = [r_i, v_i, a_{t,i}]^T``，满足
    ``dv_o/dt = a_cw(r, v) + C_ob(q) @ F_b / m_0 - a_t`` 与 Singer 相关衰减
    ``a_t(k+1) = exp(-dt / tau_s) * a_t(k)``。同时融合位置与速度量测，并通过
    NIS（归一化新息平方）自适应放大过程噪声，兼顾强噪测抑制（>80%）与突发机动快跟。
    """

    __slots__ = (
        "_estimate",
        "_max_accel",
        "_nis_threshold",
        "_p",
        "_prev_cmd",
        "_prev_state",
        "_prev_t",
        "_q_accel",
        "_r_mat",
        "_r_pos",
        "_r_vel",
        "_sat_cfg",
        "_tau_s",
        "_x",
    )

    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        *,
        q_accel: float = 1.5e-5,
        r_pos: float = 2.5e-3,
        r_vel: float = 2.5e-5,
        tau_s: float = 20.0,
        nis_threshold: float = 9.0,
        max_accel_mps2: float = 0.05,
    ) -> None:
        if q_accel <= 0.0 or r_pos <= 0.0 or r_vel <= 0.0 or tau_s <= 0.0:
            raise ValueError("q_accel / r_pos / r_vel / tau_s 必须均大于 0。")
        if nis_threshold < 0.0 or max_accel_mps2 <= 0.0:
            raise ValueError("nis_threshold 必须 >= 0 且 max_accel_mps2 必须 > 0。")
        self._sat_cfg = sat_cfg
        self._q_accel = float(q_accel)
        self._r_pos = float(r_pos)
        self._r_vel = float(r_vel)
        self._r_mat = np.diag([self._r_pos, self._r_vel]).astype(np.float64)
        self._tau_s = float(tau_s)
        self._nis_threshold = float(nis_threshold)
        self._max_accel = float(max_accel_mps2)
        self._prev_t: float | None = None
        self._prev_state: State6DOF | None = None
        self._prev_cmd: ControlCommand | None = None
        self._x = np.zeros((3, 3), dtype=np.float64)
        self._p = np.zeros((3, 3, 3), dtype=np.float64)
        self._estimate: Vec3 = np.zeros(3, dtype=np.float64)

    @property
    def estimate(self) -> Vec3:
        """返回当前滤波估计的目标相对机动加速度 ``a_hat_t``（副本）。"""
        return self._estimate.copy()

    @property
    def filtered_pos(self) -> Vec3:
        """返回卡尔曼滤波去噪后的相对位置估计 ``r_hat_o``（副本）。"""
        return self._x[:, 0].copy()

    @property
    def filtered_vel(self) -> Vec3:
        """返回卡尔曼滤波去噪后的相对速度估计 ``v_hat_o``（副本）。"""
        return self._x[:, 1].copy()

    def reset(self) -> None:
        """清空滤波器状态与协方差矩阵。"""
        self._prev_t = None
        self._prev_state = None
        self._prev_cmd = None
        self._x.fill(0.0)
        self._p.fill(0.0)
        self._estimate = np.zeros(3, dtype=np.float64)

    def update(self, t: float, state: State6DOF, applied_cmd: ControlCommand | None = None) -> Vec3:
        """输入当前时刻带噪量测与上一周期施加指令，执行一步 Singer CA-KF 预测-更新。"""
        t_cur = float(t)
        if self._prev_t is None or self._prev_state is None:
            self._x[:, 0] = state.r_o
            self._x[:, 1] = state.v_o
            self._x[:, 2] = 0.0
            p0 = np.diag([self._r_pos, self._r_vel, 1.0e-4]).astype(np.float64)
            for axis in range(3):
                self._p[axis] = p0
            self._estimate = np.zeros(3, dtype=np.float64)
            self._prev_t = t_cur
            self._prev_state = state
            if applied_cmd is not None:
                self._prev_cmd = applied_cmd
            return self._estimate.copy()

        dt = t_cur - self._prev_t
        if dt > 1e-9:
            r_ref = self._x[:, 0]
            v_ref = self._x[:, 1]
            n = self._sat_cfg.orbit.mean_motion
            a_cw = np.array(
                [
                    3.0 * n * n * r_ref[0] + 2.0 * n * v_ref[1],
                    -2.0 * n * v_ref[0],
                    -n * n * r_ref[2],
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
            u_known = a_cw + a_ctrl

            phi = math.exp(-dt / self._tau_s)
            dt2 = dt * dt
            dt3 = dt2 * dt
            dt4 = dt3 * dt
            dt5 = dt4 * dt
            f_mat = np.array(
                [
                    [1.0, dt, -0.5 * dt2],
                    [0.0, 1.0, -dt],
                    [0.0, 0.0, phi],
                ],
                dtype=np.float64,
            )
            b_vec = np.array([0.5 * dt2, dt, 0.0], dtype=np.float64)
            q_base = self._q_accel * np.array(
                [
                    [dt5 / 20.0, dt4 / 8.0, -dt3 / 6.0],
                    [dt4 / 8.0, dt3 / 3.0, -dt2 / 2.0],
                    [-dt3 / 6.0, -dt2 / 2.0, dt],
                ],
                dtype=np.float64,
            )

            for axis in range(3):
                x_pred = f_mat @ self._x[axis] + b_vec * float(u_known[axis])
                fp_ft = f_mat @ self._p[axis] @ f_mat.T
                p_pred = fp_ft + q_base

                y0 = float(state.r_o[axis]) - float(x_pred[0])
                y1 = float(state.v_o[axis]) - float(x_pred[1])
                s00 = float(p_pred[0, 0]) + self._r_pos
                s01 = float(p_pred[0, 1])
                s11 = float(p_pred[1, 1]) + self._r_vel
                det = max(s00 * s11 - s01 * s01, 1e-18)
                nis = (s11 * y0 * y0 - 2.0 * s01 * y0 * y1 + s00 * y1 * y1) / det

                if self._nis_threshold > 0.0 and nis > self._nis_threshold:
                    q_scale = 1.0 + min((nis - self._nis_threshold) * 15.0, 200.0)
                    p_pred = fp_ft + q_scale * q_base
                    s00 = float(p_pred[0, 0]) + self._r_pos
                    s01 = float(p_pred[0, 1])
                    s11 = float(p_pred[1, 1]) + self._r_vel
                    det = max(s00 * s11 - s01 * s01, 1e-18)

                inv_det = 1.0 / det
                s_inv = np.array(
                    [[s11 * inv_det, -s01 * inv_det], [-s01 * inv_det, s00 * inv_det]],
                    dtype=np.float64,
                )
                k_gain = p_pred[:, :2] @ s_inv
                innov = np.array([y0, y1], dtype=np.float64)
                x_upd = x_pred + k_gain @ innov
                i_kh = _EYE3 - k_gain @ _H_CA
                p_upd = i_kh @ p_pred @ i_kh.T + k_gain @ self._r_mat @ k_gain.T
                self._x[axis] = x_upd
                self._p[axis] = 0.5 * (p_upd + p_upd.T)

            a_hat = self._x[:, 2].copy()
            norm_a = float(np.linalg.norm(a_hat))
            if norm_a > self._max_accel:
                a_hat = a_hat * (self._max_accel / norm_a)
                self._x[:, 2] = a_hat
            self._estimate = a_hat

        self._prev_t = t_cur
        self._prev_state = state
        if applied_cmd is not None:
            self._prev_cmd = applied_cmd
        return self._estimate.copy()


def build_accel_estimator(
    kind: str,
    sat_cfg: MicroSatConfig,
    *,
    alpha_ema: float = 0.35,
    q_accel: float = 1.5e-5,
    r_pos: float = 2.5e-3,
    r_vel: float = 2.5e-5,
    tau_s: float = 20.0,
    max_accel_mps2: float = 0.05,
) -> AccelEstimator:
    """按配置名称构建目标机动加速度估计器（``'ema_diff'`` 或 ``'ca_kf'``）。"""
    key = kind.strip().lower()
    if key in {"ema_diff", "sliding_window", "ema"}:
        return SlidingWindowAccelEstimator(
            sat_cfg, alpha_ema=alpha_ema, max_accel_mps2=max_accel_mps2
        )
    if key in {"ca_kf", "kalman", "singer_kf"}:
        return KalmanAccelEstimator(
            sat_cfg,
            q_accel=q_accel,
            r_pos=r_pos,
            r_vel=r_vel,
            tau_s=tau_s,
            max_accel_mps2=max_accel_mps2,
        )
    raise ValueError(f"不支持的估计器类型 '{kind}'，可选 'ema_diff' 或 'ca_kf'。")


def effective_alpha(
    alpha_vec6: ArrayLike,
    pointing_err_rad: float,
    *,
    att_alpha_min_nm: float | None = None,
    att_alpha_gate_deg: float = 10.0,
) -> Vec6:
    """计算可选姿态误差门控后的 6 维残差权威矢量（未启用门控时原样返回）。

    当 ``att_alpha_min_nm`` 非空时，力矩通道按
    ``alpha_tau(theta) = alpha_min + (alpha_max - alpha_min) * tanh(|theta| / theta_gate)``
    自适应缩放：大角机动时释放高权威加速快捕，稳态对准时自动收缩权威以抑制噪测力矩抖振。
    """
    arr = np.asarray(alpha_vec6, dtype=np.float64).copy()
    if arr.shape != (6,):
        raise ValueError(f"alpha_vec6 必须具有形状 (6,)，实际为 {arr.shape}。")
    if att_alpha_min_nm is None:
        return arr
    gate_rad = math.radians(max(float(att_alpha_gate_deg), 1e-3))
    gate = math.tanh(abs(float(pointing_err_rad)) / gate_rad)
    a_min = float(att_alpha_min_nm)
    arr[3:6] = a_min + (arr[3:6] - a_min) * gate
    return arr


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
    "AccelEstimator",
    "KalmanAccelEstimator",
    "SlidingWindowAccelEstimator",
    "StateNormalizer",
    "build_accel_estimator",
    "compose_command",
    "effective_alpha",
]
