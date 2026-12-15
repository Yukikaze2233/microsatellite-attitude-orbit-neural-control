"""Layer 2 光滑边界层饱和滑模控制器（SMC，黄金四方对照组②）。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from microsat_ipac.controllers.base import BaseController, as_gain_vec3, reference_feedforward
from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, ReferencePose, State6DOF, TrackingError
from microsat_ipac.core.protocols import SafetyFilter
from microsat_ipac.core.quaternion import quat_to_dcm
from microsat_ipac.core.registry import register_controller
from microsat_ipac.core.types import Vec3

__all__ = ["SMCController"]


def _boundary_layer(surface: Vec3, phi: Vec3, mode: str) -> Vec3:
    scaled = surface / phi
    if mode == "tanh":
        return np.tanh(scaled).astype(np.float64, copy=False)
    if mode == "sat":
        return np.clip(scaled, -1.0, 1.0).astype(np.float64, copy=False)
    raise ValueError(f"不支持的边界层函数 '{mode}'，仅支持 'tanh' 或 'sat'。")


@register_controller("smc")
class SMCController(BaseController):
    """6-DOF 光滑边界层滑模控制器（采用 ``tanh`` / ``sat`` 抑制飞轮与推力器抖振）。

    滑模面定义：
    - 轨道滑模面：``s_r = e_v + lambda_pos * e_r``
    - 姿态滑模面：``s_w = omega_e + 2 * lambda_att * q_ev``（基于 ``q_e0 >= 0`` 防退绕）
    """

    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        *,
        lambda_pos: float | Sequence[float] = (0.08, 0.08, 0.08),
        k_pos: float | Sequence[float] = (0.30, 0.30, 0.30),
        phi_pos: float | Sequence[float] = (0.05, 0.05, 0.05),
        lambda_att: float | Sequence[float] = (0.45, 0.45, 0.45),
        k_att: float | Sequence[float] = (0.012, 0.012, 0.012),
        phi_att: float | Sequence[float] = (0.03, 0.03, 0.03),
        boundary_layer_fn: str = "tanh",
        use_cw_feedforward: bool = True,
        safety_filter: SafetyFilter | None = None,
    ) -> None:
        super().__init__(sat_cfg, name="smc", safety_filter=safety_filter)
        mode = boundary_layer_fn.strip().lower()
        if mode not in {"tanh", "sat"}:
            raise ValueError(f"boundary_layer_fn 必须为 'tanh' 或 'sat'，实际为 '{mode}'。")
        self._lambda_pos = as_gain_vec3(lambda_pos, "lambda_pos")
        self._k_pos = as_gain_vec3(k_pos, "k_pos")
        self._phi_pos = as_gain_vec3(phi_pos, "phi_pos")
        self._lambda_att = as_gain_vec3(lambda_att, "lambda_att")
        self._k_att = as_gain_vec3(k_att, "k_att")
        self._phi_att = as_gain_vec3(phi_att, "phi_att")
        if bool(np.any(self._phi_pos <= 0.0)) or bool(np.any(self._phi_att <= 0.0)):
            raise ValueError("边界层厚度 phi_pos 与 phi_att 必须严格大于 0。")
        self._bl_mode = mode
        self._use_cw_ff = bool(use_cw_feedforward)

    def _compute_raw(
        self,
        state: State6DOF,
        ref: ReferencePose,
        err: TrackingError,
        t: float,
    ) -> ControlCommand:
        del t
        f_ff_o, tau_ff_b = reference_feedforward(
            state, ref, err, self._sat_cfg, use_cw_feedforward=self._use_cw_ff
        )
        # 轨道等效控制 + 光滑切换律
        s_r = err.e_v + self._lambda_pos * err.e_r
        f_o = (
            f_ff_o
            - self._sat_cfg.mass_kg * (self._lambda_pos * err.e_v)
            - self._k_pos * _boundary_layer(s_r, self._phi_pos, self._bl_mode)
        )
        f_b = quat_to_dcm(state.q_ob).T @ f_o

        # 姿态误差四元数精确运动学导数 + 光滑切换律
        q_ev = err.q_e[1:4]
        q_ev_dot = 0.5 * (float(err.q_e[0]) * err.omega_e + np.cross(q_ev, err.omega_e))
        s_w = err.omega_e + 2.0 * self._lambda_att * q_ev
        tau_b = (
            tau_ff_b
            - self._sat_cfg.inertia @ (2.0 * self._lambda_att * q_ev_dot)
            - self._k_att * _boundary_layer(s_w, self._phi_att, self._bl_mode)
        )
        return ControlCommand(force_b=f_b, torque_b=tau_b)
