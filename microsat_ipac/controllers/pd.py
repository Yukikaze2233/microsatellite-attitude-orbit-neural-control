"""Layer 2 经典解耦 PD 控制器（黄金四方对照组①，亦作残差 RL 物理稳定基线 u_base）。"""

from __future__ import annotations

from collections.abc import Sequence

from microsat_ipac.controllers.base import BaseController, as_gain_vec3, reference_feedforward
from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, ReferencePose, State6DOF, TrackingError
from microsat_ipac.core.protocols import SafetyFilter
from microsat_ipac.core.quaternion import quat_to_dcm
from microsat_ipac.core.registry import register_controller

__all__ = ["PDController"]


@register_controller("pd")
class PDController(BaseController):
    """带 C-W 自然加速度前馈的轨道 PD 与标量在前四元数姿态 PD 耦合控制器。

    控制律（对齐开题报告与 ``configs/algo/pd.yaml`` 力/力矩量纲）：
    - 轨道：``F_b = C_ob^T @ (m (a_d - a_cw) - K_p,r * e_r - K_d,r * e_v)``
    - 姿态：``tau_b = tau_ff_b - 2 K_p,att * q_ev - K_d,att * omega_e``
    """

    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        *,
        kp_pos: float | Sequence[float] = (0.04, 0.04, 0.04),
        kd_pos: float | Sequence[float] = (1.6, 1.6, 1.6),
        kp_att: float | Sequence[float] = (0.06, 0.075, 0.09),
        kd_att: float | Sequence[float] = (0.20, 0.25, 0.30),
        use_cw_feedforward: bool = True,
        safety_filter: SafetyFilter | None = None,
    ) -> None:
        super().__init__(sat_cfg, name="pd", safety_filter=safety_filter)
        self._kp_pos = as_gain_vec3(kp_pos, "kp_pos")
        self._kd_pos = as_gain_vec3(kd_pos, "kd_pos")
        self._kp_att = as_gain_vec3(kp_att, "kp_att")
        self._kd_att = as_gain_vec3(kd_att, "kd_att")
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
        f_o = f_ff_o - self._kp_pos * err.e_r - self._kd_pos * err.e_v
        f_b = quat_to_dcm(state.q_ob).T @ f_o
        tau_b = tau_ff_b - 2.0 * self._kp_att * err.q_e[1:4] - self._kd_att * err.omega_e
        return ControlCommand(force_b=f_b, torque_b=tau_b)
