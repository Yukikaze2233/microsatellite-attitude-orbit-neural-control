"""Layer 2 线性化滚动时域模型预测控制器（OSQP-MPC，黄金四方对照组③）。

采用稠密凝缩箱式约束凸 QP 公式（决策变量仅 ``6 * N`` 维，约束仅 ``-u_max <= u_k <= u_max``）：
- 100% 复用 Layer 1A ``dynamics/linearization.py`` 的精确 ZOH 离散化 ``(A_d, B_d)``；
- 仅箱式输入约束保证在大初偏工况下数学上始终存在可行解（``du = 0`` 恒在可行域内）；
- 完整支持增量平滑代价 ``||u_k - u_{k-1}||_{R_delta}^2``、移位热启动与失败安全回退。
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import osqp
import scipy.sparse as sp
from numpy.typing import NDArray

from microsat_ipac.controllers.base import BaseController, as_gain_vec3, reference_feedforward
from microsat_ipac.controllers.pd import PDController
from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, ReferencePose, State6DOF, TrackingError
from microsat_ipac.core.protocols import SafetyFilter
from microsat_ipac.core.quaternion import quat_to_dcm
from microsat_ipac.core.registry import register_controller
from microsat_ipac.core.types import Vec6
from microsat_ipac.dynamics.linearization import linearize_6dof_discrete

__all__ = ["MPCController"]

_SOLVED_STATUSES: frozenset[str] = frozenset({"solved", "solved inaccurate"})


@register_controller("mpc")
class MPCController(BaseController):
    """基于 OSQP 的 6-DOF 线性化带约束模型预测控制器（支持移位热启动）。"""

    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        *,
        solver: str = "osqp",
        horizon_steps: int = 20,
        warm_start: bool = True,
        max_iter: int = 400,
        eps_abs: float = 1.0e-4,
        eps_rel: float = 1.0e-4,
        q_pos: float | Sequence[float] = (10.0, 10.0, 10.0),
        q_vel: float | Sequence[float] = (50.0, 50.0, 50.0),
        q_att: float | Sequence[float] = (200.0, 200.0, 200.0),
        q_omega: float | Sequence[float] = (40.0, 40.0, 40.0),
        r_force: float | Sequence[float] = (1.0, 1.0, 1.0),
        r_torque: float | Sequence[float] = (625.0, 625.0, 625.0),
        r_delta_force: float | Sequence[float] = (0.2, 0.2, 0.2),
        r_delta_torque: float | Sequence[float] = (125.0, 125.0, 125.0),
        terminal_weight_scale: float = 2.0,
        safety_filter: SafetyFilter | None = None,
    ) -> None:
        super().__init__(sat_cfg, name="mpc", safety_filter=safety_filter)
        if solver.strip().lower() != "osqp":
            raise ValueError(f"当前 MPC 仅支持 'osqp' 求解器，实际收到 '{solver}'。")
        if horizon_steps < 2:
            raise ValueError(f"horizon_steps 必须 >= 2，实际为 {horizon_steps}。")

        self._n_hor = int(horizon_steps)
        self._warm_start = bool(warm_start)
        self._max_iter = int(max_iter)
        self._eps_abs = float(eps_abs)
        self._eps_rel = float(eps_rel)

        q_diag = np.concatenate(
            (
                as_gain_vec3(q_pos, "q_pos"),
                as_gain_vec3(q_vel, "q_vel"),
                as_gain_vec3(q_att, "q_att"),
                as_gain_vec3(q_omega, "q_omega"),
            )
        )
        r_diag = np.concatenate(
            (as_gain_vec3(r_force, "r_force"), as_gain_vec3(r_torque, "r_torque"))
        )
        rd_diag = np.concatenate(
            (
                as_gain_vec3(r_delta_force, "r_delta_force"),
                as_gain_vec3(r_delta_torque, "r_delta_torque"),
            )
        )

        # 预构建时不变块对角权重与相邻步一阶差分算子 D（仅建一次，零重复分配）
        n_h = self._n_hor
        q_weights = np.tile(q_diag, n_h)
        q_weights[-12:] *= float(terminal_weight_scale)
        self._q_bar_diag: NDArray[np.float64] = q_weights
        self._r_bar_diag: NDArray[np.float64] = np.tile(r_diag, n_h)
        self._rd_diag: Vec6 = rd_diag

        n_u = 6 * n_h
        d_mat = np.eye(n_u, dtype=np.float64)
        for k in range(1, n_h):
            d_mat[6 * k : 6 * (k + 1), 6 * (k - 1) : 6 * k] = -np.eye(6, dtype=np.float64)
        self._rd_quad: NDArray[np.float64] = (d_mat.T * np.tile(rd_diag, n_h)) @ d_mat
        self._eye_u_csc: sp.csc_matrix = sp.eye(n_u, format="csc", dtype=np.float64)
        self._u_max: Vec6 = sat_cfg.u_max_vec6

        self._prev_u: Vec6 = np.zeros(6, dtype=np.float64)
        self._warm_du: NDArray[np.float64] | None = None
        self._fallback_pd = PDController(sat_cfg)
        self._last_solve_status: str = "uninitialized"
        self._last_solve_ms: float = 0.0

    @property
    def last_solve_status(self) -> str:
        return self._last_solve_status

    @property
    def last_solve_ms(self) -> float:
        return self._last_solve_ms

    def reset(self) -> None:
        super().reset()
        self._prev_u = np.zeros(6, dtype=np.float64)
        self._warm_du = None
        self._last_solve_status = "reset"
        self._last_solve_ms = 0.0

    def _build_prediction_mats(
        self,
        a_d: NDArray[np.float64],
        b_d: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """构造凝缩预测矩阵 ``X = S_x dx_0 + S_u dU``（12N×12 与 12N×6N）。"""
        n_h = self._n_hor
        s_x = np.zeros((12 * n_h, 12), dtype=np.float64)
        s_u = np.zeros((12 * n_h, 6 * n_h), dtype=np.float64)

        a_pow = a_d.copy()
        a_b_blocks: list[NDArray[np.float64]] = [b_d]
        for k in range(n_h):
            r0, r1 = 12 * k, 12 * (k + 1)
            s_x[r0:r1, :] = a_pow
            for j in range(k + 1):
                s_u[r0:r1, 6 * j : 6 * (j + 1)] = a_b_blocks[k - j]
            if k + 1 < n_h:
                a_b_blocks.append(a_d @ a_b_blocks[-1])
                a_pow = a_d @ a_pow
        return s_x, s_u

    def _compute_raw(
        self,
        state: State6DOF,
        ref: ReferencePose,
        err: TrackingError,
        t: float,
    ) -> ControlCommand:
        t_start = time.perf_counter()

        # 计算标称前馈 u_ref（裁剪至执行器箱内以保证 du=0 恒为可行点）
        f_ff_o, tau_ff_b = reference_feedforward(state, ref, err, self._sat_cfg)
        f_ff_b = quat_to_dcm(ref.q_d).T @ f_ff_o
        u_ref = np.clip(np.concatenate((f_ff_b, tau_ff_b)), -self._u_max, self._u_max)

        a_d, b_d = linearize_6dof_discrete(
            config=self._sat_cfg,
            dt=self._sat_cfg.timing.dt_ctrl,
            q_ref=ref.q_d,
            omega_ref=ref.omega_d,
            force_ref_b=u_ref[0:3],
            torque_ref_b=u_ref[3:6],
            alpha_ref=ref.alpha_d,
        )
        s_x, s_u = self._build_prediction_mats(a_d, b_d)

        # 对齐 linearization.py 的 12 维误差状态 dx0 = [e_r, e_v, 2*q_ev, omega_e]
        dx0 = np.concatenate((err.e_r, err.e_v, 2.0 * err.q_e[1:4], err.omega_e))
        x_free = s_x @ dx0

        # 目标函数: 0.5 * dU^T H dU + g^T dU（包含输入绝对幅值与相邻增量惩罚）
        n_u = 6 * self._n_hor
        su_q = s_u.T * self._q_bar_diag
        h_mat = su_q @ s_u + np.diag(self._r_bar_diag) + self._rd_quad
        h_mat = 0.5 * (h_mat + h_mat.T)
        h_mat[np.diag_indices(n_u)] += 1.0e-9

        u_ref_stack = np.tile(u_ref, self._n_hor)
        g_vec = su_q @ x_free + self._r_bar_diag * u_ref_stack
        # 首步增量惩罚项 ||(u_ref + du_0) - prev_u||_{R_d}^2 引入的一次项
        g_vec[0:6] += self._rd_diag * (u_ref - self._prev_u)

        lb = np.tile(-self._u_max - u_ref, self._n_hor)
        ub = np.tile(self._u_max - u_ref, self._n_hor)

        prob = osqp.OSQP()
        prob.setup(
            P=sp.csc_matrix(np.triu(h_mat)),
            q=g_vec,
            A=self._eye_u_csc,
            l=lb,
            u=ub,
            warm_starting=self._warm_start,
            max_iter=self._max_iter,
            eps_abs=self._eps_abs,
            eps_rel=self._eps_rel,
            verbose=False,
        )
        if self._warm_start and self._warm_du is not None:
            prob.warm_start(x=np.clip(self._warm_du, lb, ub))

        res = prob.solve(raise_error=False)
        self._last_solve_ms = (time.perf_counter() - t_start) * 1000.0
        status_str = str(res.info.status)
        self._last_solve_status = status_str

        invalid = (
            status_str not in _SOLVED_STATUSES
            or res.x is None
            or not bool(np.all(np.isfinite(res.x)))
        )
        if invalid:
            fallback_cmd = self._fallback_pd.compute(state, ref, t)
            self._prev_u = fallback_cmd.to_vec6()
            self._warm_du = None
            return fallback_cmd

        du_opt = np.asarray(res.x, dtype=np.float64)
        u0 = np.clip(u_ref + du_opt[0:6], -self._u_max, self._u_max)
        self._prev_u = u0.copy()
        if self._warm_start:
            shifted = np.zeros(n_u, dtype=np.float64)
            shifted[:-6] = du_opt[6:]
            self._warm_du = shifted
        return ControlCommand.from_vec6(u0, limits=self._sat_cfg.actuators)
