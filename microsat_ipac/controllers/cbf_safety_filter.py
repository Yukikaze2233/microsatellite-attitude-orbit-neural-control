"""Layer 2 高阶控制障碍函数运行时安全滤子（FOV-HOCBF + KOZ/观测带最小侵入凸 QP）。

设计契约：
- 实现 Layer 0 ``SafetyFilter`` 协议，零侵入热插拔至任意 ``BaseController``（PD/SMC/MPC/RL）；
- 零 PyTorch 依赖（纯 NumPy + SciPy Sparse + OSQP），严格遵守 6 层单向 DAG；
- 正常在轨安全态（>95% 控制步）走解析快路径零修改放行（耗时 < 0.02 ms）；仅在逼近
  15° 光学视场锥边界、20 m 防碰撞禁入区（KOZ）或 200 m 观测距离上限时触发 8 维松弛 OSQP 求解。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse

from microsat_ipac.controllers.base import cw_natural_accel
from microsat_ipac.core.config import MicroSatConfig, ObservationConfig
from microsat_ipac.core.models import ControlCommand, ReferencePose, State6DOF
from microsat_ipac.core.quaternion import quat_normalize, quat_to_dcm
from microsat_ipac.core.types import Vec3

__all__ = [
    "FOVKOZSafetyFilter",
    "FOVKOZSafetyFilterConfig",
    "build_safety_filter",
]


@dataclass(frozen=True, slots=True)
class FOVKOZSafetyFilterConfig:
    """FOV + KOZ 高阶控制障碍函数（HOCBF-QP）超参数配置。"""

    # 保守内缩视场半角（< 15.0° 以吸收 0.2 s ZOH 离散化裕度）
    fov_safe_deg: float = 14.2
    # 相对度 2 的 FOV-HOCBF 指数收敛极点 (kappa1, kappa2) [s^-1]
    fov_kappa1: float = 1.2
    fov_kappa2: float = 1.8
    # 防碰撞禁入区 KOZ 与最大有效观测距离保守内缩边界 [m]
    koz_safe_min_m: float = 20.5
    range_safe_max_m: float = 198.0
    # 相对度 2 的距离 HOCBF 指数收敛极点 (beta1, beta2) [s^-1]
    range_beta1: float = 0.6
    range_beta2: float = 1.0
    # 力矩通道相对推力通道的无量纲权重（默认 (0.5 / 0.02)^2 = 625）
    torque_weight: float = 625.0
    # 松弛变量惩罚权重（确保大初偏处于视场外时 QP 始终可行并输出最大合法恢复力矩）
    slack_fov_weight: float = 1.0e5
    slack_range_weight: float = 1.0e4
    enable_fov: bool = True
    enable_range: bool = True

    def __post_init__(self) -> None:
        if not (0.5 <= self.fov_safe_deg < 90.0):
            raise ValueError(f"fov_safe_deg 必须位于 [0.5, 90)，实际为 {self.fov_safe_deg}。")
        if self.fov_kappa1 <= 0.0 or self.fov_kappa2 <= 0.0:
            raise ValueError("fov_kappa1 与 fov_kappa2 必须 > 0。")
        if self.koz_safe_min_m <= 0.0 or self.range_safe_max_m <= self.koz_safe_min_m:
            raise ValueError("必须满足 0 < koz_safe_min_m < range_safe_max_m。")
        if self.range_beta1 <= 0.0 or self.range_beta2 <= 0.0:
            raise ValueError("range_beta1 与 range_beta2 必须 > 0。")
        if (
            self.torque_weight <= 0.0
            or self.slack_fov_weight <= 0.0
            or self.slack_range_weight <= 0.0
        ):
            raise ValueError("QP 权重必须均 > 0。")


class FOVKOZSafetyFilter:
    """6-DOF 光学视场锥（FOV）+ 防碰撞禁入区（KOZ）/ 观测带二阶 HOCBF-QP 安全滤子。

    决策变量 ``x = [F_b(3), tau_b(3), delta_fov, delta_range] ∈ R^8``：
        ``min 0.5 * (u - u_des)^T W (u - u_des) + p_fov * delta_fov^2 + p_rng * delta_range^2``
        ``s.t. a_fov^T tau_b + delta_fov >= -rhs_fov``
        ``     a_min^T F_b   + delta_range >= -rhs_min``
        ``    -a_min^T F_b   + delta_range >= -rhs_max``
        ``    -u_max <= u <= u_max,  delta >= 0``
    """

    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        *,
        obs_cfg: ObservationConfig | None = None,
        config: FOVKOZSafetyFilterConfig | None = None,
    ) -> None:
        self._sat_cfg = sat_cfg
        self._obs_cfg = obs_cfg if obs_cfg is not None else ObservationConfig()
        if config is not None:
            self._cfg = config
        else:
            self._cfg = FOVKOZSafetyFilterConfig(
                fov_safe_deg=max(1.0, self._obs_cfg.fov_half_angle_deg - 0.8),
                koz_safe_min_m=self._obs_cfg.range_min_m + 0.5,
                range_safe_max_m=max(
                    self._obs_cfg.range_min_m + 5.0, self._obs_cfg.range_max_m - 2.0
                ),
            )

        self._cos_fov_safe: float = math.cos(math.radians(self._cfg.fov_safe_deg))
        self._r_min_sq: float = self._cfg.koz_safe_min_m ** 2
        self._r_max_sq: float = self._cfg.range_safe_max_m ** 2
        tw = self._cfg.torque_weight
        self._w_vec = np.array([1.0, 1.0, 1.0, tw, tw, tw], dtype=np.float64)
        self._u_max = sat_cfg.actuators.u_max_vec6.copy()
        self._u_min = -self._u_max

        # 预建固定稀疏结构的 8 维 OSQP 模板（仅首次构造，单步通过 prob.update 零重建求解）
        p_diag = np.array(
            [
                1.0,
                1.0,
                1.0,
                self._cfg.torque_weight,
                self._cfg.torque_weight,
                self._cfg.torque_weight,
                2.0 * self._cfg.slack_fov_weight,
                2.0 * self._cfg.slack_range_weight,
            ],
            dtype=np.float64,
        )
        p_mat = sparse.diags(p_diag, format="csc")

        # 固定稀疏模式 A (11×8)：
        #   Row 0: FOV-HOCBF    [0, 0, 0, a_fov(3), 1, 0]
        #   Row 1: KOZ-HOCBF    [a_min(3), 0, 0, 0, 0, 1]
        #   Row 2: MaxRng-HOCBF [-a_min(3), 0, 0, 0, 0, 1]
        #   Row 3..10: I_8 盒式边界（u_min <= u <= u_max, 0 <= delta <= inf）
        a_dense = np.zeros((11, 8), dtype=np.float64)
        a_dense[0, 3:6] = 1.0
        a_dense[0, 6] = 1.0
        a_dense[1, 0:3] = 1.0
        a_dense[1, 7] = 1.0
        a_dense[2, 0:3] = -1.0
        a_dense[2, 7] = 1.0
        a_dense[3:11, :] = np.eye(8, dtype=np.float64)
        a_csc = sparse.csc_matrix(a_dense)

        # 按 CSC 列优先索引缓存动态更新槽位，单步组装 Ax 为 O(1)
        self._ax_template = a_csc.data.copy()
        self._slot_f_min = [self._find_csc_idx(a_csc, 1, c) for c in range(3)]
        self._slot_f_max = [self._find_csc_idx(a_csc, 2, c) for c in range(3)]
        self._slot_fov = [self._find_csc_idx(a_csc, 0, 3 + c) for c in range(3)]

        l_init = np.concatenate((np.full(3, -1.0e9), self._u_min, np.zeros(2)))
        u_init = np.concatenate((np.full(3, np.inf), self._u_max, np.full(2, np.inf)))
        self._l_vec = l_init.copy()
        self._u_vec = u_init.copy()

        self._prob = osqp.OSQP()
        self._prob.setup(
            P=p_mat,
            q=np.zeros(8, dtype=np.float64),
            A=a_csc,
            l=l_init,
            u=u_init,
            eps_abs=1.0e-5,
            eps_rel=1.0e-5,
            max_iter=80,
            polishing=False,
            warm_starting=True,
            verbose=False,
        )

        # 运行时统计计数
        self._total_calls: int = 0
        self._interventions: int = 0
        self._fov_interventions: int = 0
        self._range_interventions: int = 0

    @staticmethod
    def _find_csc_idx(mat: sparse.csc_matrix, row: int, col: int) -> int:
        start = int(mat.indptr[col])
        end = int(mat.indptr[col + 1])
        for idx in range(start, end):
            if int(mat.indices[idx]) == row:
                return idx
        raise RuntimeError(f"CSC 矩阵缺少预期非零槽位 ({row}, {col})。")

    @property
    def config(self) -> FOVKOZSafetyFilterConfig:
        return self._cfg

    @property
    def total_calls(self) -> int:
        return self._total_calls

    @property
    def interventions(self) -> int:
        return self._interventions

    @property
    def fov_interventions(self) -> int:
        return self._fov_interventions

    @property
    def range_interventions(self) -> int:
        return self._range_interventions

    @property
    def intervention_rate(self) -> float:
        return (self._interventions / self._total_calls) if self._total_calls > 0 else 0.0

    def reset(self) -> None:
        """清空安全滤子介入统计计数。"""
        self._total_calls = 0
        self._interventions = 0
        self._fov_interventions = 0
        self._range_interventions = 0

    def evaluate_barriers(
        self,
        state: State6DOF,
    ) -> tuple[Vec3, float, float, float, Vec3, float, float]:
        """计算当前状态下的 FOV 与 KOZ/观测带二阶 HOCBF 仿射系数与漂移项。

        Returns:
            ``(a_fov, rhs_fov, h_fov, hdot_fov, a_min, rhs_min, rhs_max)``，
            使得二阶 HOCBF 约束为：
            - ``a_fov @ tau_b + rhs_fov >= 0``
            - ``a_min @ force_b + rhs_min >= 0``
            - ``-a_min @ force_b + rhs_max >= 0``
        """
        r_o = state.r_o
        v_o = state.v_o
        r_sq = float(np.dot(r_o, r_o))
        r_norm = max(math.sqrt(r_sq), 1.0e-6)
        inv_r = 1.0 / r_norm

        c_ob = quat_to_dcm(quat_normalize(state.q_ob))
        c_bo = c_ob.T
        a_cw = cw_natural_accel(r_o, v_o, self._sat_cfg.orbit.mean_motion)

        # 1. 光学视场锥二阶 HOCBF（精确计入刚体陀螺项、轨道系旋转项与相对视线角运动学）
        b_b = self._sat_cfg.boresight_b
        u_los_o = -r_o * inv_r
        u_los_b = c_bo @ u_los_o

        omega_o_b = c_bo @ self._sat_cfg.orbit.omega_o
        omega_bo_b = state.omega_b - omega_o_b

        rv_dot = float(np.dot(r_o, v_o))
        # u_dot_o = -(v_o - (r_o·v_o / r^2) r_o) / r
        v_perp = v_o - (rv_dot / max(r_sq, 1.0e-12)) * r_o
        u_dot_o = -v_perp * inv_r
        u_dot_o_b = c_bo @ u_dot_o
        u_dot_b = -np.cross(omega_bo_b, u_los_b) + u_dot_o_b

        # u_ddot_o 标称运动学二阶导（使用标称 C-W 加速度近似，量级 ~1e-5 rad/s^2）
        v_sq = float(np.dot(v_o, v_o))
        ra_dot = float(np.dot(r_o, a_cw))
        u_ddot_o = (
            -(a_cw - (ra_dot / max(r_sq, 1.0e-12)) * r_o) * inv_r
            + 2.0 * (rv_dot / max(r_sq, 1.0e-12)) * (v_perp * inv_r)
            - ((v_sq - (rv_dot * rv_dot) / max(r_sq, 1.0e-12)) / max(r_sq, 1.0e-12)) * (-u_los_o)
        )

        g_vec = np.cross(b_b, u_los_b)
        h_fov = float(np.dot(b_b, u_los_b)) - self._cos_fov_safe
        hdot_fov = float(np.dot(g_vec, omega_bo_b) + np.dot(b_b, u_dot_o_b))

        a_fov = np.asarray(self._sat_cfg.inv_inertia.T @ g_vec, dtype=np.float64)
        gyro = np.cross(state.omega_b, self._sat_cfg.inertia @ state.omega_b)
        omega_bo_drift = -self._sat_cfg.inv_inertia @ gyro + np.cross(omega_bo_b, omega_o_b)
        c_fov = float(
            np.dot(np.cross(b_b, u_dot_b), omega_bo_b)
            + np.dot(g_vec, omega_bo_drift)
            + np.dot(b_b, -np.cross(omega_bo_b, u_dot_o_b) + (c_bo @ u_ddot_o))
        )
        k1, k2 = self._cfg.fov_kappa1, self._cfg.fov_kappa2
        rhs_fov = c_fov + (k1 + k2) * hdot_fov + (k1 * k2) * h_fov

        # 2. 防碰撞禁入区（KOZ, r >= r_min）与最大有效观测距离（r <= r_max）二阶 HOCBF
        b1, b2 = self._cfg.range_beta1, self._cfg.range_beta2
        r_b = c_bo @ r_o
        a_min = (2.0 / self._sat_cfg.mass_kg) * r_b
        h_min = r_sq - self._r_min_sq
        hdot_min = 2.0 * rv_dot
        drift_r = 2.0 * v_sq + 2.0 * ra_dot
        rhs_min = drift_r + (b1 + b2) * hdot_min + (b1 * b2) * h_min

        h_max = self._r_max_sq - r_sq
        hdot_max = -2.0 * rv_dot
        rhs_max = -drift_r + (b1 + b2) * hdot_max + (b1 * b2) * h_max

        return a_fov, rhs_fov, h_fov, hdot_fov, a_min, rhs_min, rhs_max

    def filter(
        self,
        state: State6DOF,
        ref: ReferencePose,
        cmd_des: ControlCommand,
        t: float,
    ) -> ControlCommand:
        """执行运行时安全滤子：安全裕度充足时零修改快路径放行，否则求解 8 维松弛 HOCBF-QP。"""
        del ref, t
        self._total_calls += 1
        cmd_clamped = cmd_des.clip(self._sat_cfg.actuators)
        u_des = cmd_clamped.to_vec6()

        a_fov, rhs_fov, _h_fov, _hdot_fov, a_min, rhs_min, rhs_max = self.evaluate_barriers(state)

        fov_violated = self._cfg.enable_fov and (
            float(np.dot(a_fov, u_des[3:6])) + rhs_fov < -1.0e-7
        )
        min_violated = self._cfg.enable_range and (
            float(np.dot(a_min, u_des[0:3])) + rhs_min < -1.0e-7
        )
        max_violated = self._cfg.enable_range and (
            float(-np.dot(a_min, u_des[0:3])) + rhs_max < -1.0e-7
        )

        # 解析快路径：全部安全障碍约束已满足时零修改、零求解器开销直接放行
        if not (fov_violated or min_violated or max_violated):
            return cmd_clamped

        self._interventions += 1
        if fov_violated:
            self._fov_interventions += 1
        if min_violated or max_violated:
            self._range_interventions += 1

        ax_data = self._ax_template.copy()
        for c in range(3):
            ax_data[self._slot_fov[c]] = float(a_fov[c]) if self._cfg.enable_fov else 0.0
            ax_data[self._slot_f_min[c]] = float(a_min[c]) if self._cfg.enable_range else 0.0
            ax_data[self._slot_f_max[c]] = float(-a_min[c]) if self._cfg.enable_range else 0.0

        self._l_vec[0] = -rhs_fov if self._cfg.enable_fov else -1.0e9
        self._l_vec[1] = -rhs_min if self._cfg.enable_range else -1.0e9
        self._l_vec[2] = -rhs_max if self._cfg.enable_range else -1.0e9

        q_vec = np.zeros(8, dtype=np.float64)
        q_vec[0:6] = -self._w_vec * u_des

        self._prob.update(q=q_vec, Ax=ax_data, l=self._l_vec)
        res = self._prob.solve(raise_error=False)

        status_val = int(res.info.status_val)
        x_sol = res.x
        if status_val in {1, 2} and x_sol is not None and bool(np.all(np.isfinite(x_sol[:6]))):
            u_safe = np.asarray(x_sol[:6], dtype=np.float64)
            return ControlCommand.from_vec6(u_safe, limits=self._sat_cfg.actuators)

        # 极端数值病态兜底：沿梯度方向执行解析安全投影（永不抛异常、永不输出 NaN）
        u_fallback = u_des.copy()
        if fov_violated and float(np.dot(a_fov, a_fov)) > 1.0e-12:
            deficit = -(float(np.dot(a_fov, u_fallback[3:6])) + rhs_fov)
            u_fallback[3:6] = u_fallback[3:6] + (deficit / float(np.dot(a_fov, a_fov))) * a_fov
        if min_violated and float(np.dot(a_min, a_min)) > 1.0e-12:
            deficit = -(float(np.dot(a_min, u_fallback[0:3])) + rhs_min)
            u_fallback[0:3] = u_fallback[0:3] + (deficit / float(np.dot(a_min, a_min))) * a_min
        elif max_violated and float(np.dot(a_min, a_min)) > 1.0e-12:
            deficit = -(float(-np.dot(a_min, u_fallback[0:3])) + rhs_max)
            u_fallback[0:3] = u_fallback[0:3] - (deficit / float(np.dot(a_min, a_min))) * a_min
        return ControlCommand.from_vec6(u_fallback, limits=self._sat_cfg.actuators)


def build_safety_filter(
    kind: str,
    sat_cfg: MicroSatConfig,
    *,
    obs_cfg: ObservationConfig | None = None,
) -> FOVKOZSafetyFilter:
    """按短名构造运行时安全滤子（支持 ``'fov_cbf'`` / ``'fov_koz_cbf'``）。"""
    key = kind.strip().lower()
    if key in {"fov_cbf", "fov_koz_cbf", "cbf", "rta"}:
        return FOVKOZSafetyFilter(sat_cfg, obs_cfg=obs_cfg)
    raise ValueError(f"不支持的安全滤子类型 '{kind}'，可选 'fov_cbf'。")
