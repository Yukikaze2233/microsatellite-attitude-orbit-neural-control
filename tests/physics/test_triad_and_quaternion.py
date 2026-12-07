"""M1 硬核物理单测 T3 / T4：TRIAD 视线指向与解析角速度、四元数代数与防退绕最短路径。

- T3：在 2:1 绕飞椭圆、60° 空间圆、89.5° 近极点圆与 90° 极点圆各采样 200 个时刻，
  验证期望姿态旋转后的光学载荷轴与目标视线 ``-r_d / ||r_d||`` 夹角 ``< 1e-10 rad``；
  并以数值中心差分 ``(q_d(t+eps) - q_d(t-eps)) / (2*eps)`` 独立校验解析角速度满足
  ``q_d_dot == 0.5 * Xi(q_d) @ (omega_d - C_od^T @ omega_o)``（误差 ``< 1e-7``）；
- T4：验证随机与奇异四元数 ``quat_to_dcm`` 正交性与 ``det=+1``、``dcm_to_quat`` 往返
  精度 ``< 1e-12``、Hamilton 乘法同态；验证 ``q`` 与 ``-q`` 经 ``compute_tracking_error``
  产生完全一致的 ``q_e0 >= 0`` 与最短路径旋转角 ``<= pi``；验证跨坐标系角速度误差
  ``omega_e = omega_b - C_e^T @ omega_d`` 对齐正确性。
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

try:
    import pytest

    pytestmark = pytest.mark.physics
except ImportError:
    pass

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from _m1_bootstrap import BASE_CONFIG_PATH  # noqa: E402

from microsat_ipac.core.config import MicroSatConfig  # noqa: E402
from microsat_ipac.core.config_loader import load_config  # noqa: E402
from microsat_ipac.core.models import (  # noqa: E402
    ReferencePose,
    State6DOF,
    compute_tracking_error,
)
from microsat_ipac.core.protocols import GuidanceLaw  # noqa: E402
from microsat_ipac.core.quaternion import (  # noqa: E402
    axis_angle_to_quat,
    dcm_to_quat,
    euler_zyx_to_quat,
    quat_align_hemisphere,
    quat_angle_error,
    quat_conj,
    quat_error,
    quat_inv,
    quat_mul,
    quat_normalize,
    quat_rotate_vec,
    quat_rotate_vec_inv,
    quat_to_dcm,
    quat_xi_matrix,
    skew,
    vee,
)
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance  # noqa: E402
from microsat_ipac.guidance.pointing import TriadLOSPointing  # noqa: E402
from microsat_ipac.guidance.trajectories import (  # noqa: E402
    CWEllipseTrajectory,
    OrbitalTrajectory,
    SpaceCircleTrajectory,
    StationKeepingTrajectory,
    TargetManeuverTrajectory,
)

SAT_CFG: MicroSatConfig = MicroSatConfig.from_yaml(BASE_CONFIG_PATH)


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    un = u / np.linalg.norm(u)
    vn = v / np.linalg.norm(v)
    return math.atan2(float(np.linalg.norm(np.cross(un, vn))), float(np.dot(un, vn)))


# --------------------------------------------------------------------------------------
# T3 TRIAD 视线指向精度与解析角速度一致性
# --------------------------------------------------------------------------------------
class TestT3TriadPointingAndAnalyticRates(unittest.TestCase):
    """在多类绕飞与极点/近共线轨迹上验证 TRIAD 视线指向精度与解析角速度/角加速度。"""

    cfg = SAT_CFG
    n = SAT_CFG.orbit.mean_motion
    omega_o = SAT_CFG.orbit.omega_o

    def _verify_trajectory(
        self,
        traj: OrbitalTrajectory,
        t_grid: np.ndarray,
        pointing: TriadLOSPointing,
        *,
        eps: float = 1e-4,
        check_alpha: bool = True,
    ) -> tuple[float, float, float]:
        max_los_err = 0.0
        max_qdot_err = 0.0
        max_alpha_err = 0.0
        boresight = pointing.boresight_b

        for t_raw in t_grid:
            t = float(t_raw)
            s0 = traj.evaluate(t)
            sol0 = pointing.compute(s0.r_d, s0.v_d, s0.a_d)

            # 1. DCM 正交、det=+1、与四元数一致
            c_od = sol0.c_od
            np.testing.assert_allclose(c_od.T @ c_od, np.eye(3), rtol=0.0, atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(c_od)), 1.0, places=12)
            np.testing.assert_allclose(quat_to_dcm(sol0.q_d), c_od, rtol=0.0, atol=1e-12)

            # 2. 光学载荷视轴与目标视线 -r_d / ||r_d|| 夹角 < 1e-10 rad
            los_o = -s0.r_d / np.linalg.norm(s0.r_d)
            boresight_o = c_od @ boresight
            los_err = _angle_between(boresight_o, los_o)
            max_los_err = max(max_los_err, los_err)

            # 3. 中心差分校验 q_d_dot == 0.5 * Xi(q_d) @ (omega_d - C_od^T @ omega_o)
            sp = traj.evaluate(t + eps)
            sm = traj.evaluate(t - eps)
            sol_p = pointing.compute(sp.r_d, sp.v_d, sp.a_d, reference_quat=sol0.q_d)
            sol_m = pointing.compute(sm.r_d, sm.v_d, sm.a_d, reference_quat=sol0.q_d)
            if sol_p.used_fallback == sol0.used_fallback == sol_m.used_fallback:
                q_dot_fd = (sol_p.q_d - sol_m.q_d) / (2.0 * eps)
                q_dot_ana = 0.5 * (
                    quat_xi_matrix(sol0.q_d) @ (sol0.omega_d - c_od.T @ self.omega_o)
                )
                qdot_err = float(np.linalg.norm(q_dot_fd - q_dot_ana))
                max_qdot_err = max(max_qdot_err, qdot_err)

                if check_alpha:
                    alpha_fd = (sol_p.omega_d - sol_m.omega_d) / (2.0 * eps)
                    max_alpha_err = max(
                        max_alpha_err, float(np.linalg.norm(alpha_fd - sol0.alpha_d))
                    )

        self.assertLess(max_los_err, 1e-10, f"LOS 指向误差超标: {max_los_err:.3e} rad")
        self.assertLess(max_qdot_err, 1e-7, f"q_d_dot 中心差分误差超标: {max_qdot_err:.3e}")
        if check_alpha:
            self.assertLess(max_alpha_err, 1e-7, f"alpha_d 中心差分误差超标: {max_alpha_err:.3e}")
        return max_los_err, max_qdot_err, max_alpha_err

    def test_cw_ellipse_200_samples(self) -> None:
        traj = CWEllipseTrajectory.from_orbit(
            self.cfg.orbit, semi_minor_m=50.0, out_of_plane_m=15.0, phase_rad=0.2
        )
        pointing = TriadLOSPointing.from_orbit(self.cfg.orbit)
        t_grid = np.linspace(0.0, traj.period_s, 200, endpoint=False)
        self._verify_trajectory(traj, t_grid, pointing)

    def test_space_circle_60deg_200_samples(self) -> None:
        traj = SpaceCircleTrajectory(
            radius_m=50.0, omega_rad_s=self.n, inclination_rad=math.pi / 3.0
        )
        pointing = TriadLOSPointing.from_orbit(self.cfg.orbit)
        t_grid = np.linspace(0.0, traj.period_s, 200, endpoint=False)
        self._verify_trajectory(traj, t_grid, pointing)

    def test_near_polar_and_exact_polar_collinear_200_samples(self) -> None:
        pointing = TriadLOSPointing.from_orbit(self.cfg.orbit)

        # 近极点 89.5° 空间圆（不触发回退但存在高速滚转，检验解析导数精度）
        near_polar = SpaceCircleTrajectory(
            radius_m=50.0, omega_rad_s=self.n, inclination_rad=math.radians(89.5)
        )
        t_near = np.linspace(0.0, near_polar.period_s, 200, endpoint=False)
        self._verify_trajectory(near_polar, t_near, pointing, eps=1e-4)

        # 精确 90° 极点空间圆：t=0 与 t=T/2 精确穿过 ±H 极点，触发确定性备用轴回退
        exact_polar = SpaceCircleTrajectory(
            radius_m=50.0, omega_rad_s=self.n, inclination_rad=math.pi / 2.0
        )
        t_polar = np.linspace(0.0, exact_polar.period_s, 200, endpoint=False)
        self._verify_trajectory(exact_polar, t_polar, pointing, eps=1e-4)

        # 显式检查极点时刻确已触发 fallback，且指向误差与中心差分依然严丝合缝
        for t_pole in (0.0, 0.5 * exact_polar.period_s):
            s = exact_polar.evaluate(t_pole)
            sol = pointing.compute(s.r_d, s.v_d, s.a_d)
            self.assertTrue(sol.used_fallback)
            los_o = -s.r_d / np.linalg.norm(s.r_d)
            self.assertLess(_angle_between(sol.c_od @ pointing.boresight_b, los_o), 1e-12)
            # 极点附近小步长 eps=1e-5 仍保持在 fallback 分支内，验证分支内导数精确
            eps = 1e-5
            sp = exact_polar.evaluate(t_pole + eps)
            sm = exact_polar.evaluate(t_pole - eps)
            sol_p = pointing.compute(sp.r_d, sp.v_d, sp.a_d, reference_quat=sol.q_d)
            sol_m = pointing.compute(sm.r_d, sm.v_d, sm.a_d, reference_quat=sol.q_d)
            self.assertTrue(sol_p.used_fallback and sol_m.used_fallback)
            q_dot_fd = (sol_p.q_d - sol_m.q_d) / (2.0 * eps)
            q_dot_ana = 0.5 * (
                quat_xi_matrix(sol.q_d) @ (sol.omega_d - sol.c_od.T @ self.omega_o)
            )
            self.assertLess(float(np.linalg.norm(q_dot_fd - q_dot_ana)), 1e-8)

    def test_non_default_boresight_and_coupled_guidance_protocol(self) -> None:
        boresight = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        pointing = TriadLOSPointing.from_orbit(self.cfg.orbit, boresight_b=boresight)
        traj = CWEllipseTrajectory.from_orbit(self.cfg.orbit, semi_minor_m=50.0)
        t_grid = np.linspace(0.0, traj.period_s, 40, endpoint=False)
        self._verify_trajectory(traj, t_grid, pointing)

        # CoupledLOSGuidance 满足 GuidanceLaw 协议且标称初态零误差
        raw_cfg = load_config(BASE_CONFIG_PATH)
        guidance = CoupledLOSGuidance.from_config(self.cfg, raw_cfg["guidance"])
        self.assertIsInstance(guidance, GuidanceLaw)
        s0 = guidance.nominal_initial_state()
        ref0 = guidance.compute_reference(0.0, s0)
        err0 = compute_tracking_error(s0, ref0)
        self.assertLess(float(np.linalg.norm(err0.e_r)), 1e-15)
        self.assertLess(float(np.linalg.norm(err0.e_v)), 1e-15)
        self.assertLess(quat_angle_error(ref0.q_d, s0.q_ob), 1e-14)
        self.assertLess(float(np.linalg.norm(err0.omega_e)), 1e-15)
        self.assertLess(err0.pointing_err_rad, 1e-12)

    def test_station_keeping_and_smooth_maneuver_trajectories(self) -> None:
        sk = StationKeepingTrajectory((-50.0, 10.0, -5.0))
        s_sk = sk.evaluate(123.4)
        np.testing.assert_array_equal(s_sk.v_d, np.zeros(3))
        np.testing.assert_array_equal(s_sk.a_d, np.zeros(3))

        tm = TargetManeuverTrajectory(
            base_trajectory=CWEllipseTrajectory.from_orbit(self.cfg.orbit),
            maneuver_start_s=20.0,
            maneuver_duration_s=30.0,
            smooth_ramp_s=5.0,
        )
        eps = 1e-4
        for t in (10.0, 22.5, 35.0, 47.5, 60.0):
            s0 = tm.evaluate(t)
            sp = tm.evaluate(t + eps)
            sm = tm.evaluate(t - eps)
            np.testing.assert_allclose((sp.r_d - sm.r_d) / (2.0 * eps), s0.v_d, atol=1e-9)
            np.testing.assert_allclose((sp.v_d - sm.v_d) / (2.0 * eps), s0.a_d, atol=1e-9)
            np.testing.assert_allclose((sp.a_d - sm.a_d) / (2.0 * eps), s0.j_d, atol=1e-8)


# --------------------------------------------------------------------------------------
# T4 四元数代数与防退绕最短路径
# --------------------------------------------------------------------------------------
class TestT4QuaternionAlgebraAndAntiUnwinding(unittest.TestCase):
    """验证 SO(3) 四元数代数自洽性、Shepperd 往返精度、防退绕与跨坐标系角速度对齐。"""

    def test_random_and_singular_dcm_roundtrip_and_homomorphism(self) -> None:
        rng = np.random.default_rng(2026)
        quats: list[np.ndarray] = [
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0, 0.0]),
            axis_angle_to_quat([1.0, 0.0, 0.0], math.pi),
            axis_angle_to_quat([0.0, 1.0, 0.0], math.pi),
            axis_angle_to_quat([0.0, 0.0, 1.0], math.pi),
            axis_angle_to_quat([1.0, 1.0, 1.0], math.pi),
            euler_zyx_to_quat(0.4, -0.7, 1.2),
        ]
        for _ in range(200):
            quats.append(quat_normalize(rng.normal(size=4)))

        worst_ortho = 0.0
        worst_det = 0.0
        worst_rt = 0.0
        for q in quats:
            c = quat_to_dcm(q)
            worst_ortho = max(worst_ortho, float(np.max(np.abs(c.T @ c - np.eye(3)))))
            worst_det = max(worst_det, abs(float(np.linalg.det(c)) - 1.0))

            q_back = dcm_to_quat(c)
            self.assertAlmostEqual(float(np.linalg.norm(q_back)), 1.0, places=14)
            # q 与 q_back 至多相差整体符号
            q_aligned = quat_align_hemisphere(q_back, q)
            worst_rt = max(worst_rt, float(np.linalg.norm(q_aligned - quat_normalize(q))))
            np.testing.assert_allclose(quat_to_dcm(q_back), c, rtol=0.0, atol=1e-12)

            # 旋转矢量辅助函数一致性
            v = rng.normal(size=3)
            np.testing.assert_allclose(quat_rotate_vec(q, v), c @ v, atol=1e-14)
            np.testing.assert_allclose(quat_rotate_vec_inv(q, v), c.T @ v, atol=1e-14)

            # 逆与共轭
            np.testing.assert_allclose(
                quat_mul(q, quat_inv(q)), [1.0, 0.0, 0.0, 0.0], rtol=0.0, atol=1e-13
            )
            np.testing.assert_allclose(
                quat_mul(quat_normalize(q), quat_conj(quat_normalize(q))),
                [1.0, 0.0, 0.0, 0.0],
                rtol=0.0,
                atol=1e-13,
            )

        self.assertLess(worst_ortho, 1e-14)
        self.assertLess(worst_det, 1e-14)
        self.assertLess(worst_rt, 1e-12)

        # 同态性 C(p ⊗ q) == C(p) @ C(q) 与 skew/vee 互逆
        for _ in range(50):
            p = quat_normalize(rng.normal(size=4))
            q = quat_normalize(rng.normal(size=4))
            np.testing.assert_allclose(
                quat_to_dcm(quat_mul(p, q)), quat_to_dcm(p) @ quat_to_dcm(q), atol=1e-13
            )
            v = rng.normal(size=3)
            np.testing.assert_allclose(vee(skew(v)), v, atol=1e-15)

    def test_anti_unwinding_shortest_path_for_q_and_minus_q(self) -> None:
        rng = np.random.default_rng(99)
        r_d = np.array([50.0, -30.0, 10.0])
        v_d = np.array([0.02, -0.08, 0.01])
        a_d = np.zeros(3)
        alpha_d = np.zeros(3)

        for _ in range(100):
            q_d = quat_normalize(rng.normal(size=4))
            q_ob = quat_normalize(rng.normal(size=4))
            omega_d = rng.normal(scale=0.1, size=3)
            omega_b = rng.normal(scale=0.1, size=3)

            ref = ReferencePose(r_d, v_d, a_d, q_d, omega_d, alpha_d)
            s_pos = State6DOF(r_d + np.array([1.0, -2.0, 0.5]), v_d, q_ob, omega_b)
            s_neg = State6DOF(r_d + np.array([1.0, -2.0, 0.5]), v_d, -q_ob, omega_b)

            e_pos = compute_tracking_error(s_pos, ref)
            e_neg = compute_tracking_error(s_neg, ref)

            # q 与 -q 必须产生完全相同的 q_e（且 q_e0 >= 0）、omega_e 与 pointing_err
            self.assertGreaterEqual(float(e_pos.q_e[0]), 0.0)
            self.assertGreaterEqual(float(e_neg.q_e[0]), 0.0)
            np.testing.assert_allclose(e_pos.q_e, e_neg.q_e, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(e_pos.omega_e, e_neg.omega_e, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(e_pos.u_los_b, e_neg.u_los_b, rtol=0.0, atol=1e-14)
            self.assertAlmostEqual(e_pos.pointing_err_rad, e_neg.pointing_err_rad, places=14)

            angle = quat_angle_error(q_d, q_ob)
            self.assertGreaterEqual(angle, 0.0)
            self.assertLessEqual(angle, math.pi + 1e-14)
            self.assertAlmostEqual(angle, quat_angle_error(q_d, -q_ob), places=14)

    def test_cross_frame_angular_velocity_error_alignment(self) -> None:
        # 显式验证大姿态误差（110°）下 omega_e = omega_b - C_e^T @ omega_d 的物理等价性
        q_d = euler_zyx_to_quat(0.3, -0.5, 0.8)
        q_delta = axis_angle_to_quat([1.0, -2.0, 0.5], math.radians(110.0))
        q_ob = quat_mul(q_d, q_delta)
        c_od = quat_to_dcm(q_d)
        c_ob = quat_to_dcm(q_ob)
        c_e = quat_to_dcm(quat_error(q_d, q_ob))
        # C_e == C_od^T @ C_ob，映射本体系 b -> 期望系 d
        np.testing.assert_allclose(c_e, c_od.T @ c_ob, rtol=0.0, atol=1e-13)

        # 若星体与期望坐标系具有完全相同的惯性角速度矢量（仅投影在不同坐标系）
        omega_di_o = np.array([0.04, -0.07, 0.03])
        omega_d = c_od.T @ omega_di_o
        omega_b_same = c_ob.T @ omega_di_o
        ref = ReferencePose(
            r_d=np.array([50.0, 0.0, 0.0]),
            v_d=np.zeros(3),
            a_d=np.zeros(3),
            q_d=q_d,
            omega_d=omega_d,
            alpha_d=np.zeros(3),
        )
        err_zero = compute_tracking_error(
            State6DOF(np.array([50.0, 0.0, 0.0]), np.zeros(3), q_ob, omega_b_same), ref
        )
        self.assertLess(float(np.linalg.norm(err_zero.omega_e)), 1e-15)
        # 确认未做跨系旋转对齐的朴素差 omega_b - omega_d 显著非零（大角初偏下严重失真）
        self.assertGreater(float(np.linalg.norm(omega_b_same - omega_d)), 0.05)

        # 惯性角速度与 LVLH 相对角速度在误差表达式中完全等价
        omega_o = SAT_CFG.orbit.omega_o
        delta_w = np.array([0.015, -0.02, 0.01])
        omega_b = omega_b_same + delta_w
        err = compute_tracking_error(
            State6DOF(np.array([50.0, 0.0, 0.0]), np.zeros(3), q_ob, omega_b), ref
        )
        np.testing.assert_allclose(err.omega_e, delta_w, rtol=0.0, atol=1e-15)
        omega_bo_b = omega_b - c_ob.T @ omega_o
        omega_do_d = omega_d - c_od.T @ omega_o
        np.testing.assert_allclose(
            omega_bo_b - c_e.T @ omega_do_d, err.omega_e, rtol=0.0, atol=1e-15
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
