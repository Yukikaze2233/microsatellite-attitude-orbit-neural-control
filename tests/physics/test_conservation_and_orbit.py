"""M1 硬核物理单测 T1 / T2 / T2b：刚体守恒、2:1 自然绕飞闭合与轨道旋转耦合符号。

- T1：零外力矩非球对称惯量（含惯量积）自由翻滚 200 s（RK4, dt = 0.05 s），
  转动动能与惯性系总角动量相对漂移 < 1e-10，四元数模长 |‖q‖ - 1| < 1e-12；
- T2：50 m × 100 m 2:1 C-W 椭圆在 Battin 非线性相对轨道下跑满一个轨道周期，
  端点闭合 < 2.5 m、全周期无发散；并以惯性系二体开普勒解析解（f-g 级数）
  与 60 位 `Decimal` / 二阶泰勒展开对 Battin 公式做独立高精度核验；
- T2b：星体相对 LVLH 静止时 q_dot_ob == 0，惯性静止时在 LVLH 中以 -n 反向旋转，
  以此锁死 ``omega_bo^b = omega_bi^b - C_ob^T omega_o`` 的符号。
"""

from __future__ import annotations

import math
import sys
import unittest
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from _m1_bootstrap import BASE_CONFIG_PATH  # noqa: E402

from microsat_ipac.core.config import MicroSatConfig  # noqa: E402
from microsat_ipac.core.models import State6DOF  # noqa: E402
from microsat_ipac.core.quaternion import (  # noqa: E402
    axis_angle_to_quat,
    dcm_to_quat,
    quat_angle_error,
    quat_mul,
    quat_normalize,
    quat_to_dcm,
    quat_xi_matrix,
)
from microsat_ipac.dynamics.attitude import (  # noqa: E402
    angular_momentum_inertial,
    attitude_derivatives,
    lvlh_to_inertial_dcm,
    rotational_kinetic_energy,
)
from microsat_ipac.dynamics.disturbances import ZeroDisturbance  # noqa: E402
from microsat_ipac.dynamics.integrators import RK4Integrator  # noqa: E402
from microsat_ipac.dynamics.orbital import (  # noqa: E402
    battin_gravity_diff_accel,
    cw_natural_accel,
    nonlinear_relative_accel,
)
from microsat_ipac.dynamics.plant import MicroSatPlant  # noqa: E402
from microsat_ipac.guidance.trajectories import CWEllipseTrajectory  # noqa: E402

SAT_CFG: MicroSatConfig = MicroSatConfig.from_yaml(BASE_CONFIG_PATH)
ZERO3 = np.zeros(3, dtype=np.float64)


def _rz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# --------------------------------------------------------------------------------------
# T1 刚体惯性角动量与转动动能守恒
# --------------------------------------------------------------------------------------
class TestT1RigidBodyConservation(unittest.TestCase):
    """零外力矩自由翻滚：动能、惯性系角动量矢量与四元数模长守恒。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = SAT_CFG
        cls.q0 = quat_normalize(np.array([0.8, 0.3, -0.4, 0.33]))
        cls.w0 = np.array([0.35, -0.25, 0.30], dtype=np.float64)  # |w| ≈ 0.52 rad/s ≈ 30°/s
        plant = MicroSatPlant(cls.cfg, ZeroDisturbance())
        s0 = State6DOF(r_o=ZERO3, v_o=ZERO3, q_ob=cls.q0, omega_b=cls.w0)
        cls.times, cls.states = plant.simulate_free(s0, 200.0, dt=0.05)

    def test_inertia_is_nonspherical_with_products_of_inertia(self) -> None:
        j_mat = self.cfg.inertia
        self.assertGreater(float(np.max(np.abs(j_mat - np.diag(np.diag(j_mat))))), 1e-3)
        eig = np.linalg.eigvalsh(j_mat)
        self.assertGreater(float(eig[2] - eig[0]), 0.05)
        self.assertFalse(j_mat.flags.writeable)
        self.assertFalse(self.cfg.inv_inertia.flags.writeable)
        np.testing.assert_allclose(j_mat @ self.cfg.inv_inertia, np.eye(3), atol=1e-13)

    def test_run_length_and_motion_is_nontrivial(self) -> None:
        self.assertEqual(len(self.states), 4001)
        self.assertAlmostEqual(float(self.times[-1]), 200.0, places=12)
        w_dev = max(float(np.linalg.norm(s.omega_b - self.w0)) for s in self.states)
        self.assertGreater(w_dev, 1e-2, "非对称刚体翻滚应显著改变本体系角速度分量")

    def test_rotational_kinetic_energy_drift_below_1e_10(self) -> None:
        j_mat = self.cfg.inertia
        t0 = rotational_kinetic_energy(self.w0, j_mat)
        self.assertAlmostEqual(t0, 0.5 * float(self.w0 @ j_mat @ self.w0), places=15)
        drift = max(
            abs(rotational_kinetic_energy(s.omega_b, j_mat) - t0) / t0 for s in self.states
        )
        self.assertLess(drift, 1e-10, f"转动动能相对漂移 {drift:.3e}")

    def test_inertial_angular_momentum_vector_and_norm_drift_below_1e_10(self) -> None:
        j_mat = self.cfg.inertia
        n = self.cfg.orbit.mean_motion
        h0 = _rz(0.0) @ quat_to_dcm(self.q0) @ (j_mat @ self.w0)
        h0_norm = float(np.linalg.norm(h0))
        max_vec = 0.0
        max_norm = 0.0
        max_lib = 0.0
        for t, s in zip(self.times, self.states, strict=True):
            theta = n * float(t)
            h_ind = _rz(theta) @ quat_to_dcm(s.q_ob) @ (j_mat @ s.omega_b)
            h_lib = angular_momentum_inertial(s.q_ob, s.omega_b, j_mat, orbit_theta=theta)
            max_lib = max(max_lib, float(np.linalg.norm(h_lib - h_ind)))
            max_vec = max(max_vec, float(np.linalg.norm(h_ind - h0)) / h0_norm)
            max_norm = max(max_norm, abs(float(np.linalg.norm(h_ind)) - h0_norm) / h0_norm)
        self.assertLess(max_lib, 1e-15, "angular_momentum_inertial 与独立实现不一致")
        self.assertLess(max_norm, 1e-10, f"惯性角动量模长相对漂移 {max_norm:.3e}")
        self.assertLess(max_vec, 1e-9, f"惯性角动量矢量相对漂移 {max_vec:.3e}")

    def test_lvlh_frame_rotation_matrix_convention(self) -> None:
        theta = 0.731
        np.testing.assert_allclose(lvlh_to_inertial_dcm(theta), _rz(theta), atol=0.0)
        # dC_io/dt = C_io [omega_o]_x 且 omega_o = [0, 0, n]
        n = self.cfg.orbit.mean_motion
        eps = 1e-3
        c_dot = (_rz(n * (10.0 + eps)) - _rz(n * (10.0 - eps))) / (2.0 * eps)
        w_x = np.array([[0.0, -n, 0.0], [n, 0.0, 0.0], [0.0, 0.0, 0.0]])
        np.testing.assert_allclose(c_dot, _rz(n * 10.0) @ w_x, atol=1e-12)

    def test_quaternion_unit_norm_throughout(self) -> None:
        worst = max(abs(float(np.linalg.norm(s.q_ob)) - 1.0) for s in self.states)
        self.assertLess(worst, 1e-12)
        # 子步符号连续性：相邻四元数点积恒非负（无双覆盖跳变）
        dots = [
            float(np.dot(a.q_ob, b.q_ob))
            for a, b in zip(self.states[:-1], self.states[1:], strict=True)
        ]
        self.assertGreater(min(dots), 0.0)


# --------------------------------------------------------------------------------------
# T2 2:1 自然绕飞椭圆整圈闭合与 Battin 精度验证
# --------------------------------------------------------------------------------------
def _kepler_propagate(
    r0: np.ndarray, v0: np.ndarray, mu: float, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """惯性系二体椭圆轨道开普勒 f-g 解析传播（偏近点角增量 Newton 迭代，机器精度）。"""
    r0n = float(np.linalg.norm(r0))
    v0sq = float(v0 @ v0)
    a = 1.0 / (2.0 / r0n - v0sq / mu)
    sigma0 = float(r0 @ v0) / math.sqrt(mu)
    sqrt_a = math.sqrt(a)
    nc = math.sqrt(mu / a**3)
    m = nc * dt
    de = m
    for _ in range(50):
        f_val = de + (sigma0 / sqrt_a) * (1.0 - math.cos(de)) - (1.0 - r0n / a) * math.sin(de) - m
        f_der = 1.0 + (sigma0 / sqrt_a) * math.sin(de) - (1.0 - r0n / a) * math.cos(de)
        step = f_val / f_der
        de -= step
        if abs(step) < 1e-16:
            break
    r_n = a + (r0n - a) * math.cos(de) + sigma0 * sqrt_a * math.sin(de)
    f = 1.0 - (a / r0n) * (1.0 - math.cos(de))
    g = dt + math.sqrt(a**3 / mu) * (math.sin(de) - de)
    f_dot = -math.sqrt(mu * a) / (r_n * r0n) * math.sin(de)
    g_dot = 1.0 - (a / r_n) * (1.0 - math.cos(de))
    return f * r0 + g * v0, f_dot * r0 + g_dot * v0


def _decimal_gravity_diff(r_o: np.ndarray, mu: float, r0: float) -> np.ndarray:
    """60 位十进制精确计算 -mu ((R_t + r)/|R_t + r|^3 - R_t/|R_t|^3)（输入取 float 精确值）。"""
    with localcontext() as ctx:
        ctx.prec = 60
        mu_d = Decimal(mu)
        r0_d = Decimal(r0)
        x, y, z = (Decimal(float(c)) for c in r_o)
        rx = r0_d + x
        rho2 = rx * rx + y * y + z * z
        rho3 = rho2 * rho2.sqrt()
        t_term = mu_d / (r0_d * r0_d * r0_d)
        ax = -(mu_d * rx / rho3 - t_term * r0_d)
        ay = -(mu_d * y / rho3)
        az = -(mu_d * z / rho3)
        return np.array([float(ax), float(ay), float(az)], dtype=np.float64)


def _taylor2_gravity_diff(r_o: np.ndarray, mu: float, r0: float) -> np.ndarray:
    """二阶泰勒展开：-n^2 [r - 3x e + (-3x r + (15/2 x^2 - 3/2 |r|^2) e) / R_0]。"""
    n2 = mu / r0**3
    x = float(r_o[0])
    rho2 = float(r_o @ r_o)
    e = np.array([1.0, 0.0, 0.0])
    second = (-3.0 * x * r_o + (7.5 * x * x - 1.5 * rho2) * e) / r0
    return -n2 * (r_o - 3.0 * x * e + second)


class TestT2NaturalFlyaroundEllipse(unittest.TestCase):
    """2:1 C-W 椭圆在精确非线性 Battin 动力学下的整圈闭合与高精度交叉核验。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = SAT_CFG
        cls.orbit = cls.cfg.orbit
        cls.n = cls.orbit.mean_motion
        cls.period = cls.orbit.orbital_period_s
        cls.traj = CWEllipseTrajectory.from_orbit(cls.orbit, semi_minor_m=50.0)
        samp0 = cls.traj.evaluate(0.0)
        cls.r0 = np.array(samp0.r_d)
        cls.v0 = np.array(samp0.v_d)
        plant = MicroSatPlant(cls.cfg, ZeroDisturbance())
        s0 = State6DOF(
            r_o=cls.r0, v_o=cls.v0, q_ob=np.array([1.0, 0.0, 0.0, 0.0]), omega_b=ZERO3
        )
        cls.times, cls.states = plant.simulate_free(s0, cls.period, dt=1.0)

    def test_orbital_period_and_ellipse_geometry(self) -> None:
        self.assertAlmostEqual(self.n, 1.1068e-3, delta=1e-7)
        self.assertAlmostEqual(self.period, 2.0 * math.pi / self.n, places=9)
        self.assertAlmostEqual(self.period, 5677.0, delta=1.0)
        np.testing.assert_allclose(self.r0, [50.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(self.v0, [0.0, -100.0 * self.n, 0.0], atol=1e-15)
        self.assertAlmostEqual(self.traj.semi_major_m, 100.0, places=12)
        self.assertAlmostEqual(float(self.times[-1]), self.period, places=9)

    def test_analytic_ellipse_satisfies_cw_equations(self) -> None:
        for t in np.linspace(0.0, self.period, 37):
            s = self.traj.evaluate(float(t))
            np.testing.assert_allclose(
                s.a_d, cw_natural_accel(s.r_d, s.v_d, self.n), rtol=0.0, atol=1e-16
            )

    def test_linear_cw_integration_matches_analytic_ellipse(self) -> None:
        rk4 = RK4Integrator()

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return np.concatenate((y[3:6], cw_natural_accel(y[0:3], y[3:6], self.n)))

        y = np.concatenate((self.r0, self.v0))
        steps = 5677
        dt = self.period / steps
        worst = 0.0
        for k in range(steps):
            y = rk4.step(rhs, k * dt, y, dt)
            ref = self.traj.evaluate((k + 1) * dt)
            worst = max(worst, float(np.linalg.norm(y[0:3] - ref.r_d)))
        self.assertLess(worst, 1e-6, f"C-W 数值积分偏离解析椭圆 {worst:.3e} m")

    def test_one_orbit_closure_below_2_5_m_and_no_divergence(self) -> None:
        r_end = self.states[-1].r_o
        v_end = self.states[-1].v_o
        closure = float(np.linalg.norm(r_end - self.r0))
        self.assertLess(closure, 2.5, f"单圈端点偏离 {closure:.4f} m")
        self.assertLess(float(np.linalg.norm(v_end - self.v0)), 2.5 * self.n * 2.0)
        max_dev = 0.0
        max_rad = 0.0
        for t, s in zip(self.times, self.states, strict=True):
            max_dev = max(max_dev, float(np.linalg.norm(s.r_o - self.traj.evaluate(t).r_d)))
            max_rad = max(max_rad, float(np.linalg.norm(s.r_o)))
            self.assertTrue(bool(np.all(np.isfinite(s.to_array()))))
        self.assertLess(max_dev, 2.5, f"周期内相对 C-W 解析椭圆最大偏离 {max_dev:.4f} m")
        self.assertLess(max_rad, 100.0 + 2.5, "绕飞包络发散")

    def test_plant_matches_inertial_two_body_kepler_truth(self) -> None:
        mu = self.orbit.mu
        r_t0 = self.orbit.radius_m
        omega_o = np.array([0.0, 0.0, self.n])
        rc0 = np.array([r_t0, 0.0, 0.0]) + self.r0
        vc0 = np.array([0.0, r_t0 * self.n, 0.0]) + self.v0 + np.cross(omega_o, self.r0)
        worst = 0.0
        idx = np.linspace(0, len(self.times) - 1, 60).astype(int)
        for i in idx:
            t = float(self.times[i])
            rc, _ = _kepler_propagate(rc0, vc0, mu, t)
            theta = self.n * t
            rt = r_t0 * np.array([math.cos(theta), math.sin(theta), 0.0])
            r_truth = _rz(theta).T @ (rc - rt)
            worst = max(worst, float(np.linalg.norm(self.states[i].r_o - r_truth)))
        self.assertLess(worst, 1e-6, f"Battin+LVLH 与惯性二体开普勒真值偏离 {worst:.3e} m")

    def test_plant_translational_rhs_matches_standalone_orbital_module(self) -> None:
        rk4 = RK4Integrator()

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return np.concatenate((y[3:6], nonlinear_relative_accel(y[0:3], y[3:6], self.orbit)))

        y = np.concatenate((self.r0, self.v0))
        steps = int(math.floor(self.period))
        for k in range(steps):
            y = rk4.step(rhs, float(k), y, 1.0)
        np.testing.assert_allclose(self.states[steps].r_o, y[0:3], rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(self.states[steps].v_o, y[3:6], rtol=0.0, atol=1e-12)

    def test_battin_matches_60_digit_decimal_reference(self) -> None:
        rng = np.random.default_rng(20261206)
        samples = [
            np.array([1e-3, 0.0, 0.0]),
            np.array([50.0, 0.0, 0.0]),
            np.array([0.0, -100.0, 0.0]),
            np.array([50.0, -100.0, 20.0]),
            np.array([-3.0e3, 7.0e3, -1.0e3]),
            np.array([1.0e4, -2.0e4, 5.0e3]),
        ]
        for _ in range(60):
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            samples.append(direction * 10.0 ** rng.uniform(-3.0, 5.0))
        worst = 0.0
        for r_o in samples:
            ref = _decimal_gravity_diff(r_o, self.orbit.mu, self.orbit.radius_m)
            got = battin_gravity_diff_accel(r_o, self.orbit)
            worst = max(worst, float(np.linalg.norm(got - ref) / np.linalg.norm(ref)))
        self.assertLess(worst, 1e-13, f"Battin vs Decimal 最大相对误差 {worst:.3e}")

    def test_battin_matches_second_order_taylor_and_beats_naive_subtraction(self) -> None:
        mu, r0 = self.orbit.mu, self.orbit.radius_m
        rng = np.random.default_rng(7)
        worst_taylor = 0.0
        worst_naive = 0.0
        for _ in range(40):
            r_o = rng.normal(size=3) * 0.05
            got = battin_gravity_diff_accel(r_o, self.orbit)
            ref = _taylor2_gravity_diff(r_o, mu, r0)
            worst_taylor = max(worst_taylor, float(np.linalg.norm(got - ref) / np.linalg.norm(ref)))
            r_abs = np.array([r0, 0.0, 0.0]) + r_o
            naive = -mu * (r_abs / np.linalg.norm(r_abs) ** 3 - np.array([1.0 / r0**2, 0.0, 0.0]))
            worst_naive = max(worst_naive, float(np.linalg.norm(naive - ref) / np.linalg.norm(ref)))
        self.assertLess(worst_taylor, 1e-13, f"Battin vs 二阶泰勒 {worst_taylor:.3e}")
        self.assertGreater(worst_naive, 1e3 * worst_taylor, "朴素相减应出现灾难性有效数字损失")

    def test_nonlinear_accel_reduces_to_cw_near_origin(self) -> None:
        r_o = np.array([0.3, -0.2, 0.1])
        v_o = np.array([1e-3, -2e-3, 5e-4])
        a_nl = nonlinear_relative_accel(r_o, v_o, self.orbit)
        a_cw = cw_natural_accel(r_o, v_o, self.n)
        self.assertLess(float(np.linalg.norm(a_nl - a_cw)), 1e-6 * float(np.linalg.norm(a_cw)))


# --------------------------------------------------------------------------------------
# T2b 轨道旋转耦合专项检验
# --------------------------------------------------------------------------------------
class TestT2bOrbitalRotationCoupling(unittest.TestCase):
    """锁死 omega_bo^b = omega_bi^b - C_ob^T omega_o 的符号与物理意义。"""

    cfg = SAT_CFG

    def test_lvlh_static_body_has_exactly_zero_qdot(self) -> None:
        rng = np.random.default_rng(42)
        omega_o = self.cfg.orbit.omega_o
        np.testing.assert_array_equal(omega_o, [0.0, 0.0, self.cfg.orbit.mean_motion])
        for _ in range(200):
            q = quat_normalize(rng.normal(size=4))
            w_b = quat_to_dcm(q).T @ omega_o
            q_dot, _ = attitude_derivatives(q, w_b, ZERO3, ZERO3, self.cfg)
            self.assertLess(float(np.linalg.norm(q_dot)), 1e-15)
            # 反号对照：若误用 +C_ob^T omega_o，则 |q_dot| = n，远离零
            wrong = 0.5 * quat_xi_matrix(q) @ (w_b + quat_to_dcm(q).T @ omega_o)
            self.assertGreater(float(np.linalg.norm(wrong)), 0.9 * self.cfg.orbit.mean_motion)

    def test_inertially_fixed_body_qdot_equals_orbit_frame_counter_rotation(self) -> None:
        rng = np.random.default_rng(3)
        n = self.cfg.orbit.mean_motion
        for _ in range(50):
            q = quat_normalize(rng.normal(size=4))
            q_dot, _ = attitude_derivatives(q, ZERO3, ZERO3, ZERO3, self.cfg)
            expected = 0.5 * quat_mul(np.array([0.0, 0.0, 0.0, -n]), q)
            np.testing.assert_allclose(q_dot, expected, rtol=0.0, atol=1e-18)

    def test_lvlh_static_principal_axis_relative_equilibrium_persists(self) -> None:
        j_mat = self.cfg.inertia
        _, vecs = np.linalg.eigh(j_mat)
        e_p = vecs[:, 2] * np.sign(vecs[2, 2])
        # 构造 C_ob 使主轴 e_p 对齐轨道法向 z_o
        x_b = np.cross(e_p, [1.0, 0.0, 0.0])
        x_b /= np.linalg.norm(x_b)
        y_b = np.cross(e_p, x_b)
        c_ob = np.vstack((x_b, y_b, e_p))
        q0 = dcm_to_quat(c_ob)
        np.testing.assert_allclose(quat_to_dcm(q0) @ e_p, [0.0, 0.0, 1.0], atol=1e-14)
        w_b = quat_to_dcm(q0).T @ self.cfg.orbit.omega_o
        plant = MicroSatPlant(self.cfg, ZeroDisturbance())
        s0 = State6DOF(r_o=ZERO3, v_o=ZERO3, q_ob=q0, omega_b=w_b)
        _, states = plant.simulate_free(s0, 1000.0, dt=0.25, record_every=40)
        drift = max(quat_angle_error(q0, s.q_ob) for s in states)
        self.assertLess(drift, 1e-10, f"LVLH 相对静止主轴平衡姿态漂移 {drift:.3e} rad")

    def test_inertially_fixed_body_counter_rotates_at_minus_n_in_lvlh(self) -> None:
        n = self.cfg.orbit.mean_motion
        q0 = quat_normalize(np.array([0.9, -0.2, 0.3, 0.25]))
        plant = MicroSatPlant(self.cfg, ZeroDisturbance())
        s0 = State6DOF(r_o=ZERO3, v_o=ZERO3, q_ob=q0, omega_b=ZERO3)
        times, states = plant.simulate_free(s0, 1000.0, dt=0.25, record_every=100)
        worst = 0.0
        for t, s in zip(times, states, strict=True):
            q_expect = quat_mul(axis_angle_to_quat([0.0, 0.0, 1.0], -n * float(t)), q0)
            worst = max(worst, quat_angle_error(q_expect, s.q_ob))
            np.testing.assert_array_equal(s.omega_b, ZERO3)
        self.assertLess(worst, 1e-10, f"惯性静止星体在 LVLH 反向旋转误差 {worst:.3e} rad")
        wrong = quat_mul(axis_angle_to_quat([0.0, 0.0, 1.0], +n * 1000.0), q0)
        self.assertGreater(quat_angle_error(wrong, states[-1].q_ob), 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
