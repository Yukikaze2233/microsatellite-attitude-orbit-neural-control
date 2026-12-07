"""M1 硬核物理单测 T5 / T5b：执行器饱和、双速率 ZOH、外扰叠加、线性化雅可比与归一化器。

- T5：验证超大指令 ``(10 N, 5 N·m)`` 被 ``MicroSatPlant`` 严格裁剪到 ``(±0.5 N, ±0.02 N·m)``
  并置位 ``force_saturated`` / ``torque_saturated``；验证双速率 ZOH（4 个物理子步恒定指令）；
  验证本体系推力经 ``C_ob(q)`` 旋转 90° 后沿期望轨道轴产生加速度；验证 J2 / 重力梯度 /
  周期外扰 / 目标机动输出有限、量级合理且 ``CompositeDisturbance`` 精确线性叠加；
- T5b：验证 ``linearize_6dof_continuous`` 与非线性 ``MicroSatPlant`` 有限差分雅可比匹配
  误差 ``< 1e-5``；验证纯 NumPy ``expm_pure`` 精度与 ``linearize_6dof_discrete`` 单步预测
  与非线性 RK4 推演高度一致；验证 ``StateNormalizer`` 输出严格 ``float32 (15,)`` 且全有限。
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

from microsat_ipac.core.config import MicroSatConfig, NormalizerConfig  # noqa: E402
from microsat_ipac.core.models import (  # noqa: E402
    ControlCommand,
    ReferencePose,
    State6DOF,
    compute_tracking_error,
)
from microsat_ipac.core.normalizer import StateNormalizer, compose_command  # noqa: E402
from microsat_ipac.core.protocols import DisturbanceModel, Integrator, Plant  # noqa: E402
from microsat_ipac.core.quaternion import (  # noqa: E402
    axis_angle_to_quat,
    euler_zyx_to_quat,
    quat_normalize,
    quat_to_dcm,
)
from microsat_ipac.core.registry import (  # noqa: E402
    build_controller,
    list_controllers,
    register_controller,
    unregister_controller,
)
from microsat_ipac.core.seed import SeedManager  # noqa: E402
from microsat_ipac.dynamics.disturbances import (  # noqa: E402
    CompositeDisturbance,
    GravityGradientDisturbance,
    J2RelativeDisturbance,
    PeriodicExternalDisturbance,
    TargetManeuverDisturbance,
    ZeroDisturbance,
)
from microsat_ipac.dynamics.integrators import EulerIntegrator, RK4Integrator  # noqa: E402
from microsat_ipac.dynamics.linearization import (  # noqa: E402
    error_from_states,
    expm_pure,
    linearize_6dof_continuous,
    linearize_6dof_discrete,
    state_from_error,
)
from microsat_ipac.dynamics.plant import MicroSatPlant  # noqa: E402

SAT_CFG: MicroSatConfig = MicroSatConfig.from_yaml(BASE_CONFIG_PATH)
ZERO3 = np.zeros(3, dtype=np.float64)


# --------------------------------------------------------------------------------------
# T5 执行器硬饱和、双速率 ZOH 与扰动叠加
# --------------------------------------------------------------------------------------
class TestT5ActuatorSaturationZOHAndDisturbances(unittest.TestCase):
    """验证执行器限幅、双速率 ZOH 步进、本体系推力旋转映射与多源外扰物理量级。"""

    cfg = SAT_CFG

    def test_protocols_and_actuator_hard_saturation(self) -> None:
        plant = MicroSatPlant(self.cfg, ZeroDisturbance())
        self.assertIsInstance(plant, Plant)
        self.assertIsInstance(RK4Integrator(), Integrator)
        self.assertIsInstance(EulerIntegrator(), Integrator)

        s0 = State6DOF(
            r_o=np.array([50.0, 0.0, 0.0]),
            v_o=ZERO3,
            q_ob=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_b=ZERO3,
        )
        huge_cmd = ControlCommand(
            force_b=np.array([10.0, -10.0, 10.0]),
            torque_b=np.array([5.0, -5.0, 5.0]),
        )
        s_next, t_next = plant.step_control(s0, huge_cmd, t=0.0)
        self.assertAlmostEqual(t_next, self.cfg.timing.dt_ctrl, places=15)
        applied = plant.last_applied_command
        self.assertIsNotNone(applied)
        assert applied is not None
        self.assertTrue(applied.force_saturated)
        self.assertTrue(applied.torque_saturated)
        np.testing.assert_allclose(applied.force_b, [0.5, -0.5, 0.5], atol=1e-15)
        np.testing.assert_allclose(applied.torque_b, [0.02, -0.02, 0.02], atol=1e-15)
        self.assertTrue(bool(np.all(np.isfinite(s_next.to_array()))))

        # 未饱和指令不应置位饱和标志
        small_cmd = ControlCommand(
            force_b=np.array([0.1, -0.2, 0.05]),
            torque_b=np.array([0.005, -0.004, 0.002]),
        )
        plant.step_control(s0, small_cmd, t=0.0)
        applied_small = plant.last_applied_command
        assert applied_small is not None
        self.assertFalse(applied_small.force_saturated)
        self.assertFalse(applied_small.torque_saturated)
        np.testing.assert_allclose(applied_small.force_b, small_cmd.force_b, atol=1e-15)
        np.testing.assert_allclose(applied_small.torque_b, small_cmd.torque_b, atol=1e-15)

    def test_dual_rate_zoh_matches_four_manual_substeps(self) -> None:
        self.assertEqual(self.cfg.timing.substeps, 4)
        plant = MicroSatPlant(self.cfg, ZeroDisturbance())
        s0 = State6DOF(
            r_o=np.array([25.0, -40.0, 12.0]),
            v_o=np.array([0.03, -0.05, 0.02]),
            q_ob=euler_zyx_to_quat(0.2, -0.3, 0.5),
            omega_b=np.array([0.04, -0.03, 0.02]),
        )
        raw_cmd = ControlCommand(
            force_b=np.array([2.0, -0.3, 0.1]),
            torque_b=np.array([0.01, -0.5, 0.005]),
        )
        s_ctrl, t_ctrl = plant.step_control(s0, raw_cmd, t=1.2)
        s_sub_end, t_sub_end, applied, sub_t, sub_s = plant.step_control_with_substeps(
            s0, raw_cmd, t=1.2
        )
        self.assertEqual(len(sub_t), 4)
        self.assertEqual(len(sub_s), 4)
        self.assertAlmostEqual(t_ctrl, 1.4, places=15)
        self.assertAlmostEqual(t_sub_end, 1.4, places=15)
        np.testing.assert_allclose(s_ctrl.to_array(), s_sub_end.to_array(), atol=1e-15)

        # 手动以同一限幅常值指令推进 4 个 dt_phys 物理子步，结果应机器精度一致
        cur = s0
        t_cur = 1.2
        for k in range(4):
            cur, t_cur, _ = plant.step_physics(cur, applied, t_cur, dt=self.cfg.timing.dt_phys)
            self.assertAlmostEqual(t_cur, sub_t[k], places=14)
            np.testing.assert_allclose(cur.to_array(), sub_s[k].to_array(), atol=1e-14)

    def test_body_thrust_rotated_90_deg_accelerates_expected_orbit_axis(self) -> None:
        plant = MicroSatPlant(self.cfg, ZeroDisturbance())
        f_mag = 0.4
        expected_accel = f_mag / self.cfg.mass_kg

        # 绕 +z_o 旋转 +90°：本体系 +x_b 对齐轨道系 +y_o
        q_z90 = axis_angle_to_quat([0.0, 0.0, 1.0], 0.5 * math.pi)
        s_z90 = State6DOF(r_o=ZERO3, v_o=ZERO3, q_ob=q_z90, omega_b=ZERO3)
        cmd_x = ControlCommand(force_b=np.array([f_mag, 0.0, 0.0]), torque_b=ZERO3)
        y_dot_z90 = plant.dynamics_rhs(0.0, s_z90.to_array(), cmd_x)
        np.testing.assert_allclose(
            y_dot_z90[3:6], [0.0, expected_accel, 0.0], rtol=0.0, atol=1e-14
        )

        # 绕 +y_o 旋转 +90°：本体系 +x_b 对齐轨道系 -z_o
        q_y90 = axis_angle_to_quat([0.0, 1.0, 0.0], 0.5 * math.pi)
        s_y90 = State6DOF(r_o=ZERO3, v_o=ZERO3, q_ob=q_y90, omega_b=ZERO3)
        y_dot_y90 = plant.dynamics_rhs(0.0, s_y90.to_array(), cmd_x)
        np.testing.assert_allclose(
            y_dot_y90[3:6], [0.0, 0.0, -expected_accel], rtol=0.0, atol=1e-14
        )

    def test_disturbance_family_magnitudes_and_composite_superposition(self) -> None:
        state = State6DOF(
            r_o=np.array([50.0, -80.0, 20.0]),
            v_o=np.array([0.01, -0.1, 0.02]),
            q_ob=axis_angle_to_quat([0.0, 1.0, 0.0], math.radians(45.0)),
            omega_b=np.array([0.01, -0.02, 0.005]),
        )
        cmd = ControlCommand.zero()

        d_zero = ZeroDisturbance()
        d_j2 = J2RelativeDisturbance()
        d_j2_exact = J2RelativeDisturbance(use_exact_diff=True)
        d_gg = GravityGradientDisturbance()
        d_per = PeriodicExternalDisturbance(
            step_start_s=60.0,
            step_duration_s=20.0,
            step_force_accel_o=(1.5e-3, -1.0e-3, 0.8e-3),
            step_torque_b=(1.2e-3, -0.9e-3, 0.6e-3),
        )
        d_man = TargetManeuverDisturbance(
            target_accel_o=(0.004, 0.008, -0.003),
            start_s=40.0,
            duration_s=30.0,
        )
        for model in (d_zero, d_j2, d_gg, d_per, d_man):
            self.assertIsInstance(model, DisturbanceModel)

        # 1. J2 相对差分摄动：无抵消梯度张量与精确差分高度一致，量级在 1e-8 ~ 1e-6 m/s^2
        out_j2 = d_j2.evaluate(50.0, state, self.cfg, cmd)
        out_j2_ex = d_j2_exact.evaluate(50.0, state, self.cfg, cmd)
        j2_norm = float(np.linalg.norm(out_j2.force_accel_o))
        self.assertGreater(j2_norm, 1e-8)
        self.assertLess(j2_norm, 1e-5)
        np.testing.assert_allclose(out_j2.force_accel_o, out_j2_ex.force_accel_o, rtol=1e-4)
        np.testing.assert_array_equal(out_j2.torque_b, ZERO3)

        # 2. 500 km 处 12U 卫星重力梯度力矩量级在 1e-7 ~ 1e-6 N·m
        out_gg = d_gg.evaluate(50.0, state, self.cfg, cmd)
        gg_norm = float(np.linalg.norm(out_gg.torque_b))
        self.assertGreater(gg_norm, 1e-7, f"45° 俯仰下 12U 重力梯度力矩过小: {gg_norm:.3e}")
        self.assertLess(gg_norm, 1e-6)
        np.testing.assert_array_equal(out_gg.force_accel_o, ZERO3)

        # 3. 周期外扰 + 时间窗阶跃 + 随机相位可复现
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        d_per.reset(rng1)
        out_before = d_per.evaluate(50.0, state, self.cfg, cmd)
        out_during = d_per.evaluate(65.0, state, self.cfg, cmd)
        self.assertTrue(bool(np.all(np.isfinite(out_during.force_accel_o))))
        self.assertTrue(bool(np.all(np.isfinite(out_during.torque_b))))
        d_per.reset(rng2)
        np.testing.assert_allclose(
            d_per.evaluate(65.0, state, self.cfg, cmd).force_accel_o,
            out_during.force_accel_o,
            atol=1e-15,
        )
        self.assertGreater(
            float(np.linalg.norm(out_during.force_accel_o - out_before.force_accel_o)), 5e-4
        )

        # 4. 目标机动等效加速度严格为 -a_target(t)，窗外为零
        np.testing.assert_array_equal(
            d_man.evaluate(39.9, state, self.cfg, cmd).force_accel_o, ZERO3
        )
        np.testing.assert_allclose(
            d_man.evaluate(50.0, state, self.cfg, cmd).force_accel_o,
            [-0.004, -0.008, 0.003],
            atol=1e-15,
        )
        np.testing.assert_array_equal(
            d_man.evaluate(70.1, state, self.cfg, cmd).force_accel_o, ZERO3
        )

        # 5. CompositeDisturbance 精确线性叠加
        comp = CompositeDisturbance.of(d_j2, d_gg, d_per, d_man)
        self.assertIsInstance(comp, DisturbanceModel)
        out_comp = comp.evaluate(65.0, state, self.cfg, cmd)
        expected_sum = (
            d_j2.evaluate(65.0, state, self.cfg, cmd)
            + d_gg.evaluate(65.0, state, self.cfg, cmd)
            + d_per.evaluate(65.0, state, self.cfg, cmd)
            + d_man.evaluate(65.0, state, self.cfg, cmd)
        )
        np.testing.assert_allclose(out_comp.force_accel_o, expected_sum.force_accel_o, atol=1e-15)
        np.testing.assert_allclose(out_comp.torque_b, expected_sum.torque_b, atol=1e-15)


# --------------------------------------------------------------------------------------
# T5b 线性化雅可比、纯 NumPy expm 离散化与 StateNormalizer 校验
# --------------------------------------------------------------------------------------
class TestT5bLinearizationDiscretizationAndNormalizer(unittest.TestCase):
    """验证 6-DOF 连续线性化雅可比、expm_pure 离散化与 15 维归一化观测/残差合成。"""

    cfg = SAT_CFG

    def test_continuous_jacobian_matches_nonlinear_plant_finite_difference(self) -> None:
        plant = MicroSatPlant(self.cfg, ZeroDisturbance())
        q_ref = euler_zyx_to_quat(0.35, -0.45, 0.70)
        w_ref = np.array([0.08, -0.06, 0.05], dtype=np.float64)
        f_ref = np.array([0.15, -0.10, 0.08], dtype=np.float64)
        tau_ref = np.array([0.008, -0.005, 0.006], dtype=np.float64)
        s_ref = State6DOF(r_o=ZERO3, v_o=ZERO3, q_ob=q_ref, omega_b=w_ref)
        cmd_ref = ControlCommand(force_b=f_ref, torque_b=tau_ref)

        a_c, b_c = linearize_6dof_continuous(
            self.cfg, q_ref=q_ref, omega_ref=w_ref, force_ref_b=f_ref, torque_ref_b=tau_ref
        )

        # 用非线性 MicroSatPlant 右端导数在 ±h 处做时间中心差分，无偏提取 dx_dot
        y_ref = s_ref.to_array()
        y_ref_dot = plant.dynamics_rhs(0.0, y_ref, cmd_ref)
        h = 1e-5
        s_ref_p = State6DOF.from_array(y_ref + h * y_ref_dot)
        s_ref_m = State6DOF.from_array(y_ref - h * y_ref_dot)

        def error_rate(dx: np.ndarray, du: np.ndarray) -> np.ndarray:
            s_pert = state_from_error(s_ref, dx)
            cmd_pert = ControlCommand(force_b=f_ref + du[0:3], torque_b=tau_ref + du[3:6])
            y_pert = s_pert.to_array()
            y_pert_dot = plant.dynamics_rhs(0.0, y_pert, cmd_pert)
            s_pert_p = State6DOF.from_array(y_pert + h * y_pert_dot)
            s_pert_m = State6DOF.from_array(y_pert - h * y_pert_dot)
            return (
                error_from_states(s_pert_p, s_ref_p) - error_from_states(s_pert_m, s_ref_m)
            ) / (2.0 * h)

        eps_x = 1e-5
        a_fd = np.zeros((12, 12), dtype=np.float64)
        for j in range(12):
            e_j = np.zeros(12, dtype=np.float64)
            e_j[j] = eps_x
            a_fd[:, j] = (error_rate(e_j, np.zeros(6)) - error_rate(-e_j, np.zeros(6))) / (
                2.0 * eps_x
            )

        eps_u = 1e-5
        b_fd = np.zeros((12, 6), dtype=np.float64)
        for j in range(6):
            e_j = np.zeros(6, dtype=np.float64)
            e_j[j] = eps_u
            b_fd[:, j] = (error_rate(np.zeros(12), e_j) - error_rate(np.zeros(12), -e_j)) / (
                2.0 * eps_u
            )

        err_a = float(np.max(np.abs(a_c - a_fd)))
        err_b = float(np.max(np.abs(b_c - b_fd)))
        self.assertLess(err_a, 1e-5, f"A_c 与非线性有限差分雅可比偏差 {err_a:.3e}")
        self.assertLess(err_b, 1e-5, f"B_c 与非线性有限差分雅可比偏差 {err_b:.3e}")

    def test_expm_pure_accuracy_against_analytic_benchmarks(self) -> None:
        # 1. 反对称旋转生成元 exp(theta [u]_x) == quat_to_dcm(axis_angle(u, theta))
        u = np.array([1.0, -2.0, 2.0]) / 3.0
        theta = 2.35
        g = np.array(
            [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64
        )
        np.testing.assert_allclose(
            expm_pure(theta * g), quat_to_dcm(axis_angle_to_quat(u, theta)), atol=1e-14
        )

        # 2. 非零大范数 Jordan 块（触发 scaling & squaring）
        lam = -1.7
        j_block = np.array([[lam, 1.0, 0.0], [0.0, lam, 1.0], [0.0, 0.0, lam]], dtype=np.float64)
        e_lam = math.exp(lam)
        expected_j = e_lam * np.array([[1.0, 1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(expm_pure(j_block), expected_j, atol=1e-14)

        # 3. 零矩阵与大尺度矩阵 exp(A) @ exp(-A) == I
        np.testing.assert_array_equal(expm_pure(np.zeros((4, 4))), np.eye(4))
        rng = np.random.default_rng(11)
        m = rng.normal(scale=1.5, size=(6, 6))
        np.testing.assert_allclose(expm_pure(m) @ expm_pure(-m), np.eye(6), atol=1e-12)

    def test_discrete_zoh_single_step_matches_nonlinear_rk4(self) -> None:
        plant = MicroSatPlant(self.cfg, ZeroDisturbance())
        q_ref = euler_zyx_to_quat(0.2, -0.3, 0.4)
        w_ref = np.array([0.05, -0.04, 0.03], dtype=np.float64)
        f_ref = np.array([0.10, -0.05, 0.06], dtype=np.float64)
        tau_ref = np.array([0.005, -0.003, 0.004], dtype=np.float64)
        s_ref = State6DOF(r_o=ZERO3, v_o=ZERO3, q_ob=q_ref, omega_b=w_ref)
        cmd_ref = ControlCommand(force_b=f_ref, torque_b=tau_ref)

        dt = 0.05
        a_d, b_d = linearize_6dof_discrete(
            self.cfg, dt=dt, q_ref=q_ref, omega_ref=w_ref, force_ref_b=f_ref, torque_ref_b=tau_ref
        )
        dx0 = np.array(
            [1e-3, -2e-3, 1.5e-3, 5e-4, -3e-4, 4e-4, 2e-4, -1.5e-4, 1e-4, 3e-4, -2e-4, 1.5e-4],
            dtype=np.float64,
        )
        du = np.array([5e-4, -4e-4, 3e-4, 2e-5, -1.5e-5, 1e-5], dtype=np.float64)

        dx_lin = a_d @ dx0 + b_d @ du

        s_ref_next, _, _ = plant.step_physics(s_ref, cmd_ref, 0.0, dt=dt)
        s_pert0 = state_from_error(s_ref, dx0)
        cmd_pert = ControlCommand(force_b=f_ref + du[0:3], torque_b=tau_ref + du[3:6])
        s_pert_next, _, _ = plant.step_physics(s_pert0, cmd_pert, 0.0, dt=dt)
        dx_nl = error_from_states(s_pert_next, s_ref_next)

        pred_err = float(np.linalg.norm(dx_lin - dx_nl))
        self.assertLess(pred_err, 1e-6, f"离散线性单步预测与非线性 RK4 误差 {pred_err:.3e}")

    def test_state_normalizer_and_compose_command_and_core_utilities(self) -> None:
        norm_cfg = NormalizerConfig(l0_m=50.0, v0_mps=0.5, omega0_rad_s=0.2, obs_clip=10.0)
        normalizer = StateNormalizer(norm_cfg)

        ref = ReferencePose(
            r_d=np.array([50.0, 0.0, 0.0]),
            v_d=np.zeros(3),
            a_d=np.zeros(3),
            q_d=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_d=np.zeros(3),
            alpha_d=np.zeros(3),
        )
        state = State6DOF(
            r_o=np.array([60.0, -25.0, 5.0]),
            v_o=np.array([0.25, -0.1, 0.05]),
            q_ob=axis_angle_to_quat([0.0, 0.0, 1.0], 0.3),
            omega_b=np.array([0.04, -0.02, 0.06]),
        )
        obs = normalizer.transform(state, ref)
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(obs.shape, (15,))
        self.assertTrue(bool(np.all(np.isfinite(obs))))
        err = compute_tracking_error(state, ref)
        np.testing.assert_allclose(obs[0:3], (err.e_r / 50.0).astype(np.float32), atol=1e-6)
        np.testing.assert_allclose(obs[3:6], (err.e_v / 0.5).astype(np.float32), atol=1e-6)
        np.testing.assert_allclose(obs[6:9], err.q_e[1:4].astype(np.float32), atol=1e-6)
        np.testing.assert_allclose(obs[9:12], (err.omega_e / 0.2).astype(np.float32), atol=1e-6)
        np.testing.assert_allclose(obs[12:15], err.u_los_b.astype(np.float32), atol=1e-6)

        # 极端大偏差应被严格裁剪到 [-obs_clip, obs_clip]，绝不出现 NaN/Inf
        extreme_state = State6DOF(
            r_o=np.array([1e6, -1e6, 5e5]),
            v_o=np.array([1e3, -1e3, 1e3]),
            q_ob=quat_normalize([0.5, 0.5, -0.5, 0.5]),
            omega_b=np.array([100.0, -100.0, 100.0]),
        )
        obs_ext = normalizer.transform(extreme_state, ref)
        self.assertEqual(obs_ext.dtype, np.float32)
        self.assertEqual(obs_ext.shape, (15,))
        self.assertTrue(bool(np.all(np.isfinite(obs_ext))))
        self.assertLessEqual(float(np.max(np.abs(obs_ext))), norm_cfg.obs_clip)

        # compose_command 残差叠加与饱和标志
        u_base = np.array([0.4, 0.0, 0.0, 0.015, 0.0, 0.0])
        du_nn = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        alpha = np.array([0.25, 0.25, 0.25, 0.01, 0.01, 0.01])
        cmd = compose_command(u_base, du_nn, alpha, self.cfg.actuators)
        self.assertTrue(cmd.force_saturated)
        self.assertTrue(cmd.torque_saturated)
        np.testing.assert_allclose(cmd.force_b, [0.5, 0.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(cmd.torque_b, [0.02, 0.0, 0.0], atol=1e-15)

        # with_perturbation、SeedManager 与 Registry 闭环冒烟
        pert_cfg = self.cfg.with_perturbation(
            mass_scale=1.15, inertia_scale=(0.9, 1.05, 1.1), offdiag_delta=(0.001, -0.001, 0.0005)
        )
        self.assertAlmostEqual(pert_cfg.mass_kg, 16.0 * 1.15, places=12)
        np.testing.assert_allclose(pert_cfg.inertia @ pert_cfg.inv_inertia, np.eye(3), atol=1e-12)

        sm1, sm2 = SeedManager(42), SeedManager(42)
        self.assertEqual(len(sm1.streams), 5)
        self.assertEqual(sm1.train_env_rng.random(), sm2.train_env_rng.random())
        self.assertNotEqual(sm1.train_env_rng.random(), sm1.eval_env_rng.random())

        @register_controller("_test_dummy_ctrl")
        class _DummyCtrl:
            def __init__(self, sat_cfg: MicroSatConfig, gain: float = 1.0) -> None:
                self.sat_cfg = sat_cfg
                self.gain = gain

            @property
            def name(self) -> str:
                return "_test_dummy_ctrl"

            def reset(self) -> None:
                pass

            def compute(
                self, state: State6DOF, ref: ReferencePose, t: float
            ) -> ControlCommand:
                del state, ref, t
                return ControlCommand.zero()

        try:
            self.assertIn("_test_dummy_ctrl", list_controllers())
            ctrl = build_controller("_test_dummy_ctrl", self.cfg, {"gain": 2.5})
            self.assertEqual(ctrl.name, "_test_dummy_ctrl")
        finally:
            unregister_controller("_test_dummy_ctrl")


if __name__ == "__main__":
    unittest.main(verbosity=2)
