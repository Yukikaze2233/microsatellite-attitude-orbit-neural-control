"""v2 增量底座物理与接口单测：18 维滑窗估计、光学视场配置、多模式目标规避与 DualEciPlant。"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from microsat_ipac.core.config import MicroSatConfig, NormalizerConfig, ObservationConfig
from microsat_ipac.core.config_loader import ConfigValidationError, load_config
from microsat_ipac.core.models import ControlCommand, ReferencePose, State6DOF
from microsat_ipac.core.normalizer import SlidingWindowAccelEstimator, StateNormalizer
from microsat_ipac.core.protocols import DisturbanceModel, EvasionPolicy, Plant
from microsat_ipac.dynamics.eci_dual import DualEciPlant, circular_orbit_eci_state
from microsat_ipac.dynamics.evasion import (
    CompositeEvasion,
    EvasionDisturbance,
    NullEvasion,
    PulsedEvasion,
    PulseWindow,
    RuleBasedReactiveEvasion,
    WeavingEvasion,
)
from microsat_ipac.dynamics.plant import MicroSatPlant
from microsat_ipac.guidance.trajectories import CWEllipseTrajectory


class TestObservationAndEstimator(unittest.TestCase):
    """核验光学视场约束配置、无作弊目标机动估计器与 18 维归一化器。"""

    def test_observation_config_boundaries(self) -> None:
        obs_cfg = ObservationConfig(fov_half_angle_deg=15.0, range_min_m=20.0, range_max_m=200.0)
        self.assertTrue(obs_cfg.is_in_fov(math.radians(14.9)))
        self.assertFalse(obs_cfg.is_in_fov(math.radians(15.1)))
        self.assertTrue(obs_cfg.is_in_range(100.0))
        self.assertFalse(obs_cfg.is_in_range(19.9))
        self.assertFalse(obs_cfg.is_in_range(200.1))
        self.assertTrue(obs_cfg.is_observed(math.radians(10.0), 80.0))
        self.assertFalse(obs_cfg.is_observed(math.radians(20.0), 80.0))
        with self.assertRaises(ConfigValidationError):
            ObservationConfig(fov_half_angle_deg=180.0)
        with self.assertRaises(ConfigValidationError):
            ObservationConfig(range_min_m=150.0, range_max_m=100.0)

    def test_sliding_window_estimator_recovers_unknown_target_maneuver(self) -> None:
        cfg = MicroSatConfig()
        true_a_t = np.array([0.006, -0.010, 0.004], dtype=np.float64)
        evasion = PulsedEvasion(
            windows=(PulseWindow(start_s=0.0, duration_s=30.0, accel_o=true_a_t),),
            max_accel_mps2=0.018,
        )
        plant = MicroSatPlant(config=cfg, disturbance=EvasionDisturbance(evasion))
        estimator = SlidingWindowAccelEstimator(cfg, alpha_ema=0.4, max_accel_mps2=0.05)

        state = State6DOF(
            r_o=np.array([50.0, 0.0, 0.0]),
            v_o=np.array([0.0, -2.0 * cfg.orbit.mean_motion * 50.0, 0.0]),
            q_ob=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_b=np.array([0.0, 0.0, cfg.orbit.mean_motion]),
        )
        cmd = ControlCommand(
            force_b=np.array([0.12, -0.08, 0.05]),
            torque_b=np.zeros(3, dtype=np.float64),
        )
        t = 0.0
        estimator.update(t, state, applied_cmd=None)
        for _ in range(30):  # 6.0 s（30 个 0.2 s 控制步）
            state, t = plant.step_control(state, cmd, t)
            est = estimator.update(t, state, applied_cmd=cmd)

        np.testing.assert_allclose(est, true_a_t, atol=5e-4)

        # 验证 18 维归一化前缀与 15 维严格一致且追加 a_hat_t / A0
        norm_cfg = NormalizerConfig(a0_mps2=0.02)
        normalizer = StateNormalizer(norm_cfg)
        ref = ReferencePose(
            r_d=state.r_o,
            v_d=state.v_o,
            a_d=np.zeros(3),
            q_d=state.q_ob,
            omega_d=state.omega_b,
            alpha_d=np.zeros(3),
        )
        obs15 = normalizer.transform(state, ref)
        obs18 = normalizer.transform_18(state, ref, a_hat_t=est)
        self.assertEqual(obs18.shape, (18,))
        self.assertEqual(obs18.dtype, np.float32)
        np.testing.assert_array_equal(obs18[:15], obs15)
        np.testing.assert_allclose(obs18[15:18], (est / 0.02).astype(np.float32), atol=1e-6)


class TestModularEvasionPolicies(unittest.TestCase):
    """核验多模式目标规避策略的协议合规性、幅值包络与可组合性。"""

    def test_evasion_policies_and_envelope_limits(self) -> None:
        cfg = MicroSatConfig()
        state = State6DOF(
            r_o=np.array([60.0, -30.0, 10.0]),
            v_o=np.array([0.0, 0.0, 0.0]),
            q_ob=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_b=np.zeros(3),
        )
        rng = np.random.default_rng(7)
        policies: list[EvasionPolicy] = [
            NullEvasion(),
            PulsedEvasion((PulseWindow(0.0, 100.0, np.array([0.02, 0.02, 0.02])),), 0.018),
            WeavingEvasion(randomize_phase=True, max_accel_mps2=0.018),
            RuleBasedReactiveEvasion(accel_min_mps2=0.005, accel_max_mps2=0.015),
        ]
        for policy in policies:
            self.assertIsInstance(policy, EvasionPolicy)
            policy.reset(rng)
            acc = policy.accel_o(20.0, state, cfg)
            self.assertEqual(acc.shape, (3,))
            self.assertLessEqual(float(np.linalg.norm(acc)), 0.018 + 1e-12)

        # 规则反应式在触发距离内必须产生非零规避，且包含远离追踪星分量
        reactive = policies[3]
        a_react = reactive.accel_o(10.0, state, cfg)
        self.assertGreaterEqual(float(np.linalg.norm(a_react)), 0.005 - 1e-12)
        self.assertGreater(float(np.dot(a_react, -state.r_o)), 0.0)

        # 组合器 + DisturbanceModel 适配器
        comp = CompositeEvasion((policies[1], policies[2], reactive), max_accel_mps2=0.018)
        dist = EvasionDisturbance(comp)
        self.assertIsInstance(dist, DisturbanceModel)
        out = dist.evaluate(20.0, state, cfg, ControlCommand.zero())
        self.assertLessEqual(float(np.linalg.norm(out.force_accel_o)), 0.018 + 1e-12)
        np.testing.assert_array_equal(out.torque_b, np.zeros(3))


class TestDualEciPlant(unittest.TestCase):
    """核验先简后真第二阶段 DualEciPlant 与虚拟 LVLH 交叉一致性及真实轨规避演化。"""

    def test_dual_eci_matches_lvlh_plant_on_unperturbed_ellipse(self) -> None:
        cfg = MicroSatConfig()
        traj = CWEllipseTrajectory(
            mean_motion=cfg.orbit.mean_motion, semi_minor_m=50.0, semi_major_m=100.0
        )
        sample0 = traj.evaluate(0.0)
        init_state = State6DOF(
            r_o=sample0.r_d,
            v_o=sample0.v_d,
            q_ob=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_b=np.array([0.0, 0.0, cfg.orbit.mean_motion]),
        )

        lvlh_plant = MicroSatPlant(config=cfg)
        eci_plant = DualEciPlant(config=cfg, enable_j2=False)
        self.assertIsInstance(eci_plant, Plant)
        eci_plant.reset_orbit(init_state, t0=0.0)

        s_lvlh = init_state
        s_eci = init_state
        t_l = 0.0
        t_e = 0.0
        zero_cmd = ControlCommand.zero()
        for _ in range(300):  # 60 s（300 个 0.2 s 控制周期）
            s_lvlh, t_l = lvlh_plant.step_control(s_lvlh, zero_cmd, t_l)
            s_eci, t_e = eci_plant.step_control(s_eci, zero_cmd, t_e)

        self.assertAlmostEqual(t_l, t_e, places=12)
        pos_diff = float(np.linalg.norm(s_eci.r_o - s_lvlh.r_o))
        vel_diff = float(np.linalg.norm(s_eci.v_o - s_lvlh.v_o))
        self.assertLess(pos_diff, 1e-4, f"DualEciPlant 位置偏离 {pos_diff:.3e} m")
        self.assertLess(vel_diff, 1e-6, f"DualEciPlant 速度偏离 {vel_diff:.3e} m/s")
        self.assertAlmostEqual(float(np.linalg.norm(s_eci.q_ob)), 1.0, places=12)

    def test_dual_eci_target_evasion_and_hard_saturation(self) -> None:
        cfg = MicroSatConfig()
        evasion = RuleBasedReactiveEvasion(accel_min_mps2=0.008, accel_max_mps2=0.015)
        plant = DualEciPlant(config=cfg, evasion=evasion, enable_j2=True)
        init_state = State6DOF(
            r_o=np.array([50.0, 0.0, 0.0]),
            v_o=np.zeros(3),
            q_ob=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_b=np.array([0.0, 0.0, cfg.orbit.mean_motion]),
        )
        r_t0, v_t0 = circular_orbit_eci_state(cfg.orbit, 0.0)
        plant.reset_orbit(init_state, t0=0.0, target_eci_init=(r_t0, v_t0))

        # 施加超限指令，验证入口硬饱和裁剪与目标星真实轨道发生偏移
        over_cmd = ControlCommand(
            force_b=np.array([5.0, -3.0, 2.0]),
            torque_b=np.array([0.5, -0.5, 0.5]),
        )
        state = init_state
        t = 0.0
        for _ in range(50):  # 10 s
            state, t = plant.step_control(state, over_cmd, t)

        assert plant.last_applied_command is not None
        self.assertTrue(plant.last_applied_command.force_saturated)
        self.assertTrue(plant.last_applied_command.torque_saturated)
        self.assertLessEqual(float(np.max(np.abs(plant.last_applied_command.force_b))), 0.5 + 1e-12)
        self.assertLessEqual(
            float(np.max(np.abs(plant.last_applied_command.torque_b))), 0.02 + 1e-12
        )
        assert plant.target_eci is not None
        r_t_ref, _ = circular_orbit_eci_state(cfg.orbit, t)
        # 在 J2 + 主动规避下，目标星真实 ECI 位置应显著偏离标称无扰圆轨道
        self.assertGreater(float(np.linalg.norm(plant.target_eci[0] - r_t_ref)), 0.1)

    def test_s4_evasive_eci_yaml_loads_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        cfg_dict = load_config(repo_root / "configs" / "scenarios" / "s4_evasive_eci.yaml")
        self.assertEqual(cfg_dict["scenario"]["orbit_model"], "dual_eci")
        self.assertEqual(cfg_dict["observation"]["fov_half_angle_deg"], 15.0)
        self.assertEqual(cfg_dict["normalizer"]["a0_mps2"], 0.02)


if __name__ == "__main__":
    unittest.main()
