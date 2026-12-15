"""M3 环境层完整契约测试：625× 量纲均衡、FOV 奖惩、三阶段课程、零偏差残差与 DualEciEnv。"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from microsat_ipac.controllers.pd import PDController
from microsat_ipac.core.config import ActuatorLimits, MicroSatConfig, ObservationConfig
from microsat_ipac.core.models import State6DOF, TrackingError
from microsat_ipac.core.protocols import RewardFunction
from microsat_ipac.core.quaternion import axis_angle_to_quat, quat_mul
from microsat_ipac.dynamics.eci_dual import DualEciPlant
from microsat_ipac.dynamics.evasion import CompositeEvasion, NullEvasion, PulsedEvasion
from microsat_ipac.dynamics.plant import MicroSatPlant
from microsat_ipac.envs.curriculum import CurriculumScheduler, default_v2_curriculum
from microsat_ipac.envs.factory import make_env_from_config
from microsat_ipac.envs.microsat_env import MicroSatEnv
from microsat_ipac.envs.randomizer import DomainRandomizer
from microsat_ipac.envs.rewards import CompositeReward
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance
from microsat_ipac.guidance.trajectories import CWEllipseTrajectory

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestRewardAndCurriculum(unittest.TestCase):
    """核验 625× 无量纲能耗均衡、显式 FOV 奖惩及三阶段课程单调自动晋级。"""

    def test_625x_dimensionless_energy_balance_and_fov_shaping(self) -> None:
        limits = ActuatorLimits(force_max_n=0.5, torque_max_nm=0.02)
        obs_cfg = ObservationConfig(fov_half_angle_deg=15.0, range_min_m=20.0, range_max_m=200.0)
        reward_fn = CompositeReward(limits=limits, obs_cfg=obs_cfg)
        self.assertIsInstance(reward_fn, RewardFunction)

        err_in = TrackingError(
            e_r=np.zeros(3),
            e_v=np.zeros(3),
            q_e=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_e=np.zeros(3),
            u_los_b=np.array([1.0, 0.0, 0.0]),
            pointing_err_rad=math.radians(5.0),
        )
        zero6 = np.zeros(6, dtype=np.float64)
        u_full_force = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        u_full_torque = np.array([0.0, 0.0, 0.0, 0.02, 0.0, 0.0], dtype=np.float64)

        _, t_force = reward_fn.compute(err_in, u_full_force, zero6, True, range_m=60.0)
        _, t_torque = reward_fn.compute(err_in, u_full_torque, zero6, True, range_m=60.0)
        # 满量程单轴推力与满量程单轴力矩必须产生完全一致的能耗惩罚（消除 625× 失衡）
        self.assertAlmostEqual(t_force["r_energy"], t_torque["r_energy"], places=12)
        self.assertGreater(t_force["r_fov"], 0.0)

        # 阶段 0 无约束关闭 FOV 塑形项
        _, t_stage0 = reward_fn.compute(
            err_in, zero6, zero6, True, range_m=60.0, fov_shaping_scale=0.0
        )
        self.assertEqual(t_stage0["r_fov"], 0.0)

        # 超出 15° 视场或超出 [20, 200] m 距离带时必须触发负惩罚
        err_out = TrackingError(
            e_r=np.zeros(3),
            e_v=np.zeros(3),
            q_e=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_e=np.zeros(3),
            u_los_b=np.array([0.8, 0.6, 0.0]),
            pointing_err_rad=math.radians(30.0),
        )
        _, t_out = reward_fn.compute(err_out, zero6, zero6, True, range_m=240.0)
        self.assertLess(t_out["r_fov"], -1.5)

    def test_curriculum_three_stage_promotion_and_checkpoint_roundtrip(self) -> None:
        stages = default_v2_curriculum()
        self.assertEqual(len(stages), 3)
        self.assertFalse(stages[0].enable_saturation)
        self.assertEqual(stages[0].evasion_mode, "none")
        self.assertTrue(stages[1].enable_saturation)
        self.assertEqual(stages[1].evasion_mode, "pulsed")
        self.assertEqual(stages[2].evasion_mode, "reactive_mixed")

        sched = CurriculumScheduler(stages, initial_stage=0, window_size=5)
        # 未达 min_episodes 或指标不达标时不晋级
        for _ in range(stages[0].min_episodes - 1):
            self.assertFalse(
                sched.record_episode(pos_rmse_m=0.5, pointing_rmse_deg=1.0, fov_retention=0.98)
            )
        self.assertEqual(sched.stage_index, 0)
        # 达标后晋级至阶段 1
        self.assertTrue(
            sched.record_episode(pos_rmse_m=0.5, pointing_rmse_deg=1.0, fov_retention=0.98)
        )
        self.assertEqual(sched.stage_index, 1)

        # 序列化恢复一致性
        saved = sched.state_dict()
        restored = CurriculumScheduler(stages)
        restored.load_state_dict(saved)
        self.assertEqual(restored.stage_index, 1)

        # 阶段 1 达标晋级至阶段 2，末阶段不再晋级
        for _ in range(stages[1].min_episodes - 1):
            restored.record_episode(pos_rmse_m=1.0, pointing_rmse_deg=1.5, fov_retention=0.95)
        self.assertTrue(
            restored.record_episode(pos_rmse_m=1.0, pointing_rmse_deg=1.5, fov_retention=0.95)
        )
        self.assertTrue(restored.is_final_stage)
        self.assertFalse(
            restored.record_episode(pos_rmse_m=0.1, pointing_rmse_deg=0.1, fov_retention=1.0)
        )


class TestDomainRandomizerAndEnv(unittest.TestCase):
    """核验域随机化采样、残差零动作逐比特对齐 PD、直驱模式与双阶段轨道环境。"""

    def test_domain_randomizer_matches_curriculum_stages(self) -> None:
        cfg = MicroSatConfig()
        traj = CWEllipseTrajectory(mean_motion=cfg.orbit.mean_motion)
        guidance = CoupledLOSGuidance(traj, orbit=cfg.orbit, use_state_los=True)
        rand = DomainRandomizer(cfg)
        stages = default_v2_curriculum()
        rng = np.random.default_rng(2026)

        s0 = rand.sample(guidance, stages[0], rng)
        self.assertGreater(s0.sat_cfg.actuators.force_max_n, cfg.actuators.force_max_n)
        self.assertIsInstance(s0.evasion, NullEvasion)

        s1 = rand.sample(guidance, stages[1], rng)
        self.assertAlmostEqual(s1.sat_cfg.actuators.force_max_n, 0.5, places=12)
        self.assertIsInstance(s1.evasion, PulsedEvasion)

        s2 = rand.sample(guidance, stages[2], rng)
        self.assertAlmostEqual(s2.sat_cfg.actuators.force_max_n, 0.5, places=12)
        self.assertTrue(0.85 * 16.0 <= s2.sat_cfg.mass_kg <= 1.15 * 16.0)
        self.assertIsInstance(s2.evasion, CompositeEvasion)

    def test_residual_zero_action_matches_standalone_pd_bit_exact(self) -> None:
        cfg = MicroSatConfig()
        traj = CWEllipseTrajectory(mean_motion=cfg.orbit.mean_motion)
        guidance = CoupledLOSGuidance(traj, orbit=cfg.orbit, use_state_los=True)
        nom = guidance.nominal_initial_state(0.0)
        init_state = State6DOF(
            r_o=nom.r_o + np.array([4.0, -3.0, 2.0]),
            v_o=nom.v_o + np.array([0.02, -0.01, 0.01]),
            q_ob=quat_mul(nom.q_ob, axis_angle_to_quat([0.0, 0.6, 0.8], math.radians(20.0))),
            omega_b=nom.omega_b + np.array([0.01, -0.01, 0.005]),
        )

        # 独立 PD 闭环
        pd_ctrl = PDController(cfg)
        pd_plant = MicroSatPlant(config=cfg)
        s_pd = init_state
        t_pd = 0.0
        for _ in range(50):
            ref = guidance.compute_reference(t_pd, s_pd)
            cmd = pd_ctrl.compute(s_pd, ref, t_pd)
            s_pd, t_pd = pd_plant.step_control(s_pd, cmd, t_pd)

        # 残差环境输入零动作（Δu_NN = 0）
        env = MicroSatEnv(
            nominal_cfg=cfg,
            plant=MicroSatPlant(config=cfg),
            guidance=guidance,
            reward_fn=CompositeReward(limits=cfg.actuators),
            base_controller=PDController(cfg),
            residual_mode=True,
            obs_dim=18,
            max_steps=50,
        )
        obs, _ = env.reset(seed=7, options={"initial_state": init_state})
        self.assertEqual(obs.shape, (18,))
        self.assertEqual(obs.dtype, np.float32)

        zero_act = np.zeros(6, dtype=np.float32)
        truncated = False
        info: dict[str, object] = {}
        for _ in range(50):
            obs, reward, terminated, truncated, info = env.step(zero_act)
            self.assertFalse(terminated)
            self.assertTrue(math.isfinite(reward))
            self.assertTrue(env.observation_space.contains(obs))

        self.assertTrue(truncated)
        self.assertIn("episode_fov_retention", info)
        np.testing.assert_allclose(env.current_state.r_o, s_pd.r_o, atol=1e-12)
        np.testing.assert_allclose(env.current_state.v_o, s_pd.v_o, atol=1e-12)
        np.testing.assert_allclose(env.current_state.q_ob, s_pd.q_ob, atol=1e-12)
        np.testing.assert_allclose(env.current_state.omega_b, s_pd.omega_b, atol=1e-12)

    def test_factory_builds_direct_15d_and_v2_dual_eci_18d_envs(self) -> None:
        # 1) 15 维直驱消融配置
        env_direct = make_env_from_config(
            _REPO_ROOT / "configs" / "algo" / "sac_direct.yaml",
            initial_stage=1,
        )
        obs_d, _ = env_direct.reset(seed=42)
        self.assertEqual(obs_d.shape, (15,))
        obs_d2, rew_d, term_d, trunc_d, info_d = env_direct.step(
            np.array([0.2, -0.1, 0.0, 0.1, 0.0, -0.1], dtype=np.float32)
        )
        self.assertEqual(obs_d2.shape, (15,))
        self.assertTrue(math.isfinite(rew_d))
        self.assertFalse(term_d or trunc_d)
        self.assertIn("in_fov", info_d)

        # 2) v2 18 维残差 SAC + DualEciPlant 真实轨道 + 阶段 2 全约束主动规避
        env_eci = make_env_from_config(
            _REPO_ROOT / "configs" / "algo" / "sac_residual_v2.yaml",
            orbit_model="dual_eci",
            initial_stage=2,
        )
        self.assertIsInstance(env_eci.plant, DualEciPlant)
        obs_e1, info_e0 = env_eci.reset(seed=101)
        self.assertEqual(obs_e1.shape, (18,))
        self.assertEqual(info_e0["curriculum_stage"], 2)
        for _ in range(15):
            obs_e1, rew_e, term_e, _, _ = env_eci.step(np.zeros(6, dtype=np.float32))
            self.assertEqual(obs_e1.shape, (18,))
            self.assertTrue(math.isfinite(rew_e))
            self.assertFalse(term_e)

        # 同种子确定性复现核验
        obs_rep, _ = env_eci.reset(seed=101)
        obs_e_again, _, _, _, _ = env_eci.step(np.zeros(6, dtype=np.float32))
        env_eci2 = make_env_from_config(
            _REPO_ROOT / "configs" / "algo" / "sac_residual_v2.yaml",
            orbit_model="dual_eci",
            initial_stage=2,
        )
        obs_rep2, _ = env_eci2.reset(seed=101)
        obs_e_again2, _, _, _, _ = env_eci2.step(np.zeros(6, dtype=np.float32))
        np.testing.assert_array_equal(obs_rep, obs_rep2)
        np.testing.assert_array_equal(obs_e_again, obs_e_again2)


if __name__ == "__main__":
    unittest.main()
