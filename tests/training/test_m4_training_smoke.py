"""M4 训练与推理层完整单测：网络零初始化、参数体量、双轨检查点、策略控制器与推理 CLI 冒烟。"""

from __future__ import annotations

import importlib.util
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

import microsat_ipac.training as _training  # noqa: F401
from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, ReferencePose, State6DOF
from microsat_ipac.core.protocols import Controller
from microsat_ipac.core.registry import build_controller, list_controllers
from microsat_ipac.dynamics.plant import MicroSatPlant
from microsat_ipac.envs.factory import make_env_from_config
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance
from microsat_ipac.guidance.trajectories import CWEllipseTrajectory
from microsat_ipac.training.agents import AgentConfig, RLAgent, SACAgent, TD3Agent
from microsat_ipac.training.checkpoint import (
    ReleaseMetadata,
    load_release_actor,
    load_train_checkpoint,
    save_release_actor,
    save_train_checkpoint,
)
from microsat_ipac.training.networks import (
    DeterministicActor,
    SquashedGaussianActor,
    TwinQCritic,
)
from microsat_ipac.training.replay_buffer import ReplayBuffer
from microsat_ipac.training.trainer import OffPolicyTrainer, TrainerConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestNetworksAndBuffer(unittest.TestCase):
    """核验轻量 2×256 网络拓扑、Zero-Init、精确参数量与环形回放池。"""

    def test_actor_zero_init_and_parameter_budget(self) -> None:
        torch.manual_seed(42)
        sac_actor = SquashedGaussianActor(obs_dim=18, act_dim=6, hidden_dims=(256, 256))
        td3_actor = DeterministicActor(obs_dim=18, act_dim=6, hidden_dims=(256, 256))
        critic = TwinQCritic(obs_dim=18, act_dim=6, hidden_dims=(256, 256), use_layer_norm=True)

        sac_params = sum(p.numel() for p in sac_actor.parameters())
        td3_params = sum(p.numel() for p in td3_actor.parameters())
        self.assertEqual(sac_params, 73_740)
        self.assertEqual(td3_params, 72_198)

        obs = torch.randn(16, 18)
        det_sac = sac_actor.act_deterministic(obs)
        det_td3 = td3_actor.act_deterministic(obs)
        # Zero-Init 保证第 0 步残差输出接近零（不破坏物理 PD 基线）
        self.assertLess(float(det_sac.abs().max().item()), 0.05)
        self.assertLess(float(det_td3.abs().max().item()), 0.05)

        act, logp = sac_actor.sample(obs)
        self.assertEqual(tuple(act.shape), (16, 6))
        self.assertEqual(tuple(logp.shape), (16, 1))
        self.assertTrue(bool(torch.all(torch.isfinite(logp))))

        q1, q2 = critic(obs, act)
        self.assertEqual(tuple(q1.shape), (16, 1))
        self.assertEqual(tuple(q2.shape), (16, 1))

    def test_replay_buffer_ring_wrap_and_determinism(self) -> None:
        buf = ReplayBuffer(capacity=10, obs_dim=18, act_dim=6)
        for i in range(15):
            buf.add(
                np.full(18, float(i), dtype=np.float32),
                np.zeros(6, dtype=np.float32),
                float(i),
                np.full(18, float(i + 1), dtype=np.float32),
                done=(i == 14),
            )
        self.assertEqual(len(buf), 10)
        b1 = buf.sample(8, np.random.default_rng(123))
        b2 = buf.sample(8, np.random.default_rng(123))
        self.assertTrue(bool(torch.equal(b1.obs, b2.obs)))
        self.assertTrue(bool(torch.equal(b1.rewards, b2.rewards)))


class TestAgentsCheckpointAndSmoke(unittest.TestCase):
    """核验 SAC / TD3 梯度更新、双轨 .pt 安全加载、PolicyController 与 20 步端到端训练。"""

    def test_sac_and_td3_updates_and_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(7)
        cfg = AgentConfig(obs_dim=18, act_dim=6, hidden_dims=(64, 64), critic_layer_norm=True)
        buf = ReplayBuffer(capacity=64, obs_dim=18, act_dim=6)
        rng = np.random.default_rng(7)
        for _ in range(32):
            buf.add(
                rng.normal(size=18).astype(np.float32),
                rng.uniform(-1.0, 1.0, size=6).astype(np.float32),
                float(rng.normal()),
                rng.normal(size=18).astype(np.float32),
                done=False,
            )

        for agent_cls in (SACAgent, TD3Agent):
            agent: RLAgent = agent_cls(cfg, device="cpu")
            self.assertIsInstance(agent, RLAgent)
            for _ in range(3):
                batch = buf.sample(16, rng, device="cpu")
                stats = agent.update(batch)
                for val in stats.values():
                    self.assertTrue(np.isfinite(val))

            meta = ReleaseMetadata(
                algorithm=agent.algorithm,
                obs_dim=18,
                act_dim=6,
                hidden_dims=(64, 64),
                activation="relu",
                actor_layer_norm=False,
                residual_mode=True,
                base_controller="pd",
                alpha_vec6=(0.25, 0.25, 0.25, 0.01, 0.01, 0.01),
            )
            with tempfile.TemporaryDirectory() as tmp:
                rel_path = save_release_actor(
                    Path(tmp) / "actor.pt", agent.actor_state_dict(), meta
                )
                # 推理权重文件极度轻量化（64x64 < 60 KB；256x256 约 295 KB）
                self.assertLess(rel_path.stat().st_size, 120_000)
                loaded_actor, loaded_meta = load_release_actor(rel_path)
                self.assertEqual(loaded_meta.algorithm, agent.algorithm)
                obs_t = torch.randn(1, 18)
                with torch.no_grad():
                    y_loaded = loaded_actor.act_deterministic(obs_t)
                y_orig = agent.select_action(obs_t.squeeze(0).numpy(), deterministic=True)
                np.testing.assert_allclose(y_loaded.squeeze(0).numpy(), y_orig, atol=1e-6)

                # 训练快照断点恢复一致性（同样严格使用 weights_only=True）
                ckpt_path = save_train_checkpoint(
                    Path(tmp) / "ckpt.pt",
                    agent_state=agent.state_dict(),
                    metadata=meta,
                    global_step=123,
                    best_eval_return=45.6,
                    curriculum_state={
                        "stage_index": 1,
                        "episodes_in_stage": 5,
                        "pos_hist": [1.0, 0.9],
                        "pt_hist": [2.0, 1.8],
                        "fov_hist": [0.95, 0.96],
                    },
                )
                ckpt = load_train_checkpoint(ckpt_path)
                self.assertEqual(ckpt["global_step"], 123)
                agent2 = agent_cls(cfg, device="cpu")
                agent2.load_state_dict(ckpt["agent_state"])
                y_restored = agent2.select_action(obs_t.squeeze(0).numpy(), deterministic=True)
                np.testing.assert_allclose(y_restored, y_orig, atol=1e-6)

    def test_direct_mode_15d_policy_and_critic_without_layernorm(self) -> None:
        torch.manual_seed(11)
        cfg = AgentConfig(
            obs_dim=15,
            act_dim=6,
            hidden_dims=(64, 64),
            critic_layer_norm=False,
            zero_init_output=False,
            init_log_std_bias=0.0,
        )
        agent = SACAgent(cfg, device="cpu")
        meta = ReleaseMetadata(
            algorithm="sac",
            obs_dim=15,
            act_dim=6,
            hidden_dims=(64, 64),
            activation="relu",
            actor_layer_norm=False,
            residual_mode=False,
            base_controller=None,
            alpha_vec6=(0.5, 0.5, 0.5, 0.02, 0.02, 0.02),
        )
        with tempfile.TemporaryDirectory() as tmp:
            rel_path = save_release_actor(Path(tmp) / "direct15.pt", agent.actor_state_dict(), meta)
            sat_cfg = MicroSatConfig()
            ctrl = build_controller("rl_policy", sat_cfg, {"checkpoint_path": rel_path})
            self.assertEqual(ctrl.name, "sac_direct")
            ctrl.reset()
            traj = CWEllipseTrajectory(mean_motion=sat_cfg.orbit.mean_motion)
            guidance = CoupledLOSGuidance(traj, orbit=sat_cfg.orbit, use_state_los=True)
            state = guidance.nominal_initial_state(0.0)
            cmd = ctrl.compute(state, guidance.compute_reference(0.0, state), 0.0)
            self.assertLessEqual(float(np.max(np.abs(cmd.force_b))), 0.5 + 1e-12)
            self.assertLessEqual(float(np.max(np.abs(cmd.torque_b))), 0.02 + 1e-12)

    def test_end_to_end_20_step_training_and_policy_controller_inference(self) -> None:
        cfg_path = _REPO_ROOT / "configs" / "algo" / "sac_residual_v2.yaml"
        train_env = make_env_from_config(cfg_path, initial_stage=0, auto_promote_curriculum=True)
        eval_env = make_env_from_config(cfg_path, initial_stage=0, auto_promote_curriculum=False)
        # 缩短单回合步数加速冒烟测试
        train_env._max_steps = 10
        eval_env._max_steps = 10

        agent_cfg = AgentConfig(
            obs_dim=18, act_dim=6, hidden_dims=(256, 256), critic_layer_norm=True
        )
        agent = SACAgent(agent_cfg, device="cpu")
        meta = ReleaseMetadata(
            algorithm="sac",
            obs_dim=18,
            act_dim=6,
            hidden_dims=(256, 256),
            activation="relu",
            actor_layer_norm=False,
            residual_mode=True,
            base_controller="pd",
            alpha_vec6=(0.25, 0.25, 0.25, 0.01, 0.01, 0.01),
        )

        with tempfile.TemporaryDirectory() as tmp:
            trainer = OffPolicyTrainer(
                train_env=train_env,
                eval_env=eval_env,
                agent=agent,
                metadata=meta,
                config=TrainerConfig(
                    total_steps=20,
                    warmup_steps=8,
                    batch_size=8,
                    buffer_size=256,
                    eval_interval_steps=10,
                    eval_episodes=1,
                    seed=42,
                    output_dir=Path(tmp),
                    verbose=False,
                ),
                device="cpu",
            )
            summary = trainer.train()
            self.assertEqual(summary["total_steps"], 20)
            self.assertEqual(summary["best_eval_stage"], 0)
            actor_path = Path(summary["best_actor_path"])
            ckpt_path = Path(summary["checkpoint_path"])
            self.assertTrue(actor_path.is_file())
            self.assertTrue(ckpt_path.is_file())
            # 2x256 发行权重文件大小验证（约 295 KB，严格 < 350 KB）
            self.assertLess(actor_path.stat().st_size, 350_000)

            # 断点续训加载验证
            resumed_step = trainer.load_checkpoint(ckpt_path)
            self.assertEqual(resumed_step, 20)

            # 通过统一控制器注册表加载为标准 Controller 并在真实物理底座跑闭环测速
            self.assertIn("rl_policy", list_controllers())
            sat_cfg = MicroSatConfig()
            ctrl = build_controller("rl_policy", sat_cfg, {"checkpoint_path": actor_path})
            self.assertIsInstance(ctrl, Controller)
            ctrl.reset()

            traj = CWEllipseTrajectory(mean_motion=sat_cfg.orbit.mean_motion)
            guidance = CoupledLOSGuidance(traj, orbit=sat_cfg.orbit, use_state_los=True)
            plant = MicroSatPlant(config=sat_cfg)
            state: State6DOF = guidance.nominal_initial_state(0.0)
            t = 0.0
            t0 = time.perf_counter()
            for _ in range(25):
                ref: ReferencePose = guidance.compute_reference(t, state)
                cmd: ControlCommand = ctrl.compute(state, ref, t)
                self.assertLessEqual(float(np.max(np.abs(cmd.force_b))), 0.5 + 1e-12)
                self.assertLessEqual(float(np.max(np.abs(cmd.torque_b))), 0.02 + 1e-12)
                state, t = plant.step_control(state, cmd, t)
            avg_ms = (time.perf_counter() - t0) / 25.0 * 1000.0
            self.assertLess(avg_ms, 10.0, f"单步推理+物理推进耗时过高: {avg_ms:.2f} ms")

            # 独立推理 CLI 模块端到端冒烟（Dual-ECI + NPZ 导出 + PD 经典基线）
            infer_script = _REPO_ROOT / "scripts" / "infer_policy.py"
            spec = importlib.util.spec_from_file_location("infer_policy_mod", infer_script)
            assert spec is not None and spec.loader is not None
            infer_mod: Any = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(infer_mod)

            npz_out = Path(tmp) / "rl_s4_eci.npz"
            rl_res: dict[str, Any] = infer_mod.run_inference(
                controller="rl_policy",
                checkpoint=actor_path,
                scenario=_REPO_ROOT / "configs" / "scenarios" / "s4_evasive_eci.yaml",
                orbit_model="dual_eci",
                duration_s=10.0,
                device="cpu",
                save_npz=npz_out,
            )
            self.assertEqual(rl_res["orbit_model"], "dual_eci")
            self.assertEqual(rl_res["steps"], 50)
            self.assertTrue(npz_out.is_file())
            for key in (
                "pos_rmse_m",
                "pointing_rmse_deg",
                "fov_retention_rate",
                "delta_v_mps",
                "cpu_ms_mean",
            ):
                self.assertTrue(np.isfinite(float(rl_res[key])), f"指标 {key} 非有限值")
            self.assertGreaterEqual(float(rl_res["fov_retention_rate"]), 0.0)
            self.assertLessEqual(float(rl_res["fov_retention_rate"]), 1.0)
            with np.load(npz_out) as data:
                self.assertEqual(data["r_o"].shape, (50, 3))
                self.assertEqual(data["is_observed"].shape, (50,))

            pd_res: dict[str, Any] = infer_mod.run_inference(
                controller="pd",
                scenario=_REPO_ROOT / "configs" / "scenarios" / "s1_nominal.yaml",
                orbit_model="lvlh",
                duration_s=10.0,
            )
            self.assertEqual(pd_res["controller"], "pd")
            self.assertTrue(np.isfinite(float(pd_res["pos_rmse_m"])))

    def test_cloud_train_script_is_lf_and_nonempty(self) -> None:
        script_path = _REPO_ROOT / "scripts" / "cloud_train.sh"
        raw = script_path.read_bytes()
        self.assertNotIn(b"\r", raw, "scripts/cloud_train.sh 必须使用 LF 换行符")
        text = raw.decode("utf-8")
        self.assertIn("set -euo pipefail", text)
        self.assertIn("sac_residual_v2.yaml", text)
        self.assertIn("td3_residual.yaml", text)
        self.assertIn("sac_direct.yaml", text)


if __name__ == "__main__":
    unittest.main()
