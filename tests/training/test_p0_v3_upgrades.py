"""P0 三件套与 v3 Stage 4/5 训练升级专项测试（CA-KF / 双头解耦 / CAPS / 频率对齐 / 兼容回归）。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scripts.train_rl import build_training_stack

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import ControlCommand, State6DOF
from microsat_ipac.core.normalizer import (
    KalmanAccelEstimator,
    SlidingWindowAccelEstimator,
    build_accel_estimator,
    effective_alpha,
)
from microsat_ipac.dynamics.eci_dual import DualEciPlant
from microsat_ipac.envs.factory import make_env_from_config
from microsat_ipac.envs.rewards import CompositeReward, RewardWeights
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance
from microsat_ipac.training.agents import AgentConfig, SACAgent
from microsat_ipac.training.checkpoint import (
    ReleaseMetadata,
    load_release_actor,
    save_release_actor,
)
from microsat_ipac.training.networks import DecoupledSquashedGaussianActor
from microsat_ipac.training.policy_controller import PolicyController
from microsat_ipac.training.replay_buffer import ReplayBuffer


def test_kalman_accel_estimator_noise_suppression_and_step_tracking() -> None:
    """P0-1：S6 级量测噪声下 CA-KF 噪声标准差降幅 > 70%，且能快速跟踪突发规避阶跃。"""
    sat_cfg = MicroSatConfig()
    ema = SlidingWindowAccelEstimator(sat_cfg, alpha_ema=0.35)
    kf = KalmanAccelEstimator(sat_cfg)

    rng = np.random.default_rng(1234)
    dt = sat_cfg.timing.dt_ctrl
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w_zero = np.zeros(3, dtype=np.float64)

    # 阶段 1：60 s 零规避纯 S6 噪声（pos=0.05m, vel=0.005m/s）
    r_true = np.array([0.0, 50.0, 0.0], dtype=np.float64)
    v_true = np.zeros(3, dtype=np.float64)
    ema_hist: list[np.ndarray[tuple[int], np.dtype[np.float64]]] = []
    kf_hist: list[np.ndarray[tuple[int], np.dtype[np.float64]]] = []
    n = sat_cfg.orbit.mean_motion
    for k in range(300):
        t = k * dt
        a_cw = np.array(
            [
                3.0 * n * n * r_true[0] + 2.0 * n * v_true[1],
                -2.0 * n * v_true[0],
                -n * n * r_true[2],
            ]
        )
        r_meas = r_true + rng.normal(0.0, 0.05, size=3)
        v_meas = v_true + rng.normal(0.0, 0.005, size=3)
        st = State6DOF(r_o=r_meas, v_o=v_meas, q_ob=q_id, omega_b=w_zero)
        e_est = ema.update(t, st, applied_cmd=ControlCommand.zero())
        k_est = kf.update(t, st, applied_cmd=ControlCommand.zero())
        if k >= 50:
            ema_hist.append(e_est)
            kf_hist.append(k_est)
        r_true = r_true + v_true * dt + 0.5 * a_cw * dt * dt
        v_true = v_true + a_cw * dt

    ema_std = float(np.std(np.asarray(ema_hist)))
    kf_std = float(np.std(np.asarray(kf_hist)))
    assert kf_std < 0.30 * ema_std, f"CA-KF 降噪不足: kf_std={kf_std:.5f}, ema_std={ema_std:.5f}"

    # 阶段 2：在 t=60 s 突然注入 0.015 m/s^2 目标星 Y 轴规避阶跃，检验 4 s 内跟踪到位
    a_evade = np.array([0.0, 0.015, 0.0], dtype=np.float64)
    for k in range(300, 340):
        t = k * dt
        a_cw = np.array(
            [
                3.0 * n * n * r_true[0] + 2.0 * n * v_true[1],
                -2.0 * n * v_true[0],
                -n * n * r_true[2],
            ]
        )
        a_rel = a_cw - a_evade
        r_true = r_true + v_true * dt + 0.5 * a_rel * dt * dt
        v_true = v_true + a_rel * dt
        st = State6DOF(r_o=r_true, v_o=v_true, q_ob=q_id, omega_b=w_zero)
        kf.update(t, st, applied_cmd=ControlCommand.zero())

    assert abs(float(kf.estimate[1]) - 0.015) < 0.0035
    assert isinstance(build_accel_estimator("ca_kf", sat_cfg), KalmanAccelEstimator)
    assert isinstance(build_accel_estimator("ema_diff", sat_cfg), SlidingWindowAccelEstimator)


def test_decoupled_actor_zero_cross_axis_leakage_and_lightweight(tmp_path: Path) -> None:
    """P0-3：双头解耦 Actor 姿态支路对平动位置/机动估计扰动严格零泄漏，且参数量 < 40K。"""
    actor = DecoupledSquashedGaussianActor(
        obs_dim=18, act_dim=6, hidden_dims=(128, 128), zero_init_output=False
    )
    actor.eval()
    n_params = sum(p.numel() for p in actor.parameters())
    assert n_params < 40_000

    base_obs = torch.zeros((4, 18), dtype=torch.float32)
    base_obs[:, 6:15] = torch.tensor(
        [0.05, -0.02, 0.01, 0.1, -0.05, 0.02, 0.99, 0.1, -0.05], dtype=torch.float32
    )
    perturbed = base_obs.clone()
    perturbed[:, 0:6] = torch.tensor([4.2, -3.8, 2.5, 1.9, -2.1, 0.8], dtype=torch.float32)
    perturbed[:, 15:18] = torch.tensor([0.9, -0.85, 0.75], dtype=torch.float32)

    with torch.no_grad():
        act0 = actor.act_deterministic(base_obs)
        act1 = actor.act_deterministic(perturbed)

    # 姿态残差通道 [3:6] 对平动位置/速度与 a_hat_t 扰动保持精确数学零泄漏
    assert torch.allclose(act0[:, 3:6], act1[:, 3:6], atol=0.0)
    # 轨道残差通道 [0:3] 正常响应平动与机动估计变化
    assert float((act0[:, 0:3] - act1[:, 0:3]).abs().max().item()) > 1e-4

    meta = ReleaseMetadata(
        algorithm="sac",
        obs_dim=18,
        act_dim=6,
        hidden_dims=(128, 128),
        activation="relu",
        actor_layer_norm=False,
        residual_mode=True,
        base_controller="pd",
        alpha_vec6=(0.25, 0.25, 0.25, 0.016, 0.016, 0.016),
        actor_arch="decoupled",
        estimator_type="ca_kf",
        action_repeat=5,
        att_alpha_min_nm=0.004,
        att_alpha_gate_deg=10.0,
    )
    ckpt_path = save_release_actor(tmp_path / "decoupled_v3.pt", actor.state_dict(), meta)
    assert ckpt_path.stat().st_size < 180_000
    reloaded, meta_back = load_release_actor(ckpt_path)
    assert isinstance(reloaded, DecoupledSquashedGaussianActor)
    assert meta_back.actor_arch == "decoupled"
    assert meta_back.estimator_type == "ca_kf"
    assert meta_back.action_repeat == 5
    assert meta_back.att_alpha_min_nm == pytest.approx(0.004)
    with torch.no_grad():
        assert torch.allclose(reloaded.act_deterministic(base_obs), act0, atol=1e-6)


def test_effective_alpha_gating_and_precision_pointing_reward() -> None:
    """P0-3：误差门控姿态权威与精细指向/视场裕度奖励单调性检验。"""
    alpha_max = np.array([0.25, 0.25, 0.25, 0.016, 0.016, 0.016], dtype=np.float64)
    a_zero = effective_alpha(alpha_max, 0.0, att_alpha_min_nm=0.004, att_alpha_gate_deg=10.0)
    a_mid = effective_alpha(
        alpha_max, math.radians(10.0), att_alpha_min_nm=0.004, att_alpha_gate_deg=10.0
    )
    a_large = effective_alpha(
        alpha_max, math.radians(60.0), att_alpha_min_nm=0.004, att_alpha_gate_deg=10.0
    )
    assert np.allclose(a_zero[:3], 0.25)
    assert np.allclose(a_zero[3:6], 0.004, atol=1e-9)
    assert 0.012 < float(a_mid[3]) < 0.014
    assert float(a_large[3]) > 0.0159

    rew = CompositeReward(
        weights=RewardWeights(w_theta_fine=0.8, k_theta_fine=18.0, fov_margin_shaping=True)
    )
    from microsat_ipac.core.models import TrackingError

    def _err_with_theta(deg: float) -> TrackingError:
        rad = math.radians(deg)
        return TrackingError(
            e_r=np.zeros(3),
            e_v=np.zeros(3),
            q_e=np.array([math.cos(0.5 * rad), 0.0, 0.0, math.sin(0.5 * rad)]),
            omega_e=np.zeros(3),
            u_los_b=np.array([math.cos(rad), math.sin(rad), 0.0]),
            pointing_err_rad=rad,
        )

    r0, _ = rew.compute(_err_with_theta(0.0), np.zeros(6), np.zeros(6), True, range_m=50.0)
    r5, _ = rew.compute(_err_with_theta(5.0), np.zeros(6), np.zeros(6), True, range_m=50.0)
    assert r0 - r5 > 0.85, "0° 与 5° 间必须存在显著陡峭指向梯度以消除 15° 锥内躺平区"


def test_sac_caps_and_attitude_manifold_anchoring() -> None:
    """P0-2：CAPS 平滑正则与姿态零流形锚定更新有限且无数值异常。"""
    cfg = AgentConfig(
        obs_dim=18,
        act_dim=6,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 128),
        actor_arch="decoupled",
        eq_anchor_weight=2.0,
        att_manifold_anchor_weight=1.5,
        caps_lambda_t=0.8,
        caps_lambda_s=0.3,
        caps_noise_std=0.03,
        alpha_max=0.02,
    )
    agent = SACAgent(cfg, device="cpu")
    buf = ReplayBuffer(capacity=128, obs_dim=18, act_dim=6)
    rng = np.random.default_rng(7)
    for _ in range(64):
        obs = rng.normal(0.0, 0.5, size=18).astype(np.float32)
        nxt = obs + rng.normal(0.0, 0.05, size=18).astype(np.float32)
        act = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
        buf.add(obs, act, 0.1, nxt, False)

    batch = buf.sample(32, rng, device="cpu")
    stats = agent.update(batch, update_actor=True)
    assert math.isfinite(stats["actor_loss"])
    assert math.isfinite(stats["caps_loss"]) and stats["caps_loss"] >= 0.0
    assert agent.alpha <= 0.02 + 1e-6
    agent.set_actor_lr(5.0e-5)
    assert agent.actor_opt.param_groups[0]["lr"] == pytest.approx(5.0e-5)


def test_train_eval_zoh_frequency_alignment_and_orbit_cli_inheritance(tmp_path: Path) -> None:
    """P0-2/CLI：校验 PolicyController 与 MicroSatEnv ZOH 一致及 YAML orbit_model 继承。"""
    trainer = build_training_stack(
        "configs/algo/sac_residual_v3_stage45_eci.yaml",
        device="cpu",
        seed=42,
        orbit_model=None,
        total_steps=20,
        warmup_steps=5,
        eval_interval_steps=20,
        eval_episodes=1,
        output_dir=tmp_path / "v3_eci_smoke",
    )
    assert isinstance(trainer._train_env.plant, DualEciPlant)
    assert trainer._metadata.actor_arch == "decoupled"
    assert trainer._metadata.estimator_type == "ca_kf"
    assert trainer._metadata.action_repeat == 5
    assert trainer._metadata.att_alpha_min_nm == pytest.approx(0.004)

    # 校验训练环境与 PolicyController 25 步（5 次 1 Hz 决策）步步指令严格一致
    env = make_env_from_config(
        "configs/algo/sac_residual_v3.yaml",
        orbit_model="lvlh",
        enable_curriculum=False,
        enable_randomizer=False,
    )
    sat_cfg = env.plant.config
    actor = DecoupledSquashedGaussianActor(
        obs_dim=18, act_dim=6, hidden_dims=(128, 128), zero_init_output=False
    )
    actor.eval()
    meta = trainer._metadata
    ctrl = PolicyController(sat_cfg, actor=actor, metadata=meta)
    guidance = CoupledLOSGuidance.from_config(sat_cfg, {"use_state_los": True})
    init_state = guidance.nominal_initial_state()
    init_state = State6DOF(
        r_o=init_state.r_o + np.array([3.0, -2.0, 1.5]),
        v_o=init_state.v_o,
        q_ob=init_state.q_ob,
        omega_b=init_state.omega_b,
    )

    obs, _ = env.reset(seed=42, options={"initial_state": init_state})
    ctrl.reset()
    plant_eval = env.plant
    st_eval = init_state
    dt = sat_cfg.timing.dt_ctrl
    for decision_k in range(5):
        with torch.no_grad():
            act = (
                actor.act_deterministic(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                .squeeze(0)
                .numpy()
            )
        obs, _, _, _, _ = env.step(act)
        for sub in range(5):
            t_cur = (decision_k * 5 + sub) * dt
            ref = guidance.compute_reference(t_cur, st_eval)
            cmd_eval = ctrl.compute(st_eval, ref, t_cur)
            st_eval, _ = plant_eval.step_control(st_eval, cmd_eval, t_cur)

    assert np.allclose(env.current_state.r_o, st_eval.r_o, atol=1e-6)
    assert np.allclose(env.current_state.q_ob, st_eval.q_ob, atol=1e-6)


def test_legacy_release_checkpoints_backward_compatible() -> None:
    """回归保护：现有 checkpoints/release/*.pt 均可安全加载并保持旧默认行为。"""
    release_dir = Path("checkpoints/release")
    if not release_dir.is_dir():
        pytest.skip("checkpoints/release 目录不存在")
    pts = sorted(release_dir.glob("*.pt"))
    assert len(pts) >= 1
    for pt in pts:
        actor, meta = load_release_actor(pt, device="cpu")
        assert meta.actor_arch == "coupled"
        assert meta.estimator_type == "ema_diff"
        assert meta.action_repeat == 1
        assert meta.att_alpha_min_nm is None
        with torch.no_grad():
            out = actor.act_deterministic(torch.zeros((1, meta.obs_dim), dtype=torch.float32))
        assert out.shape == (1, 6)
