"""云端 GPU / 本地冒烟统一离线强化学习训练入口脚本（支持 SAC / TD3 与残差 / 直驱配置）。

示例用法：
    python scripts/train_rl.py --config configs/algo/sac_residual_v2.yaml --device auto --seed 42
    python scripts/train_rl.py --config configs/algo/td3_residual.yaml --total-steps 500000
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from microsat_ipac.core.config import NormalizerConfig
from microsat_ipac.core.config_loader import load_config
from microsat_ipac.core.experiment import ExperimentRun, generate_run_id
from microsat_ipac.envs.factory import make_env_from_config
from microsat_ipac.training.agents import AgentConfig, RLAgent, SACAgent, TD3Agent
from microsat_ipac.training.checkpoint import ReleaseMetadata
from microsat_ipac.training.trainer import OffPolicyTrainer, TrainerConfig


def _resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def build_training_stack(
    config_path: str | Path,
    *,
    device: str = "auto",
    seed: int = 42,
    orbit_model: str | None = None,
    total_steps: int | None = None,
    warmup_steps: int | None = None,
    resume_warmup_steps: int | None = None,
    actor_warmup_steps: int | None = None,
    stage_critic_warmup_steps: int | None = None,
    reward_baseline: float | None = None,
    reward_scale: float | None = None,
    batch_size: int | None = None,
    buffer_size: int | None = None,
    eval_interval_steps: int | None = None,
    eval_episodes: int = 3,
    update_every: int | None = None,
    updates_per_step: int | None = None,
    actor_lr: float | None = None,
    initial_stage: int = 0,
    reset_curriculum: bool = False,
    resume_from: str | Path | None = None,
    output_dir: str | Path = "results/train_run",
) -> OffPolicyTrainer:
    """按 YAML 配置装配完整训练栈（供 CLI 与集成测试共用，零重复代码）。"""
    cfg_dict: dict[str, Any] = load_config(config_path)
    algo_sec: dict[str, Any] = cfg_dict.get("algo", {})
    train_sec: dict[str, Any] = algo_sec.get("train", {})
    if actor_lr is not None:
        train_sec["actor_lr"] = float(actor_lr)
    norm_cfg = NormalizerConfig.from_mapping(cfg_dict.get("normalizer", {}))

    train_env = make_env_from_config(
        cfg_dict,
        orbit_model=orbit_model,
        initial_stage=initial_stage,
        auto_promote_curriculum=True,
    )
    eval_env = make_env_from_config(
        cfg_dict,
        orbit_model=orbit_model,
        initial_stage=initial_stage,
        auto_promote_curriculum=False,
    )

    agent_cfg = AgentConfig.from_algo_section(algo_sec)
    dev = _resolve_device(device)
    algo_name = str(algo_sec.get("algorithm", "sac")).strip().lower()
    agent: RLAgent
    match algo_name:
        case "sac":
            agent = SACAgent(agent_cfg, device=dev)
        case "td3":
            agent = TD3Agent(agent_cfg, device=dev)
        case _:
            raise ValueError(f"不支持的训练算法 '{algo_name}'，可选 'sac' 或 'td3'。")

    residual_mode = bool(algo_sec.get("residual_mode", True))
    limits = train_env.plant.config.actuators
    default_f_alpha = 0.5 * limits.force_max_n if residual_mode else limits.force_max_n
    default_t_alpha = 0.5 * limits.torque_max_nm if residual_mode else limits.torque_max_nm
    f_alpha = float(algo_sec.get("alpha_force_n", default_f_alpha))
    t_alpha = float(algo_sec.get("alpha_torque_nm", default_t_alpha))
    att_min_raw = algo_sec.get("att_alpha_min_nm")
    deploy_repeat = int(
        train_sec.get("deploy_action_repeat", train_sec.get("action_repeat", 1))
    )
    metadata = ReleaseMetadata(
        algorithm=algo_name,
        obs_dim=agent_cfg.obs_dim,
        act_dim=agent_cfg.act_dim,
        hidden_dims=agent_cfg.hidden_dims,
        activation=agent_cfg.activation,
        actor_layer_norm=agent_cfg.actor_layer_norm,
        residual_mode=residual_mode,
        base_controller=algo_sec.get("base_controller", "pd") if residual_mode else None,
        alpha_vec6=(f_alpha, f_alpha, f_alpha, t_alpha, t_alpha, t_alpha),
        normalizer_l0_m=norm_cfg.l0_m,
        normalizer_v0_mps=norm_cfg.v0_mps,
        normalizer_omega0_rad_s=norm_cfg.omega0_rad_s,
        normalizer_a0_mps2=norm_cfg.a0_mps2,
        normalizer_obs_clip=norm_cfg.obs_clip,
        actor_arch=agent_cfg.actor_arch,
        estimator_type=str(algo_sec.get("estimator_type", "ema_diff")),
        estimator_q_accel=float(algo_sec.get("estimator_q_accel", 1.5e-5)),
        estimator_r_pos=float(algo_sec.get("estimator_r_pos", 2.5e-3)),
        estimator_r_vel=float(algo_sec.get("estimator_r_vel", 2.5e-5)),
        estimator_tau_s=float(algo_sec.get("estimator_tau_s", 20.0)),
        action_repeat=max(1, deploy_repeat),
        att_alpha_min_nm=float(att_min_raw) if att_min_raw is not None else None,
        att_alpha_gate_deg=float(algo_sec.get("att_alpha_gate_deg", 10.0)),
    )

    actor_lr_end_raw = train_sec.get("actor_lr_end")
    trainer_cfg = TrainerConfig(
        total_steps=int(
            total_steps if total_steps is not None else train_sec.get("total_steps", 500_000)
        ),
        warmup_steps=int(
            warmup_steps if warmup_steps is not None else train_sec.get("warmup_steps", 5_000)
        ),
        resume_warmup_steps=int(
            resume_warmup_steps
            if resume_warmup_steps is not None
            else train_sec.get("resume_warmup_steps", 0)
        ),
        actor_warmup_steps=int(
            actor_warmup_steps
            if actor_warmup_steps is not None
            else train_sec.get("actor_warmup_steps", 0)
        ),
        stage_critic_warmup_steps=int(
            stage_critic_warmup_steps
            if stage_critic_warmup_steps is not None
            else train_sec.get("stage_critic_warmup_steps", 0)
        ),
        warmup_residual_std=float(train_sec.get("warmup_residual_std", 0.35)),
        reward_baseline=float(
            reward_baseline
            if reward_baseline is not None
            else train_sec.get("reward_baseline", 0.0)
        ),
        reward_scale=float(
            reward_scale if reward_scale is not None else train_sec.get("reward_scale", 1.0)
        ),
        batch_size=int(batch_size if batch_size is not None else train_sec.get("batch_size", 256)),
        buffer_size=int(
            buffer_size if buffer_size is not None else train_sec.get("buffer_size", 1_000_000)
        ),
        eval_interval_steps=int(
            eval_interval_steps
            if eval_interval_steps is not None
            else train_sec.get("eval_interval_steps", 10_000)
        ),
        eval_episodes=int(eval_episodes),
        update_every=int(
            update_every if update_every is not None else train_sec.get("update_every", 1)
        ),
        updates_per_step=int(
            updates_per_step
            if updates_per_step is not None
            else train_sec.get("updates_per_step", 1)
        ),
        actor_lr_start=agent_cfg.actor_lr,
        actor_lr_end=float(actor_lr_end_raw) if actor_lr_end_raw is not None else None,
        pareto_eval=bool(train_sec.get("pareto_eval", False)),
        seed=int(seed),
        output_dir=Path(output_dir),
    )
    trainer = OffPolicyTrainer(
        train_env=train_env,
        eval_env=eval_env,
        agent=agent,
        metadata=metadata,
        config=trainer_cfg,
        device=dev,
    )
    if resume_from is not None:
        trainer.load_checkpoint(resume_from, load_curriculum=not reset_curriculum)
    return trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="microsat_ipac 离线残差强化学习训练入口")
    parser.add_argument("--config", type=str, default="configs/algo/sac_residual_v2.yaml")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--orbit-model",
        type=str,
        default=None,
        choices=["lvlh", "dual_eci"],
        help="轨道动力学底座；默认 None 优先遵循 YAML scenario.orbit_model（未配置时回退 lvlh）。",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--resume-warmup-steps", type=int, default=None)
    parser.add_argument("--actor-warmup-steps", type=int, default=None)
    parser.add_argument("--stage-critic-warmup-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--update-every", type=int, default=None)
    parser.add_argument("--updates-per-step", type=int, default=None)
    parser.add_argument("--actor-lr", type=float, default=None)
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--initial-stage", type=int, default=0)
    parser.add_argument(
        "--reset-curriculum",
        action="store_true",
        help="从检查点续训时忽略旧课程阶段，按 --initial-stage 重置课程进度。",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录；留空时自动生成带时间戳的唯一目录 results/<run_id>，防止覆盖历史实验。",
    )
    parser.add_argument(
        "--run-name", type=str, default=None, help="可选实验短标签（拼入 run_id）。"
    )
    parser.add_argument("--notes", type=str, default="", help="记录到实验台账的目的/改动备注。")
    parser.add_argument(
        "--archive-root",
        type=str,
        default="experiments",
        help="轻量可复现实验档案目录（默认 experiments）。",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="仅写入 --output-dir，不向 experiments/ 与 docs/EXPERIMENTS.md 追加台账。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已存在 run_meta.json 的输出目录（默认禁止覆盖以保护历史记录）。",
    )
    args = parser.parse_args()

    if args.torch_threads is not None and args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    cfg_dict = load_config(args.config)
    algo_sec: dict[str, Any] = cfg_dict.get("algo", {})
    train_sec: dict[str, Any] = algo_sec.get("train", {})
    algo_label = str(algo_sec.get("name") or algo_sec.get("algorithm") or "rl")
    run_id = generate_run_id(algo_label, args.seed, run_name=args.run_name)
    out_dir = Path(args.output_dir) if args.output_dir is not None else Path("results") / run_id
    if args.output_dir is not None and args.run_name is None:
        run_id = out_dir.name

    archive_root = None if args.no_archive else Path(args.archive_root)
    ledger_md = None if args.no_archive else Path("docs/EXPERIMENTS.md")

    exp = ExperimentRun(
        run_id=run_id,
        output_dir=out_dir,
        resolved_config=cfg_dict,
        cli_args=vars(args),
        algorithm=algo_label,
        seed=args.seed,
        action_repeat=int(train_sec.get("action_repeat", 1)),
        notes=args.notes,
        archive_root=archive_root,
        ledger_md=ledger_md,
        overwrite=args.overwrite,
        resume=args.resume is not None,
    )

    with exp:
        trainer = build_training_stack(
            args.config,
            device=args.device,
            seed=args.seed,
            orbit_model=args.orbit_model,
            total_steps=args.total_steps,
            warmup_steps=args.warmup_steps,
            resume_warmup_steps=args.resume_warmup_steps,
            actor_warmup_steps=args.actor_warmup_steps,
            stage_critic_warmup_steps=args.stage_critic_warmup_steps,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            eval_interval_steps=args.eval_interval,
            eval_episodes=args.eval_episodes,
            update_every=args.update_every,
            updates_per_step=args.updates_per_step,
            actor_lr=args.actor_lr,
            initial_stage=args.initial_stage,
            reset_curriculum=args.reset_curriculum,
            resume_from=args.resume,
            output_dir=out_dir,
        )
        summary = trainer.train()
        print("Training finished:", summary, flush=True)
        exp.finish(summary=summary, status="completed")


if __name__ == "__main__":
    main()
