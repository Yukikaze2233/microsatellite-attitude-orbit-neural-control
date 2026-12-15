"""Layer 4 算法无关异策略强化学习训练器（支持 SAC/TD3、三阶段课程晋级与双轨归档）。"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from microsat_ipac.core.seed import SeedManager
from microsat_ipac.envs.microsat_env import MicroSatEnv
from microsat_ipac.training.agents import RLAgent
from microsat_ipac.training.checkpoint import (
    ReleaseMetadata,
    load_train_checkpoint,
    save_release_actor,
    save_train_checkpoint,
)
from microsat_ipac.training.replay_buffer import ReplayBuffer

__all__ = [
    "OffPolicyTrainer",
    "TrainerConfig",
]


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    """异策略离线训练超参数与日志/归档节拍配置。"""

    total_steps: int = 500_000
    warmup_steps: int = 5_000
    actor_warmup_steps: int = 0
    stage_critic_warmup_steps: int = 0
    warmup_residual_std: float = 0.35
    reward_baseline: float = 0.0
    reward_scale: float = 1.0
    batch_size: int = 256
    buffer_size: int = 1_000_000
    eval_interval_steps: int = 10_000
    eval_episodes: int = 5
    update_every: int = 1
    updates_per_step: int = 1
    seed: int = 42
    output_dir: Path = Path("results/train_run")
    verbose: bool = True

    def __post_init__(self) -> None:
        if self.total_steps < 1 or self.batch_size < 1 or self.buffer_size < 1:
            raise ValueError("total_steps / batch_size / buffer_size 必须均 >= 1。")
        if (
            self.warmup_steps < 0
            or self.actor_warmup_steps < 0
            or self.stage_critic_warmup_steps < 0
        ):
            raise ValueError("所有预热步数配置必须 >= 0。")
        if self.eval_interval_steps < 1 or self.eval_episodes < 1:
            raise ValueError("eval_interval_steps / eval_episodes 必须 >= 1。")
        if self.update_every < 1 or self.updates_per_step < 1:
            raise ValueError("update_every 与 updates_per_step 必须均 >= 1。")
        if self.warmup_residual_std <= 0.0 or self.reward_scale <= 0.0:
            raise ValueError("warmup_residual_std 与 reward_scale 必须均 > 0。")


class OffPolicyTrainer:
    """精简可复用异策略训练循环：一套代码同时驱动 SAC / TD3 与残差/直驱环境。"""

    def __init__(
        self,
        *,
        train_env: MicroSatEnv,
        eval_env: MicroSatEnv,
        agent: RLAgent,
        metadata: ReleaseMetadata,
        config: TrainerConfig,
        device: torch.device | str = "cpu",
    ) -> None:
        self._train_env = train_env
        self._eval_env = eval_env
        self._agent = agent
        self._metadata = metadata
        self._cfg = config
        self._device = torch.device(device)

        self._seeds = SeedManager(config.seed)
        torch.manual_seed(self._seeds.torch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self._seeds.torch_seed)

        self._buffer = ReplayBuffer(
            capacity=config.buffer_size,
            obs_dim=metadata.obs_dim,
            act_dim=metadata.act_dim,
        )
        self._out_dir = Path(config.output_dir)
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._best_eval_stage: int = -1
        self._best_eval_return: float = -math.inf
        self._start_step: int = 0
        # 固定评测回合种子集合，确保不同训练步数间的评测曲线与最佳模型选取严格同分布可比
        self._eval_seeds: tuple[int, ...] = tuple(
            int(self._seeds.eval_env_rng.integers(0, 2**31 - 1))
            for _ in range(config.eval_episodes)
        )

    def load_checkpoint(self, path: str | Path) -> int:
        """从训练快照恢复智能体权重、优化器状态、最佳回报与课程进度，返回已训练步数。"""
        ckpt = load_train_checkpoint(path, device=self._device)
        self._agent.load_state_dict(ckpt["agent_state"])
        if self.best_actor_path.is_file():
            self._best_eval_stage = int(ckpt.get("best_eval_stage", -1))
            self._best_eval_return = float(ckpt.get("best_eval_return", -math.inf))
        else:
            # 迁移微调至新输出目录时重置最优基准，确保在新目标域（如真实 ECI/噪测）正常择优保存
            self._best_eval_stage = -1
            self._best_eval_return = -math.inf
        self._start_step = int(ckpt.get("global_step", 0))
        curr_state = ckpt.get("curriculum_state")
        if self._train_env.curriculum is not None and isinstance(curr_state, dict):
            self._train_env.curriculum.load_state_dict(curr_state)
        return self._start_step

    @property
    def best_actor_path(self) -> Path:
        return self._out_dir / "best_actor.pt"

    @property
    def last_checkpoint_path(self) -> Path:
        return self._out_dir / "train_checkpoint.pt"

    @property
    def metrics_log_path(self) -> Path:
        return self._out_dir / "metrics.jsonl"

    def evaluate(self, *, stage_index: int | None = None) -> dict[str, float]:
        """在隔离 ``eval_env_rng`` 上执行确定性策略评测，返回均值回报与观测量化指标。"""
        returns: list[float] = []
        pos_rmses: list[float] = []
        pt_rmses: list[float] = []
        fov_rets: list[float] = []

        opts = {"stage_index": stage_index} if stage_index is not None else None
        for ep_seed in self._eval_seeds:
            obs, _ = self._eval_env.reset(seed=ep_seed, options=opts)
            ep_ret = 0.0
            done = False
            info: dict[str, Any] = {}
            while not done:
                act = self._agent.select_action(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self._eval_env.step(act)
                ep_ret += reward
                done = terminated or truncated
            returns.append(ep_ret)
            pos_rmses.append(float(info.get("episode_pos_rmse_m", 0.0)))
            pt_rmses.append(float(info.get("episode_pointing_rmse_deg", 0.0)))
            fov_rets.append(float(info.get("episode_fov_retention", 0.0)))

        return {
            "eval_return": float(np.mean(returns)),
            "eval_pos_rmse_m": float(np.mean(pos_rmses)),
            "eval_pointing_rmse_deg": float(np.mean(pt_rmses)),
            "eval_fov_retention": float(np.mean(fov_rets)),
        }

    def _append_log(self, record: dict[str, Any]) -> None:
        with self.metrics_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def train(self) -> dict[str, Any]:
        """执行完整离线训练循环，返回最终评测摘要与归档权重路径。"""
        ep_seed = int(self._seeds.train_env_rng.integers(0, 2**31 - 1))
        obs, _ = self._train_env.reset(seed=ep_seed)
        ep_return = 0.0
        ep_count = 0
        last_update_stats: dict[str, float] = {}
        actor_freeze_until = self._start_step + self._cfg.actor_warmup_steps
        t_start = time.perf_counter()

        for step in range(self._start_step + 1, self._cfg.total_steps + 1):
            if step <= self._cfg.warmup_steps:
                if self._metadata.residual_mode:
                    # 残差模式预热采用零均值高斯扰动，覆盖动作域以消除 Critic 外推盲区
                    action = np.clip(
                        self._seeds.agent_rng.normal(
                            0.0, self._cfg.warmup_residual_std, size=self._metadata.act_dim
                        ),
                        -1.0,
                        1.0,
                    ).astype(np.float32)
                else:
                    action = self._seeds.agent_rng.uniform(
                        -1.0, 1.0, size=self._metadata.act_dim
                    ).astype(np.float32)
            elif (
                self._start_step == 0
                and step <= self._cfg.actor_warmup_steps
                and self._metadata.residual_mode
            ):
                # 初始 Critic 预热期以零均值高斯探索采集 PD 全动作域数据，消除外推盲区
                action = np.clip(
                    self._seeds.agent_rng.normal(
                        0.0, self._cfg.warmup_residual_std, size=self._metadata.act_dim
                    ),
                    -1.0,
                    1.0,
                ).astype(np.float32)
            else:
                action = self._agent.select_action(
                    obs, deterministic=False, rng=self._seeds.agent_rng
                )

            next_obs, reward, terminated, truncated, info = self._train_env.step(action)
            # 仅对真正发散终止（terminated）置 done=True，时间截断（truncated）保持 bootstrap
            substeps = int(info.get("substeps", 1))
            train_reward = (reward - self._cfg.reward_baseline * substeps) * self._cfg.reward_scale
            self._buffer.add(obs, action, train_reward, next_obs, done=terminated)
            obs = next_obs
            ep_return += reward

            if (
                step > self._cfg.warmup_steps
                and step % self._cfg.update_every == 0
                and len(self._buffer) >= self._cfg.batch_size
            ):
                do_actor = step > actor_freeze_until
                for _ in range(self._cfg.updates_per_step):
                    batch = self._buffer.sample(
                        self._cfg.batch_size, self._seeds.buffer_rng, device=self._device
                    )
                    last_update_stats = self._agent.update(batch, update_actor=do_actor)

            if terminated or truncated:
                ep_count += 1
                promoted = bool(info.get("curriculum_promoted", False))
                self._append_log(
                    {
                        "event": "episode",
                        "step": step,
                        "episode": ep_count,
                        "return": ep_return,
                        "stage": info.get("curriculum_stage", -1),
                        "pos_rmse_m": info.get("episode_pos_rmse_m", 0.0),
                        "pointing_rmse_deg": info.get("episode_pointing_rmse_deg", 0.0),
                        "fov_retention": info.get("episode_fov_retention", 0.0),
                        "promoted": promoted,
                    }
                )
                if promoted:
                    if self._cfg.stage_critic_warmup_steps > 0:
                        actor_freeze_until = max(
                            actor_freeze_until, step + self._cfg.stage_critic_warmup_steps
                        )
                    if self._cfg.verbose:
                        new_stage = (
                            self._train_env.curriculum.stage_index
                            if self._train_env.curriculum is not None
                            else -1
                        )
                        print(
                            f"[curriculum] step={step}/{self._cfg.total_steps} "
                            f"promoted -> stage {new_stage} "
                            f"(ep_pos={float(info.get('episode_pos_rmse_m', 0.0)):.2f}m, "
                            f"ep_pt={float(info.get('episode_pointing_rmse_deg', 0.0)):.2f}deg, "
                            f"ep_fov={float(info.get('episode_fov_retention', 0.0)) * 100.0:.1f}%)",
                            flush=True,
                        )
                ep_seed = int(self._seeds.train_env_rng.integers(0, 2**31 - 1))
                obs, _ = self._train_env.reset(seed=ep_seed)
                ep_return = 0.0

            if step % self._cfg.eval_interval_steps == 0 or step == self._cfg.total_steps:
                cur_stage = (
                    self._train_env.curriculum.stage_index
                    if self._train_env.curriculum is not None
                    else None
                )
                stage_key = cur_stage if cur_stage is not None else -1
                eval_stats = self.evaluate(stage_index=cur_stage)
                eval_record: dict[str, Any] = {
                    "event": "eval",
                    "step": step,
                    "stage": stage_key,
                    **eval_stats,
                    **last_update_stats,
                }
                self._append_log(eval_record)

                eval_ret = eval_stats["eval_return"]
                # 按 (stage_key, eval_return) 字典序择优：高难度阶段权重优先覆盖低难度阶段权重
                is_better = math.isfinite(eval_ret) and (
                    stage_key > self._best_eval_stage
                    or (stage_key == self._best_eval_stage and eval_ret >= self._best_eval_return)
                )
                if is_better or not self.best_actor_path.is_file():
                    if math.isfinite(eval_ret):
                        self._best_eval_stage = stage_key
                        self._best_eval_return = eval_ret
                    save_release_actor(
                        self.best_actor_path, self._agent.actor_state_dict(), self._metadata
                    )
                save_train_checkpoint(
                    self.last_checkpoint_path,
                    agent_state=self._agent.state_dict(),
                    metadata=self._metadata,
                    global_step=step,
                    best_eval_return=self._best_eval_return,
                    best_eval_stage=self._best_eval_stage,
                    curriculum_state=(
                        self._train_env.curriculum.state_dict()
                        if self._train_env.curriculum is not None
                        else None
                    ),
                )
                if self._cfg.verbose:
                    elapsed = max(time.perf_counter() - t_start, 1e-6)
                    sps = (step - self._start_step) / elapsed
                    alpha_str = (
                        f" alpha={last_update_stats['alpha']:.3f}"
                        if "alpha" in last_update_stats
                        else ""
                    )
                    q_str = (
                        f" q={last_update_stats['q_mean']:.1f}"
                        if "q_mean" in last_update_stats
                        else ""
                    )
                    star = " *BEST*" if is_better else ""
                    print(
                        f"[eval] step={step}/{self._cfg.total_steps} stage={stage_key} "
                        f"sps={sps:.1f} ret={eval_ret:.1f} "
                        f"pos={eval_stats['eval_pos_rmse_m']:.2f}m "
                        f"pt={eval_stats['eval_pointing_rmse_deg']:.2f}deg "
                        f"fov={eval_stats['eval_fov_retention'] * 100.0:.1f}%"
                        f"{alpha_str}{q_str}{star}",
                        flush=True,
                    )

        return {
            "total_steps": self._cfg.total_steps,
            "episodes": ep_count,
            "best_eval_stage": self._best_eval_stage,
            "best_eval_return": self._best_eval_return,
            "best_actor_path": str(self.best_actor_path),
            "checkpoint_path": str(self.last_checkpoint_path),
        }
