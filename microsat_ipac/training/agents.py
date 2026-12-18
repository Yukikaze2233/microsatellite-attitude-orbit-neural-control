"""Layer 4 异策略连续控制算法族：共享接口的轻量 SACAgent 与 TD3Agent（零冗余模板）。"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn
from torch.nn import functional as F

from microsat_ipac.core.types import Act6
from microsat_ipac.training.networks import (
    DecoupledSquashedGaussianActor,
    DeterministicActor,
    SquashedGaussianActor,
    TwinQCritic,
    obs_to_tensor,
)
from microsat_ipac.training.replay_buffer import ReplayBatch

__all__ = [
    "AgentConfig",
    "RLAgent",
    "SACAgent",
    "TD3Agent",
    "polyak_update",
]


def polyak_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    """目标网络 Polyak 指数移动平均软更新：``theta_t <- tau * theta + (1 - tau) * theta_t``。"""
    with torch.no_grad():
        for src_p, tgt_p in zip(source.parameters(), target.parameters(), strict=True):
            tgt_p.data.mul_(1.0 - tau).add_(src_p.data, alpha=tau)


def _optimizer_step(
    loss: Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    clip_params: Iterable[nn.Parameter] | None = None,
    grad_clip_norm: float | None = None,
) -> None:
    """统一梯度清零、反向传播、可选梯度裁剪与参数步进（消除多处重复样板）。"""
    optimizer.zero_grad(set_to_none=True)
    torch.autograd.backward(loss)
    if clip_params is not None and grad_clip_norm is not None:
        nn.utils.clip_grad_norm_(clip_params, grad_clip_norm)
    optimizer.step()


@runtime_checkable
class RLAgent(Protocol):
    """训练循环与算法解耦的统一异策略智能体协议。"""

    @property
    def algorithm(self) -> str: ...

    def select_action(
        self,
        obs: ArrayLike,
        *,
        deterministic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> Act6: ...

    def update(self, batch: ReplayBatch, *, update_actor: bool = True) -> dict[str, float]: ...

    def actor_state_dict(self) -> dict[str, Any]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """SAC / TD3 共享网络与优化超参数配置（全 YAML 可映射）。"""

    obs_dim: int = 18
    act_dim: int = 6
    hidden_dims: tuple[int, ...] = (256, 256)
    critic_hidden_dims: tuple[int, ...] | None = None
    actor_arch: str = "coupled"
    activation: str = "relu"
    actor_layer_norm: bool = False
    critic_layer_norm: bool = True
    zero_init_output: bool = True
    init_log_std_bias: float = -2.0
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3.0e-4
    critic_lr: float = 3.0e-4
    alpha_lr: float = 3.0e-4
    auto_entropy_tuning: bool = True
    init_alpha: float = 0.2
    alpha_max: float = 0.0
    grad_clip_norm: float = 10.0
    eq_anchor_weight: float = 0.0
    att_manifold_anchor_weight: float = 0.0
    # CAPS 时间/空间动作平滑正则化（Mysore et al., ICRA 2021）
    caps_lambda_t: float = 0.0
    caps_lambda_s: float = 0.0
    caps_noise_std: float = 0.03
    # TD3 专属参数
    policy_delay: int = 2
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    exploration_noise_std: float = 0.1

    def __post_init__(self) -> None:
        if self.obs_dim < 1 or self.act_dim < 1 or not self.hidden_dims:
            raise ValueError("obs_dim / act_dim 必须 >= 1 且 hidden_dims 不能为空。")
        if self.actor_arch.strip().lower() not in {"coupled", "decoupled"}:
            raise ValueError(f"不支持的 actor_arch '{self.actor_arch}'，可选 coupled / decoupled。")
        if not (0.0 < self.gamma <= 1.0) or not (0.0 < self.tau <= 1.0):
            raise ValueError("gamma 与 tau 必须位于 (0, 1]。")
        if (
            self.policy_delay < 1
            or self.grad_clip_norm <= 0.0
            or self.eq_anchor_weight < 0.0
            or self.att_manifold_anchor_weight < 0.0
            or self.caps_lambda_t < 0.0
            or self.caps_lambda_s < 0.0
            or self.caps_noise_std < 0.0
            or self.alpha_max < 0.0
        ):
            raise ValueError("正则权重、裁剪范数与噪声幅值参数必须合法非负。")

    @classmethod
    def from_algo_section(cls, algo_sec: dict[str, Any]) -> AgentConfig:
        net = algo_sec.get("network", {})
        trn = algo_sec.get("train", {})
        h_raw: Sequence[int] = net.get("hidden_dims", (256, 256))
        ch_raw = net.get("critic_hidden_dims")
        critic_h = tuple(int(v) for v in ch_raw) if ch_raw is not None else None
        return cls(
            obs_dim=int(net.get("obs_dim", 18)),
            act_dim=int(net.get("act_dim", 6)),
            hidden_dims=tuple(int(v) for v in h_raw),
            critic_hidden_dims=critic_h,
            actor_arch=str(net.get("actor_arch", "coupled")).strip().lower(),
            activation=str(net.get("activation", "relu")),
            actor_layer_norm=bool(net.get("actor_layer_norm", False)),
            critic_layer_norm=bool(net.get("critic_layer_norm", True)),
            zero_init_output=bool(net.get("zero_init_output", True)),
            init_log_std_bias=float(net.get("init_log_std_bias", -2.0)),
            gamma=float(trn.get("gamma", 0.99)),
            tau=float(trn.get("tau", 0.005)),
            actor_lr=float(trn.get("actor_lr", 3.0e-4)),
            critic_lr=float(trn.get("critic_lr", 3.0e-4)),
            alpha_lr=float(trn.get("alpha_lr", 3.0e-4)),
            auto_entropy_tuning=bool(trn.get("auto_entropy_tuning", True)),
            init_alpha=float(trn.get("init_alpha", 0.2)),
            alpha_max=float(trn.get("alpha_max", 0.0)),
            grad_clip_norm=float(trn.get("grad_clip_norm", 10.0)),
            eq_anchor_weight=float(trn.get("eq_anchor_weight", 0.0)),
            att_manifold_anchor_weight=float(trn.get("att_manifold_anchor_weight", 0.0)),
            caps_lambda_t=float(trn.get("caps_lambda_t", 0.0)),
            caps_lambda_s=float(trn.get("caps_lambda_s", 0.0)),
            caps_noise_std=float(trn.get("caps_noise_std", 0.03)),
            policy_delay=int(trn.get("policy_delay", 2)),
            target_policy_noise=float(trn.get("target_policy_noise", 0.2)),
            target_noise_clip=float(trn.get("target_noise_clip", 0.5)),
            exploration_noise_std=float(trn.get("exploration_noise_std", 0.1)),
        )


class SACAgent:
    """最大熵柔性演员-评论家（SAC）主训练算法实现（支持解耦 Actor、CAPS 平滑与零流形锚定）。"""

    def __init__(self, cfg: AgentConfig, *, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        actor_arch = cfg.actor_arch.strip().lower()
        self.actor: SquashedGaussianActor | DecoupledSquashedGaussianActor
        if actor_arch == "decoupled":
            self.actor = DecoupledSquashedGaussianActor(
                obs_dim=cfg.obs_dim,
                act_dim=cfg.act_dim,
                hidden_dims=cfg.hidden_dims,
                activation=cfg.activation,
                use_layer_norm=cfg.actor_layer_norm,
                zero_init_output=cfg.zero_init_output,
                init_log_std_bias=cfg.init_log_std_bias,
            ).to(self.device)
        else:
            self.actor = SquashedGaussianActor(
                obs_dim=cfg.obs_dim,
                act_dim=cfg.act_dim,
                hidden_dims=cfg.hidden_dims,
                activation=cfg.activation,
                use_layer_norm=cfg.actor_layer_norm,
                zero_init_output=cfg.zero_init_output,
                init_log_std_bias=cfg.init_log_std_bias,
            ).to(self.device)
        critic_dims = (
            cfg.critic_hidden_dims if cfg.critic_hidden_dims is not None else cfg.hidden_dims
        )
        self.critic = TwinQCritic(
            obs_dim=cfg.obs_dim,
            act_dim=cfg.act_dim,
            hidden_dims=critic_dims,
            activation=cfg.activation,
            use_layer_norm=cfg.critic_layer_norm,
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_target.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self._target_entropy: float = -float(cfg.act_dim)
        self.log_alpha = torch.tensor(
            float(np.log(max(cfg.init_alpha, 1e-6))),
            dtype=torch.float32,
            device=self.device,
            requires_grad=cfg.auto_entropy_tuning,
        )
        self.alpha_opt: torch.optim.Adam | None = (
            torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
            if cfg.auto_entropy_tuning
            else None
        )
        # 标称零误差零机动平衡点观测 s_eq（用于残差策略平衡点保零正则化，u_los_b = [1, 0, 0]）
        eq_obs = torch.zeros((1, cfg.obs_dim), dtype=torch.float32, device=self.device)
        if cfg.obs_dim >= 15:
            eq_obs[0, 12] = 1.0
        self._eq_obs: Tensor = eq_obs

    @property
    def algorithm(self) -> str:
        return "sac"

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    def select_action(
        self,
        obs: ArrayLike,
        *,
        deterministic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> Act6:
        del rng
        obs_t = obs_to_tensor(obs, self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                act_t = self.actor.act_deterministic(obs_t)
            else:
                act_t, _ = self.actor.sample(obs_t)
        return np.asarray(act_t.squeeze(0).cpu().numpy(), dtype=np.float32)

    def update(self, batch: ReplayBatch, *, update_actor: bool = True) -> dict[str, float]:
        alpha_t = self.log_alpha.exp().detach()

        # 1. 更新 Twin Critic
        with torch.no_grad():
            next_act, next_logp = self.actor.sample(batch.next_obs)
            target_q = self.critic_target.q_min(batch.next_obs, next_act) - alpha_t * next_logp
            y = batch.rewards + self.cfg.gamma * (1.0 - batch.dones) * target_q

        q1, q2 = self.critic(batch.obs, batch.actions)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        _optimizer_step(
            critic_loss,
            self.critic_opt,
            clip_params=self.critic.parameters(),
            grad_clip_norm=self.cfg.grad_clip_norm,
        )

        # 2. 更新 Actor 与自动熵温度（Critic 预热期可冻结 Actor，保护 Zero-Init 基线）
        actor_loss_val = 0.0
        alpha_loss_val = 0.0
        caps_loss_val = 0.0
        if update_actor:
            self.critic.requires_grad_(False)
            try:
                new_act, log_prob = self.actor.sample(batch.obs)
                q_pi = self.critic.q_min(batch.obs, new_act)
                actor_loss = (alpha_t * log_prob - q_pi).mean()
                if self.cfg.eq_anchor_weight > 0.0:
                    eq_mean, _ = self.actor.forward(self._eq_obs)
                    actor_loss = actor_loss + self.cfg.eq_anchor_weight * eq_mean.pow(2).mean()
                if self.cfg.att_manifold_anchor_weight > 0.0 and self.cfg.obs_dim >= 15:
                    # 合成“任意平动误差 + 零姿态误差”流形样本，锚定姿态残差零偏置
                    synth = torch.zeros(
                        (32, self.cfg.obs_dim), dtype=torch.float32, device=self.device
                    )
                    synth[:, 0:3].uniform_(-4.0, 4.0)
                    synth[:, 3:6].uniform_(-2.0, 2.0)
                    synth[:, 12] = 1.0
                    if self.cfg.obs_dim >= 18:
                        synth[:, 15:18].uniform_(-1.0, 1.0)
                    synth_mean, _ = self.actor.forward(synth)
                    actor_loss = (
                        actor_loss
                        + self.cfg.att_manifold_anchor_weight * synth_mean[:, 3:6].pow(2).mean()
                    )
                if self.cfg.caps_lambda_t > 0.0 or self.cfg.caps_lambda_s > 0.0:
                    mu_cur, _ = self.actor.forward(batch.obs)
                    act_cur = torch.tanh(mu_cur)
                    caps_reg = torch.zeros((), dtype=torch.float32, device=self.device)
                    if self.cfg.caps_lambda_t > 0.0:
                        act_next = self.actor.act_deterministic(batch.next_obs)
                        caps_reg = caps_reg + self.cfg.caps_lambda_t * F.mse_loss(act_cur, act_next)
                    if self.cfg.caps_lambda_s > 0.0 and self.cfg.caps_noise_std > 0.0:
                        obs_pert = batch.obs + torch.randn_like(batch.obs) * self.cfg.caps_noise_std
                        act_pert = self.actor.act_deterministic(obs_pert)
                        caps_reg = caps_reg + self.cfg.caps_lambda_s * F.mse_loss(act_cur, act_pert)
                    actor_loss = actor_loss + caps_reg
                    caps_loss_val = float(caps_reg.item())
                _optimizer_step(
                    actor_loss,
                    self.actor_opt,
                    clip_params=self.actor.parameters(),
                    grad_clip_norm=self.cfg.grad_clip_norm,
                )
                actor_loss_val = float(actor_loss.item())
            finally:
                self.critic.requires_grad_(True)

            if self.alpha_opt is not None:
                alpha_loss = -(self.log_alpha * (log_prob.detach() + self._target_entropy)).mean()
                _optimizer_step(alpha_loss, self.alpha_opt)
                if self.cfg.alpha_max > 0.0:
                    max_log_alpha = float(np.log(self.cfg.alpha_max))
                    with torch.no_grad():
                        self.log_alpha.clamp_(max=max_log_alpha)
                alpha_loss_val = float(alpha_loss.item())

        polyak_update(self.critic, self.critic_target, self.cfg.tau)
        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": actor_loss_val,
            "caps_loss": caps_loss_val,
            "alpha_loss": alpha_loss_val,
            "alpha": self.alpha,
            "q_mean": float(q1.mean().item()),
        }

    def actor_state_dict(self) -> dict[str, Any]:
        return {k: v.detach().cpu() for k, v in self.actor.state_dict().items()}

    def set_actor_lr(self, lr: float) -> None:
        for pg in self.actor_opt.param_groups:
            pg["lr"] = float(lr)

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": "sac",
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "log_alpha": float(self.log_alpha.detach().cpu().item()),
            "alpha_opt": self.alpha_opt.state_dict() if self.alpha_opt is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic_target"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        for pg in self.actor_opt.param_groups:
            pg["lr"] = self.cfg.actor_lr
        for pg in self.critic_opt.param_groups:
            pg["lr"] = self.cfg.critic_lr
        with torch.no_grad():
            self.log_alpha.fill_(float(state["log_alpha"]))
        if self.alpha_opt is not None and state.get("alpha_opt") is not None:
            self.alpha_opt.load_state_dict(state["alpha_opt"])
            for pg in self.alpha_opt.param_groups:
                pg["lr"] = self.cfg.alpha_lr


class TD3Agent:
    """双延迟深度确定性策略梯度（TD3）横向对比算法实现。"""

    def __init__(self, cfg: AgentConfig, *, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.actor = DeterministicActor(
            obs_dim=cfg.obs_dim,
            act_dim=cfg.act_dim,
            hidden_dims=cfg.hidden_dims,
            activation=cfg.activation,
            use_layer_norm=cfg.actor_layer_norm,
            zero_init_output=cfg.zero_init_output,
        ).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.actor_target.requires_grad_(False)

        self.critic = TwinQCritic(
            obs_dim=cfg.obs_dim,
            act_dim=cfg.act_dim,
            hidden_dims=cfg.hidden_dims,
            activation=cfg.activation,
            use_layer_norm=cfg.critic_layer_norm,
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_target.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self._update_count: int = 0

    @property
    def algorithm(self) -> str:
        return "td3"

    def select_action(
        self,
        obs: ArrayLike,
        *,
        deterministic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> Act6:
        obs_t = obs_to_tensor(obs, self.device).unsqueeze(0)
        with torch.no_grad():
            act_arr = self.actor.act_deterministic(obs_t).squeeze(0).cpu().numpy()
            act = np.asarray(act_arr, dtype=np.float32)
        if not deterministic and self.cfg.exploration_noise_std > 0.0:
            gen = rng if rng is not None else np.random.default_rng()
            noise = np.asarray(
                gen.normal(0.0, self.cfg.exploration_noise_std, size=act.shape),
                dtype=np.float32,
            )
            act = np.clip(act + noise, -1.0, 1.0)
        return act

    def update(self, batch: ReplayBatch, *, update_actor: bool = True) -> dict[str, float]:
        self._update_count += 1
        with torch.no_grad():
            noise = torch.randn_like(batch.actions) * self.cfg.target_policy_noise
            noise = torch.clamp(noise, -self.cfg.target_noise_clip, self.cfg.target_noise_clip)
            next_act = torch.clamp(self.actor_target(batch.next_obs) + noise, -1.0, 1.0)
            target_q = self.critic_target.q_min(batch.next_obs, next_act)
            y = batch.rewards + self.cfg.gamma * (1.0 - batch.dones) * target_q

        q1, q2 = self.critic(batch.obs, batch.actions)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        _optimizer_step(
            critic_loss,
            self.critic_opt,
            clip_params=self.critic.parameters(),
            grad_clip_norm=self.cfg.grad_clip_norm,
        )

        actor_loss_val = 0.0
        if update_actor and self._update_count % self.cfg.policy_delay == 0:
            self.critic.requires_grad_(False)
            try:
                actor_loss = -self.critic.q1(batch.obs, self.actor(batch.obs)).mean()
                _optimizer_step(
                    actor_loss,
                    self.actor_opt,
                    clip_params=self.actor.parameters(),
                    grad_clip_norm=self.cfg.grad_clip_norm,
                )
            finally:
                self.critic.requires_grad_(True)
            actor_loss_val = float(actor_loss.item())
            polyak_update(self.actor, self.actor_target, self.cfg.tau)
            polyak_update(self.critic, self.critic_target, self.cfg.tau)
        elif not update_actor:
            polyak_update(self.critic, self.critic_target, self.cfg.tau)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": actor_loss_val,
            "q_mean": float(q1.mean().item()),
        }

    def actor_state_dict(self) -> dict[str, Any]:
        return {k: v.detach().cpu() for k, v in self.actor.state_dict().items()}

    def set_actor_lr(self, lr: float) -> None:
        for pg in self.actor_opt.param_groups:
            pg["lr"] = float(lr)

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": "td3",
            "update_count": self._update_count,
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._update_count = int(state.get("update_count", 0))
        self.actor.load_state_dict(state["actor"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic_target"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
