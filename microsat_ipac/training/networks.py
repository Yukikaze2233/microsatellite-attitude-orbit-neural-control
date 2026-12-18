"""Layer 4 轻量化模板网络族：可复用 MLPBackbone、Zero-Init Actor 与可选 LayerNorm TwinQCritic。"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = [
    "DecoupledSquashedGaussianActor",
    "DeterministicActor",
    "MLPBackbone",
    "PolicyActor",
    "SquashedGaussianActor",
    "TwinQCritic",
    "obs_to_tensor",
]

type PolicyActor = (
    SquashedGaussianActor | DecoupledSquashedGaussianActor | DeterministicActor
)

_LOG_STD_MIN: float = -5.0
_LOG_STD_MAX: float = 2.0


def obs_to_tensor(obs: ArrayLike, device: torch.device) -> Tensor:
    """将单步或批量观测安全转换为 float32 张量，并对只读 NumPy 视图保持零告警。"""
    arr = np.asarray(obs, dtype=np.float32)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def _make_activation(name: str) -> nn.Module:
    key = name.strip().lower()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"不支持的激活函数 '{name}'，可选 relu / tanh / silu / gelu。")


class MLPBackbone(nn.Module):
    """精简可复用多层感知机主干（默认 2×256，支持按层开启 LayerNorm）。"""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        *,
        activation: str = "relu",
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        if in_dim < 1 or not hidden_dims:
            raise ValueError("in_dim 必须 >= 1 且 hidden_dims 不能为空。")
        layers: list[nn.Module] = []
        prev = int(in_dim)
        for width in hidden_dims:
            h = int(width)
            if h < 1:
                raise ValueError(f"隐藏层宽度必须 >= 1，实际为 {h}。")
            layers.append(nn.Linear(prev, h))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h))
            layers.append(_make_activation(activation))
            prev = h
        self.net = nn.Sequential(*layers)
        self.out_dim: int = prev

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.net(x)
        return out


class SquashedGaussianActor(nn.Module):
    """SAC 随机高斯压缩策略网络（支持 Zero-Init 近零残差初始化与保守初始方差）。"""

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 6,
        hidden_dims: Sequence[int] = (256, 256),
        *,
        activation: str = "relu",
        use_layer_norm: bool = False,
        zero_init_output: bool = True,
        init_log_std_bias: float = -2.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.backbone = MLPBackbone(
            obs_dim, hidden_dims, activation=activation, use_layer_norm=use_layer_norm
        )
        self.mean_head = nn.Linear(self.backbone.out_dim, act_dim)
        self.log_std_head = nn.Linear(self.backbone.out_dim, act_dim)

        if zero_init_output:
            nn.init.uniform_(self.mean_head.weight, -1.0e-3, 1.0e-3)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.uniform_(self.log_std_head.weight, -1.0e-3, 1.0e-3)
        nn.init.constant_(self.log_std_head.bias, float(init_log_std_bias))

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        feat = self.backbone(obs)
        mean = self.mean_head(feat)
        log_std = torch.clamp(self.log_std_head(feat), _LOG_STD_MIN, _LOG_STD_MAX)
        return mean, log_std

    def act_deterministic(self, obs: Tensor) -> Tensor:
        """评估与星上部署前向分支：确定性输出 ``tanh(mean) ∈ (-1, 1)^6``。"""
        feat = self.backbone(obs)
        return torch.tanh(self.mean_head(feat))

    def sample(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """重参数化采样动作并计算精确 tanh 雅可比修正对数概率 ``log pi(a|s)``。"""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        pre_tanh = mean + std * eps
        action = torch.tanh(pre_tanh)

        # 高斯对数密度 + 数值精确 tanh 压缩雅可比修正项：
        # log(1 - tanh(u)^2) = 2 * (log(2) - u - softplus(-2u))
        log_prob_gauss = -0.5 * (
            eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi)
        )
        log_det_jac = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        log_prob = (log_prob_gauss - log_det_jac).sum(dim=-1, keepdim=True)
        return action, log_prob


class DecoupledSquashedGaussianActor(nn.Module):
    """姿轨双头物理隔离的高斯压缩策略网络（根除平动误差/机动噪测向姿态通道的跨轴寄生泄漏）。

    特征切分严格绑定冻结的 15/18 维观测布局：
    - 轨道平动残差支路（Orbit Branch）：输入全维 ``obs``（15/18 维）→ 输出 ``Δu_F ∈ (-1, 1)^3``；
    - 姿态力矩残差支路（Attitude Branch）：仅输入姿态与视线 9 维 ``obs[..., 6:15]``
      （``[q_ev(3), omega_e/Omega0(3), u_los_b(3)]``）→ 输出 ``Δu_τ ∈ (-1, 1)^3``。
    默认 ``hidden_dims=(128, 128)`` 时总参数仅约 38.3K（部署权重约 153 KB，较 2×256 减半）。
    """

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 6,
        hidden_dims: Sequence[int] = (128, 128),
        *,
        activation: str = "relu",
        use_layer_norm: bool = False,
        zero_init_output: bool = True,
        init_log_std_bias: float = -2.0,
    ) -> None:
        super().__init__()
        if obs_dim < 15 or act_dim != 6:
            raise ValueError(
                f"DecoupledSquashedGaussianActor 要求 obs_dim >= 15 且 act_dim == 6，"
                f"实际为 obs_dim={obs_dim}, act_dim={act_dim}。"
            )
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.orbit_backbone = MLPBackbone(
            obs_dim, hidden_dims, activation=activation, use_layer_norm=use_layer_norm
        )
        self.orbit_mean_head = nn.Linear(self.orbit_backbone.out_dim, 3)
        self.orbit_log_std_head = nn.Linear(self.orbit_backbone.out_dim, 3)

        self.att_backbone = MLPBackbone(
            9, hidden_dims, activation=activation, use_layer_norm=use_layer_norm
        )
        self.att_mean_head = nn.Linear(self.att_backbone.out_dim, 3)
        self.att_log_std_head = nn.Linear(self.att_backbone.out_dim, 3)

        if zero_init_output:
            for head in (
                self.orbit_mean_head,
                self.orbit_log_std_head,
                self.att_mean_head,
                self.att_log_std_head,
            ):
                nn.init.uniform_(head.weight, -1.0e-3, 1.0e-3)
            nn.init.zeros_(self.orbit_mean_head.bias)
            nn.init.zeros_(self.att_mean_head.bias)
        nn.init.constant_(self.orbit_log_std_head.bias, float(init_log_std_bias))
        nn.init.constant_(self.att_log_std_head.bias, float(init_log_std_bias))

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        orbit_feat = self.orbit_backbone(obs)
        att_feat = self.att_backbone(obs[..., 6:15])
        mean = torch.cat(
            (self.orbit_mean_head(orbit_feat), self.att_mean_head(att_feat)), dim=-1
        )
        log_std_raw = torch.cat(
            (self.orbit_log_std_head(orbit_feat), self.att_log_std_head(att_feat)), dim=-1
        )
        log_std = torch.clamp(log_std_raw, _LOG_STD_MIN, _LOG_STD_MAX)
        return mean, log_std

    def act_deterministic(self, obs: Tensor) -> Tensor:
        """评估与星上部署前向分支：确定性输出 ``tanh(mean) ∈ (-1, 1)^6``。"""
        orbit_feat = self.orbit_backbone(obs)
        att_feat = self.att_backbone(obs[..., 6:15])
        mean = torch.cat(
            (self.orbit_mean_head(orbit_feat), self.att_mean_head(att_feat)), dim=-1
        )
        return torch.tanh(mean)

    def sample(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """重参数化采样动作并计算精确 tanh 雅可比修正对数概率 ``log pi(a|s)``。"""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        pre_tanh = mean + std * eps
        action = torch.tanh(pre_tanh)

        log_prob_gauss = -0.5 * (
            eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi)
        )
        log_det_jac = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        log_prob = (log_prob_gauss - log_det_jac).sum(dim=-1, keepdim=True)
        return action, log_prob


class DeterministicActor(nn.Module):
    """TD3 确定性策略网络（复用 ``MLPBackbone`` 与 Zero-Init 残差初始化）。"""

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 6,
        hidden_dims: Sequence[int] = (256, 256),
        *,
        activation: str = "relu",
        use_layer_norm: bool = False,
        zero_init_output: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.backbone = MLPBackbone(
            obs_dim, hidden_dims, activation=activation, use_layer_norm=use_layer_norm
        )
        self.out_head = nn.Linear(self.backbone.out_dim, act_dim)
        if zero_init_output:
            nn.init.uniform_(self.out_head.weight, -1.0e-3, 1.0e-3)
            nn.init.zeros_(self.out_head.bias)

    def forward(self, obs: Tensor) -> Tensor:
        return torch.tanh(self.out_head(self.backbone(obs)))

    def act_deterministic(self, obs: Tensor) -> Tensor:
        return self.forward(obs)


class TwinQCritic(nn.Module):
    """SAC / TD3 共享截断双 Q 评论家网络（默认推荐开启 LayerNorm 抑制突变工况 Q 值发散）。"""

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 6,
        hidden_dims: Sequence[int] = (256, 256),
        *,
        activation: str = "relu",
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        in_dim = int(obs_dim) + int(act_dim)
        self.q1_backbone = MLPBackbone(
            in_dim, hidden_dims, activation=activation, use_layer_norm=use_layer_norm
        )
        self.q1_head = nn.Linear(self.q1_backbone.out_dim, 1)
        self.q2_backbone = MLPBackbone(
            in_dim, hidden_dims, activation=activation, use_layer_norm=use_layer_norm
        )
        self.q2_head = nn.Linear(self.q2_backbone.out_dim, 1)

    def forward(self, obs: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        sa = torch.cat((obs, action), dim=-1)
        return self.q1_head(self.q1_backbone(sa)), self.q2_head(self.q2_backbone(sa))

    def q1(self, obs: Tensor, action: Tensor) -> Tensor:
        sa = torch.cat((obs, action), dim=-1)
        out: Tensor = self.q1_head(self.q1_backbone(sa))
        return out

    def q_min(self, obs: Tensor, action: Tensor) -> Tensor:
        q1, q2 = self.forward(obs, action)
        return torch.minimum(q1, q2)
