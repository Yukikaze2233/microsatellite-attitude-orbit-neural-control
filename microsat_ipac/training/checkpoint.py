"""Layer 4 双轨安全检查点机制：~295 KB 推理部署权重（weights_only=True）与完整断点续训快照。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from microsat_ipac.core.config import NormalizerConfig
from microsat_ipac.training.networks import (
    DecoupledSquashedGaussianActor,
    DeterministicActor,
    PolicyActor,
    SquashedGaussianActor,
)

__all__ = [
    "ReleaseMetadata",
    "build_actor_from_metadata",
    "load_release_actor",
    "load_train_checkpoint",
    "save_release_actor",
    "save_train_checkpoint",
]


@dataclass(frozen=True, slots=True)
class ReleaseMetadata:
    """纯原始标量/列表元数据，确保 ``torch.load(..., weights_only=True)`` 100% 安全反序列化。"""

    algorithm: str
    obs_dim: int
    act_dim: int
    hidden_dims: tuple[int, ...]
    activation: str
    actor_layer_norm: bool
    residual_mode: bool
    base_controller: str | None
    alpha_vec6: tuple[float, ...]
    normalizer_l0_m: float = 50.0
    normalizer_v0_mps: float = 0.5
    normalizer_omega0_rad_s: float = 0.2
    normalizer_a0_mps2: float = 0.02
    normalizer_obs_clip: float = 10.0
    force_frame: str = "lvlh"
    actor_arch: str = "coupled"
    estimator_type: str = "ema_diff"
    estimator_q_accel: float = 1.5e-5
    estimator_r_pos: float = 2.5e-3
    estimator_r_vel: float = 2.5e-5
    estimator_tau_s: float = 20.0
    action_repeat: int = 1
    att_alpha_min_nm: float | None = None
    att_alpha_gate_deg: float = 10.0

    def to_primitive_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["hidden_dims"] = list(self.hidden_dims)
        raw["alpha_vec6"] = list(self.alpha_vec6)
        return raw

    def to_normalizer_config(self) -> NormalizerConfig:
        return NormalizerConfig(
            l0_m=self.normalizer_l0_m,
            v0_mps=self.normalizer_v0_mps,
            omega0_rad_s=self.normalizer_omega0_rad_s,
            a0_mps2=self.normalizer_a0_mps2,
            obs_clip=self.normalizer_obs_clip,
        )

    @classmethod
    def from_primitive_dict(cls, data: dict[str, Any]) -> ReleaseMetadata:
        return cls(
            algorithm=str(data["algorithm"]),
            obs_dim=int(data["obs_dim"]),
            act_dim=int(data["act_dim"]),
            hidden_dims=tuple(int(v) for v in data["hidden_dims"]),
            activation=str(data["activation"]),
            actor_layer_norm=bool(data.get("actor_layer_norm", False)),
            residual_mode=bool(data["residual_mode"]),
            base_controller=(
                str(data["base_controller"]) if data.get("base_controller") is not None else None
            ),
            alpha_vec6=tuple(float(v) for v in data["alpha_vec6"]),
            normalizer_l0_m=float(data.get("normalizer_l0_m", 50.0)),
            normalizer_v0_mps=float(data.get("normalizer_v0_mps", 0.5)),
            normalizer_omega0_rad_s=float(data.get("normalizer_omega0_rad_s", 0.2)),
            normalizer_a0_mps2=float(data.get("normalizer_a0_mps2", 0.02)),
            normalizer_obs_clip=float(data.get("normalizer_obs_clip", 10.0)),
            force_frame=str(data.get("force_frame", "body")),
            actor_arch=str(data.get("actor_arch", "coupled")),
            estimator_type=str(data.get("estimator_type", "ema_diff")),
            estimator_q_accel=float(data.get("estimator_q_accel", 1.5e-5)),
            estimator_r_pos=float(data.get("estimator_r_pos", 2.5e-3)),
            estimator_r_vel=float(data.get("estimator_r_vel", 2.5e-5)),
            estimator_tau_s=float(data.get("estimator_tau_s", 20.0)),
            action_repeat=int(data.get("action_repeat", 1)),
            att_alpha_min_nm=(
                float(data["att_alpha_min_nm"])
                if data.get("att_alpha_min_nm") is not None
                else None
            ),
            att_alpha_gate_deg=float(data.get("att_alpha_gate_deg", 10.0)),
        )


def build_actor_from_metadata(meta: ReleaseMetadata) -> PolicyActor:
    """根据发行元数据重建对应的轻量推理 Actor 网络（不含 Critic）。"""
    algo = meta.algorithm.strip().lower()
    if algo == "sac":
        if meta.actor_arch.strip().lower() == "decoupled":
            return DecoupledSquashedGaussianActor(
                obs_dim=meta.obs_dim,
                act_dim=meta.act_dim,
                hidden_dims=meta.hidden_dims,
                activation=meta.activation,
                use_layer_norm=meta.actor_layer_norm,
                zero_init_output=False,
            )
        return SquashedGaussianActor(
            obs_dim=meta.obs_dim,
            act_dim=meta.act_dim,
            hidden_dims=meta.hidden_dims,
            activation=meta.activation,
            use_layer_norm=meta.actor_layer_norm,
            zero_init_output=False,
        )
    if algo == "td3":
        return DeterministicActor(
            obs_dim=meta.obs_dim,
            act_dim=meta.act_dim,
            hidden_dims=meta.hidden_dims,
            activation=meta.activation,
            use_layer_norm=meta.actor_layer_norm,
            zero_init_output=False,
        )
    raise ValueError(f"不支持的算法类型 '{meta.algorithm}'。")


def save_release_actor(
    path: str | Path,
    actor_state_dict: dict[str, Any],
    metadata: ReleaseMetadata,
) -> Path:
    """保存轻量化推理部署权重（仅 Actor 参数 + 原始元数据，约 295 KB）。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "microsat_ipac_release_v2",
        "metadata": metadata.to_primitive_dict(),
        "actor_state_dict": {k: v.detach().cpu() for k, v in actor_state_dict.items()},
    }
    torch.save(payload, out_path)
    return out_path


def load_release_actor(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[PolicyActor, ReleaseMetadata]:
    """安全加载推理部署权重（严格启用 ``weights_only=True``）并切换至 ``eval()`` 模式。"""
    payload = torch.load(Path(path), map_location=torch.device(device), weights_only=True)
    if (
        not isinstance(payload, dict)
        or "metadata" not in payload
        or "actor_state_dict" not in payload
    ):
        raise ValueError(f"文件 '{path}' 不是合法的 microsat_ipac 发行权重格式。")
    meta = ReleaseMetadata.from_primitive_dict(payload["metadata"])
    actor = build_actor_from_metadata(meta).to(torch.device(device))
    actor.load_state_dict(payload["actor_state_dict"])
    actor.eval()
    return actor, meta


def save_train_checkpoint(
    path: str | Path,
    *,
    agent_state: dict[str, Any],
    metadata: ReleaseMetadata,
    global_step: int,
    best_eval_return: float,
    best_eval_stage: int = -1,
    curriculum_state: dict[str, Any] | None = None,
) -> Path:
    """保存完整断点续训快照（含 Critic / 优化器 / 课程进度，存放于 Git 忽略目录）。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "microsat_ipac_train_ckpt_v2",
        "metadata": metadata.to_primitive_dict(),
        "global_step": int(global_step),
        "best_eval_return": float(best_eval_return),
        "best_eval_stage": int(best_eval_stage),
        "curriculum_state": curriculum_state,
        "agent_state": agent_state,
    }
    torch.save(payload, out_path)
    return out_path


def load_train_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """安全加载完整断点续训快照（默认严格启用 ``weights_only=True``）。"""
    loaded: Any = torch.load(Path(path), map_location=torch.device(device), weights_only=True)
    if not isinstance(loaded, dict) or "agent_state" not in loaded:
        raise ValueError(f"文件 '{path}' 不是合法的训练检查点。")
    return loaded
