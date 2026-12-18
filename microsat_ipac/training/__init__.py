"""Layer 4 训练与策略推理层：轻量 MLP、SAC/TD3、经验回放池、双轨检查点与策略控制器。"""

from microsat_ipac.training.agents import AgentConfig, RLAgent, SACAgent, TD3Agent, polyak_update
from microsat_ipac.training.checkpoint import (
    ReleaseMetadata,
    build_actor_from_metadata,
    load_release_actor,
    load_train_checkpoint,
    save_release_actor,
    save_train_checkpoint,
)
from microsat_ipac.training.networks import (
    DecoupledSquashedGaussianActor,
    DeterministicActor,
    MLPBackbone,
    PolicyActor,
    SquashedGaussianActor,
    TwinQCritic,
    obs_to_tensor,
)
from microsat_ipac.training.policy_controller import PolicyController
from microsat_ipac.training.replay_buffer import ReplayBatch, ReplayBuffer
from microsat_ipac.training.trainer import OffPolicyTrainer, TrainerConfig

__all__ = [
    "AgentConfig",
    "DecoupledSquashedGaussianActor",
    "DeterministicActor",
    "MLPBackbone",
    "OffPolicyTrainer",
    "PolicyActor",
    "PolicyController",
    "RLAgent",
    "ReleaseMetadata",
    "ReplayBatch",
    "ReplayBuffer",
    "SACAgent",
    "SquashedGaussianActor",
    "TD3Agent",
    "TrainerConfig",
    "TwinQCritic",
    "build_actor_from_metadata",
    "load_release_actor",
    "load_train_checkpoint",
    "obs_to_tensor",
    "polyak_update",
    "save_release_actor",
    "save_train_checkpoint",
]
