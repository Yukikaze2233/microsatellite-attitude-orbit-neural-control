"""Layer 3 仿真环境层：Gymnasium 6-DOF 姿轨观测环境、无量纲 FOV 奖励、域随机化与三阶段课程。"""

from microsat_ipac.envs.curriculum import (
    CurriculumScheduler,
    CurriculumStage,
    default_v2_curriculum,
)
from microsat_ipac.envs.factory import make_env_from_config
from microsat_ipac.envs.microsat_env import MicroSatEnv
from microsat_ipac.envs.randomizer import DomainRandomizer, EpisodeSample
from microsat_ipac.envs.rewards import CompositeReward, RewardWeights

__all__ = [
    "CompositeReward",
    "CurriculumScheduler",
    "CurriculumStage",
    "DomainRandomizer",
    "EpisodeSample",
    "MicroSatEnv",
    "RewardWeights",
    "default_v2_curriculum",
    "make_env_from_config",
]
