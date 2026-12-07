"""基于 `np.random.SeedSequence` 的 5 路确定性隔离随机数管理器。"""

from __future__ import annotations

import random

import numpy as np

STREAM_NAMES: tuple[str, str, str, str, str] = (
    "train_env",
    "eval_env",
    "agent",
    "buffer",
    "python_random",
)


class SeedManager:
    """由单一 ``root_seed`` 派生 5 路统计独立、完全可复现的随机数流。

    严格遵循 ARCHITECTURE.md 第 4.3 节④规范：
    通过 ``np.random.SeedSequence(root_seed).spawn(5)`` 独立派生：
    1. ``train_env_rng``: 训练环境与域随机化流（``np.random.Generator``）
    2. ``eval_env_rng``: 验证/评测环境与蒙特卡洛流（``np.random.Generator``）
    3. ``agent_rng``: 策略探索与算法随机流（``np.random.Generator``）
    4. ``buffer_rng``: 经验回放缓冲区采样流（``np.random.Generator``）
    5. ``python_random``: Python 标准库隔离随机流（``random.Random``），
       同步提供独立 ``misc_rng`` 与确定性整数种子 ``torch_seed`` / ``python_seed``。
    """

    __slots__ = (
        "_root_seed",
        "_root_seq",
        "agent_rng",
        "buffer_rng",
        "child_sequences",
        "eval_env_rng",
        "python_random",
        "python_seed",
        "torch_seed",
        "train_env_rng",
    )

    def __init__(self, root_seed: int = 42) -> None:
        if isinstance(root_seed, bool) or not isinstance(root_seed, int):
            raise TypeError(f"root_seed 必须为非负整数，实际为 {type(root_seed).__name__}。")
        if root_seed < 0:
            raise ValueError(f"root_seed 不能为负数，实际为 {root_seed}。")

        self._root_seed: int = root_seed
        self._root_seq = np.random.SeedSequence(root_seed)
        spawned = self._root_seq.spawn(5)
        self.child_sequences: tuple[np.random.SeedSequence, ...] = tuple(spawned)

        self.train_env_rng: np.random.Generator = np.random.default_rng(spawned[0])
        self.eval_env_rng: np.random.Generator = np.random.default_rng(spawned[1])
        self.agent_rng: np.random.Generator = np.random.default_rng(spawned[2])
        self.buffer_rng: np.random.Generator = np.random.default_rng(spawned[3])

        self.python_seed: int = int(spawned[4].generate_state(1, dtype=np.uint64)[0])
        self.python_random: random.Random = random.Random(self.python_seed)
        self.torch_seed: int = int(spawned[2].generate_state(1, dtype=np.uint32)[0])

    @property
    def root_seed(self) -> int:
        """根随机种子。"""
        return self._root_seed

    @property
    def streams(self) -> dict[str, np.random.Generator | random.Random]:
        """返回 5 路独立随机流的只读字典快照。"""
        return {
            "train_env": self.train_env_rng,
            "eval_env": self.eval_env_rng,
            "agent": self.agent_rng,
            "buffer": self.buffer_rng,
            "python_random": self.python_random,
        }

    def spawn_generators(self, count: int) -> list[np.random.Generator]:
        """从根 ``SeedSequence`` 动态派生额外的独立 NumPy ``Generator`` 流（用于 MC 批量评测）。"""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count 必须为正整数，实际为 {count}。")
        return [np.random.default_rng(seq) for seq in self._root_seq.spawn(count)]

    @classmethod
    def from_seed(cls, root_seed: int) -> SeedManager:
        """工厂方法：按指定根种子构造全新 ``SeedManager``。"""
        return cls(root_seed=root_seed)


__all__ = [
    "STREAM_NAMES",
    "SeedManager",
]
