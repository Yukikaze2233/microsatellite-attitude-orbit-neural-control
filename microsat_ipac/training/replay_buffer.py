"""Layer 4 预分配连续内存经验回放池（支持隔离随机数流确定性采样）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

__all__ = [
    "ReplayBatch",
    "ReplayBuffer",
]


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    """小批量异策略训练张量数据包（已搬运至目标计算设备）。"""

    obs: Tensor
    actions: Tensor
    rewards: Tensor
    next_obs: Tensor
    dones: Tensor


class ReplayBuffer:
    """固定容量环形 NumPy ``float32`` 经验回放池（零 Python 列表碎片开销）。"""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int = 6) -> None:
        if capacity < 1 or obs_dim < 1 or act_dim < 1:
            raise ValueError("capacity / obs_dim / act_dim 必须均 >= 1。")
        self._capacity = int(capacity)
        self._obs_dim = int(obs_dim)
        self._act_dim = int(act_dim)
        self._ptr = 0
        self._size = 0

        self._obs: NDArray[np.float32] = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions: NDArray[np.float32] = np.zeros((capacity, act_dim), dtype=np.float32)
        self._rewards: NDArray[np.float32] = np.zeros((capacity, 1), dtype=np.float32)
        self._next_obs: NDArray[np.float32] = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._dones: NDArray[np.float32] = np.zeros((capacity, 1), dtype=np.float32)

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: ArrayLike,
        action: ArrayLike,
        reward: float,
        next_obs: ArrayLike,
        done: bool,
    ) -> None:
        """写入单条五元组经验；注意时间截断（truncated）时 ``done`` 应传 False。"""
        obs_arr = np.asarray(obs, dtype=np.float32)
        act_arr = np.asarray(action, dtype=np.float32)
        next_arr = np.asarray(next_obs, dtype=np.float32)
        if (
            obs_arr.shape != (self._obs_dim,)
            or act_arr.shape != (self._act_dim,)
            or next_arr.shape != (self._obs_dim,)
        ):
            raise ValueError(
                "回放池写入维度不匹配："
                f"obs={obs_arr.shape}, action={act_arr.shape}, next_obs={next_arr.shape}。"
            )
        idx = self._ptr
        self._obs[idx] = obs_arr
        self._actions[idx] = act_arr
        self._rewards[idx, 0] = float(reward)
        self._next_obs[idx] = next_arr
        self._dones[idx, 0] = 1.0 if done else 0.0

        self._ptr = (idx + 1) % self._capacity
        if self._size < self._capacity:
            self._size += 1

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device | str = "cpu",
    ) -> ReplayBatch:
        """使用独立 ``np.random.Generator`` 采样小批量张量并转移至指定设备。"""
        if self._size < 1:
            raise RuntimeError("经验回放池为空，无法采样。")
        if batch_size < 1:
            raise ValueError(f"batch_size 必须 >= 1，实际为 {batch_size}。")
        indices = rng.integers(0, self._size, size=batch_size)
        dev = torch.device(device)
        return ReplayBatch(
            obs=torch.as_tensor(self._obs[indices], dtype=torch.float32, device=dev),
            actions=torch.as_tensor(self._actions[indices], dtype=torch.float32, device=dev),
            rewards=torch.as_tensor(self._rewards[indices], dtype=torch.float32, device=dev),
            next_obs=torch.as_tensor(self._next_obs[indices], dtype=torch.float32, device=dev),
            dones=torch.as_tensor(self._dones[indices], dtype=torch.float32, device=dev),
        )
