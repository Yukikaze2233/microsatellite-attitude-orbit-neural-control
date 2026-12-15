"""Layer 0 核心类型别名（PEP 695）与地球引力/几何物理常量。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

type Vec3 = NDArray[np.float64]        # (3,) 三维实数矢量
type Quat4 = NDArray[np.float64]       # (4,) 标量在前 Hamilton 单位四元数 [q0, q1, q2, q3]
type Vec6 = NDArray[np.float64]        # (6,) 六维控制矢量 [Fx, Fy, Fz, taux, tauy, tauz]
type Vec13 = NDArray[np.float64]       # (13,) 6-DOF 状态矢量 [r_o(3), v_o(3), q_ob(4), omega_b(3)]
type Mat3 = NDArray[np.float64]        # (3, 3) 三阶实数矩阵
type Mat4x3 = NDArray[np.float64]      # (4, 3) 四元数运动学映射矩阵 Xi(q)
type Obs15 = NDArray[np.float32]       # (15,) 神经网络 15 维归一化观测矢量
type Obs18 = NDArray[np.float32]       # (18,) 含目标机动估计的 18 维归一化观测矢量
type Act6 = NDArray[np.float32]        # (6,) 神经网络归一化动作矢量 [-1, 1]^6
type DynamicsRHS = Callable[[float, Vec13], Vec13]

# WGS-84 地球中心引力常量、赤道半径与 J2 带谐系数（严格对齐开题报告表 1 与 ARCHITECTURE.md）
MU_EARTH: float = 3.986004418e14       # m^3 / s^2
R_EARTH: float = 6_378_137.0           # m
J2_EARTH: float = 1.08262668e-3        # 无量纲

__all__ = [
    "J2_EARTH",
    "MU_EARTH",
    "R_EARTH",
    "Act6",
    "DynamicsRHS",
    "Mat3",
    "Mat4x3",
    "Obs15",
    "Obs18",
    "Quat4",
    "Vec3",
    "Vec6",
    "Vec13",
]
