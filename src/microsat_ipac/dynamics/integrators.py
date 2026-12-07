"""Layer 1A 数值积分器模块：无状态纯函数式 RK4 与欧拉定步长推进器。

设计约束：
- 严格遵循 `core.protocols.Integrator` 协议；
- 严禁在积分器内部调用任何控制器或持有可变控制状态（封堵参考仓库 RK4 子步内嵌 PID 的 5× K_i 缺陷）；
- 可选提供每步结束后的纯函数状态投影回调（如单位四元数归一化与符号连续性保持），
  绝不在 RK4 中间级（k2/k3/k4）破坏 4 阶局部截断精度。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from microsat_ipac.core.quaternion import quat_normalize
from microsat_ipac.core.types import DynamicsRHS, Quat4, Vec13

type PostStepHook = Callable[[Vec13], Vec13]

__all__ = [
    "EulerIntegrator",
    "PostStepHook",
    "RK4Integrator",
    "project_state_quaternion",
]


def _validate_dt(dt: float) -> float:
    dt_val = float(dt)
    if not math.isfinite(dt_val):
        raise ValueError(f"积分步长 dt 必须为有限实数，实际为 {dt!r}。")
    return dt_val


def project_state_quaternion(
    y: Vec13,
    *,
    q_prev: Quat4 | None = None,
    quat_slice: slice = slice(6, 10),
) -> Vec13:
    """将 13 维状态向量中的四元数分量投影到单位球面并可选保持符号连续性。

    Args:
        y: 13 维状态向量 `[r_o(3), v_o(3), q_ob(4), omega_b(3)]`。
        q_prev: 上一时刻单位四元数；若提供且点积为负则翻转符号以维持轨迹连续性。
        quat_slice: 四元数在状态向量中的切片范围，默认 `slice(6, 10)`。

    Returns:
        不修改输入数组的新 `float64` 状态向量。
    """
    y_out = np.array(y, dtype=np.float64, copy=True)
    q_unit = quat_normalize(y_out[quat_slice])
    if q_prev is not None and float(np.dot(q_unit, q_prev)) < 0.0:
        q_unit = -q_unit
    y_out[quat_slice] = q_unit
    return y_out


@dataclass(frozen=True, slots=True)
class RK4Integrator:
    """经典 4 阶定步长龙格-库塔（Runge-Kutta 4）无状态积分器。

    Attributes:
        post_step: 每完成一个完整 RK4 步后的可选纯函数投影回调（例如四元数单位化）。
    """

    post_step: PostStepHook | None = None

    def step(self, rhs: DynamicsRHS, t: float, y: Vec13, dt: float) -> Vec13:
        """执行单步经典 RK4 数值推进（无副作用，不原地修改 `y`）。

        Args:
            rhs: 动力学右端函数 `f(t, y) -> y_dot`。
            t: 当前仿真时刻 [s]。
            y: 当前 13 维状态向量。
            dt: 物理积分步长 [s]。

        Returns:
            推进至 `t + dt` 后的新状态向量。
        """
        h = _validate_dt(dt)
        y0 = np.asarray(y, dtype=np.float64)
        half_h = 0.5 * h

        k1 = np.asarray(rhs(t, y0), dtype=np.float64)
        k2 = np.asarray(rhs(t + half_h, y0 + half_h * k1), dtype=np.float64)
        k3 = np.asarray(rhs(t + half_h, y0 + half_h * k2), dtype=np.float64)
        k4 = np.asarray(rhs(t + h, y0 + h * k3), dtype=np.float64)

        y_next = y0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if self.post_step is not None:
            return self.post_step(y_next)
        return y_next


@dataclass(frozen=True, slots=True)
class EulerIntegrator:
    """一阶显式前向欧拉无状态积分器（仅用于对照教学、阶数验证与快速调试）。

    Attributes:
        post_step: 每步结束后的可选纯函数投影回调。
    """

    post_step: PostStepHook | None = None

    def step(self, rhs: DynamicsRHS, t: float, y: Vec13, dt: float) -> Vec13:
        """执行单步显式欧拉数值推进（无副作用，不原地修改 `y`）。

        Args:
            rhs: 动力学右端函数 `f(t, y) -> y_dot`。
            t: 当前仿真时刻 [s]。
            y: 当前 13 维状态向量。
            dt: 物理积分步长 [s]。

        Returns:
            推进至 `t + dt` 后的新状态向量。
        """
        h = _validate_dt(dt)
        y0 = np.asarray(y, dtype=np.float64)
        k1 = np.asarray(rhs(t, y0), dtype=np.float64)
        y_next = y0 + h * k1
        if self.post_step is not None:
            return self.post_step(y_next)
        return y_next
