"""Layer 2 控制器模板基类与共享动力学前馈工具（零冗余、统一安全滤波钩子与硬限幅）。"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.models import (
    ControlCommand,
    ReferencePose,
    State6DOF,
    TrackingError,
    compute_tracking_error,
)
from microsat_ipac.core.protocols import SafetyFilter
from microsat_ipac.core.quaternion import quat_to_dcm
from microsat_ipac.core.types import Vec3

__all__ = [
    "BaseController",
    "as_gain_vec3",
    "cw_natural_accel",
    "reference_feedforward",
]


def as_gain_vec3(value: float | Sequence[float] | ArrayLike, name: str) -> Vec3:
    """将标量或三元序列增益规范为只读 ``float64 (3,)`` 非负增益矢量。"""
    if isinstance(value, bool):
        raise ValueError(f"增益参数 '{name}' 不能为布尔值。")
    if isinstance(value, int | float):
        scalar = float(value)
        if not math.isfinite(scalar) or scalar < 0.0:
            raise ValueError(f"增益参数 '{name}' 必须为有限非负数，实际为 {scalar}。")
        arr = np.full(3, scalar, dtype=np.float64)
    else:
        arr = np.array(value, dtype=np.float64, copy=True)
        if arr.shape != (3,):
            raise ValueError(f"增益参数 '{name}' 必须为标量或 (3,) 序列，实际为 {arr.shape}。")
        if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr < 0.0)):
            raise ValueError(f"增益参数 '{name}' 分量必须均为有限非负数。")
    arr.setflags(write=False)
    return arr


def cw_natural_accel(r_o: Vec3, v_o: Vec3, mean_motion: float) -> Vec3:
    """计算 R-V-H LVLH 轨道系下的 C-W 自然相对加速度 [m/s^2]。"""
    n = float(mean_motion)
    return np.array(
        [
            3.0 * n * n * float(r_o[0]) + 2.0 * n * float(v_o[1]),
            -2.0 * n * float(v_o[0]),
            -n * n * float(r_o[2]),
        ],
        dtype=np.float64,
    )


def reference_feedforward(
    state: State6DOF,
    ref: ReferencePose,
    err: TrackingError,
    sat_cfg: MicroSatConfig,
    *,
    use_cw_feedforward: bool = True,
) -> tuple[Vec3, Vec3]:
    """计算轨道前馈力（LVLH 系）与姿态陀螺/期望角加速度前馈力矩（本体系）。"""
    if use_cw_feedforward:
        a_cw = cw_natural_accel(state.r_o, state.v_o, sat_cfg.orbit.mean_motion)
        f_ff_o = sat_cfg.mass_kg * (ref.a_d - a_cw)
    else:
        f_ff_o = sat_cfg.mass_kg * ref.a_d

    c_e = quat_to_dcm(err.q_e)
    omega_d_b = c_e.T @ ref.omega_d
    alpha_d_b = c_e.T @ ref.alpha_d - np.cross(err.omega_e, omega_d_b)
    gyro = np.cross(state.omega_b, sat_cfg.inertia @ state.omega_b)
    tau_ff_b = gyro + sat_cfg.inertia @ alpha_d_b
    return f_ff_o, tau_ff_b


class BaseController(ABC):
    """全控制器共享模板基类：统一收口误差真源、可选 ``SafetyFilter`` 钩子与硬饱和裁剪。"""

    def __init__(
        self,
        sat_cfg: MicroSatConfig,
        *,
        name: str,
        safety_filter: SafetyFilter | None = None,
    ) -> None:
        self._sat_cfg = sat_cfg
        self._name = name
        self._safety_filter = safety_filter

    @property
    def name(self) -> str:
        return self._name

    @property
    def sat_cfg(self) -> MicroSatConfig:
        return self._sat_cfg

    @property
    def safety_filter(self) -> SafetyFilter | None:
        return self._safety_filter

    def set_safety_filter(self, safety_filter: SafetyFilter | None) -> None:
        """热插拔运行时安全滤波器（如后续 CBF-RTA 扩展），无需改动控制器内部律。"""
        self._safety_filter = safety_filter

    def reset(self) -> None:
        """重置控制器内部状态及已挂载的安全滤波器（子类覆写时请调用 ``super().reset()``）。"""
        if self._safety_filter is not None:
            self._safety_filter.reset()

    @abstractmethod
    def _compute_raw(
        self,
        state: State6DOF,
        ref: ReferencePose,
        err: TrackingError,
        t: float,
    ) -> ControlCommand:
        """子类核心控制律：由唯一误差真源计算限幅前的 6 维控制指令。"""

    def compute(self, state: State6DOF, ref: ReferencePose, t: float) -> ControlCommand:
        """模板方法：唯一误差真源 → 子类控制律 → 可选安全滤波 → 执行器硬饱和裁剪。"""
        err = compute_tracking_error(state, ref, boresight_b=self._sat_cfg.boresight_b)
        cmd = self._compute_raw(state, ref, err, t)
        if self._safety_filter is not None:
            cmd = self._safety_filter.filter(state, ref, cmd, t)
        return cmd.clip(self._sat_cfg.actuators)
