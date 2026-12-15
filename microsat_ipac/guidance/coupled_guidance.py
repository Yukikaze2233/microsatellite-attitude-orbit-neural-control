"""姿轨耦合实时目标视线制导律 `CoupledLOSGuidance`（实现 `GuidanceLaw` Protocol）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from microsat_ipac.core.config import MicroSatConfig, OrbitConfig
from microsat_ipac.core.models import ReferencePose, State6DOF
from microsat_ipac.guidance.pointing import TriadLOSPointing
from microsat_ipac.guidance.trajectories import (
    CWEllipseTrajectory,
    OrbitalTrajectory,
    SpaceCircleTrajectory,
    StationKeepingTrajectory,
    TargetManeuverTrajectory,
)


class CoupledLOSGuidance:
    """组合相对轨道参考轨迹与解析 TRIAD 视线指向的 6-DOF 姿轨耦合制导律。

    同时提供：
    - ``evaluate(t) -> ReferencePose``：沿参考轨道解析生成六自由度参考位姿、角速度与角加速度；
    - ``compute_reference(t, state) -> ReferencePose``：实现 ``GuidanceLaw`` Protocol；
    - ``nominal_initial_state(t0=0.0) -> State6DOF``：返回参考轨迹在 ``t0`` 时刻的零误差标称初态；
    - ``reset(rng=None)``：重置制导器内部状态。
    """

    __slots__ = ("pointing", "trajectory", "use_state_los")

    def __init__(
        self,
        trajectory: OrbitalTrajectory,
        pointing: TriadLOSPointing | None = None,
        *,
        orbit: OrbitConfig | None = None,
        use_state_los: bool = False,
    ) -> None:
        self.trajectory: OrbitalTrajectory = trajectory
        if pointing is not None:
            self.pointing: TriadLOSPointing = pointing
        else:
            orb = orbit if orbit is not None else OrbitConfig()
            self.pointing = TriadLOSPointing.from_orbit(orb)
        self.use_state_los: bool = bool(use_state_los)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """重置制导律状态（当前解析制导律无内部可变状态，保持确定性幂等）。"""
        _ = rng

    def evaluate(self, t: float) -> ReferencePose:
        """解析评估时刻 ``t`` 的期望六自由度参考位姿 ``ReferencePose``。"""
        sample = self.trajectory.evaluate(t)
        pt = self.pointing.compute(sample.r_d, sample.v_d, sample.a_d)
        return ReferencePose(
            r_d=sample.r_d,
            v_d=sample.v_d,
            a_d=sample.a_d,
            q_d=pt.q_d,
            omega_d=pt.omega_d,
            alpha_d=pt.alpha_d,
        )

    def compute_reference(self, t: float, state: State6DOF) -> ReferencePose:
        """实现 ``GuidanceLaw`` Protocol：返回时刻 ``t`` 的期望参考位姿。"""
        if not self.use_state_los:
            return self.evaluate(t)

        sample = self.trajectory.evaluate(t)
        if float(np.linalg.norm(state.r_o)) > 1e-6:
            pt = self.pointing.compute(state.r_o, state.v_o, sample.a_d)
        else:
            pt = self.pointing.compute(sample.r_d, sample.v_d, sample.a_d)
        return ReferencePose(
            r_d=sample.r_d,
            v_d=sample.v_d,
            a_d=sample.a_d,
            q_d=pt.q_d,
            omega_d=pt.omega_d,
            alpha_d=pt.alpha_d,
        )

    def nominal_initial_state(self, t0: float = 0.0) -> State6DOF:
        """返回时刻 ``t0``（默认 0.0 s）处严格零跟踪误差的标称初始六自由度状态。"""
        ref0 = self.evaluate(t0)
        return State6DOF(
            r_o=ref0.r_d,
            v_o=ref0.v_d,
            q_ob=ref0.q_d,
            omega_b=ref0.omega_d,
        )

    @classmethod
    def from_config(
        cls,
        sat_cfg: MicroSatConfig,
        guidance_cfg: Mapping[str, Any] | None = None,
    ) -> CoupledLOSGuidance:
        """根据卫星配置与 YAML ``guidance`` 配置段通过 ``match/case`` 装配耦合制导律。"""
        cfg = guidance_cfg if guidance_cfg is not None else {}
        traj_type = str(cfg.get("trajectory_type", "cw_ellipse")).strip().lower()
        n = sat_cfg.orbit.mean_motion

        trajectory: OrbitalTrajectory
        match traj_type:
            case "cw_ellipse":
                trajectory = CWEllipseTrajectory(
                    mean_motion=n,
                    semi_minor_m=float(cfg.get("semi_minor_m", 50.0)),
                    out_of_plane_m=float(cfg.get("out_of_plane_m", 0.0)),
                    phase_rad=float(cfg.get("phase_rad", 0.0)),
                    z_phase_rad=float(cfg.get("z_phase_rad", 0.0)),
                    y_center_m=float(cfg.get("y_center_m", 0.0)),
                    semi_major_m=(
                        float(cfg["semi_major_m"]) if "semi_major_m" in cfg else None
                    ),
                )
            case "station_keeping":
                trajectory = StationKeepingTrajectory(
                    position_o_m=cfg.get("station_keeping_point_o_m", (-50.0, 0.0, 0.0)),
                )
            case "space_circle":
                trajectory = SpaceCircleTrajectory(
                    radius_m=float(cfg.get("radius_m", 50.0)),
                    omega_rad_s=float(cfg.get("omega_rad_s", n)),
                    inclination_rad=float(cfg.get("inclination_rad", np.pi / 3.0)),
                    ascending_node_rad=float(cfg.get("ascending_node_rad", 0.0)),
                    phase_rad=float(cfg.get("phase_rad", 0.0)),
                    center_o_m=cfg.get("center_o_m", (0.0, 0.0, 0.0)),
                )
            case "target_maneuver":
                base = CWEllipseTrajectory(
                    mean_motion=n,
                    semi_minor_m=float(cfg.get("semi_minor_m", 50.0)),
                    out_of_plane_m=float(cfg.get("out_of_plane_m", 0.0)),
                    phase_rad=float(cfg.get("phase_rad", 0.0)),
                )
                trajectory = TargetManeuverTrajectory(
                    base_trajectory=base,
                    maneuver_start_s=float(cfg.get("maneuver_start_s", 40.0)),
                    maneuver_duration_s=float(cfg.get("maneuver_duration_s", 30.0)),
                    maneuver_accel_o=cfg.get("maneuver_accel_o", (0.004, 0.008, -0.003)),
                    smooth_ramp_s=float(cfg.get("smooth_ramp_s", 0.0)),
                )
            case _:
                raise ValueError(f"不支持的参考轨迹类型 '{traj_type}'。")

        pointing = TriadLOSPointing(
            mean_motion=n,
            boresight_b=sat_cfg.payload_boresight_b,
            auxiliary_axis_o=cfg.get("auxiliary_axis_o", (0.0, 0.0, 1.0)),
            collinear_tol=float(cfg.get("collinear_tol", 1e-6)),
        )
        return cls(
            trajectory=trajectory,
            pointing=pointing,
            use_state_los=bool(cfg.get("use_state_los", False)),
        )


__all__ = [
    "CoupledLOSGuidance",
]
