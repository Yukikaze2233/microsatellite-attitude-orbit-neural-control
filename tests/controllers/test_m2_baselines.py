"""M2 经典与优化基线控制器 T6 闭环验证套件（PD / SMC / OSQP-MPC + SafetyFilter + DualEciPlant）。"""

from __future__ import annotations

import math
import time
import unittest
from pathlib import Path

import numpy as np

# 导入 controllers 包触发 @register_controller 注册
import microsat_ipac.controllers as _controllers  # noqa: F401
from microsat_ipac.core.config import MicroSatConfig, ObservationConfig
from microsat_ipac.core.config_loader import load_config
from microsat_ipac.core.models import (
    ControlCommand,
    ReferencePose,
    State6DOF,
    compute_tracking_error,
)
from microsat_ipac.core.protocols import Controller, Plant, SafetyFilter
from microsat_ipac.core.quaternion import axis_angle_to_quat, quat_mul
from microsat_ipac.core.registry import build_controller, list_controllers
from microsat_ipac.dynamics.eci_dual import DualEciPlant
from microsat_ipac.dynamics.evasion import RuleBasedReactiveEvasion
from microsat_ipac.dynamics.plant import MicroSatPlant
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance
from microsat_ipac.guidance.trajectories import CWEllipseTrajectory

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _TorqueCapSafetyFilter:
    """用于验证控制器热插拔 SafetyFilter 钩子的轻量测试安全滤波器。"""

    def __init__(self, max_torque_nm: float = 0.005) -> None:
        self.max_torque_nm = max_torque_nm
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def filter(
        self,
        state: State6DOF,
        ref: ReferencePose,
        cmd_des: ControlCommand,
        t: float,
    ) -> ControlCommand:
        del state, ref, t
        self.calls += 1
        tau = np.clip(cmd_des.torque_b, -self.max_torque_nm, self.max_torque_nm)
        return ControlCommand(force_b=cmd_des.force_b, torque_b=tau)


def _run_closed_loop(
    controller: Controller,
    plant: Plant,
    guidance: CoupledLOSGuidance,
    initial_state: State6DOF,
    steps: int,
    obs_cfg: ObservationConfig,
) -> dict[str, float]:
    controller.reset()
    state = initial_state
    t = 0.0
    pos_errs: list[float] = []
    pt_errs_deg: list[float] = []
    observed_flags: list[bool] = []
    dt_ctrl = plant.config.timing.dt_ctrl
    delta_v = 0.0
    t_cpu_total = 0.0

    for _ in range(steps):
        ref = guidance.compute_reference(t, state)
        t0 = time.perf_counter()
        cmd = controller.compute(state, ref, t)
        t_cpu_total += time.perf_counter() - t0

        # 入口硬饱和核验
        limits = plant.config.actuators
        assert float(np.max(np.abs(cmd.force_b))) <= limits.force_max_n + 1e-12
        assert float(np.max(np.abs(cmd.torque_b))) <= limits.torque_max_nm + 1e-12

        delta_v += float(np.linalg.norm(cmd.force_b)) / plant.config.mass_kg * dt_ctrl
        state, t = plant.step_control(state, cmd, t)

        ref_next = guidance.compute_reference(t, state)
        err = compute_tracking_error(state, ref_next, boresight_b=plant.config.boresight_b)
        pos_errs.append(float(np.linalg.norm(err.e_r)))
        pt_errs_deg.append(math.degrees(err.pointing_err_rad))
        observed_flags.append(
            obs_cfg.is_observed(err.pointing_err_rad, float(np.linalg.norm(state.r_o)))
        )

    tail = max(1, steps // 5)
    return {
        "final_pos_m": float(np.mean(pos_errs[-tail:])),
        "final_pt_deg": float(np.mean(pt_errs_deg[-tail:])),
        "fov_retention": float(np.mean(observed_flags)),
        "tail_fov_retention": float(np.mean(observed_flags[-tail:])),
        "delta_v_mps": delta_v,
        "avg_cpu_ms": (t_cpu_total / steps) * 1000.0,
    }


def _make_baseline(algo_name: str, sat_cfg: MicroSatConfig) -> Controller:
    cfg = load_config(_REPO_ROOT / "configs" / "algo" / f"{algo_name}.yaml")
    return build_controller(algo_name, sat_cfg, cfg["algo"]["params"])


class TestM2Baselines(unittest.TestCase):
    """T6 经典基线控制器工厂注册、安全钩子、标称/饱和收敛与真实 ECI 规避验证。"""

    def setUp(self) -> None:
        self.cfg = MicroSatConfig()
        self.obs_cfg = ObservationConfig(
            fov_half_angle_deg=15.0, range_min_m=20.0, range_max_m=200.0
        )
        traj = CWEllipseTrajectory(
            mean_motion=self.cfg.orbit.mean_motion, semi_minor_m=50.0, semi_major_m=100.0
        )
        self.guidance = CoupledLOSGuidance(traj, orbit=self.cfg.orbit, use_state_los=True)

    def test_registry_and_yaml_construction(self) -> None:
        registered = list_controllers()
        for name in ("mpc", "pd", "smc"):
            self.assertIn(name, registered)
            ctrl = _make_baseline(name, self.cfg)
            self.assertIsInstance(ctrl, Controller)
            self.assertEqual(ctrl.name, name)

    def test_safety_filter_plugin_hook_on_all_baselines(self) -> None:
        nom = self.guidance.nominal_initial_state(0.0)
        q_pert = axis_angle_to_quat([0.0, 1.0, 0.0], math.radians(35.0))
        state = State6DOF(
            r_o=nom.r_o + np.array([5.0, -4.0, 2.0]),
            v_o=nom.v_o,
            q_ob=quat_mul(nom.q_ob, q_pert),
            omega_b=nom.omega_b,
        )
        ref = self.guidance.compute_reference(0.0, state)
        for name in ("pd", "smc", "mpc"):
            ctrl = _make_baseline(name, self.cfg)
            hook = _TorqueCapSafetyFilter(max_torque_nm=0.004)
            self.assertIsInstance(hook, SafetyFilter)
            ctrl.set_safety_filter(hook)  # type: ignore[attr-defined]
            ctrl.reset()
            cmd = ctrl.compute(state, ref, 0.0)
            self.assertEqual(hook.calls, 1)
            self.assertLessEqual(float(np.max(np.abs(cmd.torque_b))), 0.004 + 1e-12)

    def test_t6a_nominal_ellipse_convergence_pd_smc_mpc(self) -> None:
        nom = self.guidance.nominal_initial_state(0.0)
        q_pert = axis_angle_to_quat([0.3, -0.7, 0.6], math.radians(15.0))
        init_state = State6DOF(
            r_o=nom.r_o + np.array([3.0, -4.0, 2.0]),
            v_o=nom.v_o + np.array([0.02, -0.02, 0.01]),
            q_ob=quat_mul(nom.q_ob, q_pert),
            omega_b=nom.omega_b + np.array([0.01, -0.01, 0.005]),
        )
        for name in ("pd", "smc", "mpc"):
            ctrl = _make_baseline(name, self.cfg)
            plant = MicroSatPlant(config=self.cfg)
            metrics = _run_closed_loop(
                ctrl, plant, self.guidance, init_state, steps=600, obs_cfg=self.obs_cfg
            )
            self.assertLess(metrics["final_pos_m"], 0.6, f"{name} 稳态位置误差过大: {metrics}")
            self.assertLess(metrics["final_pt_deg"], 1.0, f"{name} 稳态指向误差过大: {metrics}")
            self.assertGreaterEqual(
                metrics["tail_fov_retention"], 0.99, f"{name} 末段脱锁: {metrics}"
            )

    def test_t6b_large_error_saturation_recovery(self) -> None:
        nom = self.guidance.nominal_initial_state(0.0)
        q_pert = axis_angle_to_quat([0.0, 0.6, 0.8], math.radians(75.0))
        init_state = State6DOF(
            r_o=nom.r_o + np.array([20.0, -18.0, 12.0]),
            v_o=nom.v_o + np.array([-0.1, 0.08, -0.05]),
            q_ob=quat_mul(nom.q_ob, q_pert),
            omega_b=nom.omega_b + np.array([0.04, -0.03, 0.02]),
        )
        for name in ("pd", "smc", "mpc"):
            ctrl = _make_baseline(name, self.cfg)
            plant = MicroSatPlant(config=self.cfg)
            metrics = _run_closed_loop(
                ctrl, plant, self.guidance, init_state, steps=750, obs_cfg=self.obs_cfg
            )
            self.assertLess(metrics["final_pos_m"], 1.5, f"{name} 饱和工况未收敛: {metrics}")
            self.assertLess(metrics["final_pt_deg"], 1.5, f"{name} 饱和工况指向未收敛: {metrics}")
            self.assertGreaterEqual(
                metrics["tail_fov_retention"], 0.99, f"{name} 末段未入视场: {metrics}"
            )

    def test_t6c_dual_eci_real_orbit_with_reactive_evasion(self) -> None:
        nom = self.guidance.nominal_initial_state(0.0)
        init_state = State6DOF(
            r_o=nom.r_o + np.array([2.0, -2.0, 1.0]),
            v_o=nom.v_o,
            q_ob=nom.q_ob,
            omega_b=nom.omega_b,
        )
        for name in ("pd", "smc", "mpc"):
            evasion = RuleBasedReactiveEvasion(
                accel_min_mps2=0.005, accel_max_mps2=0.012, start_s=20.0
            )
            plant = DualEciPlant(config=self.cfg, evasion=evasion, enable_j2=True)
            plant.reset_orbit(init_state, t0=0.0)
            ctrl = _make_baseline(name, self.cfg)
            metrics = _run_closed_loop(
                ctrl, plant, self.guidance, init_state, steps=400, obs_cfg=self.obs_cfg
            )
            # 在目标主动规避 + 真实 ECI J2 下保持稳定追踪且目标持续留在 15° 视场内
            self.assertLess(
                metrics["final_pt_deg"], 5.0, f"{name} 真实轨规避指向失稳: {metrics}"
            )
            self.assertGreater(
                metrics["fov_retention"], 0.90, f"{name} 真实轨视场保持率过低: {metrics}"
            )


if __name__ == "__main__":
    unittest.main()
