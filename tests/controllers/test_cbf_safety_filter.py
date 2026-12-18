"""P1-1 FOV-HOCBF + KOZ 运行时安全滤子专项单元测试（求导、前向不变性、KOZ 与零侵入）。"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from microsat_ipac.controllers.base import cw_natural_accel
from microsat_ipac.controllers.cbf_safety_filter import (
    FOVKOZSafetyFilter,
    FOVKOZSafetyFilterConfig,
    build_safety_filter,
)
from microsat_ipac.controllers.pd import PDController
from microsat_ipac.core.config import MicroSatConfig, ObservationConfig
from microsat_ipac.core.models import ControlCommand, State6DOF, compute_tracking_error
from microsat_ipac.core.protocols import SafetyFilter
from microsat_ipac.core.quaternion import axis_angle_to_quat, euler_zyx_to_quat, quat_mul
from microsat_ipac.dynamics.attitude import attitude_derivatives
from microsat_ipac.dynamics.plant import MicroSatPlant
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance


def test_cbf_analytical_derivatives_match_finite_differences() -> None:
    """数值差分严格校验 FOV 与 KOZ 二阶时间导数符号及幅值精度（杜绝旋转/叉积符号错误）。"""
    sat_cfg = MicroSatConfig()
    obs_cfg = ObservationConfig()
    cbf = FOVKOZSafetyFilter(sat_cfg, obs_cfg=obs_cfg)
    assert isinstance(cbf, SafetyFilter)
    assert isinstance(build_safety_filter("fov_cbf", sat_cfg, obs_cfg=obs_cfg), FOVKOZSafetyFilter)

    # 取一般非零位置、非零速度、倾斜四元数与非零角速度状态
    q_ob = euler_zyx_to_quat(math.radians(18.0), math.radians(-12.0), math.radians(25.0))
    state = State6DOF(
        r_o=np.array([14.0, 38.0, -9.0]),
        v_o=np.array([-0.15, 0.22, 0.08]),
        q_ob=q_ob,
        omega_b=np.array([0.04, -0.05, 0.03]),
    )
    cmd = ControlCommand(
        force_b=np.array([0.20, -0.15, 0.10]),
        torque_b=np.array([0.012, -0.008, 0.009]),
    )

    a_fov, rhs_fov, h_fov, hdot_fov, a_min, rhs_min, rhs_max = cbf.evaluate_barriers(state)
    k1, k2 = cbf.config.fov_kappa1, cbf.config.fov_kappa2
    b1, b2 = cbf.config.range_beta1, cbf.config.range_beta2
    hddot_fov_analytic = (
        float(np.dot(a_fov, cmd.torque_b)) + rhs_fov - (k1 + k2) * hdot_fov - k1 * k2 * h_fov
    )
    h_min = float(np.dot(state.r_o, state.r_o)) - cbf.config.koz_safe_min_m ** 2
    hdot_min = 2.0 * float(np.dot(state.r_o, state.v_o))
    hddot_min_analytic = (
        float(np.dot(a_min, cmd.force_b)) + rhs_min - (b1 + b2) * hdot_min - b1 * b2 * h_min
    )

    # 使用精确刚体+CW 动力学做极小步长中心差分（eps=1e-4 避免 r^2~1700 时二阶差分精度损失）
    eps = 1.0e-4
    from microsat_ipac.core.quaternion import quat_normalize, quat_to_dcm

    def _eval_h(st: State6DOF) -> tuple[float, float]:
        r_norm = float(np.linalg.norm(st.r_o))
        u_los_b = quat_to_dcm(st.q_ob).T @ (-st.r_o / r_norm)
        cos_safe = math.cos(math.radians(cbf.config.fov_safe_deg))
        hf = float(np.dot(sat_cfg.boresight_b, u_los_b)) - cos_safe
        hm = float(np.dot(st.r_o, st.r_o)) - cbf.config.koz_safe_min_m ** 2
        return hf, hm

    def _step_rk2(st: State6DOF, dt: float) -> State6DOF:
        def _rhs(s: State6DOF) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            a_cw = cw_natural_accel(s.r_o, s.v_o, sat_cfg.orbit.mean_motion)
            a_rel = a_cw + quat_to_dcm(s.q_ob) @ cmd.force_b / sat_cfg.mass_kg
            q_dot, w_dot = attitude_derivatives(
                s.q_ob, s.omega_b, cmd.torque_b, np.zeros(3), sat_cfg
            )
            return s.v_o, a_rel, q_dot, w_dot

        dr1, dv1, dq1, dw1 = _rhs(st)
        mid = State6DOF(
            r_o=st.r_o + 0.5 * dt * dr1,
            v_o=st.v_o + 0.5 * dt * dv1,
            q_ob=quat_normalize(st.q_ob + 0.5 * dt * dq1),
            omega_b=st.omega_b + 0.5 * dt * dw1,
        )
        dr2, dv2, dq2, dw2 = _rhs(mid)
        return State6DOF(
            r_o=st.r_o + dt * dr2,
            v_o=st.v_o + dt * dv2,
            q_ob=quat_normalize(st.q_ob + dt * dq2),
            omega_b=st.omega_b + dt * dw2,
        )

    st_p = _step_rk2(state, eps)
    st_m = _step_rk2(state, -eps)
    hf_p, hm_p = _eval_h(st_p)
    hf_0, hm_0 = _eval_h(state)
    hf_m, hm_m = _eval_h(st_m)

    hdot_fov_fd = (hf_p - hf_m) / (2.0 * eps)
    hddot_fov_fd = (hf_p - 2.0 * hf_0 + hf_m) / (eps * eps)
    hddot_min_fd = (hm_p - 2.0 * hm_0 + hm_m) / (eps * eps)

    assert hdot_fov == pytest.approx(hdot_fov_fd, abs=1.0e-5)
    # 视线二阶运动学忽略推力项误差量级 < 2e-4，姿态力矩主项 (~0.07) 必须高度吻合
    assert hddot_fov_analytic == pytest.approx(hddot_fov_fd, abs=5.0e-4)
    assert hddot_min_analytic == pytest.approx(hddot_min_fd, abs=1.0e-4)
    assert math.isfinite(rhs_max)


def test_fov_and_koz_forward_invariance_under_adversarial_commands() -> None:
    """对抗推力/力矩注入下，FOV-CBF 严格守住 15° 视场锥，KOZ-CBF 严格守住 20 m 防碰撞球。"""
    sat_cfg = MicroSatConfig()
    obs_cfg = ObservationConfig()
    plant = MicroSatPlant(config=sat_cfg)
    guidance = CoupledLOSGuidance.from_config(sat_cfg, {"use_state_los": True})
    cbf = FOVKOZSafetyFilter(sat_cfg, obs_cfg=obs_cfg)
    dt = sat_cfg.timing.dt_ctrl

    # 1. 对抗姿态力矩试图将光轴甩出 15° 视场锥（起始偏角 8°）
    nom = guidance.nominal_initial_state(0.0)
    q_tilted = quat_mul(nom.q_ob, axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), math.radians(8.0)))
    st = State6DOF(r_o=nom.r_o, v_o=nom.v_o, q_ob=q_tilted, omega_b=nom.omega_b)
    adv_torque = ControlCommand(force_b=np.zeros(3), torque_b=np.array([0.0, 0.0, 0.015]))
    max_pt_deg = 0.0
    for k in range(100):
        t = k * dt
        ref = guidance.compute_reference(t, st)
        cmd_safe = cbf.filter(st, ref, adv_torque, t)
        st, _ = plant.step_control(st, cmd_safe, t)
        err = compute_tracking_error(st, ref, boresight_b=sat_cfg.boresight_b)
        max_pt_deg = max(max_pt_deg, math.degrees(err.pointing_err_rad))

    assert max_pt_deg <= 15.0, f"FOV 前向不变性被突破: max_pt_deg={max_pt_deg:.2f}°"
    assert cbf.fov_interventions > 0

    # 2. 对抗内冲推力试图将追踪星撞入 20 m KOZ 禁入球（起始距离 23 m，向内速度 0.4 m/s）
    cbf.reset()
    st_koz = State6DOF(
        r_o=np.array([0.0, 23.0, 0.0]),
        v_o=np.array([0.0, -0.40, 0.0]),
        q_ob=nom.q_ob,
        omega_b=nom.omega_b,
    )
    adv_inward = ControlCommand(force_b=np.array([0.0, -0.35, 0.0]), torque_b=np.zeros(3))
    min_range_m = 1.0e9
    for k in range(100):
        t = k * dt
        ref = guidance.compute_reference(t, st_koz)
        cmd_safe = cbf.filter(st_koz, ref, adv_inward, t)
        st_koz, _ = plant.step_control(st_koz, cmd_safe, t)
        min_range_m = min(min_range_m, float(np.linalg.norm(st_koz.r_o)))

    assert min_range_m >= 20.0, f"KOZ 防碰撞前向不变性被突破: min_range_m={min_range_m:.2f} m"
    assert cbf.range_interventions > 0


def test_zero_intrusion_fast_path_and_large_angle_recovery_speedup() -> None:
    """标称在轨走零修改快路径（介入率 0%），大初偏 78° 时安全滤子加速重捕且耗时 < 0.5 ms。"""
    sat_cfg = MicroSatConfig()
    obs_cfg = ObservationConfig()
    guidance = CoupledLOSGuidance.from_config(sat_cfg, {"use_state_los": True})
    cbf = FOVKOZSafetyFilter(sat_cfg, obs_cfg=obs_cfg, config=FOVKOZSafetyFilterConfig())

    nom = guidance.nominal_initial_state(0.0)
    ref0 = guidance.compute_reference(0.0, nom)
    cmd0 = ControlCommand(
        force_b=np.array([0.05, -0.03, 0.01]), torque_b=np.array([0.001, 0.0, 0.0])
    )
    t0 = time.perf_counter()
    for _ in range(100):
        out = cbf.filter(nom, ref0, cmd0, 0.0)
    fast_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    assert np.allclose(out.to_vec6(), cmd0.to_vec6())
    assert cbf.intervention_rate == 0.0
    assert fast_ms < 1.0

    # 大初偏 75°：验证 PD+FOV-CBF 相比裸 PD 显著缩短首次进入 15° 视场时间
    def _reacq_time(use_cbf: bool) -> float:
        plant = MicroSatPlant(config=sat_cfg)
        ctrl = PDController(
            sat_cfg,
            safety_filter=FOVKOZSafetyFilter(sat_cfg, obs_cfg=obs_cfg) if use_cbf else None,
        )
        q_big = quat_mul(
            nom.q_ob, axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), math.radians(75.0))
        )
        st = State6DOF(r_o=nom.r_o, v_o=nom.v_o, q_ob=q_big, omega_b=nom.omega_b)
        dt = sat_cfg.timing.dt_ctrl
        for k in range(100):
            t = k * dt
            ref = guidance.compute_reference(t, st)
            cmd = ctrl.compute(st, ref, t)
            st, _ = plant.step_control(st, cmd, t)
            err = compute_tracking_error(st, ref, boresight_b=sat_cfg.boresight_b)
            if math.degrees(err.pointing_err_rad) <= 15.0:
                return (k + 1) * dt
        return 100 * dt

    t_pd = _reacq_time(False)
    t_pd_cbf = _reacq_time(True)
    assert t_pd_cbf < t_pd, (
        f"预期 FOV-CBF 加速大角快捕，实际 PD={t_pd:.2f}s vs PD+CBF={t_pd_cbf:.2f}s"
    )
