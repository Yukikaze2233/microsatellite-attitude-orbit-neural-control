"""独立策略与经典基线闭环推理、测速及轨迹导出 CLI（兼容 LVLH 与真实 ECI 双星底座）。

示例用法：
    python scripts/infer_policy.py --controller rl_policy \
        --checkpoint results/sac_residual_v2_s42/best_actor.pt \
        --scenario configs/scenarios/s4_evasive_eci.yaml --orbit-model dual_eci --duration 60
    python scripts/infer_policy.py --controller pd \
        --scenario configs/scenarios/s1_nominal.yaml --save-npz /tmp/pd_s1.npz
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import microsat_ipac.controllers as _controllers  # noqa: F401
from microsat_ipac.core.config import MicroSatConfig, ObservationConfig
from microsat_ipac.core.config_loader import load_config, parse_physical_config
from microsat_ipac.core.models import State6DOF, compute_tracking_error
from microsat_ipac.core.protocols import Controller, DisturbanceModel, EvasionPolicy, Plant
from microsat_ipac.core.quaternion import euler_zyx_to_quat, quat_mul
from microsat_ipac.core.registry import build_controller
from microsat_ipac.dynamics.disturbances import (
    CompositeDisturbance,
    GravityGradientDisturbance,
    J2RelativeDisturbance,
    PeriodicExternalDisturbance,
    TargetManeuverDisturbance,
    ZeroDisturbance,
)
from microsat_ipac.dynamics.eci_dual import DualEciPlant
from microsat_ipac.dynamics.evasion import (
    CompositeEvasion,
    EvasionDisturbance,
    NullEvasion,
    PulsedEvasion,
    PulseWindow,
    RuleBasedReactiveEvasion,
    WeavingEvasion,
)
from microsat_ipac.dynamics.plant import MicroSatPlant
from microsat_ipac.guidance.coupled_guidance import CoupledLOSGuidance

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _as_vec3_tuple(raw: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if raw is None:
        return default
    if isinstance(raw, int | float) and not isinstance(raw, bool):
        val = float(raw)
        return (val, val, val)
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray) and len(raw) == 3:
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    raise ValueError(f"期望 3 元序列或标量，实际收到: {raw!r}")


def _build_initial_state(
    guidance: CoupledLOSGuidance,
    init_err: Mapping[str, Any],
) -> State6DOF:
    nom = guidance.nominal_initial_state(0.0)
    dr = np.asarray(_as_vec3_tuple(init_err.get("position_o_m"), (0.0, 0.0, 0.0)), dtype=np.float64)
    dv = np.asarray(
        _as_vec3_tuple(init_err.get("velocity_o_mps"), (0.0, 0.0, 0.0)), dtype=np.float64
    )
    e_deg = _as_vec3_tuple(init_err.get("attitude_euler_deg"), (0.0, 0.0, 0.0))
    q_pert = euler_zyx_to_quat(
        math.radians(e_deg[0]), math.radians(e_deg[1]), math.radians(e_deg[2])
    )
    domega = np.asarray(
        _as_vec3_tuple(init_err.get("omega_b_rad_s"), (0.0, 0.0, 0.0)), dtype=np.float64
    )
    return State6DOF(
        r_o=nom.r_o + dr,
        v_o=nom.v_o + dv,
        q_ob=quat_mul(nom.q_ob, q_pert),
        omega_b=nom.omega_b + domega,
    )


def _build_evasion(ev_sec: Mapping[str, Any]) -> EvasionPolicy:
    mode = str(ev_sec.get("mode", "none")).strip().lower()
    if mode in {"", "none"}:
        return NullEvasion()
    a_min = float(ev_sec.get("accel_min_mps2", 0.005))
    a_max = float(ev_sec.get("accel_max_mps2", 0.015))
    trig = float(ev_sec.get("trigger_range_m", 180.0))
    start_s = float(ev_sec.get("start_s", 30.0))
    switch_s = float(ev_sec.get("switch_period_s", 45.0))

    match mode:
        case "pulsed":
            accel = np.asarray(
                _as_vec3_tuple(ev_sec.get("accel_o_mps2"), (0.0, a_max, 0.0)), dtype=np.float64
            )
            dur = float(ev_sec.get("duration_s", 30.0))
            return PulsedEvasion(windows=(PulseWindow(start_s, dur, accel),), max_accel_mps2=a_max)
        case "weaving":
            return WeavingEvasion(
                amplitude_o=(0.45 * a_max, 0.65 * a_max, 0.35 * a_max),
                start_s=start_s,
                max_accel_mps2=a_max,
                randomize_phase=False,
            )
        case "reactive":
            return RuleBasedReactiveEvasion(
                accel_min_mps2=a_min,
                accel_max_mps2=a_max,
                trigger_range_m=trig,
                start_s=start_s,
                switch_period_s=switch_s,
            )
        case "reactive_mixed":
            reactive = RuleBasedReactiveEvasion(
                accel_min_mps2=a_min,
                accel_max_mps2=a_max,
                trigger_range_m=trig,
                start_s=start_s,
                switch_period_s=switch_s,
            )
            weaving = WeavingEvasion(
                amplitude_o=(0.25 * a_max, 0.35 * a_max, 0.20 * a_max),
                start_s=start_s,
                max_accel_mps2=a_max,
                randomize_phase=False,
            )
            return CompositeEvasion((reactive, weaving), max_accel_mps2=a_max)
        case _:
            raise ValueError(f"不支持的规避模式 '{mode}'。")


def _build_disturbance(
    dist_sec: Mapping[str, Any],
    sat_cfg: MicroSatConfig,
    evasion: EvasionPolicy,
    *,
    orbit_model: str,
) -> DisturbanceModel:
    models: list[DisturbanceModel] = []
    if orbit_model == "lvlh" and bool(dist_sec.get("enable_j2", False)):
        models.append(J2RelativeDisturbance())
    if bool(dist_sec.get("enable_gravity_gradient", False)):
        models.append(GravityGradientDisturbance())

    has_periodic = bool(dist_sec.get("enable_periodic_external", False))
    has_step = bool(dist_sec.get("enable_step_disturbance", False))
    if has_periodic or has_step:
        inv_m = 1.0 / sat_cfg.mass_kg
        f_amp_n = _as_vec3_tuple(dist_sec.get("periodic_force_amp_n"), (0.0, 0.0, 0.0))
        t_amp = _as_vec3_tuple(dist_sec.get("periodic_torque_amp_nm"), (0.0, 0.0, 0.0))
        freq = _as_vec3_tuple(dist_sec.get("periodic_freq_rad_s"), (0.05, 0.05, 0.05))
        step_f_n = _as_vec3_tuple(dist_sec.get("step_force_n"), (0.0, 0.0, 0.0))
        step_t = _as_vec3_tuple(dist_sec.get("step_torque_nm"), (0.0, 0.0, 0.0))
        models.append(
            PeriodicExternalDisturbance(
                force_accel_amp_o=tuple(v * inv_m for v in f_amp_n) if has_periodic else (0.0,) * 3,
                torque_amp_b=t_amp if has_periodic else (0.0, 0.0, 0.0),
                force_freq_rad_s=freq,
                torque_freq_rad_s=freq,
                step_start_s=float(dist_sec.get("step_start_s", 60.0)) if has_step else None,
                step_duration_s=float(dist_sec.get("step_duration_s", 20.0)) if has_step else None,
                step_force_accel_o=tuple(v * inv_m for v in step_f_n) if has_step else (0.0,) * 3,
                step_torque_b=step_t if has_step else (0.0, 0.0, 0.0),
                randomize_phase=False,
            )
        )

    if (
        bool(dist_sec.get("enable_target_maneuver", False))
        and isinstance(evasion, NullEvasion)
        and "target_maneuver_accel_o_mps2" in dist_sec
    ):
        models.append(
            TargetManeuverDisturbance(
                target_accel_o=_as_vec3_tuple(
                    dist_sec["target_maneuver_accel_o_mps2"], (0.0, 0.0, 0.0)
                ),
                start_s=float(dist_sec.get("target_maneuver_start_s", 40.0)),
                duration_s=float(dist_sec.get("target_maneuver_duration_s", 30.0)),
            )
        )

    if orbit_model == "lvlh" and not isinstance(evasion, NullEvasion):
        models.append(EvasionDisturbance(evasion))

    return CompositeDisturbance(tuple(models)) if models else ZeroDisturbance()


def _build_controller(
    controller_name: str,
    sat_cfg: MicroSatConfig,
    *,
    checkpoint: str | Path | None,
    device: str,
) -> Controller:
    key = controller_name.strip().lower()
    if key == "rl_policy":
        if checkpoint is None:
            raise ValueError("使用 --controller rl_policy 时必须提供 --checkpoint <actor.pt>。")
        import torch

        import microsat_ipac.training as _training  # noqa: F401

        resolved_dev = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        return build_controller(
            "rl_policy",
            sat_cfg,
            {"checkpoint_path": Path(checkpoint), "device": resolved_dev},
        )

    algo_yaml = _REPO_ROOT / "configs" / "algo" / f"{key}.yaml"
    params: dict[str, Any] = {}
    if algo_yaml.is_file():
        algo_cfg = load_config(algo_yaml)
        raw_params = algo_cfg.get("algo", {}).get("params", {})
        if isinstance(raw_params, Mapping):
            params = dict(raw_params)
    return build_controller(key, sat_cfg, params)


def _max_outage_steps(observed: np.ndarray[Any, np.dtype[np.bool_]]) -> int:
    max_run = 0
    cur_run = 0
    for ok in observed:
        if ok:
            cur_run = 0
        else:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
    return max_run


def run_inference(
    *,
    controller: str,
    scenario: str | Path,
    checkpoint: str | Path | None = None,
    orbit_model: str | None = None,
    duration_s: float | None = None,
    device: str = "cpu",
    seed: int | None = None,
    save_npz: str | Path | None = None,
) -> dict[str, Any]:
    """执行统一 Controller + Plant 闭环推理并计算任务书核心量化指标与单步测速。"""
    cfg_dict = load_config(scenario)
    phys = parse_physical_config(cfg_dict)
    sat_cfg = MicroSatConfig.from_physical_config(phys)
    obs_cfg = ObservationConfig.from_mapping(cfg_dict.get("observation", {}))
    scenario_sec: Mapping[str, Any] = cfg_dict.get("scenario", {})
    dist_sec: Mapping[str, Any] = cfg_dict.get("disturbances", {})
    ev_sec: Mapping[str, Any] = cfg_dict.get("evasion", {})

    resolved_orbit = (
        str(scenario_sec.get("orbit_model", "lvlh")).strip().lower()
        if orbit_model is None
        else orbit_model.strip().lower()
    )
    if resolved_orbit not in {"lvlh", "dual_eci"}:
        raise ValueError(f"不支持的 orbit_model '{resolved_orbit}'，可选 'lvlh' 或 'dual_eci'。")

    guidance_sec = dict(cfg_dict.get("guidance", {}))
    guidance_sec.setdefault("use_state_los", True)
    guidance = CoupledLOSGuidance.from_config(sat_cfg, guidance_sec)
    state = _build_initial_state(guidance, scenario_sec.get("initial_error", {}))

    rng = np.random.default_rng(phys.simulation.seed if seed is None else int(seed))
    evasion = _build_evasion(ev_sec)
    evasion.reset(rng)
    disturbance = _build_disturbance(dist_sec, sat_cfg, evasion, orbit_model=resolved_orbit)
    disturbance.reset(rng)

    plant: Plant
    if resolved_orbit == "dual_eci":
        eci_plant = DualEciPlant(
            config=sat_cfg,
            disturbance=disturbance,
            evasion=evasion,
            enable_j2=bool(dist_sec.get("enable_j2", True)),
        )
        eci_plant.reset_orbit(state, t0=0.0)
        plant = eci_plant
    else:
        plant = MicroSatPlant(config=sat_cfg, disturbance=disturbance)

    ctrl = _build_controller(controller, sat_cfg, checkpoint=checkpoint, device=device)
    guidance.reset(rng)
    ctrl.reset()

    total_dur = float(phys.simulation.duration_s if duration_s is None else duration_s)
    if total_dur <= 0.0:
        raise ValueError(f"duration_s 必须 > 0，实际为 {total_dur}。")
    dt_ctrl = sat_cfg.timing.dt_ctrl
    n_steps = max(1, round(total_dur / dt_ctrl))

    times = np.empty(n_steps, dtype=np.float64)
    r_o_hist = np.empty((n_steps, 3), dtype=np.float64)
    v_o_hist = np.empty((n_steps, 3), dtype=np.float64)
    q_ob_hist = np.empty((n_steps, 4), dtype=np.float64)
    omega_hist = np.empty((n_steps, 3), dtype=np.float64)
    pos_err = np.empty(n_steps, dtype=np.float64)
    pt_err_deg = np.empty(n_steps, dtype=np.float64)
    range_hist = np.empty(n_steps, dtype=np.float64)
    force_hist = np.empty((n_steps, 3), dtype=np.float64)
    torque_hist = np.empty((n_steps, 3), dtype=np.float64)
    in_fov_hist = np.empty(n_steps, dtype=np.bool_)
    observed_hist = np.empty(n_steps, dtype=np.bool_)
    cpu_ms_hist = np.empty(n_steps, dtype=np.float64)
    f_sat_count = 0
    t_sat_count = 0
    delta_v = 0.0

    ref = guidance.compute_reference(0.0, state)
    for k in range(n_steps):
        t_cur = k * dt_ctrl
        t0 = time.perf_counter()
        cmd = ctrl.compute(state, ref, t_cur)
        cpu_ms_hist[k] = (time.perf_counter() - t0) * 1000.0

        state, _ = plant.step_control(state, cmd, t_cur)
        applied = plant.last_applied_command if plant.last_applied_command is not None else cmd
        t_next = (k + 1) * dt_ctrl
        ref = guidance.compute_reference(t_next, state)
        err = compute_tracking_error(state, ref, boresight_b=sat_cfg.boresight_b)

        rng_m = float(np.linalg.norm(state.r_o))
        times[k] = t_next
        r_o_hist[k] = state.r_o
        v_o_hist[k] = state.v_o
        q_ob_hist[k] = state.q_ob
        omega_hist[k] = state.omega_b
        pos_err[k] = float(np.linalg.norm(err.e_r))
        pt_err_deg[k] = math.degrees(err.pointing_err_rad)
        range_hist[k] = rng_m
        force_hist[k] = applied.force_b
        torque_hist[k] = applied.torque_b
        in_fov_hist[k] = obs_cfg.is_in_fov(err.pointing_err_rad)
        observed_hist[k] = obs_cfg.is_observed(err.pointing_err_rad, rng_m)
        if applied.force_saturated:
            f_sat_count += 1
        if applied.torque_saturated:
            t_sat_count += 1
        delta_v += float(np.linalg.norm(applied.force_b)) / sat_cfg.mass_kg * dt_ctrl

    summary: dict[str, Any] = {
        "controller": ctrl.name,
        "scenario": str(scenario_sec.get("id", Path(scenario).stem)),
        "orbit_model": resolved_orbit,
        "steps": n_steps,
        "duration_s": round(n_steps * dt_ctrl, 6),
        "pos_rmse_m": float(np.sqrt(np.mean(pos_err * pos_err))),
        "pointing_rmse_deg": float(np.sqrt(np.mean(pt_err_deg * pt_err_deg))),
        "fov_retention_rate": float(np.mean(observed_hist)),
        "fov_angle_retention_rate": float(np.mean(in_fov_hist)),
        "max_reacquisition_time_s": float(_max_outage_steps(observed_hist) * dt_ctrl),
        "delta_v_mps": float(delta_v),
        "force_sat_ratio": float(f_sat_count / n_steps),
        "torque_sat_ratio": float(t_sat_count / n_steps),
        "cpu_ms_mean": float(np.mean(cpu_ms_hist)),
        "cpu_ms_p95": float(np.percentile(cpu_ms_hist, 95)),
    }

    if save_npz is not None:
        out_path = Path(save_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            t=times,
            r_o=r_o_hist,
            v_o=v_o_hist,
            q_ob=q_ob_hist,
            omega_b=omega_hist,
            pos_err_m=pos_err,
            pointing_err_deg=pt_err_deg,
            range_m=range_hist,
            force_b=force_hist,
            torque_b=torque_hist,
            is_observed=observed_hist,
            step_cpu_ms=cpu_ms_hist,
        )
        summary["npz_path"] = str(out_path)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="microsat_ipac 独立闭环策略推理与轨迹导出工具")
    parser.add_argument(
        "--controller",
        type=str,
        default="rl_policy",
        choices=["pd", "smc", "mpc", "rl_policy"],
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--scenario",
        type=str,
        default="configs/scenarios/s4_evasive_eci.yaml",
    )
    parser.add_argument(
        "--orbit-model",
        type=str,
        default=None,
        choices=["lvlh", "dual_eci"],
    )
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-npz", type=str, default=None)
    args = parser.parse_args()

    if args.controller == "rl_policy" and args.device == "cpu":
        import torch

        torch.set_num_threads(1)

    summary = run_inference(
        controller=args.controller,
        scenario=args.scenario,
        checkpoint=args.checkpoint,
        orbit_model=args.orbit_model,
        duration_s=args.duration,
        device=args.device,
        seed=args.seed,
        save_npz=args.save_npz,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
