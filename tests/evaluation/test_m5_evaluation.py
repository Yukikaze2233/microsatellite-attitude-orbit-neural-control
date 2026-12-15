"""M5 统一评测与 300 DPI 中文论文出图综合测试套件。

覆盖：
1. ``compute_episode_metrics`` 合成轨迹解析精确验算（含 15° FOV / [20, 200] m 边界与脱锁时长）；
2. ``format_markdown_table``、``export_summary_json``、``export_summary_csv`` 与蒙特卡洛聚合；
3. Layer 5 经典评测路径零 PyTorch 硬依赖守门（子进程校验 ``sys.modules``）；
4. ``BenchmarkRunner`` 在 ``s1_nominal``（MicroSatPlant）与 ``s4_evasive_eci``（DualEciPlant）
   及 ``s2_large_sat`` / ``s3_robust_dr`` / ``s4_maneuver`` 上的端到端运行；
5. ``PaperPlotter`` 全部 5 个出图函数在临时目录生成非空 300 DPI 中文 PNG 且 0 警告。
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from microsat_ipac.core.config import ActuatorLimits, ObservationConfig
from microsat_ipac.evaluation import (
    BenchmarkRunner,
    BenchmarkSummaryRow,
    PaperPlotter,
    aggregate_episode_metrics,
    compute_episode_metrics,
    export_summary_csv,
    export_summary_json,
    format_markdown_table,
    max_consecutive_false_steps,
)

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_compute_episode_metrics_exact_synthetic_values() -> None:
    """用解析已知合成轨迹精确验算全部 13 项定量指标。"""
    dt = 0.2
    mass = 16.0
    # 10 步，末 20% 即最后 2 步
    pos = np.array([4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0, 0.5, 0.5], dtype=np.float64)
    # 指向角含 15.0° 边界值与越界值
    pt = np.array([15.0, 16.0, 20.0, 15.0, 10.0, 15.001, 18.0, 12.0, 5.0, 4.0], dtype=np.float64)
    # 距离含 20.0 m 与 200.0 m 边界值以及 19.99 m / 200.01 m 越界值
    rng = np.array(
        [20.0, 100.0, 100.0, 200.0, 19.99, 100.0, 100.0, 200.01, 80.0, 60.0],
        dtype=np.float64,
    )
    # 前 2 步饱和在 0.5 N（[0.5, 0, 0]），后 8 步 [0.3, 0.4, 0]（模长 0.5 但单轴未饱和）
    force = np.zeros((10, 3), dtype=np.float64)
    force[:2, 0] = 0.5
    force[2:, 0] = 0.3
    force[2:, 1] = 0.4

    # 每步力矩：前 3 步饱和在 -0.02 N·m，后 7 步 [0.01, 0, 0]
    torque = np.zeros((10, 3), dtype=np.float64)
    torque[:3, 2] = -0.02
    torque[3:, 0] = 0.01

    cpu_ms = np.arange(1.0, 11.0, dtype=np.float64) * 0.1  # [0.1, ..., 1.0]

    m = compute_episode_metrics(
        pos_err_m=pos,
        pointing_err_deg=pt,
        range_m=rng,
        force_b=force,
        torque_b=torque,
        cpu_ms=cpu_ms,
        dt_ctrl=dt,
        mass_kg=mass,
        limits=ActuatorLimits(force_max_n=0.5, torque_max_nm=0.02),
        obs_cfg=ObservationConfig(fov_half_angle_deg=15.0, range_min_m=20.0, range_max_m=200.0),
    )

    # 观测真值逐点检验：
    # idx 0: pt=15.0<=15 & rng=20.0 in [20,200] -> True
    # idx 1: pt=16.0 -> False
    # idx 2: pt=20.0 -> False
    # idx 3: pt=15.0 & rng=200.0 -> True
    # idx 4: rng=19.99 -> False
    # idx 5: pt=15.001 -> False
    # idx 6: pt=18.0 -> False
    # idx 7: rng=200.01 -> False
    # idx 8: True, idx 9: True
    # 总观测 4/10 = 0.4；最长连续 False 为 idx 4..7 共 4 步 -> 4 * 0.2 = 0.8 s
    assert math.isclose(m.pos_rmse_m, math.sqrt(float(np.mean(pos**2))), rel_tol=1e-12)
    assert math.isclose(m.pos_steady_m, 0.5, rel_tol=1e-12)
    assert math.isclose(m.pointing_rmse_deg, math.sqrt(float(np.mean(pt**2))), rel_tol=1e-12)
    assert math.isclose(m.pointing_steady_deg, 4.5, rel_tol=1e-12)
    assert math.isclose(m.pointing_p95_deg, float(np.percentile(pt, 95)), rel_tol=1e-12)

    # 每步 ||F|| 均精确等于 0.5 N -> delta_v = 10 * 0.5 / 16 * 0.2 = 0.0625 m/s
    assert math.isclose(m.delta_v_mps, 10.0 * 0.5 / mass * dt, rel_tol=1e-12)
    # 力矩平方积分 = (3 * 0.02^2 + 7 * 0.01^2) * 0.2
    expected_tau_e = (3.0 * 0.02**2 + 7.0 * 0.01**2) * dt
    assert math.isclose(m.torque_energy_n2m2s, expected_tau_e, rel_tol=1e-12)

    assert math.isclose(m.cpu_ms_mean, 0.55, rel_tol=1e-12)
    assert math.isclose(m.cpu_ms_p95, float(np.percentile(cpu_ms, 95)), rel_tol=1e-12)
    assert math.isclose(m.fov_retention_rate, 0.4, rel_tol=1e-12)
    assert math.isclose(m.max_reacquisition_time_s, 0.8, rel_tol=1e-12)
    assert math.isclose(m.force_sat_ratio, 0.2, rel_tol=1e-12)
    assert math.isclose(m.torque_sat_ratio, 0.3, rel_tol=1e-12)


def test_fov_and_reacquisition_edge_cases() -> None:
    """验算全锁定、全脱锁与多段脱锁边界下的重捕时长。"""
    assert max_consecutive_false_steps([True, True, True]) == 0
    assert max_consecutive_false_steps([False, False, False, False]) == 4
    assert max_consecutive_false_steps([False, True, False, False, True, False]) == 2

    n = 5
    zeros3 = np.zeros((n, 3), dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)

    all_obs = compute_episode_metrics(
        pos_err_m=ones,
        pointing_err_deg=np.full(n, 5.0),
        range_m=np.full(n, 50.0),
        force_b=zeros3,
        torque_b=zeros3,
        cpu_ms=ones * 0.05,
        dt_ctrl=0.2,
        mass_kg=16.0,
    )
    assert all_obs.fov_retention_rate == 1.0
    assert all_obs.max_reacquisition_time_s == 0.0

    none_obs = compute_episode_metrics(
        pos_err_m=ones,
        pointing_err_deg=np.full(n, 25.0),
        range_m=np.full(n, 50.0),
        force_b=zeros3,
        torque_b=zeros3,
        cpu_ms=ones * 0.05,
        dt_ctrl=0.2,
        mass_kg=16.0,
    )
    assert none_obs.fov_retention_rate == 0.0
    assert math.isclose(none_obs.max_reacquisition_time_s, 1.0, rel_tol=1e-12)


def test_summary_table_and_exports(tmp_path: Path) -> None:
    """验证聚合均值/标准差、论文三线表 Markdown 及 JSON/CSV 导出。"""
    n = 5
    zeros3 = np.zeros((n, 3), dtype=np.float64)
    m1 = compute_episode_metrics(
        pos_err_m=np.full(n, 1.0),
        pointing_err_deg=np.full(n, 2.0),
        range_m=np.full(n, 80.0),
        force_b=zeros3,
        torque_b=zeros3,
        cpu_ms=np.full(n, 0.1),
        dt_ctrl=0.2,
        mass_kg=16.0,
    )
    m2 = compute_episode_metrics(
        pos_err_m=np.full(n, 3.0),
        pointing_err_deg=np.full(n, 4.0),
        range_m=np.full(n, 80.0),
        force_b=zeros3,
        torque_b=zeros3,
        cpu_ms=np.full(n, 0.3),
        dt_ctrl=0.2,
        mass_kg=16.0,
    )
    mean_m, std_m = aggregate_episode_metrics([m1, m2])
    assert math.isclose(mean_m.pos_rmse_m, 2.0, rel_tol=1e-12)
    assert math.isclose(std_m.pos_rmse_m, 1.0, rel_tol=1e-12)

    rows = [
        BenchmarkSummaryRow(
            scenario_id="s3_robust_dr",
            scenario_name="鲁棒摄动",
            controller="pd",
            metrics=mean_m,
            n_runs=2,
            metrics_std=std_m,
        ),
        BenchmarkSummaryRow(
            scenario_id="s1_nominal",
            scenario_name="标称绕飞",
            controller="smc",
            metrics=m1,
            n_runs=1,
        ),
    ]
    md = format_markdown_table(rows)
    assert "| 工况 | 控制器 |" in md
    assert "s3_robust_dr (N=2)" in md
    assert "±" in md

    json_path = export_summary_json(rows, tmp_path / "summary.json", metadata={"tag": "test"})
    csv_path = export_summary_csv(rows, tmp_path / "summary.csv")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data["rows"]) == 2
    assert "std" in data["rows"][0]
    with csv_path.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 2
    assert csv_rows[0]["controller"] == "pd"


def test_classic_evaluation_has_zero_torch_dependency() -> None:
    """严格守卫 6 层 DAG：评测经典控制器时严禁导入 torch 或 microsat_ipac.training。"""
    code = (
        "import sys; "
        "from microsat_ipac.evaluation import BenchmarkRunner; "
        "r = BenchmarkRunner(warmup_steps=1); "
        "res = r.run_episode('pd', 's1_nominal', duration_s=2.0); "
        "assert 'torch' not in sys.modules, 'torch unexpectedly imported'; "
        "assert 'microsat_ipac.training' not in sys.modules, 'training unexpectedly imported'; "
        "assert res.metrics.pos_rmse_m >= 0.0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"经典评测路径意外触发 PyTorch 依赖:\n{proc.stderr}"


def test_benchmark_runner_s1_nominal_and_s4_evasive_eci() -> None:
    """端到端测试 BenchmarkRunner 在 s1_nominal 与 s4_evasive_eci 双底座闭环。"""
    runner = BenchmarkRunner(warmup_steps=2)
    matrix = runner.run_matrix(
        controllers=["pd", "smc"],
        scenarios=["s1_nominal", "s4_evasive_eci"],
        duration_s=20.0,
    )

    assert len(matrix.rows) == 4
    assert set(matrix.traces_by_scenario.keys()) == {"s1_nominal", "s4_evasive_eci"}
    assert matrix.scenarios["s1_nominal"].orbit_model == "lvlh"
    assert matrix.scenarios["s4_evasive_eci"].orbit_model == "dual_eci"

    for sc_id, ctrl_traces in matrix.traces_by_scenario.items():
        assert set(ctrl_traces.keys()) == {"pd", "smc"}
        for ctrl_name, tr in ctrl_traces.items():
            assert tr.t.shape == (100,), f"{sc_id}/{ctrl_name} 步数不匹配"
            assert tr.r_o.shape == (100, 3)
            assert tr.force_b.shape == (100, 3)
            assert tr.torque_b.shape == (100, 3)
            assert tr.is_observed.dtype == np.bool_
            assert bool(np.all(np.isfinite(tr.pos_err_m)))
            assert bool(np.all(np.isfinite(tr.pointing_err_deg)))

    for row in matrix.rows:
        assert math.isfinite(row.metrics.pos_rmse_m)
        assert math.isfinite(row.metrics.pointing_rmse_deg)
        assert 0.0 <= row.metrics.fov_retention_rate <= 1.0
        assert row.metrics.cpu_ms_mean > 0.0
        assert row.metrics.delta_v_mps > 0.0


def test_benchmark_runner_all_other_scenarios_smoke() -> None:
    """确认 s2_large_sat、s3_robust_dr (MC 聚合) 与 s4_maneuver 均可正确装配并运行。"""
    runner = BenchmarkRunner(warmup_steps=1)

    s2_rows, _ = runner.run_scenario(["pd"], "s2_large_sat", duration_s=4.0)
    assert len(s2_rows) == 1
    assert s2_rows[0].metrics.force_sat_ratio > 0.0 or s2_rows[0].metrics.torque_sat_ratio > 0.0

    s3_rows, _ = runner.run_scenario(["pd", "smc"], "s3_robust_dr", duration_s=4.0, max_mc_runs=2)
    assert len(s3_rows) == 2
    assert all(r.n_runs == 2 and r.metrics_std is not None for r in s3_rows)

    s4_rows, _ = runner.run_scenario(["pd"], "s4_maneuver", duration_s=4.0)
    assert len(s4_rows) == 1
    assert math.isfinite(s4_rows[0].metrics.pos_rmse_m)


def test_paper_plotter_all_templates_generate_valid_png_with_zero_warnings(tmp_path: Path) -> None:
    """端到端测试 PaperPlotter 全部 5 个出图函数在 /tmp 生成非空 PNG 且零字体警告。"""
    runner = BenchmarkRunner(warmup_steps=1)
    matrix = runner.run_matrix(
        controllers=["pd", "smc"],
        scenarios=["s1_nominal", "s4_evasive_eci"],
        duration_s=10.0,
    )

    # 构造含回合回报、确定性评测与课程阶段晋级的合成 metrics.jsonl
    jsonl_path = tmp_path / "metrics.jsonl"
    records = [
        {
            "event": "episode",
            "step": 100,
            "episode": 1,
            "return": -420.0,
            "stage": 0,
            "fov_retention": 0.65,
            "promoted": False,
        },
        {
            "event": "eval",
            "step": 150,
            "stage": 0,
            "eval_return": -310.0,
            "eval_fov_retention": 0.78,
        },
        {
            "event": "episode",
            "step": 200,
            "episode": 2,
            "return": -180.0,
            "stage": 0,
            "fov_retention": 0.91,
            "promoted": True,
        },
        {
            "event": "episode",
            "step": 300,
            "episode": 3,
            "return": -120.0,
            "stage": 1,
            "fov_retention": 0.94,
            "promoted": False,
        },
        {
            "event": "eval",
            "step": 350,
            "stage": 1,
            "eval_return": -95.0,
            "eval_fov_retention": 0.96,
        },
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    plotter = PaperPlotter(dpi=150)
    traces_s4 = matrix.traces_by_scenario["s4_evasive_eci"]
    meta_s4 = matrix.scenarios["s4_evasive_eci"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_files = [
            plotter.plot_3d_trajectories(
                traces_s4, tmp_path / "fig_3d.png", title="S4-v2 三维绕飞轨迹"
            ),
            plotter.plot_tracking_and_fov(
                traces_s4, meta_s4.obs_cfg, tmp_path / "fig_tracking_fov.png"
            ),
            plotter.plot_control_saturation(
                traces_s4, meta_s4.limits, tmp_path / "fig_control_sat.png"
            ),
            plotter.plot_training_curves(jsonl_path, tmp_path / "fig_training.png"),
            plotter.plot_metrics_bars(matrix.rows, tmp_path / "fig_bars.png"),
        ]

    # 确认零中文字体缺字/绘图告警
    font_warnings = [str(w.message) for w in caught]
    assert not font_warnings, f"出图过程产生意外告警: {font_warnings}"

    for fig_path in out_files:
        assert fig_path.is_file(), f"未生成图像文件: {fig_path}"
        raw = fig_path.read_bytes()
        assert len(raw) > 10_000, f"生成 PNG 字节数过小 ({len(raw)} B): {fig_path}"
        assert raw.startswith(_PNG_MAGIC), f"文件头非合法 PNG: {fig_path}"


def test_training_curves_promotion_annotations_no_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """精确验证 promoted=True 后紧接 stage+1 的 eval/episode 绝不重复绘制晋级竖线与标注。"""
    import matplotlib.pyplot as plt

    jsonl_path = tmp_path / "promo_metrics.jsonl"
    records = [
        {"event": "episode", "step": 100, "return": -300.0, "stage": 0, "promoted": False},
        {"event": "episode", "step": 200, "return": -120.0, "stage": 0, "promoted": True},
        {
            "event": "eval",
            "step": 200,
            "stage": 1,
            "eval_return": -110.0,
            "eval_fov_retention": 0.9,
        },
        {"event": "episode", "step": 300, "return": -90.0, "stage": 1, "promoted": False},
        {"event": "episode", "step": 400, "return": -40.0, "stage": 1, "promoted": True},
        {
            "event": "eval",
            "step": 450,
            "stage": 2,
            "eval_return": -30.0,
            "eval_fov_retention": 0.98,
        },
        {"event": "episode", "step": 500, "return": -20.0, "stage": 2, "promoted": False},
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    captured_annotations: list[str] = []
    real_close = plt.close

    def _capture_and_close(fig: object = None) -> None:
        if hasattr(fig, "axes") and fig.axes:
            captured_annotations.extend(t.get_text() for t in fig.axes[0].texts)
        real_close(fig)

    monkeypatch.setattr(plt, "close", _capture_and_close)
    plotter = PaperPlotter(dpi=150)
    out = plotter.plot_training_curves(jsonl_path, tmp_path / "promo_curves.png")
    assert out.is_file()
    assert captured_annotations == ["→ 阶段 1", "→ 阶段 2"]


def test_run_benchmark_cli_smoke(tmp_path: Path) -> None:
    """验证 scripts/run_benchmark.py CLI 一键导出 summary.json / summary.md 与全套 PNG。"""
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "run_benchmark.py"
    out_dir = tmp_path / "cli_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--controllers",
            "pd",
            "smc",
            "--scenarios",
            "s1_nominal",
            "s4_evasive_eci",
            "--duration",
            "6",
            "--dpi",
            "150",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"run_benchmark.py 运行失败:\n{proc.stderr}"
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "s1_nominal_3d_trajectories.png").is_file()
    assert (out_dir / "s4_evasive_eci_tracking_fov.png").is_file()
    assert (out_dir / "s4_evasive_eci_control_saturation.png").is_file()
    assert (out_dir / "metrics_comparison_bars.png").is_file()
    assert "s1_nominal" in (out_dir / "summary.md").read_text(encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", __file__]))
