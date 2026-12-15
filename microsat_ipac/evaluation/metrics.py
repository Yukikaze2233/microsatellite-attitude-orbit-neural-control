"""Layer 5 统一评测指标真源：四维定量指标、双星 15° 视场观测指标、论文三线表与 JSON/CSV 导出。

严守 6 层 DAG：零 PyTorch 硬依赖，仅依赖 Layer 0 不可变物理契约与纯 NumPy。
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from microsat_ipac.core.config import ActuatorLimits, ObservationConfig

__all__ = [
    "BenchmarkSummaryRow",
    "EpisodeMetrics",
    "aggregate_episode_metrics",
    "compute_episode_metrics",
    "export_summary_csv",
    "export_summary_json",
    "format_markdown_table",
    "max_consecutive_false_steps",
]

_METRIC_FIELDS: tuple[str, ...] = (
    "pos_rmse_m",
    "pos_steady_m",
    "pointing_rmse_deg",
    "pointing_steady_deg",
    "pointing_p95_deg",
    "delta_v_mps",
    "torque_energy_n2m2s",
    "cpu_ms_mean",
    "cpu_ms_p95",
    "fov_retention_rate",
    "max_reacquisition_time_s",
    "force_sat_ratio",
    "torque_sat_ratio",
)


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    """单回合不可变定量评测指标真源（覆盖任务书 4 项硬指标 + v2 视场观测与饱和指标）。"""

    # ① 位置跟踪精度
    pos_rmse_m: float
    pos_steady_m: float
    # ② 载荷指向角精度
    pointing_rmse_deg: float
    pointing_steady_deg: float
    pointing_p95_deg: float
    # ③ 控制消耗（速度增量 Δv 与飞轮力矩平方积分 ∫||τ||^2 dt）
    delta_v_mps: float
    torque_energy_n2m2s: float
    # ④ CPU 单线程单步计算耗时
    cpu_ms_mean: float
    cpu_ms_p95: float
    # ⑤ v2 双星持续观测亮点指标
    fov_retention_rate: float
    max_reacquisition_time_s: float
    # ⑥ 执行器硬饱和占比
    force_sat_ratio: float
    torque_sat_ratio: float

    def to_dict(self) -> dict[str, float]:
        """导出纯 Python ``float`` 字典，便于 JSON/CSV 序列化与可视化。"""
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True, slots=True)
class BenchmarkSummaryRow:
    """单工况 × 单控制器汇总行（单次运行或蒙特卡洛多组均值 ± 标准差）。"""

    scenario_id: str
    controller: str
    metrics: EpisodeMetrics
    n_runs: int = 1
    metrics_std: EpisodeMetrics | None = None
    scenario_name: str = ""

    def to_flat_dict(self) -> dict[str, Any]:
        """扁平原始字典视图（面向 CSV、Markdown 表与柱状对比图）。"""
        row: dict[str, Any] = {
            "scenario_id": self.scenario_id,
            "scenario_name": self.scenario_name,
            "controller": self.controller,
            "n_runs": int(self.n_runs),
        }
        row.update(self.metrics.to_dict())
        return row

    def to_dict(self) -> dict[str, Any]:
        """完整 JSON 字典视图（多组蒙特卡洛时附带 ``std`` 字典）。"""
        payload = self.to_flat_dict()
        if self.metrics_std is not None and self.n_runs > 1:
            payload["std"] = self.metrics_std.to_dict()
        return payload


def _as_1d_float(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"参数 '{name}' 必须为非空一维数组，实际形状为 {arr.shape}。")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"参数 '{name}' 包含 NaN 或 Inf。")
    return arr


def _as_2d_vec3(values: ArrayLike, name: str, expected_len: int) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (expected_len, 3):
        raise ValueError(
            f"参数 '{name}' 必须具有形状 ({expected_len}, 3)，实际为 {arr.shape}。"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"参数 '{name}' 包含 NaN 或 Inf。")
    return arr


def _as_1d_bool(values: ArrayLike, name: str, expected_len: int) -> NDArray[np.bool_]:
    arr = np.asarray(values, dtype=np.bool_)
    if arr.shape != (expected_len,):
        raise ValueError(f"参数 '{name}' 必须具有形状 ({expected_len},)，实际为 {arr.shape}。")
    return arr


def max_consecutive_false_steps(mask: ArrayLike) -> int:
    """计算一维布尔观测序列中最长连续 ``False``（脱锁）步数。"""
    arr = np.asarray(mask, dtype=np.bool_)
    if arr.ndim != 1:
        raise ValueError(f"mask 必须为一维布尔数组，实际维度为 {arr.ndim}。")
    best = 0
    current = 0
    for flag in arr.tolist():
        if not flag:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def compute_episode_metrics(
    *,
    pos_err_m: ArrayLike,
    pointing_err_deg: ArrayLike,
    range_m: ArrayLike,
    force_b: ArrayLike,
    torque_b: ArrayLike,
    cpu_ms: ArrayLike,
    dt_ctrl: float,
    mass_kg: float,
    limits: ActuatorLimits | None = None,
    obs_cfg: ObservationConfig | None = None,
    is_observed: ArrayLike | None = None,
    force_saturated: ArrayLike | None = None,
    torque_saturated: ArrayLike | None = None,
    sat_tol: float = 1e-6,
) -> EpisodeMetrics:
    """由单回合时序数据严谨计算全部 13 项定量评测指标。

    约定：
    - 稳态指标取回合末 20% 步长（``tail = max(1, N // 5)``）均值；
    - 速度增量 ``delta_v_mps = sum(||F_b||_2) / mass_kg * dt_ctrl``；
    - 飞轮力矩能耗 ``torque_energy_n2m2s = sum(||tau_b||_2^2) * dt_ctrl``；
    - ``fov_retention_rate`` 为同时满足 ``pointing_err_deg <= fov_half_angle_deg`` 与
      ``range_min_m <= range_m <= range_max_m`` 的步数占比；
    - ``max_reacquisition_time_s`` 为最长连续脱锁步数乘以 ``dt_ctrl`` [s]。
    """
    dt = float(dt_ctrl)
    mass = float(mass_kg)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt_ctrl 必须为有限正数，实际为 {dt_ctrl}。")
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"mass_kg 必须为有限正数，实际为 {mass_kg}。")

    pos_arr = _as_1d_float(pos_err_m, "pos_err_m")
    n_steps = int(pos_arr.size)
    pt_arr = _as_1d_float(pointing_err_deg, "pointing_err_deg")
    rng_arr = _as_1d_float(range_m, "range_m")
    cpu_arr = _as_1d_float(cpu_ms, "cpu_ms")
    for name, arr in (
        ("pointing_err_deg", pt_arr),
        ("range_m", rng_arr),
        ("cpu_ms", cpu_arr),
    ):
        if arr.size != n_steps:
            raise ValueError(f"'{name}' 长度 ({arr.size}) 与 'pos_err_m' ({n_steps}) 不一致。")

    force_arr = _as_2d_vec3(force_b, "force_b", n_steps)
    torque_arr = _as_2d_vec3(torque_b, "torque_b", n_steps)

    tail = max(1, n_steps // 5)
    pos_rmse = float(np.sqrt(np.mean(pos_arr * pos_arr)))
    pos_steady = float(np.mean(pos_arr[-tail:]))

    pt_rmse = float(np.sqrt(np.mean(pt_arr * pt_arr)))
    pt_steady = float(np.mean(pt_arr[-tail:]))
    pt_p95 = float(np.percentile(pt_arr, 95))

    force_norms = np.linalg.norm(force_arr, axis=1)
    delta_v = float(np.sum(force_norms) / mass * dt)
    torque_sq = np.sum(torque_arr * torque_arr, axis=1)
    torque_energy = float(np.sum(torque_sq) * dt)

    cpu_mean = float(np.mean(cpu_arr))
    cpu_p95 = float(np.percentile(cpu_arr, 95))

    if is_observed is not None:
        obs_mask = _as_1d_bool(is_observed, "is_observed", n_steps)
    else:
        obs = obs_cfg if obs_cfg is not None else ObservationConfig()
        obs_mask = (
            (pt_arr <= obs.fov_half_angle_deg)
            & (rng_arr >= obs.range_min_m)
            & (rng_arr <= obs.range_max_m)
        )
    fov_retention = float(np.mean(obs_mask))
    max_reacq_s = float(max_consecutive_false_steps(obs_mask) * dt)

    lim = limits if limits is not None else ActuatorLimits()
    if force_saturated is not None:
        f_sat_mask = _as_1d_bool(force_saturated, "force_saturated", n_steps)
    else:
        f_sat_mask = np.any(np.abs(force_arr) >= lim.force_max_n - sat_tol, axis=1)

    if torque_saturated is not None:
        t_sat_mask = _as_1d_bool(torque_saturated, "torque_saturated", n_steps)
    else:
        t_sat_mask = np.any(np.abs(torque_arr) >= lim.torque_max_nm - sat_tol, axis=1)

    return EpisodeMetrics(
        pos_rmse_m=pos_rmse,
        pos_steady_m=pos_steady,
        pointing_rmse_deg=pt_rmse,
        pointing_steady_deg=pt_steady,
        pointing_p95_deg=pt_p95,
        delta_v_mps=delta_v,
        torque_energy_n2m2s=torque_energy,
        cpu_ms_mean=cpu_mean,
        cpu_ms_p95=cpu_p95,
        fov_retention_rate=fov_retention,
        max_reacquisition_time_s=max_reacq_s,
        force_sat_ratio=float(np.mean(f_sat_mask)),
        torque_sat_ratio=float(np.mean(t_sat_mask)),
    )


def aggregate_episode_metrics(
    metrics_list: Sequence[EpisodeMetrics],
) -> tuple[EpisodeMetrics, EpisodeMetrics]:
    """对多组蒙特卡洛回合指标计算均值与标准差（返回 ``(mean_metrics, std_metrics)``）。"""
    if not metrics_list:
        raise ValueError("metrics_list 不能为空。")
    mean_vals: dict[str, float] = {}
    std_vals: dict[str, float] = {}
    for field_name in _METRIC_FIELDS:
        vals = np.array([float(getattr(m, field_name)) for m in metrics_list], dtype=np.float64)
        mean_vals[field_name] = float(np.mean(vals))
        std_vals[field_name] = float(np.std(vals, ddof=0))
    return EpisodeMetrics(**mean_vals), EpisodeMetrics(**std_vals)


def _row_to_flat_mapping(row: BenchmarkSummaryRow | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(row, BenchmarkSummaryRow):
        return row.to_flat_dict()
    return dict(row)


def _format_cell(val: float, fmt: str, std_val: float | None = None, *, scale: float = 1.0) -> str:
    scaled = val * scale
    if std_val is not None:
        return f"{scaled:{fmt}}±{std_val * scale:{fmt}}"
    return f"{scaled:{fmt}}"


def _lookup_std(std_map: Mapping[str, float] | None, key: str) -> float | None:
    if std_map is not None and key in std_map:
        return float(std_map[key])
    return None


def format_markdown_table(rows: Sequence[BenchmarkSummaryRow | Mapping[str, Any]]) -> str:
    """生成可直接粘贴至毕业论文的规范三线表风格 Markdown 对比表。"""
    headers = (
        "工况",
        "控制器",
        "位置 RMSE (m)",
        "位置稳态 (m)",
        "指向 RMSE (°)",
        "指向 P95 (°)",
        "视场保持率 (%)",
        "最长脱锁 (s)",
        "Δv (m/s)",
        "力矩能耗 (N²·m²·s)",
        "单步耗时 (ms)",
        "推力/力矩饱和 (%)",
    )
    align = (":---", ":---", *("---:",) * 10)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for item in rows:
        flat = _row_to_flat_mapping(item)
        std_map: Mapping[str, float] | None = None
        if isinstance(item, BenchmarkSummaryRow) and item.n_runs > 1 and item.metrics_std:
            std_map = item.metrics_std.to_dict()
        elif isinstance(item, Mapping) and isinstance(item.get("std"), Mapping):
            std_map = item["std"]

        scenario_lbl = str(flat.get("scenario_id", "-"))
        n_runs = int(flat.get("n_runs", 1))
        if n_runs > 1:
            scenario_lbl = f"{scenario_lbl} (N={n_runs})"

        ctrl_lbl = str(flat.get("controller", "-"))
        sat_str = (
            f"{float(flat['force_sat_ratio']) * 100.0:.1f} / "
            f"{float(flat['torque_sat_ratio']) * 100.0:.1f}"
        )
        cells = (
            scenario_lbl,
            ctrl_lbl,
            _format_cell(float(flat["pos_rmse_m"]), ".3f", _lookup_std(std_map, "pos_rmse_m")),
            _format_cell(float(flat["pos_steady_m"]), ".3f", _lookup_std(std_map, "pos_steady_m")),
            _format_cell(
                float(flat["pointing_rmse_deg"]),
                ".2f",
                _lookup_std(std_map, "pointing_rmse_deg"),
            ),
            _format_cell(
                float(flat["pointing_p95_deg"]),
                ".2f",
                _lookup_std(std_map, "pointing_p95_deg"),
            ),
            _format_cell(
                float(flat["fov_retention_rate"]),
                ".1f",
                _lookup_std(std_map, "fov_retention_rate"),
                scale=100.0,
            ),
            _format_cell(
                float(flat["max_reacquisition_time_s"]),
                ".2f",
                _lookup_std(std_map, "max_reacquisition_time_s"),
            ),
            _format_cell(float(flat["delta_v_mps"]), ".3f", _lookup_std(std_map, "delta_v_mps")),
            _format_cell(
                float(flat["torque_energy_n2m2s"]),
                ".3e",
                _lookup_std(std_map, "torque_energy_n2m2s"),
            ),
            _format_cell(float(flat["cpu_ms_mean"]), ".3f", _lookup_std(std_map, "cpu_ms_mean")),
            sat_str,
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def export_summary_json(
    rows: Sequence[BenchmarkSummaryRow | Mapping[str, Any]],
    out_path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """将评测汇总行导出为 UTF-8 格式化 JSON 文件。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [
        item.to_dict() if isinstance(item, BenchmarkSummaryRow) else dict(item) for item in rows
    ]
    payload: dict[str, Any] = {
        "metadata": dict(metadata) if metadata is not None else {},
        "rows": serialized,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def export_summary_csv(
    rows: Sequence[BenchmarkSummaryRow | Mapping[str, Any]],
    out_path: str | Path,
) -> Path:
    """将评测汇总行导出为标准 UTF-8 CSV 文件。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["scenario_id", "scenario_name", "controller", "n_runs", *_METRIC_FIELDS]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for item in rows:
            writer.writerow(_row_to_flat_mapping(item))
    return path
