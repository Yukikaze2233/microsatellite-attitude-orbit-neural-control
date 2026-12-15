"""Layer 5 300 DPI 中文论文级出版画图器（``PaperPlotter``）。

核心工程规范：
- 自动检测并配置容器内置 ``Noto Sans CJK SC`` 中文字体与 ``axes.unicode_minus = False``，
  确保 Linux 无头容器下零中文字体警告、零方框乱码；
- 全局锁定色盲友好 Okabe-Ito 学术配色与差异化线型（黑白打印亦可清晰辨识）；
- 所有图例置于外置顶部栏或无遮挡区域，统一 300 DPI 出版级分辨率导出。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=False)

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from microsat_ipac.core.config import ActuatorLimits, ObservationConfig
from microsat_ipac.evaluation.metrics import BenchmarkSummaryRow
from microsat_ipac.evaluation.runner import EpisodeTrace

__all__ = [
    "PaperPlotter",
    "configure_chinese_matplotlib",
]

_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "Noto Sans CJK SC",
    "Noto Serif CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "SimHei",
    "Microsoft YaHei",
    "PingFang SC",
)

# Okabe-Ito 学术无障碍配色循环
_PALETTE: tuple[str, ...] = (
    "#0072B2",  # 深蓝
    "#E69F00",  # 琥珀橙
    "#009E73",  # 翠绿
    "#D55E00",  # 朱红
    "#CC79A7",  # 紫红
    "#56B4E9",  # 天蓝
    "#332288",  # 靛蓝
    "#666666",  # 深灰
)

_CONTROLLER_STYLE_MAP: dict[str, tuple[str, str, float]] = {
    "pd": ("#0072B2", "-", 1.7),
    "smc": ("#E69F00", "-.", 1.7),
    "mpc": ("#009E73", "--", 1.8),
    "sac_residual": ("#D55E00", "-", 2.0),
    "sac_residual_v2": ("#D55E00", "--", 1.9),
    "sac_residual_v2_stage3_eci": ("#A50026", "-", 2.2),
    "td3_residual": ("#CC79A7", "-", 1.9),
    "sac_direct": ("#56B4E9", ":", 1.8),
    "rl_policy": ("#D55E00", "-", 2.0),
}

_CONTROLLER_LABELS: dict[str, str] = {
    "pd": "PD 控制",
    "smc": "滑模控制 (SMC)",
    "mpc": "模型预测控制 (MPC)",
    "sac_residual": "残差 SAC",
    "sac_residual_v2": "残差 SAC (LVLH零样本)",
    "sac_residual_v2_stage3_eci": "残差 SAC (Stage3-ECI)",
    "td3_residual": "残差 TD3",
    "sac_direct": "直驱 SAC",
    "rl_policy": "残差 RL 策略",
}

_SCENARIO_SHORT_LABELS: dict[str, str] = {
    "s1_nominal": "S1 标称绕飞",
    "s2_large_sat": "S2 大初偏饱和",
    "s3_robust_dr": "S3 鲁棒摄动",
    "s4_maneuver": "S4 目标机动",
    "s4_evasive_eci": "S4 ECI规避",
    "s5_long_orbit_eci": "S5 ECI长弧",
    "s6_noisy_obs_eci": "S6 ECI噪测",
    "s7_extreme_evasion_eci": "S7 ECI强规避",
    "s8_actuator_fault_eci": "S8 ECI推力故障",
}

_AXIS_COLORS: tuple[str, str, str] = ("#0072B2", "#E69F00", "#009E73")


def configure_chinese_matplotlib(*, dpi: int = 300) -> str:
    """配置 Matplotlib 中文论文级全局样式并返回首选已命中字体名称。"""
    installed = {entry.name for entry in fm.fontManager.ttflist}
    matched = [name for name in _CJK_FONT_CANDIDATES if name in installed]
    selected = matched[0] if matched else "DejaVu Sans"

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [*matched, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["figure.dpi"] = dpi
    plt.rcParams["savefig.dpi"] = dpi
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.85
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.35
    plt.rcParams["grid.linewidth"] = 0.6
    plt.rcParams["axes.labelsize"] = 10.5
    plt.rcParams["axes.titlesize"] = 11.5
    plt.rcParams["xtick.labelsize"] = 9.5
    plt.rcParams["ytick.labelsize"] = 9.5
    plt.rcParams["legend.fontsize"] = 9.2
    return selected


def _normalize_traces(
    traces: Mapping[str, EpisodeTrace] | Sequence[EpisodeTrace],
) -> dict[str, EpisodeTrace]:
    if isinstance(traces, Mapping):
        result = dict(traces)
    else:
        result = {tr.controller_name: tr for tr in traces}
    if not result:
        raise ValueError("traces 不能为空。")
    return result


def _controller_style(name: str, index: int) -> tuple[str, str, float]:
    key = name.strip().lower()
    if key in _CONTROLLER_STYLE_MAP:
        return _CONTROLLER_STYLE_MAP[key]
    linestyles = ("-", "--", "-.", ":")
    return (
        _PALETTE[index % len(_PALETTE)],
        linestyles[index % len(linestyles)],
        1.75,
    )


def _controller_label(name: str) -> str:
    return _CONTROLLER_LABELS.get(name.strip().lower(), name)


def _scenario_label(scenario_id: str) -> str:
    return _SCENARIO_SHORT_LABELS.get(scenario_id.strip().lower(), scenario_id)


def _style_2d_axis(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="in", length=4.0, width=0.8)


def _save_figure(fig: Figure, out_path: str | Path, *, dpi: int) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return path


def _moving_average(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    if window <= 1 or values.size <= 1:
        return values.copy()
    win = min(window, int(values.size))
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    # 头部采用渐进窗口保持首尾长度一致
    out = np.empty_like(values)
    for i in range(values.size):
        start = max(0, i - win + 1)
        out[i] = (cumsum[i + 1] - cumsum[start]) / float(i - start + 1)
    return out


class PaperPlotter:
    """300 DPI 中文毕业论文出版级画图器（统一字体、配色、网格与无遮挡图例模板）。"""

    def __init__(self, *, dpi: int = 300) -> None:
        if dpi < 72:
            raise ValueError(f"dpi 必须 >= 72，实际为 {dpi}。")
        self._dpi: int = int(dpi)
        self._font_name: str = configure_chinese_matplotlib(dpi=self._dpi)

    @property
    def dpi(self) -> int:
        return self._dpi

    @property
    def font_name(self) -> str:
        return self._font_name

    def plot_3d_trajectories(
        self,
        traces: Mapping[str, EpisodeTrace] | Sequence[EpisodeTrace],
        out_path: str | Path,
        *,
        title: str | None = None,
    ) -> Path:
        """模板 1：绘制多控制器 LVLH 三维相对绕飞轨迹与目标星/参考轨迹标注。"""
        trace_map = _normalize_traces(traces)
        fig = plt.figure(figsize=(8.8, 6.8), dpi=self._dpi)
        ax: Any = fig.add_subplot(111, projection="3d")

        # 若包含参考轨迹则首先绘制虚线参考椭圆
        first_trace = next(iter(trace_map.values()))
        if first_trace.r_d.ndim == 2 and first_trace.r_d.shape == first_trace.r_o.shape:
            ax.plot(
                first_trace.r_d[:, 0],
                first_trace.r_d[:, 1],
                first_trace.r_d[:, 2],
                color="#444444",
                linestyle="--",
                linewidth=1.3,
                alpha=0.80,
                label="参考绕飞轨迹",
            )

        all_pts: list[NDArray[np.float64]] = [np.zeros((1, 3), dtype=np.float64)]
        for idx, (name, tr) in enumerate(trace_map.items()):
            color, ls, lw = _controller_style(name, idx)
            ax.plot(
                tr.r_o[:, 0],
                tr.r_o[:, 1],
                tr.r_o[:, 2],
                color=color,
                linestyle=ls,
                linewidth=lw,
                label=_controller_label(name),
            )
            ax.scatter(
                [float(tr.r_o[-1, 0])],
                [float(tr.r_o[-1, 1])],
                [float(tr.r_o[-1, 2])],
                color=color,
                s=26,
                depthshade=False,
            )
            all_pts.append(tr.r_o)

        # 初始位置与原点目标星显著标注
        init_pt = first_trace.r_o[0]
        ax.scatter(
            [float(init_pt[0])],
            [float(init_pt[1])],
            [float(init_pt[2])],
            color="#222222",
            marker="o",
            s=46,
            depthshade=False,
            label="初始位置",
        )
        ax.scatter(
            [0.0],
            [0.0],
            [0.0],
            color="#C00000",
            marker="*",
            s=190,
            depthshade=False,
            label="目标星 (0, 0, 0)",
        )
        stacked = np.vstack(all_pts)
        mins = np.min(stacked, axis=0)
        maxs = np.max(stacked, axis=0)
        spans = np.maximum(maxs - mins, 4.0)
        pad = 0.12 * spans
        ax.set_xlim(float(mins[0] - pad[0]), float(maxs[0] + pad[0]))
        ax.set_ylim(float(mins[1] - pad[1]), float(maxs[1] + pad[1]))
        ax.set_zlim(float(mins[2] - pad[2]), float(maxs[2] + pad[2]))

        ax.text(
            float(0.03 * spans[0]),
            float(0.03 * spans[1]),
            float(0.06 * spans[2]),
            "目标星",
            color="#C00000",
            fontsize=9.5,
            fontweight="bold",
        )

        ax.set_xlabel("径向 R / x (m)", labelpad=9)
        ax.set_ylabel("迹向 V / y (m)", labelpad=9)
        ax.set_zlabel("法向 H / z (m)", labelpad=8)
        ax.view_init(elev=24, azim=-52)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(True, linestyle="--", alpha=0.35)

        handles, labels = ax.get_legend_handles_labels()
        n_cols = min(3, max(1, len(labels)))
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=n_cols,
            frameon=True,
            framealpha=0.94,
            edgecolor="#CCCCCC",
        )
        fig.suptitle(
            title or "多控制器三维相对绕飞轨迹对比",
            y=0.985,
            fontsize=13.0,
            fontweight="bold",
        )
        fig.subplots_adjust(top=0.84, bottom=0.05, left=0.04, right=0.96)
        return _save_figure(fig, out_path, dpi=self._dpi)

    def plot_tracking_and_fov(
        self,
        traces: Mapping[str, EpisodeTrace] | Sequence[EpisodeTrace],
        obs_cfg: ObservationConfig,
        out_path: str | Path,
        *,
        title: str | None = None,
    ) -> Path:
        """模板 2：3 行联图（位置误差 + 指向角误差含 15° FOV 红虚线 + 星间距离观测带）。"""
        trace_map = _normalize_traces(traces)
        fig, axes = plt.subplots(3, 1, figsize=(9.4, 8.4), sharex=True, dpi=self._dpi)
        ax_pos, ax_pt, ax_rng = axes

        max_pt_deg = obs_cfg.fov_half_angle_deg
        max_rng_m = obs_cfg.range_max_m
        t_end = 0.0
        for idx, (name, tr) in enumerate(trace_map.items()):
            color, ls, lw = _controller_style(name, idx)
            lbl = _controller_label(name)
            ax_pos.plot(tr.t, tr.pos_err_m, color=color, linestyle=ls, linewidth=lw, label=lbl)
            ax_pt.plot(tr.t, tr.pointing_err_deg, color=color, linestyle=ls, linewidth=lw)
            ax_rng.plot(tr.t, tr.range_m, color=color, linestyle=ls, linewidth=lw)
            max_pt_deg = max(max_pt_deg, float(np.max(tr.pointing_err_deg)))
            max_rng_m = max(max_rng_m, float(np.max(tr.range_m)))
            t_end = max(t_end, float(tr.t[-1]))

        # Row 1: 位置跟踪误差
        ax_pos.set_ylabel("位置误差 (m)")
        ax_pos.set_ylim(bottom=0.0)
        _style_2d_axis(ax_pos)

        # Row 2: 指向角误差 + 15° FOV 红虚线与越界浅红警示带
        fov_lim = obs_cfg.fov_half_angle_deg
        pt_top = max(fov_lim * 1.28, max_pt_deg * 1.10)
        ax_pt.axhline(
            fov_lim,
            color="#C00000",
            linestyle="--",
            linewidth=1.5,
            label=f"FOV 视场半角上限 ({fov_lim:.0f}°)",
        )
        ax_pt.axhspan(fov_lim, pt_top, color="#C00000", alpha=0.06)
        ax_pt.text(
            0.99,
            fov_lim + 0.03 * pt_top,
            f"视场约束上限 {fov_lim:.0f}°",
            transform=ax_pt.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=8.8,
            color="#A00000",
            fontweight="bold",
        )
        ax_pt.set_ylabel(r"载荷指向角误差 $\theta_{\mathrm{err}}$ (°)")
        ax_pt.set_ylim(0.0, pt_top)
        _style_2d_axis(ax_pt)

        # Row 3: 星间相对距离 + [20, 200] m 有效观测浅色带
        r_min = obs_cfg.range_min_m
        r_max = obs_cfg.range_max_m
        ax_rng.axhspan(
            r_min,
            r_max,
            color="#009E73",
            alpha=0.11,
            label=f"有效观测距离带 [{r_min:.0f}, {r_max:.0f}] m",
        )
        ax_rng.axhline(r_min, color="#009E73", linestyle=":", linewidth=1.2)
        ax_rng.axhline(r_max, color="#009E73", linestyle=":", linewidth=1.2)
        ax_rng.text(
            0.99,
            r_max - 0.06 * (r_max - r_min),
            f"有效观测带 [{r_min:.0f}, {r_max:.0f}] m",
            transform=ax_rng.get_yaxis_transform(),
            ha="right",
            va="top",
            fontsize=8.8,
            color="#006B4F",
            fontweight="bold",
        )
        ax_rng.set_ylabel("星间距离 r (m)")
        ax_rng.set_xlabel("仿真时间 t (s)")
        ax_rng.set_ylim(0.0, max(r_max * 1.12, max_rng_m * 1.08))
        ax_rng.set_xlim(0.0, max(t_end, 1.0))
        _style_2d_axis(ax_rng)

        # 汇总图例至顶部统一栏，绝不遮挡任何曲线
        handles_pos, labels_pos = ax_pos.get_legend_handles_labels()
        handles_pt, labels_pt = ax_pt.get_legend_handles_labels()
        handles_rng, labels_rng = ax_rng.get_legend_handles_labels()
        all_h = [*handles_pos, *handles_pt, *handles_rng]
        all_l = [*labels_pos, *labels_pt, *labels_rng]
        fig.legend(
            all_h,
            all_l,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=min(3, max(1, len(all_l))),
            frameon=True,
            framealpha=0.95,
            edgecolor="#CCCCCC",
        )
        fig.suptitle(
            title or "姿轨跟踪精度与光学视场持续观测时历对比",
            y=0.988,
            fontsize=13.0,
            fontweight="bold",
        )
        fig.subplots_adjust(top=0.855, bottom=0.075, left=0.10, right=0.97, hspace=0.18)
        return _save_figure(fig, out_path, dpi=self._dpi)

    def plot_control_saturation(
        self,
        traces: Mapping[str, EpisodeTrace] | Sequence[EpisodeTrace],
        limits: ActuatorLimits,
        out_path: str | Path,
        *,
        title: str | None = None,
        detail_controller: str | None = None,
    ) -> Path:
        """模板 3：执行器饱和对比（左列峰值包络，右列三轴分量 + ±0.5 N / ±0.02 N·m 红虚线）。"""
        trace_map = _normalize_traces(traces)
        f_max = limits.force_max_n
        t_max = limits.torque_max_nm

        if detail_controller is not None and detail_controller in trace_map:
            rep_name = detail_controller
        else:
            rep_name = list(trace_map.keys())[-1]
        rep_trace = trace_map[rep_name]

        fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), sharex="col", dpi=self._dpi)
        ax_f_env, ax_f_3d = axes[0, 0], axes[0, 1]
        ax_t_env, ax_t_3d = axes[1, 0], axes[1, 1]

        # 左列：多控制器推力与力矩无穷范数（最大单轴幅值）对比
        for idx, (name, tr) in enumerate(trace_map.items()):
            color, ls, lw = _controller_style(name, idx)
            lbl = _controller_label(name)
            f_inf = np.max(np.abs(tr.force_b), axis=1)
            t_inf = np.max(np.abs(tr.torque_b), axis=1)
            ax_f_env.plot(tr.t, f_inf, color=color, linestyle=ls, linewidth=lw, label=lbl)
            ax_t_env.plot(tr.t, t_inf, color=color, linestyle=ls, linewidth=lw)

        ax_f_env.axhline(
            f_max,
            color="#C00000",
            linestyle="--",
            linewidth=1.4,
            label=f"硬饱和上限 ({f_max:.2f} N / {t_max:.3f} N·m)",
        )
        ax_t_env.axhline(t_max, color="#C00000", linestyle="--", linewidth=1.4)

        ax_f_env.set_title("多控制器推力最大轴幅值对比", fontsize=11.0, pad=8)
        ax_f_env.set_ylabel(r"$\max_i |F_{b,i}|$ (N)")
        ax_f_env.set_ylim(0.0, f_max * 1.18)
        _style_2d_axis(ax_f_env)

        ax_t_env.set_title("多控制器飞轮力矩最大轴幅值对比", fontsize=11.0, pad=8)
        ax_t_env.set_ylabel(r"$\max_i |\tau_{b,i}|$ ($\mathrm{N\cdot m}$)")
        ax_t_env.set_xlabel("仿真时间 t (s)")
        ax_t_env.set_ylim(0.0, t_max * 1.18)
        _style_2d_axis(ax_t_env)

        # 右列：代表控制器的有符号三轴推力与力矩时历 + ± 硬饱和双红虚线
        axis_names = ("x 轴", "y 轴", "z 轴")
        for axis_idx in range(3):
            ax_f_3d.plot(
                rep_trace.t,
                rep_trace.force_b[:, axis_idx],
                color=_AXIS_COLORS[axis_idx],
                linewidth=1.45,
                label=axis_names[axis_idx],
            )
            ax_t_3d.plot(
                rep_trace.t,
                rep_trace.torque_b[:, axis_idx],
                color=_AXIS_COLORS[axis_idx],
                linewidth=1.45,
            )

        ax_f_3d.axhline(
            f_max, color="#C00000", linestyle="--", linewidth=1.35, label="± 硬饱和上限"
        )
        ax_f_3d.axhline(-f_max, color="#C00000", linestyle="--", linewidth=1.35)
        ax_t_3d.axhline(t_max, color="#C00000", linestyle="--", linewidth=1.35)
        ax_t_3d.axhline(-t_max, color="#C00000", linestyle="--", linewidth=1.35)

        rep_lbl = _controller_label(rep_name)
        ax_f_3d.set_title(f"三轴推力时历 — {rep_lbl} (±{f_max:.2f} N)", fontsize=11.0, pad=8)
        ax_f_3d.set_ylabel("推力分量 (N)")
        ax_f_3d.set_ylim(-f_max * 1.24, f_max * 1.24)
        _style_2d_axis(ax_f_3d)

        ax_t_3d.set_title(f"三轴飞轮力矩时历 — {rep_lbl} (±{t_max:.3f} N·m)", fontsize=11.0, pad=8)
        ax_t_3d.set_ylabel(r"力矩分量 ($\mathrm{N\cdot m}$)")
        ax_t_3d.set_xlabel("仿真时间 t (s)")
        ax_t_3d.set_ylim(-t_max * 1.24, t_max * 1.24)
        _style_2d_axis(ax_t_3d)

        # 两列独立外置图例置于各自子图标题之上，彻底杜绝任何文字重叠
        h_left, l_left = ax_f_env.get_legend_handles_labels()
        ax_f_env.legend(
            h_left,
            l_left,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.13),
            ncol=min(2, len(l_left)),
            frameon=True,
            framealpha=0.94,
            edgecolor="#CCCCCC",
            fontsize=8.3,
        )
        h_right, l_right = ax_f_3d.get_legend_handles_labels()
        ax_f_3d.legend(
            h_right,
            l_right,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.14),
            ncol=4,
            frameon=True,
            framealpha=0.94,
            edgecolor="#CCCCCC",
            fontsize=8.4,
        )

        fig.suptitle(
            title or "推力与飞轮力矩执行器饱和特性分析",
            y=0.988,
            fontsize=13.0,
            fontweight="bold",
        )
        fig.subplots_adjust(
            top=0.79, bottom=0.085, left=0.085, right=0.97, hspace=0.30, wspace=0.24
        )
        return _save_figure(fig, out_path, dpi=self._dpi)

    def plot_training_curves(
        self,
        jsonl_path: str | Path,
        out_path: str | Path,
        *,
        title: str | None = None,
    ) -> Path:
        """模板 4a：解析 ``metrics.jsonl`` 绘制离线 RL 回报收敛曲线与三阶段课程晋级进程。"""
        src = Path(jsonl_path)
        if not src.is_file():
            raise FileNotFoundError(f"找不到训练日志文件：{src}")

        ep_steps: list[float] = []
        ep_returns: list[float] = []
        ep_stages: list[int] = []
        ep_fov: list[float] = []
        eval_steps: list[float] = []
        eval_returns: list[float] = []
        eval_stages: list[int] = []
        eval_fov: list[float] = []
        promotions: list[tuple[float, int]] = []
        promoted_targets: set[int] = set()

        last_stage: int | None = None
        for raw_line in src.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            rec: dict[str, Any] = json.loads(line)
            event = str(rec.get("event", "")).strip().lower()
            step = float(rec.get("step", 0))
            stage = int(rec.get("stage", -1))

            if event == "episode" or ("return" in rec and event != "eval"):
                ep_steps.append(step)
                ep_returns.append(float(rec["return"]))
                if stage >= 0:
                    ep_stages.append(stage)
                if "fov_retention" in rec:
                    ep_fov.append(float(rec["fov_retention"]) * 100.0)
                if bool(rec.get("promoted", False)):
                    next_stage = stage + 1 if stage >= 0 else 1
                    if next_stage not in promoted_targets:
                        promotions.append((step, next_stage))
                        promoted_targets.add(next_stage)
                    last_stage = next_stage
                else:
                    if (
                        stage >= 0
                        and last_stage is not None
                        and stage > last_stage
                        and stage not in promoted_targets
                    ):
                        promotions.append((step, stage))
                        promoted_targets.add(stage)
                    if stage >= 0:
                        last_stage = max(last_stage, stage) if last_stage is not None else stage
            elif event == "eval" or "eval_return" in rec:
                eval_steps.append(step)
                eval_returns.append(float(rec["eval_return"]))
                if stage >= 0:
                    eval_stages.append(stage)
                    if (
                        last_stage is not None
                        and stage > last_stage
                        and stage not in promoted_targets
                    ):
                        promotions.append((step, stage))
                        promoted_targets.add(stage)
                    last_stage = max(last_stage, stage) if last_stage is not None else stage
                if "eval_fov_retention" in rec:
                    eval_fov.append(float(rec["eval_fov_retention"]) * 100.0)

        if not ep_steps and not eval_steps:
            raise ValueError(f"日志文件 '{src}' 中未包含有效的 episode 或 eval 记录。")

        fig, (ax_ret, ax_stage) = plt.subplots(
            2, 1, figsize=(9.2, 6.8), sharex=True, dpi=self._dpi
        )

        # 上图：训练回合回报（原始 + 滑动均值）与确定性评测回报
        if ep_steps:
            ep_x = np.asarray(ep_steps, dtype=np.float64)
            ep_y = np.asarray(ep_returns, dtype=np.float64)
            ax_ret.plot(
                ep_x, ep_y, color="#56B4E9", alpha=0.32, linewidth=1.0, label="训练单回合回报"
            )
            smooth_win = max(1, min(15, ep_y.size // 4))
            ax_ret.plot(
                ep_x,
                _moving_average(ep_y, smooth_win),
                color="#0072B2",
                linewidth=1.85,
                label=f"训练回报滑动均值 (W={smooth_win})",
            )
        if eval_steps:
            ax_ret.plot(
                np.asarray(eval_steps, dtype=np.float64),
                np.asarray(eval_returns, dtype=np.float64),
                color="#D55E00",
                marker="o",
                markersize=4.8,
                linewidth=1.9,
                label="确定性评测回报",
            )

        for idx_p, (p_step, p_stage) in enumerate(promotions):
            lbl = "课程阶段晋级" if idx_p == 0 else None
            ax_ret.axvline(
                p_step, color="#7A5195", linestyle="--", linewidth=1.2, alpha=0.8, label=lbl
            )
            ax_stage.axvline(p_step, color="#7A5195", linestyle="--", linewidth=1.2, alpha=0.8)
            ax_ret.annotate(
                f"→ 阶段 {p_stage}",
                xy=(p_step, 0.94),
                xycoords=("data", "axes fraction"),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=8.5,
                color="#5B3475",
                fontweight="bold",
            )

        ax_ret.set_ylabel("累计回报")
        _style_2d_axis(ax_ret)

        # 下图：左轴课程阶段阶梯曲线，右轴视场保持率 (%)
        stage_x = ep_steps if ep_stages else eval_steps
        stage_y = ep_stages if ep_stages else eval_stages
        if stage_x and stage_y and len(stage_x) == len(stage_y):
            ax_stage.step(
                np.asarray(stage_x, dtype=np.float64),
                np.asarray(stage_y, dtype=np.float64),
                where="post",
                color="#0072B2",
                linewidth=2.0,
                marker="o" if len(stage_x) <= 2 else None,
                markersize=4.5,
                label="课程阶段",
            )
            max_st = max(2, max(stage_y))
            ax_stage.set_yticks(list(range(max_st + 1)))
            ax_stage.set_ylim(-0.2, max_st + 0.35)
        else:
            ax_stage.set_ylim(-0.2, 2.35)

        ax_stage.set_ylabel("课程阶段", color="#0072B2")
        ax_stage.set_xlabel("环境交互步数 (Step)")
        _style_2d_axis(ax_stage)

        fov_x = eval_steps if eval_fov else ep_steps
        fov_y = eval_fov if eval_fov else ep_fov
        ax_fov_handles: list[Any] = []
        ax_fov_labels: list[str] = []
        if fov_x and fov_y and len(fov_x) == len(fov_y):
            ax_fov = ax_stage.twinx()
            ax_fov.spines["top"].set_visible(False)
            ax_fov.grid(False)
            ax_fov.plot(
                np.asarray(fov_x, dtype=np.float64),
                np.asarray(fov_y, dtype=np.float64),
                color="#009E73",
                marker="s",
                markersize=4.2,
                linewidth=1.6,
                label="15° 视场保持率 (%)",
            )
            ax_fov.set_ylabel("视场保持率 (%)", color="#009E73")
            ax_fov.set_ylim(0.0, 108.0)
            ax_fov_handles, ax_fov_labels = ax_fov.get_legend_handles_labels()

        h1, l1 = ax_ret.get_legend_handles_labels()
        h2, l2 = ax_stage.get_legend_handles_labels()
        all_h = [*h1, *h2, *ax_fov_handles]
        all_l = [*l1, *l2, *ax_fov_labels]
        fig.legend(
            all_h,
            all_l,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=min(3, max(1, len(all_l))),
            frameon=True,
            framealpha=0.95,
            edgecolor="#CCCCCC",
        )
        fig.suptitle(
            title or "残差强化学习训练收敛与课程晋级曲线",
            y=0.985,
            fontsize=13.0,
            fontweight="bold",
        )
        fig.subplots_adjust(top=0.84, bottom=0.09, left=0.10, right=0.90, hspace=0.18)
        return _save_figure(fig, out_path, dpi=self._dpi)

    def plot_metrics_bars(
        self,
        summary_rows: Sequence[BenchmarkSummaryRow | Mapping[str, Any]],
        out_path: str | Path,
        *,
        title: str | None = None,
    ) -> Path:
        """模板 4b：多维度定量指标分组柱状对比图（精度 / 指向 / 视场 / 脱锁 / 能耗 / 实时性）。"""
        if not summary_rows:
            raise ValueError("summary_rows 不能为空。")

        flat_rows: list[dict[str, Any]] = []
        std_rows: list[Mapping[str, float] | None] = []
        for item in summary_rows:
            if isinstance(item, BenchmarkSummaryRow):
                flat_rows.append(item.to_flat_dict())
                std_rows.append(
                    item.metrics_std.to_dict()
                    if (item.metrics_std is not None and item.n_runs > 1)
                    else None
                )
            else:
                flat_rows.append(dict(item))
                raw_std = item.get("std")
                std_rows.append(raw_std if isinstance(raw_std, Mapping) else None)

        scenarios: list[str] = list(dict.fromkeys(str(r["scenario_id"]) for r in flat_rows))
        controllers: list[str] = list(dict.fromkeys(str(r["controller"]) for r in flat_rows))
        lookup: dict[tuple[str, str], tuple[dict[str, Any], Mapping[str, float] | None]] = {
            (str(r["scenario_id"]), str(r["controller"])): (r, s)
            for r, s in zip(flat_rows, std_rows, strict=True)
        }

        panels: tuple[tuple[str, str, float, str, bool], ...] = (
            ("pos_rmse_m", "位置跟踪 RMSE (m)", 1.0, "{:.2f}", False),
            ("pointing_rmse_deg", "载荷指向 RMSE (°)", 1.0, "{:.2f}", False),
            ("fov_retention_rate", "15° 视场保持率 (%)", 100.0, "{:.1f}", False),
            ("max_reacquisition_time_s", "最长脱锁重捕时长 (s)", 1.0, "{:.1f}", False),
            ("delta_v_mps", r"速度增量 $\Delta v$ (m/s)", 1.0, "{:.2f}", False),
            ("cpu_ms_mean", "单步 CPU 耗时 (ms)", 1.0, "{:.3f}", True),
        )

        fig_w = 14.4 if len(scenarios) >= 6 else 12.6
        fig_h = 8.4 if len(scenarios) >= 6 else 7.6
        fig, axes_grid = plt.subplots(2, 3, figsize=(fig_w, fig_h), dpi=self._dpi)
        axes_flat = axes_grid.ravel()
        x_base = np.arange(len(scenarios), dtype=np.float64)
        n_ctrl = len(controllers)
        bar_w = min(0.24, 0.78 / max(1, n_ctrl))

        legend_handles: list[Any] = []
        legend_labels: list[str] = []

        for p_idx, (key, ylabel, scale, val_fmt, allow_log) in enumerate(panels):
            ax = axes_flat[p_idx]
            positive_vals: list[float] = []
            all_vals: list[float] = []

            for c_idx, ctrl in enumerate(controllers):
                offset = (c_idx - 0.5 * (n_ctrl - 1)) * bar_w
                vals = np.zeros(len(scenarios), dtype=np.float64)
                errs = np.zeros(len(scenarios), dtype=np.float64)
                has_err = False
                for s_idx, sc in enumerate(scenarios):
                    entry = lookup.get((sc, ctrl))
                    if entry is not None:
                        row_dict, std_dict = entry
                        v = float(row_dict.get(key, 0.0)) * scale
                        vals[s_idx] = v
                        all_vals.append(v)
                        if v > 0.0:
                            positive_vals.append(v)
                        if std_dict is not None and key in std_dict:
                            errs[s_idx] = float(std_dict[key]) * scale
                            has_err = True

                color, _, _ = _controller_style(ctrl, c_idx)
                bars = ax.bar(
                    x_base + offset,
                    vals,
                    width=bar_w * 0.92,
                    color=color,
                    alpha=0.88,
                    edgecolor="#222222",
                    linewidth=0.55,
                    yerr=errs if has_err else None,
                    capsize=2.5 if has_err else 0.0,
                    label=_controller_label(ctrl),
                )
                if p_idx == 0:
                    legend_handles.append(bars[0])
                    legend_labels.append(_controller_label(ctrl))

                rotate_lbl = 90 if n_ctrl >= 5 else (55 if n_ctrl >= 4 else 0)
                lbl_fs = 6.4 if n_ctrl >= 5 else (7.0 if n_ctrl >= 4 else 7.6)
                for bar_obj, v_num in zip(bars, vals, strict=True):
                    x_txt = bar_obj.get_x() + bar_obj.get_width() * 0.5
                    ax.annotate(
                        val_fmt.format(v_num),
                        xy=(x_txt, max(v_num, 0.0)),
                        xytext=(0, 3 if rotate_lbl else 5),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        rotation=rotate_lbl,
                        fontsize=lbl_fs,
                        color="#222222",
                    )

            use_log = (
                allow_log
                and len(positive_vals) == len(all_vals)
                and len(positive_vals) >= 2
                and (max(positive_vals) / max(min(positive_vals), 1e-9) > 25.0)
            )
            if use_log:
                ax.set_yscale("log")
                ax.set_ylim(min(positive_vals) * 0.5, max(positive_vals) * 3.8)
            elif key == "fov_retention_rate":
                ax.set_ylim(0.0, 128.0 if n_ctrl >= 4 else 118.0)
            else:
                top_val = max(all_vals) if all_vals else 1.0
                ax.set_ylim(0.0, max(top_val * (1.34 if n_ctrl >= 4 else 1.24), 0.1))

            ax.set_ylabel(ylabel)
            ax.set_xticks(x_base)
            if len(scenarios) >= 6:
                ax.set_xticklabels(
                    [_scenario_label(sc) for sc in scenarios],
                    fontsize=8.2,
                    rotation=28,
                    ha="right",
                )
            else:
                ax.set_xticklabels([_scenario_label(sc) for sc in scenarios], fontsize=9.0)
            _style_2d_axis(ax)
            ax.tick_params(axis="x", direction="out", length=4.0, width=0.8)

        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=min(6, max(1, len(legend_labels))),
            frameon=True,
            framealpha=0.95,
            edgecolor="#CCCCCC",
        )
        fig.suptitle(
            title or "多工况多控制器六维定量性能对比",
            y=0.988,
            fontsize=13.5,
            fontweight="bold",
        )
        fig.subplots_adjust(
            top=0.875,
            bottom=0.14 if len(scenarios) >= 6 else 0.085,
            left=0.065,
            right=0.985,
            hspace=0.42 if len(scenarios) >= 6 else 0.30,
            wspace=0.25,
        )
        return _save_figure(fig, out_path, dpi=self._dpi)
