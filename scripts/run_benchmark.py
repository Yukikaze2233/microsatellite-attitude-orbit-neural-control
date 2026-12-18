"""黄金四方统一基准评测与 300 DPI 中文论文出图一键 CLI。

示例：
    python scripts/run_benchmark.py \\
        --controllers pd smc mpc \\
        --scenarios s1_nominal s4_evasive_eci \\
        --duration 80 \\
        --output-dir results/baseline_preview

    python scripts/run_benchmark.py \\
        --controllers pd smc mpc \\
        --rl-checkpoint sac_residual=checkpoints/release/best_actor.pt \\
        --scenarios s1_nominal s2_large_sat s4_evasive_eci \\
        --output-dir results/golden_matrix
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from microsat_ipac.core.experiment import (
    attach_benchmark_to_experiment,
    collect_runtime_info,
)
from microsat_ipac.evaluation import (
    BenchmarkRunner,
    ControllerSpec,
    PaperPlotter,
    export_summary_csv,
    export_summary_json,
    format_markdown_table,
)


def _parse_rl_checkpoint_arg(
    raw: str, *, device: str, default_safety_filter: str | None = None
) -> ControllerSpec:
    text = raw.strip()
    sf = default_safety_filter
    if "@" in text:
        text, sf_raw = text.rsplit("@", 1)
        sf = sf_raw.strip() or sf
    if "=" in text:
        label, path_str = text.split("=", 1)
        label = label.strip()
        path = Path(path_str.strip())
    else:
        path = Path(text)
        label = path.stem
    if not label:
        raise ValueError(f"无效的 --rl-checkpoint 参数 '{raw}'：控制器名称不能为空。")
    return ControllerSpec.from_checkpoint(label, path, device=device, safety_filter=sf)


def _parse_classic_arg(raw: str, *, default_safety_filter: str | None = None) -> ControllerSpec:
    text = raw.strip()
    sf = default_safety_filter
    if "@" in text:
        base, sf_raw = text.rsplit("@", 1)
        sf = sf_raw.strip() or sf
        base = base.strip().lower()
        return ControllerSpec(name=f"{base}_{sf}", kind=base, safety_filter=sf)
    return ControllerSpec.from_name(text, safety_filter=sf)


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="微纳卫星姿轨一体化控制（IPAC）黄金四方统一评测与 300 DPI 中文论文出图 CLI"
    )
    parser.add_argument(
        "--controllers",
        nargs="*",
        default=["pd", "smc", "mpc"],
        help="经典控制器注册名列表（如 pd smc mpc），默认 pd smc mpc。",
    )
    parser.add_argument(
        "--rl-checkpoint",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="按需延迟加载的 RL 发行权重（可重复传参），格式为 <name=path.pt> 或 <path.pt>。",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["s1_nominal", "s4_evasive_eci"],
        help="场景短名或 YAML 路径列表（如 s1_nominal s2_large_sat s3_robust_dr s4_evasive_eci）。",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="可选覆盖全部场景的仿真时长 [s]（默认读取各场景 YAML 配置）。",
    )
    parser.add_argument(
        "--mc-runs",
        type=int,
        default=None,
        help="可选限制多组蒙特卡洛场景（如 s3_robust_dr）的最大运行次数。",
    )
    parser.add_argument(
        "--safety-filter",
        type=str,
        default=None,
        choices=["fov_cbf"],
        help="可选全局运行时安全滤子（如 fov_cbf）；亦可单控器用 NAME=PATH@fov_cbf 指定。",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="RL 策略推理设备（默认 cpu，强制单线程测速）。",
    )
    parser.add_argument(
        "--training-log",
        type=Path,
        default=None,
        help="可选训练日志 metrics.jsonl 路径，传入时同步生成训练收敛与课程晋级图。",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="输出 PNG 图像分辨率（默认 300 DPI）。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/baseline_preview"),
        help="汇总表格与中文 PNG 图输出目录（默认 results/baseline_preview）。",
    )
    parser.add_argument(
        "--link-experiment",
        type=str,
        default=None,
        help="可选关联实验编号或归档目录（如 exp_20261216_...），自动回写评测表格与台账。",
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=Path("experiments"),
        help="实验档案根目录（与 --link-experiment 配合使用，默认 experiments）。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """运行统一评测矩阵并导出 JSON/CSV/Markdown 三线表与全套 300 DPI 中文论文图。"""
    args = build_parser().parse_args(argv)

    specs: list[ControllerSpec] = [
        _parse_classic_arg(c, default_safety_filter=args.safety_filter)
        for c in (args.controllers or [])
    ]
    for raw_ckpt in args.rl_checkpoint:
        specs.append(
            _parse_rl_checkpoint_arg(
                raw_ckpt, device=args.device, default_safety_filter=args.safety_filter
            )
        )
    if not specs:
        raise ValueError(
            "至少需要指定一个经典控制器（--controllers）或 RL 权重（--rl-checkpoint）。"
        )

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = BenchmarkRunner()
    result = runner.run_matrix(
        controllers=specs,
        scenarios=args.scenarios,
        duration_s=args.duration,
        max_mc_runs=args.mc_runs,
    )

    # 1. 导出定量指标真源（JSON / CSV / 论文三线表 Markdown）
    summary_json = export_summary_json(
        result.rows,
        out_dir / "summary.json",
        metadata={
            "controllers": [s.name for s in specs],
            "scenarios": list(result.scenarios.keys()),
            "duration_override_s": args.duration,
            "mc_runs_cap": args.mc_runs,
        },
    )
    summary_csv = export_summary_csv(result.rows, out_dir / "summary.csv")
    md_table = format_markdown_table(result.rows)
    summary_md = out_dir / "summary.md"
    summary_md.write_text(
        "# 微纳卫星姿轨一体化控制（IPAC）统一基准评测汇总\n\n" + md_table + "\n",
        encoding="utf-8",
    )
    bench_meta_path = out_dir / "benchmark_meta.json"
    bench_meta_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC)
                .astimezone()
                .isoformat(timespec="seconds"),
                "controllers": [s.name for s in specs],
                "scenarios": list(result.scenarios.keys()),
                "duration_override_s": args.duration,
                "mc_runs_cap": args.mc_runs,
                "device": args.device,
                "training_log": str(args.training_log) if args.training_log is not None else None,
                "runtime": collect_runtime_info(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. 生成全套 300 DPI 中文论文级插图
    plotter = PaperPlotter(dpi=args.dpi)
    generated_figs: list[Path] = []
    for sc_id, traces in result.traces_by_scenario.items():
        meta = result.scenarios[sc_id]
        generated_figs.append(
            plotter.plot_3d_trajectories(
                traces,
                out_dir / f"{sc_id}_3d_trajectories.png",
                title=f"{meta.scenario_name} — 三维相对绕飞轨迹对比",
            )
        )
        generated_figs.append(
            plotter.plot_tracking_and_fov(
                traces,
                meta.obs_cfg,
                out_dir / f"{sc_id}_tracking_fov.png",
                title=f"{meta.scenario_name} — 跟踪误差与光学视场观测时历",
            )
        )
        generated_figs.append(
            plotter.plot_control_saturation(
                traces,
                meta.limits,
                out_dir / f"{sc_id}_control_saturation.png",
                title=f"{meta.scenario_name} — 推力与飞轮力矩硬饱和特性",
            )
        )

    generated_figs.append(
        plotter.plot_metrics_bars(
            result.rows,
            out_dir / "metrics_comparison_bars.png",
            title="黄金四方多工况六维定量性能对比",
        )
    )
    if args.training_log is not None:
        generated_figs.append(
            plotter.plot_training_curves(
                args.training_log,
                out_dir / "training_curves.png",
            )
        )

    if args.link_experiment:
        rl_names = [s.name for s in specs if s.name not in {"pd", "smc", "mpc"}]
        linked_meta = attach_benchmark_to_experiment(
            args.link_experiment,
            out_dir,
            controller_name=rl_names[0] if len(rl_names) == 1 else None,
            archive_root=args.archive_root,
        )
        print(f"[完成] 已关联回写实验档案与台账: {linked_meta}")

    print(md_table)
    print(f"\n[完成] 汇总文件: {summary_md}, {summary_json}, {summary_csv}")
    print(f"[完成] 300 DPI 中文图 ({len(generated_figs)} 张，字体 {plotter.font_name}):")
    for fig_path in generated_figs:
        print(f"  - {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
