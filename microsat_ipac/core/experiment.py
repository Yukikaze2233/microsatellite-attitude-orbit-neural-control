"""Layer 0 统一实验记录、双写日志与轻量归档台账（零 Torch 依赖，供训练与评测复用）。

核心契约：
- 每次训练自动生成唯一 ``run_id`` 并禁止静默覆盖历史实验（除非显式 ``overwrite=True``）；
- 自动保存解析后的 ``config_resolved.yaml``、运行元数据 ``run_meta.json`` 与终端双写日志
  ``train.log``，结束后同步轻量文本记录至 ``experiments/<run_id>/`` 并更新全局台账
  ``experiments/registry.jsonl`` 与人类可读总表 ``docs/EXPERIMENTS.md``；
- 评测脚本可通过 ``attach_benchmark_to_experiment`` 将四方基准汇总回写到对应实验档案。
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

import yaml

__all__ = [
    "ExperimentRun",
    "attach_benchmark_to_experiment",
    "collect_runtime_info",
    "generate_run_id",
    "load_registry",
    "render_experiments_markdown",
    "upsert_registry_record",
]

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_LIGHTWEIGHT_TRAIN_FILES: tuple[str, ...] = (
    "config_resolved.yaml",
    "run_meta.json",
    "train.log",
    "metrics.jsonl",
)
_LIGHTWEIGHT_BENCH_FILES: tuple[str, ...] = (
    "summary.md",
    "summary.csv",
    "summary.json",
    "benchmark_meta.json",
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def _slugify(text: str) -> str:
    cleaned = _SAFE_SLUG_RE.sub("_", text.strip()).strip("_")
    return cleaned or "run"


def generate_run_id(
    algo_name: str,
    seed: int,
    *,
    run_name: str | None = None,
    now: datetime | None = None,
) -> str:
    """生成按时间排序且全局唯一的实验编号，如 ``exp_20261216_050000_sac_residual_v2_s42``。"""
    ts = (now if now is not None else datetime.now(UTC).astimezone()).strftime(
        "%Y%m%d_%H%M%S"
    )
    parts = ["exp", ts]
    if run_name:
        parts.append(_slugify(run_name))
    parts.append(_slugify(algo_name))
    parts.append(f"s{int(seed)}")
    return "_".join(parts)


def _git_cmd(args: Sequence[str], cwd: Path | None = None) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def collect_runtime_info(*, repo_root: Path | None = None) -> dict[str, Any]:
    """采集 Git 版本、Python/依赖库与软硬件运行环境信息（绝不主动 import torch）。"""
    git_sha = _git_cmd(["rev-parse", "--short", "HEAD"], cwd=repo_root) or "unknown"
    git_branch = _git_cmd(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root) or "unknown"
    status_out = _git_cmd(["status", "--porcelain"], cwd=repo_root)
    git_dirty: bool | None = (len(status_out) > 0) if status_out is not None else None

    info: dict[str, Any] = {
        "git_sha": git_sha,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
    }
    if "numpy" in sys.modules:
        info["numpy"] = getattr(sys.modules["numpy"], "__version__", "unknown")
    if "torch" in sys.modules:
        torch_mod: Any = sys.modules["torch"]
        info["torch"] = getattr(torch_mod, "__version__", "unknown")
        info["torch_threads"] = int(torch_mod.get_num_threads())
        cuda_ok = bool(torch_mod.cuda.is_available())
        info["cuda_available"] = cuda_ok
        if cuda_ok:
            info["gpu_name"] = str(torch_mod.cuda.get_device_name(0))
    return info


class _TeeStream:
    """将标准输出透明镜像写入日志文件，同时保留实时终端打印。"""

    def __init__(self, primary: TextIO, log_file: TextIO) -> None:
        self._primary = primary
        self._log = log_file

    def write(self, data: str) -> int:
        written = self._primary.write(data)
        self._log.write(data)
        return written

    def flush(self) -> None:
        self._primary.flush()
        self._log.flush()

    def isatty(self) -> bool:
        return bool(self._primary.isatty())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._primary, name)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def load_registry(registry_path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL 实验总台账（若尚不存在则返回空列表）。"""
    path = Path(registry_path)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def upsert_registry_record(
    registry_path: str | Path,
    record: Mapping[str, Any],
    *,
    ledger_md: str | Path | None = None,
) -> list[dict[str, Any]]:
    """按 ``run_id`` 幂等写入或更新 JSONL 台账（带文件锁，并发多种子安全），并刷新总表。"""
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    lock_fh = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            import fcntl

            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        records = load_registry(path)
        run_id = str(record["run_id"])
        new_rec = dict(record)

        replaced = False
        for idx, existing in enumerate(records):
            if str(existing.get("run_id")) == run_id:
                records[idx] = new_rec
                replaced = True
                break
        if not replaced:
            records.append(new_rec)

        lines = [json.dumps(r, ensure_ascii=False, default=_json_default) for r in records]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if ledger_md is not None:
            md_path = Path(ledger_md)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(render_experiments_markdown(records), encoding="utf-8")
        return records
    finally:
        lock_fh.close()


def _fmt_opt(val: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if isinstance(val, int | float) and not isinstance(val, bool):
        return f"{val:{fmt}}{suffix}"
    return "—"


def render_experiments_markdown(records: Sequence[Mapping[str, Any]]) -> str:
    """将 JSONL 台账渲染为论文级可读的 Markdown 实验总表（单源驱动，零人工漂移）。"""
    header = [
        "# 实验追踪与训练归档总台账（EXPERIMENTS）",
        "",
        (
            "> 本文件由 `microsat_ipac.core.experiment` 根据 "
            "`experiments/registry.jsonl` 自动同步生成。"
        ),
        (
            "> 每次运行 `scripts/train_rl.py` 与 "
            "`scripts/run_benchmark.py --link-experiment` "
            "均自动归档配置快照、训练日志、评测汇总并更新下表。"
        ),
        "",
        "## 1. 训练实验总览",
        "",
        (
            "| 实验编号 (`run_id`) | 状态 | 算法 | Seed | 决策步 / 物理步 | 最佳阶段 | "
            "最佳评测回报 | S1 位置 (m) | S3 位置 (m) | S4-ECI 位置 (m) | S4 FOV (%) | "
            "耗时 (min) | Git | 备注 |"
        ),
        (
            "| :--- | :---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | :---: | :--- |"
        ),
    ]
    rows: list[str] = []
    for rec in records:
        run_id = str(rec.get("run_id", ""))
        status = str(rec.get("status", "unknown"))
        algo = str(rec.get("algorithm", "—"))
        seed = rec.get("seed", "—")
        summary = rec.get("summary") or {}
        action_repeat = int(rec.get("action_repeat", 1))
        total_steps = summary.get("total_steps", rec.get("total_steps"))
        if isinstance(total_steps, int):
            steps_cell = f"{total_steps:,} / {total_steps * action_repeat:,}"
        else:
            steps_cell = "—"
        best_stage = summary.get("best_eval_stage", "—")
        best_ret = _fmt_opt(summary.get("best_eval_return"), ".1f")

        bench = rec.get("benchmark_summary") or {}
        s1_pos = _fmt_opt((bench.get("s1_nominal") or {}).get("pos_rmse_m"), ".3f")
        s3_pos = _fmt_opt((bench.get("s3_robust_dr") or {}).get("pos_rmse_m"), ".3f")
        s4_pos = _fmt_opt((bench.get("s4_evasive_eci") or {}).get("pos_rmse_m"), ".3f")
        s4_fov = _fmt_opt((bench.get("s4_evasive_eci") or {}).get("fov_retention_pct"), ".1f")

        dur_s = rec.get("duration_s")
        dur_min = f"{float(dur_s) / 60.0:.1f}" if isinstance(dur_s, int | float) else "—"
        git_sha = str((rec.get("runtime") or {}).get("git_sha", "—"))
        notes = str(rec.get("notes", "")).replace("|", "\\|").replace("\n", " ")
        rows.append(
            f"| `{run_id}` | {status} | {algo} | {seed} | {steps_cell} | "
            f"{best_stage} | {best_ret} | {s1_pos} | {s3_pos} | {s4_pos} | {s4_fov} | "
            f"{dur_min} | `{git_sha}` | {notes} |"
        )

    footer = [
        "",
        "## 2. 单次实验归档结构规范",
        "",
        "每次实验在 `experiments/<run_id>/` 下保留轻量可复现档案（纳入 Git 版本管理）：",
        "",
        "- `config_resolved.yaml`：合并继承链后的完整物理与超参数快照；",
        "- `run_meta.json`：实验编号、起止时间、耗时、Git SHA、CLI 参数、软硬件环境与评测摘要；",
        "- `train.log`：完整终端双写训练日志（含课程晋级与每轮评测输出）；",
        "- `metrics.jsonl`：逐回合与逐轮评测结构化指标流；",
        "- `benchmark/summary.{md,csv,json}`：四方基准评测三线表与原始数值。",
        "",
        (
            "大体积训练断点（`train_checkpoint.pt`）与 300 DPI 图片存于本地 `results/` "
            "与 Windows 归档目录；发行推理权重（`< 350 KB`）归档于 `checkpoints/release/`。"
        ),
        "",
    ]
    return "\n".join([*header, *rows, *footer])


def _sync_lightweight_files(src_dir: Path, dst_dir: Path, filenames: Sequence[str]) -> list[str]:
    copied: list[str] = []
    if src_dir.resolve() == dst_dir.resolve():
        for name in filenames:
            if (src_dir / name).is_file():
                copied.append(name)
        return copied
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, dst_dir / name)
            copied.append(name)
    return copied


class ExperimentRun:
    """单次训练实验生命周期管理器：防覆盖目录保护、配置冻结、双写日志与自动台账归档。"""

    def __init__(
        self,
        *,
        run_id: str,
        output_dir: str | Path,
        resolved_config: Mapping[str, Any],
        cli_args: Mapping[str, Any],
        algorithm: str,
        seed: int,
        action_repeat: int = 1,
        notes: str = "",
        archive_root: str | Path | None = Path("experiments"),
        ledger_md: str | Path | None = Path("docs/EXPERIMENTS.md"),
        overwrite: bool = False,
        resume: bool = False,
    ) -> None:
        self.run_id = run_id
        self.output_dir = Path(output_dir)
        self._resolved_config = dict(resolved_config)
        self._cli_args = dict(cli_args)
        self._algorithm = str(algorithm)
        self._seed = int(seed)
        self._action_repeat = int(action_repeat)
        self._notes = str(notes)
        self._archive_root = Path(archive_root) if archive_root is not None else None
        self._ledger_md = Path(ledger_md) if ledger_md is not None else None
        self._overwrite = bool(overwrite)
        self._resume = bool(resume)

        self._t0: float = 0.0
        self._meta: dict[str, Any] = {}
        self._orig_stdout: TextIO | None = None
        self._log_fh: TextIO | None = None
        self._active: bool = False

    @property
    def archive_dir(self) -> Path | None:
        return (self._archive_root / self.run_id) if self._archive_root is not None else None

    @property
    def meta_path(self) -> Path:
        return self.output_dir / "run_meta.json"

    @property
    def log_path(self) -> Path:
        return self.output_dir / "train.log"

    @property
    def config_snapshot_path(self) -> Path:
        return self.output_dir / "config_resolved.yaml"

    def start(self) -> ExperimentRun:
        """初始化输出目录、冻结配置快照、记录运行元数据并开启终端双写日志。"""
        if self.meta_path.is_file() and not self._overwrite and not self._resume:
            raise FileExistsError(
                f"实验目录 '{self.output_dir}' 已存在历史记录（{self.meta_path.name}）。"
                "为防止覆盖历史实验，请更换 --output-dir / --run-name，或显式传入 --overwrite。"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.config_snapshot_path.write_text(
            yaml.safe_dump(self._resolved_config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        self._t0 = time.perf_counter()
        self._meta = {
            "run_id": self.run_id,
            "status": "running",
            "started_at": _utc_now_iso(),
            "finished_at": None,
            "duration_s": None,
            "algorithm": self._algorithm,
            "seed": self._seed,
            "action_repeat": self._action_repeat,
            "notes": self._notes,
            "output_dir": str(self.output_dir),
            "cli_args": self._cli_args,
            "runtime": collect_runtime_info(),
            "summary": None,
            "benchmark_summary": None,
            "error": None,
        }
        _write_json(self.meta_path, self._meta)

        log_fh: TextIO = (
            self.log_path.open("a", encoding="utf-8")
            if self._resume
            else self.log_path.open("w", encoding="utf-8")
        )
        self._log_fh = log_fh
        self._orig_stdout = sys.stdout
        sys.stdout = _TeeStream(self._orig_stdout, log_fh)
        self._active = True
        print(
            f"[experiment] start run_id={self.run_id} output_dir={self.output_dir} "
            f"git={self._meta['runtime']['git_sha']}",
            flush=True,
        )
        return self

    def finish(
        self,
        *,
        summary: Mapping[str, Any] | None = None,
        status: str = "completed",
        error: str | None = None,
    ) -> Path:
        """写回结束状态与指标摘要、关闭日志流并自动归档至 ``experiments/`` 台账。"""
        duration_s = round(max(0.0, time.perf_counter() - self._t0), 2)
        self._meta["status"] = status
        self._meta["finished_at"] = _utc_now_iso()
        self._meta["duration_s"] = duration_s
        if summary is not None:
            self._meta["summary"] = dict(summary)
        if error is not None:
            self._meta["error"] = error

        if self._active:
            print(
                f"[experiment] finish run_id={self.run_id} status={status} "
                f"duration={duration_s:.1f}s",
                flush=True,
            )
            if self._orig_stdout is not None:
                sys.stdout = self._orig_stdout
                self._orig_stdout = None
            if self._log_fh is not None:
                self._log_fh.flush()
                self._log_fh.close()
                self._log_fh = None
            self._active = False

        _write_json(self.meta_path, self._meta)

        if self._archive_root is not None:
            arc_dir = self._archive_root / self.run_id
            _sync_lightweight_files(self.output_dir, arc_dir, _LIGHTWEIGHT_TRAIN_FILES)
            self._meta["archive_dir"] = str(arc_dir)
            _write_json(arc_dir / "run_meta.json", self._meta)
            upsert_registry_record(
                self._archive_root / "registry.jsonl",
                self._meta,
                ledger_md=self._ledger_md,
            )
        return self.meta_path

    def __enter__(self) -> ExperimentRun:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_tb
        if self._active:
            if exc_type is not None:
                self.finish(status="failed", error=f"{exc_type.__name__}: {exc_val}")
            else:
                self.finish(status="completed")


def _extract_rl_benchmark_summary(
    summary_json_path: Path,
    *,
    preferred_controller: str | None = None,
) -> dict[str, dict[str, Any]]:
    payload = json.loads(summary_json_path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if not isinstance(rows, list):
        return {}

    classical = {"pd", "smc", "mpc"}
    extracted: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        ctrl = str(row.get("controller", ""))
        if preferred_controller is not None:
            if ctrl != preferred_controller:
                continue
        elif ctrl in classical:
            continue
        sc = str(row.get("scenario_id") or row.get("scenario") or "")
        if not sc:
            continue
        fov_rate = row.get("fov_retention_rate")
        fov_pct = float(fov_rate) * 100.0 if isinstance(fov_rate, int | float) else None
        extracted[sc] = {
            "controller": ctrl,
            "pos_rmse_m": row.get("pos_rmse_m"),
            "pos_steady_m": row.get("pos_steady_m"),
            "pointing_rmse_deg": row.get("pointing_rmse_deg"),
            "pointing_p95_deg": row.get("pointing_p95_deg"),
            "fov_retention_pct": fov_pct,
            "max_reacq_s": row.get("max_reacquisition_time_s"),
            "delta_v_mps": row.get("delta_v_mps"),
            "cpu_ms": row.get("cpu_ms_mean"),
        }
    return extracted


def attach_benchmark_to_experiment(
    run_id_or_dir: str | Path,
    benchmark_dir: str | Path,
    *,
    controller_name: str | None = None,
    archive_root: str | Path = Path("experiments"),
    ledger_md: str | Path | None = Path("docs/EXPERIMENTS.md"),
) -> Path:
    """将四方基准评测轻量表格归档至指定实验目录，并回写元数据与全局台账。"""
    arc_root = Path(archive_root)
    target = Path(run_id_or_dir)
    if target.is_dir() and (target / "run_meta.json").is_file():
        arc_dir = target
        run_id = target.name
    else:
        run_id = target.name
        arc_dir = arc_root / run_id

    meta_path = arc_dir / "run_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"未找到实验元数据文件: {meta_path}")

    bench_src = Path(benchmark_dir)
    bench_dst = arc_dir / "benchmark"
    _sync_lightweight_files(bench_src, bench_dst, _LIGHTWEIGHT_BENCH_FILES)

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    summary_json = bench_dst / "summary.json"
    if summary_json.is_file():
        meta["benchmark_summary"] = _extract_rl_benchmark_summary(
            summary_json, preferred_controller=controller_name
        )
    meta["benchmark_dir"] = str(bench_src)
    _write_json(meta_path, meta)

    upsert_registry_record(
        arc_root / "registry.jsonl",
        meta,
        ledger_md=ledger_md,
    )
    return meta_path
