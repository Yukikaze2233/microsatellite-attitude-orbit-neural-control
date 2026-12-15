"""实验追踪、防覆盖日志双写与台账自动归档单测（严格验证零 Torch 依赖）。"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from microsat_ipac.core.experiment import (
    ExperimentRun,
    attach_benchmark_to_experiment,
    generate_run_id,
    load_registry,
)


class TestExperimentTracking(unittest.TestCase):
    """核验 ExperimentRun、防覆盖保护、评测回写与零 Torch 导入契约。"""

    def test_run_lifecycle_overwrite_guard_and_benchmark_attach(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "results" / "run_demo"
            arc_root = root / "experiments"
            ledger_md = root / "docs" / "EXPERIMENTS.md"

            run_id = generate_run_id("sac_residual_v2", 42, run_name="v1 demo")
            self.assertIn("v1_demo", run_id)
            self.assertTrue(run_id.endswith("_s42"))

            exp = ExperimentRun(
                run_id=run_id,
                output_dir=out_dir,
                resolved_config={
                    "algo": {"name": "sac_residual_v2", "train": {"action_repeat": 5}}
                },
                cli_args={"seed": 42, "total_steps": 100},
                algorithm="sac_residual_v2",
                seed=42,
                action_repeat=5,
                notes="unit test run",
                archive_root=arc_root,
                ledger_md=ledger_md,
            )
            with exp:
                print("[eval] step=100/100 stage=2 ret=3700.0")
                (out_dir / "metrics.jsonl").write_text(
                    '{"event":"eval","step":100}\n', encoding="utf-8"
                )
                exp.finish(
                    summary={
                        "total_steps": 100,
                        "best_eval_stage": 2,
                        "best_eval_return": 3700.0,
                    },
                    status="completed",
                )

            # 1) 验证输出目录与归档目录完整落盘
            arc_dir = arc_root / run_id
            for name in ("config_resolved.yaml", "run_meta.json", "train.log", "metrics.jsonl"):
                self.assertTrue((out_dir / name).is_file(), f"缺少输出文件 {name}")
                self.assertTrue((arc_dir / name).is_file(), f"缺少归档文件 {name}")
            log_text = (arc_dir / "train.log").read_text("utf-8")
            self.assertIn("[eval] step=100/100 stage=2 ret=3700.0", log_text)

            # 2) 验证禁止静默覆盖历史实验目录
            dup = ExperimentRun(
                run_id=run_id,
                output_dir=out_dir,
                resolved_config={},
                cli_args={},
                algorithm="sac_residual_v2",
                seed=42,
                archive_root=arc_root,
                ledger_md=ledger_md,
                overwrite=False,
            )
            with self.assertRaises(FileExistsError):
                dup.start()

            # 3) 验证评测汇总关联回写与台账更新
            bench_dir = root / "results" / "bench_demo"
            bench_dir.mkdir(parents=True)
            (bench_dir / "summary.md").write_text("# demo\n", encoding="utf-8")
            (bench_dir / "summary.csv").write_text("scenario_id,controller\n", encoding="utf-8")
            (bench_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "scenario_id": "s1_nominal",
                                "controller": "pd",
                                "pos_rmse_m": 1.459,
                                "fov_retention_rate": 1.0,
                            },
                            {
                                "scenario_id": "s1_nominal",
                                "controller": "sac_residual_v2",
                                "pos_rmse_m": 1.087,
                                "fov_retention_rate": 1.0,
                            },
                            {
                                "scenario_id": "s4_evasive_eci",
                                "controller": "sac_residual_v2",
                                "pos_rmse_m": 1.708,
                                "fov_retention_rate": 0.998,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            attach_benchmark_to_experiment(
                run_id,
                bench_dir,
                controller_name="sac_residual_v2",
                archive_root=arc_root,
                ledger_md=ledger_md,
            )

            records = load_registry(arc_root / "registry.jsonl")
            self.assertEqual(len(records), 1)
            self.assertAlmostEqual(
                records[0]["benchmark_summary"]["s4_evasive_eci"]["pos_rmse_m"], 1.708
            )
            md_text = ledger_md.read_text(encoding="utf-8")
            self.assertIn(run_id, md_text)
            self.assertIn("1.708", md_text)
            self.assertIn("99.8", md_text)

    def test_experiment_module_does_not_import_torch(self) -> None:
        code = (
            "import sys; import microsat_ipac.core.experiment; "
            "assert 'torch' not in sys.modules, 'core.experiment must not import torch'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
