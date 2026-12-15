"""M0 工程脚手架冒烟单元测试（仅依赖标准库 + NumPy + PyYAML，支持 pytest 与直接运行）。"""

from __future__ import annotations

import importlib
import math
import re
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import microsat_ipac  # noqa: E402
from microsat_ipac.core.config_loader import (  # noqa: E402
    ActuatorParams,
    ConfigCycleError,
    ConfigValidationError,
    OrbitParams,
    SimulationParams,
    SpacecraftParams,
    load_config,
    load_physical_config,
    parse_physical_config,
    validate_inertia_matrix,
)

CONFIGS_DIR = REPO_ROOT / "configs"
BASE_CONFIG_PATH = CONFIGS_DIR / "base_microsat.yaml"
SCENARIO_NAMES = ("s1_nominal", "s2_large_sat", "s3_robust_dr", "s4_maneuver")
ALGO_NAMES = ("pd", "smc", "mpc", "sac_residual", "td3_residual", "sac_direct")
SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _assert_all_keys_snake_case(obj: Any, path_prefix: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert isinstance(key, str), f"键 '{key}' 必须为字符串 ({path_prefix})"
            if key != "_base_":
                assert SNAKE_CASE_RE.match(key), (
                    f"YAML 键 '{path_prefix}{key}' 不符合全小写 snake_case 规范"
                )
            _assert_all_keys_snake_case(value, f"{path_prefix}{key}.")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_keys_snake_case(item, f"{path_prefix}[{idx}].")


class TestM0Scaffold(unittest.TestCase):
    """验证 M0 仓库骨架、分层 YAML 真源与配置加载器正反例。"""

    def test_package_and_subpackages_importable(self) -> None:
        self.assertEqual(microsat_ipac.__version__, "0.0.1")
        subpackages = (
            "core",
            "dynamics",
            "guidance",
            "controllers",
            "envs",
            "training",
            "evaluation",
        )
        for sub in subpackages:
            mod = importlib.import_module(f"microsat_ipac.{sub}")
            self.assertIsNotNone(mod.__doc__)
            self.assertTrue(mod.__doc__.strip())

    def test_pyproject_metadata_and_no_bare_torch(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        project = data["project"]
        self.assertEqual(project["name"], "microsatellite-attitude-orbit-neural-control")
        self.assertEqual(project["version"], "0.0.1")
        deps = [str(dep).lower() for dep in project["dependencies"]]
        for dep in deps:
            self.assertFalse(
                dep.startswith("torch"),
                f"核心依赖不应包含裸 torch 以免覆写 RTX 4060 CUDA 环境: {dep}",
            )
        self.assertEqual(data["tool"]["setuptools"]["packages"]["find"]["where"], ["."])
        self.assertIn("dev", data["dependency-groups"])

    def test_all_yaml_keys_are_lowercase_snake_case(self) -> None:
        yaml_files = [
            BASE_CONFIG_PATH,
            *(CONFIGS_DIR / "scenarios" / f"{name}.yaml" for name in SCENARIO_NAMES),
            *(CONFIGS_DIR / "algo" / f"{name}.yaml" for name in ALGO_NAMES),
        ]
        for path in yaml_files:
            self.assertTrue(path.is_file(), f"缺少配置文件: {path}")
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertIsInstance(raw, dict, f"根节点非映射表: {path}")
            _assert_all_keys_snake_case(raw, f"{path.name}:")

    def _verify_table1_physics(
        self, cfg_path: Path, *, check_default_normalizer: bool = True
    ) -> dict[str, Any]:
        merged = load_config(cfg_path)
        self.assertNotIn("_base_", merged)
        phys = parse_physical_config(merged)

        # 核对开题报告表 1 物理参数
        self.assertAlmostEqual(phys.spacecraft.mass_kg, 16.0, places=12)
        expected_j0 = np.array(
            [
                [0.16, 0.002, -0.001],
                [0.002, 0.20, 0.0015],
                [-0.001, 0.0015, 0.24],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(phys.spacecraft.inertia, expected_j0, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(
            phys.spacecraft.inertia @ phys.spacecraft.inv_inertia,
            np.eye(3),
            rtol=0.0,
            atol=1e-12,
        )
        self.assertFalse(phys.spacecraft.inertia.flags.writeable)
        self.assertFalse(phys.spacecraft.inv_inertia.flags.writeable)

        # 验证特征值严格正定且满足三角不等式
        eigvals = np.linalg.eigvalsh(phys.spacecraft.inertia)
        self.assertGreater(float(eigvals[0]), 0.0)
        self.assertGreater(float(eigvals[0] + eigvals[1]), float(eigvals[2]))

        # 轨道参数（h_0 = 500 km, n ≈ 1.1068e-3 rad/s）
        self.assertAlmostEqual(phys.orbit.altitude_km, 500.0, places=12)
        self.assertAlmostEqual(phys.orbit.mu, 3.986004418e14, places=3)
        self.assertAlmostEqual(phys.orbit.r_earth, 6378137.0, places=9)
        self.assertAlmostEqual(phys.orbit.j2, 1.08262668e-3, places=12)
        self.assertAlmostEqual(phys.orbit.mean_motion, 1.1068e-3, places=6)

        # 执行器硬饱和上限（0.5 N / 0.02 N·m）
        self.assertAlmostEqual(phys.actuators.force_max_n, 0.5, places=12)
        self.assertAlmostEqual(phys.actuators.torque_max_nm, 0.02, places=12)
        np.testing.assert_allclose(
            phys.actuators.u_max_vec6,
            np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02], dtype=np.float64),
            rtol=0.0,
            atol=1e-12,
        )

        # 双速率积分与默认随机种子
        self.assertEqual(phys.simulation.integrator, "rk4")
        self.assertAlmostEqual(phys.simulation.dt_physics, 0.05, places=12)
        self.assertAlmostEqual(phys.simulation.dt_control, 0.2, places=12)
        self.assertEqual(phys.simulation.substeps, 4)
        self.assertEqual(phys.simulation.seed, 42)

        # 50 m × 100 m 2:1 绕飞椭圆与归一化尺度
        self.assertAlmostEqual(merged["guidance"]["semi_minor_m"], 50.0, places=12)
        self.assertAlmostEqual(merged["guidance"]["semi_major_m"], 100.0, places=12)
        if check_default_normalizer:
            self.assertAlmostEqual(merged["normalizer"]["l0_m"], 50.0, places=12)
            self.assertAlmostEqual(merged["normalizer"]["v0_mps"], 0.5, places=12)
            self.assertAlmostEqual(merged["normalizer"]["omega0_rad_s"], 0.2, places=12)
        else:
            self.assertGreater(merged["normalizer"]["l0_m"], 0.0)
            self.assertGreater(merged["normalizer"]["v0_mps"], 0.0)
            self.assertGreater(merged["normalizer"]["omega0_rad_s"], 0.0)
        return merged

    def test_all_scenario_configs_merge_and_match_table1(self) -> None:
        self._verify_table1_physics(BASE_CONFIG_PATH)

        for name in SCENARIO_NAMES:
            cfg_path = CONFIGS_DIR / "scenarios" / f"{name}.yaml"
            merged = self._verify_table1_physics(cfg_path)
            self.assertEqual(merged["scenario"]["id"], name)

        # 工况三：±15% 摄动与多源外扰 + 20 组 Monte-Carlo
        s3 = load_config(CONFIGS_DIR / "scenarios" / "s3_robust_dr.yaml")
        self.assertEqual(s3["perturbation"]["mass_scale_range"], [0.85, 1.15])
        self.assertEqual(s3["perturbation"]["inertia_scale_range"], [0.85, 1.15])
        self.assertTrue(s3["disturbances"]["enable_j2"])
        self.assertTrue(s3["disturbances"]["enable_gravity_gradient"])
        self.assertTrue(s3["disturbances"]["enable_periodic_external"])
        self.assertTrue(s3["disturbances"]["enable_step_disturbance"])
        self.assertEqual(s3["scenario"]["monte_carlo_runs"], 20)

        # 工况四：目标星机动加速
        s4 = load_config(CONFIGS_DIR / "scenarios" / "s4_maneuver.yaml")
        self.assertTrue(s4["disturbances"]["enable_target_maneuver"])

    def test_all_algo_configs_merge_and_match_table1(self) -> None:
        for name in (*ALGO_NAMES, "sac_residual_v2"):
            cfg_path = CONFIGS_DIR / "algo" / f"{name}.yaml"
            merged = self._verify_table1_physics(cfg_path, check_default_normalizer=False)
            self.assertEqual(merged["algo"]["name"], name)

        # 残差主方案 SAC-Residual
        sac_res = load_config(CONFIGS_DIR / "algo" / "sac_residual.yaml")
        self.assertTrue(sac_res["algo"]["residual_mode"])
        self.assertEqual(sac_res["algo"]["base_controller"], "pd")
        self.assertAlmostEqual(sac_res["algo"]["alpha_scale"], 0.5, places=12)
        self.assertEqual(sac_res["algo"]["network"]["hidden_dims"], [256, 256])
        self.assertTrue(sac_res["algo"]["network"]["zero_init_output"])
        self.assertIsInstance(sac_res["algo"]["train"]["actor_lr"], float)

        # 多级继承：TD3-Residual -> SAC-Residual-v2 -> SAC-Residual -> base_microsat
        td3_res = load_config(CONFIGS_DIR / "algo" / "td3_residual.yaml")
        self.assertTrue(td3_res["algo"]["residual_mode"])
        self.assertEqual(td3_res["algo"]["algorithm"], "td3")
        self.assertEqual(td3_res["algo"]["network"]["obs_dim"], 18)
        self.assertEqual(td3_res["algo"]["train"]["policy_delay"], 2)

        # 消融基线：SAC-Direct 明确关闭残差模式与全幅值控制
        sac_dir = load_config(CONFIGS_DIR / "algo" / "sac_direct.yaml")
        self.assertFalse(sac_dir["algo"]["residual_mode"])
        self.assertIsNone(sac_dir["algo"]["base_controller"])
        self.assertAlmostEqual(sac_dir["algo"]["alpha_scale"], 1.0, places=12)
        self.assertFalse(sac_dir["algo"]["network"]["zero_init_output"])
        self.assertIn("reward", sac_dir["algo"])

    def test_dotted_overrides_and_immutability(self) -> None:
        phys = load_physical_config(BASE_CONFIG_PATH, overrides={"simulation.seed": 2026})
        self.assertEqual(phys.simulation.seed, 2026)
        with self.assertRaises(AttributeError):
            phys.simulation.seed = 7  # type: ignore[misc]
        with self.assertRaises(ValueError):
            phys.spacecraft.inertia[0, 0] = 99.0

    def test_invalid_inertia_matrices_raise_validation_error(self) -> None:
        # 1. 非对称矩阵
        asymmetric = [[0.16, 0.01, 0.0], [0.0, 0.20, 0.0], [0.0, 0.0, 0.24]]
        with self.assertRaises(ConfigValidationError):
            validate_inertia_matrix(asymmetric)

        # 2. 非正定（负特征值）
        non_spd = [[0.16, 0.0, 0.0], [0.0, -0.05, 0.0], [0.0, 0.0, 0.24]]
        with self.assertRaises(ConfigValidationError):
            validate_inertia_matrix(non_spd)

        # 3. 违反刚体主矩三角不等式 (I1 + I2 <= I3)
        triangle_fail = [[0.10, 0.0, 0.0], [0.0, 0.10, 0.0], [0.0, 0.0, 0.25]]
        with self.assertRaises(ConfigValidationError):
            validate_inertia_matrix(triangle_fail)

        triangle_boundary = [[0.10, 0.0, 0.0], [0.0, 0.10, 0.0], [0.0, 0.0, 0.20]]
        with self.assertRaises(ConfigValidationError):
            validate_inertia_matrix(triangle_boundary)

        # 4. 维度错误与 NaN
        with self.assertRaises(ConfigValidationError):
            validate_inertia_matrix([[0.16, 0.0], [0.0, 0.20]])
        with self.assertRaises(ConfigValidationError):
            validate_inertia_matrix([[math.nan, 0.0, 0.0], [0.0, 0.20, 0.0], [0.0, 0.0, 0.24]])

    def test_invalid_scalar_and_timing_params_raise_validation_error(self) -> None:
        valid_j = np.diag([0.16, 0.20, 0.24])
        with self.assertRaises(ConfigValidationError):
            SpacecraftParams(mass_kg=-1.0, inertia=valid_j)
        with self.assertRaises(ConfigValidationError):
            ActuatorParams(force_max_n=0.0, torque_max_nm=0.02)
        with self.assertRaises(ConfigValidationError):
            OrbitParams(altitude_m=-100.0, mu=3.986e14, r_earth=6378137.0, j2=1.08e-3)
        with self.assertRaises(ConfigValidationError):
            SimulationParams(
                integrator="rk4", dt_physics=0.07, dt_control=0.2, duration_s=100.0, seed=42
            )
        with self.assertRaises(ConfigValidationError):
            SimulationParams(
                integrator="rk4", dt_physics=0.2, dt_control=0.05, duration_s=100.0, seed=42
            )

    def test_cyclic_and_malformed_base_inheritance_raise_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)

            # 直接自环：self.yaml -> self.yaml
            self_cycle = root / "self.yaml"
            self_cycle.write_text("_base_: ./self.yaml\nseed: 1\n", encoding="utf-8")
            with self.assertRaises(ConfigCycleError):
                load_config(self_cycle)

            # 间接循环：a.yaml -> b.yaml -> a.yaml
            file_a = root / "a.yaml"
            file_b = root / "b.yaml"
            file_a.write_text("_base_: ./b.yaml\nfoo: 1\n", encoding="utf-8")
            file_b.write_text("_base_: ./a.yaml\nbar: 2\n", encoding="utf-8")
            with self.assertRaises(ConfigCycleError):
                load_config(file_a)

            # 缺失父配置
            missing = root / "missing_parent.yaml"
            missing.write_text("_base_: ./nonexistent.yaml\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                load_config(missing)

            # 非映射表根节点
            bad_root = root / "bad_root.yaml"
            bad_root.write_text("- item1\n- item2\n", encoding="utf-8")
            with self.assertRaises(ConfigValidationError):
                load_config(bad_root)

            # 标量空/空白 _base_
            empty_base = root / "empty_base.yaml"
            empty_base.write_text('_base_: ""\nseed: 1\n', encoding="utf-8")
            with self.assertRaises(ConfigValidationError):
                load_config(empty_base)

            blank_base = root / "blank_base.yaml"
            blank_base.write_text('_base_: "   "\nseed: 1\n', encoding="utf-8")
            with self.assertRaises(ConfigValidationError):
                load_config(blank_base)

    def test_diamond_base_inheritance_preserves_scenario_and_algo(self) -> None:
        s3_path = (CONFIGS_DIR / "scenarios" / "s3_robust_dr.yaml").resolve()
        sac_res_path = (CONFIGS_DIR / "algo" / "sac_residual.yaml").resolve()
        sac_dir_path = (CONFIGS_DIR / "algo" / "sac_direct.yaml").resolve()

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)

            # 菱形组合：S3 工况 + SAC-Residual（共享祖先 base_microsat.yaml 仅应用一次）
            exp_res = root / "exp_s3_sac_residual.yaml"
            exp_res.write_text(
                f"_base_:\n  - {s3_path.as_posix()}\n  - {sac_res_path.as_posix()}\n",
                encoding="utf-8",
            )
            merged_res = load_config(exp_res)
            self.assertEqual(merged_res["perturbation"]["mass_scale_range"], [0.85, 1.15])
            self.assertEqual(merged_res["perturbation"]["inertia_scale_range"], [0.85, 1.15])
            self.assertTrue(merged_res["disturbances"]["enable_j2"])
            self.assertTrue(merged_res["disturbances"]["enable_step_disturbance"])
            self.assertAlmostEqual(merged_res["simulation"]["duration_s"], 240.0, places=12)
            self.assertEqual(merged_res["scenario"]["monte_carlo_runs"], 20)
            self.assertEqual(merged_res["algo"]["name"], "sac_residual")
            self.assertTrue(merged_res["algo"]["residual_mode"])

            # 多层菱形组合：S3 工况 + SAC-Direct（经 sac_residual 间接继承 base_microsat.yaml）
            exp_dir = root / "exp_s3_sac_direct.yaml"
            exp_dir.write_text(
                f"_base_:\n  - {s3_path.as_posix()}\n  - {sac_dir_path.as_posix()}\n",
                encoding="utf-8",
            )
            merged_dir = load_config(exp_dir)
            self.assertEqual(merged_dir["perturbation"]["mass_scale_range"], [0.85, 1.15])
            self.assertTrue(merged_dir["disturbances"]["enable_j2"])
            self.assertAlmostEqual(merged_dir["simulation"]["duration_s"], 240.0, places=12)
            self.assertEqual(merged_dir["algo"]["name"], "sac_direct")
            self.assertFalse(merged_dir["algo"]["residual_mode"])
            self.assertIsNone(merged_dir["algo"]["base_controller"])
            self.assertAlmostEqual(merged_dir["algo"]["alpha_scale"], 1.0, places=12)

    def test_invalid_spacecraft_name_in_yaml_raises_validation_error(self) -> None:
        base_cfg = load_config(BASE_CONFIG_PATH)

        null_name_cfg = load_config(BASE_CONFIG_PATH, overrides={"spacecraft.name": None})
        with self.assertRaises(ConfigValidationError):
            parse_physical_config(null_name_cfg)

        int_name_cfg = load_config(BASE_CONFIG_PATH, overrides={"spacecraft.name": 123})
        with self.assertRaises(ConfigValidationError):
            parse_physical_config(int_name_cfg)

        # 确认原始配置未被污染
        self.assertEqual(base_cfg["spacecraft"]["name"], "microsat_12u")


if __name__ == "__main__":
    unittest.main(verbosity=2)
