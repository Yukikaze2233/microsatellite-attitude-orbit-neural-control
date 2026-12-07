"""M1 物理单测公共引导：同时挂载 M0 正式包与 M1 暂存模块（零 `__pycache__`、零第三方依赖）。

导入策略：
- `microsat_ipac` 正式包（含 `__init__.py` 与 M0 `core/config_loader.py`）来自 M0 `src/`；
- M1 暂存目录 `m1_stage/src/microsat_ipac/{core,dynamics,guidance}` 仅含新增 `.py`，
  通过插入对应子包 `__path__` 实现无侵入联测；合并入正式仓库后本引导自动退化为空操作。
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve()
STAGE_SRC: Path = _HERE.parents[2] / "src"
_DEFAULT_M0_SRC = Path(r"D:\毕设\04_仿真工程\src")
M0_SRC: Path = Path(os.environ.get("MICROSAT_M0_SRC", str(_DEFAULT_M0_SRC)))
M0_ROOT: Path = M0_SRC.parent
CONFIGS_DIR: Path = M0_ROOT / "configs"
BASE_CONFIG_PATH: Path = CONFIGS_DIR / "base_microsat.yaml"

_SUBPACKAGES: tuple[str, ...] = ("core", "dynamics", "guidance")


def _ensure_sys_path(path: Path) -> None:
    text = str(path)
    if path.is_dir() and text not in sys.path:
        sys.path.append(text)


def bootstrap() -> None:
    """挂载 M0 正式包并将 M1 暂存子目录注入对应子包 `__path__`（幂等）。"""
    _ensure_sys_path(M0_SRC)
    _ensure_sys_path(STAGE_SRC)
    importlib.import_module("microsat_ipac")
    for sub in _SUBPACKAGES:
        pkg = importlib.import_module(f"microsat_ipac.{sub}")
        stage_dir = STAGE_SRC / "microsat_ipac" / sub
        if not stage_dir.is_dir():
            continue
        resolved = {str(Path(p).resolve()) for p in pkg.__path__}
        if str(stage_dir.resolve()) not in resolved:
            pkg.__path__.insert(0, str(stage_dir))


bootstrap()
