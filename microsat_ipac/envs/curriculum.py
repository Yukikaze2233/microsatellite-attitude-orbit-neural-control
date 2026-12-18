"""Layer 3 由易到难、由无约束至全约束的多阶段课程学习调度器（CurriculumScheduler）。"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CurriculumScheduler",
    "CurriculumStage",
    "default_v2_curriculum",
    "default_v3_curriculum",
]


@dataclass(frozen=True, slots=True)
class CurriculumStage:
    """单个课程阶段的物理难度、约束开关、规避模式与自动晋级门禁定义。"""

    stage_id: int
    name: str
    pos_err_max_m: float
    vel_err_max_mps: float
    att_err_max_deg: float
    omega_err_max_rad_s: float
    enable_saturation: bool
    fov_shaping_scale: float
    enable_disturbances: bool
    mass_perturbation_ratio: float
    inertia_perturbation_ratio: float
    evasion_mode: str
    evasion_accel_max_mps2: float
    promote_pos_rmse_m: float = 1.5
    promote_pointing_rmse_deg: float = 3.0
    promote_fov_retention: float = 0.90
    min_episodes: int = 20

    def __post_init__(self) -> None:
        if self.stage_id < 0 or self.min_episodes < 1:
            raise ValueError("stage_id 必须 >= 0 且 min_episodes 必须 >= 1。")
        if self.evasion_mode not in {"none", "pulsed", "weaving", "reactive_mixed"}:
            raise ValueError(f"不支持的规避模式 '{self.evasion_mode}'。")


def default_v2_curriculum() -> tuple[CurriculumStage, ...]:
    """返回对齐开题报告 v2 的三阶段递进课程表（无约束 → 少约束+硬饱和 → 全约束+主动规避）。"""
    return (
        CurriculumStage(
            stage_id=0,
            name="stage0_unconstrained_nominal",
            pos_err_max_m=3.0,
            vel_err_max_mps=0.03,
            att_err_max_deg=15.0,
            omega_err_max_rad_s=0.015,
            enable_saturation=False,
            fov_shaping_scale=0.0,
            enable_disturbances=False,
            mass_perturbation_ratio=0.0,
            inertia_perturbation_ratio=0.0,
            evasion_mode="none",
            evasion_accel_max_mps2=0.0,
            promote_pos_rmse_m=1.35,
            promote_pointing_rmse_deg=1.8,
            promote_fov_retention=0.95,
            min_episodes=10,
        ),
        CurriculumStage(
            stage_id=1,
            name="stage1_saturated_pulsed_evasion",
            pos_err_max_m=12.0,
            vel_err_max_mps=0.12,
            att_err_max_deg=45.0,
            omega_err_max_rad_s=0.035,
            enable_saturation=True,
            fov_shaping_scale=0.5,
            enable_disturbances=True,
            mass_perturbation_ratio=0.05,
            inertia_perturbation_ratio=0.05,
            evasion_mode="pulsed",
            evasion_accel_max_mps2=0.010,
            promote_pos_rmse_m=4.95,
            promote_pointing_rmse_deg=2.6,
            promote_fov_retention=0.95,
            min_episodes=20,
        ),
        CurriculumStage(
            stage_id=2,
            name="stage2_full_constraints_reactive_evasion",
            pos_err_max_m=25.0,
            vel_err_max_mps=0.25,
            att_err_max_deg=110.0,
            omega_err_max_rad_s=0.06,
            enable_saturation=True,
            fov_shaping_scale=1.0,
            enable_disturbances=True,
            mass_perturbation_ratio=0.15,
            inertia_perturbation_ratio=0.15,
            evasion_mode="reactive_mixed",
            evasion_accel_max_mps2=0.018,
            promote_pos_rmse_m=0.0,
            promote_pointing_rmse_deg=0.0,
            promote_fov_retention=1.0,
            min_episodes=1,
        ),
    )


def default_v3_curriculum() -> tuple[CurriculumStage, ...]:
    """返回四阶段递进课程表（Stage 0–2 继承 v2 + Stage 3 强规避/复合极限压力域）。"""
    base = default_v2_curriculum()
    stage2_promotable = CurriculumStage(
        stage_id=2,
        name="stage2_full_constraints_reactive_evasion",
        pos_err_max_m=25.0,
        vel_err_max_mps=0.25,
        att_err_max_deg=110.0,
        omega_err_max_rad_s=0.06,
        enable_saturation=True,
        fov_shaping_scale=1.0,
        enable_disturbances=True,
        mass_perturbation_ratio=0.15,
        inertia_perturbation_ratio=0.15,
        evasion_mode="reactive_mixed",
        evasion_accel_max_mps2=0.018,
        promote_pos_rmse_m=10.5,
        promote_pointing_rmse_deg=5.8,
        promote_fov_retention=0.970,
        min_episodes=20,
    )
    stage3_compound = CurriculumStage(
        stage_id=3,
        name="stage3_eci_extreme_compound_stress",
        pos_err_max_m=28.0,
        vel_err_max_mps=0.28,
        att_err_max_deg=110.0,
        omega_err_max_rad_s=0.06,
        enable_saturation=True,
        fov_shaping_scale=1.0,
        enable_disturbances=True,
        mass_perturbation_ratio=0.15,
        inertia_perturbation_ratio=0.15,
        evasion_mode="reactive_mixed",
        evasion_accel_max_mps2=0.021,
        promote_pos_rmse_m=0.0,
        promote_pointing_rmse_deg=0.0,
        promote_fov_retention=1.0,
        min_episodes=1,
    )
    return (base[0], base[1], stage2_promotable, stage3_compound)


class CurriculumScheduler:
    """单调递增多条件课程调度器（支持断点续训序列化与手动锁定阶段）。"""

    def __init__(
        self,
        stages: Sequence[CurriculumStage] | None = None,
        *,
        initial_stage: int = 0,
        window_size: int = 10,
    ) -> None:
        stage_tuple = tuple(stages) if stages is not None else default_v2_curriculum()
        if not stage_tuple:
            raise ValueError("课程表至少包含 1 个阶段。")
        if not (0 <= initial_stage < len(stage_tuple)):
            raise ValueError(f"initial_stage={initial_stage} 越界，总阶段数为 {len(stage_tuple)}。")
        if window_size < 1:
            raise ValueError("window_size 必须 >= 1。")

        self._stages: tuple[CurriculumStage, ...] = stage_tuple
        self._idx: int = int(initial_stage)
        self._window_size: int = int(window_size)
        self._episodes_in_stage: int = 0
        self._pos_hist: deque[float] = deque(maxlen=self._window_size)
        self._pt_hist: deque[float] = deque(maxlen=self._window_size)
        self._fov_hist: deque[float] = deque(maxlen=self._window_size)

    @property
    def stage_index(self) -> int:
        return self._idx

    @property
    def num_stages(self) -> int:
        return len(self._stages)

    @property
    def current_stage(self) -> CurriculumStage:
        return self._stages[self._idx]

    @property
    def is_final_stage(self) -> bool:
        return self._idx >= len(self._stages) - 1

    def set_stage(self, stage_index: int) -> CurriculumStage:
        """显式切换课程阶段并清空滑窗统计。"""
        if not (0 <= stage_index < len(self._stages)):
            raise ValueError(
                f"stage_index={stage_index} 越界，合法范围 [0, {len(self._stages) - 1}]。"
            )
        self._idx = int(stage_index)
        self._episodes_in_stage = 0
        self._pos_hist.clear()
        self._pt_hist.clear()
        self._fov_hist.clear()
        return self.current_stage

    def record_episode(
        self,
        *,
        pos_rmse_m: float,
        pointing_rmse_deg: float,
        fov_retention: float,
    ) -> bool:
        """记录单回合评测指标；若满足当前阶段多维门禁则自动晋级并返回 True。"""
        self._episodes_in_stage += 1
        self._pos_hist.append(float(pos_rmse_m))
        self._pt_hist.append(float(pointing_rmse_deg))
        self._fov_hist.append(float(fov_retention))

        if self.is_final_stage:
            return False

        stage = self.current_stage
        if self._episodes_in_stage < stage.min_episodes or len(self._pos_hist) < min(
            self._window_size, stage.min_episodes
        ):
            return False

        mean_pos = sum(self._pos_hist) / len(self._pos_hist)
        mean_pt = sum(self._pt_hist) / len(self._pt_hist)
        mean_fov = sum(self._fov_hist) / len(self._fov_hist)
        if (
            mean_pos <= stage.promote_pos_rmse_m
            and mean_pt <= stage.promote_pointing_rmse_deg
            and mean_fov >= stage.promote_fov_retention
        ):
            self.set_stage(self._idx + 1)
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage_index": self._idx,
            "episodes_in_stage": self._episodes_in_stage,
            "pos_hist": list(self._pos_hist),
            "pt_hist": list(self._pt_hist),
            "fov_hist": list(self._fov_hist),
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        self.set_stage(int(data["stage_index"]))
        self._episodes_in_stage = int(data.get("episodes_in_stage", 0))
        self._pos_hist.extend(float(v) for v in data.get("pos_hist", ()))
        self._pt_hist.extend(float(v) for v in data.get("pt_hist", ()))
        self._fov_hist.extend(float(v) for v in data.get("fov_hist", ()))
