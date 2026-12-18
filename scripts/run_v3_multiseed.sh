#!/usr/bin/env bash
# P0 v3 正式三种子（42 / 101 / 2026）两阶段渐进并发训练流水线：
#   Phase A: LVLH Stage 0-2 基础通关卡 (0 -> 45k 决策步)
#   Phase B: Dual-ECI Stage 3-5 抗噪/中途故障/强规避迁移精炼 (45k -> 90k 决策步)
# 用法：bash scripts/run_v3_multiseed.sh [threads_per_seed] [tag]

set -euo pipefail

THREADS="${1:-4}"
TAG="${2:-v3_p0}"
SEEDS=(42 101 2026)

mkdir -p results/v3_logs checkpoints/release

run_one_seed() {
  local SEED="$1"
  local PHASE_A_DIR="results/${TAG}_phaseA_lvlh_s${SEED}"
  local PHASE_B_DIR="results/${TAG}_phaseB_eci_s${SEED}"

  echo "[seed=${SEED}] === Phase A: LVLH Stage 0-2 (0 -> 45000) ==="
  python scripts/train_rl.py \
    --config configs/algo/sac_residual_v3.yaml \
    --device cpu \
    --torch-threads "${THREADS}" \
    --seed "${SEED}" \
    --eval-episodes 3 \
    --output-dir "${PHASE_A_DIR}" \
    --run-name "${TAG}_phaseA" \
    --notes "P0三件套 Phase A LVLH Stage 0-2 (CA-KF + CAPS + 双头解耦 + 门控姿态权威)" \
    --overwrite

  cp "${PHASE_A_DIR}/best_actor.pt" "checkpoints/release/sac_residual_v3_lvlh_s${SEED}.pt"

  echo "[seed=${SEED}] === Phase B: Dual-ECI Stage 3-5 (45000 -> 90000) ==="
  python scripts/train_rl.py \
    --config configs/algo/sac_residual_v3_stage45_eci.yaml \
    --device cpu \
    --torch-threads "${THREADS}" \
    --seed "${SEED}" \
    --initial-stage 2 \
    --eval-episodes 3 \
    --resume "${PHASE_A_DIR}/train_checkpoint.pt" \
    --output-dir "${PHASE_B_DIR}" \
    --run-name "${TAG}_phaseB_eci" \
    --notes "P0三件套 Phase B Dual-ECI Stage 3-5 抗噪+中途故障+标称锚定+帕累托择优" \
    --overwrite

  cp "${PHASE_B_DIR}/best_actor.pt" "checkpoints/release/sac_residual_v3_stage45_eci_s${SEED}.pt"
  echo "[seed=${SEED}] === ALL DONE! Saved checkpoints/release/sac_residual_v3_stage45_eci_s${SEED}.pt ==="
}

PIDS=()
for S in "${SEEDS[@]}"; do
  run_one_seed "${S}" > "results/v3_logs/seed_${S}.log" 2>&1 &
  PIDS+=("$!")
  echo "[launcher] started seed=${S} pid=$! log=results/v3_logs/seed_${S}.log"
  sleep 2
done

FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "[launcher] ERROR: seed=${SEEDS[$i]} failed!" >&2
    FAIL=1
  else
    echo "[launcher] OK: seed=${SEEDS[$i]} finished cleanly."
  fi
done

exit "${FAIL}"
