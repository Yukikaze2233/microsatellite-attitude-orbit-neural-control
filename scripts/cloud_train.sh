#!/usr/bin/env bash
# AutoDL / 云端 Linux GPU 一键多 Seed 离线强化学习训练与归档脚本
# 默认顺序覆盖主方案 (sac_residual_v2)、横向对比 (td3_residual) 与直驱消融 (sac_direct)。
#
# 常用环境变量覆盖示例：
#   SEEDS="42 101 2026" ORBIT_MODEL=lvlh bash scripts/cloud_train.sh
#   CONFIGS="configs/algo/sac_residual_v2.yaml" SEEDS="42" TOTAL_STEPS=500000 bash scripts/cloud_train.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
DEVICE="${DEVICE:-cuda}"
ORBIT_MODEL="${ORBIT_MODEL:-lvlh}"
SEEDS="${SEEDS:-42 101 2026}"
CONFIGS="${CONFIGS:-configs/algo/sac_residual_v2.yaml configs/algo/td3_residual.yaml configs/algo/sac_direct.yaml}"
TOTAL_STEPS="${TOTAL_STEPS:-}"
WARMUP_STEPS="${WARMUP_STEPS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
EVAL_INTERVAL="${EVAL_INTERVAL:-}"
EVAL_EPISODES="${EVAL_EPISODES:-5}"
OUT_ROOT="${OUT_ROOT:-results/cloud_train}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${OUT_ROOT}/archive}"
RUN_VERIFY_INFER="${RUN_VERIFY_INFER:-1}"
VERIFY_DURATION="${VERIFY_DURATION:-60}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "===================================================================="
echo "[microsat_ipac] Cloud GPU Multi-Seed Training Launcher"
echo "  REPO_ROOT    : ${REPO_ROOT}"
echo "  PYTHON_BIN   : ${PYTHON_BIN}"
echo "  DEVICE       : ${DEVICE}"
echo "  ORBIT_MODEL  : ${ORBIT_MODEL}"
echo "  SEEDS        : ${SEEDS}"
echo "  CONFIGS      : ${CONFIGS}"
echo "  OUT_ROOT     : ${OUT_ROOT}"
echo "  ARCHIVE_DIR  : ${ARCHIVE_DIR}"
echo "===================================================================="

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi

"${PYTHON_BIN}" - "${DEVICE}" <<'PYEOF'
import sys
import torch

requested = sys.argv[1]
cuda_ok = torch.cuda.is_available()
print(f"[env] PyTorch {torch.__version__} | CUDA available: {cuda_ok}")
if cuda_ok:
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    print(f"[env] GPU[{idx}]: {props.name} ({props.total_memory / (1024**3):.1f} GiB)")
elif requested == "cuda":
    print("[error] DEVICE=cuda 但当前环境未检测到可用 CUDA GPU；如需在 CPU 上冒烟请设置 DEVICE=cpu。", file=sys.stderr)
    sys.exit(1)
PYEOF

mkdir -p "${OUT_ROOT}" "${ARCHIVE_DIR}"
MANIFEST_PATH="${ARCHIVE_DIR}/manifest.csv"
if [[ ! -f "${MANIFEST_PATH}" ]]; then
  echo "algo,seed,orbit_model,actor_path,actor_bytes,log_path" > "${MANIFEST_PATH}"
fi

extra_args=()
[[ -n "${TOTAL_STEPS}" ]] && extra_args+=(--total-steps "${TOTAL_STEPS}")
[[ -n "${WARMUP_STEPS}" ]] && extra_args+=(--warmup-steps "${WARMUP_STEPS}")
[[ -n "${BATCH_SIZE}" ]] && extra_args+=(--batch-size "${BATCH_SIZE}")
[[ -n "${EVAL_INTERVAL}" ]] && extra_args+=(--eval-interval "${EVAL_INTERVAL}")
[[ -n "${EVAL_EPISODES}" ]] && extra_args+=(--eval-episodes "${EVAL_EPISODES}")

read -r -a CONFIG_LIST <<< "${CONFIGS}"
read -r -a SEED_LIST <<< "${SEEDS}"

for cfg in "${CONFIG_LIST[@]}"; do
  if [[ ! -f "${cfg}" ]]; then
    echo "[error] 配置文件不存在: ${cfg}" >&2
    exit 1
  fi
  algo_name="$(basename "${cfg}" .yaml)"

  for seed in "${SEED_LIST[@]}"; do
    run_tag="cloud_$(date +%Y%m%d_%H%M%S)"
    run_dir="${OUT_ROOT}/${run_tag}_${algo_name}_s${seed}"
    log_file="${run_dir}/train.log"

    echo ""
    echo ">>> [START] algo=${algo_name} | seed=${seed} | orbit=${ORBIT_MODEL} | out=${run_dir}"
    "${PYTHON_BIN}" scripts/train_rl.py \
      --config "${cfg}" \
      --device "${DEVICE}" \
      --orbit-model "${ORBIT_MODEL}" \
      --seed "${seed}" \
      --run-name "${run_tag}" \
      --notes "cloud_train ${algo_name} orbit=${ORBIT_MODEL}" \
      --output-dir "${run_dir}" \
      ${extra_args[@]+"${extra_args[@]}"}

    actor_src="${run_dir}/best_actor.pt"
    if [[ ! -f "${actor_src}" ]]; then
      echo "[error] 训练完成但未找到发行权重: ${actor_src}" >&2
      exit 1
    fi

    actor_bytes="$(wc -c < "${actor_src}" | tr -d ' ')"
    actor_dst="${ARCHIVE_DIR}/${algo_name}_s${seed}_best_actor.pt"
    cp -f "${actor_src}" "${actor_dst}"
    echo ">>> [ARCHIVE] ${actor_dst} (${actor_bytes} bytes)"
    echo "${algo_name},${seed},${ORBIT_MODEL},${actor_dst},${actor_bytes},${log_file}" >> "${MANIFEST_PATH}"

    if [[ "${RUN_VERIFY_INFER}" == "1" ]]; then
      echo ">>> [VERIFY] Dual-ECI 闭环推理冒烟 (${VERIFY_DURATION}s)..."
      "${PYTHON_BIN}" scripts/infer_policy.py \
        --controller rl_policy \
        --checkpoint "${actor_dst}" \
        --scenario configs/scenarios/s4_evasive_eci.yaml \
        --orbit-model dual_eci \
        --duration "${VERIFY_DURATION}" \
        --device cpu | tee "${run_dir}/infer_verify.json"
    fi
  done
done

echo ""
echo "===================================================================="
echo "[microsat_ipac] 全部多 Seed 训练与归档已完成！归档清单：${MANIFEST_PATH}"
echo "===================================================================="
