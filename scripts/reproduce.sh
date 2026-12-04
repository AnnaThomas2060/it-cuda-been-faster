#!/usr/bin/env bash
# End-to-end reproduction of the reported evaluation results.
#
#   1. checks the GPU toolchain,
#   2. creates a virtualenv with the pinned dependencies,
#   3. downloads the trained LoRA adapters (Google Drive) and verifies them,
#   4. runs inference with the trained models through the strict verifier,
#   5. compares the regenerated results with the published ones.
#
# Usage (from the repository root):
#   bash scripts/reproduce.sh                  # 14B, full evaluation (2 GPUs, ~6-8 h)
#   bash scripts/reproduce.sh --quick          # 14B, Arm B + base only (1 GPU, ~1 h)
#   bash scripts/reproduce.sh --model 7b       # 7B instead of 14B
#   bash scripts/reproduce.sh --model both
#   bash scripts/reproduce.sh --skip-setup     # reuse an existing .venv-repro
#
# Requirements: Linux, NVIDIA GPU(s) with >= 24 GB (RTX 3090 used for the
# paper), CUDA toolkit with nvcc matching PyTorch, Python >= 3.10, internet
# access for the base model (Hugging Face) and the adapters (Google Drive).
set -euo pipefail

# Google Drive share links for the trained artifacts (adapters, training
# metrics and the published evaluation results). Override with env vars.
# Folder: https://drive.google.com/drive/folders/1gm35mzj4QWhB2szpD04sB2LjZdWoyCzj
DRIVE_URL_7B="${DRIVE_URL_7B:-https://drive.google.com/uc?id=1oErbzruUc1KnPxM6TNxqjkS0nWAtADeE}"
DRIVE_URL_14B="${DRIVE_URL_14B:-https://drive.google.com/uc?id=1mONw6wTkBAzoq6-7OMWfj4H51XOILwNh}"
SHA256_7B="771ef7079818e5074d292c333ef01b86a75359fd0c3d038b4622cf637ace1277"
SHA256_14B="fd75643a84916ca8f31e7beff54745b193ba0291da3ff8d5933126fd405d80ec"

MODEL="14b"
QUICK=0
SKIP_SETUP=0
VENV=".venv-repro"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    --skip-setup) SKIP_SETUP=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$MODEL" in 7b|14b) MODELS=("$MODEL") ;; both) MODELS=(7b 14b) ;;
  *) echo "--model must be 7b, 14b or both" >&2; exit 2 ;; esac

cd "$(dirname "$0")/.."
log() { printf '\n=== %s ===\n' "$*"; }

# ---------------------------------------------------------------- 1. preflight
log "1/5 Checking the GPU toolchain"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: an NVIDIA GPU is required" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA toolkit" >&2; exit 1; }
GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
if [[ $QUICK -eq 0 && $GPUS -lt 2 ]]; then
  echo "Full mode trains nothing but needs 2 GPUs (model + isolated verifier)." >&2
  echo "Use --quick for a single-GPU run." >&2; exit 1
fi

# ------------------------------------------------------------------- 2. setup
if [[ $SKIP_SETUP -eq 0 ]]; then
  log "2/5 Creating $VENV with pinned dependencies"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -r requirements.txt
  "$VENV/bin/pip" install -q -e . "jinja2>=3.1" gdown
else
  log "2/5 Reusing $VENV"
fi
export PATH="$PWD/$VENV/bin:$PATH"   # ninja and the venv python for every subprocess
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True USE_TF=0 MAX_JOBS=4
python scripts/check_env.py --config configs/qwen25_14b_arm_b.yaml --allow_cpu || true

# ---------------------------------------------------------------- 3. download
fetch() {  # fetch <7b|14b>: download, verify and unpack one artifact archive
  local m="$1" url sha tar="artifacts/icbf_qwen25_$1_artifacts.tar"
  if [[ $m == 7b ]]; then url="$DRIVE_URL_7B"; sha="$SHA256_7B"; else url="$DRIVE_URL_14B"; sha="$SHA256_14B"; fi
  mkdir -p artifacts
  if [[ ! -f "$tar" ]]; then
    [[ "$url" == REPLACE_* ]] && { echo "Set DRIVE_URL_${m^^} (Google Drive link)" >&2; exit 1; }
    gdown "$url" -O "$tar"   # uc?id= URLs work across gdown versions
  fi
  if [[ "$sha" != REPLACE_* ]]; then
    echo "$sha  $tar" | sha256sum -c - || { echo "checksum mismatch for $tar" >&2; exit 1; }
  fi
  tar -xf "$tar"   # -> outputs_qwen25_<m>/ (adapters, metrics, published eval results)
  local root="outputs_qwen25_$m"
  # Keep the published results aside so this run regenerates them from scratch.
  if [[ -d "$root/eval_results" && ! -d "$root/published_eval_results" ]]; then
    mv "$root/eval_results" "$root/published_eval_results"
  fi
  mkdir -p "$root/eval_results"
}

# --------------------------------------------------------------- 4. inference
run_quick() {  # one GPU: Arm B and the base model, single-turn greedy, strict verifier
  local m="$1" root="outputs_qwen25_$1" cfg="configs/qwen25_$1_arm_b.yaml"
  local common=(--config "$cfg" --mode single_turn --device cuda:0 --verifier_device cuda:0
                --dispatcher auto --prompt_mode reference_only)
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python evaluate.py "${common[@]}" \
    --sft_adapter_path "$root/sft_warmup/final_adapter" \
    --adapter_path "$root/arm_b_reference_only/final_adapter" \
    --output_file "$root/eval_results/arm_b.json"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python evaluate.py "${common[@]}" \
    --base_model_control --output_file "$root/eval_results/base_control.json"
}

run_full() {  # two GPUs: the pipeline's own evaluate + compare_and_audit stages
  python run_pipeline.py --profile "qwen25_$1" --start_stage evaluate \
    --stop_stage compare_and_audit --skip_completed
}

for m in "${MODELS[@]}"; do
  log "3/5 Fetching trained artifacts for Qwen2.5-Coder-${m^^}"
  fetch "$m"
  log "4/5 Running inference + strict verification (${m^^}, $([[ $QUICK -eq 1 ]] && echo quick || echo full))"
  if [[ $QUICK -eq 1 ]]; then run_quick "$m"; else run_full "$m"; fi
  log "5/5 Comparing with the published results (${m^^})"
  python scripts/check_reproduction.py \
    --published "outputs_qwen25_$m/published_eval_results" \
    --reproduced "outputs_qwen25_$m/eval_results"
done

log "Done. Regenerated results: outputs_qwen25_*/eval_results (pipeline_report.md in full mode)"
