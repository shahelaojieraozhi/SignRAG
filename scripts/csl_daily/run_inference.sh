#!/usr/bin/env bash
# Standalone inference for SignRAG (CSL-Daily).
#
# Evaluates a merged checkpoint with the standalone pipeline
# (inference.py + data.py + root llava/), which reproduces the evaluation
# performed by scripts/csl_daily/run_rft.sh (same prompts, same visual
# encoder, same beam-search settings, same length-grouped batching).
#
# Run from anywhere; all paths are relative to the repository root.
#
# Examples:
#   # full test-set evaluation of the GRPO-merged model (4 GPUs)
#   bash scripts/csl_daily/run_inference.sh
#
#   # quick smoke test on 32 samples
#   LIMIT=32 bash scripts/csl_daily/run_inference.sh
#
#   # evaluate the SFT-only checkpoint (no GRPO LoRA merged)
#   MODEL_DIR=pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204 \
#     OUTPUT_DIR=results/infer_sft_only bash scripts/csl_daily/run_inference.sh
#
#   # merge the GRPO adapter on the fly instead of using the offline merge
#   MODEL_DIR=pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204 \
#   LORA_PATH=results/SignRAG_SLT-GRPO-Qwen3-8B-CSL_PreinNews/checkpoint/checkpoint-1600 \
#     bash scripts/csl_daily/run_inference.sh
set -euo pipefail

# This script lives in <repo>/scripts/csl_daily/, so the root is two levels up.
# inference.py imports utils / data / llava as top-level modules, so it must run
# from the repository root.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# GPUs and launcher settings (4 GPUs as in the original baseline).
GPUS="${GPUS:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

PRETRAINED_DIR="${PRETRAINED_DIR:-pretrained_models/SLT}"
DATA_DIR="${DATA_DIR:-data}"
RESULTS_DIR="${RESULTS_DIR:-results}"

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
# The merged LLM checkpoint to evaluate. By default this is the RFT (GRPO)
# model produced by scripts/merge.sh (1204 + GRPO LoRA merged offline).
MODEL_DIR="${MODEL_DIR:-$PRETRAINED_DIR/qwen3-8b-sft-csl-daily-pt-news-no-rag}"

# Visual encoder (slt_vision) + projector (mm_projector) weights. These are
# NOT part of the merged LLM checkpoint; they live in the SFT output directory.
SFT_DIR="${SFT_DIR:-$RESULTS_DIR/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews}"
NON_LORA="${NON_LORA:-$SFT_DIR/non_lora_trainables.bin}"
# mBART-based visual encoder init (must match the SFT/RFT stages).
V_INIT="${V_INIT:-$PRETRAINED_DIR/mytran_CSL_News_512}"

# Fallback: if the checkpoint in MODEL_DIR does not yet contain the GRPO
# adapter, set LORA_PATH to the RFT adapter directory and it will be merged
# in memory before inference. Empty by default (already merged offline).
LORA_PATH="${LORA_PATH:-}"

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# llava_style.<split>: plain SLT prompt ("<image>\n将视觉信息转换成中文文本。"),
# which is what run_rft.sh uses for both training and evaluation.
DATA_PATH_PREFIX="${DATA_PATH_PREFIX:-$DATA_DIR/CSL_Daily/label/llava_style}"
SPLIT="${SPLIT:-test}"
DATA_PATH="${DATA_PATH:-$DATA_PATH_PREFIX.$SPLIT}"
KEYPOINT_PATH="${KEYPOINT_PATH:-$DATA_DIR/CSL_Daily/pose_format}"

OUTPUT_DIR="${OUTPUT_DIR:-$RESULTS_DIR/infer_$(basename "$MODEL_DIR")}"

# ---------------------------------------------------------------------------
# Generation settings (mirrors run_rft.sh evaluation)
# ---------------------------------------------------------------------------
# "qwen" is the plain-SLT system prompt. The RAG variants ("qwen_rag",
# "qwen_rag_dep") must only be used with checkpoints trained on RAG data.
VERSION="${VERSION:-qwen}"
# NOTE: do not use the name LANGUAGE here -- it is a standard locale env var
# (e.g. "en_US:en") that is usually already set, which would silently switch
# the metric to the non-Chinese branch.
TARGET_LANGUAGE="${TARGET_LANGUAGE:-zh}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-2}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-8}"
BEAM_SIZE="${BEAM_SIZE:-5}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-80}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-1024}"
# 1: group samples with similar video length into the same batch, exactly like
# the LengthGroupedDistributedBatchSampler used by the RFT evaluation.
LENGTH_GROUPED="${LENGTH_GROUPED:-1}"
# Only evaluate the first N samples (0 = all). Use for a quick smoke test.
LIMIT="${LIMIT:-0}"
# Qwen3 chat-template thinking mode.
#   0 (default): the non-thinking prompt, i.e. the assistant turn is pre-filled
#       with an empty "<think>\n\n</think>" block. This is what the RFT (GRPO)
#       stage was trained with, so it is the right setting for the RFT model.
#   1: the thinking prompt (no pre-filled block). This matches the SFT stage
#       and should be used when evaluating the SFT-only checkpoint.
ENABLE_THINKING="${ENABLE_THINKING:-0}"

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: MODEL_DIR does not exist: $MODEL_DIR" >&2
    echo "Hint: run scripts/merge.sh first, or set MODEL_DIR / LORA_PATH." >&2
    exit 1
fi
if [[ ! -f "$NON_LORA" ]]; then
    echo "ERROR: non_lora_trainables.bin not found: $NON_LORA" >&2
    echo "Hint: set SFT_DIR / NON_LORA to the SFT output directory." >&2
    exit 1
fi
if [[ ! -f "$DATA_PATH" ]]; then
    echo "ERROR: data file not found: $DATA_PATH" >&2
    echo "Hint: set SPLIT (dev/test) or DATA_PATH." >&2
    exit 1
fi
if [[ ! -d "$KEYPOINT_PATH" ]]; then
    echo "ERROR: keypoint directory not found: $KEYPOINT_PATH" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "REPO_ROOT=$REPO_ROOT"
echo "MODEL_DIR=$MODEL_DIR"
echo "NON_LORA=$NON_LORA"
echo "LORA_PATH=${LORA_PATH:-<none, already merged offline>}"
echo "DATA_PATH=$DATA_PATH"
echo "VERSION=$VERSION"
echo "ENABLE_THINKING=$ENABLE_THINKING"
echo "OUTPUT_DIR=$OUTPUT_DIR"

LORA_ARGS=()
if [[ -n "$LORA_PATH" ]]; then
    if [[ ! -f "$LORA_PATH/adapter_model.safetensors" ]]; then
        echo "ERROR: no adapter_model.safetensors in $LORA_PATH" >&2
        exit 1
    fi
    LORA_ARGS=(--lora_path "$LORA_PATH")
fi

CUDA_VISIBLE_DEVICES="$GPUS" \
python -m torch.distributed.run \
    --nproc_per_node="$NPROC_PER_NODE" --master_port "${PORT:-10031}" inference.py \
  --model_dir "$MODEL_DIR" \
  "${LORA_ARGS[@]}" \
  --non_lora_trainables "$NON_LORA" \
  --v_init_model "$V_INIT" \
  --data_path "$DATA_PATH" \
  --keypoint_path "$KEYPOINT_PATH" \
  --data_version CSL_Daily \
  --version "$VERSION" \
  --language "$TARGET_LANGUAGE" \
  --output_dir "$OUTPUT_DIR" \
  --infer_batch_size "$INFER_BATCH_SIZE" \
  --infer_num_workers "$INFER_NUM_WORKERS" \
  --beam_size "$BEAM_SIZE" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --model_max_length "$MODEL_MAX_LENGTH" \
  --length_grouped "$LENGTH_GROUPED" \
  --limit "$LIMIT" \
  --enable_thinking "$ENABLE_THINKING" \
  --torch_dtype bfloat16

echo "Done. Metrics written to $OUTPUT_DIR/result_bleu.txt"
