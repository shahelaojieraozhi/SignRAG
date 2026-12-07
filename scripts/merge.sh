#!/usr/bin/env bash
# Merge a LoRA adapter into its base model (offline, writes a full checkpoint).
#
# NOTE on the CSL-Daily chain:
#   qwen3-8b-slt-csl                              (base Qwen3-8B)
#     + SFT LoRA  -> qwen3-8b-sft-csl-daily-pt-news-1204      (SFT model, RFT init)
#     + GRPO LoRA -> qwen3-8b-sft-csl-daily-pt-news-no-rag    (RFT / GRPO model)
#
# The RFT stage (scripts/csl_daily/run_rft.sh) trains on top of the *1204*
# checkpoint, so the GRPO adapter must be merged into 1204 -- NOT into the SFT
# adapter. Merging the SFT adapter a second time produces a double-SFT model
# that degenerates at inference time (BLEU-4 ~0.3 instead of ~32.9).
#
# The GRPO adapter used here is checkpoint-1600, the best-on-dev checkpoint
# selected by run_rft.sh (see results/SignRAG_SLT-GRPO-Qwen3-8B-CSL_PreinNews/result_bleu.txt).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BASE_MODEL="${BASE_MODEL:-pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204}"
LORA_MODEL="${LORA_MODEL:-results/SignRAG_SLT-GRPO-Qwen3-8B-CSL_PreinNews/checkpoint/checkpoint-1600}"
OUTPUT_MODEL="${OUTPUT_MODEL:-pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-no-rag}"

echo "BASE_MODEL=$BASE_MODEL"
echo "LORA_MODEL=$LORA_MODEL"
echo "OUTPUT_MODEL=$OUTPUT_MODEL"

python tools/merge_lora.py \
    --base_model_path "$BASE_MODEL" \
    --lora_model_path "$LORA_MODEL" \
    --output_model_path "$OUTPUT_MODEL"
