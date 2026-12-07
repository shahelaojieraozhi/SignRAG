#!/usr/bin/env bash
# Stage 1 (SFT): LoRA fine-tuning on CSL-Daily from the CSL-News pre-trained model.
# Run from anywhere; all paths are relative to the repository root.
set -euo pipefail

# This script lives in <repo>/scripts/csl_daily/, so the root is two levels up.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# GPUs and launcher settings (4 GPUs as in the original baseline).
GPUS="${GPUS:-0,1,2,3}"
N_GPUS="${N_GPUS:-4}"
PORT="${PORT:-20096}"
DEBUG_MODE="${DEBUG_MODE:-False}"   # True: 16-sample smoke test (ignores data_ratio)

# Wandb switch: WANDB_OFFLINE=True  -> wandb runs in offline mode (no internet needed,
# runs are stored under <output_dir>/wandb and can be synced later with `wandb sync`).
# WANDB_OFFLINE=False -> wandb tries to reach wandb.ai (requires internet).
WANDB_OFFLINE="${WANDB_OFFLINE:-True}"
case "$WANDB_OFFLINE" in
    [Tt]rue|[Tt][Rr][Uu][Ee]|1|[Yy][Ee][Ss])
        export WANDB_MODE=offline
        ;;
    *)
        export WANDB_MODE=online
        ;;
esac

# Model and data locations.
PRETRAINED_DIR="${PRETRAINED_DIR:-pretrained_models/SLT}"
# Output of the CSL-News pre-training stage (its non_lora_trainables.bin holds the visual encoder and projector).
CSL_NEWS_PT_DIR="${CSL_NEWS_PT_DIR:-results/PT_SLT_Qwen3-8B_CSL_News_lr=1e-04}"
DATA_DIR="${DATA_DIR:-data}"
# Shared with scripts/csl_daily/run_rft.sh, which reads the SFT adapter from this directory.
SFT_OUTPUT_DIR="${SFT_OUTPUT_DIR:-results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews}"

# Run-script copy: train_llava_news.py saves this file into <output_dir>/configs/.
export SLT_RUN_SCRIPT="$SCRIPT_DIR/$(basename "$0")"

echo "REPO_ROOT=$REPO_ROOT"
echo "DEBUG_MODE=$DEBUG_MODE"
echo "OUTPUT_DIR=$SFT_OUTPUT_DIR"
echo "WANDB_MODE=$WANDB_MODE"

# train_llava_news.py reuses train_llava.main with the online keypoint pipeline.
#   --model_name_or_path : CSL-News model, LoRA already merged into Qwen3-8B.
#   --pretrained_ve       : CSL-News non_lora_trainables.bin, loads the slt_vision.* encoder weights.
#   --pretrain_mm_mlp_adapter: same file, loads the mm_projector (mlp2x_gelu) weights.
#   --v_init_model        : must match the CSL-News stage (mytran_CSL_News_512, d_model=512).
#   --mm_fea_size 512     : mm_projector input dim, must match the CSL-News stage.
# Data: config_sft.yaml reads keypoint_path (CSL-Daily pose_format/*.pkl).
CUDA_VISIBLE_DEVICES="$GPUS" \
python -m torch.distributed.launch \
    --nproc_per_node="$N_GPUS" --use-env --master_port "$PORT" \
    training/sft/train_llava_news.py \
    --lora_enable True --lora_r 16 --lora_alpha 32 --lora_dropout 0.3 \
    --config_path "$SCRIPT_DIR/config/config_sft.yaml" --mm_fea_size 512 \
    --model_name_or_path "$PRETRAINED_DIR/qwen3-8b-slt-csl" --version qwen --mode train \
    --use_flex_visual_encoder True --freeze_mm_mlp_adapter False --freeze_slt_vision False \
    --v_init_model "$PRETRAINED_DIR/mytran_CSL_News_512" \
    --pretrained_ve "$CSL_NEWS_PT_DIR/non_lora_trainables.bin" \
    --pretrain_mm_mlp_adapter "$CSL_NEWS_PT_DIR/non_lora_trainables.bin" \
    --image_feature_path "$DATA_DIR/CSL_Daily/pose_format" \
    --data_path_prefix "$DATA_DIR/CSL_Daily/label/llava_style" \
    --output_dir "$SFT_OUTPUT_DIR" \
    --mm_projector_type mlp2x_gelu \
    --data_ratio 1.0 --data_ratio_seed 42 \
    --infer_batch_size 24 \
    --mm_use_im_patch_token False \
    --debug_mode "$DEBUG_MODE" \
    --torch_dtype bfloat16

