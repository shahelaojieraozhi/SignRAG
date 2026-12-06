#!/usr/bin/env bash
# Stage 2 (RFT): GRPO reinforcement fine-tuning on top of the merged SFT model.
# Run from anywhere; all paths are relative to the repository root.
# Requires scripts/csl_daily/run_sft.sh and tools/merge_lora.py to have produced their outputs first.
set -euo pipefail

# This script lives in <repo>/scripts/csl_daily/, so the root is two levels up.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# GPUs and launcher settings (4 GPUs as in the original baseline).
GPUS="${GPUS:-0,1,2,3}"
N_GPUS="${N_GPUS:-4}"
PORT="${PORT:-10021}"

# Rollout logging. DEBUG_MODE=true prints sampled rollouts during RL.
export DEBUG_MODE="${DEBUG_MODE:-false}"

# Wandb switch: WANDB_OFFLINE=True  -> wandb runs in offline mode (no internet needed,
# runs are stored locally and can be synced later with `wandb sync`).
# WANDB_OFFLINE=False -> wandb tries to reach wandb.ai (requires internet).
export WANDB_OFFLINE="${WANDB_OFFLINE:-True}"
case "$WANDB_OFFLINE" in
    [Tt]rue|[Tt][Rr][Uu][Ee]|1|[Yy][Ee][Ss])
        export WANDB_MODE=offline
        ;;
    *)
        export WANDB_MODE=online
        ;;
esac
export WANDB_DISABLED="${WANDB_DISABLED:-false}"
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"
export TORCH_SHOW_CPP_STACKTRACES=1

EXP_NAME="${EXP_NAME:-SignRAG_SLT-GRPO-Qwen3-8B-CSL_PreinNews}"

# Model, data and output locations.
PRETRAINED_DIR="${PRETRAINED_DIR:-pretrained_models/SLT}"
DATA_DIR="${DATA_DIR:-data}"
RESULTS_DIR="${RESULTS_DIR:-results}"
# Merged SFT model (output of tools/merge_lora.py) with the SFT non_lora_trainables.bin.
MERGED_SFT_MODEL="${MERGED_SFT_MODEL:-$PRETRAINED_DIR/qwen3-8b-sft-csl-daily-pt-news-1204}"
# SFT output directory from scripts/csl_daily/run_sft.sh.
SFT_DIR="${SFT_DIR:-$RESULTS_DIR/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews}"
OUTPUT_DIR="${OUTPUT_DIR:-$RESULTS_DIR/$EXP_NAME}"

mkdir -p "$OUTPUT_DIR"
export BLEU_LOG_PATH="${OUTPUT_DIR}/bleu4_log.$(date +%Y-%m-%d-%H-%M-%S).txt"
export ROUGE_LOG_PATH="${OUTPUT_DIR}/rouge_log.$(date +%Y-%m-%d-%H-%M-%S).txt"
export CIDEr_LOG_PATH="${OUTPUT_DIR}/CIDEr_log.$(date +%Y-%m-%d-%H-%M-%S).txt"

echo "REPO_ROOT=$REPO_ROOT"
echo "EXP_NAME=$EXP_NAME"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "WANDB_MODE=$WANDB_MODE"

# training/rft/slt_r1.py imports utils, trainer and llava relative to its own folder.
# torch.distributed.launch puts that folder on sys.path, so no PYTHONPATH is needed.
#   --load_ve_from_non_lora True : loads the visual encoder and projector from SFT non_lora_trainables.bin.
#   --freeze_mm_mlp_adapter / --freeze_slt_vision True : only the LoRA adapter is trained with GRPO.
#   --keypoint_path            : raw CSL-Daily keypoints, encoded online by the flex visual encoder.
# LOCAL_RANK is set by torch.distributed.launch, so it is not set here.
CUDA_VISIBLE_DEVICES="$GPUS" \
    python -m torch.distributed.launch \
    --nproc_per_node="$N_GPUS" --use-env --master_port "$PORT" \
    training/rft/slt_r1.py \
    --language zh --version qwen --mode test \
    --model_name_or_path "$MERGED_SFT_MODEL" \
    --v_init_model "$PRETRAINED_DIR/mytran_CSL_News_512" \
    --slt_pre_train "$SFT_DIR" \
    --load_ve_from_non_lora True \
    --data_path "$DATA_DIR/CSL_Daily/label/llava_style" \
    --sft_model "$SFT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --mm_projector_type mlp2x_gelu \
    --freeze_mm_mlp_adapter True \
    --freeze_slt_vision True \
    --use_flex_visual_encoder True \
    --keypoint_path "$DATA_DIR/CSL_Daily/pose_format/" \
    --data_version CSL_Daily \
    --infer_batch_size 2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --bf16 True --fp16 False \
    --image_aspect_ratio pad \
    --resume_from_checkpoint True \
    --dataloader_num_workers 8 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --gradient_checkpointing true \
    --logging_steps 1 \
    --num_train_epochs 2 \
    --attn_implementation sdpa \
    --run_name "$EXP_NAME" \
    --data_seed 42 \
    --save_steps 200 \
    --num_generations 8 \
    --max_completion_length 120 \
    --beta 0.04 \
    --report_to wandb \
    --deepspeed "$REPO_ROOT/tools/zero2.json" \
    --learning_rate 1e-5 \
    --use_peft true \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_dropout 0.05 \
    --lora_task_type CAUSAL_LM

echo "Training completed for ${EXP_NAME}"
