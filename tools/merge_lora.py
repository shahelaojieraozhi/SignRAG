"""Merge the SFT LoRA adapter into its base model.

The merged checkpoint is the initialization for the RFT (GRPO) stage. The
RFT stage also needs the SFT `non_lora_trainables.bin` (visual encoder, temporal
conv, sign embedding, projector), which is not merged here and is read from the
SFT output directory directly.

Example:
    python tools/merge_lora.py \
        --base_model_path pretrained_models/SLT/qwen3-8b-slt-csl \
        --lora_model_path results/SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews \
        --output_model_path pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_and_save(base_model_path, lora_model_path, output_model_path, device="cuda"):
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path, torch_dtype="auto", device_map=device
    )
    model = PeftModel.from_pretrained(base_model, lora_model_path)
    model = model.merge_and_unload(progressbar=True)

    model.save_pretrained(output_model_path)
    AutoTokenizer.from_pretrained(base_model_path).save_pretrained(output_model_path)
    print(f"Merged model saved to {output_model_path}")


def main():
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into its base model.")
    parser.add_argument("--base_model_path", required=True,
                        help="Base checkpoint the LoRA was trained on.")
    parser.add_argument("--lora_model_path", required=True,
                        help="Directory with adapter_config.json and adapter_model.safetensors.")
    parser.add_argument("--output_model_path", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    merge_and_save(args.base_model_path, args.lora_model_path, args.output_model_path, args.device)


if __name__ == "__main__":
    main()
