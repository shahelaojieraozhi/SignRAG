# SignRAG

<p align="center">
  <a href="https://huggingface.co/rao0/SignRAG-Qwen3-8B-CSL-Daily-PreinNews">
    <img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-yellow">
  </a>
  <a href="https://arxiv.org/abs/2610.11371">
    <img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.11371-b31b1b">
  </a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.1-ee4c2c">
  <img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-green">
</p>

<p align="center">
  <b>SignRAG</b> — Unified Retrieval-Augmented, Gloss-Free Sign Language Translation<br>
</p>

<p align="center">
  <a href="./README.md">🇬🇧 English</a> · <a href="./README_zh.md">🇨🇳 简体中文</a>
</p>

---

## ⚠️ Release status

> **The full SignRAG system is currently under peer review and is not released yet.**
> What is open-sourced in this repository is the **baseline (no-retrieval) variant** of the
> pipeline — the SFT stage and the RFT stage — released **for academic research only**.
>
> * The numbers reported below were obtained with the **current, optimized code** in this repository.
> * Because of the engineering optimizations (length-grouped batching, in-place LoRA merging,
>   deterministic decoding, the corrected `<think>` handling, etc.), **the released baseline actually
>   surpasses the numbers originally reported in the paper**.
> * **The model is being iterated continuously** — further improvements to the baseline and the full
>   SignRAG system are still in progress, so expect the numbers to keep moving. * The retrieval-augmented
>   part of SignRAG will be released once the paper goes through review.

---

## 🏗️ Framework

![SignRAG framework](asset/framework.png)

## 📊 Benchmark results (CSL-Daily test set)

The table below compares the released baseline against the state of the art. All numbers are
on the CSL-Daily **test** set (1176 samples).

`SignRAG-SFT` and `SignRAG-RFT` are the **no-retrieval (baseline)** models released in this
repository, post-trained on CSL-Daily on top of CSL-News pre-training. `Ext.` indicates whether
external sign-language datasets are used for pre-training.

| Dataset | Gloss | Method | Venue | Ext. | R-L↑ | B@1↑ | B@2↑ | B@3↑ | B@4↑ |
|---|---|---|---|---|---|---|---|---|---|
| CSL-Daily | w/o gloss | GFSLT-VLP | ICCV'23 | ✗ | 36.44 | 39.37 | 24.93 | 16.26 | 11.00 |
| CSL-Daily | w/o gloss | Sign2GPT | ICLR'24 | ✗ | 42.36 | 41.75 | 28.73 | 20.60 | 15.40 |
| CSL-Daily | w/o gloss | VAP | ECCV'24 | ✗ | 48.56 | 49.99 | -- | -- | 20.85 |
| CSL-Daily | w/o gloss | C²RL | TCSVT'25 | ✗ | 48.21 | 49.32 | 36.28 | 27.54 | 21.61 |
| CSL-Daily | w/o gloss | RVLF | Findings CVPR'26 | ✗ | 55.92 | 54.96 | 42.45 | 33.33 | 26.71 |
| CSL-Daily | w/o gloss | Uni-Sign | ICLR'25 | ✓ | 56.51 | 55.08 | 42.14 | 32.98 | 26.36 |
| CSL-Daily | w/o gloss | Geo-Sign | NeurIPS'25 | ✓ | 57.97 | 55.89 | -- | -- | 27.42 |
| CSL-Daily | w/o gloss | **SignRAG-SFT** (baseline) | this repo | ✓ | 60.20 | 59.05 | 46.76 | 37.77 | 30.98 |
| CSL-Daily | w/o gloss | **SignRAG-RFT** (baseline) | this repo | ✓ | **62.32** | **61.40** | **49.02** | **39.80** | **32.79** |

Notes:

* `SignRAG-SFT` — the SFT checkpoint (`results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews`).
* `SignRAG-RFT` — the same model after the RFT stage, evaluated with the standalone
  inference pipeline in this repository
  (`results/infer_qwen3-8b-sft-csl-daily-pt-news-no-rag/result_bleu.txt`).
* Because the standalone pipeline is now better optimized than the code used for the original
  paper run, the released baseline is **stronger than the numbers originally reported in the
  paper**. The model is under active iteration, so these numbers will keep improving.

## 📁 Repository layout

```
SignRAG/
├── inference.py            # standalone inference entry point
├── data.py                 # dataset + collation (incl. length-grouped batching)
├── utils.py                # metrics helpers
├── llava/                  # LLaVA-style multimodal model code
├── metrics/                # BLEU / ROUGE implementations
├── training/
│   ├── sft/                # Stage 1: LoRA SFT (train_llava_news.py -> train_llava.py)
│   └── rft/                # Stage 2: GRPO RFT (slt_r1.py, trainer/, metrics/)
├── tools/
│   ├── merge_lora.py       # merge a LoRA adapter into the base model
│   └── zero2.json          # DeepSpeed ZeRO-2
├── scripts/
│   ├── csl_daily/
│   │   ├── run_inference.sh
│   │   ├── run_sft.sh
│   │   ├── run_rft.sh
│   │   ├── merge.sh
│   │   └── config/
│   │       └── config_sft.yaml   # SFT config
│   └── openasl/            # (reserved for the OpenASL pipeline)
├── requirements.txt        # inference dependencies
├── requirements-train.txt  # training dependencies
├── README.md               # English
└── README_zh.md            # 简体中文
```

## 🛠️ Installation

```bash
conda create -n signrag python=3.10
conda activate signrag
pip install -r requirements.txt
# GPU build of torch (example, CUDA 12.1):
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
```

Python 3.10, PyTorch 2.1 and Transformers 4.51 are recommended.

## 📦 Model & data assets

**Model weights:** [Hugging Face — SignRAG-Qwen3-8B-CSL-Daily-PreinNews](https://huggingface.co/rao0/SignRAG-Qwen3-8B-CSL-Daily-PreinNews)

| Asset | Description |
|-------|-------------|
| `SignRAG-Qwen3-8B-CSL-Daily-PreinNews/` | Merged Qwen3-8B backbone + tokenizer |
| `non_lora_trainables.bin` | Visual encoder, temporal conv, sign embedding & projector |
| `mytran_CSL_News_512/` | mBART-based visual-encoder init model |
| `CSL_Daily/pose_format/*.pkl` | Raw skeleton keypoints |
| `llava_style.test` | Evaluation labels (plain SLT prompt, no retrieval) |

**CSL-Daily pose data** — download directly from
[Hugging Face — Uni-Sign](https://huggingface.co/ZechengLi19/Uni-Sign).

## 🚀 Quick start (4 GPUs)

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

torchrun --nproc_per_node=4 inference.py \
  --model_dir /path/to/qwen3-8b-sft-csl-daily-pt-news-no-rag \
  --non_lora_trainables /path/to/non_lora_trainables.bin \
  --v_init_model /path/to/mytran_CSL_News_512 \
  --data_path /path/to/llava_style.test \
  --keypoint_path /path/to/CSL_Daily/pose_format \
  --data_version CSL_Daily \
  --language zh \
  --output_dir ./outputs/csl_daily \
  --infer_batch_size 2 \
  --beam_size 5 \
  --max_new_tokens 80
```

Or use the provided script:

```bash
bash scripts/csl_daily/run_inference.sh
```

> The script defaults to 4 GPUs. Set `NPROC_PER_NODE` / `CUDA_VISIBLE_DEVICES` to change.
>
> Useful overrides:
>
> | Variable | Meaning |
> |---|---|
> | `MODEL_DIR` | Checkpoint to evaluate (default: the merged RFT model) |
> | `LORA_PATH` | Merge a LoRA adapter on the fly instead of using a pre-merged checkpoint |
> | `SPLIT` | `test` (default) or `dev` |
> | `LIMIT` | Evaluate only the first N samples (smoke test) |
> | `BEAM_SIZE` / `MAX_NEW_TOKENS` | Decoding settings |
> | `LENGTH_GROUPED` | 1 (default) = length-grouped batching, 0 = plain sequential batches |
> | `ENABLE_THINKING` | 0 (default) = RFT prompt, 1 = SFT prompt (see below) |

### Prompt / thinking mode

The Qwen3 chat template offers two assistant prefixes:

* `ENABLE_THINKING=0` (default) → the assistant turn is pre-filled with an empty
  `<think>\n\n</think>` block. This is the **RFT** prompt and matches the RFT model.
* `ENABLE_THINKING=1` → the plain assistant prefix, i.e. the **SFT** prompt.

Use `ENABLE_THINKING=1` when you evaluate the SFT-only checkpoint:

```bash
MODEL_DIR=pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204 \
ENABLE_THINKING=1 \
OUTPUT_DIR=results/infer_sft_only \
bash scripts/csl_daily/run_inference.sh
```

## 🏋️ Training the baseline (SFT → merge → RFT)

The training code is a two-stage baseline for CSL-Daily. It starts from a CSL-News
pre-trained model, which is not included in this repository.

```
CSL-News PT model (LoRA merged, Qwen3-8B)  +  CSL-News non_lora_trainables.bin
   │  Stage 1: scripts/csl_daily/run_sft.sh   (LoRA SFT on CSL-Daily)
   ▼
results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews/   (adapter_model.safetensors + non_lora_trainables.bin)
   │  scripts/merge.sh   (merge the SFT adapter -> the *1204 checkpoint)
   ▼
pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204/
   │  Stage 2: scripts/csl_daily/run_rft.sh   (GRPO, LoRA r=64, rewards: accuracy + format)
   ▼
results/SignRAG_SLT-GRPO-Qwen3-8B-CSL_PreinNews/checkpoint/checkpoint-1600/
   │  scripts/merge.sh   (merge the GRPO adapter -> the final RFT model)
   ▼
pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-no-rag/
```

### 1. Install

```bash
conda create -n signrag-train python=3.10
conda activate signrag-train
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-train.txt
```

Pins follow the verified environment: `transformers==4.51.3`, `trl==0.17.0`,
`peft==0.13.0`, `deepspeed==0.16.3`, `accelerate==1.10.1`.

### 2. Prepare assets

Place the files under the repository root. The scripts read these relative paths by default.

| Path | Content |
|------|---------|
| `pretrained_models/SLT/qwen3-8b-slt-csl/` | CSL-News PT model, LoRA already merged into Qwen3-8B |
| `pretrained_models/SLT/mytran_CSL_News_512/` | mBART-style visual-encoder init model (`d_model=512`) |
| `results/PT_SLT_Qwen3-8B_CSL_News_lr=1e-04/non_lora_trainables.bin` | CSL-News visual encoder, temporal conv and projector weights |
| `data/CSL_Daily/pose_format/*.pkl` | Keypoint dicts `{keypoints, scores}`, one per sample |
| `data/CSL_Daily/label/llava_style/` | Labels as `<prefix>.train`, `<prefix>.dev`, `<prefix>.test` |

**Compute requirements:** Experiments typically use 4 GPUs with 48GB of memory. With the 8B
model as the backbone, V100 (32GB) cards also work; consumer-grade cards with 24GB of memory
appear to run out of VRAM and fail. A 4B model is planned for a future release, which should
be trainable on 24GB cards.

### 3. Stage 1: SFT

```bash
bash scripts/csl_daily/run_sft.sh
```

- Entry point: `training/sft/train_llava_news.py`, which calls `train_llava.main` with the
  online keypoint pipeline. The config is `scripts/csl_daily/config/config_sft.yaml`.
- Defaults: 4 GPUs (`GPUS=0,1,2,3`), LoRA `r=16, alpha=32, dropout=0.3`, `bf16`.
- Output: `results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews/`, containing `adapter_model.safetensors`
  and `non_lora_trainables.bin`. The run script is also copied into `configs/` in this directory.
- Override paths or GPUs with environment variables, for example
  `GPUS=0,1 N_GPUS=2 bash scripts/csl_daily/run_sft.sh`. Set `DEBUG_MODE=True` for a 16-sample smoke test.

### 4. Merge the SFT LoRA

```bash
bash scripts/merge.sh
```

The default chain in `scripts/merge.sh` merges the **GRPO** adapter into the `*1204` checkpoint.
To produce the `*1204` SFT checkpoint itself, override the variables:

```bash
BASE_MODEL=pretrained_models/SLT/qwen3-8b-slt-csl \
LORA_MODEL=results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews \
OUTPUT_MODEL=pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204 \
bash scripts/merge.sh
```

Equivalently:

```bash
python tools/merge_lora.py \
  --base_model_path pretrained_models/SLT/qwen3-8b-slt-csl \
  --lora_model_path results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews \
  --output_model_path pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204
```

The RFT stage loads this merged model and also reads the SFT `non_lora_trainables.bin` from the
SFT output directory. The merge step does not affect that file.

### 5. Stage 2: RFT (GRPO)

```bash
bash scripts/csl_daily/run_rft.sh
```

- Entry point: `training/rft/slt_r1.py`, which uses the `VLMGRPOTrainer` in `training/rft/trainer/`.
- Rewards: `accuracy` (BLEU-4 / ROUGE / CIDEr via `training/rft/metrics/`) and `format`.
- Defaults: 4 GPUs, DeepSpeed ZeRO-2 (`tools/zero2.json`), `num_generations=8`,
  `beta=0.04`, `learning_rate=1e-5`, LoRA `r=64, alpha=128`, 2 epochs, `per_device_train_batch_size=8`,
  `gradient_accumulation_steps=2`.
- Output: `results/SignRAG_SLT-GRPO-Qwen3-8B-CSL_PreinNews/`.

## 📊 Output

Inference writes to `--output_dir`:

- `tmp_pres.txt` / `tmp_refs.txt` — predictions and references
- `result_bleu.txt` — BLEU / ROUGE metrics

<<<<<<< HEAD
=======

>>>>>>> c7482a2f9973295866337e8983f69da37489b348
## 🙏 Acknowledgements

Thanks to **CoSign** for the powerful sign encoder implementation:
[CoSign paper (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/papers/Jiao_CoSign_Exploring_Co-occurrence_Signals_in_Skeleton-based_Continuous_Sign_Language_Recognition_ICCV_2023_paper.pdf)

## 📚 References

```bibtex
@article{rao2026signrag,
  title={SignRAG: Unified Retrieval-Augmented Gloss-Free Sign Language Translation},
  author={Rao, Zhi and Zhou, Yucheng and Sun, Qianran and Huang, Yiqing and Yuan, Longcan and Hou, Jiayi and Yao, Chengwen and Cheng, Lin and Sun, Donghui and Chen, Xiaoxin and others},
  journal={arXiv preprint arXiv:2610.11371},
  year={2026}
}

@inproceedings{rao2026rvlf,
  title={Rvlf: A reinforcing vision-language framework for gloss-free sign language translation},
  author={Rao, Zhi and Zhou, Yucheng and Zhou, Benjia and Huang, Yiqing and Escalera, Sergio and Wan, Jun},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={9237--9247},
  year={2026}
}
```

## 📄 License

Apache 2.0.
