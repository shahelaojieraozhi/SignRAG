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

---

## 🏗️ Framework

![SignRAG framework](asset/framework.png)

## 📁 Repository layout

```
SignRAG/
├── inference.py            # main inference entry point
├── data.py                 # dataset + collation
├── utils.py                # metrics helpers
├── llava/                  # LLaVA-style multimodal model code
├── metrics/                # BLEU / ROUGE implementations
├── training/
│   ├── sft/                # Stage 1: LoRA SFT (train_llava_news.py -> train_llava.py)
│   └── rft/                # Stage 2: GRPO RFT (slt_r1.py, trainer/, metrics/)
├── tools/
│   ├── merge_lora.py       # merge the SFT LoRA into the base model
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
└── README.md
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
| `rag_dep.test` | Evaluation labels (gzipped pickle) |

**CSL-Daily pose data** (modified vs. older version) — download directly from
[Hugging Face — Uni-Sign](https://huggingface.co/ZechengLi19/Uni-Sign).

## 🚀 Quick start (4 GPUs)

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

torchrun --nproc_per_node=4 inference.py \
  --model_dir /path/to/SignRAG-Qwen3-8B-CSL-Daily-PreinNews \
  --non_lora_trainables /path/to/non_lora_trainables.bin \
  --v_init_model /path/to/mytran_CSL_News_512 \
  --data_path /path/to/rag_dep.test \
  --keypoint_path /path/to/CSL_Daily/pose_format \
  --data_version CSL_Daily \
  --language zh \
  --output_dir ./outputs/csl_daily \
  --infer_batch_size 2 \
  --beam_size 4 \
  --max_new_tokens 80
```

Or use the provided script:

```bash
bash scripts/csl_daily/run_inference.sh
```

> The script defaults to 4 GPUs. Set `NPROC_PER_NODE` / `CUDA_VISIBLE_DEVICES` to change.

## 🏋️ Training baseline (SFT → merge → RFT)

The training code is a two-stage baseline for CSL-Daily. It starts from a CSL-News
pre-trained model, which is not included in this repository.

```
CSL-News PT model (LoRA merged, Qwen3-8B)  +  CSL-News non_lora_trainables.bin
   │  Stage 1: scripts/csl_daily/run_sft.sh   (LoRA SFT on CSL-Daily)
   ▼
results/SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews/   (adapter_model.safetensors + non_lora_trainables.bin)
   │  tools/merge_lora.py
   ▼
pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news/
   │  Stage 2: scripts/csl_daily/run_rft.sh   (GRPO, LoRA r=64, rewards: accuracy + format)
   ▼
results/SLT-R1-Qwen3-8B-CSL_PreinNews/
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

The CSL-News PT stage is not part of this repository. Its `non_lora_trainables.bin` must
exist at the path above, or point to it with `CSL_NEWS_PT_DIR`.

Keypoints are encoded online by the flex visual encoder. No offline features are needed.

### 3. Stage 1: SFT

```bash
bash scripts/csl_daily/run_sft.sh
```

- Entry point: `training/sft/train_llava_news.py`, which calls `train_llava.main` with the
  online keypoint pipeline. The config is `scripts/csl_daily/config/config_sft.yaml`.
- Defaults: 4 GPUs (`GPUS=0,1,2,3`), LoRA `r=16, alpha=32, dropout=0.3`, `bf16`.
- Output: `results/SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews/`, containing `adapter_model.safetensors`
  and `non_lora_trainables.bin`. The run script is also copied into `configs/` in this directory.
- Override paths or GPUs with environment variables, for example
  `GPUS=0,1 N_GPUS=2 bash scripts/csl_daily/run_sft.sh`. Set `DEBUG_MODE=True` for a 16-sample smoke test.

### 4. Merge the SFT LoRA

```bash
bash scripts/csl_daily/merge.sh
```

Equivalently:

```bash
python tools/merge_lora.py \
  --base_model_path pretrained_models/SLT/qwen3-8b-slt-csl \
  --lora_model_path results/SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews \
  --output_model_path pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news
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
- Output: `results/SLT-R1-Qwen3-8B-CSL_PreinNews/`, with BLEU, ROUGE and CIDEr logs. Set
  `WANDB_DISABLED=true` if you do not use Weights & Biases.

### Notes on the baseline

- The SFT and RFT stages use separate `llava` copies in `training/sft/` and `training/rft/`.
  Each stage keeps its own imports, so do not merge them.
- The two stages read keypoints from different folders by default: SFT from
  `data/CSL_Daily/pose_format/` (`.pkl` dicts) and RFT from `data/CSL_Daily/pose/`. Both are
  kept as in the baseline. If your keypoints live in one folder only, change `keypoint_path` in
  `scripts/csl_daily/config/config_sft.yaml` for SFT, and `--keypoint_path` in
  `scripts/csl_daily/run_rft.sh` for RFT.

## 📊 Output

Inference writes to `--output_dir`:

- `tmp_pres.txt` / `tmp_refs.txt` — predictions and references
- `result_bleu.txt` — BLEU / ROUGE metrics

## 📝 Notes

- Inference uses the flex visual encoder; raw keypoints are loaded from `--keypoint_path`.
- For CSL-Daily, `--data_version CSL_Daily` is required to read `pose_format/*.pkl`.
- Batch size must stay modest (2–4) because sign sequences have variable length.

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
