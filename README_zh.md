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
  <b>SignRAG</b> — 统一检索增强、无 gloss 的手语翻译<br>
</p>

<p align="center">
  <a href="./README.md">🇬🇧 English</a> · <a href="./README_zh.md">🇨🇳 简体中文</a>
</p>

---

## ⚠️ 发布状态

> **完整的 SignRAG 系统目前正在同行评审中，尚未发布。**
> 本仓库开源的是该流程的**基线版本（无检索）**——即 SFT 阶段与 RFT 阶段——**仅供学术研究使用**。
> 
> * 下表中的数值均由 **本仓库当前优化后的代码** 测得。
> * 由于工程优化（长度分组批处理、原地 LoRA 合并、确定性解码、修正后的 `<think>` 处理等），**开源基线的结果实际上超过了论文中原先报告的数值**。
> * **模型仍在持续迭代**——基线与完整 SignRAG 系统都还有改进空间，数值会继续变化。* SignRAG 中检索增强的部分会在论文通过评审后发布。

---

## 🏗️ 框架

![SignRAG framework](asset/framework.png)

## 📊 基准结果（CSL-Daily 测试集）

下表将开源基线与当前最优方法进行对比。所有数值均为在 CSL-Daily **测试集**（1176 个样本）

`SignRAG-SFT` 与 `SignRAG-RFT` 是本仓库发布的 **无检索（基线）** 模型，在 CSL-News 预训练的基础上于 CSL-Daily 上进行PostTraining。
`Ext.` 表示预训练时是否使用了外部手语数据集。

| 数据集 | Gloss | 方法 | 会议 | Ext. | R-L↑ | B@1↑ | B@2↑ | B@3↑ | B@4↑ |
|---|---|---|---|---|---|---|---|---|---|
| CSL-Daily | w/o gloss | GFSLT-VLP | ICCV'23 | ✗ | 36.44 | 39.37 | 24.93 | 16.26 | 11.00 |
| CSL-Daily | w/o gloss | Sign2GPT | ICLR'24 | ✗ | 42.36 | 41.75 | 28.73 | 20.60 | 15.40 |
| CSL-Daily | w/o gloss | VAP | ECCV'24 | ✗ | 48.56 | 49.99 | -- | -- | 20.85 |
| CSL-Daily | w/o gloss | C²RL | TCSVT'25 | ✗ | 48.21 | 49.32 | 36.28 | 27.54 | 21.61 |
| CSL-Daily | w/o gloss | RVLF | Findings CVPR'26 | ✗ | 55.92 | 54.96 | 42.45 | 33.33 | 26.71 |
| CSL-Daily | w/o gloss | Uni-Sign | ICLR'25 | ✓ | 56.51 | 55.08 | 42.14 | 32.98 | 26.36 |
| CSL-Daily | w/o gloss | Geo-Sign | NeurIPS'25 | ✓ | 57.97 | 55.89 | -- | -- | 27.42 |
| CSL-Daily | w/o gloss | **SignRAG-SFT**（基线） | 本仓库 | ✓ | 60.20 | 59.05 | 46.76 | 37.77 | 30.98 |
| CSL-Daily | w/o gloss | **SignRAG-RFT**（基线） | 本仓库 | ✓ | **62.32** | **61.40** | **49.02** | **39.80** | **32.79** |

说明：

* `SignRAG-SFT` —— SFT 检查点（`results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews`）。
* `SignRAG-RFT` —— 同一模型经过 RFT 阶段后的结果，使用本仓库的独立推理流程评测
  （`results/infer_qwen3-8b-sft-csl-daily-pt-news-no-rag/result_bleu.txt`）。
* 由于独立推理流程的优化程度已超过论文原始实验所用代码，开源基线的结果
  **强于论文中原先报告的数值**。模型仍在迭代中，这些数值会继续提升。

## 📁 仓库结构

```
SignRAG/
├── inference.py            # 独立推理入口
├── data.py                 # 数据集与批处理（含长度分组批处理）
├── utils.py                # 指标辅助函数
├── llava/                  # LLaVA 风格多模态模型代码
├── metrics/                # BLEU / ROUGE 实现
├── training/
│   ├── sft/                # 阶段 1：LoRA SFT (train_llava_news.py -> train_llava.py)
│   └── rft/                # 阶段 2：GRPO RFT (slt_r1.py, trainer/, metrics/)
├── tools/
│   ├── merge_lora.py       # 将 LoRA adapter 合并进基础模型
│   └── zero2.json          # DeepSpeed ZeRO-2
├── scripts/
│   ├── csl_daily/
│   │   ├── run_inference.sh
│   │   ├── run_sft.sh
│   │   ├── run_rft.sh
│   │   ├── merge.sh
│   │   └── config/
│   │       └── config_sft.yaml   # SFT 配置
│   └── openasl/            # （为 OpenASL 流程预留）
├── requirements.txt        # 推理依赖
├── requirements-train.txt  # 训练依赖
├── README.md               # English
└── README_zh.md            # 简体中文
```

## 🛠️ 安装

```bash
conda create -n signrag python=3.10
conda activate signrag
pip install -r requirements.txt
# torch 的 GPU 版本（示例，CUDA 12.1）：
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
```

推荐使用 Python 3.10、PyTorch 2.1 与 Transformers 4.51。

## 📦 模型与数据资源

**模型权重：** [Hugging Face — SignRAG-Qwen3-8B-CSL-Daily-PreinNews](https://huggingface.co/rao0/SignRAG-Qwen3-8B-CSL-Daily-PreinNews)

| 资源 | 说明 |
|-------|-------------|
| `SignRAG-Qwen3-8B-CSL-Daily-PreinNews/` | 合并后的 Qwen3-8B 骨干 + tokenizer |
| `non_lora_trainables.bin` | 视觉编码器、时间卷积、sign embedding 与投影层 |
| `mytran_CSL_News_512/` | 基于 mBART 的视觉编码器初始化模型 |
| `CSL_Daily/pose_format/*.pkl` | 原始骨架关键点 |
| `llava_style.test` | 评测标签（普通 SLT 提示词，无检索） |

**CSL-Daily 姿态数据** ——可直接从 [Hugging Face — Uni-Sign](https://huggingface.co/ZechengLi19/Uni-Sign) 下载。


## 🚀 快速开始（4 张 GPU）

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

或直接使用提供的脚本：

```bash
bash scripts/csl_daily/run_inference.sh
```

> 脚本默认使用 4 张 GPU。可通过 `NPROC_PER_NODE` / `CUDA_VISIBLE_DEVICES` 修改。
>
> 常用覆盖项：
>
> | 变量 | 含义 |
> |---|---|
> | `MODEL_DIR` | 待评测的检查点（默认：合并后的 RFT 模型） |
> | `LORA_PATH` | 运行时动态合并 LoRA adapter，而非使用预合并的检查点 |
> | `SPLIT` | `test`（默认）或 `dev` |
> | `LIMIT` | 仅评测前 N 个样本（快速冒烟测试） |
> | `BEAM_SIZE` / `MAX_NEW_TOKENS` | 解码相关设置 |
> | `LENGTH_GROUPED` | 1（默认）= 长度分组批处理，0 = 普通顺序批处理 |
> | `ENABLE_THINKING` | 0（默认）= RFT 提示词，1 = SFT 提示词（见下文） |

### 提示词 / 思考模式

Qwen3 的 chat template 提供了两种 assistant 前缀：

* `ENABLE_THINKING=0`（默认）→ assistant 轮次会被预填一个空的 `<think>\n\n</think>`
  块。这是 **RFT** 提示词，与 RFT 模型相匹配。
* `ENABLE_THINKING=1` → 普通的 assistant 前缀，即 **SFT** 提示词。

在评测仅经过 SFT 的检查点时请使用 `ENABLE_THINKING=1`：

```bash
MODEL_DIR=pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204 \
ENABLE_THINKING=1 \
OUTPUT_DIR=results/infer_sft_only \
bash scripts/csl_daily/run_inference.sh
```

## 🏋️ 训练基线（SFT → 合并 → RFT）

训练代码是面向 CSL-Daily 的两阶段基线。它从一个 CSL-News 预训练模型出发，该模型不包含在本仓库中。

```
CSL-News PT 模型（LoRA 已合并进 Qwen3-8B） + CSL-News non_lora_trainables.bin
   │  阶段 1：scripts/csl_daily/run_sft.sh   （在 CSL-Daily 上做 LoRA SFT）
   ▼
results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews/   （adapter_model.safetensors + non_lora_trainables.bin）
   │  scripts/merge.sh   （合并 SFT adapter -> *1204 检查点）
   ▼
pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204/
   │  阶段 2：scripts/csl_daily/run_rft.sh   （GRPO，LoRA r=64，奖励：准确率 + 格式）
   ▼
results/SignRAG_SLT-GRPO-Qwen3-8B-CSL_PreinNews/checkpoint/checkpoint-1600/
   │  scripts/merge.sh   （合并 GRPO adapter -> 最终 RFT 模型）
   ▼
pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-no-rag/
```

### 1. 安装

```bash
conda create -n signrag-train python=3.10
conda activate signrag-train
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-train.txt
```

版本固定参考已验证的环境：`transformers==4.51.3`、`trl==0.17.0`、
`peft==0.13.0`、`deepspeed==0.16.3`、`accelerate==1.10.1`。

### 2. 准备资源

将文件放到仓库根目录下。脚本默认按相对路径读取这些文件。

| 路径 | 内容 |
|------|---------|
| `pretrained_models/SLT/qwen3-8b-slt-csl/` | CSL-News PT 模型，LoRA 已合并进 Qwen3-8B |
| `pretrained_models/SLT/mytran_CSL_News_512/` | mBART 风格的视觉编码器初始化模型（`d_model=512`） |
| `results/PT_SLT_Qwen3-8B_CSL_News_lr=1e-04/non_lora_trainables.bin` | CSL-News 视觉编码器、时间卷积与投影层权重 |
| `data/CSL_Daily/pose_format/*.pkl` | 关键点字典 `{keypoints, scores}`，每个样本一个 |
| `data/CSL_Daily/label/llava_style/` | 标签文件，形式为 `<prefix>.train`、`<prefix>.dev`、`<prefix>.test` |

**计算资源：** 实验通常使用 4 张 48GB 显存的 GPU。以 8B 模型为基座时，V100（32GB）同样可以跑通；但 24GB 显存的消费级显卡似乎显存不足，无法运行。后续将更新 4B 模型，届时可在 24GB 显存的显卡上进行训练。

### 3. 阶段 1：SFT

```bash
bash scripts/csl_daily/run_sft.sh
```

* 入口：`training/sft/train_llava_news.py`，它以在线关键点流程调用 `train_llava.main`。
  配置文件为 `scripts/csl_daily/config/config_sft.yaml`。
* 默认设置：4 张 GPU（`GPUS=0,1,2,3`）、LoRA `r=16, alpha=32, dropout=0.3`、`bf16`。
* 输出：`results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews/`，包含
  `adapter_model.safetensors` 与 `non_lora_trainables.bin`。运行脚本也会被复制到该目录的
  `configs/` 下。
* 可通过环境变量覆盖路径或 GPU，例如 `GPUS=0,1 N_GPUS=2 bash scripts/csl_daily/run_sft.sh`。
  设置 `DEBUG_MODE=True` 可跑 16 个样本的冒烟测试。

### 4. 合并 SFT LoRA

```bash
bash scripts/merge.sh
```

`scripts/merge.sh` 的默认链路会把 **GRPO** adapter 合并进 `*1204` 检查点。
若要生成 `*1204` 这个 SFT 检查点本身，请覆盖相应变量：

```bash
BASE_MODEL=pretrained_models/SLT/qwen3-8b-slt-csl \
LORA_MODEL=results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews \
OUTPUT_MODEL=pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204 \
bash scripts/merge.sh
```

等价于：

```bash
python tools/merge_lora.py \
  --base_model_path pretrained_models/SLT/qwen3-8b-slt-csl \
  --lora_model_path results/SignRAG_SLT_SFT_Qwen3-8B_CSL_Daily_PreinNews \
  --output_model_path pretrained_models/SLT/qwen3-8b-sft-csl-daily-pt-news-1204
```

RFT 阶段会加载这个合并后的模型，同时从 SFT 输出目录读取 SFT 的 `non_lora_trainables.bin`。合并步骤不会影响该文件。

### 5. 阶段 2：RFT（GRPO）

```bash
bash scripts/csl_daily/run_rft.sh
```

* 入口：`training/rft/slt_r1.py`，使用 `training/rft/trainer/` 中的 `VLMGRPOTrainer`。
* 奖励：`accuracy`（通过 `training/rft/metrics/` 计算的 BLEU-4 / ROUGE / CIDEr）与 `format`。
* 默认设置：4 张 GPU、DeepSpeed ZeRO-2（`tools/zero2.json`）、`num_generations=8`、
  `beta=0.04`、`learning_rate=1e-5`、LoRA `r=64, alpha=128`、2 个 epoch、
  `per_device_train_batch_size=8`、`gradient_accumulation_steps=2`。
* 输出：`results/SignRAG_SLT-GRPO-Qwen3-8B-CSL_PreinNews/`。


## 📊 输出

推理结果写入 `--output_dir`：

* `tmp_pres.txt` / `tmp_refs.txt` —— 预测结果与参考文本
* `result_bleu.txt` —— BLEU / ROUGE 指标

## 🙏 致谢

感谢 **CoSign** 提供的强大手语编码器实现：[CoSign 论文 (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/papers/Jiao_CoSign_Exploring_Co-occurrence_Signals_in_Skeleton-based_Continuous_Sign_Language_Recognition_ICCV_2023_paper.pdf)

## 📚 参考文献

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

## 📄 许可证

Apache 2.0。
