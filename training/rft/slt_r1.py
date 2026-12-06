# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import pathlib
import pickle
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import torch
import transformers
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from transformers.utils import logging

import utils as utils
from llava import conversation as conversation_lib
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token
from torch.nn.utils.rnn import pad_sequence
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from llava.model.language_model.llava_qwen import LlavaQwen3ForCausalLM
from peft import LoraConfig, get_peft_model
from trainer import GRPOConfig, VLMGRPOTrainer
from trl import ModelConfig, TrlParser
from pycocoevalcap.cider.cider import Cider
from utils import translation_performance
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')

# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 10086))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as _:
#     pass


"""
grpo v2: ref VLM-R1
"""
logger = logging.get_logger(__name__)
tokenizer = None


def initialize_tokenizer(model_path):
    global tokenizer
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    return tokenizer


@dataclass
class GRPOModelConfig(ModelConfig):
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")  # noqa: F811
    tune_mm_mlp_adapter: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    mm_vision_select_layer: Optional[int] = field(default=-1)
    # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default="linear")
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_patch_merge_type: Optional[str] = field(default="flat")
    mm_vision_select_feature: Optional[str] = field(default="patch")
    lora_modules: str = field(default="q_proj,v_proj")  # vicuna
    v_init_model: str = "pretrained_models/SLT/mytran_H2S_512"
    sft_model: str = ""
    load_ve_from_non_lora: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, load Visual_Encoder from slt_pre_train/non_lora_trainables.bin "
                "and image features from sft_model/features (supports nested features/features). "
                "If False (default), use slt_pre_train/best_model.pth and slt_pre_train/features."
            )
        },
    )
    use_flex_visual_encoder: bool = field(
        default=False,
        metadata={
            "help": (
                "True: Visual_Encoder_flex (raw keypoints via CoSign1s). "
                "False: Visual_Encoder (precomputed features)."
            )
        },
    )
    freeze_slt_vision: bool = field(
        default=True,
        metadata={
            "help": (
                "True (default for GRPO): freeze slt_vision. "
                "False: keep slt_vision trainable (like SLT_SFT)."
            )
        },
    )


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    image_aspect_ratio: str = "square"
    slt_pre_train: Optional[str] = field(default=None)
    infer_batch_size: int = field(default=16)  # 8   # 2
    infer_num_workers: int = field(default=8)  # 6
    language: str = "zh"
    keypoint_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Root of raw pose files when --use_flex_visual_encoder True. "
                "Default: <name>.npy; with --data_version CSL_Daily: <stem>.pkl."
            )
        },
    )
    data_version: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Pose data format version (SFT config data.version). "
                "Set CSL_Daily to load pose_format/<stem>.pkl dicts "
                "{keypoints, scores[, start, end]}; default loads <name>.npy."
            )
        },
    )


@dataclass
class GRPOScriptArguments:
    """Script arguments for the GRPO training script.

    Only ``dataset_name`` is kept (trl's ``ScriptArguments`` requires it);
    the dataset is loaded from local llava-style files instead of the Hub,
    so the value is a placeholder.
    """

    dataset_name: str = field(
        default="this_is_not_used",
        metadata={"help": "Placeholder; the dataset is read from --data_path."},
    )


def bleu_rewards(ref_texts, all_gen_texts, data_args):
    all_gen_texts = utils.strip_qwen_thinking_batch(all_gen_texts)

    if data_args.language == "zh":
        all_gen_texts = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in all_gen_texts]
        ref_texts = [' '.join(list(r.replace(" ",''))) for r in ref_texts]

    # Step 4: 计算 BLEU-4 奖励
    rewards = []
    for ref, gen in zip(ref_texts, all_gen_texts):

        if not gen.strip(): # 如果生成文本为空，跳过 # 仅 P14T 捕捉到一个
            print(f"Skipping empty hypothesis. Reference: {ref}")
            with open("log.txt", mode="a") as f:
                f.write(ref + "\n")     
            rewards.append(0)  # 给空生成文本一个默认的奖励值 0
            continue

        if data_args.language == "zh":
            ref_len = len(ref)
            mini_len = 7
            if ref_len < mini_len:  # gen:"对 不 起" ref:"对 不 起 ", but b4=0 !!
                pad_len = (7 - ref_len) // 2
                for _ in range(pad_len):
                    ref += " 。"
                    gen += " 。"

        else:   # EN or DE
            ref_len = len(ref.split())
            mini_len = 4
            if ref_len < mini_len:
                pad_len = 4 - ref_len
                for _ in range(pad_len):
                    ref += " ."
                    gen += " ."

        bleu_score, rouge_score = translation_performance([ref], [gen])
        reward = (bleu_score["bleu4"] + bleu_score["bleu3"] + bleu_score["bleu2"] + bleu_score["bleu1"]) / 4
        rewards.append(reward)

        # 记录日志
        log_path = os.getenv("BLEU_LOG_PATH")
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        with open(log_path, "a", encoding='utf-8') as f:
            f.write(f"------------- {current_time} Blue reward: {reward} -------------\n")
            f.write(f"reference text: {ref}\n")
            f.write(f"generate  text: {gen}\n")

    return rewards


#  for CSL
def rouge_rewards(ref_texts, all_gen_texts, data_args):
    all_gen_texts = utils.strip_qwen_thinking_batch(all_gen_texts)

    if data_args.language == "zh":
        all_gen_texts = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in all_gen_texts]
        ref_texts = [' '.join(list(r.replace(" ",''))) for r in ref_texts]

    # Step 4: 计算 BLEU-4 奖励
    rewards = []
    for ref, gen in zip(ref_texts, all_gen_texts):

        if not gen.strip(): # 如果生成文本为空，跳过 # 仅P14T捕捉到一个
            print(f"Skipping empty hypothesis. Reference: {ref}")
            with open("log.txt", mode="a") as f:
                f.write(ref + "\n")     
            rewards.append(0)  # 给空生成文本一个默认的奖励值 0
            continue

        if data_args.language == "zh":
            ref_len = len(ref)
            mini_len = 7
            if ref_len < mini_len:  # gen:"对 不 起" ref:"对 不 起 ", but b4=0 !!
                pad_len = (7 - ref_len) // 2
                for _ in range(pad_len):
                    ref += " 。"
                    gen += " 。"

        else:   # EN or DE
            ref_len = len(ref.split())
            mini_len = 4
            if ref_len < mini_len:
                pad_len = 4 - ref_len
                for _ in range(pad_len):
                    ref += " ."
                    gen += " ."

        bleu_score, rouge_score = translation_performance([ref], [gen])
        rewards.append(rouge_score)
        log_path = os.getenv("ROUGE_LOG_PATH")
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        with open(log_path, "a", encoding='utf-8') as f:
            f.write(f"------------- {current_time} ROUGE reward: {rouge_score} -------------\n")
            f.write(f"reference text: {ref}\n")
            f.write(f"generate  text: {gen}\n")

    return rewards


def cider_rewards(ref_texts, all_gen_texts, data_args):
    """
    基于 CIDEr 的奖励计算函数（兼容中英文）
    ref_texts: 参考文本列表（长度 N）
    all_gen_texts: 模型生成文本列表（长度 N）
    data_args: 含 language 属性 ("zh" / 其他)
    """
    all_gen_texts = utils.strip_qwen_thinking_batch(all_gen_texts)

    # Step 1️⃣ 初始化 CIDEr 评估器
    cider_scorer = Cider()

    rewards = []
    log_path = os.getenv("CIDEr_LOG_PATH", "cider_log.txt")

    for ref, gen in zip(ref_texts, all_gen_texts):
        # Step 2️⃣ 构造 pycocoevalcap 接口格式
        # CIDEr 期望的输入是 {id: [sentence]} 格式

        if data_args.language == "zh":
            # Step 4️⃣ 多语种处理
            # CIDEr 通常是英文分词为主，如果是中文，可以做字符级别间隔
            # 若 data_args.language == "zh"，我们在计算前用空格分开汉字（CIDEr依赖空格分词）
            def zh_tokenize(s):
                return " ".join(list(s.replace(" ", "")))
            gts = {0: [zh_tokenize(ref)]}
            res = {0: [zh_tokenize(gen)]}
        else:
            gts = {0: [ref]}
            res = {0: [gen]}

        try:
            # Step 3️⃣ 计算 CIDEr 分数
            # cider_scorer.compute_score 返回 (score, per_sentence_scores)
            cider_score, _ = cider_scorer.compute_score(gts, res)
        except Exception as e:
            print(f"[WARN] CIDEr计算失败: {e}, 将此样本得分设为0")
            cider_score = 0.0

        rewards.append(cider_score)

        # Step 5️⃣ 写日志
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"------------- {current_time} CIDEr reward: {cider_score:.4f} -------------\n")
            f.write(f"reference text: {ref}\n")
            f.write(f"generate  text: {gen}\n")

    return rewards


class KeypointLoader:
    """Load and normalize raw skeleton the same way as SLT_SFT train_llava_news.

    Default: <name>.npy shaped (T, 133, 3).
    data_version == "CSL_Daily": pose_format/<stem>.pkl dict
    {keypoints, scores[, start, end]} (aligned with C2RL_KPT read_pose).
    """

    def __init__(self, keypoint_path, train_aug=False, data_version=None):
        if not keypoint_path:
            raise ValueError("--keypoint_path is required when --use_flex_visual_encoder True")
        self.path_kpt = keypoint_path
        self.data_version = data_version
        self.used_part = ["body", "hand21", "mouth_8", "face"]
        self.split = [9, 30, 51, 59, 77]
        self.norm_point = [3, 9, 30, 53, 76]
        self.norm_div = (256 - 1) / 2.0
        self.pose_idx = []
        for part in self.used_part:
            if part == "body":
                self.pose_idx += [0, 1, 2, 5, 6, 7, 8, 9, 10]
            elif part == "hand21":
                self.pose_idx += [i - 1 for i in range(92, 113)]
                self.pose_idx += [i - 1 for i in range(113, 134)]
            elif part == "mouth_8":
                self.pose_idx += [i - 1 for i in range(84, 92)]
            elif part == "face":
                self.pose_idx += [i - 1 for i in range(24, 41)]
                self.pose_idx += [53]
        if train_aug:
            self.data_aug = utils.Compose(
                [utils.TemporalRescale(0.2), utils.ToTensor()]
            )
        else:
            self.data_aug = utils.ToTensor()
        if self.data_version:
            print(
                f"[KeypointLoader] data_version={self.data_version}, "
                f"keypoint_path={self.path_kpt}"
            )

    def _pose_name(self, line):
        name = line.get("name", line["image"])
        for suffix in (".h5", ".pt", ".pth", ".npy", ".pkl"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        return name

    def _read_pose(self, line):
        """Return (T, 133, 3). CSL_Daily uses pkl dict; otherwise .npy."""
        name = self._pose_name(line)
        if self.data_version == "CSL_Daily":
            stem = name.split("/")[-1]
            pose_path = os.path.join(self.path_kpt, stem + ".pkl")
            with open(pose_path, "rb") as handle:
                pose = pickle.load(handle)
            keypoints = np.concatenate(pose["keypoints"], axis=0)  # (L, 133, 2)
            scores = np.concatenate(pose["scores"], axis=0)[..., None]  # (L, 133, 1)
            src_kpt_sample = np.concatenate(
                [keypoints, scores], axis=-1
            ).astype(np.float32)
            if "start" in pose and "end" in pose:
                start, end = int(pose["start"]), int(pose["end"])
                src_kpt_sample = src_kpt_sample[start:end]
            return src_kpt_sample

        pose_path = os.path.join(self.path_kpt, name + ".npy")
        return np.load(pose_path)  # (T, 133, 3)

    def simple_normalize(self, origin_input_data):
        conf = origin_input_data[:, :, 6]
        origin_input_data = origin_input_data / self.norm_div - 1
        input_data = origin_input_data[:, :, 0:2]
        if self.norm_point is not None:
            index = 0
            for part in self.used_part:
                if index == 0:
                    start, end = 0, self.split[0]
                else:
                    start, end = self.split[index - 1], self.split[index]
                if part == "body":
                    input_data[:, start:end] = (
                        input_data[:, start:end]
                        - input_data[0, self.norm_point[index] : self.norm_point[index] + 2]
                        .mean(0)[None, None]
                    )
                elif part == "hand21":
                    input_data[:, start:end] = (
                        input_data[:, start:end]
                        - input_data[:, self.norm_point[index]][:, None, :]
                    )
                    index += 1
                    start, end = self.split[index - 1], self.split[index]
                    input_data[:, start:end] = (
                        input_data[:, start:end]
                        - input_data[:, self.norm_point[index]][:, None, :]
                    )
                else:
                    input_data[:, start:end] = (
                        input_data[:, start:end]
                        - input_data[:, self.norm_point[index]][:, None, :]
                    )
                index += 1
        return torch.cat(
            [input_data, origin_input_data[:, :, 2:6], conf.unsqueeze(-1)], dim=-1
        )

    def load(self, line):
        src_kpt_sample = self._read_pose(line)
        conf = src_kpt_sample[:, self.pose_idx, 2]
        src_kpt_sample = src_kpt_sample[:, self.pose_idx, :2]
        total_motion = np.zeros(src_kpt_sample.shape[0:2] + (4,))
        total_motion[1:, :, 0:2] = src_kpt_sample[1:, :, 0:2] - src_kpt_sample[0:-1, :, 0:2]
        total_motion[0:-1, :, 2:4] = src_kpt_sample[:-1, :, 0:2] - src_kpt_sample[1:, :, 0:2]
        final = np.concatenate(
            [src_kpt_sample, total_motion, conf[:, :, None]], axis=-1
        )
        src_kpt_sample = self.data_aug(final)
        return self.simple_normalize(src_kpt_sample)

    def length(self, line):
        return int(self._read_pose(line).shape[0])


# def _build_user_instr(conversation_value: str) -> str:
#     """Match old prompt: '<image>\\n' + text (llava_style often omits the newline)."""
#     text = conversation_value
#     if text.startswith(DEFAULT_IMAGE_TOKEN):
#         text = text[len(DEFAULT_IMAGE_TOKEN) :].lstrip("\n")
#     return DEFAULT_IMAGE_TOKEN + "\n" + text


class CustomDataset(Dataset):
    def __init__(self, questions, tokenizer, data_args, model_version):
        # self.questions = questions[:64]  #  for debug
        self.questions = questions
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_length = 300
        self.model_version = model_version
        self.use_flex = bool(getattr(data_args, "use_flex_visual_encoder", False))
        # GRPO repeats each index num_generations times; aug must be deterministic per sample.
        self.kpt_loader = (
            KeypointLoader(
                data_args.keypoint_path,
                train_aug=False,
                data_version=getattr(data_args, "data_version", None),
            )
            if self.use_flex
            else None
        )
        self.dataset_name = conversation_lib.infer_dataset_from_paths(
            data_path_prefix=getattr(data_args, "data_path", None),
            image_feature_path=getattr(data_args, "image_feature_path", None),
            keypoint_path=getattr(data_args, "keypoint_path", None),
        )
        self.system_content = None
        if self.model_version in {"qwen", "qwen_rag", "qwen_rag_dep"}:
            self.system_content = conversation_lib.get_qwen_system_for_version(
                self.model_version,
                dataset_name=self.dataset_name,
                data_path_prefix=getattr(data_args, "data_path", None),
                image_feature_path=getattr(data_args, "image_feature_path", None),
                keypoint_path=getattr(data_args, "keypoint_path", None),
            )

    def __getitem__(self, index):
        line = self.questions[index]
        instr = line["conversations"][0]["value"]
        if self.model_version == "v1":
            conv = conv_templates[self.model_version].copy()
            conv.append_message(conv.roles[0], instr)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

        elif self.model_version in {"qwen", "qwen_rag", "qwen_rag_dep"}:
            messages = [
                {"role": "system", "content": self.system_content},
                {"role": "user", "content": instr},
            ]
            prompt = conversation_lib.apply_qwen_chat_template(
                self.tokenizer, messages, add_generation_prompt=True, enable_thinking=False
            )
        else:
            raise NotImplementedError("Only v1/qwen/qwen_rag/qwen_rag_dep are supported.")

        if self.use_flex:
            src_sample = self.kpt_loader.load(line)
        else:
            src_sample = utils.load_dataset_file(
                self.data_args.image_feature_path + "/" + line["image"]
            )["feature"]

        if len(src_sample) > self.max_length:
            # Same index is sampled num_generations times in GRPO; subsample must be stable.
            rng = random.Random(index)
            tmp = sorted(rng.sample(range(len(src_sample)), k=self.max_length))
            src_sample = torch.stack([src_sample[i, :] for i in tmp])

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        text_label = line["conversations"][1]["value"]
        text_token = self.tokenizer(text_label, return_tensors="pt")["input_ids"][0]

        inputs = {}
        inputs["prompt"] = prompt
        inputs["input_ids"] = input_ids
        inputs["src_sample"] = src_sample
        inputs["text_token"] = text_token
        inputs["text_label"] = text_label
        return inputs

    def __len__(self):
        return len(self.questions)


class CustomDataset_infer(Dataset):
    def __init__(self, questions, tokenizer, data_args, model_version):
        # self.questions = questions[:16]     #  for debug
        self.questions = questions
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_length = 300
        self.model_version = model_version
        self.use_flex = bool(getattr(data_args, "use_flex_visual_encoder", False))
        self.kpt_loader = (
            KeypointLoader(
                data_args.keypoint_path,
                train_aug=False,
                data_version=getattr(data_args, "data_version", None),
            )
            if self.use_flex
            else None
        )
        self.dataset_name = conversation_lib.infer_dataset_from_paths(
            data_path_prefix=getattr(data_args, "data_path", None),
            image_feature_path=getattr(data_args, "image_feature_path", None),
            keypoint_path=getattr(data_args, "keypoint_path", None),
        )
        self.system_content = None
        if self.model_version in {"qwen", "qwen_rag", "qwen_rag_dep"}:
            self.system_content = conversation_lib.get_qwen_system_for_version(
                self.model_version,
                dataset_name=self.dataset_name,
                data_path_prefix=getattr(data_args, "data_path", None),
                image_feature_path=getattr(data_args, "image_feature_path", None),
                keypoint_path=getattr(data_args, "keypoint_path", None),
            )

    def __getitem__(self, index):
        line = self.questions[index]
        instr = line["conversations"][0]["value"]
        if self.model_version == "v1":
            conv = conv_templates[self.model_version].copy()
            conv.append_message(conv.roles[0], instr)
            conv.append_message(conv.roles[1], None)
            # prompt = conv.get_prompt(add_generation_prompt=True)
            prompt = conv.get_prompt()

        elif self.model_version in {"qwen", "qwen_rag", "qwen_rag_dep"}:
            messages = [
                {"role": "system", "content": self.system_content},
                {"role": "user", "content": instr},
            ]
            prompt = conversation_lib.apply_qwen_chat_template(
                self.tokenizer, messages, add_generation_prompt=True, enable_thinking=False
            )
        else:
            raise NotImplementedError("Only v1/qwen/qwen_rag/qwen_rag_dep are supported.")

        if self.use_flex:
            src_sample = self.kpt_loader.load(line)
        else:
            src_sample = utils.load_dataset_file(
                self.data_args.image_feature_path + "/" + line["image"]
            )["feature"]

        if len(src_sample) > self.max_length:
            tmp = sorted(random.sample(range(len(src_sample)), k=self.max_length))
            src_sample = torch.stack([src_sample[i, :] for i in tmp])

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        text_label = line["conversations"][1]["value"]
        text_token = self.tokenizer(text_label, return_tensors="pt")["input_ids"][0]
        return input_ids, src_sample, text_token

    def __len__(self):
        return len(self.questions)

    def collate_fn(self, batch):

        input_ids, image_tensors, label_text_tokens = zip(*batch)

        src_batch = [img_sample for img_sample in image_tensors]

        image_tensors, image_padding_mask, batch_max_length = utils.collate_slt_visual(
            src_batch,
            self.tokenizer.pad_token_id,
            use_flex_visual_encoder=self.use_flex,
        )

        # ========= 左 padding input_ids，并生成 attention_mask =========
        # tokenizer_image_token 可能返回 [1, L] 或 [L]，这里统一成 [L]
        input_ids_list = [x.squeeze(0) if x.dim() == 2 else x for x in input_ids]
        bs = len(input_ids_list)
        max_len = max(x.numel() for x in input_ids_list)
        pad_id = self.tokenizer.pad_token_id

        input_ids = torch.full((bs, max_len), fill_value=pad_id, dtype=input_ids_list[0].dtype)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)

        for i, ids in enumerate(input_ids_list):
            length = ids.numel()
            input_ids[i, -length:] = ids          # left pad：把序列贴到最右侧
            attention_mask[i, -length:] = 1

        # input_ids = torch.stack(input_ids, dim=0)
        label_text_tokens_batch = [text_token for text_token in label_text_tokens]
        label_text_tokens = pad_sequence(label_text_tokens_batch, batch_first=True, padding_value=self.tokenizer.pad_token_id)

        return (
            input_ids,
            attention_mask,
            image_tensors,
            label_text_tokens,
            image_padding_mask,
        )


# DataLoader
class LengthGroupedDistributedBatchSampler(torch.utils.data.Sampler):
    """Build equal-size distributed batches from nearby temporal lengths."""

    def __init__(self, questions, data_args, batch_size):
        self.batch_size = batch_size
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )

        use_flex = bool(getattr(data_args, "use_flex_visual_encoder", False))
        kpt_loader = (
            KeypointLoader(
                data_args.keypoint_path,
                train_aug=False,
                data_version=getattr(data_args, "data_version", None),
            ) if use_flex else None
        )
        lengths = []
        for question in questions:
            if use_flex:
                lengths.append(kpt_loader.length(question))
            else:
                feature_path = os.path.join(
                    data_args.image_feature_path, question["image"]
                )
                feature = utils.load_dataset_file(feature_path)["feature"]
                lengths.append(feature.shape[0])

        order = sorted(range(len(questions)), key=lambda index: lengths[index])
        global_batch_size = self.batch_size * self.world_size
        total_size = (
            (len(order) + global_batch_size - 1)
            // global_batch_size
            * global_batch_size
        )
        if order:
            order += [order[-1]] * (total_size - len(order))

        self.batches = []
        for start in range(0, total_size, global_batch_size):
            global_batch = order[start : start + global_batch_size]
            self.batches.append(
                global_batch[
                    self.rank * self.batch_size : (self.rank + 1) * self.batch_size
                ]
            )

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def create_data_loader(
    questions,
    tokenizer,
    data_args,
    model_version,
    mode,
):
    # assert batch_size == 1, "batch_size must be 1"   No! zhi sovle the problem.
    if mode == "debug":
        questions = questions[:16]
    dataset = CustomDataset(questions, tokenizer, data_args, model_version)

    return dataset


# DataLoader
def create_data_loader_infer(
    questions,
    tokenizer,
    data_args,
    model_version,
):
    from torch.utils.data import DataLoader
    # Group nearby temporal lengths before padding so large inference batches
    # do not mix very short and very long videos.
    infer_dataset = CustomDataset_infer(questions, tokenizer, data_args, model_version)
    infer_batch_sampler = LengthGroupedDistributedBatchSampler(
        questions, data_args, data_args.infer_batch_size
    )
    infer_dataloader = DataLoader(
        infer_dataset,
        num_workers=data_args.infer_num_workers,
        collate_fn=infer_dataset.collate_fn,
        batch_sampler=infer_batch_sampler,
        pin_memory=True,
    )

    return infer_dataloader



def evaluate(dev_dataloader, model, tokenizer, data_args, training_args):
    from tqdm import tqdm
    model.module.eval()
    # This flag confines visual unpadding/left padding to batched inference.
    model.module.config.slt_batch_inference = True
    model.module.config.tokenizer_padding_side = "left"
    tgt_pres, tgt_refs = [], []

    for (
        input_ids,
        attention_mask,
        image_tensor,
        text_token,
        image_mask,
    ) in tqdm(dev_dataloader):
        with torch.inference_mode():
            output = model.module.generate(
                input_ids.to(training_args.local_rank),
                attention_mask=attention_mask.to(training_args.local_rank),  # <-- 关键：配合左 padding
                img_mask=image_mask.to(training_args.local_rank),
                images=utils.move_images_to_device(image_tensor, training_args.local_rank),
                do_sample=False,  # False for machine translation
                # temperature=0,
                # temperature: The lower the value, the more conservative the generation
                num_beams=training_args.beam_size,
                max_new_tokens=80,      #  Qwen 使用 120
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        # torch.save(image_mask, "image_mask.pth")
        text_token = text_token.cuda(training_args.local_rank)  # TODO:
        for i in range(len(output)):
            tgt_pres.append(output[i, :])
            tgt_refs.append(text_token[i, :])

    pad_tensor = (torch.ones(200 - len(tgt_pres[0])).cuda(training_args.local_rank) * tokenizer.pad_token_id)
    tgt_pres[0] = torch.cat((tgt_pres[0], pad_tensor.long()), dim=0)
    tgt_pres = pad_sequence(tgt_pres, batch_first=True, padding_value=tokenizer.pad_token_id)

    pad_tensor = (torch.ones(200 - len(tgt_refs[0])).cuda(training_args.local_rank)* tokenizer.pad_token_id)
    tgt_refs[0] = torch.cat((tgt_refs[0], pad_tensor.long()), dim=0)
    tgt_refs = pad_sequence(tgt_refs, batch_first=True, padding_value=tokenizer.pad_token_id)

    torch.distributed.barrier()
    tgt_pres = utils.concat_all_gather(tgt_pres).cuda(training_args.local_rank)
    tgt_refs = utils.concat_all_gather(tgt_refs).cuda(training_args.local_rank)

    metrics_dict = {}
    metrics_dict_uni_sign = {}
    
    tgt_pres = tokenizer.batch_decode(tgt_pres, skip_special_tokens=True)
    tgt_refs = tokenizer.batch_decode(tgt_refs, skip_special_tokens=True)
    tgt_pres = utils.strip_qwen_thinking_batch(tgt_pres)

    if data_args.language == "de":
        for di, d in enumerate(tgt_pres):
            if len(d) > 2 and d[-1] == "." and d[-2] != " ":
                d = d[:-1] + " ."
                tgt_pres[di] = d
        for di, d in enumerate(tgt_refs):
            if len(d) > 2 and d[-1] == "." and d[-2] != " ":
                d = d[:-1] + " ."
                tgt_refs[di] = d

    # import random
    # if data_args.language == "zh":
    #     """
    #     # C2RL处理的CSL可能有问题或者VAP/Uni-Sign之类的工作在语句上做了一些操作。
    #     tgt_pres = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in tgt_pres]
    #     tgt_refs = [' '.join(list(r.replace("，", ',').replace("？","?").replace(" ",''))) for r in tgt_refs]
    #     # 相比之下, 我们的B1 和 Rouge分数很低, 懒得耽误时间去找原因(没有意义) 所以模拟他们的trick 随机添加个"。" 平滑一下分数
    #     """
    #     new_tgt_pres = []
    #     new_tgt_refs = []
    #     for pre, ref in zip(tgt_pres, tgt_refs):
    #         if random.random() > 0.5:
    #             pre += "。"
    #             ref += "。"
    #         new_tgt_pres.append(pre)
    #         new_tgt_refs.append(ref)

    #     tgt_pres = new_tgt_pres
    #     tgt_refs = new_tgt_refs


    if training_args.local_rank == 0:
        if data_args.language == "zh":
            # 保留原始句子
            tgt_pres_raw = tgt_pres.copy()
            tgt_refs_raw = tgt_refs.copy()
            tgt_pres = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in tgt_pres]
            # tgt_refs = [' '.join(list(r.replace("，", ',').replace("？","?").replace(" ",''))) for r in tgt_refs]
            tgt_refs = [' '.join(list(r.replace(" ",''))) for r in tgt_refs]

        """
        TODO: 这里为了赶会议比较着急，短时间内没办法分析为什么两个计算指标的方式帧对不同的数据集指标有差异！赶完会议赶紧找原因！
        """
        # Uni-Sign 计算方法
        bleu_score, rouge = translation_performance(tgt_refs, tgt_pres)
        print(f"Uni-Sign BLEU:{bleu_score}, ROUGE:{rouge}")
        metrics_dict_uni_sign["Bleu_1"] = bleu_score["bleu1"]
        metrics_dict_uni_sign["Bleu_2"] = bleu_score["bleu2"]
        metrics_dict_uni_sign["Bleu_3"] = bleu_score["bleu3"]
        metrics_dict_uni_sign["Bleu_4"] = bleu_score["bleu4"]
        metrics_dict_uni_sign["ROUGE_L"] = rouge

        if data_args.language == "zh":
            # 恢复原句 打印出来的还是安装正常文本的形式
            tgt_pres = tgt_pres_raw
            tgt_refs = tgt_refs_raw

        bleu_score = utils.bleu(
            hypotheses=tgt_pres,
            references=tgt_refs,
            level="char" if data_args.language == "zh" else "word",
        )
        rouge = utils.rouge(
            hypotheses=tgt_pres,
            references=tgt_refs,
            level="char" if data_args.language == "zh" else "word",
        )

        metrics_dict["Bleu_1"] = bleu_score["bleu1"]
        metrics_dict["Bleu_2"] = bleu_score["bleu2"]
        metrics_dict["Bleu_3"] = bleu_score["bleu3"]
        metrics_dict["Bleu_4"] = bleu_score["bleu4"]
        metrics_dict["ROUGE_L"] = rouge
        
        with open(training_args.output_dir + "/tmp_pres.txt", "w") as f:
            # for i in range(len(tgt_pres)):
            #     f.write(tgt_pres[i] + "\n")
            for i in range(len(tgt_pres)):
                # 为了避免那些生成文本为空或者末尾有很多 \n\n\n 的情况
                if tgt_pres[i] is None:
                    f.write("None" + "\n")
                elif "\n" in tgt_pres[i]:
                    f.write(tgt_pres[i].replace('\n', '') + "\n")
                else:
                    f.write(tgt_pres[i] + "\n")

        with open(training_args.output_dir + "/tmp_refs.txt", "w") as f:
            for i in range(len(tgt_refs)):
                f.write(tgt_refs[i] + "\n")

    return metrics_dict, metrics_dict_uni_sign



def main(script_args, training_args, model_args, data_args):
    
    if training_args.bf16:
        training_args.torch_dtype, torch_dtype = torch.bfloat16, "bfloat16"
    elif training_args.fp16:
        training_args.torch_dtype, torch_dtype = torch.float16, "float16"
    else:
        training_args.torch_dtype, torch_dtype = torch.float32, "float32"
    
    if training_args.local_rank == 0:
        print()
        print(f"Taining torch type is : {training_args.torch_dtype}")
        print()
    if model_args.load_ve_from_non_lora:
        # PreinNews / SFT fusion dumps: features often live under sft_model/features/features
        feat_root = os.path.join(model_args.sft_model, "features")
        nested_feat = os.path.join(feat_root, "features")
        data_args.image_feature_path = nested_feat if os.path.isdir(nested_feat) else feat_root
        model_args.pretrained_ve = os.path.join(data_args.slt_pre_train, "non_lora_trainables.bin")
    else:
        data_args.image_feature_path = data_args.slt_pre_train + "/features"
        model_args.pretrained_ve = data_args.slt_pre_train + "/best_model.pth"

    data_args.use_flex_visual_encoder = bool(model_args.use_flex_visual_encoder)
    data_args.freeze_slt_vision = bool(model_args.freeze_slt_vision)
    if data_args.use_flex_visual_encoder and not data_args.keypoint_path:
        raise ValueError(
            "--keypoint_path is required when --use_flex_visual_encoder True "
            "(raw skeleton .npy root, e.g. data/CSL-Daily/pose/)."
        )

    if training_args.local_rank == 0:
        print(f"load_ve_from_non_lora={model_args.load_ve_from_non_lora}")
        print(f"use_flex_visual_encoder={model_args.use_flex_visual_encoder}")
        print(f"freeze_slt_vision={model_args.freeze_slt_vision}")
        print(f"freeze_mm_mlp_adapter={training_args.freeze_mm_mlp_adapter}")
        print(f"keypoint_path={data_args.keypoint_path}")
        print(f"data_version={getattr(data_args, 'data_version', None)}")
        print(f"image_feature_path={data_args.image_feature_path}")
        print(f"pretrained_ve={model_args.pretrained_ve}")

    # model init define
    model_init_kwargs = {}
    # model_init_kwargs["attn_implementation"] = "eager"  # 直接使用普通注意力
    # model_init_kwargs["attn_implementation"] = "sdpa"  #
    # SDPA（Scaled Dot-Product Attention）是 PyTorch 原生实现的高效 attention，
    # 在 CUDA ≥ 11.6 且 PyTorch ≥ 2.0 上性能不错，也兼容 Turing/V100。
    # RuntimeError: FlashAttention only supports Ampere GPUs or newer.
    # model_init_kwargs["attn_implementation"] = "flash_attention_2"  #
    model_init_kwargs["attn_implementation"] = model_args.attn_implementation  #
    model_init_kwargs["torch_dtype"] = torch_dtype
    model_init_kwargs["use_cache"] = False
    model_init_kwargs["device_map"] = "cuda"

    # Load the VLM module
    if "qwen" in model_args.model_name_or_path.lower():
        model_init_kwargs["trust_remote_code"] = True
        model = LlavaQwen3ForCausalLM.from_pretrained(model_args.model_name_or_path, **model_init_kwargs)

    else:
        model = LlavaLlamaForCausalLM.from_pretrained(model_args.model_name_or_path, **model_init_kwargs)

    if model_args.use_peft:
        lora_modules = model_args.lora_modules.split(",")  #
        if training_args.local_rank == 0:
            print("Target Modules of LoRA is:", lora_modules)

        lora_config = LoraConfig(
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            target_modules=lora_modules,
            lora_dropout=model_args.lora_dropout,  # 0.3
            bias="none",
            task_type=model_args.lora_task_type,
        )

        model = get_peft_model(model, lora_config)
        if training_args.local_rank == 0:
            model.print_trainable_parameters()

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,  #
        trust_remote_code=True,
    )

    if model_args.version == "v1":
        tokenizer.pad_token = tokenizer.unk_token
        if model_args.version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]
    elif model_args.version in {"qwen", "qwen_rag", "qwen_rag_dep"}:
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        conversation_lib.apply_qwen_variant_system(
            model_args.version,
            data_path_prefix=data_args.data_path,
            image_feature_path=getattr(data_args, "image_feature_path", None),
            keypoint_path=getattr(data_args, "keypoint_path", None),
        )
        conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
    else:
        raise ValueError(f"Unsupported model version: {model_args.version} Please choose from ['v0', 'v1', 'qwen', 'qwen_rag', 'qwen_rag_dep'].")

    # NOTE: SLT 训练不依赖 CLIP vision tower（--vision_tower 已移除），
    # 视觉模块（slt_vision/mm_projector/分词器视觉 token）必须无条件初始化。
    if True:
        model.get_model().initialize_vision_modules(model_args=model_args, fsdp=training_args.fsdp)
        model.config.use_flex_visual_encoder = model_args.use_flex_visual_encoder
        if training_args.local_rank == 0:
            ve_type = (
                "Visual_Encoder_flex"
                if model_args.use_flex_visual_encoder
                else "Visual_Encoder"
            )
            print(f"[INFO] SLT visual encoder: {ve_type}")
        vision_tower = model.get_vision_tower()
        if vision_tower is not None:
            vision_tower.to(dtype=training_args.torch_dtype, device="cpu")

        # model.get_model().mm_projector.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)
        model.get_model().mm_projector.to(dtype=training_args.torch_dtype, device=training_args.device)
        if vision_tower is not None:
            data_args.image_processor = vision_tower.image_processor

        model.config.image_aspect_ratio = data_args.image_aspect_ratio
        model.config.tokenizer_padding_side = tokenizer.padding_side
        model.config.tokenizer_model_max_length = tokenizer.model_max_length

        model.config.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
        if model_args.tune_mm_mlp_adapter:  # model_args.tune_mm_mlp_adapter = False
            model.requires_grad_(False)
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = True

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
        if training_args.freeze_mm_mlp_adapter:  # skip
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False

        model.config.freeze_slt_vision = model_args.freeze_slt_vision
        if model_args.freeze_slt_vision:
            for p in model.get_model().slt_vision.parameters():
                p.requires_grad = False
            # Keep CoSign BatchNorm stats fixed (train() would still update running_mean/var).
            model.get_model().slt_vision.eval()
            if training_args.local_rank == 0:
                print("[INFO] slt_vision (visual encoder) FROZEN by --freeze_slt_vision")

        model.config.mm_use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
        model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    state_dict = torch.load(model_args.sft_model + "/non_lora_trainables.bin", map_location="cpu")
    ret = model.load_state_dict(state_dict, strict=False)
    if training_args.local_rank == 0:
        print("Missing keys: \n", ret.missing_keys)
        print("Unexpected keys: \n", ret.unexpected_keys)

    # import json
    # # 如果太长不好check, 用 json 保存一下
    # with open("../../Missing keys.json", "w") as f:
    #     json.dump(ret.missing_keys, f)

    # with open("../../Unexperted keys.json", "w") as f:
    #     json.dump(ret.unexpected_keys, f)

    for name, param in model.named_parameters():
        # Default GRPO: only update LLM LoRA.
        if "lora" not in name.lower():
            param.requires_grad = False

    # Optionally unfreeze visual encoder / mm_projector (same flags as SLT_SFT).
    if not model_args.freeze_slt_vision:
        for p in model.get_model().slt_vision.parameters():
            p.requires_grad = True
        if training_args.local_rank == 0:
            print("[INFO] slt_vision trainable (--freeze_slt_vision False)")
    if not training_args.freeze_mm_mlp_adapter:
        for p in model.get_model().mm_projector.parameters():
            p.requires_grad = True
        if training_args.local_rank == 0:
            print("[INFO] mm_projector trainable (--freeze_mm_mlp_adapter False)")

    # NOTE: show the params with-grad.
    param_with_grad = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            param_with_grad.append(name)

    reward_funcs = [bleu_rewards, rouge_rewards]
    # reward_funcs = [bleu_rewards, rouge_rewards, cider_rewards]
    # Experiment root stays as CLI --output_dir; step ckpts go under output_dir/checkpoint/.
    run_output_dir = training_args.output_dir
    checkpoint_root = os.path.join(run_output_dir, "checkpoint")
    if training_args.local_rank == 0:
        os.makedirs(run_output_dir, exist_ok=True)
        utils.save_json_data(run_output_dir + "/param_with_grad.json", param_with_grad)
        print("reward_funcs:", reward_funcs)
        print(f"run_output_dir={run_output_dir}")
        print(f"checkpoint_root={checkpoint_root}")

    # infer_data_path = data_args.data_path + "/llava_style.test"
    train_questions = utils.load_dataset_file(data_args.data_path + ".train")
    dev_questions_for_log = []
    test_questions_for_log = []
    if os.path.exists(data_args.data_path + ".dev"):
        dev_questions_for_log = utils.load_dataset_file(data_args.data_path + ".dev")
    if os.path.exists(data_args.data_path + ".test"):
        test_questions_for_log = utils.load_dataset_file(data_args.data_path + ".test")
    infer_sample_for_log = (
        test_questions_for_log[0]
        if test_questions_for_log
        else (dev_questions_for_log[0] if dev_questions_for_log else train_questions[0])
    )
    if training_args.local_rank == 0 and len(train_questions) > 0:
        lora_modules_log = (
            model_args.lora_modules.split(",") if model_args.use_peft else None
        )
        conversation_lib.log_training_dialog_template(
            model_version=model_args.version,
            train_sample=train_questions[0],
            infer_sample=infer_sample_for_log,
            data_args=data_args,
            tokenizer=tokenizer,
            torch_dtype=training_args.torch_dtype,
            lora_modules=lora_modules_log,
            num_train=len(train_questions),
            num_dev=len(dev_questions_for_log) if dev_questions_for_log else None,
            num_test=len(test_questions_for_log) if test_questions_for_log else None,
        )

    train_dataset = create_data_loader(
        train_questions,
        tokenizer,
        data_args,
        model_args.version,
        mode=training_args.mode,
    )

    train_mode = ["train", "debug"]
    if training_args.mode in train_mode:
        # Select trainer class based on vlm_trainer argument
        trainer_cls = VLMGRPOTrainer
        if training_args.local_rank == 0:
            print("using trainer:", trainer_cls.__name__)
            os.makedirs(checkpoint_root, exist_ok=True)
        # HF Trainer writes step folders as {output_dir}/checkpoint-{step};
        # point output_dir at checkpoint_root => output_dir/checkpoint/checkpoint-{step}.
        training_args.output_dir = checkpoint_root
        initialize_tokenizer(model_args.model_name_or_path)
        # Initialize the GRPO trainer
        trainer = trainer_cls(
            model=model,
            reward_funcs=reward_funcs,
            args=training_args,
            data_args=data_args,
            train_dataset=train_dataset,
            # eval_dataset=(splits.get("validation") if training_args.eval_strategy != "no" else None),
            # eval_dataset=test_dataset,
            # evaluation_strategy = "steps",
            # eval_steps = 4 , # 每 4 步评估一次
            tokenizer=tokenizer,
        )

        # Train and push the model to the Hub
        if list(pathlib.Path(checkpoint_root).glob("checkpoint-*")):
            # 继续训练，如果走这里会出现立马停止的现象, 导致我以为我组好的代码一运行就有错误!!
            trainer.train(resume_from_checkpoint=True)
        else:
            trainer.train()

        # trainer.evaluate()
        # Final adapter at experiment root; step ckpts remain under checkpoint_root.
        trainer.save_model(run_output_dir)
        if training_args.push_to_hub:
            trainer.push_to_hub()

    infer_mode = ["test"]
    if training_args.mode in infer_mode:
        """
        推理使用 ddp 多卡

        这里有个bug : 
                为什么training的时候模型前面部分默认是float32的, 但是到推理部分自动变成了float16,然后报错。
                但是单独运行推理又可以????  通过调试发现就是经过了 VLMGRPOTrainer 1d cnn的权重类型开始变成 torch.float16
        SOLUTION:
                重新加载一遍模型
        """
        from collections import OrderedDict
        from safetensors import safe_open

        def load_lora_checkpoint(ddp_model, lora_weight_path):
            lora_state_dict = OrderedDict()
            with safe_open(lora_weight_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    value = f.get_tensor(key)
                    if key.endswith("lora_A.weight") or key.endswith("lora_B.weight"):
                        key = key.replace(".lora_A.weight", ".lora_A.default.weight")
                        key = key.replace(".lora_B.weight", ".lora_B.default.weight")
                    lora_state_dict[key] = value
            ddp_model.module.load_state_dict(lora_state_dict, strict=False)

        utils.set_seed_llm(42)
        # Prefer new layout: output_dir/checkpoint/checkpoint-{step}/
        # Fallback: legacy output_dir/checkpoint-{step}/
        ckpt_search_roots = [
            pathlib.Path(checkpoint_root),
            pathlib.Path(run_output_dir),
        ]
        step_to_ckpt_dir = {}
        used_ckpt_root = None
        for search_root in ckpt_search_roots:
            if not search_root.is_dir():
                continue
            found = {}
            for ckpt_dir in search_root.glob("checkpoint-*"):
                if not ckpt_dir.is_dir():
                    continue
                try:
                    step = int(ckpt_dir.name.split("-", 1)[1])
                except (IndexError, ValueError):
                    continue
                lora_weight_path = ckpt_dir / "adapter_model.safetensors"
                if lora_weight_path.is_file():
                    found[step] = ckpt_dir
            if found:
                step_to_ckpt_dir = found
                used_ckpt_root = search_root
                break
        ckpt_steps = sorted(step_to_ckpt_dir)
        if not ckpt_steps:
            raise FileNotFoundError(
                f"No LoRA checkpoints found under {checkpoint_root}/checkpoint-* "
                f"(or legacy {run_output_dir}/checkpoint-*)"
            )
        if training_args.local_rank == 0:
            print(
                f"[INFO] Loading checkpoints from {used_ckpt_root} "
                f"({len(ckpt_steps)} steps={ckpt_steps[0]}..{ckpt_steps[-1]}): {ckpt_steps}"
            )

        # Keep eval artifacts (tmp_pres / result_bleu) under experiment root.
        training_args.output_dir = run_output_dir

        dev_questions = utils.load_dataset_file(data_args.data_path + ".dev")
        test_questions = utils.load_dataset_file(data_args.data_path + ".test")
        dev_loader = create_data_loader_infer(dev_questions, tokenizer, data_args, model_args.version)
        test_loader = create_data_loader_infer(test_questions, tokenizer, data_args, model_args.version)
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model.cuda(training_args.local_rank))
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[training_args.local_rank],
            output_device=training_args.local_rank,
            find_unused_parameters=True,
        )

        bleu_save_path = os.path.join(run_output_dir, "result_bleu.txt")
        best_step, best_bleu4 = -1, -1.0
        for step in ckpt_steps:
            lora_weight_path = step_to_ckpt_dir[step] / "adapter_model.safetensors"
            load_lora_checkpoint(model, str(lora_weight_path))
            _, metrics_dict_uni_sign = evaluate(dev_loader, model, tokenizer, data_args, training_args)
            if training_args.local_rank == 0:
                print(f"dev_result_{step}:")
                print("Uni-Sign:" + str(metrics_dict_uni_sign))
                with open(bleu_save_path, "a") as f:
                    f.write(f"dev_result_{step}" + "\n")
                    f.write(str(metrics_dict_uni_sign) + "\n")
                    f.write("\n")
                cur_bleu4 = metrics_dict_uni_sign["Bleu_4"]
                if cur_bleu4 > best_bleu4:
                    best_bleu4 = cur_bleu4
                    best_step = step

        best_step_tensor = torch.tensor([best_step], device=f"cuda:{training_args.local_rank}")
        torch.distributed.broadcast(best_step_tensor, src=0)
        best_step = int(best_step_tensor.item())

        load_lora_checkpoint(model, str(step_to_ckpt_dir[best_step] / "adapter_model.safetensors"))
        _, test_metrics_uni_sign = evaluate(test_loader, model, tokenizer, data_args, training_args)
        if training_args.local_rank == 0:
            print(f"best_dev_step={best_step}, best_dev_bleu4={best_bleu4}")
            print("test_result (best-on-dev):")
            print("Uni-Sign:" + str(test_metrics_uni_sign))
            with open(bleu_save_path, "a") as f:
                f.write(f"best_dev_checkpoint_{best_step}" + "\n")
                f.write(f"best_dev_bleu4={best_bleu4}" + "\n")
                f.write("test_result" + "\n")
                f.write(str(test_metrics_uni_sign) + "\n")
                f.write("\n")


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, GRPOModelConfig, DataArguments))
    script_args, training_args, model_args, data_args = parser.parse_args_and_config()
    torch.cuda.set_device(training_args.local_rank)

    if training_args.local_rank == 0 and training_args.mode in ["train", "debug"]:
        import shutil  # for debug, deleted in the future!

        if os.path.exists(training_args.output_dir):
            shutil.rmtree(training_args.output_dir)
    
    main(script_args, training_args, model_args, data_args)