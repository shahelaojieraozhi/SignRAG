"""
CSL_News 手语翻译预训练 *第二阶段* (SFT) 入口。

设计原则 (与 train_llava_agent.py / train_llava_rda.py 完全同构):
    * 不修改 train_llava.py / conversation.py 等 baseline 文件, 只通过 monkey-patch 注入
      CSL_News 专属的数据管线, 复用 train_llava.main() 的模型 / LoRA / 优化器 / 保存 / 评测框架。
    * 视觉侧: use_flex_visual_encoder=True, 用 Visual_Encoder_flex 对 *原始骨骼点* 在线编码成手语特征。
    * 数据侧: 关键点从 config['data']['keypoint_path'] 在线读取 (根据样本的 name 字段)。
      默认 CSL_News: pose_npy/<name>.npy, 形状 (T, 133, 3)。
      config['data']['version']=='CSL_Daily' 时: pose_format/<stem>.pkl 字典
      {keypoints, scores[, start, end]}, 与 C2RL_KPT S2T_Dataset_Kpt.read_pose 一致。
      未设 version 时行为不变, 不影响其它训练过程。
    * 训练数据下采样: --data_ratio 超参 (默认 0.25, 即用 1/4 训练数据) 只对 train split 生效,
      dev / test 始终用全量以保证评测可比。下采样是确定性的 (由 --data_ratio_seed 控制)。

monkey-patch 三处:
    - make_supervised_data_module : train/dev 用 NewsKeypointDataset (在线关键点) + NewsDataCollator。
    - create_data_loader          : test/eval 用 NewsCustomDataset (在线关键点)。
    - evaluate                    : 用 flex 版评测回路 (images 以 dict 形式喂给 Visual_Encoder_flex)。
"""

from __future__ import annotations

import copy
import os
import pickle
import random
import shutil
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import transformers
import wandb
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm

import train_llava
import utils
from llava import conversation as conversation_lib
from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from llava.mm_utils import tokenizer_image_token

# import debugpy

# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 10086))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as _:
#     pass

# ---------------------------------------------------------------------------
# 关键点 (骨骼点) 在线读取 / 归一化 —— 逻辑与 train_llava_flex.py 保持一致
# ---------------------------------------------------------------------------
def _pose_idx_for(used_part: Sequence[str]):
    """依据 used_part 取出 body:9 + hand21*2 + mouth_8 + face:18 = 77 个骨骼点下标。"""
    pose_idx = []
    for part in used_part:
        if part == "body":
            pose_idx += [0, 1, 2, 5, 6, 7, 8, 9, 10]
        elif part == "hand21":
            pose_idx += [i - 1 for i in range(92, 113)]  # 取左不取右
            pose_idx += [i - 1 for i in range(113, 134)]
        elif part == "mouth_8":
            pose_idx += [i - 1 for i in range(84, 92)]
        elif part == "face":
            pose_idx += [i - 1 for i in range(24, 41)]
            pose_idx += [53]
    return pose_idx


class _KeypointMixin:
    """封装骨骼点加载 + 归一化, 供 train/dev 与 test 数据集共用。"""

    def _init_keypoint(self, config, train_aug: bool):
        self.max_length = config["data"]["max_length"]
        self.path_kpt = config["data"]["keypoint_path"]
        # CSL_Daily: pose_format/*.pkl dict {keypoints, scores}; default: *.npy (T,133,3)
        self.version = config["data"].get("version", None)
        self.data_type = config["data"]["feeder_args"]["datatype"]
        self.split = config["data"]["feeder_args"]["split"]
        self.norm_point = config["data"]["feeder_args"]["norm_point"]
        self.used_part = config["data"]["feeder_args"]["used_part"]
        self.norm_div = (256 - 1) / 2
        self.pose_idx = _pose_idx_for(self.used_part) if self.data_type == "skeleton" else []
        if self.norm_point is None:
            print("no centeralization")
        if self.version:
            print(f"[NewsKeypoint] data version={self.version}, keypoint_path={self.path_kpt}")
        transforms = [utils.TemporalRescale(0.2), utils.ToTensor()] if train_aug else [utils.ToTensor()]
        self.data_aug = utils.Compose(transforms)

    def _normalize(self, video):
        if self.data_type == "skeleton":
            input_data = self.data_aug(video)
            input_data = self._simple_normalize(input_data)
            return input_data
        return self.data_aug(video)

    def _simple_normalize(self, origin_input_data):
        # 只对原始 (x,y) 做归一化, motion 和 conf 保持不变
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
                        - input_data[0, self.norm_point[index]:self.norm_point[index] + 2].mean(0)[None, None]
                    )
                elif part == "hand21":
                    input_data[:, start:end] = (
                        input_data[:, start:end] - input_data[:, self.norm_point[index]][:, None, :]
                    )
                    index += 1
                    start, end = self.split[index - 1], self.split[index]
                    input_data[:, start:end] = (
                        input_data[:, start:end] - input_data[:, self.norm_point[index]][:, None, :]
                    )
                else:
                    input_data[:, start:end] = (
                        input_data[:, start:end] - input_data[:, self.norm_point[index]][:, None, :]
                    )
                index += 1
        return torch.cat([input_data, origin_input_data[:, :, 2:6], conf.unsqueeze(-1)], dim=-1)

    def _read_pose(self, name: str) -> np.ndarray:
        """读出 (T, 133, 3)。CSL_Daily 为 pkl 字典; 其它数据集保持 .npy。"""
        if self.version == "CSL_Daily":
            stem = name.split("/")[-1]
            pose_path = os.path.join(self.path_kpt, stem + ".pkl")
            with open(pose_path, "rb") as handle:
                pose = pickle.load(handle)
            keypoints = np.concatenate(pose["keypoints"], axis=0)  # (L, 133, 2)
            scores = np.concatenate(pose["scores"], axis=0)[..., None]  # (L, 133, 1)
            src_kpt_sample = np.concatenate([keypoints, scores], axis=-1).astype(np.float32)
            if "start" in pose and "end" in pose:
                start, end = int(pose["start"]), int(pose["end"])
                src_kpt_sample = src_kpt_sample[start:end]
            return src_kpt_sample

        pose_path = os.path.join(self.path_kpt, name + ".npy")
        return np.load(pose_path)  # (T, 133, 3)

    def _load_src_sample(self, name: str):
        """读取骨骼点 -> 归一化后的 [T, N, 7] (7 = 2 xy + 4 motion + 1 conf)。"""
        src_kpt_sample = self._read_pose(name)
        conf = src_kpt_sample[:, self.pose_idx, 2]
        src_kpt_sample = src_kpt_sample[:, self.pose_idx, :2]
        total_motion = np.zeros(src_kpt_sample.shape[0:2] + (4,))
        total_motion[1:, :, 0:2] = src_kpt_sample[1:, :, 0:2] - src_kpt_sample[0:-1, :, 0:2]
        total_motion[0:-1, :, 2:4] = src_kpt_sample[:-1, :, 0:2] - src_kpt_sample[1:, :, 0:2]
        final = np.concatenate([src_kpt_sample, total_motion, conf[:, :, None]], axis=-1)
        return self._normalize(final)  # [T, N, 7]


# ---------------------------------------------------------------------------
# train / dev 数据集 (在线关键点 + 1/4 下采样)
# ---------------------------------------------------------------------------
class NewsKeypointDataset(_KeypointMixin, Dataset):
    """CSL_News 训练/验证数据集: 在线读取骨骼点, 训练集按 data_ratio 确定性下采样。"""

    def __init__(
        self,
        data_path: str,
        tokenizer: transformers.PreTrainedTokenizer,
        data_args,
        config: Dict,
        mode: str,
        training_args,
        data_ratio: float = 1.0,
        data_ratio_seed: int = 42,
    ):
        super().__init__()
        self.list_data_dict = utils.load_dataset_file(data_path)

        if getattr(training_args, "debug_mode", False):
            self.list_data_dict = self.list_data_dict[:128]
        elif mode == "train" and 0.0 < data_ratio < 1.0:
            n = len(self.list_data_dict)
            k = max(1, int(round(n * data_ratio)))
            idx = sorted(random.Random(data_ratio_seed).sample(range(n), k))
            self.list_data_dict = [self.list_data_dict[i] for i in idx]
            print(f"[CSL_News] train 下采样: {n} -> {k} (data_ratio={data_ratio}, seed={data_ratio_seed})")

        print(f"Number of samples in {mode} dataset: ", len(self.list_data_dict))
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.config = config
        self.mode = mode
        self._init_keypoint(config, train_aug=True)

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        src_sample = self._load_src_sample(sources["name"])  # [T, N, 7]

        if len(src_sample) > self.max_length:
            tmp = sorted(random.sample(range(len(src_sample)), k=self.max_length))
            src_sample = torch.stack([src_sample[t, :] for t in tmp])

        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"

        conv_sources = train_llava.preprocess_multimodal(
            copy.deepcopy([e["conversations"] for e in sources]), self.data_args
        )
        # CSL_News 样本无 'image' 键但一定是多模态样本 -> has_image 恒为 True
        data_dict = train_llava.preprocess(conv_sources, self.tokenizer, has_image=True)
        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

        data_dict["image"] = src_sample
        return data_dict


@dataclass
class NewsDataCollator(object):
    """train/dev collator: 把 [T,N,7] 骨骼点按 CoSign 方式 padding, images 以 dict 形式给 flex 编码器。"""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )

        src_batch = [instance["image"] for instance in instances]


        src_length_batch = [len(s) for s in src_batch]
        batch_max_length = max(src_length_batch)
        video_length = torch.LongTensor([int(np.ceil(l / 4.0) * 4 + 8) for l in src_length_batch])
        left_pad = 4
        right_pad = int(np.ceil(batch_max_length / 4.0)) * 4 - batch_max_length + 4
        batch_max_length = batch_max_length + left_pad + right_pad

        padded_src_batch = [
            torch.cat(
                [
                    sample[0][None].expand(left_pad, -1, -1),
                    sample,
                    sample[-1][None].expand(batch_max_length - len(sample) - left_pad, -1, -1),
                ],
                dim=0,
            )
            for sample in src_batch
        ]
        src_batch = torch.stack(padded_src_batch, dim=0)  # [B, T, N, 7]


        src_length_batch = video_length
        src_length_batch_tmp = (src_length_batch / 4 - 2).int()
        mask_gen = [torch.ones([int(i)]) + 7 for i in src_length_batch_tmp]
        mask_gen = pad_sequence(mask_gen, padding_value=self.tokenizer.pad_token_id, batch_first=True)
        src_padding_mask = (mask_gen != self.tokenizer.pad_token_id).long()

        batch["images"] = {
            "input_ids": src_batch,
            "src_length_batch": src_length_batch,
            "img_mask": src_padding_mask,
        }
        return batch



# ---------------------------------------------------------------------------
# test 数据集 (在线关键点) —— prompt 逻辑与 train_llava.CustomDataset 完全一致
# ---------------------------------------------------------------------------
class NewsCustomDataset(_KeypointMixin, Dataset):
    def __init__(self, questions, tokenizer, data_args, model_version, training_args, config):
        self.questions = questions
        if "buu" in (data_args.image_feature_path or "").lower():
            self.questions = [elem for elem in self.questions if "_pic_" not in elem.get("image", "")]
        if getattr(training_args, "debug_mode", False):
            self.questions = self.questions[:128]

        print("Number of samples in testing dataset: ", len(self.questions))
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.model_version = model_version
        self.dataset_name = conversation_lib.infer_dataset_from_paths(
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        self._init_keypoint(config, train_aug=False)

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, index):
        line = self.questions[index]
        instr = line["conversations"][0]["value"]

        if self.model_version in {"qwen", "qwen_rag", "qwen_rag_dep"}:
            system_content = conversation_lib.get_qwen_system_for_version(
                self.model_version,
                dataset_name=self.dataset_name,
                data_path_prefix=self.data_args.data_path_prefix,
                image_feature_path=self.data_args.image_feature_path,
            )
            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": instr},
            ]
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            raise NotImplementedError("train_llava_news 目前只支持 qwen 系列 version。")

        src_sample = self._load_src_sample(line["name"])

        if len(src_sample) > self.max_length:
            tmp = sorted(random.sample(range(len(src_sample)), k=self.max_length))
            src_sample = torch.stack([src_sample[t, :] for t in tmp])

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        text_label = line["conversations"][1]["value"]
        text_token = self.tokenizer(text_label, return_tensors="pt")["input_ids"][0]
        return input_ids, src_sample, text_token

    def collate_fn(self, batch):
        input_ids, image_tensors, label_text_tokens = zip(*batch)

        src_length_batch = [len(s) for s in image_tensors]
        src_batch = list(image_tensors)

        batch_max_length = max(src_length_batch)
        video_length = torch.LongTensor([int(np.ceil(l / 4.0) * 4 + 8) for l in src_length_batch])
        left_pad = 4
        right_pad = int(np.ceil(batch_max_length / 4.0)) * 4 - batch_max_length + 4
        batch_max_length = batch_max_length + left_pad + right_pad

        padded_src_batch = [
            torch.cat(
                [
                    sample[0][None].expand(left_pad, -1, -1),
                    sample,
                    sample[-1][None].expand(batch_max_length - len(sample) - left_pad, -1, -1),
                ],
                dim=0,
            )
            for sample in src_batch
        ]
        src_batch = torch.stack(padded_src_batch, dim=0)

        src_length_batch = video_length
        src_length_batch_tmp = (src_length_batch / 4 - 2).int()
        mask_gen = [torch.ones([int(i)]) + 7 for i in src_length_batch_tmp]
        mask_gen = pad_sequence(mask_gen, padding_value=self.tokenizer.pad_token_id, batch_first=True)
        image_padding_mask = (mask_gen != self.tokenizer.pad_token_id).long()

        # input_ids 左 padding (方便 generate)
        input_ids_list = [x.squeeze(0) if x.dim() == 2 else x for x in input_ids]
        bs = len(input_ids_list)
        max_len = max(x.numel() for x in input_ids_list)
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full((bs, max_len), fill_value=pad_id, dtype=input_ids_list[0].dtype)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        for r, ids in enumerate(input_ids_list):
            length = ids.numel()
            input_ids[r, -length:] = ids
            attention_mask[r, -length:] = 1

        label_text_tokens = pad_sequence(list(label_text_tokens), batch_first=True, padding_value=pad_id)

        inputs = {
            "input_ids": src_batch,
            "src_length_batch": src_length_batch,
            "img_mask": image_padding_mask,
        }
        return input_ids, attention_mask, inputs, label_text_tokens


# ---------------------------------------------------------------------------
# monkey-patch builders
# ---------------------------------------------------------------------------
def _build_make_supervised_data_module(config, news_args):
    def _make(tokenizer, data_args, mode):
        if mode == "train":
            data_path = data_args.data_path_prefix + ".train"
        elif "h2s" in (data_args.image_feature_path or "").lower():
            data_path = data_args.data_path_prefix + ".test"  # H2S 没有 dev
        else:
            data_path = data_args.data_path_prefix + ".dev"

        dataset = NewsKeypointDataset(
            data_path=data_path,
            tokenizer=tokenizer,
            data_args=data_args,
            config=config,
            mode=mode,
            training_args=news_args,
            data_ratio=news_args.data_ratio,
            data_ratio_seed=news_args.data_ratio_seed,
        )
        collator = NewsDataCollator(tokenizer=tokenizer)
        return dataset, collator

    return _make


def _build_create_data_loader(config):
    def _create(questions, tokenizer, data_args, model_version, training_args_):
        dataset = NewsCustomDataset(questions, tokenizer, data_args, model_version, training_args_, config)
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=False)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=data_args.infer_batch_size,
            num_workers=data_args.infer_num_workers,
            shuffle=False,
            collate_fn=dataset.collate_fn,
            sampler=sampler,
            pin_memory=True,
        )

    return _create


def _build_evaluate():
    def evaluate(dev_dataloader, model, tokenizer, config, training_args):
        model.module.eval()
        tgt_pres, tgt_refs = [], []
        model.module.config.tokenizer_padding_side = "left"
        dev = training_args.local_rank

        for input_ids, attention_mask, inputs, text_token in tqdm(dev_dataloader):
            with torch.inference_mode():
                output = model.module.generate(
                    input_ids.to(dev),
                    attention_mask=attention_mask.to(dev),
                    images={k: v.to(dev) for k, v in inputs.items()},
                    do_sample=False,
                    num_beams=training_args.beam_size,
                    max_new_tokens=80,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            text_token = text_token.cuda(dev)
            # 各卡 all_gather 前把序列压到同一上限。参考句右 padding，保留句首；
            # 生成结果若带上 prompt，译文在末尾，保留句尾。
            for i in range(len(output)):
                pred = output[i]
                ref = text_token[i]
                if pred.numel() > 200:
                    pred = pred[-200:]
                if ref.numel() > 200:
                    ref = ref[:200]
                tgt_pres.append(pred)
                tgt_refs.append(ref)

        pad_tensor = torch.ones(200 - len(tgt_pres[0])).cuda(dev) * tokenizer.pad_token_id
        tgt_pres[0] = torch.cat((tgt_pres[0], pad_tensor.long()), dim=0)
        tgt_pres = pad_sequence(tgt_pres, batch_first=True, padding_value=tokenizer.pad_token_id)
        pad_tensor = torch.ones(200 - len(tgt_refs[0])).cuda(dev) * tokenizer.pad_token_id
        tgt_refs[0] = torch.cat((tgt_refs[0], pad_tensor.long()), dim=0)
        tgt_refs = pad_sequence(tgt_refs, batch_first=True, padding_value=tokenizer.pad_token_id)

        torch.distributed.barrier()
        tgt_pres = utils.concat_all_gather(tgt_pres).cuda(dev)
        tgt_refs = utils.concat_all_gather(tgt_refs).cuda(dev)

        metrics_dict = {}
        if config["data"]["tgt_type"] == "word":
            tgt_pres = tokenizer.batch_decode(tgt_pres, skip_special_tokens=True)
            tgt_refs = tokenizer.batch_decode(tgt_refs, skip_special_tokens=True)

        if training_args.local_rank == 0:
            with open(training_args.output_dir + "/tmp_pres.txt", "w") as f:
                for s in tgt_pres:
                    f.write(("None" if s is None else s.replace("\n", "")) + "\n")
            with open(training_args.output_dir + "/tmp_refs.txt", "w") as f:
                for s in tgt_refs:
                    f.write(s + "\n")

            metrics_dict = {}
            if config["data"]["language"] == "zh":
                tgt_pres = [" ".join(list(r.replace(" ", "").replace("\n", ""))) for r in tgt_pres]
                tgt_refs = [" ".join(list(r.replace(" ", "").replace("\n", ""))) for r in tgt_refs]

            bleu_score, rouge_score = utils.translation_performance(tgt_refs, tgt_pres)
            metrics_dict["Bleu_1"] = bleu_score["bleu1"]
            metrics_dict["Bleu_2"] = bleu_score["bleu2"]
            metrics_dict["Bleu_3"] = bleu_score["bleu3"]
            metrics_dict["Bleu_4"] = bleu_score["bleu4"]
            metrics_dict["ROUGE_L"] = rouge_score

        return metrics_dict

    return evaluate


# ---------------------------------------------------------------------------
# args
# ---------------------------------------------------------------------------
@dataclass
class NewsTrainingArguments(train_llava.TrainingArguments):
    """在 baseline TrainingArguments 上追加 CSL_News 专属旋钮。"""

    data_ratio: float = field(
        default=0.25,
        metadata={"help": "训练集下采样比例 (只作用于 train split, dev/test 用全量)。默认 0.25 = 1/4。"},
    )
    data_ratio_seed: int = field(
        default=42, metadata={"help": "训练集下采样的随机种子, 保证可复现。"}
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.distributed.init_process_group(backend="nccl")
    parser = transformers.HfArgumentParser(
        (train_llava.ModelArguments, train_llava.DataArguments, NewsTrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    torch.cuda.set_device(training_args.local_rank)

    with open(training_args.config_path, "r+", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    if (
        training_args.local_rank == 0
        and not config["training"]["resume"]
        and training_args.mode == "train"
    ):
        if os.path.exists(training_args.output_dir):
            shutil.rmtree(training_args.output_dir)
        os.makedirs(training_args.output_dir)
        utils.snapshot_run_configs(
            training_args.output_dir, training_args.config_path, entry_py=__file__
        )

    utils.set_seed_llm(config["seed"])

    # WANDB_MODE 可由外部环境变量（如 scripts/*.sh 的 WANDB_OFFLINE 开关）预先指定；
    # 未指定时才回退到配置文件里的 online/offline。
    os.environ["WANDB_MODE"] = (
        "disabled"
        if training_args.mode == "test"
        else os.environ.get("WANDB_MODE") or config["training"]["wandb"]
    )
    if training_args.local_rank == 0:
        wandb.init(project=config["name"], config=config, dir=training_args.output_dir)
        wandb.run.name = os.path.split(training_args.output_dir)[1]
        wandb.define_metric("epoch")
        wandb.define_metric("training/*", step_metric="epoch")

    # 注入 train_llava 模块级变量 (train_epoch / dev_epoch 等会访问)
    train_llava.training_args = training_args
    train_llava.model_args = model_args
    train_llava.data_args = data_args

    # monkey-patch 三处: 数据/推理管线换成 CSL_News 在线关键点版本
    train_llava.make_supervised_data_module = _build_make_supervised_data_module(config, training_args)
    train_llava.create_data_loader = _build_create_data_loader(config)
    train_llava.evaluate = _build_evaluate()

    if training_args.local_rank == 0:
        print(
            f"[CSL_News] patched data pipeline: online keypoint (Visual_Encoder_flex), "
            f"data_ratio={training_args.data_ratio} (seed={training_args.data_ratio_seed}); "
            f"train/dev -> NewsKeypointDataset, test/eval -> NewsCustomDataset + flex evaluate."
        )

    train_llava.main(model_args, data_args, training_args, config)

    utils.cleanup_distributed(
        training_args.local_rank,
        wandb_mode=os.environ.get("WANDB_MODE"),
        output_dir=training_args.output_dir,
    )
