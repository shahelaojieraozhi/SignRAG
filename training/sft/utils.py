import gzip
import io
import json
import math
import os
import pickle
import random
import re
import shutil
import string
from collections import OrderedDict
from typing import Optional, Tuple, Optional, List

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as nnf

# from torchtext.vocab import build_vocab_from_iterator
from metrics import Rouge, sacrebleu

WER_COST_DEL = 3
WER_COST_INS = 3
WER_COST_SUB = 4

class Compose(object):  # data_aug
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, skeleton):
        for t in self.transforms:
            skeleton = t(skeleton)
        return skeleton


class ToTensor(object):  # data_aug
    def __call__(self, skeleton):
        if isinstance(skeleton, np.ndarray):
            skeleton = torch.from_numpy(skeleton).float()
        return skeleton


class TemporalRescale(object):  # data_aug
    # 随机缩放视频帧序列的长度，实现了时间尺度上的数据增强，且保证了缩放后的长度在一定范围内
    def __init__(self, temp_scaling=0.2) -> None:
        self.min_len = 32
        self.max_len = 230
        self.L = 1.0 - temp_scaling
        self.U = 1.0 + temp_scaling

    def __call__(self, clip):
        # clip shape: T X N X 2
        vid_len = len(clip)
        new_len = int(vid_len * (self.L + (self.U - self.L) * np.random.random()))
        if new_len < self.min_len:
            new_len = self.min_len
        if new_len > self.max_len:
            new_len = self.max_len
        if (new_len - 4) % 4 != 0:
            new_len += 4 - (new_len - 4) % 4
        if new_len <= vid_len:
            index = sorted(random.sample(range(vid_len), new_len))
        else:
            index = sorted(random.choices(range(vid_len), k=new_len))
        return clip[index]

# ===========================================================================
# 断点续训 (resume) 工具
# ---------------------------------------------------------------------------
# 设计要点 (被 train_llava.py / train_llava_dep.py / train_llava_flex.py 共用,
# 复用 train_llava.main 的 _agent/_mix/_news/_rda 也自动获得):
#   * best  : 仍保存在 output_dir 根目录, 形式与原来完全一致
#             (config.json + adapter_model.safetensors + non_lora_trainables.bin)。
#   * last  : 保存在 output_dir/last_ckpt/ 单独文件夹, 每个 epoch 覆盖一次,
#             含完整权重 + 续训状态 (optimizer / scheduler / epoch / best /
#             best_epoch / RNG), 全程只保留一个 last。
#             无论是否创新高都会写权重, 续训只依赖 last_ckpt, 不依赖根目录 best。
#   * 崩溃安全: 先写入 last_ckpt.tmp/ 再原子 rename 成 last_ckpt/,
#             因此 last_ckpt/ 永远是一个完整可用的检查点。
# ===========================================================================


def snapshot_run_configs(output_dir, config_path, entry_py):
    """把本次实际用到的入口 .py / --config_path / 启动 .sh 拷到 <output_dir>/configs/。

    文件名一律取源路径 basename, 不写死; .sh 靠环境变量 SLT_RUN_SCRIPT 传入。
    任意入口脚本只要调用本函数并传入自身 __file__ 即可。
    """
    configs_dir = os.path.join(output_dir, "configs")
    os.makedirs(configs_dir, exist_ok=True)
    saved = []

    entry_src = os.path.abspath(entry_py)
    if not os.path.isfile(entry_src):
        raise FileNotFoundError(f"[configs] entry .py not found: {entry_src}")
    shutil.copyfile(entry_src, os.path.join(configs_dir, os.path.basename(entry_src)))
    saved.append(os.path.basename(entry_src))

    cfg_src = os.path.abspath(config_path)
    if not os.path.isfile(cfg_src):
        raise FileNotFoundError(f"[configs] --config_path not found: {cfg_src}")
    shutil.copyfile(cfg_src, os.path.join(configs_dir, os.path.basename(cfg_src)))
    saved.append(os.path.basename(cfg_src))

    run_script = os.environ.get("SLT_RUN_SCRIPT", "").strip()
    if run_script and os.path.isfile(run_script):
        shutil.copyfile(run_script, os.path.join(configs_dir, os.path.basename(run_script)))
        saved.append(os.path.basename(run_script))
    else:
        print(
            "[configs] WARNING: SLT_RUN_SCRIPT unset or missing; .sh not saved. "
            'In your launch script add: export SLT_RUN_SCRIPT="$dir/$(basename "$0")"'
        )

    print(f"[configs] saved -> {configs_dir}: {', '.join(saved)}")


def resolve_resume_dir(output_dir, resume):
    """返回可用于续训 (含 training_state.pt) 的目录; 无则返回 None。

    resume 语义:
      - 假值 (None/False/"")      -> 不续训 (返回 None)。
      - 真值布尔或 "true"/"1" 等   -> 从 <output_dir>/last_ckpt 续训。
      - 字符串路径                 -> 从该路径续训 (优先)。
    """
    if not resume:
        return None
    candidates = []
    if isinstance(resume, str) and resume.strip().lower() not in ("1", "true", "yes", "on"):
        candidates.append(resume)
    candidates.append(os.path.join(output_dir, "last_ckpt"))
    candidates.append(os.path.join(output_dir, "last_ckpt.tmp"))
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "training_state.pt")):
            return c
    return None


def _capture_rng_state():
    rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    try:
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
    except Exception:
        rng["cuda"] = None
    return rng


def _restore_rng_state(rng):
    if not rng:
        return
    try:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        t = rng["torch"]
        torch.set_rng_state(t.cpu() if hasattr(t, "cpu") else t)
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(
                [s.cpu() if hasattr(s, "cpu") else s for s in rng["cuda"]]
            )
    except Exception as e:  # RNG 恢复失败不影响续训正确性 (数据顺序由 sampler.set_epoch 决定)
        print(f"[resume] restore RNG failed (ignored): {e}")


def _load_model_weights(peft_model, weight_dir, lora_enable):
    """把 weight_dir 下的权重就地加载进 peft_model (与训练结束后的加载方式一致)。"""
    if lora_enable:
        non_lora_path = os.path.join(weight_dir, "non_lora_trainables.bin")
        if os.path.isfile(non_lora_path):
            peft_model.load_state_dict(
                torch.load(non_lora_path, map_location="cpu"), strict=False
            )
        lora_path = os.path.join(weight_dir, "adapter_model.safetensors")
        if os.path.isfile(lora_path):
            from safetensors import safe_open

            lora_state_dict = OrderedDict()
            with safe_open(lora_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    value = f.get_tensor(key)
                    if key.endswith("lora_A.weight") or key.endswith("lora_B.weight"):
                        key = key.replace(".lora_A.weight", ".lora_A.default.weight")
                        key = key.replace(".lora_B.weight", ".lora_B.default.weight")
                    lora_state_dict[key] = value
            peft_model.load_state_dict(lora_state_dict, strict=False)
    else:
        full_path = os.path.join(weight_dir, "full_model.bin")
        if os.path.isfile(full_path):
            peft_model.load_state_dict(
                torch.load(full_path, map_location="cpu"), strict=False
            )


def _ckpt_has_weights(weight_dir, lora_enable):
    if lora_enable:
        return os.path.isfile(
            os.path.join(weight_dir, "adapter_model.safetensors")
        ) or os.path.isfile(os.path.join(weight_dir, "non_lora_trainables.bin"))
    return os.path.isfile(os.path.join(weight_dir, "full_model.bin"))


def save_last_ckpt(
    output_dir,
    peft_model,
    lora_state_dict,
    non_lora_state_dict,
    optimizer,
    scheduler,
    epoch,
    best,
    best_epoch,
    is_best,
    lora_enable,
):
    """每个 epoch 结束后保存唯一的 last_ckpt (仅在 rank0 调用)。

    先写入 last_ckpt.tmp/ 再原子替换 last_ckpt/, 崩溃安全; 全程只保留一个 last。
    每个 epoch 都写入完整权重 (与是否 is_best 无关), 续训只依赖 last_ckpt。
    is_best 仅保留给调用方兼容, 不再影响写盘策略。
    """
    del is_best  # 兼容旧调用签名; 权重始终写入 last_ckpt
    final_dir = os.path.join(output_dir, "last_ckpt")
    tmp_dir = os.path.join(output_dir, "last_ckpt.tmp")
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    if lora_enable:
        peft_model.config.save_pretrained(tmp_dir)
        peft_model.save_pretrained(tmp_dir, state_dict=lora_state_dict)
        torch.save(non_lora_state_dict, os.path.join(tmp_dir, "non_lora_trainables.bin"))
    else:
        torch.save(peft_model.state_dict(), os.path.join(tmp_dir, "full_model.bin"))

    state = {
        "epoch": int(epoch),
        "best": float(best),
        "best_epoch": int(best_epoch),
        "weights_in_root": False,  # 新格式: 权重始终在 last_ckpt 内
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": _capture_rng_state(),
    }
    torch.save(state, os.path.join(tmp_dir, "training_state.pt"))

    if os.path.isdir(final_dir):
        shutil.rmtree(final_dir, ignore_errors=True)
    os.replace(tmp_dir, final_dir)


def load_full_resume(resume_dir, peft_model, optimizer, scheduler, training_args):
    """从 resume_dir 恢复权重 / 优化器 / 调度器 / RNG, 返回 (start_epoch, best, best_epoch)。

    在所有 rank 上调用 (每个 rank 读相同文件 -> 状态一致)。
    优先从 resume_dir 读权重; 仅兼容旧 ckpt (weights_in_root=True 且 last 无权重)
    时回退到 output_dir 根目录。
    """
    device = (
        torch.device("cuda", training_args.local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    state = torch.load(os.path.join(resume_dir, "training_state.pt"), map_location="cpu")

    # optimizer: 加载后需把动量等状态张量搬到参数所在的 GPU
    optimizer.load_state_dict(state["optimizer"])
    for opt_state in optimizer.state.values():
        for k, v in opt_state.items():
            if isinstance(v, torch.Tensor):
                opt_state[k] = v.to(device)

    # scheduler (torch>=1.13 ChainedScheduler 支持嵌套 state_dict)
    try:
        scheduler.load_state_dict(state["scheduler"])
    except Exception as e:
        fallback_epoch = int(state["epoch"]) + 1
        print(f"[resume] scheduler load failed ({e}); fallback last_epoch={fallback_epoch}")
        subs = getattr(scheduler, "_schedulers", None)
        if subs:
            for s in subs:
                s.last_epoch = fallback_epoch
        else:
            scheduler.last_epoch = fallback_epoch

    _restore_rng_state(state.get("rng"))

    weight_dir = resume_dir
    if not _ckpt_has_weights(resume_dir, training_args.lora_enable):
        if bool(state.get("weights_in_root", False)):
            weight_dir = training_args.output_dir
            print(
                f"[resume] legacy weights_in_root=True and no weights in {resume_dir}; "
                f"loading from {weight_dir}"
            )
        else:
            raise FileNotFoundError(
                f"[resume] no model weights found in {resume_dir} "
                f"(expected adapter/non_lora or full_model.bin)"
            )
    _load_model_weights(peft_model, weight_dir, training_args.lora_enable)

    start_epoch = int(state["epoch"]) + 1
    return start_epoch, float(state["best"]), int(state.get("best_epoch", -1))


def init_distributed_mode(args):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ["LOCAL_RANK"])
    elif "SLURM_PROCID" in os.environ:
        args.rank = int(os.environ["SLURM_PROCID"])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print("Not using distributed mode")
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)
    args.dist_backend = "nccl"  # 通信后端，nvidia GPU推荐使用NCCL
    print(
        "| distributed init (rank {}): {}".format(args.rank, args.dist_url), flush=True
    )
    dist.init_process_group(
        backend=args.dist_backend,
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank,
    )
    dist.barrier()


def cleanup_distributed(local_rank, wandb_mode=None, output_dir=None):
    """All ranks sync, rank 0 closes wandb, then destroy the process group."""
    if dist.is_initialized():
        dist.barrier()
    if local_rank == 0 and wandb_mode not in (None, "disabled"):
        import wandb

        wandb.finish()
        # offline 模式下不自动 `wandb sync`: 服务器通常连不上 wandb.ai，
        # 离线数据留在 <output_dir>/wandb 下, 需要时手动执行 `wandb sync <run_dir>`。
    if dist.is_initialized():
        dist.destroy_process_group()


def load_dataset_file(filename):
    with gzip.open(filename, "rb") as f:
        loaded_object = pickle.load(f)
        return loaded_object


def save_dataset_file(path, data):
    with gzip.open(path, "w") as f:
        pickle.dump(data, f)


def save_json_data(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def load_json_data(path):
    return json.load(open(path, "r"))


def generate_square_subsequent_mask(sz):
    mask = (torch.triu(torch.ones((sz, sz))) == 1).transpose(0, 1)
    mask = (
        mask.float()
        .masked_fill(mask == 0, float("-inf"))
        .masked_fill(mask == 1, float(0.0))
    )
    return mask


def create_mask(src, tgt, PAD_IDX):
    src_seq_len = src.shape[0]
    tgt_seq_len = tgt.shape[0]

    tgt_mask = generate_square_subsequent_mask(tgt_seq_len)
    src_mask = torch.zeros((src_seq_len, src_seq_len)).type(torch.bool)

    src_padding_mask = (src == PAD_IDX).transpose(0, 1)
    tgt_padding_mask = (tgt == PAD_IDX).transpose(0, 1)
    return src_mask, tgt_mask, src_padding_mask, tgt_padding_mask


def yield_tokens(file_path):
    with io.open(file_path, encoding="utf-8") as f:
        for line in f:
            yield line.strip().split()


# def greedy_decode(
#     model,
#     src,
#     src_mask,
#     src_padding_mask,
#     src_length_batch,
#     max_len,
#     start_symbol,
#     args,
# ):
#     with torch.no_grad():
#         gloss_out, memory = model(
#             forward_type="en",
#             src=src,
#             tgt=None,
#             src_length_batch=src_length_batch,
#             src_mask=src_mask,
#             tgt_mask=None,
#             src_padding_mask=src_padding_mask,
#             tgt_padding_mask=None,
#             memory=None,
#             memory_key_padding_mask=None,
#             args=args,
#         )

#     ys = (
#         torch.ones(1, src_padding_mask.shape[0])
#         .fill_(start_symbol)
#         .type(torch.long)
#         .cuda(args.local_rank)
#     )
#     for i in range(max_len - 1):
#         memory = memory.cuda()
#         tgt_mask = (generate_square_subsequent_mask(ys.size(0)).type(torch.bool)).cuda(
#             args.local_rank
#         )
#         # out = model.decode(ys, memory, tgt_mask)
#         ys_in = torch.nn.functional.one_hot(ys, num_classes=2893)
#         with torch.no_grad():
#             out = model(
#                 forward_type="de",
#                 src=None,
#                 tgt=ys_in.float(),
#                 src_length_batch=None,
#                 src_mask=None,
#                 tgt_mask=tgt_mask,
#                 src_padding_mask=None,
#                 tgt_padding_mask=None,
#                 memory=memory,
#                 memory_key_padding_mask=src_padding_mask,
#                 args=args,
#             )

#         _, next_word = torch.max(out, dim=1)
#         # next_word = next_word.item()

#         ys = torch.cat([ys, next_word.unsqueeze(0)], dim=0)
#         # if next_word == EOS_IDX:
#         #     break
#     input_lengths = torch.full(
#         size=(gloss_out.shape[1],), fill_value=gloss_out.shape[0], dtype=torch.long
#     )
#     gloss_out = ctc_decode(gloss_out, input_lengths)
#     return gloss_out, ys


# def ctc_decode(gloss_probabilities, sgn_lengths):
#     gloss_probabilities = gloss_probabilities.cpu().detach().numpy()
#     # tf_gloss_probabilities = np.concatenate(
#     #     (gloss_probabilities[:, :, 1:], gloss_probabilities[:, :, 0, None]),
#     #     axis=-1,
#     # )

#     # ctc_decode, _ = tf.nn.ctc_greedy_decoder(
#     #     inputs=gloss_probabilities,
#     #     sequence_length=np.array(sgn_lengths),
#     #     blank_index=SI_IDX,
#     #     merge_repeated = False
#     # )
#     ctc_decode, _ = tf.nn.ctc_beam_search_decoder(
#         inputs=gloss_probabilities,
#         sequence_length=np.array(sgn_lengths),
#         beam_width=5,
#         top_paths=1,
#     )
#     ctc_decode = ctc_decode[0]
#     # Create a decoded gloss list for each sample
#     tmp_gloss_sequences = [[] for i in range(gloss_probabilities.shape[1])]
#     for value_idx, dense_idx in enumerate(ctc_decode.indices):
#         if ctc_decode.values[value_idx].numpy() != 0:
#             tmp_gloss_sequences[dense_idx[0]].append(
#                 ctc_decode.values[value_idx].numpy()
#             )

#     decoded_gloss_sequences = []
#     for seq_idx in range(0, len(tmp_gloss_sequences)):
#         decoded_gloss_sequences.append(
#             [x[0] for x in groupby(tmp_gloss_sequences[seq_idx])]
#         )
#     return decoded_gloss_sequences


def tokens_to_sequences(tokens, tgt_vocab):
    # tokens = tokens.transpose(0,1)
    sequences = []
    for i in range(len(tokens)):
        token = tokens[i, :].tolist()
        for j1 in range(len(token)):
            if token[j1] == 4:
                token = token[0:j1]
                break
            # if token[j1] == PAD_IDX:
            #     token = token[1:j1]
            #     break
            if j1 == len(token) - 1:
                token = token[0:j1]
        sequence = tgt_vocab.lookup_tokens(token)
        sequence = " ".join(sequence)
        sequences.append(sequence)
    return sequences


def gloss_tokens_to_sequences(tokens, tgt_vocab, type="tensor"):
    if type == "list":
        sequences = []
        for token in tokens:
            sequence = tgt_vocab.lookup_tokens(token)
            sequence = " ".join(sequence)
            sequences.append(sequence)
        return sequences
    else:
        # tokens = tokens.transpose(0,1)
        sequences = []
        for i in range(len(tokens)):
            token = tokens[i, :].tolist()
            for j1 in range(len(token)):
                if token[j1] == 1:
                    token = token[0:j1]
                    break
                if j1 == len(token) - 1:
                    token = token[0:j1]
            sequence = tgt_vocab.lookup_tokens(token)
            sequence = " ".join(sequence)
            sequences.append(sequence)
        return sequences


class RandomErasing(object):
    def __init__(self, probability=1.0, max_area=(40, 40), is_train=False):
        self.ps = max_area
        self.probability = probability
        self.training = is_train

    def __call__(self, x):
        if self.probability > np.random.uniform(0, 1) and self.training:
            if x.dim() == 3:
                x = x.unsqueeze(0)
            # divide the batch of images into non-overlapping patches
            B, C, H, W = x.shape
            u = nnf.unfold(x, kernel_size=self.ps, stride=self.ps, padding=0)
            # permute the patches of each image in the batch
            u[:, :, np.random.randint(0, u.shape[-1])] = torch.randn(1, u.shape[1])
            pu = u
            # fold the permuted patches back together
            f = nnf.fold(
                pu, x.shape[-2:], kernel_size=self.ps, stride=self.ps, padding=0
            )
            return f
        else:
            return x


def data_augmentation(resize=(320, 240), crop_size=224, is_train=True):
    if is_train:
        left, top = np.random.randint(0, resize[0] - crop_size), np.random.randint(
            0, resize[1] - crop_size
        )
    else:
        left, top = (resize[0] - crop_size) // 2, (resize[1] - crop_size) // 2

    return (left, top, left + crop_size, top + crop_size), resize


def sampler_func(clip, sn, phase):
    """
    如果 phase 为 True, 则采用 随机采样。
    如果 phase 为 False, 则采用 均匀分布采样。
    """
    if phase:

        def f(n):
            return [
                (lambda n, arr: n if arr == [] else np.random.choice(arr))(
                    n * i / sn,
                    range(
                        int(n * i / sn), max(int(n * i / sn) + 1, int(n * (i + 1) / sn))
                    ),
                )
                for i in range(sn)
            ]

        # def f(n):
        #     # 初始化结果列表
        #     results = []

        #     # 遍历每个分段索引（假设sn已定义）
        #     for i in range(sn):
        #         # 计算当前分段的基准值
        #         current_base = n * i / sn

        #         # 计算整数区间的起点
        #         start = int(current_base)

        #         # 计算两个可能的区间终点：
        #         end_option1 = start + 1  # 保证至少包含一个元素的候选终点
        #         end_option2 = int(n * (i + 1) / sn)  # 实际分段终点

        #         # 确定最终终点（取较大值）
        #         end = max(end_option1, end_option2)

        #         # 生成整数区间（转换为列表避免np.random.choice错误）
        #         integer_range = list(range(start, end))

        #         # 处理空数组情况并选择结果
        #         if not integer_range:
        #             results.append(current_base)
        #         else:
        #             results.append(np.random.choice(integer_range))

        #     return results

    else:

        def f(n):
            return [
                (lambda n, arr: n if arr == [] else int(np.mean(arr)))(
                    n * i / sn,
                    range(
                        int(n * i / sn), max(int(n * i / sn) + 1, int(n * (i + 1) / sn))
                    ),
                )
                for i in range(sn)
            ]

    return f(clip)


def masked_log_softmax(vector: torch.Tensor, mask: torch.Tensor, dim: int = -1):
    mask = (mask.permute(1, 0).unsqueeze(2).cuda() + 1e-45).log()
    vector1 = vector + mask
    x = torch.nn.functional.log_softmax(vector, dim=dim)
    y = torch.nn.functional.log_softmax(vector1, dim=dim)
    z = x - y
    return torch.nn.functional.log_softmax(vector, dim=dim)


@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [
        torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output


# def change_feature(feature_ids, feature_bank, feature_sample):
#     diff_ids = np.unique(feature_ids)
#     id_n = math.ceil(len(diff_ids) * 0.1)
#     # id_n = 1
#     diff_ids = random.sample(sorted(diff_ids[1:]), id_n)
#     for choosen_id in diff_ids:
#         choosen_id = int(choosen_id)
#         if choosen_id == SI_IDX:
#             continue
#         for bank in feature_bank:
#             if bank["token_id"] == choosen_id:
#                 f_for_change = bank["features"][
#                     random.randint(0, len(bank["features"]) - 1)
#                 ]
#         l_r = [i for i, x in enumerate(feature_ids) if x == choosen_id]

#         res = []
#         for i in range(len(l_r)):
#             if not res:
#                 res.append([l_r[i]])
#             elif l_r[i - 1] + 1 == l_r[i]:
#                 res[-1].append(l_r[i])
#             else:
#                 res.append([l_r[i]])

#         l_r = res[0]

#         if l_r[0] == 0 and l_r[-1] == len(feature_ids) - 1:
#             feature_ids = [choosen_id for i in range(len(f_for_change))]
#             feature_sample = f_for_change

#         elif l_r[0] == 0:
#             feature_ids = [choosen_id for i in range(len(f_for_change))] + feature_ids[
#                 l_r[-1] + 1 :
#             ]
#             feature_sample = torch.cat(
#                 [f_for_change, feature_sample[l_r[-1] + 1 :, :]], dim=0
#             )
#         elif l_r[-1] == len(feature_ids) - 1:
#             feature_ids = feature_ids[0 : l_r[0]] + [
#                 choosen_id for i in range(len(f_for_change))
#             ]
#             feature_sample = torch.cat(
#                 [feature_sample[0 : l_r[0], :], f_for_change], dim=0
#             )
#         else:
#             feature_ids = (
#                 feature_ids[0 : l_r[0]]
#                 + [choosen_id for i in range(len(f_for_change))]
#                 + feature_ids[l_r[-1] + 1 :]
#             )
#             feature_sample = torch.cat(
#                 [
#                     feature_sample[0 : l_r[0], :],
#                     f_for_change,
#                     feature_sample[l_r[-1] + 1 :, :],
#                 ],
#                 dim=0,
#             )

#     return feature_sample


class TemporalRescale(object):
    def __init__(self, temp_scaling=0.2):
        self.min_len = 32
        self.max_len = 300
        self.L = 1.0 - temp_scaling
        self.U = 1.0 + temp_scaling

    def __call__(self, clip):
        vid_len = len(clip)
        new_len = int(vid_len * (self.L + (self.U - self.L) * np.random.random()))
        if new_len < self.min_len:
            new_len = self.min_len
        if new_len > self.max_len:
            new_len = self.max_len
        if (new_len - 4) % 4 != 0:
            new_len += 4 - (new_len - 4) % 4
        if new_len <= vid_len:
            index = sorted(random.sample(range(vid_len), new_len))
        else:
            index = sorted(random.choices(range(vid_len), k=new_len))
        return clip[index]


def get_model_norm_gradient(model):
    """
    Description:
        - get norm gradients from model, and store in a OrderDict

    Args:
        - model: (torch.nn.Module), torch model

    Returns:
        - grads in OrderDict
    """
    grads = OrderedDict()
    for name, params in model.named_parameters():
        grad = params.grad
        if grad is not None:
            grads[name] = grad.norm().item()
    return grads


def sableu(references, hypotheses, tokenizer):
    """
    Sacrebleu (with tokenization)

    :param hypotheses: list of hypotheses (strings)
    :param references: list of references (strings)
    :return:
    """
    bleu_scores = sacrebleu.corpus_bleu(
        sys_stream=hypotheses, ref_streams=[references], tokenize=tokenizer,
    ).scores
    scores = {}
    for n in range(len(bleu_scores)):
        scores["bleu" + str(n + 1)] = bleu_scores[n]
        
    return scores

# 少数样本会让 pip 版 rouge 抛错: 超长句递归重建 LCS -> RecursionError; 空预测 -> ValueError
# ("Hypothesis is empty")。这类样本直接赋 0 分 (SKIP_BAD_ROUGE=True 则从平均中剔除),
# 不改变其余样本原有的 rouge 计分方式。
SKIP_BAD_ROUGE = False  # False: 坏样本赋 0 分 (计入平均); True: 跳过 (不计入平均)


def _rouge_l_f_avg_robust(rouge, txt_hyp, txt_ref, default=0.0):
    """逐样本调用 pip 版 rouge 求 rouge-l F, 对 RecursionError / 'Hypothesis is empty' 容错。

    正常样本与原实现完全一致 (pip rouge 的 avg=True 本质就是逐样本 F 再平均); 仅坏样本
    按 SKIP_BAD_ROUGE 决定"赋 default 分"或"跳过"。返回平均 F (未 *100)。
    """
    vals = []
    n_bad = 0
    for h, r in zip(txt_hyp, txt_ref):
        try:
            s = rouge.get_scores(h, r)  # 单对, 返回 [dict]
            vals.append(s[0]["rouge-l"]["f"])
        except (RecursionError, ValueError):
            n_bad += 1
            if not SKIP_BAD_ROUGE:
                vals.append(default)
    if n_bad:
        print(f"[rouge] {n_bad} 个样本触发 RecursionError/空预测, "
              f"{'已跳过' if SKIP_BAD_ROUGE else f'已赋 {default} 分'}。")
    return sum(vals) / len(vals) if vals else 0.0


def translation_performance(txt_ref, txt_hyp):
    from rouge import Rouge as SLT_Rouge
    rouge = SLT_Rouge()
    try:
        # 正常路径: 与原实现完全一致 (整体 avg), 分数不变
        scores = rouge.get_scores(txt_hyp, txt_ref, avg=True)
        rouge_l_f = scores["rouge-l"]["f"] * 100
    except (RecursionError, ValueError):
        # 有坏样本导致整体 avg 直接崩: 退回逐样本计算并对坏样本容错
        rouge_l_f = _rouge_l_f_avg_robust(rouge, txt_hyp, txt_ref, default=0.0) * 100

    tokenizer_args = '13a'
    # print('Signature: BLEU+case.mixed+numrefs.1+smooth.exp+tok.%s+version.1.4.2' % tokenizer_args)
    sableu_dict = sableu(references=txt_ref, hypotheses=txt_hyp, tokenizer=tokenizer_args)
    return sableu_dict, float(rouge_l_f)

def rouge(references, hypotheses, level="word"):
    if level == "char":
        hyp = [list(x) for x in hypotheses]
        ref = [list(x) for x in references]
    else:
        hyp = [x.split() for x in hypotheses]
        ref = [x.split() for x in references]
    a = Rouge.rouge([" ".join(x) for x in hyp], [" ".join(x) for x in ref])
    return a["rouge_l/f_score"] * 100


def bleu(references, hypotheses, level="word"):
    """
    Raw corpus BLEU from sacrebleu (without tokenization)
    :param hypotheses: list of hypotheses (strings)
    :param references: list of references (strings)
    :return:
    """
    if level == "char":
        # split word '他今年四岁'——>'他 今 年 四 岁'  '他今年50岁' ——> '他 今 年 5 0 岁'
        references = [" ".join(list(r)) for r in references]
        hypotheses = [" ".join(list(r)) for r in hypotheses]
    bleu_scores = sacrebleu.raw_corpus_bleu(sys_stream=hypotheses, ref_streams=[references]).scores
    scores = {}
    for n in range(len(bleu_scores)):
        scores["bleu" + str(n + 1)] = bleu_scores[n]
    return scores

# -----------------------------
# New metrics
# -----------------------------
def chrf(references: List[str], hypotheses: List[str]) -> float:
    """
    chrF / chrF++ (chrF++ when word_order > 0).
    sacrebleu.corpus_chrf returns 0~100.
    """
    # sacrebleu expects `references` as list-of-refs (multi-ref): [refs]
    # hypotheses: list[str]
    return sacrebleu.corpus_chrf(hypotheses=hypotheses, references=references).score * 100


def blert_bertscore(
    references: List[str],
    hypotheses: List[str],
    lang: str,
    model_type: Optional[str] = None,
    device: Optional[str] = None,
    batch_size: int = 32,
) -> float:
    """
    "BLERT" implemented as BERTScore F1 (semantic metric).
    Returns F1 * 100.

    Args:
      lang: "zh" for Chinese; otherwise e.g., "en", "de".
      model_type: optional; if None, bert-score uses default for the lang.
    """
    from bert_score import score as bertscore_score


    # bertscore_score returns (P, R, F1) as tensors (0~1)
    P, R, F1 = bertscore_score(
        cands=hypotheses,
        refs=references,
        lang=("zh" if lang == "zh" else lang),
        model_type=model_type,
        device=device,
        batch_size=batch_size,
        rescale_with_baseline=False,
        verbose=False,
    )
    return float(F1.mean().item() * 100.0)

def wer_list(references, hypotheses):
    total_error = total_del = total_ins = total_sub = total_ref_len = 0

    for r, h in zip(references, hypotheses):
        res = wer_single(r=r, h=h)
        total_error += res["num_err"]
        total_del += res["num_del"]
        total_ins += res["num_ins"]
        total_sub += res["num_sub"]
        total_ref_len += res["num_ref"]

    wer = (total_error / total_ref_len) * 100
    del_rate = (total_del / total_ref_len) * 100
    ins_rate = (total_ins / total_ref_len) * 100
    sub_rate = (total_sub / total_ref_len) * 100

    return {
        "wer": wer,
        "del_rate": del_rate,
        "ins_rate": ins_rate,
        "sub_rate": sub_rate,
        # "del":total_del,
        # "ins":total_ins,
        # "sub":total_sub,
        # "ref_len":total_ref_len,
        # "error":total_error,
    }


def wer_single(r, h):
    r = r.strip().split()
    h = h.strip().split()
    edit_distance_matrix = edit_distance(r=r, h=h)
    alignment, alignment_out = get_alignment(r=r, h=h, d=edit_distance_matrix)

    num_cor = np.sum([s == "C" for s in alignment])
    num_del = np.sum([s == "D" for s in alignment])
    num_ins = np.sum([s == "I" for s in alignment])
    num_sub = np.sum([s == "S" for s in alignment])
    num_err = num_del + num_ins + num_sub
    num_ref = len(r)

    return {
        "alignment": alignment,
        "alignment_out": alignment_out,
        "num_cor": num_cor,
        "num_del": num_del,
        "num_ins": num_ins,
        "num_sub": num_sub,
        "num_err": num_err,
        "num_ref": num_ref,
    }


def edit_distance(r, h):
    """
    Original Code from https://github.com/zszyellow/WER-in-python/blob/master/wer.py
    This function is to calculate the edit distance of reference sentence and the hypothesis sentence.
    Main algorithm used is dynamic programming.
    Attributes:
        r -> the list of words produced by splitting reference sentence.
        h -> the list of words produced by splitting hypothesis sentence.
    """
    d = np.zeros((len(r) + 1) * (len(h) + 1), dtype=np.uint8).reshape(
        (len(r) + 1, len(h) + 1)
    )
    for i in range(len(r) + 1):
        for j in range(len(h) + 1):
            if i == 0:
                # d[0][j] = j
                d[0][j] = j * WER_COST_INS
            elif j == 0:
                d[i][0] = i * WER_COST_DEL
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            if r[i - 1] == h[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                substitute = d[i - 1][j - 1] + WER_COST_SUB
                insert = d[i][j - 1] + WER_COST_INS
                delete = d[i - 1][j] + WER_COST_DEL
                d[i][j] = min(substitute, insert, delete)
    return d


def get_alignment(r, h, d):
    """
    Original Code from https://github.com/zszyellow/WER-in-python/blob/master/wer.py
    This function is to get the list of steps in the process of dynamic programming.
    Attributes:
        r -> the list of words produced by splitting reference sentence.
        h -> the list of words produced by splitting hypothesis sentence.
        d -> the matrix built when calculating the editing distance of h and r.
    """
    x = len(r)
    y = len(h)
    max_len = 3 * (x + y)

    alignlist = []
    align_ref = ""
    align_hyp = ""
    alignment = ""

    while True:
        if (x <= 0 and y <= 0) or (len(alignlist) > max_len):
            break
        elif x >= 1 and y >= 1 and d[x][y] == d[x - 1][y - 1] and r[x - 1] == h[y - 1]:
            align_hyp = " " + h[y - 1] + align_hyp
            align_ref = " " + r[x - 1] + align_ref
            alignment = " " * (len(r[x - 1]) + 1) + alignment
            alignlist.append("C")
            x = max(x - 1, 0)
            y = max(y - 1, 0)
        elif x >= 1 and y >= 1 and d[x][y] == d[x - 1][y - 1] + WER_COST_SUB:
            ml = max(len(h[y - 1]), len(r[x - 1]))
            align_hyp = " " + h[y - 1].ljust(ml) + align_hyp
            align_ref = " " + r[x - 1].ljust(ml) + align_ref
            alignment = " " + "S" + " " * (ml - 1) + alignment
            alignlist.append("S")
            x = max(x - 1, 0)
            y = max(y - 1, 0)
        elif y >= 1 and d[x][y] == d[x][y - 1] + WER_COST_INS:
            align_hyp = " " + h[y - 1] + align_hyp
            align_ref = " " + "*" * len(h[y - 1]) + align_ref
            alignment = " " + "I" + " " * (len(h[y - 1]) - 1) + alignment
            alignlist.append("I")
            x = max(x, 0)
            y = max(y - 1, 0)
        else:
            align_hyp = " " + "*" * len(r[x - 1]) + align_hyp
            align_ref = " " + r[x - 1] + align_ref
            alignment = " " + "D" + " " * (len(r[x - 1]) - 1) + alignment
            alignlist.append("D")
            x = max(x - 1, 0)
            y = max(y, 0)

    align_ref = align_ref[1:]
    align_hyp = align_hyp[1:]
    alignment = alignment[1:]

    return (
        alignlist[::-1],
        {"align_ref": align_ref, "align_hyp": align_hyp, "alignment": alignment},
    )


def param_groups_weight_decay(
    model: torch.nn.Module, weight_decay=1e-5, no_weight_decay_list=()
):
    no_weight_decay_list = set(no_weight_decay_list)
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if param.ndim <= 1 or name.endswith(".bias") or name in no_weight_decay_list:
            no_decay.append(param)
        else:
            decay.append(param)

    return [
        {"params": no_decay, "weight_decay": 0.0},
        {"params": decay, "weight_decay": weight_decay},
    ]


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


def tensor_text_to_video_metrics(sim_tensor, same_idx, top_k=[1, 5, 10]):
    if not torch.is_tensor(sim_tensor):
        sim_tensor = torch.tensor(sim_tensor)

    # Permute sim_tensor so it represents a sequence of text-video similarity matrices.
    # Then obtain the double argsort to position the rank on the diagonal
    stacked_sim_matrices = sim_tensor.permute(1, 0, 2)
    first_argsort = torch.argsort(stacked_sim_matrices, dim=-1, descending=True)
    second_argsort = torch.argsort(first_argsort, dim=-1, descending=False).squeeze()
    for i in range(len(second_argsort)):
        for pairs in same_idx:
            if i in pairs:
                for idx in pairs:
                    if second_argsort[i, idx] == 0:
                        second_argsort[i, i] = 0
            # if i == pairs[0]:
            #     if second_argsort[i,i] !=0 and second_argsort[i,pairs[1]] == 0:
            #         second_argsort[i,i] = 0
            #         # second_argsort[i,pairs[1]] = 1
            # if i == pairs[1]:
            #     if second_argsort[i,i] !=0 and second_argsort[i,pairs[0]] == 0:
            #         second_argsort[i,i] = 0

    second_argsort = second_argsort.unsqueeze(0)

    # Extracts ranks i.e diagonals
    ranks = torch.flatten(torch.diagonal(second_argsort, dim1=1, dim2=2))

    # Now we need to extract valid ranks, as some belong to inf padding values
    permuted_original_data = torch.flatten(torch.diagonal(sim_tensor, dim1=0, dim2=2))
    mask = ~torch.logical_or(
        torch.isinf(permuted_original_data), torch.isnan(permuted_original_data)
    )
    valid_ranks = ranks[mask]
    # A quick dimension check validates our results, there may be other correctness tests pending
    # Such as dot product localization, but that is for other time.
    # assert int(valid_ranks.shape[0]) ==  sum([len(text_dict[k]) for k in text_dict])
    if not torch.is_tensor(valid_ranks):
        valid_ranks = torch.tensor(valid_ranks)
    results = {
        f"R{k}": float(torch.sum(valid_ranks < k) * 100 / len(valid_ranks))
        for k in top_k
    }
    results["MedianR"] = float(torch.median(valid_ranks + 1))
    results["MeanR"] = float(np.mean(valid_ranks.numpy() + 1))
    results["Std_Rank"] = float(np.std(valid_ranks.numpy() + 1))
    results["MR"] = results["MedianR"]
    return results


def tensor_video_to_text_sim(sim_tensor):
    if not torch.is_tensor(sim_tensor):
        sim_tensor = torch.tensor(sim_tensor)
    # Code to avoid nans
    sim_tensor[sim_tensor != sim_tensor] = float("-inf")
    # Forms a similarity matrix for use with rank at k
    values, _ = torch.max(sim_tensor, dim=1, keepdim=True)
    return torch.squeeze(values).T


def compute_metrics(x, same_idx):
    sx = np.sort(-x, axis=1)
    sx_idx = np.argsort(-x, axis=1)

    for i in range(len(sx_idx)):
        for pairs in same_idx:
            if i in pairs:
                for idx in pairs:
                    if sx_idx[i, 0] == idx:
                        tmp = sx[i, 0]
                        sx[i, 0] = -x[i, i]
                        # sx[i,1] = tmp

            # if i == pairs[0]:
            #     if sx_idx[i,0] != i and sx_idx[i,0] == pairs[1]:
            #         tmp = sx[i,0]
            #         sx[i,0] = sx[i,1]
            #         sx[i,1] = tmp
            # if i == pairs[1]:
            #     if sx_idx[i,0] != i and sx_idx[i,0] == pairs[0]:
            #         tmp = sx[i,0]
            #         sx[i,0] = sx[i,1]
            #         sx[i,1] = tmp

    d = np.diag(-x)
    d = d[:, np.newaxis]

    ind = sx - d
    for i in range(len(ind)):
        if ind[i, 0] == 0:
            ind[i, :] = ind[i, :] + 1.0e-4
            ind[i, 0] = 0
    ind = np.where(ind == 0)
    ind = ind[1]
    metrics = {}
    metrics["R1"] = float(np.sum(ind == 0)) * 100 / len(ind)
    metrics["R5"] = float(np.sum(ind < 5)) * 100 / len(ind)
    metrics["R10"] = float(np.sum(ind < 10)) * 100 / len(ind)
    metrics["MR"] = np.median(ind) + 1
    metrics["MedianR"] = metrics["MR"]
    metrics["MeanR"] = np.mean(ind) + 1
    # metrics["cols"] = [int(i) for i in list(ind)]
    return metrics


def set_seed_llm(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.enabled = False
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.enabled = False


def set_seed_Cor(seed):
    # 仍然会引入随机性, 同样的随机种子跑出来的结果有差异
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def label_modify_P14T(data, root_path, mode):
    for _, content in data.items():
        content["imgs_path"] = content["name"] + ".mp4"
    save_dataset_file(f"{root_path}/labels_.{mode}", data)


def read_txt_file_to_list(file_path):

    result_list = []
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            result_list.append(line)
    return result_list


def clean_lang_tag(sentences, tag="zh_CN"):
    """
    移除句子中的特殊语言标签，例如 "zh_CN"
    :param sentences: list[str]
    :param tag: str, 默认 "zh_CN"
    :return: list[str]
    """
    cleaned = []
    for s in sentences:
        # 移除 tag 前后可能的空格
        s = re.sub(rf"\s*{tag}\s*", " ", s).strip()
        cleaned.append(s)
    return cleaned


# def post_preprocess(all_preds, all_refs):
#     formatted_pres = [
#         " ".join(list(r.replace(" ", "").replace("\n", ""))) for r in all_preds
#     ]
#     formatted_refs = [
#         " ".join(list(r.replace("，", ",").replace("？", "?").replace(" ", "")))
#         for r in all_refs
#     ]
#     return formatted_pres, formatted_refs


# TODO: 加一个self.bertscore
def bertscore(all_completions, all_references):
    from bert_score import BERTScorer

    bertscore = BERTScorer(model_type="distilbert-base-uncased")
    P, R, F1 = bertscore.score(all_completions, all_references)
    scores = F1.tolist()
    return scores


def remove_punctuation(text_list):
    """去除中文和英文标点符号"""
    # 定义中文和英文标点
    chinese_punct = (
        "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～、·《》“”‘’"
    )
    # chinese_punct = (
    #     "！｡。＂＃＄％＆＇（）＊＋－／：；＜＝＞＠［＼］＾＿｀｛｜｝～、·《》“”‘’"
    # )
    # all_punct = string.punctuation + chinese_punct
    all_punct = chinese_punct

    table = str.maketrans("", "", all_punct)
    return [t.translate(table) for t in text_list]


def buu_sl_label_modify(root_path):

    for mode in ["test", "dev","train"]:
        data_file = f"{root_path}/labels_pose_Standard_Split/{mode}.files"
        label_file = f"{root_path}/labels_pose_Standard_Split/{mode}.text"

        with open(data_file, 'r', encoding='utf-8') as f:
            sample_name = [line.strip() for line in f if line.strip()]

        with open(label_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        new_data = {}
        for i in range(len(sample_name)):
            name = sample_name[i].split('.')[0]
            new_data[name] = {'name': name, 'text': texts[i]}
        
        os.makedirs(f"{root_path}/label", exist_ok=True)
        save_dataset_file(f"{root_path}/label/label.{mode}", new_data)


if __name__ == "__main__":

    label_data = load_dataset_file("data/CSL_News/CSL-News_MMPose133_PoseText/label/llava_style.train")
    # print(len(label_data))
    # print(len(label_data.keys()))   # data/CSL_News/CSL-News_MMPose133_PoseText/pose

    npy_path = "data/CSL_News/CSL-News_MMPose133_PoseText/pose/" + label_data[0]["name"] + ".npy"
    data = np.load(npy_path)
    print(data)
    print("值域:", (np.min(data), np.max(data)))
    print()
    # new_state_dict = {}
    # UniSign_weight = torch.load(pretrained_ve, map_location="cpu")["model"]

    # model_structure = []
    # for key, value in UniSign_weight.items():
    #     model_structure.append(key)

    # with open("model_structure.json", "w") as f:
    #     json.dump(model_structure, f, indent=4)
        
    # overlapping_sample_list = []
    # for k, v in train_data.items():
    #     if v["text"] in test_text_dict:
    #         overlapping_sample = {}
    #         overlapping_sample[k] = v
    #         overlapping_sample_list.append(overlapping_sample)

    # test_sample_list = []
    # for k, v in test_data.items(): 
    #     overlapping_sample = {}
    #     overlapping_sample[k] = v["text"]
    #     test_sample_list.append(overlapping_sample)

    # save_json_data("overlapping_sample.json", overlapping_sample_list)
    # save_json_data("test_sample.json", test_sample_list)
    # print(len(train_data.keys()))     # test 971  dev 962  train 95888
    
    # print()
    # raw_data_demo = {k: raw_data[k] for k in list(raw_data)[:6]}
    # save_dataset_file("data/OpenASL_test.demo", raw_data_demo)
    # save_json_data("data/OpenASL_test_demo.json", raw_data_demo)

    # model_path = "SLT_SFT_RAG_Qwen3-8B_CSL"
    # model_path = "CSL_f2t_kpt_lr*2"
    # model_path = "SLT-R1-Qwen3-8B-CSL_base"
    # model_path = "SLT_SFT_RAG_Qwen3-8B_H2S_RDA"
    # model_path = "SLT-R1-Qwen3-8B-H2S_RAG_RDA"
    # model_path = "SLT_SFT_RAG_Qwen3-8B_CSL_Daily_PreinNews_dep_new"
    model_path = "SignRAG"
    tgt_pres_path = f"results/{model_path}/tmp_pres.txt"
    tgt_refs_path = f"results/{model_path}/tmp_refs.txt"

    tgt_pres = read_txt_file_to_list(tgt_pres_path)
    tgt_refs = read_txt_file_to_list(tgt_refs_path)

    # 清理
    # tgt_pres = clean_lang_tag(tgt_pres, tag="zh_CN")
    # tgt_refs = clean_lang_tag(tgt_refs, tag="zh_CN")

    # tgt_pres = remove_punctuation(tgt_pres)
    # tgt_refs = remove_punctuation(tgt_refs)

    # tgt_pres = [s + " 。" for s in tgt_pres]
    # tgt_refs = [s + " 。" for s in tgt_refs]

    # tgt_pres = [r.rstrip(" 。").rstrip("") for r in tgt_pres]
    # tgt_refs = [r.rstrip(" 。").rstrip("") for r in tgt_refs]

    metrics_dict = {}
    bleu_score = bleu(hypotheses=tgt_pres, references=tgt_refs, level="char" if "csl" in model_path.lower() else "word")
    rouge_score = rouge(hypotheses=tgt_pres, references=tgt_refs, level="char" if "csl" in model_path.lower() else "word")

    if "csl" in model_path.lower():
        tgt_pres = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in tgt_pres]
        tgt_refs = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in tgt_refs]
        # tgt_refs = [' '.join(list(r.replace("，", ',').replace("？","?").replace(" ",''))) for r in tgt_refs]

    # wer_results = wer_list(hypotheses=tgt_pres, references=tgt_refs)
    # print("WER: {:.2f} %".format(wer_results["wer"]))   

    metrics_dict["Bleu_1"] = bleu_score["bleu1"]
    metrics_dict["Bleu_2"] = bleu_score["bleu2"]
    metrics_dict["Bleu_3"] = bleu_score["bleu3"]
    metrics_dict["Bleu_4"] = bleu_score["bleu4"]
    metrics_dict["ROUGE_L"] = rouge_score

    # metrics_dict["chrF"] = chrf(tgt_refs, tgt_pres)
    # # print("chrF: {:.2f} ".format(metrics_dict["chrF"]))
    # metrics_dict["BLERT"] = blert_bertscore(
    #     references=tgt_refs,
    #     hypotheses=tgt_pres,
    #     lang="zh",
    #     model_type="bert-base-chinese",
    #     device="cuda",
    #     batch_size=32)
    
    print(metrics_dict)
    bleu_score_uni, rouge_score_uni = translation_performance(tgt_refs, tgt_pres)
    print(f"Uni-Sign BLEU:{bleu_score_uni}, ROUGE:{rouge_score_uni}")


"""
为什么 我们bleu-4能到25-26, 但是wer这么高 70+ ?  而Uni-Sign中的结果是 bleu-4 25-26, wer 差不多也是26左右
因为人家计算Wer时, GT是gloss!


protobuf==4.25.8
"""