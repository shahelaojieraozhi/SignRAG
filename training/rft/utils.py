import gzip
import io
import json
import math
import os
import pickle
import random
from collections import OrderedDict
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as nnf

# from torchtext.vocab import build_vocab_from_iterator
from metrics import Rouge, sacrebleu
import string
import re
from rouge import Rouge as SLT_Rouge

# Qwen3 thinking delimiters are added tokens but not in all_special_ids, so
# skip_special_tokens=True still leaves them in decoded text.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_qwen_thinking(text: Union[str, None]) -> Union[str, None]:
    """Remove Qwen3 ``<think>...</think>`` (incl. unclosed) from decoded text."""
    if text is None:
        return None
    text = _THINK_BLOCK_RE.sub("", text)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def strip_qwen_thinking_batch(texts: List[str]) -> List[str]:
    return [strip_qwen_thinking(t) for t in texts]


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


def collate_slt_visual(src_batch, pad_token_id, use_flex_visual_encoder=False):
    """Pad skeleton/feature sequences and build attention masks.

    Returns:
        images: Tensor [B, T, D] (feature) or dict for Visual_Encoder_flex
        image_padding_mask: LongTensor [B, T']
        padded_len: int temporal length after padding (for face/off feat align)
    """
    src_length_batch = torch.tensor([len(s) for s in src_batch], dtype=torch.long)
    left_pad = 4
    batch_max_length = int(src_length_batch.max())

    if use_flex_visual_encoder:
        video_length = torch.LongTensor(
            [int(math.ceil(float(l) / 4.0) * 4 + 8) for l in src_length_batch]
        )
        conv_right_pad = (
            int(math.ceil(batch_max_length / 4.0)) * 4 - batch_max_length + 4
        )
        batch_max_length = batch_max_length + left_pad + conv_right_pad
        padded = []
        for sample in src_batch:
            extra = batch_max_length - len(sample) - left_pad
            rest = sample.shape[1:]
            padded.append(
                torch.cat(
                    [
                        sample[0][None].expand(left_pad, *rest),
                        sample,
                        sample[-1][None].expand(extra, *rest),
                    ],
                    dim=0,
                )
            )
        stacked = torch.stack(padded, dim=0)
        src_length_batch = video_length
    else:
        video_length = torch.LongTensor([int(l) + 8 for l in src_length_batch])
        conv_right_pad = 4
        batch_max_length = batch_max_length + left_pad + conv_right_pad
        padded = []
        for sample in src_batch:
            extra = batch_max_length - len(sample) - left_pad
            rest = sample.shape[1:]
            padded.append(
                torch.cat(
                    [
                        sample[0][None].expand(left_pad, *rest),
                        sample,
                        sample[-1][None].expand(extra, *rest),
                    ],
                    dim=0,
                )
            )
        stacked = torch.stack(padded, dim=0)
        src_length_batch = video_length

    src_length_batch_tmp = (src_length_batch / 4 - 2).int()
    mask_gen = []
    for i in src_length_batch_tmp:
        mask_gen.append(torch.ones([int(i)]) + 7)
    mask_gen = torch.nn.utils.rnn.pad_sequence(
        mask_gen, padding_value=pad_token_id, batch_first=True
    )
    image_padding_mask = (mask_gen != pad_token_id).long()

    if use_flex_visual_encoder:
        images = {
            "input_ids": stacked,
            "src_length_batch": src_length_batch,
            "img_mask": image_padding_mask,
        }
    else:
        images = stacked
    return images, image_padding_mask, batch_max_length


def move_images_to_device(images, device):
    if isinstance(images, dict):
        return {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in images.items()
        }
    if images is None:
        return None
    return images.to(device)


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


def translation_performance(txt_ref, txt_hyp):
    # rouge package raises ValueError("Hypothesis is empty."); keep length aligned.
    txt_hyp = [h if (h is not None and str(h).strip() != "") else " " for h in txt_hyp]
    txt_ref = [r if (r is not None and str(r).strip() != "") else " " for r in txt_ref]
    rouge=SLT_Rouge()
    scores = rouge.get_scores(txt_hyp, txt_ref, avg=True)
    scores['rouge-l']['f'] = scores['rouge-l']['f']*100
    
    tokenizer_args = '13a'
    # print('Signature: BLEU+case.mixed+numrefs.1+smooth.exp+tok.%s+version.1.4.2' % tokenizer_args)
    sableu_dict = sableu(references=txt_ref, hypotheses=txt_hyp, tokenizer=tokenizer_args)
    return sableu_dict, float(scores['rouge-l']['f'])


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


if __name__ == "__main__":
    # raw_data = load_dataset_file("/share/datasets/SLT/OpenASL/features/feature.train")
    # print(len(raw_data.keys()))     # test 971  dev 962  train 95888
    # print()
    # raw_data_demo = {k: raw_data[k] for k in list(raw_data)[:6]}
    # save_dataset_file("data/OpenASL_test.demo", raw_data_demo)
    # save_json_data("data/OpenASL_test_demo.json", raw_data_demo)

    """label_modify_P14T"""
    # mode = "train"
    # root_path = "/share/raozhi/slt/C2RL/data/P14T"
    # data = load_dataset_file(
    #     f"{root_path}/labels.{mode}"
    # )  # imgs_path is images not video.
    # label_modify_P14T(data, root_path, mode)

    # if De,En level="word", other level="char"
    # eval
    # tgt_pres_path = "/share/raozhi/slt/GFVLM_offline/results/results/CSL_f2t_kpt/tmp_pres.txt"
    # tgt_refs_path = "/share/raozhi/slt/GFVLM_offline/results/results/CSL_f2t_kpt/tmp_refs.txt"
    # tgt_pres_path = "/share/raozhi/slt/GFVLM_offline/results/CSL_SMUB_Qwen3-8B_lr_best/tmp_pres.txt"
    # tgt_refs_path = "/share/raozhi/slt/GFVLM_offline/results/CSL_SMUB_Qwen3-8B_lr_best/tmp_refs.txt"
    # tgt_pres_path = "/share/raozhi/slt/GFVLM_GRPO/results/H2S_Qwen3-8B_re/tmp_pres.txt"
    # tgt_refs_path = "/share/raozhi/slt/GFVLM_GRPO/results/H2S_Qwen3-8B_re/tmp_refs.txt"
    # tgt_pres_path = "/share/raozhi/slt/GFVLM_GRPO/results/ASL_llava_Qwen3-8B_/tmp_pres.txt"
    # tgt_refs_path = "/share/raozhi/slt/GFVLM_GRPO/results/ASL_llava_Qwen3-8B_/tmp_refs.txt"
    tgt_pres_path = "results/SLT-R1-Qwen3-8B-CSL_PreinNews/tmp_pres.txt"
    tgt_refs_path = "results/SLT-R1-Qwen3-8B-CSL_PreinNews/tmp_refs.txt"
    tgt_pres = read_txt_file_to_list(tgt_pres_path)
    tgt_refs = read_txt_file_to_list(tgt_refs_path)

    # 清理
    # tgt_pres = clean_lang_tag(tgt_pres, tag="zh_CN")
    # tgt_refs = clean_lang_tag(tgt_refs, tag="zh_CN")

    # tgt_pres = remove_punctuation(tgt_pres)
    # tgt_refs = remove_punctuation(tgt_refs)

    # tgt_pres = [s + " 。" for s in tgt_pres]
    # tgt_refs = [s + " 。" for s in tgt_refs]

    metrics_dict = {}
    bleu_score = bleu(hypotheses=tgt_pres, references=tgt_refs, level="char" if "CSL" in tgt_refs_path else "word")
    rouge_score = rouge(hypotheses=tgt_pres, references=tgt_refs, level="char" if "CSL" in tgt_refs_path else "word")
    metrics_dict["Bleu_1"] = bleu_score["bleu1"]
    metrics_dict["Bleu_2"] = bleu_score["bleu2"]
    metrics_dict["Bleu_3"] = bleu_score["bleu3"]
    metrics_dict["Bleu_4"] = bleu_score["bleu4"]
    metrics_dict["ROUGE_L"] = rouge_score
    print(f"C2RL metrics_dict:{metrics_dict}")


    # tgt_pres = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in tgt_pres]
    # tgt_refs = [' '.join(list(r.replace(" ",''))) for r in tgt_refs]
    
    bleu_score_uni, rouge_score_uni = translation_performance(tgt_refs, tgt_pres)
    print(f"Uni-Sign BLEU:{bleu_score_uni}, ROUGE:{rouge_score_uni}")
    print()

    # C2RL metrics_dict:{'Bleu_1': 32.63766480998378, 'Bleu_2': 21.798688872918063, 'Bleu_3': 15.751709389671666, 'Bleu_4': 11.829170558825025, 'ROUGE_L': 29.629569441794683}
    # Uni-Sign BLEU:{'bleu1': 38.060498951954294, 'bleu2': 24.417421569244954, 'bleu3': 17.41377243711484, 'bleu4': 13.02160691397577}, ROUGE:33.08718339001408