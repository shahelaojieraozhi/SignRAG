import copy
import os
import random
from datetime import datetime
import shutil
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import tokenizers
import torch
import transformers
import wandb
import yaml
from packaging import version
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from torch.cuda.amp import autocast as autocast
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers.trainer import ALL_LAYERNORM_LAYERS, get_parameter_names

import utils as utils
from llava import conversation as conversation_lib
from llava.constants import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                             DEFAULT_IMAGE_TOKEN, IGNORE_INDEX,
                             IMAGE_TOKEN_INDEX)
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from llava.model.language_model.llava_qwen import LlavaQwen3ForCausalLM

warnings.filterwarnings("ignore")
# warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')

# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 10086))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as _:
#     pass

os.environ["TOKENIZERS_PARALLELISM"] = "false"
IS_TOKENIZER_GREATER_THAN_0_14 = version.parse(tokenizers.__version__) >= version.parse(
    "0.14"
)


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")  # noqa: F811
    tune_mm_mlp_adapter: bool = field(default=False)
    mm_vision_select_layer: Optional[int] = field(
        default=-1
    )  # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default="linear")
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_patch_merge_type: Optional[str] = field(default="flat")
    mm_vision_select_feature: Optional[str] = field(default="patch")
    mm_fea_size: int = 512
    lora_modules: str = field(default="q_proj,v_proj")    # vicuna
    # lora_modules: str = field(default="q_proj,v_proj,k_proj,o_proj,gate_proj,up_proj,down_proj")  # qwen
    pretrained_ve: str = field(default="results/H2S_S2T/best_model.pth")
    v_init_model: str = "pretrained_models/mytran_H2S_512"
    use_flex_visual_encoder: bool = field(
        default=False,
        metadata={
            "help": "False: Visual_Encoder (precomputed features). "
            "True: Visual_Encoder_flex (keypoint CoSign1s). Default matches train_llava.py."
        },
    )
    freeze_slt_vision: bool = field(
        default=False,
        metadata={
            "help": "True: 冻结整个 slt_vision(视觉编码器)参数(requires_grad=False), 只训 LoRA/projector 等; "
            "False(默认): slt_vision 端到端可训练, 与原行为一致。"
        },
    )


@dataclass
class DataArguments:
    data_path_prefix: str = field(default=None, metadata={"help": "Path to the training data."})
    is_multimodal: bool = False
    image_aspect_ratio: str = "square"
    image_feature_path: Optional[str] = field(default=None)
    infer_batch_size: int = field(default=16)  # 8   # 2
    infer_num_workers: int = field(default=8)  # 6



@dataclass
class TrainingArguments(transformers.TrainingArguments):
    freeze_mm_mlp_adapter: bool = field(default=False)
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.3  # [0.1 ~ 0.3]    0.05
    lora_bias: str = "none"
    local_rank: int = field(default=0)
    config_path: str = field(default="")
    mode: str = field(default="train")
    beam_size: int = field(default=5)
    torch_dtype: str = field(default="fp16")
    llm_backbone: str = field(default=None)
    llm_pad_token: str = field(default=None)
    debug_mode: bool = field(default=False)


def _build_qwen_chat_prompt(tokenizer, model_version: str, system_prompt: str, instruction: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


# Llama-3.1 special token ids (official tokenizer / config).
LLAMA_3_1_PAD_TOKEN_IDS = {
    "end_of_text": 128001,  # <|end_of_text|>
    "eot": 128009,  # <|eot_id|>  (turn delimiter / EOS)
    "pad": 128004,  # <|finetune_right_pad_id|>
}
# These appear inside real chat turns; using them as pad makes
# attention_mask = input_ids.ne(pad_id) zero-out every turn boundary,
# so the model never learns to emit <|eot_id|> and generation loops.
_LLAMA_3_1_UNSAFE_PAD_TOKENS = frozenset({"eot", "end_of_text"})


def _configure_llama_3_1_pad_token(tokenizer, model, training_args) -> None:
    """Set Llama-3.1 pad token. Must be dedicated pad id, not <|eot_id|>."""
    pad_name = training_args.llm_pad_token or "pad"
    if pad_name in _LLAMA_3_1_UNSAFE_PAD_TOKENS:
        if training_args.local_rank in (0, "0", None):
            print(
                f"[WARNING] llm_pad_token={pad_name!r} equals a chat delimiter "
                f"(id={LLAMA_3_1_PAD_TOKEN_IDS[pad_name]}). "
                "DataCollator attention_mask would mask all turn boundaries and "
                "cause severe generation repetition. Forcing llm_pad_token='pad' "
                "(id=128004, <|finetune_right_pad_id|>)."
            )
        pad_name = "pad"
    if pad_name not in LLAMA_3_1_PAD_TOKEN_IDS:
        raise ValueError(
            f"Unknown llm_pad_token for llama_3_1: {training_args.llm_pad_token!r}. "
            f"Choose from {sorted(LLAMA_3_1_PAD_TOKEN_IDS)}"
        )

    pad_id = LLAMA_3_1_PAD_TOKEN_IDS[pad_name]
    tokenizer.pad_token_id = pad_id
    # Keep string form in sync (needed by some HF decode / generate paths).
    if tokenizer.pad_token is None or tokenizer.convert_tokens_to_ids(tokenizer.pad_token) != pad_id:
        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(pad_id)

    model.config.pad_token_id = pad_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = pad_id
        # Prefer the official multi-eos list so generation stops on eot / eom / end_of_text.
        if model.generation_config.eos_token_id is None:
            model.generation_config.eos_token_id = [128001, 128008, 128009]

    if training_args.local_rank in (0, "0", None):
        print(
            f"Llama 3.1 pad token: {pad_name} (id={pad_id}); "
            f"eos_token_id={getattr(model.generation_config, 'eos_token_id', tokenizer.eos_token_id)}"
        )


def _resolve_generate_eos_token_id(model, tokenizer):
    """Prefer generation_config eos (often a list) over config.eos_token_id."""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        return gen_cfg.eos_token_id
    cfg_eos = getattr(model.config, "eos_token_id", None)
    if cfg_eos is not None:
        return cfg_eos
    return tokenizer.eos_token_id


def log_training_dialog_template(
    model_version: str,
    train_sample: dict,
    infer_sample: dict,
    data_args,
    tokenizer,
    torch_dtype=None,
    lora_modules=None,
    num_train: Optional[int] = None,
    num_dev: Optional[int] = None,
    num_test: Optional[int] = None,
    log_dir: str = "logs",
) -> str:
    """Write training/inference system prompts and dialog templates to logs/log_{time}.txt."""
    dataset_name = conversation_lib.infer_dataset_from_paths(
        data_path_prefix=data_args.data_path_prefix,
        image_feature_path=data_args.image_feature_path,
    )
    prompt_lang = conversation_lib.dataset_prompt_language(dataset_name)

    train_sources = preprocess_multimodal(
        copy.deepcopy([train_sample["conversations"]]), data_args
    )
    train_source = train_sources[0]
    train_instruction = train_source[0]["value"]

    infer_sources = preprocess_multimodal(
        copy.deepcopy([infer_sample["conversations"]]), data_args
    )
    infer_instruction = infer_sources[0][0]["value"]

    qwen_variants = {"qwen", "qwen_rag", "qwen_rag_dep"}
    llama_variants = {"llama_3_1", "llama_3_1_rag", "llama_3_1_rag_dep", "llama_3"}
    if model_version in qwen_variants:
        train_system = conversation_lib.get_qwen_system_for_version(
            model_version,
            dataset_name=dataset_name,
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        infer_system = conversation_lib.get_qwen_system_for_version(
            model_version,
            dataset_name=dataset_name,
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        train_full_prompt = _build_qwen_chat_prompt(
            tokenizer, model_version, train_system, train_instruction
        )
        infer_full_prompt = _build_qwen_chat_prompt(
            tokenizer, model_version, infer_system, infer_instruction
        )
    elif model_version in llama_variants:
        train_system = conversation_lib.get_llama_system_for_version(
            model_version,
            dataset_name=dataset_name,
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        infer_system = conversation_lib.get_llama_system_for_version(
            model_version,
            dataset_name=dataset_name,
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        train_full_prompt = _build_qwen_chat_prompt(
            tokenizer, model_version, train_system, train_instruction
        )
        infer_full_prompt = _build_qwen_chat_prompt(
            tokenizer, model_version, infer_system, infer_instruction
        )
    else:
        train_system = conversation_lib.default_conversation.system
        infer_system = train_system
        conv = conversation_lib.default_conversation.copy()
        role_map = {"human": conv.roles[0], "gpt": conv.roles[1]}
        conv.messages = []
        for sentence in train_source:
            role = role_map[sentence["from"]]
            conv.append_message(role, sentence["value"])
        train_full_prompt = conv.get_prompt()
        infer_full_prompt = train_full_prompt

    setup_lines = ["[Training setup]"]
    if torch_dtype is not None:
        setup_lines.append(f"Training torch type: {torch_dtype}")
    if lora_modules is not None:
        setup_lines.append(f"Target Modules of LoRA: {lora_modules}")
    else:
        setup_lines.append("LoRA: disabled")
    if num_train is not None:
        setup_lines.append(f"Number of samples (train): {num_train}")
    if num_dev is not None:
        setup_lines.append(f"Number of samples (dev): {num_dev}")
    if num_test is not None:
        setup_lines.append(f"Number of samples (test): {num_test}")

    lines = [
        "[Training log] (logged once at train start)",
        *setup_lines,
        "-" * 80,
        "[Dialog template]",
        f"version: {model_version}",
        f"dataset: {dataset_name}",
        f"prompt_language: {prompt_lang}",
        "-" * 80,
        "[Training system prompt]",
        train_system,
        "-" * 80,
        "[Inference system prompt]",
        infer_system,
        "-" * 80,
        "[Training instruction] (first train sample)",
        train_instruction,
        "-" * 80,
        "[Full training prompt]",
        train_full_prompt,
        "-" * 80,
        "[Inference instruction] (first test sample)",
        infer_instruction,
        "-" * 80,
        "[Full inference prompt]",
        infer_full_prompt,
        "=" * 80,
    ]
    content = "\n".join(lines) + "\n"

    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%y%m%d%H%M")
    log_path = os.path.join(log_dir, f"log_{ts}.txt")
    if os.path.exists(log_path):
        ts = datetime.now().strftime("%y%m%d%H%M%S")
        log_path = os.path.join(log_dir, f"log_{ts}.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[Dialog template] saved to {os.path.abspath(log_path)}")
    return log_path




def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: v for k, v in to_return.items()}
    return to_return


# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: v for k, v in to_return.items()}
    return to_return


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict,
    tokenizer,
    model,
):
    """Resize tokenizer and embedding.

    Note: This is the un-optimized version that may make your embedding size not be divisible(可整除的) by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(
        special_tokens_dict
    )  # out_features of model is 128256
    model.resize_token_embeddings(
        len(tokenizer)
    )  # out_features of model is 128258 (add pad and unk)

    if num_new_tokens > 0:
        input_embeddings = (
            model.get_input_embeddings().weight.data
        )  # Embedding(128258, 4096)
        output_embeddings = (
            model.get_output_embeddings().weight.data
        )  # Linear(in_features=4096, out_features=128258, bias=False)

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )  # torch.Size([1, 4096])
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )  # torch.Size([1, 4096])

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def preprocess_multimodal(sources: Sequence[str], data_args: DataArguments) -> Dict:
    """
    Standardize your input data.
    make <image> to the front of the sentence, become this format: <image>\n sentence.
    """
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            # It make <image> to the front of the sentence, become this format: <image>\n xxx.
            if DEFAULT_IMAGE_TOKEN in sentence["value"]:
                sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, "").strip()
                sentence["value"] = DEFAULT_IMAGE_TOKEN + "\n" + sentence["value"]
                sentence["value"] = sentence["value"].strip()
                if "mmtag" in conversation_lib.default_conversation.version:
                    sentence["value"] = sentence["value"].replace(
                        DEFAULT_IMAGE_TOKEN,
                        "<Image>" + DEFAULT_IMAGE_TOKEN + "</Image>",
                    )
            replace_token = DEFAULT_IMAGE_TOKEN
            if data_args.mm_use_im_start_end:
                replace_token = (
                    DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
                )
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, replace_token)

    return sources


def preprocess_plain(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        assert len(source) == 2
        assert DEFAULT_IMAGE_TOKEN in source[0]["value"]
        source[0]["value"] = DEFAULT_IMAGE_TOKEN
        conversation = (
            source[0]["value"]
            + source[1]["value"]
            + conversation_lib.default_conversation.sep
        )
        conversations.append(conversation)
    # tokenize conversations
    input_ids = [
        tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
        for prompt in conversations
    ]
    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        tokenized_len = len(tokenizer_image_token(source[0]["value"], tokenizer))
        target[:tokenized_len] = IGNORE_INDEX

    return dict(input_ids=input_ids, labels=targets)


# fix: add qwen2
def preprocess_qwen(
    sources, tokenizer: transformers.PreTrainedTokenizer, has_image: bool = False
) -> Dict:
    # print('-----preprocess_qwen_2-------')
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    conversations[0] += tokenizer.eos_token
    # Tokenize conversations
    if has_image:
        input_ids = torch.stack(
            [
                tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
                for prompt in conversations
            ],
            dim=0,
        )
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.QWEN

    # Mask targets
    seg = "assistant\n"  #
    for conversation, target in zip(conversations, targets):
        parts = conversation.split(seg)
        instruct = parts[0] + seg
        instruction_len = len(tokenizer_image_token(instruct, tokenizer))
        target[:instruction_len] = IGNORE_INDEX

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_v1(
    sources, tokenizer: transformers.PreTrainedTokenizer, has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()  # llava source code arrive here
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}  # 'USER' 和 'ASSISTANT'

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack(
            [
                tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
                for prompt in conversations
            ],
            dim=0,
        )
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "  # sep = ' ASSISTANT: '
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)  # conv.sep2='</s>'
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))  #
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            if i != 0 and not tokenizer.legacy and IS_TOKENIZER_GREATER_THAN_0_14:
                round_len -= 1
                instruction_len -= 1

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_llama3_(
    sources, tokenizer: transformers.PreTrainedTokenizer, has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack(
            [
                tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
                for prompt in conversations
            ],
            dim=0,
        )
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()
    assert conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_3

    # Mask targets
    sep = (
        conv.sep + "<|start_header_id|>" + conv.roles[1] + "<|end_header_id|>\n\n"
    )  # 用于分开que1与ans1, split后最后一个为''

    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep)
        re_rounds = [conv.sep.join(rounds[:3])]
        for conv_idx in range(3, len(rounds), 2):
            re_rounds.append(
                conv.sep.join(rounds[conv_idx : conv_idx + 2])
            )  # re_rounds: [system-que1-ans1, que2-ans2, ...]

        cur_len = 0
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(re_rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(
                    tokenizer_image_token(rou, tokenizer)
                )  # + 1        # 整个问答的长度
                instruction_len = len(
                    tokenizer_image_token(parts[0], tokenizer)
                )  # que 的长度
            else:
                round_len = len(tokenizer(rou).input_ids) + 1
                instruction_len = len(tokenizer(parts[0]).input_ids)

            if i > 0:
                round_len += 1
                instruction_len += 1

            target[cur_len : cur_len + instruction_len] = (
                IGNORE_INDEX  # 将问题部分置-100
            )
            cur_len += round_len
        cur_len += 1
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_llama_3(
    sources, tokenizer: transformers.PreTrainedTokenizer, has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack(
            [
                tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
                for prompt in conversations
            ],
            dim=0,
        )
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    # remove the first bos token
    if input_ids[0][0] == input_ids[0][1] == tokenizer.bos_token_id:
        input_ids = input_ids[:, 1:]
    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_3

    # Mask targets

    sep = "<|start_header_id|>" + conv.roles[1] + "<|end_header_id|>" + "\n\n"
    # sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        # total_len = int(target.ne(tokenizer.pad_token_id).sum())
        total_len = int(target.shape[0])

        rounds = conversation.split(conv.tokenizer.eos_token)
        rounds = [rounds[0]] + [
            rounds[idx] + rounds[idx + 1] for idx in range(1, len(rounds) - 1, 2)
        ]

        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2 and i != 0:
                break

            if i == 0:
                round_len = len(tokenizer(rou, add_special_tokens=False).input_ids)
                instruction_len = len(
                    tokenizer(rou, add_special_tokens=False).input_ids
                )

            else:
                parts[0] += sep
                if has_image:
                    round_len = len(tokenizer_image_token(rou, tokenizer)) + 1
                    instruction_len = len(tokenizer_image_token(parts[0], tokenizer))
                else:
                    round_len = len(tokenizer(rou).input_ids) + 1
                    instruction_len = len(tokenizer(parts[0]).input_ids)

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX
            cur_len += round_len

        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_llama_3_1(
    sources, tokenizer: transformers.PreTrainedTokenizer, has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    def tokenize_prompt(prompt):
        if has_image:
            token_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
        else:
            token_ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
        if (
            token_ids.numel() > 1
            and token_ids[0] == tokenizer.bos_token_id
            and token_ids[1] == tokenizer.bos_token_id
        ):
            token_ids = token_ids[1:]
        return token_ids[: tokenizer.model_max_length]

    batch_input_ids = []
    batch_labels = []
    for source_idx, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            source = source[1:]

        messages = [{"role": "system", "content": conv.system}]
        for message_idx, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[message_idx % 2], f"{source_idx}"
            messages.append({"role": role, "content": sentence["value"]})

        full_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        input_ids = tokenize_prompt(full_prompt)
        labels = torch.full_like(input_ids, IGNORE_INDEX)

        for message_idx, message in enumerate(messages):
            if message["role"] != conv.roles[1]:
                continue
            assistant_prefix = tokenizer.apply_chat_template(
                messages[:message_idx], tokenize=False, add_generation_prompt=True
            )
            assistant_end = tokenizer.apply_chat_template(
                messages[: message_idx + 1],
                tokenize=False,
                add_generation_prompt=False,
            )
            start = min(len(tokenize_prompt(assistant_prefix)), len(input_ids))
            end = min(len(tokenize_prompt(assistant_end)), len(input_ids))
            if end > start:
                labels[start:end] = input_ids[start:end]

        batch_input_ids.append(input_ids)
        batch_labels.append(labels)

    input_ids = pad_sequence(
        batch_input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
    )
    labels = pad_sequence(
        batch_labels, batch_first=True, padding_value=IGNORE_INDEX
    )
    return dict(input_ids=input_ids, labels=labels)


def preprocess(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
) -> Dict:
    """
    Given a list of sources, each is a conversation list. This transform:
    1. Add signal '### ' at the beginning each sentence, with end signal '\n';
    2. Concatenate conversations together;
    3. Tokenize the concatenated conversation;
    4. Make a deepcopy as the target. Mask human words with IGNORE_INDEX.
    """
    if (
        conversation_lib.default_conversation.sep_style
        == conversation_lib.SeparatorStyle.PLAIN
    ):
        return preprocess_plain(sources, tokenizer)

    if (
        conversation_lib.default_conversation.sep_style
        == conversation_lib.SeparatorStyle.LLAMA_3
    ):
        return preprocess_llama_3(sources, tokenizer, has_image=has_image)
    if (
        conversation_lib.default_conversation.sep_style
        == conversation_lib.SeparatorStyle.LLAMA_3_1
    ):
        return preprocess_llama_3_1(sources, tokenizer, has_image=has_image)

    if conversation_lib.default_conversation.version.startswith("v1"):
        return preprocess_v1(sources, tokenizer, has_image=has_image)

    if conversation_lib.default_conversation.version == "llama3":
        # return preprocess_llama3(sources, tokenizer, has_image=has_image)
        return preprocess_llama3_(sources, tokenizer, has_image=has_image)
        # return preprocess_llama3_(sources, tokenizer, has_image=has_image)

    # fix: add qwen2
    if conversation_lib.default_conversation.version.startswith("qwen"):
        # print('--qwen_v2--')
        return preprocess_qwen(sources, tokenizer, has_image=has_image)

    # add end signal and concatenate together
    conversations = []
    for source in sources:
        header = f"{conversation_lib.default_conversation.system}\n\n"
        conversation = _add_speaker_and_signal(header, source)
        conversations.append(conversation)

    # tokenize conversations
    def get_tokenize_len(prompts):
        return [len(tokenizer_image_token(prompt, tokenizer)) for prompt in prompts]

    if has_image:
        input_ids = [
            tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
            for prompt in conversations
        ]
    else:
        conversations_tokenized = _tokenize_fn(conversations, tokenizer)
        input_ids = conversations_tokenized["input_ids"]

    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        if has_image:
            tokenized_lens = get_tokenize_len([header] + [s["value"] for s in source])
        else:
            tokenized_lens = _tokenize_fn(
                [header] + [s["value"] for s in source], tokenizer
            )["input_ids_lens"]
        speakers = [sentence["from"] for sentence in source]
        _mask_targets(target, tokenized_lens, speakers)

    return dict(input_ids=input_ids, labels=targets)


def _add_speaker_and_signal(header, source, get_conversation=True):
    """Add speaker and start/end signal on each round."""
    BEGIN_SIGNAL = "### "
    END_SIGNAL = "\n"
    conversation = header
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "human":
            from_str = conversation_lib.default_conversation.roles[0]
        elif from_str.lower() == "gpt":
            from_str = conversation_lib.default_conversation.roles[1]
        else:
            from_str = "unknown"
        sentence["value"] = (
            BEGIN_SIGNAL + from_str + ": " + sentence["value"] + END_SIGNAL
        )
        if get_conversation:
            conversation += sentence["value"]
    conversation += BEGIN_SIGNAL
    return conversation


def _tokenize_fn(
    strings: Sequence[str], tokenizer: transformers.PreTrainedTokenizer
) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        )
        for text in strings
    ]
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def _mask_targets(target, tokenized_lens, speakers):
    # cur_idx = 0
    cur_idx = tokenized_lens[0]
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "human":
            target[cur_idx + 2 : cur_idx + tokenized_len] = IGNORE_INDEX
        cur_idx += tokenized_len


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {
        k: t
        for k, t in named_params
        if any(key_match in k for key_match in keys_to_match)
    }
    to_return = {k: v.cpu() for k, v in to_return.items()}
    return to_return


def safe_save_model_for_hf_trainer(model, model_args, training_args, output_dir: str):
    """Collects the state dict and dump to disk."""

    if getattr(model_args, "tune_mm_mlp_adapter", False):
        # Only save Adapter
        keys_to_match = ["mm_projector"]
        if getattr(model_args, "use_im_start_end", False):
            keys_to_match.extend(["embed_tokens", "embed_in"])

        weight_to_save = get_mm_adapter_state_maybe_zero_3(
            model.named_parameters(), keys_to_match
        )

        current_folder = output_dir.split("/")[-1]
        parent_folder = os.path.dirname(output_dir)
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            mm_projector_folder = os.path.join(parent_folder, "mm_projector")
            os.makedirs(mm_projector_folder, exist_ok=True)
            torch.save(
                weight_to_save,
                os.path.join(mm_projector_folder, f"{current_folder}.bin"),
            )
        return


def bulid_ols(model, config, training_args):
    """Build AdamW/SGD + cosine scheduler.

    Param groups:
      - non-projector (LoRA / slt_vision / ...): default lr = training.learning_rate
      - mm_projector: lr = training.vl_learning_rate
    """
    opt_model = model
    decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    projector_parameters = [
        name for name, _ in opt_model.named_parameters() if "mm_projector" in name
    ]
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in opt_model.named_parameters()
                if (
                    n in decay_parameters
                    and n not in projector_parameters
                    and p.requires_grad
                )
            ],
            "weight_decay": config["training"]["weight_decay"],
        },
        {
            "params": [
                p
                for n, p in opt_model.named_parameters()
                if (
                    n not in decay_parameters
                    and n not in projector_parameters
                    and p.requires_grad
                )
            ],
            "weight_decay": 0.0,
        },
        {
            "params": [
                p
                for n, p in opt_model.named_parameters()
                if (
                    n in decay_parameters
                    and n in projector_parameters
                    and p.requires_grad
                )
            ],
            "weight_decay": config["training"]["weight_decay"],
            "lr": config["training"]["vl_learning_rate"],
        },
        {
            "params": [
                p
                for n, p in opt_model.named_parameters()
                if (
                    n not in decay_parameters
                    and n in projector_parameters
                    and p.requires_grad
                )
            ],
            "weight_decay": 0.0,
            "lr": config["training"]["vl_learning_rate"],
        },
    ]

    optimizers = dict(
        SGD=torch.optim.SGD(
            optimizer_grouped_parameters,
            lr=config["training"]["learning_rate"],
            momentum=0.9,
            nesterov=True,
        ),
        Adam=torch.optim.Adam(
            # params,
            optimizer_grouped_parameters,
            betas=config["training"]["betas"],
            eps=config["training"]["eps"],
        ),
        AdamW=torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=config["training"]["learning_rate"],  # 上面没定义，默认就用这个
            betas=config["training"]["betas"],
            eps=config["training"]["eps"],
        ),
    )
    optimizer = optimizers[config["training"]["optimizer"]]

    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        eta_min=config["training"]["learning_rate_min"],
        T_max=config["training"]["epoch_num"],
    )
    scheduler2 = torch.optim.lr_scheduler.LinearLR(
        optimizer=optimizer,
        start_factor=0.1,
        end_factor=1,
        total_iters=int(config["training"]["epoch_num"] * 0.1),
    )
    scheduler = torch.optim.lr_scheduler.ChainedScheduler([scheduler2, scheduler1])

    return optimizer, scheduler


def dev_epoch(dev_dataloader, model):
    model.eval()
    epoch_loss = 0
    for sample_batch in dev_dataloader:
        with torch.no_grad():
            output = model(**sample_batch, use_cache=False)
            loss = output["loss"]
            epoch_loss += loss.item() / len(dev_dataloader)

    return epoch_loss


def train_epoch(train_dataloader, model, config, optimizer, epoch, epoch_num):
    model.train()
    epoch_loss = 0
    step = 0
    for sample_batch in train_dataloader:
        step = step + 1
        # output["loss"] output["logits"]
        output = model(**sample_batch, use_cache=False)

        loss = output["loss"]
        loss = loss / config["training"]["accumulation"]
        loss.backward()
        if step % config["training"]["accumulation"] == 0:
            optimizer.step()
            optimizer.zero_grad()

        epoch_loss += loss.item() / len(train_dataloader)

        if training_args.local_rank == 0:
            print(
                "Epoch:{}/{}".format(epoch + 1, epoch_num),
                "step: ", step,
                "lr: ", [round(float(g["lr"]), 8) for g in optimizer.param_groups],
                "batch_loss:", loss.item())
    return epoch_loss


def evaluate(dev_dataloader, model, tokenizer, config, training_args):
    model.module.eval()
    tgt_pres, tgt_refs = [], []
    model.module.config.tokenizer_padding_side = "left"
    for input_ids, attention_mask, image_tensor, text_token, image_mask in tqdm(dev_dataloader):
        with torch.inference_mode():
            output = model.module.generate(
                input_ids.to(training_args.local_rank),     # TODO: to() 还真不能删掉, 后面找个优雅的方式处理一下
                attention_mask=attention_mask.to(training_args.local_rank),  # <-- 关键：配合左 padding
                img_mask=image_mask.to(training_args.local_rank),
                images=image_tensor.to(training_args.local_rank),
                do_sample=False,  # False for machine translation
                # temperature=0,
                # temperature: The lower the value, the more conservative the generation
                num_beams=training_args.beam_size,
                max_new_tokens=80,  #TODO: 对于H2S和OpenASL可以考虑设置更大
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=_resolve_generate_eos_token_id(model.module, tokenizer),
                use_cache=True,
            )

        text_token = text_token.cuda(training_args.local_rank)
        for i in range(len(output)):
            tgt_pres.append(output[i, :])
            tgt_refs.append(text_token[i, :])
    # 
    pad_tensor = torch.ones(200 - len(tgt_pres[0])).cuda(training_args.local_rank) * tokenizer.pad_token_id
    tgt_pres[0] = torch.cat((tgt_pres[0], pad_tensor.long()), dim=0)
    tgt_pres = pad_sequence(tgt_pres, batch_first=True, padding_value=tokenizer.pad_token_id)

    pad_tensor = (torch.ones(200 - len(tgt_refs[0])).cuda(training_args.local_rank)* tokenizer.pad_token_id)
    tgt_refs[0] = torch.cat((tgt_refs[0], pad_tensor.long()), dim=0)
    tgt_refs = pad_sequence(tgt_refs, batch_first=True, padding_value=tokenizer.pad_token_id)

    torch.distributed.barrier()
    tgt_pres = utils.concat_all_gather(tgt_pres).cuda(training_args.local_rank)
    tgt_refs = utils.concat_all_gather(tgt_refs).cuda(training_args.local_rank)

    metrics_dict = {}
    if config["data"]["tgt_type"] == "word":
        tgt_pres = tokenizer.batch_decode(tgt_pres, skip_special_tokens=True)
        tgt_refs = tokenizer.batch_decode(tgt_refs, skip_special_tokens=True)

        if config["data"]["language"] == "de":
            for di, d in enumerate(tgt_pres):
                if len(d) > 2 and d[-1] == "." and d[-2] != " ":
                    d = d[:-1] + " ."
                    tgt_pres[di] = d
            for di, d in enumerate(tgt_refs):
                if len(d) > 2 and d[-1] == "." and d[-2] != " ":
                    d = d[:-1] + " ."
                    tgt_refs[di] = d

        # if config["data"]["language"] == "zh":
        #     tgt_pres = [s + " 。" for s in tgt_pres]
        #     tgt_refs = [s + " 。" for s in tgt_refs]
            
        #     """
        #     # C2RL处理的CSL可能有问题或者VAP/Uni-Sign之类的工作在语句上做了一些操作。
        #     tgt_pres = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in tgt_pres]
        #     tgt_refs = [' '.join(list(r.replace("，", ',').replace("？","?").replace(" ",''))) for r in tgt_refs]
        #     # 相比之下, 我们的B1 和 Rouge分数很低, 懒得耽误时间去找原因(没有意义) 所以模拟他们的trick 随机添加个"。" 平滑一下分数
        #     """
        #     import random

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
        
        with open(training_args.output_dir + "/tmp_pres.txt", "w") as f:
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

        metrics_dict = {}
        if config["data"]["language"] == "zh":
            tgt_pres = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in tgt_pres]
            tgt_refs = [' '.join(list(r.replace(" ",'').replace("\n",''))) for r in tgt_refs]

        bleu_score, rouge_score = utils.translation_performance(tgt_refs, tgt_pres)
        metrics_dict["Bleu_1"] = bleu_score["bleu1"]
        metrics_dict["Bleu_2"] = bleu_score["bleu2"]
        metrics_dict["Bleu_3"] = bleu_score["bleu3"]
        metrics_dict["Bleu_4"] = bleu_score["bleu4"]
        metrics_dict["ROUGE_L"] = rouge_score

    return metrics_dict



class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(
        self,
        data_path: str,
        tokenizer: transformers.PreTrainedTokenizer,
        data_args: DataArguments,
        mode,
    ):
        super(LazySupervisedDataset, self).__init__()
        self.list_data_dict = utils.load_dataset_file(data_path)
        if "buu" in data_path.lower() and mode == "dev":
            self.list_data_dict = [elem for elem in self.list_data_dict if "_pic_" not in elem["image"]] # ? 只保留video的样本  8620
        if training_args.debug_mode:
            self.list_data_dict = self.list_data_dict[:16]

        print("Number of samples in training/dev dataset: ", len(self.list_data_dict))
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_length = 300  # TODO: P14T 设置为300  H2S 设置250
        self.mode = mode

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(
                sum(len(conv["value"].split()) for conv in sample["conversations"])
                + img_tokens
            )
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(
                len(conv["value"].split()) for conv in sample["conversations"]
            )
            cur_len = cur_len if "image" in sample else -cur_len
            length_list.append(cur_len)
        return length_list

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]

        src_sample = utils.load_dataset_file(self.data_args.image_feature_path + "/" + sources["image"])["feature"]
        if len(src_sample) > self.max_length:
            tmp = sorted(random.sample(range(len(src_sample)), k=self.max_length))
            src_sample = torch.stack([src_sample[i, :] for i in tmp])

        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME

        sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)

        data_dict = preprocess(sources, self.tokenizer, has_image=("image" in self.list_data_dict[i]))
        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

        # image exist in the data
        if "image" in self.list_data_dict[i]:
            data_dict["image"] = src_sample

        return data_dict


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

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

        src_length_batch = []
        for i in range(len(src_batch)):
            src_length_batch.append(len(src_batch[i]))
        src_length_batch = torch.tensor(src_length_batch)

        batch_max_length = max(src_length_batch)  ### Cosign中的padding方式
        video_length = torch.LongTensor([sample_len + 8 for sample_len in src_length_batch])  # 将视频片段的长度+8
        left_pad = 4
        right_pad = int(batch_max_length) - batch_max_length + 4
        batch_max_length = batch_max_length + left_pad + right_pad  # 188

        padded_src_batch = [
            torch.cat(
                [
                    sample[0][None].expand(left_pad, -1),
                    sample,
                    sample[-1][None].expand(
                        batch_max_length - len(sample) - left_pad, -1
                    ),
                ],
                dim=0,
            )
            for sample in src_batch
        ]

        src_batch = torch.stack(padded_src_batch, dim=0)  # ([16,188,1024])

        src_length_batch = video_length
        src_length_batch_tmp = src_length_batch / 4 - 2

        src_length_batch_tmp = src_length_batch_tmp.int()
        mask_gen = []
        for i in src_length_batch_tmp:
            tmp = torch.ones([i]) + 7
            mask_gen.append(tmp)
        mask_gen = pad_sequence(mask_gen, padding_value=self.tokenizer.pad_token_id, batch_first=True)
        src_padding_mask = (mask_gen != self.tokenizer.pad_token_id).long()
        batch["images"] = src_batch
        batch["img_mask"] = src_padding_mask
        return batch


def make_supervised_data_module(
    tokenizer: transformers.PreTrainedTokenizer, data_args, mode
) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    if mode == "train":
        data_path = data_args.data_path_prefix + ".train"
        train_dataset = LazySupervisedDataset(
            tokenizer=tokenizer,
            data_path=data_path,
            data_args=data_args,
            mode=mode,
        )
    else:
        if "h2s" in data_args.image_feature_path.lower():
            # H2S没有dev!
            data_path = data_args.data_path_prefix + ".test"
        else:
            data_path = data_args.data_path_prefix + ".dev"
        train_dataset = LazySupervisedDataset(
            tokenizer=tokenizer,
            data_path=data_path,  #
            data_args=data_args,
            mode=mode,
        )
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return train_dataset, data_collator


class CustomDataset(Dataset):
    def __init__(self, questions, tokenizer, data_args, model_version,  training_args):
        # self.questions = questions[:16]     #  for debug
        self.questions = questions
        if "buu" in data_args.image_feature_path.lower():
            self.questions = [elem for elem in self.questions if "_pic_" not in elem["image"]] # ? 只保留video的样本
        if training_args.debug_mode:
            self.questions = self.questions[:16]

        print("Number of samples in testing dataset: ", len(self.questions))
        self.tokenizer = tokenizer
        # self.instr = data_args.infer_prompt
        self.data_args = data_args
        self.max_length = 300
        self.model_version = model_version
        self.dataset_name = conversation_lib.infer_dataset_from_paths(
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )

    def __getitem__(self, index):
        line = self.questions[index]
        # instr = DEFAULT_IMAGE_TOKEN + "\n" + self.instr  #
        instr = line["conversations"][0]["value"]
        if self.model_version == "v1":
            conv = conv_templates[self.model_version].copy()
            conv.append_message(conv.roles[0], instr)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

        else:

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
            elif self.model_version in {"llama_3_1", "llama_3_1_rag", "llama_3_1_rag_dep", "llama_3"}:
                system_content = conversation_lib.get_llama_system_for_version(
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
                raise NotImplementedError("Only v1/qwen_rag/qwen_sft/qwen_sft_dep/llama_3_1 variants are supported.")

        src_sample = utils.load_dataset_file(self.data_args.image_feature_path + "/" + line["image"])["feature"]
        if len(src_sample) > self.max_length:
            tmp = sorted(random.sample(range(len(src_sample)), k=self.max_length))
            src_sample = torch.stack([src_sample[i, :] for i in tmp])

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")

        text_label = line["conversations"][1]["value"]
        text_token = self.tokenizer(text_label, return_tensors="pt")["input_ids"][0]
        # return input_ids, src_sample, text_token, imgs
        return input_ids, src_sample, text_token

    def __len__(self):
        return len(self.questions)

    def collate_fn(self, batch):
        # 左padding batch generate
        input_ids, image_tensors, label_text_tokens = zip(*batch)

        # image attention mask
        src_length_batch = []
        for i in range(len(image_tensors)):
            src_length_batch.append(len(image_tensors[i]))
        src_length_batch = torch.tensor(src_length_batch)

        src_batch = [img_sample for img_sample in image_tensors]

        batch_max_length = max(src_length_batch)
        video_length = torch.LongTensor([sample_len + 8 for sample_len in src_length_batch])
        left_pad = 4
        right_pad = int(batch_max_length) - batch_max_length + 4
        batch_max_length = batch_max_length + left_pad + right_pad

        padded_src_batch = [
            torch.cat(
                [
                    sample[0][None].expand(left_pad, -1),
                    sample,
                    sample[-1][None].expand(
                        batch_max_length - len(sample) - left_pad, -1
                    ),
                ],
                dim=0,
            )
            for sample in src_batch
        ]

        src_batch = torch.stack(padded_src_batch, dim=0)

        src_length_batch = video_length
        src_length_batch_tmp = src_length_batch / 4 - 2
        src_length_batch_tmp = src_length_batch_tmp.int()
        mask_gen = []
        for i in src_length_batch_tmp:
            tmp = torch.ones([i]) + 7
            mask_gen.append(tmp)
        mask_gen = pad_sequence(mask_gen, padding_value=self.tokenizer.pad_token_id, batch_first=True)
        image_padding_mask = (mask_gen != self.tokenizer.pad_token_id).long()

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

        # ========= label 仍然用右 padding（对齐参考文本即可）=========
        label_text_tokens_batch = [text_token for text_token in label_text_tokens]
        label_text_tokens = pad_sequence(
            label_text_tokens_batch,
            batch_first=True,
            padding_value=pad_id,
        )

        return (
            input_ids,
            attention_mask,
            src_batch,
            label_text_tokens,
            image_padding_mask,
        )

# DataLoader
def create_data_loader(
    questions,
    tokenizer,
    data_args,
    model_version,
    training_args,
):
    # assert batch_size == 1, "batch_size must be 1"   No! zhi sovle the problem.
    infer_dataset = CustomDataset(questions, tokenizer, data_args, model_version, training_args)
    infer_sampler = torch.utils.data.distributed.DistributedSampler(
        infer_dataset, shuffle=False
    )
    infer_dataloader = DataLoader(
        infer_dataset,
        batch_size=data_args.infer_batch_size,
        num_workers=data_args.infer_num_workers,
        shuffle=False,
        collate_fn=infer_dataset.collate_fn,
        sampler=infer_sampler,
        pin_memory=True,
    )

    return infer_dataloader


def main(model_args, data_args, training_args, config):

    if training_args.torch_dtype == "bfloat16":
        training_args.torch_dtype = torch.bfloat16
    elif training_args.torch_dtype == "float16":
        training_args.torch_dtype = torch.float16
    else:
        training_args.torch_dtype = torch.float32

    if training_args.local_rank == 0:
        print()
        print(f"Training torch type is : {training_args.torch_dtype}")
        print()

    if "qwen" in model_args.model_name_or_path.lower():
        model = LlavaQwen3ForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=training_args.torch_dtype,
            device_map=training_args.local_rank,
            trust_remote_code=True,
        )
    else:
        # Vicuna / Llama 路径: 与 Qwen 对齐加载参数, 便于新版 transformers 直接跑
        model = LlavaLlamaForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=training_args.torch_dtype,
            device_map=training_args.local_rank,
            trust_remote_code=True,
        )

    if training_args.lora_enable:
        lora_modules = model_args.lora_modules.split(",")  #
        if training_args.local_rank == 0:
            print("Target Modules of LoRA is:", lora_modules)
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=lora_modules,
            lora_dropout=training_args.lora_dropout,  # 0.3
            bias="none",
            task_type="CAUSAL_LM",
        )

        model = get_peft_model(model, lora_config)
        if training_args.local_rank == 0:
            model.print_trainable_parameters()

    use_fast_tokenizer = training_args.llm_backbone in {"llama_3", "llama_3_1"}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=use_fast_tokenizer,
        trust_remote_code=True,
    )

    qwen_variants = {"qwen", "qwen_rag", "qwen_rag_dep"}
    llama_variants = {"llama_3_1", "llama_3_1_rag", "llama_3_1_rag_dep", "llama_3"}
    if model_args.version == "v0":
        if tokenizer.pad_token is None:
            smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(pad_token="[PAD]"),
                tokenizer=tokenizer,
                model=model,
            )  # add pad_id == 128256.
    elif model_args.version == "v1":
        tokenizer.pad_token = tokenizer.unk_token
        if model_args.version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]
    elif model_args.version in qwen_variants:
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        dataset_name = conversation_lib.infer_dataset_from_paths(
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        system_prompt = conversation_lib.apply_qwen_variant_system(
            model_args.version,
            dataset_name=dataset_name,
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        conversation_lib.default_conversation.system = system_prompt
    elif model_args.version in llama_variants:
        # CRITICAL: must configure pad here (not only in the else-branch).
        # Using <|eot_id|> as pad masks every turn delimiter in attention_mask.
        if training_args.llm_backbone == "llama_3_1":
            _configure_llama_3_1_pad_token(tokenizer, model, training_args)
        elif training_args.llm_backbone == "llama_3":
            if training_args.llm_pad_token == "eos":
                tokenizer.pad_token = tokenizer.eos_token
            elif training_args.llm_pad_token == "pad":
                tokenizer.pad_token_id = 128003
            else:
                tokenizer.pad_token = tokenizer.unk_token
            model.config.pad_token_id = tokenizer.pad_token_id
        dataset_name = conversation_lib.infer_dataset_from_paths(
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        system_prompt = conversation_lib.apply_llama_variant_system(
            model_args.version,
            dataset_name=dataset_name,
            data_path_prefix=data_args.data_path_prefix,
            image_feature_path=data_args.image_feature_path,
        )
        conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        conversation_lib.default_conversation.system = system_prompt
    else:
        if "llama_3" not in (training_args.llm_backbone or ""):
            if tokenizer.unk_token is None:
                print("resize embedding dimesion")
                smart_tokenizer_and_embedding_resize(
                    special_tokens_dict=dict(unk_token="[UNK]"),
                    tokenizer=tokenizer,
                    model=model,
                )

        # select the correct PAD token for llama_3_1 and llama_3
        if training_args.llm_backbone == "llama_3_1":
            _configure_llama_3_1_pad_token(tokenizer, model, training_args)
        elif training_args.llm_backbone == "llama_3":
            if training_args.llm_pad_token == "eos":
                tokenizer.pad_token = tokenizer.eos_token
            elif training_args.llm_pad_token == "pad":
                tokenizer.pad_token_id = 128003
            else:
                tokenizer.pad_token = tokenizer.unk_token
            model.config.pad_token_id = tokenizer.pad_token_id
        else:
            tokenizer.pad_token = tokenizer.unk_token

        if model_args.version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]

    # SLT: 始终初始化 slt_vision / mm_projector; 不再依赖 CLIP vision_tower。
    model.get_model().initialize_vision_modules(model_args=model_args, fsdp=training_args.fsdp)
    model.config.use_flex_visual_encoder = model_args.use_flex_visual_encoder
    if training_args.local_rank in (0, "0", None):
        ve_type = "Visual_Encoder_flex" if model_args.use_flex_visual_encoder else "Visual_Encoder"
        print(f"[INFO] SLT visual encoder: {ve_type}")

    # ! --freeze_slt_vision True 时冻结整个视觉编码器 (slt_vision), 只训 LoRA/projector 等
    model.config.freeze_slt_vision = getattr(model_args, "freeze_slt_vision", False)
    if model.config.freeze_slt_vision:
        for p in model.get_model().slt_vision.parameters():
            p.requires_grad = False
        if training_args.local_rank in (0, "0", None):
            print("[INFO] slt_vision (visual encoder) FROZEN by --freeze_slt_vision")

    model.get_model().mm_projector.to(dtype=training_args.torch_dtype, device=training_args.device)
    data_args.is_multimodal = True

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

    model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
    model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    # NOTE: show the params with-grad.
    param_with_grad = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            param_with_grad.append(name)

    os.makedirs(training_args.output_dir, exist_ok=True)    
    utils.save_json_data(training_args.output_dir + "/param_with_grad.json", param_with_grad)

    train_dataset, data_collator = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args, mode="train")
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_worker"],
        collate_fn=data_collator,
        sampler=train_sampler,
        pin_memory=True,
    )

    dev_dataset, data_collator = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args, mode="dev")
    dev_sampler = torch.utils.data.distributed.DistributedSampler(dev_dataset, shuffle=False)
    dev_dataloader = DataLoader(
        dev_dataset,
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_worker"],
        collate_fn=data_collator,
        sampler=dev_sampler,
        pin_memory=True,
    )

    questions = utils.load_dataset_file(data_args.data_path_prefix + ".test")
    inference_loader = create_data_loader(
        questions,
        tokenizer,
        data_args,
        model_args.version,
        training_args,  
    )

    if (
        training_args.local_rank == 0
        and len(train_dataset.list_data_dict) > 0
        and len(inference_loader.dataset.questions) > 0
    ):
        lora_modules_log = (
            model_args.lora_modules.split(",") if training_args.lora_enable else None
        )
        log_training_dialog_template(
            model_version=model_args.version,
            train_sample=train_dataset.list_data_dict[0],
            infer_sample=inference_loader.dataset.questions[0],
            data_args=data_args,
            tokenizer=tokenizer,
            torch_dtype=training_args.torch_dtype,
            lora_modules=lora_modules_log,
            num_train=len(train_dataset.list_data_dict),
            num_dev=len(dev_dataset.list_data_dict),
            num_test=len(inference_loader.dataset.questions),
        )

    optimizer, scheduler = bulid_ols(model, config, training_args)

    best = -10000
    best_epoch = -1
    start_epoch = 0
    scheduler.last_epoch = start_epoch
    last_dir = training_args.output_dir  # save_last_ckpt 会在其下建 last_ckpt/

    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model.cuda(training_args.local_rank))
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[training_args.local_rank],
        output_device=training_args.local_rank,
        find_unused_parameters=True,
    )

    # 断点续训: 若 config.training.resume 为真且存在 last_ckpt, 恢复到中断处继续训练
    resume_dir = None
    if training_args.mode == "train":
        resume_dir = utils.resolve_resume_dir(training_args.output_dir, config["training"].get("resume"))
    if resume_dir is not None:
        start_epoch, best, best_epoch = utils.load_full_resume(
            resume_dir, model.module, optimizer, scheduler, training_args
        )
        if training_args.local_rank == 0:
            print(
                f"[resume] resumed from {resume_dir}: start_epoch={start_epoch}, "
                f"best={best}, best_epoch={best_epoch}"
            )
        torch.distributed.barrier()

    if training_args.mode == "train":
        for epoch in range(start_epoch, config["training"]["epoch_num"]):

            start = time.perf_counter()
            train_sampler.set_epoch(epoch)
            lm_epoch_loss = train_epoch(
                train_dataloader,
                model,
                config,
                optimizer,
                epoch,
                config["training"]["epoch_num"],
            )

            dev_epoch_loss = dev_epoch(dev_dataloader, model)
            # lm_epoch_loss, dev_epoch_loss =0, 0

            metrics_dict = evaluate(inference_loader, model, tokenizer, config, training_args)
            scheduler.step()

            if training_args.local_rank == 0:
                wandb.log({"epoch": epoch + 1, "training/train_lm_loss": lm_epoch_loss})
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "training/Bleu_1": metrics_dict["Bleu_1"],
                        "training/Bleu_2": metrics_dict["Bleu_2"],
                        "training/Bleu_3": metrics_dict["Bleu_3"],
                        "training/Bleu_4": metrics_dict["Bleu_4"],
                    }
                )
                wandb.log({"epoch": epoch + 1, "training/ROUGE_L": metrics_dict["ROUGE_L"]})

                print("Evaluation, Tota evaluate data size: {}".format(len(inference_loader)))

                if config["training"]["eval_metrics"] == "bleu":
                    eval_metrics = metrics_dict["Bleu_4"]

                elif config["training"]["eval_metrics"] == "wer":
                    eval_metrics = -metrics_dict["WER"]

                is_best = float(eval_metrics) > best
                if is_best:
                    best = float(eval_metrics)
                    best_epoch = epoch

                model.module.config.use_cache = True
                if training_args.lora_enable:
                    state_dict = get_peft_state_maybe_zero_3(model.module.named_parameters(), training_args.lora_bias)
                    non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(model.module.named_parameters())
                    # NOTE: save bn buffer value(conv_1d)
                    # 以后保存模型尽量这样，先变成字典再手动保存想要的
                    model_state_dicts = model.module.state_dict()
                    conv1d_state_dict = {
                        k: v
                        for k, v in model_state_dicts.items()
                        if "conv_1d" in k and "slt_vision" in k
                    }
                    non_lora_state_dict.update(conv1d_state_dict)
                    # named_parameters 不含 buffer, 之前 slt_vision(CoSign1s) 的 BN
                    #   running_mean/running_var/num_batches_tracked 未被保存 -> 加载后需重估。
                    #   这里补存 slt_vision 的全部 buffer, 保证视觉编码器权重完整。
                    slt_vision_buffers = {
                        k: v for k, v in model.module.named_buffers() if "slt_vision" in k
                    }
                    non_lora_state_dict.update(slt_vision_buffers)
                    if is_best:
                        # best: 保持与原来完全一致, 存到 output_dir 根目录
                        model.module.config.save_pretrained(training_args.output_dir)
                        model.module.save_pretrained(training_args.output_dir, state_dict=state_dict)
                        torch.save(
                            non_lora_state_dict,
                            training_args.output_dir + "/non_lora_trainables.bin",
                        )
                    # last: 每个 epoch 覆盖一次, 始终写入完整权重 (不依赖根目录 best)
                    utils.save_last_ckpt(
                        last_dir, model.module, state_dict, non_lora_state_dict,
                        optimizer, scheduler, epoch, best, best_epoch, is_best,
                        training_args.lora_enable,
                    )
                else:
                    if is_best:
                        safe_save_model_for_hf_trainer(
                            model.module,
                            model_args,
                            training_args,
                            output_dir=training_args.output_dir,
                        )
                    utils.save_last_ckpt(
                        last_dir, model.module, None, None,
                        optimizer, scheduler, epoch, best, best_epoch, is_best,
                        training_args.lora_enable,
                    )

                wandb.log({"training/Best_Bleu4": best})

                end = time.perf_counter()
                elapsed_time = end - start
                hours, rem = divmod(elapsed_time, 3600)
                minutes, seconds = divmod(rem, 60)
                formatted_time = "{:02}:{:02}:{:06.3f}".format(int(hours), int(minutes), seconds)

                a = "epoch: " + str(epoch + 1) + " time:" + str(formatted_time) + "\n"
                b = "train_lm_loss:  " + str(lm_epoch_loss) + "   "
                c = "dev_loss:  " + str(dev_epoch_loss) + "\n"
                d = "eval_metrics: " + str(metrics_dict) + "\n"
                e = (
                    "best_"
                    + config["training"]["eval_metrics"]
                    + ": "
                    + str(best)
                    + "\n"
                )
                print(a + b + c + d + e)

                with open(training_args.output_dir + "/train_log.txt", "a") as f:
                    f.write(a + b + c + d + e)
                    f.write("\n")
            torch.distributed.barrier()
        torch.distributed.barrier()

    if training_args.mode == "train" or training_args.mode == "test":

        state_dict = torch.load(training_args.output_dir + "/non_lora_trainables.bin", map_location="cpu")
        model.module.load_state_dict(state_dict, strict=False)

        # 加载已有 LoRA 参数 [不会新注入]
        lora_weight_path = f"{training_args.output_dir}/adapter_model.safetensors"
        lora_state_dict = OrderedDict()
        with safe_open(lora_weight_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                value = f.get_tensor(key)

                # add ".default"  in key
                if key.endswith("lora_A.weight") or key.endswith("lora_B.weight"):
                    key = key.replace(".lora_A.weight", ".lora_A.default.weight")
                    key = key.replace(".lora_B.weight", ".lora_B.default.weight")

                lora_state_dict[key] = value

        model.module.load_state_dict(lora_state_dict, strict=False)
        test_metrics_dict = evaluate(inference_loader, model, tokenizer, config, training_args)
        if training_args.local_rank == 0:
            wandb.log(
                {
                    "test/Bleu_1": test_metrics_dict["Bleu_1"],
                    "test/Bleu_2": test_metrics_dict["Bleu_2"],
                    "test/Bleu_3": test_metrics_dict["Bleu_3"],
                    "test/Bleu_4": test_metrics_dict["Bleu_4"],
                }
            )
            wandb.log({"test/ROUGE_L": test_metrics_dict["ROUGE_L"]})

            print("test: " + str(test_metrics_dict))
            bleu_save_path = training_args.output_dir + "/result_bleu.txt"
            with open(bleu_save_path, "a") as f:
                f.write("test_result" + "\n")
                f.write(str(test_metrics_dict) + "\n")
                f.write("\n")
            with open(training_args.output_dir + "/train_log.txt", "a") as f:
                f.write("test_result" + "\n")
                f.write(str(test_metrics_dict) + "\n")
                f.write("\n")



if __name__ == "__main__":
    # NOTE:init_process_group need in front of parser.
    torch.distributed.init_process_group(backend="nccl")
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    # launch --use-env 时 LOCAL_RANK 来自环境变量; 统一成 int, Vicuna/Qwen 共用
    training_args.local_rank = int(os.environ.get("LOCAL_RANK", training_args.local_rank))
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
        with open(training_args.output_dir + "/config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(config, f, sort_keys=False)

        # shutil.copyfile("run.sh", training_args.output_dir + "/run.sh")  # copy run.sh
        shutil.copyfile("train_llava.py", training_args.output_dir + "/train_llava.py")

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

    main(model_args, data_args, training_args, config)
    utils.cleanup_distributed(
        training_args.local_rank,
        wandb_mode=os.environ.get("WANDB_MODE"),
        output_dir=training_args.output_dir,
    )
