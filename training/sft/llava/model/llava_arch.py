#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from abc import ABC, abstractmethod
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoModelForSeq2SeqLM

from llava.constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
)

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_vision_projector
import os
import sys
import math
import warnings
from transformers import MT5ForConditionalGeneration, T5Tokenizer 
# Get Previous Catalog
# parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# sys.path.insert(0, parent_dir)
# from llava.stgcn_layers import Graph, get_stgcn_chain
from stgcn_layers import Graph, get_stgcn_chain


class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

            if "unpad" in getattr(config, "mm_patch_merge_type", ""):
                self.image_newline = nn.Parameter(torch.empty(config.hidden_size, dtype=self.dtype))

    @staticmethod
    def use_flex_visual_encoder(model_args_or_config) -> bool:
        """train_llava_flex 使用 Visual_Encoder_flex；train_llava 使用 Visual_Encoder。"""
        return bool(
            getattr(model_args_or_config, "use_flex_visual_encoder", False)
        )

    def get_slt_vision(self, model_args):
        if "uni-sign" in model_args.pretrained_ve.lower():
            visual_encoder = UniSign_Encoder(model_args)
        # elif "rvlf" in model_args.pretrained_ve.lower():
        #     visual_encoder = UniSign_RVLF_Enc(model_args)
        elif self.use_flex_visual_encoder(model_args):
            visual_encoder = Visual_Encoder_flex(model_args).to("cuda")
        else:
            visual_encoder = Visual_Encoder(model_args).to("cuda")

        # for _, param in visual_encoder.named_parameters():
        #     param.requires_grad = False
        return visual_encoder

    def get_vision_tower(self):
        vision_tower = getattr(self, "vision_tower", None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def get_dino(self, model_args):
        dino_model = Dino_EX(model_args).to(device="cuda")
        for param in dino_model.parameters():
            param.requires_grad = False
        return dino_model

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = getattr(model_args, "vision_tower", None)
        mm_vision_select_layer = model_args.mm_vision_select_layer  # -1
        mm_vision_select_feature = model_args.mm_vision_select_feature  # "patch"
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter  # None
        mm_patch_merge_type = model_args.mm_patch_merge_type  # "flat"

        self.config.mm_vision_tower = vision_tower

        # CLIP vision_tower 仅在显式传入时加载; SLT 实际用 slt_vision, 可不加载 CLIP。
        if vision_tower is not None:
            if self.get_vision_tower() is None:
                vision_tower = build_vision_tower(model_args)

                if fsdp is not None and len(fsdp) > 0:
                    self.vision_tower = [vision_tower]
                else:
                    self.vision_tower = vision_tower
            else:
                if fsdp is not None and len(fsdp) > 0:
                    vision_tower = self.vision_tower[0]
                else:
                    vision_tower = self.vision_tower
                vision_tower.load_model()

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, "mm_projector_type", "linear")
        # self.config.mm_hidden_size = vision_tower.hidden_size   # 1024
        self.config.mm_hidden_size = model_args.mm_fea_size   # 1024
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        self.config.mm_patch_merge_type = mm_patch_merge_type
        self.config.use_flex_visual_encoder = self.use_flex_visual_encoder(model_args)

        if getattr(self, "mm_projector", None) is None:
            self.mm_projector = build_vision_projector(self.config)

            if "unpad" in mm_patch_merge_type:
                embed_std = 1 / torch.sqrt(
                    torch.tensor(self.config.hidden_size, dtype=self.dtype)
                )
                self.image_newline = nn.Parameter(
                    torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std
                )
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            # 从整机 non_lora_trainables.bin (如 CSL_News 预训练) 中恢复 mm_projector 权重。
            # 键形如 base_model.model.model.mm_projector.0.weight -> 取 "mm_projector." 之后的子键
            # (0.weight / 0.bias / 2.weight / 2.bias)。用 strict=False + 计数报告, 避免崩溃并给出可见性。
            mm_projector_weights = torch.load(
                pretrain_mm_mlp_adapter, map_location="cpu"
            )

            def get_w(weights, keyword):
                return {
                    k.split(keyword + ".", 1)[1]: v
                    for k, v in weights.items()
                    if (keyword + ".") in k
                }

            proj_sd = get_w(mm_projector_weights, "mm_projector")
            ret = self.mm_projector.load_state_dict(proj_sd, strict=False)
            print(
                f"[mm_projector] loaded {len(proj_sd)} tensors from "
                f"'{pretrain_mm_mlp_adapter}'; "
                f"missing={len(ret.missing_keys)}, unexpected={len(ret.unexpected_keys)}"
            )
            if len(proj_sd) == 0:
                print("[mm_projector] WARNING: 文件中未找到 mm_projector.* 键, projector 仍为随机初始化!")

        self.slt_vision = self.get_slt_vision(model_args)


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def get_dino(self):
        return self.get_model().get_dino()

    def get_MOEModel(self):
        return self.get_model().get_MOEModel()

    def get_dim_projector(self):
        return self.get_model().get_dim_projector()

    def encode_images(self, images, img_mask, imgs_batch):
        if LlavaMetaModel.use_flex_visual_encoder(self.get_model().config):
            # flex: images 为 dict(input_ids, src_length_batch, img_mask)
            image_features = self.get_model().slt_vision(images)
        else:
            # train_llava: images 为特征张量，img_mask 单独传入
            image_features = self.get_model().slt_vision(images, img_mask)

        projector = self.get_model().mm_projector

        image_features = image_features.to(
            device=next(projector.parameters()).device,
            dtype=next(projector.parameters()).dtype,
        )

        image_features = projector(image_features)
        return image_features

    def prepare_inputs_labels_for_multimodal(
        self,
        input_ids,
        position_ids,
        attention_mask,
        past_key_values,
        labels,
        images,
        img_mask=None,
        imgs_batch=None,
    ):
        # images [4, max_len, h_dim]
        if images is None or input_ids.shape[1] == 1:  # TODO:  it's amazing
            return (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                None,
                labels,
            )
        image_features = self.encode_images(images, img_mask, imgs_batch)
        _labels = labels    # image_features 的 shape [b, 16, 4096]
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)   # [b, 52]
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)   # [b, 52] | 

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        image_special_token_idx = []
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()     # 1
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue
            
            # # [-1, 37, 52]
            image_token_indices = ([-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]])
            image_special_token_idx.append(image_token_indices[1])  # only for one image token   37
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):  # this loop need attention
                # image left section + right(input ids)
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]])
                 # image left section + right (label ids)
                cur_labels_noim.append(cur_labels[image_token_indices[i] + 1 : image_token_indices[i + 1]])

            split_sizes = [x.shape[0] for x in cur_labels_noim]  # [37, 14] 
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))  # 除了<image>其他部分一起text_embedding  [51, 4096]
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)  # 再切开
            cur_new_input_embeds = []   # 37 + 16 + 17
            cur_new_labels = []     # 

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]  # [16, 4096]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]
            cur_new_input_embeds = torch.cat(cur_new_input_embeds)  # [70, 4096]
            cur_new_labels = torch.cat(cur_new_labels)
            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, "tokenizer_model_max_length", None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]   # tokenizer_model_max_length = 512

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)  # max_len=67
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len),IGNORE_INDEX,dtype=new_labels[0].dtype,device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype,device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]    # 67
            if getattr(self.config, "tokenizer_padding_side", "right") == "left":   # TODO: 确认一下使用GRPO需要考虑到左右遍码问题???
                new_input_embeds_padded.append(torch.cat((torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype,device=cur_new_embed.device), cur_new_embed), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:   # here
                new_input_embeds_padded.append(torch.cat( (cur_new_embed, torch.zeros((max_len - cur_len, cur_new_embed.shape[1]),dtype=cur_new_embed.dtype, device=cur_new_embed.device,),),dim=0,))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        # visual attention mask insert original attention mask
        # TODO:  后面有时间还是得改成左padding， 以保证文本和图像不断开 [不定长批量推理的时候一定要关掉]
        # for bz_inx in range(batch_size):
        #     v_left_idx = image_special_token_idx[bz_inx] + 1
        #     v_right_idx = image_special_token_idx[bz_inx] + 1 + img_mask.shape[-1]
        #     attention_mask[bz_inx, v_left_idx:v_right_idx] = img_mask[bz_inx]

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        # if _attention_mask is None:
        #     attention_mask = None
        # else:
        attention_mask = attention_mask.to(dtype=torch.float32)

        if _position_ids is None:
            position_ids = None

        return (
            None,
            position_ids,
            attention_mask,
            past_key_values,
            new_input_embeds,
            new_labels,
        )

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens(
                [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
            )
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True
                )
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True
                )

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(
                    model_args.pretrain_mm_mlp_adapter, map_location="cpu"
                )
                embed_tokens_weight = mm_projector_weights["model.embed_tokens.weight"]
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[
                        -num_new_tokens:
                    ]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(
                        f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}."
                    )
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of PIL image (width, height).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding : current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding : current_width - padding]

    return unpadded_tensor


class TemporalConv(nn.Module):
    def __init__(self, input_size, hidden_size, conv_type=2):
        super(TemporalConv, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.conv_type = conv_type

        if self.conv_type == 0:
            self.kernel_size = ["K3"]
        elif self.conv_type == 1:
            self.kernel_size = ["K5", "P2"]
        elif self.conv_type == 2:
            # self.kernel_size = ['K5', "P2", 'K5', "P2"]
            self.kernel_size = ["K3", "P2", "K3", "P2"]

        modules = []
        for layer_idx, ks in enumerate(self.kernel_size):
            input_sz = self.input_size if layer_idx == 0 else self.hidden_size
            if ks[0] == "P":
                modules.append(nn.MaxPool1d(kernel_size=int(ks[1]), ceil_mode=False))
            elif ks[0] == "K":
                modules.append(
                    nn.Conv1d(
                        input_sz,
                        self.hidden_size,
                        kernel_size=int(ks[1]),
                        stride=1,
                        padding=0,
                    )
                )
                modules.append(nn.BatchNorm1d(self.hidden_size))
                modules.append(nn.ReLU(inplace=True))
        self.temporal_conv = nn.Sequential(*modules)

    def forward(self, x):
        x = self.temporal_conv(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class Visual_Encoder(nn.Module):
    def __init__(self, model_args):  # model_args
        super(Visual_Encoder, self).__init__()

        self.conv_1d = TemporalConv(input_size=1024, hidden_size=512, conv_type=2)  ###
        encoder = AutoModelForSeq2SeqLM.from_pretrained(model_args.v_init_model)

        modules = []
        modules.append(nn.Linear(512, encoder.config.d_model))
        modules.append(nn.LayerNorm(encoder.config.d_model))
        modules.append(nn.ReLU(inplace=True))
        self.sign_emb = nn.Sequential(*modules)
        self.encoder = encoder.get_encoder()

        state_dict = torch.load(model_args.pretrained_ve, map_location="cpu")

        new_state_dict = OrderedDict()
        for k, v in state_dict["model"].items():
            if "transformer.model.encoder" in k:
                new_state_dict[k.replace("transformer.model.encoder.", "encoder.")] = v
            if "conv_1d" in k:
                new_state_dict[k.replace("conv_1d", "conv_1d")] = v
            if "sign_emb" in k:
                new_state_dict[k.replace("sign_emb", "sign_emb")] = v

        ret = self.load_state_dict(new_state_dict, strict=True)

    def forward(self, src_input, img_mask):
        conv1d_out = self.conv_1d(src_input)
        src = self.sign_emb(conv1d_out)
        src = self.encoder(inputs_embeds=src, attention_mask=img_mask).last_hidden_state
        return src

class Visual_Encoder_flex(nn.Module):
    # ? 这个版本是继承了第一个阶段的预训练权重然后进行SFT的视觉遍码器加载
    def __init__(self, model_args):  # model_args
        super(Visual_Encoder_flex, self).__init__()

        self.ve_args = {
                        "in_channels":3, 
                        "split": [9 ,30, 51, 59, 77], 
                        "temporal_kernel": 5, 
                        "hidden_size": 1024, 
                        "modes": ['body', 'hand21', 'mouth_8', 'face'], 
                        "level": '0', 
                        "adaptive": True}

        # Get Previous Catalog
        parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        sys.path.insert(0, parent_dir)
        from .cosign1s import CoSign1s #
        self.visual_module = CoSign1s(**self.ve_args)

        self.conv_1d = TemporalConv(input_size=1024, hidden_size=512, conv_type=2)  ###
        encoder = AutoModelForSeq2SeqLM.from_pretrained(model_args.v_init_model)

        modules = []
        modules.append(nn.Linear(512, encoder.config.d_model))
        modules.append(nn.LayerNorm(encoder.config.d_model))
        modules.append(nn.ReLU(inplace=True))
        self.sign_emb = nn.Sequential(*modules)

        self.encoder = encoder.get_encoder()
        state_dict = torch.load(model_args.pretrained_ve, map_location="cpu")

        new_state_dict = OrderedDict()
        if isinstance(state_dict, dict) and isinstance(state_dict.get("model"), dict):
            # 格式 A (原始): S2T 预训练视觉编码器 (如 results/*/best_model.pth),
            #   权重放在 state_dict["model"] 里, 键含 transformer.model.encoder / conv_1d 等。
            for k, v in state_dict["model"].items():
                if "transformer.model.encoder" in k:
                    new_state_dict[k.replace("transformer.model.encoder.", "encoder.")] = v
                if "conv_1d" in k:
                    new_state_dict[k.replace("conv_1d", "conv_1d")] = v
                if "sign_emb" in k:
                    new_state_dict[k.replace("sign_emb", "sign_emb")] = v
                if "visual_module" in k:
                    new_state_dict[k.replace("visual_module", "visual_module")] = v
            ret = self.load_state_dict(new_state_dict, strict=True)
        else:
            # 格式 B (新增): 整机 SFT 保存的 non_lora_trainables.bin —— 扁平 dict,
            #   键形如 base_model.model.model.slt_vision.<sub>。取出 slt_vision.* 去掉前缀
            #   (-> visual_module.* / conv_1d.* / sign_emb.* / encoder.*) 后加载。
            #   该文件只含可训练参数, 不含 CoSign1s 的 BN running stats 等 buffer,
            #   故用 strict=False; unexpected_keys 为空即表示文件里的 VE 权重已全部加载,
            #   missing_keys 只是文件未提供的 buffer (训练时会被 BN 重新估计)。
            marker = "slt_vision."
            for k, v in state_dict.items():
                pos = k.find(marker)
                if pos != -1:
                    new_state_dict[k[pos + len(marker):]] = v
            if len(new_state_dict) == 0:
                # 兜底: 允许直接传入已是本编码器命名的扁平 state_dict
                new_state_dict = state_dict
            ret = self.load_state_dict(new_state_dict, strict=False)
            print(
                f"[Visual_Encoder_flex] loaded {len(new_state_dict)} tensors from "
                f"'{model_args.pretrained_ve}' (non-strict); "
                f"missing={len(ret.missing_keys)} (文件未提供的 buffer 等), "
                f"unexpected={len(ret.unexpected_keys)}"
            )
            if len(ret.unexpected_keys) > 0:
                print(f"[Visual_Encoder_flex] WARNING unexpected keys 示例: {ret.unexpected_keys[:5]}")
        

    def forward(self, src_input):
        visual_ret = self.visual_module(src_input["input_ids"], src_input["src_length_batch"])
        src = visual_ret["fusion"] #([B, L, 1024])
        conv1d_out = self.conv_1d(src) #([B, L/4 , 512])
        src = self.sign_emb(conv1d_out) #([B, L/4, 512])
        src = self.encoder(inputs_embeds=src, attention_mask=src_input["img_mask"]).last_hidden_state #([B, L/4, 512])
        return src
    

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    r"""Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds. The method used for generating the random values works
    best when :math:`a \leq \text{mean} \leq b`.
    Args:
        tensor: an n-dimensional `torch.Tensor`
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
        a: the minimum cutoff value
        b: the maximum cutoff value
    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.trunc_normal_(w)
    """
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


class UniSign_Encoder(nn.Module):

    def __init__(self, pretrained_ve):  # model_args
        super(UniSign_Encoder, self).__init__()

        self.modes = ['body', 'left', 'right', 'face_all']
        self.graph, A = {}, []
        # project (x,y,score) to hidden dim

        hidden_dim = 256  # model_args.hidden_dim
        self.proj_linear = nn.ModuleDict()
        for mode in self.modes:
            self.graph[mode] = Graph(layout=f'{mode}', strategy='distance', max_hop=1)
            A.append(torch.tensor(self.graph[mode].A, dtype=torch.float32, requires_grad=False))
            self.proj_linear[mode] = nn.Linear(3, 64)

        self.gcn_modules = nn.ModuleDict()
        self.fusion_gcn_modules = nn.ModuleDict()
        spatial_kernel_size = A[0].size(0)
        for index, mode in enumerate(self.modes):
            self.gcn_modules[mode], final_dim = get_stgcn_chain(64, 'spatial', (1, spatial_kernel_size), A[index].clone(), True)
            self.fusion_gcn_modules[mode], _ = get_stgcn_chain(final_dim, 'temporal', (5, spatial_kernel_size), A[index].clone(), True)
        
        self.gcn_modules['left'] = self.gcn_modules['right']
        self.fusion_gcn_modules['left'] = self.fusion_gcn_modules['right']
        self.proj_linear['left'] = self.proj_linear['right']

        self.part_para = nn.Parameter(torch.zeros(hidden_dim*len(self.modes)))
        # self.pose_proj = nn.Linear(256*4, 768)

        # self.mt5_model = MT5ForConditionalGeneration.from_pretrained("google/mt5-base")
        # self.mt5_tokenizer = T5Tokenizer.from_pretrained("google/mt5-base", legacy=False)

        # new_state_dict = {}
        # weight = torch.load(pretrained_ve, map_location="cpu")["model"]
        # for key, value in weight.items():
        #     if "mt5_model" not in key:
        #         new_state_dict[key] = value
        # # # bf16的权重居然可以直接加载到fp32的模型中

        # # UniSign_weight = torch.load(pretrained_ve, map_location="cpu")["model"]
        # # new_state_dict = UniSign_weight
        # ret = self.load_state_dict(new_state_dict, strict=True)
        # print(f"UniSign_Encoder loaded from {pretrained_ve} with strict loading.")
        # print('Missing keys: \n', '\n'.join(ret.missing_keys))
        # print('Unexpected keys: \n', '\n'.join(ret.unexpected_keys))
        # print()

    def forward(self, src_input):
        inputs_embeds = self.get_skeleton_feature(src_input)  # B,L,D (1024)
        inputs_embeds = self.pose_proj(inputs_embeds)

        # prefix_token = self.mt5_tokenizer(
        #                         ["Translate sign language video to Chinese: "] * len(inputs_embeds),
        #                         padding="longest",
        #                         truncation=True,
        #                         return_tensors="pt",
        #                     ).to(inputs_embeds.device)
        
        # prefix_embeds = self.mt5_model.encoder.embed_tokens(prefix_token['input_ids'])
        # inputs_embeds = torch.cat([prefix_embeds, inputs_embeds], dim=1)

        # attention_mask = torch.cat([prefix_token['attention_mask'],
        #                             src_input['attention_mask']], dim=1)
        
        # encoder_outputs = self.mt5_model.encoder(
        #     inputs_embeds=inputs_embeds,
        #     attention_mask=attention_mask,
        #     return_dict=True,
        # )
        # inputs_embeds = encoder_outputs.last_hidden_state
        return inputs_embeds

    def get_skeleton_feature(self, src_input):
        features = []

        body_feat = None
        for part in self.modes:
            # project position to hidden dim
            proj_feat = self.proj_linear[part](src_input[part].to(torch.float32).cuda()).permute(0,3,1,2) #B,C,T,V
            # spatial gcn forward
            gcn_feat = self.gcn_modules[part](proj_feat)    # B,C,T,N(9 boby points)
            if part == 'body':
                body_feat = gcn_feat

            else:
                assert body_feat is not None
                if part == 'left':
                    gcn_feat = gcn_feat + body_feat[..., -2][...,None].detach()
                    
                elif part == 'right':
                    gcn_feat = gcn_feat + body_feat[..., -1][...,None].detach()

                elif part == 'face_all':
                    gcn_feat = gcn_feat + body_feat[..., 0][...,None].detach()

                else:
                    raise NotImplementedError
            
            # temporal gcn forward
            gcn_feat = self.fusion_gcn_modules[part](gcn_feat) #B,C,T,V
            pool_feat = gcn_feat.mean(-1).transpose(1,2) #B,T,C
            features.append(pool_feat)
        
        # concat sub-pose feature across token dimension
        inputs_embeds = torch.cat(features, dim=-1) + self.part_para    # B,L,D (1024)
        return inputs_embeds


# class UniSign_RVLF_Enc(UniSign_Encoder):

#     def __init__(self, pretrained_ve):  # model_args
#         super(UniSign_RVLF_Enc, self).__init__(pretrained_ve)

#         # encoder = AutoModelForSeq2SeqLM.from_pretrained(model_args.v_init_model)
#         modules = []
#         modules.append(nn.Linear(1024, 1024))
#         modules.append(nn.LayerNorm(1024))
#         modules.append(nn.ReLU(inplace=True))
#         self.sign_emb = nn.Sequential(*modules)
#         # self.encoder = encoder.get_encoder()

#         new_state_dict = {}
#         state_dict = torch.load(pretrained_ve, map_location="cpu")["model"]
#         unuseful_keys = ["transformer", "text_encoder", "image_proj", "text_proj", "temp"]
#         for key, value in state_dict.items():
#             key_head = key.split(".")[0]
#             if key_head not in unuseful_keys:
#                 new_state_dict[key] = value
#         # # bf16的权重居然可以直接加载到fp32的模型中


#         # new_state_dict = OrderedDict()
#         # for k, v in state_dict["model"].items():
#         #     if "transformer.model.encoder" in k:
#         #         new_state_dict[k.replace("transformer.model.encoder.", "encoder.")] = v
#         #     if "conv_1d" in k:
#         #         new_state_dict[k.replace("conv_1d", "conv_1d")] = v
#         #     if "sign_emb" in k:
#         #         new_state_dict[k.replace("sign_emb", "sign_emb")] = v

#         # UniSign_weight = torch.load(pretrained_ve, map_location="cpu")["model"]
#         # new_state_dict = UniSign_weight
#         ret = self.load_state_dict(new_state_dict, strict=True)
#         print(f"UniSign_Encoder loaded from {pretrained_ve} with strict loading.")
#         print('Missing keys: \n', '\n'.join(ret.missing_keys))
#         print('Unexpected keys: \n', '\n'.join(ret.unexpected_keys))
#         print()

#     def forward(self, src_input):
#         inputs_embeds = self.get_skeleton_feature(src_input)  # B,L,D (1024)
#         src = self.sign_emb(inputs_embeds)
#         # src = self.encoder(inputs_embeds=src, attention_mask=img_mask).last_hidden_state
#         return src


class UniSign_RVLF_Enc(nn.Module):

    def __init__(self, model_args):  # model_args
        super(UniSign_RVLF_Enc, self).__init__()

        # from Uni-Sign
        self.modes = ['body', 'left', 'right', 'face_all']
        self.graph, A = {}, []
        # project (x,y,score) to hidden dim
        hidden_dim = 256
        self.proj_linear = nn.ModuleDict()
        for mode in self.modes:
            self.graph[mode] = Graph(layout=f'{mode}', strategy='distance', max_hop=1)
            A.append(torch.tensor(self.graph[mode].A, dtype=torch.float32, requires_grad=False))
            self.proj_linear[mode] = nn.Linear(3, 64)
        
        self.gcn_modules = nn.ModuleDict()
        self.fusion_gcn_modules = nn.ModuleDict()
        spatial_kernel_size = A[0].size(0)
        for index, mode in enumerate(self.modes):
            self.gcn_modules[mode], final_dim = get_stgcn_chain(64, 'spatial', (1, spatial_kernel_size), A[index].clone(), True)
            self.fusion_gcn_modules[mode], _ = get_stgcn_chain(final_dim, 'temporal', (5, spatial_kernel_size), A[index].clone(), True)
        
        self.gcn_modules['left'] = self.gcn_modules['right']
        self.fusion_gcn_modules['left'] = self.fusion_gcn_modules['right']
        self.proj_linear['left'] = self.proj_linear['right']

        self.part_para = nn.Parameter(torch.zeros(hidden_dim*len(self.modes)))
        self.encoder = AutoModelForSeq2SeqLM.from_pretrained(model_args.v_init_model).get_encoder()
        modules = []
        modules.append(nn.Linear(1024, 1024))
        modules.append(nn.LayerNorm(1024))
        modules.append(nn.ReLU(inplace=True))
        self.sign_emb = nn.Sequential(*modules)

        state_dict = torch.load(model_args.pretrained_ve, map_location="cpu")["model"]

        # # bf16的权重居然可以直接加载到fp32的模型中
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if "transformer.model.encoder" in k:
                new_state_dict[k.replace("transformer.model.encoder.", "encoder.")] = v
            if "part_para" in k:
                new_state_dict[k] = v
            if "proj_linear" in k:
                new_state_dict[k] = v
            if "gcn_modules" in k:
                new_state_dict[k] = v
            if "fusion_gcn_modules" in k:
                new_state_dict[k] = v
            if "sign_emb" in k:
                new_state_dict[k] = v
        
        ret = self.load_state_dict(new_state_dict, strict=True)
        print(f"UniSign_Encoder loaded from {model_args.pretrained_ve} with strict loading.")
        print('Missing keys: \n', '\n'.join(ret.missing_keys))
        print('Unexpected keys: \n', '\n'.join(ret.unexpected_keys))

    def get_skeleton_feature(self, src_input):
        features = []

        body_feat = None
        for part in self.modes:
            # project position to hidden dim
            proj_feat = self.proj_linear[part](src_input[part].to(torch.float32).cuda()).permute(0,3,1,2) #B,C,T,V
            # spatial gcn forward
            gcn_feat = self.gcn_modules[part](proj_feat)    # B,C,T,N(9 boby points)
            if part == 'body':
                body_feat = gcn_feat

            else:
                assert body_feat is not None
                if part == 'left':
                    gcn_feat = gcn_feat + body_feat[..., -2][...,None].detach()
                    
                elif part == 'right':
                    gcn_feat = gcn_feat + body_feat[..., -1][...,None].detach()

                elif part == 'face_all':
                    gcn_feat = gcn_feat + body_feat[..., 0][...,None].detach()

                else:
                    raise NotImplementedError
            
            # temporal gcn forward
            gcn_feat = self.fusion_gcn_modules[part](gcn_feat) #B,C,T,V
            pool_feat = gcn_feat.mean(-1).transpose(1,2) #B,T,C
            features.append(pool_feat)
        
        # concat sub-pose feature across token dimension
        inputs_embeds = torch.cat(features, dim=-1) + self.part_para    # B,L,D (1024)
        return inputs_embeds
    
    def forward(self, src_input):
        inputs_embeds = self.get_skeleton_feature(src_input)  # B,L,D (1024)
        src = self.sign_emb(inputs_embeds)  # B,L,D (1024)
        src = self.encoder(inputs_embeds=src, attention_mask=src_input.get('img_mask')).last_hidden_state # B,L,D (1024)
        return src



class Dino_EX(nn.Module):
    def __init__(self, model_args):
        super(Dino_EX, self).__init__()
        # model_path = "/share/raozhi/slt/C2RL/pretrained_models/facebook/dinov2-base"
        # Spatial_Backbone = AutoModel.from_pretrained(model_path)
        self.conv_1d = TemporalConv(input_size=512, hidden_size=512, conv_type=0)

        modules = []  # 384 ——> 512
        modules.append(nn.Linear(512, 512))
        modules.append(nn.LayerNorm(512))
        modules.append(nn.ReLU(inplace=True))
        self.sign_emb = nn.Sequential(*modules)
        self.dim_proj = nn.Linear(768, 512)
        state_dict = torch.load(model_args.pretrained_ve, map_location="cpu")

        new_state_dict = OrderedDict()
        for k, v in state_dict["model"].items():
            if "conv_1d" in k:
                new_state_dict[k.replace("conv_1d", "conv_1d")] = v
            if "dim_proj" in k:
                new_state_dict[k.replace("dim_proj", "dim_proj")] = v
            if "sign_emb" in k:
                new_state_dict[k.replace("sign_emb", "sign_emb")] = v

        ret = self.load_state_dict(new_state_dict, strict=True)

    def forward(self, x):
        images_cls_feature = self.dim_proj(x)  # [8, 50, 512]
        conv1d_out = self.conv_1d(images_cls_feature)  # [8, 48, 512]
        features_dino = self.sign_emb(conv1d_out)  # [8, 48, 512]
        return features_dino


class GateNetwork(nn.Module):
    def __init__(self, input_dim, num_experts=2):
        super(GateNetwork, self).__init__()
        self.fc = nn.Linear(input_dim, num_experts)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        logits = self.fc(x)
        prob_distribution = self.softmax(logits)
        return prob_distribution


class MOEModel(nn.Module):
    def __init__(self, gate_network):
        super(MOEModel, self).__init__()
        self.gate_network = gate_network

    def forward(self, x_feat, y_feat):
        # 计算 Gate 输出的概率分布
        bs, q_len, h_size = x_feat.shape
        x_feat = x_feat.reshape(-1, h_size)  # [bs*q_len, h_size]
        y_feat = y_feat.reshape(-1, h_size)  # [bs*q_len, h_size]
        gate_probs = self.gate_network(x_feat)  # [bs*q_len, 2]
        expert_outputs = torch.stack([x_feat, y_feat], dim=1)  #
        # 计算专家输出的加权和 torch.bmm ([bs*q_len, 1, 2] ,[bs*q_len, 2, 512]) = [bs*q_len, 1, 512]
        output = torch.bmm(gate_probs.unsqueeze(dim=1), expert_outputs).squeeze(1)
        output = output.reshape(bs, q_len, -1)
        return output


class DeepGateMoE(nn.Module):
    def __init__(self, input_dim=512, num_experts=3, hidden_dim=64):
        super().__init__()
        # 深度门控网络：1536 → 64 → ReLU → 3
        self.gate = nn.Sequential(
            nn.Linear(input_dim * num_experts, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(self, experts_feat):
        """
        输入:
            experts - 包含3个形状为 [q_len, 512] 的张量的列表
        输出:
            fused_output - 融合后的特征，形状 [q_len, 512]
        """
        bs, q_len, h_size = experts_feat[0].shape
        experts_feat = [x.reshape(bs * q_len, h_size) for x in experts_feat]

        # 拼接特征 (保留位置独立性)
        combined = torch.cat(experts_feat, dim=-1)  # [q_len, 3*512=1536]

        # 通过深度门控网络生成权重
        gate_scores = self.gate(combined)  # [q_len, 3]
        gate_weights = F.softmax(gate_scores, dim=-1)  # 按最后一个维度归一化

        # 加权融合
        stacked_experts = torch.stack(experts_feat, dim=1)  # [q_len, 3, 512]
        weighted_experts = stacked_experts * gate_weights.unsqueeze(-1)  # 广播乘法
        fused_output = weighted_experts.sum(dim=1)  # [q_len, 512]
        fused_output = fused_output.reshape(bs, q_len, h_size)

        return fused_output


class Dino_EX_frozen(nn.Module):
    def __init__(self):
        super(Dino_EX_frozen, self).__init__()
        model_path = "facebook/dinov2-small"
        # .to(dtype=torch.float16)
        self.dino_model = AutoModel.from_pretrained(model_path)

        h_size = self.dino_model.config.hidden_size  #
        self.conv_1d = TemporalConv(input_size=h_size, hidden_size=h_size, conv_type=0)
        modules = []  # 384 ——> 512
        modules.append(nn.Linear(h_size, 512))
        modules.append(nn.LayerNorm(512))
        modules.append(nn.ReLU(inplace=True))
        self.sign_emb = nn.Sequential(*modules)

    def forward(self, x):
        bs, q_len, c, w, h = x.shape  # bs, q_len, c, w, h
        x_merged = x.reshape(-1, c, w, h)
        features_dino = self.dino_model(x_merged).pooler_output
        features_dino = features_dino.reshape(bs, q_len, -1)
        features_dino = self.conv_1d(features_dino)
        features_dino = self.sign_emb(features_dino)
        return features_dino
