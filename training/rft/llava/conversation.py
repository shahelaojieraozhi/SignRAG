import dataclasses
from enum import auto, Enum
from typing import List, Tuple
import base64
from io import BytesIO
from PIL import Image
from typing import Optional, Union, Dict,  Any
from transformers.utils import TensorType
import os
from transformers import AutoTokenizer


class SeparatorStyle(Enum):
    """Different separator style."""

    SINGLE = auto()
    TWO = auto()
    MPT = auto()
    PLAIN = auto()
    LLAMA_2 = auto()
    QWEN = auto()  # fix: add qwen
    LLAMA_3 = auto()
    LLAMA_3_1 = auto()


@dataclasses.dataclass
class Conversation:
    """A class that keeps all conversation history."""

    system: str
    roles: List[str]
    messages: List[List[str]]
    offset: int
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE
    sep: str = "###"
    sep2: str = None
    version: str = "Unknown"

    tokenizer: Any = None
    # Stop criteria (the default one is EOS token)
    stop_str: Union[str, List[str]] = None
    # Stops generation if meeting any token in this list
    stop_token_ids: List[int] = None

    skip_next: bool = False

    def get_prompt(self, add_generation_prompt=False):
        messages = self.messages
        if len(messages) > 0 and type(messages[0][1]) is tuple:     # 多轮对话
            messages = self.messages.copy()
            init_role, init_msg = messages[0].copy()
            init_msg = init_msg[0].replace("<image>", "").strip()
            if "mmtag" in self.version:
                messages[0] = (init_role, init_msg)
                messages.insert(0, (self.roles[0], "<Image><image></Image>"))
                messages.insert(1, (self.roles[1], "Received."))
            else:
                messages[0] = (init_role, "<image>\n" + init_msg)

        if self.sep_style == SeparatorStyle.SINGLE:
            ret = self.system + self.sep
            for role, message in messages:
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + ": " + message + self.sep
                else:
                    ret += role + ":"

        elif self.sep_style == SeparatorStyle.QWEN:  # fix: add qwen2
            seps = [self.sep, self.sep2]
            ret = seps[0] + "system\n" + self.system + self.sep2 + "\n" #  
            for role, message in messages:
                ret += self.sep + role + "\n" + message + self.sep2 + "\n"
            # ret = ret.rstrip()  # 去掉末尾的 '\n'
            ret = ret[:-1]  # 去掉末尾的 '\n'

        elif self.sep_style == SeparatorStyle.TWO:
            seps = [self.sep, self.sep2]    # self.sep=' ', self.sep2='</s>'
            ret = self.system + seps[0]
            for i, (role, message) in enumerate(messages):
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + ": " + message + seps[i % 2]
                else:
                    ret += role + ":"
            
        elif self.sep_style == SeparatorStyle.MPT:
            ret = self.system + self.sep
            for role, message in messages:
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + message + self.sep
                else:
                    ret += role
        elif self.sep_style == SeparatorStyle.LLAMA_2:
            wrap_sys = lambda msg: (
                f"<<SYS>>\n{msg}\n<</SYS>>\n\n" if len(msg) > 0 else msg
            )
            wrap_inst = lambda msg: f"[INST] {msg} [/INST]"
            ret = ""

            for i, (role, message) in enumerate(messages):
                if i == 0:
                    assert message, "first message should not be none"
                    assert role == self.roles[0], "first message should come from user"
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    if i == 0:
                        message = wrap_sys(self.system) + message
                    if i % 2 == 0:
                        message = wrap_inst(message)
                        ret += self.sep + message
                    else:
                        ret += " " + message + " " + self.sep2
                else:
                    ret += ""
            ret = ret.lstrip(self.sep)

        elif self.sep_style == SeparatorStyle.LLAMA_3:
            chat_template_messages = [{"role": "system", "content": self.system}]
            for role, message in messages:
                if message:
                    if type(message) is tuple:
                        message, images = message
                        message = "<image>" * len(images) + message
                    chat_template_messages.append({"role": role, "content": message})

            # print(chat_template_messages)
            return self.tokenizer.apply_chat_template(
                chat_template_messages, tokenize=False, add_generation_prompt=add_generation_prompt
            )

        elif self.sep_style == SeparatorStyle.LLAMA_3_1:
            chat_template_messages = [{"role": "system", "content": self.system}]
            for role, message in messages:
                if message:
                    if type(message) is tuple:
                        message, images = message
                        message = "<image>" * len(images) + message
                    chat_template_messages.append({"role": role, "content": message})

            return self.tokenizer.apply_chat_template(
                chat_template_messages, tokenize=False, add_generation_prompt=add_generation_prompt
            )

        elif self.sep_style == SeparatorStyle.PLAIN:
            seps = [self.sep, self.sep2]
            ret = self.system
            for i, (role, message) in enumerate(messages):
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += message + seps[i % 2]
                else:
                    ret += ""
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

        return ret

    def append_message(self, role, message):
        self.messages.append([role, message])

    def process_image(
        self,
        image,
        image_process_mode,
        return_pil=False,
        image_format="PNG",
        max_len=1344,
        min_len=672,
    ):
        if image_process_mode == "Pad":

            def expand2square(pil_img, background_color=(122, 116, 104)):
                width, height = pil_img.size
                if width == height:
                    return pil_img
                elif width > height:
                    result = Image.new(pil_img.mode, (width, width), background_color)
                    result.paste(pil_img, (0, (width - height) // 2))
                    return result
                else:
                    result = Image.new(pil_img.mode, (height, height), background_color)
                    result.paste(pil_img, ((height - width) // 2, 0))
                    return result

            image = expand2square(image)
        elif image_process_mode in ["Default", "Crop"]:
            pass
        elif image_process_mode == "Resize":
            image = image.resize((336, 336))
        else:
            raise ValueError(f"Invalid image_process_mode: {image_process_mode}")
        if max(image.size) > max_len:
            max_hw, min_hw = max(image.size), min(image.size)
            aspect_ratio = max_hw / min_hw
            shortest_edge = int(min(max_len / aspect_ratio, min_len, min_hw))
            longest_edge = int(shortest_edge * aspect_ratio)
            W, H = image.size
            if H > W:
                H, W = longest_edge, shortest_edge
            else:
                H, W = shortest_edge, longest_edge
            image = image.resize((W, H))
        if return_pil:
            return image
        else:
            buffered = BytesIO()
            image.save(buffered, format=image_format)
            img_b64_str = base64.b64encode(buffered.getvalue()).decode()
            return img_b64_str

    def get_images(self, return_pil=False):
        images = []
        for i, (role, msg) in enumerate(self.messages[self.offset :]):
            if i % 2 == 0:
                if type(msg) is tuple:
                    msg, image, image_process_mode = msg
                    image = self.process_image(
                        image, image_process_mode, return_pil=return_pil
                    )
                    images.append(image)
        return images

    def to_gradio_chatbot(self):
        ret = []
        for i, (role, msg) in enumerate(self.messages[self.offset :]):
            if i % 2 == 0:
                if type(msg) is tuple:
                    msg, image, image_process_mode = msg
                    img_b64_str = self.process_image(
                        image, "Default", return_pil=False, image_format="JPEG"
                    )
                    img_str = f'<img src="data:image/jpeg;base64,{img_b64_str}" alt="user upload image" />'
                    msg = img_str + msg.replace("<image>", "").strip()
                    ret.append([msg, None])
                else:
                    ret.append([msg, None])
            else:
                ret[-1][-1] = msg
        return ret

    def copy(self):
        return Conversation(
            system=self.system,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2,
            version=self.version,
        )

    def dict(self):
        if len(self.get_images()) > 0:
            return {
                "system": self.system,
                "roles": self.roles,
                "messages": [
                    [x, y[0] if type(y) is tuple else y] for x, y in self.messages
                ],
                "offset": self.offset,
                "sep": self.sep,
                "sep2": self.sep2,
            }
        return {
            "system": self.system,
            "roles": self.roles,
            "messages": self.messages,
            "offset": self.offset,
            "sep": self.sep,
            "sep2": self.sep2,
        }


conv_vicuna_v0 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("Human", "Assistant"),
    messages=(
        (
            "Human",
            "What are the key differences between renewable and non-renewable energy sources?",
        ),
        (
            "Assistant",
            "Renewable energy sources are those that can be replenished naturally in a relatively "
            "short amount of time, such as solar, wind, hydro, geothermal, and biomass. "
            "Non-renewable energy sources, on the other hand, are finite and will eventually be "
            "depleted, such as coal, oil, and natural gas. Here are some key differences between "
            "renewable and non-renewable energy sources:\n"
            "1. Availability: Renewable energy sources are virtually inexhaustible, while non-renewable "
            "energy sources are finite and will eventually run out.\n"
            "2. Environmental impact: Renewable energy sources have a much lower environmental impact "
            "than non-renewable sources, which can lead to air and water pollution, greenhouse gas emissions, "
            "and other negative effects.\n"
            "3. Cost: Renewable energy sources can be more expensive to initially set up, but they typically "
            "have lower operational costs than non-renewable sources.\n"
            "4. Reliability: Renewable energy sources are often more reliable and can be used in more remote "
            "locations than non-renewable sources.\n"
            "5. Flexibility: Renewable energy sources are often more flexible and can be adapted to different "
            "situations and needs, while non-renewable sources are more rigid and inflexible.\n"
            "6. Sustainability: Renewable energy sources are more sustainable over the long term, while "
            "non-renewable sources are not, and their depletion can lead to economic and social instability.\n",
        ),
    ),
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)

conv_llama_2 = Conversation(
    system="""You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.""",
    roles=("USER", "ASSISTANT"),
    version="llama_v2",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="<s>",
    sep2="</s>",
)

conv_llava_llama_2 = Conversation(
    system="You are a helpful language and vision assistant. "
    "You are able to understand the visual content that the user provides, "
    "and assist the user with a variety of tasks using natural language.",
    roles=("USER", "ASSISTANT"),
    version="llama_v2",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="<s>",
    sep2="</s>",
)

conv_mpt = Conversation(
    system="""<|im_start|>system
A conversation between a user and an LLM-based AI assistant. The assistant gives helpful and honest answers.""",
    roles=("<|im_start|>user\n", "<|im_start|>assistant\n"),
    version="mpt",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.MPT,
    sep="<|im_end|>",
)

conv_llava_plain = Conversation(
    system="",
    roles=("", ""),
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.PLAIN,
    sep="\n",
)

conv_llava_v0 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("Human", "Assistant"),
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)

conv_llava_v0_mmtag = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
    "The assistant is able to understand the visual content that the user provides, and assist the user with a variety of tasks using natural language."
    "The visual content will be provided with the following format: <Image>visual content</Image>.",
    roles=("Human", "Assistant"),
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
    version="v0_mmtag",
)

conv_llava_v1 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("USER", "ASSISTANT"),
    version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
)

conv_llava_v1_mmtag = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
    "The assistant is able to understand the visual content that the user provides, and assist the user with a variety of tasks using natural language."
    "The visual content will be provided with the following format: <Image>visual content</Image>.",
    roles=("USER", "ASSISTANT"),
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
    version="v1_mmtag",
)

conv_mistral_instruct = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    version="llama_v2",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="",
    sep2="</s>",
)

conv_chatml_direct = Conversation(
    system="""<|im_start|>system
Answer the questions.""",
    roles=("<|im_start|>user\n", "<|im_start|>assistant\n"),
    version="mpt",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.MPT,
    sep="<|im_end|>",
)


conv_llama3 = Conversation(
    system="""<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nA chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.""",
    roles=(
        "<|start_header_id|>user<|end_header_id|>\n\n",
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
    ),
    version="llama3",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.MPT,
    sep="<|eot_id|>",
)

# You are a helpful assistant. Use your expertise to provide the most precise translation. Answer with one single German sentence.
conv_vicuna_v1 = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions.",
    roles=("USER", "ASSISTANT"),
    version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
)

# fix: add qwen
conv_qwen = Conversation(
    # system= "一位聋哑人与人工智能助手之间的对话。该助手能根据提供的手语视频信息和参考文本生成准确、流利的翻译文本。",  # SLT-RAG
    system="一位聋哑人与人工智能助手之间的对话。该助手能根据提供的手语视频信息生成准确、流利的中文翻译文本。", 
    # system="一位好奇的用户与人工智能助手之间的对话。该助手对用户的问题都能给出准确的回答。",
    # system="A chat between a curious user and an artificial intelligence assistant. "
    # "The assistant gives helpful, detailed, and polite answers to the user's questions.",
    roles=("user", "assistant"),
    version="qwen",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.QWEN,
    sep="<|im_start|>",
    sep2="<|im_end|>",
)

conv_qwen_rag = Conversation(
    # system=(
    #         "助手根据手语视频生成翻译文本。若提供检索到的相似文本，仅作为参考证据，可能存在噪声；"
    #         "助手需以视频信息为主，综合判断，不能直接照抄或编造未给信息。"
    #         ),  # TODO: 训一下，看看这个prompt的效果
    system= "一位聋哑人与人工智能助手之间的对话。该助手能根据提供的手语视频信息和参考文本生成准确、流利的翻译文本。",  # SLT-RAG
    # system="A chat between a curious user and an artificial intelligence assistant. "
    # "The assistant gives helpful, detailed, and polite answers to the user's questions.",
    roles=("user", "assistant"),
    version="qwen",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.QWEN,
    sep="<|im_start|>",
    sep2="<|im_end|>",
)

conv_qwen_rag_dep = Conversation(
    # Default overwritten by apply_qwen_variant_system / get_qwen_system_for_version.
    system=(
        "助手根据手语视频生成翻译文本。若提供检索到的相似文本，仅作为参考证据，可能存在噪声；"
        "助手需以视频信息为主，综合判断，不能直接照抄或编造未给信息。"
    ),
    roles=("user", "assistant"),
    version="qwen",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.QWEN,
    sep="<|im_start|>",
    sep2="<|im_end|>",
)

conv_llava_llama_3 = Conversation(
    system="You are a helpful language and vision assistant. "
    "You are able to understand the visual content that the user provides, "
    "and assist the user with a variety of tasks using natural language.",
    # roles=("<|start_header_id|>user", "<|start_header_id|>assistant"),
    roles=("user", "assistant"),
    version="llama_3",
    messages=[],
    offset=0,
    sep_style=SeparatorStyle.LLAMA_3,
    # tokenizer=llama_tokenizer,
    stop_token_ids=[128009],
)

conv_llava_llama_3_1 = Conversation(
    # system="You are a helpful language and vision assistant. "
    # "You are able to understand the visual content that the user provides, and assist the user with a variety of tasks using natural language.",
    system="A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions.",
    # roles=("<|start_header_id|>user", "<|start_header_id|>assistant"),
    roles=("user", "assistant"),
    version="llama_3_1",
    messages=[],
    offset=0,
    sep_style=SeparatorStyle.LLAMA_3_1,
    # tokenizer=llama_tokenizer,
    stop_token_ids=[128009, 128008, 128001],
)

default_conversation = conv_vicuna_v1

conv_templates = {
    "default": conv_vicuna_v0,
    "v0": conv_vicuna_v0,
    "v1": conv_vicuna_v1,
    "vicuna_v1": conv_vicuna_v1,
    "llama_2": conv_llama_2,
    "mistral_instruct": conv_mistral_instruct,
    "chatml_direct": conv_chatml_direct,
    "mistral_direct": conv_chatml_direct,
    "plain": conv_llava_plain,
    "v0_plain": conv_llava_plain,
    "llava_v0": conv_llava_v0,
    "v0_mmtag": conv_llava_v0_mmtag,
    "llava_v1": conv_llava_v1,
    "v1_mmtag": conv_llava_v1_mmtag,
    "llava_llama_2": conv_llava_llama_2,
    "mpt": conv_mpt,
    "qwen": conv_qwen,
    "qwen_rag": conv_qwen_rag,
    "qwen_rag_dep": conv_qwen_rag_dep,
    "llama_3": conv_llava_llama_3,
    "llama_3_1": conv_llava_llama_3_1,
}


_ZH_DATASETS = {
    "csl-daily",
    "csl_daily",
    "csl-news",
    "csl_news",
    "buu-sl",
    "buu_sl",
    "buu",
}


def infer_dataset_from_paths(
    data_path_prefix: Optional[str] = None,
    image_feature_path: Optional[str] = None,
    keypoint_path: Optional[str] = None,
) -> str:
    """从 data / feature / pose 等路径片段自动识别数据集。"""
    combined = " ".join(
        p for p in (data_path_prefix, image_feature_path, keypoint_path) if p
    ).lower().replace("_", "-")
    if not combined:
        return "default"

    if "p14t" in combined or "phonexi" in combined:
        return "p14t"
    if "csl-daily" in combined or "csl-news" in combined or "cslnews" in combined:
        return "csl-daily"
    if "buu" in combined:
        return "csl-daily"
    if "openasl" in combined or "open-asl" in combined:
        return "openasl"
    if "h2s" in combined:
        return "h2s"
    if "/asl/" in combined or combined.endswith("/asl") or combined.endswith("-asl"):
        return "openasl"
    if "csl" in combined:
        return "csl-daily"
    return "default"


def infer_dataset_from_path(data_path_prefix: Optional[str]) -> str:
    return infer_dataset_from_paths(data_path_prefix=data_path_prefix)


def dataset_prompt_language(dataset_name: str) -> str:
    """返回 system prompt 使用的语言代码：zh / en / de。"""
    dataset = dataset_name.lower()
    if dataset in _ZH_DATASETS:
        return "zh"
    if dataset == "p14t":
        return "de"
    return "en"


def _normalize_qwen_dataset(
    dataset_name: Optional[str] = None, data_path_prefix: Optional[str] = None
) -> str:
    return (dataset_name or infer_dataset_from_path(data_path_prefix)).lower()


def get_qwen_system(
    dataset_name: Optional[str] = None, data_path_prefix: Optional[str] = None
) -> str:
    """SLT-SFT: system prompt without RAG reference in the template."""
    dataset = _normalize_qwen_dataset(dataset_name, data_path_prefix)

    if dataset in _ZH_DATASETS:
        return (
            "一位聋哑人与人工智能助手之间的对话。该助手能根据提供的手语视频信息"
            "生成准确、流利的翻译文本。"
        )

    if dataset in {"h2s", "openasl", "default"}:
        return (
            "A conversation between a deaf person and an artificial intelligence assistant. "
            "The assistant generates accurate and fluent translation text based on the "
            "provided sign language video information."
        )

    if dataset == "p14t":
        return (
            "Ein Gespraech zwischen einer gehoerlosen Person und einem KI-Assistenten. "
            "Der Assistent erzeugt auf Basis der bereitgestellten Gebaerdensprach-Videoinformationen "
            "einen genauen und fluessigen Uebersetzungstext."
        )

    return get_qwen_system(dataset_name="h2s")


def get_qwen_rag_system(
    dataset_name: Optional[str] = None, data_path_prefix: Optional[str] = None
) -> str:
    """SLT-RAG: system prompt mentioning reference texts."""
    dataset = _normalize_qwen_dataset(dataset_name, data_path_prefix)

    if dataset in _ZH_DATASETS:
        return (
            "一位聋哑人与人工智能助手之间的对话。该助手能根据提供的手语视频信息和参考文本"
            "生成准确、流利的翻译文本。"
        )

    if dataset in {"h2s", "openasl", "default"}:
        return (
            "A conversation between a deaf person and an artificial intelligence assistant. "
            "The assistant generates accurate and fluent translation text based on the "
            "provided sign language video information and reference texts."
        )

    if dataset == "p14t":
        return (
            "Ein Gespraech zwischen einer gehoerlosen Person und einem KI-Assistenten. "
            "Der Assistent erzeugt auf Basis der bereitgestellten Gebaerdensprach-Videoinformationen "
            "und Referenztexten einen genauen und fluessigen Uebersetzungstext."
        )

    return get_qwen_rag_system(dataset_name="h2s")


def get_qwen_rag_dep_system(
    dataset_name: Optional[str] = None, data_path_prefix: Optional[str] = None
) -> str:
    dataset = _normalize_qwen_dataset(dataset_name, data_path_prefix)

    if dataset in _ZH_DATASETS:
        return (
            "助手根据手语视频生成翻译文本。若提供检索到的相似文本，仅作为参考证据，可能存在噪声；"
            "助手需以视频信息为主，综合判断，不能直接照抄或编造未给信息。"
        )

    if dataset in {"h2s", "openasl", "default"}:
        return (
            "The assistant generates the translation text based on the sign language video. "
            "If similar retrieved texts are provided, they serve only as reference evidence and may contain noise; "
            "the assistant should prioritize the video information, make a comprehensive judgment, "
            "and should not directly copy or fabricate information not provided."
        )

    if dataset == "p14t":
        return (
            "Der Assistent erzeugt den Uebersetzungstext auf Basis des Gebaerdensprachvideos. "
            "Wenn aehnliche abgerufene Texte bereitgestellt werden, dienen sie nur als Referenzbelege und koennen Rauschen enthalten; "
            "der Assistent soll die Videoinformation priorisieren, eine umfassende Bewertung vornehmen und keine nicht gegebenen Informationen direkt uebernehmen oder erfinden."
        )

    return get_qwen_rag_dep_system(dataset_name="h2s")


def apply_qwen_system(
    dataset_name: Optional[str] = None, data_path_prefix: Optional[str] = None
) -> str:
    system_prompt = get_qwen_system(
        dataset_name=dataset_name, data_path_prefix=data_path_prefix
    )
    conv_qwen.system = system_prompt
    conv_templates["qwen"].system = system_prompt
    return system_prompt


def apply_qwen_rag_system(
    dataset_name: Optional[str] = None, data_path_prefix: Optional[str] = None
) -> str:
    system_prompt = get_qwen_rag_system(
        dataset_name=dataset_name, data_path_prefix=data_path_prefix
    )
    conv_qwen_rag.system = system_prompt
    conv_templates["qwen_rag"].system = system_prompt
    return system_prompt


def apply_qwen_rag_dep_system(
    dataset_name: Optional[str] = None, data_path_prefix: Optional[str] = None
) -> str:
    system_prompt = get_qwen_rag_dep_system(
        dataset_name=dataset_name, data_path_prefix=data_path_prefix
    )
    conv_qwen_rag_dep.system = system_prompt
    conv_templates["qwen_rag_dep"].system = system_prompt
    return system_prompt


_QWEN_SYSTEM_GETTERS = {
    "qwen": get_qwen_system,
    "qwen_rag": get_qwen_rag_system,
    "qwen_rag_dep": get_qwen_rag_dep_system,
}


def get_qwen_system_for_version(
    version: str,
    dataset_name: Optional[str] = None,
    data_path_prefix: Optional[str] = None,
    image_feature_path: Optional[str] = None,
    keypoint_path: Optional[str] = None,
) -> str:
    """按 qwen / qwen_rag / qwen_rag_dep 与数据集返回对应语言的 system prompt。"""
    if version not in _QWEN_SYSTEM_GETTERS:
        raise ValueError(f"Unsupported qwen conversation version: {version!r}")
    resolved_dataset = dataset_name or infer_dataset_from_paths(
        data_path_prefix=data_path_prefix,
        image_feature_path=image_feature_path,
        keypoint_path=keypoint_path,
    )
    return _QWEN_SYSTEM_GETTERS[version](
        dataset_name=resolved_dataset,
        data_path_prefix=data_path_prefix,
    )


def apply_qwen_variant_system(
    version: str,
    dataset_name: Optional[str] = None,
    data_path_prefix: Optional[str] = None,
    image_feature_path: Optional[str] = None,
    keypoint_path: Optional[str] = None,
) -> str:
    system_prompt = get_qwen_system_for_version(
        version=version,
        dataset_name=dataset_name,
        data_path_prefix=data_path_prefix,
        image_feature_path=image_feature_path,
        keypoint_path=keypoint_path,
    )
    if version == "qwen":
        conv_qwen.system = system_prompt
        conv_templates["qwen"].system = system_prompt
    elif version == "qwen_rag":
        conv_qwen_rag.system = system_prompt
        conv_templates["qwen_rag"].system = system_prompt
    elif version == "qwen_rag_dep":
        conv_qwen_rag_dep.system = system_prompt
        conv_templates["qwen_rag_dep"].system = system_prompt
    else:
        raise ValueError(f"Unsupported qwen conversation version: {version!r}")
    return system_prompt


def apply_qwen_chat_template(
    tokenizer,
    messages,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """Qwen3 chat template with thinking disabled by default for SLT.

    Qwen3 defaults to thinking mode; without ``enable_thinking=False`` the model
    often emits a leading ``<think>`` token that is NOT skipped by
    ``skip_special_tokens=True`` and poisons character-level BLEU/ROUGE.
    """
    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=enable_thinking, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def build_qwen_chat_prompt(tokenizer, system_prompt: str, instruction: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
    ]
    return apply_qwen_chat_template(
        tokenizer, messages, add_generation_prompt=True, enable_thinking=False
    )


def _sample_instruction(sample: dict) -> str:
    return sample["conversations"][0]["value"]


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
    log_dir: Optional[str] = None,
    also_print: bool = True,
) -> str:
    """Write training/inference system prompts and dialog templates to logs/log_{time}.txt."""
    from datetime import datetime

    data_path_prefix = getattr(data_args, "data_path", None) or getattr(
        data_args, "data_path_prefix", None
    )
    image_feature_path = getattr(data_args, "image_feature_path", None)
    keypoint_path = getattr(data_args, "keypoint_path", None)

    dataset_name = infer_dataset_from_paths(
        data_path_prefix=data_path_prefix,
        image_feature_path=image_feature_path,
        keypoint_path=keypoint_path,
    )
    prompt_lang = dataset_prompt_language(dataset_name)

    train_instruction = _sample_instruction(train_sample)
    infer_instruction = _sample_instruction(infer_sample)

    if model_version in {"qwen", "qwen_rag", "qwen_rag_dep"}:
        train_system = get_qwen_system_for_version(
            model_version,
            dataset_name=dataset_name,
            data_path_prefix=data_path_prefix,
            image_feature_path=image_feature_path,
            keypoint_path=keypoint_path,
        )
        infer_system = train_system
        train_full_prompt = build_qwen_chat_prompt(
            tokenizer, train_system, train_instruction
        )
        infer_full_prompt = build_qwen_chat_prompt(
            tokenizer, infer_system, infer_instruction
        )
    else:
        train_system = default_conversation.system
        infer_system = train_system
        conv = default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], train_instruction)
        conv.append_message(conv.roles[1], None)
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
        "[Inference instruction] (first test/dev sample)",
        infer_instruction,
        "-" * 80,
        "[Full inference prompt]",
        infer_full_prompt,
        "=" * 80,
    ]
    content = "\n".join(lines) + "\n"

    if log_dir is None:
        log_dir = os.path.join(os.environ.get("REPO_HOME", os.getcwd()), "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%y%m%d%H%M")
    log_path = os.path.join(log_dir, f"log_{ts}.txt")
    if os.path.exists(log_path):
        ts = datetime.now().strftime("%y%m%d%H%M%S")
        log_path = os.path.join(log_dir, f"log_{ts}.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(content)

    abs_path = os.path.abspath(log_path)
    print(f"[Dialog template] saved to {abs_path}")
    if also_print:
        print(content)
    return log_path


if __name__ == "__main__":
    print(default_conversation.get_prompt())
