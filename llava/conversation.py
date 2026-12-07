"""Prompts and chat-template helpers for SignRAG (retrieval-dependent SLT)."""

from typing import Optional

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
    combined = " ".join(p for p in (data_path_prefix, image_feature_path, keypoint_path) if p)
    combined = combined.lower().replace("_", "-")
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
    if "csl" in combined:
        return "csl-daily"
    return "default"


def _normalize_dataset(dataset_name: Optional[str] = None, data_path_prefix: Optional[str] = None) -> str:
    return (dataset_name or infer_dataset_from_paths(data_path_prefix=data_path_prefix)).lower()


def get_qwen_system(
    dataset_name: Optional[str] = None,
    data_path_prefix: Optional[str] = None,
) -> str:
    """SLT-SFT: system prompt without RAG reference in the template."""
    dataset = _normalize_dataset(dataset_name, data_path_prefix)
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
    dataset_name: Optional[str] = None,
    data_path_prefix: Optional[str] = None,
) -> str:
    """SLT-RAG: system prompt mentioning reference texts."""
    dataset = _normalize_dataset(dataset_name, data_path_prefix)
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
    dataset_name: Optional[str] = None,
    data_path_prefix: Optional[str] = None,
) -> str:
    dataset = _normalize_dataset(dataset_name, data_path_prefix)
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


_QWEN_SYSTEM_GETTERS = {
    "qwen": get_qwen_system,
    "qwen_rag": get_qwen_rag_system,
    "qwen_rag_dep": get_qwen_rag_dep_system,
}


def get_qwen_system_for_version(
    version: str = "qwen_rag_dep",
    dataset_name: Optional[str] = None,
    data_path_prefix: Optional[str] = None,
    image_feature_path: Optional[str] = None,
    keypoint_path: Optional[str] = None,
) -> str:
    """Return the system prompt for a given qwen* version and dataset."""
    if version not in _QWEN_SYSTEM_GETTERS:
        raise ValueError(f"Unsupported conversation version for SignRAG: {version!r}")
    resolved = dataset_name or infer_dataset_from_paths(
        data_path_prefix=data_path_prefix,
        image_feature_path=image_feature_path,
        keypoint_path=keypoint_path,
    )
    return _QWEN_SYSTEM_GETTERS[version](
        dataset_name=resolved, data_path_prefix=data_path_prefix
    )


def apply_qwen_chat_template(
    tokenizer,
    messages,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)
