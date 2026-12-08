"""Inference entry point for SignRAG (sign language translation)."""

import argparse
import os

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

import utils
import data
from data import create_infer_loader
from llava.model.language_model.llava_qwen import LlavaQwen3ForCausalLM


def parse_args():
    parser = argparse.ArgumentParser(description="SignRAG inference")
    parser.add_argument("--model_dir", required=True, help="Path to merged SignRAG model directory")
    parser.add_argument("--non_lora_trainables", default=None, help="Path to non_lora_trainables.bin (default: <model_dir>/non_lora_trainables.bin)")
    parser.add_argument("--v_init_model", required=True, help="Path to the mBART-based visual encoder init model (mytran_*_512)")
    parser.add_argument("--data_path", required=True, help="Path to a gzipped pickle dataset (e.g. rag_dep.test)")
    parser.add_argument("--keypoint_path", required=True, help="Path to pose_format directory (raw keypoints)")
    parser.add_argument("--data_version", default="CSL_Daily", help="Pose data version")
    parser.add_argument(
        "--language",
        default="zh",
        choices=["zh", "en", "de"],
        help="Target language code (zh/en/de). 'zh' enables character-level BLEU/ROUGE.",
    )
    parser.add_argument(
        "--version",
        default="qwen",
        choices=["qwen", "qwen_rag", "qwen_rag_dep"],
        help="Prompt/system version. Must match the version the checkpoint was trained with. "
        "'qwen' is the plain-SLT prompt used by the CSL-Daily SFT/GRPO checkpoints.",
    )
    parser.add_argument(
        "--model_max_length",
        type=int,
        default=1024,
        help="Max sequence length for the tokenizer / truncation. Must match training (1024).",
    )
    parser.add_argument(
        "--lora_path",
        default=None,
        help="Optional LoRA adapter directory (adapter_config.json + adapter_model.safetensors) "
        "merged into --model_dir in memory right before inference. Use this when the "
        "adapter has not been merged offline by scripts/merge.sh.",
    )
    parser.add_argument("--output_dir", default="./outputs", help="Directory for inference artifacts")
    parser.add_argument("--infer_batch_size", type=int, default=2)
    parser.add_argument("--infer_num_workers", type=int, default=4)
    parser.add_argument("--beam_size", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument(
        "--enable_thinking",
        type=int,
        default=0,
        help="Qwen3 chat-template thinking mode. 0 (default) -> the non-thinking "
        "prompt ('<think>\\n\\n</think>' is pre-filled), matching the RFT/GRPO stage. "
        "1 -> the thinking prompt, matching the SFT stage.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only evaluate the first N samples (0 = all). Useful for a quick smoke test.",
    )
    parser.add_argument(
        "--length_grouped",
        type=int,
        default=1,
        help="Group samples with similar video length into the same batch (1/0). "
        "Mirrors the LengthGroupedDistributedBatchSampler used during RFT evaluation, "
        "so the padding pattern matches the reference numbers.",
    )
    parser.add_argument("--attn_implementation", default="sdpa")
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    return parser.parse_args()


def merge_lora_adapter(model, lora_path):
    """Merge a PEFT LoRA adapter into `model` in place and return the model.

    Mirrors tools/merge_lora.py, but works on an already-loaded model so that
    inference does not require writing out a full merged checkpoint.

    The adapter directory must contain `adapter_config.json` (for r / lora_alpha)
    and `adapter_model.safetensors`.

    The merge is done per module (in place on the base weight) instead of
    round-tripping a full `state_dict()`: for an 8B model the latter would
    need ~2x the model size in extra host memory.
    """
    import json

    from safetensors.torch import load_file

    cfg_path = os.path.join(lora_path, "adapter_config.json")
    weights_path = os.path.join(lora_path, "adapter_model.safetensors")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"adapter_config.json not found in {lora_path}")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"adapter_model.safetensors not found in {lora_path}")

    with open(cfg_path) as handle:
        cfg = json.load(handle)
    scaling = int(cfg["lora_alpha"]) / int(cfg["r"])

    state = load_file(weights_path)
    # Normalize adapter keys to "<module_path>.lora_A.weight" / ".lora_B.weight".
    norm = {}
    for key, value in state.items():
        nk = key
        for prefix in ("base_model.model.", "base_model."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
                break
        nk = nk.replace(".lora_A.default.weight", ".lora_A.weight")
        nk = nk.replace(".lora_B.default.weight", ".lora_B.weight")
        norm[nk] = value

    # Group by the target module path.
    pairs = {}
    for key in norm:
        if key.endswith(".lora_A.weight"):
            pairs.setdefault(key[: -len(".lora_A.weight")], {})["A"] = norm[key]
        elif key.endswith(".lora_B.weight"):
            pairs.setdefault(key[: -len(".lora_B.weight")], {})["B"] = norm[key]

    if not pairs:
        raise ValueError(f"No LoRA weights found in {weights_path}")

    # Map "<module_path>" -> the actual nn.Module of the loaded model.
    modules = dict(model.named_modules())

    merged = 0
    skipped = []
    for module, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            skipped.append(module)
            continue
        target = modules.get(module)
        if target is None:
            skipped.append(module)
            continue
        base = getattr(target, "weight", None)
        if base is None:
            skipped.append(module)
            continue
        # Adapter weights are loaded on CPU; move them to the base tensor's device
        # so the merge also works when the model already lives on GPU.
        a = ab["A"].to(device=base.device, dtype=torch.float32)
        b = ab["B"].to(device=base.device, dtype=torch.float32)
        delta = (b @ a) * scaling
        if delta.shape != base.shape:
            skipped.append(module)
            continue
        with torch.no_grad():
            base.add_(delta.to(base.dtype))
        merged += 1

    print(f"[LoRA] merged {merged}/{len(pairs)} modules from {lora_path} (scaling={scaling})")
    if skipped:
        print(f"[LoRA] WARNING skipped {len(skipped)} modules, e.g. {skipped[:5]}")
    return model


NO_RAG_INSTRUCTION = "<image>\n将视觉信息转换成中文文本。"


def resolve_eval_questions(data_path):
    """Load the evaluation set, falling back to the RAG label file if needed.

    The plain-SLT evaluation set is `llava_style.<split>`, i.e. samples with the
    instruction "<image>\\n将视觉信息转换成中文文本。". Some checkouts only ship
    `rag_dep.<split>`; there the plain-SLT prompt is rebuilt from scratch:
    the reference text is the `text` field and the instruction is replaced by
    the plain no-retrieval one. The sample order is identical to the one of
    `llava_style.<split>` (verified against the reference dump).
    """
    candidates = [data_path]
    base, ext = os.path.splitext(data_path)
    if os.path.basename(base) == "llava_style":
        candidates.append(base.replace("llava_style", "rag_dep") + ext)

    for candidate in candidates:
        if not os.path.isfile(candidate):
            continue
        questions = utils.load_dataset_file(candidate)
        if isinstance(questions, dict):
            questions = list(questions.values())

        first = questions[0]["conversations"][0]["value"]
        if first.startswith("<image>这是手语视频信息"):
            # RAG label file -> rebuild the plain-SLT (no retrieval) version.
            for item in questions:
                item["conversations"] = [
                    {"from": "human", "value": NO_RAG_INSTRUCTION},
                    {"from": "gpt", "value": item.get("text", item["conversations"][1]["value"])},
                ]
        return questions, candidate

    raise FileNotFoundError(
        f"Evaluation file not found. Tried: {candidates}. "
        "Expected the plain-SLT label file (llava_style.<split>) or the RAG one (rag_dep.<split>)."
    )


def main():
    args = parse_args()

    if args.torch_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.torch_dtype == "float16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if distributed:
        import torch.distributed as dist

        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    non_lora_path = args.non_lora_trainables or os.path.join(args.model_dir, "non_lora_trainables.bin")

    model_args = type("ModelArgs", (), {})()
    model_args.model_name_or_path = args.model_dir
    model_args.version = args.version
    model_args.vision_tower = None
    model_args.mm_vision_select_layer = -1
    model_args.mm_vision_select_feature = "patch"
    model_args.pretrain_mm_mlp_adapter = None
    model_args.mm_patch_merge_type = "flat"
    model_args.mm_projector_type = "mlp2x_gelu"
    model_args.mm_use_im_patch_token = False
    model_args.lora_modules = "q_proj,v_proj"
    model_args.v_init_model = args.v_init_model
    model_args.sft_model = os.path.dirname(non_lora_path)
    model_args.load_ve_from_non_lora = True
    model_args.use_flex_visual_encoder = True
    model_args.freeze_slt_vision = True
    model_args.attn_implementation = args.attn_implementation
    model_args.tune_mm_mlp_adapter = False
    model_args.pretrained_ve = non_lora_path
    # The visual encoder is built on the same device as the LLM.
    model_args.vision_device = device

    data_args = type("DataArgs", (), {})()
    data_args.data_path = args.data_path
    data_args.keypoint_path = args.keypoint_path
    data_args.data_version = args.data_version
    data_args.infer_batch_size = args.infer_batch_size
    data_args.infer_num_workers = args.infer_num_workers
    data_args.language = args.language
    data_args.version = args.version
    data_args.enable_thinking = bool(args.enable_thinking)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Model
    model_init_kwargs = {
        "attn_implementation": args.attn_implementation,
        "torch_dtype": torch_dtype,
        "use_cache": False,
        "device_map": ({"": device} if (distributed or device != "cuda") else "cuda"),
        "trust_remote_code": True,
    }

    model = LlavaQwen3ForCausalLM.from_pretrained(args.model_dir, **model_init_kwargs)

    # The checkpoint ships a sampling generation_config (do_sample/temperature/
    # top_p). Machine translation needs greedy/beam search, so force the
    # deterministic knobs explicitly instead of relying on the do_sample=False
    # override (which only triggers a warning).
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    # Optional: merge a LoRA adapter (e.g. the RFT/GRPO adapter) into the base
    # weights before inference. This mirrors tools/merge_lora.py but happens
    # in-memory, so no extra ~16GB checkpoint is written to disk.
    if args.lora_path:
        model = merge_lora_adapter(model, args.lora_path)

    # Vision modules
    model.get_model().initialize_vision_modules(model_args=model_args, fsdp=None)
    model.config.use_flex_visual_encoder = model_args.use_flex_visual_encoder
    vision_tower = model.get_vision_tower()
    if vision_tower is not None:
        vision_tower.to(dtype=torch_dtype, device="cpu")
    model.get_model().mm_projector.to(dtype=torch_dtype, device=device)
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length
    model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    # Load non-lora trainables (visual encoder + projector). Remap Peft-style
    # keys (base_model.model.*) to the merged (non-Peft) model layout.
    if os.path.isfile(non_lora_path):
        state_dict = torch.load(non_lora_path, map_location="cpu")
        remapped = {}
        for k, v in state_dict.items():
            nk = k
            if nk.startswith("base_model.model."):
                nk = nk[len("base_model.model."):]
            elif nk.startswith("base_model."):
                nk = nk[len("base_model."):]
            remapped[nk] = v
        ret = model.load_state_dict(remapped, strict=False)
        print("Missing keys:", len(ret.missing_keys))
        print("Unexpected keys:", len(ret.unexpected_keys))
        if ret.unexpected_keys:
            print("Unexpected (first 5):", ret.unexpected_keys[:5])
    else:
        raise FileNotFoundError(f"non_lora_trainables.bin not found: {non_lora_path}")

    model.eval()
    if str(device).startswith("cuda"):
        model.to(device)

    # Data
    questions, resolved_path = resolve_eval_questions(args.data_path)
    print(f"[data] loaded {len(questions)} samples from {resolved_path}", flush=True)
    if args.limit and args.limit > 0:
        questions = questions[: args.limit]
    print(f"[rank {rank}] world_size={world_size} distributed={distributed} "
          f"n_questions={len(questions)}", flush=True)

    # Batching strategy.
    #   length_grouped=1 : sort by video length and give every rank the same
    #                      slice of each global batch, exactly like the
    #                      LengthGroupedDistributedBatchSampler used by the RFT
    #                      evaluation. Keeps the padding pattern identical to
    #                      the reference run.
    #   length_grouped=0 : plain sequential batches, one shard per rank.
    if args.length_grouped:
        lengths = data.compute_keypoint_lengths(questions, data_args)
        batches = data.build_length_grouped_batches(
            questions,
            batch_size=args.infer_batch_size,
            world_size=world_size,
            rank=rank,
            lengths=lengths,
        )
        print(f"[rank {rank}] length-grouped batching: {len(batches)} batches", flush=True)
        loader = data.create_infer_loader(
            questions, tokenizer, data_args, batch_size=args.infer_batch_size, batches=batches
        )
        batch_indices = batches
    else:
        if distributed:
            sharded_indices = list(range(rank, len(questions), world_size))
        else:
            sharded_indices = list(range(len(questions)))
        sharded_questions = [questions[i] for i in sharded_indices]
        loader = create_infer_loader(
            sharded_questions, tokenizer, data_args, batch_size=args.infer_batch_size
        )
        # Recover the original dataset index of every sample of every batch.
        batch_indices = []
        cursor = 0
        for _ in range(len(loader)):
            size = len(sharded_indices[cursor : cursor + args.infer_batch_size])
            batch_indices.append(sharded_indices[cursor : cursor + size])
            cursor += size

    model.config.slt_batch_inference = True
    model.config.tokenizer_padding_side = "left"

    local_results = []
    for batch, indices in zip(tqdm(loader, disable=(rank != 0 if distributed else False)), batch_indices):
        input_ids, attention_mask, image_tensor, text_token, image_mask = batch
        with torch.inference_mode():
            output = model.generate(
                input_ids.to(device),
                attention_mask=attention_mask.to(device),
                img_mask=image_mask.to(device),
                images=utils.move_images_to_device(image_tensor, device),
                do_sample=False,
                num_beams=args.beam_size,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        text_token = text_token.to(device)
        bs = input_ids.shape[0]
        for i in range(bs):
            local_results.append((indices[i], output[i, :].detach().cpu(), text_token[i, :].detach().cpu()))

    if distributed:
        import torch.distributed as dist

        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_results)
        dist.barrier()
        if rank != 0:
            return
        all_results = []
        for r in gathered:
            if r:
                all_results.extend(r)
        all_results.sort(key=lambda x: x[0])
    else:
        all_results = local_results

    tgt_pres = [x[1] for x in all_results]
    tgt_refs = [x[2] for x in all_results]

    from torch.nn.utils.rnn import pad_sequence

    tgt_pres = pad_sequence(tgt_pres, batch_first=True, padding_value=tokenizer.pad_token_id)
    tgt_refs = pad_sequence(tgt_refs, batch_first=True, padding_value=tokenizer.pad_token_id)

    tgt_pres = tokenizer.batch_decode(tgt_pres, skip_special_tokens=True)
    tgt_refs = tokenizer.batch_decode(tgt_refs, skip_special_tokens=True)
    tgt_pres = utils.strip_qwen_thinking_batch(tgt_pres)

    # Metrics
    if args.language == "zh":
        tgt_pres_metric = [' '.join(list(r.replace(" ", '').replace("\n", ''))) for r in tgt_pres]
        tgt_refs_metric = [' '.join(list(r.replace(" ", ''))) for r in tgt_refs]
    else:
        tgt_pres_metric = tgt_pres
        tgt_refs_metric = tgt_refs

    n_empty = sum(1 for p in tgt_pres_metric if p is None or not str(p).strip())
    if n_empty:
        print(f"[evaluate] {n_empty}/{len(tgt_pres_metric)} empty hypotheses; using ' ' placeholder")
    tgt_pres_m = [p if (p is not None and str(p).strip()) else " " for p in tgt_pres_metric]
    tgt_refs_m = [r if (r is not None and str(r).strip()) else " " for r in tgt_refs_metric]

    bleu, rouge = utils.translation_performance(tgt_refs_m, tgt_pres_m)
    metrics = {
        "Bleu_1": bleu["bleu1"],
        "Bleu_2": bleu["bleu2"],
        "Bleu_3": bleu["bleu3"],
        "Bleu_4": bleu["bleu4"],
        "ROUGE_L": rouge,
    }

    print("Metrics: ", metrics)

    # Save artifacts
    with open(os.path.join(args.output_dir, "tmp_pres.txt"), "w") as f:
        for p in tgt_pres:
            f.write((p.replace("\n", "") if p is not None else "None") + "\n")
    with open(os.path.join(args.output_dir, "tmp_refs.txt"), "w") as f:
        for r in tgt_refs:
            f.write((r if r is not None else "None") + "\n")

    # Same layout as the RFT result_bleu.txt, so the two can be compared
    # directly (the reference file lists "test_result" + the metrics dict).
    split_name = os.path.splitext(os.path.basename(args.data_path))[-1] or "result"
    with open(os.path.join(args.output_dir, "result_bleu.txt"), "w") as f:
        f.write(f"{split_name}\n")
        f.write(str(metrics) + "\n")
        f.write("\n")

    print("Saved artifacts to", args.output_dir)


if __name__ == "__main__":
    main()
