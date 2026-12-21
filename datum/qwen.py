"""Qwen 3.5 chat formatting, loss and single-step generation."""

from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

from .protocol import Example

BASE = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
END = "<|im_end|>"

# Match both the hybrid text decoder and the image tower, excluding embeddings.
LORA_TARGETS = (
    r".*(language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj|"
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj))|visual\.(blocks\.\d+\.(attn\.(qkv|proj)|"
    r"mlp\.linear_fc[12])|merger\.linear_fc[12]))$"
)


def load(source: str | Path, device: torch.device):
    revision = REVISION if str(source) == BASE else None
    processor = AutoProcessor.from_pretrained(source, revision=revision)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        source, revision=revision, dtype=dtype, attn_implementation="sdpa"
    )
    return model.to(device), processor


def append_text(inputs, tokens):
    """Preserve the inference prefix even if adjacent whitespace would merge."""
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in inputs:
            extra = (
                tokens
                if key == "input_ids"
                else torch.full_like(tokens, int(key == "attention_mask"))
            )
            inputs[key] = torch.cat((inputs[key], extra[None]), dim=1)


def encode(processor, example: Example, *, training: bool, frames=None):
    """Tokenize an observation. Only supervised calls can append an answer."""
    prompt = processor.apply_chat_template(
        example.messages(), tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    if training and not example.answer:
        raise ValueError("a training record needs a label or an answer")
    images = example.load_images() if frames is None else frames
    inputs = processor(text=[prompt], images=images or None, return_tensors="pt")
    if training:
        answer_ids = processor.tokenizer.encode(example.answer + END, add_special_tokens=False)
        prefix = inputs["input_ids"].size(1)
        append_text(inputs, inputs["input_ids"].new_tensor(answer_ids))
        inputs["labels"] = inputs["input_ids"].clone()
        inputs["labels"][:, :prefix] = -100
    return inputs


def answer_loss(model, inputs):
    """Project only positions predicting the answer. Average within each example."""
    labels = inputs["labels"]
    targets = labels[labels != -100]
    features = {k: v for k, v in inputs.items() if k != "labels"}
    logits = model(**features, logits_to_keep=targets.numel() + 1, use_cache=False).logits
    return F.cross_entropy(logits[0, :-1].float(), targets)


def decoding_options(mode: str) -> dict:
    if mode == "greedy":
        return {"do_sample": False}
    if mode == "sample":
        # Transformers uses 0 to disable top-k filtering. vLLM uses -1.
        return {
            "do_sample": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "repetition_penalty": 1.0,
        }
    raise ValueError(f"unknown decoding mode: {mode}")


@torch.inference_mode()
def generate(
    model, processor, example: Example, max_tokens: int, *, frames=None, decoding="greedy"
) -> str:
    inputs = encode(processor, example, training=False, frames=frames).to(model.device)
    tokenizer = processor.tokenizer

    def complete(features, limit):
        output = model.generate(
            **features,
            **decoding_options(decoding),
            max_new_tokens=limit,
            eos_token_id=tokenizer.convert_tokens_to_ids(END),
            pad_token_id=tokenizer.pad_token_id,
        )
        return output[0, features["input_ids"].size(1) :]

    first = complete(inputs, max_tokens)
    # In the paper's default protocol, give a capped reasoning turn an action budget.
    if (
        max_tokens == 2048
        and len(first) == max_tokens
        and tokenizer.convert_tokens_to_ids("</think>") not in first.tolist()
        and first[-1].item() != tokenizer.convert_tokens_to_ids(END)
    ):
        end_thought = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
        extra = torch.cat((first, first.new_tensor(end_thought)))
        append_text(inputs, extra)
        first = torch.cat((extra, complete(inputs, 1024)))
    return tokenizer.decode(first, skip_special_tokens=True)
