"""Single-node LoRA training. One variable-length example per forward pass."""

import math
import os
import random
from contextlib import nullcontext

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel

from .data import mix_records, read_jsonl
from .protocol import convert
from .qwen import LORA_TARGETS, answer_loss, encode, load


def lr_factor(step, total):
    warmup = max(1, int(0.03 * total))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / (total - warmup)
    return (1 + math.cos(math.pi * progress)) / 2


def dataset(args):
    robot = list(read_jsonl(args.data, convert))
    replay = list(read_jsonl(args.replay, convert)) if args.replay else []
    records = mix_records(robot, replay, replay_fraction=args.replay_fraction)
    for record in records:
        if not record.answer:
            raise ValueError("training requires a label or an answer on every row")
        for path in record.images:
            if not path.is_file():
                raise FileNotFoundError(path)
    random.Random(args.seed).shuffle(records)
    return records


def train(args):
    if args.output.exists():
        raise FileExistsError(f"choose a new output directory: {args.output}")
    if bool(args.replay) != bool(args.replay_fraction):
        raise ValueError("provide --replay and --replay-fraction together")
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    if args.global_batch % world:
        raise ValueError("--global-batch must be divisible by the number of workers")
    per_rank = args.global_batch // world
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    examples = dataset(args)
    total = math.ceil(len(examples) * args.epochs / args.global_batch)
    steps = min(args.max_steps or total, total)
    if rank == 0:
        print(
            f"{len(examples)} records · global batch {args.global_batch} · {steps} updates",
            flush=True,
        )

    torch.manual_seed(args.seed)
    model, processor = load(args.base, device)
    model.config.use_cache = False
    if device.type == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter = get_peft_model(
        model,
        LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=LORA_TARGETS, bias="none"),
    )
    if device.type == "cuda":
        adapter.enable_input_require_grads()
    adapter.train()
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        net = (
            DistributedDataParallel(adapter, find_unused_parameters=True) if world > 1 else adapter
        )
        params = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            average = torch.zeros((), device=device)
            start = step * args.global_batch + rank * per_rank
            for i in range(per_rank):
                sample = examples[(start + i) % len(examples)]
                batch = encode(processor, sample, training=True).to(device)
                sync = world == 1 or i + 1 == per_rank
                with nullcontext() if sync else net.no_sync():
                    loss = answer_loss(net, batch) / per_rank
                    loss.backward()
                average += loss.detach()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_factor(step, total)
            optimizer.step()
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == steps:
                if world > 1:
                    dist.all_reduce(average)
                if rank == 0:
                    print(
                        f"step {step + 1}/{steps}   loss {average.item() / world:.4f}", flush=True
                    )
    finally:
        if world > 1:
            dist.destroy_process_group()

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        merged = adapter.merge_and_unload(safe_merge=True)
        merged.config.use_cache = True
        merged.save_pretrained(args.output, safe_serialization=True)
        processor.save_pretrained(args.output)
        print(f"Saved merged checkpoint to {args.output}")
