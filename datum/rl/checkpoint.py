"""Check merged safetensors on CPU. Publish each export only after verification."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .recipe import starts


def sha256(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def weights(folder):
    tensors = {}
    shards = {}
    for file in sorted(folder.glob("*.safetensors")):
        with file.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= min(100_000_000, file.stat().st_size - 8):
                raise ValueError(f"Bad safetensors header in {file}")
            header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        end = 0
        for name, value in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
            begin, stop = value["data_offsets"]
            if begin != end or stop < begin or name in tensors:
                raise ValueError(f"Duplicate tensor or invalid offsets for {name}")
            end = stop
            tensors[name] = value["shape"]
            shards[name] = file.name
        if size + 8 + end != file.stat().st_size:
            raise ValueError(f"Incomplete shard: {file}")
    index = folder / "model.safetensors.index.json"
    if index.exists() and json.loads(index.read_text())["weight_map"] != shards:
        raise ValueError(f"Model index disagrees with the tensor shards in {folder}")
    if len(shards) == 0 or (len(set(shards.values())) > 1 and not index.exists()):
        raise ValueError(f"Missing merged weights or shard index in {folder}")
    # The exporter may omit the language head when the embeddings are tied.
    tensors.pop("lm_head.weight", None)
    return tensors


def model_info(model):
    if (model / "adapter_config.json").exists():
        raise ValueError("Use a merged checkpoint, not a LoRA adapter")
    cfg = json.loads((model / "config.json").read_text())
    if cfg.get("model_type") != "qwen3_5" or cfg.get("text_config", cfg).get("hidden_size") != 2560:
        raise ValueError("This recipe expects a Qwen3.5-4B checkpoint")
    if not all(
        (model / f).is_file() for f in ("tokenizer_config.json", "tokenizer.json")
    ) or not any(
        (model / f).is_file() for f in ("processor_config.json", "preprocessor_config.json")
    ):
        raise ValueError("Save the processor and tokenizer alongside the merged weights")
    shapes = weights(model)
    if len(shapes) < 400:
        raise ValueError("Incomplete Qwen3.5-4B checkpoint")
    return shapes, {
        f.name: sha256(f)
        for f in sorted(model.iterdir())
        if f.suffix in (".json", ".safetensors", ".jinja")
    }


def initialize(run, recipe, model, resume):
    if run.exists() != resume:
        raise ValueError("Choose a new output directory, or use --resume with an existing run")
    shapes, files = model_info(model)
    info = {**recipe.describe(), "model": files}
    episodes = starts()
    if resume:
        if info != json.loads((run / "run.json").read_text()) or episodes != json.loads(
            (run / "episodes.json").read_text()
        ):
            raise ValueError("The recipe, input checkpoint or LIBERO starts changed")
    else:
        run.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=run.parent) as tmp:
            staging = Path(tmp)
            (staging / "run.json").write_text(json.dumps(info, indent=2) + "\n")
            (staging / "episodes.json").write_text(json.dumps(episodes) + "\n")
            (staging / "exports").mkdir()
            staging.rename(run)
    return shapes


def latest(run):
    path = run / "ckpt/latest_checkpointed_iteration.txt"
    return int(path.read_text().strip()) if path.is_file() else 0


def export(work, run, n, expected):
    dest = run / "exports" / f"step_{n}"
    if dest.exists():
        if weights(dest) != expected or not (dest / "config.json").is_file():
            raise ValueError(f"Incomplete export at {dest}")
        return
    ckpt = run / "ckpt" / f"global_step_{n}"
    configs = sorted((run / "hydra").glob("*/.hydra/config.yaml"))
    if not configs or not (ckpt / "actor").is_dir():
        raise ValueError(f"Cannot export step {n}. Missing actor or Hydra config in {run}")
    env = dict(
        os.environ,
        WORK_DIR=str(work),
        VERL_ENV=str(work / "envs/verl"),
        RUN_CONFIG=str(configs[-1]),
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    print(f"Exporting step {n} to {dest}", flush=True)
    with TemporaryDirectory(dir=dest.parent) as tmp, (run / f"export_{n}.log").open("a") as log:
        staged = Path(tmp) / "model"
        subprocess.run(
            ["bash", "scripts/export_checkpoint.sh", str(ckpt), str(staged)],
            cwd=work / "pear",
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )
        shapes, files = model_info(staged)
        if shapes != expected:
            raise ValueError(f"Step {n} tensor shapes differ from the input model")
        (staged / "SHA256SUMS").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in files.items())
        )
        staged.rename(dest)
