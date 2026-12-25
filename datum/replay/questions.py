"""The paper's question set, rebuilt from public datasets at pinned revisions."""

import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from importlib.resources import files

MATH = tuple(
    f"{subject}/train-00000-of-00001.parquet"
    for subject in (
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
        "precalculus",
    )
)
MBPP = tuple(f"full/{split}-00000-of-00001.parquet" for split in ("prompt", "train", "validation"))
TEXT = {
    "no_robots": (
        "HuggingFaceH4/no_robots",
        "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b",
        ("data/train-00000-of-00001.parquet",),
    ),
    "tulu_if": (
        "allenai/tulu-3-sft-personas-instruction-following",
        "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e",
        ("data/train-00000-of-00001.parquet",),
    ),
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        ("main/train-00000-of-00001.parquet",),
    ),
    "math": ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3", MATH),
    "mmlu_pro": (
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        ("data/test-00000-of-00001.parquet",),
    ),
    "mbpp": (
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        MBPP,
    ),
    "magicoder": (
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "5f839b1f368a76b161028bb9edff055db34022b2",
        ("data-oss_instruct-decontaminated.jsonl",),
    ),
}
# The first shard of 18 subsets of The Cauldron.
CAULDRON = ("HuggingFaceM4/the_cauldron", "847a98a779b1652d65111daf20c972dfcd333605")
SHARDS = {
    "ai2d": "00001-2ce340398c113b79",
    "aokvqa": "00002-88e828b9a932c295",
    "chartqa": "00002-7733d4ca73ccd12e",
    "clevr": "00024-d244df5ec45319a1",
    "docvqa": "00014-d617a15cc5127a86",
    "geomverse": "00002-fcecd4445b8c8d8d",
    "iconqa": "00001-8baf7c30f0aee20a",
    "infographic_vqa": "00001-9187ab6377a43fd2",
    "intergps": "00001-d12182a583de4589",
    "localized_narratives": "00043-537ccba7695649be",
    "nlvr2": "00017-4a7d4eddee81f7ac",
    "scienceqa": "00001-c411546b9bc4df22",
    "tallyqa": "00009-e0b7d3ce56af002d",
    "textvqa": "00012-31f9e352dd92b89f",
    "tqa": "00001-c15be8aed9c93862",
    "visual7w": "00009-c6610d0b14d32cb3",
    "vqav2": "00022-1f40dc68b5c44ca4",
    "vsr": "00001-b56e9224d46b0ed3",
}

BOXED = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
CHOICE = (
    "\n\nAnswer with the letter of the correct option.",
    "\n\nThe last line of your response should be of the form 'Answer: X', "
    + "where X is the letter of the correct option.",
    "",
)
# A few questions carry a generic system message, so that having one does not signal robot control.
SYSTEMS = (
    "You are a helpful assistant.",
    "You are a helpful, knowledgeable assistant. Answer the user's questions accurately.",
    "You are an AI assistant that helps people with a wide range of tasks.",
)
MAX_PIXELS = 1_605_632


def listed(limit=None):
    """Rows of the bundled list. A limit takes an even sample across its random order."""
    data = files("datum.replay").joinpath("questions.csv.gz").read_bytes()
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(data).decode())))
    if limit and limit < len(rows):
        rows = [rows[i * len(rows) // limit] for i in range(limit)]
    return rows


def location(source, index):
    if source in TEXT:
        repo, revision, names = TEXT[source]
        return repo, revision, names[index]
    return *CAULDRON, f"{source}/train-00000-of-{SHARDS[source]}.parquet"


def fetch(source, index, wanted):
    """Download one file and return only the rows on the list."""
    from huggingface_hub import hf_hub_download

    repo, revision, name = location(source, index)
    path = hf_hub_download(repo, name, repo_type="dataset", revision=revision)
    if name.endswith(".jsonl"):
        with open(path, encoding="utf-8") as stream:
            return {i: json.loads(line) for i, line in enumerate(stream) if i in wanted}
    import pyarrow.parquet as pq

    order = sorted(wanted)
    return dict(zip(order, pq.read_table(path).take(order).to_pylist(), strict=True))


def render(source, record, entry):
    """Return the system message, the question and its raw images."""
    system = SYSTEMS[int(entry["system"])] if entry["system"] else ""
    if source not in TEXT:
        text = record["texts"][int(entry["turn"])]["user"]
        return system, text, [image["bytes"] for image in record["images"]]
    if source == "no_robots":
        turns = record["messages"]
        if turns[0]["role"] == "system":
            system, turns = turns[0]["content"], turns[1:]
        text = turns[0]["content"]
    elif source == "tulu_if":
        text = record["prompt"]
    elif source == "magicoder":
        text = record["problem"]
    elif source == "mbpp":
        text = (
            f"You are an expert Python programmer, and here is your task: {record['text']} "
            "Your code should pass these tests:\n\n" + "\n".join(record["test_list"])
        )
    elif source == "mmlu_pro":
        options = "\n".join(
            f"{letter}. {o}" for letter, o in zip("ABCDEFGHIJ", record["options"], strict=False)
        )
        text = f"{record['question'].strip()}\n\nOptions:\n{options}{CHOICE[int(entry['suffix'])]}"
    else:
        text = record["question" if source == "gsm8k" else "problem"]
        text += BOXED if entry["suffix"] == "1" else ""
    return system, text, []


def save_image(raw, stem):
    """Write RGB at most 1.6 megapixels, so serving and training read the same pixels."""
    from PIL import Image

    image = Image.open(io.BytesIO(raw))
    kind = image.format
    changed = image.mode != "RGB"
    if changed:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    width, height = image.size
    if width * height > MAX_PIXELS:
        scale = (MAX_PIXELS / (width * height)) ** 0.5
        size = max(1, int(width * scale)), max(1, int(height * scale))
        image, changed = image.resize(size, Image.Resampling.BICUBIC), True
    path = stem.with_suffix(".jpg" if kind == "JPEG" else ".png")
    if not changed and kind in ("JPEG", "PNG"):
        path.write_bytes(raw)
    elif kind == "JPEG":
        image.save(path, quality=95)
    else:
        image.save(path)
    return path


def build(output, limit=None):
    """Write questions.jsonl and its images in the schema that `datum sft` reads."""
    entries = listed(limit)
    needed = defaultdict(set)
    for entry in entries:
        needed[entry["source"], int(entry["file"])].add(int(entry["row"]))
    (output / "images").mkdir(exist_ok=True)
    rows = {}
    for (source, index), wanted in needed.items():
        print(f"{source}: {len(wanted)} questions", flush=True)
        records = fetch(source, index, wanted)
        for entry in entries:
            if (entry["source"], int(entry["file"])) != (source, index):
                continue
            system, text, raw = render(source, records[int(entry["row"])], entry)
            if hashlib.sha256(text.encode()).hexdigest()[:12] != entry["sha256"]:
                raise ValueError(f"{entry['id']} does not match the published question list")
            names = []
            for k, data in enumerate(raw):
                path = save_image(data, output / "images" / f"{entry['id']}_{k}")
                names.append(f"images/{path.name}")
            row = {"id": entry["id"], "source": source}
            if system:
                row["system"] = system
            row["prompt"] = [{"type": "image"} for _ in names] + [{"type": "text", "text": text}]
            row["images"] = names
            if entry["format"]:
                row["format"] = entry["format"]
            rows[entry["id"]] = row
    return [rows[entry["id"]] for entry in entries]
