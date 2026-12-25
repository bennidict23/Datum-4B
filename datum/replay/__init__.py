"""Self-replay: the model you are about to fine-tune answers general questions itself."""

import base64
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Many image questions ask for a bare word or letter. Asking some of them for a layout
# keeps the model from learning that every short question gets a one-word reply.
FORMATS = {
    "answer_line": "Think it through step by step. Then put your final answer on its own line at "
    'the end of your response, in the form "Answer: <your answer>".',
    "final_line": "Explain your reasoning briefly, then finish with a separate last line of the "
    'form "Final answer: <your answer>".',
    "bold": "Give a short explanation, and write your final answer in bold at the very end, like "
    "**<your answer>**.",
    "json": 'Respond with only a JSON object of the form {"answer": "<your answer>"} and nothing '
    "else.",
    "boxed": "Reason step by step and put your final answer within \\boxed{}.",
    "sentence_then_line": "First describe in one or two sentences what in the image supports your "
    'answer. Then end with a line "Answer: <your answer>".',
}


def arguments(parser):
    parser.add_argument("--output", type=Path, required=True, help="directory for this run")
    parser.add_argument(
        "--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM or SGLang server"
    )
    parser.add_argument("--model", help="served model name (default: the first one listed)")
    parser.add_argument("--questions", type=Path, help="your own JSONL instead of the paper's set")
    parser.add_argument("--limit", type=int, help="try an even sample of this many questions")
    parser.add_argument("--prepare", action="store_true", help="only download and write questions")
    parser.add_argument("--resume", action="store_true", help="keep the answers already collected")
    parser.add_argument("--workers", type=int, default=256, help="requests in flight")
    parser.add_argument("--max-tokens", type=int, default=16384, help="longer answers are dropped")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--no-thinking", action="store_true", help="for models that answer without reasoning"
    )
    parser.add_argument(
        "--end-of-thinking", default="</think>", help="text that closes the model's reasoning"
    )


def follows(name, reply):
    """Whether a reply uses the layout its question asked for."""
    reply = reply.strip()
    last = reply.splitlines()[-1].strip() if reply else ""
    if name in ("answer_line", "sentence_then_line"):
        return bool(re.match(r"\**Answer:\**\s*\S", last))
    if name == "final_line":
        return bool(re.match(r"\**Final answer:\**\s*\S", last))
    if name == "bold":
        return bool(re.search(r"\*\*[^*\n]+\*\*\s*\.?$", reply))
    if name == "boxed":
        return bool(re.search(r"\\boxed\{[^}]+\}", reply))
    try:
        value = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", reply))
    except ValueError:
        return False
    return (
        isinstance(value, dict) and list(value) == ["answer"] and str(value["answer"]).strip() != ""
    )


def problem(answer, layout=None, end="</think>"):
    """Why an answer cannot be used, or None. Correctness is deliberately not checked."""
    if "text" not in answer:
        return "rejected by the server"
    if answer["finish_reason"] != "stop":
        return "cut at the token limit"
    text = answer["text"]
    start = end.replace("</", "<")
    if end:
        reasoning, closed, reply = text.partition(end)
        if not closed:
            return "reasoning never closed"
        # Some chat templates open the reasoning themselves, others leave it to the model.
        if end in reply or start in reasoning.lstrip().removeprefix(start) + reply:
            return "more than one reasoning block"
    else:
        reply = text
    if not reply.strip():
        return "empty reply"
    if layout and not follows(layout, reply):
        return "requested layout not followed"
    return None


def attempts(row):
    """A question with a requested layout falls back to its plain form."""
    if row.get("format"):
        prompt = [dict(part) for part in row["prompt"]]
        last = max(i for i, part in enumerate(prompt) if part["type"] == "text")
        prompt[last]["text"] = prompt[last]["text"].rstrip() + "\n\n" + FORMATS[row["format"]]
        yield f"{row['id']}/{row['format']}", row["format"], {**row, "system": "", "prompt": prompt}
    yield row["id"], None, row


def messages(row, root):
    images = iter(row["images"])
    content = []
    for part in row["prompt"]:
        if part["type"] == "text":
            content.append({"type": "text", "text": part["text"]})
            continue
        path = root / next(images)
        kind = "png" if path.suffix.lower() == ".png" else "jpeg"
        data = base64.b64encode(path.read_bytes()).decode()
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{data}"}}
        )
    system = [{"role": "system", "content": row["system"]}] if row.get("system") else []
    return system + [{"role": "user", "content": content}]


def call(url, body=None):
    """One request. A server that is briefly unreachable gets two more chances."""
    headers = {"Content-Type": "application/json"}
    if os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
    data = None if body is None else json.dumps(body).encode()
    for wait in (5, 20, None):
        try:
            request = urllib.request.Request(url, data, headers)
            with urllib.request.urlopen(request, timeout=7200) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or wait is None:
                raise
        except (OSError, http.client.HTTPException) as exc:
            if wait is None:
                raise ConnectionError(f"no answer from {url}: {exc}") from exc
        time.sleep(wait)


def ask(row, key, root, settings, url):
    body = {
        "model": settings["model"],
        "messages": messages(row, root),
        **settings["sampling"],
        "seed": int(hashlib.sha1(key.encode()).hexdigest()[:7], 16),
        "skip_special_tokens": False,
        "chat_template_kwargs": {"enable_thinking": bool(settings["end_of_thinking"])},
    }
    try:
        reply = call(f"{url}/chat/completions", body)
    except urllib.error.HTTPError as exc:
        # A wrong key, address or model name stops the run. A single bad question does not.
        if exc.code in (401, 403, 404):
            raise
        return {"id": key, "error": exc.read().decode(errors="replace")[:500]}
    choice = reply["choices"][0]
    message = choice["message"]
    if message.get("reasoning") or message.get("reasoning_content"):
        raise ValueError("start the server without a reasoning parser, to keep the raw answer")
    return {
        "id": key,
        "text": message["content"] or "",
        "finish_reason": choice["finish_reason"],
        "tokens": reply["usage"]["completion_tokens"],
    }


def read(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            # An interrupted run can leave half a line at the end.
            if line.endswith("\n") and line.strip():
                yield json.loads(line)


def write(path, rows):
    partial = path.with_suffix(".partial")
    with partial.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(path)


def load_questions(args):
    """Return the questions and the directory their image paths start from."""
    if args.questions:
        rows = list(read(args.questions))
        for number, row in enumerate(rows):
            row.setdefault("id", f"question_{number:05d}")
            row.setdefault("images", [])
            row.setdefault("source", "custom")
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("question ids must be unique")
        if args.limit and args.limit < len(rows):
            rows = [rows[i * len(rows) // args.limit] for i in range(args.limit)]
        return rows, args.questions.resolve().parent
    path = args.output / "questions.jsonl"
    if not path.exists():
        from .questions import build

        write(path, build(args.output, args.limit))
    return list(read(path)), args.output


def collect(rows, root, settings, args):
    """Ask what is still open. Every finished answer is on disk before the next one counts."""
    path = args.output / "answers.jsonl"
    done = {a["id"]: a for a in read(path) if "text" in a} if path.exists() else {}
    end = settings["end_of_thinking"]

    def work(row):
        fresh = []
        for key, layout, variant in attempts(row):
            answer = done.get(key)
            if answer is None:
                answer = ask(variant, key, root, settings, args.url)
                fresh.append(answer)
            if problem(answer, layout, end) is None:
                break
        return fresh

    # Rewriting drops rejected requests and a line cut short by an interruption.
    write(path, done.values())
    started = shown = time.monotonic()
    pool = ThreadPoolExecutor(args.workers)
    try:
        jobs = [pool.submit(work, row) for row in rows]
        with path.open("a", encoding="utf-8") as stream:
            for count, job in enumerate(as_completed(jobs), 1):
                for answer in job.result():
                    done[answer["id"]] = answer
                    stream.write(json.dumps(answer, ensure_ascii=False) + "\n")
                stream.flush()
                if time.monotonic() - shown > 30 or count == len(jobs):
                    shown = time.monotonic()
                    minutes = (shown - started) / 60
                    print(f"{count}/{len(jobs)} questions, {minutes:.0f} min", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return done


def select(rows, answers, end, prefix):
    """Keep the first usable answer to each question, exactly as the model wrote it."""
    kept, tokens = [], []
    reasons, layouts = Counter(), Counter()
    sources = {}
    for row in rows:
        tally = sources.setdefault(row["source"], Counter(questions=0, kept=0))
        tally["questions"] += 1
        for key, layout, variant in attempts(row):
            reason = problem(answers[key], layout, end)
            if reason:
                reasons[reason] += 1
                continue
            example = {"id": key, "source": row["source"]}
            if variant.get("system"):
                example["system"] = variant["system"]
            example["prompt"] = variant["prompt"]
            example["images"] = [os.path.join(prefix, name) for name in row["images"]]
            example["answer"] = answers[key]["text"]
            kept.append(example)
            tokens.append(answers[key]["tokens"])
            tally["kept"] += 1
            layouts[layout or "as asked"] += 1
            break
    tokens.sort()
    summary = {
        "questions": len(rows),
        "kept": len(kept),
        "answers_not_used": dict(reasons),
        "answer_tokens": {
            "total": sum(tokens),
            "median": tokens[len(tokens) // 2] if tokens else 0,
            "longest": tokens[-1] if tokens else 0,
        },
        "layouts": dict(layouts),
        "sources": {name: dict(tally) for name, tally in sources.items()},
    }
    return kept, summary


def run(args):
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"{args.output} exists. Add --resume to continue it")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least one")
    args.output.mkdir(parents=True, exist_ok=True)
    args.url = args.url.rstrip("/")
    rows, root = load_questions(args)
    if args.prepare:
        print(f"{len(rows)} questions in {args.output}")
        return
    model = args.model or call(f"{args.url}/models")["data"][0]["id"]
    settings = {
        "model": model,
        "sampling": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
        "end_of_thinking": "" if args.no_thinking else args.end_of_thinking,
        "questions": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    path = args.output / "settings.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError(f"{path} records different settings. Choose a new output directory")
    path.write_text(json.dumps(settings, indent=2) + "\n")

    answers = collect(rows, root, settings, args)
    prefix = "" if root == args.output else os.path.relpath(root, args.output.resolve())
    kept, summary = select(rows, answers, settings["end_of_thinking"], prefix)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not kept:
        reasons = summary["answers_not_used"]
        raise ValueError(f"no usable answers, see {args.output / 'answers.jsonl'}: {reasons}")
    write(args.output / "replay.jsonl", kept)
    print(f"Answers to {len(kept)} of {len(rows)} questions are in {args.output / 'replay.jsonl'}")
    for reason, count in summary["answers_not_used"].items():
        print(f"  dropped {count}: {reason}")
