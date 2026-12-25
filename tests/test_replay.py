"""Offline checks for self-replay against a small local server. Standard library only."""

import json
import threading
import unittest
from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from datum import replay
from datum.data import read_jsonl
from datum.protocol import convert
from datum.replay.questions import CHOICE, SHARDS, SYSTEMS, TEXT, listed

THOUGHT = "Let me think.\n</think>\n\n"
REPLIES = {
    "good": (THOUGHT + "Four.", "stop"),
    "long": ("Let me think", "length"),
    "open": ("Four.", "stop"),
    "twice": (THOUGHT + THOUGHT + "Four.", "stop"),
    "empty": (THOUGHT, "stop"),
}


class Server(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"data": [{"id": "any-model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][-1]["content"][-1]["text"]
        self.asked.append(text)
        word = text.split()[0]
        if word == "refused":
            self.send_error(400)
            return
        if word == "layout":
            answer, reason = (THOUGHT + ("Four." if "JSON" in text else "It is four."), "stop")
        else:
            answer, reason = REPLIES[word]
        self.reply(
            {
                "choices": [{"message": {"content": answer}, "finish_reason": reason}],
                "usage": {"completion_tokens": 5},
            }
        )


class Replay(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        Server.asked = []
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_command(self, *extra):
        parser = ArgumentParser()
        replay.arguments(parser)
        url = f"http://127.0.0.1:{self.server.server_port}/v1"
        output = str(self.root / "run")
        replay.run(parser.parse_args(["--url", url, "--output", output, *extra]))
        return self.root / "run"

    def questions(self, *words, **extra):
        path = self.root / "questions.jsonl"
        rows = [
            {"id": w, "prompt": [{"type": "text", "text": f"{w} 2+2?"}], **extra} for w in words
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    def test_only_complete_answers_are_kept_verbatim(self):
        output = self.run_command("--questions", self.questions(*REPLIES))
        example = next(read_jsonl(output / "replay.jsonl", convert))
        self.assertEqual(example.answer, REPLIES["good"][0])
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual((summary["questions"], summary["kept"]), (5, 1))
        self.assertEqual(sum(summary["answers_not_used"].values()), 4)

    def test_resume_asks_only_what_is_missing(self):
        questions = self.questions("good", "long")
        output = self.run_command("--questions", questions)
        answers = output / "answers.jsonl"
        lines = answers.read_text().splitlines(keepends=True)
        answers.write_text(lines[0] + lines[1][:20])
        Server.asked = []
        self.run_command("--questions", questions, "--resume")
        self.assertEqual(len(Server.asked), 1)
        with self.assertRaises(ValueError):
            self.run_command("--questions", questions, "--resume", "--temperature", "0.5")

    def test_one_rejected_question_does_not_stop_the_run(self):
        output = self.run_command("--questions", self.questions("refused", "good"))
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(summary["answers_not_used"], {"rejected by the server": 1})

    def test_a_missed_layout_falls_back_to_the_plain_question(self):
        output = self.run_command("--questions", self.questions("layout", format="json"))
        row = json.loads((output / "replay.jsonl").read_text())
        self.assertEqual(len(Server.asked), 2)
        self.assertEqual(row["prompt"][0]["text"], "layout 2+2?")

    def test_images_resolve_from_the_replay_file(self):
        (self.root / "photo.png").write_bytes(b"pixels")
        path = self.root / "questions.jsonl"
        prompt = [{"type": "image"}, {"type": "text", "text": "good 2+2?"}]
        path.write_text(json.dumps({"prompt": prompt, "images": ["photo.png"]}) + "\n")
        output = self.run_command("--questions", str(path))
        example = next(read_jsonl(output / "replay.jsonl", convert))
        self.assertEqual(example.images[0].resolve(), (self.root / "photo.png").resolve())

    def test_models_without_reasoning(self):
        self.assertIsNone(replay.problem({"text": "Four.", "finish_reason": "stop"}, end=""))

    def test_published_list(self):
        rows = listed()
        self.assertEqual(len(rows), 12400)
        self.assertEqual(len({row["id"] for row in rows}), 12400)
        self.assertEqual(sum(row["source"] in TEXT for row in rows), 6000)
        self.assertEqual({row["source"] for row in rows}, set(TEXT) | set(SHARDS))
        self.assertLessEqual({row["format"] for row in rows}, set(replay.FORMATS) | {""})
        self.assertTrue(all(int(row["system"] or 0) < len(SYSTEMS) for row in rows))
        self.assertTrue(all(int(row["suffix"] or 0) < len(CHOICE) for row in rows))
        self.assertEqual(len(listed(20)), 20)


if __name__ == "__main__":
    unittest.main()
