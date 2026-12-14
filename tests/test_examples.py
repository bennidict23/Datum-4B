"""Offline checks for the public examples. Standard library only."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from datum.data import mix_records, read_jsonl
from datum.protocol import convert, parse_action
from datum.rl.recipe import starts

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/recovery/train.jsonl"


class Examples(unittest.TestCase):
    def test_recovery_target_is_withheld(self):
        row = json.loads(EXAMPLE.read_text())
        example = convert(row, EXAMPLE.parent)
        self.assertTrue(all(path.is_file() for path in example.images))
        self.assertEqual([p.name for p in example.images], ["agentview.png", "wrist.png"])
        self.assertEqual(parse_action(example.answer), row["label"])
        self.assertEqual(row["label"]["arm"]["z"], 5)
        self.assertGreater(row["label"]["gripper"]["width"], 0)
        # The same observation must produce the same input with or without a label.
        del row["label"], row["think"]
        row["object_pose"] = "simulator only"
        unlabelled = convert(row, EXAMPLE.parent)
        self.assertEqual(unlabelled.messages(), example.messages())
        self.assertIsNone(unlabelled.answer)
        self.assertNotIn("simulator only", json.dumps(unlabelled.messages()))

    def test_external_example_uses_its_own_image_directory(self):
        with TemporaryDirectory() as root:
            manifest = Path(root) / "train.jsonl"
            row = {
                "prompt": [{"type": "image"}, {"type": "text", "text": "What changed?"}],
                "images": ["frame.png"],
                "answer": "The gripper opened.",
            }
            manifest.write_text(json.dumps(row))
            item = next(read_jsonl(manifest, convert))
            self.assertEqual(item.images, (manifest.resolve().parent / "frame.png",))
            self.assertNotIn(row["answer"], json.dumps(item.messages()))
            row["images"] = []
            with self.assertRaises(ValueError):
                convert(row, manifest.parent)

    def test_replay_is_a_fraction_of_the_combined_dataset(self):
        mixed = mix_records(["robot"] * 7, ["a", "b"], replay_fraction=0.3)
        self.assertEqual(mixed.count("robot"), 7)
        self.assertEqual(len(mixed), 10)
        self.assertIn("a", mixed)
        self.assertIn("b", mixed)

    def test_rl_start_coverage(self):
        rows = starts()["env"]
        keys = {(r["suite"][0], r["task_id"][0], r["trial_id"][0]) for r in rows}
        self.assertEqual(len(rows), 2000)
        self.assertEqual(len(keys), 2000)


if __name__ == "__main__":
    unittest.main()
