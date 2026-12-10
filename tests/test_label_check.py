"""Tests for label_check.py on made-up data (no AI, no newspaper text)."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import synthetic_examples, write_set

import label_check


class LabelCheckTest(unittest.TestCase):
    def test_parse_answers(self):
        text = ("Here are my answers:\n"
                "1 | metonymic | high | no | M1 | the state signs\n"
                "`2 | Literal | low | yes | L2 | a rider's country`\n"
                "3 | maybe | high | no | L1 | not a label\n")
        answers = label_check.parse_answers(text)
        self.assertEqual(sorted(answers), [1, 2])
        self.assertEqual(answers[1]["ai_label"], 1)
        self.assertEqual(answers[2]["ai_label"], 0)
        self.assertTrue(answers[2]["ambiguous"])
        self.assertEqual(answers[2]["rule"], "L2")

    def test_export_then_compare_is_blind(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            examples = synthetic_examples(25, seed=8)
            write_set(root, "synth_dev", examples)
            with mock.patch.object(label_check, "folder", lambda name: root / "out" / name):
                label_check.export("synth_dev", 10, 64, data_dir=root)
                out = root / "out" / "synth_dev"
                batches = sorted(out.glob("batch_*.txt"))
                self.assertEqual(len(batches), 3)
                first = batches[0].read_text()
                self.assertTrue(first.startswith(label_check.PROMPT_FILE.read_text().strip()[:50]))
                self.assertIn("ID: 1\nText: ", first)
                self.assertNotIn('"label"', first)
                numbers = json.loads((out / "numbers.json").read_text())
                self.assertEqual(numbers["1"], examples[0]["id"])
                # The AI agrees with gold except on mentions 1 and 2; mention 3 is "ambiguous".
                lines = []
                for number, example in enumerate(examples, 1):
                    label = example["label"] if number > 2 else 1 - example["label"]
                    ambiguous = "yes" if number == 3 else "no"
                    lines.append(f"{number} | {['literal', 'metonymic'][label]} | high | {ambiguous} | L1 | why")
                (out / "answers.txt").write_text("\n".join(lines[:-1]))  # the last one is missing
                label_check.compare("synth_dev", 1.0, 1, 64, data_dir=root)
                with (out / "review_key.csv").open() as handle:
                    key = list(csv.DictReader(handle))
                flagged = sorted(int(row["number"]) for row in key if row["group"] == "flagged")
                self.assertEqual(flagged, [1, 2, 3])
                self.assertEqual(sum(row["group"] == "control" for row in key), 3)
                sheet = (out / "review_sheet.md").read_text()
                self.assertNotIn("metonymic | high", sheet)  # no AI answer in the sheet
                self.assertEqual(sheet.count("\n## "), 6)


if __name__ == "__main__":
    unittest.main()
