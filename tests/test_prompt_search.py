"""Tests for the prompt search (scripts/prompt_search.py) and llm_classify.py --instructions-file.

They use made-up data, the fake scorer and a fake writer (no model, no API).
Run from the project2 folder: python -m unittest discover -s tests -v
"""
import json
import random
import tempfile
import unittest
from pathlib import Path

from helpers import synthetic_examples, write_set

import llm_classify
import prompt_search
from prompt_search import FIRST_LINE


class PromptSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.data = Path(cls.directory.name) / "data"
        cls.data.mkdir()
        write_set(cls.data, "synth_train", synthetic_examples(120, seed=1, name="train"))
        write_set(cls.data, "synth_dev", synthetic_examples(30, seed=2, name="dev"))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_sample_is_fixed_and_from_training_sets_only(self):
        first = prompt_search.search_sample(["synth_train"], 50, 42, self.data)
        again = prompt_search.search_sample(["synth_train"], 50, 42, self.data)
        self.assertEqual([e["id"] for e in first["synth_train"]], [e["id"] for e in again["synth_train"]])
        self.assertEqual(len(first["synth_train"]), 50)
        with self.assertRaises(SystemExit):
            prompt_search.search_sample(["synth_dev"], 10, 42, self.data)

    def test_clean_instruction_keeps_only_valid_instructions(self):
        good = f"{FIRST_LINE}\nliteral = the place itself; metonymic = its government."
        self.assertEqual(prompt_search.clean_instruction(f"```\n{good}\n```"), good)
        self.assertEqual(prompt_search.clean_instruction(f"<think>plan</think>{good}\n{llm_classify.QUESTION}"), good)
        self.assertEqual(prompt_search.clean_instruction(f"Here is the improved instruction:\n\n{good}"), good)
        self.assertIsNone(prompt_search.clean_instruction("Classify the place name. literal or metonymic."))
        self.assertIsNone(prompt_search.clean_instruction(f"{FIRST_LINE}\nliteral = the place itself."))
        self.assertIsNone(prompt_search.clean_instruction(f"{FIRST_LINE}\nliteral metonymic " + "word " * 400))
        self.assertIsNone(prompt_search.clean_instruction(""))

    def test_errors_are_balanced_when_possible(self):
        errors = [({"id": f"p{i}"}, 1) for i in range(15)] + [({"id": f"n{i}"}, 0) for i in range(3)]
        chosen = prompt_search.pick_errors(errors, 10, random.Random(0))
        self.assertEqual(len(chosen), 10)
        self.assertEqual(sum(said == 0 for _, said in chosen), 3)  # all 3 false negatives, the rest false positives

    def test_search_keeps_the_best_and_logs_every_candidate(self):
        scores = {"start": 0.5, "better": 0.7, "worse": 0.6}
        answers = iter(["better", None, "worse"])

        def score(text):
            return {"score": scores[text], "sets": {}}, [("error", 1)]

        seen = []

        def write(best, round_number, number):
            seen.append(best["instruction"])
            return next(answers)

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "candidates.jsonl"
            best = prompt_search.search(score, write, [("shared", "start")], rounds=3, candidates=1, log_path=log)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(best["instruction"], "better")
        self.assertEqual(seen, ["start", "better", "better"])  # each candidate is written from the best so far
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[2]["skipped"])

    def test_main_with_fake_scorer_and_writer(self):
        output = Path(self.directory.name) / "search"
        best = prompt_search.main(["--backend", "fake", "--writer", "fake", "--sets", "synth_train", "--per-set", "40",
                                   "--rounds", "2", "--candidates", "2", "--data-dir", str(self.data),
                                   "--output-dir", str(output)])
        self.assertTrue((output / "best_instruction.txt").read_text().startswith(FIRST_LINE))
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(len(summary["sample_ids"]["synth_train"]), 40)
        self.assertNotIn("api_key_file", summary["settings"])
        self.assertEqual(summary["best"]["score"], best["score"])
        self.assertEqual(len((output / "candidates.jsonl").read_text().splitlines()), 2 + 2 * 2)

    def test_llm_classify_reads_the_instruction_file(self):
        folder = Path(self.directory.name) / "my_search"
        folder.mkdir()
        instruction = f"{FIRST_LINE}\nliteral = the place itself; metonymic = its government."
        (folder / "best_instruction.txt").write_text(instruction + "\n")
        output = Path(self.directory.name) / "runs" / "with_file"
        args = ["--backend", "fake", "--dev", "synth_dev", "--data-dir", str(self.data),
                "--instructions-file", str(folder / "best_instruction.txt")]
        self.assertIn("_inst-my_search_", llm_classify.default_run_name(llm_classify.parse_args(args)))
        llm_classify.main([*args, "--output-dir", str(output)])
        config = json.loads((output / "config.json").read_text())
        self.assertEqual(config["instructions"], instruction)
        with self.assertRaises(SystemExit):
            llm_classify.parse_args([*args, "--definition", "narrow"])


if __name__ == "__main__":
    unittest.main()
