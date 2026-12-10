"""Tests for reason, then label (reasons.py and train_llm_lora.py --reasons), with a tiny random model."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import helpers
from helpers import synthetic_examples, write_set

import llm_classify
import reasons


def read_json(path):
    return json.loads(Path(path).read_text())


def gold_reason(example):
    """A made-up gold reason that agrees with the label (as GLM's must)."""
    if example["label"]:
        return "state"
    return "origin" if "from" in example["tokens"] else "place"


class FakeApi:
    """Answers the given strings in turn, like ApiBackend.classify."""

    def __init__(self, answers):
        self.answers = answers
        self.prompts = []

    def classify(self, prompts):
        self.prompts = prompts
        return [{"answer": answer} for answer in self.answers]


class ReasonListTest(unittest.TestCase):
    def test_reasons_cover_both_labels_and_are_in_the_prompt(self):
        self.assertEqual({r["label"] for r in reasons.REASONS}, {0, 1})
        answers = [reasons.answer_text(r) for r in reasons.REASONS]
        self.assertEqual(len(set(answers)), len(answers))
        self.assertTrue(all(r["text"] in reasons.REASON_INSTRUCTIONS for r in reasons.REASONS))
        self.assertTrue(reasons.REASON_INSTRUCTIONS.startswith(llm_classify.INSTRUCTIONS))
        self.assertEqual(reasons.answer_text(reasons.REASONS[0]), "the place itself, so literal")

    def test_glm_sees_only_the_reasons_of_the_gold_label(self):
        example = synthetic_examples(10, seed=5)[0]
        for label in (0, 1):
            example = {**example, "label": label}
            messages, options = reasons.gold_reason_messages(example)
            self.assertTrue(options and all(option["label"] == label for option in options))
            text = messages[0]["content"]
            self.assertIn(f"as {llm_classify.LABELS[label]}.", text)
            self.assertIn("[TARGET]", text)
            for reason in reasons.REASONS:
                self.assertEqual(reason["hint"] in text, reason["label"] == label)

    def test_parse_choice(self):
        self.assertEqual(reasons.parse_choice("2", 4), 1)
        self.assertEqual(reasons.parse_choice("**3.** the state", 4), 2)
        self.assertIsNone(reasons.parse_choice("5", 4))
        self.assertIsNone(reasons.parse_choice("none of them", 4))
        self.assertIsNone(reasons.parse_choice(None, 4))

    def test_make_gold_reasons_and_fallback(self):
        examples = synthetic_examples(3, seed=6)
        examples = [{**examples[0], "label": 0}, {**examples[1], "label": 1}, {**examples[2], "label": 0}]
        records = reasons.make_gold_reasons(FakeApi(["2", "1", "nothing"]), examples)
        self.assertEqual([r["reason"] for r in records], ["origin", "state", "place"])
        self.assertEqual([r["fallback"] for r in records], [False, False, True])

    def test_training_sets_only(self):
        with self.assertRaises(SystemExit):
            reasons.parse_args(["--sets", "hipe_fr_dev"])
        self.assertEqual(reasons.parse_args(["--sets", "hipe_fr_train"]).reasoning_effort, "low")

    def test_load_reasons_checks_missing_and_contradicting(self):
        with tempfile.TemporaryDirectory() as directory:
            examples = synthetic_examples(6, seed=7)
            with self.assertRaises(SystemExit):
                reasons.load_reasons(["synth"], examples, directory)
            path = reasons.reasons_path("synth", directory)
            path.parent.mkdir(parents=True)
            rows = [{"id": e["id"], "label": e["label"], "reason": gold_reason(e)} for e in examples]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            indices = reasons.load_reasons(["synth"], examples, directory)
            self.assertEqual([reasons.KEYS[i] for i in indices], [gold_reason(e) for e in examples])
            rows[0]["reason"] = "team" if examples[0]["label"] == 0 else "place"  # contradicts the label
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(SystemExit):
                reasons.load_reasons(["synth"], examples, directory)


class ReasonModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.data = root / "data"
        cls.data.mkdir()
        train = synthetic_examples(80, seed=1, name="train")
        dev = synthetic_examples(30, seed=2, name="dev")
        write_set(cls.data, "synth_train", train)
        write_set(cls.data, "synth_dev", dev)
        write_set(cls.data, "synth_test", synthetic_examples(30, seed=3, name="test"))
        path = reasons.reasons_path("synth_train", cls.data)
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps({"id": e["id"], "label": e["label"], "reason": gold_reason(e)}) + "\n"
                                for e in train))
        texts = helpers.all_texts(train + dev) + [reasons.REASON_INSTRUCTIONS, reasons.REASON_QUESTION,
                                                  "Context: literal metonymic so ,",
                                                  *[reasons.answer_text(r) for r in reasons.REASONS]]
        cls.model = str(helpers.tiny_llm(root / "tiny-llm", helpers.tiny_tokenizer(texts)))
        cls.dev = dev

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_label_probability_is_the_sum_over_its_reasons(self):
        import torch

        backend = reasons.ReasonBackend(self.model, torch.device("cpu"), dtype="float32", batch_size=3)
        messages = [llm_classify.build_messages(e, [], instructions=reasons.REASON_INSTRUCTIONS,
                                                question=reasons.REASON_QUESTION) for e in self.dev[:5]]
        texts = [backend.prompt_text(m) for m in messages]
        log_probs = backend.label_log_probs(texts)
        np.testing.assert_allclose(np.exp(log_probs).sum(axis=1), 1.0, rtol=1e-6)
        np.testing.assert_allclose(np.exp(backend.last_reason_scores).sum(axis=1), 1.0, rtol=1e-6)
        # Brute force for the first mention: each reason's answer scored on its own, then summed per label.
        prompt_ids, answers = backend.split_label_tokens(texts[0])
        self.assertEqual(len(answers), len(reasons.REASONS))
        raw = np.array([float(backend.sequence_log_probs([prompt_ids + a], [len(a)])[0]) for a in answers])
        labels = [np.logaddexp.reduce(raw[[i for i, r in enumerate(reasons.REASONS) if r["label"] == label]])
                  for label in (0, 1)]
        expected = np.array(labels) - np.logaddexp(*labels)
        np.testing.assert_allclose(log_probs[0], expected, atol=1e-4)
        self.assertEqual(len(backend.reason_calls), 1)

    def test_training_end_to_end_with_reasons(self):
        import train_llm_lora

        output = Path(self.directory.name) / "runs" / "reasons"
        train_llm_lora.main(["--model", self.model, "--train", "synth_train", "--dev", "synth_dev",
                             "--data-dir", str(self.data), "--output-dir", str(output), "--device", "cpu",
                             "--reasons", "--epochs", "2", "--patience", "2", "--lr", "1e-2", "--batch-size", "8",
                             "--grad-accum", "1", "--final-test", "synth_test"])
        metrics = read_json(output / "metrics.json")
        self.assertIn("reason, then label", metrics["mode"])
        self.assertLess(metrics["history"][-1]["train_loss"], metrics["history"][0]["train_loss"])
        self.assertTrue(metrics["sets"]["synth_test"]["final_test"])
        for name in ("synth_dev", "synth_test"):
            rows = [json.loads(line) for line in (output / f"reasons_{name}.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 30)
            self.assertEqual(sum(metrics["sets"][name]["predicted_reasons"].values()), 30)
            predictions = [json.loads(line) for line in (output / f"predictions_{name}.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in rows], [p["id"] for p in predictions])
        config = read_json(output / "config.json")
        self.assertTrue(config["reasons"])
        self.assertEqual(config["question"], reasons.REASON_QUESTION)

    def test_training_answer_is_the_gold_reason(self):
        import torch

        import train_llm_lora

        backend = reasons.ReasonBackend(self.model, torch.device("cpu"), dtype="float32")
        train = [json.loads(line) for line in (self.data / "synth_train.jsonl").read_text().splitlines()][:12]
        gold = reasons.load_reasons(["synth_train"], train, self.data)
        items = train_llm_lora.training_items(backend, train, 64, reasons=gold)
        for example, item, index in zip(train, items, gold):
            answer = backend.tokenizer.decode(item["sequence"][-item["length"]:])
            self.assertEqual(answer.replace(" ,", ","), reasons.answer_text(reasons.REASONS[index]))
            self.assertEqual(item["label"], example["label"])
            self.assertIn("Reasons for literal", backend.tokenizer.decode(item["sequence"]))

    def test_reason_list_control_has_reason_instructions_and_label_answers(self):
        import torch

        import train_llm_lora

        backend = llm_classify.HFBackend(self.model, torch.device("cpu"), dtype="float32")
        train = [json.loads(line) for line in (self.data / "synth_train.jsonl").read_text().splitlines()][:6]
        items = train_llm_lora.training_items(backend, train, 64, reason_list=True)
        for example, item in zip(train, items):
            text = backend.tokenizer.decode(item["sequence"])
            self.assertIn("Reasons for literal", text)
            answer = backend.tokenizer.decode(item["sequence"][-item["length"]:]).strip()
            self.assertEqual(answer, llm_classify.LABELS[example["label"]])
        output = Path(self.directory.name) / "runs" / "rlist"
        train_llm_lora.main(["--model", self.model, "--train", "synth_train", "--dev", "synth_dev",
                             "--data-dir", str(self.data), "--output-dir", str(output), "--device", "cpu",
                             "--reason-list", "--epochs", "1", "--batch-size", "8", "--grad-accum", "1"])
        config = read_json(output / "config.json")
        self.assertEqual(config["instructions"], reasons.REASON_INSTRUCTIONS)
        self.assertEqual(config["question"], llm_classify.QUESTION)
        self.assertIsNone(config["reason_answers"])
        self.assertIn("reason lists", read_json(output / "metrics.json")["mode"])
        self.assertFalse((output / "reasons_synth_dev.jsonl").exists())

    def test_run_name_and_options(self):
        import train_llm_lora

        args = train_llm_lora.parse_args(["--model", "m/Qwen3-8B", "--train", "a", "--dev", "d", "--reasons"])
        self.assertEqual(train_llm_lora.default_run_name(args), "llm_Qwen3-8B_lora_r16_lr0.0001_ep2_a_reasons_w64_seed42")
        with self.assertRaises(SystemExit):
            train_llm_lora.parse_args(["--model", "m", "--train", "a", "--dev", "d", "--reasons", "--collection-line"])
        args = train_llm_lora.parse_args(["--model", "m/Qwen3-8B", "--train", "a", "--dev", "d", "--reason-list"])
        self.assertEqual(train_llm_lora.default_run_name(args), "llm_Qwen3-8B_lora_r16_lr0.0001_ep2_a_rlist_w64_seed42")
        with self.assertRaises(SystemExit):
            train_llm_lora.parse_args(["--model", "m", "--train", "a", "--dev", "d", "--reason-list", "--reasons"])


if __name__ == "__main__":
    unittest.main()
