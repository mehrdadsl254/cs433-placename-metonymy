"""Tests with PyTorch: the GPU rule, mmBERT training code and the LLM code.

They use tiny random models on made-up data, on the CPU (a few seconds each).
Run from the project2 folder: python -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import helpers
from helpers import synthetic_examples, write_set

import llm_classify
import train_encoder
from torch_utils import check_gpu_choice


def read_json(path):
    return json.loads(Path(path).read_text())


class GpuRuleTest(unittest.TestCase):
    def test_gpu_choice(self):
        self.assertIsNone(check_gpu_choice("1", 4))
        self.assertIsNone(check_gpu_choice(None, 1))
        self.assertIsNotNone(check_gpu_choice("3", 4))
        self.assertIsNotNone(check_gpu_choice("0,3", 4))
        self.assertIsNotNone(check_gpu_choice(None, 4))  # several GPUs and none chosen


class EncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.data = root / "data"
        cls.data.mkdir()
        train = synthetic_examples(400, seed=1, name="train")
        dev = synthetic_examples(120, seed=2, name="dev")
        test = synthetic_examples(120, seed=3, name="test")
        for name, examples in [("synth_train", train), ("synth_dev", dev), ("synth_test", test)]:
            write_set(cls.data, name, examples)
        tokenizer = helpers.tiny_tokenizer(helpers.all_texts(train + dev + test) + ["hipe : relocar :"])
        cls.model = str(helpers.tiny_encoder(root / "tiny-encoder", tokenizer))
        cls.tokenizer = tokenizer

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_main(self, name, *extra):
        output = Path(self.directory.name) / "runs" / name
        train_encoder.main(
            ["--model", self.model, "--train", "synth_train", "--dev", "synth_dev", "--data-dir", str(self.data),
             "--output-dir", str(output), "--device", "cpu", "--seed", "1", *extra]
        )
        return output

    def test_encode_finds_the_target_for_each_representation(self):
        example = synthetic_examples(1, seed=5)[0]
        name = example["tokens"][example["start"] : example["end"]]
        for representation, expected in [("marker", "[["), ("first-subword", name[0]), ("mean", name[0])]:
            items, cut = train_encoder.encode([example], self.tokenizer, 64, representation)
            tokens = self.tokenizer.convert_ids_to_tokens(items[0]["input_ids"])
            self.assertEqual(tokens[items[0]["target_index"]], expected)
            self.assertEqual([t for t, keep in zip(tokens, items[0]["mention_mask"]) if keep], name)
            self.assertEqual(cut, 0)
            self.assertEqual("[[" in tokens, representation == "marker")  # plain text for Options A and B

    def test_mask_names_hides_the_name_in_training_only(self):
        example = synthetic_examples(1, seed=5)[0]
        for representation in ["marker", "first-subword", "mean"]:
            items, _ = train_encoder.encode([example], self.tokenizer, 64, representation, masked_ids={example["id"]})
            tokens = self.tokenizer.convert_ids_to_tokens(items[0]["input_ids"])
            self.assertEqual([t for t, keep in zip(tokens, items[0]["mention_mask"]) if keep], ["[MASK]"])
            self.assertEqual(tokens[items[0]["target_index"]], "[[" if representation == "marker" else "[MASK]")
        args = train_encoder.parse_args(["--train", "a", "--dev", "d", "--mask-names", "0.5"])
        self.assertTrue(train_encoder.default_run_name(args).endswith("_w64_mask0.5_seed42"))
        output = self.run_main("masked", "--mask-names", "0.5", "--epochs", "1")
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertTrue(120 < metrics["masked_train_passages"] < 280)  # about half of the 400 training passages
        dev = [json.loads(line) for line in (output / "predictions_synth_dev.jsonl").read_text().splitlines()]
        self.assertEqual(len(dev), 120)  # dev is predicted as usual (never masked)

    def test_long_passage_is_cut_around_the_name(self):
        example = dict(synthetic_examples(1, seed=6)[0])
        example["tokens"] = ["the"] * 60 + example["tokens"] + ["the"] * 60
        example["space_after"] = [True] * len(example["tokens"])
        example["start"] += 60
        example["end"] += 60
        items, cut = train_encoder.encode([example], self.tokenizer, max_length=40)
        self.assertEqual(cut, 1)
        self.assertLessEqual(len(items[0]["input_ids"]), 40)

    def test_fine_tuning_learns_and_test_gate(self):
        output = self.run_main("finetune", "--lr", "2e-3", "--epochs", "8", "--patience", "8", "--batch-size", "16")
        metrics = read_json(output / "metrics.json")
        self.assertGreater(metrics["sets"]["synth_dev"]["macro_f1"], 0.9)
        self.assertFalse((output / "predictions_synth_test.jsonl").exists())  # no test without --final-test
        config = read_json(output / "config.json")
        self.assertIn("synth_train", config["data_md5"])
        rows = (output / "predictions_synth_dev.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 120)
        self.assertEqual(set(json.loads(rows[0])), {"id", "label", "prob_metonymic", "prediction"})

    def test_final_test_and_probe(self):
        output = self.run_main("probe", "--freeze-encoder", "--final-test", "synth_test")
        metrics = read_json(output / "metrics.json")
        self.assertTrue(metrics["sets"]["synth_test"]["final_test"])
        self.assertEqual(metrics["system"], "encoder-probe")
        self.assertEqual(metrics["parameters"]["trainable"], 33)  # 32 features + bias
        self.assertTrue((output / "predictions_synth_test.jsonl").exists())

    def test_sorted_batches_keep_the_order(self):
        import argparse

        import torch

        examples = synthetic_examples(9, seed=7)
        for i, example in enumerate(examples):  # very different lengths
            example["tokens"] = ["the"] * (3 * i) + example["tokens"]
            example["space_after"] = [True] * (3 * i) + example["space_after"]
            example["start"] += 3 * i
            example["end"] += 3 * i
        items, _ = train_encoder.encode(examples, self.tokenizer, max_length=128)
        model = train_encoder.MentionClassifier(self.model).eval()
        pad = self.tokenizer.pad_token_id
        together = train_encoder.predict(model, items, argparse.Namespace(eval_batch_size=4), torch.device("cpu"), False, pad)
        alone = [train_encoder.predict(model, [item], argparse.Namespace(eval_batch_size=1), torch.device("cpu"), False, pad)[0]
                 for item in items]
        np.testing.assert_allclose(together, alone, atol=1e-5)
        features = train_encoder.extract_features(model, items, argparse.Namespace(eval_batch_size=4), torch.device("cpu"), False, pad)
        single = train_encoder.extract_features(model, items[3:4], argparse.Namespace(eval_batch_size=1), torch.device("cpu"), False, pad)
        np.testing.assert_allclose(features[3], single[0], atol=1e-5)

    def test_other_representations_and_sentence_context_run(self):
        for representation in ["first-subword", "marker"]:
            output = self.run_main(representation, "--representation", representation, "--epochs", "1")
            self.assertEqual(read_json(output / "metrics.json")["representation"], representation)
        output = self.run_main("sentence", "--context", "sentence", "--epochs", "1")
        self.assertIn("sentence", read_json(output / "metrics.json")["context"])

    def test_dry_run_writes_nothing(self):
        output = self.run_main("dry", "--dry-run")
        self.assertFalse(output.exists())

    def test_source_tag_starts_the_passage(self):
        example = dict(synthetic_examples(1, seed=5)[0], dataset="hipe_de")
        name = example["tokens"][example["start"] : example["end"]]
        for representation, expected in [("marker", "[["), ("first-subword", name[0]), ("mean", name[0])]:
            items, _ = train_encoder.encode([example], self.tokenizer, 64, representation, tag=True)
            tokens = self.tokenizer.convert_ids_to_tokens(items[0]["input_ids"])
            self.assertEqual(tokens[1:3], ["hipe", ":"])  # right after [CLS]; French and German share "hipe"
            self.assertEqual(tokens[items[0]["target_index"]], expected)
            self.assertEqual([t for t, keep in zip(tokens, items[0]["mention_mask"]) if keep], name)
        self.assertEqual(train_encoder.source_tag({"id": "x", "dataset": "relocar"}), "relocar")
        with self.assertRaises(ValueError):  # no dataset field
            train_encoder.encode(synthetic_examples(1, seed=5), self.tokenizer, 64, tag=True)

    def test_source_tag_run(self):
        for name, seed in [("tagged_train", 1), ("tagged_dev", 2)]:
            examples = synthetic_examples(60, seed=seed, name=name)
            write_set(self.data, name, [dict(e, dataset="relocar" if i % 2 else "hipe_fr") for i, e in enumerate(examples)])
        output = self.run_main("tagged", "--train", "tagged_train", "--dev", "tagged_dev", "--source-tag", "--epochs", "1")
        self.assertTrue(read_json(output / "metrics.json")["source_tag"])

    def test_dataset_heads(self):
        hipe = dict(synthetic_examples(1, seed=5)[0], dataset="hipe_de")
        relocar = dict(synthetic_examples(1, seed=6)[0], dataset="relocar")
        items, _ = train_encoder.encode([hipe, relocar], self.tokenizer, 64, heads=["hipe", "relocar"])
        self.assertEqual([item["head"] for item in items], [0, 1])  # French and German share the hipe head
        with self.assertRaises(ValueError):
            train_encoder.encode([dict(relocar, dataset="conll")], self.tokenizer, 64, heads=["hipe", "relocar"])
        for name, seed in [("headed_train", 1), ("headed_dev", 2)]:
            examples = synthetic_examples(60, seed=seed, name=name)
            write_set(self.data, name, [dict(e, dataset="relocar" if i % 2 and name.endswith("train") else "hipe_fr")
                                        for i, e in enumerate(examples)])
        output = self.run_main("headed", "--train", "headed_train", "--dev", "headed_dev", "--dataset-heads", "--epochs", "1")
        self.assertEqual(read_json(output / "metrics.json")["dataset_heads"], ["hipe", "relocar"])
        args = train_encoder.parse_args(["--train", "a", "--dev", "d", "--dataset-heads"])
        self.assertTrue(train_encoder.default_run_name(args).endswith("_w64_heads_seed42"))
        with self.assertRaises(SystemExit):
            train_encoder.parse_args(["--train", "a", "--dev", "d", "--dataset-heads", "--freeze-encoder"])

    def predict_only(self, name, init_from, *extra):
        output = Path(self.directory.name) / "runs" / name
        train_encoder.main(["--model", self.model, "--init-from", str(init_from), "--predict-only", "--dev", "synth_dev",
                            "--data-dir", str(self.data), "--output-dir", str(output), "--device", "cpu", *extra])
        return output

    def test_two_stages_and_predict_only(self):
        first = self.run_main("stage1", "--epochs", "2", "--patience", "2", "--save-model")
        self.assertTrue((first / "model.pt").exists())
        # The saved weights give the same dev probabilities as the run itself.
        output = self.predict_only("predicted", first, "--final-test", "synth_test")
        probabilities = lambda run: [json.loads(line)["prob_metonymic"]  # noqa: E731
                                     for line in (run / "predictions_synth_dev.jsonl").read_text().splitlines()]
        np.testing.assert_allclose(probabilities(output), probabilities(first), atol=1e-5)
        metrics = read_json(output / "metrics.json")
        self.assertTrue(metrics["predict_only"])
        self.assertEqual(metrics["init_from_run"], "stage1")
        self.assertEqual(metrics["best_epoch"], read_json(first / "metrics.json")["best_epoch"])  # the training record
        self.assertTrue(metrics["sets"]["synth_test"]["final_test"])
        # A second stage trains on from the saved weights.
        second = self.run_main("stage2", "--epochs", "1", "--init-from", str(first / "model.pt"))
        self.assertEqual(read_json(second / "metrics.json")["init_from_run"], "stage1")
        # Other settings than the saved run: stop.
        with self.assertRaises(SystemExit):
            self.predict_only("wrong_window", first, "--max-words", "32")
        with self.assertRaises(SystemExit):
            self.run_main("wrong_representation", "--init-from", str(first), "--representation", "marker")

    def test_run_names_and_option_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "encoder_m_a_lr5e-05_ep20_mean_w64_seed42"
            run.mkdir()
            (run / "model.pt").write_bytes(b"")
            (run / "config.json").write_text(json.dumps({"train": ["relocar_train", "conll_train"]}))
            final = train_encoder.parse_args(["--init-from", str(run), "--predict-only", "--dev", "d", "--final-test", "t"])
            self.assertEqual(train_encoder.default_run_name(final), "encoder_m_a_lr5e-05_ep20_mean_w64_final_seed42")
            second = train_encoder.parse_args(["--train", "hipe_fr_train", "--dev", "d", "--init-from", str(run), "--source-tag"])
            self.assertTrue(train_encoder.default_run_name(second).endswith("_w64_tag_init-relocar_train+conll_train_seed42"))
            for wrong in [["--predict-only", "--dev", "d"], ["--init-from", str(run), "--predict-only", "--train", "a", "--dev", "d"],
                          ["--dev", "d"], ["--train", "a", "--dev", "d", "--init-from", str(run), "--freeze-encoder"]]:
                with self.assertRaises(SystemExit):
                    train_encoder.parse_args(wrong)


class LlmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.data = root / "data"
        cls.data.mkdir()
        cls.train = synthetic_examples(80, seed=1, name="train")
        cls.dev = synthetic_examples(30, seed=2, name="dev")
        write_set(cls.data, "synth_train", cls.train)
        write_set(cls.data, "synth_dev", cls.dev)
        write_set(cls.data, "synth_test", synthetic_examples(30, seed=3, name="test"))
        texts = helpers.all_texts(cls.train + cls.dev) + [llm_classify.INSTRUCTIONS, llm_classify.QUESTION, "Examples: Context: Answer: literal metonymic"]
        tokenizer = helpers.tiny_tokenizer(texts)
        cls.model = str(helpers.tiny_llm(root / "tiny-llm", tokenizer))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_shots_are_balanced_and_fixed(self):
        shots = llm_classify.choose_shots(self.train, 8, seed=1)
        self.assertEqual(sum(shot["label"] for shot in shots), 4)
        self.assertEqual([s["id"] for s in shots], [s["id"] for s in llm_classify.choose_shots(self.train, 8, seed=1)])
        self.assertNotEqual([s["id"] for s in shots], [s["id"] for s in llm_classify.choose_shots(self.train, 8, seed=2)])

    def test_prompt_contains_examples_and_query(self):
        shots = llm_classify.choose_shots(self.train, 2, seed=1)
        content = llm_classify.build_messages(self.dev[0], shots)[0]["content"]
        self.assertTrue(content.startswith("Instruction: Classify the marked place name as literal or metonymic."))
        self.assertEqual(content.count("Context:"), 3)
        self.assertIn("Answer: literal", content)
        self.assertIn("[TARGET]", content.rsplit("Context:", 1)[1])
        self.assertTrue(content.endswith("Answer with one label: literal or metonymic."))

    def test_fake_backend_end_to_end(self):
        output = Path(self.directory.name) / "runs" / "fake"
        llm_classify.main(["--backend", "fake", "--dev", "synth_dev", "--train", "synth_train", "--shots", "4",
                           "--data-dir", str(self.data), "--output-dir", str(output)])
        rows = [json.loads(line) for line in (output / "predictions_synth_dev.jsonl").read_text().splitlines()]
        for row, example in zip(rows, self.dev):
            self.assertEqual(row["prediction"], int("rejected" in example["tokens"]))
        self.assertFalse((output / "predictions_synth_test.jsonl").exists())
        metrics = read_json(output / "metrics.json")
        self.assertEqual(len(metrics["shots"]), 4)
        self.assertEqual((metrics["demonstrations"]["k"], metrics["demonstrations"]["metonymic"]), (4, 2))
        self.assertIn("loglik_metonymic", rows[0])

    def test_hf_backend_scores_and_left_padding(self):
        import torch

        backend = llm_classify.HFBackend(self.model, torch.device("cpu"), dtype="float32", batch_size=4)
        texts = [backend.prompt_text(llm_classify.build_messages(e, [])) for e in self.dev[:6]]
        texts[1] = texts[1].replace("Context:", "Context: a much longer passage with many extra words then", 1)
        together = backend.label_log_probs(texts)
        backend.batch_size = 1
        alone = backend.label_log_probs(texts)
        np.testing.assert_allclose(together, alone, atol=1e-4)  # padding does not change the scores
        np.testing.assert_allclose(np.exp(together).sum(1), 1.0, atol=1e-5)
        self.assertEqual(backend.info["label_tokens"], [["literal"], ["metonymic"]])
        self.assertEqual(backend.model.dtype, torch.float32)
        self.assertTrue(((backend.last_label_mass > 0) & (backend.last_label_mass <= 1)).all())

    def test_multi_token_labels_match_brute_force(self):
        """Batched, left-padded scoring equals a plain sum of log-probabilities."""
        import torch

        backend = llm_classify.HFBackend(self.model, torch.device("cpu"), dtype="float32", batch_size=3)
        original = llm_classify.LABELS
        llm_classify.LABELS = ["literal place", "metonymic"]  # a 2-token and a 1-token answer
        try:
            texts = [backend.prompt_text(llm_classify.build_messages(e, [])) for e in self.dev[:5]]
            scored = backend.label_log_probs(texts)
            expected = []
            for text in texts:
                prompt_length = len(backend.tokenizer(text, add_special_tokens=False)["input_ids"])
                row = []
                for label in llm_classify.LABELS:
                    ids = backend.tokenizer(text + label, add_special_tokens=False)["input_ids"]
                    with torch.no_grad():
                        log_probs = torch.log_softmax(backend.model(torch.tensor([ids])).logits[0].float(), -1)
                    row.append(sum(float(log_probs[t - 1, ids[t]]) for t in range(prompt_length, len(ids))))
                row = np.array(row)
                expected.append(row - np.logaddexp(*row))
        finally:
            llm_classify.LABELS = original
        self.assertEqual(backend.info["label_tokens"][0], ["literal", "place"])
        np.testing.assert_allclose(scored, np.array(expected), atol=1e-4)

    def test_hf_backend_loads_in_fp16(self):
        import torch

        backend = llm_classify.HFBackend(self.model, torch.device("cpu"), dtype="float16")
        self.assertEqual(backend.model.dtype, torch.float16)  # fails if the dtype is ignored

    def test_run_names_keep_final_runs_apart(self):
        dev = llm_classify.parse_args(["--model", "m", "--dev", "d"])
        final = llm_classify.parse_args(["--model", "m", "--dev", "d", "--final-test", "t"])
        self.assertNotEqual(llm_classify.default_run_name(dev), llm_classify.default_run_name(final))
        self.assertTrue(llm_classify.default_run_name(final).endswith("_final_seed42"))
        encoder = train_encoder.parse_args(["--train", "a", "--dev", "d", "--final-test", "t"])
        self.assertTrue(train_encoder.default_run_name(encoder).endswith("_final_seed42"))
        # LoRA: the default (attention only) keeps its old name; other layers are named
        import train_llm_lora
        attention = train_llm_lora.parse_args(["--model", "m", "--train", "a", "--dev", "d"])
        every_layer = train_llm_lora.parse_args(["--model", "m", "--train", "a", "--dev", "d", "--targets", "q_proj", "k_proj",
                                                 "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.assertEqual(train_llm_lora.default_run_name(attention), "llm_m_lora_r16_lr0.0001_ep2_a_w64_seed42")
        self.assertEqual(train_llm_lora.default_run_name(every_layer),
                         "llm_m_lora_r16_lr0.0001_ep2_a_q+k+v+o+gate+up+down_w64_seed42")
        # --collection-line: named in the run, checked when an adapter is loaded, second line of the instruction
        named_run = train_llm_lora.parse_args(["--model", "m", "--train", "a", "--dev", "d", "--collection-line"])
        self.assertEqual(train_llm_lora.default_run_name(named_run), "llm_m_lora_r16_lr0.0001_ep2_a_coll_w64_seed42")
        self.assertIn("collection_line", train_llm_lora.SAME_TO_PREDICT)
        plain = train_llm_lora.instructions_for({"id": "x", "dataset": "relocar"})
        named = train_llm_lora.instructions_for({"id": "x", "dataset": "relocar"}, collection_line=True)
        self.assertEqual(plain, llm_classify.INSTRUCTIONS)
        self.assertEqual(named.splitlines()[0], plain.splitlines()[0])
        self.assertEqual(named.splitlines()[1], "Collection: ReLocaR, English Wikipedia.")
        self.assertEqual(named.splitlines()[2:], plain.splitlines()[1:])
        with self.assertRaises(ValueError):
            train_llm_lora.instructions_for({"id": "x", "dataset": "semeval"}, collection_line=True)

    def test_hf_backend_end_to_end_with_test_gate(self):
        output = Path(self.directory.name) / "runs" / "hf"
        llm_classify.main(["--model", self.model, "--dev", "synth_dev", "--final-test", "synth_test",
                           "--data-dir", str(self.data), "--output-dir", str(output), "--device", "cpu"])
        metrics = read_json(output / "metrics.json")
        self.assertTrue(metrics["sets"]["synth_test"]["final_test"])
        self.assertGreater(metrics["sets"]["synth_dev"]["mean_prompt_tokens"], 50)
        self.assertEqual(metrics["mode"], "full-label scoring (one forward pass per label, no generation)")
        self.assertGreater(metrics["sets"]["synth_dev"]["mean_label_mass"], 0)


class ThinkingTest(unittest.TestCase):
    """--think: the reasoning is sampled, then the labels are scored after it. The generation itself is replaced."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.data = root / "data"
        cls.data.mkdir()
        cls.dev = synthetic_examples(30, seed=2, name="dev")
        write_set(cls.data, "synth_dev", cls.dev)
        write_set(cls.data, "synth_test", synthetic_examples(30, seed=3, name="test"))
        texts = helpers.all_texts(cls.dev) + [llm_classify.INSTRUCTIONS, llm_classify.QUESTION, "Context: literal metonymic"]
        tokenizer = helpers.tiny_tokenizer(texts)
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|user|>", "<|assistant|>", "</think>"]})
        cls.model = str(helpers.tiny_llm(root / "tiny-think", tokenizer))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def backend(self, **kwargs):
        import torch

        return llm_classify.ThinkingBackend(self.model, torch.device("cpu"), dtype="float32", batch_size=3, **kwargs)

    def test_split_reasoning(self):
        split = llm_classify.split_reasoning
        self.assertEqual(split([5, 6, 99, 7, 7], 99, {2}), ([5, 6, 99], "finished"))
        self.assertEqual(split([5, 2, 99], 99, {2}), ([5], "ended early"))  # stopped before </think>
        self.assertEqual(split([5, 6, 7], 99, {2}), ([5, 6, 7], "cut off"))

    def test_labels_are_scored_after_the_reasoning(self):
        import torch

        backend = self.backend(max_new_tokens=6, think_batch_size=2)
        texts = [backend.prompt_text(llm_classify.build_messages(e, [])) for e in self.dev[:5]]
        prompts = [backend.tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
        end, stop, filler = backend.end_id, next(iter(backend.stop_ids)), 12
        plan = {tuple(prompts[0]): [filler, 9, end], tuple(prompts[1]): [filler] * 6,  # no </think> in 6 tokens: cut off
                tuple(prompts[2]): [filler, stop], tuple(prompts[3]): [end], tuple(prompts[4]): [9, 9, 9, end]}
        calls = []

        def generate(input_ids, attention_mask, max_new_tokens, eos_token_id, pad_token_id, **sampling):
            calls.append((max_new_tokens, sampling, eos_token_id, pad_token_id))
            rows = []
            for row, mask in zip(input_ids.tolist(), attention_mask.tolist()):
                new = plan[tuple(token for token, keep in zip(row, mask) if keep)]
                rows.append(row + new + [pad_token_id] * (6 - len(new)))
            return torch.tensor(rows)

        backend.model.generate = generate
        records = backend.think_and_score(texts)
        self.assertEqual([r["ending"] for r in records], ["finished", "cut off", "ended early", "finished", "finished"])
        self.assertEqual([r["reasoning_tokens"] for r in records], [3, 6, 1, 1, 4])
        self.assertEqual([r["prob_metonymic"] is None for r in records], [False, True, True, False, False])
        for max_new_tokens, sampling, eos, pad in calls:  # the model card's settings, and </think> stops the generation
            self.assertEqual(max_new_tokens, 6)
            self.assertEqual(sampling, llm_classify.THINK_SAMPLING)
            self.assertIn(end, eos)
            self.assertEqual(pad, backend.tokenizer.pad_token_id)
        # The scores are those of the plain model on prompt + reasoning + label (batched and padded inside).
        for i in (0, 3, 4):
            expected = []
            for label_ids in backend.label_ids:
                ids = prompts[i] + plan[tuple(prompts[i])] + backend.after_ids + label_ids
                with torch.no_grad():
                    log_probs = torch.log_softmax(backend.model(torch.tensor([ids])).logits[0].float(), -1)
                expected.append(sum(float(log_probs[t - 1, ids[t]]) for t in range(len(ids) - len(label_ids), len(ids))))
            expected = np.array(expected)
            np.testing.assert_allclose(records[i]["log_likelihoods"], expected, atol=1e-4)
            self.assertAlmostEqual(records[i]["prob_metonymic"], float(np.exp(expected - np.logaddexp(*expected))[1]), places=4)

    def test_end_to_end_with_test_gate(self):
        output = Path(self.directory.name) / "runs" / "think"
        logs = Path(self.directory.name) / "logs"

        def reason(backend, texts):  # every 5th mention never closes its reasoning
            ids = [backend.tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
            return [(prompt, [9, 9, 9, 9, 9, 9] if i % 5 == 0 else [9, backend.end_id], "cut off" if i % 5 == 0 else "finished")
                    for i, prompt in enumerate(ids)]

        with mock.patch.object(llm_classify.ThinkingBackend, "reason", reason):
            llm_classify.main(["--model", self.model, "--dev", "synth_dev", "--final-test", "synth_test", "--think",
                               "--think-max-new-tokens", "6", "--think-log-dir", str(logs), "--data-dir", str(self.data),
                               "--output-dir", str(output), "--device", "cpu", "--dtype", "float32"])
        metrics = read_json(output / "metrics.json")
        self.assertTrue(metrics["mode"].startswith("thinking"))
        self.assertEqual(metrics["thinking"]["sampling"], llm_classify.THINK_SAMPLING)
        for name in ("synth_dev", "synth_test"):
            r = metrics["sets"][name]
            self.assertEqual((r["mentions"], r["invalid"], r["cut_off"], r["with_label_scores"]), (30, 6, 6, 24))
            rows = [json.loads(line) for line in (output / f"predictions_{name}.jsonl").read_text().splitlines()]
            self.assertEqual(sum(row["prediction"] == "invalid" for row in rows), 6)
            self.assertTrue(all(row["prob_metonymic"] is None for row in rows if row["prediction"] == "invalid"))
            self.assertNotIn("reasoning", rows[0])  # the text stays out of results/
            log = [json.loads(line) for line in (logs / f"{name}.jsonl").read_text().splitlines()]
            self.assertEqual((len(log), set(log[0])), (30, {"id", "ending", "reasoning"}))
        self.assertTrue(metrics["sets"]["synth_test"]["final_test"])
        self.assertEqual(read_json(output / "config.json")["think"], True)

    def test_options(self):
        plain = llm_classify.parse_args(["--model", "m", "--dev", "d"])
        think = llm_classify.parse_args(["--model", "m", "--dev", "d", "--think"])
        self.assertEqual(llm_classify.default_run_name(plain), "llm_m_d_zeroshot_w64_seed42")
        self.assertEqual(llm_classify.default_run_name(think), "llm_m_d_zeroshot_think_w64_seed42")
        self.assertEqual(think.think_max_new_tokens, 4096)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            llm_classify.parse_args(["--model", "m", "--dev", "d", "--backend", "api", "--think"])


class LoraTest(unittest.TestCase):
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
        write_set(cls.data, "synth_dev2", synthetic_examples(20, seed=4, name="dev2"))
        write_set(cls.data, "synth_test", synthetic_examples(30, seed=3, name="test"))
        texts = helpers.all_texts(train + dev) + [llm_classify.INSTRUCTIONS, llm_classify.QUESTION, "Context: Answer: literal metonymic"]
        cls.model = str(helpers.tiny_llm(root / "tiny-llm", helpers.tiny_tokenizer(texts)))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def fresh_model(self):
        import torch
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(self.model, dtype=torch.float32).eval()

    def test_unchanged_at_start_and_only_adapters_train(self):
        import torch

        import lora

        model = self.fresh_model()
        ids = torch.tensor([[5, 6, 7, 8, 9]])
        with torch.no_grad():
            before = model(ids).logits
            wrapped = lora.add_lora(model, rank=4, alpha=8)
            after = model.eval()(ids).logits
        torch.testing.assert_close(before, after)  # B starts at zero
        self.assertEqual(wrapped, 8)  # 2 layers x q, k, v, o
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(all("lora_" in name for name in trainable))
        expected = sum(4 * (m.base.in_features + m.base.out_features) for m in model.modules() if isinstance(m, lora.LoRALinear))
        self.assertEqual(sum(p.numel() for p in lora.lora_parameters(model)), expected)

    def test_adapter_round_trip(self):
        import torch

        import lora

        model = self.fresh_model()
        lora.add_lora(model, rank=4)
        with torch.no_grad():
            for parameter in lora.lora_parameters(model):
                parameter.normal_()
        other = self.fresh_model()
        lora.add_lora(other, rank=4)
        lora.load_lora_state_dict(other, lora.lora_state_dict(model))
        ids = torch.tensor([[5, 6, 7, 8, 9]])
        with torch.no_grad():
            torch.testing.assert_close(model.eval()(ids).logits, other.eval()(ids).logits)
            self.assertFalse(torch.allclose(self.fresh_model()(ids).logits, model(ids).logits))

    def run_main(self, name, *extra):
        import train_llm_lora

        output = Path(self.directory.name) / "runs" / name
        train_llm_lora.main(["--model", self.model, "--train", "synth_train", "--dev", "synth_dev", "--data-dir",
                             str(self.data), "--output-dir", str(output), "--device", "cpu", *extra])
        return output

    def test_training_end_to_end_with_test_gate(self):
        output = self.run_main("lora", "--epochs", "2", "--patience", "2", "--lr", "1e-2", "--batch-size", "8",
                               "--grad-accum", "1", "--final-test", "synth_test",
                               "--targets", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        metrics = read_json(output / "metrics.json")
        self.assertEqual(metrics["system"], "llm-lora")
        self.assertLess(metrics["history"][-1]["train_loss"], metrics["history"][0]["train_loss"])
        self.assertTrue(metrics["sets"]["synth_test"]["final_test"])
        self.assertGreater(metrics["parameters"]["trainable"], 0)
        self.assertFalse((output / "adapter.pt").exists())  # only with --save-adapter

    def test_gradient_checkpointing_and_dry_run(self):
        output = self.run_main("checkpointing", "--max-train", "16", "--epochs", "1", "--gradient-checkpointing")
        self.assertIn("synth_dev", read_json(output / "metrics.json")["sets"])
        dry = self.run_main("dry", "--dry-run")
        self.assertFalse(dry.exists())

    def test_one_step_check_of_check_setup(self):
        import torch

        import check_setup

        backend = llm_classify.HFBackend(self.model, torch.device("cpu"), dtype="float32")
        check_setup.check_lora(backend, torch.device("cpu"))  # must not raise

    def test_two_dev_sets_pilot_estimate_and_saved_adapter(self):
        import train_llm_lora

        first = self.run_main("pilot", "--dev", "synth_dev", "synth_dev2", "--epochs", "1", "--max-train", "40",
                              "--batch-size", "8", "--grad-accum", "1", "--lr", "1e-2", "--save-adapter")
        metrics = read_json(first / "metrics.json")
        self.assertEqual(set(metrics["sets"]), {"synth_dev", "synth_dev2"})
        self.assertEqual(metrics["history"][0]["optimizer_steps"], 5)  # 40 mentions in batches of 8
        self.assertGreater(metrics["history"][0]["seconds_per_step"], 0)
        self.assertGreater(metrics["estimated_minutes_per_epoch_all_data"], 0)
        self.assertGreater(metrics["history"][0]["dev_seconds"], 0)
        self.assertIn("dev_scoring_minutes", metrics)
        self.assertTrue((first / "adapter.pt").exists())

        def score(name, *extra):
            output = Path(self.directory.name) / "runs" / name
            train_llm_lora.main(["--model", self.model, "--load-adapter", str(first), "--dev", "synth_dev", "synth_dev2",
                                 "--data-dir", str(self.data), "--output-dir", str(output), "--device", "cpu", *extra])
            return output

        # The saved adapter gives the same probabilities as the run itself, with no training.
        output = score("from_adapter", "--final-test", "synth_test")
        probabilities = lambda run: [json.loads(line)["prob_metonymic"]  # noqa: E731
                                     for line in (run / "predictions_synth_dev2.jsonl").read_text().splitlines()]
        np.testing.assert_allclose(probabilities(output), probabilities(first), atol=1e-5)
        loaded = read_json(output / "metrics.json")
        self.assertEqual(loaded["trained_in"], "pilot")
        self.assertEqual(loaded["best_epoch"], metrics["best_epoch"])
        self.assertTrue(loaded["sets"]["synth_test"]["final_test"])
        with self.assertRaises(SystemExit):  # another rank than the saved adapter
            score("wrong_rank", "--rank", "8")
        with self.assertRaises(SystemExit):  # --load-adapter trains nothing
            train_llm_lora.parse_args(["--model", "m", "--load-adapter", str(first), "--train", "a", "--dev", "d"])
        name = train_llm_lora.default_run_name(train_llm_lora.parse_args(
            ["--model", "m", "--load-adapter", str(first), "--dev", "d", "--final-test", "t"]))
        self.assertEqual(name, "pilot_final")  # a folder name without a seed keeps it whole

    def test_revision_option(self):
        import torch

        args = llm_classify.parse_args(["--model", "m", "--dev", "d", "--revision", "abc123"])
        self.assertEqual(args.revision, "abc123")
        self.assertEqual(llm_classify.pinned("abc123"), {"revision": "abc123"})
        self.assertEqual(llm_classify.pinned(None), {})
        with self.assertRaises(SystemExit):  # only for a local Hugging Face model
            llm_classify.parse_args(["--backend", "fake", "--dev", "d", "--revision", "abc123"])
        backend = llm_classify.HFBackend(self.model, torch.device("cpu"), dtype="float32", revision=None)
        self.assertIn("model_commit", backend.info)


if __name__ == "__main__":
    unittest.main()
