"""The API backend of llm_classify.py, against a fake OpenAI-compatible service.

No network and no real key: the fake service runs on this computer and answers
like GLM-5.3-Flash on EPFL's RCP (reasoning tokens, "</think>", markdown stars,
the label in pieces, a stop token).
"""
import hashlib
import http.server
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import helpers  # noqa: F401  (puts scripts/ on the path)
from helpers import synthetic_examples, write_set

import context_study
import llm_classify
import score
import summarize_runs
from common import scores

KEY = "test-key-123"


def token(text, options):
    """One logprobs entry: the chosen token and its top alternatives {token: probability}."""
    return {
        "token": text,
        "logprob": float(np.log(options.get(text, 1e-9))),
        "top_logprobs": [{"token": t, "logprob": float(np.log(p))} for t, p in options.items()],
    }


def reply(answer, p_metonymic, reasoning=True):
    """A response laid out like GLM-5.3-Flash's on RCP."""
    tokens = []
    if reasoning:
        tokens += [token("The", {"The": 0.9}), token(" task", {" task": 0.8}), token(" metonymic.", {" metonymic.": 0.7})]
        tokens.append(token("</think>", {"</think>": 1.0}))
    tokens.append(token("**", {"**": 0.6, "met": 0.3, "lit": 0.1}))
    first = answer[:3].lower() if answer[:3].lower() in ("met", "lit") else answer.split()[0]
    tokens.append(token(first, {"met": 0.9 * p_metonymic, "lit": 0.9 * (1 - p_metonymic), "The": 0.1}))
    tokens.append(token("<|user|>", {"<|user|>": 0.9}))
    return {
        "model": "fake/GLM",
        "choices": [{
            "message": {"role": "assistant", "content": f"**{answer}**\n\nBecause the context ...",
                        "reasoning_content": "The task ..."},
            "finish_reason": "stop",
            "logprobs": {"content": tokens},
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                  "completion_tokens_details": {"reasoning_tokens": 3 if reasoning else 0}},
    }


def cut_off_reply():
    """Out of room while still reasoning: no answer text, finish_reason "length"."""
    return {
        "model": "fake/GLM",
        "choices": [{
            "message": {"role": "assistant", "content": None, "reasoning_content": "The task ..."},
            "finish_reason": "length",
            "logprobs": {"content": [token("The", {"The": 0.9})]},
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2048,
                  "completion_tokens_details": {"reasoning_tokens": 2048}},
    }


class FakeService(http.server.BaseHTTPRequestHandler):
    """Metonymic when the passage to label says "rejected", an invalid answer for Basel, else literal.

    The first request gets "429 busy", to check that the client waits and tries again.
    With cut_off_vienna, a Vienna passage runs out of room below 4096 answer tokens.
    """
    calls = 0
    busy_once = True
    cut_off_vienna = False
    truncate_once = False  # send half a response, then close (as after a dropped connection)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.answer(401, {"error": "invalid key"})
        if FakeService.busy_once:
            FakeService.busy_once = False
            return self.answer(429, {"error": "busy"})
        if FakeService.truncate_once:
            FakeService.truncate_once = False
            data = json.dumps(reply("literal", 0.3)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data[: len(data) // 2])
            return
        FakeService.calls += 1
        query = body["messages"][-1]["content"].rsplit("Context:", 1)[1]
        if FakeService.cut_off_vienna and "Vienna" in query and body["max_tokens"] < 4096:
            return self.answer(200, cut_off_reply())
        if "Basel" in query:
            return self.answer(200, reply("I am not sure.", 0.5))
        if "rejected" in query:
            return self.answer(200, reply("metonymic", 0.8))
        return self.answer(200, reply("literal", 0.3))

    def answer(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class ParserTest(unittest.TestCase):
    def test_parse_answer(self):
        cases = {
            "metonymic": "metonymic",
            "**Metonymic**\n\nBerlin stands for the government.": "metonymic",
            "Literal.": "literal",
            "'literal'": "literal",
            "Answer: **literal**": "literal",
            "label: metonymic": "metonymic",
            "<think>it is literal</think>\n\nmetonymic": "metonymic",
            "The answer is metonymic": "invalid",
            "metonymical": "invalid",
            "literally speaking": "invalid",
            "": "invalid",
            None: "invalid",
        }
        for text, expected in cases.items():
            self.assertEqual(llm_classify.parse_answer(text), expected, text)

    def test_label_probability(self):
        tokens = reply("metonymic", 0.8)["choices"][0]["logprobs"]["content"]
        p, mass = llm_classify.label_probability(tokens, reasoning_tokens=3)
        self.assertAlmostEqual(p, 0.8)
        self.assertAlmostEqual(mass, 0.9)
        # Without the "</think>" token, the reasoning is skipped by its token count.
        p, _ = llm_classify.label_probability([t for t in tokens if t["token"] != "</think>"], reasoning_tokens=3)
        self.assertAlmostEqual(p, 0.8)
        no_reasoning = reply("literal", 0.3, reasoning=False)["choices"][0]["logprobs"]["content"]
        self.assertAlmostEqual(llm_classify.label_probability(no_reasoning)[0], 0.3)
        invalid = reply("I am not sure.", 0.5)["choices"][0]["logprobs"]["content"]
        self.assertEqual(llm_classify.label_probability(invalid, 3), (None, None))
        self.assertEqual(llm_classify.label_probability(None), (None, None))

    def test_answer_cut_off_during_reasoning_is_invalid(self):
        # Seen on RCP: with too few tokens, the reasoning uses them all and content is None.
        response = reply("metonymic", 0.8)
        response["choices"][0]["message"]["content"] = None
        response["choices"][0]["finish_reason"] = "length"
        response["choices"][0]["logprobs"]["content"] = response["choices"][0]["logprobs"]["content"][:3]
        record = llm_classify.answer_record(response, "md5", 1.0)
        self.assertEqual((record["answer"], record["finish_reason"], record["prob_metonymic"]), ("", "length", None))
        self.assertEqual(llm_classify.parse_answer(record["answer"]), "invalid")


class ApiBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.data = cls.root / "data"
        cls.data.mkdir()
        cls.dev = synthetic_examples(30, seed=2, name="dev")
        write_set(cls.data, "synth_dev", cls.dev)
        cls.key_file = cls.root / "key"
        cls.key_file.write_text(KEY + "\n")
        cls.key_file.chmod(0o600)
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeService)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.directory.cleanup()

    def setUp(self):
        FakeService.calls, FakeService.busy_once, FakeService.cut_off_vienna = 0, True, False
        FakeService.truncate_once = False
        # No waiting between tries, and no proxy for the local fake service.
        patches = [mock.patch.object(llm_classify, "RETRY_WAITS", [0, 0, 0]),
                   mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1,localhost", "NO_PROXY": "127.0.0.1,localhost"})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def run_main(self, output, cache, *extra):
        llm_classify.main(["--backend", "api", "--model", "fake/GLM", "--api-base", self.base,
                           "--api-key-file", str(self.key_file), "--api-cache", str(cache), "--dev", "synth_dev",
                           "--data-dir", str(self.data), "--output-dir", str(output), *extra])

    def test_end_to_end_scores_and_resume(self):
        output, cache = self.root / "runs" / "api", self.root / "logs" / "cache.jsonl"
        self.run_main(output, cache, "--reasoning-effort", "low")
        rows = [json.loads(line) for line in (output / "predictions_synth_dev.jsonl").read_text().splitlines()]
        basel = [row for row, example in zip(rows, self.dev) if "Basel" in example["tokens"]]
        self.assertGreater(len(basel), 0)
        for row, example in zip(rows, self.dev):
            if "Basel" in example["tokens"]:
                self.assertEqual((row["prediction"], row["prob_metonymic"]), ("invalid", None))
            else:
                self.assertEqual(row["prediction"], int("rejected" in example["tokens"]))
                self.assertAlmostEqual(row["prob_metonymic"], 0.8 if row["prediction"] else 0.3)
        metrics = json.loads((output / "metrics.json").read_text())
        result = metrics["sets"]["synth_dev"]
        self.assertEqual((result["invalid"], result["with_probability"]), (len(basel), 30 - len(basel)))
        # Identical prompts are asked once (same answer at temperature 0).
        distinct = len({json.dumps(llm_classify.build_messages(example, [])) for example in self.dev})
        self.assertLess(distinct, 30)
        self.assertEqual(metrics["new_api_calls"], distinct)
        self.assertEqual(FakeService.calls, distinct)  # the "busy" answer was tried again, not counted
        self.assertEqual(metrics["extra_request_fields"], {"reasoning_effort": "low"})
        self.assertEqual(result["models_returned"], ["fake/GLM"])
        # The same macro-F1 as the shared scorer, where an invalid answer is wrong but never a false positive.
        gold = {example["id"]: example["label"] for example in self.dev}
        shared = score.score_mentions(gold, {row["id"]: row["prediction"] for row in rows})
        self.assertAlmostEqual(result["macro_f1"], shared["macro_f1"])
        self.assertEqual(shared["invalid"], len(basel))
        # The key is in no file we wrote.
        for path in [*output.iterdir(), cache]:
            self.assertNotIn(KEY, path.read_text(), path.name)
        # Run again: every answer comes from the cache, none from the service.
        self.run_main(output, cache, "--reasoning-effort", "low", "--overwrite")
        self.assertEqual(FakeService.calls, distinct)
        self.assertEqual(json.loads((output / "metrics.json").read_text())["new_api_calls"], 0)
        # A changed request (another setting) is asked again.
        self.run_main(self.root / "runs" / "api_default", cache)
        self.assertEqual(FakeService.calls, 2 * distinct)

    def test_cut_off_answers_are_asked_again_with_more_room(self):
        FakeService.cut_off_vienna = True
        cache = self.root / "logs" / "retry_cache.jsonl"
        vienna = [i for i, example in enumerate(self.dev) if "Vienna" in example["tokens"]]
        basel = [i for i, example in enumerate(self.dev) if "Basel" in example["tokens"]]
        self.assertGreater(len(vienna), 0)
        prompts = [json.dumps(llm_classify.build_messages(example, [])) for example in self.dev]
        distinct, distinct_vienna = len(set(prompts)), len({prompts[i] for i in vienna})

        def run(name, *extra):
            output = self.root / "runs" / name
            self.run_main(output, cache, *extra)
            rows = [json.loads(line) for line in (output / "predictions_synth_dev.jsonl").read_text().splitlines()]
            return rows, json.loads((output / "metrics.json").read_text())

        rows, metrics = run("retry", "--retry-cut-off", "8192")
        result = metrics["sets"]["synth_dev"]
        # Each cut-off prompt is asked twice (2048, then 8192 tokens); every Vienna mention gets its label.
        self.assertEqual(metrics["new_api_calls"], distinct + distinct_vienna)
        self.assertEqual((result["cut_off"], result["asked_again_after_cut_off"]), (0, len(vienna)))
        self.assertEqual(result["invalid"], len(basel))
        for i in vienna:
            self.assertEqual(rows[i]["prediction"], int("rejected" in self.dev[i]["tokens"]))
        self.assertEqual(metrics["retry_cut_off_tokens"], 8192)
        # The first tries' tokens are counted too.
        self.assertEqual(result["total_completion_tokens"], 20 * len(self.dev) + 2048 * len(vienna))
        # Without the option: the same cached first answers, so the Vienna mentions are invalid again.
        rows, metrics = run("no_retry")
        result = metrics["sets"]["synth_dev"]
        self.assertEqual(metrics["new_api_calls"], 0)
        self.assertEqual((result["cut_off"], result["asked_again_after_cut_off"]), (len(vienna), 0))
        self.assertEqual(result["invalid"], len(basel) + len(vienna))
        # With it again: everything from the cache.
        rows, metrics = run("retry", "--retry-cut-off", "8192", "--overwrite")
        self.assertEqual(metrics["new_api_calls"], 0)
        self.assertEqual(FakeService.calls, distinct + distinct_vienna)

    def test_a_response_cut_short_is_asked_again(self):
        FakeService.busy_once, FakeService.truncate_once = False, True
        backend = llm_classify.ApiBackend("fake/GLM", self.base, self.key_file, self.root / "truncated.jsonl")
        records = backend.classify([[{"role": "user", "content": "Context: a fire broke out in Paris last night ."}]])
        self.assertFalse(FakeService.truncate_once)  # the half response was sent
        self.assertEqual(llm_classify.parse_answer(records[0]["answer"]), "literal")
        self.assertEqual((backend.new_calls, FakeService.calls), (1, 1))

    def test_key_file_must_be_private(self):
        loose = self.root / "loose_key"
        loose.write_text(KEY)
        loose.chmod(0o644)
        with self.assertRaises(SystemExit) as stop:
            llm_classify.ApiBackend("fake/GLM", self.base, loose, self.root / "unused.jsonl")
        self.assertIn("chmod 600", str(stop.exception))

    def test_wrong_key_stops_without_showing_it(self):
        wrong = self.root / "wrong_key"
        wrong.write_text("wrong-key-456")
        wrong.chmod(0o600)
        FakeService.busy_once = False
        backend = llm_classify.ApiBackend("fake/GLM", self.base, wrong, self.root / "wrong.jsonl")
        with self.assertRaises(SystemExit) as stop:
            backend.classify([[{"role": "user", "content": "Context: Paris"}]])
        self.assertIn("401", str(stop.exception))
        self.assertNotIn("wrong-key-456", str(stop.exception))

    def test_run_name_keeps_the_window_before_the_seed(self):
        args = llm_classify.parse_args(["--backend", "api", "--model", "zai-org/GLM-5.3-Flash", "--dev", "d",
                                        "--reasoning-effort", "low", "--max-words", "32"])
        self.assertEqual(llm_classify.default_run_name(args), "llm_GLM-5.3-Flash_d_zeroshot_effortlow_w32_seed42")
        args = llm_classify.parse_args(["--backend", "api", "--model", "zai-org/GLM-5.3-Flash", "--dev", "d",
                                        "--reasoning-effort", "default"])
        self.assertEqual(llm_classify.default_run_name(args), "llm_GLM-5.3-Flash_d_zeroshot_w64_seed42")
        # The French and German runs of one setting never share a folder.
        names = {llm_classify.default_run_name(llm_classify.parse_args(["--model", "m", "--dev", f"hipe_{x}_dev"]))
                 for x in ("fr", "de")}
        self.assertEqual(len(names), 2)
        with self.assertRaises(SystemExit):
            llm_classify.parse_args(["--model", "m", "--dev", "d", "--reasoning-effort", "low"])  # hf backend


class SimilarShotsTest(unittest.TestCase):
    def mention(self, identifier, words, place, label):
        tokens = words.split()
        start = tokens.index(place)
        return {"id": identifier, "tokens": tokens, "start": start, "end": start + 1, "label": label, "group": identifier}

    def test_nearest_training_mention_comes_last(self):
        train = [
            self.mention("a", "the delegation arrived in Paris yesterday evening .", "Paris", 0),
            self.mention("b", "yesterday , London rejected the proposal .", "London", 1),
            self.mention("c", "a fire broke out in Basel last night .", "Basel", 0),
        ]
        query = self.mention("q", "a fire broke out in Geneva last night .", "Geneva", 0)
        chosen = llm_classify.similar_shots(train, [query], k=2)[0]
        self.assertEqual(len(chosen), 2)
        self.assertEqual(chosen[-1]["id"], "c")  # most similar last, nearest the question
        self.assertEqual(llm_classify.similar_shots(train, [query], k=2)[0], chosen)  # same every time

    def test_natural_balance_follows_the_training_data(self):
        train = synthetic_examples(200, seed=1, name="train")
        share = sum(e["label"] for e in train) / len(train)
        for k in (4, 8, 16):
            shots = llm_classify.choose_shots(train, k, seed=42, balance="natural")
            self.assertEqual((len(shots), sum(s["label"] for s in shots)), (k, round(k * share)))
        # The default (half metonymic) draws exactly as before.
        self.assertEqual(llm_classify.choose_shots(train, 8, 42), llm_classify.choose_shots(train, 8, 42, "half"))
        args = llm_classify.parse_args(["--model", "m", "--dev", "d", "--train", "t", "--shots", "8",
                                        "--shot-balance", "natural"])
        self.assertIn("_8shot_t_natural_w64_", llm_classify.default_run_name(args))

    def test_run_name_and_end_to_end(self):
        args = llm_classify.parse_args(["--model", "m", "--dev", "d", "--train", "t", "--shots", "4",
                                        "--shot-selection", "similar"])
        self.assertIn("_4shot_t_similar_w64_", llm_classify.default_run_name(args))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_set(root, "synth_train", synthetic_examples(60, seed=1, name="train"))
            dev = synthetic_examples(20, seed=2, name="dev")
            write_set(root, "synth_dev", dev)
            output = root / "run"
            llm_classify.main(["--backend", "fake", "--dev", "synth_dev", "--train", "synth_train", "--shots", "4",
                               "--shot-selection", "similar", "--data-dir", str(root), "--output-dir", str(output)])
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["demonstrations"]["k"], 4)
            self.assertIn("similar", metrics["demonstrations"]["selection"])
            rows = [json.loads(line) for line in (output / "predictions_synth_dev.jsonl").read_text().splitlines()]
            for row, example in zip(rows, dev):
                self.assertEqual(row["prediction"], int("rejected" in example["tokens"]))


class PromptVariantTest(unittest.TestCase):
    """The ablations (--definition narrow, --base-rate-from) never change the shared prompt."""

    def test_default_prompt_is_the_shared_one(self):
        self.assertEqual(llm_classify.instruction_text(), llm_classify.INSTRUCTIONS)
        example = synthetic_examples(1, seed=5)[0]
        content = llm_classify.build_messages(example, [])[0]["content"]
        self.assertTrue(content.startswith(llm_classify.INSTRUCTIONS + "\n\nContext: "))
        args = llm_classify.parse_args(["--model", "m", "--dev", "d"])
        self.assertEqual((args.definition, args.base_rate_from, args.retry_cut_off), ("shared", None, None))
        self.assertEqual(llm_classify.default_run_name(args), "llm_m_d_zeroshot_w64_seed42")

    def test_variant_run_records_its_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, dev = synthetic_examples(40, seed=3, name="train"), synthetic_examples(12, seed=4, name="dev")
            write_set(root, "synth_train", train)
            write_set(root, "synth_dev", dev)
            output = root / "run"
            llm_classify.main(["--backend", "fake", "--dev", "synth_dev", "--data-dir", str(root), "--definition",
                               "narrow", "--base-rate-from", "synth_train", "--output-dir", str(output)])
            percent = round(100 * sum(example["label"] for example in train) / len(train))
            expected = llm_classify.INSTRUCTIONS_NARROW + "\n" + llm_classify.BASE_RATE.format(percent=percent)
            config = json.loads((output / "config.json").read_text())
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(config["instructions"], expected)
            self.assertIn(f"about {percent}% of the marked place names are metonymic", expected)
            self.assertEqual((metrics["definition"], metrics["base_rate_percent"]), ("narrow", percent))
            shared_md5 = hashlib.md5((llm_classify.INSTRUCTIONS + llm_classify.QUESTION).encode()).hexdigest()
            self.assertNotEqual(metrics["prompt_md5"], shared_md5)
            self.assertIn("synth_train", config["data_md5"])
            self.assertEqual(len((output / "predictions_synth_dev.jsonl").read_text().splitlines()), 12)

    def test_run_name_and_guards(self):
        args = llm_classify.parse_args(["--backend", "api", "--model", "zai-org/GLM-5.3-Flash", "--dev", "d",
                                        "--train", "t", "--shots", "16", "--shot-selection", "similar",
                                        "--definition", "narrow", "--base-rate-from", "t", "--reasoning-effort", "low",
                                        "--retry-cut-off", "8192"])
        self.assertEqual(llm_classify.default_run_name(args),
                         "llm_GLM-5.3-Flash_d_16shot_t_similar_defnarrow_baserate_effortlow_retry8192_w64_seed42")
        for bad in (["--base-rate-from", "d"],  # the base rate never comes from a predicted set
                    ["--backend", "api", "--retry-cut-off", "2048"],  # not more room than the first try
                    ["--retry-cut-off", "8192"]):  # the hf backend does not generate
            with self.assertRaises(SystemExit):
                llm_classify.parse_args(["--model", "m", "--dev", "d", *bad])


class InvalidAnswersTest(unittest.TestCase):
    def test_every_score_counts_invalid_as_wrong_like_the_scorer(self):
        labels = [0, 0, 1, 1, 1, 0]
        rows = [{"prediction": p} for p in [0, "invalid", 1, "invalid", 0, 1]]
        values = [summarize_runs.prediction_value(row) for row in rows]
        self.assertEqual(values, [0, -1, 1, -1, 0, 1])
        shared = score.score_mentions(dict(enumerate(labels)), {i: row["prediction"] for i, row in enumerate(rows)})
        self.assertAlmostEqual(scores(labels, values)["macro_f1"], shared["macro_f1"])
        self.assertAlmostEqual(context_study.macro_f1_rows(labels, [values])[0], shared["macro_f1"])
        self.assertAlmostEqual(scores(labels, values)["accuracy"], shared["accuracy"])


if __name__ == "__main__":
    unittest.main()
