"""Tests without PyTorch: data preparation, passages, scores, baselines, run summary.

Run from the project2 folder: python -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import helpers  # noqa: F401  (puts scripts/ on the path)
from helpers import synthetic_examples, write_set

import analyze_runs
import baselines
import summarize_runs
from common import bootstrap_interval, mcnemar_exact, scores
from passages import TARGET, passage
from prepare_data import clean_conll, join_line_breaks, read_hipe_examples, repair_iob2, select_mentions, sentence_numbers
import score

HEADER = "TOKEN\tNE-COARSE-LIT\tNE-COARSE-METO\tNE-FINE-LIT\tNE-FINE-METO\tNE-FINE-COMP\tNE-NESTED\tNEL-LIT\tNEL-METO\tMISC"


def row(token, literal="O", metonymic="O", misc="_"):
    return "\t".join([token, literal, metonymic, "_", "_", "_", "_", "_", "_", misc])


# A made-up German-style document: one metonymic place name, one place name
# broken over two lines ("Ber ¬ lin"), and two sentences.
TSV = "\n".join(
    [
        HEADER,
        "# hipe2022:document_id = doc-1",
        "# hipe2022:date = 1900-01-01",
        row("Frankreich", "B-loc", "B-org"),
        row("protestierte", misc="NoSpaceAfter"),
        row(".", misc="EndOfSentence"),
        row("Er"),
        row("reiste"),
        row("nach"),
        row("Ber", "B-loc", misc="NoSpaceAfter"),
        row("¬", "I-loc", misc="EndOfLine"),
        row("lin", "I-loc", misc="NoSpaceAfter"),
        row(".", misc="EndOfSentence"),
        "",
    ]
)


class DataTest(unittest.TestCase):
    def test_clean_conll_drops_metonymic_names_never_seen_as_places(self):
        def mention(identifier, name, label):
            return {"id": identifier, "tokens": [*name.split(), "said", "."], "start": 0, "end": len(name.split()),
                    "label": label}

        conll = [mention("c1", "Paris", 0), mention("c2", "PARIS", 1), mention("c3", "Supple", 1),
                 mention("c4", "Unknown Town", 0), mention("c5", "New York", 1)]
        relocar = [mention("r1", "New York", 0), mention("r2", "Supple", 1)]  # metonymic elsewhere does not count
        kept, dropped = clean_conll(conll, [conll, relocar])
        self.assertEqual([e["id"] for e in kept], ["c1", "c2", "c4", "c5"])  # literal mentions always stay
        self.assertEqual([e["id"] for e in dropped], ["c3"])

    def test_select_mentions(self):
        mentions = select_mentions(["B-loc", "O", "B-pers", "B-loc", "I-loc", "B-loc"],
                                   ["B-org", "O", "B-org", "O", "O", "B-loc"])
        self.assertEqual(mentions, [(0, 1, 1, "metonymic-org"), (3, 5, 0, "literal"), (5, 6, 1, "metonymic-loc")])

    def test_select_mentions_stops_on_bad_annotation(self):
        with self.assertRaises(ValueError):  # no annotation
            select_mentions(["B-loc"], ["_"])
        with self.assertRaises(ValueError):  # the metonymy span covers only part of the place name
            select_mentions(["B-loc", "I-loc"], ["B-org", "O"])

    def test_sentence_numbers(self):
        rows = [r.split("\t") for r in [row("Hr", "B-pers"), row(".", "I-pers", misc="EndOfSentence"),
                                          row("Müller", "I-pers"), row(".", misc="EndOfSentence"), row("Bern", "B-loc")]]
        self.assertEqual(sentence_numbers(rows, [r[1] for r in rows]), [0, 0, 0, 0, 1])

    def test_repair_iob2(self):
        self.assertEqual(repair_iob2(["O", "I-loc", "I-loc", "B-pers", "I-org", "O"]),
                         ["O", "B-loc", "I-loc", "B-pers", "B-org", "O"])
        self.assertEqual(repair_iob2(["B-loc", "I-loc"]), ["B-loc", "I-loc"])

    def test_no_sentence_end_inside_a_mention(self):
        rows = [row("Hr", "B-pers"), row(".", "I-pers", misc="EndOfSentence"), row("Müller", "I-pers"),
                row("reiste", misc="NoSpaceAfter"), row(".", misc="EndOfSentence"), row("Bern", "B-loc")]
        literal = [r.split("\t")[1] for r in rows]
        _, _, sentence, _ = join_line_breaks([r.split("\t") for r in rows], literal)
        self.assertEqual(sentence, [0, 0, 0, 0, 0, 1])  # "Hr ." does not end the sentence

    def test_join_line_breaks(self):
        rows = [line.split("\t") for line in TSV.splitlines()[3:] if "\t" in line]
        words, space_after, sentence, word_of_row = join_line_breaks(rows)
        self.assertEqual(words, ["Frankreich", "protestierte", ".", "Er", "reiste", "nach", "Berlin", "."])
        self.assertEqual(space_after[1], False)  # no space before "."
        self.assertEqual(space_after[6], False)  # "Berlin" keeps the flag of "lin"
        self.assertEqual(sentence, [0, 0, 0, 1, 1, 1, 1, 1])
        self.assertEqual(word_of_row[6:9], [6, 6, 6])

    def test_read_hipe_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file.tsv"
            path.write_text(TSV, encoding="utf-8")
            examples = read_hipe_examples("de", "dev", path)
        self.assertEqual(len(examples), 2)
        first, second = examples
        self.assertEqual(first["id"], "hipe2020-v2.1:de:doc-1:0-1")  # original token boundaries
        self.assertEqual((first["label"], first["label_class"]), (1, "metonymic-org"))
        self.assertEqual(len(first["tokens"]), 10)  # the whole (short) document: a window, not the sentence
        self.assertEqual(second["tokens"][second["start"] : second["end"]], ["Ber", "¬", "lin"])  # HIPE's own tokens
        self.assertEqual((second["doc_start"], second["doc_end"], second["label"]), (6, 9, 0))
        self.assertEqual((second["group"], second["date"], second["partial"]), ("doc-1", "1900-01-01", False))
        self.assertEqual(passage(second)["text"], "Frankreich protestierte. Er reiste nach [[Ber¬ lin]].")
        self.assertEqual(passage(second, sentence_only=True)["text"], "Er reiste nach [[Ber¬ lin]].")

    def test_window_stays_inside_the_document(self):
        lines = [HEADER, "# hipe2022:document_id = doc-2", "# hipe2022:date = 1900-01-01"]
        lines += [row(f"w{i}") for i in range(300)]
        lines[3 + 150] = row("Genf", "B-loc")
        lines[3 + 5] = row("Basel", "B-loc")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file.tsv"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            basel, genf = read_hipe_examples("de", "dev", path)
        self.assertEqual((len(genf["tokens"]), genf["start"]), (257, 128))  # 128 + target + 128
        self.assertEqual((len(basel["tokens"]), basel["start"]), (5 + 1 + 128, 5))  # cut at the document start
        self.assertEqual(passage(genf, max_words=2, markers=None)["text"], "w148 w149 Genf w151 w152")


class PassageTest(unittest.TestCase):
    EXAMPLE = {
        "tokens": ["Le", "gouvernement", "de", "Paris", ",", "hier", "."],
        "space_after": [True, True, True, False, True, False, True],
        "start": 3,
        "end": 4,
    }

    def test_marked_passage(self):
        result = passage(self.EXAMPLE)
        self.assertEqual(result["text"], "Le gouvernement de [[Paris]], hier.")
        self.assertEqual(result["text"][result["name_start"] : result["name_end"]], "Paris")
        self.assertEqual(result["text"][result["marker_start"] :].split("]]")[0], "[[Paris")

    def test_window_and_no_markers(self):
        self.assertEqual(passage(self.EXAMPLE, max_words=1)["text"], "de [[Paris]],")
        self.assertEqual(passage(self.EXAMPLE, markers=TARGET)["text"], "Le gouvernement de [TARGET]Paris[/TARGET], hier.")
        plain = passage(self.EXAMPLE, markers=None)
        self.assertEqual(plain["text"], "Le gouvernement de Paris, hier.")
        self.assertEqual(plain["marker_start"], plain["name_start"])

    def test_without_space_flags(self):
        example = {"tokens": ["arrived", "in", "New", "York", "."], "start": 2, "end": 4}
        self.assertEqual(passage(example)["text"], "arrived in [[New York]] .")


class ScoreTest(unittest.TestCase):
    def test_scores_by_hand(self):
        result = scores([0, 0, 1, 1, 1], [0, 1, 1, 1, 0])
        self.assertAlmostEqual(result["precision_metonymic"], 2 / 3)
        self.assertAlmostEqual(result["recall_metonymic"], 2 / 3)
        self.assertAlmostEqual(result["f1_literal"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], (0.5 + 2 / 3) / 2)

    def test_mcnemar(self):
        labels = np.ones(12, dtype=int)
        a = np.r_[np.ones(10), np.zeros(2)].astype(int)  # A right on 10, B right on the other 2
        b = 1 - a
        a_only, b_only, p = mcnemar_exact(labels, a, b)
        self.assertEqual((a_only, b_only), (10, 2))
        self.assertAlmostEqual(p, 2 * (1 + 12 + 66) / 2**12)
        self.assertEqual(mcnemar_exact(labels, a, a)[2], 1.0)

    def test_bootstrap_contains_estimate(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 2, 200)
        predictions = np.where(rng.random(200) < 0.8, labels, 1 - labels)
        low, high = bootstrap_interval(labels, predictions, [i // 4 for i in range(200)], n_samples=300)
        self.assertLessEqual(low, scores(labels, predictions)["macro_f1"])
        self.assertGreaterEqual(high, scores(labels, predictions)["macro_f1"])


class ScorerTest(unittest.TestCase):
    def test_hand_calculated_example(self):
        gold = {"a": 0, "b": 0, "c": 0, "d": 1, "e": 1, "f": 1}
        # d is missing, e is invalid; c is a false metonymic.
        predictions = {"a": "literal", "b": 0, "c": "metonymic", "f": 1, "e": "maybe"}
        r = score.score_mentions(gold, predictions)
        self.assertEqual((r["missing"], r["invalid"]), (1, 1))
        # literal: TP 2 (a, b), FP 0, FN 1 (c) -> P 1, R 2/3; metonymic: TP 1 (f), FP 1 (c), FN 2 (d, e).
        self.assertAlmostEqual(r["literal"]["precision"], 1.0)
        self.assertAlmostEqual(r["literal"]["recall"], 2 / 3)
        self.assertAlmostEqual(r["metonymic"]["precision"], 0.5)
        self.assertAlmostEqual(r["metonymic"]["recall"], 1 / 3)
        self.assertAlmostEqual(r["macro_f1"], (0.8 + 0.4) / 2)
        self.assertAlmostEqual(r["accuracy"], 3 / 6)
        self.assertEqual(r["confusion"]["metonymic"]["missing/invalid"], 2)

    def test_majority_reference_matches_the_guide(self):
        # French test: 743 literal, 111 metonymic -> 0.465; German test: 477 / 118 -> 0.445.
        for literal, metonymic, expected in [(743, 111, 0.465), (477, 118, 0.445)]:
            gold = {i: int(i >= literal) for i in range(literal + metonymic)}
            r = score.score_mentions(gold, {i: 0 for i in gold})
            self.assertAlmostEqual(r["macro_f1"], expected, places=3)
            self.assertAlmostEqual(r["majority_literal_macro_f1"], r["macro_f1"])

    def test_files_duplicates_and_unknown_ids(self):
        examples = synthetic_examples(5, seed=1, name="gold")
        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "synth_test", examples)
            path = Path(directory) / "predictions.jsonl"
            rows = [{"id": e["id"], "prediction": e["label"]} for e in examples]
            rows += [{"id": examples[0]["id"], "prediction": 1 - examples[0]["label"]}, {"id": "stranger", "prediction": 0}]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            report = score.score(["synth_test"], [path], directory)
        self.assertEqual(report["duplicate_ids"], [examples[0]["id"]])
        self.assertEqual(report["unknown_ids"], ["stranger"])
        self.assertEqual(report["sets"]["synth_test"]["accuracy"], 1.0)  # the first prediction counts

    def test_same_as_scores_when_complete(self):
        rng = np.random.default_rng(3)
        labels, predictions = rng.integers(0, 2, 50), rng.integers(0, 2, 50)
        r = score.score_mentions(dict(enumerate(labels.tolist())), dict(enumerate(predictions.tolist())))
        self.assertAlmostEqual(r["macro_f1"], scores(labels, predictions)["macro_f1"])


class BaselineTest(unittest.TestCase):
    def test_hipe_mode_and_test_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "hipe_xx_train", synthetic_examples(300, seed=1, name="train"))
            write_set(directory, "hipe_xx_dev", synthetic_examples(100, seed=2, name="dev"))
            write_set(directory, "hipe_xx_test", synthetic_examples(100, seed=3, name="test"))
            rows = baselines.run_hipe("xx", final_test=False, data_dir=directory, output_dir=directory)
            self.assertEqual({row["test"] for row in rows}, {"hipe_xx_dev"})
            context = next(row for row in rows if row["model"] == "context words")
            self.assertGreater(context["macro_f1"], 0.95)  # the context decides the label here
            rows = baselines.run_hipe("xx", final_test=True, data_dir=directory, output_dir=directory)
            self.assertEqual({row["test"] for row in rows}, {"hipe_xx_dev", "hipe_xx_test"})
            self.assertTrue((Path(directory) / "baselines_hipe_xx.csv").exists())


class EnglishBaselineTest(unittest.TestCase):
    def test_english_mode_on_made_up_benchmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            for seed, name in enumerate(["relocar", "semeval", "conll"]):
                train = synthetic_examples(120, seed=seed, name=f"{name}_train")
                for i, example in enumerate(train):
                    example["subset"] = "val" if i % 5 == 0 else "fit"
                write_set(directory, f"{name}_train", train)
                test = synthetic_examples(60, seed=10 + seed, name=f"{name}_test")
                if name == "semeval":
                    for i, example in enumerate(test):  # a second label that differs on a few sentences
                        example["label_relocar"] = 1 - example["label"] if i % 10 == 0 else example["label"]
                write_set(directory, f"{name}_test", test)
            write_set(directory, "hipe_en_dev", synthetic_examples(40, seed=20, name="hipe"))
            rows, flips = baselines.run_english(directory, directory)
            self.assertEqual(len(rows), (1 + 3 * 2) * len(baselines.TEST_SETS))
            self.assertEqual(len(flips), 7)
            self.assertEqual(flips[0]["sentences"], 6)  # every 10th of 60 differs
            self.assertTrue((Path(directory) / "baselines.csv").exists())
            self.assertTrue((Path(directory) / "flip_test.csv").exists())


class SummaryTest(unittest.TestCase):
    def test_table_seeds_and_compare(self):
        examples = synthetic_examples(60, seed=4, name="dev")
        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "synth_dev", examples)
            runs = Path(directory) / "runs"
            for run, seed, flip in [("a_seed1", 1, 0), ("a_seed2", 2, 5), ("b_seed1", 1, 20)]:
                predictions = [e["label"] if i >= flip else 1 - e["label"] for i, e in enumerate(examples)]
                (runs / run).mkdir(parents=True)
                (runs / run / "predictions_synth_dev.jsonl").write_text(
                    "".join(json.dumps({"id": e["id"], "label": e["label"], "prediction": p}) + "\n" for e, p in zip(examples, predictions))
                )
                metrics = {"system": "test", "sets": {"synth_dev": scores([e["label"] for e in examples], predictions)}}
                (runs / run / "metrics.json").write_text(json.dumps(metrics))
                (runs / run / "config.json").write_text(json.dumps({"seed": seed}))
            rows = summarize_runs.main(["--runs-dir", str(runs), "--output", str(Path(directory) / "summary.csv")])
            self.assertEqual(len(rows), 3)
            summary = {row["setting"]: row for row in summarize_runs.seed_summary(rows)}
            self.assertEqual(summary["a"]["runs"], 2)
            _, (a_only, b_only, p) = summarize_runs.compare("a_seed1", "b_seed1", "synth_dev", runs, directory)
            self.assertEqual((a_only, b_only), (20, 0))
            self.assertLess(p, 0.001)


def make_run(runs, name, sets, device="GPU A", ms=1.0):
    """A fake run folder. sets: {set name: (examples, probabilities, final_test)}."""
    folder = Path(runs) / name
    folder.mkdir(parents=True)
    metrics = {"device": device, "sets": {}}
    for set_name, (examples, probabilities, final) in sets.items():
        (folder / f"predictions_{set_name}.jsonl").write_text(
            "".join(
                json.dumps({"id": e["id"], "label": e["label"], "prob_metonymic": float(p), "prediction": int(p >= 0.5)}) + "\n"
                for e, p in zip(examples, probabilities)
            )
        )
        metrics["sets"][set_name] = {"final_test": final, "ms_per_mention": ms}
    (folder / "metrics.json").write_text(json.dumps(metrics))
    return folder


class AnalysisTest(unittest.TestCase):
    def test_best_threshold(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.25, 0.3, 0.35, 0.4])  # all under 0.5, separable at 0.3
        cut, f1 = analyze_runs.best_threshold(labels, probabilities)
        self.assertAlmostEqual(cut, 0.275)  # halfway between 0.25 and 0.3
        self.assertEqual(f1, 1.0)

    def test_threshold_chosen_on_dev_and_never_on_test(self):
        dev, test = synthetic_examples(40, seed=1, name="dev"), synthetic_examples(40, seed=2, name="test")
        probabilities = lambda examples: [0.4 if e["label"] else 0.1 for e in examples]  # noqa: E731
        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "synth_dev", dev)
            write_set(directory, "synth_test", test)
            run = make_run(directory, "run", {"synth_dev": (dev, probabilities(dev), False),
                                              "synth_test": (test, probabilities(test), True)})
            result = analyze_runs.threshold_report(run, "synth_dev", "synth_test", directory, directory)
            self.assertEqual(result["at_threshold"]["macro_f1"], 1.0)
            self.assertLess(result["at_0.5"]["macro_f1"], 0.6)  # everything "literal" at 0.5
            with self.assertRaises(SystemExit):
                analyze_runs.threshold_report(run, "synth_test", "synth_dev", directory, directory)

    def test_cascade_routes_the_mentions_nearest_the_cut(self):
        probabilities = np.array([0.9, 0.52, 0.1, 0.48])
        llm = np.array([1, 0, 0, 1])
        np.testing.assert_array_equal(analyze_runs.cascade_predictions(probabilities, 0.5, llm, 0.0), [1, 1, 0, 0])
        np.testing.assert_array_equal(analyze_runs.cascade_predictions(probabilities, 0.5, llm, 0.5), [1, 0, 0, 1])
        np.testing.assert_array_equal(analyze_runs.cascade_predictions(probabilities, 0.5, llm, 1.0), llm)

    def test_cascade_helps_with_saturated_scores_and_an_off_centre_cut(self):
        rng = np.random.default_rng(1)
        dev, test = synthetic_examples(80, seed=5, name="dev"), synthetic_examples(80, seed=6, name="test")

        def encoder(examples):  # a pile at 0.001 / 0.999, and a quarter of mixed-up scores around 0.25
            return [float(rng.uniform(0.15, 0.35)) if i % 4 == 0 else (0.999 if e["label"] else 0.001)
                    for i, e in enumerate(examples)]

        def llm(examples):  # always right
            return [0.9 if e["label"] else 0.1 for e in examples]

        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "synth_dev", dev)
            write_set(directory, "synth_test", test)
            enc = make_run(directory, "enc", {"synth_dev": (dev, encoder(dev), False), "synth_test": (test, encoder(test), True)})
            big = make_run(directory, "llm", {"synth_dev": (dev, llm(dev), False), "synth_test": (test, llm(test), True)})
            summary, _ = analyze_runs.cascade_report(enc, big, "synth_dev", "synth_test", directory, directory)
        self.assertLess(summary["encoder_threshold"], 0.4)  # the cut is far from 0.5
        self.assertLess(summary["encoder_alone"]["macro_f1"], 1.0)
        self.assertEqual(summary["cascade"]["macro_f1"], 1.0)  # the mixed-up quarter goes to the LLM
        self.assertLessEqual(summary["chosen_share"], 0.3)

    def test_cascade_routes_exactly_the_share(self):
        probabilities = np.linspace(0.01, 0.99, 100)
        llm = (probabilities < 0.5).astype(int)  # the LLM always disagrees with the encoder
        share = np.linspace(0, 1, 21)[7]  # 0.35000000000000003 in floats
        changed = analyze_runs.cascade_predictions(probabilities, 0.5, llm, share) != (probabilities >= 0.5)
        self.assertEqual(int(changed.sum()), 35)

    def test_cascade_report(self):
        rng = np.random.default_rng(0)
        dev, test = synthetic_examples(80, seed=3, name="dev"), synthetic_examples(80, seed=4, name="test")

        def encoder(examples):  # right, but unsure (near 0.5) and wrong for a quarter of the mentions
            return [float(np.clip((0.45 if e["label"] else 0.55) + rng.normal(0, 0.02), 0, 1)) if i % 4 == 0
                    else (0.9 if e["label"] else 0.1) for i, e in enumerate(examples)]

        def llm(examples):  # always right
            return [0.9 if e["label"] else 0.1 for e in examples]

        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "synth_dev", dev)
            write_set(directory, "synth_test", test)
            enc = make_run(directory, "enc", {"synth_dev": (dev, encoder(dev), False), "synth_test": (test, encoder(test), True)}, ms=2.0)
            big = make_run(directory, "llm", {"synth_dev": (dev, llm(dev), False), "synth_test": (test, llm(test), True)}, ms=100.0)
            summary, rows = analyze_runs.cascade_report(enc, big, "synth_dev", "synth_test", directory, directory)
        self.assertEqual(len(rows), 21)
        self.assertEqual(rows[-1]["eval_macro_f1"], round(summary["llm_alone"]["macro_f1"], 4))  # share 1 = LLM alone
        chosen = next(r for r in rows if r["share_to_llm"] == round(summary["chosen_share"], 3))
        self.assertEqual(chosen["dev_macro_f1"], max(r["dev_macro_f1"] for r in rows))  # chosen on dev
        self.assertEqual(chosen["dev_macro_f1"], 1.0)  # the LLM is always right, so some share reaches 1.0
        self.assertAlmostEqual(summary["ms_per_mention"]["cascade"], 2.0 + summary["chosen_share"] * 100.0, places=2)

    def test_error_analysis_counts(self):
        import error_analysis

        dev = synthetic_examples(30, seed=7, name="dev")
        for i, e in enumerate(dev):
            e.update({"document": e["group"], "date": "1850-01-01" if i < 15 else "1950-01-01",
                      "label_class": ("metonymic-loc" if i == 3 else "metonymic-org") if e["label"] else "literal"})
        right = [0.9 if e["label"] else 0.1 for e in dev]
        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "synth_dev", dev)
            write_set(directory, "hipe_fr_train", dev[:5])  # names seen in train
            write_set(directory, "hipe_de_train", [])
            seeds = []
            for seed in range(5):
                probabilities = list(right)
                probabilities[0] = 1 - right[0]  # wrong for every seed: systematic
                if seed < 2:
                    probabilities[1] = 1 - right[1]  # wrong for 2 of 5 seeds: seed noise
                seeds.append(make_run(directory, f"mm_seed{seed}", {"synth_dev": (dev, probabilities, False)}))
            llm = list(right)
            for i in (2, 4, 6):
                llm[i] = 1 - right[i]
            run = make_run(directory, "llm_run", {"synth_dev": (dev, llm, False)})
            rows = [json.loads(line) for line in (run / "predictions_synth_dev.jsonl").read_text().splitlines()]
            rows[8]["prediction"] = "invalid"
            (run / "predictions_synth_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            arguments = ["--runs", str(run), "--mmbert", *map(str, seeds), "--data-dir", directory,
                         "--output", str(Path(directory) / "errors.json")]
            result = error_analysis.main([*arguments, "--sets", "synth_dev"])["sets"]["synth_dev"]
            with self.assertRaises(SystemExit):  # dev only
                error_analysis.main([*arguments, "--sets", "synth_test"])
        self.assertEqual(result["mmbert_systematic_errors"], 1)
        self.assertEqual(result["mmbert_seed_noise"], 1)
        name = error_analysis.short_name(run)  # "llm_run" -> "run"
        row = result["slices"]["all"][name]
        self.assertEqual(row["invalid"], 1)
        self.assertEqual(row["metonymic"] + row["literal"], 30)
        self.assertIn("metonymic-loc", result["slices"])
        self.assertEqual(result["slices"]["before 1900"][name]["metonymic"] + result["slices"]["from 1900"][name]["metonymic"],
                         row["metonymic"])
        agree = result["agreement"][name]
        self.assertEqual(agree["both_right"] + agree["only_mmbert"] + agree["only_run"] + agree["both_wrong"], 30)
        self.assertEqual(agree["only_mmbert"], 4)  # the run's 3 errors and its invalid answer
        self.assertEqual(agree["only_run"], 1)  # mention 0, wrong for every mmBERT seed
        self.assertLessEqual(len(result["influential_documents"][name]["largest_moves"]), 3)

    def test_paired_tests_against_reference_seeds(self):
        import paired_tests

        dev = synthetic_examples(90, seed=4, name="dev")
        right = [0.9 if e["label"] else 0.1 for e in dev]
        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "synth_dev", dev)
            # The reference seeds miss every third metonymic mention; the run is always right.
            noisy = [0.1 if e["label"] and i % 3 == 0 else p for i, (e, p) in enumerate(zip(dev, right))]
            reference = [make_run(directory, f"ref_seed{s}", {"synth_dev": (dev, noisy, False)}) for s in (1, 2)]
            good = make_run(directory, "good", {"synth_dev": (dev, right, False)})
            invalid = make_run(directory, "invalid", {"synth_dev": (dev, right, False)})
            rows = [json.loads(line) for line in (invalid / "predictions_synth_dev.jsonl").read_text().splitlines()]
            for row in rows[:10]:
                row["prediction"] = "invalid"  # an API answer with no label: counted as wrong
            (invalid / "predictions_synth_dev.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = Path(directory) / "paired.csv"
            result = paired_tests.main(["--reference", *map(str, reference), "--runs", str(good), str(invalid),
                                        "--sets", "synth_dev", "synth_test", "--data-dir", directory,
                                        "--output", str(output), "--samples", "300"])
        first, second = result  # synth_test is skipped: no run predicted it
        self.assertEqual(first["run_macro_f1"], 1.0)
        self.assertGreater(first["difference"], 0)
        self.assertTrue(first["interval_excludes_zero"])
        self.assertEqual(first["reference_seeds"], 2)
        self.assertEqual(second["invalid"], 10)
        self.assertLess(second["run_macro_f1"], 1.0)

    def test_paired_tests_systems_pairs_and_mean(self):
        import paired_tests

        self.assertEqual(paired_tests.system_name("encoder_mmBERT_w64_final_seed42"), "encoder_mmBERT_w64")
        self.assertEqual(paired_tests.system_name("llm_Q_hipe_fr_dev_16shot_hipe_fr_train_similar_w64_final_seed42"),
                         "llm_Q_hipe_L_dev_16shot_hipe_L_train_similar_w64")
        self.assertEqual(paired_tests.system_name("llm_Q_lora_r16_hipe_fr_train+hipe_de_train_w64_seed1"),
                         "llm_Q_lora_r16_hipe_fr_train+hipe_de_train_w64")  # a trained run keeps its name
        french, german = synthetic_examples(90, seed=4, name="fr"), synthetic_examples(120, seed=5, name="de")
        right = lambda examples: [0.9 if e["label"] else 0.1 for e in examples]  # noqa: E731
        miss = lambda examples: [0.1 if e["label"] and i % 3 == 0 else p  # noqa: E731
                                 for i, (e, p) in enumerate(zip(examples, right(examples)))]
        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "hipe_fr_test", french)
            write_set(directory, "hipe_de_test", german)
            both = lambda probabilities: {"hipe_fr_test": (french, probabilities(french), True),  # noqa: E731
                                          "hipe_de_test": (german, probabilities(german), True)}
            runs = Path(directory) / "runs"
            reference = [make_run(runs, f"encoder_core_final_seed{s}", both(miss)) for s in (1, 2)]
            # One system with two seeds, and one prompted setting with one run per language.
            good = [make_run(runs, f"encoder_good_final_seed{s}", both(right)) for s in (1, 2)]
            prompted = [make_run(runs, f"llm_Q_hipe_{language}_dev_zeroshot_w64_final_seed42",
                                 {f"hipe_{language}_test": (examples, right(examples), True)})
                        for language, examples in (("fr", french), ("de", german))]
            common_args = ["--sets", "hipe_fr_test", "hipe_de_test", "--mean-sets", "hipe_fr_test", "hipe_de_test",
                           "--data-dir", directory, "--runs-dir", str(runs), "--samples", "300"]
            rows = paired_tests.main(["--group", "--reference", *map(str, reference), "--runs",
                                      *map(str, good + prompted), *common_args,
                                      "--output", str(Path(directory) / "a.csv")])
            pairs = Path(directory) / "pairs.json"
            pairs.write_text(json.dumps([{"label": "good against core", "reference": [r.name for r in reference],
                                          "runs": [r.name for r in good]}]))
            paired = paired_tests.main(["--pairs", str(pairs), *common_args, "--output", str(Path(directory) / "b.csv")])
        self.assertEqual([(row["run"], row["set"]) for row in rows], [
            (name, set_name) for name in ("encoder_good", "llm_Q_hipe_L_dev_zeroshot_w64")
            for set_name in ("hipe_fr_test", "hipe_de_test", "mean of hipe_fr_test and hipe_de_test")])
        good_rows, prompted_rows = rows[:3], rows[3:]
        self.assertEqual((good_rows[0]["runs"], good_rows[0]["reference_seeds"]), (2, 2))
        self.assertEqual((prompted_rows[0]["runs"], prompted_rows[2]["runs"]), (1, 1))
        for fr, de, mean in (good_rows, prompted_rows):
            self.assertAlmostEqual(mean["difference"], (fr["difference"] + de["difference"]) / 2, places=3)
            self.assertTrue(mean["interval_excludes_zero"])
            self.assertLess(mean["low"], mean["difference"])
            self.assertLess(mean["difference"], mean["high"])
        for a, b in zip(good_rows, paired):  # --pairs gives the same comparison
            self.assertEqual({k: v for k, v in a.items() if k != "run"}, {k: v for k, v in b.items() if k != "run"})
        self.assertEqual(paired[0]["run"], "good against core")

    def test_ensemble_averages_the_seeds(self):
        dev, test = synthetic_examples(30, seed=1, name="dev"), synthetic_examples(30, seed=2, name="test")
        with tempfile.TemporaryDirectory() as directory:
            write_set(directory, "synth_dev", dev)
            write_set(directory, "synth_test", test)
            runs = Path(directory) / "runs"
            members = []
            for seed, shift in [(42, 0.0), (123, 0.2), (456, 0.4)]:
                probabilities = lambda examples: [(0.6 if e["label"] else 0.1) + shift for e in examples]  # noqa: E731
                members.append(make_run(runs, f"setting_w64_seed{seed}", {"synth_dev": (dev, probabilities(dev), False),
                                                                         "synth_test": (test, probabilities(test), True)}, ms=2.0))
            output, summary = analyze_runs.ensemble_run(members, runs_dir=runs)
            self.assertEqual(output.name, "setting_w64_ensemble3")
            rows = [json.loads(line) for line in (output / "predictions_synth_dev.jsonl").read_text().splitlines()]
            self.assertEqual([row["id"] for row in rows], [e["id"] for e in dev])
            for row, example in zip(rows, dev):  # mean of (0.6, 0.8, 1.0) or of (0.1, 0.3, 0.5)
                self.assertAlmostEqual(row["prob_metonymic"], 0.8 if example["label"] else 0.3)
            self.assertTrue(summary["sets"]["synth_test"]["final_test"])
            self.assertFalse(summary["sets"]["synth_dev"]["final_test"])
            self.assertAlmostEqual(summary["sets"]["synth_dev"]["ms_per_mention"], 6.0)  # every member runs
            # The ensemble folder works like any run.
            result = analyze_runs.threshold_report(output, "synth_dev", "synth_test", directory, directory)
            self.assertEqual(result["at_0.5"]["macro_f1"], 1.0)
            with self.assertRaises(SystemExit):  # it exists now
                analyze_runs.ensemble_run(members, runs_dir=runs)

    def test_ensemble_refuses_other_mentions_and_settings(self):
        dev, other = synthetic_examples(10, seed=1, name="dev"), synthetic_examples(10, seed=1, name="other")
        with tempfile.TemporaryDirectory() as directory:
            one = make_run(directory, "x_seed1", {"synth_dev": (dev, [0.2] * 10, False)})
            two = make_run(directory, "x_seed2", {"synth_dev": (other, [0.2] * 10, False)})
            with self.assertRaises(SystemExit):  # not the same mentions
                analyze_runs.ensemble_run([one, two], runs_dir=directory)
            three = make_run(directory, "y_seed3", {"synth_dev": (dev, [0.2] * 10, False)})
            with self.assertRaises(SystemExit):  # two settings: a --name is needed
                analyze_runs.ensemble_run([one, three], runs_dir=directory)
            output, _ = analyze_runs.ensemble_run([one, three], name="mixed", runs_dir=directory)
            self.assertEqual(output.name, "mixed")

    def test_vote_of_three_families(self):
        fr, de, test = (synthetic_examples(30, seed=s, name=n) for s, n in [(1, "fr"), (2, "de"), (3, "test")])
        for i, label in [(25, 1), (26, 1), (27, 0)]:  # where family c gives invalid answers: two metonymic, one not
            fr[i]["label"] = label

        def probabilities(examples, wrong=(), unsure=()):
            return [(0.1 if e["label"] else 0.9) if i in wrong else (0.6 if e["label"] else 0.4) if i in unsure
                    else (0.9 if e["label"] else 0.1) for i, e in enumerate(examples)]

        def predictions(folder, set_name):
            return [json.loads(line) for line in (folder / f"predictions_{set_name}.jsonl").read_text().splitlines()]

        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory) / "runs"
            # Family a: the mean of its two seeds is wrong on mentions 0-9 (one seed sure and wrong, one unsure).
            a = [make_run(runs, f"a_seed{seed}", {"synth_fr_dev": (fr, probabilities(fr, **{kind: range(10)}), False),
                                                  "synth_de_dev": (de, probabilities(de, **{kind: range(10)}), False),
                                                  "synth_test": (test, probabilities(test), True)})
                 for seed, kind in [(1, "wrong"), (2, "unsure")]]
            b = [make_run(runs, "b_seed1", {"synth_fr_dev": (fr, probabilities(fr, wrong=range(5, 15)), False),
                                            "synth_de_dev": (de, probabilities(de, wrong=range(5, 15)), False),
                                            "synth_test": (test, probabilities(test), True)}, ms=2.0)]
            # Family c: one run per language, as a prompted setting; wrong on 20-24 and invalid on 25-27 in French.
            c = [make_run(runs, "c_fr", {"synth_fr_dev": (fr, probabilities(fr, wrong=range(20, 25)), False),
                                         "synth_test": (test, probabilities(test), True)}, ms=10.0),
                 make_run(runs, "c_de", {"synth_de_dev": (de, probabilities(de), False)}, ms=10.0)]
            rows = predictions(c[0], "synth_fr_dev")
            for row in rows[25:28]:
                row.update(prob_metonymic=None, prediction="invalid")
            (c[0] / "predictions_synth_fr_dev.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

            output, summary = analyze_runs.vote_run([a, b, c], "vote", runs_dir=runs)
            self.assertEqual(sorted(summary["sets"]), ["synth_de_dev", "synth_fr_dev"])  # a test set must be named
            for examples, set_name in [(fr, "synth_fr_dev"), (de, "synth_de_dev")]:
                rows = predictions(output, set_name)
                self.assertEqual([row["id"] for row in rows], [e["id"] for e in examples])
                wrong = [i for i, (row, e) in enumerate(zip(rows, examples)) if row["prediction"] != e["label"]]
                self.assertEqual(wrong, list(range(5, 10)))  # only where two of the three families are wrong
            shares = [row["prob_metonymic"] for row in predictions(output, "synth_fr_dev")[25:28]]
            np.testing.assert_allclose(shares, [2 / 3, 2 / 3, 0.0], atol=1e-5)  # the invalid answer votes literal
            french = summary["sets"]["synth_fr_dev"]
            self.assertEqual(french["invalid_counted_literal"], 3)
            self.assertAlmostEqual(french["ms_per_mention"], 1.0 + 1.0 + 2.0 + 10.0)  # every run has to run
            self.assertEqual(french["runs"], ["a_seed1", "a_seed2", "b_seed1", "c_fr"])
            self.assertFalse(french["final_test"])
            self.assertTrue(all(f < 1.0 for f in french["family_macro_f1"]))
            # Split on 0-14 and 20-24, and on 25-27 where gold is metonymic (the invalid answer votes literal).
            self.assertEqual(french["families_split"], 22)
            self.assertEqual(len(analyze_runs.read_run(output, "synth_fr_dev")["probs"]), 30)  # works like any run

            _, named = analyze_runs.vote_run([a, b, c], "vote_test", sets=["synth_test"], runs_dir=runs)
            self.assertEqual(list(named["sets"]), ["synth_test"])
            self.assertTrue(named["sets"]["synth_test"]["final_test"])
            with self.assertRaises(SystemExit):  # it exists now
                analyze_runs.vote_run([a, b, c], "vote", runs_dir=runs)
            with self.assertRaises(SystemExit):  # an even number of families
                analyze_runs.vote_run([a, b], "two", runs_dir=runs)
            with self.assertRaises(SystemExit):  # family c has no German test run
                analyze_runs.vote_run([a, b, [c[1]]], "no_c", sets=["synth_test"], runs_dir=runs)
            other = make_run(runs, "d_fr", {"synth_fr_dev": (synthetic_examples(30, seed=9, name="other"),
                                                             [0.2] * 30, False)})
            with self.assertRaises(SystemExit):  # not the same mentions
                analyze_runs.vote_run([a, b, [other]], "mixed", sets=["synth_fr_dev"], runs_dir=runs)
            self.assertFalse((runs / "mixed").exists())  # nothing written

    def test_document_folds_keep_documents_whole(self):
        groups = [f"doc{i // 3}" for i in range(30)]  # 10 documents of 3 mentions
        folds = analyze_runs.document_folds(groups, 5)
        for document in set(groups):
            self.assertEqual(len({f for f, g in zip(folds, groups) if g == document}), 1)
        self.assertEqual(sorted(set(folds)), [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(folds, analyze_runs.document_folds(groups, 5))  # always the same folds
        with self.assertRaises(SystemExit):
            analyze_runs.document_folds(groups, 11)

    def test_cross_validated_cut_comes_from_the_other_folds(self):
        labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])  # fold 0 splits at 0.25, fold 1 at 0.75
        folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        predictions, cuts = analyze_runs.cross_validated_predictions(labels, probabilities, folds)
        np.testing.assert_allclose(cuts, [0.75, 0.25])  # each fold gets the other fold's cut
        np.testing.assert_array_equal(predictions, [0, 0, 0, 0, 1, 1, 1, 1])

    def test_threshold_cv_on_two_dev_sets(self):
        fr, de = synthetic_examples(60, seed=1, name="fr"), synthetic_examples(45, seed=2, name="de")
        test = synthetic_examples(30, seed=3, name="test")
        probabilities = lambda examples: [0.4 if e["label"] else 0.1 for e in examples]  # noqa: E731  (separable at 0.25)
        with tempfile.TemporaryDirectory() as directory:
            for name, examples in [("synth_fr_dev", fr), ("synth_de_dev", de), ("synth_test", test)]:
                write_set(directory, name, examples)
            run = make_run(directory, "run", {"synth_fr_dev": (fr, probabilities(fr), False),
                                              "synth_de_dev": (de, probabilities(de), False),
                                              "synth_test": (test, probabilities(test), True)})
            [result] = analyze_runs.main(["threshold-cv", str(run), "--dev", "synth_fr_dev", "synth_de_dev",
                                          "--data-dir", directory, "--output-dir", directory])
            self.assertEqual(result["documents"], 20 + 15)
            self.assertEqual(result["mean_macro_f1"]["cross_validated"], 1.0)
            self.assertLess(result["mean_macro_f1"]["at_0.5"], 0.6)  # everything "literal" at 0.5
            self.assertEqual(set(result["sets"]), {"synth_fr_dev", "synth_de_dev"})
            self.assertTrue((Path(directory) / "threshold_cv_run.json").exists())
            # The threshold for test is chosen on both dev sets pooled.
            [pooled] = analyze_runs.main(["threshold", str(run), "--dev", "synth_fr_dev", "synth_de_dev",
                                          "--eval", "synth_test", "--data-dir", directory, "--output-dir", directory])
            self.assertEqual(pooled["dev"], "synth_fr_dev+synth_de_dev")
            self.assertEqual(pooled["at_threshold"]["macro_f1"], 1.0)
            with self.assertRaises(SystemExit):  # never choose on a final test set
                analyze_runs.threshold_cv_report(run, ["synth_test"], 5, directory, directory)


if __name__ == "__main__":
    unittest.main()
