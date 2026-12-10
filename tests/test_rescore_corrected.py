"""Tests for rescore_corrected.py on made-up data and made-up runs."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from helpers import synthetic_examples, write_set

import rescore_corrected


def write_run(runs_dir, name, set_name, predictions):
    run = runs_dir / name
    run.mkdir(parents=True)
    (run / f"predictions_{set_name}.jsonl").write_text(
        "".join(json.dumps({"id": i, "prediction": p}) + "\n" for i, p in predictions.items()))


class RescoreCorrectedTest(unittest.TestCase):
    def test_corrected_labels_and_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            examples = synthetic_examples(30, seed=4)
            write_set(root, "synth_dev", examples)
            gold = {example["id"]: example["label"] for example in examples}
            flipped = [examples[0]["id"], examples[1]["id"]]
            with (root / "changes.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "agreed_label", "decision"])
                for i in flipped:
                    writer.writerow([i, ["metonymic", "literal"][gold[i]], "change"])
                writer.writerow([examples[2]["id"], ["metonymic", "literal"][gold[examples[2]["id"]]],
                                 "keep gold"])
            runs = root / "runs"
            # System A predicts the corrected labels on the changed mentions (two seeds); B always predicts gold.
            for seed in (1, 2):
                write_run(runs, f"encoder_A_seed{seed}", "synth_dev",
                          {i: (1 - label if i in flipped else label) for i, label in gold.items()})
            write_run(runs, "encoder_B_seed1", "synth_dev", gold)
            write_run(runs, "encoder_A_final_seed1", "synth_dev", {i: 0 for i in gold})  # trained again: kept apart
            write_run(runs, "encoder_C_seed1", "synth_dev", {examples[0]["id"]: 1})  # part of the set: left out
            out = root / "scores.csv"
            rescore_corrected.main(["--changes", str(root / "changes.csv"), "--sets", "synth_dev",
                                    "--runs-dir", str(runs), "--data-dir", directory,
                                    "--corrected-dir", str(root / "corrected"), "--output", str(out)])
            corrected = {e["id"]: e for e in map(json.loads, (root / "corrected" / "synth_dev.jsonl")
                                                  .read_text().splitlines())}
            self.assertEqual([corrected[i]["label"] for i in flipped], [1 - gold[i] for i in flipped])
            self.assertEqual(corrected[examples[2]["id"]]["label"], gold[examples[2]["id"]])  # 'keep gold'
            with out.open() as handle:
                rows = {row["system"]: row for row in csv.DictReader(handle)}
        self.assertEqual(set(rows), {"encoder_A", "encoder_B", "encoder_A_final"})
        self.assertEqual((rows["encoder_A"]["runs"], rows["encoder_A_final"]["runs"]), ("2", "1"))
        self.assertEqual(float(rows["encoder_A"]["macro_f1_corrected"]), 1.0)
        self.assertGreater(float(rows["encoder_A"]["change"]), 0)
        self.assertEqual(float(rows["encoder_B"]["macro_f1_original"]), 1.0)
        self.assertLess(float(rows["encoder_B"]["change"]), 0)
        self.assertEqual((rows["encoder_A"]["changed_right_before"], rows["encoder_A"]["changed_right_after"]),
                         ("0.0", "2.0"))
        self.assertEqual((rows["encoder_A"]["rank_original"], rows["encoder_A"]["rank_corrected"]), ("2", "1"))


if __name__ == "__main__":
    unittest.main()
