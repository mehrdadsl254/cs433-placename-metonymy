"""Tests for debatable_check.py on made-up data (no AI, no newspaper text)."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import synthetic_examples, write_set

import debatable_check


class DebatableCheckTest(unittest.TestCase):
    def test_export_is_blind_then_compare_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            examples = synthetic_examples(7, seed=3)
            write_set(root, "synth_dev", examples)
            out = root / "out" / "debatable"
            out.mkdir(parents=True)
            with (out / "descriptions.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "sheet_number", "group", "type", "reading", "note", "literal_reading",
                                 "metonymic_reading"])
                for number, example in enumerate(examples, 1):
                    writer.writerow([example["id"], number, "error", "gold doubtful", "met", "SECRET NOTE",
                                     "the place itself", "the state acting"])
            with mock.patch.object(debatable_check, "folder", lambda name="debatable": out):
                debatable_check.export("debatable", ["synth_dev"], 3, 64, seed=1, data_dir=root)
                sheet = (out / "debatable_for_chatgpt.md").read_text()
                self.assertEqual(sheet.count("----- PASTE FROM HERE -----"), 3)
                self.assertEqual(sheet.count("\nID: "), 7)
                self.assertIn("Two readings: literal = the place itself; metonymic = the state acting", sheet)
                self.assertNotIn("SECRET NOTE", sheet)  # our reading stays in the key
                self.assertNotIn("gold doubtful", sheet)
                with (out / "key.csv").open() as handle:
                    key = list(csv.DictReader(handle))
                self.assertEqual(sorted(int(row["number"]) for row in key), list(range(1, 8)))
                # The other AI: agrees on 1-4, ambiguous on 5, disagrees on 6, no answer on 7.
                gold = {int(row["number"]): int(row["gold"]) for row in key}
                lines = []
                for number in range(1, 7):
                    label = gold[number] if number <= 5 else 1 - gold[number]
                    ambiguous = "yes" if number == 5 else "no"
                    lines.append(f"{number} | {['literal', 'metonymic'][label]} | high | {ambiguous} | M1 | why")
                (out / "answers.txt").write_text("\n".join(lines))
                debatable_check.compare("debatable")
                result = (out / "second_opinion.md").read_text()
                for line in ("- agrees: 4", "- ambiguous: 1", "- disagrees: 1", "- no answer: 1"):
                    self.assertIn(line, result)

    def test_debate_is_blind_then_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            examples = synthetic_examples(4, seed=5)
            write_set(root, "synth_dev", examples)
            out = root / "out"
            out.mkdir()
            gold = {number: example["label"] for number, example in enumerate(examples, 1)}
            with (out / "key.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["number", "id", "language", "gold"])
                for number, example in enumerate(examples, 1):
                    writer.writerow([number, example["id"], "fr", example["label"]])
            names = ["literal", "metonymic"]
            # First round: the other AI says gold is wrong on every item.
            (out / "answers.txt").write_text("\n".join(
                f"{number} | {names[1 - gold[number]]} | high | no | L3 | first round reason {number}."
                for number in gold))
            # Our view: 1 and 2 both defensible, 3 the same change as the AI, 4 keeps gold.
            with (out / "debate.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["number", "label", "rule", "reason"])
                writer.writerow([1, "both", "L3 or M1", "our reason one"])
                writer.writerow([2, "both", "L3 or M1", "our reason two"])
                writer.writerow([3, names[1 - gold[3]], "L3", "our reason three"])
                writer.writerow([4, names[gold[4]], "M1", "our reason four"])
            with mock.patch.object(debatable_check, "folder", lambda name="debatable": out):
                debatable_check.debate("debatable", ["synth_dev"], 64, seed=2, data_dir=root)
                sheet = (out / "debate_for_chatgpt.md").read_text()
                self.assertEqual(sheet.count("\nID: "), 4)
                self.assertIn("both labels can be defended (L3 or M1): our reason one", sheet)
                self.assertNotIn("gold", sheet.lower())
                self.assertNotIn("first round reason 1.", sheet)  # no style cue from the AI's full stops
                with (out / "debate_key.csv").open() as handle:
                    order = {int(row["number"]): int(row["other_ai_is_reader"]) for row in csv.DictReader(handle)}
                for number, reader in order.items():
                    block = sheet.split(f"ID: {number}\n")[1].split("\n\n")[0]
                    self.assertIn(f"Reader {reader}: {names[1 - gold[number]]} (L3): first round reason {number}",
                                  block)
                # Second round: 1 ambiguous now, 2 still wrong, 3 still wrong, 4 no answer.
                (out / "debate_answers.txt").write_text("\n".join([
                    f"1 | {names[gold[1]]} | medium | yes | MIXED | why",
                    f"2 | {names[1 - gold[2]]} | high | no | L3 | why",
                    f"3 | {names[1 - gold[3]]} | high | no | L3 | why"]))
                debatable_check.debate_compare("debatable")
                result = (out / "debate_result.md").read_text()
                for line in ("- keep gold: 1", "- change: to people: 1", "- unresolved: to people: 1",
                             "- no answer: 1"):
                    self.assertIn(line, result)
                # Round 2 on item 2: it answers the other AI's round-1 reason, and the AI now calls it ambiguous.
                with (out / "debate2.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["number", "label", "rule", "reason"])
                    writer.writerow([2, "both", "MIXED", "our reply two"])
                debatable_check.debate("debatable", ["synth_dev"], 64, seed=2, data_dir=root, round_number=2)
                sheet = (out / "debate2_for_chatgpt.md").read_text()
                self.assertEqual(sheet.count("\nID: "), 1)
                self.assertIn(f"{names[1 - gold[2]]} (L3): why", sheet)
                self.assertIn("both labels can be defended (MIXED): our reply two", sheet)
                (out / "debate2_answers.txt").write_text(f"2 | {names[gold[2]]} | medium | yes | MIXED | fair")
                debatable_check.debate_compare("debatable", round_number=2)
                self.assertIn("- keep gold: 1", (out / "debate2_result.md").read_text())


if __name__ == "__main__":
    unittest.main()
