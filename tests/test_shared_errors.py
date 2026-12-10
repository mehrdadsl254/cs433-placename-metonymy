"""Tests for the dev error analysis (scripts/shared_errors.py), on made-up mentions and predictions.
Run from the project2 folder: python -m unittest discover -s tests -v
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import helpers  # noqa: F401  (puts scripts/ on the path)
import shared_errors as ea


def mention(number, text, label, label_class=None, split="dev"):
    """A mention from text with the place between [[ and ]], e.g. "le ministre de [[ France ]] a parlé"."""
    tokens = text.split()
    start, close = tokens.index("[["), tokens.index("]]")
    tokens = tokens[:start] + tokens[start + 1:close] + tokens[close + 1:]
    return {"id": f"{split}{number}", "tokens": tokens, "space_after": [True] * len(tokens), "start": start,
            "end": close - 1, "label": label, "label_class": label_class or ("metonymic-org" if label else "literal")}


DEV = [
    ("la [[ France ]] a décidé hier", 1),
    ("le ministre de [[ France ]] a parlé", 0),
    ("[[ Paris ]] , 29 . sept . ( AFP ) Le", 0),
    ("le train part de [[ Berne ]] à 8 h .", 1, "metonymic-loc"),
    ("il habite à [[ Lausanne ]] depuis", 0),
    ("la [[ Suisse ]] a signé le traité", 1),
    ("à [[ Genève ]] il pleut", 0),
    ("le [[ Japon ]] a voté contre", 1),
    ("en [[ Italie ]] le soleil", 0),
    ("l ' [[ Autriche ]] refuse", 1),
    ("près de [[ Bâle ]] un pont", 0),
    ("à [[ Vienne ]] la neige", 0),
]
TRAIN = [("le ministre de [[ Suède ]] arrive", 0)] * 3 + [("le train de [[ Thoune ]] à 9 h arrive", 0)] * 3 \
    + [("la [[ Prusse ]] a décidé", 1)] * 2 + [("à [[ Sion ]] il neige", 0)] * 2
# Majority votes: family A wrong on dev1, dev2, dev3; family B wrong on dev2, dev3, dev5; every run wrong on dev3.
WRONG = {"a": [{"dev1", "dev2", "dev3"}, {"dev1", "dev2", "dev3"}, {"dev3"}],
         "b": [{"dev2", "dev3", "dev5"}, {"dev3"}, {"dev2", "dev3", "dev5"}]}
FAMILIES = {"a": "encoder_a_hipe_fr_train_seed{}", "b": "llm_b_lora_hipe_fr_train_seed{}"}


class ErrorAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.data, self.runs, self.notes, self.output = root / "data", root / "runs", root / "notes", root / "analysis"
        self.data.mkdir()
        self.dev = [mention(k, *row) for k, row in enumerate(DEV)]
        for name, rows in (("hipe_fr_dev", self.dev), ("hipe_fr_train", [mention(k, *row, split="train") for k, row in enumerate(TRAIN)])):
            (self.data / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        for name, family in FAMILIES.items():
            for seed, wrong in zip((1, 2, 3), WRONG[name]):
                run = self.runs / family.format(seed)
                run.mkdir(parents=True)
                rows = [{"id": m["id"], "label": m["label"], "prediction": 1 - m["label"] if m["id"] in wrong else m["label"]}
                        for m in self.dev]
                (run / "predictions_hipe_fr_dev.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def tearDown(self):
        self.directory.cleanup()

    def args(self, *extra):
        return ea.parse_args([*extra, "--sets", "hipe_fr_dev", "--seeds", "1", "2", "3", "--family-a", FAMILIES["a"],
                              "--family-b", FAMILIES["b"], "--runs-dir", str(self.runs), "--data-dir", str(self.data),
                              "--notes-dir", str(self.notes), "--output-dir", str(self.output)])

    def test_patterns(self):
        fr = mention(0, "le gouvernement actuel de la [[ Grande - Russie ]] n' est", 1)
        self.assertEqual(ea.office_before(fr["tokens"], fr["start"], "fr"), "government")
        self.assertEqual(ea.office_before("le roi de France".split(), 3, "fr"), "royalty")
        self.assertIsNone(ea.office_before("il habite à Paris".split(), 3, "fr"))
        self.assertEqual(ea.office_before("Die Verteidigungsminister Großbritanniens".split(), 2, "de"), "government")
        self.assertEqual(ea.office_before("Die Regierung von Nicaragua".split(), 3, "de"), "government")
        self.assertIsNone(ea.office_before("der Krieg mit Oesterreich".split(), 3, "de"))
        self.assertTrue(ea.dateline_after("Paris , 29 . Sept . ( AP ) .".split(), 1))
        self.assertTrue(ea.dateline_after("WALL STREET ( AFP ) .".split(), 2))
        self.assertFalse(ea.dateline_after("Paris a décidé".split(), 1))
        self.assertTrue(ea.timetable_near("ab Zürich 8 Uhr 20 vorm .".split(), 1, 2))
        self.assertTrue(ea.trade_near("der Export nach Belgien".split(), 3, 4, "de"))
        self.assertFalse(ea.trade_near("verhandelt mit Belgien".split(), 2, 3, "de"))

    def test_overlap(self):
        summary, details = ea.overlap(self.args("overlap"))
        info = summary["sets"]["hipe_fr_dev"]
        self.assertEqual(details["hipe_fr_dev"]["shared"], {"dev2", "dev3"})
        self.assertEqual((info["shared_missed_metonymic"], info["shared_false_alarms"]), (1, 1))
        self.assertEqual(info["family_a"]["right_by_class"]["metonymic-loc"], [0, 1])
        self.assertEqual(info["wrong_in_every_run"], 1)
        self.assertEqual(len(info["fine_tuned_runs"]), 6)
        with self.assertRaises(SystemExit):
            ea.parse_args(["overlap", "--sets", "hipe_fr_test"])

    def test_sheet_is_blind_and_every_mention_gets_a_type(self):
        exclude = Path(self.directory.name) / "read_before.txt"
        exclude.write_text("dev2\n")
        ea.sheet(self.args("sheet", "--exclude", str(exclude), "--controls", "2", "--check", "2"))
        sheet = (self.notes / "sheet.md").read_text()
        self.assertEqual(sheet.count("\n## "), 3)  # 1 shared error + 2 controls
        self.assertNotIn("family", sheet)
        self.assertNotIn("prediction", sheet)
        self.assertEqual((self.notes / "check_sheet.md").read_text().count("\n## "), 2)
        self.assertNotIn("gold", (self.notes / "check_sheet.md").read_text())
        with self.assertRaises(SystemExit):  # never overwrites judgments
            ea.sheet(self.args("sheet", "--exclude", str(exclude)))
        for name, reading in (("judgments.csv", "met"), ("judgments_read_before.csv", "lit")):
            path = self.notes / name
            rows = list(csv.DictReader(path.read_text().splitlines()))
            for row in rows:
                row.update(judgeable="y", pattern_ok="y", reading=reading)
            ea.write_csv(path, ea.JUDGMENT_COLUMNS, rows, force=True)
        ea.score(self.args("score"))
        typed = {row["id"]: row for row in csv.DictReader((self.notes / "typed.csv").read_text().splitlines())}
        self.assertEqual(len(typed), 4)
        self.assertEqual(typed["dev3"]["type"], "pattern inconsistent")  # train: timetable 3 of 3 literal
        self.assertEqual(typed["dev2"]["type"], "pattern rare")  # no dateline in train
        self.assertEqual(typed["dev2"]["group"], "error, read before")
        self.assertEqual({row["type"] for row in typed.values() if row["group"] == "control"}, {"clear"})


if __name__ == "__main__":
    unittest.main()
