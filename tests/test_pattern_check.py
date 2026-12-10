"""Tests for pattern_check.py on a few made-up mentions."""
import csv
import tempfile
import unittest
from pathlib import Path

from helpers import write_set

import pattern_check


def mention(words, place, label, after=("cette", "semaine", ".")):
    tokens = list(words) + [place] + list(after)
    return {"id": f"m{len(words)}{place}{label}", "tokens": tokens, "start": len(words), "end": len(words) + 1,
            "label": label}


class PatternCheckTest(unittest.TestCase):
    def test_head_word_needs_only_linking_words_between(self):
        self.assertTrue(pattern_check.PATTERNS["situation"](mention(["la", "situation", "de", "la"], "Suisse", 0)))
        self.assertFalse(pattern_check.PATTERNS["situation"](mention(["la", "situation", "grave", "de"], "Suisse", 0)))
        self.assertTrue(pattern_check.PATTERNS["origin"](mention(["kommt", "aus"], "Bern", 0)))
        self.assertTrue(pattern_check.PATTERNS["heading"](mention([], "Prusse", 1, after=(".", "—", "La"))))

    def test_counts_by_label(self):
        examples = [mention(["la", "situation", "de"], "France", 0),
                    mention(["the", "x", "y", "situation", "en"], "Asie", 0),
                    mention(["l'", "indépendance", "de", "la"], "Suisse", 1),
                    mention(["il", "dit", "que"], "Berne", 1)]
        with tempfile.TemporaryDirectory() as directory:
            write_set(Path(directory), "synth_train", examples)
            rows = {row["pattern"]: row for row in pattern_check.count(["synth_train"], directory)}
            out = Path(directory) / "patterns.csv"
            pattern_check.main(["--sets", "synth_train", "--data-dir", directory, "--out", str(out)])
            with out.open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), len(pattern_check.PATTERNS))
        self.assertEqual((rows["situation"]["literal"], rows["situation"]["metonymic"]), (2, 0))
        self.assertEqual((rows["fate"]["literal"], rows["fate"]["metonymic"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
