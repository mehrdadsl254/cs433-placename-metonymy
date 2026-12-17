"""prepare_impresso.py on made-up rows (no real newspaper text)."""
import unittest

import helpers  # noqa: F401  (puts scripts/ on the path)
import prepare_impresso


def row(context, mention, label="metonymic"):
    start = context.index(mention)
    return {"id": "x1", "lang": "fr", "document_id": "DOC-1900-01-01-a-i0001", "date": "1900-01-01T00:00:00+00:00",
            "context": context, "mention": mention, "char_start": start, "char_end": start + len(mention),
            "label": label, "source": "random", "newspaper": "DOC"}


class ConvertTest(unittest.TestCase):
    def test_tokens_and_span(self):
        example = prepare_impresso.convert(row("Hier, l'Autriche a signé.", "Autriche"))
        self.assertEqual(example["tokens"], ["Hier", ",", "l", "'", "Autriche", "a", "signé", "."])
        self.assertEqual(example["tokens"][example["start"] : example["end"]], ["Autriche"])
        self.assertEqual(example["label"], 1)
        self.assertEqual(example["group"], "DOC-1900-01-01-a-i0001")
        self.assertEqual(example["date"], "1900-01-01")
        self.assertEqual(example["space_after"][:2], [False, True])

    def test_multiword_name(self):
        example = prepare_impresso.convert(row("Il vit à New York depuis.", "New York", label="literal"))
        self.assertEqual(example["tokens"][example["start"] : example["end"]], ["New", "York"])
        self.assertEqual(example["label"], 0)

    def test_bad_offsets_stop(self):
        bad = row("Paris a voté.", "Paris")
        bad["char_end"] = 3
        with self.assertRaises(ValueError):
            prepare_impresso.convert(bad)


if __name__ == "__main__":
    unittest.main()
