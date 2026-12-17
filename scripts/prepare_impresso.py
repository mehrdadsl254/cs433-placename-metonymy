"""Convert the new test set built by Group 3 (Impresso newspapers, annotated by the students of the three
groups) into our data format, so every system can predict it with --final-test.

Input: the folder the lab shares on its drive ("processed"), with <language>/impresso_test.jsonl.
Each row holds a passage ("context"), the place name's character offsets in it and a label.
Output: data/processed/impresso_<language>_test.jsonl, one mention per line, as for HIPE.

This set is for the final evaluation only: never for training, examples in prompts or any choice.
It stays out of GitHub (data/ is in .gitignore), as the lab's guide asks.

Run from the project2 folder (CPU, seconds):
    python scripts/prepare_impresso.py --source data/new_annotations/raw/processed
"""
import argparse
import json
import re
from pathlib import Path

import common

WORD = re.compile(r"\w+|[^\w\s]")  # a word, or one punctuation sign
LABELS = {"literal": 0, "metonymic": 1}


def tokenize(text):
    """Words and punctuation with their character offsets, and whether a space follows each."""
    matches = list(WORD.finditer(text))
    tokens = [match.group() for match in matches]
    offsets = [(match.start(), match.end()) for match in matches]
    space_after = [end < len(text) and text[end].isspace() for _, end in offsets]
    return tokens, offsets, space_after


def convert(row):
    """One row of the lab's file as one example of ours; stops if the name does not fall on token edges."""
    if row["context"][row["char_start"] : row["char_end"]] != row["mention"]:
        raise ValueError(f"{row['id']}: the offsets do not point at the mention")
    tokens, offsets, space_after = tokenize(row["context"])
    starts = [start for start, _ in offsets]
    ends = [end for _, end in offsets]
    if row["char_start"] not in starts or row["char_end"] not in ends:
        raise ValueError(f"{row['id']}: the mention does not start and end on token edges")
    start = starts.index(row["char_start"])
    end = ends.index(row["char_end"]) + 1
    return {
        "id": row["id"],
        "dataset": "impresso",
        "split": "test",
        "language": row["lang"],
        "document": row["document_id"],
        "date": row["date"][:10],
        "doc_start": start,
        "doc_end": end,
        "tokens": tokens,
        "space_after": space_after,
        "start": start,
        "end": end,
        "sentence_start": 0,  # the passage counts as one sentence
        "sentence_end": len(tokens),
        "label": LABELS[row["label"]],
        "label_class": row["label"],
        "partial": False,
        "note": "",
        "group": row["document_id"],  # the paired bootstrap draws whole documents
        "source": row.get("source", ""),  # "similar" (retrieved like HIPE metonymy) or "random"
        "newspaper": row.get("newspaper", ""),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="the lab's 'processed' folder")
    parser.add_argument("--languages", nargs="+", default=["fr", "de", "en"])
    parser.add_argument("--output-dir", default=str(common.PROCESSED))
    args = parser.parse_args(argv)
    for language in args.languages:
        path = Path(args.source) / language / "impresso_test.jsonl"
        rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        examples = [convert(row) for row in rows]
        output = Path(args.output_dir) / f"impresso_{language}_test.jsonl"
        output.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples), encoding="utf-8")
        metonymic = sum(e["label"] for e in examples)
        documents = len({e["group"] for e in examples})
        print(f"{output.name}: {len(examples)} mentions ({metonymic} metonymic) in {documents} documents")


if __name__ == "__main__":
    main()
