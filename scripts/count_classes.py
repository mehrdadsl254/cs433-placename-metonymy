"""Count the classes in every downloaded data file (no training).

Run from the project2 folder: python3 scripts/count_classes.py
"""
import json
import re
from collections import Counter

from common import RAW, read_hipe, read_semeval, spans


def share(part, total):
    return f"{100 * part / total:.1f}%"


def count_benchmarks():
    """Benchmarks in the common JSON format: label 0 = literal, 1 = metonymic."""
    print("1. English benchmarks (JSON format of Li et al. 2020)")
    print(
        f"{'file':16s}{'rows':>7s}{'literal':>9s}{'metonymic':>11s}"
        f"{'share':>8s}{'names':>7s}{'words':>7s}"
    )
    for name in ["relocar", "semeval", "conll", "gwn"]:
        for split in ["train", "test"]:
            rows = json.loads((RAW / "twm" / f"{name}_{split}.json").read_text())
            labels = Counter(row["label"] for row in rows)
            names = {
                " ".join(row["sentence"][row["pos"][0] : row["pos"][1]]) for row in rows
            }
            words = sum(len(row["sentence"]) for row in rows) / len(rows)
            print(
                f"{name + '_' + split:16s}{len(rows):7d}{labels[0]:9d}{labels[1]:11d}"
                f"{share(labels[1], len(rows)):>8s}{len(names):7d}{words:7.1f}"
            )
    print()


def count_semeval():
    print("2. SemEval-2007 Task 8, locations (original XML with fine labels)")
    for split in ["train", "test"]:
        samples = read_semeval(RAW / "gritta" / f"SemEval.{split}.xml").values()
        readings = Counter(sample["reading"] for sample in samples)
        types = Counter(
            sample["metotype"] for sample in samples if sample["reading"] != "literal"
        )
        notes = Counter(sample["notes"] for sample in samples)
        print(f"{split}: {len(samples)} samples, readings {dict(readings)}")
        print(f"   non-literal types: {dict(types.most_common())}")
        print(f"   notes: {dict(notes.most_common(12))}")
    print()


def count_relocar():
    print("3. ReLocaR (original XML)")
    for split in ["Train", "Test"]:
        xml = (RAW / "gritta" / f"ReLocaR_{split}.xml").read_text(encoding="utf-8")
        readings = Counter(re.findall(r'<loc reading="(\w+)">', xml))
        print(f"{split}: {sum(readings.values())} samples, readings {dict(readings)}")
    print()


def compare_relabelled(examples=8):
    """SemEval.relabelled.xml: the SemEval test samples with a second label.

    Each sample keeps its SemEval reading and gets a <label> from the ReLocaR
    authors, so the same sentences are labelled under two definitions.
    """
    print("4. SemEval test set under two definitions (SemEval.relabelled.xml)")
    original = read_semeval(RAW / "gritta" / "SemEval.test.xml")
    relabelled = read_semeval(RAW / "gritta" / "SemEval.relabelled.xml")
    same = sum(
        key in original
        and original[key]["name"] == sample["name"]
        and original[key]["reading"] == sample["reading"]
        for key, sample in relabelled.items()
    )
    print(f"{len(relabelled)} samples, {same} identical to the test file apart from <label>")
    short = {"literal": "lit", "metonymic": "met", "mixed": "mix"}
    table = Counter(
        (short[sample["reading"]], sample["label"]) for sample in relabelled.values()
    )
    print("SemEval reading (rows) against new label (columns):")
    print(f"{'':10s}{'lit':>6s}{'met':>6s}{'mix':>6s}")
    for row in ["lit", "met", "mix"]:
        print(f"{row:10s}" + "".join(f"{table[row, column]:6d}" for column in ["lit", "met", "mix"]))
    changed = [
        sample
        for sample in relabelled.values()
        if short[sample["reading"]] != sample["label"]
    ]
    print(
        f"different label: {len(changed)} of {len(relabelled)} "
        f"({share(len(changed), len(relabelled))})"
    )
    flipped = [
        sample
        for sample in changed
        if sample["reading"] == "literal" and sample["label"] == "met"
    ]
    print(f"first {examples} samples that are literal in SemEval and metonymic in the new label:")
    for sample in flipped[:examples]:
        centre = sample["text"].find("[[")
        print(f"   ...{sample['text'][max(0, centre - 100) : centre + 120]}...")
    print()


HIPE_SPLITS = {"en": ["dev", "test"], "fr": ["train", "dev", "test"], "de": ["train", "dev", "test"]}


def count_hipe(examples=6):
    print("5. HIPE-2020 (historical newspapers); test files are only counted")
    for language, splits in HIPE_SPLITS.items():
        for split in splits:
            path = RAW / f"hipe2020_{language}" / f"HIPE-2022-v2.1-hipe2020-{split}-{language}.tsv"
            if path.exists():
                shown = examples if (language, split) == ("en", "dev") else 0
                count_hipe_file(read_hipe(path), f"{language} {split}", shown)
            else:
                print(f"{language} {split}: not downloaded")
    print()


def count_hipe_file(documents, name, examples):
    """Counts for one HIPE file; prints `examples` metonymic place names (dev only)."""
    literal_types = Counter()
    metonymic_types = Counter()
    crossing = Counter()  # (literal type under a metonymic mention, its type)
    places = 0
    metonymic_places = []  # (document, start, end, metonymic type)
    for document in documents:
        literal = [row[1] for row in document["rows"]]
        metonymic = [row[2] for row in document["rows"]]
        for start, end, kind in spans(literal):
            literal_types[kind] += 1
            if kind == "loc":
                places += 1
                inside = {tag[2:] for tag in metonymic[start:end] if tag != "O"}
                if inside:
                    metonymic_places.append((document, start, end, "/".join(inside)))
        for start, end, kind in spans(metonymic):
            metonymic_types[kind] += 1
            below = {tag[2:] for tag in literal[start:end] if tag != "O"} or {"none"}
            crossing["/".join(sorted(below)), kind] += 1
    years = sorted(document["date"][:4] for document in documents)
    tokens = sum(len(document["rows"]) for document in documents)
    print(f"{name}: {len(documents)} documents, {tokens} tokens, years {years[0]} to {years[-1]}")
    print(f"   literal mentions: {dict(literal_types.most_common())}")
    print(f"   metonymic mentions: {dict(metonymic_types.most_common())}")
    print(f"   literal type under each metonymic mention: {dict(crossing.most_common())}")
    print(
        f"   place names: {places}, of which metonymic: {len(metonymic_places)} "
        f"({share(len(metonymic_places), places)})"
    )
    if examples:  # examples only from a dev file; test files stay unread
        print(f"   first {examples} metonymic place names in {name}:")
        for document, start, end, kind in metonymic_places[:examples]:
            words = [row[0] for row in document["rows"]]
            left = " ".join(words[max(0, start - 14) : start])
            right = " ".join(words[end : end + 14])
            place = " ".join(words[start:end])
            print(f"   {document['date'][:4]} ({kind}): {left} [[{place}]] {right}")


if __name__ == "__main__":
    count_benchmarks()
    count_semeval()
    count_relocar()
    compare_relabelled()
    count_hipe()
