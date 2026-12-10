"""How the HIPE training data labels the kinds of mention behind the debated dev labels (see LABEL_CHECK.md).

Each pattern finds training mentions by the words just before (or after) the place name, for example a head
word such as "situation" or "Zukunft" followed only by linking words ("de la", "der"). The counts show whether
the annotators label that kind one way or both ways: a debated change is kept only when the training labels
agree with it. Patterns are rough, so read the examples (--show) before trusting a count.

    python scripts/pattern_check.py                 # counts -> notes/label_patterns.csv
    python scripts/pattern_check.py --show fate     # also print the matching training mentions
"""
import argparse
import csv
import re
from collections import Counter

import common
from common import load_examples

LINK = {"de", "d'", "du", "la", "le", "les", "des", "l'", "der", "die", "das", "den", "dem", "von", "vom", "für",
        "über", "in", "im", "en", "sur", "dans", "à", "au", "aux", "zu", "zum", "nach", "um", "gegen", "contre", "pour",
        "et", "und", "politique", "politische", "politischen", "wirtschaftliche", "ganz", "tout", "toute",
        "entière", "ganzen", "future", "künftige", "künftigen", "nouvelle", "neue", "neuen"}
WITH = LINK | {"avec", "mit"}
NEWS_AGENCIES = {"afp", "ats", "reuter", "reuters", "ap", "upi", "dpa", "sda"}


def before(example, size=4):
    return [word.lower() for word in example["tokens"][max(0, example["start"] - size):example["start"]]]


def after(example, size=3):
    return [word.lower() for word in example["tokens"][example["end"]:example["end"] + size]]


def head_before(example, heads, size=4, links=LINK):
    """True when a head word comes within `size` tokens before the mention, with only linking words between."""
    for word in reversed(before(example, size)):
        if any(re.fullmatch(head, word) for head in heads):
            return True
        if word not in links:
            return False
    return False


def heads(*words):
    return lambda example: head_before(example, words)


PATTERNS = {
    "situation": heads(r"lage", r"situation", r"crise", r"krise", r"régime", r"zustände?", r"constitution",
                       r"verfassung", r"occupation", r"besetzung"),
    "fate": heads(r"indépendance", r"unabhängigkeit", r"avenir", r"zukunft", r"sort", r"schicksal", r"partage",
                  r"teilung", r"friedensordnung", r"questions?", r"fragen?", r"conférence", r"konferenz",
                  r"négociations?", r"verhandlungen", r"streit", r"conflit", r"neutralité", r"neutralität"),
    "economy": heads(r"wirtschaft", r"volkswirtschaft", r"économie", r"finances", r"finanzen", r"budget"),
    "history": heads(r"geschichte", r"histoire", r"traditionen?", r"traditions?", r"vergangenheit", r"passé"),
    "origin": lambda example: before(example, 1) == ["aus"] or head_before(
        example, [r"venant", r"provenant", r"provenance", r"arrivée?s?", r"kommt", r"kommen"], 3),
    "link": heads(r"communications?", r"verbindungen?", r"verkehr", r"route", r"chemin", r"stra(ss|ß)e"),
    "relations": lambda example: head_before(example, [r"beziehungen", r"relations", r"rapports", r"liaisons?"], 4,
                                             WITH),
    "attack": heads(r"attaque", r"attaquer", r"angriff", r"bombardement", r"siège", r"prise", r"assaut",
                    r"belagerung"),
    "heading": lambda example: (after(example, 1) == ["."] and any(w in ("—", "-", "–") for w in after(example)[1:]))
    or (example["start"] == 0 and after(example, 1) == ["."]),
    "dateline": lambda example: after(example, 1) == ["("] and bool(NEWS_AGENCIES & set(after(example))),
    "name of a church or currency": lambda example: any(
        re.fullmatch(r"(église|eglise|kirche|rixd\.?|rixdales?|riksdaler|florins?|gulden)", word)
        for word in before(example, 5)),
}


def context(example, size=8):
    tokens = example["tokens"]
    name = " ".join(tokens[example["start"]:example["end"]])
    return " ".join(tokens[max(0, example["start"] - size):example["start"]] + [f"[{name}]"]
                    + tokens[example["end"]:example["end"] + 5])


def count(sets, data_dir=None, show=()):
    rows = []
    for name in sets:
        examples = load_examples(name, data_dir)
        for pattern, test in PATTERNS.items():
            hits = [example for example in examples if test(example)]
            labels = Counter(example["label"] for example in hits)
            rows.append({"set": name, "pattern": pattern, "mentions": len(hits), "literal": labels[0],
                         "metonymic": labels[1]})
            if pattern in show:
                for example in hits:
                    print(f"  {name} {pattern} {example['label']} {context(example)}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="+", default=["hipe_fr_train", "hipe_de_train"])
    parser.add_argument("--show", nargs="*", default=[], help="patterns whose training mentions to print")
    parser.add_argument("--out", default=str(common.ROOT / "notes" / "label_patterns.csv"))
    parser.add_argument("--data-dir", help="default: data/processed")
    args = parser.parse_args(argv)
    rows = count(args.sets, args.data_dir, args.show)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['set']:<15} {row['pattern']:<30} {row['mentions']:>4}  literal {row['literal']:>3}  "
              f"metonymic {row['metonymic']:>3}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
