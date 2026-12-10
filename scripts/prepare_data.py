"""Convert all downloaded data into one format: data/processed/<dataset>_<split>.jsonl

Run from the project2 folder (after scripts/download_data.py):
    python3 scripts/prepare_data.py

One line per place-name mention, with these fields:
    id       unique id, e.g. "relocar_train_17"
    dataset  relocar, semeval, conll, hipe_en, hipe_fr or hipe_de
    split    train, test or dev
    tokens   the words of the sentence (split at spaces)
    start    index of the first word of the place name
    end      index after the last word of the place name
    label    1 = metonymic, 0 = literal ("mixed" counts as metonymic, as in
             Gritta et al. 2017 and Li et al. 2020)
    group    mentions with the same group come from the same sentence or
             article; the bootstrap resamples them together
    subset   English benchmark training files only: "fit" (80%) or "val"
             (20%), the fixed validation split used by every model for its
             choices. HIPE has a dev split for that instead.
Extra fields:
    semeval: sample (SemEval id), reading, metotype, notes (original fine labels)
    semeval test: label_relocar, the second label that the ReLocaR authors
             gave the same sentences (SemEval.relabelled.xml)
    hipe_*:  id = "hipe2020-v2.1:<language>:<document>:<start>-<end>" (the
             original token boundaries in the document); tokens = a window of
             up to 128 HIPE tokens on each side (never crossing the document);
             space_after (False when the newspaper has no space after the
             token); sentence_start/sentence_end (the target's sentence in the
             window, for a sentence-context experiment); label_class (literal,
             metonymic-org, metonymic-loc, ...); partial (a Partial flag on the
             target); note (a reviewed annotation decision); document, date,
             language, doc_start, doc_end

GeoWebNews is left out: its positive class also contains adjectives such as
"Russian", which is a different task.

conll_train_clean is conll_train without the metonymic mentions whose target
is probably not a place (label audit of 29 Nov 2026): about 15% of CoNLL's
metonymic targets are people or organisations from the CoNLL-2003 entity tags
("Supple said", "Japan NTT says"). A metonymic mention is kept only if its
name is also a literal target in an English training file (CONLL_CLEAN_FROM).
The dropped mentions are listed in manifests/conll_train_clean_dropped.tsv.
"""
import html
import json
import random
import re

from common import RAW, read_hipe, read_semeval, save_examples, spans, target_name

VALIDATION_SHARE = 0.2
SEED = 42
# English training files whose literal targets count as known place names (never test files).
CONLL_CLEAN_FROM = ["conll_train", "relocar_train", "semeval_train"]

# Entities of the SemEval (BNC) files that the html module does not know.
BNC_ENTITIES = {"&bquo;": '"', "&equo;": '"', "&rehy;": "-", "&mgr;": "μ"}


def read_benchmark(name, split):
    """ReLocaR or CoNLL from the JSON files of Li et al. 2020."""
    rows = json.loads((RAW / "twm" / f"{name}_{split}.json").read_text())
    return [
        {
            "id": f"{name}_{split}_{number}",
            "dataset": name,
            "split": split,
            "tokens": row["sentence"],
            "start": row["pos"][0],
            "end": row["pos"][1],
            "label": row["label"],
            "group": " ".join(row["sentence"]),  # same sentence, same group
        }
        for number, row in enumerate(rows)
    ]


def clean_bnc(text):
    for entity, character in BNC_ENTITIES.items():
        text = text.replace(entity, character)
    return html.unescape(text)


def read_semeval_examples(split):
    """SemEval from the original XML: the line (sentence) with the place name.

    The XML keeps the fine labels and, for the test set, lets us add the
    second label from SemEval.relabelled.xml.
    """
    xml = (RAW / "gritta" / f"SemEval.{split}.xml").read_text(encoding="iso-8859-1")
    fine = read_semeval(RAW / "gritta" / f"SemEval.{split}.xml")
    second = {}
    if split == "test":
        for key, sample in read_semeval(RAW / "gritta" / "SemEval.relabelled.xml").items():
            second[key] = 0 if sample["label"] == "lit" else 1

    examples = []
    for key, paragraph in re.findall(
        r'<sample id="([^"]+)"[^>]*>.*?<par>(.*?)</par>', xml, re.S
    ):
        line = next(line for line in paragraph.split("\n") if "<annot>" in line)
        before, name, after = re.match(
            r"(.*?)<annot><location[^>]*>(.*?)</location></annot>(.*)", line
        ).groups()
        before, name, after = (clean_bnc(part).split() for part in (before, name, after))
        reading = fine[key]["reading"]
        example = {
            "id": f"semeval_{split}_{len(examples)}",
            "dataset": "semeval",
            "split": split,
            "tokens": before + name + after,
            "start": len(before),
            "end": len(before) + len(name),
            "label": 0 if reading == "literal" else 1,
            "group": key,
            "sample": key,
            "reading": reading,
            "metotype": fine[key]["metotype"],
            "notes": fine[key]["notes"],
        }
        if split == "test":
            example["label_relocar"] = second[key]
        examples.append(example)
    return examples


HIPE_SPLITS = {"en": ["dev", "test"], "fr": ["train", "dev", "test"], "de": ["train", "dev", "test"]}
HIPE_VERSION = "hipe2020-v2.1"  # HIPE-2022 data, v2.1 (test: v2.1-test-all-unmasked)
HIPE_WINDOW = 128  # source tokens kept on each side; models use fewer (default 64)

# Mentions left out of the binary task, with the reason (project decisions,
# also written to manifests/hipe_exclusions.tsv). Empty: see REVIEWED below.
EXCLUDED = {}

# Mentions whose source annotation needed a reviewed decision (kept).
REVIEWED = {
    "fr:GDL-1948-04-15-a-i0035": "malformed IOB2: 'France' B-loc followed by 'moderne' I-org; "
    "the span is repaired to 'France' (I-org -> B-org); its aligned NE-COARSE-METO is O, so literal",
    "de:luxwort-1938-05-20-a-i0023": "malformed IOB2: 'Frankreichs' B-loc followed by I-pers tokens; "
    "the span is repaired to 'Frankreichs' (I-pers -> B-pers); its aligned NE-COARSE-METO is B-pers, so metonymic",
}


def repair_iob2(tags):
    """Make a tag column well-formed IOB2, as the lab's NER pipeline does.

    An I-x that follows O, or follows a mention of another type, starts a new
    mention: it becomes B-x. In HIPE-2020 this happens twice next to a place
    name, both in training documents (see REVIEWED).
    """
    repaired, previous = [], "O"
    for tag in tags:
        if tag.startswith("I-") and (previous == "O" or previous[2:] != tag[2:]):
            tag = "B-" + tag[2:]
        repaired.append(tag)
        previous = tag
    return repaired


def select_mentions(literal, metonymic):
    """The targets of the task in one document, from the two HIPE tag columns.

    Every complete B-loc/I-loc span of the (repaired) literal column is a
    target. Its label comes from the aligned NE-COARSE-METO annotation: O on
    every token = literal; an entity span with exactly the same boundaries =
    metonymic, with that span's type (metonymic-org, metonymic-loc, ...).
    A "_" or a span that only partly overlaps the target stops with an error,
    as the lab's experiment guide asks. This is the only place that decides
    what a target is. Returns (start, end, label, label_class) per target.
    """
    meto_spans = {(start, end): kind for start, end, kind in spans(repair_iob2(metonymic))}
    mentions = []
    for start, end, kind in spans(literal):
        if kind != "loc":
            continue
        tags = metonymic[start:end]
        if any(tag == "_" for tag in tags):
            raise ValueError(f"tokens {start}-{end}: NE-COARSE-METO is '_' (no annotation)")
        if all(tag == "O" for tag in tags):
            mentions.append((start, end, 0, "literal"))
        elif (start, end) in meto_spans:
            mentions.append((start, end, 1, f"metonymic-{meto_spans[start, end]}"))
        else:
            raise ValueError(f"tokens {start}-{end}: metonymy annotation does not align with the place name")
    return mentions


def join_line_breaks(rows, literal=None):
    """Words of a HIPE document, with words broken at a line end joined again.

    NOT used for the prepared data: the lab's guide asks for HIPE's own tokens
    and spacing, so that all groups see identical text. Kept for a possible
    text-normalisation experiment. German issues mark a word broken over two
    lines with a token "¬" (EndOfLine): "fol", "¬", "gendes" -> "folgendes".
    Returns the words, space_after flags, sentence numbers, and for every row
    the index of its word. A sentence ends at EndOfSentence, except inside a
    mention (next literal tag is I-).
    """
    words, space_after, sentence, word_of_row = [], [], [], []
    number = 0
    joining = False
    for index, row in enumerate(rows):
        token, misc = row[0], row[9]
        if token == "¬" and "EndOfLine" in misc and words:
            joining = True
            word_of_row.append(len(words) - 1)
            continue
        if joining:
            words[-1] += token
            space_after[-1] = "NoSpaceAfter" not in misc
            joining = False
        else:
            words.append(token)
            space_after.append("NoSpaceAfter" not in misc)
            sentence.append(number)
        word_of_row.append(len(words) - 1)
        inside_mention = literal is not None and index + 1 < len(rows) and literal[index + 1].startswith("I-")
        if "EndOfSentence" in misc and not inside_mention:
            number += 1
    return words, space_after, sentence, word_of_row


def sentence_numbers(rows, literal):
    """Sentence number of every token. EndOfSentence ends a sentence, except
    inside a mention (next literal tag is I-): HIPE also puts it on
    abbreviation periods such as "Hr ."."""
    numbers, number = [], 0
    for index, row in enumerate(rows):
        numbers.append(number)
        inside_mention = index + 1 < len(rows) and literal[index + 1].startswith("I-")
        if "EndOfSentence" in row[9] and not inside_mention:
            number += 1
    return numbers


def read_hipe_examples(language, split, path=None):
    """Every target place name in one HIPE file, with a window of context.

    Context: up to HIPE_WINDOW source tokens on each side, never crossing the
    document boundary (models use fewer; the shared baseline uses 64). The
    window keeps HIPE's own tokens and spacing (NoSpaceAfter). The id refers
    to the mention by dataset version, language, document ID and original
    token boundaries, as the lab's guide asks; it does not depend on the
    context size or the tokenizer.
    """
    path = path or RAW / f"hipe2020_{language}" / f"HIPE-2022-v2.1-hipe2020-{split}-{language}.tsv"
    examples = []
    for document in read_hipe(path):
        rows = document["rows"]
        raw_literal = [row[1] for row in rows]
        literal = repair_iob2(raw_literal)
        sentence = sentence_numbers(rows, literal)
        try:
            mentions = select_mentions(literal, [row[2] for row in rows])
        except ValueError as error:
            raise ValueError(f"{path.name}, document {document['id']}: {error}") from None
        for start, end, label, label_class in mentions:
            reference = f"{language}:{document['id']}"
            mention_id = f"{HIPE_VERSION}:{language}:{document['id']}:{start}-{end}"
            if mention_id in EXCLUDED:
                continue
            first, last = max(0, start - HIPE_WINDOW), min(len(rows), end + HIPE_WINDOW)
            repaired_next = end < len(rows) and raw_literal[end] != literal[end]
            in_sentence = [i for i in range(first, last) if sentence[start] <= sentence[i] <= sentence[end - 1]]
            examples.append(
                {
                    "id": mention_id,
                    "dataset": f"hipe_{language}",
                    "split": split,
                    "language": language,
                    "document": document["id"],
                    "date": document["date"],
                    "doc_start": start,
                    "doc_end": end,
                    "tokens": [row[0] for row in rows[first:last]],
                    "space_after": ["NoSpaceAfter" not in row[9] for row in rows[first:last]],
                    "start": start - first,
                    "end": end - first,
                    "sentence_start": in_sentence[0] - first,
                    "sentence_end": in_sentence[-1] + 1 - first,
                    "label": label,
                    "label_class": label_class,
                    "partial": any("Partial" in row[9] for row in rows[start:end]),
                    "note": REVIEWED.get(reference, "") if repaired_next else "",
                    "group": document["id"],
                }
            )
    return examples


def write_hipe_manifest(datasets):
    """manifests/hipe_targets.tsv: every target with its split and label (no text)."""
    folder = RAW.parent.parent / "manifests"
    folder.mkdir(exist_ok=True)
    columns = ["id", "split", "language", "document", "doc_start", "doc_end", "label", "label_class", "partial", "note"]
    with (folder / "hipe_targets.tsv").open("w", encoding="utf-8") as file:
        file.write("\t".join(columns) + "\n")
        for name, examples in datasets.items():
            if name.startswith("hipe_"):
                for example in examples:
                    file.write("\t".join(str(example[column]) for column in columns) + "\n")
    with (folder / "hipe_exclusions.tsv").open("w", encoding="utf-8") as file:
        file.write("id\treason\n")
        for mention_id, reason in EXCLUDED.items():
            file.write(f"{mention_id}\t{reason}\n")


def clean_conll(conll_train, training_sets):
    """Split conll_train into the kept mentions and the dropped ones.

    Literal mentions are always kept. A metonymic mention is kept only if its
    name (lower case) is a literal target somewhere in training_sets.
    """
    places = {target_name(e).lower() for examples in training_sets for e in examples if e["label"] == 0}
    kept, dropped = [], []
    for example in conll_train:
        known = example["label"] == 0 or target_name(example).lower() in places
        (kept if known else dropped).append(example)
    return kept, dropped


def write_conll_manifest(dropped):
    """manifests/conll_train_clean_dropped.tsv: the mentions left out of conll_train_clean (names only)."""
    folder = RAW.parent.parent / "manifests"
    folder.mkdir(exist_ok=True)
    with (folder / "conll_train_clean_dropped.tsv").open("w", encoding="utf-8") as file:
        file.write("id\ttarget\treason\n")
        for example in dropped:
            file.write(f"{example['id']}\t{target_name(example)}\tmetonymic, and the name is never a literal place "
                       "in an English training file\n")


def add_validation_split(examples):
    """Mark about 20% of the training groups as "val", the rest as "fit".

    Whole groups go to one side, so a sentence never appears in both.
    """
    groups = sorted({example["group"] for example in examples})
    random.Random(SEED).shuffle(groups)
    validation = set()
    size = 0
    sizes = {}
    for example in examples:
        sizes[example["group"]] = sizes.get(example["group"], 0) + 1
    for group in groups:
        if size >= VALIDATION_SHARE * len(examples):
            break
        validation.add(group)
        size += sizes[group]
    for example in examples:
        example["subset"] = "val" if example["group"] in validation else "fit"


def describe(name, examples):
    metonymic = sum(example["label"] for example in examples)
    line = f"{name:16s}{len(examples):6d} mentions, {metonymic:5d} metonymic ({100 * metonymic / len(examples):4.1f}%)"
    if "subset" in examples[0]:
        val = [example for example in examples if example["subset"] == "val"]
        val_metonymic = sum(example["label"] for example in val)
        line += f" | val {len(val)} ({val_metonymic} metonymic)"
    if "label_relocar" in examples[0]:
        second = sum(example["label_relocar"] for example in examples)
        changed = sum(example["label"] != example["label_relocar"] for example in examples)
        line += f" | ReLocaR-style label: {second} metonymic, {changed} changed"
    print(line)


def main():
    datasets = {}
    for name in ["relocar", "conll"]:
        for split in ["train", "test"]:
            datasets[f"{name}_{split}"] = read_benchmark(name, split)
    for split in ["train", "test"]:
        datasets[f"semeval_{split}"] = read_semeval_examples(split)
    for language, splits in HIPE_SPLITS.items():
        for split in splits:
            if (RAW / f"hipe2020_{language}").exists():
                datasets[f"hipe_{language}_{split}"] = read_hipe_examples(language, split)

    for name, examples in datasets.items():
        if name.endswith("_train") and not name.startswith("hipe_"):
            add_validation_split(examples)
        save_examples(examples, name)
        describe(name, examples)
    # After the loop, so the cleaned set keeps conll_train's fit/val subsets.
    clean, dropped = clean_conll(datasets["conll_train"], [datasets[name] for name in CONLL_CLEAN_FROM])
    save_examples(clean, "conll_train_clean")
    describe("conll_train_clean", clean)
    print(f"   ({len(dropped)} metonymic CoNLL mentions dropped, {len({target_name(e).lower() for e in dropped})} names)")
    write_hipe_manifest(datasets)
    write_conll_manifest(dropped)
    print("Saved manifests/hipe_targets.tsv, manifests/hipe_exclusions.tsv and manifests/conll_train_clean_dropped.tsv")


if __name__ == "__main__":
    main()
