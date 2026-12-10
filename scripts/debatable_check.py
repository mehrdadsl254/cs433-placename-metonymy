"""Second opinion from another AI on the debatable dev labels (see LABEL_CHECK.md).

The debatable mentions are those of the shared-error reading whose label was
not clear: both labels defensible, a clash with the training labels, a doubtful
gold label, or a rare kind of mention. A file with one row per mention and two
neutral readings (literal_reading, metonymic_reading) is written by hand into
logs/label_check/debatable_dev/descriptions.csv (newspaper names: out of Git).

1. export: one Markdown file with the checking rules and every mention (passage,
   marked name, the two readings), in parts to paste into the other AI. It holds
   no gold label, no reading verdict and no system prediction; those go to
   key.csv in the same folder.
       python scripts/debatable_check.py export
   Paste each part, save all answer lines in answers.txt in that folder.
2. compare: joins the answers with the key and writes second_opinion.md, one
   line per mention (gold, the other AI's answer, our reading), for the two
   people who decide.
       python scripts/debatable_check.py compare
3. debate: for the mentions where the other AI and our reading disagree, our
   view is written by hand into debate.csv (number, label: literal, metonymic or
   both, rule, reason). One Markdown file shows both views as Reader 1 and
   Reader 2 in random order, with no gold label, and asks the other AI again.
       python scripts/debatable_check.py debate
   Paste it into a new chat, save the answer lines in debate_answers.txt.
4. debate-compare: a label goes to the two people only when it may change:
   both views now say gold is wrong (same label), or they still disagree.
   When both keep gold or call it ambiguous, gold stays and nobody checks it.
       python scripts/debatable_check.py debate-compare
   After reading its reasons, our changed view goes in the 'after' column of
   debate.csv (why: 'after_reason'). Items still disputed get another round:
   our reply in debate2.csv, against the other AI's last answers.
       python scripts/debatable_check.py debate --round 2   (then debate-compare --round 2)
"""
import argparse
import csv
import random
import sys
from collections import Counter

import common
from common import load_examples
from label_check import PROMPT_FILE, parse_answers
from passages import TARGET, passage

NOTE = ("Each item also gives two possible readings of the marked name. Both are offered on purpose and neither is "
        "the answer: they only show what the question is. Decide with the rules.")
DEBATE_NOTE = ("Two readers have already judged each item below, and they do not agree. Their views are given as "
               "Reader 1 and Reader 2, in random order. Neither is known to be right. 'Both' means that reader thinks "
               "both labels can be defended under the rules. Weigh their reasons against the text and the rules, then "
               "give your own answer. Do not follow a reader because it sounds sure. If both labels can be defended "
               "under the rules, answer ambiguous: yes.")
LABEL = {0: "literal", 1: "metonymic"}


def folder(name="debatable_dev"):
    return common.ROOT / "logs" / "label_check" / name


def export(name, sets, parts, max_words, seed, data_dir=None):
    out = folder(name)
    with (out / "descriptions.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    examples = {example["id"]: example for s in sets for example in load_examples(s, data_dir)}
    missing = [row["id"] for row in rows if row["id"] not in examples]
    if missing:
        sys.exit(f"{len(missing)} mentions not found in {sets}, e.g. {missing[0]}")
    random.Random(seed).shuffle(rows)
    prompt = PROMPT_FILE.read_text(encoding="utf-8").strip()
    size = -(-len(rows) // parts)
    lines = ["# Second opinion on debatable labels", "",
             f"{len(rows)} dev mentions whose label was not clear in our error reading. For you, not to paste:",
             "", f"1. Paste each part below (from its 'PASTE FROM HERE' line to its 'TO HERE' line) into a new chat.",
             "2. Save all the answer lines, from every part, in `answers.txt` in this folder.",
             "3. Run `python scripts/debatable_check.py compare`.",
             "", "The gold labels and our reading are in `key.csv`, not here, so the other AI judges blind.", ""]
    key = []
    for part in range(parts):
        chunk = rows[part * size:(part + 1) * size]
        if not chunk:
            break
        first = part * size + 1
        lines += [f"## Part {part + 1} of {-(-len(rows) // size)} (items {first} to {first + len(chunk) - 1})", "",
                  "----- PASTE FROM HERE -----", "", prompt, "", NOTE, "", "Items:", ""]
        for number, row in enumerate(chunk, first):
            text = passage(examples[row["id"]], max_words, TARGET)["text"]
            lines += [f"ID: {number}", f"Text: {text}",
                      f"Two readings: literal = {row['literal_reading']}; metonymic = {row['metonymic_reading']}", ""]
            example = examples[row["id"]]
            key.append({"number": number, "id": row["id"], "language": example.get("language", ""),
                        "gold": example["label"], "gold_class": example.get("label_class", ""),
                        "sheet_number": row["sheet_number"], "group": row["group"], "type": row["type"],
                        "reading": row["reading"], "note": row["note"]})
        lines += ["----- TO HERE -----", ""]
    (out / "debatable_for_chatgpt.md").write_text("\n".join(lines), encoding="utf-8")
    with (out / "key.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)
    print(f"{len(key)} mentions in {-(-len(rows) // size)} parts -> {out / 'debatable_for_chatgpt.md'}")


def compare(name):
    out = folder(name)
    answers = parse_answers((out / "answers.txt").read_text(encoding="utf-8"))
    with (out / "key.csv").open(encoding="utf-8") as handle:
        key = list(csv.DictReader(handle))
    label = {0: "literal", 1: "metonymic"}
    counts = Counter()
    lines = ["# Second opinion: the other AI's answers next to gold and our reading", "",
             "Verdict: 'agrees' = same label as gold and not ambiguous; 'ambiguous' = the other AI says both labels "
             "can be defended; 'disagrees' = another label, not ambiguous. Only the two of you decide a change.", "",
             "| # | language | mention | gold | other AI | confidence | rule | verdict | our reading | reason |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for row in key:
        answer = answers.get(int(row["number"]))
        gold = int(row["gold"])
        if answer is None:
            verdict = "no answer"
        elif answer["ambiguous"]:
            verdict = "ambiguous"
        else:
            verdict = "agrees" if answer["ai_label"] == gold else "disagrees"
        counts[(row["type"], verdict)] += 1
        counts[verdict] += 1
        if answer is None:
            lines.append(f"| {row['number']} | {row['language']} | {row['id']} | {label[gold]} | | | | no answer | "
                         f"{row['type']} | |")
            continue
        reason = answer["reason"].replace("|", "/")
        lines.append(f"| {row['number']} | {row['language']} | {row['id']} | {label[gold]} | "
                     f"{label[answer['ai_label']]} | {answer['confidence']} | {answer['rule']} | {verdict} | "
                     f"{row['type']} ({row['note']}) | {reason} |")
    summary = [f"- {verdict}: {counts[verdict]}" for verdict in ("agrees", "ambiguous", "disagrees", "no answer")]
    types = sorted({row["type"] for row in key})
    summary += ["", "| our reading | agrees | ambiguous | disagrees |", "|---|---|---|---|"]
    summary += [f"| {t} | {counts[(t, 'agrees')]} | {counts[(t, 'ambiguous')]} | {counts[(t, 'disagrees')]} |"
                for t in types]
    (out / "second_opinion.md").write_text("\n".join(lines[:2] + summary + [""] + lines[2:]) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"-> {out / 'second_opinion.md'}")


def view_text(label, rule, reason):
    head = "both labels can be defended" if label == "both" else label
    return f"{head} ({rule}): {reason.strip().rstrip('.')}"


def round_files(number):
    """File names of debate round `number`; round 1 answers the first opinion (answers.txt), round n round n-1."""
    stem = "debate" if number == 1 else f"debate{number}"
    previous = "answers.txt" if number == 1 else round_files(number - 1)["answers"]
    return {"views": f"{stem}.csv", "previous": previous, "sheet": f"{stem}_for_chatgpt.md",
            "key": f"{stem}_key.csv", "answers": f"{stem}_answers.txt", "result": f"{stem}_result.md"}


def debate(name, sets, max_words, seed, data_dir=None, round_number=1):
    out = folder(name)
    files = round_files(round_number)
    with (out / files["views"]).open(encoding="utf-8") as handle:
        views = sorted(csv.DictReader(handle), key=lambda row: int(row["number"]))
    with (out / "key.csv").open(encoding="utf-8") as handle:
        key = {int(row["number"]): row for row in csv.DictReader(handle)}
    first = parse_answers((out / files["previous"]).read_text(encoding="utf-8"))
    missing = [row["number"] for row in views if int(row["number"]) not in first or int(row["number"]) not in key]
    if missing:
        sys.exit(f"no earlier answer or key for items {', '.join(missing)}")
    examples = {example["id"]: example for s in sets for example in load_examples(s, data_dir)}
    rng = random.Random(seed + round_number - 1)
    step = "" if round_number == 1 else f" --round {round_number}"
    lines = [f"# Debate round {round_number}: the disputed items", "",
             f"{len(views)} items where the other AI and our reading disagree. For you, not to paste:", "",
             "1. Paste everything from the 'PASTE FROM HERE' line to the 'TO HERE' line into a new chat.",
             f"2. Save its answer lines in `{files['answers']}` in this folder.",
             f"3. Run `python scripts/debatable_check.py debate-compare{step}`.", "",
             f"The readers' order is random; which one is the other AI is in `{files['key']}`.", "",
             "----- PASTE FROM HERE -----", "", PROMPT_FILE.read_text(encoding="utf-8").strip(), "", DEBATE_NOTE, "",
             "Items:", ""]
    order = []
    for view in views:
        number = int(view["number"])
        answer = first[number]
        other = view_text("both" if answer["ambiguous"] else LABEL[answer["ai_label"]], answer["rule"],
                          answer["reason"])
        readers = [other, view_text(view["label"], view["rule"], view["reason"])]
        swap = rng.random() < 0.5
        if swap:
            readers.reverse()
        text = passage(examples[key[number]["id"]], max_words, TARGET)["text"]
        lines += [f"ID: {number}", f"Text: {text}", f"Reader 1: {readers[0]}", f"Reader 2: {readers[1]}", ""]
        order.append({"number": number, "id": key[number]["id"], "other_ai_is_reader": 2 if swap else 1})
    lines += ["----- TO HERE -----", ""]
    (out / files["sheet"]).write_text("\n".join(lines), encoding="utf-8")
    with (out / files["key"]).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(order[0]))
        writer.writeheader()
        writer.writerows(order)
    print(f"{len(order)} items -> {out / files['sheet']}")


def new_label(label, ambiguous, gold):
    """The label a view would change gold to; None when it keeps gold or calls the mention ambiguous."""
    return None if ambiguous or label == gold else label


def debate_compare(name, round_number=1):
    out = folder(name)
    files = round_files(round_number)
    with (out / files["views"]).open(encoding="utf-8") as handle:
        views = sorted(csv.DictReader(handle), key=lambda row: int(row["number"]))
    with (out / "key.csv").open(encoding="utf-8") as handle:
        key = {int(row["number"]): row for row in csv.DictReader(handle)}
    first = parse_answers((out / files["previous"]).read_text(encoding="utf-8"))
    second = parse_answers((out / files["answers"]).read_text(encoding="utf-8"))
    counts = Counter()
    table = ["| # | language | mention | gold | other AI before | our view | other AI after | outcome | its reason now |",
             "|---|---|---|---|---|---|---|---|---|"]

    def shown(answer):
        return f"{LABEL[answer['ai_label']]}{' (ambiguous)' if answer['ambiguous'] else ''}"

    for view in views:
        number = int(view["number"])
        gold = int(key[number]["gold"])
        label = (view.get("after") or view["label"]).strip()  # 'after': our view if it changed after the debate
        ours = None if label == "both" else new_label(int(label == "metonymic"), False, gold)
        answer = second.get(number)
        if answer is None:
            outcome = "no answer"
        else:
            theirs = new_label(answer["ai_label"], answer["ambiguous"], gold)
            if ours is None and theirs is None:
                outcome = "keep gold"
            elif ours is not None and ours == theirs:
                outcome = "change: to people"
            else:
                outcome = "unresolved: to people"
        counts[outcome] += 1
        after = shown(answer) if answer else ""
        reason = answer["reason"].replace("|", "/") if answer else ""
        table.append(f"| {number} | {key[number]['language']} | {key[number]['id']} | {LABEL[gold]} | "
                     f"{shown(first[number])} | {label} | {after} | {outcome} | {reason} |")
    summary = [f"- {outcome}: {counts[outcome]}"
               for outcome in ("keep gold", "change: to people", "unresolved: to people", "no answer")]
    lines = [f"# Debate round {round_number}: outcome per disputed item", "",
             "'keep gold': both views keep the gold label or call the mention ambiguous; nobody needs to check it. "
             "'change': both views give the same other label. 'unresolved': the views still disagree. Only the two "
             "people decide a change.", ""] + summary + [""] + table
    (out / files["result"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"-> {out / files['result']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["export", "compare", "debate", "debate-compare"])
    parser.add_argument("--name", default="debatable_dev", help="folder in logs/label_check/")
    parser.add_argument("--sets", nargs="+", default=["hipe_fr_dev", "hipe_de_dev"])
    parser.add_argument("--parts", type=int, default=3, help="parts to paste one by one")
    parser.add_argument("--max-words", type=int, default=64, help="tokens of context on each side")
    parser.add_argument("--seed", type=int, default=6122)
    parser.add_argument("--round", type=int, default=1, help="debate round: round n answers round n-1 "
                        "(views in debate.csv, then debate2.csv, ...)")
    parser.add_argument("--data-dir", help="default: data/processed")
    args = parser.parse_args(argv)
    if args.step == "export":
        export(args.name, args.sets, args.parts, args.max_words, args.seed, args.data_dir)
    elif not (folder(args.name) / "answers.txt").exists():
        sys.exit(f"put the other AI's answer lines in {folder(args.name) / 'answers.txt'} first")
    elif args.step == "compare":
        compare(args.name)
    elif args.step == "debate":
        debate(args.name, args.sets, args.max_words, args.seed, args.data_dir, args.round)
    elif not (folder(args.name) / round_files(args.round)["answers"]).exists():
        sys.exit(f"put the other AI's lines in {folder(args.name) / round_files(args.round)['answers']} first")
    else:
        debate_compare(args.name, args.round)


if __name__ == "__main__":
    main()
