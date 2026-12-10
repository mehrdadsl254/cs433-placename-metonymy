"""Label check with another AI (see LABEL_CHECK.md): export the mentions, then compare its answers with gold.

1. export: every mention of a set, in numbered batches, after the checking
   prompt. The batches hold no gold label and no system prediction.
       python scripts/label_check.py export --set hipe_fr_dev
   writes logs/label_check/<set>/batch_001.txt, ... (newspaper text: out of Git)
   and numbers.json (number -> mention id). Paste each batch into the other AI
   and save its answers, one line per mention, in answers.txt in that folder.
2. compare: reads answers.txt, joins the gold labels and writes a blind review
   sheet for two people: every flagged mention (the AI disagrees with gold or
   calls it ambiguous) plus some unflagged ones as controls, shuffled, with no
   gold and no AI label. The key (gold, AI answer) is in review_key.csv.
       python scripts/label_check.py compare --set hipe_fr_dev
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import common
from common import load_examples
from passages import TARGET, passage

PROMPT_FILE = common.ROOT / "LABEL_CHECK_PROMPT.txt"
LINE = re.compile(r"^\s*(\d+)\s*\|\s*(literal|metonymic)\s*\|\s*(high|medium|low)\s*\|\s*(yes|no)\s*\|([^|]*)\|?(.*)$",
                  re.IGNORECASE)


def folder(name):
    return common.ROOT / "logs" / "label_check" / name


def export(name, batch_size, max_words, data_dir=None):
    examples = load_examples(name, data_dir)
    prompt = PROMPT_FILE.read_text(encoding="utf-8").strip()
    out = folder(name)
    out.mkdir(parents=True, exist_ok=True)
    numbers = {}
    for start in range(0, len(examples), batch_size):
        items = []
        for number, example in enumerate(examples[start : start + batch_size], start + 1):
            numbers[number] = example["id"]
            items.append(f"ID: {number}\nText: {passage(example, max_words, TARGET)['text']}")
        path = out / f"batch_{start // batch_size + 1:03d}.txt"
        path.write_text(prompt + "\n\nItems:\n\n" + "\n\n".join(items) + "\n", encoding="utf-8")
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(f"{name}: {len(examples)} mentions in {-(-len(examples) // batch_size)} batches -> {out}")


def parse_answers(text):
    """{number: answer} from the AI's lines; other lines are skipped."""
    answers = {}
    for line in text.splitlines():
        match = LINE.match(line.replace("`", ""))
        if match:
            number, label, confidence, ambiguous, rule, reason = match.groups()
            answers[int(number)] = {"ai_label": int(label.lower() == "metonymic"), "confidence": confidence.lower(),
                                    "ambiguous": ambiguous.lower() == "yes", "rule": rule.strip(),
                                    "reason": reason.strip()}
    return answers


def compare(name, controls, seed, max_words, data_dir=None):
    out = folder(name)
    numbers = {int(k): v for k, v in json.loads((out / "numbers.json").read_text()).items()}
    answers = parse_answers((out / "answers.txt").read_text(encoding="utf-8"))
    examples = {e["id"]: e for e in load_examples(name, data_dir)}
    missing = sorted(set(numbers) - set(answers))
    flagged, unflagged, directions = [], [], Counter()
    for number, answer in answers.items():
        if number not in numbers:
            continue
        gold = examples[numbers[number]]["label"]
        disagrees = answer["ai_label"] != gold
        if disagrees:
            directions["gold literal, AI metonymic" if gold == 0 else "gold metonymic, AI literal"] += 1
        (flagged if disagrees or answer["ambiguous"] else unflagged).append(number)
    rng = random.Random(seed)
    chosen = flagged + rng.sample(unflagged, min(len(unflagged), round(controls * len(flagged))))
    rng.shuffle(chosen)
    sheet, key = [f"# Label review: {name} (blind: no gold, no AI answer)\n",
                  "For each mention write literal, metonymic or both in review_judgments.csv, using the rules in "
                  "LABEL_CHECK_PROMPT.txt. Judge alone; compare only afterwards.\n"], []
    for row, number in enumerate(chosen, 1):
        example = examples[numbers[number]]
        sheet.append(f"## {row}\n\n{passage(example, max_words, TARGET)['text']}\n")
        key.append({"row": row, "number": number, "id": example["id"], "gold": example["label"],
                    "group": "flagged" if number in flagged else "control", **answers[number]})
    (out / "review_sheet.md").write_text("\n".join(sheet), encoding="utf-8")
    with (out / "review_key.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(key[0]) if key else ["row"])
        writer.writeheader()
        writer.writerows(key)
    with (out / "review_judgments.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([["row", "judge", "label (literal/metonymic/both)", "note"]]
                                     + [[row, "", "", ""] for row in range(1, len(chosen) + 1)])
    print(f"{name}: {len(answers)} answers, {len(missing)} missing"
          + (f" (first: {missing[:10]})" if missing else ""))
    print(f"  flagged {len(flagged)} (AI disagrees with gold or says ambiguous): " + ", ".join(
        f"{k} {v}" for k, v in sorted(directions.items())))
    print(f"  review sheet: {len(chosen)} mentions ({len(chosen) - len(flagged)} controls) -> {out / 'review_sheet.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["export", "compare"])
    parser.add_argument("--set", required=True, help="e.g. hipe_fr_dev")
    parser.add_argument("--batch-size", type=int, default=50, help="mentions per batch to paste")
    parser.add_argument("--max-words", type=int, default=64, help="tokens of context on each side")
    parser.add_argument("--controls", type=float, default=0.3, help="unflagged controls per flagged mention")
    parser.add_argument("--seed", type=int, default=2914)
    parser.add_argument("--data-dir", help="default: data/processed")
    args = parser.parse_args(argv)
    if args.step == "export":
        export(args.set, args.batch_size, args.max_words, args.data_dir)
    elif not (folder(args.set) / "answers.txt").exists():
        sys.exit(f"put the AI's answer lines in {folder(args.set) / 'answers.txt'} first")
    else:
        compare(args.set, args.controls, args.seed, args.max_words, args.data_dir)


if __name__ == "__main__":
    main()
