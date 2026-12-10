"""The shared mention-level scorer (lab's experiment guide, section 4.3).

Run from the project2 folder:
    python3 scripts/score.py --gold hipe_fr_test hipe_de_test \
        --predictions results/runs/RUN/predictions_hipe_fr_test.jsonl results/runs/RUN/predictions_hipe_de_test.jsonl

Predictions are JSONL lines with "id" (the mention reference) and
"prediction": 0/1 or "literal"/"metonymic"; anything else is invalid.

The scorer
1. joins predictions to gold mentions by id;
2. reports duplicate, missing and unknown ids and invalid labels (the first
   prediction of a duplicated id is used);
3. computes, for each gold set (one language each): macro-F1 over literal
   and metonymic, precision/recall/F1 of both classes, accuracy, support, the
   confusion matrix, and the majority-literal reference.
A missing or invalid prediction is never dropped: it counts as wrong for its
gold class (a false negative, with no false positive for either class).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from common import load_examples, write_json

CLASSES = ["literal", "metonymic"]
NO_ANSWER = "missing/invalid"


def normalise_label(value):
    """0 or 1 for a valid label, None otherwise."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("0", "1"):
            return int(text)
        if text in CLASSES:
            return CLASSES.index(text)
    return None


def read_predictions(paths):
    """{id: raw prediction} from JSONL files, and the ids seen more than once."""
    predictions, seen = {}, Counter()
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                seen[row["id"]] += 1
                predictions.setdefault(row["id"], row.get("prediction"))
    return predictions, sorted(i for i, n in seen.items() if n > 1)


def class_scores(true_positive, false_positive, false_negative):
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def score_mentions(gold, predictions):
    """Scores of predictions against gold ({id: 0/1}); predictions may miss ids."""
    confusion = {g: Counter() for g in CLASSES}
    invalid = missing = 0
    for mention_id, label in gold.items():
        if mention_id not in predictions:
            missing += 1
            answer = NO_ANSWER
        else:
            value = normalise_label(predictions[mention_id])
            if value is None:
                invalid += 1
                answer = NO_ANSWER
            else:
                answer = CLASSES[value]
        confusion[CLASSES[label]][answer] += 1
    result = {"mentions": len(gold), "missing": missing, "invalid": invalid}
    for c in CLASSES:
        other = CLASSES[1 - CLASSES.index(c)]
        true_positive = confusion[c][c]
        false_positive = confusion[other][c]  # no-answer cases are never a false positive
        false_negative = sum(confusion[c].values()) - true_positive
        result[c] = {**class_scores(true_positive, false_positive, false_negative), "support": sum(confusion[c].values())}
    result["macro_f1"] = (result["literal"]["f1"] + result["metonymic"]["f1"]) / 2
    result["accuracy"] = sum(confusion[c][c] for c in CLASSES) / len(gold) if gold else 0.0
    result["confusion"] = {g: {p: confusion[g][p] for p in [*CLASSES, NO_ANSWER]} for g in CLASSES}
    literal = result["literal"]["support"]
    majority = class_scores(literal, len(gold) - literal, 0)["f1"] if gold else 0.0
    result["majority_literal_macro_f1"] = majority / 2  # metonymic F1 is 0 when nothing is metonymic
    return result


def score(gold_sets, prediction_paths, data_dir=None):
    predictions, duplicates = read_predictions(prediction_paths)
    results, known = {}, set()
    for name in gold_sets:
        gold = {example["id"]: example["label"] for example in load_examples(name, data_dir)}
        known.update(gold)
        results[name] = score_mentions(gold, predictions)
    unknown = sorted(set(predictions) - known)
    return {"sets": results, "duplicate_ids": duplicates, "unknown_ids": unknown}


def print_report(report):
    for name, r in report["sets"].items():
        print(f"\n{name}: {r['mentions']} mentions, {r['missing']} missing, {r['invalid']} invalid")
        print(f"   macro-F1 {r['macro_f1']:.4f}   accuracy {r['accuracy']:.4f}   "
              f"(majority-literal reference: macro-F1 {r['majority_literal_macro_f1']:.4f})")
        for c in CLASSES:
            s = r[c]
            print(f"   {c:9s} precision {s['precision']:.4f}  recall {s['recall']:.4f}  F1 {s['f1']:.4f}  support {s['support']}")
        print(f"   confusion (gold -> predicted): {json.dumps(r['confusion'])}")
    print(f"\nduplicate ids: {len(report['duplicate_ids'])}; unknown ids: {len(report['unknown_ids'])}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", nargs="+", required=True, help="prepared sets, e.g. hipe_fr_test hipe_de_test")
    parser.add_argument("--predictions", nargs="+", required=True, help="JSONL prediction files")
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--output", help="also save the report as JSON")
    args = parser.parse_args(argv)
    report = score(args.gold, args.predictions, args.data_dir)
    print_report(report)
    if args.output:
        write_json(args.output, report)
    return report


if __name__ == "__main__":
    main()
