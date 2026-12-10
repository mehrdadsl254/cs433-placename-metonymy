"""Scores of every saved run on the original and on the corrected dev labels (see LABEL_CHECK.md).

The corrections are the rows of logs/label_check/debatable_dev/final_changes.csv whose decision is 'change'
(the mention id and its agreed label). The corrected sets are written to data/processed/corrected/: the same
mentions and documents, only those labels changed. So any script with --data-dir can use them, e.g. the paired
tests on the corrected labels:
    python scripts/paired_tests.py --reference RUNS --runs RUNS --data-dir data/processed/corrected --output ...

Nothing is trained again: the saved predictions of each run are scored twice. Seeds of one system are averaged,
and the French and German runs of one prompted setting are one system, as in paired_tests.py. The final runs
(trained again for the test set) are a system of their own (<system>_final), never averaged with the dev runs.

    python scripts/rescore_corrected.py     # -> data/processed/corrected/, results/analysis/corrected_dev_scores.csv
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

import common
from common import load_examples
from context_study import macro_f1_rows
from paired_tests import system_name
from summarize_runs import prediction_value, read_predictions

LABELS = {"literal": 0, "metonymic": 1}


def score_name(run_name):
    """system_name, but a final run (trained again for the test set) stays apart from the dev runs."""
    name = system_name(run_name)
    return name + "_final" if re.search(r"_final_seed\d+$", run_name) else name


def read_changes(path):
    """{mention id: new label} for the agreed changes."""
    with Path(path).open(encoding="utf-8") as handle:
        return {row["id"]: LABELS[row["agreed_label"]] for row in csv.DictReader(handle) if row["decision"] == "change"}


def write_corrected(sets, changes, data_dir=None, out_dir=None):
    """Write the corrected sets; {set: (ids, original labels, corrected labels)}."""
    out_dir = Path(out_dir or common.PROCESSED / "corrected")
    out_dir.mkdir(parents=True, exist_ok=True)
    found, labels = set(), {}
    for name in sets:
        examples = load_examples(name, data_dir)
        original = np.array([example["label"] for example in examples])
        for example in examples:
            if example["id"] in changes:
                if example["label"] == changes[example["id"]]:
                    sys.exit(f"{example['id']} already has label {example['label']}")
                example["label"] = changes[example["id"]]
                example["label_corrected"] = True
                found.add(example["id"])
        corrected = np.array([example["label"] for example in examples])
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(example, ensure_ascii=False) + "\n"
                                                       for example in examples), encoding="utf-8")
        labels[name] = ([example["id"] for example in examples], original, corrected)
    if found != set(changes):
        sys.exit(f"{len(set(changes) - found)} changed mentions are in none of {sets}")
    return labels


def run_scores(runs_dir, labels):
    """{(system, set): list of (macro-F1 original, macro-F1 corrected, changed right before, after)} over its runs."""
    scores, skipped = {}, 0
    for run in sorted(Path(runs_dir).iterdir()):
        for name, (ids, original, corrected) in labels.items():
            path = run / f"predictions_{name}.jsonl"
            if not path.exists():
                continue
            rows = read_predictions(run, name)
            if any(i not in rows for i in ids):
                skipped += 1
                continue
            predictions = np.array([prediction_value(rows[i]) for i in ids])
            changed = original != corrected
            scores.setdefault((score_name(run.name), name), []).append((
                float(macro_f1_rows(original, predictions)[0]), float(macro_f1_rows(corrected, predictions)[0]),
                int((predictions[changed] == original[changed]).sum()),
                int((predictions[changed] == corrected[changed]).sum())))
    return scores, skipped


def table(scores, labels):
    rows = []
    for (system, name), values in scores.items():
        values = np.array(values)
        rows.append({"system": system, "set": name, "runs": len(values),
                     "macro_f1_original": round(float(values[:, 0].mean()), 4),
                     "macro_f1_corrected": round(float(values[:, 1].mean()), 4),
                     "change": round(float(values[:, 1].mean() - values[:, 0].mean()), 4),
                     "changed_mentions": int((labels[name][1] != labels[name][2]).sum()),
                     "changed_right_before": round(float(values[:, 2].mean()), 2),
                     "changed_right_after": round(float(values[:, 3].mean()), 2)})
    names = list(labels)
    by_system = {}
    for row in rows:
        by_system.setdefault(row["system"], {})[row["set"]] = row
    for system, parts in by_system.items():  # one more row: the mean of the two sets
        if len(names) == 2 and all(name in parts for name in names):
            first, second = (parts[name] for name in names)
            rows.append({"system": system, "set": "mean of " + " and ".join(names),
                         "runs": max(first["runs"], second["runs"]),
                         **{key: round((first[key] + second[key]) / 2, 4)
                            for key in ("macro_f1_original", "macro_f1_corrected", "change")},
                         **{key: first[key] + second[key]
                            for key in ("changed_mentions", "changed_right_before", "changed_right_after")}})
    for name in {row["set"] for row in rows}:
        part = [row for row in rows if row["set"] == name]
        for key in ("original", "corrected"):
            for rank, row in enumerate(sorted(part, key=lambda r: -r[f"macro_f1_{key}"]), 1):
                row[f"rank_{key}"] = rank
    return sorted(rows, key=lambda row: (row["set"], row["rank_original"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--changes", default=str(common.ROOT / "logs" / "label_check" / "debatable_dev" /
                                                 "final_changes.csv"))
    parser.add_argument("--sets", nargs="+", default=["hipe_fr_dev", "hipe_de_dev"])
    parser.add_argument("--runs-dir", default=str(common.RESULTS / "runs"))
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--corrected-dir", help="default: data/processed/corrected")
    parser.add_argument("--output", default=str(common.RESULTS / "analysis" / "corrected_dev_scores.csv"))
    parser.add_argument("--show", type=int, default=12, help="systems to print per set")
    args = parser.parse_args(argv)
    changes = read_changes(args.changes)
    labels = write_corrected(args.sets, changes, args.data_dir, args.corrected_dir)
    scores, skipped = run_scores(args.runs_dir, labels)
    rows = table(scores, labels)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, (_, original, corrected) in labels.items():
        moved = original != corrected
        print(f"{name}: {moved.sum()} labels changed ({(original[moved] == 0).sum()} literal -> metonymic, "
              f"{(original[moved] == 1).sum()} metonymic -> literal) of {len(original)}")
    print(f"{len(rows)} rows ({skipped} runs left out: predictions on part of a set)")
    for name in sorted({row["set"] for row in rows}):
        print(f"\n{name}: rank before -> after, macro-F1 before -> after")
        for row in [row for row in rows if row["set"] == name][:args.show]:
            print(f"  {row['rank_original']:>3} -> {row['rank_corrected']:<3} {row['macro_f1_original']:.4f} -> "
                  f"{row['macro_f1_corrected']:.4f} ({row['change']:+.4f})  {row['system'][:90]}")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
