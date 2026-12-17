"""Scores on the new test set built by Group 3 (impresso_<language>_test), for the report.

For each system fixed in results/analysis/impresso_pairs.json (and the three baselines), per
language: macro-F1 and the metonymic class's precision and recall, each the mean over the
system's seeds. The paired differences to mmBERT come from paired_tests.py (run it first, see
RUNS.md step 11). Writes results/analysis/impresso_results.csv and report/tables/impresso.tex.

Run from the project2 folder (CPU, seconds):
    python scripts/impresso_results.py
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import baselines
import common
from common import load_examples, scores
from context_study import prediction_matrix

LANGUAGES = ["fr", "de", "en"]
MMBERT = "mmBERT"  # the reference system's name in the table


def system_scores(folders, set_name, examples):
    """Mean macro-F1, metonymic precision and recall over the runs that predicted set_name; None if none did."""
    folders = [f for f in folders if (f / f"predictions_{set_name}.jsonl").exists()]
    if not folders:
        return None
    ids = [example["id"] for example in examples]
    labels = np.array([example["label"] for example in examples])
    # seeds x mentions; -1 = invalid: a miss for its true class and no false alarm, as in paired_tests.py
    matrix = prediction_matrix(folders, set_name, ids)
    per_seed = [scores(labels, row) for row in matrix]
    mean = lambda key: float(np.mean([s[key] for s in per_seed]))  # noqa: E731
    return {"seeds": len(folders), "macro_f1": mean("macro_f1"),
            "precision_metonymic": mean("precision_metonymic"), "recall_metonymic": mean("recall_metonymic")}


def baseline_scores(language, examples, data_dir=None):
    """The three baselines, trained on HIPE as on the HIPE test (choices on HIPE dev)."""
    train = load_examples(f"hipe_{language}_train", data_dir)
    dev = load_examples(f"hipe_{language}_dev", data_dir)
    name_model = baselines.train_name_only(train)
    context_model, _ = baselines.train_context_model(train, selection=dev)
    labels = np.array([example["label"] for example in examples])
    predictors = {
        "Always literal": baselines.predict_always_literal,
        "Name only": lambda e: baselines.predict_name_only(name_model, e),
        "Context words + LR": lambda e: baselines.predict_context(context_model, e),
    }
    out = {}
    for name, predict in predictors.items():
        s = scores(labels, np.asarray(predict(examples)))
        out[name] = {"seeds": 1, "macro_f1": s["macro_f1"], "precision_metonymic": s["precision_metonymic"],
                     "recall_metonymic": s["recall_metonymic"]}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", default=str(common.RESULTS / "analysis" / "impresso_pairs.json"))
    parser.add_argument("--paired", default=str(common.RESULTS / "analysis" / "paired_tests_impresso.csv"))
    parser.add_argument("--runs-dir", default=str(common.RESULTS / "runs"))
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--output", default=str(common.RESULTS / "analysis" / "impresso_results.csv"))
    parser.add_argument("--table", default=str(common.ROOT / "report" / "tables" / "impresso.tex"))
    args = parser.parse_args(argv)

    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    runs_dir = Path(args.runs_dir)
    systems = {MMBERT: [runs_dir / run for run in pairs[0]["reference"]]}
    for pair in pairs:
        if pair["label"].endswith(" vs mmBERT"):
            systems[pair["label"].removesuffix(" vs mmBERT")] = [runs_dir / run for run in pair["runs"]]
    examples = {lang: load_examples(f"impresso_{lang}_test", args.data_dir) for lang in LANGUAGES}

    rows = []  # one per system and language
    for lang in ("fr", "de"):
        for name, s in baseline_scores(lang, examples[lang], args.data_dir).items():
            rows.append({"system": name, "set": f"impresso_{lang}_test", **s})
    for name, folders in systems.items():
        for lang in LANGUAGES:
            s = system_scores(folders, f"impresso_{lang}_test", examples[lang])
            if s:
                rows.append({"system": name, "set": f"impresso_{lang}_test", **s})
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["system", "set", "seeds", "macro_f1", "precision_metonymic",
                                                    "recall_metonymic"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

    paired = {}
    if Path(args.paired).exists():
        for row in csv.DictReader(open(args.paired, encoding="utf-8")):
            if row["set"].startswith("mean of") and row["run"].endswith(" vs mmBERT"):
                paired[row["run"].removesuffix(" vs mmBERT")] = row
    write_table(rows, paired, args.table, examples)
    print(f"Saved {args.output} and {args.table}")
    for row in rows:
        print(f"{row['system']:48} {row['set']:18} F1 {row['macro_f1']:.3f}  P {row['precision_metonymic']:.2f}  "
              f"R {row['recall_metonymic']:.2f}  ({row['seeds']} runs)")


def cell(row):
    if row is None:
        return "--"
    return f"{row['macro_f1']:.3f} ({row['precision_metonymic']:.2f}/{row['recall_metonymic']:.2f})".replace("0.", ".")


def write_table(rows, paired, path, examples):
    """LaTeX rows: per language F1 (metonymic P/R), the mean of French and German, the difference to mmBERT."""
    by = {(row["system"], row["set"]): row for row in rows}
    order = list(dict.fromkeys(row["system"] for row in rows))
    lines = []
    for name in order:
        fr, de, en = (by.get((name, f"impresso_{lang}_test")) for lang in LANGUAGES)
        mean = f"{(fr['macro_f1'] + de['macro_f1']) / 2:.3f}".replace("0.", ".") if fr and de else "--"
        p = paired.get(name)
        if p:
            low, high = float(p["low"]), float(p["high"])
            star = "$^*$" if p["interval_excludes_zero"] == "True" else ""
            sign = lambda v: f"{v:+.3f}".replace("-", "$-$").replace("0.", ".")  # noqa: E731
            diff = f"{sign(float(p['difference']))} [{sign(low)}, {sign(high)}]{star}"
        else:
            diff = ""
        label = name.replace(" (after the freeze)", "")
        lines.append(f"{label} & {cell(fr)} & {cell(de)} & {cell(en)} & {mean} & {diff} \\\\")
    counts = " & ".join(f"{len(examples[lang])} ({sum(e['label'] for e in examples[lang])} met.)" for lang in LANGUAGES)
    header = f"% Generated by scripts/impresso_results.py. Mentions (metonymic): {counts}\n"
    Path(path).write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
