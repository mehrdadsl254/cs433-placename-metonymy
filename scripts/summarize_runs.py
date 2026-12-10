"""Collect the runs in results/runs/ into one table, and compare two systems.

Run from the project2 folder:
    python3 scripts/summarize_runs.py
        one row per run, then the mean and spread over seeds of each setting;
        writes results/runs_summary.csv
    python3 scripts/summarize_runs.py --compare RUN_A RUN_B --set hipe_fr_dev
        macro-F1 of both with 95% intervals (resampling whole documents) and
        the exact McNemar test on the same mentions
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import common
from common import bootstrap_interval, load_examples, mcnemar_exact, scores
from score import normalise_label


def read_runs(runs_dir):
    runs = []
    for metrics_path in sorted(Path(runs_dir).glob("*/metrics.json")):
        config_path = metrics_path.parent / "config.json"
        runs.append(
            {
                "name": metrics_path.parent.name,
                "metrics": json.loads(metrics_path.read_text()),
                "config": json.loads(config_path.read_text()) if config_path.exists() else {},
            }
        )
    return runs


def table_rows(runs):
    """One row per run and evaluation set."""
    rows = []
    for run in runs:
        metrics, config = run["metrics"], run["config"]
        for set_name, result in metrics.get("sets", {}).items():
            rows.append(
                {
                    "run": run["name"],
                    "setting": re.sub(r"_seed\d+$", "", run["name"]),
                    "seed": config.get("seed", ""),
                    "system": metrics.get("system", ""),
                    "set": set_name,
                    "final_test": result.get("final_test", False),
                    "macro_f1": round(result["macro_f1"], 4),
                    "f1_metonymic": round(result["f1_metonymic"], 4),
                    "precision_metonymic": round(result["precision_metonymic"], 4),
                    "recall_metonymic": round(result["recall_metonymic"], 4),
                    "accuracy": round(result["accuracy"], 4),
                    "train_seconds": round(metrics.get("train_seconds", 0.0), 1),
                    "ms_per_mention": round(result.get("ms_per_mention", 0.0), 2),
                    "mean_prompt_tokens": round(result.get("mean_prompt_tokens", 0.0), 1),
                    "peak_memory_mb": round(metrics.get("peak_memory_mb", 0.0)),
                    "device": metrics.get("device", ""),
                }
            )
    return rows


def seed_summary(rows):
    """Mean and standard deviation over seeds of every setting and set."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["setting"], row["set"]].append(row["macro_f1"])
    return [
        {
            "setting": setting,
            "set": set_name,
            "runs": len(values),
            "macro_f1_mean": round(float(np.mean(values)), 4),
            "macro_f1_std": round(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 4),
        }
        for (setting, set_name), values in sorted(groups.items())
    ]


def read_predictions(run_dir, set_name):
    path = Path(run_dir) / f"predictions_{set_name}.jsonl"
    return {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}


def prediction_value(row):
    """0 or 1, or -1 for an invalid answer (an API model may write anything).

    -1 never equals a label, so scores(), the bootstrap and McNemar count it as
    wrong for its gold class, with no false positive, exactly as score.py does.
    """
    value = normalise_label(row.get("prediction"))
    return -1 if value is None else value


def compare(run_a, run_b, set_name, runs_dir, data_dir=None):
    """Both systems on the same mentions: scores with intervals and McNemar."""
    a = read_predictions(Path(runs_dir) / run_a, set_name)
    b = read_predictions(Path(runs_dir) / run_b, set_name)
    if set(a) != set(b):
        raise SystemExit("the two runs did not predict the same mentions")
    examples = load_examples(set_name, data_dir)
    ids = [example["id"] for example in examples if example["id"] in a]
    groups = [example["group"] for example in examples if example["id"] in a]
    labels = np.array([a[i]["label"] for i in ids])
    result = {}
    for name, predictions in [(run_a, a), (run_b, b)]:
        p = np.array([prediction_value(predictions[i]) for i in ids])
        low, high = bootstrap_interval(labels, p, groups)
        result[name] = (scores(labels, p)["macro_f1"], low, high)
        print(f"{name}: macro-F1 {result[name][0]:.4f} [{low:.4f}, {high:.4f}]")
    a_only, b_only, p_value = mcnemar_exact(
        labels, [prediction_value(a[i]) for i in ids], [prediction_value(b[i]) for i in ids]
    )
    print(f"McNemar: only A right {a_only}, only B right {b_only}, exact p = {p_value:.4f}")
    return result, (a_only, b_only, p_value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default=str(common.RESULTS / "runs"))
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    parser.add_argument("--set", help="the set to compare on, e.g. hipe_fr_dev")
    parser.add_argument("--data-dir", help="default: data/processed (for the document groups)")
    parser.add_argument("--output", default=str(common.RESULTS / "runs_summary.csv"))
    args = parser.parse_args(argv)
    if args.compare:
        if not args.set:
            parser.error("--compare needs --set")
        return compare(*args.compare, args.set, args.runs_dir, args.data_dir)

    rows = table_rows(read_runs(args.runs_dir))
    if not rows:
        print(f"no runs in {args.runs_dir}")
        return []
    for row in rows:
        flag = " (final test)" if row["final_test"] else ""
        print(f"{row['run']:70s} {row['set']:16s} macro-F1 {row['macro_f1']:.4f}{flag}")
    print("\nMean over seeds:")
    for row in seed_summary(rows):
        print(f"{row['setting']:64s} {row['set']:16s} {row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} ({row['runs']} runs)")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {output}")
    return rows


if __name__ == "__main__":
    main()
