"""Paired tests: each run, or each system, against a reference system, such as the 5 mmBERT seeds.

For every run and every set it predicted, this gives:
- the run's macro-F1 and the reference's macro-F1 (the mean over its seeds);
- the difference (run minus reference), with a 95% interval from a paired
  bootstrap that resamples whole documents (the same draw for both systems);
- the share of draws in which the run is better.
Invalid answers (an API model may write anything) count as wrong, as in score.py.

With --group, the seeds of one system are used together (the mean over seeds on
both sides), and the French and German runs of one prompted setting are one
system. With --pairs, each system has its own reference (a JSON list of
{"label", "reference", "runs"}). With --mean-sets A B, one more row per system
compares the mean of its scores on the two sets: each draw averages the
difference on A and the difference on B, which are drawn separately.

The interval covers which documents were drawn. It does not cover the noise of
training again, so it is too narrow for a single run.

Run from the project2 folder (CPU, seconds):
    python scripts/paired_tests.py --reference encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64_seed{42,123,456,789,2025} --runs RUN [RUN ...]
    python scripts/paired_tests.py --group --mean-sets hipe_fr_test hipe_de_test --sets hipe_fr_test hipe_de_test --reference RUNS --runs RUNS --output results/analysis/paired_tests_test.csv

Results are printed and saved in results/analysis/paired_tests.csv (or --output).
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

import common
from common import load_examples
from context_study import bootstrap_differences, macro_f1_rows, prediction_matrix


def system_name(run_name):
    """The name shared by a system's seeds and, for a prompted setting, by its French and German runs."""
    name = re.sub(r"(_final)?_seed\d+$", "", run_name)
    if run_name.startswith("llm_") and "_lora_" not in run_name:
        name = re.sub(r"_hipe_(fr|de)_(dev|train)", r"_hipe_L_\2", name)
    return name


def with_predictions(runs, set_name):
    return [run for run in runs if (run / f"predictions_{set_name}.jsonl").exists()]


def compare(label, runs, reference, set_name, data_dir=None, samples=2000, seed=0):
    """One row of the table (the system against the reference on one set) and the draws' differences.

    runs and reference are folders; those without predictions on the set are left
    out (a prompted setting has one run per language). None if a side is empty.
    """
    runs, reference = with_predictions(runs, set_name), with_predictions(reference, set_name)
    if not runs or not reference:
        return None
    examples = load_examples(set_name, data_dir)
    ids = [example["id"] for example in examples]
    groups = [example["group"] for example in examples]
    labels = np.array([example["label"] for example in examples])
    reference_matrix = prediction_matrix(reference, set_name, ids)  # seeds x mentions
    run_matrix = prediction_matrix(runs, set_name, ids)  # seeds x mentions
    difference, draws = bootstrap_differences(labels, groups, reference_matrix, run_matrix, samples, seed)
    low, high = np.percentile(draws, [2.5, 97.5])
    row = {
        "run": label,
        "set": set_name,
        "run_macro_f1": round(float(macro_f1_rows(labels, run_matrix).mean()), 4),
        "reference_macro_f1": round(float(macro_f1_rows(labels, reference_matrix).mean()), 4),
        "difference": round(difference, 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
        "share_run_better": round(float(np.mean(draws > 0)), 3),
        "interval_excludes_zero": bool(low > 0 or high < 0),
        "invalid": int((run_matrix == -1).sum()),
        "runs": len(runs),
        "reference_seeds": len(reference),
    }
    return row, difference, draws


def compare_mean(label, runs, reference, set_names, data_dir=None, samples=2000):
    """One more row: the mean of the scores on the two sets. The sets' draws are independent (own seeds)."""
    parts = [compare(label, runs, reference, set_name, data_dir, samples, seed=1000 + i)
             for i, set_name in enumerate(set_names)]
    if any(part is None for part in parts):
        return None
    rows = [part[0] for part in parts]
    difference = float(np.mean([part[1] for part in parts]))
    draws = np.mean([part[2] for part in parts], axis=0)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "run": label,
        "set": "mean of " + " and ".join(set_names),
        "run_macro_f1": round(float(np.mean([row["run_macro_f1"] for row in rows])), 4),
        "reference_macro_f1": round(float(np.mean([row["reference_macro_f1"] for row in rows])), 4),
        "difference": round(difference, 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
        "share_run_better": round(float(np.mean(draws > 0)), 3),
        "interval_excludes_zero": bool(low > 0 or high < 0),
        "invalid": sum(row["invalid"] for row in rows),
        "runs": max(row["runs"] for row in rows),
        "reference_seeds": max(row["reference_seeds"] for row in rows),
    }


def build_systems(args):
    """(label, reference folders, run folders) for each comparison."""
    folder = lambda run: Path(run) if Path(run).exists() else Path(args.runs_dir) / run  # noqa: E731
    if args.pairs:
        pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
        return [(pair["label"], list(map(folder, pair["reference"])), list(map(folder, pair["runs"])))
                for pair in pairs]
    reference, runs = list(map(folder, args.reference)), list(map(folder, args.runs))
    if not args.group:
        return [(run.name, reference, [run]) for run in runs]
    systems = {}
    for run in runs:
        systems.setdefault(system_name(run.name), []).append(run)
    return [(label, reference, members) for label, members in systems.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", nargs="+", help="the reference system's runs (its seeds)")
    parser.add_argument("--runs", nargs="+", help="runs to compare, each one on its own (or grouped with --group)")
    parser.add_argument("--group", action="store_true", help="use all runs of a system together (its seeds; the "
                        "French and German runs of one prompted setting)")
    parser.add_argument("--pairs", help="JSON file: a list of {label, reference, runs}, each system with its own "
                        "reference; replaces --reference and --runs")
    parser.add_argument("--sets", nargs="+", default=["hipe_fr_dev", "hipe_de_dev"],
                        help="sets to compare on (a system is skipped on a set it did not predict)")
    parser.add_argument("--mean-sets", nargs=2, metavar=("A", "B"), help="one more row per system: the mean of its "
                        "scores on the two sets")
    parser.add_argument("--runs-dir", default=str(common.RESULTS / "runs"))
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--output", default=str(common.RESULTS / "analysis" / "paired_tests.csv"))
    parser.add_argument("--samples", type=int, default=2000, help="bootstrap draws")
    args = parser.parse_args(argv)
    if not args.pairs and not (args.reference and args.runs):
        parser.error("give --reference and --runs, or --pairs")

    rows = []
    for label, reference, runs in build_systems(args):
        for set_name in args.sets:
            compared = compare(label, runs, reference, set_name, args.data_dir, args.samples)
            if compared:
                rows.append(compared[0])
        if args.mean_sets:
            row = compare_mean(label, runs, reference, args.mean_sets, args.data_dir, args.samples)
            if row:
                rows.append(row)
    if not rows:
        raise SystemExit("no run predicted any of the sets")

    print("Run minus reference, macro-F1, 95% interval from a paired bootstrap over documents:")
    for row in rows:
        mark = "excludes 0" if row["interval_excludes_zero"] else "includes 0"
        print(f"  {row['set']:12} {row['run_macro_f1']:.3f} vs {row['reference_macro_f1']:.3f}: {row['difference']:+.3f} "
              f"[{row['low']:+.3f}, {row['high']:+.3f}] ({mark}; better in {row['share_run_better']:.0%} of draws; "
              f"{row['invalid']} invalid; {row['runs']} vs {row['reference_seeds']} runs)  {row['run']}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")
    return rows


if __name__ == "__main__":
    main()
