"""Idea 3: a decision threshold chosen on dev, and an encoder-then-LLM cascade.
Also a seed ensemble, and the dev threshold scored by cross-validation over
documents.

Uses only saved predictions: no model, no GPU. Every choice is made on the
dev set and applied unchanged to the evaluation set.

Run from the project2 folder:
    python3 scripts/analyze_runs.py threshold RUN --dev hipe_fr_dev --eval hipe_fr_test
    python3 scripts/analyze_runs.py cascade ENCODER_RUN LLM_RUN --dev hipe_fr_dev --eval hipe_fr_test
    python3 scripts/analyze_runs.py ensemble RUN_SEED42 RUN_SEED123 RUN_SEED456 ...
    python3 scripts/analyze_runs.py vote --family A_SEED42 A_SEED123 --family B_SEED42 --family C_FR C_DE --name NAME
    python3 scripts/analyze_runs.py threshold-cv RUN --dev hipe_fr_dev hipe_de_dev

threshold     the cut-off on prob_metonymic with the best dev macro-F1 (several
              --dev sets are pooled, as the encoder pools them). The evaluation
              set is scored at 0.5 and at that cut-off; report both.
cascade       the encoder labels every mention, but the mentions it is least
              sure about (closest to its cut-off, in log-odds) go to the LLM. The share sent
              to the LLM is chosen on dev. Cost per mention = encoder time +
              share x LLM time, from each run's metrics.json (both runs must be
              timed on the same kind of machine).
ensemble      a new run folder (results/runs/<name>) whose probabilities are the
              mean of the runs' probabilities, for every set all runs predicted.
              Its cost is the sum of the members' costs.
vote          a new run folder whose label is the majority vote of an odd number
              of systems ("families"). A family is its seeds, or the French and
              German runs of a prompted setting. Its value for a mention is the
              mean of prob_metonymic over its runs (a run without a probability
              gives 1 for a metonymic label, else 0: an invalid answer counts as
              literal), and it votes metonymic above 0.5. By default only dev
              sets are voted on: a test set must be named with --sets. Its cost
              is the sum of all the runs' costs.
threshold-cv  an honest dev score for a tuned threshold: the dev documents are
              split into folds, and each fold is labelled with the cut-off chosen
              on the other folds. Printed next to the score at 0.5, per dev set
              and as the mean over the dev sets.
Results are printed and saved in results/analysis/.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

import common
from common import bootstrap_interval, load_examples, run_info, scores, write_json, write_jsonl
from score import normalise_label


def read_run(run_dir, set_name):
    """Predictions of one run on one set, and that set's line in metrics.json."""
    run_dir = Path(run_dir)
    rows = [json.loads(line) for line in (run_dir / f"predictions_{set_name}.jsonl").read_text().splitlines()]
    missing = sum(row.get("prob_metonymic") is None for row in rows)
    if missing:
        raise SystemExit(f"{run_dir.name}: {missing} mentions of {set_name} have no probability (e.g. API "
                         "answers that do not start with a label), so this analysis cannot use the run")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return {
        "ids": [row["id"] for row in rows],
        "labels": np.array([row["label"] for row in rows]),
        "probs": np.array([row["prob_metonymic"] for row in rows]),
        "set_metrics": metrics.get("sets", {}).get(set_name, {}),
        "device": metrics.get("device", ""),
    }


def check_choice_set(run, set_name):
    if run["set_metrics"].get("final_test"):
        raise SystemExit(f"{set_name} is a final test set: never choose anything on it")


def best_threshold(labels, probs):
    """Cut-off with the best macro-F1 (ties: the one closest to 0.5).

    Candidates lie halfway between neighbouring scores (and 0.5), so no
    mention sits exactly on the cut.
    """
    values = np.unique(probs)
    candidates = np.r_[(values[:-1] + values[1:]) / 2, 0.5]
    best = (-1.0, 0.0, 0.5)
    for cut in candidates:
        f1 = scores(labels, (probs >= cut).astype(int))["macro_f1"]
        key = (f1, -abs(cut - 0.5))
        if key > best[:2]:
            best = (f1, -abs(cut - 0.5), float(cut))
    return best[2], best[0]


def log_odds(probs):
    probs = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(probs / (1 - probs))


def with_interval(labels, predictions, groups):
    low, high = bootstrap_interval(labels, predictions, groups)
    return {"macro_f1": scores(labels, predictions)["macro_f1"], "low": low, "high": high}


def groups_of(set_name, ids, data_dir):
    by_id = {example["id"]: example["group"] for example in load_examples(set_name, data_dir)}
    return [by_id[i] for i in ids]


def pooled_dev(run_dir, dev_sets):
    """Labels and probabilities of one run on several dev sets, one after the other."""
    parts = [read_run(run_dir, name) for name in dev_sets]
    for part, name in zip(parts, dev_sets):
        check_choice_set(part, name)
    return parts, np.concatenate([p["labels"] for p in parts]), np.concatenate([p["probs"] for p in parts])


def threshold_report(run_dir, dev, evaluation, data_dir=None, output_dir=None):
    dev_sets = [dev] if isinstance(dev, str) else list(dev)
    _, dev_labels, dev_probs = pooled_dev(run_dir, dev_sets)
    cut, dev_f1 = best_threshold(dev_labels, dev_probs)
    dev = "+".join(dev_sets)
    run = read_run(run_dir, evaluation)
    groups = groups_of(evaluation, run["ids"], data_dir)
    result = {
        "run": Path(run_dir).name,
        "dev": dev,
        "eval": evaluation,
        "threshold": cut,
        "dev_macro_f1_at_threshold": dev_f1,
        "at_0.5": with_interval(run["labels"], (run["probs"] >= 0.5).astype(int), groups),
        "at_threshold": with_interval(run["labels"], (run["probs"] >= cut).astype(int), groups),
    }
    print(f"{result['run']}: cut-off chosen on {dev} = {cut:.3f} (dev macro-F1 {dev_f1:.4f})")
    for key in ["at_0.5", "at_threshold"]:
        r = result[key]
        print(f"   {evaluation} {key:13s} macro-F1 {r['macro_f1']:.4f} [{r['low']:.4f}, {r['high']:.4f}]")
    target = Path(output_dir or common.RESULTS / "analysis") / f"threshold_{result['run']}_{evaluation}.json"
    write_json(target, result)
    return result


def cascade_predictions(encoder_probs, encoder_cut, llm_predictions, share):
    """Encoder labels, except the least sure share of mentions, which take the LLM label.

    "Least sure" = closest to the cut in log-odds. Fine-tuned encoders give
    many scores near 0 and 1; in plain probabilities a pile at 0.001 would
    look closer to a cut of 0.1 than a truly unsure 0.3 does.
    """
    predictions = (encoder_probs >= encoder_cut).astype(int)
    routed = int(round(share * len(predictions)))  # round: 0.35 * 100 is 35.000000000000004 in floats
    if routed:
        distance = np.abs(log_odds(encoder_probs) - log_odds(encoder_cut))
        unsure = np.argsort(distance, kind="stable")[:routed]
        predictions[unsure] = llm_predictions[unsure]
    return predictions


def cascade_report(encoder_dir, llm_dir, dev, evaluation, data_dir=None, output_dir=None, shares=None):
    shares = np.linspace(0, 1, 21) if shares is None else np.asarray(shares)
    runs = {}
    for name, run_dir in [("encoder", encoder_dir), ("llm", llm_dir)]:
        runs[name, "dev"] = read_run(run_dir, dev)
        runs[name, "eval"] = read_run(run_dir, evaluation)
        check_choice_set(runs[name, "dev"], dev)
    for part in ["dev", "eval"]:
        if runs["encoder", part]["ids"] != runs["llm", part]["ids"]:
            raise SystemExit("the two runs did not predict the same mentions in the same order")
    if runs["encoder", "eval"]["device"] != runs["llm", "eval"]["device"]:
        print(f"WARNING: timed on different devices ({runs['encoder', 'eval']['device']} vs "
              f"{runs['llm', 'eval']['device']}); the cost column is not comparable")
    encoder_cut, _ = best_threshold(runs["encoder", "dev"]["labels"], runs["encoder", "dev"]["probs"])
    llm_cut, _ = best_threshold(runs["llm", "dev"]["labels"], runs["llm", "dev"]["probs"])

    def curve(part):
        labels = runs["encoder", part]["labels"]
        llm_predictions = (runs["llm", part]["probs"] >= llm_cut).astype(int)
        return labels, [
            scores(labels, cascade_predictions(runs["encoder", part]["probs"], encoder_cut, llm_predictions, s))["macro_f1"]
            for s in shares
        ]

    _, dev_curve = curve("dev")
    labels, eval_curve = curve("eval")
    chosen = int(np.argmax(dev_curve))  # first maximum = the smallest share among ties
    encoder_ms = runs["encoder", "eval"]["set_metrics"].get("ms_per_mention", float("nan"))
    llm_ms = runs["llm", "eval"]["set_metrics"].get("ms_per_mention", float("nan"))
    rows = [
        {"share_to_llm": round(float(s), 3), "dev_macro_f1": round(d, 4), "eval_macro_f1": round(e, 4),
         "ms_per_mention": round(encoder_ms + s * llm_ms, 3)}
        for s, d, e in zip(shares, dev_curve, eval_curve)
    ]
    groups = groups_of(evaluation, runs["encoder", "eval"]["ids"], data_dir)
    llm_predictions = (runs["llm", "eval"]["probs"] >= llm_cut).astype(int)
    summary = {
        "encoder": Path(encoder_dir).name,
        "llm": Path(llm_dir).name,
        "dev": dev,
        "eval": evaluation,
        "encoder_threshold": encoder_cut,
        "llm_threshold": llm_cut,
        "chosen_share": float(shares[chosen]),
        "encoder_alone": with_interval(labels, (runs["encoder", "eval"]["probs"] >= encoder_cut).astype(int), groups),
        "llm_alone": with_interval(labels, llm_predictions, groups),
        "cascade": with_interval(
            labels, cascade_predictions(runs["encoder", "eval"]["probs"], encoder_cut, llm_predictions, shares[chosen]), groups
        ),
        "ms_per_mention": {"encoder": encoder_ms, "llm": llm_ms, "cascade": rows[chosen]["ms_per_mention"]},
    }
    print(f"share to the LLM chosen on {dev}: {summary['chosen_share']:.2f} (thresholds: encoder {encoder_cut:.3f}, LLM {llm_cut:.3f})")
    for key in ["encoder_alone", "llm_alone", "cascade"]:
        r = summary[key]
        print(f"   {evaluation} {key:14s} macro-F1 {r['macro_f1']:.4f} [{r['low']:.4f}, {r['high']:.4f}]")
    print(f"   ms per mention: {summary['ms_per_mention']}")
    folder = Path(output_dir or common.RESULTS / "analysis")
    name = f"cascade_{summary['encoder']}_{summary['llm']}_{evaluation}"
    write_json(folder / f"{name}.json", summary)
    with (folder / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary, rows


def predicted_sets(run_dir):
    """Names of the sets a run predicted (its predictions_<set>.jsonl files)."""
    return {path.name[len("predictions_") : -len(".jsonl")] for path in Path(run_dir).glob("predictions_*.jsonl")}


def ensemble_name(run_dirs):
    """<setting>_ensemble<n> when the runs differ only in the seed, else None."""
    settings = {re.sub(r"_seed\d+$", "", Path(run_dir).name) for run_dir in run_dirs}
    return f"{settings.pop()}_ensemble{len(run_dirs)}" if len(settings) == 1 else None


def ensemble_run(run_dirs, name=None, runs_dir=None):
    """Write a run folder whose prob_metonymic is the mean over the runs (a seed ensemble).

    Only the sets that every run predicted are kept, and the runs must have
    predicted the same mentions in the same order. Time per mention and
    training time are the sums over the members (every member has to run).
    """
    run_dirs = [Path(run_dir) for run_dir in run_dirs]
    if len(run_dirs) < 2:
        raise SystemExit("an ensemble needs at least two runs")
    name = name or ensemble_name(run_dirs)
    if name is None:
        raise SystemExit("the runs differ in more than the seed: give the ensemble a --name")
    sets = sorted(set.intersection(*(predicted_sets(run_dir) for run_dir in run_dirs)))
    if not sets:
        raise SystemExit("the runs have no predicted set in common")
    output = Path(runs_dir or common.RESULTS / "runs") / name
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} already exists")
    member_metrics = [json.loads((run_dir / "metrics.json").read_text()) for run_dir in run_dirs]
    devices = {metrics.get("device", "") for metrics in member_metrics}
    summary = {
        "system": "ensemble",
        "members": [run_dir.name for run_dir in run_dirs],
        "train_seconds": float(sum(metrics.get("train_seconds", 0.0) for metrics in member_metrics)),
        "device": devices.pop() if len(devices) == 1 else "several devices",
        "sets": {},
    }
    for set_name in sets:
        members = [read_run(run_dir, set_name) for run_dir in run_dirs]
        first = members[0]
        for member in members[1:]:
            if member["ids"] != first["ids"] or not np.array_equal(member["labels"], first["labels"]):
                raise SystemExit(f"{set_name}: the runs did not predict the same mentions in the same order")
        probs = np.mean([member["probs"] for member in members], axis=0)
        predictions = (probs >= 0.5).astype(int)
        write_jsonl(
            output / f"predictions_{set_name}.jsonl",
            [{"id": i, "label": int(label), "prob_metonymic": round(float(p), 6), "prediction": int(p >= 0.5)}
             for i, label, p in zip(first["ids"], first["labels"], probs)],
        )
        summary["sets"][set_name] = {
            **scores(first["labels"], predictions),
            "mentions": len(probs),
            "metonymic": int(first["labels"].sum()),
            "final_test": any(member["set_metrics"].get("final_test", False) for member in members),
            "ms_per_mention": float(sum(member["set_metrics"].get("ms_per_mention", float("nan")) for member in members)),
            "member_macro_f1": [member["set_metrics"].get("macro_f1") for member in members],
        }
        print(f"{name} on {set_name}: macro-F1 {summary['sets'][set_name]['macro_f1']:.4f} "
              f"(members: {', '.join(f'{f:.4f}' for f in summary['sets'][set_name]['member_macro_f1'] if f is not None)})")
    write_json(output / "metrics.json", summary)
    write_json(output / "config.json", {"run_name": name, "members": summary["members"], "run_info": run_info()})
    return output, summary


def run_values(run_dir, set_name):
    """{mention id: (gold label, value)} of one run: prob_metonymic, or without a probability 1 for a
    metonymic label and 0 otherwise (an invalid answer counts as literal); and the number of invalid answers."""
    rows = [json.loads(line) for line in (Path(run_dir) / f"predictions_{set_name}.jsonl").read_text().splitlines()]
    values, invalid = {}, 0
    for row in rows:
        label = normalise_label(row.get("prediction"))
        invalid += row.get("prob_metonymic") is None and label is None
        values[row["id"]] = (row["label"], row["prob_metonymic"] if row.get("prob_metonymic") is not None
                             else float(label == 1))
    return values, invalid


def vote_run(families, name, sets=None, runs_dir=None):
    """Write a run folder whose label is the majority vote of an odd number of families.

    A family is a list of run folders: the seeds of one system, or the French and
    German runs of one prompted setting. On each set, a family's value for a
    mention is the mean of run_values over its runs that predicted the set, and
    the family votes metonymic when that mean is above 0.5. The vote is metonymic
    when most families say so; prob_metonymic is the share that do. sets: the sets
    to vote on, each predicted by every family; by default every dev set they all
    predicted, so a test set must be named. Time per mention and training time
    are the sums over all the runs (every run has to run).
    """
    families = [[Path(run_dir) for run_dir in family] for family in families]
    if len(families) < 3 or len(families) % 2 == 0:
        raise SystemExit("a vote needs an odd number of families, 3 or more")
    if not name:
        raise SystemExit("a vote needs a --name")
    output = Path(runs_dir or common.RESULTS / "runs") / name
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} already exists")
    shared = set.intersection(*(set().union(*map(predicted_sets, family)) for family in families))
    chosen = sorted(sets) if sets else sorted(s for s in shared if s.endswith("_dev"))
    if not chosen or set(chosen) - shared:
        raise SystemExit(f"not every family predicted {', '.join(sorted(set(chosen) - shared)) or 'a dev set'}")
    metrics = {run: json.loads((run / "metrics.json").read_text()) for family in families for run in family}
    results = {}
    for set_name in chosen:
        ids, labels, votes, invalid, used = None, None, [], 0, []
        for family in families:
            values = []
            for run in family:
                if set_name not in predicted_sets(run):
                    continue
                rows, run_invalid = run_values(run, set_name)
                if ids is None:
                    ids, labels = list(rows), np.array([rows[i][0] for i in rows])
                elif set(rows) != set(ids) or any(rows[i][0] != label for i, label in zip(ids, labels)):
                    raise SystemExit(f"{set_name}: {run.name} did not predict the same mentions as the other runs")
                values.append([rows[i][1] for i in ids])
                invalid += run_invalid
                used.append(run)
            votes.append(np.mean(values, axis=0) > 0.5)
        votes = np.array(votes)
        share = votes.mean(axis=0)
        predictions = (share > 0.5).astype(int)
        set_metrics = [metrics[run].get("sets", {}).get(set_name, {}) for run in used]
        results[set_name] = (ids, labels, share, predictions, {
            **scores(labels, predictions),
            "mentions": len(ids),
            "metonymic": int(labels.sum()),
            "final_test": any(m.get("final_test", False) for m in set_metrics),
            "ms_per_mention": float(sum(m.get("ms_per_mention", float("nan")) for m in set_metrics)),
            "family_macro_f1": [round(float(scores(labels, vote.astype(int))["macro_f1"]), 4) for vote in votes],
            "families_split": int(((share > 0) & (share < 1)).sum()),
            "invalid_counted_literal": int(invalid),
            "runs": [run.name for run in used],
        })
    devices = {m.get("device", "") for m in metrics.values()}
    summary = {
        "system": "vote",
        "families": [[run.name for run in family] for family in families],
        "train_seconds": float(sum(m.get("train_seconds", 0.0) for m in metrics.values())),
        "device": devices.pop() if len(devices) == 1 else "several devices",
        "sets": {},
    }
    for set_name, (ids, labels, share, predictions, set_summary) in results.items():
        write_jsonl(output / f"predictions_{set_name}.jsonl",
                    [{"id": i, "label": int(label), "prob_metonymic": round(float(s), 6), "prediction": int(p)}
                     for i, label, s, p in zip(ids, labels, share, predictions)])
        summary["sets"][set_name] = set_summary
        print(f"{name} on {set_name}: macro-F1 {set_summary['macro_f1']:.4f} (families: "
              f"{', '.join(f'{f:.4f}' for f in set_summary['family_macro_f1'])}; families split on "
              f"{set_summary['families_split']} of {len(ids)} mentions; {set_summary['invalid_counted_literal']} "
              "invalid answers counted literal)")
    write_json(output / "metrics.json", summary)
    write_json(output / "config.json", {"run_name": name, "families": summary["families"], "run_info": run_info()})
    return output, summary


def document_folds(groups, folds, seed=0):
    """Fold number of each mention. A document always stays in one fold; the order is a fixed shuffle."""
    documents = sorted(set(groups))
    if len(documents) < folds:
        raise SystemExit(f"only {len(documents)} documents for {folds} folds")
    random.Random(seed).shuffle(documents)
    fold_of = {document: number % folds for number, document in enumerate(documents)}
    return np.array([fold_of[group] for group in groups])


def cross_validated_predictions(labels, probs, fold_of):
    """Label each fold with the cut-off chosen on the other folds. Returns the labels and the cut-offs."""
    predictions = np.zeros(len(labels), dtype=int)
    cuts = []
    for fold in np.unique(fold_of):
        held_out = fold_of == fold
        cut, _ = best_threshold(labels[~held_out], probs[~held_out])
        predictions[held_out] = (probs[held_out] >= cut).astype(int)
        cuts.append(cut)
    return predictions, cuts


def threshold_cv_report(run_dir, dev_sets, folds=5, data_dir=None, output_dir=None):
    """Dev macro-F1 at 0.5 and with a cross-validated cut-off, per dev set and as their mean."""
    parts, labels, probs = pooled_dev(run_dir, dev_sets)
    # Documents of different sets never share a fold label, even if their names are the same.
    groups = [(name, group) for part, name in zip(parts, dev_sets) for group in groups_of(name, part["ids"], data_dir)]
    set_of = np.concatenate([[name] * len(part["ids"]) for part, name in zip(parts, dev_sets)])
    fold_of = document_folds(groups, folds)
    cv_predictions, cuts = cross_validated_predictions(labels, probs, fold_of)
    cut_all, _ = best_threshold(labels, probs)
    result = {
        "run": Path(run_dir).name,
        "dev": list(dev_sets),
        "folds": folds,
        "documents": len(set(groups)),
        "fold_thresholds": cuts,
        "threshold_on_all_dev": cut_all,
        "sets": {},
    }
    for name in dev_sets:
        mask = set_of == name
        result["sets"][name] = {
            "at_0.5": scores(labels[mask], (probs[mask] >= 0.5).astype(int)),
            "cross_validated": scores(labels[mask], cv_predictions[mask]),
        }
    result["mean_macro_f1"] = {
        key: float(np.mean([result["sets"][name][key]["macro_f1"] for name in dev_sets]))
        for key in ["at_0.5", "cross_validated"]
    }
    print(f"{result['run']}: {folds} folds over {result['documents']} documents; cut-off on all dev "
          f"{cut_all:.3f} (per fold {min(cuts):.3f} to {max(cuts):.3f})")
    for name in [*dev_sets, "mean"]:
        values = result["mean_macro_f1"] if name == "mean" else {k: v["macro_f1"] for k, v in result["sets"][name].items()}
        print(f"   {name:14s} macro-F1 at 0.5 {values['at_0.5']:.4f}, cross-validated cut-off {values['cross_validated']:.4f}")
    write_json(Path(output_dir or common.RESULTS / "analysis") / f"threshold_cv_{result['run']}.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis", choices=["threshold", "cascade", "ensemble", "vote", "threshold-cv"])
    parser.add_argument("runs", nargs="*", help="run folder(s) in results/runs (or a path)")
    parser.add_argument("--family", nargs="+", action="append", metavar="RUN",
                        help="vote: the runs of one family (its seeds, or a prompted setting's French and German "
                             "runs); once per family")
    parser.add_argument("--sets", nargs="+", help="vote: the sets to vote on (default: every dev set that all "
                                                  "families predicted; a test set must be named)")
    parser.add_argument("--dev", nargs="+", help="where every choice is made (threshold: several sets are pooled)")
    parser.add_argument("--eval", help="where the choice is applied (threshold, cascade)")
    parser.add_argument("--folds", type=int, default=5, help="threshold-cv: number of folds of dev documents")
    parser.add_argument("--name", help="ensemble, vote: name of the new run folder (ensemble default: "
                                       "<setting>_ensemble<n>; a vote needs one)")
    parser.add_argument("--runs-dir", default=str(common.RESULTS / "runs"))
    parser.add_argument("--data-dir", help="default: data/processed (for the document groups)")
    parser.add_argument("--output-dir", help="default: results/analysis")
    args = parser.parse_args(argv)
    folder = lambda run: Path(run) if Path(run).exists() else Path(args.runs_dir) / run  # noqa: E731
    if args.analysis == "vote":
        if args.runs or not args.family:
            parser.error("vote takes its runs with --family, once per family")
        return vote_run([list(map(folder, family)) for family in args.family], args.name, args.sets, args.runs_dir)
    if not args.runs:
        parser.error(f"{args.analysis} needs at least one run")
    paths = list(map(folder, args.runs))
    if args.analysis == "ensemble":
        return ensemble_run(paths, args.name, args.runs_dir)
    if not args.dev:
        parser.error(f"{args.analysis} needs --dev")
    if args.analysis == "threshold-cv":
        return [threshold_cv_report(path, args.dev, args.folds, args.data_dir, args.output_dir) for path in paths]
    if not args.eval:
        parser.error(f"{args.analysis} needs --eval")
    if args.analysis == "threshold":
        return [threshold_report(path, args.dev, args.eval, args.data_dir, args.output_dir) for path in paths]
    if len(paths) != 2 or len(args.dev) != 1:
        parser.error("cascade needs two runs (ENCODER_RUN LLM_RUN) and one --dev set")
    return cascade_report(*paths, args.dev[0], args.eval, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
