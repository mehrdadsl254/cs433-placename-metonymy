"""Error analysis on dev: where mmBERT and the LLMs go wrong (counts only, no text).

For each dev set:
- errors per system: the share predicted metonymic, the metonymic recall, the
  literal false-positive rate and the invalid answers (their own error type).
  For mmBERT (5 seeds): the mean over seeds, and how many mentions all seeds get
  wrong (systematic) or only some do (seed noise);
- the same by slice: the kind of metonymy (org, loc, other), the period (before
  1900, from 1900), the name seen in French or German train or not, and a
  country or capital name or not. Slices give recall and false-positive rate
  with raw counts, never macro-F1 (it moves with the slice's share of metonymic
  mentions);
- agreement between mmBERT (majority of seeds) and each run, with the oracle
  (either is right: an upper bound, since picking the right one needs the gold label);
- the documents that move the macro-F1 difference (run minus mmBERT) the most
  when left out.

Run from the project2 folder (CPU, seconds):
    python scripts/error_analysis.py --runs RUN [RUN ...]
    python scripts/error_analysis.py --runs RUN [RUN ...] --without NZZ-1948-07-18-a-p0001

Results are printed and saved in results/analysis/error_analysis_dev[_without_<document>].json.
"""
import argparse
import re
from pathlib import Path

import numpy as np

import common
from common import load_examples, target_name, write_json
from context_study import macro_f1_rows, prediction_matrix

MMBERT = "encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64_seed"
SEEDS = [42, 123, 456, 789, 2025]
# Countries and capitals (French and German forms), as in the label audit of 29 Nov.
COUNTRY_OR_CAPITAL = set("""
france allemagne suisse angleterre italie russie autriche espagne belgique prusse turquie grèce chine japon
amérique etats-unis états-unis hollande portugal serbie bulgarie roumanie egypte égypte maroc pologne hongrie
suède norvège danemark bavière saxe grande-bretagne paris berlin londres rome vienne berne madrid pétersbourg
saint-pétersbourg constantinople washington bruxelles moscou
frankreich deutschland schweiz england italien russland rußland oesterreich österreich spanien belgien preussen
preußen türkei griechenland china japan amerika holland serbien bulgarien rumänien aegypten ägypten marokko polen
ungarn schweden norwegen dänemark bayern sachsen großbritannien grossbritannien london rom wien bern petersburg
konstantinopel brüssel moskau sowjetunion
""".split())


def short_name(run):
    """A readable system name from a run folder name."""
    name = re.sub(r"^llm_|_w64_seed42$|_hipe_(fr|de)_(dev|train)|-V4\.1-Flash-1017|-5\.3-Flash", "", Path(run).name)
    return name.replace("_retry8192", "").replace("16shot_similar", "k16sim")


def is_country_or_capital(name):
    name = name.lower()
    return name in COUNTRY_OR_CAPITAL or (name.endswith("s") and name[:-1] in COUNTRY_OR_CAPITAL)


def slices(examples, seen_names):
    """{slice name: boolean mask} over the examples."""
    labels = np.array([e["label"] for e in examples])
    kind = np.array([e.get("label_class", "") for e in examples])
    year = np.array([int(e.get("date", "1900")[:4]) for e in examples])
    names = [target_name(e) for e in examples]
    seen = np.array([n.lower() in seen_names for n in names])
    country = np.array([is_country_or_capital(n) for n in names])
    return {
        "all": np.ones(len(examples), dtype=bool),
        "metonymic-org": kind == "metonymic-org",
        "metonymic-loc": kind == "metonymic-loc",
        "metonymic-other": (labels == 1) & (kind != "metonymic-org") & (kind != "metonymic-loc"),
        "before 1900": year < 1900,
        "from 1900": year >= 1900,
        "name seen in train": seen,
        "name not seen in train": ~seen,
        "country or capital": country,
        "other place": ~country,
    }


def error_counts(labels, predictions):
    """Recall, false-positive rate and invalid answers of one prediction row (invalid = -1 = wrong)."""
    metonymic, literal = labels == 1, labels == 0
    return {
        "metonymic": int(metonymic.sum()),
        "literal": int(literal.sum()),
        "found": int((predictions[metonymic] == 1).sum()),
        "false_positives": int((predictions[literal] == 1).sum()),
        "invalid": int((predictions == -1).sum()),
        "predicted_metonymic": int((predictions == 1).sum()),
    }


def summary_row(labels, matrix):
    """Error counts averaged over the rows (seeds) of a prediction matrix, with recall and FP rate."""
    rows = [error_counts(labels, row) for row in matrix]
    mean = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
    mean["recall"] = mean["found"] / mean["metonymic"] if mean["metonymic"] else None  # None: no such mention
    mean["false_positive_rate"] = mean["false_positives"] / mean["literal"] if mean["literal"] else None
    return mean


def rate(value, digits):
    return "—" if value is None else f"{value:.{digits}f}"


def agreement(labels, mmbert_matrix, run_predictions):
    """Mentions right for both, only mmBERT (majority of seeds), only the run, or neither."""
    majority = (np.sum(mmbert_matrix == 1, axis=0) * 2 > len(mmbert_matrix)).astype(int)
    a, b = majority == labels, run_predictions == labels
    return {"both_right": int((a & b).sum()), "only_mmbert": int((a & ~b).sum()),
            "only_run": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum()),
            "oracle_accuracy": float((a | b).mean())}


def influential_documents(labels, documents, mmbert_matrix, run_predictions, top=3):
    """The documents whose removal moves macro-F1(run) - mean macro-F1(mmBERT) the most."""
    def difference(mask):
        return float(macro_f1_rows(labels[mask], run_predictions[None, mask])[0]
                     - macro_f1_rows(labels[mask], mmbert_matrix[:, mask]).mean())

    full = difference(np.ones(len(labels), dtype=bool))
    moves = [(difference(documents != d) - full, d) for d in np.unique(documents)]
    moves.sort(key=lambda item: -abs(item[0]))
    return {"difference": full, "largest_moves": [
        {"document": d, "difference_without": full + move, "mentions": int((documents == d).sum()),
         "metonymic": int(labels[documents == d].sum())} for move, d in moves[:top]]}


def analyse_set(set_name, mmbert, runs, seen_names, data_dir=None, without=None):
    examples = load_examples(set_name, data_dir)
    if without:
        examples = [e for e in examples if e["document"] != without]
    ids = [e["id"] for e in examples]
    labels = np.array([e["label"] for e in examples])
    documents = np.array([e["document"] for e in examples])
    mmbert_matrix = prediction_matrix(mmbert, set_name, ids)
    systems = {"mmBERT (5 seeds)": mmbert_matrix}
    for run in runs:
        if (run / f"predictions_{set_name}.jsonl").exists():
            systems[short_name(run)] = prediction_matrix([run], set_name, ids)
    wrong = (mmbert_matrix != labels).sum(axis=0)
    result = {
        "mentions": len(examples),
        "metonymic": int(labels.sum()),
        "mmbert_systematic_errors": int((wrong == len(mmbert_matrix)).sum()),
        "mmbert_seed_noise": int(((wrong > 0) & (wrong < len(mmbert_matrix))).sum()),
        "slices": {},
        "agreement": {},
        "influential_documents": {},
    }
    for slice_name, mask in slices(examples, seen_names).items():
        if mask.any():
            result["slices"][slice_name] = {name: summary_row(labels[mask], matrix[:, mask])
                                            for name, matrix in systems.items()}
    for name, matrix in systems.items():
        if not name.startswith("mmBERT"):
            result["agreement"][name] = agreement(labels, mmbert_matrix, matrix[0])
            result["influential_documents"][name] = influential_documents(labels, documents, mmbert_matrix, matrix[0])
    return result


def print_set(set_name, result):
    print(f"\n=== {set_name}: {result['mentions']} mentions, {result['metonymic']} metonymic. mmBERT: "
          f"{result['mmbert_systematic_errors']} wrong for every seed, {result['mmbert_seed_noise']} for some seeds")
    for slice_name, systems in result["slices"].items():
        first = next(iter(systems.values()))
        print(f"  {slice_name} ({first['metonymic']:.0f} metonymic, {first['literal']:.0f} literal): recall / FP rate")
        for name, row in systems.items():
            invalid = f", {row['invalid']:.0f} invalid" if row["invalid"] else ""
            print(f"     {rate(row['recall'], 2)} ({row['found']:.1f}) / {rate(row['false_positive_rate'], 3)} "
                  f"({row['false_positives']:.1f}){invalid}  {name}")
    print("  agreement with mmBERT (majority of seeds): both right / only mmBERT / only run / both wrong; oracle")
    for name, row in result["agreement"].items():
        print(f"     {row['both_right']} / {row['only_mmbert']} / {row['only_run']} / {row['both_wrong']}; "
              f"{row['oracle_accuracy']:.3f}  {name}")
    print("  documents that move macro-F1(run) - macro-F1(mmBERT) the most when left out")
    for name, row in result["influential_documents"].items():
        moves = ", ".join(f"{m['document']} ({m['mentions']} mentions, {m['metonymic']} met) -> "
                          f"{m['difference_without']:+.3f}" for m in row["largest_moves"])
        print(f"     {row['difference']:+.3f}; without: {moves}  {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="runs to analyse next to mmBERT (each on its own)")
    parser.add_argument("--mmbert", nargs="+", help=f"the mmBERT seed runs (default: {MMBERT}<seed>)")
    parser.add_argument("--sets", nargs="+", default=["hipe_fr_dev", "hipe_de_dev"])
    parser.add_argument("--without", metavar="DOCUMENT", help="leave this document out")
    parser.add_argument("--runs-dir", default=str(common.RESULTS / "runs"))
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--output", help="default: results/analysis/error_analysis_dev[_without_<document>].json")
    args = parser.parse_args(argv)
    if any(name.endswith("_test") for name in args.sets):
        raise SystemExit("this error analysis is for dev sets only")
    folder = lambda run: Path(run) if Path(run).exists() else Path(args.runs_dir) / run  # noqa: E731
    mmbert = [folder(run) for run in (args.mmbert or [f"{MMBERT}{seed}" for seed in SEEDS])]
    runs = [folder(run) for run in args.runs]
    seen_names = {target_name(e).lower() for name in ["hipe_fr_train", "hipe_de_train"]
                  for e in load_examples(name, args.data_dir)}
    results = {"mmbert": [m.name for m in mmbert], "runs": [r.name for r in runs], "without": args.without, "sets": {}}
    for set_name in args.sets:
        results["sets"][set_name] = analyse_set(set_name, mmbert, runs, seen_names, args.data_dir, args.without)
        print_set(set_name, results["sets"][set_name])
    suffix = f"_without_{args.without}" if args.without else ""
    output = Path(args.output or common.RESULTS / "analysis" / f"error_analysis_dev{suffix}.json")
    write_json(output, results)
    print(f"\nSaved {output}")
    return results


if __name__ == "__main__":
    main()
