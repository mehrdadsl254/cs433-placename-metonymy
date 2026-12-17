"""Three simple baselines.

Run from the project2 folder (after scripts/prepare_data.py):
    python3 scripts/baselines.py              English benchmarks (below)
    python3 scripts/baselines.py --hipe fr    HIPE French: train on train, choose on dev
    python3 scripts/baselines.py --hipe fr --final-test    also score the test set (final only)

Baselines:
    always literal   predicts literal for every mention (the majority class
                     of every training set here)
    name only        the label the place name had most often in the training
                     set (unseen names get the training majority label)
    context words    logistic regression on the words around the place name;
                     the place name itself is not used

English mode: each baseline is trained on ReLocaR, SemEval and CoNLL in turn
and tested on every test set. The L2 penalty of "context words" is chosen on
the "val" subset of the training set; the model is then trained again on the
whole training set. The SemEval test set is scored twice: with its own labels
and with the ReLocaR-style second label ("semeval_test_relocar"). Results:
results/baselines.csv (scores with 95% intervals) and results/flip_test.csv
(the 108 SemEval test sentences whose label depends on the definition).

HIPE mode: trained on hipe_<language>_train, the penalty chosen on
hipe_<language>_dev, as the lab's shared rules ask. Results:
results/baselines_hipe_<language>.csv.
"""
import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

import common
from common import bootstrap_interval, load_examples, scores, target_name

TRAIN_SETS = ["relocar", "semeval", "conll"]
# The HIPE English test file is not used yet: we wait until the lab agrees
# that dev and test may both serve as test data.
TEST_SETS = [
    "relocar_test",
    "conll_test",
    "semeval_test",
    "semeval_test_relocar",
    "hipe_en_dev",
]
WINDOW = 5  # words on each side of the place name
MIN_COUNT = 2  # a feature must appear in at least 2 training mentions
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1]  # L2 penalties tried on the val subset


def labels(examples):
    return np.array([example["label"] for example in examples])


def load_test_set(name, data_dir=None):
    if name == "semeval_test_relocar":
        return [
            dict(example, label=example["label_relocar"])
            for example in load_examples("semeval_test", data_dir)
        ]
    return load_examples(name, data_dir)


# ---------- Baseline 0: always literal ----------


def predict_always_literal(examples):
    return np.zeros(len(examples), dtype=int)


# ---------- Baseline 1: name only ----------


def normalise_name(example):
    """'the U.S.' -> 'us', "Britain's" -> 'britain'."""
    name = target_name(example).lower().replace("’", "'")
    name = re.sub(r"'s$", "", name).replace(".", "")
    words = re.sub(r"[^a-z0-9]", " ", name).split()
    if words and words[0] == "the":
        words = words[1:]
    return " ".join(words)


def train_name_only(examples):
    """Majority label of each place name; ties count as literal."""
    counts = defaultdict(Counter)
    for example in examples:
        counts[normalise_name(example)][example["label"]] += 1
    table = {name: int(count[1] > count[0]) for name, count in counts.items()}
    majority = int(labels(examples).mean() > 0.5)
    return table, majority


def predict_name_only(model, examples):
    table, majority = model
    return np.array([table.get(normalise_name(example), majority) for example in examples])


# ---------- Baseline 2: context words + logistic regression ----------


def clean_word(word):
    """Lower case without surrounding punctuation; punctuation alone stays."""
    return word.lower().strip(".,;:!?\"'`()[]") or word


def context_features(example):
    """Words around the place name, without the place name itself."""
    tokens, start, end = example["tokens"], example["start"], example["end"]
    left = [clean_word(word) for word in tokens[max(0, start - WINDOW) : start]]
    right = [clean_word(word) for word in tokens[end : end + WINDOW]]
    features = {f"word={word}" for word in left + right}
    for distance in (1, 2):
        features.add(f"left{distance}=" + (left[-distance] if len(left) >= distance else "<start>"))
        features.add(f"right{distance}=" + (right[distance - 1] if len(right) >= distance else "<end>"))
    # Possessive "'s" may be glued to the name ("Suriname's") or a separate word.
    following = tokens[end].lower() if end < len(tokens) else ""
    if tokens[end - 1].lower().endswith("'s") or following in ("'s", "’s"):
        features.add("possessive")
    return features


def build_vocabulary(examples):
    counts = Counter(feature for example in examples for feature in context_features(example))
    kept = sorted(feature for feature, count in counts.items() if count >= MIN_COUNT)
    return {feature: column for column, feature in enumerate(kept)}


def feature_matrix(examples, vocabulary):
    """Sparse 0/1 matrix: one row per mention, one column per feature."""
    rows, columns = [], []
    for row, example in enumerate(examples):
        for feature in context_features(example):
            if feature in vocabulary:
                rows.append(row)
                columns.append(vocabulary[feature])
    return sparse.csr_matrix(
        (np.ones(len(rows)), (rows, columns)), shape=(len(examples), len(vocabulary))
    )


def fit_logistic(x, y, lambda_):
    """Logistic regression with an L2 penalty (the bias is not penalised).

    Literal and metonymic mentions get equal total weight, so the model is
    not pushed towards the majority class of its training set.
    """
    positive = y.sum()
    weights = np.where(y == 1, 1 / (2 * positive), 1 / (2 * (len(y) - positive)))

    def loss_and_gradient(w):
        z = x @ w[1:] + w[0]
        loss = np.sum(weights * (np.logaddexp(0, z) - y * z)) + lambda_ * w[1:] @ w[1:]
        error = weights * (expit(z) - y)
        gradient = np.concatenate([[error.sum()], x.T @ error + 2 * lambda_ * w[1:]])
        return loss, gradient

    result = minimize(loss_and_gradient, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    return result.x


def fit_context_model(examples, lambda_):
    vocabulary = build_vocabulary(examples)
    w = fit_logistic(feature_matrix(examples, vocabulary), labels(examples), lambda_)
    return vocabulary, w


def predict_context(model, examples):
    vocabulary, w = model
    z = feature_matrix(examples, vocabulary) @ w[1:] + w[0]
    return (z >= 0).astype(int)


def train_context_model(examples, selection=None):
    """Choose the penalty, then return the model trained on all examples.

    Without a selection set, the penalty is chosen on the "val" subset of the
    examples (English benchmarks). With one (a dev set), the models are
    trained on all examples and the penalty is chosen on the selection set.
    """
    if selection is None:
        fit = [example for example in examples if example["subset"] == "fit"]
        val = [example for example in examples if example["subset"] == "val"]
    else:
        fit, val = examples, selection
    best_lambda, best_f1 = None, -1.0
    for lambda_ in LAMBDAS:
        model = fit_context_model(fit, lambda_)
        f1 = scores(labels(val), predict_context(model, val))["macro_f1"]
        print(f"   context words, lambda {lambda_:g}: {'val' if selection is None else 'dev'} macro-F1 {f1:.3f}")
        if f1 > best_f1:
            best_lambda, best_f1 = lambda_, f1
    print(f"   chosen lambda {best_lambda:g}")
    return fit_context_model(examples, best_lambda), best_lambda


# ---------- Evaluation ----------


def evaluate(train_name, model_name, predict, test_sets, settings=""):
    """Scores with 95% intervals on every test set."""
    rows = []
    for test_name, test in test_sets.items():
        y = labels(test)
        p = predict(test)
        result = scores(y, p)
        low, high = bootstrap_interval(y, p, [example["group"] for example in test])
        rows.append(
            {
                "train": train_name,
                "model": model_name,
                "settings": settings,
                "test": test_name,
                "mentions": len(test),
                "metonymic": int(y.sum()),
                "macro_f1": round(result["macro_f1"], 4),
                "macro_f1_low": round(low, 4),
                "macro_f1_high": round(high, 4),
                "f1_metonymic": round(result["f1_metonymic"], 4),
                "accuracy": round(result["accuracy"], 4),
            }
        )
    return rows


def flip_test(train_name, model_name, predict, semeval_test):
    """Share of the definition-dependent sentences predicted metonymic.

    These sentences are literal under SemEval rules and metonymic under the
    ReLocaR-style label (or the other way round).
    """
    flipped = [example for example in semeval_test if example["label"] != example["label_relocar"]]
    other = [example for example in semeval_test if example["label"] == example["label_relocar"]]
    predictions = predict(flipped)
    return {
        "train": train_name,
        "model": model_name,
        "sentences": len(flipped),
        "metonymic_under_semeval_label": int(sum(e["label"] for e in flipped)),
        "metonymic_under_relocar_label": int(sum(e["label_relocar"] for e in flipped)),
        "predicted_metonymic": int(predictions.sum()),
        "share_predicted_metonymic": round(float(predictions.mean()), 4),
        # For comparison: the sentences where both definitions agree.
        "other_sentences": len(other),
        "share_metonymic_other_gold": round(float(np.mean([e["label"] for e in other])), 4),
        "share_predicted_metonymic_other": round(float(predict(other).mean()), 4),
    }


def save_csv(rows, name, directory=None):
    directory = Path(directory or common.RESULTS)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows):
    """Macro-F1 [95% interval]: one line per model, one column per test set."""
    print(f"\nMacro-F1 [95% interval]. Columns: {', '.join(TEST_SETS)}")
    print_rows(rows)


def print_rows(rows):
    lines = defaultdict(list)
    for row in rows:
        lines[row["train"], row["model"]].append(
            f"{row['macro_f1']:.2f} [{row['macro_f1_low']:.2f}-{row['macro_f1_high']:.2f}]"
        )
    for (train_name, model_name), cells in lines.items():
        print(f"{train_name:14s} {model_name:15s} " + "  ".join(cells))


def run_hipe(language, final_test=False, data_dir=None, output_dir=None, extra_test=()):
    """HIPE: train on the training split, choose on dev, score dev (and test, and the extra test sets)."""
    train = load_examples(f"hipe_{language}_train", data_dir)
    dev = load_examples(f"hipe_{language}_dev", data_dir)
    sets = {f"hipe_{language}_dev": dev}
    if final_test:
        sets[f"hipe_{language}_test"] = load_examples(f"hipe_{language}_test", data_dir)
    for set_name in extra_test:  # e.g. impresso_fr_test, the new test set built by Group 3
        sets[set_name] = load_examples(set_name, data_dir)
    name = f"hipe_{language}_train"
    print(f"Training set {name}: {len(train)} mentions")
    name_model = train_name_only(train)
    context_model, lambda_ = train_context_model(train, selection=dev)
    rows = evaluate("-", "always literal", predict_always_literal, sets)
    rows += evaluate(name, "name only", lambda examples: predict_name_only(name_model, examples), sets)
    rows += evaluate(
        name, "context words", lambda examples: predict_context(context_model, examples), sets, f"lambda={lambda_:g}"
    )
    target = Path(output_dir or common.RESULTS) / f"baselines_hipe_{language}.csv"
    save_csv(rows, target.name, target.parent)
    print(f"\nMacro-F1 [95% interval by document]. Columns: {', '.join(sets)}")
    print_rows(rows)
    print(f"\nSaved {target}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hipe", choices=["fr", "de"], help="HIPE language (default: English benchmarks)")
    parser.add_argument("--final-test", action="store_true", help="HIPE: also score the test set (final only)")
    parser.add_argument("--extra-test", nargs="*", default=[], help="HIPE: more test sets to score (final only)")
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--output-dir", help="default: results")
    args = parser.parse_args(argv)
    if args.hipe:
        return run_hipe(args.hipe, args.final_test, args.data_dir, args.output_dir, args.extra_test)
    return run_english(args.data_dir, args.output_dir)


def run_english(data_dir=None, output_dir=None):
    test_sets = {name: load_test_set(name, data_dir) for name in TEST_SETS}
    semeval_test = test_sets["semeval_test"]
    rows = evaluate("-", "always literal", predict_always_literal, test_sets)
    flips = [flip_test("-", "always literal", predict_always_literal, semeval_test)]

    for train_name in TRAIN_SETS:
        train = load_examples(f"{train_name}_train", data_dir)
        print(f"\nTraining set {train_name}: {len(train)} mentions")
        name_model = train_name_only(train)
        context_model, lambda_ = train_context_model(train)
        predictors = {
            "name only": (lambda examples: predict_name_only(name_model, examples), ""),
            "context words": (
                lambda examples: predict_context(context_model, examples),
                f"lambda={lambda_:g}",
            ),
        }
        for model_name, (predict, settings) in predictors.items():
            rows += evaluate(train_name, model_name, predict, test_sets, settings)
            flips.append(flip_test(train_name, model_name, predict, semeval_test))

    save_csv(rows, "baselines.csv", output_dir)
    save_csv(flips, "flip_test.csv", output_dir)
    print_table(rows)
    print(f"\nFlip test: {flips[0]['sentences']} SemEval test sentences whose label depends on the definition")
    for flip in flips:
        print(
            f"{flip['train']:8s} {flip['model']:15s} predicted metonymic: "
            f"{flip['predicted_metonymic']:3d} ({100 * flip['share_predicted_metonymic']:.0f}%)"
        )
    folder = Path(output_dir or common.RESULTS)
    print(f"\nSaved {folder / 'baselines.csv'} and {folder / 'flip_test.csv'}")
    return rows, flips


if __name__ == "__main__":
    main()
