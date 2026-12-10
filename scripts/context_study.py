"""Context-window study: mmBERT trained and evaluated with 32, 64 or 128 tokens
of context on each side of the place name, all other settings fixed.

Reads the runs named <prefix>_w<window>_seed<seed> and writes to
results/context_study/:
- windows.csv: per window and dev set, the mean, standard deviation and
  per-seed macro-F1, metonymic precision/recall/F1, minutes and peak memory;
- differences.json: for each pair of windows, the difference in macro-F1
  averaged over seeds, with a 95% interval from a paired bootstrap that
  resamples whole documents (the same draw for both windows);
- context_windows.png / .pdf: dev macro-F1 against the window, per language.

    python scripts/context_study.py
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

import common
from common import load_examples
from summarize_runs import prediction_value, read_predictions

DEFAULT_PREFIX = "encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean"
SETS = ["hipe_fr_dev", "hipe_de_dev"]
NAMES = {"hipe_fr_dev": "French", "hipe_de_dev": "German", "hipe_en_dev": "English"}
# Categorical slots 1-3 of the dataviz reference palette (light mode).
COLORS = {"hipe_fr_dev": "#2a78d6", "hipe_de_dev": "#eb6834", "hipe_en_dev": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def find_runs(runs_dir, prefix=DEFAULT_PREFIX):
    """{window: {seed: run folder}} for the finished runs named <prefix>_w<window>_seed<seed>."""
    pattern = re.compile(re.escape(prefix) + r"_w(\d+)_seed(\d+)$")
    runs = {}
    for folder in sorted(Path(runs_dir).iterdir()):
        match = pattern.match(folder.name)
        if match and (folder / "metrics.json").exists():
            runs.setdefault(int(match.group(1)), {})[int(match.group(2))] = folder
    return runs


def macro_f1_rows(labels, predictions):
    """Macro-F1 of each row of a (runs x mentions) prediction matrix, as common.scores computes it."""
    labels = np.asarray(labels)[None, :]
    predictions = np.atleast_2d(np.asarray(predictions))
    zeros = np.zeros(len(predictions))
    f1 = []
    for value in (0, 1):
        true_positives = ((predictions == value) & (labels == value)).sum(axis=1)
        predicted = (predictions == value).sum(axis=1)
        actual = np.broadcast_to((labels == value).sum(axis=1), predicted.shape)
        precision = np.divide(true_positives, predicted, out=zeros.copy(), where=predicted > 0)
        recall = np.divide(true_positives, actual, out=zeros.copy(), where=actual > 0)
        total = precision + recall
        f1.append(np.divide(2 * precision * recall, total, out=zeros.copy(), where=total > 0))
    return (f1[0] + f1[1]) / 2


def bootstrap_differences(labels, groups, predictions_a, predictions_b, n_samples=2000, seed=0):
    """The seed-averaged macro-F1 difference B minus A on all mentions, and on each bootstrap draw.

    predictions_a and predictions_b are (seeds x mentions) on the same mentions.
    Mentions of one document are drawn together, and both systems get the same
    draw. Returns (difference on all mentions, differences of the draws).
    """
    labels = np.asarray(labels)
    a = np.atleast_2d(np.asarray(predictions_a))
    b = np.atleast_2d(np.asarray(predictions_b))
    full = float(macro_f1_rows(labels, b).mean() - macro_f1_rows(labels, a).mean())
    _, group_index = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(group_index, kind="stable")
    members = np.split(order, np.flatnonzero(np.diff(group_index[order])) + 1)
    rng = np.random.default_rng(seed)
    differences = np.empty(n_samples)
    for draw in range(n_samples):
        rows = np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))])
        differences[draw] = (
            macro_f1_rows(labels[rows], b[:, rows]).mean() - macro_f1_rows(labels[rows], a[:, rows]).mean()
        )
    return full, differences


def paired_bootstrap(labels, groups, predictions_a, predictions_b, n_samples=2000, seed=0):
    """Seed-averaged macro-F1 of B minus that of A, with a 95% interval.

    predictions_a and predictions_b are (seeds x mentions) on the same mentions.
    Mentions of one document are drawn together, and both windows get the same
    draw. Returns (difference on all mentions, low, high, share of draws where B wins).
    """
    full, differences = bootstrap_differences(labels, groups, predictions_a, predictions_b, n_samples, seed)
    low, high = np.percentile(differences, [2.5, 97.5])
    return full, float(low), float(high), float(np.mean(differences > 0))


def prediction_matrix(folders, set_name, ids):
    """(seeds x mentions) predictions in the order of ids; stops if a run misses a mention."""
    matrix = []
    for folder in folders:
        rows = read_predictions(folder, set_name)
        missing = [i for i in ids if i not in rows]
        if missing:
            raise SystemExit(f"{folder.name} has no prediction for {len(missing)} mentions of {set_name}")
        matrix.append([prediction_value(rows[i]) for i in ids])  # -1 = invalid, counted as wrong
    return np.array(matrix)


def window_row(window, set_name, seeds, folders, f1):
    metrics = [json.loads((folder / "metrics.json").read_text()) for folder in folders]
    results = [m["sets"][set_name] for m in metrics]
    for seed, value, result in zip(seeds, f1, results):
        if abs(value - result["macro_f1"]) > 1e-6:
            print(f"warning: seed {seed}, window {window}, {set_name}: recomputed macro-F1 {value:.4f} "
                  f"differs from metrics.json {result['macro_f1']:.4f}")

    def mean(key):
        return round(float(np.mean([r[key] for r in results])), 4)

    return {
        "window": window,
        "set": set_name,
        "runs": len(seeds),
        "seeds": " ".join(map(str, seeds)),
        "macro_f1_mean": round(float(np.mean(f1)), 4),
        "macro_f1_sd": round(float(np.std(f1, ddof=1)) if len(f1) > 1 else 0.0, 4),
        "macro_f1_per_seed": " ".join(f"{v:.4f}" for v in f1),
        "precision_metonymic": mean("precision_metonymic"),
        "recall_metonymic": mean("recall_metonymic"),
        "f1_metonymic": mean("f1_metonymic"),
        "train_minutes": round(float(np.mean([m["train_seconds"] for m in metrics])) / 60, 1),
        "peak_memory_gb": round(max(m["peak_memory_mb"] for m in metrics) / 1024, 1),
        "train_tokens_mean": round(metrics[0]["tokens"]["train"]["mean"]),
        "train_tokens_max": metrics[0]["tokens"]["train"]["max"],
    }


def plot(table, sets, path):
    """Dev macro-F1 against the window: seed dots, mean with a +-1 sd bar, one line per language."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    windows = sorted({row["window"] for row in table})
    x = np.arange(len(windows))
    values = [float(v) for row in table for v in row["macro_f1_per_seed"].split()]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    for k, set_name in enumerate(sets):
        rows = sorted((row for row in table if row["set"] == set_name), key=lambda row: row["window"])
        offset = (k - (len(sets) - 1) / 2) * 0.12  # side by side, so the bars do not overlap
        color = COLORS.get(set_name, "#6250d6")
        for j, row in enumerate(rows):
            seeds = [float(v) for v in row["macro_f1_per_seed"].split()]
            # Seed dots just right of their bar, so dots and bar do not cover each other.
            ax.scatter(np.full(len(seeds), x[j] + offset + 0.045), seeds, s=16, color=color, alpha=0.35,
                       linewidths=0, zorder=2)
        means = [row["macro_f1_mean"] for row in rows]
        ax.errorbar(x[: len(rows)] + offset, means, yerr=[row["macro_f1_sd"] for row in rows], color=color,
                    linewidth=1.5, elinewidth=1.2, capsize=0, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3, label=NAMES.get(set_name, set_name))
        ax.annotate(NAMES.get(set_name, set_name), xy=(x[len(rows) - 1] + offset, means[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xticks(x, [str(w) for w in windows])
    ax.set_xlim(-0.4, len(windows) - 0.35)
    ax.set_ylim(min(values) - 0.02, max(values) + 0.04)
    ax.set_xlabel("Context tokens on each side of the place name", color=MUTED)
    ax.set_ylabel("Dev macro-F1", color=MUTED)
    ax.set_title("mmBERT on HIPE dev by context size (mean ± sd over seeds; dots = seeds)",
                 loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9994")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=len(sets))
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix))
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Context-window study of the encoder runs.")
    parser.add_argument("--runs-dir", default=str(common.ROOT / "results" / "runs"))
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="run name before _w<window>_seed<seed>")
    parser.add_argument("--sets", nargs="+", default=SETS, help="dev sets (never test sets here)")
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--output", default=str(common.ROOT / "results" / "context_study"))
    parser.add_argument("--samples", type=int, default=2000, help="bootstrap draws")
    args = parser.parse_args(argv)
    if any(name.endswith("_test") for name in args.sets):
        raise SystemExit("this study chooses settings: use dev sets only")

    runs = find_runs(args.runs_dir, args.prefix)
    windows = sorted(runs)
    if len(windows) < 2:
        raise SystemExit(f"need runs for at least two windows, found: {windows}")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    table, differences = [], []
    for set_name in args.sets:
        examples = load_examples(set_name, args.data_dir)
        ids = [example["id"] for example in examples]
        groups = [example["group"] for example in examples]
        labels = np.array([example["label"] for example in examples])
        matrices = {}
        for window in windows:
            seeds = sorted(runs[window])
            folders = [runs[window][seed] for seed in seeds]
            matrix = prediction_matrix(folders, set_name, ids)
            matrices[window] = dict(zip(seeds, matrix))
            table.append(window_row(window, set_name, seeds, folders, macro_f1_rows(labels, matrix)))
        for i, window_a in enumerate(windows):
            for window_b in windows[i + 1 :]:
                seeds = sorted(set(matrices[window_a]) & set(matrices[window_b]))
                a = np.array([matrices[window_a][seed] for seed in seeds])
                b = np.array([matrices[window_b][seed] for seed in seeds])
                full, low, high, share = paired_bootstrap(labels, groups, a, b, args.samples)
                differences.append({
                    "set": set_name, "from": window_a, "to": window_b, "seeds": seeds,
                    "difference": round(full, 4), "low": round(low, 4), "high": round(high, 4),
                    "share_better": round(share, 3), "interval_excludes_zero": bool(low > 0 or high < 0),
                })

    with open(output / "windows.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    common.write_json(output / "differences.json", differences)
    plot(table, args.sets, output / "context_windows")

    print("Dev macro-F1 by context window (mean ± sd over seeds):")
    for row in table:
        print(f"  {row['set']:12} w{row['window']:<4} {row['macro_f1_mean']:.3f} ± {row['macro_f1_sd']:.3f} "
              f"({row['runs']} seeds; metonymic P {row['precision_metonymic']:.2f} R {row['recall_metonymic']:.2f} "
              f"F1 {row['f1_metonymic']:.2f}; {row['train_minutes']} min/run, {row['peak_memory_gb']} GB)")
    print("Paired bootstrap over documents (seed-averaged macro-F1, later window minus earlier):")
    for d in differences:
        mark = "interval excludes 0" if d["interval_excludes_zero"] else "interval includes 0"
        print(f"  {d['set']:12} w{d['from']} -> w{d['to']}: {d['difference']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}], "
              f"better in {d['share_better']:.0%} of draws, {len(d['seeds'])} seeds, {mark}")
    print(f"Saved {output / 'windows.csv'}, {output / 'differences.json'} and {output / 'context_windows.png'} (.pdf)")
    return table, differences


if __name__ == "__main__":
    main()
