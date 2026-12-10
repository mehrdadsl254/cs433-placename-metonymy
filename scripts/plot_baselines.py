"""Draw results/baselines_summary.png from the saved baseline results (no training).

Run from the project2 folder (after scripts/baselines.py):
    python3 scripts/plot_baselines.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS  # noqa: E402

TRAIN = [("relocar", "ReLocaR"), ("semeval", "SemEval"), ("conll", "CoNLL")]
TEST = [
    ("relocar_test", "ReLocaR"),
    ("conll_test", "CoNLL"),
    ("semeval_test", "SemEval"),
    ("semeval_test_relocar", "SemEval,\nReLocaR rule"),
    ("hipe_en_dev", "HIPE English\ndev"),
]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def read_rows(name):
    with (RESULTS / name).open() as file:
        return list(csv.DictReader(file))


def cross_benchmark(ax):
    """Macro-F1 of the context-words model: rows = training set, columns = test set."""
    rows = read_rows("baselines.csv")
    value = {(row["train"], row["model"], row["test"]): float(row["macro_f1"]) for row in rows}
    labels = [name for _, name in TRAIN] + ["always literal"]
    matrix = np.array(
        [[value[train, "context words", test] for test, _ in TEST] for train, _ in TRAIN]
        + [[value["-", "always literal", test] for test, _ in TEST]]
    )
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    ax.imshow(matrix, cmap=cmap, vmin=0.3, vmax=0.9, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            dark_cell = matrix[i, j] >= 0.6
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if dark_cell else INK)
    ax.set_xticks(range(len(TEST)), [name for _, name in TEST], fontsize=8)
    ax.set_yticks(range(len(labels)), [f"trained on {name}" for name in labels[:-1]] + labels[-1:], fontsize=8)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("a) Macro-F1 of the context-words baseline, by test set", fontsize=9, loc="left", pad=28)


def flip_test(ax):
    """Share predicted metonymic: definition-dependent sentences vs the rest."""
    rows = {row["train"]: row for row in read_rows("flip_test.csv") if row["model"] == "context words"}
    any_row = next(iter(rows.values()))
    x = np.arange(len(TRAIN))
    width = 0.36
    flipped = [100 * float(rows[train]["share_predicted_metonymic"]) for train, _ in TRAIN]
    other = [100 * float(rows[train]["share_predicted_metonymic_other"]) for train, _ in TRAIN]
    bars_flip = ax.bar(x - width / 2 - 0.01, flipped, width, color=BLUE,
                       label=f"{any_row['sentences']} sentences whose label depends on the definition")
    bars_other = ax.bar(x + width / 2 + 0.01, other, width, color=ORANGE,
                        label=f"{any_row['other_sentences']} other SemEval test sentences")
    for bars in (bars_flip, bars_other):
        ax.bar_label(bars, labels=[f"{bar.get_height():.0f}%" for bar in bars], fontsize=8, padding=2, color=INK)
    # What a model that follows each rule would answer on the 108 sentences.
    semeval_rule = 100 * int(any_row["metonymic_under_semeval_label"]) / int(any_row["sentences"])
    relocar_rule = 100 * int(any_row["metonymic_under_relocar_label"]) / int(any_row["sentences"])
    # Reference lines, labelled to the right of the last bar so no bar hides them.
    for level, text in [(semeval_rule, "SemEval rule"), (relocar_rule, "ReLocaR rule")]:
        ax.axhline(level, color=MUTED, linewidth=1, linestyle="--")
        ax.text(len(TRAIN) - 0.55, level, f"{text}:\n{level:.0f}%", fontsize=7.5, color=MUTED,
                ha="left", va="center", backgroundcolor="#fcfcfb")
    ax.set_xlim(-0.6, len(TRAIN) + 0.1)
    ax.set_xticks(x, [name for _, name in TRAIN], fontsize=8)
    ax.set_xlabel("Training set", fontsize=8, color=MUTED)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Predicted metonymic (%)", fontsize=8)
    ax.tick_params(axis="y", labelsize=8, colors=MUTED)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    ax.set_title("b) Flip test on the SemEval test set (context-words baseline)", fontsize=9, loc="left")


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    cross_benchmark(left)
    flip_test(right)
    fig.tight_layout()
    path = RESULTS / "baselines_summary.png"
    fig.savefig(path, dpi=200, facecolor="#fcfcfb")
    print("Saved", path)


if __name__ == "__main__":
    main()
