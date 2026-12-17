"""Figures of the report, from the saved results (no model is run).

Run from the project2 folder:
    python report/make_figures.py
writes report/figures/path.pdf and report/figures/precision_recall.pdf.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
BLUE, ORANGE, GRAY = "#2a6ebb", "#d9822b", "#8a8f98"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"]})  # the paper's font


def test_table():
    with (ROOT / "results/analysis/test_table.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    table = {row["run"]: row for row in rows if row["family"] != "baseline"}
    table.update({row["system"]: row for row in rows if row["family"] == "baseline"})
    return table


def thinking(kind, key):
    """Mean over French and German test of a metric of a Qwen3-8B thinking run."""
    values = []
    for language in ("fr", "de"):
        shots = "zeroshot" if kind == "zeroshot" else f"16shot_hipe_{language}_train_similar"
        run = ROOT / f"results/runs/llm_Qwen3-8B_hipe_{language}_dev_{shots}_think_w64_final_seed42/metrics.json"
        values.append(json.loads(run.read_text())["sets"][f"hipe_{language}_test"][key])
    return sum(values) / 2


def path_figure(table):
    q = "llm_Qwen3-8B_"
    lora = "llm_Qwen3-8B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train"
    rows = [  # (label, test macro-F1, colour)
        ("Always literal", float(table["always literal"]["test_mean"]), GRAY),
        ("Context words + LR", float(table["context words"]["test_mean"]), GRAY),
        ("Qwen3-8B, 0 examples", float(table[q + "hipe_L_dev_zeroshot_w64"]["test_mean"]), ORANGE),
        ("0 ex., GLM instruction", float(table[q + "hipe_L_dev_zeroshot_inst-GLM-5.3-Flash_Qwen3-8B_seed42_w64"]["test_mean"]), ORANGE),
        ("16 similar examples", float(table[q + "hipe_L_dev_16shot_hipe_L_train_similar_w64"]["test_mean"]), ORANGE),
        ("16 ex. + reasoning", thinking("16", "macro_f1"), ORANGE),
        ("GLM-5.3 API, 16 ex.", float(table["llm_GLM-5.3-Flash_hipe_L_dev_16shot_hipe_L_train_similar_defnarrow_retry8192_w64"]["test_mean"]), ORANGE),
        ("Qwen3-8B LoRA", float(table[lora + "_w64"]["test_mean"]), BLUE),
        ("LoRA + English data", float(table[lora + "+relocar_train+conll_train_clean_w64"]["test_mean"]), BLUE),
        ("mmBERT (5 seeds)", float(table["encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64"]["test_mean"]), BLUE),
    ]
    # Dots, not bars: the axis does not start at 0, and a bar's length would then exaggerate gaps.
    fig, ax = plt.subplots(figsize=(3.03, 1.7))
    labels, values, colours = zip(*rows)
    y = list(range(len(rows)))[::-1]
    for yi in y:
        ax.axhline(yi, color="#ececec", lw=0.5, zorder=0)
    ax.axvline(values[-1], color=BLUE, lw=0.7, ls="--", zorder=1)
    ax.scatter(values, y, s=26, c=colours, edgecolor="white", linewidth=0.6, zorder=3)
    for yi, value in zip(y, values):
        ax.text(value + 0.014, yi, f"{value:.3f}", va="center", fontsize=6.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0.35, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("Test macro-F1, mean of FR and DE", fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for colour, name in ((GRAY, "baseline"), (ORANGE, "prompted"), (BLUE, "fine-tuned")):
        ax.scatter([], [], s=20, color=colour, label=name)
    ax.legend(loc="lower left", frameon=False, fontsize=6.5, handletextpad=0.1, borderaxespad=0.2, labelspacing=0.25)
    fig.subplots_adjust(left=0.33, right=0.97, top=0.99, bottom=0.2)
    fig.savefig(OUT / "path.pdf")


def precision_recall_figure():
    with (ROOT / "results/analysis/test_precision_recall.csv").open(encoding="utf-8-sig") as handle:
        rows = {row["system"]: row for row in csv.DictReader(handle)}
    points = [  # (label, system name in the CSV, colour, label offset)
        ("mmBERT", "mmBERT main", BLUE, (-36, 3)),
        ("Qwen3-8B LoRA", "Qwen3-8B LoRA", BLUE, (-62, -10)),
        ("LoRA + English", "Qwen3-8B LoRA + English", BLUE, (4, 3)),
        ("Qwen3-8B, no examples", "Qwen3-8B prompted, guide, no examples", ORANGE, (-30, 6)),
        ("Qwen3-8B, 16 examples", "Qwen3-8B prompted, 16 similar", ORANGE, (4, -3)),
        ("GLM, guide", "GLM full, no examples", ORANGE, (4, -3)),
        ("GLM, narrow", "GLM full, narrow, no examples", ORANGE, (5, -4)),
        ("GLM, narrow, 16 ex.", "GLM full, narrow, 16 similar", ORANGE, (5, -1)),
        ("DeepSeek", "DeepSeek, no examples", ORANGE, (4, -3)),
    ]
    fig, ax = plt.subplots(figsize=(3.03, 2.0))
    for label, name, colour, offset in points:
        p, r = float(rows[name]["precision_met_mean"]), float(rows[name]["recall_met_mean"])
        ax.scatter(r, p, s=22, color=colour, edgecolor="white", linewidth=0.6, zorder=3)
        ax.annotate(label, (r, p), textcoords="offset points", xytext=offset, fontsize=6.5)
    p, r = thinking("16", "precision_metonymic"), thinking("16", "recall_metonymic")
    ax.scatter(r, p, s=22, color=ORANGE, marker="^", edgecolor="white", linewidth=0.6, zorder=3)
    ax.annotate("Qwen3-8B, 16 ex., reasoning", (r, p), textcoords="offset points", xytext=(4, -3), fontsize=6.5)
    ax.scatter([], [], color=BLUE, s=22, label="fine-tuned")
    ax.scatter([], [], color=ORANGE, s=22, label="prompted")
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    ax.set_xlim(0.35, 0.95)
    ax.set_ylim(0.1, 0.9)
    ax.set_xlabel("Recall, metonymic class")
    ax.set_ylabel("Precision, metonymic class")
    ax.grid(color="#e5e5e5", lw=0.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "precision_recall.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table = test_table()
    path_figure(table)
    precision_recall_figure()
    print(f"figures in {OUT}")
