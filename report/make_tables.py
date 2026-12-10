"""The appendix table of every system on HIPE-2020 test, from the saved results (no model is run).

Run from the project2 folder:
    python report/make_tables.py
writes report/tables/all_systems.tex.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "analysis"
OUT = ROOT / "report" / "tables"
MMBERT = "encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64"
POST_FREEZE = ("14B", "thinking", "reason, then label")


def read(name):
    with (ANALYSIS / name).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def differences():
    """Run (seed suffix removed) -> 'difference [low, high]' against main mmBERT, mean of FR and DE."""
    found = {}
    for row in read("paired_tests_test_vs_core.csv"):
        if row["set"].startswith("mean of"):
            found[row["run"]] = (float(row["difference"]), float(row["low"]), float(row["high"]))
    for name in ("paired_tests_test_thinking.csv", "paired_tests_test_reasons.csv"):
        for row in read(name):
            if row["set"].startswith("mean of") and "mmBERT" in row["run"]:
                found[row["run"]] = (float(row["difference"]), float(row["low"]), float(row["high"]))
    return found


def signed(value):
    return f"{value:+.3f}".replace("-", "$-$")


def thinking_rows():
    rows = []
    for shots, label in (("zeroshot", "16"), ("16", "16")):
        scores = []
        for language in ("fr", "de"):
            kind = "zeroshot" if shots == "zeroshot" else f"16shot_hipe_{language}_train_similar"
            path = ROOT / f"results/runs/llm_Qwen3-8B_hipe_{language}_dev_{kind}_think_w64_final_seed42/metrics.json"
            scores.append(json.loads(path.read_text())["sets"][f"hipe_{language}_test"]["macro_f1"])
        name = "no examples, thinking" if shots == "zeroshot" else "16 similar, thinking"
        key = f"T2 Qwen8B {'zero-shot' if shots == 'zeroshot' else '16 similar'} thinking vs mmBERT"
        rows.append({"family": "prompted", "size": "8B", "system": name, "seeds": "1", "test_fr": scores[0],
                     "test_de": scores[1], "test_mean": sum(scores) / 2, "key": key})
    return rows


def reason_row():
    scores = []
    for language in ("fr", "de"):
        values = []
        for seed in (42, 123, 456):
            path = ROOT / ("results/runs/llm_Qwen3-8B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train_reasons_w64_final"
                           f"_seed{seed}/metrics.json")
            values.append(json.loads(path.read_text())["sets"][f"hipe_{language}_test"]["macro_f1"])
        scores.append(sum(values) / 3)
    return {"family": "LoRA", "size": "8B", "system": "LoRA, reason, then label", "seeds": "3", "test_fr": scores[0],
            "test_de": scores[1], "test_mean": sum(scores) / 2,
            "key": "R2 LoRA 8B reason, then label vs mmBERT"}


def main():
    found = differences()
    rows = []
    for row in read("test_table.csv"):
        row["key"] = row["run"]
        rows.append(row)
    rows += thinking_rows() + [reason_row()]
    order = ["baseline", "mmBERT", "mmBERT + English", "LoRA", "prompted", "API"]
    rows.sort(key=lambda r: (order.index(r["family"]), r["size"], -float(r["test_mean"])))
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Family & System & FR & DE & Mean & vs mmBERT [95\% interval] \\", r"\midrule"]
    previous = None
    for row in rows:
        family = row["family"] + (f" {row['size']}" if row["size"] else "")
        if previous is not None and family != previous:
            lines.append(r"\addlinespace[2pt]")
        system = row["system"].replace("&", r"\&").replace("_", r"\_")
        if row["seeds"] not in ("1", ""):
            system += f" ({row['seeds']} seeds)"
        post = row["size"] == "14B" or any(word in row["system"] for word in POST_FREEZE[1:])
        if post:
            system += r"$^\dagger$"
        if row["key"] == MMBERT:
            difference = "reference"
        elif row["key"] in found:
            d, low, high = found[row["key"]]
            clear = low > 0 or high < 0
            difference = f"{signed(d)} [{signed(low)}, {signed(high)}]" + (r"$^*$" if clear else "")
        else:
            difference = "--"
        lines.append(f"{family if family != previous else ''} & {system} & {float(row['test_fr']):.3f} & "
                     f"{float(row['test_de']):.3f} & {float(row['test_mean']):.3f} & {difference} \\\\")
        previous = family
    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "all_systems.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} systems -> {OUT / 'all_systems.tex'}")


if __name__ == "__main__":
    main()
