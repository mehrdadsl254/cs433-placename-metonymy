"""Dev error analysis: the dev mentions that both model families get wrong, and what kind of
mentions they are. Dev sets only (a set whose name does not end in _dev is refused); it reads
saved predictions and needs no model.

Run from the project2 folder:
    python3 scripts/shared_errors.py overlap
    python3 scripts/shared_errors.py patterns
    python3 scripts/shared_errors.py sheet --exclude notes/shared_errors/read_before.txt
    python3 scripts/shared_errors.py score

overlap   each family's majority vote over its seeds (default: the Kuma core mmBERT and the
          current Qwen3-8B LoRA): errors, shared errors, right answers per HIPE label class, the
          score if either family were right, and the mentions that every HIPE-trained fine-tuned
          run in results/runs gets wrong (the runs are listed in the saved file).
patterns  rough patterns found with regular expressions: a place after an office or body
          ("ministre de", "Regierung", "Église de"), a dateline, a timetable, a trade word nearby.
          How HIPE train labels each one, per language (dev counts beside, for reference only).
sheet     a blind reading sheet: the shared errors (minus --exclude, e.g. the ones already read
          with their model scores, which get a sheet of their own) and controls that both
          families get right, matched on set and gold label, shuffled. Gold label and pattern
          are shown; no model output and no error flag. The key is a separate file. Also a short
          check sheet without gold labels, for a second reader.
score     the filled-in judgment files and the key: a type for every mention (STEPS below).
Passages go to notes/shared_errors/ (out of Git); counts go to results/analysis/.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import common
from common import load_examples, scores, write_json

DEV_SETS = ["hipe_fr_dev", "hipe_de_dev"]
SEEDS = [42, 123, 456]
FAMILY_A = "encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64_kuma_seed{}"
FAMILY_B = "llm_Qwen3-8B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train_w64_seed{}"
RARE_CLASSES = {"metonymic-loc", "metonymic-pers", "metonymic-prod"}
MIN_TRAIN, MIN_SHARE, MIN_OTHER_WAY = 10, 0.75, 3

# The type of a mention: the first step that applies. Fixed on 1 Dec before the blind reading; the
# pattern steps come before the rare-class step because German train labels timetable places
# literal (5 of 5) while German dev labels such places metonymic-loc.
STEPS = {
    "text problem": "1: the window cannot be judged (OCR, a list or header without a sentence)",
    "pattern inconsistent": f"2a: a pattern train labels both ways or the other way (gold's label in < {MIN_SHARE:.0%},"
                            f" or in <= {1 - MIN_SHARE:.0%} of at least {MIN_OTHER_WAY} train mentions)",
    "pattern rare": f"2b: a pattern with fewer than {MIN_TRAIN} train mentions, not labelled the other way",
    "pattern covered": f"2c: a pattern train labels the gold's way (>= {MIN_TRAIN} train mentions, >= {MIN_SHARE:.0%})",
    "rare class": "3: no pattern; the gold class is rare in train (metonymic-loc, -pers or -prod)",
    "clear": "4a: no pattern; the reader's label agrees with the gold",
    "ambiguous": "4b: no pattern; both labels defensible",
    "gold doubtful": "4c: no pattern; the reader's label disagrees with the gold",
}

# ---------- Patterns (rough, on lowercased tokens) ----------

OFFICE = {
    "government": {
        "fr": r"gouvernements?|ministres?|minist[eè]res?|cabinets?|chanceli\w*|pr[ée]sidents?|repr[ée]sentants?"
              r"|d[ée]l[ée]gu[ée]s?|d[ée]l[ée]gations?|envoy[ée]s?|ambassad\w*|consuls?|consulats?|l[ée]gations?|parlements?|autorit[ée]s",
        "de": r"\w*regierung(en)?|\w*minister(s|n|ium|iums)?|kabinett(s)?|\w*kanzler(s)?|pr[äa]sident(en)?|vertreter(n|s)?"
              r"|delegierte(n|r)?|delegation(en)?|gesandte(n|r)?|gesandtschaft(en)?|botschaft(er|en)?|konsul(s|at|ats)?"
              r"|parlament(s)?|beh[öo]rde(n)?",
    },
    "royalty": {"fr": r"rois?|reines?|empereurs?|imp[ée]ratrices?|princes?|princesses?|ducs?|souverains?|tr[ôo]ne|couronne",
                "de": r"k[öo]nig(s|in|e)?|kaiser(s|in)?|f[üu]rst(en)?|prinz(en|essin)?|herzog(s)?|thron(es)?|krone"},
    "military": {"fr": r"arm[ée]es?|troupes|flottes?|soldats|marine",
                 "de": r"armee(n)?|truppen|flotte(n)?|heer(es)?|soldaten|marine"},
    "church": {"fr": r"[ée]glises?|clerg[ée]", "de": r"kirche(n)?|klerus"},
    "money": {"fr": r"budgets?|finances|dettes?|emprunts?|tr[ée]sor", "de": r"budget(s)?|finanzen|schuld(en)?|anleihe(n)?"},
}
ARTICLES = {"fr": {"la", "le", "les", "l", "'"}, "de": {"der", "des", "den", "dem", "die", "das"}}
LINKS = {"fr": {"de", "d", "du", "des"}, "de": {"von", "vom"}}
SMALL_WORDS = {"à", "en", "dans", "pour", "par", "sur", "avec", "et", "ou", "contre", "vers", "chez", "entre", "sans",
               "in", "nach", "aus", "bei", "mit", "für", "gegen", "und", "oder", "zu", "zum", "zur", "im", "am", "an",
               "auf", "über", "unter", "vor", "durch", "zwischen"}
AGENCY = r"ap|afp|ats|sda|ag|upi?|dnb|dpa|reuters?|havas|tass|ansa|spk|corr|tel"
MONTH = (r"(janv|janvier|f[ée]vr|f[ée]vrier|mars|avr|avril|mai|juin|juil|juillet|ao[ûu]t|sept|septembre|oct|octobre|nov"
         r"|novembre|d[ée]c|d[ée]cembre|jan|januar|j[äa]nner|febr?|februar|m[äa]rz|apr|april|juni|juli|aug|august"
         r"|september|okt|oktober|november|dez|dezember)")
TIME = r"\d{1,2}([.,:h]\d{2})?"
TRAVEL = {"ab", "an", "abfahrt", "ankunft", "zug", "züge", "bahn", "bahnhof", "station", "fahrplan", "schiff",
          "départ", "arrivée", "train", "trains", "gare", "horaire", "bateau"}
TRADE = {"fr": r"clients?|acheteurs?|achats?|exportations?|importations?|export\w*|import\w*|commerce|commercia\w*"
               r"|march[ée]s?|fournisseurs?|ventes?|d[ée]bouch[ée]s?|livraisons?",
         "de": r"\w*export\w*|\w*ausfuhr\w*|\w*einfuhr\w*|\w*import\w*|(?!ver|be|ab|unter)\w*handel\w*|abnehmer\w*"
               r"|kunden?|\w*markt|\w*m[äa]rkte|lieferant\w*|lieferung\w*|absatz\w*"}


def office_before(tokens, start, language):
    """The office group if the mention follows an office or body: "gouvernement (actuel) de (la) X",
    "Église établie d'X", "Verteidigungsminister X-s", "Regierung der X", "Regierung von X"."""
    words = [token.lower() for token in tokens[:start]]
    i = len(words) - 1
    while i >= 0 and words[i] in ARTICLES[language]:
        i -= 1
    if i >= 0 and words[i] in LINKS[language]:
        i -= 1
    elif language == "fr":
        return None  # French needs de, du, des or d'
    candidates = [i]
    if i >= 1 and words[i].isalpha() and len(words[i]) > 2 and words[i] not in SMALL_WORDS:
        candidates.append(i - 1)  # one adjective in between: "gouvernement actuel de"
    for j in candidates:
        if j < 0:
            continue
        for group, regex in OFFICE.items():
            if re.fullmatch(regex[language], words[j]):
                return group
    return None


def dateline_after(tokens, end):
    """"Paris, 29. Sept. (AP)", "WALL STREET (AFP)": a comma, bracket or dot, then an agency or a date."""
    after = [token.lower() for token in tokens[end:end + 10]]
    if not after or after[0] not in {",", "(", ".", "-", "—"}:
        return False
    for k, word in enumerate(after[:-1]):
        following = after[k + 1]
        if word == "(" and re.fullmatch(AGENCY, following):
            return True
        if k <= 3 and re.fullmatch(r"\d{1,2}", word) and (
                re.fullmatch(MONTH, following) or following == "." and k + 2 < len(after) and re.fullmatch(MONTH, after[k + 2])):
            return True
    return False


def timetable_near(tokens, start, end):
    """A time ("8 Uhr 20", "10 h") and a travel word within 8 tokens of the mention."""
    window = [token.lower() for token in tokens[max(0, start - 8):end + 8]]
    has_time = any(word in {"uhr", "h", "h."} and k > 0 and re.fullmatch(TIME, window[k - 1]) for k, word in enumerate(window))
    return has_time and any(word in TRAVEL for word in window)


def trade_near(tokens, start, end, language):
    """A trade word within 10 tokens of the mention (not the mention itself)."""
    window = tokens[max(0, start - 10):start] + tokens[end:end + 10]
    return any(re.fullmatch(TRADE[language], token.lower()) for token in window)


def pattern_of(example, language):
    tokens, start, end = example["tokens"], example["start"], example["end"]
    group = office_before(tokens, start, language)
    if group:
        return f"office: {group}"
    if dateline_after(tokens, end):
        return "dateline"
    if timetable_near(tokens, start, end):
        return "timetable"
    if trade_near(tokens, start, end, language):
        return "trade"
    return ""


def language_of(set_name):
    return set_name.split("_")[1]


def train_of(set_name):
    return set_name[: -len("_dev")] + "_train"


def pattern_counts(set_names, data_dir=None):
    """{language: {pattern: [mentions, metonymic]}} over the train sets of these dev sets, and the dev sets."""
    counts = {}
    for set_name in set_names:
        language = language_of(set_name)
        for split, name in (("train", train_of(set_name)), ("dev", set_name)):
            table = counts.setdefault(split, {}).setdefault(language, {})
            for example in load_examples(name, data_dir):
                n, metonymic = table.get(pattern_of(example, language) or "none", (0, 0))
                table[pattern_of(example, language) or "none"] = (n + 1, metonymic + example["label"])
    return counts

# ---------- Errors ----------


def dev_only(set_names):
    for name in set_names:
        if not name.endswith("_dev"):
            raise SystemExit(f"{name}: this analysis reads dev sets only, never a test set")


def read_predictions(run_dir, set_name):
    path = Path(run_dir) / f"predictions_{set_name}.jsonl"
    if not path.exists():
        return None
    return {row["id"]: row["prediction"] for row in map(json.loads, path.read_text().splitlines())}


def majority(run_dirs, set_name):
    runs = [read_predictions(run_dir, set_name) for run_dir in run_dirs]
    missing = [Path(run_dir).name for run_dir, run in zip(run_dirs, runs) if run is None]
    if missing:
        raise SystemExit(f"no predictions for {set_name}: {', '.join(missing)}")
    return {mention: int(2 * sum(run[mention] for run in runs) > len(runs)) for mention in runs[0]}


def fine_tuned_runs(runs_dir):
    """Every HIPE-trained fine-tuned run (mmBERT or LoRA); no ensembles, no pilots."""
    return sorted(d.name for d in Path(runs_dir).iterdir() if d.is_dir() and "hipe_fr_train" in d.name
                  and "ensemble" not in d.name and "_n200" not in d.name
                  and (d.name.startswith("encoder_") or "_lora_" in d.name))


def overlap(args):
    """Counts per dev set, and per set the shared error ids and both families' votes."""
    runs_dir = Path(args.runs_dir)
    summary, details = {"family_a": args.family_a, "family_b": args.family_b, "seeds": args.seeds, "sets": {}}, {}
    all_runs = fine_tuned_runs(runs_dir)
    for set_name in args.sets:
        examples = load_examples(set_name, args.data_dir)
        gold = {e["id"]: e["label"] for e in examples}
        ids = [e["id"] for e in examples]
        votes = {name: majority([runs_dir / family.format(seed) for seed in args.seeds], set_name)
                 for name, family in (("a", args.family_a), ("b", args.family_b))}
        errors = {name: {i for i in ids if vote[i] != gold[i]} for name, vote in votes.items()}
        shared = errors["a"] & errors["b"]
        info = {"mentions": len(ids), "metonymic": sum(gold.values())}
        for name, vote in votes.items():
            right = Counter(e["label_class"] for e in examples if vote[e["id"]] == e["label"])
            total = Counter(e["label_class"] for e in examples)
            info[f"family_{name}"] = {"macro_f1": scores([gold[i] for i in ids], [vote[i] for i in ids])["macro_f1"],
                                      "errors": len(errors[name]),
                                      "right_by_class": {c: [right[c], total[c]] for c in sorted(total)}}
        either = [gold[i] if i not in shared else votes["a"][i] for i in ids]
        info["shared_errors"] = len(shared)
        info["shared_missed_metonymic"] = sum(gold[i] == 1 for i in shared)
        info["shared_false_alarms"] = sum(gold[i] == 0 for i in shared)
        info["macro_f1_if_either_right"] = scores([gold[i] for i in ids], either)["macro_f1"]
        runs = [run for run in all_runs if read_predictions(runs_dir / run, set_name) is not None]
        wrong = Counter()
        for run in runs:
            predictions = read_predictions(runs_dir / run, set_name)
            for i in ids:
                wrong[i] += predictions[i] != gold[i]
        info["fine_tuned_runs"] = runs
        info["wrong_in_every_run"] = sum(wrong[i] == len(runs) for i in ids) if runs else None
        info["wrong_in_every_run_metonymic"] = sum(wrong[i] == len(runs) and gold[i] == 1 for i in ids) if runs else None
        summary["sets"][set_name] = info
        details[set_name] = {"examples": {e["id"]: e for e in examples}, "shared": shared, "votes": votes}
    return summary, details


def print_overlap(summary):
    for set_name, info in summary["sets"].items():
        print(f"{set_name}: {info['mentions']} mentions, {info['metonymic']} metonymic")
        for name in ("a", "b"):
            family = info[f"family_{name}"]
            classes = ", ".join(f"{c} {r}/{t}" for c, (r, t) in family["right_by_class"].items())
            print(f"  family {name}: macro-F1 {family['macro_f1']:.3f}, {family['errors']} errors; right: {classes}")
        print(f"  shared errors {info['shared_errors']} ({info['shared_missed_metonymic']} missed metonymic, "
              f"{info['shared_false_alarms']} false alarms); macro-F1 if either family were right "
              f"{info['macro_f1_if_either_right']:.3f}")
        print(f"  wrong in every one of {len(info['fine_tuned_runs'])} HIPE-trained fine-tuned runs: "
              f"{info['wrong_in_every_run']} ({info['wrong_in_every_run_metonymic']} gold metonymic)")

# ---------- Sheets ----------


def passage(example, width=30):
    tokens, start, end = example["tokens"], example["start"], example["end"]
    space = example.get("space_after") or [True] * len(tokens)
    low, high = max(0, start - width), min(len(tokens), end + width)
    text = ""
    for k in range(low, high):
        word = ("[[" if k == start else "") + tokens[k] + ("]]" if k == end - 1 else "")
        text += word + (" " if space[k] and k < high - 1 else "")
    return ("… " if low else "") + text + (" …" if high < len(tokens) else "")


def allocate(total, strata):
    """Split total over the strata in proportion to their sizes (largest remainder)."""
    size = sum(strata.values())
    exact = {key: total * n / size for key, n in strata.items()}
    shares = {key: int(value) for key, value in exact.items()}
    for key in sorted(exact, key=lambda k: exact[k] - shares[k], reverse=True)[: total - sum(shares.values())]:
        shares[key] += 1
    return shares


def write_text(path, text, force):
    path = Path(path)
    if path.exists() and not force:
        raise SystemExit(f"{path} exists (judgments may be in it); pass --force to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


JUDGMENT_COLUMNS = ["number", "id", "judgeable", "pattern_ok", "reading", "note"]
KEY_COLUMNS = ["number", "id", "set", "language", "group", "gold", "label_class", "pattern", "family_a", "family_b", "check"]


def sheet(args):
    _, details = overlap(args)
    excluded = set(Path(args.exclude).read_text().split()) if args.exclude else set()
    rng = random.Random(args.seed)
    blind, read_before, strata = [], [], Counter()
    for set_name, detail in details.items():
        for mention in sorted(detail["shared"]):
            item = (set_name, mention, "error")
            if mention in excluded:
                read_before.append((set_name, mention, "error, read before"))
            else:
                blind.append(item)
                strata[(set_name, detail["examples"][mention]["label"])] += 1
    for (set_name, label), n in (allocate(args.controls, strata) if strata else {}).items():
        detail = details[set_name]
        right = sorted(i for i, e in detail["examples"].items() if e["label"] == label
                       and detail["votes"]["a"][i] == label and detail["votes"]["b"][i] == label)
        blind += [(set_name, mention, "control") for mention in rng.sample(right, min(n, len(right)))]
    rng.shuffle(blind)
    errors = [k for k, item in enumerate(blind) if item[2] == "error"]
    controls = [k for k, item in enumerate(blind) if item[2] == "control"]
    n_errors = round(args.check * len(errors) / len(blind)) if blind else 0
    checked = rng.sample(errors, min(n_errors, len(errors))) + rng.sample(controls, min(args.check - n_errors, len(controls)))
    rng.shuffle(checked)
    check_number = {k: number for number, k in enumerate(checked, 1)}

    notes = Path(args.notes_dir)
    key_rows, sheets = [], {"sheet.md": [], "sheet_read_before.md": [], "check_sheet.md": []}
    templates = {"judgments.csv": [], "judgments_read_before.csv": []}
    for prefix, items, sheet_name, template in (("", blind, "sheet.md", "judgments.csv"),
                                                 ("R", read_before, "sheet_read_before.md", "judgments_read_before.csv")):
        for k, (set_name, mention, group) in enumerate(items):
            example = details[set_name]["examples"][mention]
            language, number = language_of(set_name), f"{prefix}{k + 1}"
            pattern = pattern_of(example, language)
            gold = "metonymic" if example["label"] else "literal"
            sheets[sheet_name].append(f"## {number} · {language} · gold: {gold} ({example['label_class']})"
                                      f" · pattern: {pattern or 'none'}\n\n{passage(example)}\n")
            templates[template].append({"number": number, "id": mention})
            check = f"C{check_number[k]}" if not prefix and k in check_number else ""
            if check:
                sheets["check_sheet.md"].append((check_number[k], f"## {check} · {language}\n\n{passage(example)}\n\n"
                                                                  "Answer: literal / metonymic / unsure\n"))
            key_rows.append({"number": number, "id": mention, "set": set_name, "language": language, "group": group,
                             "gold": example["label"], "label_class": example["label_class"], "pattern": pattern,
                             "family_a": details[set_name]["votes"]["a"][mention],
                             "family_b": details[set_name]["votes"]["b"][mention], "check": check})
    header = ("# Shared dev errors: blind reading sheet\n\nFor each mention: can it be judged from this window "
              "(judgeable y/n); is the shown pattern right (pattern_ok y/n, blank if none); your own label under "
              "HIPE's practice (reading lit/met/both). Fill in judgments.csv. Steps used to type each mention:\n\n"
              + "".join(f"- {name}: {text}\n" for name, text in STEPS.items()) + "\n")
    write_text(notes / "sheet.md", header + "\n".join(sheets["sheet.md"]), args.force)
    write_text(notes / "sheet_read_before.md", "# Shared dev errors read before (with model scores)\n\n"
               + "\n".join(sheets["sheet_read_before.md"]), args.force)
    write_text(notes / "check_sheet.md", "# Check sheet (second reader)\n\nFor each marked place name: literal (the "
               "place itself) or metonymic (it stands for something else, e.g. the state, a team, a station)?\n\n"
               + "\n".join(text for _, text in sorted(sheets["check_sheet.md"])), args.force)
    for name, rows in templates.items():
        write_csv(notes / name, JUDGMENT_COLUMNS, rows, args.force)
    write_csv(notes / "key.csv", KEY_COLUMNS, key_rows, args.force)
    print(f"{len(blind)} blind mentions ({len(errors)} shared errors, {len(controls)} controls), "
          f"{len(read_before)} read before, {len(checked)} on the check sheet; files in {notes}")


def write_csv(path, columns, rows, force):
    path = Path(path)
    if path.exists() and not force:
        raise SystemExit(f"{path} exists (judgments may be in it); pass --force to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column, "") for column in columns} for row in rows)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

# ---------- Types ----------


def mention_type(row, judgment, train_counts):
    """(type, step) for one mention: the first step of STEPS that applies."""
    if judgment["judgeable"] == "n":
        return "text problem"
    pattern = row["pattern"] if judgment.get("pattern_ok") != "n" else ""
    if pattern:
        n, metonymic = train_counts[row["language"]].get(pattern, (0, 0))
        share = (metonymic if int(row["gold"]) == 1 else n - metonymic) / n if n else 0.0
        if n >= MIN_OTHER_WAY and share <= 1 - MIN_SHARE:
            return "pattern inconsistent"  # train labels it the other way
        if n < MIN_TRAIN:
            return "pattern rare"
        return "pattern covered" if share >= MIN_SHARE else "pattern inconsistent"
    if row["label_class"] in RARE_CLASSES:
        return "rare class"
    gold = "met" if int(row["gold"]) == 1 else "lit"
    if judgment["reading"] == "both":
        return "ambiguous"
    return "clear" if judgment["reading"] == gold else "gold doubtful"


def check_judgment(judgment):
    problems = []
    if judgment["judgeable"] not in {"y", "n"}:
        problems.append("judgeable must be y or n")
    if judgment.get("pattern_ok", "") not in {"y", "n", ""}:
        problems.append("pattern_ok must be y, n or blank")
    if judgment["judgeable"] == "y" and judgment["reading"] not in {"lit", "met", "both"}:
        problems.append("reading must be lit, met or both")
    if problems:
        raise SystemExit(f"judgment {judgment['number']}: " + "; ".join(problems))


def score(args):
    notes, output = Path(args.notes_dir), Path(args.output_dir)
    key = {row["number"]: row for row in read_csv(notes / "key.csv")}
    judgments = read_csv(notes / "judgments.csv")
    if (notes / "judgments_read_before.csv").exists():
        judgments += read_csv(notes / "judgments_read_before.csv")
    train_counts = pattern_counts(args.sets, args.data_dir)["train"]
    typed, table = [], Counter()
    for judgment in judgments:
        row = key[judgment["number"]]
        if row["id"] != judgment["id"]:
            raise SystemExit(f"judgment {judgment['number']}: id does not match the key")
        check_judgment(judgment)
        kind = mention_type(row, judgment, train_counts)
        direction = ("missed metonymic" if int(row["gold"]) == 1 else "false alarm") if row["group"] != "control" else "control"
        typed.append({**row, "type": kind, "step": STEPS[kind].split(":")[0], "direction": direction,
                      "reading": judgment["reading"], "note": judgment["note"]})
        table[(kind, row["language"], direction, row["group"])] += 1
    write_csv(notes / "typed.csv", list(typed[0]), typed, force=True) if typed else None
    rows = [{"type": kind, "language": language, "direction": direction, "group": group, "mentions": n}
            for (kind, language, direction, group), n in sorted(table.items())]
    write_csv(output / "error_types.csv", ["type", "language", "direction", "group", "mentions"], rows, force=True)
    blind = [t for t in typed if t["group"] != "error, read before"]
    for group in ("error", "control"):
        members = [t for t in blind if t["group"] == group and t["reading"]]
        disagree = sum(t["reading"] == "both" or t["reading"] != ("met" if int(t["gold"]) else "lit") for t in members)
        print(f"blind {group}s: the reader's label differs from gold or is 'both' for {disagree} of {len(members)}")
    columns = [(language, direction) for language in ("fr", "de") for direction in ("missed metonymic", "false alarm")]
    labels = [f"{language} {'missed' if direction.startswith('missed') else 'false alarm'}" for language, direction in columns]
    print(f"\n{'type':22s}" + "".join(f"{label:>16s}" for label in labels) + f"{'errors':>8s}{'read before':>13s}{'controls':>10s}")
    for kind in STEPS:
        cells = [sum(n for (k, l, d, g), n in table.items() if k == kind and l == language and d == direction)
                 for language, direction in columns]
        read = sum(n for (k, _, _, g), n in table.items() if k == kind and g == "error, read before")
        controls = sum(n for (k, _, d, _), n in table.items() if k == kind and d == "control")
        print(f"{kind:22s}" + "".join(f"{cell:16d}" for cell in cells) + f"{sum(cells):8d}{read:13d}{controls:10d}")

# ---------- Main ----------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["overlap", "patterns", "sheet", "score"])
    parser.add_argument("--sets", nargs="+", default=DEV_SETS, help="dev sets only")
    parser.add_argument("--family-a", default=FAMILY_A, help="run folder name with {} for the seed")
    parser.add_argument("--family-b", default=FAMILY_B, help="run folder name with {} for the seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--exclude", help="file of mention ids already read with their model scores, one per line")
    parser.add_argument("--controls", type=int, default=30, help="mentions both families get right, for the sheet")
    parser.add_argument("--check", type=int, default=20, help="mentions on the check sheet for a second reader")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="overwrite the sheet and judgment files")
    parser.add_argument("--runs-dir", default=str(common.RESULTS / "runs"))
    parser.add_argument("--data-dir", default=None, help="default data/processed")
    parser.add_argument("--notes-dir", default=str(common.ROOT / "notes" / "shared_errors"))
    parser.add_argument("--output-dir", default=str(common.RESULTS / "analysis"))
    args = parser.parse_args(argv)
    dev_only(args.sets)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == "overlap":
        summary, _ = overlap(args)
        print_overlap(summary)
        write_json(Path(args.output_dir) / "shared_errors_overlap.json", summary)
    elif args.command == "patterns":
        counts = pattern_counts(args.sets, args.data_dir)
        for language, table in counts["train"].items():
            print(f"{language}: pattern, train mentions (metonymic), dev mentions (metonymic)")
            for pattern, (n, metonymic) in sorted(table.items(), key=lambda item: -item[1][0]):
                dev_n, dev_metonymic = counts["dev"][language].get(pattern, (0, 0))
                print(f"  {pattern:20s} {n:5d} ({metonymic:4d}, {metonymic / n:4.0%})   {dev_n:4d} ({dev_metonymic})")
        write_json(Path(args.output_dir) / "pattern_counts.json", counts)
    elif args.command == "sheet":
        sheet(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
