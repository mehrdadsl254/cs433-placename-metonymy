"""Reason, then label: LoRA training where the model names why a place name is literal or metonymic.

The idea (IDEAS_AND_PLAN.md 0.16): instead of only the label, the model answers
with one reason from a fixed list and the label that reason gives, for example
"origin or destination, so literal". If knowing the reason helps, this should
beat the plain LoRA run trained on the same data with the same settings.

Two parts:
1. Gold reasons for the training mentions (this script). GLM-5.3 on EPFL's RCP
   sees a training passage and its gold label, and picks the reason that best
   explains that label, among the reasons of that label only. So a gold reason
   never contradicts the gold label. Training sets only; dev and test never.
       python scripts/reasons.py --sets hipe_fr_train hipe_de_train
   writes data/processed/reasons/<set>.jsonl (annotation data: out of Git) and
   keeps GLM's answers in logs/reasons/ (out of Git). --limit 50 is a pilot.
2. Training (train_llm_lora.py --reasons). The prompt lists the reasons, the
   adapter is trained on the gold "reason, so label" answer, and at prediction
   every reason is scored as a whole answer (no generation): P(metonymic) is the
   sum over the metonymic reasons. The predicted reason of every mention goes to
   reasons_<set>.jsonl next to the predictions.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import common
from common import load_examples
from llm_classify import API_BASE, INSTRUCTIONS, LABELS, HFBackend, ApiBackend
from passages import TARGET, passage

# The reasons, from HIPE's practice in the training data (notes/label_audit_2026-11-29.md) and the
# narrow definition. "text" is what the model answers; "hint" is the longer description GLM sees.
REASONS = [
    {"key": "place", "label": 0, "text": "the place itself",
     "hint": "the place itself: where someone or something is, lives or happens; a territory, town, street or "
             "building as a location"},
    {"key": "origin", "label": 0, "text": "origin or destination",
     "hint": "origin or destination: where someone or something comes from or goes to, including a nationality "
             "label (a rider's country in sports results) and a country as a market for goods"},
    {"key": "whole", "label": 0, "text": "the country or town as a whole",
     "hint": "the country or town as a whole: its situation, landscape, borders, history or population"},
    {"key": "name", "label": 0, "text": "part of a name, title or dateline",
     "hint": "part of a name, title, heading or dateline, or a place after a title or office "
             "('the king of X', 'the minister of X')"},
    {"key": "state", "label": 1, "text": "the state or government acting",
     "hint": "the state or its government acting: it decides, negotiates, signs, wages war or is a party to a "
             "treaty, or its administration, army or diplomats act"},
    {"key": "team", "label": 1, "text": "a sports team",
     "hint": "a sports team named after the place"},
    {"key": "organisation", "label": 1, "text": "another organisation",
     "hint": "another organisation or institution named by the place: a building or street standing for a "
             "ministry, a market place standing for its traders, a church or a newspaper"},
    {"key": "other_place", "label": 1, "text": "another place, such as its station",
     "hint": "another place linked to the name, such as its railway station, airport or railway line"},
]
KEYS = [reason["key"] for reason in REASONS]


def answer_text(reason):
    """What the model answers for a reason, e.g. 'the state or government acting, so metonymic'."""
    return f"{reason['text']}, so {LABELS[reason['label']]}"


# The shared instruction plus the list of reasons, and a question that asks for "reason, so label".
REASON_INSTRUCTIONS = (
    INSTRUCTIONS
    + "\nReasons for literal: " + "; ".join(r["text"] for r in REASONS if r["label"] == 0) + "."
    + "\nReasons for metonymic: " + "; ".join(r["text"] for r in REASONS if r["label"] == 1) + "."
)
REASON_QUESTION = "Answer with one reason from the list and its label, as: <reason>, so <label>."


def reasons_path(name, data_dir=None):
    return Path(data_dir or common.ROOT / "data" / "processed") / "reasons" / f"{name}.jsonl"


def load_reasons(names, examples, data_dir=None):
    """The gold reason index of every training example; stops if one is missing or contradicts the label."""
    gold = {}
    for name in names:
        path = reasons_path(name, data_dir)
        if not path.exists():
            sys.exit(f"{path} not found: make the gold reasons first (python scripts/reasons.py --sets {name})")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                gold[record["id"]] = record
    indices = []
    for example in examples:
        record = gold.get(example["id"])
        if record is None:
            sys.exit(f"no gold reason for {example['id']}")
        index = KEYS.index(record["reason"])
        if REASONS[index]["label"] != example["label"]:
            sys.exit(f"{example['id']}: the reason '{record['reason']}' contradicts the gold label")
        indices.append(index)
    return indices


class ReasonBackend(HFBackend):
    """Scores every reason as a whole answer; P(label) is the sum over that label's reasons.

    label_log_probs returns the two labels, like HFBackend, so the rest of the
    code (dev choice, predictions, scores) is unchanged. last_reason_scores
    keeps the normalised log-probability of each reason, and reason_calls one
    such array per call, so the predicted reasons can be written out.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reason_calls = []
        self.info["reasons"] = [answer_text(reason) for reason in REASONS]

    def split_label_tokens(self, prompt):
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answers = []
        for reason in REASONS:
            ids = self.tokenizer(prompt + answer_text(reason), add_special_tokens=False)["input_ids"]
            if ids[: len(prompt_ids)] != prompt_ids or len(ids) == len(prompt_ids):
                raise ValueError(f"'{answer_text(reason)}' changes the prompt's last tokens; cannot score it")
            answers.append(ids[len(prompt_ids) :])
        return prompt_ids, answers

    def label_log_probs(self, texts, prepared=None):
        split = prepared if prepared is not None else self.prepare(texts)
        raw = self.answer_log_likelihoods(split)
        labels = np.stack([np.logaddexp.reduce(raw[:, [i for i, r in enumerate(REASONS) if r["label"] == label]], axis=1)
                           for label in range(len(LABELS))], axis=1)
        total = np.logaddexp(labels[:, 0], labels[:, 1])
        if not np.isfinite(total).all():
            raise FloatingPointError("the LLM gave NaN or infinite scores; try --dtype float32")
        self.last_label_mass = np.exp(total)  # probability that the answer is one of the reasons at all
        self.last_raw_scores = labels
        self.last_reason_scores = raw - total[:, None]
        self.reason_calls.append(self.last_reason_scores)
        return labels - total[:, None]


def reason_rows(examples, reason_scores):
    """One line per mention for reasons_<set>.jsonl: the gold label, the predicted reason and its probability."""
    rows = []
    for example, row in zip(examples, reason_scores):
        best = int(np.argmax(row))
        rows.append({"id": example["id"], "label": example["label"], "reason": KEYS[best],
                     "reason_label": REASONS[best]["label"], "prob": round(float(np.exp(row[best])), 4)})
    return rows


# ---------- Gold reasons from GLM (training sets only) ----------

def gold_reason_messages(example, max_words=64):
    """The request to GLM: the passage, its gold label, and the reasons of that label only."""
    options = [reason for reason in REASONS if reason["label"] == example["label"]]
    numbered = "\n".join(f"{number}. {reason['hint']}" for number, reason in enumerate(options, 1))
    context = passage(example, max_words, TARGET)["text"]
    content = (
        "Below is a passage from a historical newspaper. The annotators of HIPE-2020 labelled the place name "
        f"between {TARGET[0]} and {TARGET[1]} as {LABELS[example['label']]}.\n"
        f"Which reason best explains that label? Answer with the number only.\n{numbered}\n\nContext: {context}"
    )
    return [{"role": "user", "content": content}], options


def parse_choice(answer, count):
    """The number GLM answered (1 to count), as a 0-based index, or None."""
    match = re.search(r"\d+", answer or "")
    if match and 1 <= int(match.group()) <= count:
        return int(match.group()) - 1
    return None


def make_gold_reasons(backend, examples, max_words=64):
    """One record per example: its gold reason (the label's first reason if GLM's answer is unusable)."""
    requests = [gold_reason_messages(example, max_words) for example in examples]
    answers = backend.classify([messages for messages, _ in requests])
    records = []
    for example, (_, options), answer in zip(examples, requests, answers):
        choice = parse_choice(answer["answer"], len(options))
        records.append({"id": example["id"], "label": example["label"],
                        "reason": options[choice if choice is not None else 0]["key"],
                        "fallback": choice is None})
    return records


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="+", required=True, help="training sets only, e.g. hipe_fr_train hipe_de_train")
    parser.add_argument("--model", default="zai-org/GLM-5.3-Flash", help="the API model that picks the reasons")
    parser.add_argument("--api-base", default=API_BASE)
    parser.add_argument("--api-key-file", default="~/.rcp_api_key", help="a file only you can read (chmod 600)")
    parser.add_argument("--reasoning-effort", default="low", help="GLM-5.3: low or default")
    parser.add_argument("--max-words", type=int, default=64)
    parser.add_argument("--limit", type=int, help="a pilot: only this many mentions per set (a fixed random sample)")
    parser.add_argument("--data-dir", help="default: data/processed")
    args = parser.parse_args(argv)
    for name in args.sets:
        if not name.endswith("_train"):
            parser.error(f"{name}: gold reasons are made for training sets only")
    return args


def main(argv=None):
    args = parse_args(argv)
    extra = {} if args.reasoning_effort in (None, "default") else {"reasoning_effort": args.reasoning_effort}
    model = Path(args.model).name
    cache = common.ROOT / "logs" / "reasons" / f"{model}_effort{args.reasoning_effort}.jsonl"
    backend = ApiBackend(args.model, args.api_base, args.api_key_file, cache, extra=extra)
    for name in args.sets:
        examples = load_examples(name, args.data_dir)
        if args.limit and args.limit < len(examples):
            examples = random.Random(42).sample(examples, args.limit)
        records = make_gold_reasons(backend, examples, args.max_words)
        path = reasons_path(name if not args.limit else f"{name}_n{args.limit}", args.data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        counts = Counter(record["reason"] for record in records)
        fallbacks = sum(record["fallback"] for record in records)
        print(f"{name}: {len(records)} mentions -> {path}; unusable answers (first reason used): {fallbacks}")
        for reason in REASONS:
            print(f"  {LABELS[reason['label']]:9s} {reason['key']:12s} {counts[reason['key']]}")
    print(f"new API calls: {backend.new_calls}; GLM's answers are kept in {cache}")


if __name__ == "__main__":
    main()
