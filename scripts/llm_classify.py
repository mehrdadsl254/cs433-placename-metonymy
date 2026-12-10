"""Approach B: one instruction-tuned LLM labels each place name, zero-shot or few-shot.

The prompt follows the template of the lab's experiment guide (the shared
prompted baseline with Group 3): instruction, label definitions, (few-shot)
fixed demonstrations from the training set, and the context with the target
marked "[TARGET]Paris[/TARGET]" (up to 64 HIPE tokens on each side by default).

With a local model (--backend hf), the model does not write free text. We
compute the likelihood of each of the two complete label strings, "literal"
and "metonymic", right after the prompt, and keep the larger one (one of the
two read-outs the guide allows; no invalid answers). Both log-likelihoods are
saved as the raw response. It needs one forward pass per label and mention;
report this with the cost.

With --think (a local model with a thinking mode, such as Qwen3), the model
first writes its reasoning (a chain of thought, sampled), and then the two
labels are scored right after it, in the same way; only the reasoning is new.

With --backend api (a model behind an OpenAI-compatible service, e.g.
GLM-5.3-Flash on EPFL's RCP AI-as-a-Service), the model writes its answer at
temperature 0 and parse_answer reads the label (the guide's other read-out; an
invalid answer counts as wrong). This needs no GPU.

Run from the project2 folder, on the lab server with one free GPU (never 3):
    CUDA_VISIBLE_DEVICES=2 python scripts/llm_classify.py --model MODEL --dev hipe_fr_dev --shots 0
    CUDA_VISIBLE_DEVICES=2 python scripts/llm_classify.py --model MODEL --dev hipe_fr_dev --shots 8 --train hipe_fr_train
    python scripts/llm_classify.py --backend api --model zai-org/GLM-5.3-Flash --dev hipe_fr_dev --reasoning-effort low

Results go to results/runs/<run name>/ as for train_encoder.py. Test sets are
predicted and scored only when named with --final-test.
"""
import argparse
import hashlib
import http.client
import inspect
import json
import math
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

import common
from common import data_versions, load_examples, run_info, scores, write_json, write_jsonl
from passages import TARGET, passage

LABELS = ["literal", "metonymic"]  # index = label (0 literal, 1 metonymic)

# The lab's proposed shared prompt (impresso-metonymy-workbench, EXPERIMENT_GUIDE
# section 3.4), following the Impresso guidelines. To be confirmed with Group 3.
INSTRUCTIONS = """Instruction: Classify the marked place name as literal or metonymic.
Definitions:
literal = the place itself (territory, town, street, building, facility);
metonymic = the name stands for something associated with it, including political occurrences (a country or city acting as a government or administration), teams, or another location such as its station."""
QUESTION = "Answer with one label: literal or metonymic."

# An ablation, not the shared prompt (--definition narrow). Written once, on 26 Nov,
# from training mentions: HIPE's metonymic place names are almost all the state or
# another organisation (metonymic-org: 440 of 445 in French train), plus a few that
# stand for another place (metonymic-loc). Every clause has a training example
# (literal: "résidant en Suisse", "la situation politique de la Suisse", "die
# Schönheiten der Schweiz", "Zimmermann (Schweiz)" in results, the title "Echos
# aus der Schweiz"; metonymic: "la convention postale avec l'Autriche", "der
# Krieg mit Oesterreich", "England [hat] auf neue Unterhandlungen angetragen",
# "Oesterreich [hat] keinen Länderkampf gewonnen").
INSTRUCTIONS_NARROW = """Instruction: Classify the marked place name as literal or metonymic.
Definitions:
literal = the place itself: a territory, town, street, building or facility, including where something is, happens, comes from or goes, and the country or town as a whole (its situation, landscape or borders), a nationality label, or a place inside a title;
metonymic = the name stands for an organisation: mostly the state as a political, diplomatic or military actor (its government, administration, army or diplomats, for instance a country that decides, negotiates, signs, or is a party to a treaty or a war), or a sports team; or the name stands for another place, such as its station or airport."""
DEFINITIONS = {"shared": INSTRUCTIONS, "narrow": INSTRUCTIONS_NARROW}
# Another ablation (--base-rate-from): one sentence with the share of metonymic
# mentions in a training set, against the models' habit of saying metonymic too often.
BASE_RATE = "Note: in this collection about {percent}% of the marked place names are metonymic; the rest are literal."


# Thinking mode (--think): the sampling settings of the Qwen3 model card, which warns against
# greedy decoding in this mode (it loops). One run is one draw, with the seed of --seed.
THINK_SAMPLING = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20}
THINK_MAX_NEW_TOKENS = 4096
THINK_END = "</think>"


def instruction_text(definition="shared", base_rate_percent=None):
    """The instruction and definitions block; the shared prompt by default."""
    text = DEFINITIONS[definition]
    if base_rate_percent is not None:
        text += "\n" + BASE_RATE.format(percent=base_rate_percent)
    return text


# ---------- Prompts ----------


def choose_shots(train, k, seed, balance="half"):
    """k labelled training examples in random order: half of them metonymic, or
    (balance="natural") as many as in the training data, rounded (2 of 16 in HIPE)."""
    if k == 0:
        return []
    rng = random.Random(seed)
    literal = [example for example in train if example["label"] == 0]
    metonymic = [example for example in train if example["label"] == 1]
    n_metonymic = k // 2 if balance == "half" else round(k * len(metonymic) / len(train))
    shots = rng.sample(literal, k - n_metonymic) + rng.sample(metonymic, n_metonymic)
    rng.shuffle(shots)
    return shots


def similar_shots(train, examples, k, max_words=64, sentence_only=False):
    """For each example, the k training mentions with the most similar passages.

    Similarity is the cosine of TF-IDF vectors over the lower-case words of
    the passages (train only, so no dev or test text is ever shown). The
    labels of the chosen examples are not balanced: they follow the
    neighbours. The most similar example comes last, nearest the question.
    """
    from collections import Counter

    from scipy.sparse import csr_matrix

    def words(example):
        return re.findall(r"\w+", passage(example, max_words, None, sentence_only)["text"].lower())

    train_words = [words(example) for example in train]
    vocabulary = {}
    for word_list in train_words:
        for word in word_list:
            vocabulary.setdefault(word, len(vocabulary))

    def tf_idf(word_lists, idf=None):
        rows, columns, values = [], [], []
        for row, word_list in enumerate(word_lists):
            for column, count in Counter(vocabulary[w] for w in word_list if w in vocabulary).items():
                rows.append(row)
                columns.append(column)
                values.append(count)
        counts = csr_matrix((values, (rows, columns)), shape=(len(word_lists), len(vocabulary)), dtype=float)
        if idf is None:
            document_frequency = np.bincount(counts.indices, minlength=len(vocabulary))
            idf = np.log((1 + len(word_lists)) / (1 + document_frequency)) + 1
        weighted = csr_matrix(counts.multiply(idf))
        norms = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
        norms[norms == 0] = 1
        return csr_matrix(weighted.multiply(1 / norms[:, None])), idf

    train_vectors, idf = tf_idf(train_words)
    query_vectors, _ = tf_idf([words(example) for example in examples], idf)
    similarity = (query_vectors @ train_vectors.T).toarray()
    chosen = []
    for row in similarity:
        nearest = np.argsort(-row, kind="stable")[:k]  # ties: the earlier training mention
        chosen.append([train[i] for i in nearest[::-1]])  # most similar last
    return chosen


def build_messages(example, shots, max_words=64, shot_max_words=None, sentence_only=False, instructions=INSTRUCTIONS,
                   question=QUESTION):
    """One user message: instruction and definitions, demonstrations (if any),
    then the context to classify. Demonstrations use the same context rule
    unless shot_max_words is given."""
    shot_words = max_words if shot_max_words is None else shot_max_words
    parts = [instructions]
    if shots:
        parts.append("Examples:")
        for shot in shots:
            context = passage(shot, shot_words, TARGET, sentence_only)["text"]
            parts.append(f"Context: {context}\nAnswer: {LABELS[shot['label']]}")
    context = passage(example, max_words, TARGET, sentence_only)["text"]
    parts.append(f"Context: {context}\n{question}")
    return [{"role": "user", "content": "\n\n".join(parts)}]


# ---------- Backends: prompt text, token count, label log-probabilities ----------


class FakeBackend:
    """For tests only: says METONYMIC when the passage to label contains a cue word."""

    def __init__(self, cue="rejected"):
        self.cue = cue
        self.info = {"backend": "fake"}

    def prompt_text(self, messages):
        return messages[-1]["content"]

    def count_tokens(self, text):
        return len(text.split())

    def prepare(self, texts):
        return None

    def label_log_probs(self, texts, prepared=None):
        rows = []
        for text in texts:
            query = text.rsplit("Context:", 1)[-1]
            metonymic = 0.9 if self.cue in query else 0.1
            rows.append(np.log([1 - metonymic, metonymic]))
        self.last_label_mass = np.ones(len(texts))
        self.last_raw_scores = np.array(rows)
        return np.array(rows)


def pinned(revision):
    """from_pretrained arguments for a pinned commit of the Hugging Face model (none: the latest)."""
    return {"revision": revision} if revision else {}


def load_causal_lm(name, dtype, revision=None):
    import transformers

    try:
        return transformers.AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **pinned(revision))
    except ValueError:
        # Models that also read images (e.g. Ministral 3) load with this class;
        # we only give them text.
        return transformers.AutoModelForImageTextToText.from_pretrained(name, dtype=dtype, **pinned(revision))


def load_tokenizer(model_name, revision=None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, **pinned(revision))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def forward_options(model):
    """Which optional arguments the model's forward() accepts."""
    parameters = inspect.signature(model.forward).parameters
    keep = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in parameters), None)
    return keep, "position_ids" in parameters


def score_label_sequences(model, sequences, label_lengths, pad_id, device, keep_argument=None, use_position_ids=True):
    """Sum of the log-probabilities of the last label_lengths[r] tokens of each sequence.

    Returns a tensor. Gradients flow through it unless the caller turns them
    off, so LoRA training (train_llm_lora.py) uses exactly this readout.
    """
    import torch

    width = max(len(s) for s in sequences)
    widest_label = max(label_lengths)
    input_ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, sequence in enumerate(sequences):  # left padding: every sequence ends at the right edge
        input_ids[row, width - len(sequence) :] = torch.tensor(sequence)
        attention[row, width - len(sequence) :] = 1
    arguments = {"input_ids": input_ids.to(device), "attention_mask": attention.to(device)}
    if use_position_ids:
        arguments["position_ids"] = (arguments["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    if keep_argument:
        arguments[keep_argument] = widest_label + 1
    # Kept positions predict the next token; the label tokens are the last ones.
    kept = torch.log_softmax(model(**arguments).logits[:, -(widest_label + 1) :, :].float(), dim=-1)
    totals = []
    for row, (sequence, length) in enumerate(zip(sequences, label_lengths)):
        targets = sequence[-length:]
        first = widest_label - length
        totals.append(sum(kept[row, first + i, token] for i, token in enumerate(targets)))
    return torch.stack(totals)


class HFBackend:
    """A Hugging Face chat model, run with PyTorch.

    Loads model_name, or uses an already loaded model and tokenizer (as
    train_llm_lora.py does with its adapted model).
    """

    def __init__(self, model_name=None, device=None, dtype="auto", batch_size=4, model=None, tokenizer=None,
                 revision=None):
        import torch

        self.torch = torch
        self.device = device
        self.tokenizer = tokenizer or load_tokenizer(model_name, revision)
        if dtype == "auto":
            dtype = "float16" if device.type == "cuda" else "float32"
        if model is None:
            model = load_causal_lm(model_name, getattr(torch, dtype), revision).to(device).eval()
        self.model = model
        self.keep_argument, self.position_ids = forward_options(model)
        # Without position ids, left padding would shift positions: one at a time.
        self.batch_size = batch_size if self.position_ids else 1
        self.info = {
            "backend": "hf",
            "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
            "parameters": sum(p.numel() for p in model.parameters()),
            "chat_template": bool(self.tokenizer.chat_template),
            # The commit the weights came from (Hugging Face models; empty for a local folder).
            "model_commit": getattr(model.config, "_commit_hash", None) or "",
        }

    def prompt_text(self, messages):
        if self.tokenizer.chat_template:
            # enable_thinking=False: models with a thinking mode (Qwen3) answer
            # at once instead of starting with "<think>"; other templates ignore it.
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
        return "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages) + "Assistant:"

    def count_tokens(self, text):
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def split_label_tokens(self, prompt):
        """Token ids of the prompt, and of each label written right after it.

        The prompt's own tokens must stay the same when a label is appended,
        so that we score exactly the label.
        """
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        labels = []
        for label in LABELS:
            ids = self.tokenizer(prompt + label, add_special_tokens=False)["input_ids"]
            if ids[: len(prompt_ids)] != prompt_ids or len(ids) == len(prompt_ids):
                raise ValueError(f"'{label}' changes the prompt's last tokens; cannot score it")
            labels.append(ids[len(prompt_ids) :])
        return prompt_ids, labels

    def sequence_log_probs(self, sequences, label_lengths):
        return score_label_sequences(
            self.model, sequences, label_lengths, self.tokenizer.pad_token_id, self.device,
            self.keep_argument, self.position_ids,
        )

    def prepare(self, texts):
        """Tokenise the prompts and both answers (done before timing starts)."""
        return [self.split_label_tokens(text) for text in texts]

    def answer_log_likelihoods(self, split):
        """log P(answer | prompt) for every prompt (row) and answer (column), each answer scored whole."""
        torch = self.torch
        answers = len(split[0][1])
        scores = np.zeros((len(split), answers))
        was_training = self.model.training
        self.model.eval()
        # Batches of similar length waste less compute on padding (fairer cost numbers).
        order = sorted(range(len(split)), key=lambda i: len(split[i][0]))
        with torch.no_grad():
            for column in range(answers):
                for start in range(0, len(order), self.batch_size):
                    rows = order[start : start + self.batch_size]
                    sequences = [split[i][0] + split[i][1][column] for i in rows]
                    lengths = [len(split[i][1][column]) for i in rows]
                    values = self.sequence_log_probs(sequences, lengths)
                    scores[rows, column] = values.float().cpu().numpy()
        self.model.train(was_training)
        return scores

    def label_log_probs(self, texts, prepared=None):
        """Log-probabilities of the two answers, normalised over the two.

        Each answer is scored as a whole (all its tokens), so a label that
        starts with a common token (Qwen3 splits LITERAL as "L" + ...) is not
        favoured. One forward pass per label and mention, no generation.
        last_label_mass keeps the probability that the model's answer starts
        with one of the two labels at all: if it is small, check the prompt.
        """
        split = prepared if prepared is not None else self.prepare(texts)
        self.info["label_tokens"] = [self.tokenizer.convert_ids_to_tokens(ids) for ids in split[0][1]]
        scores = self.answer_log_likelihoods(split)
        total = np.logaddexp(scores[:, 0], scores[:, 1])
        if not np.isfinite(total).all():
            raise FloatingPointError("the LLM gave NaN or infinite scores; try --dtype float32")
        self.last_label_mass = np.exp(total)
        self.last_raw_scores = scores
        return scores - total[:, None]


def split_reasoning(new_ids, end_id, stop_ids):
    """The reasoning at the start of the generated ids, and how it ended.

    "finished": the ids up to and with </think> (end_id). "ended early": another
    stop token came first (the ids before it). "cut off": none came.
    """
    for position, token in enumerate(new_ids):
        if token == end_id:
            return new_ids[: position + 1], "finished"
        if token in stop_ids:
            return new_ids[:position], "ended early"
    return new_ids, "cut off"


class ThinkingBackend(HFBackend):
    """A model with a thinking mode (Qwen3): it writes its reasoning, then the labels are scored.

    The prompt is the no-thinking one with enable_thinking=True, and the labels
    are scored by the same code, only after the model's own reasoning and the
    blank line that follows "</think>". So the reasoning is the only
    difference. Reasoning that does not end with "</think>" has no label scores
    (invalid). It is sampled (THINK_SAMPLING), batch by batch, with a fixed seed.
    """

    def __init__(self, model_name=None, device=None, dtype="auto", batch_size=4, model=None, tokenizer=None,
                 revision=None, max_new_tokens=THINK_MAX_NEW_TOKENS, think_batch_size=16, seed=42):
        super().__init__(model_name, device, dtype, batch_size, model, tokenizer, revision)
        self.max_new_tokens, self.think_batch_size, self.seed = max_new_tokens, think_batch_size, seed
        self.end_id = self.tokenizer.convert_tokens_to_ids(THINK_END)
        if self.end_id in (None, self.tokenizer.unk_token_id):
            raise ValueError(f"this model has no {THINK_END} token: no thinking mode")
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        self.stop_ids = {int(i) for i in [*eos, self.tokenizer.eos_token_id] if i is not None} - {self.end_id}
        # What follows the reasoning: the blank line, then a label. Each label's own tokens
        # (those of the no-thinking prompt, which ends the same way).
        ending = self.tokenizer(THINK_END + "\n\n", add_special_tokens=False)["input_ids"]
        if ending[0] != self.end_id:
            raise ValueError(f"{THINK_END} is not one token here")
        self.after_ids = ending[1:]
        self.label_ids = []
        for label in LABELS:
            ids = self.tokenizer(THINK_END + "\n\n" + label, add_special_tokens=False)["input_ids"]
            if ids[: len(ending)] != ending or len(ids) == len(ending):
                raise ValueError(f"'{label}' changes the tokens before it; cannot score it")
            self.label_ids.append(ids[len(ending) :])
        self.info["thinking"] = {"max_new_tokens": max_new_tokens, "batch_size": think_batch_size, "seed": seed,
                                 "sampling": THINK_SAMPLING, "label_ids": self.label_ids}

    def prompt_text(self, messages):
        if not self.tokenizer.chat_template:
            raise ValueError("thinking mode needs the model's chat template")
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=True)

    def reason(self, texts):
        """The sampled reasoning of each prompt: (prompt ids, reasoning ids, how it ended), in the order of texts."""
        torch = self.torch
        prompts = [self.tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        pad = self.tokenizer.pad_token_id
        was_training = self.model.training
        self.model.eval()
        torch.manual_seed(self.seed)
        with torch.no_grad():
            for number, start in enumerate(range(0, len(order), self.think_batch_size), 1):
                started = time.perf_counter()
                rows = order[start : start + self.think_batch_size]
                width = max(len(prompts[i]) for i in rows)
                input_ids = torch.full((len(rows), width), pad, dtype=torch.long)
                attention = torch.zeros((len(rows), width), dtype=torch.long)
                for row, i in enumerate(rows):  # left padding: every prompt ends at the right edge
                    input_ids[row, width - len(prompts[i]) :] = torch.tensor(prompts[i])
                    attention[row, width - len(prompts[i]) :] = 1
                generated = self.model.generate(
                    input_ids=input_ids.to(self.device), attention_mask=attention.to(self.device),
                    max_new_tokens=self.max_new_tokens, eos_token_id=[self.end_id, *sorted(self.stop_ids)],
                    pad_token_id=pad, **THINK_SAMPLING)
                new = generated[:, width:].tolist()
                for row, i in enumerate(rows):
                    ids, ending = split_reasoning(new[row], self.end_id, self.stop_ids)
                    out[i] = (prompts[i], ids, ending)
                longest = max(len(out[i][1]) for i in rows)
                print(f"  reasoning: batch {number}/{-(-len(order) // self.think_batch_size)}, {len(rows)} mentions, "
                      f"longest {longest} tokens, {time.perf_counter() - started:.0f} s", flush=True)
        self.model.train(was_training)
        return out

    def think_and_score(self, texts):
        """One record per prompt: how the reasoning ended, its length, its text and the labels' scores (None: invalid)."""
        reasoned = self.reason(texts)
        records = [{"ending": ending, "reasoning_tokens": len(ids), "reasoning": self.tokenizer.decode(ids),
                    "prob_metonymic": None, "label_mass": None, "log_likelihoods": None}
                   for _, ids, ending in reasoned]
        finished = [i for i, (_, _, ending) in enumerate(reasoned) if ending == "finished"]
        if finished:
            prepared = [(prompt + ids + self.after_ids, self.label_ids) for prompt, ids, _ in (reasoned[i] for i in finished)]
            log_probs = self.label_log_probs([""] * len(finished), prepared)
            for row, i in enumerate(finished):
                records[i]["prob_metonymic"] = float(np.exp(log_probs[row, 1]))
                records[i]["label_mass"] = float(self.last_label_mass[row])
                records[i]["log_likelihoods"] = [float(v) for v in self.last_raw_scores[row]]
        return records


# ---------- API backend: a chat model behind an OpenAI-compatible service ----------

API_BASE = "https://inference.rcp.epfl.ch/v1"  # EPFL RCP AI-as-a-Service
RETRY_WAITS = [5, 10, 20, 40, 80, 160, 300, 300]  # seconds before each new try
RETRY_CODES = {408, 409, 425, 429, 500, 502, 503, 504}  # busy or briefly broken service
ANSWER_START = re.compile(r"[\s*_\"'`]*(?:(?:answer|label)\s*:\s*[\s*_\"'`]*)?([a-z]+)", re.IGNORECASE)


def read_api_key(path):
    """The API key, from a file only its owner can read (chmod 600).

    Never put the key on a command line: other users of the server can see
    command lines. It is never printed or written to logs or results.
    """
    path = Path(path).expanduser()
    if path.stat().st_mode & 0o077:
        sys.exit(f"{path} can be read by other users; run: chmod 600 {path}")
    key = path.read_text().strip()
    if not key:
        sys.exit(f"{path} is empty")
    return key


def parse_answer(text):
    """The label parser: 'literal', 'metonymic' or 'invalid' (guide, section 3.4).

    The answer must start with a label. Case, spaces, markdown stars, quotes
    and an "Answer:" or "Label:" prefix are ignored, and so is any text after
    the label ("**Metonymic**. Berlin stands for ..." is metonymic). Anything
    else is invalid, including an empty answer. "It is metonymic" is invalid
    too: explanations often name both labels. If reasoning is still in the
    text, only what follows the last "</think>" counts.
    """
    if not text:
        return "invalid"
    match = ANSWER_START.match(text.rsplit("</think>", 1)[-1])
    word = match.group(1).lower() if match else ""
    return word if word in LABELS else "invalid"


def clean_token(token):
    """A token without spaces, markdown stars, quotes or colons, in lower case."""
    return token.strip().strip("*_\"'`:").lower()


def label_probability(tokens, reasoning_tokens=0):
    """P(metonymic) at the answer's first word, from the top log-probs there.

    tokens is the "logprobs.content" list of a chat response. The reasoning
    (up to "</think>", or its first reasoning_tokens tokens) is skipped, then
    markdown, quotes and an "Answer:" prefix. Each label gets the probability
    of the listed tokens that begin it ("met", "Met", "metonymic"). Returns
    (p, mass): p is normalised over the two labels; mass is their share of
    all tokens at that point (small = the model wanted to write something
    else). (None, None) without log-probs, or when the answer does not start
    with a label. After a long reasoning, p is usually close to 0 or 1.
    """
    if not tokens:
        return None, None
    ends = [i for i, token in enumerate(tokens) if token["token"].strip() == "</think>"]
    for position in tokens[ends[-1] + 1 if ends else reasoning_tokens :]:
        word = clean_token(position["token"])
        if word in ("", "answer", "label"):
            continue
        if not any(label.startswith(word) for label in LABELS):
            return None, None
        mass = [0.0, 0.0]
        for option in position.get("top_logprobs") or []:
            option_word = clean_token(option["token"])
            for index, label in enumerate(LABELS):
                if option_word and label.startswith(option_word):
                    mass[index] += math.exp(option["logprob"])
        total = mass[0] + mass[1]
        return (mass[1] / total, total) if total > 0 else (None, None)
    return None, None


def answer_record(response, request_md5, seconds):
    """What we keep of one response: the answer's start, tokens and time (no reasoning text, no prompt)."""
    choice = response["choices"][0]
    message = choice.get("message") or {}
    usage = response.get("usage") or {}
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    answer = (message.get("content") or "").rsplit("</think>", 1)[-1].strip()
    p, mass = label_probability((choice.get("logprobs") or {}).get("content"), reasoning)
    return {
        "request_md5": request_md5,
        "answer": answer[:200],  # the label and the start of any explanation
        "prob_metonymic": p,
        "label_mass": mass,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": usage.get("completion_tokens") or 0,
        "reasoning_tokens": reasoning,
        "seconds": round(seconds, 3),
        "model": response.get("model"),
    }


class ApiBackend:
    """A chat model behind an OpenAI-compatible API, e.g. GLM-5.3 on EPFL's RCP.

    The model writes its answer at temperature 0 (after its own reasoning, if
    it reasons) and parse_answer reads the label. One request at a time (the
    RCP student key allows one). Every answer is added to a cache file at
    once, so a stopped run continues where it stopped. The cache is keyed by
    the whole request, so a changed prompt or setting is asked again. Answers
    may quote the newspaper text: keep the cache in logs/ (out of Git), never
    in results/.
    """

    def __init__(self, model, api_base, key_file, cache_path, max_answer_tokens=2048, extra=None, retry_tokens=None):
        self.model = model
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.key = read_api_key(key_file)
        self.max_answer_tokens = max_answer_tokens
        # An answer cut off with no label is asked once more with this room. At temperature 0
        # the answer is the same as with this room from the start, so earlier answers are kept.
        self.retry_tokens = retry_tokens
        self.discarded = []  # the cut-off first tries that were asked again (their time and tokens count)
        self.extra = extra or {}
        self.cache_path = Path(cache_path)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self.cache[record["request_md5"]] = record
        self.new_calls = 0
        self.info = {
            "backend": "api",
            "api_base": api_base,
            "mode": "written answer at temperature 0, parsed into literal / metonymic / invalid (invalid counts "
                    "as wrong); P(metonymic) from the top log-probs at the answer's first word",
            "max_answer_tokens": max_answer_tokens,
            "retry_cut_off_tokens": retry_tokens,
            "extra_request_fields": self.extra,
        }

    def request_body(self, messages, max_tokens=None):
        return {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": max_tokens or self.max_answer_tokens, "logprobs": True, "top_logprobs": 20, **self.extra}

    def post(self, body):
        """Send one request; wait and try again while the service is busy or out of reach."""
        data = json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                request = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=300) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_CODES:
                    detail = error.read().decode(errors="replace")[:300].replace(self.key, "<key>")
                    sys.exit(f"API error {error.code}: {detail}")
                problem = f"HTTP {error.code}"
            # HTTPException covers a response cut short (IncompleteRead): answers with
            # reasoning log-probs can be a few MB.
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError,
                    http.client.HTTPException) as error:
                problem = type(error).__name__
            if attempt == len(RETRY_WAITS):
                break
            print(f"  {problem}; trying again in {RETRY_WAITS[attempt]} s", flush=True)
            time.sleep(RETRY_WAITS[attempt])
        sys.exit("no answer from the API after several tries; run the same command again to continue")

    def ask(self, body, cache_file):
        """The answer record for one request body, from the cache or the API."""
        request_md5 = hashlib.md5(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if request_md5 not in self.cache:
            started = time.perf_counter()
            response = self.post(body)
            record = answer_record(response, request_md5, time.perf_counter() - started)
            cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache_file.flush()
            self.cache[request_md5] = record
            self.new_calls += 1
        return self.cache[request_md5]

    def classify(self, prompts):
        """One answer record per prompt (a list of chat messages), from the cache or the API."""
        records = []
        self.discarded = []
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as cache_file:
            for number, messages in enumerate(prompts, 1):
                record = self.ask(self.request_body(messages), cache_file)
                cut_off = record["finish_reason"] == "length" and parse_answer(record["answer"]) not in LABELS
                if cut_off and self.retry_tokens and self.retry_tokens > self.max_answer_tokens:
                    self.discarded.append(record)
                    record = self.ask(self.request_body(messages, self.retry_tokens), cache_file)
                records.append(record)
                if number % 100 == 0:
                    print(f"  {number}/{len(prompts)} answers", flush=True)
        return records


# ---------- Main ----------


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="Hugging Face id or local folder, or the API's model name "
                        "(not needed for --backend fake)")
    parser.add_argument("--backend", choices=["hf", "api", "fake"], default="hf",
                        help="hf = local Hugging Face model; api = OpenAI-compatible service; fake = tests")
    parser.add_argument("--dev", required=True, help="set for every prompt choice, e.g. hipe_fr_dev")
    parser.add_argument("--context", choices=["window", "sentence"], default="window",
                        help="window = up to --max-words tokens; sentence = only the target's sentence (within it)")
    parser.add_argument("--eval", nargs="*", default=[], help="extra sets to predict (not test sets)")
    parser.add_argument("--final-test", nargs="*", default=[], help="test sets: only for the final evaluation")
    parser.add_argument("--train", nargs="*", default=[], help="where few-shot examples come from")
    parser.add_argument("--shots", type=int, default=0, help="number of examples in the prompt")
    parser.add_argument("--shot-selection", choices=["random", "similar"], default="random",
                        help="random = one fixed set, half metonymic (the seed decides); similar = for each "
                        "mention, the training mentions with the most similar passages (TF-IDF)")
    parser.add_argument("--shot-balance", choices=["half", "natural"], default="half",
                        help="random examples: half metonymic, or as many as in the training data")
    parser.add_argument("--definition", choices=sorted(DEFINITIONS), default="shared",
                        help="shared = the lab's shared prompt; narrow = an ablation written from training "
                             "mentions (the state or a team acting; see INSTRUCTIONS_NARROW)")
    parser.add_argument("--instructions-file", help="the instruction block from a file instead of --definition, "
                        "e.g. the prompt search's best_instruction.txt (scripts/prompt_search.py)")
    parser.add_argument("--base-rate-from", metavar="SET",
                        help="an ablation: add one sentence giving the share of metonymic mentions in this "
                             "training set (never a set that is predicted)")
    parser.add_argument("--seed", type=int, default=42, help="which examples are drawn (lab seeds: 42, 123, 456)")
    parser.add_argument("--max-words", type=int, default=64,
                        help="HIPE tokens of context on each side (lab's shared baseline: 64)")
    parser.add_argument("--shot-max-words", type=int, help="context of a demonstration (default: as --max-words)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--revision", help="commit of the Hugging Face model, so every run uses the same weights "
                        "(the shared prompted baseline pins one)")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", help="default: results/runs/<run name>")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="build and show the prompts only; no model")
    think = parser.add_argument_group("thinking mode (--backend hf)")
    think.add_argument("--think", action="store_true", help="the model writes its reasoning (a chain of thought) "
                       "before the labels are scored; a model with a thinking mode, such as Qwen3")
    think.add_argument("--think-max-new-tokens", type=int, default=THINK_MAX_NEW_TOKENS,
                       help="reasoning longer than this has no answer (invalid)")
    think.add_argument("--think-batch-size", type=int, default=16, help="mentions per batch while reasoning")
    think.add_argument("--think-log-dir", help="where the reasoning text is kept, out of Git (default: "
                       "logs/thinking/<run name>)")
    api = parser.add_argument_group("API backend (--backend api)")
    api.add_argument("--api-base", default=API_BASE, help="service address (default: EPFL RCP AI-as-a-Service)")
    api.add_argument("--api-key-file", default="~/.rcp_api_key", help="file holding the key, readable only by you")
    api.add_argument("--api-cache", help="answers kept to continue a stopped run (default: "
                     "logs/api_cache/<run name>.jsonl); a new file asks every question again")
    api.add_argument("--max-answer-tokens", type=int, default=2048, help="room for the reasoning and the answer")
    api.add_argument("--retry-cut-off", type=int, metavar="TOKENS",
                     help="ask an answer cut off with no label once more with this much room (earlier "
                          "answers come from the cache)")
    api.add_argument("--reasoning-effort", help="sent as reasoning_effort; for GLM-5.3: low (little or no "
                     "reasoning) or high; 'default' or nothing = not sent (the model's own: max for GLM-5.3)")
    api.add_argument("--api-extra", default="{}", help="more request fields, as a JSON object")
    args = parser.parse_args(argv)
    if args.shots and not args.train:
        parser.error("--shots needs --train (where the examples come from)")
    if args.backend in ("hf", "api") and not args.model and not args.dry_run:
        parser.error("--model is required")
    try:
        args.api_extra = json.loads(args.api_extra)
    except json.JSONDecodeError:
        parser.error("--api-extra must be a JSON object")
    if not isinstance(args.api_extra, dict):
        parser.error("--api-extra must be a JSON object")
    if args.think and args.backend != "hf":
        parser.error("--think is for --backend hf")
    if args.revision and args.backend != "hf":
        parser.error("--revision is for --backend hf")
    if args.backend != "api" and (args.reasoning_effort or args.api_extra or args.retry_cut_off):
        parser.error("--reasoning-effort, --api-extra and --retry-cut-off are for --backend api")
    if args.retry_cut_off is not None and args.retry_cut_off <= args.max_answer_tokens:
        parser.error("--retry-cut-off must be larger than --max-answer-tokens")
    if args.base_rate_from and args.base_rate_from in [args.dev, *args.eval, *args.final_test]:
        parser.error("--base-rate-from must be a training set, not a set that is predicted")
    if args.instructions_file and (args.definition != "shared" or args.base_rate_from):
        parser.error("--instructions-file replaces --definition and --base-rate-from")
    return args


def default_run_name(args):
    model = Path((args.model or args.backend).rstrip("/")).name
    setting = "zeroshot" if args.shots == 0 else f"{args.shots}shot_{'+'.join(args.train)}"
    if args.shots and getattr(args, "shot_selection", "random") == "similar":
        setting += "_similar"
    elif args.shots and getattr(args, "shot_balance", "half") == "natural":
        setting += "_natural"
    if getattr(args, "definition", "shared") != "shared":
        setting += f"_def{args.definition}"
    if getattr(args, "instructions_file", None):  # an instruction from a file, named after its folder
        setting += "_inst-" + Path(args.instructions_file).resolve().parent.name
    if getattr(args, "base_rate_from", None):
        setting += "_baserate"
    if getattr(args, "reasoning_effort", None) not in (None, "default"):
        setting += f"_effort{args.reasoning_effort}"
    if getattr(args, "retry_cut_off", None):
        setting += f"_retry{args.retry_cut_off}"
    if getattr(args, "think", False):
        setting += "_think"
    # The window stays right before the seed: context_study.py finds runs by "_w<window>_seed<seed>".
    setting += f"_w{args.max_words}" if args.max_words is not None else "_wall"
    if args.context == "sentence":
        setting += "_sentence"
    if args.final_test:  # final runs never overwrite the dev runs
        setting += "_final"
    # The dev set is in the name, so the French and German runs of one setting stay apart.
    return f"llm_{model}_{args.dev}_{setting}_seed{args.seed}"


def predict_sets(backend, sets, messages, final_test, output, device=None):
    """Score every set, write its predictions, and return its line for metrics.json."""
    results = {}
    for name, examples in sets.items():
        texts = [backend.prompt_text(m) for m in messages[name]]
        tokens = [backend.count_tokens(text) for text in texts]
        prepared = backend.prepare(texts)  # tokenising is not timed, as for the encoder
        started = time.perf_counter()
        log_probs = backend.label_log_probs(texts, prepared)
        if device is not None:
            from torch_utils import synchronize

            synchronize(device)
        seconds = time.perf_counter() - started
        probabilities = np.exp(log_probs[:, 1])
        labels = np.array([example["label"] for example in examples])
        predictions = (probabilities >= 0.5).astype(int)
        write_jsonl(
            output / f"predictions_{name}.jsonl",
            [
                {
                    "id": example["id"],
                    "label": example["label"],
                    "prob_metonymic": round(float(p), 6),
                    "prediction": int(p >= 0.5),
                    "loglik_literal": round(float(raw[0]), 4),
                    "loglik_metonymic": round(float(raw[1]), 4),
                    "prompt_tokens": n,
                }
                for example, p, n, raw in zip(examples, probabilities, tokens, backend.last_raw_scores)
            ],
        )
        results[name] = {
            **scores(labels, predictions),
            "mentions": len(examples),
            "metonymic": int(labels.sum()),
            "final_test": name in final_test,
            "predict_seconds": seconds,
            "ms_per_mention": 1000 * seconds / len(examples),
            "mean_prompt_tokens": float(np.mean(tokens)),
            "total_prompt_tokens": int(np.sum(tokens)),
            # Probability that the model's answer is one of the two labels at all.
            "mean_label_mass": float(np.mean(backend.last_label_mass)),
            "min_label_mass": float(np.min(backend.last_label_mass)),
        }
        print(f"{name}: macro-F1 {results[name]['macro_f1']:.4f} ({1000 * seconds / len(examples):.1f} ms per mention)")
    return results


def predict_sets_thinking(backend, sets, messages, final_test, output, device, log_dir):
    """Like predict_sets, for ThinkingBackend: the reasoning is sampled and the labels are scored after it.

    A mention whose reasoning did not end has no label scores: it is written as
    "invalid" and scored as wrong for its gold class, with no false positive, as
    for the API models. The reasoning itself (it may quote the newspaper) goes
    to log_dir, never to results/.
    """
    from torch_utils import synchronize

    results = {}
    for name, examples in sets.items():
        texts = [backend.prompt_text(m) for m in messages[name]]
        tokens = [backend.count_tokens(text) for text in texts]
        started = time.perf_counter()
        records = backend.think_and_score(texts)
        synchronize(device)
        seconds = time.perf_counter() - started
        labels = np.array([example["label"] for example in examples])
        # -1 = invalid: it never equals a label, so scores() counts it as wrong.
        predictions = np.array([-1 if r["prob_metonymic"] is None else int(r["prob_metonymic"] >= 0.5) for r in records])
        write_jsonl(
            output / f"predictions_{name}.jsonl",
            [
                {
                    "id": example["id"],
                    "label": example["label"],
                    "prob_metonymic": None if record["prob_metonymic"] is None else round(record["prob_metonymic"], 6),
                    "prediction": int(value) if value >= 0 else "invalid",
                    "loglik_literal": None if record["log_likelihoods"] is None else round(record["log_likelihoods"][0], 4),
                    "loglik_metonymic": None if record["log_likelihoods"] is None else round(record["log_likelihoods"][1], 4),
                    "prompt_tokens": n,
                    "reasoning_tokens": record["reasoning_tokens"],
                    "reasoning_ending": record["ending"],
                }
                for example, record, value, n in zip(examples, records, predictions, tokens)
            ],
        )
        log_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(log_dir / f"{name}.jsonl",
                    [{"id": example["id"], "ending": record["ending"], "reasoning": record["reasoning"]}
                     for example, record in zip(examples, records)])
        masses = [record["label_mass"] for record in records if record["label_mass"] is not None]
        lengths = [record["reasoning_tokens"] for record in records]
        results[name] = {
            **scores(labels, predictions),
            "mentions": len(examples),
            "metonymic": int(labels.sum()),
            "final_test": name in final_test,
            "invalid": int(np.sum(predictions < 0)),
            "cut_off": sum(record["ending"] == "cut off" for record in records),
            "ended_early": sum(record["ending"] == "ended early" for record in records),
            "with_label_scores": len(masses),
            "predict_seconds": seconds,
            "ms_per_mention": 1000 * seconds / len(examples),
            "mean_prompt_tokens": float(np.mean(tokens)),
            "total_prompt_tokens": int(np.sum(tokens)),
            "mean_reasoning_tokens": float(np.mean(lengths)),
            "max_reasoning_tokens": int(np.max(lengths)),
            "total_reasoning_tokens": int(np.sum(lengths)),
            # Probability that the answer after the reasoning is one of the two labels at all.
            "mean_label_mass": float(np.mean(masses)) if masses else None,
            "min_label_mass": float(np.min(masses)) if masses else None,
        }
        r = results[name]
        print(f"{name}: macro-F1 {r['macro_f1']:.4f}, {r['invalid']} invalid ({r['cut_off']} cut off, {r['ended_early']} "
              f"ended early), {r['mean_reasoning_tokens']:.0f} reasoning tokens ({r['ms_per_mention']:.0f} ms per mention)")
    return results


def predict_sets_api(backend, sets, messages, final_test, output):
    """Like predict_sets, for the API backend: one written answer per mention.

    Time is the wall-clock time of each request, network and a shared service
    included, so it is not comparable with GPU time; token counts are the
    service's. An invalid answer is written as "invalid" and scored as wrong
    for its gold class, with no false positive, as score.py does.
    """
    results = {}
    for name, examples in sets.items():
        records = backend.classify(messages[name])
        labels = np.array([example["label"] for example in examples])
        answers = [parse_answer(record["answer"]) for record in records]
        # -1 = invalid: it never equals a label, so scores() counts it as wrong.
        predictions = np.array([LABELS.index(answer) if answer in LABELS else -1 for answer in answers])
        write_jsonl(
            output / f"predictions_{name}.jsonl",
            [
                {
                    "id": example["id"],
                    "label": example["label"],
                    "prediction": int(value) if value >= 0 else "invalid",
                    "prob_metonymic": None if record["prob_metonymic"] is None else round(record["prob_metonymic"], 6),
                    "prompt_tokens": record["prompt_tokens"],
                    "completion_tokens": record["completion_tokens"],
                    "reasoning_tokens": record["reasoning_tokens"],
                }
                for example, record, value in zip(examples, records, predictions)
            ],
        )
        spent = records + backend.discarded  # cut-off first tries that were asked again cost time too
        seconds = sum(record["seconds"] for record in spent)
        masses = [record["label_mass"] for record in records if record["label_mass"] is not None]
        results[name] = {
            **scores(labels, predictions),
            "mentions": len(examples),
            "metonymic": int(labels.sum()),
            "final_test": name in final_test,
            "invalid": int(np.sum(predictions < 0)),
            "cut_off": sum(record["finish_reason"] == "length" for record in records),
            "asked_again_after_cut_off": len(backend.discarded),
            "with_probability": len(masses),
            "mean_label_mass": float(np.mean(masses)) if masses else None,
            "predict_seconds": seconds,
            "ms_per_mention": 1000 * seconds / len(examples),
            "mean_prompt_tokens": float(np.mean([record["prompt_tokens"] for record in records])),
            "total_prompt_tokens": int(sum(record["prompt_tokens"] for record in spent)),
            "total_completion_tokens": int(sum(record["completion_tokens"] for record in spent)),
            "mean_reasoning_tokens": float(np.mean([record["reasoning_tokens"] for record in records])),
            "models_returned": sorted({record["model"] for record in records if record["model"]}),
        }
        r = results[name]
        again = f", {r['asked_again_after_cut_off']} asked again with more room" if backend.retry_tokens else ""
        print(f"{name}: macro-F1 {r['macro_f1']:.4f}, {r['invalid']} invalid, {r['cut_off']} cut off{again} "
              f"({r['ms_per_mention']:.0f} ms per mention, wall-clock)")
    return results


def main(argv=None):
    args = parse_args(argv)
    run_name = args.run_name or default_run_name(args)
    output = Path(args.output_dir or common.RESULTS / "runs" / run_name)
    if not args.dry_run and output.exists() and any(output.iterdir()) and not args.overwrite:
        sys.exit(f"{output} already has results; use --overwrite or another --run-name")

    train = [example for name in args.train for example in load_examples(name, args.data_dir)]
    similar = args.shots > 0 and args.shot_selection == "similar"
    shots = [] if similar else choose_shots(train, args.shots, args.seed, args.shot_balance)
    sets = {name: load_examples(name, args.data_dir) for name in [args.dev, *args.eval, *args.final_test]}
    sentence_only = args.context == "sentence"
    # The examples shown with each mention: one fixed set, or the most similar training mentions.
    shots_for = {
        name: similar_shots(train, examples, args.shots, args.max_words, sentence_only) if similar
        else [shots] * len(examples)
        for name, examples in sets.items()
    }
    base_rate = None
    if args.base_rate_from:
        source = load_examples(args.base_rate_from, args.data_dir)
        base_rate = round(100 * sum(example["label"] for example in source) / len(source))
    if args.instructions_file:
        instructions = Path(args.instructions_file).read_text(encoding="utf-8").strip()
    else:
        instructions = instruction_text(args.definition, base_rate)
    messages = {
        name: [build_messages(example, example_shots, args.max_words, args.shot_max_words, sentence_only, instructions)
               for example, example_shots in zip(examples, shots_for[name])]
        for name, examples in sets.items()
    }
    if args.dry_run:
        first = messages[args.dev][0][-1]["content"]
        words = [len(m[-1]["content"].split()) for m in messages[args.dev]]
        print(f"{len(messages[args.dev])} prompts for {args.dev}; words per prompt: mean {np.mean(words):.0f}, max {max(words)}")
        print("--- first prompt ---\n" + first)
        return

    started = time.perf_counter()
    if args.backend == "fake":
        backend, device = FakeBackend(), None
    elif args.backend == "api":
        extra = dict(args.api_extra)
        if args.reasoning_effort not in (None, "default"):
            extra["reasoning_effort"] = args.reasoning_effort
        cache = args.api_cache or common.ROOT / "logs" / "api_cache" / f"{run_name}.jsonl"
        backend = ApiBackend(args.model, args.api_base, args.api_key_file, cache, args.max_answer_tokens, extra,
                             args.retry_cut_off)
        device = None
    else:
        from torch_utils import choose_device, reset_peak_memory

        device = choose_device(args.device)
        if args.think:
            backend = ThinkingBackend(args.model, device, args.dtype, args.batch_size, revision=args.revision,
                                      max_new_tokens=args.think_max_new_tokens,
                                      think_batch_size=args.think_batch_size, seed=args.seed)
        else:
            backend = HFBackend(args.model, device, args.dtype, args.batch_size, revision=args.revision)
        reset_peak_memory(device)
    load_seconds = time.perf_counter() - started
    print(f"run {run_name}: model loaded in {load_seconds:.0f} s")

    summary = {
        "system": "llm-zero-shot" if args.shots == 0 else f"llm-{args.shots}-shot",
        "mode": ("thinking: the reasoning is sampled (Qwen3 model card settings), then full-label scoring after it "
                 "(one forward pass per label); no </think> within the token limit means invalid, counted as wrong"
                 if args.think else "full-label scoring (one forward pass per label, no generation)"),
        "load_seconds": load_seconds,
        "shots": [shot["id"] for shot in shots],
        "demonstrations": {
            "k": args.shots,
            "selection": "similar training mentions (TF-IDF), per mention" if similar else "one fixed random set",
            # For similar examples: the mean number of metonymic ones per prompt (dev set).
            "metonymic": round(float(np.mean([sum(s["label"] for s in example_shots)
                                              for example_shots in shots_for[args.dev]])), 2) if similar
                         else sum(shot["label"] for shot in shots),
            "languages": sorted({shot.get("language", "") for shot in train}) if similar
                         else sorted({shot.get("language", "") for shot in shots}),
        },
        "context": f"{args.context}, up to {args.max_words} tokens each side",
        "definition": args.definition,
        "base_rate_percent": base_rate,
        "prompt_md5": hashlib.md5((instructions + QUESTION).encode()).hexdigest(),
    }
    if args.backend == "api":
        summary["sets"] = predict_sets_api(backend, sets, messages, args.final_test, output)
        summary["new_api_calls"] = backend.new_calls
    elif args.think:
        log_dir = Path(args.think_log_dir) if args.think_log_dir else common.ROOT / "logs" / "thinking" / run_name
        summary["sets"] = predict_sets_thinking(backend, sets, messages, args.final_test, output, device, log_dir)
    else:
        summary["sets"] = predict_sets(backend, sets, messages, args.final_test, output, device)
    summary.update(backend.info)
    if device is not None:
        from torch_utils import device_name, peak_memory_mb

        summary.update({"peak_memory_mb": peak_memory_mb(device), "device": device_name(device)})
    write_json(output / "metrics.json", summary)
    write_json(
        output / "config.json",
        {**vars(args), "run_name": run_name, "instructions": instructions, "run_info": run_info(),
         "data_md5": data_versions([*args.train, *sets, *([args.base_rate_from] if args.base_rate_from else [])],
                                   args.data_dir)},
    )
    print(f"saved {output}")


if __name__ == "__main__":
    main()
