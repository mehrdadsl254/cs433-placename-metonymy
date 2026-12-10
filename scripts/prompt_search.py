"""Prompt search (IDEAS_AND_PLAN.md section 0.11, item 6): GLM-5.3 rewrites the instruction for Qwen3-8B.

The search never sees dev or test. Each candidate instruction is scored with
the local model (Qwen3-8B), zero-shot, with the same label scoring as
llm_classify.py, on a fixed sample of HIPE train (400 French and 400 German
mentions by default, drawn with the seed). The one score is the mean of the
French and German macro-F1 on that sample.

It starts from the shared and the narrow instruction. Then, for each round,
the writer model (GLM-5.3 on EPFL's RCP API) sees the best instruction so far,
its score and some of its errors on the sample (the passage with the name
marked, the gold label and the model's answer), and writes a new instruction.
A candidate that does not start with the usual first line, does not name both
labels or is far too long is skipped. A better candidate becomes the best.

Run on one GPU (Kuma), from the project2 folder; the API key file must be
readable only by you:
    python scripts/prompt_search.py --model Qwen/Qwen3-8B --revision COMMIT

Everything goes to logs/prompt_search/<name>/, out of Git, because the
writer's answers may quote training passages:
    candidates.jsonl       every instruction, its score and where it came from
    writer_answers.jsonl   the writer's answers, kept so a stopped search continues
    best_instruction.txt   the best instruction
    summary.json           the settings, the best score and the sampled ids
Then score the best instruction once on dev, e.g.:
    python scripts/llm_classify.py --model Qwen/Qwen3-8B --revision COMMIT --dev hipe_fr_dev \\
        --instructions-file logs/prompt_search/<name>/best_instruction.txt
"""
import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np

import common
from common import load_examples, scores, write_json
from llm_classify import (API_BASE, INSTRUCTIONS, INSTRUCTIONS_NARROW, LABELS, QUESTION, ApiBackend, FakeBackend,
                          HFBackend, build_messages)
from passages import TARGET, passage

FIRST_LINE = "Instruction: Classify the marked place name as literal or metonymic."
MAX_INSTRUCTION_WORDS = 300  # a hard limit; the writer is asked for at most --instruction-words

WRITER_PROMPT = """You improve the instruction of a text classifier.

The classifier is a language model. It reads a passage from a historical French or German newspaper in which one place name is marked as {open} name {close}, and it must answer "literal" or "metonymic". The labels follow the HIPE-2020 annotation of historical newspapers. After the instruction, the classifier sees the passage and then the line "{question}"

Current instruction:
<<<
{instruction}
>>>

On {mentions} labelled training passages this instruction scores macro-F1 {score:.3f}. The classifier answers "metonymic" {said} times; the gold labels say "metonymic" {gold} times (recall of "metonymic" {recall:.2f}, precision {precision:.2f}).

Passages it got wrong:
{errors}

Write one improved instruction. Rules:
- At most {words} words, in English, plain text, no markdown.
- Begin with the line "{first_line}", then define both labels.
- Give general rules that fix the kinds of errors above. Do not quote or name the passages above.
- Do not add the answer line; it comes after the passage.
Output only the instruction."""


def search_sample(set_names, per_set, seed, data_dir=None):
    """A fixed sample of each set. Training sets only: the search never sees dev or test."""
    sample = {}
    for name in set_names:
        if not name.endswith("_train"):
            raise SystemExit(f"{name}: the prompt search uses training sets only")
        examples = load_examples(name, data_dir)
        sample[name] = random.Random(f"{seed}-{name}").sample(examples, min(per_set, len(examples)))
    return sample


def score_instruction(backend, sample, instruction, max_words=64):
    """The one score (mean macro-F1 over the sets), the numbers per set, and the errors (example, answer)."""
    details, errors = {}, []
    for name, examples in sample.items():
        texts = [backend.prompt_text(build_messages(example, [], max_words, instructions=instruction))
                 for example in examples]
        probabilities = np.exp(backend.label_log_probs(texts, backend.prepare(texts))[:, 1])
        labels = np.array([example["label"] for example in examples])
        predictions = (probabilities >= 0.5).astype(int)
        result = scores(labels, predictions)
        details[name] = {
            "macro_f1": result["macro_f1"],
            "precision_metonymic": result["precision_metonymic"],
            "recall_metonymic": result["recall_metonymic"],
            "said_metonymic": int(predictions.sum()),
            "gold_metonymic": int(labels.sum()),
            "mentions": len(examples),
        }
        errors += [(example, int(said)) for example, said in zip(examples, predictions) if said != example["label"]]
    return {"score": float(np.mean([d["macro_f1"] for d in details.values()])), "sets": details}, errors


def pick_errors(errors, count, rng):
    """Up to count errors: half false positives and half false negatives where possible."""
    false_positives = [error for error in errors if error[1] == 1]
    false_negatives = [error for error in errors if error[1] == 0]
    rng.shuffle(false_positives)
    rng.shuffle(false_negatives)
    half = count // 2
    chosen = false_positives[:half] + false_negatives[:half]
    rest = false_positives[half:] + false_negatives[half:]  # fill up when one kind is short
    rng.shuffle(rest)
    chosen += rest[: count - len(chosen)]
    rng.shuffle(chosen)
    return chosen


def writer_prompt(best, errors, words=150, context_words=30):
    """The request to the writer: the best instruction, its numbers and some of its errors."""
    lines = []
    for number, (example, said) in enumerate(errors, 1):
        text = passage(example, context_words, TARGET)["text"]
        lines.append(f"{number}. {text}\n   Gold: {LABELS[example['label']]}. The classifier said: {LABELS[said]}.")
    sets = best["sets"].values()
    return WRITER_PROMPT.format(
        open=TARGET[0], close=TARGET[1], question=QUESTION, instruction=best["instruction"],
        mentions=sum(s["mentions"] for s in sets), score=best["score"],
        said=sum(s["said_metonymic"] for s in sets), gold=sum(s["gold_metonymic"] for s in sets),
        recall=float(np.mean([s["recall_metonymic"] for s in sets])),
        precision=float(np.mean([s["precision_metonymic"] for s in sets])),
        errors="\n".join(lines), words=words, first_line=FIRST_LINE,
    )


def clean_instruction(answer):
    """The instruction in the writer's answer, or None if it breaks the rules."""
    text = (answer or "").rsplit("</think>", 1)[-1].strip()
    if FIRST_LINE not in text:
        return None
    text = text[text.index(FIRST_LINE):]  # drop a short preamble such as "Here is the instruction:"
    text = re.sub(r"```$", "", text).strip()
    text = re.sub(r">>>$", "", text).strip()
    text = text.replace(QUESTION, "").strip()  # the answer line is added after the passage anyway
    rest = text[len(FIRST_LINE):].lower()
    if "literal" not in rest or "metonymic" not in rest:
        return None
    if len(text.split()) > MAX_INSTRUCTION_WORDS:
        return None
    return text


def search(score, write, start, rounds, candidates, log_path):
    """Greedy search: every new candidate is written from the best instruction so far.

    score(text) -> (result, errors); write(best, round, number) -> text or None.
    Every candidate goes to log_path; returns the best (with its errors).
    """
    best = None
    with log_path.open("w", encoding="utf-8") as log:
        def keep(row):
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()

        def try_instruction(text, round_number, source):
            nonlocal best
            result, errors = score(text)
            row = {"round": round_number, "source": source, "score": result["score"], "sets": result["sets"],
                   "instruction": text}
            keep(row)
            print(f"round {round_number}, {source}: score {result['score']:.4f}", flush=True)
            if best is None or result["score"] > best["score"]:
                best = {**row, "errors": errors}

        for source, text in start:
            try_instruction(text, 0, source)
        for round_number in range(1, rounds + 1):
            for number in range(1, candidates + 1):
                text = write(best, round_number, number)
                if text is None:
                    keep({"round": round_number, "source": f"writer {number}", "score": None, "skipped": True})
                    print(f"round {round_number}, writer {number}: skipped (breaks the rules)", flush=True)
                    continue
                try_instruction(text, round_number, f"writer {number}")
    return best


def ask_writer(api, prompt, temperature, max_tokens, extra, cache, cache_file):
    """The writer's whole answer to one prompt, from the kept answers or the API."""
    body = {"model": api.model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature,
            "max_tokens": max_tokens, **extra}
    request_md5 = hashlib.md5(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if request_md5 not in cache:
        started = time.perf_counter()
        response = api.post(body)
        choice = response["choices"][0]
        cache[request_md5] = {
            "request_md5": request_md5,
            "answer": (choice.get("message") or {}).get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": response.get("usage"),
            "seconds": round(time.perf_counter() - started, 1),
        }
        cache_file.write(json.dumps(cache[request_md5], ensure_ascii=False) + "\n")
        cache_file.flush()
    return cache[request_md5]["answer"]


def fake_writer_answer(round_number, number):
    """For tests only: a valid instruction that differs in each call."""
    return (f"{FIRST_LINE}\nDefinitions:\nliteral = the place itself (version {round_number}.{number});\n"
            f"metonymic = the name stands for its government, people or a team.")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="the local model that is scored (Hugging Face id or folder)")
    parser.add_argument("--revision", help="commit of the local model (as in the real runs)")
    parser.add_argument("--backend", choices=["hf", "fake"], default="hf", help="fake = tests only")
    parser.add_argument("--writer", default="zai-org/GLM-5.3-Flash", help="the API model that writes instructions, "
                        "or 'fake' for tests")
    parser.add_argument("--sets", nargs="+", default=["hipe_fr_train", "hipe_de_train"],
                        help="training sets to sample from (never dev or test)")
    parser.add_argument("--per-set", type=int, default=400, help="mentions drawn from each set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=4, help="new instructions per round")
    parser.add_argument("--errors", type=int, default=20, help="errors shown to the writer each time")
    parser.add_argument("--instruction-words", type=int, default=150, help="the length the writer is asked for")
    parser.add_argument("--temperature", type=float, default=1.0, help="the writer's temperature")
    # With GLM-5.3's own (maximum) reasoning, the first request on 1 Dec spent all 16,384 tokens on reasoning in
    # 15 minutes and wrote no instruction; "low" answers in about a minute.
    parser.add_argument("--max-answer-tokens", type=int, default=4096, help="room for the writer's reasoning and answer")
    parser.add_argument("--reasoning-effort", default="low",
                        help="sent to the writer as reasoning_effort (GLM-5.3: low or high; 'default' = not sent)")
    parser.add_argument("--max-words", type=int, default=64, help="context words on each side of the name")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--api-base", default=API_BASE)
    parser.add_argument("--api-key-file", default="~/.rcp_api_key", help="file holding the key, readable only by you")
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--name", help="output folder name (default: from the writer, the model and the seed)")
    parser.add_argument("--output-dir", help="default: logs/prompt_search/<name>")
    args = parser.parse_args(argv)
    if args.backend == "hf" and not args.model:
        parser.error("--model is required")
    return args


def main(argv=None):
    args = parse_args(argv)
    name = args.name or "_".join([Path(args.writer).name, Path(args.model or args.backend).name, f"seed{args.seed}"])
    output = Path(args.output_dir or common.ROOT / "logs" / "prompt_search" / name)
    output.mkdir(parents=True, exist_ok=True)
    sample = search_sample(args.sets, args.per_set, args.seed, args.data_dir)
    print("search sample: " + ", ".join(f"{set_name} {len(examples)}" for set_name, examples in sample.items()))

    if args.backend == "fake":
        backend = FakeBackend()
    else:
        from torch_utils import choose_device

        backend = HFBackend(args.model, choose_device(args.device), args.dtype, args.batch_size,
                            revision=args.revision)
    answers_path = output / "writer_answers.jsonl"
    api = None if args.writer == "fake" else ApiBackend(args.writer, args.api_base, args.api_key_file, answers_path,
                                                         args.max_answer_tokens)
    cache = dict(api.cache) if api else {}
    extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort not in (None, "", "default") else {}

    with answers_path.open("a", encoding="utf-8") as cache_file:
        def write(best, round_number, number):
            if api is None:
                return clean_instruction(fake_writer_answer(round_number, number))
            rng = random.Random(f"{args.seed}-{round_number}-{number}")
            prompt = writer_prompt(best, pick_errors(best["errors"], args.errors, rng), args.instruction_words)
            answer = ask_writer(api, prompt, args.temperature, args.max_answer_tokens, extra, cache, cache_file)
            return clean_instruction(answer)

        best = search(lambda text: score_instruction(backend, sample, text, args.max_words), write,
                      [("shared", INSTRUCTIONS), ("narrow", INSTRUCTIONS_NARROW)], args.rounds, args.candidates,
                      output / "candidates.jsonl")

    (output / "best_instruction.txt").write_text(best["instruction"] + "\n", encoding="utf-8")
    write_json(output / "summary.json", {
        "settings": {key: value for key, value in vars(args).items() if key != "api_key_file"},
        "scorer_info": backend.info,
        "best": {key: best[key] for key in ("round", "source", "score", "sets")},
        "sample_ids": {set_name: [example["id"] for example in examples] for set_name, examples in sample.items()},
    })
    print(f"best: round {best['round']}, {best['source']}, score {best['score']:.4f}; saved {output}")
    return best


if __name__ == "__main__":
    main()
