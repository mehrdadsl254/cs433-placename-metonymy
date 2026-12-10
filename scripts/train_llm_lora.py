"""Idea 4: fine-tune the LLM with LoRA, the fourth cell of the 2 x 2 design.

Same model, same zero-shot prompt and same readout as llm_classify.py (the
probability of each complete answer). Small low-rank adapters (lora.py) are
added to the attention layers and trained to raise the log-probability of
the correct answer; the base weights stay frozen.

Optional for Group 1 in the lab's experiment guide; coordinate the HIPE-only
LoRA reference with Group 3 (same model, prompt and settings).

Run from the project2 folder, on the lab server with one free GPU (never 3):
    CUDA_VISIBLE_DEVICES=1 python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --train hipe_fr_train --dev hipe_fr_dev

Results go to results/runs/<run name>/ like the other scripts; the adapter
weights only with --save-adapter. Test sets are scored only with --final-test.

For the HIPE runs:
    --dev hipe_fr_dev hipe_de_dev   the epoch is chosen on both dev sets pooled
    --revision COMMIT               the same weights as the prompted runs
    --max-train 200                 a pilot: prints the seconds per step and the
                                    expected minutes per epoch on all the data
    --load-adapter RUN              no training: score the sets with a saved
                                    adapter (from --save-adapter), e.g. test once:
    python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --load-adapter results/runs/RUN --dev hipe_fr_dev hipe_de_dev --final-test hipe_fr_test hipe_de_test
    --reasons                       reason, then label (reasons.py): the answer is
                                    "<reason>, so <label>"; needs the gold reasons
    --reason-list                   control for --reasons: the same instructions
                                    (with the reason lists), but the answer is the label
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

import common
from common import data_versions, load_examples, run_info, scores, write_json, write_jsonl
from llm_classify import INSTRUCTIONS, QUESTION, HFBackend, build_messages, load_causal_lm, load_tokenizer, predict_sets
from reasons import REASON_INSTRUCTIONS, REASON_QUESTION, REASONS, ReasonBackend, answer_text, load_reasons, reason_rows
from lora import add_lora, load_lora_state_dict, lora_parameters, lora_state_dict
from torch_utils import choose_device, device_name, peak_memory_mb, reset_peak_memory, set_seed, synchronize

import torch  # noqa: E402  (after torch_utils, which sets the GPU numbering)
from transformers import get_linear_schedule_with_warmup  # noqa: E402


# --collection-line: a second instruction line names the collection a passage comes from, so one
# model trained on several datasets can keep their label rules apart (IDEAS_AND_PLAN.md 0.11, item 4b).
COLLECTIONS = {
    "hipe_fr": "HIPE-2020, French historical newspapers",
    "hipe_de": "HIPE-2020, German historical newspapers",
    "hipe_en": "HIPE-2020, English historical newspapers",
    "relocar": "ReLocaR, English Wikipedia",
    "conll": "CoNLL-2003, English news",
}


def instructions_for(example, collection_line=False, reasons=False):
    """The shared instruction; with collection_line, its second line names the example's collection;
    with reasons, the list of reasons follows the definitions."""
    if reasons:
        return REASON_INSTRUCTIONS
    if not collection_line:
        return INSTRUCTIONS
    dataset = example.get("dataset")
    if dataset not in COLLECTIONS:
        raise ValueError(f"{example['id']}: --collection-line needs a known 'dataset' field, not {dataset!r}")
    first, rest = INSTRUCTIONS.split("\n", 1)
    return f"{first}\nCollection: {COLLECTIONS[dataset]}.\n{rest}"


def training_items(backend, examples, max_words=None, collection_line=False, reasons=None, reason_list=False):
    """Prompt + correct answer as token ids, and how many answer tokens to score.

    reasons: the gold reason index of each example (--reasons); the answer is then that reason's text.
    reason_list: the reason lists are in the instructions, but the answer is the label (--reason-list)."""
    items = []
    question = REASON_QUESTION if reasons is not None else QUESTION
    for number, example in enumerate(examples):
        instructions = instructions_for(example, collection_line, reasons is not None or reason_list)
        prompt = backend.prompt_text(build_messages(example, [], max_words, instructions=instructions, question=question))
        prompt_ids, answers = backend.split_label_tokens(prompt)
        answer = answers[reasons[number] if reasons is not None else example["label"]]
        items.append({"sequence": prompt_ids + answer, "length": len(answer), "label": example["label"]})
    return items


def class_weights(items, mode):
    if mode == "none":
        return np.ones(2)
    counts = np.bincount([item["label"] for item in items], minlength=2)
    return len(items) / (2 * np.maximum(counts, 1))


def batch_loss(backend, chunk, weights, amp):
    """Weighted mean of -log P(correct answer | prompt) over a batch."""
    from llm_classify import score_label_sequences

    with torch.autocast(backend.device.type, dtype=torch.float16, enabled=amp):
        log_probs = score_label_sequences(
            backend.model,
            [item["sequence"] for item in chunk],
            [item["length"] for item in chunk],
            backend.tokenizer.pad_token_id,
            backend.device,
            backend.keep_argument,
            backend.position_ids,
        )
    w = torch.tensor([weights[item["label"]] for item in chunk], dtype=torch.float32, device=log_probs.device)
    return -(w * log_probs.float()).sum() / w.sum()


def dev_macro_f1(backend, texts, labels):
    probabilities = np.exp(backend.label_log_probs(texts)[:, 1])
    return scores(labels, (probabilities >= 0.5).astype(int))["macro_f1"]


def train_adapters(backend, items, dev_texts, dev_labels, args, amp):
    """LoRA training; keeps the adapter of the epoch with the best dev macro-F1."""
    model = backend.model
    parameters = lora_parameters(model)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(items) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = class_weights(items, args.class_weights)
    order_rng = np.random.default_rng(args.seed)
    best_f1, best_epoch, best_state, waited, history = -1.0, 0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        losses, steps, skipped = [], 0, 0
        order = order_rng.permutation(len(items))
        chunks = [[items[i] for i in order[s : s + args.batch_size]] for s in range(0, len(order), args.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        for number, chunk in enumerate(chunks, start=1):
            loss = batch_loss(backend, chunk, weights, amp)
            if not math.isfinite(loss.item()):
                sys.exit(f"epoch {epoch}: the loss is not finite (NaN or inf). Try --dtype float32 or a lower --lr.")
            scaler.scale(loss / args.grad_accum).backward()
            losses.append(loss.item())
            if number % args.grad_accum == 0 or number == len(chunks):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                steps += 1
                skipped += amp and scaler.get_scale() < scale  # the scaler skipped this step (overflow)
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        if skipped > steps / 2:
            sys.exit(f"epoch {epoch}: {skipped} of {steps} steps skipped by fp16 overflow. Try --dtype float32.")
        synchronize(backend.device)
        seconds = time.perf_counter() - started
        scoring = time.perf_counter()
        f1 = dev_macro_f1(backend, dev_texts, dev_labels)
        dev_seconds = time.perf_counter() - scoring
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "dev_macro_f1": f1,
                        "train_seconds": seconds, "optimizer_steps": steps,
                        "seconds_per_step": seconds / max(steps, 1), "dev_seconds": dev_seconds,
                        "skipped_steps": int(skipped)})
        print(f"epoch {epoch}: loss {np.mean(losses):.4f}, dev macro-F1 {f1:.4f} ({seconds:.0f} s, "
              f"{seconds / max(steps, 1):.2f} s per step, {skipped} skipped steps)")
        if f1 > best_f1:
            best_f1, best_epoch, waited = f1, epoch, 0
            best_state = lora_state_dict(model)
        else:
            waited += 1
            if waited >= args.patience:
                print(f"no better dev score for {args.patience} epochs: stop")
                break
    load_lora_state_dict(model, best_state)
    return history, best_epoch


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the same LLM as in llm_classify.py")
    parser.add_argument("--revision", help="commit of the Hugging Face model (the same as the prompted runs)")
    parser.add_argument("--train", nargs="*", default=[], help="training sets (not with --load-adapter)")
    parser.add_argument("--dev", nargs="+", required=True,
                        help="sets for every choice (epoch), pooled, e.g. hipe_fr_dev hipe_de_dev")
    parser.add_argument("--eval", nargs="*", default=[], help="extra sets to predict (not test sets)")
    parser.add_argument("--final-test", nargs="*", default=[], help="test sets: only for the final evaluation")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--targets", nargs="+", default=list(ATTENTION),
                        help="names of the linear layers that get adapters (e.g. add gate_proj up_proj down_proj "
                        "for the MLP layers too)")
    parser.add_argument("--collection-line", action="store_true",
                        help="a second instruction line names each passage's collection (several training datasets)")
    parser.add_argument("--reasons", action="store_true",
                        help="reason, then label: train on '<reason>, so <label>' (gold reasons from reasons.py)")
    parser.add_argument("--reason-list", action="store_true",
                        help="control for --reasons: the same instructions with the reason lists, label-only answer")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4, help="batches per optimizer step")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--class-weights", choices=["none", "balanced"], default="none")
    parser.add_argument("--max-words", type=int, default=64, help="HIPE tokens of context on each side (lab: 64)")
    parser.add_argument("--max-train", type=int, help="use only this many training mentions (quick pilot)")
    parser.add_argument("--seed", type=int, default=42, help="the lab uses 42, 123, 456, 789, 2025")
    parser.add_argument("--dtype", choices=["auto", "float16", "float32"], default="auto",
                        help="base weights; auto = float16 on CUDA (fp16 training), float32 elsewhere")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="less memory, slower (14B, long prompts)")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--data-dir", help="default: data/processed")
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", help="default: results/runs/<run name>")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-adapter", action="store_true", help="also save the adapter weights")
    parser.add_argument("--load-adapter", metavar="RUN",
                        help="no training: score the sets with the adapter of an earlier run (its folder or adapter.pt)")
    parser.add_argument("--dry-run", action="store_true", help="load everything, one forward pass, no training")
    args = parser.parse_args(argv)
    if args.load_adapter and (args.train or args.save_adapter or args.dry_run):
        parser.error("--load-adapter trains nothing: leave out --train, --save-adapter and --dry-run")
    if not args.load_adapter and not args.train:
        parser.error("--train is required")
    if args.reasons and args.collection_line:
        parser.error("--reasons and --collection-line together are not supported")
    if args.reason_list and (args.reasons or args.collection_line):
        parser.error("--reason-list is the label-only control: not with --reasons or --collection-line")
    return args


# Settings that must be the same as in the run that saved the adapter.
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]  # the default adapter targets; other targets go into the run name
SAME_TO_PREDICT = ("model", "revision", "rank", "alpha", "targets", "max_words", "collection_line", "reasons",
                   "reason_list")


def saved_adapter(path):
    """The adapter file of a run saved with --save-adapter, that run's folder name, and its config.json."""
    path = Path(path)
    adapter = path / "adapter.pt" if path.is_dir() else path
    if not adapter.is_file():
        sys.exit(f"{adapter} not found: the earlier run must use --save-adapter")
    config_path = adapter.parent / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    return adapter, adapter.parent.name, config


def default_run_name(args):
    if args.load_adapter:  # the trained run's name, with _final (or _predict) before the seed
        _, trained_run, _ = saved_adapter(args.load_adapter)
        suffix = "_final" if args.final_test else "_predict"
        name, count = re.subn(r"_seed(\d+)$", suffix + r"_seed\1", trained_run)
        return name if count else trained_run + suffix
    model = Path(args.model.rstrip("/")).name
    setting = f"lora_r{args.rank}_lr{args.lr:g}_ep{args.epochs}_{'+'.join(args.train)}"
    if args.class_weights != "none":
        setting += "_cw"
    if list(args.targets) != ATTENTION:  # adapters on other layers too (the default is attention only)
        setting += "_" + "+".join(target.removesuffix("_proj") for target in args.targets)
    if args.collection_line:
        setting += "_coll"
    if args.reasons:
        setting += "_reasons"
    if args.reason_list:
        setting += "_rlist"
    setting += f"_w{args.max_words}" if args.max_words is not None else "_wall"
    if args.max_train:  # pilot runs on part of the data
        setting += f"_n{args.max_train}"
    if args.final_test:  # final runs never overwrite the dev runs
        setting += "_final"
    return f"llm_{model}_{setting}_seed{args.seed}"


def main(argv=None):
    args = parse_args(argv)
    device = choose_device(args.device)
    set_seed(args.seed)
    run_name = args.run_name or default_run_name(args)
    output = Path(args.output_dir or common.RESULTS / "runs" / run_name)
    if not args.dry_run and output.exists() and any(output.iterdir()) and not args.overwrite:
        sys.exit(f"{output} already has results; use --overwrite or another --run-name")
    if args.load_adapter:
        adapter, trained_run, saved_config = saved_adapter(args.load_adapter)
        different = [f"--{key.replace('_', '-')} was {saved_config[key]!r}, now {getattr(args, key)!r}"
                     for key in SAME_TO_PREDICT if key in saved_config and saved_config[key] != getattr(args, key)]
        if different:
            sys.exit("other settings than the run that saved the adapter: " + "; ".join(different))

    dtype = args.dtype if args.dtype != "auto" else ("float16" if device.type == "cuda" else "float32")
    amp = device.type == "cuda" and dtype == "float16"
    started = time.perf_counter()
    tokenizer = load_tokenizer(args.model, args.revision)
    model = load_causal_lm(args.model, getattr(torch, dtype), args.revision).to(device)
    wrapped = add_lora(model, tuple(args.targets), args.rank, args.alpha, args.lora_dropout)
    if args.load_adapter:
        load_lora_state_dict(model, torch.load(adapter, map_location=device))
        print(f"adapter from {adapter}")
    for config in [model.config, getattr(model.config, "text_config", None)]:
        if config is not None:
            config.use_cache = False  # no key/value cache while training
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backend_class = ReasonBackend if args.reasons else HFBackend
    backend = backend_class(device=device, batch_size=args.eval_batch_size, model=model, tokenizer=tokenizer)
    trainable = sum(p.numel() for p in lora_parameters(model))
    print(f"run {run_name} on {device_name(device)}: {wrapped} layers with adapters, "
          f"{trainable:,} trainable parameters, loaded in {time.perf_counter() - started:.0f} s")

    train = [example for name in args.train for example in load_examples(name, args.data_dir)]
    all_train = len(train)
    if args.max_train and args.max_train < len(train):
        train = random.Random(args.seed).sample(train, args.max_train)
    sets = {name: load_examples(name, args.data_dir) for name in [*args.dev, *args.eval, *args.final_test]}
    question = REASON_QUESTION if args.reasons else QUESTION
    messages = {
        name: [build_messages(e, [], args.max_words, instructions=instructions_for(e, args.collection_line, args.reasons or args.reason_list),
                              question=question)
               for e in examples]
        for name, examples in sets.items()
    }
    gold_reasons = load_reasons(args.train, train, args.data_dir) if args.reasons and train else None
    items = training_items(backend, train, args.max_words, args.collection_line, gold_reasons, args.reason_list)
    if items:
        lengths = [len(item["sequence"]) for item in items]
        print(f"train {len(items)} mentions; tokens per sequence: mean {np.mean(lengths):.0f}, max {max(lengths)}")

    if args.dry_run:
        loss = batch_loss(backend, items[: args.batch_size], class_weights(items, args.class_weights), amp)
        print(f"dry run: one batch, loss {loss.item():.4f}; nothing trained")
        return

    # Every choice (the epoch) on all dev sets together, as for mmBERT.
    dev_texts = [backend.prompt_text(m) for name in args.dev for m in messages[name]]
    dev_labels = np.array([example["label"] for name in args.dev for example in sets[name]])
    reset_peak_memory(device)
    if args.load_adapter:
        # Nothing is trained here: keep the training record of the run that made the adapter (cost table).
        trained = adapter.parent / "metrics.json"
        record = json.loads(trained.read_text()) if trained.exists() else {}
        summary = {k: record[k] for k in ("best_epoch", "history", "train_seconds") if k in record}
        summary.update({"load_adapter": str(adapter), "trained_in": trained_run})
    else:
        started = time.perf_counter()
        history, best_epoch = train_adapters(backend, items, dev_texts, dev_labels, args, amp)
        synchronize(device)
        summary = {"best_epoch": best_epoch, "history": history, "train_seconds": time.perf_counter() - started}
        if args.max_train:  # a pilot: what a run on all the training data would cost
            steps = math.ceil(all_train / (args.batch_size * args.grad_accum))
            minutes = history[0]["seconds_per_step"] * steps / 60
            dev_minutes = history[0]["dev_seconds"] / 60
            summary.update({"estimated_minutes_per_epoch_all_data": minutes, "dev_scoring_minutes": dev_minutes})
            print(f"estimate for all {all_train} training mentions: {minutes:.0f} min of training per epoch "
                  f"({steps} steps), plus {dev_minutes:.0f} min to score the dev sets after each epoch and once at the end")

    instructions = REASON_INSTRUCTIONS if args.reasons or args.reason_list else INSTRUCTIONS
    summary = {
        "system": "llm-lora",
        "mode": ("reason, then label: every '<reason>, so <label>' answer scored whole (one forward pass per "
                 "reason, no generation); P(label) = sum over that label's reasons" if args.reasons
                 else "full-label scoring (one forward pass per label, no generation)"
                 + (", reason lists in the instructions" if args.reason_list else "")),
        **summary,
        "lora": {"rank": args.rank, "alpha": args.alpha, "dropout": args.lora_dropout, "targets": args.targets,
                 "layers": wrapped},
        "prompt_md5": hashlib.md5((instructions + question).encode()).hexdigest(),
        "context": f"window, up to {args.max_words} tokens each side",
    }
    if args.reasons:
        backend.reason_calls = []  # one array per set, in the order predict_sets scores them
    summary["sets"] = predict_sets(backend, sets, messages, args.final_test, output, device)
    if args.reasons:  # the predicted reason of every mention, and how often each was chosen
        for (name, examples), reason_scores in zip(sets.items(), backend.reason_calls):
            rows = reason_rows(examples, reason_scores)
            write_jsonl(output / f"reasons_{name}.jsonl", rows)
            summary["sets"][name]["predicted_reasons"] = {r["key"]: sum(row["reason"] == r["key"] for row in rows)
                                                          for r in REASONS}
    summary.update(backend.info)
    summary.update(
        {
            "parameters": {"total": backend.info["parameters"], "trainable": trainable},
            "peak_memory_mb": peak_memory_mb(device),
            "device": device_name(device),
            "fp16": amp,
        }
    )
    write_json(output / "metrics.json", summary)
    write_json(
        output / "config.json",
        {**vars(args), "run_name": run_name, "instructions": instructions, "question": question,
         "reason_answers": [answer_text(r) for r in REASONS] if args.reasons else None,
         "collections": COLLECTIONS if args.collection_line else None, "run_info": run_info(),
         "data_md5": data_versions([*args.train, *sets], args.data_dir)},
    )
    if args.save_adapter:
        torch.save(lora_state_dict(model), output / "adapter.pt")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
