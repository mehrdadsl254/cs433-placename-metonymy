"""Check a machine before the real runs: versions, GPUs, disk, and the models.

Run from the project2 folder (on the lab server, with one free GPU; never 3):
    python scripts/check_setup.py
    CUDA_VISIBLE_DEVICES=1 python scripts/check_setup.py --encoder jhu-clsp/mmBERT-base
    CUDA_VISIBLE_DEVICES=1 python scripts/check_setup.py --llm MODEL_ID

--encoder downloads the encoder (1.2 GB for mmBERT-base), runs one fp16
forward and backward pass on two made-up sentences, and prints time and memory.
--llm downloads the LLM, scores two made-up passages, and prints the label
tokens it found; with --lora it also runs one LoRA training step. None of
this uses the project data.
"""
import argparse
import os
import shutil
import sys
import time

import common
from torch_utils import choose_device, device_name, peak_memory_mb, reset_peak_memory, synchronize

import torch  # noqa: E402
import transformers  # noqa: E402

SENTENCES = [
    {"id": "check_0", "tokens": "Le gouvernement de Paris a rejeté la proposition .".split(), "start": 3, "end": 4, "label": 1},
    {"id": "check_1", "tokens": "La délégation est arrivée à Paris hier soir .".split(), "start": 5, "end": 6, "label": 0},
]


def check_environment():
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        print(
            f"   visible GPU {index}: {properties.name}, {properties.total_memory / 2**30:.0f} GB, "
            f"compute capability {properties.major}.{properties.minor}"
        )
    if torch.cuda.is_available():
        print(f"bf16 supported: {torch.cuda.is_bf16_supported(including_emulation=False)} (Turing GPUs: use fp16; no test tensor is put on a GPU)")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    cache = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    for label, path in [("project", common.ROOT), ("Hugging Face cache", cache)]:
        os.makedirs(path, exist_ok=True)
        free = shutil.disk_usage(path).free / 2**30
        print(f"free disk at {label} ({path}): {free:.1f} GB")


def check_encoder(name, device):
    from train_encoder import MentionClassifier, collate, encode

    tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    items, _ = encode(SENTENCES, tokenizer, max_length=128)
    model = MentionClassifier(name).to(device)
    fp16 = device.type == "cuda"
    reset_peak_memory(device)
    started = time.perf_counter()
    batch = collate(items, tokenizer.pad_token_id or 0, device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
        logits = model(batch)
    loss = torch.nn.functional.cross_entropy(logits.float(), batch["labels"])
    loss.backward()
    synchronize(device)
    print(
        f"encoder {name}: forward + backward OK in {time.perf_counter() - started:.2f} s, "
        f"loss {loss.item():.3f}, peak memory {peak_memory_mb(device):.0f} MB, fp16 {fp16}"
    )


def check_llm(name, device, revision=None):
    from llm_classify import HFBackend, build_messages

    started = time.perf_counter()
    backend = HFBackend(name, device, revision=revision)
    print(f"LLM {name}: loaded in {time.perf_counter() - started:.0f} s, {backend.info['parameters'] / 1e9:.2f} B parameters")
    texts = [backend.prompt_text(build_messages(sentence, [])) for sentence in SENTENCES]
    started = time.perf_counter()
    log_probs = backend.label_log_probs(texts)
    synchronize(device)
    print(f"   label tokens {backend.info['label_tokens']}, prompt tokens {[backend.count_tokens(t) for t in texts]}")
    for sentence, row, mass in zip(SENTENCES, log_probs, backend.last_label_mass):
        print(
            f"   P(metonymic) = {torch.tensor(row).exp()[1]:.3f}, probability on the two labels = {mass:.3f} "
            f"for: {' '.join(sentence['tokens'])}"
        )
    print("   (if the probability on the two labels is small, the model wants to answer differently: check the prompt)")
    print(f"   {time.perf_counter() - started:.2f} s for 2 passages, peak memory {peak_memory_mb(device):.0f} MB")
    return backend


def check_lora(backend, device):
    """One LoRA training step on the loaded LLM: fp16 with fp32 adapters on CUDA."""
    import numpy as np

    from lora import add_lora, lora_parameters
    from train_llm_lora import batch_loss, training_items

    wrapped = add_lora(backend.model)
    items = training_items(backend, SENTENCES)
    amp = device.type == "cuda" and backend.info["dtype"] == "float16"
    parameters = lora_parameters(backend.model)
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    backend.model.train()
    reset_peak_memory(device)
    started = time.perf_counter()
    loss = batch_loss(backend, items, np.ones(2), amp)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in parameters)
    scaler.step(optimizer)
    scaler.update()
    synchronize(device)
    print(
        f"LoRA: adapters on {wrapped} layers ({sum(p.numel() for p in parameters):,} parameters); one training step "
        f"in {time.perf_counter() - started:.2f} s, loss {loss.item():.3f}, finite gradients {finite}, "
        f"peak memory {peak_memory_mb(device):.0f} MB, fp16 {amp}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", help="also load this encoder and run one training step")
    parser.add_argument("--llm", help="also load this LLM and score two passages")
    parser.add_argument("--lora", action="store_true", help="with --llm: also run one LoRA training step")
    parser.add_argument("--revision", help="with --llm: commit of the Hugging Face model (as in the real runs)")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    args = parser.parse_args(argv)
    check_environment()
    if not (args.encoder or args.llm):
        print("No model checked. Choose a free GPU (CUDA_VISIBLE_DEVICES=G, never 3) and add --encoder / --llm.")
        return
    device = choose_device(args.device)
    print(f"device: {device_name(device)}")
    if args.encoder:
        check_encoder(args.encoder, device)
    if args.llm:
        backend = check_llm(args.llm, device, args.revision)
        if args.lora:
            check_lora(backend, device)


if __name__ == "__main__":
    main()
