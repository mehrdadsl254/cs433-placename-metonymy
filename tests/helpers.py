"""Made-up data and tiny random models for the tests (no downloads)."""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

PLACES = ["Paris", "Berne", "London", "Geneva", "Vienna", "New York", "Lausanne", "Basel"]
# (words before the place name, words after it); the label comes from the context.
LITERAL = [
    ("the delegation arrived in", "yesterday evening ."),
    ("a fire broke out in", "last night ."),
    ("he was born in", "in 1850 ."),
    ("the train from", "was late ."),
]
METONYMIC = [
    ("yesterday ,", "rejected the proposal ."),
    ("according to our sources ,", "protested against the treaty ."),
    ("as expected ,", "signed the agreement ."),
    ("the newspaper says that", "rejected the offer ."),
]


def synthetic_examples(n, seed=0, name="synth"):
    """Mentions whose label is decided by the words around the place name."""
    rng = random.Random(seed)
    examples = []
    for number in range(n):
        label = rng.random() < 0.4
        left, right = rng.choice(METONYMIC if label else LITERAL)
        place = rng.choice(PLACES).split()
        tokens = left.split() + place + right.split()
        start = len(left.split())
        # No space before punctuation, as in the newspapers.
        space_after = [i + 1 < len(tokens) and tokens[i + 1] not in {",", "."} for i in range(len(tokens))]
        examples.append(
            {
                "id": f"{name}_{number}",
                "tokens": tokens,
                "space_after": space_after,
                "start": start,
                "end": start + len(place),
                "label": int(label),
                "group": f"{name}_doc{number // 3}",
            }
        )
    return examples


def write_set(directory, name, examples):
    path = Path(directory) / f"{name}.jsonl"
    path.write_text("".join(json.dumps(example) + "\n" for example in examples), encoding="utf-8")
    return path


def tiny_tokenizer(texts):
    """A word-level fast tokenizer that knows every word of the texts."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<|user|>", "<|assistant|>"]
    words = sorted({word for text in texts for word in re.findall(r"\w+|[^\w\s]+", text)} - set(specials))
    vocab = {word: index for index, word in enumerate(specials + words)}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    fast.add_special_tokens({"additional_special_tokens": ["<|user|>", "<|assistant|>"]})
    return fast


def all_texts(examples):
    """Texts of the examples in every marker style, to build a tiny vocabulary."""
    from passages import BRACKETS, TARGET, passage

    return [passage(example, markers=markers)["text"] for example in examples for markers in (BRACKETS, TARGET, None)]


def tiny_encoder(directory, tokenizer):
    """A random 2-layer ModernBERT (the architecture of mmBERT), saved to directory."""
    from transformers import ModernBertConfig, ModernBertModel

    config = ModernBertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=256,
        local_attention=64,
        # (global_attn_every_n_layers=1 fails config validation in transformers 5.12)
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.cls_token_id,
        eos_token_id=tokenizer.sep_token_id,
        cls_token_id=tokenizer.cls_token_id,
        sep_token_id=tokenizer.sep_token_id,
    )
    ModernBertModel(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


CHAT_TEMPLATE = (
    "{% for message in messages %}<|user|> {{ message['content'] }} {% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def tiny_llm(directory, tokenizer):
    """A random 2-layer Llama chat model with a simple chat template, saved to directory."""
    from transformers import LlamaConfig, LlamaForCausalLM

    tokenizer.chat_template = CHAT_TEMPLATE
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.cls_token_id,
        eos_token_id=tokenizer.sep_token_id,
    )
    LlamaForCausalLM(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory
