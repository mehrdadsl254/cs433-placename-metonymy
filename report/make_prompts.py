"""The prompts of the report's appendix, written from the strings the scripts use (no model is run).

Run from the project2 folder:
    python report/make_prompts.py
writes report/prompts/*.txt, which report.tex and report_acl.tex print with \\lstinputlisting.
Passages are placeholders in angle brackets: no newspaper text goes into these files.
GLM's instruction is copied from logs/prompt_search/ (out of Git) when that folder is there.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import debatable_check  # noqa: E402
import llm_classify  # noqa: E402
import prompt_search  # noqa: E402
import reasons  # noqa: E402

OUT = ROOT / "report" / "prompts"
SEARCH = ROOT / "logs" / "prompt_search" / "GLM-5.3-Flash_Qwen3-8B_seed42" / "best_instruction.txt"
PASSAGE = "<passage: up to 64 tokens on each side of the [TARGET]name[/TARGET], within its article>"


def placeholder_passage(example, *args, **kwargs):
    """Stands in for passages.passage: the example's placeholder text instead of newspaper text."""
    return {"text": example["text"]}


def user_message(messages):
    assert len(messages) == 1 and messages[0]["role"] == "user"
    return messages[0]["content"]


def llm_prompt():
    """The shared prompt with k similar examples, built by llm_classify.build_messages itself."""
    shots = [{"text": "<the least similar of the k training passages, name marked>", "label": 0},
             {"text": "<the most similar training passage, name marked>", "label": 1}]
    labels = llm_classify.LABELS
    llm_classify.LABELS = ["<its gold label: literal or metonymic>"] * 2
    try:
        text = user_message(llm_classify.build_messages({"text": PASSAGE}, shots))
    finally:
        llm_classify.LABELS = labels
    first = "Context: <the most similar"
    return text.replace(first, "[... k examples in all, the most similar last ...]\n\n" + first)


def writer_prompt():
    """The request to the writer model of the prompt search, with placeholders for what changes each round."""
    values = {
        "open": llm_classify.TARGET[0], "close": llm_classify.TARGET[1], "question": llm_classify.QUESTION,
        "instruction": "<the best instruction so far>", "mentions": "800", "score": "<its score>",
        "said": "<n>", "gold": "<n>", "recall": "<r>", "precision": "<p>", "words": "150",
        "first_line": prompt_search.FIRST_LINE,
        "errors": "1. <passage, 30 tokens on each side of the marked name>\n"
                  "   Gold: <label>. The classifier said: <label>.\n[... 20 errors ...]",
    }
    return re.sub(r"\{(\w+)(?::[^}]*)?\}", lambda match: values[match.group(1)], prompt_search.WRITER_PROMPT)


def gold_reason_request():
    """GLM's request for the gold reason of a literal training mention (the metonymic one differs in its options)."""
    messages, _ = reasons.gold_reason_messages({"text": "<training passage, name marked>", "label": 0})
    return user_message(messages)


def main():
    llm_classify.passage = placeholder_passage
    reasons.passage = placeholder_passage
    files = {
        "llm_prompt.txt": llm_prompt(),
        "narrow_definition.txt": llm_classify.INSTRUCTIONS_NARROW,
        "writer_prompt.txt": writer_prompt(),
        "reason_prompt.txt": user_message(llm_classify.build_messages(
            {"text": PASSAGE}, [], instructions=reasons.REASON_INSTRUCTIONS, question=reasons.REASON_QUESTION)),
        "reason_answers.txt": "\n".join(reasons.answer_text(reason) for reason in reasons.REASONS),
        "gold_reason_request.txt": gold_reason_request(),
        "gold_reason_metonymic_options.txt": "\n".join(
            f"{number}. {reason['hint']}"
            for number, reason in enumerate((r for r in reasons.REASONS if r["label"] == 1), 1)),
        "label_check.txt": "\n\n".join([
            (ROOT / "LABEL_CHECK_PROMPT.txt").read_text(encoding="utf-8").strip(), debatable_check.NOTE, "Items:",
            "ID: <number>\nText: <passage, name marked>\n"
            "Two readings: literal = <a neutral literal reading>; metonymic = <a neutral metonymic reading>",
            "[... the other items ...]"]),
        "label_check_debate_note.txt": debatable_check.DEBATE_NOTE,
    }
    if SEARCH.exists():
        files["glm_instruction.txt"] = SEARCH.read_text(encoding="utf-8").strip()
    elif not (OUT / "glm_instruction.txt").exists():
        sys.exit(f"{SEARCH} not found, and no earlier copy in {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        text = text.strip() + "\n"
        bad = sorted({character for character in text if not character.isascii()})
        if bad:  # listings under pdflatex breaks on non-ASCII characters
            sys.exit(f"{name}: non-ASCII characters {bad}")
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"{OUT / name}: {len(text.split())} words")


if __name__ == "__main__":
    main()
