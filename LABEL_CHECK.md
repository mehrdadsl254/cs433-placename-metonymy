# Checking HIPE labels (protocol)

Goal: find wrong gold labels in HIPE-2020 French and German without making our own systems look better. The main results stay on the original labels; corrected labels give a second set of scores.

## Rules, fixed before any checking

1. **Check every mention, not only our errors.** Checking only where our systems disagree with gold would make every fix raise our scores. An AI pre-screen of the whole set keeps this cheap.
2. **Blind first judgment.** The AI and the two human checkers see the passage and the marked name only: no gold label, no system prediction. The gold label is revealed after the human judgment is written down.
3. **Written rules.** Everyone uses the rules in `LABEL_CHECK_PROMPT.txt`: our summary of HIPE's practice in the training data. Kinds of mention the training data labels both ways (trading partner, timetable or station, government office) are marked ambiguous.
4. **Three outcomes.** Gold right, gold wrong (clearly, under the rules), or ambiguous (both labels defensible). Only "gold wrong" changes a label. Ambiguous mentions are reported apart: scores with and without them.
5. **Two people decide.** Mehrdad and Reza judge every flagged mention, mixed with about 30% unflagged controls, without seeing the AI's answer. A label changes only when both say "gold wrong". We report their agreement (Cohen's kappa).
6. **What we report.** The number of changes in each direction and language; the scores of every system on the original and the corrected labels; the paired tests on both.
7. **Order.** Dev first. Test only after Maud agrees, checked by the two of us only. Corrected test labels change no system choice: the systems stay frozen.

## Steps

```
python scripts/label_check.py export --set hipe_fr_dev
```
1. Paste each `logs/label_check/hipe_fr_dev/batch_NNN.txt` into the other AI (ChatGPT or similar). Collect all its answer lines in `logs/label_check/hipe_fr_dev/answers.txt`.
2. `python scripts/label_check.py compare --set hipe_fr_dev` writes the blind `review_sheet.md`, the key `review_key.csv` and an empty `review_judgments.csv`.
3. Each person fills `review_judgments.csv` alone, using the rules. Then compare with `review_key.csv`.

## Second opinion on the debatable dev labels

The shared-error reading left 69 dev mentions with an unclear label (both labels defensible, a clash with the training labels, a doubtful gold label, or a rare kind; 60 errors and 9 controls). They get a second opinion from the other AI, blind like the main check: passage, marked name, the same rules, and two neutral readings written for each mention. No gold label, no reading verdict, no system prediction.

```
python scripts/debatable_check.py export    # logs/label_check/debatable_dev/debatable_for_chatgpt.md, key.csv
python scripts/debatable_check.py compare   # after answers.txt: second_opinion.md
```

This is input for the two people, not a decision: a label still changes only when both say it is wrong.

Where the other AI and our reading disagree, a second round shows it both views as "Reader 1" and "Reader 2" in random order (our view written in `debate.csv`), still with no gold label, and asks again. This only sorts the mentions for the two people; it decides nothing:

- both views keep gold or call the mention ambiguous: gold stays, nobody checks it (nothing changes);
- both views give the same other label: a proposed change, checked by the two people;
- the views still disagree: unresolved, checked by the two people.

```
python scripts/debatable_check.py debate           # debate_for_chatgpt.md, debate_key.csv
python scripts/debatable_check.py debate-compare   # after debate_answers.txt: debate_result.md
```

The debate goes on until the two views agree or stop moving. After each answer we read the other AI's reasons and write any change of view, with its reason, in the `after` and `after_reason` columns of `debate.csv`. For items still disputed, our reply goes in `debate2.csv` (then `debate3.csv`, ...) and the next round answers the other AI's last answers: `debate --round 2`, then `debate-compare --round 2`.

**Training check.** Two AIs agreeing on the written rules is not enough: the rules are only our summary of the training labels. So every agreed change is checked against how the HIPE training data labels the same kind of mention (`python scripts/pattern_check.py`, counts in `notes/label_patterns.csv`; read the examples with `--show`). A change stands when the training labels agree with it; when they label that kind like the gold label, gold stays; with no training mention of that kind, the two people decide. The outcome per item is in `logs/label_check/debatable_dev/final_changes.csv`.

**Rescoring.** `python scripts/rescore_corrected.py` writes the corrected dev sets to `data/processed/corrected/` and scores every saved run on both label sets (`results/analysis/corrected_dev_scores.csv`). The paired tests are run again on the corrected sets with `--data-dir data/processed/corrected` (`results/analysis/paired_tests_dev_corrected.csv`, `paired_tests_dev_reasons_corrected.csv`). The checked mentions were the errors shared by the two fine-tuned families, so the corrections can only raise scores: they are an upper bound on what label noise explains, not a fair new dev set. The strongest systems of every family get most of the changed mentions right on the corrected labels (about 17 of 20), so they gain about the same; weaker prompted settings gain less. Errors that only the prompted LLMs make were not checked.

Caution: our reading is not blind (it was written after seeing which mentions our systems get wrong), and two AIs that read each other's arguments are not independent. Agreement after the debate is weaker evidence than two blind judgments.

## Cautions

- **The AI is only a flagger.** Prompted LLMs call too many names metonymic compared with HIPE (13–22% of literal French dev names). It will flag many correct labels; people decide.
- **Same view as our LLM systems.** An AI flagger may share our LLM systems' reading, so check how many changes help each system family.
- **Data.** HIPE is public (CC BY-NC-SA 4.0). Ask Maud before pasting test passages into an outside service. Never paste system predictions.
- **Files.** Everything under `logs/label_check/` holds newspaper text and stays out of Git.
