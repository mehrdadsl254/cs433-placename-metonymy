# Place-name metonymy in historical newspapers: fine-tuned encoders vs prompted and fine-tuned LLMs

EPFL CS-433 Project 2, Group 1 (Mehrdad Salehi, Reza Chehreghani), hosted by the
Impresso lab (supervisor: Maud Ehrmann). Is a place name in a historical French
or German newspaper used literally ("arrived in Paris") or metonymically ("Paris
rejected the agreement")? On HIPE-2020 we compare fine-tuned mmBERT, prompted
LLMs (Qwen3, GLM-5.3, DeepSeek-V4.1) and Qwen3 fine-tuned with LoRA, with English
benchmarks (ReLocaR, CoNLL) as extra training data. The code follows the lab's
experiment guide (impresso/impresso-metonymy-workbench), and the mmBERT settings
follow the lab's recipe for HIPE-2020 NER (impresso/impresso-ner-training,
`configs/training.yaml`). Run every command from this folder. How each real run
was made, in order: `RUNS.md`.

## Main results

Macro-F1 on HIPE-2020 test (mean of French and German). Every choice was made on
dev, and the list of test runs was frozen before any test score.

| System | Test macro-F1 |
| --- | --- |
| Always literal | 0.455 |
| Context words + logistic regression | 0.664 |
| **mmBERT, fine-tuned (5 seeds)** | **0.846** |
| Qwen3-8B prompted, 16 similar examples | 0.655 |
| GLM-5.3 prompted, full reasoning, narrow definition, 16 similar examples | 0.843 |
| DeepSeek-V4.1 prompted, 16 similar examples | 0.834 |
| Qwen3-8B with LoRA (3 seeds) | 0.845 |
| Qwen3-8B with LoRA and English data (3 seeds) | 0.870 |
| Qwen3-14B with LoRA on all layers (3 seeds) | 0.882 |

All 62 systems, with paired bootstrap intervals against mmBERT, are in
`report/tables/all_systems.tex` (made from `results/analysis/` by
`report/make_tables.py`). The report is in `report/` (see "Report" below).

## Layout

- `scripts/`: data preparation, baselines, mmBERT (`train_encoder.py`), prompted
  LLMs (`llm_classify.py`), LoRA (`train_llm_lora.py`), scoring, paired tests and
  the analyses.
- `tests/`: unit tests on made-up data.
- `manifests/`: the HIPE target mentions (ids, offsets and labels; no text) and
  the mentions we excluded or dropped.
- `results/runs/`: one folder per run, with its configuration, data checksums,
  scores and predictions (mention ids, labels and probabilities; no text).
- `results/analysis/`: paired tests, error-analysis counts, label-check scores.
- `server/`: scripts for the lab server and EPFL's Kuma cluster.
- `report/`: the report (LaTeX), its figures, tables and prompts.

Data, notes, logs and API keys are kept out of Git (`.gitignore`); the data
section below says how to get the data.

## History

- **Added 25 Nov:** `llm_classify.py --backend api`, for a model behind an
  OpenAI-compatible API (GLM-5.3-Flash on EPFL's RCP). Tested against a fake
  service and on made-up passages; not run on HIPE yet.
- **Added 29 Nov** (unit-tested on made-up data; nothing trained with it yet;
  the ensemble and the cross-validated threshold were run on the saved dev
  predictions, in `results/runs/*_ensemble5/` and `results/analysis/`):
  training mmBERT with the English benchmarks next to HIPE (`--source-tag`,
  two stages with `--init-from`), predicting from saved weights
  (`--predict-only`, `--load-adapter`), LoRA with both dev sets and a pinned
  model commit (`--revision`), a seed ensemble and a cross-validated threshold
  (`analyze_runs.py`). Commands: `RUNS.md`, step 8b.
- **Added 26 Nov:** three opt-in options for `llm_classify.py --backend api`.
  `--retry-cut-off` asks again, with more room, any answer that was cut off.
  `--definition narrow` and `--base-rate-from` are prompt ablations. The
  shared prompt is unchanged (see RUNS.md step 3b).
- **Added 16 Dec:** the new test set built by Group 3 (Impresso articles outside HIPE, annotated by
  the three groups): `scripts/prepare_impresso.py` converts it (the data stays out of Git),
  the systems were fixed before any score (`results/analysis/impresso_pairs.json`), and
  `scripts/impresso_results.py` scores them. Commands: `RUNS.md`, step 11.
- **Added 16 Dec:** the effect of English data inside each family (each system with
  ReLocaR and CoNLL against its own model without them), on test and dev:
  `results/analysis/english_pairs.json` and `paired_tests_{test,dev}_english.csv`.
  Analysis only, after the freeze; commands: `RUNS.md`, end of step 8b.
- **Added 8 Dec:** `analyze_runs.py vote`, a majority vote of three systems
  (mmBERT, LoRA Qwen3-8B "reason, then label", GLM; each family's seeds
  averaged), fixed on dev, then scored once on test after the freeze (report
  only): `results/analysis/paired_tests_dev_vote.csv` and
  `paired_tests_test_vote.csv`. Commands: `RUNS.md`, end of step 8b.

## First results on dev (24 Nov)

Macro-F1 on HIPE-2020 dev. Fine-tuned rows: mean ± standard deviation over
5 seeds (42, 123, 456, 789, 2025). The per-seed scores are in
`results/context_study/windows.csv`, and every run is in `results/runs/`.

| System | French dev | German dev |
| --- | --- | --- |
| Always literal | 0.464 | 0.460 |
| Name only | 0.547 | 0.589 |
| Context words + logistic regression | 0.676 | 0.695 |
| Frozen mmBERT + logistic regression (1 run) | 0.791 | 0.788 |
| mmBERT fine-tuned with CE, 32 tokens | 0.845 ± 0.008 | 0.793 ± 0.027 |
| **mmBERT fine-tuned with CE, 64 tokens** | **0.856 ± 0.008** | **0.798 ± 0.010** |
| mmBERT fine-tuned with CE, 128 tokens | 0.863 ± 0.008 | 0.808 ± 0.024 |

- The three baselines are trained on one language each. Both mmBERT systems
  are trained on French and German together (one model for both).
- **Metonymic class, 64 tokens:** F1 0.75 in French (precision 0.73, recall
  0.77) and 0.65 in German (precision 0.69, recall 0.62).
- **Context:** 128 tokens score 0.0175 higher than 32 in French (95%
  interval 0.0029 to 0.0307, paired bootstrap over documents) and 0.0145
  higher in German (-0.0023 to 0.0405). Only the French 32-to-128 interval excludes 0
  (`results/context_study/differences.json`). French dev has only 43
  documents, so this is a first sign, not a firm result.
- **HIPE English dev** (a diagnostic; there is no English training data):
  0.48 to 0.49 for every fine-tuned run, the level of "always literal".
- Dev scores are optimistic, because the best epoch is chosen on dev.
- **Cost of one run** (one Quadro RTX 8000, fp16): about 5, 11 and 13
  minutes, and 7.9, 10.5 and 14.2 GB of GPU memory, for 32, 64 and 128
  tokens.

## The CE baseline (for Group 2)

Our proposal for the shared encoder baseline (64 tokens, as in the guide),
to agree with Group 2. One run per seed:
```bash
python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --eval hipe_en_dev --seed 42
```

- **Model:** `jhu-clsp/mmBERT-base`, every weight trained (full
  fine-tuning). The place name's subwords are mean-pooled (Option B,
  `--representation mean`), then dropout 0.1 and a linear layer with two
  outputs.
- **Input:** up to 64 HIPE tokens on each side of the place name, inside its
  document, and at most 512 subwords.
- **Training:** cross-entropy without class weights; AdamW, learning rate
  5e-5, no weight decay, cosine decay after 10% warm-up; batch 32; gradient
  norm clipped at 1.0; fp16 with a gradient scaler.
- **Selection:** up to 20 epochs, stopping after 6 without a better dev
  score. The kept epoch has the best macro-F1 on French and German dev
  together. Metonymic means a probability of at least 0.5.
- Each run's `config.json` lists every setting, the versions and the md5 of
  each data file.

To add a contrastive loss, in `scripts/train_encoder.py`:
- `MentionClassifier.features(batch)` returns the pooled place-name vector
  (768 values per mention). `forward(batch)` applies dropout and the linear
  layer to it.
- `fine_tune()` computes the loss from the logits, in the line
  `loss = loss_function(logits.float(), batch["labels"])`. For CE + CL,
  compute `features = model.features(batch)` once, the logits as
  `model.head(model.dropout(features))`, and add your term on `features`.
- Each run writes `predictions_<set>.jsonl` (mention ID, gold label,
  probability, prediction). To compare two runs on the same mentions:
  `python scripts/summarize_runs.py --compare RUN_A RUN_B --set hipe_fr_dev`.

## Setup

- **Data steps and baselines:** Python 3.12 with `numpy` and `scipy`.
- **mmBERT and the LLM:** also PyTorch and the packages in `requirements.txt`
  (transformers 5.12.1, the version of the lab's own mmBERT training code).
  - On the lab server, `bash server/setup_env.sh` installs everything with
    the CUDA build of PyTorch.
  - On Kuma, the course's GPU cluster (Python 3.11.7, same package versions):
    `bash -l server/kuma_setup.sh`, then jobs go through `server/kuma_run.sh`
    (see RUNS.md, step 10).
  - On a Mac: `pip install torch==2.9.1 -r requirements.txt`. If pip times
    out on a mirror, add `--index-url https://pypi.org/simple`.

## Steps

Run every command from this folder.

```bash
python3 scripts/download_data.py   # 21 files, 19 MB, into data/raw/
python3 scripts/count_classes.py   # class counts of the raw files (test files: counts only)
python3 scripts/prepare_data.py    # one common format, into data/processed/
python3 scripts/baselines.py       # baselines on the English benchmarks, into results/
python3 scripts/baselines.py --hipe fr   # baselines on HIPE French (train, chosen on dev)
python3 scripts/score.py --gold hipe_fr_dev --predictions FILE.jsonl   # the shared mention-level scorer
python3 scripts/plot_baselines.py  # results/baselines_summary.png
python3 -m unittest discover -s tests    # tests on made-up data (PyTorch tests need PyTorch)
```

`data/` is not in Git: part of it comes from the British National Corpus and
Reuters, and no newspaper text goes to GitHub (the lab's data rules).
`download_data.py` gets every file from GitHub at a fixed commit. `results/`
holds only mention IDs, labels, probabilities and scores. `logs/` and model
weights stay out of Git too.

## Report

The report is `report/report_acl.tex` (ACL template, with `acl.sty` and
`acl_natbib.bst` from github.com/acl-org/acl-style-files); its main text fits in
4 pages. The figures and tables are made from the saved results in
`results/`; no model is run. The appendix sections are in `report/appendix/`
(paired bootstrap test, prompts, hardware, the new test set built by Group 3) and the
prompts in `report/prompts/`, which
`make_prompts.py` writes from the scripts' own strings (with placeholders for passages).

```bash
python3 report/make_figures.py   # report/figures/path.pdf, precision_recall.pdf
python3 report/make_tables.py    # report/tables/all_systems.tex
python3 scripts/impresso_results.py  # report/tables/impresso.tex (needs the new test set, not in Git)
python3 report/make_prompts.py   # report/prompts/*.txt (needs numpy and scipy)
cd report && latexmk -pdf report_acl.tex
```

Every run folder in `results/runs/` holds its `config.json`, data checksums,
`metrics.json` and predictions. The paired tests behind the intervals are in
`results/analysis/` (`paired_tests_*.csv`, with the pairs fixed beforehand in
`paired_tests_*_pairs.json`).

## Code

| File | What it does |
| --- | --- |
| `scripts/common.py` | Paths, readers, scores (macro-F1 and per-class), bootstrap intervals by group, exact McNemar test, run logs |
| `scripts/prepare_data.py` | All data into one format; `select_mentions()` decides what a HIPE target is and checks its annotation; writes `manifests/` |
| `scripts/passages.py` | The passage text from HIPE's own tokens and spacing, plain or with the target marked (`[TARGET]Paris[/TARGET]` for the LLM) |
| `scripts/score.py` | Our proposal for the shared mention-level scorer (the guide asks the groups to build it together): joins by mention ID, counts missing/invalid as wrong, reports per set |
| `scripts/baselines.py` | Always literal, name only, context words + logistic regression |
| `scripts/train_encoder.py` | mmBERT fine-tuning (approach A); `--freeze-encoder` gives the frozen-mmBERT probe baseline; `--source-tag`, `--init-from` and `--predict-only` for extra training data and for predicting from saved weights |
| `scripts/llm_classify.py` | One LLM, zero-shot or few-shot (approach B). A local model scores the two answer labels; `--backend api` asks a model behind an OpenAI-compatible service (e.g. GLM-5.3-Flash on EPFL's RCP) and parses its written answer; `--think` lets a local model with a thinking mode (Qwen3) reason before the labels are scored |
| `scripts/train_llm_lora.py` | The same LLM fine-tuned with LoRA (same prompt and readout); `scripts/lora.py` holds the small LoRA layer; `--load-adapter` scores sets with a saved adapter |
| `scripts/summarize_runs.py` | All runs in one table, mean over seeds, and a two-system comparison |
| `scripts/analyze_runs.py` | From saved predictions: a threshold chosen on dev (also scored by cross-validation over documents), a seed ensemble, a majority vote of several systems, and the encoder-then-LLM cascade with its cost |
| `scripts/error_analysis.py` | Dev error analysis (counts only): recall and false-positive rate per system and slice (kind of metonymy, period, seen names, country names), agreement with mmBERT, and the documents that move the result |
| `scripts/shared_errors.py` | Dev errors shared by the Kuma core mmBERT and the current LoRA: overlap counts, rough train patterns, a blind reading sheet with controls, and a type for each error (passages stay in `notes/`) |
| `scripts/paired_tests.py` | Each run, or each system (its seeds together, `--group`), against a reference system (the 5 mmBERT seeds, or its own with `--pairs`): the difference in macro-F1 with a 95% interval from a paired bootstrap over documents, per set and for the mean of two sets (`--mean-sets`) |
| `scripts/label_check.py`, `scripts/debatable_check.py` | Checking HIPE dev labels with a second AI, blind (no gold, no predictions), and a debate on the disputed ones; see `LABEL_CHECK.md` |
| `scripts/pattern_check.py` | How the training data labels each kind of mention behind a disputed label (counts by pattern) |
| `scripts/rescore_corrected.py` | Every saved run scored on the original and on the corrected dev labels, without training again; writes the corrected sets for `--data-dir` |
| `scripts/check_setup.py` | Checks a machine: versions, GPUs, disk, and that both models load and run |
| `scripts/torch_utils.py` | Device choice and the lab-server rule (refuses GPU 3) |
| `scripts/context_study.py` | The context-window study: scores per window and language, paired bootstrap over documents, and a figure, in `results/context_study/` |
| `server/` | Lab server: environment setup, a launcher that runs each job in its own tmux session with a log (never GPU 3), a status screen, and a helper that waits for a free GPU. Kuma: the setup and a launcher that submits each job to Slurm with a log |

Both models get the same targets, the same context window, the same splits
and the same scorer. Every choice is made on dev. Test sets are predicted only
when named with `--final-test`.

## Data

`prepare_data.py` writes one file per dataset and split, with one line per
place-name mention:

| File | Mentions | Metonymic |
| --- | --- | --- |
| `relocar_train` / `relocar_test` | 1,026 / 1,000 | 50% / 51% |
| `semeval_train` / `semeval_test` | 925 / 908 | 20% / 21% |
| `conll_train` / `conll_test` | 4,972 / 1,243 | 34% / 35% |
| `conll_train_clean` (train only) | 4,672 | 30% |
| `hipe_en_dev` / `hipe_en_test` | 384 / 181 | 10 / 22 mentions |
| `hipe_fr_train` / `dev` / `test` | 3,089 / 774 / 854 | 445 / 104 / 111 |
| `hipe_de_train` / `dev` / `test` | 1,740 / 588 / 595 | 325 / 87 / 118 |

- **Fields:** `tokens`, `start` and `end` (the position of the place name),
  `label` (1 = metonymic; "mixed" counts as metonymic) and `group` (same
  sentence or same article).
- **Validation split (English benchmarks):** training files also have
  `subset`, either `fit` or `val`. This is a fixed 80/20 split by group (seed
  42) that every model uses for its choices. HIPE uses its dev split instead.
- **SemEval:** built from the original XML, so it keeps the fine labels
  (`reading`, `metotype`, `notes`). The test file also has `label_relocar`:
  the label that the ReLocaR authors gave the same 908 sentences
  (`SemEval.relabelled.xml`). 108 sentences change label between the two
  definitions.
- **HIPE** (historical newspapers, 1790 to 2018), as the lab's experiment
  guide asks. Counts are identical to the lab's dataset audit.
  - **Targets:** every complete B-loc/I-loc span of NE-COARSE-LIT. The label
    comes from the aligned NE-COARSE-METO span: O = literal, an entity span
    with the same boundaries = metonymic. Its type is kept in `label_class`
    (literal, metonymic-org, metonymic-loc, ...). A `_` or a partly
    overlapping annotation stops the preparation with an error.
  - **IDs:** `hipe2020-v2.1:<language>:<document>:<start>-<end>`, with the
    original token boundaries in the document (`doc_start`, `doc_end`). They do
    not depend on the context or the tokenizer.
  - **Context:** a window of up to 128 HIPE tokens on each side, never
    crossing the document. The models use up to 64 by default (the shared
    baseline); `--max-words` sets 32, 64 or 128, and `--context sentence`
    keeps only the target's sentence.
  - **Text:** rebuilt from HIPE's own tokens and spacing (`space_after`), so
    all groups see the same text.
  - **Flags:** `partial` (a Partial flag on the target, 98 targets) and
    `note` (a reviewed annotation decision, 2 training targets).
  - **The two malformed training sequences:** our proposal (to agree with
    Groups 2 and 3) repairs them as in the lab's NER pipeline (I-x after
    another type becomes B-x) and keeps them: "France" (literal) and
    "Frankreichs" (metonymic-pers). See `prepare_data.REVIEWED`.
  - **Subwords at the name's edge:** in plain text, mmBERT sometimes merges
    the last character of a name with the next punctuation (e.g. "." + ")").
    That subword is still counted as part of the name (2 French train, 33
    German train, 1 French dev, 2 German dev, 5 English dev targets).
  - **Manifests:** `manifests/hipe_targets.tsv` lists every target with its
    split and label (no text); `manifests/hipe_exclusions.tsv` lists excluded
    targets (none).
  - The files are byte-identical to the HIPE commit the lab audited (train
    and dev = tag `v2.1`, test = tag `v2.1-test-all-unmasked`).
- **`conll_train_clean`:** CoNLL train without 300 metonymic mentions whose
  name never appears as a literal place in an English training file. A label
  check found that about 15% of CoNLL's metonymic targets are people or
  organisations from the CoNLL-2003 entity tags ("Supple said", "Japan NTT
  says"). The dropped mentions are listed in
  `manifests/conll_train_clean_dropped.tsv`.
- **Left out:** GeoWebNews, because its positive class also contains
  adjectives such as "Russian".

## Baselines

`baselines.py` trains each baseline on ReLocaR, SemEval and CoNLL in turn and
tests it on every test set (`--hipe L`: trains on HIPE, chooses on dev):

- **always literal:** the majority class.
- **name only:** the label the place name had most often in training.
- **context words:** logistic regression with an L2 penalty on 0/1 features
  for the 5 words on each side and the nearest 2 words by position. The place
  name itself is not used. Both classes get equal weight. The penalty is
  chosen on the `val` subset (or HIPE dev), then the model is retrained on all
  training mentions.

Outputs:

- `results/baselines.csv`: macro-F1 with a 95% bootstrap interval
  (resampling whole groups), F1 of the metonymic class and accuracy.
- `results/flip_test.csv`: on the 108 definition-dependent SemEval
  sentences, how many each model calls metonymic, and the same share on the
  800 other test sentences for comparison.
- `results/baselines_summary.png`: both results in one figure.

First results (12 Nov 2026, context-words baseline):

- **Best in-domain score:** CoNLL to CoNLL, macro-F1 0.81.
- **HIPE English dev:** every model is at or below "always literal" (0.44 to
  0.47 against 0.49). The models call 81 to 125 of the 384 place names
  metonymic, while only 10 are.
- **Flip test:** on the 108 definition-dependent sentences, the
  ReLocaR-trained model says metonymic for 65%, the SemEval-trained model for
  54%. A model that followed each rule would say 94% and 6%. The difference
  between the two models is not significant (exact McNemar test, p = 0.08).

These HIPE English numbers come from an earlier version of the prepared
data (sentence context). The labels are the same; re-running may change the
context words slightly.

## Sources

- SemEval-2007 Task 8 (Markert & Nissim 2007)
- ReLocaR and the CoNLL subset (Gritta et al. 2017)
- The JSON versions of ReLocaR and CoNLL (Li et al. 2020)
- HIPE-2020 (Ehrmann et al. 2020)
- mmBERT (`jhu-clsp/mmBERT-base`)
- The lab's mmBERT NER recipe (impresso/impresso-ner-training)
