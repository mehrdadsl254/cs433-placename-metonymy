# Runs, in order (lab server)

This follows the lab's experiment guide (impresso/impresso-metonymy-workbench).
Status (24 Nov 2026): steps 0, 1 and 2 are done on dev (mmBERT with 5 seeds,
and the frozen probe), and so is the mmBERT part of step 7 (32, 64 and 128
tokens, 5 seeds each). The results are in `results/` (summary in the
README). The LLM steps and every test-set step are not run yet. Replace:
- `USER` with your Gaspar username;
- `LOCAL` with your local copy of this folder;
- `G` with a free GPU (check `nvidia-smi`; **never GPU 3**);
- `LLM` with the model agreed with Group 3 (suggested: `Qwen/Qwen3-8B`).

Core data: HIPE French and German, reported separately. English is scored as
a diagnostic only (`--eval hipe_en_dev`). Agree with Group 2 the encoder
representation (`--representation mean` = Option B, `first-subword` = Option
A) and the seeds, and with Group 3 the LLM, the prompt and the demonstrations,
before the baseline runs.

## 0. Once: copy the code, set up, check

From the Mac, the code only. The data is downloaded again on the server, and
the plan notes stay on the Mac (your server home folder is readable by your
EPFL unit group):
```bash
rsync -av --exclude data --exclude .venv-test --exclude results --exclude manifests --exclude notes --exclude IDEAS_AND_PLAN.md --exclude project2_description.pdf --exclude __pycache__ --exclude .DS_Store LOCAL/ USER@dhlabsrv1.epfl.ch:~/project2/
```
On the server (makes `~/venvs/metonymy`; about 3 GB, a few minutes):
```bash
cd ~/project2 && bash server/setup_env.sh
```
In every new shell, activate it first:
```bash
source ~/venvs/metonymy/bin/activate && cd ~/project2
```
```bash
python scripts/download_data.py && python scripts/prepare_data.py
```
`prepare_data.py` must print the lab audit's counts (French 3,089 / 774 / 854,
German 1,740 / 588 / 595 targets). The tests run on the CPU (no GPU needed):
```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests
```
```bash
CUDA_VISIBLE_DEVICES=G python scripts/check_setup.py --encoder jhu-clsp/mmBERT-base --llm LLM
```
`check_setup.py` downloads both models, runs one fp16 training step of mmBERT,
scores two made-up passages with the LLM and prints time and memory. Check:
- the "probability on the two labels" should be high (say above 0.5). If it
  is small, the model wants to answer something else, so fix the prompt first.
- if it stops with NaN in fp16, add `--dtype float32` to the LLM commands.

Start every run below with the launcher. It gives the run its own tmux session
and a log in `logs/`, so it keeps going when you log out. Without `--gpu` it
uses no GPU, and it refuses GPU 3:
```bash
bash server/run.sh NAME --gpu G python scripts/...
```
So `CUDA_VISIBLE_DEVICES=G python scripts/x.py ...` below becomes
`bash server/run.sh NAME --gpu G python scripts/x.py ...` (one new NAME per run).
A `for` loop goes inside one job, so its runs follow each other on one GPU
(`set -e` stops at the first failure):
```bash
bash server/run.sh mmbert_seeds --gpu G bash -c 'set -e; for seed in 123 456 789 2025; do python scripts/train_encoder.py ... --seed $seed; done'
```
When no GPU is free, a waiter starts the run once a GPU is fully free (every
sample over one minute under 100 MiB and under 10% busy; never GPU 3). It looks
every 5 minutes, gives up after 24 hours, and is cancelled with
`tmux kill-session -t wait_NAME`:
```bash
bash server/run.sh wait_NAME bash server/when_free.sh NAME python scripts/...
```
Watch everything live from the Mac (GPUs, your jobs, the last log lines;
Ctrl-C stops only the watching):
```bash
bash server/watch_server.sh USER
```

## 1. Reference baselines (CPU, seconds)

```bash
python scripts/baselines.py --hipe fr
```
```bash
python scripts/baselines.py --hipe de
```
The majority-literal reference of the guide (macro-F1 0.465 French test, 0.445
German test) is also printed by the scorer (step 6).

## 2. Shared encoder baseline (with Group 2)

mmBERT trained on French and German together, every choice on both dev sets
together, with the lab's recipe (5e-5, cosine, batch 32, up to 20 epochs,
patience 6) and 64 tokens of context. First one pilot run to measure the time,
then the other seeds (the guide asks for at least 3):
```bash
CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --eval hipe_en_dev --seed 42
```
```bash
for seed in 123 456 789 2025; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --eval hipe_en_dev --seed $seed; done
```
The frozen-mmBERT probe (the lab's optional reference):
```bash
CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --eval hipe_en_dev --freeze-encoder
```

## 3. Shared prompted-LLM baseline (with Group 3)

With Qwen3-8B, add `--revision b968826d9c46dd6066d109eabc6255188de91218` to
every run here and in step 8b, so all runs use the same weights
(`metrics.json` records the commit as `model_commit`).

One run per language (greedy read-out, so one run is enough). Zero-shot:
```bash
for language in fr de; do CUDA_VISIBLE_DEVICES=G python scripts/llm_classify.py --model LLM --dev hipe_${language}_dev; done
```
Few-shot, with fixed demonstrations from the training set of the same
language (half metonymic; the seed decides which ones):
```bash
for language in fr de; do for k in 4 8 16; do CUDA_VISIBLE_DEVICES=G python scripts/llm_classify.py --model LLM --dev hipe_${language}_dev --train hipe_${language}_train --shots $k; done; done
```
Each mention costs one forward pass per label (two in all). `metrics.json`
logs the time, prompt tokens, the demonstrations and `mean_label_mass`
(should stay high); the predictions keep both log-likelihoods.

## 3b. An extra LLM through EPFL's RCP API (GLM-5.3-Flash)

Not the shared baseline (Group 3 cannot fine-tune it), but it needs no GPU
and no download: the model runs at RCP AI-as-a-Service. Once, from the Mac,
save the key in a file only you can read (the key never appears on a command
line):
```bash
ssh -t USER@dhlabsrv1.epfl.ch 'umask 077; read -rsp "Paste the RCP key, then press Enter: " k; echo; printf "%s\n" "$k" > ~/.rcp_api_key; unset k; ls -l ~/.rcp_api_key'
```
GLM-5.3-Flash reasons before it answers (its chat template has no switch to
turn this off). `--reasoning-effort low` makes it reason little or not at all;
`default` keeps the model's own setting (max). It writes its answer at
temperature 0, and the label is read from the answer's first word (`literal`
or `metonymic`; anything else is `invalid` and counts as wrong). The student
key allows one request at a time, so the runs go one after the other in one
CPU job:
```bash
bash server/run.sh glm_zeroshot bash -c 'set -e; for effort in low default; do for language in fr de; do python scripts/llm_classify.py --backend api --model zai-org/GLM-5.3-Flash --dev hipe_${language}_dev --reasoning-effort $effort --overwrite; done; done'
```
Answers are kept in `logs/api_cache/` (out of Git: they may quote the
newspaper). If the job stops, start the same command again under a new job
name (`run.sh` refuses a used one): finished runs are rebuilt from the cache
with no new calls (hence `--overwrite`), and the stopped one continues.
`metrics.json` adds the invalid and cut-off answers, reasoning tokens, the
model name the service returned and wall-clock time. After reasoning, the
probability is close to 0 or 1, so the threshold and cascade analysis
(step 8) needs a local model. These prompts send HIPE text to RCP; ask Maud
before sending Group 3's new texts.

Options added 26 Nov. All are opt-in, and the default prompt is unchanged.
- `--retry-cut-off 8192`: an answer cut off at `--max-answer-tokens` with no
  label is asked once more with this much room. Pass the run's original
  `--api-cache`, so that only the cut-off prompts become new requests. The
  run name gets `_retry8192`.
- `--definition narrow` and `--base-rate-from hipe_fr_train` are two prompt
  ablations:
  - a narrower definition, written once from training mentions;
  - one extra sentence giving the training share of metonymic mentions.

  Their run names get `_defnarrow` or `_baserate`. They are for discussion
  with Group 3, not the shared prompt.

## 3c. Thinking mode (chain of thought) for the local LLM

`--think` (added 2 Dec) uses the thinking mode of a local model such as Qwen3,
with the same prompt: the model first writes its reasoning, and then the two
labels are scored right after it by the code of the normal local runs. Only
the reasoning is new. It is sampled with the model card's settings
(temperature 0.6, top-p 0.95, top-k 20; greedy decoding loops in this mode)
and a fixed seed, so one run is one draw. Reasoning with no `</think>` within
`--think-max-new-tokens` (4096) is invalid and counts as wrong:
```bash
python scripts/llm_classify.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --dev hipe_fr_dev --think
```
The run name gets `_think`. The reasoning text may quote the newspaper, so it
goes to `logs/thinking/` (out of Git); `results/` keeps token counts and
probabilities only.

## 4. Choose on dev

```bash
python scripts/summarize_runs.py
```
Pick each system's setting on dev (mean over seeds for mmBERT). Write the
choice down in a manifest before step 5. Dev scores are optimistic (the best
epoch is chosen on them); compare systems on test only.

## 5. Final test, once

Run the chosen settings again with the test sets named:
```bash
for seed in 42 123 456 789 2025; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --final-test hipe_fr_test hipe_de_test --seed $seed; done
```
```bash
for language in fr de; do CUDA_VISIBLE_DEVICES=G python scripts/llm_classify.py --model LLM --dev hipe_${language}_dev --final-test hipe_${language}_test CHOSEN_SETTINGS; done
```
These runs get their own names (ending in `_final_seedN`), so the dev runs
stay.

## 6. Score with the shared scorer

```bash
python scripts/score.py --gold hipe_fr_test hipe_de_test --predictions results/runs/RUN/predictions_hipe_fr_test.jsonl results/runs/RUN/predictions_hipe_de_test.jsonl --output results/scores_RUN.json
```
Report per language: macro-F1, metonymic precision/recall/F1, the confusion
matrix, accuracy, missing/invalid counts, and for mmBERT the mean, standard
deviation and per-seed scores. Two systems on the same mentions:
```bash
python scripts/summarize_runs.py --compare RUN_A RUN_B --set hipe_fr_test
```
Each run against the shared mmBERT baseline (5 seeds). This gives the
difference in macro-F1 with a 95% interval from a paired bootstrap over
documents, with invalid answers counted as wrong (CPU, seconds):
```bash
python scripts/paired_tests.py --reference encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64_seed{42,123,456,789,2025} --runs RUN [RUN ...]
```
With `--group`, all seeds of a system are used together (and the French and
German runs of one prompted setting); with `--pairs FILE.json` each system has
its own reference; `--mean-sets A B` adds the mean of two sets. Write each
comparison to its own file with `--output` (the default is the dev file):
```bash
python scripts/paired_tests.py --group --reference RUNS --runs RUNS --sets hipe_fr_test hipe_de_test --mean-sets hipe_fr_test hipe_de_test --output results/analysis/paired_tests_test_vs_core.csv
```
The dev error analysis (counts only; mmBERT w64 seeds by default). It gives
recall and false-positive rate per slice, agreement with mmBERT, and the
documents that move the result; `--without DOCUMENT` leaves one out:
```bash
python scripts/error_analysis.py --runs RUN [RUN ...]
```
Errors shared by the Kuma core mmBERT and the current LoRA (dev only), sorted
blind against controls both get right. The sheet and judgments stay in
`notes/shared_errors/` (out of Git, so `sheet` and `score` need that folder);
counts go to `results/analysis/`:
```bash
python scripts/shared_errors.py overlap
python scripts/shared_errors.py patterns
python scripts/shared_errors.py sheet --exclude notes/shared_errors/read_before.txt
python scripts/shared_errors.py score
```

## 7. Main extension: context windows (the guide's suggestion for Group 1)

Same targets, splits and other settings; only the context changes: 32, 64
(the baseline) or 128 tokens on each side. mmBERT, 5 seeds each (done; the
64-token runs are those of step 2):
```bash
for words in 32 128; do for seed in 42 123 456 789 2025; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --eval hipe_en_dev --max-words $words --seed $seed; done; done
```
The LLM, with the same instructions and demonstrations:
```bash
for language in fr de; do for words in 32 128; do CUDA_VISIBLE_DEVICES=G python scripts/llm_classify.py --model LLM --dev hipe_${language}_dev --max-words $words; done; done
```
Optional: `--context sentence` (only the target's sentence) as a fourth
condition. Then the analysis (CPU, a minute): a table per window and language,
the difference between windows with a 95% interval from a paired bootstrap over
documents, and a figure, all in `results/context_study/`:
```bash
python scripts/context_study.py
```
Choose on dev, then run the chosen windows once on test as in step 5.

## 8. Other options (pick at most one more)

- **Threshold and cascade** (analysis only, CPU, seconds), from final runs
  that hold dev and test predictions:
  ```bash
  python scripts/analyze_runs.py cascade ENCODER_FINAL_RUN LLM_FINAL_RUN --dev hipe_fr_dev --eval hipe_fr_test
  ```
  Report a dev-chosen threshold next to the 0.5 result, never instead of it.
- **LoRA on the LLM** and **the Impresso mmBERT**: now in step 8b.

## 8b. A better mmBERT, and the LLM with LoRA (added 29 Nov)

Each setting runs with 3 seeds (42, 123, 456) and is chosen on both dev sets.

**No GPU** (seconds): the 5-seed ensemble, a new run folder
(`..._w64_ensemble5`) that works like any run:
```bash
python scripts/analyze_runs.py ensemble encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64_seed{42,123,456,789,2025}
```
The dev score with a tuned threshold, honest: each fold of dev documents gets
the cut-off chosen on the other folds.
```bash
python scripts/analyze_runs.py threshold-cv RUN [RUN ...] --dev hipe_fr_dev hipe_de_dev
```

**Existing options** (about 11 min per run): class weights, and the Impresso
mmBERT (the lab found it tied with mmBERT for named entities):
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --class-weights balanced --seed $seed; done
```
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --model impresso-project/mmbert-multilingual-impresso-continued-mlm --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --seed $seed; done
```

**More training data, in two blocks** (English; the same rule for political
entities as HIPE):
- Block 1 uses ReLocaR only.
- Block 2 adds the cleaned CoNLL. `conll_train_clean` is CoNLL train without
  300 metonymic mentions whose name is probably not a place. `prepare_data.py`
  makes it and lists the dropped mentions in
  `manifests/conll_train_clean_dropped.tsv`.

After copying the new code, run `python scripts/prepare_data.py` once more. It
must also print `conll_train_clean  4672 mentions,  1389 metonymic (29.7%)`.

Block 1, first the gap. The English-only model is scored on HIPE dev. It saves
its weights (1.2 GB per run), which are also the first stage of the two-stage
set-up below:
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train relocar_train --dev hipe_fr_dev hipe_de_dev --save-model --seed $seed; done
```
A HIPE-only model scored on the English benchmarks (a diagnostic, once for
both blocks; nothing is chosen on them):
```bash
CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --eval relocar_test conll_test --seed 42 --run-name encoder_mmBERT-base_hipe_only_eval_english_w64_seed42
```
Then three set-ups (a guess: about 13 min per run in block 1, 20–25 min in
block 2):
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train relocar_train --dev hipe_fr_dev hipe_de_dev --seed $seed; done
```
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --init-from results/runs/encoder_mmBERT-base_relocar_train_lr5e-05_ep20_mean_w64_seed$seed --seed $seed; done
```
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train relocar_train --dev hipe_fr_dev hipe_de_dev --source-tag --seed $seed; done
```
They are plain mixing, two stages (English first, then HIPE), and mixing with
the dataset's name at the start of each passage ("hipe: …", "relocar: …").

Block 2, the same four runs with the cleaned CoNLL added:
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train relocar_train conll_train_clean --dev hipe_fr_dev hipe_de_dev --save-model --seed $seed; done
```
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train relocar_train conll_train_clean --dev hipe_fr_dev hipe_de_dev --seed $seed; done
```
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --init-from results/runs/encoder_mmBERT-base_relocar_train+conll_train_clean_lr5e-05_ep20_mean_w64_seed$seed --seed $seed; done
```
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --train hipe_fr_train hipe_de_train relocar_train conll_train_clean --dev hipe_fr_dev hipe_de_dev --source-tag --seed $seed; done
```
Block 2 minus block 1 at the same set-up shows what the cleaned CoNLL adds.

The chosen setting then also runs seeds 789 and 2025. For two stages, first
run stage 1 for those seeds (the English-only loop of its block with
`789 2025`). Keep the stage-1 `model.pt` files (6 runs, about 7 GB) until the
test run is done.

**Test, once, after the list is frozen.** Either run the chosen setting again
with `--final-test` (as in step 5), or, if its runs saved their weights,
predict only (minutes):
```bash
CUDA_VISIBLE_DEVICES=G python scripts/train_encoder.py --init-from results/runs/RUN --predict-only --dev hipe_fr_dev hipe_de_dev --final-test hipe_fr_test hipe_de_test
```
The settings must be the same as in the saved run (the script stops
otherwise). The new folder is `RUN` with `_final` before the seed.

**The LLM with LoRA** (Qwen3-8B, the same prompt and read-out as step 3,
trained on French and German together). First the checks and a pilot on 200
mentions. It prints the seconds per step, the expected training minutes per
epoch on all the data, and the minutes to score both dev sets. A full run
takes about epochs × (training + dev scoring) + one more dev scoring at the
end. Write that number down before the full runs.
```bash
CUDA_VISIBLE_DEVICES=G python scripts/check_setup.py --llm Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --lora
```
```bash
CUDA_VISIBLE_DEVICES=G python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --max-train 200 --epochs 1
```
Then 3 seeds, keeping the adapters (add `--gradient-checkpointing` if memory
runs out):
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --save-adapter --seed $seed; done
```
Test, once, after the list is frozen, from the saved adapters (no training):
```bash
for seed in 42 123 456; do CUDA_VISIBLE_DEVICES=G python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --load-adapter results/runs/llm_Qwen3-8B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train_w64_seed$seed --dev hipe_fr_dev hipe_de_dev --final-test hipe_fr_test hipe_de_test; done
```

**A vote of three families** (added 8 Dec; after the freeze, report only; CPU,
seconds). The best system of each family by the dev selection score votes
with its seeds averaged; the label is the majority. An invalid GLM answer
counts as literal. Dev first (the default sets):
```bash
python scripts/analyze_runs.py vote --family encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr2e-05_ep20_mean_w64_seed{42,123,456} --family llm_Qwen3-8B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train_reasons_w64_seed{42,123,456} --family llm_GLM-5.3-Flash_hipe_fr_dev_16shot_hipe_fr_train_similar_defnarrow_retry8192_w64_seed42 llm_GLM-5.3-Flash_hipe_de_dev_16shot_hipe_de_train_similar_defnarrow_retry8192_w64_seed42 --name vote3_mmBERT-lr2e-5+Qwen3-8B-lora-reasons+GLM-16shot-narrow
```
```bash
python scripts/paired_tests.py --pairs results/analysis/paired_tests_dev_vote_pairs.json --mean-sets hipe_fr_dev hipe_de_dev --output results/analysis/paired_tests_dev_vote.csv
```
Test, once: the same vote on the `_final_seedN` runs, named
`vote3_mmBERT-lr2e-5+Qwen3-8B-lora-reasons+GLM-16shot-narrow_final`, with
`--sets hipe_fr_dev hipe_de_dev hipe_fr_test hipe_de_test`; then
```bash
python scripts/paired_tests.py --pairs results/analysis/paired_tests_test_vote_pairs.json --sets hipe_fr_test hipe_de_test --mean-sets hipe_fr_test hipe_de_test --output results/analysis/paired_tests_test_vote.csv
```

## 9. Copy the results to the Mac

```bash
rsync -av USER@dhlabsrv1.epfl.ch:~/project2/results/ LOCAL/results/
```

## 10. Kuma, the course's GPU cluster (SCITAS, added 1 Dec)

The course gives us Kuma: Slurm account `cs-433`, L40S GPUs (46 GB usable), at
most 4 GPUs at once and 3 days per job. You need the EPFL network or the VPN.
Kuma has Python 3.11.7, not 3.12; the packages are the same versions. Keep
everything in `~/project2` (only you can read it). Nothing private goes into
`/work/cs-433`: every student in the course can open it.

Once: the code, the data, then the environment and the two models (about 15
minutes, on the login node):
```bash
ssh USER@kuma.hpc.epfl.ch 'mkdir -p project2/data/processed project2/logs && chmod 700 project2'
rsync -a --exclude __pycache__ scripts tests server manifests requirements.txt USER@kuma.hpc.epfl.ch:project2/
rsync -a data/processed/ USER@kuma.hpc.epfl.ch:project2/data/processed/
ssh USER@kuma.hpc.epfl.ch
cd ~/project2 && nohup bash -l server/kuma_setup.sh > logs/kuma_setup.log 2>&1 &
```

Every job goes through Slurm. The commands are the ones above, without
`CUDA_VISIBLE_DEVICES` (Slurm gives each job its own GPU):
```bash
bash server/kuma_run.sh NAME --time 3:00:00 python scripts/train_encoder.py ...
squeue -u $USER          # your jobs
tail -f logs/NAME.log    # the output of one job
scancel JOBID            # stop one job
```

Compare runs only within one machine: if a part A variant runs on Kuma, the
core w64 (seeds 42, 123, 456) is rerun on Kuma too.

More variants (IDEAS_AND_PLAN.md section 0.11, added 1 Dec; each with seeds 42,
123 and 456; the rules are written there). LoRA on every linear layer, up to 4
epochs (a 200-mention pilot first, to read the time per epoch):
```bash
bash server/kuma_run.sh lora_all_seed42 --time 2:00:00 python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --epochs 4 --save-adapter --seed 42
```
mmBERT with the place name masked in half of the training passages, and with a
lower learning rate:
```bash
bash server/kuma_run.sh mmbert_mask --time 0:45:00 bash -c "for seed in 42 123 456; do python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --mask-names 0.5 --seed \$seed || exit 1; done"
bash server/kuma_run.sh mmbert_lr2e-5 --time 0:45:00 bash -c "for seed in 42 123 456; do python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --lr 2e-5 --seed \$seed || exit 1; done"
```
The prompt search (item 6): GLM-5.3 rewrites Qwen3-8B's instruction on 400 + 400
HIPE train mentions (never dev), then the best instruction is scored once on
dev, zero-shot and with 16 similar demos. The RCP key file `~/.rcp_api_key` must
be on Kuma, readable only by you (`chmod 600`):
```bash
M="--model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218"; I=logs/prompt_search/GLM-5.3-Flash_Qwen3-8B_seed42/best_instruction.txt
bash server/kuma_run.sh prompt_search --time 4:00:00 bash -c "python scripts/prompt_search.py $M && for l in fr de; do python scripts/llm_classify.py $M --dev hipe_\${l}_dev --instructions-file $I && python scripts/llm_classify.py $M --dev hipe_\${l}_dev --train hipe_\${l}_train --shots 16 --shot-selection similar --instructions-file $I || exit 1; done"
```

LoRA with the English data (items 4a and 4b; 4b names each passage's
collection in a second instruction line):
```bash
for seed in 42 123 456; do bash server/kuma_run.sh lora_english_seed$seed --time 1:30:00 python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --train hipe_fr_train hipe_de_train relocar_train conll_train_clean --dev hipe_fr_dev hipe_de_dev --save-adapter --seed $seed; done
for seed in 42 123 456; do bash server/kuma_run.sh lora_english_coll_seed$seed --time 1:30:00 python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --train hipe_fr_train hipe_de_train relocar_train conll_train_clean --dev hipe_fr_dev hipe_de_dev --collection-line --save-adapter --seed $seed; done
```

Seed ensembles (post-processing, report only), on the Mac:
```bash
python scripts/analyze_runs.py ensemble RUN_seed42 RUN_seed123 RUN_seed456
```

Copy the results to the Mac:
```bash
rsync -av USER@kuma.hpc.epfl.ch:~/project2/results/ LOCAL/results/
```

## 11. The new test set built by Group 3 (16 Dec, after the freeze)

The three groups annotated place names in Impresso newspapers that are not in HIPE; Group 3
split them, and `impresso_test` is the test set shared by all groups (lab guide, section 4.2):
199 French (41 metonymic, 37 documents), 67 German (17, 13 documents) and 129 English (8, 28
documents) mentions. Final evaluation only: never training, examples or any choice. The files
stay out of GitHub (`data/`, and the per-mention predictions, are in `.gitignore`).

Convert the lab's "processed" folder (Mac, seconds):
```bash
python scripts/prepare_impresso.py --source data/new_annotations/raw/processed
```

**Systems, fixed on 16 Dec before any score on this set.** Same settings and seeds as on
the HIPE test; nothing is chosen on this set.
- Before the freeze: always literal, name only and context words + LR (French, German);
  mmBERT w64 (5 seeds, trained again); mmBERT with ReLocaR+CoNLL first (3 seeds, trained
  again from the saved first stage); LoRA Qwen3-8B and LoRA Qwen3-8B + ReLocaR+CoNLL (3 seeds
  each, saved adapters); GLM-5.3 full reasoning, narrow definition, 16 similar examples, and
  DeepSeek-V4.1, 16 similar examples (French, German).
- After the freeze (marked in the report): LoRA Qwen3-14B, Qwen3-14B + ReLocaR+CoNLL and
  Qwen3-14B on all layers (3 seeds each, saved adapters).
- Report per language: macro-F1, metonymic precision and recall with the class counts, and
  paired intervals against mmBERT. English only for the fine-tuned models (one model for all
  languages), as an extra: it has 8 metonymic mentions.

Copy the code and the new files (Mac):
```bash
rsync -a --exclude __pycache__ scripts tests server manifests requirements.txt USER@kuma.hpc.epfl.ch:project2/
rsync -a data/processed/impresso_*_test.jsonl USER@kuma.hpc.epfl.ch:project2/data/processed/
rsync -a --exclude __pycache__ scripts server USER@dhlabsrv1.epfl.ch:~/project2/
rsync -a data/processed/impresso_*_test.jsonl USER@dhlabsrv1.epfl.ch:~/project2/data/processed/
```

Kuma, four jobs (one GPU each). Qwen3-14B is cached in `/scratch/$USER/hf` (too big for
/home), so its job points there; the first try, without it, stopped at the start. mmBERT is trained again (no weights were saved), and also
labels the HIPE test again, to check that it matches the frozen runs:
```bash
bash server/kuma_run.sh impresso_mmbert --time 1:30:00 bash -c 'set -e; for seed in 42 123 456 789 2025; do python scripts/train_encoder.py --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --final-test hipe_fr_test hipe_de_test impresso_fr_test impresso_de_test impresso_en_test --seed $seed --run-name encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64_impresso_seed$seed; done'
bash server/kuma_run.sh impresso_mmbert_english --time 1:30:00 bash -c 'set -e; for seed in 42 123 456; do python scripts/train_encoder.py --init-from results/runs/encoder_mmBERT-base_relocar_train+conll_train_clean_lr5e-05_ep20_mean_w64_seed$seed --train hipe_fr_train hipe_de_train --dev hipe_fr_dev hipe_de_dev --final-test hipe_fr_test hipe_de_test impresso_fr_test impresso_de_test impresso_en_test --seed $seed --run-name encoder_mmBERT-base_hipe_fr_train+hipe_de_train_lr5e-05_ep20_mean_w64_init-relocar_train+conll_train_clean_impresso_seed$seed; done'
bash server/kuma_run.sh impresso_lora8b --time 3:00:00 bash -c 'set -e; for base in llm_Qwen3-8B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train_w64 llm_Qwen3-8B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train+relocar_train+conll_train_clean_w64; do for seed in 42 123 456; do python scripts/train_llm_lora.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --load-adapter results/runs/${base}_seed$seed --dev hipe_fr_dev hipe_de_dev --final-test impresso_fr_test impresso_de_test impresso_en_test --run-name ${base}_impresso_seed$seed; done; done'
bash server/kuma_run.sh impresso_lora14b --time 4:00:00 bash -c 'export HF_HUB_CACHE=/scratch/$USER/hf; set -e; for base in llm_Qwen3-14B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train_w64 llm_Qwen3-14B_lora_r16_lr0.0001_ep2_hipe_fr_train+hipe_de_train+relocar_train+conll_train_clean_w64; do for seed in 42 123 456; do python scripts/train_llm_lora.py --model Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --load-adapter results/runs/${base}_seed$seed --dev hipe_fr_dev hipe_de_dev --final-test impresso_fr_test impresso_de_test impresso_en_test --run-name ${base}_impresso_seed$seed; done; done; base=llm_Qwen3-14B_lora_r16_lr0.0001_ep4_hipe_fr_train+hipe_de_train_q+k+v+o+gate+up+down_w64; for seed in 42 123 456; do python scripts/train_llm_lora.py --model Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --load-adapter results/runs/${base}_seed$seed --dev hipe_fr_dev hipe_de_dev --final-test impresso_fr_test impresso_de_test impresso_en_test --run-name ${base}_impresso_seed$seed; done'
```

The lab server, the two API models (CPU only). Each run first gets a copy of its frozen run's
answer cache, so the dev answers are read back, not asked again; only the new mentions call
the API (check `new_api_calls` in the log):
```bash
for language in fr de; do for base in llm_GLM-5.3-Flash_hipe_${language}_dev_16shot_hipe_${language}_train_similar_defnarrow_retry8192_w64 llm_DeepSeek-V4.1-Flash-1017_hipe_${language}_dev_16shot_hipe_${language}_train_similar_retry8192_w64; do cp logs/api_cache/${base}_final_seed42.jsonl logs/api_cache/${base}_impresso_seed42.jsonl; done; done
bash server/run.sh impresso_api bash -c 'set -e; for language in fr de; do python scripts/llm_classify.py --backend api --model zai-org/GLM-5.3-Flash --dev hipe_${language}_dev --train hipe_${language}_train --shots 16 --shot-selection similar --definition narrow --retry-cut-off 8192 --final-test impresso_${language}_test --run-name llm_GLM-5.3-Flash_hipe_${language}_dev_16shot_hipe_${language}_train_similar_defnarrow_retry8192_w64_impresso_seed42; python scripts/llm_classify.py --backend api --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --dev hipe_${language}_dev --train hipe_${language}_train --shots 16 --shot-selection similar --retry-cut-off 8192 --final-test impresso_${language}_test --run-name llm_DeepSeek-V4.1-Flash-1017_hipe_${language}_dev_16shot_hipe_${language}_train_similar_retry8192_w64_impresso_seed42; done'
```

The baselines (Mac, seconds; a separate folder, so the frozen HIPE files stay as they are):
```bash
for language in fr de; do python scripts/baselines.py --hipe $language --final-test --extra-test impresso_${language}_test --output-dir results/impresso_test; done
```

Score (Mac, CPU, seconds), with the comparisons fixed before any score in
`results/analysis/impresso_pairs.json` (each system against mmBERT; English data inside each family):
```bash
python scripts/paired_tests.py --pairs results/analysis/impresso_pairs.json --sets impresso_fr_test impresso_de_test impresso_en_test --mean-sets impresso_fr_test impresso_de_test --output results/analysis/paired_tests_impresso.csv
```

Copy back only the new runs (Mac):
```bash
rsync -av "USER@kuma.hpc.epfl.ch:project2/results/runs/*_impresso_seed*" results/runs/
rsync -av "USER@dhlabsrv1.epfl.ch:~/project2/results/runs/*_impresso_seed*" results/runs/
```

## What each run writes

`results/runs/<run name>/`:
- `config.json`: every setting, versions, machine, and the md5 of each data file.
- `metrics.json`: scores per set, the dev score per epoch, training time,
  ms per mention, peak memory, the number of parameters, the representation
  and context. LLM runs also log prompt tokens, the demonstrations and
  `mean_label_mass`.
- `predictions_<set>.jsonl`: one line per mention, keyed by the mention ID,
  with `prob_metonymic` (and, for the LLM, both log-likelihoods).

English data inside each family (16 Dec, analysis after the freeze; CPU, seconds): each system
trained with ReLocaR and CoNLL against its own model without them, as listed in
`results/analysis/english_pairs.json`:

```bash
for split in test dev; do python scripts/paired_tests.py --pairs results/analysis/english_pairs.json --sets hipe_fr_$split hipe_de_$split --mean-sets hipe_fr_$split hipe_de_$split --output results/analysis/paired_tests_${split}_english.csv; done
```

No model weights are saved unless `--save-model` (mmBERT, 1.2 GB) or
`--save-adapter` (LoRA) is given. Saved weights are what `--init-from`,
`--predict-only` and `--load-adapter` read (step 8b). Do not commit data, prompts with newspaper
text, or annotation files to GitHub (the guide's data rules).
