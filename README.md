# Teaching a Small Language Model Your Language with LoRA

**Deep Learning Group Project, Milestones 1, 2 and 3** · Our language: **Hungarian**

| Name | Neptun Code |
|---|---|
| Zhang JinJing | M5UG9O |
| Márton Németh | FXHRHX |
| Hussein Mnati Madhi | GN0GC8 |

Small language models are much worse in languages like Hungarian than in English. In this project we
try to improve one with cheap fine-tuning (LoRA). We use two benchmarks that exist in many languages:

* **SIB-200**: sort a sentence into one of 7 topics (science, travel, politics, sports, health,
  entertainment, geography). 701 training, 99 validation and 204 test sentences.
* **Belebele**: reading comprehension. Read a short text and answer a question with A, B, C or D. 900 questions.


---

## Repository layout

```
README.md                      this report
requirements.txt               library versions we used
milestone1/
  SIB200_Milestone1_Final.ipynb       English XLM-R run (Google Colab, A100), with outputs
  sib200_milestone1_final.py          the English notebook as a .py file
  SIB200_Milestone1_Hungarian.ipynb   Hungarian XLM-R run (laptop GPU), same steps, with outputs
  results/                            our results and the authors' results, per seed
milestone2/
  Milestone2.ipynb                    the whole Milestone 2 experiment, with outputs
  Milestone2_helper.py                helper code used by the notebook (data, prompts, training, evaluation)
  results/
    runs.csv                          every run we did, with its settings and results
    tables.md                         all result tables
    plots/                            the figures below
milestone3/
  Milestone3.ipynb                    the whole Milestone 3 experiment (Google Colab, T4), with outputs
  Milestone3_helper.py                helper code: Wikipedia text, overlap check, CPT, perplexity
  results/
    runs.csv                          every run, with its settings and results
    tables.md                         all result tables
    overlap/                          overlap checks (Wikipedia vs benchmarks, SIB-200 vs Belebele)
    plots/                            the figures in the Milestone 3 section
```

---

## Milestone 1: Reproducing the XLM-R baseline

**Goal.** Reproduce the SIB-200 topic classification results of XLM-R base for English and for Hungarian:
train the model 5 times (seeds 1–5) on 701 training sentences, test on 204, and compare the average accuracy
with the authors' results (English 90.0%, Hungarian 86.0%).

**Data.** We download the authors' SIB-200 repository and load the train / validation / test files from
`data/annotated/eng_Latn` and `data/annotated/hun_Latn`. We check the dataset sizes and a few examples, and
use the original training code to tokenize the text for XLM-R base.

**Settings.** The exact XLM-R base command is not in the authors' repository, so we use the settings of their
`glot.sh` script (the Glot500 script mentioned in the assignment): 20 epochs, batch size 16 with gradient
accumulation 2 (effective batch 32), maximum sequence length 164, learning rate 1e-5, BF16 mixed precision.
English was trained on a Colab A100 (`SIB200_Milestone1_Final.ipynb`). Hungarian was trained with exactly the
same notebook steps and settings on an RTX 3060 laptop GPU, 6 GB (`SIB200_Milestone1_Hungarian.ipynb`).

**Compatibility fixes.** Four changes make the original code work with newer libraries:

1. Import `AdamW` from PyTorch instead of Transformers.
2. Replace `tokenizer.encode_plus()` with a direct tokenizer call.
3. Replace `pad_to_max_length=True` with `padding="max_length"`.
4. Use `torch.load(..., weights_only=False)` for the cached features.

**Training and evaluation.** Each run trains on the training set and is evaluated on the test set, and saves
its model, training log and results. The validation set is not used: the original script only checks it after
500 training steps, and our training has 440 (the authors' runs behave the same).

**Results** (test accuracy; the authors' per-seed numbers are from `outputs.zip` in their repository):

| Seed | English (ours) | English (authors) | Hungarian (ours) | Hungarian (authors) |
|---|---:|---:|---:|---:|
| 1 | 89.71% | 90.20% | 86.76% | 84.31% |
| 2 | 88.24% | 89.22% | 85.78% | 86.76% |
| 3 | 89.71% | 90.69% | 86.76% | 85.78% |
| 4 | 90.69% | 90.69% | 84.80% | 86.27% |
| 5 | 91.18% | 89.22% | 87.25% | 86.76% |
| **Average** | **89.90%** | **90.00%** | **86.27%** | **85.98%** |

Our English average is 0.10 percentage points below the authors' and our Hungarian average is 0.29 above.
Both differences are smaller than the differences between seeds, so we reproduced the baseline closely.

---

## Milestone 2: Improving Qwen3-1.7B with LoRA

### What we did

1. **Tested the model without training** (zero-shot).
2. **Fine-tuned it with LoRA** on the 701 Hungarian training sentences. LoRA trains a small add-on
   (about 1% of the model's size) instead of the whole model. We used the 4-bit version of the model
   (QLoRA), which needs much less memory. Our code is based on Unsloth's free Qwen3 Colab notebook.
3. **Tried 12 different LoRA settings** (one change at a time) and recorded GPU memory and training time.
   We picked the best setting using the validation set only, then trained it 3 times (seeds 1–3).

To evaluate, we check which of the possible answers (the 7 topics, or A/B/C/D) the model finds most likely.
This way the model always gives a valid answer, even before training. Everything ran on one laptop GPU
(RTX 3060, 6 GB).

### Why we expected these changes to help

| Change | Why we expected it to help |
|---|---|
| LoRA fine-tuning | The model already knows some Hungarian; it mostly needs to learn the task and the 7 labels. |
| 4-bit model (QLoRA) | Should use much less memory with little loss in accuracy. |
| Higher LoRA rank (bigger add-on) | More capacity, but with only 701 sentences the gain might be small. |
| Learning rate and number of epochs | Too little training underfits, too much overfits. |

### Results

Metric: **accuracy** = the percentage of test questions answered correctly. Hungarian SIB-200 test
set (204 sentences) unless noted.

| Method | Hungarian SIB-200 | English SIB-200 | Hungarian Belebele | GPU memory | Training time |
|---|---|---|---|---|---|
| XLM-R base, full fine-tuning (Milestone 1) | 86.3% | 89.9% | – | – | – |
| Qwen3-1.7B, no training | 48.0% | 50.5% | 37.5% | – | – |
| **Qwen3-1.7B + LoRA (best setting, 3 runs)** | **87.8%** | **91.2%** | **52.2%** | 3.0 GB | 2.2 min |

The LoRA model was trained only on Hungarian topic classification, yet it also improved on English and on
Belebele. (For Belebele we use a fixed set of 299 of its 900 questions for every method.)

![All LoRA settings](milestone2/results/plots/sweep_all.png)

### Comparing LoRA settings

The default setting was rank 16, 4-bit, learning rate 2e-4, 2 epochs. Each row changes one thing.

| Setting | Validation | Test | GPU memory | Training time |
|---|---|---|---|---|
| Default | 78.8% | 86.8% | 2.96 GB | 2.3 min |
| Rank 4 (smaller add-on) | 77.8% | 84.3% | 2.83 GB | 3.4 min* |
| Rank 8 | 81.8% | 85.3% | 2.88 GB | 2.6 min |
| Rank 32 | 79.8% | 87.3% | 3.12 GB | 2.5 min |
| Rank 64 (bigger add-on) | 83.8% | 87.3% | 3.47 GB | 2.6 min |
| Alpha 32 (stronger LoRA update) | 79.8% | 85.8% | 2.96 GB | 2.4 min |
| Only attention layers | 82.8% | 84.3% | 2.85 GB | 2.5 min |
| 16-bit instead of 4-bit | 82.8% | 87.8% | **4.85 GB** | 2.1 min |
| Learning rate 1e-4 | 81.8% | 84.3% | 2.96 GB | 2.2 min |
| **Learning rate 5e-4 (chosen)** | **85.9%** | 87.8% | 2.96 GB | 2.2 min |
| 1 epoch | 82.8% | 81.4% | 2.96 GB | 1.2 min |
| 3 epochs | 81.8% | 88.2% | 2.96 GB | 3.2 min |

\* The rank 4 run was probably slowed down by other programs on the laptop

---

## Discussion

### What worked

* **LoRA works very well.** Accuracy went from 48% to 87.8%, better than fully training XLM-R (86.3%),
  while training only 1% of the model for about 2 minutes.
* **4-bit (QLoRA) saves a lot of memory for free.** It needs 3.0 GB instead of 4.9 GB (39% less) with
  the same accuracy.
* **A small add-on is enough.** Rank 4 to rank 64 changes the test accuracy by only about 3%.
* **It helps in English too.** Trained only on Hungarian, the model also reached 91.2% in English.

### What did not work

* **Too little training was worse**: 1 epoch or a lower learning rate lost 3–6%.
* **Some settings were slightly worse than the default**: a stronger LoRA update (alpha 32) and training
  only the attention layers.
* **16-bit was not more accurate** than 4-bit, it just used more memory.
* **Reading comprehension improved less.** Belebele went from 37.5% to 52.2%, much less than topic
  classification, because we never trained on reading comprehension.
* **The untrained model ignores the answer format.** It writes full sentences ("The topic is
  science/technology") instead of just the label, which is why we evaluate by checking the most likely answer.

### Limitations

* **Small test sets.** With 204 test sentences, one sentence is 0.5%. Differences of 1–2% between settings
  can be luck, especially since each setting was trained only once.
* **The validation set is even smaller** (99 sentences), so it does not always pick the setting that is
  best on the test set (3 epochs got the best test score, 88.2%).
* **One model only.** Other models might behave differently.

---

## Milestone 3: Continued pretraining, related languages and English

In Milestone 3 we asked three questions:

1. Does extra pretraining on raw Hungarian text help?
2. Does training on Hungarian also help Finnish and Estonian (both in the same language family as Hungarian)?
3. How much English ability does the model lose?

Everything else stays as in Milestone 2: 4-bit Qwen3-1.7B, the same prompts and scoring, the best LoRA
setting (rank 16, learning rate 5e-4, 2 epochs) and the same 299 Belebele questions. Every LoRA setup was
trained with seeds 1–3. All Milestone 3 runs were done on a free Google Colab T4 GPU
(`milestone3/Milestone3.ipynb`, helper code in `milestone3/Milestone3_helper.py`).

### What we did

| Run | What it is |
|---|---|
| No training | the model as it is |
| LoRA on Hungarian | the Milestone 2 setting, trained again so we can test it on the new languages |
| LoRA on English | the same training on English SIB-200, to compare with Hungarian in Q2 |
| CPT only | LoRA trained on 3M tokens of Hungarian Wikipedia (the model learns to predict the next word) |
| CPT + LoRA on Hungarian | the CPT add-on, then trained further on Hungarian SIB-200 |
| LoRA on Finnish / Estonian | training directly in the language, the upper limit for Q2 |

* **Continued pretraining (CPT)** follows Unsloth's CPT notebook: 546 Hungarian Wikipedia articles
  (3.0M tokens), blocks of 1024 tokens, 1 epoch, learning rate 1e-4. It took 29 minutes. To fit our GPU we
  did not train the embedding layers, which Unsloth's notebook does.
* Every model was tested on SIB-200 and Belebele in Hungarian, English, Finnish and Estonian, and we
  measured **perplexity** (how well the model predicts normal text; lower is better) on separate Wikipedia
  articles in the same four languages.

### Checking for overlap

SIB-200 and Belebele are both built from FLORES-200 sentences, so we checked two things:

* **Wikipedia text vs. the benchmarks.** We looked for any 8-word sequence shared between a Wikipedia
  article and any SIB-200 sentence or Belebele passage, question or answer. None of the 546 articles
  had one, so nothing had to be removed.
* **SIB-200 training sentences inside Belebele passages.** This is a real overlap: **196 of our 299**
  Belebele questions (587 of all 900) have at least one SIB-200 training sentence in their passage, and
  all our LoRA models were trained on those sentences. So we also report Belebele on the 103 "clean"
  questions. The trained models do *not* score lower on the clean questions (Hungarian LoRA: 55.0% clean
  vs 52.3% on all 299), so the overlap did not inflate our Belebele results.

### Q1: Does continued pretraining help?

| Method | SIB-200 hun test | Belebele hun (299) | Belebele hun clean | Perplexity hun |
|---|---|---|---|---|
| No training | 48.5% | 37.1% | 32.0% | 10.6 |
| LoRA on Hungarian | **87.3 ± 0.5%** | **52.3 ± 2.7%** | 55.0 ± 3.1% | 9.8 |
| CPT only | 32.8% | 27.4% | 23.3% | **7.3** |
| CPT + LoRA on Hungarian | 86.6 ± 1.2% | 50.2 ± 1.2% | 54.0 ± 1.1% | 9.0 |

**No, not on our benchmarks.** CPT did what it should for language modelling: Hungarian perplexity fell
from 10.6 to 7.3. But after the same LoRA training, the model with CPT was not better: 86.6% vs 87.3% on
SIB-200 (per seed: −1.5, +0.5 and −1.0 points), and 50.2% vs 52.3% on Belebele. These differences are
about the size of the differences between seeds. On its own, CPT even made the model worse at the tasks
(SIB-200 fell from 48.5% to 32.8%): training on plain text made it stop behaving like a chat model that
answers instructions. The LoRA run on Hungarian also reproduced Milestone 2 (87.3% vs 87.8%).

![CPT](milestone3/results/plots/q1_cpt.png)

### Q2: Does Hungarian help Finnish and Estonian?

SIB-200 test accuracy, by training language (rows) and test language (columns):

![Transfer between languages](milestone3/results/plots/q2_transfer_matrix.png)

| LoRA trained on | SIB-200 fin | SIB-200 est | Belebele fin | Belebele est |
|---|---|---|---|---|
| (no training) | 49.5% | 49.5% | 39.5% | 29.8% |
| English | 83.8 ± 1.3% | 79.6 ± 0.7% | 54.3 ± 1.0% | 47.3 ± 0.5% |
| Hungarian | 84.1 ± 0.6% | 82.4 ± 0.8% | 51.6 ± 2.8% | 46.8 ± 1.5% |
| Hungarian, with CPT | **86.3 ± 1.3%** | 84.6 ± 2.5% | 51.1 ± 0.2% | 41.7 ± 3.4% |
| Finnish / Estonian (upper limit) | 85.9 ± 1.7% | **85.8 ± 1.0%** | 52.7 ± 2.4% | 44.4 ± 1.5% |

* **Most of the gain comes from learning the task, not from the language.** Training on any of the four
  languages takes Finnish and Estonian from about 50% to 80–86%. Even Hungarian itself gets 88.9% from the
  English-trained model, more than from the Hungarian one (87.3%).
* **Hungarian helps Estonian a bit more than English does**: 82.4% vs 79.6%, better in all three seeds
  (+2.5, +4.4, +1.5 points). For Finnish there is no difference (84.1% vs 83.8%).
* **Hungarian training gets close to training in the language itself**: 1.8 points below on Finnish and
  3.4 points below on Estonian.
* **With CPT, Hungarian training transfers best**: 86.3% on Finnish (as good as training on Finnish) and
  84.6% on Estonian.
* **Belebele shows no language effect.** All trained models reach 51–54% on Finnish and 42–47% on
  Estonian; even training directly in Finnish or Estonian is not better than training in English.

### Q3: How much English does the model lose?

| Method | SIB-200 eng | Belebele eng (299) | Perplexity eng |
|---|---|---|---|
| No training | 50.0% | 57.9% | 14.2 |
| LoRA on English | 91.8 ± 1.2% | 76.6 ± 0.6% | 12.3 |
| LoRA on Hungarian | 90.2 ± 1.5% | **77.1 ± 1.1%** | 12.3 |
| CPT only | 45.1% | 67.9% | 10.1 |
| CPT + LoRA on Hungarian | 91.2 ± 1.0% | 73.9 ± 0.9% | 10.6 |

**We found no loss in English.** Training on Hungarian made English *better* on every measure:
English SIB-200 went from 50.0% to 90.2% (almost the same as training on English, 91.8%), and English
Belebele from 57.9% to 77.1%. The only small cost is from CPT: with CPT, English Belebele is 3.2 points
lower than without it (73.9% vs 77.1%).

Perplexity is not a clean measure of English ability here. It went down in *all four* languages after
any training, and after CPT by about the same amount in every language (−29% English, −32% Hungarian,
−32% Finnish, −37% Estonian). Our perplexity text is Wikipedia, like the CPT text, so the model mostly got
used to Wikipedia-style text in general, not to Hungarian in particular.

![Perplexity](milestone3/results/plots/q3_perplexity.png)

### What we learned

* **Continued pretraining did not help.** 3M tokens of Hungarian Wikipedia made the model better at predicting
  Hungarian text, but not better at topic classification or reading comprehension after fine-tuning.
* **The model mostly learns the task, not the language.** With 701 training sentences, the training language
  matters little: English training is about as good as Hungarian training even on Hungarian.
* **Related languages help a little.** Hungarian transfers to Estonian better than English does (+2.8 points),
  but not to Finnish.
* **No English was lost.** Hungarian training improved English, and only CPT cost about 3 points on English Belebele.
* **Two thirds of the Belebele questions overlap with SIB-200 training sentences.** It did not change our
  conclusions, but anyone training on SIB-200 and testing on Belebele should check this.

### Limitations

* Small test sets (204 SIB-200 sentences, 299 Belebele questions, 103 clean ones) and only 3 seeds.
  Differences of 1–2 points can be random.
* CPT was run once, with one amount of text (3M tokens, much less than real pretraining) and without
  training the embedding layers.
* Perplexity was measured on Wikipedia text, the same kind of text as the CPT data.
* The GPU memory numbers are not comparable with Milestone 2: on the Colab T4 with a newer Unsloth version
  a LoRA run used 6.4–8.1 GB, compared with 3.0 GB on the laptop GPU. Training time was about 2 minutes per
  LoRA run in both cases.

---

## How to reproduce

**Local (what we used):** a CUDA GPU with at least 6 GB and Python 3.11.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv --torch-backend=cu128 torch==2.11.0 torchvision==0.26.0
uv pip install --python .venv -r requirements.txt
```

1. **Milestone 1**
   * *English:* open `milestone1/SIB200_Milestone1_Final.ipynb` in Google Colab, choose an A100 (or another
     BF16-capable GPU) and click **Runtime → Run all**. It installs the libraries, downloads SIB-200, applies
     the fixes, trains the five models and shows the results. (The `.py` file next to it is an export of the
     notebook and was not tested on its own.)
   * *Hungarian:* run `milestone1/SIB200_Milestone1_Hungarian.ipynb` from top to bottom on a local GPU (about
     35 minutes on a 6 GB laptop GPU). It is the same notebook adapted for Hungarian and local paths; it uses
     the SIB-200 repository in `external/` and the libraries from `requirements.txt`.
2. **Milestone 2:** run `milestone2/Milestone2.ipynb` from top to bottom (about 2.5 hours from scratch).
   Each run is saved to `results/runs.csv`. Runs that are already there are not repeated, so the notebook
   can be restarted if it stops. The saved outputs were produced this way, so each run shows when it was
   originally trained.

3. **Milestone 3:** open `milestone3/Milestone3.ipynb` in Google Colab with a T4 GPU and click
   **Runtime → Run all** (about 3 hours). It downloads Hungarian Wikipedia, checks the overlap, and runs all
   17 experiments. Like Milestone 2, runs already in `results/runs.csv` are not repeated.

**Google Colab:** open `milestone2/Milestone2.ipynb` with a GPU runtime and click *Run all*. The first cell
downloads this repository and installs Unsloth.

## References

* [SIB-200](https://github.com/dadelani/sib-200) ([paper](https://arxiv.org/abs/2309.07445)) and [Belebele](https://huggingface.co/datasets/facebook/belebele)
* [Unsloth](https://github.com/unslothai/unsloth) (we started from its free Qwen3 Colab notebook)
* [Wikipedia dump](https://huggingface.co/datasets/wikimedia/wikipedia) (Hungarian, English, Finnish and Estonian, version 20231101)
* [LoRA](https://arxiv.org/abs/2106.09685) and [QLoRA](https://arxiv.org/abs/2305.14314)
