# Milestone 3 section for the main README (draft)

> Paste this into the main `README.md` after the Milestone 2 section once the notebook has run.
> Every `XX` comes from `milestone3/results/tables.md`. Also add `milestone3/` to the repository
> layout at the top of the README.

---

## Milestone 3: Continued pretraining, related languages and English

We kept everything from Milestone 2 the same (4-bit Qwen3-1.7B, the same prompts and scoring, the best
LoRA setting: rank 16, learning rate 5e-4, 2 epochs, and the same 299 Belebele questions) and asked three questions:

1. Does extra pretraining on raw Hungarian text help?
2. Does training on Hungarian also help Finnish and Estonian (the same language family)?
3. How much English ability does the model lose?

The whole experiment is in `milestone3/Milestone3.ipynb`, with helper code in `milestone3/Milestone3_helper.py`.

### What we did

* **Continued pretraining (CPT).** We trained a LoRA add-on on about 3 million tokens of Hungarian Wikipedia
  (the model learns to predict every next word), then continued training the same add-on on the Hungarian
  SIB-200 sentences, exactly as in Milestone 2. This follows Unsloth's continued pretraining notebook, except
  that we do not train the embedding layers (they would not fit in 6 GB, and Qwen's vocabulary already covers Hungarian).
* **Related languages.** We tested every model on Finnish and Estonian SIB-200 and Belebele. To check whether
  Hungarian helps *because it is related*, we also trained the same LoRA on English SIB-200 and compared the two.
  Training directly on Finnish / Estonian gives the upper limit.
* **English.** We measured English SIB-200, English Belebele, and English perplexity (how well the model predicts
  normal English Wikipedia text; lower is better).
* Every LoRA setup was trained with seeds 1–3. CPT was done once.

### Checking for overlap

SIB-200 and Belebele are both built from FLORES-200 sentences, so we checked two things:

* **Wikipedia text vs. the benchmarks.** We removed every Wikipedia article that shares an 8-word sequence with any
  SIB-200 sentence or any Belebele passage, question or answer. XX of XX articles were removed.
* **SIB-200 training sentences inside Belebele passages.** Milestone 2 trained on SIB-200 sentences, and some of them
  are part of Belebele passages. XX of the 299 held-out Belebele questions have such a sentence in their passage.
  We report Belebele on all 299 questions and on the XX "clean" ones.

### Results

**Q1: Continued pretraining** (Hungarian)

| Method | SIB-200 hun test | Belebele hun (299) | Belebele hun clean | Perplexity hun |
|---|---|---|---|---|
| No training | XX | XX | XX | XX |
| LoRA (Milestone 2 setting) | XX | XX | XX | XX |
| CPT only | XX | XX | XX | XX |
| CPT + LoRA | XX | XX | XX | XX |

CPT took XX minutes and XX GB of GPU memory.

**Q2: Finnish and Estonian**

| LoRA trained on | SIB-200 fin | SIB-200 est | Belebele fin | Belebele est |
|---|---|---|---|---|
| (no training) | XX | XX | XX | XX |
| English | XX | XX | XX | XX |
| Hungarian | XX | XX | XX | XX |
| Hungarian, with CPT | XX | XX | XX | XX |
| Finnish / Estonian (upper limit) | XX | XX | XX | XX |

![Transfer between languages](milestone3/results/plots/q2_transfer_matrix.png)

**Q3: English**

| Method | SIB-200 eng | Belebele eng (299) | Perplexity eng |
|---|---|---|---|
| No training | XX | XX | XX |
| LoRA on Hungarian | XX | XX | XX |
| CPT only | XX | XX | XX |
| CPT + LoRA on Hungarian | XX | XX | XX |

![Perplexity change](milestone3/results/plots/q3_perplexity.png)

### Discussion

*(Write after the results. Points to cover: is the CPT difference larger than the differences between seeds;
does Hungarian beat English on Finnish/Estonian; does English get worse anywhere; did the clean Belebele
questions change the picture.)*

### Limitations

* Small test sets (204 SIB-200 sentences, 299 Belebele questions) and only 3 seeds.
* CPT was run once, with one amount of text (3M tokens) and without training the embedding layers.
* Perplexity is measured on Wikipedia text, which is close to the CPT text in style.
