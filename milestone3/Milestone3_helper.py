"""Helper code for Milestone 3: Qwen3-1.7B, three questions.

  Q1  Does extra pretraining on raw Hungarian text (continued pretraining, CPT) help?
  Q2  Does training on Hungarian also help the related languages Finnish and Estonian?
  Q3  How much English ability does the model lose?

We reuse the Milestone 2 helper for everything that already exists there (prompts, answer scoring,
LoRA setup, the fixed Belebele split), so the numbers here can be compared directly with Milestone 2.
New in this file:

* raw text            Hungarian Wikipedia for CPT, and held-out Wikipedia text in hu / en / fi / et
                      to measure perplexity
* overlap check       SIB-200 and Belebele are both built from FLORES-200 sentences, so we
                      (a) remove CPT documents that share text with either benchmark, and
                      (b) find Belebele passages that contain SIB-200 training sentences
* CPT stage           LoRA training on raw text (the model learns to predict every token)
* perplexity          how well a model predicts normal text in a language (lower is better)

Like in Milestone 2, every experiment runs in its own process:

    python Milestone3_helper.py --config '{"run_id": "...", ...}'
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "milestone2"))
import Milestone2_helper as m2  # noqa: E402

# Milestone 3 keeps its own results. We point the Milestone 2 functions (log_run, load_runs, evaluate,
# ...) to these folders. The Belebele split file is NOT changed: we use the same 299 held-out
# questions as Milestone 2.
RESULTS_DIR = HERE / "results"
m2.RESULTS_DIR = RESULTS_DIR
m2.PRED_DIR = RESULTS_DIR / "predictions"
m2.LOG_DIR = RESULTS_DIR / "logs"
m2.RUNS_CSV = RESULTS_DIR / "runs.csv"
OVERLAP_DIR = RESULTS_DIR / "overlap"
DATA_DIR = HERE / "data"            # raw text (not in git, rebuilt by prepare_raw_text)
ADAPTER_DIR = HERE / "adapters"     # saved CPT adapter (not in git)

LANGS = {"hun": "hun_Latn", "eng": "eng_Latn", "fin": "fin_Latn", "est": "est_Latn"}
WIKI_CODE = {"hun_Latn": "hu", "eng_Latn": "en", "fin_Latn": "fi", "est_Latn": "et"}
WIKI_VERSION = "20231101"

# What every Milestone 3 run is evaluated on
EVALS = ([["sib", l, "test"] for l in LANGS.values()]
         + [["belebele", l, "heldout"] for l in LANGS.values()])
PPL_LANGS = list(LANGS.values())

# The best LoRA setting from Milestone 2 (chosen there on the validation set)
BEST_LORA = dict(r=16, lora_alpha=16, target="all", lr=5e-4, epochs=2, batch_size=8, grad_accum=2,
                 max_seq_length=512)


# ---------------------------------------------------------------------------------------------
# Text normalisation for the overlap check
# ---------------------------------------------------------------------------------------------
def words(text: str) -> list[str]:
    """Lower-case words without punctuation, so small formatting differences do not hide an overlap."""
    return re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).lower())


def ngrams(text: str, n: int) -> set[str]:
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def flores_texts(lang: str) -> list[str]:
    """All benchmark text in one language that comes from FLORES-200: every SIB-200 sentence
    (train, dev and test) and every Belebele passage, question and answer option."""
    texts = []
    for split in ["train", "dev", "test"]:
        texts += m2.load_sib(lang, split)["text"].tolist()
    b = m2.load_belebele(lang)
    texts += b["flores_passage"].drop_duplicates().tolist()
    for col in ["question", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"]:
        texts += b[col].tolist()
    return texts


# ---------------------------------------------------------------------------------------------
# Overlap between SIB-200 training sentences and Belebele passages
# ---------------------------------------------------------------------------------------------
def sib_train_in_belebele(lang: str) -> pd.DataFrame:
    """For every Belebele question: how many SIB-200 training sentences appear inside its passage.

    Belebele passages are made of FLORES sentences, and so are the SIB-200 sentences. If a passage
    contains a sentence we trained on, the model has already seen part of that test passage.
    Saved to results/overlap/sib_train_in_belebele_<lang>.csv."""
    out_file = OVERLAP_DIR / f"sib_train_in_belebele_{lang}.csv"
    if out_file.exists():
        return pd.read_csv(out_file)
    train = [" " + " ".join(words(t)) + " " for t in m2.load_sib(lang, "train")["text"]]
    b = m2.load_belebele(lang)
    heldout = set(m2.belebele_split()["heldout_links"])
    counts = {}
    for link, passage in b.drop_duplicates("link")[["link", "flores_passage"]].itertuples(index=False):
        p = " " + " ".join(words(passage)) + " "
        counts[link] = sum(s in p for s in train)
    df = pd.DataFrame({"qid": b["qid"], "link": b["link"], "heldout": b["link"].isin(heldout),
                       "n_sib_train_sentences": b["link"].map(counts)})
    OVERLAP_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    return df


def clean_qids(lang: str) -> set[str]:
    """Belebele questions whose passage contains no SIB-200 training sentence."""
    df = sib_train_in_belebele(lang)
    return set(df.loc[df["n_sib_train_sentences"] == 0, "qid"])


# ---------------------------------------------------------------------------------------------
# Raw text: Hungarian Wikipedia for CPT, held-out Wikipedia text for perplexity
# ---------------------------------------------------------------------------------------------
def stream_wikipedia(lang: str):
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", f"{WIKI_VERSION}.{WIKI_CODE[lang]}", split="train", streaming=True)
    for row in ds:
        yield row["title"], row["text"].strip()


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prepare_raw_text(tokenizer_name: str = "unsloth/Qwen3-1.7B", cpt_tokens: int = 3_000_000,
                     ppl_tokens: int = 50_000, ppl_doc_tokens: int = 1024, min_chars: int = 1000,
                     n: int = 8) -> dict:
    """Build the raw-text files (skipped if they already exist):

    data/ppl_<lang>.jsonl   perplexity text: Wikipedia articles, about `ppl_tokens` tokens per language
                            (each article counts with at most `ppl_doc_tokens` tokens)
    data/cpt_hun_Latn.jsonl CPT text: about `cpt_tokens` tokens of Hungarian Wikipedia. These articles
                            come after the perplexity articles, so the two never share an article.
                            Every article that shares an `n`-word sequence with SIB-200 or Belebele
                            (any split) is removed.

    The report (counts and the removed articles) is saved to results/overlap/cpt_overlap_report.json."""
    from transformers import AutoTokenizer
    report_file = OVERLAP_DIR / "cpt_overlap_report.json"
    cpt_file = DATA_DIR / "cpt_hun_Latn.jsonl"
    if report_file.exists() and cpt_file.exists() and all((DATA_DIR / f"ppl_{l}.jsonl").exists() for l in PPL_LANGS):
        return json.loads(report_file.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    n_tok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
    report = {"wikipedia_version": WIKI_VERSION, "ngram_words": n, "min_chars": min_chars, "ppl": {}}

    for lang in PPL_LANGS:
        stream = stream_wikipedia(lang)
        ppl_docs, total = [], 0
        for title, text in stream:
            if len(text) < min_chars:
                continue
            ppl_docs.append({"title": title, "text": text})
            total += min(n_tok(text), ppl_doc_tokens)
            if total >= ppl_tokens:
                break
        _write_jsonl(DATA_DIR / f"ppl_{lang}.jsonl", ppl_docs)
        report["ppl"][lang] = {"articles": len(ppl_docs), "tokens": total}
        print(f"perplexity text {lang}: {len(ppl_docs)} articles, {total} tokens", flush=True)

        if lang != "hun_Latn":
            continue
        # CPT text: continue the same Hungarian stream, so these articles are new
        bench = set()
        for t in flores_texts(lang):
            bench |= ngrams(t, n)
        kept, removed, total, checked = [], [], 0, 0
        for title, text in stream:
            if len(text) < min_chars:
                continue
            checked += 1
            hits = ngrams(text, n) & bench
            if hits:
                removed.append({"title": title, "example_match": sorted(hits)[0], "n_matches": len(hits)})
                continue
            kept.append({"title": title, "text": text})
            total += n_tok(text)
            if checked % 500 == 0:
                print(f"  CPT text: {checked} articles checked, {total:,} tokens kept", flush=True)
            if total >= cpt_tokens:
                break
        _write_jsonl(cpt_file, kept)
        report["cpt"] = {"articles_checked": checked, "articles_removed": len(removed),
                         "articles_kept": len(kept), "tokens_kept": total, "removed": removed}
        print(f"CPT text: kept {len(kept)} articles ({total:,} tokens), removed {len(removed)} "
              f"of {checked} for overlap with SIB-200/Belebele", flush=True)

    OVERLAP_DIR.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------------------------
def doc_separator_id(tokenizer) -> int:
    """Qwen uses <|endoftext|> between documents; fall back to the end-of-sequence token."""
    tid = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if isinstance(tid, int) and tid != tokenizer.unk_token_id:
        return tid
    return tokenizer.eos_token_id


def cpt_blocks(tokenizer, n_tokens: int, seq_len: int) -> list[list[int]]:
    """Join the CPT articles into one long token stream (separator between articles) and cut it into
    blocks of `seq_len` tokens. The last incomplete block is dropped."""
    sep = doc_separator_id(tokenizer)
    ids: list[int] = []
    for d in read_jsonl(DATA_DIR / "cpt_hun_Latn.jsonl"):
        ids += m2._encode(tokenizer, d["text"]) + [sep]
        if len(ids) >= n_tokens:
            break
    ids = ids[:n_tokens]
    return [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]


# ---------------------------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------------------------
def perplexity(model, tokenizer, lang: str, max_len: int = 1024, chunk: int = 256) -> tuple[float, int]:
    """Perplexity on the held-out Wikipedia articles of `lang` (first `max_len` tokens of each article).
    Returns (perplexity, number of predicted tokens). Lower = the model predicts the text better."""
    import torch
    device = next(model.parameters()).device
    base = model.get_base_model() if hasattr(model, "get_base_model") else model  # LoRA stays active
    inner, head = base.model, base.get_output_embeddings()
    model.eval()
    nll, count = 0.0, 0
    with torch.no_grad():
        for d in read_jsonl(DATA_DIR / f"ppl_{lang}.jsonl"):
            ids = m2._encode(tokenizer, d["text"])[:max_len]
            if len(ids) < 32:
                continue
            x = torch.tensor([ids], device=device)
            hidden = inner(input_ids=x).last_hidden_state[0]
            # The LM head is applied in small pieces: logits for 1024 positions x 150k words are too big.
            for s in range(0, len(ids) - 1, chunk):
                e = min(s + chunk, len(ids) - 1)
                logp = torch.log_softmax(head(hidden[s:e]).float(), dim=-1)
                target = x[0, s + 1:e + 1]
                nll -= logp.gather(1, target[:, None]).sum().item()
            count += len(ids) - 1
    return math.exp(nll / count), count


# ---------------------------------------------------------------------------------------------
# Adapter save / load (CPT adapter is reused by the CPT + SIB runs)
# ---------------------------------------------------------------------------------------------
def load_adapter_weights(model, adapter_dir: Path, cfg: dict):
    """Copy saved LoRA weights into a model that already has a LoRA add-on with the same settings."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    saved = json.loads((adapter_dir / "adapter_config.json").read_text())
    for key, ours in [("r", cfg["r"]), ("lora_alpha", cfg["lora_alpha"])]:
        if saved[key] != ours:
            raise ValueError(f"CPT adapter has {key}={saved[key]}, this run uses {ours}")
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, weights)
    if getattr(res, "unexpected_keys", None):
        raise ValueError(f"{len(res.unexpected_keys)} adapter weights did not match, e.g. {res.unexpected_keys[:3]}")
    print(f"  loaded {len(weights)} LoRA tensors from {adapter_dir.name}", flush=True)


# ---------------------------------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------------------------------
CFG_KEYS = ["run_id", "group", "model", "load_in_4bit", "train_data", "init_adapter", "seed", "r",
            "lora_alpha", "target", "lr", "epochs", "batch_size", "grad_accum", "max_seq_length",
            "cpt_tokens", "notes"]


def _cfg_row(cfg: dict) -> dict:
    row = {k: cfg.get(k) for k in CFG_KEYS}
    row["target_modules"] = row.pop("target")
    row["gpu"] = m2.gpu_name()
    return row


def _train(model, tok, dataset, cfg: dict, collator) -> dict:
    """Train with the same Trainer settings as Milestone 2 (AdamW 8-bit, linear schedule, 5% warm-up)."""
    import torch
    from transformers import Trainer, TrainingArguments
    total_steps = math.ceil(len(dataset) / (cfg["batch_size"] * cfg["grad_accum"])) * cfg["epochs"]
    args = TrainingArguments(
        output_dir=str(ADAPTER_DIR / "_trainer" / cfg["run_id"]), per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], num_train_epochs=cfg["epochs"],
        learning_rate=cfg["lr"], warmup_steps=max(1, round(0.05 * total_steps)),
        lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_8bit", logging_steps=5,
        save_strategy="no", report_to="none", seed=cfg["seed"],
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        dataloader_num_workers=0, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collator)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    res = trainer.train()
    torch.cuda.synchronize()
    m2.LOG_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trainer.state.log_history).to_csv(m2.LOG_DIR / f"{cfg['run_id']}_trainlog.csv", index=False)
    return {"train_time_s": round(time.time() - t0, 1), "train_steps": res.global_step,
            "train_loss": round(res.training_loss, 4),
            "peak_mem_train_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "peak_mem_alloc_train_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}


def run_experiment(cfg: dict) -> dict:
    """cfg keys:
      run_id, group, model, load_in_4bit, seed
      train_data    None (no training), 'cpt_hun' (raw Hungarian text) or 'sib_<lang>' (SIB-200 topics)
      init_adapter  optional: name of a saved CPT adapter to start from (folder in adapters/)
      r, lora_alpha, target, lr, epochs, batch_size, grad_accum, max_seq_length   (LoRA training)
      cpt_tokens    number of raw-text tokens used for CPT
      evals         list of [task, lang, split]; ppl: list of languages for perplexity"""
    train_data = cfg.get("train_data")
    if train_data == "cpt_hun":
        # Raw-text training predicts every token, so let Unsloth compute the loss without keeping the
        # full logits in memory. (Our scoring code does not need the logits from the forward pass.)
        # This must be set before Unsloth is imported.
        os.environ["UNSLOTH_RETURN_LOGITS"] = "0"
    import torch
    from transformers import set_seed
    from unsloth import FastLanguageModel

    row = {**_cfg_row(cfg), "backend": "unsloth", "versions": m2.versions()}
    set_seed(cfg.get("seed") or 0)
    torch.cuda.reset_peak_memory_stats()
    model, tok = m2.load_model(cfg["model"], cfg.get("load_in_4bit", True), 2048)
    row["peak_mem_load_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)

    if train_data or cfg.get("init_adapter"):
        model = m2.add_lora(model, cfg["r"], cfg["lora_alpha"], cfg["target"], seed=cfg.get("seed") or 1)
        tr, total = m2.count_params(model)
        row.update(trainable_params=tr, total_params=total, trainable_pct=round(100 * tr / total, 4))
    if cfg.get("init_adapter"):
        load_adapter_weights(model, ADAPTER_DIR / cfg["init_adapter"], cfg)

    if train_data:
        from datasets import Dataset
        from transformers import DataCollatorForSeq2Seq, default_data_collator
        if train_data == "cpt_hun":
            blocks = cpt_blocks(tok, cfg["cpt_tokens"], cfg["max_seq_length"])
            ds = Dataset.from_dict({"input_ids": blocks, "attention_mask": [[1] * len(b) for b in blocks],
                                    "labels": blocks})  # loss on every token
            print(f"  CPT: {len(blocks)} blocks x {cfg['max_seq_length']} tokens", flush=True)
            row.update(_train(model, tok, ds, cfg, default_data_collator))
            model.save_pretrained(str(ADAPTER_DIR / cfg["run_id"]))  # reused by the CPT + SIB runs
        else:
            task, lang = train_data.split("_")  # e.g. 'sib_hun'
            exs = m2.build_examples(task, m2.load_sib(LANGS[lang], "train"))
            ds = Dataset.from_list(m2.tokenize_for_training(tok, exs, cfg["max_seq_length"]))
            row.update(_train(model, tok, ds, cfg,
                              DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)))
    FastLanguageModel.for_inference(model)

    t0 = time.time()
    for task, lang, split in cfg.get("evals", EVALS):
        key = f"{task}_{lang.split('_')[0]}_{split}"
        m = m2.evaluate(model, tok, task, lang, split, run_id=cfg["run_id"])
        row[f"{key}_acc"] = round(m["acc"], 2)
        if task == "sib":
            row[f"{key}_f1"] = round(m["f1"], 2)
        msg = f"  {key}: acc={m['acc']:.2f}"
        if task == "belebele" and (OVERLAP_DIR / f"sib_train_in_belebele_{lang}.csv").exists():
            p = pd.read_csv(m2.PRED_DIR / f"{cfg['run_id']}__{task}_{lang}_{split}.csv")
            p = p[p["id"].isin(clean_qids(lang))]
            row[f"{key}_clean_acc"] = round((p.gold == p.pred).mean() * 100, 2)
            row[f"{key}_clean_n"] = len(p)
            msg += f" clean_acc={row[f'{key}_clean_acc']:.2f} (n={len(p)})"
        print(msg, flush=True)
    for lang in cfg.get("ppl", PPL_LANGS):
        ppl, n_tokens = perplexity(model, tok, lang)
        row[f"ppl_{lang.split('_')[0]}"] = round(ppl, 3)
        print(f"  ppl_{lang.split('_')[0]}: {ppl:.3f} ({n_tokens} tokens)", flush=True)
    row["eval_time_s"] = round(time.time() - t0, 1)
    row["status"] = "ok"
    return row


def launch(cfg: dict, force: bool = False) -> dict | None:
    """Run one experiment in a new process. If run_id is already in results/runs.csv, show the saved
    result instead of training again (so the notebook can be restarted)."""
    if not force and m2.done(cfg["run_id"]):
        row = m2.load_runs().set_index("run_id").loc[cfg["run_id"]]
        accs = ", ".join(f"{k[:-4]}={row[k]:.1f}" for k in row.index if k.endswith("_acc") and pd.notna(row[k]))
        print(f"[already run, {row['timestamp']}] {cfg['run_id']}: {accs}")
        return row.to_dict()
    m2.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = m2.LOG_DIR / f"{cfg['run_id']}.log"
    print(f"[run] {cfg['run_id']} ...", flush=True)
    t0 = time.time()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"}
    with open(log_path, "w", encoding="utf-8") as log:
        r = subprocess.run([sys.executable, str(HERE / "Milestone3_helper.py"), "--config", json.dumps(cfg)],
                           stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE))
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        if line.startswith("  ") and (": acc=" in line or line.startswith("  ppl_") or "CPT:" in line or "loaded" in line):
            print(line)
    if r.returncode != 0:
        print(f"[failed] {cfg['run_id']} (see {log_path.name}): " + " | ".join(lines[-3:]))
    else:
        print(f"[done] {cfg['run_id']} in {(time.time() - t0) / 60:.1f} min")
    hit = m2.load_runs()
    hit = hit[hit["run_id"] == cfg["run_id"]]
    return hit.iloc[-1].to_dict() if len(hit) else None


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.loads(ap.parse_args().config)
    try:
        m2.log_run(run_experiment(cfg))
    except Exception as e:
        print(traceback.format_exc(), flush=True)
        oom = "out of memory" in str(e).lower() or "OutOfMemory" in type(e).__name__
        m2.log_run({**_cfg_row(cfg), "status": "failed",
                    "error": ("CUDA out of memory: " if oom else "") + f"{type(e).__name__}: {str(e)[:300]}"})
        sys.exit(1)


if __name__ == "__main__":
    _main()
