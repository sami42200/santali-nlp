"""
=============================================================================
SANTALI NLP PIPELINE  (sat_Olck)
=============================================================================
Single-file, end-to-end pipeline combining NB1–NB4:
  NB1  Corpus collection & cleaning
  NB2  SentencePiece tokenizer training & evaluation
  NB3  fastText skipgram embeddings & probe-set evaluation
  NB4  Backtranslation data augmentation + LoRA fine-tuning

Platform : Kaggle (GPU T4 recommended for NB4 / backtranslation)
Language  : Python 3.10+

USAGE
-----
  # Run all stages:
  python santali_pipeline.py

  # Run individual stages:
  python santali_pipeline.py --stages corpus tokenizer
  python santali_pipeline.py --stages embeddings
  python santali_pipeline.py --stages backtranslation finetune

  # Skip a stage (e.g. skip finetune):
  python santali_pipeline.py --skip finetune

DEPENDENCIES (auto-installed at runtime if missing)
-----------------------------------------------------
  sentencepiece datasets tqdm fasttext sacrebleu
  transformers peft IndicTransToolkit (for NB4 only)

OUTPUT DIRECTORIES
------------------
  /kaggle/working/santali_corpus/        NB1 corpus files
  /kaggle/working/santali_tokenizer/     NB2 tokenizer models
  /kaggle/working/santali_embeddings/    NB3 fastText model + probe
  /kaggle/working/santali_backtranslation/  NB4 augmented data
  /kaggle/working/santali_adapter/       NB4 LoRA adapter

NOTES
-----
  - NB4 requires a GPU and ~12 GB VRAM (T4 / A10G).
  - After first run, reuse checkpoints via --stages to avoid re-downloading.
  - All random seeds fixed at 42 for full reproducibility.
=============================================================================
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# ── Third-party (installed inline if needed) ──────────────────────────────────
# Heavy imports (torch, transformers, fasttext) are deferred to each stage
# so the script starts quickly even without GPU packages installed.


# =============================================================================
# GLOBAL CONFIG
# =============================================================================

RANDOM_SEED       = 42
OL_CHIKI_START    = 0x1C50
OL_CHIKI_END      = 0x1C7F

# Corpus cleaning thresholds (tuned to MMLoSo + Wikipedia distribution)
MIN_LEN            = 10      # characters
MAX_LEN            = 700     # characters
MIN_OL_CHIKI_RATIO = 0.40    # fraction of non-whitespace chars

# Output paths
BASE_DIR          = Path("/kaggle/working")
CORPUS_DIR        = BASE_DIR / "santali_corpus"
TOKENIZER_DIR     = BASE_DIR / "santali_tokenizer"
EMBEDDINGS_DIR    = BASE_DIR / "santali_embeddings"
BT_DIR            = BASE_DIR / "santali_backtranslation"
ADAPTER_DIR       = BASE_DIR / "santali_adapter"

# Input data (Kaggle competition path)
MMLOSO_CSV        = "/kaggle/input/competitions/mmloso2025/santali-train.csv"

# Model IDs
MODEL_INDIC_EN    = "ai4bharat/indictrans2-indic-en-1B"

# Tokenizer configs
VOCAB_SIZES       = [4000, 8000, 16000]
ALGORITHMS        = ["bpe", "unigram"]

# fastText hyperparameters
FT_DIM            = 100
FT_WINDOW         = 5
FT_MIN_COUNT      = 5
FT_MINN           = 2
FT_MAXN           = 5
FT_NEG            = 5
FT_EPOCH          = 10

# Probe set
PROBE_MIN_PREFIX_LEN  = 3
PROBE_MIN_CLUSTER_SZ  = 3
PROBE_N_CLUSTERS      = 30
PROBE_N_PAIRS         = 456

# Backtranslation
BT_BATCH_SIZE     = 16
BT_BEAM           = 4
BT_MAX_LEN        = 256
BT_MAX_KEEP       = 50_000
BT_QUALITY_MIN    = 0.4
BT_RATIO_MIN      = 0.4
BT_RATIO_MAX      = 2.5

# LoRA fine-tuning
LORA_RANK         = 16
LORA_ALPHA        = 32
LORA_DROPOUT      = 0.1
LORA_TARGET_MODS  = ["q_proj", "k_proj", "v_proj", "out_proj"]
FINETUNE_EPOCHS   = 3
FINETUNE_LR       = 2e-4
FINETUNE_BATCH    = 2
GRAD_ACCUM        = 4
WARMUP_RATIO      = 0.05


# =============================================================================
# UTILITIES
# =============================================================================

def install(*packages: str) -> None:
    """Pip-install packages if not already importable."""
    for pkg in packages:
        try:
            __import__(pkg.split("[")[0].replace("-", "_"))
        except ImportError:
            print(f"[install] pip install {pkg}")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", pkg]
            )


def make_dirs() -> None:
    for d in [CORPUS_DIR, TOKENIZER_DIR, EMBEDDINGS_DIR, BT_DIR, ADAPTER_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ── Ol Chiki helpers ──────────────────────────────────────────────────────────

def is_ol_chiki(ch: str) -> bool:
    return OL_CHIKI_START <= ord(ch) <= OL_CHIKI_END


def ol_chiki_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if is_ol_chiki(c)) / len(chars)


# ── Cleaning helpers ──────────────────────────────────────────────────────────

def clean(text: str) -> str:
    """Full cleaning pipeline: normalise → strip PUA/URLs/HTML → collapse ws."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if not (0xE000 <= ord(c) <= 0xF8FF))  # rm PUA
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid(text: str) -> bool:
    if not text or len(text) < MIN_LEN or len(text) > MAX_LEN:
        return False
    if ol_chiki_ratio(text) < MIN_OL_CHIKI_RATIO:
        return False
    non_alpha = sum(1 for c in text if not c.isalpha() and not c.isspace())
    if non_alpha / max(len(text), 1) > 0.8:
        return False
    return True


def md5(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode()).hexdigest()


def save_lines(lines: List[str], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


# =============================================================================
# STAGE 1 — CORPUS
# =============================================================================

def run_corpus() -> None:
    print("\n" + "=" * 70)
    print("STAGE 1 — CORPUS COLLECTION & CLEANING")
    print("=" * 70)

    install("datasets", "tqdm", "pandas")
    import pandas as pd
    from tqdm import tqdm
    from datasets import load_dataset

    records: List[Dict] = []

    # ── 1.1  MMLoSo 2025 ──────────────────────────────────────────────────────
    print(f"\n[corpus] Loading MMLoSo from {MMLOSO_CSV} ...")
    df = pd.read_csv(MMLOSO_CSV).dropna(subset=["Santali"])
    mmloso_sat = df["Santali"].astype(str).tolist()
    mmloso_eng = df["English"].astype(str).tolist()
    print(f"[corpus] MMLoSo: {len(mmloso_sat):,} pairs")

    # Save parallel CSV (used by backtranslation stage)
    pd.DataFrame({"english": mmloso_eng, "santali": mmloso_sat}).to_csv(
        CORPUS_DIR / "parallel_en_sat.csv", index=False
    )

    for s in mmloso_sat:
        records.append({"text": s, "source": "mmloso"})

    # ── 1.2  Wikipedia Santali ────────────────────────────────────────────────
    print("\n[corpus] Downloading Santali Wikipedia (wikimedia/wikipedia 20231101.sat) ...")
    try:
        wiki = load_dataset(
            "wikimedia/wikipedia", "20231101.sat",
            split="train", trust_remote_code=True
        )
        for article in tqdm(wiki, desc="[corpus] Parsing Wikipedia"):
            text = re.sub(r"\s+", " ", article.get("text", ""))
            for sent in re.split(r"[\u1C7E\u1C7F\n।.]+", text):
                sent = sent.strip()
                if sent:
                    records.append({"text": sent, "source": "wikipedia"})
        print(f"[corpus] Wikipedia raw sentences extracted: {len(records) - len(mmloso_sat):,}")
    except Exception as e:
        print(f"[corpus] Wikipedia download failed: {e}  — continuing without it.")

    # ── 1.3  Clean + deduplicate ──────────────────────────────────────────────
    print(f"\n[corpus] Cleaning {len(records):,} raw records ...")
    cleaned = []
    for r in tqdm(records, desc="[corpus] Cleaning"):
        t = clean(str(r["text"]))
        if is_valid(t):
            cleaned.append({"text": t, "source": r["source"]})
    print(f"[corpus] After cleaning: {len(cleaned):,}  "
          f"(rejected: {len(records) - len(cleaned):,})")

    # Priority dedup: mmloso beats wikipedia for identical hashes
    priority = {"mmloso": 0, "wikipedia": 1}
    cleaned.sort(key=lambda r: priority.get(r["source"], 99))
    seen, unique = set(), []
    for r in tqdm(cleaned, desc="[corpus] Deduplicating"):
        h = md5(r["text"])
        if h not in seen:
            seen.add(h)
            unique.append(r)
    print(f"[corpus] After MD5 dedup: {len(unique):,} unique sentences")

    # ── 1.4  90/5/5 split ────────────────────────────────────────────────────
    import random
    random.seed(RANDOM_SEED)
    random.shuffle(unique)
    n = len(unique)
    train = unique[:int(0.90 * n)]
    val   = unique[int(0.90 * n):int(0.95 * n)]
    test  = unique[int(0.95 * n):]

    save_lines([r["text"] for r in unique], CORPUS_DIR / "cleaned_santali_corpus.txt")
    save_lines([r["text"] for r in train],  CORPUS_DIR / "train.txt")
    save_lines([r["text"] for r in val],    CORPUS_DIR / "val.txt")
    save_lines([r["text"] for r in test],   CORPUS_DIR / "test.txt")

    stats = {
        "total": len(unique), "train": len(train),
        "val": len(val), "test": len(test),
    }
    (CORPUS_DIR / "corpus_metadata.json").write_text(json.dumps(stats, indent=2))

    print(f"\n[corpus] ✓ DONE — {len(unique):,} sentences")
    print(f"          train/val/test: {len(train):,}/{len(val):,}/{len(test):,}")
    print(f"          Files in: {CORPUS_DIR}")


# =============================================================================
# STAGE 2 — TOKENIZER
# =============================================================================

def run_tokenizer() -> None:
    print("\n" + "=" * 70)
    print("STAGE 2 — TOKENIZER TRAINING & EVALUATION")
    print("=" * 70)

    install("sentencepiece")
    import sentencepiece as spm

    corpus_file = str(CORPUS_DIR / "cleaned_santali_corpus.txt")
    val_file    = CORPUS_DIR / "val.txt"

    if not Path(corpus_file).exists():
        print("[tokenizer] ERROR: corpus file not found. Run --stages corpus first.")
        return

    val_lines = val_file.read_text(encoding="utf-8").splitlines()[:5000]

    results = []

    for algo in ALGORITHMS:
        for vocab_size in VOCAB_SIZES:
            tag    = f"santali_{algo}_{vocab_size // 1000}k"
            prefix = str(TOKENIZER_DIR / tag)

            print(f"\n[tokenizer] Training {algo.upper()}-{vocab_size // 1000}K ...")
            t0 = time.time()
            spm.SentencePieceTrainer.train(
                input               = corpus_file,
                model_prefix        = prefix,
                model_type          = algo,
                vocab_size          = vocab_size,
                character_coverage  = 0.9999,
                pad_id=0, unk_id=1, bos_id=2, eos_id=3,
                pad_piece="<pad>", unk_piece="<unk>",
                bos_piece="<s>", eos_piece="</s>",
                num_threads         = 4,
                input_sentence_size = 200_000,
                shuffle_input_sentence = True,
            )
            elapsed = time.time() - t0
            print(f"[tokenizer] Trained in {elapsed:.0f}s")

            # Evaluate
            sp = spm.SentencePieceProcessor()
            sp.load(prefix + ".model")

            total_tokens, total_words, unk_tokens = 0, 0, 0
            for line in val_lines:
                words = line.split()
                total_words += len(words)
                for word in words:
                    pieces = sp.encode_as_pieces(word)
                    total_tokens += len(pieces)
                    unk_tokens   += sum(1 for p in pieces if p == "<unk>")

            fertility = round(total_tokens / max(total_words, 1), 3)
            oov_pct   = round(100 * unk_tokens / max(total_tokens, 1), 2)

            # Ol Chiki purity
            vocab = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
            multi = [p for p in vocab if len(p) > 1]
            pure  = sum(1 for p in multi if all(is_ol_chiki(c) for c in p))
            purity = round(100 * pure / max(len(multi), 1), 1)

            row = {
                "tokenizer": tag,
                "algorithm": algo,
                "vocab_size": vocab_size,
                "fertility": fertility,
                "delta_vs_nllb_pct": round(-100 * (3.02 - fertility) / 3.02, 1),
                "oov_pct": oov_pct,
                "ol_chiki_purity_pct": purity,
            }
            results.append(row)
            print(f"[tokenizer] {tag}: fertility={fertility}  OOV={oov_pct}%  purity={purity}%")

    # NLLB baseline row
    results.insert(0, {
        "tokenizer": "NLLB-baseline",
        "algorithm": "—",
        "vocab_size": 256_000,
        "fertility": 3.02,
        "delta_vs_nllb_pct": 0.0,
        "oov_pct": None,
        "ol_chiki_purity_pct": None,
    })

    out = TOKENIZER_DIR / "tokenizer_evaluation.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n[tokenizer] ✓ DONE — results saved to {out}")

    # Pretty print
    print(f"\n{'Tokenizer':<28} {'Vocab':>7} {'Fertility':>10} {'ΔNLLB':>8} {'OOV%':>6} {'Purity%':>8}")
    print("─" * 73)
    for r in results:
        print(f"{r['tokenizer']:<28} {str(r['vocab_size']):>7} "
              f"{str(r['fertility']):>10} "
              f"{str(r['delta_vs_nllb_pct']) + '%':>8} "
              f"{str(r['oov_pct']):>6} "
              f"{str(r['ol_chiki_purity_pct']):>8}")


# =============================================================================
# STAGE 3 — EMBEDDINGS
# =============================================================================

def run_embeddings() -> None:
    print("\n" + "=" * 70)
    print("STAGE 3 — fastText EMBEDDINGS & PROBE-SET EVALUATION")
    print("=" * 70)

    install("fasttext", "scipy", "pandas")
    import fasttext
    import pandas as pd
    import random
    import itertools
    import statistics
    from scipy.stats import mannwhitneyu

    corpus_file = CORPUS_DIR / "cleaned_santali_corpus.txt"
    tok_model   = TOKENIZER_DIR / "santali_unigram_16k.model"

    if not corpus_file.exists():
        print("[embeddings] ERROR: corpus missing. Run --stages corpus first.")
        return
    if not tok_model.exists():
        print("[embeddings] ERROR: tokenizer model missing. Run --stages tokenizer first.")
        return

    # ── 3.1  Tokenize corpus with Unigram-16K ─────────────────────────────────
    install("sentencepiece")
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.load(str(tok_model))

    tokenized_file = EMBEDDINGS_DIR / "tokenized_corpus.txt"
    print(f"[embeddings] Tokenizing corpus → {tokenized_file} ...")
    lines = corpus_file.read_text(encoding="utf-8").splitlines()
    with open(tokenized_file, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(" ".join(sp.encode_as_pieces(line)) + "\n")
    print(f"[embeddings] Tokenized {len(lines):,} sentences")

    # ── 3.2  Train fastText skipgram ──────────────────────────────────────────
    ft_model_path = str(EMBEDDINGS_DIR / "santali_skipgram_100d")
    print(f"\n[embeddings] Training fastText skipgram ...")
    t0 = time.time()
    model = fasttext.train_unsupervised(
        str(tokenized_file),
        model    = "skipgram",
        dim      = FT_DIM,
        ws       = FT_WINDOW,
        minCount = FT_MIN_COUNT,
        minn     = FT_MINN,
        maxn     = FT_MAXN,
        neg      = FT_NEG,
        epoch    = FT_EPOCH,
        thread   = 4,
        seed     = RANDOM_SEED,
    )
    model.save_model(ft_model_path + ".bin")
    print(f"[embeddings] Training done in {time.time() - t0:.0f}s  "
          f"— vocab: {len(model.words):,}")

    # ── 3.3  Probe-set construction (automatic prefix clusters) ───────────────
    print(f"\n[embeddings] Building prefix-cluster probe set ...")
    random.seed(RANDOM_SEED)

    # Keep only pure Ol Chiki pieces of length ≥ PROBE_MIN_PREFIX_LEN
    pure_pieces = [
        w for w in model.words
        if len(w) >= PROBE_MIN_PREFIX_LEN and all(is_ol_chiki(c) for c in w)
    ]

    # Group by 3-char prefix
    prefix_map: Dict[str, List[str]] = {}
    for piece in pure_pieces:
        key = piece[:PROBE_MIN_PREFIX_LEN]
        prefix_map.setdefault(key, []).append(piece)

    # Retain clusters of size ≥ PROBE_MIN_CLUSTER_SZ
    valid_clusters = {k: v for k, v in prefix_map.items()
                      if len(v) >= PROBE_MIN_CLUSTER_SZ}
    print(f"[embeddings] Valid clusters: {len(valid_clusters):,}")

    if len(valid_clusters) < PROBE_N_CLUSTERS:
        print(f"[embeddings] WARNING: only {len(valid_clusters)} clusters found "
              f"(need {PROBE_N_CLUSTERS}) — using all available.")
        PROBE_N_CLUSTERS_ACTUAL = len(valid_clusters)
    else:
        PROBE_N_CLUSTERS_ACTUAL = PROBE_N_CLUSTERS

    selected_keys = random.sample(sorted(valid_clusters), PROBE_N_CLUSTERS_ACTUAL)
    clusters = {k: valid_clusters[k] for k in selected_keys}

    # Build within-cluster pairs
    same_root_pairs = []
    for members in clusters.values():
        for a, b in itertools.combinations(members, 2):
            same_root_pairs.append((a, b))

    # Sample PROBE_N_PAIRS from same-root pairs
    if len(same_root_pairs) > PROBE_N_PAIRS:
        same_root_pairs = random.sample(same_root_pairs, PROBE_N_PAIRS)

    # Build cross-cluster pairs (matched count)
    all_words = [w for members in clusters.values() for w in members]
    cluster_of = {w: k for k, members in clusters.items() for w in members}
    cross_pairs = []
    attempts = 0
    while len(cross_pairs) < len(same_root_pairs) and attempts < 100_000:
        a, b = random.sample(all_words, 2)
        if cluster_of[a] != cluster_of[b]:
            cross_pairs.append((a, b))
        attempts += 1

    # ── 3.4  Cosine similarity evaluation ────────────────────────────────────
    def cosine(a: str, b: str) -> float:
        import numpy as np
        va, vb = model.get_word_vector(a), model.get_word_vector(b)
        denom = (np.linalg.norm(va) * np.linalg.norm(vb))
        return float(np.dot(va, vb) / denom) if denom > 0 else 0.0

    same_sims  = [cosine(a, b) for a, b in same_root_pairs]
    cross_sims = [cosine(a, b) for a, b in cross_pairs]

    stat, pval = mannwhitneyu(same_sims, cross_sims, alternative="greater")

    eval_results = {
        "same_root_n":      len(same_sims),
        "cross_n":          len(cross_sims),
        "same_mean_cosine": round(statistics.mean(same_sims), 3),
        "same_median":      round(statistics.median(same_sims), 3),
        "same_std":         round(statistics.stdev(same_sims), 3),
        "cross_mean_cosine":round(statistics.mean(cross_sims), 3),
        "cross_median":     round(statistics.median(cross_sims), 3),
        "cross_std":        round(statistics.stdev(cross_sims), 3),
        "gap_mean":         round(statistics.mean(same_sims) - statistics.mean(cross_sims), 3),
        "mann_whitney_U":   float(stat),
        "p_value_one_sided":float(pval),
    }
    (EMBEDDINGS_DIR / "embedding_eval_results.json").write_text(
        json.dumps(eval_results, indent=2)
    )

    # Save probe CSV
    probe_rows = [
        {"pair_type": "same_root", "word_a": a, "word_b": b, "cosine": round(cosine(a, b), 4)}
        for a, b in same_root_pairs
    ] + [
        {"pair_type": "cross_cluster", "word_a": a, "word_b": b, "cosine": round(cosine(a, b), 4)}
        for a, b in cross_pairs
    ]
    pd.DataFrame(probe_rows).to_csv(EMBEDDINGS_DIR / "embedding_probe.csv", index=False)

    print(f"\n[embeddings] ✓ DONE")
    print(f"  Same-root pairs  — mean cosine: {eval_results['same_mean_cosine']}")
    print(f"  Cross-cluster    — mean cosine: {eval_results['cross_mean_cosine']}")
    print(f"  Gap (mean)       : +{eval_results['gap_mean']}")
    print(f"  Mann-Whitney U   : {eval_results['mann_whitney_U']:.0f}  "
          f"p = {eval_results['p_value_one_sided']:.2e}")


# =============================================================================
# STAGE 4 — BACKTRANSLATION
# =============================================================================

def run_backtranslation() -> None:
    print("\n" + "=" * 70)
    print("STAGE 4 — BACKTRANSLATION DATA AUGMENTATION")
    print("=" * 70)

    # Install IndicTransToolkit if missing
    try:
        from IndicTransToolkit.processor import IndicProcessor  # noqa: F401
    except ImportError:
        print("[bt] Installing IndicTransToolkit ...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "git+https://github.com/AI4Bharat/IndicTransToolkit.git"
        ])

    install("transformers", "datasets", "tqdm", "pandas", "sacrebleu")

    import torch
    import pandas as pd
    from tqdm import tqdm
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from IndicTransToolkit.processor import IndicProcessor
    from datasets import load_dataset

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[bt] WARNING: no GPU found. Backtranslation will be very slow.")

    parallel_df  = pd.read_csv(CORPUS_DIR / "parallel_en_sat.csv")
    existing_sat = set(parallel_df["santali"].dropna().tolist())
    print(f"[bt] Parallel pairs loaded: {len(parallel_df):,}")

    # ── 4.1  Download Wikipedia sentences ────────────────────────────────────
    checkpoint = BT_DIR / "bt_checkpoint.json"
    if checkpoint.exists():
        saved   = json.loads(checkpoint.read_text())
        results = saved["results"]
        start   = saved["next_idx"]
        wiki_new = saved["wiki_new"]
        print(f"[bt] Resuming from checkpoint — {start:,} done, "
              f"{len(wiki_new):,} total to translate.")
    else:
        print("[bt] Downloading Santali Wikipedia for backtranslation ...")
        wiki_ds = load_dataset(
            "wikimedia/wikipedia", "20231101.sat",
            split="train", trust_remote_code=True
        )
        sentences = []
        for article in tqdm(wiki_ds, desc="[bt] Extracting"):
            text = re.sub(r"\s+", " ", article["text"])
            for sent in re.split(r"[᱾।.]+", text):
                sent = sent.strip()
                if 5 <= len(sent.split()) <= 60:
                    sentences.append(sent)
        wiki_df  = pd.DataFrame({"santali": sentences}).drop_duplicates()
        wiki_new = [s for s in wiki_df["santali"] if s not in existing_sat]
        results, start = [], 0
        print(f"[bt] New sentences to translate: {len(wiki_new):,}")

    # ── 4.2  Load IndicTrans2 ─────────────────────────────────────────────────
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[bt] Loading {MODEL_INDIC_EN} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_INDIC_EN, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_INDIC_EN, trust_remote_code=True,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
    ).to(device)
    model.eval()
    ip = IndicProcessor(inference=True)
    print("[bt] Model loaded.")

    # ── 4.3  Translate with checkpointing ────────────────────────────────────
    t0 = time.time()
    for i in tqdm(range(start, len(wiki_new), BT_BATCH_SIZE), desc="[bt] Translating"):
        batch = wiki_new[i : i + BT_BATCH_SIZE]
        try:
            b_in = ip.preprocess_batch(batch, src_lang="sat_Olck", tgt_lang="eng_Latn")
            enc  = tokenizer(
                b_in, truncation=True, padding="longest",
                max_length=BT_MAX_LEN, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, num_beams=BT_BEAM, max_length=BT_MAX_LEN)
            dec   = tokenizer.batch_decode(gen, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=True)
            trans = ip.postprocess_batch(dec, lang="eng_Latn")
            for s, e in zip(batch, trans):
                sw = len(s.split())
                ew = len(e.split()) if e.strip() else 0
                if ew == 0:
                    continue
                ratio = ew / max(sw, 1)
                score = min(ratio, 1 / ratio)
                results.append({
                    "santali": s, "english": e,
                    "quality_score": round(score, 3),
                    "ratio": round(ratio, 3),
                })
        except Exception as ex:
            print(f"[bt] Batch {i} error: {ex}")
            continue

        if (i // BT_BATCH_SIZE) % 300 == 0:
            checkpoint.write_text(json.dumps({
                "results": results, "next_idx": i + BT_BATCH_SIZE,
                "wiki_new": wiki_new,
            }))
            print(f"[bt] Checkpoint: {len(results):,} pairs | {int(time.time()-t0)}s elapsed")

    # ── 4.4  Filter + combine + save ─────────────────────────────────────────
    import pandas as pd  # already imported but keep it clear
    raw_df = pd.DataFrame(results)
    raw_df.to_csv(BT_DIR / "backtranslated_raw.csv", index=False)

    filtered = raw_df[
        (raw_df["ratio"]         >= BT_RATIO_MIN) &
        (raw_df["ratio"]         <= BT_RATIO_MAX) &
        (raw_df["quality_score"] >= BT_QUALITY_MIN)
    ]
    synth_top = filtered.nlargest(BT_MAX_KEEP, "quality_score")[
        ["santali", "english", "quality_score"]
    ].copy()
    synth_top["source"] = "synthetic"

    human = parallel_df.copy()
    human["source"]        = "human"
    human["quality_score"] = 1.0

    combined = pd.concat(
        [human[["santali", "english", "source", "quality_score"]], synth_top],
        ignore_index=True
    ).sample(frac=1, random_state=RANDOM_SEED)
    combined.to_csv(BT_DIR / "dataset_human_plus_synthetic.csv", index=False)

    print(f"\n[bt] ✓ DONE")
    print(f"  Raw BT pairs    : {len(raw_df):,}")
    print(f"  Filtered        : {len(filtered):,}")
    print(f"  Synthetic kept  : {len(synth_top):,}")
    print(f"  Combined dataset: {len(combined):,}  "
          f"(human: {(combined['source']=='human').sum():,}  "
          f"synthetic: {(combined['source']=='synthetic').sum():,})")


# =============================================================================
# STAGE 5 — LORA FINE-TUNING
# =============================================================================

def run_finetune() -> None:
    print("\n" + "=" * 70)
    print("STAGE 5 — LoRA FINE-TUNING (indictrans2-indic-en-1B)")
    print("=" * 70)

    install("transformers", "peft==0.11.1", "sacrebleu", "pandas", "tqdm")

    try:
        from IndicTransToolkit.processor import IndicProcessor  # noqa: F401
    except ImportError:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "git+https://github.com/AI4Bharat/IndicTransToolkit.git"
        ])

    import torch
    import pandas as pd
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, TaskType
    from IndicTransToolkit.processor import IndicProcessor
    import sacrebleu

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[finetune] WARNING: no GPU — fine-tuning will be extremely slow.")

    combined_csv = BT_DIR / "dataset_human_plus_synthetic.csv"
    if not combined_csv.exists():
        print("[finetune] ERROR: augmented dataset not found. "
              "Run --stages backtranslation first.")
        return

    df = pd.read_csv(combined_csv).dropna(subset=["santali", "english"])
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df = df.iloc[:80_000]  # cap at 80K examples
    print(f"[finetune] Training examples: {len(df):,}")

    # ── 5.1  Dataset ──────────────────────────────────────────────────────────
    ip        = IndicProcessor(inference=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_INDIC_EN, trust_remote_code=True)

    class TranslationDataset(Dataset):
        def __init__(self, records, tok, processor, max_len=256):
            self.records   = records
            self.tok       = tok
            self.processor = processor
            self.max_len   = max_len

        def __len__(self):
            return len(self.records)

        def __getitem__(self, idx):
            row = self.records[idx]
            src = str(row["santali"])
            tgt = str(row["english"])

            src_proc = self.processor.preprocess_batch(
                [src], src_lang="sat_Olck", tgt_lang="eng_Latn"
            )[0]
            enc = self.tok(
                src_proc, truncation=True, max_length=self.max_len,
                padding="max_length", return_tensors="pt"
            )
            with self.tok.as_target_tokenizer():
                dec = self.tok(
                    tgt, truncation=True, max_length=self.max_len,
                    padding="max_length", return_tensors="pt"
                )
            labels = dec["input_ids"].squeeze()
            labels[labels == self.tok.pad_token_id] = -100
            return {
                "input_ids":      enc["input_ids"].squeeze(),
                "attention_mask": enc["attention_mask"].squeeze(),
                "labels":         labels,
            }

    dataset    = TranslationDataset(df.to_dict("records"), tokenizer, ip)
    dataloader = DataLoader(
        dataset, batch_size=FINETUNE_BATCH, shuffle=True,
        num_workers=2, pin_memory=(device != "cpu"),
    )

    # ── 5.2  Load model + LoRA ────────────────────────────────────────────────
    print(f"[finetune] Loading {MODEL_INDIC_EN} ...")
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_INDIC_EN, trust_remote_code=True,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
    ).to(device)

    lora_cfg = LoraConfig(
        r              = LORA_RANK,
        lora_alpha     = LORA_ALPHA,
        lora_dropout   = LORA_DROPOUT,
        target_modules = LORA_TARGET_MODS,
        task_type      = TaskType.SEQ_2_SEQ_LM,
        bias           = "none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # ── 5.3  Optimizer + scheduler ───────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=FINETUNE_LR)
    total_steps = (len(dataloader) // GRAD_ACCUM) * FINETUNE_EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # ── 5.4  Training loop ────────────────────────────────────────────────────
    model.train()
    global_step, running_loss = 0, 0.0
    optimizer.zero_grad()

    print(f"[finetune] Training for {FINETUNE_EPOCHS} epoch(s) ...")
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        for step, batch in enumerate(dataloader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out   = model(**batch)
            loss  = out.loss / GRAD_ACCUM
            loss.backward()
            running_loss += loss.item() * GRAD_ACCUM

            if step % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 100 == 0:
                    avg = running_loss / (100 * GRAD_ACCUM)
                    print(f"[finetune] epoch {epoch}  step {global_step}  "
                          f"loss {avg:.4f}")
                    running_loss = 0.0

        print(f"[finetune] ✓ Epoch {epoch} complete")

    # ── 5.5  Save adapter ─────────────────────────────────────────────────────
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print(f"[finetune] ✓ Adapter saved to {ADAPTER_DIR}")

    # ── 5.6  Quick BLEU evaluation on MMLoSo test ─────────────────────────────
    model.eval()
    ip_inf = IndicProcessor(inference=True)
    test_df = pd.read_csv(CORPUS_DIR / "parallel_en_sat.csv").tail(2000)
    hyps, refs = [], []

    for i in range(0, min(200, len(test_df)), BT_BATCH_SIZE):
        batch_sat = test_df["santali"].iloc[i : i + BT_BATCH_SIZE].tolist()
        batch_eng = test_df["english"].iloc[i : i + BT_BATCH_SIZE].tolist()
        try:
            b_in = ip_inf.preprocess_batch(batch_sat, src_lang="sat_Olck",
                                            tgt_lang="eng_Latn")
            enc  = tokenizer(b_in, truncation=True, padding="longest",
                             max_length=256, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(**enc, num_beams=5, max_length=256)
            dec   = tokenizer.batch_decode(gen, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=True)
            trans = ip_inf.postprocess_batch(dec, lang="eng_Latn")
            hyps.extend(trans)
            refs.extend(batch_eng)
        except Exception as e:
            print(f"[finetune] eval batch {i} error: {e}")

    if hyps:
        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
        print(f"\n[finetune] Quick eval (n={len(hyps)}): "
              f"BLEU={bleu:.2f}  chrF++={chrf:.2f}")
        (ADAPTER_DIR / "quick_eval.json").write_text(
            json.dumps({"n": len(hyps), "bleu": round(bleu, 2),
                        "chrf_pp": round(chrf, 2)}, indent=2)
        )


# =============================================================================
# CLI
# =============================================================================

ALL_STAGES = ["corpus", "tokenizer", "embeddings", "backtranslation", "finetune"]
STAGE_FNS  = {
    "corpus":          run_corpus,
    "tokenizer":       run_tokenizer,
    "embeddings":      run_embeddings,
    "backtranslation": run_backtranslation,
    "finetune":        run_finetune,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Santali NLP pipeline (NB1–NB4 consolidated)"
    )
    parser.add_argument(
        "--stages", nargs="+", default=ALL_STAGES,
        choices=ALL_STAGES,
        help="Stages to run (default: all)"
    )
    parser.add_argument(
        "--skip", nargs="+", default=[],
        choices=ALL_STAGES,
        help="Stages to skip"
    )
    args = parser.parse_args()

    make_dirs()

    to_run = [s for s in args.stages if s not in args.skip]
    print(f"\nSantali NLP Pipeline — running stages: {to_run}")

    for stage in to_run:
        STAGE_FNS[stage]()

    print("\n" + "=" * 70)
    print("ALL REQUESTED STAGES COMPLETE")
    print("=" * 70)
    print(f"  Corpus       : {CORPUS_DIR}")
    print(f"  Tokenizer    : {TOKENIZER_DIR}")
    print(f"  Embeddings   : {EMBEDDINGS_DIR}")
    print(f"  BT data      : {BT_DIR}")
    print(f"  LoRA adapter : {ADAPTER_DIR}")


if __name__ == "__main__":
    main()
