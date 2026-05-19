# Santali NLP Resource Suite (sat_Olck)

**A Foundational NLP Resource Suite for Santali: Corpus, Tokenizer, Embeddings, and Machine Translation Baselines for a Scheduled Austroasiatic Language**

[![License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-blue.svg)](https://creativecommons.org/licenses/by/4.0/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Paper](https://img.shields.io/badge/Paper-TALLIP%202026-red.svg)](#citation)

> Soumyadeep Roy — St. Xavier's College (Autonomous), Kolkata

---

## Overview

Santali (ISO 639-3: `sat`; script: Ol Chiki, `sat_Olck`) is an Austroasiatic language with approximately **7 million speakers** and one of the 22 scheduled languages of India. Despite this status, it is severely under-served by NLP infrastructure.

This repository releases the **first dedicated NLP resource suite** for Santali in its native Ol Chiki script, comprising:

| Component | Description | Key Result |
|---|---|---|
| **Corpus** | 183,303-sentence cleaned corpus | 9× larger than any prior Santali dataset |
| **Tokenizer** | 6 SentencePiece models (BPE + Unigram, 4K/8K/16K) | Unigram-16K: fertility **1.351** vs NLLB **3.02** (−55.3%) |
| **Embeddings** | 100-dim fastText skipgram | Same-root cosine similarity **0.621** vs random **0.319** (+0.302 gap) |
| **MT Baselines** | Zero-shot SAT→ENG via IndicTrans2 | BLEU **31.94** (MMLoSo), **24.99** (IN22-Gen), **24.22** (IN22-Conv) |

---

## Repository Structure

```
santali-nlp/
│
├── README.md                        ← This file
├── LICENSE                          ← MIT (code) + CC BY 4.0 (data)
├── requirements.txt                 ← Python dependencies
│
├── santali_pipeline.py              ← Single-file end-to-end pipeline (all stages)
│
├── scripts/
│   ├── 01_corpus.py                 ← Stage 1: corpus collection & cleaning
│   ├── 02_tokenizer.py              ← Stage 2: tokenizer training & evaluation
│   ├── 03_embeddings.py             ← Stage 3: fastText embeddings & probe set
│   ├── 04_backtranslation.py        ← Stage 4: backtranslation data augmentation
│   └── 05_finetune.py               ← Stage 5: LoRA fine-tuning
│
├── data/
│   ├── README.md                    ← Data card
│   ├── parallel_en_sat.csv          ← 19,999 SAT-ENG parallel pairs (MMLoSo 2025)
│   ├── translation_results.csv      ← 2,000 sentences: SAT + ENG + HIN + BEN
│   ├── complete_results.json        ← All BLEU/chrF++ scores
│   └── evaluation_scores.json       ← Baseline vs fine-tuned comparison
│
├── tokenizer/
│   ├── README.md                    ← Tokenizer usage guide
│   └── [.model and .vocab files — download from HuggingFace, see tokenizer/README.md]
│
├── embeddings/
│   └── README.md                    ← Embedding usage guide
│
├── adapter/
│   ├── adapter_config.json          ← LoRA adapter config
│   ├── adapter_model.safetensors    ← Trained LoRA weights
│   └── README.md                    ← Adapter usage guide
│
├── translation/
│   └── README.md                    ← Translation pipeline guide
│
├── docs/
│   └── LIMITATIONS.md               ← Known limitations and open issues
│
└── paper/
    └── README.md                    ← Paper citation and links
```

---

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/santali-nlp.git
cd santali-nlp
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
# All stages (corpus → tokenizer → embeddings → backtranslation → finetune)
python santali_pipeline.py

# Individual stages
python santali_pipeline.py --stages corpus tokenizer
python santali_pipeline.py --stages embeddings
python santali_pipeline.py --stages backtranslation finetune

# Skip a stage
python santali_pipeline.py --skip finetune
```

> **Note:** Stages 4 and 5 (backtranslation, fine-tuning) require a GPU with ≥12 GB VRAM.  
> The pipeline was developed and tested on Kaggle (Tesla T4).

### 3. Use the tokenizer directly

```python
import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.load("tokenizer/santali_unigram_16k.model")

# Tokenize a Santali sentence
text = "ᱟᱢ ᱴᱷᱮᱱ ᱥᱟᱱᱟᱢ ᱚᱠᱛᱚ ᱜᱮ ᱡᱤᱱᱤᱥ ᱨᱟᱹᱯᱩᱫ ᱞᱟᱹᱜᱤᱫ ᱢᱤᱫᱴᱟᱝ ᱵᱟᱦᱟᱱᱟ ᱛᱟᱦᱮᱱᱟ ᱾"
tokens = sp.encode_as_pieces(text)
print(tokens)
# fertility: ~1.35 tokens/word vs NLLB's ~3.02
```

### 4. Load the LoRA adapter

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel

base   = AutoModelForSeq2SeqLM.from_pretrained("ai4bharat/indictrans2-indic-en-1B",
                                                trust_remote_code=True)
model  = PeftModel.from_pretrained(base, "adapter/")
tok    = AutoTokenizer.from_pretrained("adapter/", trust_remote_code=True)
```

---

## Results

### Tokenizer Fertility (lower is better)

| Tokenizer | Vocab | Fertility | Δ vs NLLB | OOV % |
|---|---|---|---|---|
| NLLB (baseline) | 256K | 3.02 | — | — |
| BPE-4K | 4K | 1.63 | −46.0% | 0.41 |
| BPE-8K | 8K | 1.46 | −51.7% | 0.31 |
| BPE-16K | 16K | 1.355 | −55.1% | 0.27 |
| Unigram-4K | 4K | 1.60 | −47.0% | 0.39 |
| Unigram-8K | 8K | 1.45 | −52.0% | 0.29 |
| **Unigram-16K** ← headline | **16K** | **1.351** | **−55.3%** | **0.26** |

### Machine Translation (SAT → ENG, zero-shot)

| Test Set | n | BLEU | chrF++ |
|---|---|---|---|
| MMLoSo test (our split) | 2,000 | 31.94 | 52.97 |
| IN22-Gen | 1,024 | 24.99 | 47.60 |
| IN22-Conv | 1,503 | **24.22** | **44.27** |

> IN22-Conv numbers are the **first reported** for Santali (to our knowledge).

### fastText Embedding Evaluation

| | Same-root pairs | Random cross-cluster |
|---|---|---|
| N pairs | 456 | 456 |
| Mean cosine | **0.621** | 0.319 |
| Gap | **+0.302** | — |
| Mann-Whitney p | ≈ 5×10⁻¹¹⁴ | — |

---

## Data

All data files are in `data/`. See [`data/README.md`](data/README.md) for full details.

| File | Rows | Description |
|---|---|---|
| `parallel_en_sat.csv` | 19,999 | Human-translated SAT–ENG pairs (MMLoSo 2025) |
| `translation_results.csv` | 2,000 | SAT + ENG + Hindi pivot + Bengali pivot |
| `complete_results.json` | — | All evaluation scores |

**Data licenses:**
- MMLoSo 2025 parallel data: see [MMLoSo 2025 shared task](https://aclanthology.org/2025.mmloso-1.14/)
- Wikipedia Santali: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- All other data files in this repo: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

---

## Limitations

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for a full account. Key limitations:

- Tokenizer fertility measured in-domain (Wikipedia + MMLoSo); out-of-domain fertility is likely higher.
- Embedding probe set is automatically constructed (prefix grouping), not validated by native speakers.
- Fine-tuning (LoRA, 16K pairs) did not improve over zero-shot baseline — data scarcity is the bottleneck.
- No community consultation with Santali speaker community prior to release.
- No human evaluation of translation outputs.

---

## Citation

If you use this work, please cite:

```bibtex
@article{roy2026santali,
  title     = {A Foundational {NLP} Resource Suite for {Santali}:
               Corpus, Tokenizer, Embeddings, and Machine Translation Baselines
               for a Scheduled {Austroasiatic} Language},
  author    = {Roy, Soumyadeep},
  journal   = {ACM Transactions on Asian and Low-Resource Language
               Information Processing},
  year      = {2026},
  note      = {Under review}
}
```

---

## Acknowledgements

We thank the maintainers of the MMLoSo 2025 dataset, the AI4Bharat team for the IndicTrans2 release, and the contributors to Santali Wikipedia whose volunteer work makes this resource possible.
