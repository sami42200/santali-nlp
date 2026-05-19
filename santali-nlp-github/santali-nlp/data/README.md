# Data Card — Santali NLP Resource Suite

## Files in this directory

| File | Size | Rows | Description |
|---|---|---|---|
| `parallel_en_sat.csv` | ~7.4 MB | 19,999 | Human-translated Santali–English sentence pairs |
| `translation_results.csv` | ~2.0 MB | 2,000 | SAT source + ENG + Hindi pivot + Bengali pivot |
| `complete_results.json` | — | — | All evaluation scores (BLEU, chrF++, tokenizer) |
| `evaluation_scores.json` | — | — | Baseline vs fine-tuned comparison |

---

## parallel_en_sat.csv

**Source:** MMLoSo 2025 Shared Task on Machine Translation into Tribal Languages  
**Citation:** Singh et al. (2025), ACL Anthology: [2025.mmloso-1.14](https://aclanthology.org/2025.mmloso-1.14/)

**Columns:**

| Column | Description |
|---|---|
| `english` | English sentence (human translated) |
| `santali` | Santali sentence in Ol Chiki script |

**Processing:** One duplicate removed by MD5 deduplication (original release: 20,000 pairs).

**Splits used in the paper:**

| Split | Rows | seed |
|---|---|---|
| Train | 15,999 | 42 |
| Validation | 2,000 | 42 |
| Test | 2,000 | 42 |

To reproduce the split:
```python
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("parallel_en_sat.csv")
train_val, test = train_test_split(df, test_size=2000, random_state=42)
train, val      = train_test_split(train_val, test_size=2000, random_state=42)
```

---

## translation_results.csv

**Columns:**

| Column | Description |
|---|---|
| `santali` | Source sentence (Ol Chiki script) |
| `english_ref` | Human reference English translation |
| `english_finetuned` | Model output: IndicTrans2 zero-shot SAT→ENG |
| `hindi_pivot` | Pivot output: ENG→HIN via indictrans2-en-indic-1B |
| `bengali_pivot` | Pivot output: ENG→BEN via indictrans2-en-indic-1B |

> Note: `english_finetuned` contains the zero-shot model output (the fine-tuned adapter did not improve over zero-shot; see paper Section 5 and `docs/LIMITATIONS.md`).

---

## complete_results.json

Machine-readable summary of all results reported in the paper. Keys:

- `in22_gen_baseline` — BLEU/chrF++ on IN22-Gen (n=1,024)
- `in22_conv_baseline` — BLEU/chrF++ on IN22-Conv (n=1,503) — first reported for Santali
- `mmloso_test_baseline` — BLEU/chrF++ on our MMLoSo test split (n=2,000)
- `tokenizer` — fertility, OOV rate, Ol Chiki purity
- `novel_contributions` — list of first-reported results

---

## Corpus (not included here — too large for Git)

The full 183,303-sentence monolingual Santali corpus is not stored in this repository due to file size.

**To reproduce it**, run:
```bash
python santali_pipeline.py --stages corpus
```

This will:
1. Load MMLoSo 2025 parallel data (from Kaggle input)
2. Download Santali Wikipedia via HuggingFace (`wikimedia/wikipedia 20231101.sat`)
3. Clean, deduplicate, and save to `/kaggle/working/santali_corpus/`

**Corpus composition (paper numbers):**

| Source | Sentences | Notes |
|---|---|---|
| MMLoSo 2025 (parallel) | 19,999 | Human translated, post-dedup |
| Ol Chiki Wikipedia | 163,471 | Cleaned monolingual snapshot |
| **Total (after cross-source dedup)** | **183,303** | Used for tokenizer + embeddings |

---

## Licenses

- `parallel_en_sat.csv`: derived from MMLoSo 2025. Cite Singh et al. (2025).  
  Wikipedia-sourced content: CC BY-SA 4.0.
- All other files in `data/`: CC BY 4.0 (see [LICENSE](../LICENSE))
