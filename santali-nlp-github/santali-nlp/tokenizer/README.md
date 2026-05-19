# Tokenizer — Santali SentencePiece Models

## Overview

Six SentencePiece tokenizer models trained on the 183,303-sentence Santali corpus.  
The **Unigram-16K** variant is the headline model used throughout the paper.

## Performance

| Model | Algorithm | Vocab | Fertility | Δ vs NLLB | OOV % | Ol Chiki Purity |
|---|---|---|---|---|---|---|
| NLLB (baseline) | — | 256K | 3.02 | — | — | — |
| `santali_bpe_4k` | BPE | 4K | 1.63 | −46.0% | 0.41 | ~75% |
| `santali_bpe_8k` | BPE | 8K | 1.46 | −51.7% | 0.31 | ~80% |
| `santali_bpe_16k` | BPE | 16K | 1.355 | −55.1% | 0.27 | ~87% |
| `santali_unigram_4k` | Unigram | 4K | 1.60 | −47.0% | 0.39 | ~75% |
| `santali_unigram_8k` | Unigram | 8K | 1.45 | −52.0% | 0.29 | ~82% |
| **`santali_unigram_16k`** ← use this | **Unigram** | **16K** | **1.351** | **−55.3%** | **0.26** | **88.9%** |

Fertility = mean subword tokens per whitespace-delimited word, measured on 5,000 held-out sentences.

## Download

The `.model` and `.vocab` files are hosted on HuggingFace (file size ~600 KB each):

```
https://huggingface.co/YOUR_USERNAME/santali-tokenizer
```

> After uploading to HuggingFace, update this link.

Or reproduce them by running:

```bash
python santali_pipeline.py --stages corpus tokenizer
```

## Usage

```python
import sentencepiece as spm

# Load the headline tokenizer
sp = spm.SentencePieceProcessor()
sp.load("tokenizer/santali_unigram_16k.model")

# Tokenize a Santali sentence
sentence = "ᱟᱢ ᱴᱷᱮᱱ ᱥᱟᱱᱟᱢ ᱚᱠᱛᱚ ᱜᱮ ᱡᱤᱱᱤᱥ ᱨᱟᱹᱯᱩᱫ ᱞᱟᱹᱜᱤᱫ ᱢᱤᱫᱴᱟᱝ ᱵᱟᱦᱟᱱᱟ ᱛᱟᱦᱮᱱᱟ ᱾"
pieces = sp.encode_as_pieces(sentence)
ids    = sp.encode_as_ids(sentence)

print("Pieces:", pieces)
print("IDs:   ", ids)

# Decode back
decoded = sp.decode_pieces(pieces)
print("Decoded:", decoded)

# Measure fertility on your own text
words  = sentence.split()
tokens = [sp.encode_as_pieces(w) for w in words]
fertility = sum(len(t) for t in tokens) / len(words)
print(f"Fertility: {fertility:.3f}")  # should be ~1.35
```

## Training config (for reproducibility)

```
Algorithm         : Unigram (or BPE for ablations)
Vocabulary size   : 16,000 (4K, 8K for ablations)
Character coverage: 0.9999
Special tokens    : PAD=0, UNK=1, BOS=2, EOS=3
Training threads  : 4
Input sentences   : 183,303 (capped at 200,000)
Training time     : < 90 seconds on 4 CPUs
```

## Special tokens

| Token | ID | Piece |
|---|---|---|
| PAD | 0 | `<pad>` |
| UNK | 1 | `<unk>` |
| BOS | 2 | `<s>` |
| EOS | 3 | `</s>` |
