# Translation — Santali→English, Hindi, Bengali Pipelines

## Zero-shot SAT→ENG Baseline

Uses `ai4bharat/indictrans2-indic-en-1B` in pure zero-shot mode (no fine-tuning).

### Results

| Test set | n | BLEU | chrF++ | Notes |
|---|---|---|---|---|
| MMLoSo test (our split) | 2,000 | **31.94** | **52.97** | |
| IN22-Gen | 1,024 | 24.99 | 47.60 | Published SOTA (fine-tuned): 26.8 BLEU |
| IN22-Conv | 1,503 | **24.22** | **44.27** | First reported for Santali |

### Usage

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

model_id  = "ai4bharat/indictrans2-indic-en-1B"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model     = AutoModelForSeq2SeqLM.from_pretrained(
    model_id, trust_remote_code=True, torch_dtype=torch.float16
).cuda().eval()
ip = IndicProcessor(inference=True)

def translate_sat_en(sentences: list[str]) -> list[str]:
    batch = ip.preprocess_batch(sentences, src_lang="sat_Olck", tgt_lang="eng_Latn")
    enc   = tokenizer(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, num_beams=5, max_length=256)
    decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
    return ip.postprocess_batch(decoded, lang="eng_Latn")

sentences = [
    "ᱟᱢ ᱴᱷᱮᱱ ᱥᱟᱱᱟᱢ ᱚᱠᱛᱚ ᱜᱮ ᱡᱤᱱᱤᱥ ᱨᱟᱹᱯᱩᱫ ᱞᱟᱹᱜᱤᱫ ᱢᱤᱫᱴᱟᱝ ᱵᱟᱦᱟᱱᱟ ᱛᱟᱦᱮᱱᱟ ᱾",
]
print(translate_sat_en(sentences))
```

---

## Pivot Translation: SAT→HIN and SAT→BEN

First-ever Santali→Hindi and Santali→Bengali translations, produced via English as an intermediate.

**Pipeline:** `SAT → (indictrans2-indic-en-1B) → ENG → (indictrans2-en-indic-1B) → HIN / BEN`

> No automatic metric is reported for the pivot outputs because no reference translations
> exist for our test data in Hindi or Bengali. No human evaluation was conducted.
> These outputs are released as a resource for future work, not as a quality claim.

### Usage

```python
# Step 1 — SAT→ENG (see above)
english_outputs = translate_sat_en(santali_sentences)

# Step 2 — ENG→HIN
model_en_indic  = "ai4bharat/indictrans2-en-indic-1B"
tokenizer2 = AutoTokenizer.from_pretrained(model_en_indic, trust_remote_code=True)
model2     = AutoModelForSeq2SeqLM.from_pretrained(
    model_en_indic, trust_remote_code=True, torch_dtype=torch.float16
).cuda().eval()

def translate_en_indic(sentences, tgt_lang):
    batch = ip.preprocess_batch(sentences, src_lang="eng_Latn", tgt_lang=tgt_lang)
    enc   = tokenizer2(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=256).to("cuda")
    with torch.no_grad():
        out = model2.generate(**enc, num_beams=5, max_length=256)
    decoded = tokenizer2.batch_decode(out, skip_special_tokens=True)
    return ip.postprocess_batch(decoded, lang=tgt_lang)

hindi_outputs   = translate_en_indic(english_outputs, tgt_lang="hin_Deva")
bengali_outputs = translate_en_indic(english_outputs, tgt_lang="ben_Beng")
```

### Pivot output file

`data/translation_results.csv` contains 2,000 sentences with columns:
`santali`, `english_ref`, `english_finetuned`, `hindi_pivot`, `bengali_pivot`

---

## Evaluation — Reproduce BLEU/chrF++

```python
import sacrebleu
import pandas as pd

df   = pd.read_csv("data/translation_results.csv")
hyps = df["english_finetuned"].tolist()
refs = df["english_ref"].tolist()

bleu = sacrebleu.corpus_bleu(hyps, [refs])
chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)

print(f"BLEU  : {bleu.score:.2f}")
print(f"chrF++: {chrf.score:.2f}")
```
