# LoRA Adapter — IndicTrans2 SAT→ENG Fine-tuning

## Overview

A LoRA adapter fine-tuned on top of `ai4bharat/indictrans2-indic-en-1B`
for Santali→English translation.

**Important:** The fine-tuned adapter did **not improve** over the zero-shot baseline
(BLEU 31.51 vs baseline 31.94). This is an honest null result — 16K parallel pairs
are insufficient to meaningfully shift 7M LoRA parameters for a model already
pre-trained on Santali. See `docs/LIMITATIONS.md` and the paper Section 5 for details.

The adapter is released for reproducibility and as a starting point for researchers
with access to more parallel data.

## Files

| File | Description |
|---|---|
| `adapter_config.json` | LoRA configuration (rank, alpha, target modules) |
| `adapter_model.safetensors` | Trained adapter weights (~28 MB) |

## LoRA Configuration

```json
{
  "peft_type": "LORA",
  "task_type": "SEQ_2_SEQ_LM",
  "base_model_name_or_path": "ai4bharat/indictrans2-indic-en-1B",
  "r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.1,
  "target_modules": ["v_proj", "k_proj", "q_proj", "out_proj"],
  "bias": "none"
}
```

## Usage

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel
from IndicTransToolkit.processor import IndicProcessor

# Load base model + adapter
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    "ai4bharat/indictrans2-indic-en-1B",
    trust_remote_code=True,
    torch_dtype=torch.float16,
).cuda()
model = PeftModel.from_pretrained(base_model, "adapter/")
model.eval()

tokenizer = AutoTokenizer.from_pretrained(
    "ai4bharat/indictrans2-indic-en-1B", trust_remote_code=True
)
ip = IndicProcessor(inference=True)

# Translate a Santali sentence
sentence = "ᱟᱢ ᱴᱷᱮᱱ ᱥᱟᱱᱟᱢ ᱚᱠᱛᱚ ᱜᱮ ᱡᱤᱱᱤᱥ ᱨᱟᱹᱯᱩᱫ ᱞᱟᱹᱜᱤᱫ ᱢᱤᱫᱴᱟᱝ ᱵᱟᱦᱟᱱᱟ ᱛᱟᱦᱮᱱᱟ ᱾"
batch = ip.preprocess_batch([sentence], src_lang="sat_Olck", tgt_lang="eng_Latn")
enc   = tokenizer(batch, return_tensors="pt", padding=True).to("cuda")

with torch.no_grad():
    out = model.generate(**enc, num_beams=5, max_length=256)

decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
result  = ip.postprocess_batch(decoded, lang="eng_Latn")
print(result[0])
```

## Training Details

| Parameter | Value |
|---|---|
| Base model | `ai4bharat/indictrans2-indic-en-1B` |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.1 |
| Target modules | q_proj, k_proj, v_proj, out_proj (decoder attention) |
| Training pairs | 69,999 (19,999 human + 50,000 synthetic backtranslated) |
| Epochs | 3 |
| Batch size | 8 (2 per device × 4 gradient accumulation) |
| Learning rate | 2×10⁻⁴ |
| Warmup ratio | 0.05 |
| Precision | fp16 (LoRA params in fp32) |
| Random seed | 42 |

## Results

| Test set | n | BLEU | chrF++ |
|---|---|---|---|
| Zero-shot baseline | 2,000 | 31.94 | 52.97 |
| This adapter (augmented 70K) | 2,000 | 31.51 | 52.80 |

Difference within noise band (bootstrap 95% CI: [−0.34, +0.66] for BLEU).
