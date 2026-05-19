# Known Limitations and Open Issues

This document states the principal limitations of the Santali NLP resource suite openly.
It supplements Section 8 of the paper.

---

## L1 — In-domain tokenizer evaluation

Fertility was measured on held-out text drawn from the **same distribution** as the training
corpus (Ol Chiki Wikipedia + MMLoSo 2025). Real-world fertility on out-of-domain Santali
(spoken transcripts, social media, religious text) is likely to be higher.

Fertility on IN22-Conv source sentences was not measured; this would have provided an
out-of-domain check. This is the highest-priority extension for future work.

**Impact:** The 55.3% fertility reduction vs NLLB is a conservative lower bound for
in-domain text; out-of-domain improvement may be smaller.

---

## L2 — Unsupervised probe set for embeddings

The embedding probe set was constructed from automatic three-character prefix grouping,
not validated by native Santali speakers. A portion of the +0.302 same-root vs random
cosine gap reflects shared surface-orthographic structure (phonetic prefix coincidence
among loanwords) rather than morphological generalisation.

A native-speaker-validated probe set is an open direction.
Natural collaborators: Santali departments at Visva-Bharati University and
Sidho-Kanho-Birsha University (Jharkhand/West Bengal).

---

## L3 — Fine-tuning null result is single-seed

The augmented adapter result (70K pairs, 3 epochs) comes from a single training run
with `random_seed=42`. The bootstrap confidence intervals reported in the paper
cover decoding noise on a fixed adapter, not training stochasticity.

A different training seed could plausibly shift ΔBLEU by ±0.5.
Multi-seed replication (n≥3 with seeds 42, 7, 123) is the standard remedy.

---

## L4 — Pivot translation has no quality assessment

The Santali→Hindi and Santali→Bengali pivot outputs (2,000 sentences each) have
neither automatic metrics (no reference translations exist) nor human evaluation.

Before these outputs are used as a resource, a human evaluation of 30–100 sentences
with at least two raters scoring fluency and adequacy on Likert scales is recommended.

---

## L5 — No community consultation

For a low-resource indigenous script language, consultation with the speaker community
on resource release decisions is increasingly recognised as a responsibility.
This project did not discharge that responsibility before release.

Community consultation — particularly with Santali Wikipedia editors and university
Santali departments in Jharkhand and West Bengal — is identified as a precondition
for any future expansion of the corpus or release of derived models.

---

## L6 — Five of six tokenizer variants not re-validated on rebuilt corpus

Only the Unigram-16K headline variant was re-validated end-to-end.
The other five variants (BPE-4K/8K/16K, Unigram-4K/8K) were trained but their
fertility numbers come from an earlier evaluation pass on a slightly different corpus
snapshot. Re-validation is a ~10-minute task.

---

## L7 — No human evaluation of translation outputs

BLEU and chrF++ are reference-based automatic metrics. For Santali specifically,
where automatic metrics may be poorly calibrated (small reference vocabulary,
unfamiliar morphology), human evaluation should accompany any system claimed for
production use.

---

## Open Research Directions

1. Pretrain a Santali language model from scratch using the released tokenizer and
   compare against an NLLB-tokenizer baseline on identical downstream tasks — this
   would convert the tokenizer contribution from infrastructure to a measured
   downstream gain.

2. Collect more human-translated parallel data to cross the fine-tuning threshold
   (estimated ~50K+ pairs needed to show meaningful LoRA improvement).

3. Investigate the self-distillation problem: does fine-tuning with a different base
   model (NLLB or mBART) on the same backtranslation data show the same null result?

4. Build downstream Santali NLP tools — morphological analyser, POS tagger, NER —
   using the tokenizer and embeddings as foundations.

5. Extend to other Munda-family languages (Mundari, Ho, Sora) using the same recipe.
