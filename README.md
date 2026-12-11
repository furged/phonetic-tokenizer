<div align="center">

# SOUND OVER SPELLING

### Phonetic and Orthographic BPE for Hinglish Language Modeling

**A controlled comparison of Roman, Devanagari, and Epitran-IPA representations**

[![Research](https://img.shields.io/badge/Research-Hinglish%20NLP-5B6CFF?style=for-the-badge)]()
[![Tokenization](https://img.shields.io/badge/Tokenization-BPE-0F9D8A?style=for-the-badge)]()
[![Experiments](https://img.shields.io/badge/Experiments-4%20random%20seeds-EA8A2F?style=for-the-badge)]()

</div>

---

## Overview

Hinglish is commonly written in the Roman script, but unlike standardized writing systems, it has no single universally followed spelling convention. The same Hindi word may appear in several forms:

| Meaning | Romanized variants |
|---|---|
| अच्छा (good) | `acha`, `accha`, `achha`, `achcha` |
| कुछ (something / some) | `kuch`, `kuchh` |

A spelling-based tokenizer can assign different token sequences to forms that represent the same or similar pronunciation. This project studies whether changing the text representation before Byte-Pair Encoding (BPE) changes the prediction cost of a small language model.

The final experiment compares three pipelines:

1. **Roman BPE** — BPE trained directly on the original Romanized Hinglish.
2. **Devanagari BPE** — selected Hindi words normalized into Devanagari before BPE.
3. **Phonetic BPE** — the Devanagari-normalized representation passed through Epitran (`hin-Deva`) to produce IPA strings for the Devanagari portions, followed by BPE.

All three systems use aligned train/test examples from the same 100,000-line L3Cube-HingCorpus sample and the same model/training configuration.

> **Main result:** Phonetic BPE achieved the lowest mean bits per original Roman character, while Devanagari BPE achieved the lowest mean bits per token. The phonetic pipeline's advantage over Devanagari on the shared source-character metric was small (about **0.164%**), so the results should be interpreted cautiously.

---

## Final results at a glance

### Aggregate results

Mean ± sample standard deviation across four runs (seeds 42, 17, 23, and 101). Lower is better.

| Representation | Bits / token | Bits / original Roman character |
|---|---:|---:|
| Roman BPE | **6.035131 ± 0.002042** | **2.254790 ± 0.000763** |
| Devanagari BPE | **5.621286 ± 0.004327** | **2.154471 ± 0.001658** |
| Phonetic BPE (Epitran IPA) | **5.805827 ± 0.004584** | **2.150938 ± 0.001698** |

### What the numbers say

- **Roman BPE** has the highest mean value on both reported metrics in this experiment.
- **Devanagari BPE** has the lowest bits/token value.
- **Phonetic BPE** has the lowest bits/original-character value.
- Phonetic BPE is lower than Devanagari BPE on bits/original-character in all four paired seed runs.
- The mean paired difference (Devanagari − Phonetic) is **0.003533 bits/character**, approximately a **0.164%** reduction relative to Devanagari.

### Per-seed results

| Seed | Representation | Bits / token | Bits / original Roman character |
|---:|---|---:|---:|
| 42 | Roman | 6.035562 | 2.254952 |
| 42 | Devanagari | 5.625322 | 2.156018 |
| 42 | Phonetic | 5.801479 | **2.149327** |
| 17 | Roman | 6.036028 | 2.255126 |
| 17 | Devanagari | 5.615496 | 2.152252 |
| 17 | Phonetic | 5.802268 | **2.149619** |
| 23 | Roman | 6.032161 | 2.253681 |
| 23 | Devanagari | 5.620611 | 2.154212 |
| 23 | Phonetic | 5.809460 | **2.152284** |
| 101 | Roman | 6.036772 | 2.255404 |
| 101 | Devanagari | 5.623714 | 2.155401 |
| 101 | Phonetic | 5.810103 | **2.152522** |

### Results visualizations

The final analysis script produces the following figures:

| Figure | What it shows |
|---|---|
| `results/final_analysis/bits_per_original_character.png` | Main shared-denominator comparison |
| `results/final_analysis/bits_per_token.png` | Token-normalized comparison |
| `results/final_analysis/paired_difference_phonetic_vs_devanagari.png` | Paired source-character difference by seed |
| `results/final_analysis/training_loss_all_seeds.png` | Training-loss trajectories across all four seeds |

---

## Experiment flow

The diagram below shows the **final** experiment pipeline. The phonetic path deliberately includes Devanagari normalization first; it is not a direct Roman-to-IPA conversion.

```text
                         L3Cube-HingCorpus
                      Romanized Hinglish archive
                                |
                                v
                    Reservoir sample: 100,000 lines
                              seed 42
                                |
                                v
                   Frozen aligned train/test split
                      90,000 train / 10,000 test
                                |
                 +--------------+----------------+
                 |                               |
                 v                               v
        Word inventory + contexts        Original Roman corpus
          56,170 word types                       |
                 |                                |
                 v                                v
       Select frequent word types              ROMAN PATH
       12,679 types; target 95%                    |
       occurrence coverage                        v
                 |                         Train Roman BPE
                 v                                |
       GPT-4.1-mini normalization                  |
                 |                                |
                 v                                |
        Normalization mapping                     |
         5,345 Hindi mappings                     |
                 |                                |
                 v                                |
       Apply Hindi-to-Devanagari mappings         |
       Retain unmapped / non-Hindi text           |
                 |                                |
          +------+-------------------+            |
          |                          |            |
          v                          v            |
    DEVANAGARI PATH            PHONETIC PATH       |
          |                          |            |
          v                          v            |
    Train Devanagari BPE      Epitran hin-Deva    |
          |                   on Devanagari text  |
          |                          |            |
          |                          v            |
          |                  Mixed IPA / Roman    |
          |                          |            |
          |                          v            |
          |                  Train Phonetic BPE   |
          |                          |            |
          +--------------------------+------------+
                                     |
                                     v
                       Three independent BPE tokenizers
                         Target vocabulary: 2,000
                                     |
                                     v
                       Matched nanoGPT-style Transformer
                         4 layers / 4 heads / 128 dim
                                     |
                                     v
                        Train each pipeline for 5 epochs
                           Seeds: 42, 17, 23, 101
                                     |
                                     v
                       Evaluate on aligned 10K test set
                                     |
                    +----------------+----------------+
                    |                                 |
                    v                                 v
               Bits / token                 Bits / original Roman char
                                              Shared denominator:
                                                999,457 chars
                    |                                 |
                    +----------------+----------------+
                                     |
                                     v
                        Aggregate across four seeds
                            Mean ± sample SD
                                     |
                                     v
                         Final tables and plots
```

---

## Dataset and normalization

### Corpus

| Item | Final setting |
|---|---|
| Source | L3Cube-HingCorpus, Roman-script archive |
| Sample size | 100,000 lines / sentences |
| Training split | 90,000 lines |
| Test split | 10,000 lines |
| Split seed | 42 |
| Original Roman test characters | 999,457 |
| Alignment | Same source-row indices across all three representations |

**Important:** 100K refers to corpus lines, not vocabulary size.

### Context-assisted normalization

A word inventory was constructed from the sampled corpus. Frequent word types were selected until the selected set targeted approximately 95% of word occurrences. Up to five distinct context examples were supplied per selected word type.

| Normalization item | Count |
|---|---:|
| Unique word types in inventory | 56,170 |
| Selected word types | 12,679 |
| Normalization rows returned | 12,679 |
| Hindi mappings used for Devanagari conversion | 5,345 |

Model-returned labels:

| Label | Rows |
|---|---:|
| ENGLISH | 5,463 |
| HINDI | 5,345 |
| PROPER_NOUN | 1,029 |
| MIXED | 447 |
| UNCERTAIN | 248 |
| ABBREVIATION | 142 |
| NUMBER | 5 |
| **Total** | **12,679** |

Confidence labels returned by the normalization model were HIGH: 12,074; LOW: 367; MEDIUM: 238. These are model-output categories, **not independently measured normalization accuracy**.

### Representation paths

| Pipeline | Processing | Model input |
|---|---|---|
| Roman BPE | Original Romanized source → BPE | Original Romanized Hinglish |
| Devanagari BPE | Apply selected Hindi-to-Devanagari mappings; retain other material → BPE | Partially normalized mixed-script text |
| Phonetic BPE | Devanagari-normalized text → Epitran `hin-Deva` for Devanagari portions; retain other material → BPE | Mixed IPA / Roman representation |

Epitran version **1.36.0** was used with `hin-Deva`. A basic sanity check converted `नमस्ते` to `nəmste`.

The final phonetic corpus consists of Epitran IPA strings for converted Devanagari portions. It is **not** a manually validated, consistently segmented phoneme inventory. English words and unmapped or non-Hindi material were not converted into Hindi IPA.

---

## Model and training configuration

| Parameter | Setting |
|---|---|
| Architecture | Custom nanoGPT-style decoder-only Transformer |
| Training | From scratch |
| Transformer layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 128 |
| Feed-forward width | 512 |
| Context length | 256 tokens |
| Trainable parameters | 1,338,576 |
| Tokenizer | Hugging Face Tokenizers BPE |
| Target vocabulary size | 2,000 per representation |
| Special tokens | `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>` |
| Batch size | 32 |
| Epochs | 5 per run |
| Optimizer | Adam |
| Learning rate | 3 × 10⁻⁴ |
| Dropout | 0.1 |
| Device used | CUDA GPU (NVIDIA GeForce RTX 4050, 6 GB reported in WSL) |
| Seeds | 42, 17, 23, 101 |

Each representation has its own BPE tokenizer, trained only on its corresponding training split. The trainer preserves sentence boundaries and creates non-overlapping chunks of up to 256 tokens within each sentence.

---

## Evaluation

Two metrics are reported because the three tokenizers can segment the same source material into different numbers of tokens.

### 1. Bits per token

\[
\text{bits/token} =
\frac{\text{total test cross-entropy in nats}}
{\ln(2)\times\text{number of scored tokens}}
\]

This describes average prediction cost per tokenizer token. Because token counts depend on the tokenizer, it is not a shared-unit comparison across representations.

### 2. Bits per original Roman character

\[
\text{bits/original character} =
\frac{\text{total test cross-entropy in nats}}
{\ln(2)\times\text{original Roman test characters}}
\]

The denominator is **999,457 original Roman test characters for every pipeline**. This is the common-denominator metric and the fairest of the two for comparing representations.

### Aggregation

The reported aggregate is the mean ± sample standard deviation (`ddof = 1`) across the four seed-level final-epoch measurements. The same held-out test split is reused across seeds; the four seeds are not four independent test datasets.

---

## Reproducibility and project files

Key scripts and outputs:

| Purpose | File / location |
|---|---|
| Final corpus generation | `generate_final_corpora.py` |
| Primary final trainer | `experiments/train_comparison.py` |
| Multi-seed trainer | `experiments/train_comparison_multiseed.py` |
| Final analysis and plots | `analyze_final_results.py` |
| Normalization workflow | `normalize_full_95pct.py` |
| Original and transformed corpus splits | `data/processed/split_*_100k*.txt` |
| Normalization input | `data/processed/normalization_input_95pct.csv` |
| Final normalization mapping | `results/normalization_95pct.csv` |
| Normalization usage record | `results/normalization_95pct_usage.csv` |
| Per-seed comparison results | `results/comparison_100k_*.csv` and `.json` |
| Tokenizers | `results/tokenizers/` |
| Checkpoints | `results/checkpoints/` |
| Training logs | `results/logs/` |
| Batch-level metrics | `results/metrics/batch_loss_{pipeline}_{run_tag}.csv` |
| Epoch-level metrics | `results/metrics/epoch_metrics_{pipeline}_{run_tag}.csv` |
| Final analysis tables and plots | `results/final_analysis/` |

Final run tags:

| Seed | Run tag |
|---:|---|
| 42 | `100k_final_epitran` |
| 17 | `100k_seed17` |
| 23 | `100k_seed23` |
| 101 | `100k_seed101` |

The final analysis uses these four final run tags. Historical pilot artifacts (for example, `100k_epitran_pilot`) are not part of the final aggregate.

### Re-running

Run commands from the repository root and use the project's configured Python environment. The final workflow is organized around these scripts:

1. Prepare the 95%-coverage normalization inputs and mapping.
2. Generate the aligned Devanagari and Epitran-IPA corpora with `generate_final_corpora.py`.
3. Train the three representations using `experiments/train_comparison.py` and `experiments/train_comparison_multiseed.py`.
4. Regenerate tables and figures using `analyze_final_results.py`.

The exact runtime arguments and environment variables are defined in the scripts. Check each script's current argument parser/configuration before launching a full training run; do not assume that an old pilot command is valid for the final experiment.

---

## Interpretation

The final results suggest that representation and normalization choices affect language-model prediction cost on this Hinglish sample. Both transformed pipelines outperform the Roman baseline on the shared source-character metric. However, the experiment does **not** establish that phonetic tokenization is universally superior.

The phonetic pipeline's source-character advantage over Devanagari is consistent in direction across the four seeds, but small in magnitude. Moreover, the phonetic pipeline includes Devanagari normalization upstream. The measured difference therefore belongs to the **complete preprocessing pipeline**, not to IPA conversion in isolation.

---

## Limitations and scope

- The final IPA data are Epitran strings for converted Devanagari portions, not a manually validated phoneme inventory.
- Conversion quality has not yet been independently measured through a stratified manual audit. Epitran may produce pronunciation or transliteration errors.
- The mapping targets approximately 95% of word occurrences; this does not mean 95% of all characters or linguistic forms were independently verified.
- Unmapped, English, proper-name, mixed, uncertain, and other material may remain in its original form.
- Four seeds provide useful run-to-run evidence, but are too few for strong statistical-significance claims. All runs share the same held-out test set.
- Bits/token is tokenizer-dependent. Bits/original Roman character is the shared-denominator metric.
- The study uses one sampled Hinglish corpus and a small model (~1.34M parameters); results should not be generalized automatically to larger models, other domains, or speech.
- Sentiment classification, spelling-perturbation robustness, and a full phoneme-inventory evaluation were not completed in this final experiment.
- The earlier direct eSpeak route was rejected because Romanized Hinglish was passed to Hindi eSpeak and produced language-switch markers and implausible conversions. Its historical score is excluded from the final results.

### What remains

- Manually audit a stratified sample of normalized Hindi words and Epitran outputs.
- Document normalization correctness and IPA conversion quality separately, including failure examples.
- Update the paper's abstract, Results, Discussion, conclusion, and limitations using the final four-seed values.
- Complete citations, bibliography, affiliations, acknowledgments, and submission formatting.
- For a stronger phonetic claim, run a follow-up experiment that isolates the effect of Devanagari normalization from the effect of IPA conversion.

---

## Conclusion

Across four random seeds, both Devanagari BPE and the Epitran-IPA-based pipeline achieved lower bits per original Roman character than the Roman BPE baseline on the evaluated Hinglish corpus. Devanagari BPE obtained the lowest bits-per-token value, whereas the Epitran-IPA pipeline obtained the lowest mean bits-per-original-character value. The phonetic pipeline's advantage over Devanagari on the shared source-character metric was small (approximately 0.164%) but had the same direction across all four seeds. Because the phonetic representation depends on partial normalization and unvalidated IPA conversion, these results describe the complete preprocessing pipelines rather than proving that phoneme-based tokenization is inherently superior.

---

## References and tools

- **Dataset:** L3Cube-HingCorpus (Romanized Hinglish archive).
- **Normalization:** GPT-4.1-mini, used for context-assisted classification and mapping of selected word types.
- **Phonetic conversion:** [Epitran](https://github.com/dmort27/epitran), version 1.36.0, `hin-Deva`.
- **Tokenizer:** [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers).
- **Model:** Custom nanoGPT-style decoder-only Transformer.

---

<div align="center">

**Sound Over Spelling** · Final four-seed experiment · December 2026

</div>
