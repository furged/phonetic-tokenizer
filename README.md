# Sound Over Spelling

### Phonetic vs. Subword Tokenization for Hindi/Hinglish Language Modeling

**Research question:** Does converting Hinglish text into phonetic representations make language models more robust to spelling variations than standard subword tokenization?

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-nanoGPT-orange)
![Status](https://img.shields.io/badge/Status-Pilot%20Results%20Available-yellow)
![Data](https://img.shields.io/badge/Data-L3Cube--HingCorpus-yellow)
![G2P](https://img.shields.io/badge/G2P-Epitran-purple)
![Tokenizer](https://img.shields.io/badge/Tokenizer-Phonetic%20vs%20BPE-red)

---

## The Idea

Hinglish has no standardized spelling. The same Hindi word can be written in multiple ways:

```text
acha   accha   achha   achcha  -> "good"
kuch   kuchh                   -> "something"
```

Traditional BPE tokenization works on spelling. Therefore, different spellings can produce different token sequences even when they represent the same word.

Phonetic tokenization attempts to address this by converting text into representations of its pronunciation before applying BPE.

```text
Spelling-based:
acha  -> BPE -> tokens based on spelling
accha -> BPE -> different token sequence

Phonetic-based:
acha  -> phonetic representation
accha -> phonetic representation
         -> potentially similar representations
```

The goal is to investigate whether representing words by their sounds can reduce the impact of spelling variations in Hinglish.

---

## Experimental Approach

Three text representations are being compared:

1. **Roman BPE:** Original Romanized Hinglish text.
2. **Devanagari BPE:** Hindi text represented in Devanagari script.
3. **Epitran-IPA BPE:** Hindi text converted into IPA-based phonetic representations using Epitran.

### Why Epitran instead of eSpeak?

The earlier eSpeak experiment had inconsistent results when processing Romanized Hinglish directly. Some words were interpreted using English pronunciation rules instead of Hindi pronunciation.

Epitran was introduced to provide a more controlled grapheme-to-phoneme conversion pipeline for Devanagari Hindi.

The updated pipeline is:

```text
Roman Hinglish
      |
      v
Hindi word identification
      |
      v
Devanagari conversion
      |
      v
Epitran G2P conversion
      |
      v
IPA representation
      |
      v
BPE tokenization
      |
      v
nanoGPT training
```

English words, proper nouns and other uncertain words require separate handling. Not every word can be safely converted using Hindi pronunciation rules.

---

## Latest Pilot Results

The latest experiment compares all three representations using the same 100k-sentence corpus and shared train-test split.

| Measure | Roman BPE | Devanagari BPE | Epitran-IPA BPE |
|---|---:|---:|---:|
| Target vocabulary size | 2000 | 2000 | 2000 |
| Test BPC | 2.2513 | 2.2785 | **2.2375** |

### Initial observations

- Epitran-IPA BPE achieved the lowest BPC in the current pilot.
- Roman BPE performed slightly worse.
- Devanagari BPE had the highest BPC.
- The difference between the results is small and should not be treated as conclusive.

**Important:** BPC across different representations is an approximate comparison because the models predict different token sequences. The evaluation uses the original Roman test character count as the common denominator.

These results are preliminary and do not yet establish that phonetic tokenization is more robust to spelling variations.

---

## Data and Preprocessing

**Dataset:** L3Cube-HingCorpus (Romanized Hinglish archive)

- Total sample: 100,000 sentences.
- Training split: 90,000 sentences.
- Test split: 10,000 sentences.
- Random seed: 42.
- The same sentence indices are used across all three representations.

### Phonetic normalization status

The current Epitran pilot dataset is only partially normalized.

| Category | Tokens | Percentage |
|---|---:|---:|
| Converted Devanagari tokens | 339,255 | 17.14% |
| Other / unchanged tokens | 1,640,544 | 82.86% |
| Total | 1,979,799 | 100% |

This means most tokens in the current phonetic dataset remain unchanged.

Hindi word identification, Roman-to-Devanagari conversion and phonetic validation are therefore important areas for further improvement.

Validation and correction scripts have been added to the project.

---

## Model and Training Configuration

All three representations use the same model and training configuration.

| Parameter | Configuration |
|---|---|
| Model | nanoGPT-style Transformer |
| Tokenizer | BPE |
| Target vocabulary | 2,000 |
| Layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 128 |
| Parameters | Approximately 1.34M |
| Context length | 256 |
| Dropout | 0.1 |
| Batch size | 32 |
| Learning rate | 3e-4 |
| Optimizer | Adam |
| Epochs | 5 |
| Hardware | NVIDIA CUDA GPU |
| Random seed | 42 |

The same model architecture and training settings are maintained to make the representation comparison as fair as possible.

---

## Evaluation

The current experiment includes:

- **Bits per Character (BPC):** Measures how well the model predicts the test text.
- **Training loss:** Tracks model learning across epochs.
- **Relative BPC:** Compares the BPC differences between representations.
- **Corpus composition:** Shows the distribution of normalized and unchanged tokens.

Additional evaluation planned:

- Normalization accuracy through manual validation.
- Average tokens per sentence.
- Vocabulary coverage and token fertility.
- Performance on spelling-perturbed test data.

---

## Visualizations

The following plots are available in `results/plots/`:

- `bpc_comparison.png` — BPC comparison across representations.
- `training_loss.png` — Training loss across epochs.
- `relative_bpc.png` — Relative BPC differences.
- `corpus_composition.png` — Distribution of normalized and unchanged tokens.

---

## Limitations

1. **Incomplete phonetic normalization:** Only 17.14% of tokens were converted in the current Epitran pilot.
2. **G2P accuracy:** Some phonetic outputs may contain missing or incorrect sounds and require manual validation.
3. **Mixed-language text:** English words, names, abbreviations and uncertain words need separate handling.
4. **Single random seed:** Current results use seed 42 and need to be repeated.
5. **Approximate BPC comparison:** Different representations produce different token sequences, making direct BPC comparison imperfect.
6. **Small model:** The experiment uses approximately 1.34M parameters and five training epochs.
7. **Robustness not directly tested:** A dedicated spelling-perturbation evaluation is still pending.

---

## Current Status

- [x] Initial eSpeak-based phonetic experiment.
- [x] Identified inconsistencies in eSpeak processing of Roman Hinglish.
- [x] Introduced Epitran-based phonetic conversion.
- [x] Prepared Roman, Devanagari and Epitran-IPA datasets.
- [x] Added Hindi validation and correction scripts.
- [x] Created a shared 90/10 train-test split.
- [x] Trained all three representations using the same nanoGPT configuration.
- [x] Generated pilot BPC comparison.
- [x] Saved epoch metrics and visualizations.
- [ ] Improve Roman Hinglish-to-Devanagari normalization.
- [ ] Manually validate phonetic conversions.
- [ ] Repeat experiments using multiple random seeds.
- [ ] Conduct an ablation study.
- [ ] Evaluate performance on spelling-perturbed test data.
- [ ] Investigate sentiment classification and fine-tuning (deferred).

---

## Next Steps

1. Improve Hindi word identification and normalization.
2. Validate Epitran outputs against manually checked pronunciations.
3. Compare partially normalized and fully validated phonetic datasets.
4. Repeat all experiments with additional random seeds (123 and 2026).
5. Calculate mean BPC and standard deviation.
6. Build a spelling-perturbed test set to directly evaluate robustness to spelling variation.

---

## References

1. Goriely et al. (2024). *Babble to Words*.
2. *Tokenization Limits Phonological Knowledge* (2026).
3. L3Cube-HingCorpus, L3Cube Pune.
4. Hinglish-Hindi Transliteration Dataset, Hugging Face.
5. SemEval-2020 Task 9: Sentiment Analysis of Code-Mixed Tweets.
6. Epitran: Grapheme-to-phoneme conversion toolkit.
7. eSpeak NG: Text-to-speech and phonemization toolkit.

---

**Project status:** Three-way pilot comparison completed. Further normalization, validation and robustness experiments are required before drawing conclusions about the hypothesis.