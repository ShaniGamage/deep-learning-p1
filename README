# Sinhala Sentiment Classification: Traditional ML vs Transformers

**How well do traditional machine-learning models and transformer models classify Sinhala text?**

This project classifies ~15,000 Sinhala news comments as **positive, negative or neutral**. It compares TF-IDF with Logistic Regression, SVM and Naive Bayes against three fine-tuned transformers: XLM-RoBERTa, multilingual BERT and SinBERT. The evaluation covers macro-F1, per-class scores, confusion matrices and a manual error analysis.

## Key results

| | Macro-F1 | Accuracy |
|---|---|---|
| Majority-class baseline ("always negative") | 0.225 | 0.509 |
| Best classical model: TF-IDF character n-grams + Logistic Regression | 0.590 | 0.626 |
| **Best transformer: XLM-RoBERTa (base)** | **0.640 ± 0.002** | **0.706** |

1. **XLM-R is the best model**: +5 macro-F1 points over the best classical model, stable across 3 random seeds. The gain is largest on short comments (6–10 words: +13 accuracy points).
2. **Character n-grams beat word n-grams** for every linear model (LR: 0.554 → 0.590). Sinhala builds many word forms from one root (හොඳ / හොඳයි / හොඳට), and character pieces capture what those forms share.
3. **"Multilingual" does not mean every language.** mBERT scored only 0.313: Sinhala is not in its pre-training data, and **89% of the words became `[UNK]`** (unknown). A tokenizer check before training would have predicted this.
4. **A Sinhala-only model (SinBERT) did not beat XLM-R** (0.600 vs 0.640). Its tokenizer splits words into ~3.8 pieces (XLM-R: ~1.8), so 23% of comments were cut off at 128 tokens.
5. **Neutral is the hardest class for every model** (best F1 0.43). Error analysis suggests a large part of this comes from **inconsistent labels**, not only from model weakness.

![Model comparison](results/figures/model_comparison.png)

## Full results (test set, 2,222 comments)

| System | Family | Macro-F1 | Accuracy | Negative F1 | Neutral F1 | Positive F1 | Train time (s) | Inference (ms/text) | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| `xlmr` | Transformer | 0.640 ± 0.002 | 0.706 | 0.768 | 0.424 | 0.728 | 563 | 1.67 | 3 |
| `sinbert` | Transformer | 0.600 ± 0.005 | 0.669 | 0.742 | 0.399 | 0.661 | 536 | 1.75 | 3 |
| `lr_char` | Classical ML | 0.590 | 0.626 | 0.690 | 0.431 | 0.651 | 9 | 0.39 | 1 |
| `lr_word_char` | Classical ML | 0.585 | 0.635 | 0.704 | 0.386 | 0.665 | 12 | 0.44 | 1 |
| `svm_char` | Classical ML | 0.584 | 0.659 | 0.736 | 0.347 | 0.670 | 7 | 0.42 | 1 |
| `svm_word_char` | Classical ML | 0.572 | 0.654 | 0.736 | 0.320 | 0.662 | 8 | 0.55 | 1 |
| `lr_word` | Classical ML | 0.554 | 0.623 | 0.706 | 0.307 | 0.649 | 2 | 0.07 | 1 |
| `svm_word` | Classical ML | 0.551 | 0.650 | 0.734 | 0.262 | 0.657 | 1 | 0.08 | 1 |
| `nb_word_char` | Classical ML | 0.544 | 0.648 | 0.730 | 0.252 | 0.649 | 7 | 0.69 | 1 |
| `nb_word` | Classical ML | 0.539 | 0.639 | 0.721 | 0.248 | 0.649 | 1 | 0.07 | 1 |
| `nb_char` | Classical ML | 0.535 | 0.640 | 0.724 | 0.241 | 0.640 | 6 | 0.60 | 1 |
| `mbert` | Transformer | 0.313 ± 0.003 | 0.529 | 0.678 | 0.007 | 0.254 | 488 | 1.39 | 3 |

- **Macro-F1** (the average F1 of the three classes) is the main metric. The classes are imbalanced, so accuracy alone rewards a model for favouring the biggest class.
- Transformer scores are the **mean ± standard deviation over 3 seeds** (42, 43, 44).
- Classical models were trained on a laptop CPU; transformers on a Google Colab **Tesla T4 GPU**. Times are not directly comparable, but they show the scale: seconds vs ~9 minutes.

![Per-class F1](results/figures/per_class_f1.png)

| XLM-R (seed 42) | Best classical (`lr_char`) |
|---|---|
| ![XLM-R confusion matrix](results/figures/cm_xlmr_seed42.png) | ![lr_char confusion matrix](results/figures/cm_lr_char.png) |

### Why the transformers differ so much: tokenizer coverage

| Model | Pre-trained on Sinhala? | Pieces per word | Unknown (`[UNK]`) rate | Comments truncated at 128 tokens |
|---|---|---|---|---|
| XLM-R base | Yes (100 languages) | 1.77 | 0% | 3.7% |
| SinBERT-large | Yes (Sinhala only) | 3.81 | 0% | 23.0% |
| mBERT (cased) | **No** | 1.02 | **89%** | 0.2% |

mBERT's "1.02 pieces per word" looks good but isn't: almost every word becomes one single `[UNK]` token, so the model sees comments like `[UNK] [UNK] [UNK] ? [UNK]`.

## Dataset

- **Source:** [`theekshana/sinhala-news-sentiment-classification`](https://huggingface.co/datasets/theekshana/sinhala-news-sentiment-classification) on Hugging Face: 15,059 Sinhala comments from news websites, labelled positive / negative / neutral. The copy has no dataset card. Its size and labels match the Sinhala news-comment corpus of Senevirathne et al. (2020), where the original data also had a 4th class, *CONFLICT*, which has been merged into the other classes in an undocumented way.
- **License:** **no license is stated** for the dataset. This repository therefore **does not include the data**: a script downloads it from Hugging Face, and no dataset text is committed (notebook outputs are cleared, prediction files are git-ignored). The data is used for research and education only.

**What the data looks like** ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)):
- Imbalanced classes: **negative 50.9%, positive 33.1%, neutral 16.0%**.
- Neutral comments are shorter (16.6 words on average vs ~22 for the others). Comments range from 1 to 210 words.
- No Latin-script text (0%), but error analysis suggests English words were *removed* from inside comments (visible gaps), and some English appears written in Sinhala script.
- 15.3% of comments contain the invisible **zero-width joiner** (U+200D), which Sinhala needs for letters like ශ්‍රී. Cleaning must keep it.
- 374 rows are involved in duplication, and **17 comments appear with different labels**.

![Class distribution](results/figures/eda_class_distribution.png)

## Method

### 1. Sinhala-aware preprocessing ([`src/preprocess.py`](src/preprocess.py))

Generic English-style cleaning damages Sinhala, so the cleaning is designed for it:
- **Unicode NFC normalisation**, so the same letter typed in different ways becomes identical.
- **Fixes for common Sinhala typing errors**, for example අ + ා → ආ, එ + ් → ඒ, and a stray zero-width joiner before the virama. Each fix was checked against the data (it appears in 1–123 comments).
- **The zero-width joiner is kept**; removing it would break words in 15% of comments.
- URLs, e-mails and symbols removed; repeated punctuation collapsed (`!!!` → `!`); `? ! . ,` kept as separate tokens. `?` turned out to be the strongest single signal for negative comments.
- **No stop-word removal and no stemming.** Sinhala negation words like නැහැ / නෑ carry sentiment.
- **Tokenisation by whitespace.** scikit-learn's default token pattern breaks Sinhala: it turns `ශ්‍රී ලංකාව හොඳයි` into a single fragment, `['ඳය']`, because Sinhala vowel signs are not "word characters" for its regex.

### 2. Clean, leakage-free split ([`src/data.py`](src/data.py))

- Removed 41 rows with **conflicting labels** (same text, different labels) and 205 **exact duplicates**, leaving **14,813 comments**. This stops a copy of a test comment from appearing in training (data leakage).
- A **stratified 70 / 15 / 15 split** (train 10,369 / validation 2,222 / test 2,222) with a fixed seed (42). It is verified to have zero overlapping comments and the same class mix in every split. An MD5 fingerprint of the test set (`ec3023860713cb386e8c788331d412a0`) proves every model, laptop or Colab, was tested on identical data.

### 3. Classical models ([`src/train_classical.py`](src/train_classical.py))

- **Features (TF-IDF):** word 1–2-grams; character 2–5-grams within word boundaries (`char_wb`); and both combined.
- **Models:** Logistic Regression and Linear SVM (both with `class_weight="balanced"`), and Complement Naive Bayes.
- **Tuning:** each model's main setting (C or alpha) chosen by **validation** macro-F1. The test set is used only once, at the end.

### 4. Transformers ([`src/train_transformer.py`](src/train_transformer.py))

- **Models:** `FacebookAI/xlm-roberta-base`, `google-bert/bert-base-multilingual-cased`, `NLPC-UOM/SinBERT-large`, each fine-tuned with a 3-class classification head.
- **Identical settings for all models:** 4 epochs, learning rate 2e-5, batch size 16, max length 128 tokens, 10% warm-up, weight decay 0.01, mixed precision (fp16). The best epoch is chosen by validation macro-F1.
- 3 seeds per model, reported as mean ± standard deviation.

## Error analysis ([`notebooks/03_error_analysis.ipynb`](notebooks/03_error_analysis.ipynb))

Comparing XLM-R (seed 42) with `lr_char` on the test set:

- XLM-R makes 657 mistakes. **44% of them confuse positive with negative**, not neutral with the others, which points to sarcasm, mixed opinions and label noise.
- XLM-R fixes 381 of LR's mistakes but gets 208 comments wrong that LR gets right, so the two models make **different** mistakes.
- In **266 comments, all four models (3 XLM-R seeds + LR) agree on the same answer, which differs from the label.**

![Accuracy by comment length](results/figures/accuracy_by_length.png)

**Reading 40 of the mistakes (manual review by a native Sinhala speaker):**
1. **The classical model is fooled by single words; XLM-R reads the whole sentence.** Examples: "හොදයි" (good) in a sarcastic comment ("begging would be better than this"); polite religious words in a complaint about animal cruelty; "මෝඩ" (stupid) inside a humble apology at the end of a poem of praise.
2. **Many "mistakes" are label errors.** Of 10 comments where all models agreed on a wrong answer, 5 labels looked clearly wrong (for example, open insults labelled *neutral*) and 3 were debatable. Only 2 were real model failures, and both needed cultural knowledge: an idiom for cursing someone's parents, and sarcasm.
3. **The neutral class is inconsistent.** About 6 of 10 "neutral → predicted negative" comments are mocking or insulting. Real neutral questions are misread because of words like "ප්‍රශ්නය" (problem) or "ඇයි" (why).

The label-noise estimates come from a small sample and one person's judgement, so they are indicative only.

## Limitations

- **Label noise and the merged CONFLICT class** put an unknown ceiling on every score, especially for neutral.
- **One dataset, one domain** (news comments). Results may not transfer to other Sinhala text, and the data has no Singlish (Sinhala typed in Latin letters), which is common on social media.
- **Transformers used shared settings, not per-model tuning.** SinBERT in particular might improve with a longer maximum length.
- **Classical models were run with one seed.** Differences under ~1 macro-F1 point should be treated as ties.

## Future work

- SinBERT with `max_length=256`, and per-model hyperparameter tuning.
- An **ensemble** of XLM-R and `lr_char`, since they make different mistakes.
- Static **word embeddings** (for example fastText trained on Sinhala) as a middle ground between TF-IDF and transformers.
- Re-labelling the consistently misclassified comments to measure how much label noise costs.
- Testing on Singlish and social-media text.

## Reproduce the results

**1. Local (CPU): data, classical models and comparison**

```bash
git clone https://github.com/ShaniGamage/deep-learning-p1.git
cd deep-learning-p1
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.data                  # download, clean, split (check the test_md5)
python -m src.train_classical --all # 9 classical experiments, ~2–3 min
python -m src.compare               # comparison table + charts
```

**2. Google Colab (T4 GPU): transformers**

```python
!git clone https://github.com/ShaniGamage/deep-learning-p1.git
%cd deep-learning-p1
!pip install -q -r requirements.txt -r requirements-transformer.txt
!python -m src.data

for seed in [42, 43, 44]:
    !python -m src.train_transformer --model FacebookAI/xlm-roberta-base --name xlmr --seed {seed}
    !python -m src.train_transformer --model google-bert/bert-base-multilingual-cased --name mbert --seed {seed}
    !python -m src.train_transformer --model NLPC-UOM/SinBERT-large --name sinbert --seed {seed}
```

Download `results/metrics/` and `results/figures/` into your local copy, then run `python -m src.compare` again.

## Project structure

```
├── configs/default.yaml        # dataset name, labels, split sizes, seed
├── src/
│   ├── preprocess.py           # Sinhala-aware cleaning + tokeniser
│   ├── data.py                 # download, de-duplicate, stratified split
│   ├── evaluate.py             # metrics JSON, confusion matrices, predictions
│   ├── train_baseline.py       # TF-IDF + Logistic Regression baseline
│   ├── train_classical.py      # LR / SVM / NB × word / char / word+char
│   ├── train_transformer.py    # fine-tuning with Hugging Face Trainer
│   └── compare.py              # comparison table and charts
├── notebooks/
│   ├── 01_eda.ipynb            # exploring the data
│   ├── 02_preprocessing.ipynb  # testing the cleaning step
│   └── 03_error_analysis.ipynb # reading the mistakes
├── results/
│   ├── metrics/                # one JSON per run
│   ├── figures/                # all charts
│   └── comparison.md / .csv    # generated results table
├── requirements.txt            # local (CPU)
└── requirements-transformer.txt# Colab (GPU)
```

## References

- Senevirathne, L., Demotte, P., Karunanayake, B., Munasinghe, U., & Ranathunga, S. (2020). *Sentiment Analysis for Sinhala Language using Deep Learning Techniques.* [arXiv:2011.07280](https://arxiv.org/abs/2011.07280)
- Conneau, A., et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-R). ACL 2020.
- Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
- Dhananjaya, V., et al. (2022). *BERTifying Sinhala: A Comprehensive Analysis of Pre-trained Language Models for Sinhala Text Classification* (SinBERT). LREC 2022.

## License

The code is released under the [MIT License](LICENSE). The dataset is **not** included and is not covered by this license; see [Dataset](#dataset).