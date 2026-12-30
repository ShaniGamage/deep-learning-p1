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
