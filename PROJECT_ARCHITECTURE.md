# Project Architecture

```text
                 ┌──────────────────────┐
                 │   Streamlit UI       │
                 │ Overview / Modules   │
                 └──────────┬───────────┘
                            │
              ┌─────────────┴──────────────┐
              │                            │
      ┌───────▼────────┐           ┌───────▼────────┐
      │ News pipeline │           │ URL pipeline   │
      ├────────────────┤           ├────────────────┤
      │ Text input     │           │ URL input      │
      │ TF-IDF         │           │ Feature parsing│
      │ Logistic Reg.  │           │ Random Forest  │
      └───────┬────────┘           └───────┬────────┘
              │                            │
      ┌───────▼────────┐           ┌───────▼────────┐
      │ Class + score  │           │ Class + score  │
      └────────────────┘           └────────────────┘

      Dataset Studio → CSV validation → session model retraining
      Model Lab → holdout evaluation → metrics / confusion matrices
```

## Algorithms
- TF-IDF: maps token and bigram patterns to sparse numeric features.
- Logistic Regression: linear classifier for news-text labels.
- URL feature engineering: extracts length, punctuation, HTTPS indicator, IP-host indicator, subdomain count and selected lexical indicators.
- Random Forest: ensemble classifier for URL-structure features.

## Evaluation
The Model Lab creates a stratified 75/25 holdout split with a fixed random seed and reports accuracy, precision, recall, F1 and confusion matrix. This is a demonstration split, not an external validation benchmark.
