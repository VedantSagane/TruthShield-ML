# TruthShield — Resume-Ready ML Portfolio Prototype

A Streamlit application demonstrating two separate supervised-learning workflows:
1. News-text pattern classification: TF-IDF + Logistic Regression.
2. URL-structure pattern classification: engineered URL features + Random Forest.

## Features
- Interactive multi-page Streamlit dashboard
- Separate text and URL prediction modules
- Confidence/model-score display with clear interpretation notes
- Stratified holdout evaluation: accuracy, precision, recall, F1
- Confusion matrices and URL feature-importance chart
- CSV upload to replace demo datasets and retrain models during the app session
- Input validation, prediction history, downloadable evaluation CSVs
- Downloadable sample datasets

## Run on Windows
1. Extract this ZIP.
2. Install Python 3.10 or newer.
3. Double-click `run.bat`.
4. Wait for installation. Open `http://localhost:8501` if the browser does not open automatically.

Manual run:
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Dataset schemas
News CSV: `text,label`, with labels `real` and `fake`.
URL CSV: `url,label`, with labels `legitimate` and `phishing`.
The Dataset Studio validates the columns and minimum class examples.

## Critical limitations
The bundled datasets are small, hand-constructed illustrative examples, not independently collected real-world datasets. The URL classifier only examines URL text/structure; it does not visit websites, inspect page content, check DNS, certificate status, or query threat-intelligence services. The news classifier learns language patterns; it does not verify claims against trusted sources. Model confidence is not a probability that a claim is true or a URL is safe. High scores on the included data must not be represented as real-world accuracy.

For a genuinely strong research/placement portfolio, source larger representative datasets with documented provenance and licenses, deduplicate them, use time/source-aware or external test sets to reduce leakage, compare baselines, document class imbalance, and report limitations. Do not claim production deployment or real-world protection unless those are actually implemented and tested.

## Resume description — use after you run, test and understand it
**TruthShield — Fake News Text & Phishing URL Detection Lab | Python, NLP, Scikit-learn, Streamlit**
- Developed a dual-module machine-learning prototype for news-text pattern classification and URL-structure risk estimation.
- Implemented TF-IDF with Logistic Regression for text classification and engineered URL features with Random Forest.
- Built a Streamlit dashboard with stratified holdout metrics, confusion matrices, feature-importance visualization and prediction history.
- Added CSV dataset validation and session-based model retraining for user-provided labelled data.

State clearly that this is an educational prototype trained initially on illustrative sample datasets. Replace them with credible external datasets and validate generalization before making real-world performance claims.
