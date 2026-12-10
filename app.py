from pathlib import Path
from urllib.parse import urlparse
import ipaddress
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE = Path(__file__).parent
DATA = BASE / "data"
st.set_page_config(page_title="TruthShield | ML Detection Lab", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.stApp { background: #0b1220; color: #eef4ff; }
section[data-testid="stSidebar"] { background: #111c30; }
.block-container { padding-top: 1.4rem; max-width: 1450px; }
.hero { padding: 1.45rem 1.6rem; border: 1px solid #34547d; border-radius: 18px;
        background: linear-gradient(115deg,#142b4b,#1e4976); margin-bottom: 1.2rem; }
.hero p { color: #d7e7fa; margin-bottom: 0; }
div[data-testid="stMetric"] { background: #17263b !important; border: 1px solid #344a66;
    border-radius: 13px; padding: 14px; }
div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"],
div[data-testid="stMetricLabel"] p { color: #f2f7ff !important; }
div[data-testid="stDataFrame"] { border: 1px solid #334760; border-radius: 10px; }
.note { background: #17263b; border-left: 4px solid #55a6e8; padding: 12px 15px;
        border-radius: 8px; color: #dceaff; }
.warning { background: #332817; border-left: 4px solid #e6ad45; padding: 12px 15px;
           border-radius: 8px; color: #ffedc9; }
h1,h2,h3 { color: #f4f8ff; }
</style>
""", unsafe_allow_html=True)

NEWS_LABELS = {"real", "fake"}
URL_LABELS = {"legitimate", "phishing"}
URL_FEATURES = ["url_length","host_length","dot_count","hyphen_count","at_count",
                "question_count","equals_count","slash_count","digit_count","has_ip",
                "https","subdomain_count","suspicious_word_count","has_punycode","has_port"]

def read_defaults():
    return (pd.read_csv(DATA / "news_training_sample.csv"),
            pd.read_csv(DATA / "url_training_sample.csv"))

def validate_news(df):
    if not {"text","label"}.issubset(df.columns):
        raise ValueError("News CSV must contain columns: text,label")
    df = df[["text","label"]].dropna().copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df.text.str.len() > 10]
    if not NEWS_LABELS.issubset(set(df.label)):
        raise ValueError("News labels must include both 'real' and 'fake'.")
    if df.label.value_counts().min() < 4:
        raise ValueError("Please provide at least 4 examples for each news class.")
    return df

def validate_urls(df):
    if not {"url","label"}.issubset(df.columns):
        raise ValueError("URL CSV must contain columns: url,label")
    df = df[["url","label"]].dropna().copy()
    df["url"] = df["url"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df.url.str.len() > 4]
    if not URL_LABELS.issubset(set(df.label)):
        raise ValueError("URL labels must include both 'legitimate' and 'phishing'.")
    if df.label.value_counts().min() < 4:
        raise ValueError("Please provide at least 4 examples for each URL class.")
    return df

def extract_url_features(value):
    raw = value.strip()
    candidate = raw if "://" in raw else "http://" + raw
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0
    suspicious = ["login","verify","update","secure","account","password","bank",
                  "wallet","confirm","prize","free","kyc","signin","support"]
    try:
        has_port = int(parsed.port is not None)
    except ValueError:
        has_port = 1
    return {
        "url_length": len(raw), "host_length": len(host), "dot_count": raw.count("."),
        "hyphen_count": raw.count("-"), "at_count": raw.count("@"),
        "question_count": raw.count("?"), "equals_count": raw.count("="),
        "slash_count": raw.count("/"), "digit_count": sum(c.isdigit() for c in raw),
        "has_ip": is_ip, "https": int(parsed.scheme.lower() == "https"),
        "subdomain_count": max(0, len(host.split("."))-2),
        "suspicious_word_count": sum(word in raw.lower() for word in suspicious),
        "has_punycode": int("xn--" in host), "has_port": has_port
    }

def make_news_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english",
                                  max_features=10000, min_df=1, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced",
                                          random_state=42))
    ])

def train_models(news_df, url_df):
    news_model = make_news_pipeline()
    news_model.fit(news_df.text, news_df.label)
    ux = pd.DataFrame([extract_url_features(u) for u in url_df.url])[URL_FEATURES]
    url_model = RandomForestClassifier(n_estimators=250, max_depth=10,
                                       min_samples_leaf=1, class_weight="balanced",
                                       random_state=42)
    url_model.fit(ux, url_df.label)
    return news_model, url_model

def score_model(y_true, y_pred, positive_label):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
    }

def evaluate_news(df):
    train, test = train_test_split(df, test_size=0.25, random_state=42, stratify=df.label)
    model = make_news_pipeline()
    model.fit(train.text, train.label)
    pred = model.predict(test.text)
    return score_model(test.label, pred, "fake"), confusion_matrix(test.label, pred, labels=["real","fake"]), test, pred

def evaluate_urls(df):
    features = pd.DataFrame([extract_url_features(u) for u in df.url])[URL_FEATURES]
    train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.25,
                                           random_state=42, stratify=df.label)
    model = RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=1,
                                   class_weight="balanced", random_state=42)
    model.fit(features.iloc[train_idx], df.label.iloc[train_idx])
    pred = model.predict(features.iloc[test_idx])
    return score_model(df.label.iloc[test_idx], pred, "phishing"), \
           confusion_matrix(df.label.iloc[test_idx], pred, labels=["legitimate","phishing"]), \
           df.iloc[test_idx], pred, model

if "news_df" not in st.session_state:
    n, u = read_defaults()
    st.session_state.news_df = validate_news(n)
    st.session_state.url_df = validate_urls(u)
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.title("🛡️ TruthShield")
    st.caption("Fake-news text & phishing-URL ML prototype")
    page = st.radio("Navigation", ["Overview", "Fake News Analysis",
                                   "Phishing URL Check", "Model Lab", "Dataset Studio"])
    st.divider()
    st.caption("Local educational prototype · no external link is opened.")

news_df = st.session_state.news_df
url_df = st.session_state.url_df
news_model, url_model = train_models(news_df, url_df)

st.markdown('<div class="hero"><h1>TruthShield Detection Lab</h1><p>Two independent machine-learning workflows for text-pattern analysis and URL-structure risk estimation.</p></div>', unsafe_allow_html=True)

if page == "Overview":
    st.subheader("Project overview")
    a,b,c,d = st.columns(4)
    a.metric("ML modules", "2")
    b.metric("News records", len(news_df))
    c.metric("URL records", len(url_df))
    d.metric("Algorithms", "2")
    left,right = st.columns(2)
    with left:
        st.markdown("### 📰 Fake News Text Classifier")
        st.write("TF-IDF converts text into numeric features. Logistic Regression learns patterns from labelled examples.")
        st.code("Article text → TF-IDF → Logistic Regression → class + score", language="text")
    with right:
        st.markdown("### 🔗 Phishing URL Pattern Classifier")
        st.write("URL parsing extracts structural signals. Random Forest estimates which training class the URL resembles.")
        st.code("URL → feature extraction → Random Forest → class + score", language="text")
    st.markdown("### Engineering features")
    st.write("Train/test evaluation · precision/recall/F1 · confusion matrices · CSV dataset upload · input validation · prediction history · downloadable evaluation reports")
    st.markdown('<div class="warning"><b>Research limitation:</b> Bundled CSVs are small, hand-constructed teaching examples. They are not representative real-world datasets. High scores on them do not establish real-world detection performance.</div>', unsafe_allow_html=True)

elif page == "Fake News Analysis":
    st.subheader("📰 Fake News Text Analysis")
    st.write("Paste a headline or article excerpt. The model classifies language patterns learned from the selected labelled dataset.")
    article = st.text_area("News text", height=190, placeholder="Paste a headline or article excerpt...")
    if st.button("Analyze text", type="primary"):
        if len(article.strip()) < 25:
            st.error("Enter at least 25 characters.")
        else:
            probs = news_model.predict_proba([article.strip()])[0]
            idx = int(np.argmax(probs)); label = news_model.classes_[idx]; confidence = float(probs[idx])
            if label == "fake":
                st.error(f"Model output: FAKE-LIKE · model score {confidence:.1%}")
            else:
                st.success(f"Model output: REAL-LIKE · model score {confidence:.1%}")
            st.progress(confidence)
            st.caption("This score reflects model confidence in a learned text pattern, not the truth probability of the claim.")
            st.session_state.history.insert(0, {"Module":"News","Input":article[:100],
                                                "Prediction":label,"Model score":confidence})
    with st.expander("Try a sample text"):
        st.write("The education board released the examination timetable and instructions for registered students.")
        st.write("A viral post claims one kitchen powder cures every disease overnight, with no evidence.")

elif page == "Phishing URL Check":
    st.subheader("🔗 Phishing URL Pattern Check")
    st.write("Enter a URL as text. The application does not visit, resolve, or download anything from it.")
    url = st.text_input("URL", placeholder="https://example.org/account")
    if st.button("Analyze URL", type="primary"):
        if len(url.strip()) < 5 or re.search(r"\s", url.strip()):
            st.error("Enter a URL without spaces.")
        else:
            probs = url_model.predict_proba(pd.DataFrame([extract_url_features(url)])[URL_FEATURES])[0]
            idx = int(np.argmax(probs)); label = url_model.classes_[idx]; confidence = float(probs[idx])
            if label == "phishing":
                st.error(f"Model output: PHISHING-LIKE · model score {confidence:.1%}")
            else:
                st.success(f"Model output: LEGITIMATE-LIKE · model score {confidence:.1%}")
            st.progress(confidence)
            st.caption("This is a structural pattern estimate, not a live domain-reputation or malware scan.")
            feat = pd.DataFrame([extract_url_features(url)]).T.reset_index()
            feat.columns = ["Extracted feature","Value"]
            st.dataframe(feat, use_container_width=True, hide_index=True)
            st.session_state.history.insert(0, {"Module":"URL","Input":url[:100],
                                                "Prediction":label,"Model score":confidence})

elif page == "Model Lab":
    st.subheader("🧪 Model Lab & Evaluation")
    st.markdown('<div class="warning">Metrics are calculated on a stratified holdout split from the currently loaded CSV. The bundled sample data is synthetic/illustrative, so these scores are only a pipeline demonstration.</div>', unsafe_allow_html=True)
    nm, ncm, ntest, npred = evaluate_news(news_df)
    um, ucm, utest, upred, url_eval_model = evaluate_urls(url_df)
    left,right = st.columns(2)
    with left:
        st.markdown("### News · TF-IDF + Logistic Regression")
        m1,m2 = st.columns(2); m1.metric("Accuracy", f"{nm['Accuracy']:.1%}"); m2.metric("Precision", f"{nm['Precision']:.2f}")
        m3,m4 = st.columns(2); m3.metric("Recall", f"{nm['Recall']:.2f}"); m4.metric("F1 Score", f"{nm['F1 Score']:.2f}")
        st.plotly_chart(px.imshow(ncm, text_auto=True, x=["Predicted real","Predicted fake"],
                                  y=["Actual real","Actual fake"], title="News confusion matrix",
                                  color_continuous_scale="Blues"), use_container_width=True)
        st.download_button("Download news evaluation CSV",
            pd.DataFrame({"actual":ntest.label.values,"predicted":npred}).to_csv(index=False),
            "news_evaluation.csv","text/csv")
    with right:
        st.markdown("### URL · Random Forest")
        m1,m2 = st.columns(2); m1.metric("Accuracy", f"{um['Accuracy']:.1%}"); m2.metric("Precision", f"{um['Precision']:.2f}")
        m3,m4 = st.columns(2); m3.metric("Recall", f"{um['Recall']:.2f}"); m4.metric("F1 Score", f"{um['F1 Score']:.2f}")
        st.plotly_chart(px.imshow(ucm, text_auto=True, x=["Predicted legitimate","Predicted phishing"],
                                  y=["Actual legitimate","Actual phishing"], title="URL confusion matrix",
                                  color_continuous_scale="Blues"), use_container_width=True)
        st.download_button("Download URL evaluation CSV",
            pd.DataFrame({"actual":utest.label.values,"predicted":upred}).to_csv(index=False),
            "url_evaluation.csv","text/csv")
    st.markdown("### URL feature importance")
    importances = pd.DataFrame({"Feature":URL_FEATURES,"Importance":url_eval_model.feature_importances_})
    importances = importances.sort_values("Importance",ascending=False).head(10)
    st.plotly_chart(px.bar(importances,x="Importance",y="Feature",orientation="h",
                            title="Top URL features in the Random Forest model"),use_container_width=True)
    st.caption("Holdout results from small synthetic examples are not evidence of generalization. Use larger, independently sourced and properly licensed datasets before making performance claims.")

elif page == "Dataset Studio":
    st.subheader("📂 Dataset Studio")
    st.write("Replace the illustrative data with a labelled CSV that you have permission to use. Uploads are processed in this running app session.")
    st.markdown("**News CSV format:** `text,label` where label is `real` or `fake`.")
    news_file = st.file_uploader("Upload labelled news CSV", type=["csv"], key="news_upload")
    if news_file is not None and st.button("Load news dataset"):
        try:
            st.session_state.news_df = validate_news(pd.read_csv(news_file))
            st.success(f"Loaded {len(st.session_state.news_df)} news records. The news model will retrain on this data.")
            st.rerun()
        except Exception as e:
            st.error(str(e))
    st.divider()
    st.markdown("**URL CSV format:** `url,label` where label is `legitimate` or `phishing`.")
    url_file = st.file_uploader("Upload labelled URL CSV", type=["csv"], key="url_upload")
    if url_file is not None and st.button("Load URL dataset"):
        try:
            st.session_state.url_df = validate_urls(pd.read_csv(url_file))
            st.success(f"Loaded {len(st.session_state.url_df)} URL records. The URL model will retrain on this data.")
            st.rerun()
        except Exception as e:
            st.error(str(e))
    x,y = st.columns(2)
    x.metric("Current news records",len(st.session_state.news_df))
    y.metric("Current URL records",len(st.session_state.url_df))
    st.download_button("Download sample news CSV", st.session_state.news_df.to_csv(index=False),
                       "news_training_sample.csv","text/csv")
    st.download_button("Download sample URL CSV", st.session_state.url_df.to_csv(index=False),
                       "url_training_sample.csv","text/csv")
    if st.button("Restore bundled demo datasets"):
        n,u = read_defaults()
        st.session_state.news_df = validate_news(n); st.session_state.url_df = validate_urls(u)
        st.success("Bundled demonstration datasets restored.")
        st.rerun()

st.divider()
st.subheader("Session prediction history")
if st.session_state.history:
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    if st.button("Clear session history"):
        st.session_state.history = []
        st.rerun()
else:
    st.caption("Predictions made during this browser session appear here.")
st.caption("Educational prototype only. Never rely on this model alone to decide whether a claim is true or a website is safe.")
