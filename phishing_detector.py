"""
Phishing Email Detection Model (Scikit-learn)

- Trains on a dataset of phishing and legitimate emails
- Extracts text (TF-IDF) and URL/keyword features
- Classifies emails as "Phishing" or "Safe"
- Displays accuracy, classification report and confusion matrix

Usage:
    python phishing_detector.py                      # uses built-in sample dataset
    python phishing_detector.py --data emails.csv    # CSV with columns: text,label
                                                     # label: 1/phishing/spam = Phishing, 0/ham/safe = Safe
Install:  pip install scikit-learn pandas numpy matplotlib scipy
"""
import re
import argparse
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# ----------------------------------------------------------------------
# 1. DATASET
# ----------------------------------------------------------------------
def build_sample_dataset(n=1000, seed=42):
    """Synthetic dataset so the project runs out of the box.
    Replace with a real dataset (e.g. Kaggle 'Phishing Email Dataset') via --data."""
    rng = random.Random(seed)
    brands = ["PayPal", "Amazon", "Netflix", "Microsoft", "Apple", "HDFC Bank", "SBI", "Google"]
    bad_domains = ["secure-{b}-login.com", "{b}-verify-account.net", "192.168.{x}.{y}",
                   "bit.ly/{r}", "update-{b}.xyz", "{b}.account-confirm.top", "tinyurl.com/{r}"]
    good_domains = ["{b}.com", "www.{b}.com", "support.{b}.com", "company.org", "university.edu"]
    phish_t = [
        "URGENT: Your {B} account has been suspended. Verify your password immediately at http://{u} or it will be closed!",
        "Dear customer, unusual activity detected. Confirm your identity and bank details now: http://{u}",
        "Congratulations! You won a $1000 gift card. Click http://{u} to claim your prize now!!!",
        "Security alert: your {B} login expired. Update your credentials here http://{u} within 24 hours.",
        "Final notice: payment failed. Click http://{u} to update billing information and avoid penalty.",
        "You have a pending refund. Provide your card number and OTP at http://{u} to receive it.",
    ]
    safe_t = [
        "Hi team, the meeting is rescheduled to 3 PM tomorrow. Agenda attached, see notes at https://{u}",
        "Your {B} order has shipped. Track your package at https://{u}. Thanks for shopping with us.",
        "Hello, please find the project report attached. Let me know if you have questions.",
        "Reminder: the quarterly review is on Friday. Documents are on the shared drive https://{u}",
        "Thanks for your payment. Your receipt for invoice #{x} is available at https://{u}",
        "Hi, lunch on Saturday? Also, here is the article I mentioned: https://{u}",
    ]
    rows = []
    for i in range(n):
        b = rng.choice(brands)
        fill = dict(B=b, b=b.lower().replace(" ", ""), x=rng.randint(1, 250), y=rng.randint(1, 250),
                    r="".join(rng.choices("abcdefghxyz123", k=6)))
        if i % 2 == 0:
            u = rng.choice(bad_domains).format(**fill)
            rows.append((rng.choice(phish_t).format(u=u, **{k: v for k, v in fill.items() if k != 'u'}), 1))
        else:
            u = rng.choice(good_domains).format(**fill)
            rows.append((rng.choice(safe_t).format(u=u, **{k: v for k, v in fill.items() if k != 'u'}), 0))
    return pd.DataFrame(rows, columns=["text", "label"]).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_dataset(path):
    df = pd.read_csv(path)
    df = df.rename(columns={c: c.lower() for c in df.columns})
    text_col = next(c for c in ["text", "email", "body", "email text", "message"] if c in df.columns)
    label_col = next(c for c in ["label", "class", "type", "email type", "target"] if c in df.columns)
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "label"]
    mapping = {"phishing": 1, "phishing email": 1, "spam": 1, "1": 1,
               "safe": 0, "safe email": 0, "ham": 0, "legitimate": 0, "0": 0}
    df["label"] = df["label"].astype(str).str.lower().str.strip().map(mapping)
    return df.dropna().astype({"label": int}).reset_index(drop=True)

# ----------------------------------------------------------------------
# 2. FEATURE EXTRACTION (URLs, keywords, etc.)
# ----------------------------------------------------------------------
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+|\b(?:bit\.ly|tinyurl\.com)/\S+", re.I)
IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
SHORTENERS = ("bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd")
SUSPICIOUS_TLDS = (".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".click", ".work")
KEYWORDS = ["urgent", "verify", "password", "suspend", "account", "login", "confirm", "bank",
            "click", "winner", "prize", "free", "otp", "credential", "expire", "immediately",
            "security alert", "update", "billing", "refund", "limited time", "final notice"]
FEATURE_NAMES = ["num_urls", "has_ip_url", "has_shortener", "has_at_symbol", "has_suspicious_tld",
                 "has_http_only", "max_url_len", "max_hyphens_in_url", "max_subdomains",
                 "keyword_count", "exclaim_count", "upper_ratio", "digit_ratio", "text_len"]

def extract_features(text):
    text = str(text)
    urls = URL_RE.findall(text)
    low = text.lower()
    max_len = max((len(u) for u in urls), default=0)
    hyphens = max((u.count("-") for u in urls), default=0)
    subs = max((max(u.split("/")[2 if "//" in u else 0].count(".") - 1, 0) if u else 0 for u in urls), default=0)
    letters = [c for c in text if c.isalpha()]
    return [
        len(urls),
        int(any(IP_RE.search(u) for u in urls)),
        int(any(s in u.lower() for u in urls for s in SHORTENERS)),
        int(any("@" in u for u in urls)),
        int(any(u.lower().split("/")[2 if "//" in u else 0].endswith(SUSPICIOUS_TLDS) or
                any(t + "/" in u.lower() for t in SUSPICIOUS_TLDS) for u in urls)),
        int(any(u.lower().startswith("http://") for u in urls)),
        max_len, hyphens, subs,
        sum(low.count(k) for k in KEYWORDS),
        text.count("!"),
        sum(c.isupper() for c in letters) / max(len(letters), 1),
        sum(c.isdigit() for c in text) / max(len(text), 1),
        len(text),
    ]

def clean_text(t):
    t = URL_RE.sub(" urltoken ", str(t).lower())
    return re.sub(r"[^a-z\s]", " ", t)

# ----------------------------------------------------------------------
# 3. TRAIN / EVALUATE
# ----------------------------------------------------------------------
def main(args):
    df = load_dataset(args.data) if args.data else build_sample_dataset()
    print(f"Dataset: {len(df)} emails | Phishing: {df.label.sum()} | Safe: {(df.label == 0).sum()}")
    if not args.data:
        print("(Using built-in synthetic sample data - pass --data your.csv for a real dataset)\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

    tfidf = TfidfVectorizer(preprocessor=clean_text, stop_words="english",
                            ngram_range=(1, 2), max_features=5000)
    scaler = StandardScaler()

    def featurize(texts, fit=False):
        num = np.array([extract_features(t) for t in texts], dtype=float)
        if fit:
            return hstack([tfidf.fit_transform(texts), csr_matrix(scaler.fit_transform(num))]).tocsr()
        return hstack([tfidf.transform(texts), csr_matrix(scaler.transform(num))]).tocsr()

    Xtr, Xte = featurize(X_train, fit=True), featurize(X_test)

    models = {"Logistic Regression": LogisticRegression(max_iter=1000),
              "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)}
    best_name, best_acc, best_model = None, -1, None
    for name, m in models.items():
        m.fit(Xtr, y_train)
        acc = accuracy_score(y_test, m.predict(Xte))
        print(f"{name:20s} accuracy: {acc:.4f}")
        if acc > best_acc:
            best_name, best_acc, best_model = name, acc, m

    pred = best_model.predict(Xte)
    print(f"\nBest model: {best_name}")
    print(f"Accuracy: {best_acc * 100:.2f}%\n")
    print(classification_report(y_test, pred, target_names=["Safe", "Phishing"]))
    cm = confusion_matrix(y_test, pred)
    print("Confusion Matrix:\n", cm)

    ConfusionMatrixDisplay(cm, display_labels=["Safe", "Phishing"]).plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name} (Accuracy {best_acc*100:.1f}%)")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    print("\nSaved confusion_matrix.png")

    # ---- Predict on new emails ----
    def classify(email):
        p = best_model.predict(featurize([email]))[0]
        return "Phishing" if p == 1 else "Safe"

    print("\n--- Demo predictions ---")
    demos = [
        "URGENT! Your account is suspended. Verify your password at http://secure-paypal-login.com now!!!",
        "Hi Sam, attaching the notes from today's meeting. See you Friday.",
        "You won a prize! Claim at http://192.168.4.20/claim and enter your bank details.",
    ]
    for d in demos:
        print(f"[{classify(d):8s}] {d[:80]}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV with columns text,label")
    main(ap.parse_args())
