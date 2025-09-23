# src/train.py
import re
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
import matplotlib.pyplot as plt
import joblib

# DATA_PATH = "../data/sms_labled.csv"
DATA_PATH = "../data/sms_realistic_10000.csv"

IMBALANCED_PATH = "../data/sms_imbalanced.csv"

# -----------------------
# Feature extractor
# -----------------------
def extract_regex_features(text):
    t = text.lower()
    f_has_currency = bool(re.search(r'(rs|rupees|inr|₹)\s?[0-9,]+(?:\.\d{1,2})?', t))
    f_has_debit_word = bool(re.search(r'\b(debit|debited|paid|purchase|purchased|sent|spent|deducted|withdrawn)\b', t))
    f_has_credit_word = bool(re.search(r'\b(credit|credited|refund|refunded|salary)\b', t))
    f_has_upi = bool(re.search(r'\b(upi|txn|utr|ref|txn|bank|card|transaction id|txnid)\b', t))
    return [int(f_has_currency), int(f_has_debit_word), int(f_has_credit_word), int(f_has_upi)]

# -----------------------
# External evaluation
# -----------------------
def evaluate_on_external(model, tfidf, path):
    df_ext = pd.read_csv(path)
    texts = df_ext['text'].astype(str).tolist()
    y_true = df_ext['label'].astype(int).values
    
    # TF-IDF transform
    X_tfidf = tfidf.transform(texts)
    
    # Regex features
    regex_feats = np.array([extract_regex_features(t) for t in texts])
    X = hstack([X_tfidf, csr_matrix(regex_feats)])
    
    # Predictions
    y_pred = model.predict(X)
    
    print(f"\n📊 Evaluation on {path}:")
    print(classification_report(y_true, y_pred, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))

# -----------------------
# Manual test
# -----------------------
def manual_test(model, tfidf):
    samples = [
        "Rs 1,250 debited from your A/c 4455 towards Amazon purchase",
        "Your OTP is 928374 for login",
        "Salary of Rs 25,000 credited to A/c 8899",
        "Payment of Rs 499 done at Zomato",
        "Refund of Rs 300 credited to your account",
        "Meeting at 6pm today, don’t be late!",
        "500 rupees is debited from your bhim wallet"
    ]

    X_samp_tfidf = tfidf.transform(samples)
    regex_feats = np.array([extract_regex_features(t) for t in samples])
    X_samp = hstack([X_samp_tfidf, csr_matrix(regex_feats)])

    preds = model.predict(X_samp)

    print("\n🔎 Manual SMS test:")
    for msg, pred in zip(samples, preds):
        print(f"{msg} → {'DEBIT' if pred==1 else 'NOT DEBIT'}")

# -----------------------
# Precision-Recall Curve
# -----------------------
def plot_precision_recall(model, X_test, y_test):
    probs = model.predict_proba(X_test)[:,1]  # probability of debit
    prec, rec, thresh = precision_recall_curve(y_test, probs)

    plt.figure(figsize=(6,4))
    plt.plot(thresh, prec[:-1], label="Precision")
    plt.plot(thresh, rec[:-1], label="Recall")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Precision-Recall vs Threshold")
    plt.legend()
    plt.grid(True)
    plt.show()

# -----------------------
# Main training pipeline
# -----------------------
def main():
    df = pd.read_csv(DATA_PATH)
    texts = df['text'].astype(str).tolist()
    y = df['label'].astype(int).values

    # TF-IDF (char n-grams are robust to noisy SMS)
    tfidf = TfidfVectorizer(analyzer='char', ngram_range=(3,5), max_features=20000)
    X_tfidf = tfidf.fit_transform(texts)

    # Regex features
    regex_feats = np.array([extract_regex_features(t) for t in texts])
    X = hstack([X_tfidf, csr_matrix(regex_feats)])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    # Logistic Regression with class_weight
    clf = LogisticRegression(max_iter=100000, class_weight='balanced', solver='liblinear')
    gs = GridSearchCV(clf, {'C':[0.01,0.1,1,10]}, cv=3, scoring='f1', n_jobs=2)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_

    # Evaluate on internal test split
    preds = best.predict(X_test)
    print("\n📊 Evaluation on internal validation set:")
    print(classification_report(y_test, preds, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    # Evaluate on imbalanced dataset
    evaluate_on_external(best, tfidf, IMBALANCED_PATH)

    # Manual test
    manual_test(best, tfidf)

    # Precision-Recall curve
    plot_precision_recall(best, X_test, y_test)

    # Save model and vectorizer
    joblib.dump(tfidf, "../model/tfidf.joblib")
    joblib.dump(best, "../model/lr_model.joblib")
    print("\n✅ Model and TF-IDF vectorizer saved in ../model/")

if __name__ == "__main__":
    main()
