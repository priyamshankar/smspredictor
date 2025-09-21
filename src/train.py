# src/train.py
import re
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
import joblib

DATA_PATH = "../data/sms_labled.csv"

def extract_regex_features(text):
    t = text.lower()
    f_has_currency = bool(re.search(r'(rs|inr|₹)\s?[0-9,]+(?:\.\d{1,2})?', t))
    f_has_debit_word = bool(re.search(r'\b(debit|debited|paid|purchase|purchased|spent|deducted|withdrawn)\b', t))
    f_has_credit_word = bool(re.search(r'\b(credit|credited|refund|refunded|salary)\b', t))
    f_has_upi = bool(re.search(r'\b(upi|txn|utr|ref|transaction id|txnid)\b', t))
    return [int(f_has_currency), int(f_has_debit_word), int(f_has_credit_word), int(f_has_upi)]

def main():
    df = pd.read_csv(DATA_PATH)
    texts = df['text'].astype(str).tolist()
    y = df['label'].astype(int).values

    # TF-IDF (character n-grams are robust to noisy SMS)
    tfidf = TfidfVectorizer(analyzer='char', ngram_range=(3,5), max_features=20000)
    X_tfidf = tfidf.fit_transform(texts)

    # regex features matrix
    regex_feats = np.array([extract_regex_features(t) for t in texts])
    # convert to sparse and combine
    X = hstack([X_tfidf, csr_matrix(regex_feats)])

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    # Logistic Regression with class_weight to handle imbalance
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')
    # Optional: quick grid search for C
    gs = GridSearchCV(clf, {'C':[0.01,0.1,1,10]}, cv=3, scoring='f1', n_jobs=2)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_

    # Evaluate
    preds = best.predict(X_test)
    print("Classification report:\n", classification_report(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    # Save model and tfidf
    joblib.dump(tfidf, "../model/tfidf.joblib")
    joblib.dump(best, "../model/lr_model.joblib")
    print("Saved tfidf and model to models/")

if __name__ == "__main__":
    main()
