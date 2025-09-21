# src/predict.py
import joblib
import re
import numpy as np
from scipy.sparse import hstack, csr_matrix

def extract_regex_features(text):
    t = text.lower()
    f_has_currency = bool(re.search(r'(rs|inr|₹)\s?[0-9,]+(?:\.\d{1,2})?', t))
    f_has_debit_word = bool(re.search(r'\b(debit|debited|paid|purchase|purchased|spent|deducted|withdrawn)\b', t))
    f_has_credit_word = bool(re.search(r'\b(credit|credited|refund|refunded|salary)\b', t))
    f_has_upi = bool(re.search(r'\b(upi|txn|utr|ref|transaction id|txnid)\b', t))
    return [int(f_has_currency), int(f_has_debit_word), int(f_has_credit_word), int(f_has_upi)]

tfidf = joblib.load("../model/tfidf.joblib")
clf = joblib.load("../model/lr_model.joblib")

def predict_single(text, threshold=0.5):
    X_tfidf = tfidf.transform([text])
    regex_feats = csr_matrix([extract_regex_features(text)])
    X = hstack([X_tfidf, regex_feats])
    prob = clf.predict_proba(X)[:,1][0]
    pred = 1 if prob >= threshold else 0
    return {"text": text, "prob": float(prob), "pred": int(pred)}

if __name__ == "__main__":
    examples = [
        "Rs 450 debited from your account",
        "Your cashback of Rs. 50 credited",
        "i guess 500 rupees will debit from your account",
    ]
    for e in examples:
        print(predict_single(e, threshold=0.75))
