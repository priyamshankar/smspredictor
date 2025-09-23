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
        "Dear UPI User, UPI AutoPay for GOOGLE INDIA DIGITAL SERVICES PVT LTD debit of Rs.89.00 is scheduled on .19/07/25, 4928bc025d3643b68b7569ac6891f183@okaxis. Please ensure sufficient balance in your account. -SBI",
        "Dear UPI user A/C X6926 debited by 60.0 on date 28Jul25 trf to SHIZEN BLISS LAB Refno 176664502095. If not u? call 1800111109. -SBI",
        "Sent Rs.236.00 From HDFC Bank A/C *7061 To CRED Club On 30/07/25 Ref 557726192780 Not You? Call 18002586161/SMS BLOCK UPI to 7308080808",
        "Sent Rs.15617.41 From HDFC Bank A/C *7061 To StanzaLiving On 02/08/25 Ref 521445275912 Not You? Call 18002586161/SMS BLOCK UPI to 7308080808",
        "E-Mandate!Rs.199.00 will be deducted on 08/08/25, 00:00:00 For NETFLIX COM mandate UMN 17491e38d39a296ee063e8eee20aaaa9@okhdfcbank Maintain Balance -HDFC Bank ",
        "Txn Rs.131.60 On HDFC Bank Card 9569 At 2306666639187-01@jiopay by UPI 785516412415 On 29-08 Not You? Call 18002586161/SMS BLOCK CC 9569 to 7308080808",
        "Spent Rs.9959 On HDFC Bank Card 3131 At IBIBOGRO4609365 03M On 2025-08-23:22:27:57.Not You? To Block+Reissue Call 18002586161/SMS BLOCK CC 3131 to 7308080808",
        "Sent Rs.49405.00 From HDFC Bank A/C *7061 To CRED Club On 28/08/25 Ref 560605934933 Not You? Call 18002586161/SMS BLOCK UPI to 7308080808 ",
        "Sent Rs.60.00 From HDFC Bank A/C *7061 To PRASHANTH B V On 22/09/25 Ref 540649172655 Not You? Call 18002586161/SMS BLOCK UPI to 7308080808",
        "Dear Priyam, your payment for Karagiri order KWIK007HRUQP4776314 could not be completed. Any amount if debited will get refunded within 4-7 days.Powered by Gokwik!",
        
    ]
    for e in examples:
        print(predict_single(e, threshold=0.75))
