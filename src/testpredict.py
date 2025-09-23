import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
import joblib
import re
from sklearn.metrics import classification_report, accuracy_score

# Paths
MODEL_PATH = "../model/lr_model.joblib"
VECTORIZER_PATH = "../model/tfidf.joblib"
TEST_DATA_PATH = "../data/sms_realistic_10000.csv"

# -----------------------
# Regex feature extractor
# -----------------------
def extract_regex_features(text):
    t = text.lower()
    f_has_currency = bool(re.search(r'(rs|inr|₹)\s?[0-9,]+(?:\.\d{1,2})?', t))
    f_has_debit_word = bool(re.search(r'\b(debit|debited|paid|purchase|purchased|spent|deducted|withdrawn)\b', t))
    f_has_credit_word = bool(re.search(r'\b(credit|credited|refund|refunded|salary)\b', t))
    f_has_upi = bool(re.search(r'\b(upi|txn|utr|ref|transaction id|txnid)\b', t))
    return [int(f_has_currency), int(f_has_debit_word), int(f_has_credit_word), int(f_has_upi)]

# -----------------------
# Load model and vectorizer
# -----------------------
model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VECTORIZER_PATH)

# -----------------------
# Load test data
# -----------------------
df_test = pd.read_csv(TEST_DATA_PATH)
texts = df_test['text'].astype(str).tolist()
y_true = df_test['label'].astype(int).values

# -----------------------
# Transform features
# -----------------------
X_tfidf = tfidf.transform(texts)
regex_feats = np.array([extract_regex_features(t) for t in texts])
X_test = hstack([X_tfidf, csr_matrix(regex_feats)])

# -----------------------
# Predict and evaluate
# -----------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("\nClassification Report:\n", classification_report(y_true, y_pred, digits=4))
