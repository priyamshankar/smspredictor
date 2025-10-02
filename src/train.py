import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType

# ------------------------
# Load data
# ------------------------
df = pd.read_csv("../data/sms_realistic_10000.csv")
texts = df["text"].astype(str).tolist()
labels = df["label"].astype(int).tolist()

X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42)

# ------------------------
# Pipeline (TF-IDF + LogisticRegression)
# ------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(3,5), max_features=20000)),
    ("clf", LogisticRegression(solver="liblinear"))
])

pipeline.fit(X_train, y_train)

acc = pipeline.score(X_test, y_test)
print("Test accuracy:", acc)

# ------------------------
# Export to ONNX
# ------------------------
initial_type = [("input_text", StringTensorType([None, 1]))]

onnx_model = convert_sklearn(
    pipeline,
    initial_types=initial_type,
    target_opset=17,
    options={id(pipeline): {"zipmap": False}}
)

with open("../model/sms_model_textonly.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("✅ Exported ONNX model without RegexFeatures")
