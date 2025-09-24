# src/train_tf_native_fixed.py
import tensorflow as tf
import numpy as np
import pandas as pd
import re

# -----------------------
# Load dataset
# -----------------------
DATA_PATH = "../data/sms_realistic_10000.csv"
df = pd.read_csv(DATA_PATH)
texts = df['text'].astype(str).tolist()
labels = df['label'].astype(float).tolist()

texts_tf = tf.constant(texts, dtype=tf.string)
labels_tf = tf.constant(labels, dtype=tf.float32)

# -----------------------
# Regex features layer
# -----------------------
class RegexFeatures(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        # inputs: batch of strings
        def py_regex(text):
            t = text.numpy().decode("utf-8").lower()
            f_has_currency = 1.0 if any(x in t for x in ["rs","₹","inr"]) else 0.0
            f_has_debit_word = 1.0 if any(x in t for x in ["debit","debited","paid","purchase","spent","sent","deducted","withdrawn"]) else 0.0
            f_has_credit_word = 1.0 if any(x in t for x in ["credit","credited","refund","refunded","salary"]) else 0.0
            f_has_upi = 1.0 if any(x in t for x in ["upi","txn","transaction id","txnid"]) else 0.0
            # Return as 1D numpy array
            return np.array([f_has_currency, f_has_debit_word, f_has_credit_word, f_has_upi], dtype=np.float32)

        # tf.map_fn over batch
        features = tf.map_fn(
            lambda x: tf.py_function(func=py_regex, inp=[x], Tout=tf.float32),
            inputs,
            dtype=tf.float32
        )

        # FIX: reshape to (batch_size, 4)
        features = tf.reshape(features, (-1, 4))
        return features


# -----------------------
# TextVectorization layer (TF-IDF style)
# -----------------------
max_features = 20000
vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=max_features,
    output_mode="tf_idf",
    ngrams=(3,5)
)
vectorizer.adapt(texts_tf)

# -----------------------
# Build the model
# -----------------------
inputs = tf.keras.Input(shape=(), dtype=tf.string)

x_text = vectorizer(inputs)          # TF-IDF features
x_regex = RegexFeatures()(inputs)    # Regex features

x = tf.keras.layers.Concatenate()([x_text, x_regex])
x = tf.keras.layers.Dense(64, activation="relu")(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

model = tf.keras.Model(inputs=inputs, outputs=outputs)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# -----------------------
# Train
# -----------------------
model.fit(
    x=texts_tf,
    y=labels_tf,
    batch_size=32,
    epochs=5,
    validation_split=0.2
)

# -----------------------
# Save Keras model
# -----------------------
model.save("../model/sms_model_tf.keras")
print("✅ Model saved as sms_model_tf.keras")

# -----------------------
# Convert to TFLite
# -----------------------
# converter = tf.lite.TFLiteConverter.from_keras_model(model)
# tflite_model = converter.convert()
# with open("../model/sms_model.tflite", "wb") as f:
#     f.write(tflite_model)
# print("✅ TFLite model saved as sms_model.tflite")

# -----------------------
# Manual testing
# -----------------------
def predict_single(model, texts, threshold=0.7):
    probs = model.predict(tf.constant(texts, dtype=tf.string), verbose=0).flatten()
    return [{"text": t, "prob": float(p), "pred": int(p >= threshold)} for t, p in zip(texts, probs)]

examples = [
    "Rs 2500 debited from your account ending 1234 at Amazon",
    "Your OTP is 987654",
    "Salary of Rs 45,000 credited to your account",
    "Payment of Rs 599 to Swiggy has been processed",
    "Refund of Rs 400 credited to your wallet",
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

results = predict_single(model, examples)
for r in results:
    print(r)
