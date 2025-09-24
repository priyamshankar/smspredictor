# src/predict_tf_custom.py
import tensorflow as tf
from train import RegexFeatures  # import the registered custom layer


MODEL_PATH = "../model/sms_model_tf.keras"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("✅ Model loaded:", MODEL_PATH)

def predict_single(model, texts, threshold=0.7):
    probs = model.predict(tf.constant(texts, dtype=tf.string), verbose=0).flatten()
    return [{"text": t, "prob": float(p), "pred": int(p >= threshold)} for t, p in zip(texts, probs)]


if __name__ == "__main__":
    examples = [
        "Rs 2500 debited from your account ending 1234 at Amazon",
        "Your OTP is 987654",
        "Salary of Rs 45,000 credited to your account",
        "Payment of Rs 599 to Swiggy has been processed",
        "Refund of Rs 400 credited to your wallet",
        "Meeting at 6pm today, don’t be late!"
    ]

    predictions = predict_sms(examples)
    for p in predictions:
        print(p)
