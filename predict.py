"""
SMS Spam Classifier — Prediction Script (Task 5)
Usage:
    python predict.py "Free entry in 2 a weekly comp..."
    python predict.py   (interactive prompt)
"""

import sys
import os
import joblib
import features  # noqa: F401 — registers custom classes for joblib unpickling

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "model.joblib")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run  python train.py  first."
        )
    return joblib.load(MODEL_PATH)


def predict(text, pipeline=None):
    """
    Returns a dict:
        label       : 'spam' or 'ham'
        spam_prob   : float probability of spam
        ham_prob    : float probability of ham
        error       : str | None
    """
    if pipeline is None:
        pipeline = load_model()

    # Input validation
    if not isinstance(text, str):
        return {"label": None, "spam_prob": None, "ham_prob": None,
                "error": f"Input must be a string, got {type(text).__name__}"}
    if text.strip() == "":
        return {"label": None, "spam_prob": None, "ham_prob": None,
                "error": "Input is empty. Please provide an SMS message."}

    probs = pipeline.predict_proba([text])[0]
    # class order: 0=ham, 1=spam  (matches training encoding)
    ham_prob  = float(probs[0])
    spam_prob = float(probs[1])
    label = "spam" if spam_prob >= 0.5 else "ham"

    return {
        "label":     label,
        "spam_prob": round(spam_prob, 4),
        "ham_prob":  round(ham_prob, 4),
        "error":     None,
    }


def main():
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        print("SMS Spam Classifier — enter a message (Ctrl+C to exit):")
        try:
            text = input("> ").strip()
        except KeyboardInterrupt:
            print("\nAborted.")
            sys.exit(0)

    pipeline = load_model()
    result = predict(text, pipeline)

    if result["error"]:
        print(f"Error: {result['error']}")
        sys.exit(1)

    bar_len = 30
    spam_bar = "█" * round(result["spam_prob"] * bar_len)
    ham_bar  = "█" * round(result["ham_prob"] * bar_len)
    icon = "🚫" if result["label"] == "spam" else "✅"

    print(f"\n{'─' * 50}")
    print(f"  Prediction : {icon}  {result['label'].upper()}")
    print(f"  Spam prob  : {result['spam_prob']:.4f}  |{spam_bar:<{bar_len}}|")
    print(f"  Ham  prob  : {result['ham_prob']:.4f}  |{ham_bar:<{bar_len}}|")
    print(f"{'─' * 50}\n")


if __name__ == "__main__":
    main()
