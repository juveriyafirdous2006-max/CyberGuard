import joblib
from preprocess import clean_text
import numpy as np

# Load saved objects
model = joblib.load("models/best_model.pkl")
tfidf = joblib.load("models/tfidf.pkl")
le = joblib.load("models/label_encoder.pkl")

def predict_message(text):
    clean = clean_text(text)
    vec = tfidf.transform([clean])
    pred = model.predict(vec)[0]
    pred_proba = model.predict_proba(vec)[0]
    class_probs = dict(zip(le.classes_, np.round(pred_proba, 3)))
    return le.inverse_transform([pred])[0], class_probs

def cyberguard_chat():
    print(" Welcome to CyberGuard!")
    print("I can help you detect if a message is a fake job, loan scam, or legitimate.")
    print("Type 'quit' anytime to exit.\n")

    # Session log
    session_log = []

    # Ask initial question
    user_input = input("CyberGuard: What brings you here today?\nYou: ")
    if user_input.lower() == "quit":
        print("CyberGuard: Stay safe! Goodbye! ")
        return

    while True:
        # Predict message
        pred_class, class_probs = predict_message(user_input)

        # Flag low-confidence messages
        max_prob = max(class_probs.values())
        flag_msg = "⚠ Low confidence!" if max_prob < 0.5 else ""

        print(f"CyberGuard: Predicted message type → {pred_class} {flag_msg}")
        print(f"Class probabilities: {class_probs}\n")

        # Save to session log
        session_log.append({
            "message": user_input,
            "predicted_class": pred_class,
            "probabilities": class_probs,
            "flagged": max_prob < 0.5
        })

        # Ask next message
        user_input = input("CyberGuard: Any other message you want me to check?\nYou: ")
        if user_input.lower() == "quit":
            print("\nCyberGuard: Session Summary:")
            for i, entry in enumerate(session_log, 1):
                flag = "⚠" if entry["flagged"] else ""
                print(f"{i}. {entry['message']} → {entry['predicted_class']} {flag} | Probabilities: {entry['probabilities']}")
            print("\nCyberGuard: Stay safe! Goodbye! ")
            break

if __name__ == "__main__":
    cyberguard_chat()