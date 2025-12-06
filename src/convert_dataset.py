import pandas as pd

def auto_label_spam(text):
    text = text.lower()
    job_keywords = ["job", "work", "hiring", "apply", "selected", "shortlisted", "vacancy", "interview"]
    invest_keywords = ["loan", "invest", "profit", "guarantee", "return", "double", "credit", "cash", "money"]
    if any(word in text for word in job_keywords):
        return "fake_job"
    elif any(word in text for word in invest_keywords):
        return "loan_investment_scam"
    else:
        return "fake_job"  # default

# Load SMSSpamCollection
df = pd.read_csv("data/SMSSpamCollection", sep="\t", names=["label", "text"])

# Convert labels
df["label"] = df["label"].map({
    "ham": "legitimate",
    "spam": None
})

# Auto-label spam rows
df.loc[df["label"].isna(), "label"] = df["text"].apply(auto_label_spam)

# Save final dataset
df.to_csv("data/dataset.csv", index=False)
print("dataset.csv created successfully!")