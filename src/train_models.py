import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib
from preprocess import clean_text

# -------------------------------
#  Fake job examples
# -------------------------------
fake_job_messages = [
    "Pay 500 to confirm your job interview",
    "Your interview is scheduled tomorrow",
    "Submit 1000 for ID verification",
    "Job offer waiting, pay registration fee",
    "Congratulations! You are shortlisted, pay 300 to proceed",
    "Complete registration to accept your job",
    "Send 200 for your Amazon job ID",
    "You have been selected for a high-paying work from home job",
    "Immediate joining, pay 500 for verification",
    "Your resume looks impressive, pay 100 to unlock details"
] * 5  # Repeat to make ~50 examples

df_fake_job = pd.DataFrame({'text': fake_job_messages, 'label': ['fake_job']*len(fake_job_messages)})

# -------------------------------
#  Loan/investment scam examples
# -------------------------------
loan_messages = [
    "Invest 2000 today, get 15000 tomorrow guaranteed",
    "Earn 10% daily returns by investing 3000 now",
    "Quick loan approval in 24 hours. Pay 500 processing fee",
    "Double your money with this investment scheme",
    "Limited offer: invest 5000 and get 20000 in 7 days",
    "Get instant personal loan, no credit check needed",
    "Earn 500 per day by investing small amounts online",
    "Fast cash loan approved within 24 hours",
    "Invest 1000 and make 5000 in one week",
    "Special investment offer: guaranteed returns in 3 days"
] * 5  # Repeat to make ~50 examples

df_loan = pd.DataFrame({'text': loan_messages, 'label': ['loan_investment_scam']*len(loan_messages)})

# -------------------------------
#  Short legitimate messages
# -------------------------------
legit_messages = [
    "See you tomorrow",
    "Can we meet at 5 PM?",
    "Lunch at 1?",
    "I'm on my way",
    "Thank you for your help",
    "Please call me back",
    "Happy birthday!",
    "Are you free tonight?",
    "Let's catch up later",
    "Meeting rescheduled to Monday"
  "Your interview is scheduled tomorrow"
] * 5  # Repeat to make ~50 examples

df_legit = pd.DataFrame({'text': legit_messages, 'label': ['legitimate']*len(legit_messages)})

# -------------------------------
#  Combine all classes
# -------------------------------
df_combined = pd.concat([df_fake_job, df_loan, df_legit], ignore_index=True)

# -------------------------------
#  Clean text
# -------------------------------
df_combined['clean_text'] = df_combined['text'].apply(clean_text)

# -------------------------------
# Encode labels
# -------------------------------
le = LabelEncoder()
df_combined['label_num'] = le.fit_transform(df_combined['label'])

# -------------------------------
# Features and labels
# -------------------------------
X = df_combined['clean_text']
y = df_combined['label_num']

# -------------------------------
#  TF-IDF vectorization with n-grams (1,2)
# -------------------------------
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_vec = tfidf.fit_transform(X)

# -------------------------------
#  Split train-test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Train Logistic Regression
# -------------------------------
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# -------------------------------
# Evaluate
# -------------------------------
preds = model.predict(X_test)
print(classification_report(y_test, preds, target_names=le.classes_))

# -------------------------------
# Save objects
# -------------------------------
joblib.dump(model, "models/best_model.pkl")
joblib.dump(tfidf, "models/tfidf.pkl")
joblib.dump(le, "models/label_encoder.pkl")
print(" 3-class balanced model trained and saved successfully!")

