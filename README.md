
markdown
# CyberGuard

![Python](https://img.shields.io/badge/python-3.10-blue)
![License](https://img.shields.io/badge/license-MIT-green)

CyberGuard is an interactive Python chatbot that detects whether a message is a fake job, loan/investment scam, or legitimate.  

It uses TF-IDF vectorization and Logistic Regression for classification and provides class probabilities for confidence levels.

---

## Features

- Interactive chatbot interface
- Detects fake job postings and loan/investment scams
- Shows probability for each class
- Works with small or large datasets
- Easy to extend with new message types

---

## Folder Structure



CyberGuard/
├── data/                  # CSV datasets
├── src/                   # Source code
├── models/                # Saved models
├── requirements.txt       # Dependencies
└── README.md

`

---

## Installation

1. Clone the repository:

bash
git clone https://github.com/FIRDOUS_jahan_begum345/CyberGuard.git
cd CyberGuard
`

2. Create a virtual environment:

bash
python -m venv venv
venv\Scripts\activate      # Windows
# or
source venv/bin/activate   # Mac/Linux


3. Install dependencies:

bash
pip install -r requirements.txt


---

## Usage

1. Train the model:

bash
python src/train_models.py


2. Run CyberGuard chatbot:

bash
python src/predict.py


---

## Example Interaction


You: Pay 500 to confirm your job interview
CyberGuard: Predicted message type → fake_job
Class probabilities: {'fake_job': 0.41, 'legitimate': 0.35, 'loan_investment_scam': 0.23}

You: Invest 2000 today,get 15000 tomorrow
CyberGuard: Predicted message type → loan_investment_scam
Class probabilities: {'fake_job': 0.19, 'legitimate': 0.21, 'loan_investment_scam': 0.60}


---

## License

This project is licensed under the MIT License.

`