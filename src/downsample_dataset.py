import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("data/dataset_cleaned.csv", quotechar='"')

# Separate classes
legit = df[df['label'] == 'legitimate']
fake_job = df[df['label'] == 'fake_job']
loan = df[df['label'] == 'loan_investment_scam']

# Downsample legitimate messages
legit_downsampled = legit.sample(n=600, random_state=42)  # reduce to 600

# Combine all classes
df_balanced = pd.concat([legit_downsampled, fake_job, loan])

# Shuffle dataset
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Save balanced dataset
df_balanced.to_csv("data/dataset_balanced.csv", index=False, quotechar='"')
print("Balanced dataset saved as dataset_balanced.csv")