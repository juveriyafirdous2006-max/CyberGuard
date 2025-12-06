import pandas as pd

# Load your raw dataset (could be dataset.csv or combined batches)
df = pd.read_csv("data/dataset.csv", header=0, names=["text","label"], on_bad_lines='skip', encoding="utf-8")

# Remove rows where text or label is missing
df = df.dropna(subset=["text","label"])

# Make sure text is string and wrap it in quotes
df["text"] = df["text"].astype(str)

# Save cleaned, balanced CSV
df.to_csv("data/dataset_cleaned.csv", index=False, quoting=1)  # quoting=1 -> csv.QUOTE_ALL
print("Dataset cleaned and saved as dataset_cleaned.csv")