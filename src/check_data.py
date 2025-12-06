import pandas as pd

df = pd.read_csv("data/dataset_cleaned.csv")
print("Class distribution:")
print(df['label'].value_counts())