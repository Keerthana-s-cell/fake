import pandas as pd

true_df = pd.read_csv("True.csv")
fake_df = pd.read_csv("Fake.csv")

print("True News:", len(true_df))
print("Fake News:", len(fake_df))

print("\nTrue Dataset Columns:")
print(true_df.columns)

print("\nFake Dataset Columns:")
print(fake_df.columns)