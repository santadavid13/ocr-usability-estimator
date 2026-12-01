from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/labels.csv")
print(f"Loaded {len(df)} rows | Unique docs: {df['doc_name'].nunique()}")
print("\nUsability summary:")
print(df["usability"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(3))

# 70% train, 15% val, 15% test grouped by doc_name
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, temp_idx = next(gss1.split(df, groups=df["doc_name"]))
df["split"] = "train"

temp_df = df.iloc[temp_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_rel, test_rel = next(gss2.split(temp_df, groups=temp_df["doc_name"]))

df.iloc[temp_idx[val_rel], df.columns.get_loc("split")] = "val"
df.iloc[temp_idx[test_rel], df.columns.get_loc("split")] = "test"

df.to_csv("data/labels_split.csv", index=False)
print("\nSplit counts & mean usability:")
print(df.groupby("split")["usability"].agg(["count", "mean", "median"]).round(3))
