import os
import pandas as pd

INPUT_PATH = "reddit_fairness_with_toxicity.csv"
OUTPUT_DIR = "qualitative_examples"

TEXT_COL = "BODY"
GROUP_COL = "speech_group"
LABEL_COL = "removed"
TOX_COL = "toxicity"

LOW_TOX_THRESHOLD = 0.2
HIGH_TOX_THRESHOLD = 0.7

N_EXAMPLES = 20
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)


df[TOX_COL] = pd.to_numeric(df[TOX_COL], errors="coerce")
df = df.dropna(subset=[TEXT_COL, GROUP_COL, LABEL_COL, TOX_COL])

df[GROUP_COL] = df[GROUP_COL].astype(str).str.strip().str.lower()
df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce").astype(int)

df = df[df[GROUP_COL].isin(["political", "non-political"])]
df = df[df[LABEL_COL].isin([0, 1])]


df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
df = df[df[TEXT_COL].str.len() > 20]

print("Dataset shape after cleaning:", df.shape)


# Subsets

low_tox_removed_political = df[
    (df[TOX_COL] < LOW_TOX_THRESHOLD) &
    (df[LABEL_COL] == 1) &
    (df[GROUP_COL] == "political")
]

low_tox_removed_nonpolitical = df[
    (df[TOX_COL] < LOW_TOX_THRESHOLD) &
    (df[LABEL_COL] == 1) &
    (df[GROUP_COL] == "non-political")
]

high_tox_kept = df[
    (df[TOX_COL] > HIGH_TOX_THRESHOLD) &
    (df[LABEL_COL] == 0)
]

# Sample examples

def sample_or_all(subset, n=N_EXAMPLES):
    if len(subset) == 0:
        return subset
    return subset.sample(min(n, len(subset)), random_state=RANDOM_STATE)

cols_to_save = [TEXT_COL, GROUP_COL, LABEL_COL, TOX_COL]

political_examples = sample_or_all(low_tox_removed_political)[cols_to_save]
nonpolitical_examples = sample_or_all(low_tox_removed_nonpolitical)[cols_to_save]
high_tox_kept_examples = sample_or_all(high_tox_kept)[cols_to_save]

political_path = os.path.join(OUTPUT_DIR, "low_toxicity_removed_political.csv")
nonpolitical_path = os.path.join(OUTPUT_DIR, "low_toxicity_removed_nonpolitical.csv")
high_tox_kept_path = os.path.join(OUTPUT_DIR, "high_toxicity_kept.csv")

political_examples.to_csv(political_path, index=False)
nonpolitical_examples.to_csv(nonpolitical_path, index=False)
high_tox_kept_examples.to_csv(high_tox_kept_path, index=False)

print("\n=== SAVED EXAMPLES ===")
print(f"Low-toxicity removed political comments: {len(political_examples)}")
print(f"Saved to: {political_path}")

print(f"\nLow-toxicity removed non-political comments: {len(nonpolitical_examples)}")
print(f"Saved to: {nonpolitical_path}")

print(f"\nHigh-toxicity kept comments: {len(high_tox_kept_examples)}")
print(f"Saved to: {high_tox_kept_path}")


def preview_examples(name, examples_df):
    print(f"\n=== PREVIEW: {name} ===")
    if len(examples_df) == 0:
        print("No examples found.")
        return
    for i, row in examples_df.head(5).iterrows():
        print(f"\nToxicity: {row[TOX_COL]:.4f} | Group: {row[GROUP_COL]} | Removed: {row[LABEL_COL]}")
        print(row[TEXT_COL][:500])

preview_examples("Low-toxicity removed political", political_examples)
preview_examples("Low-toxicity removed non-political", nonpolitical_examples)
preview_examples("High-toxicity kept", high_tox_kept_examples)

print("\nDone.")