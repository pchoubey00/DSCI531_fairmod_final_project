import os
import pandas as pd
import re




INPUT_PATH = "reddit_fairness_with_toxicity.csv"
OUTPUT_DIR = "linguistic_feature_outputs"

TEXT_COL = "BODY"
GROUP_COL = "speech_group"
LABEL_COL = "removed"

os.makedirs(OUTPUT_DIR, exist_ok=True)




print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())




df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str).str.lower()

df = df[df[TEXT_COL].str.len() > 10]
df = df[df[GROUP_COL].isin(["political", "non-political"])]
df = df[df[LABEL_COL].isin([0, 1])]

print("\nAfter cleaning:", df.shape)


# Define word lists


PROFANITY_WORDS = [
    "fuck", "shit", "bitch", "asshole", "dumbass",
    "idiot", "moron", "stupid", "fucking", "bullshit",
    "wtf", "damn", "hell"
]

IDENTITY_TERMS = [
    "gay", "lesbian", "trans", "transgender",
    "muslim", "jewish", "christian",
    "black", "white", "asian", "latino",
    "immigrant", "immigration",
    "women", "men", "female", "male"
]


# Feature functions


def has_profanity(text):
    return any(re.search(rf"\b{word}\b", text) for word in PROFANITY_WORDS)

def has_identity_term(text):
    return any(re.search(rf"\b{word}\b", text) for word in IDENTITY_TERMS)


# Create features

print("\nCreating linguistic features...")

df["has_profanity"] = df[TEXT_COL].apply(has_profanity).astype(int)
df["has_identity_term"] = df[TEXT_COL].apply(has_identity_term).astype(int)

print("Done.")


# Overall prevalence

print("\n=== OVERALL FEATURE PREVALENCE ===")
print(df[["has_profanity", "has_identity_term"]].mean())


# By removal status

print("\n=== FEATURE PREVALENCE BY REMOVAL ===")

by_removed = df.groupby(LABEL_COL)[["has_profanity", "has_identity_term"]].mean()
by_removed.index = by_removed.index.map({0: "kept", 1: "removed"})

print(by_removed)

by_removed.to_csv(os.path.join(OUTPUT_DIR, "features_by_removal.csv"))


# By speech group

print("\n=== FEATURE PREVALENCE BY SPEECH GROUP ===")

by_group = df.groupby(GROUP_COL)[["has_profanity", "has_identity_term"]].mean()

print(by_group)

by_group.to_csv(os.path.join(OUTPUT_DIR, "features_by_speech_group.csv"))


# Combined breakdown 

print("\n=== FEATURE PREVALENCE BY GROUP + REMOVAL ===")

combined = (
    df.groupby([GROUP_COL, LABEL_COL])[["has_profanity", "has_identity_term"]]
    .mean()
)

print(combined)

combined.to_csv(os.path.join(OUTPUT_DIR, "features_by_group_and_removal.csv"))




print("\n=== SUMMARY ===")

for feature in ["has_profanity", "has_identity_term"]:
    kept = df[df[LABEL_COL] == 0][feature].mean()
    removed = df[df[LABEL_COL] == 1][feature].mean()

    print(f"\nFeature: {feature}")
    print(f"Kept: {kept:.4f}")
    print(f"Removed: {removed:.4f}")
    print(f"Difference (removed - kept): {removed - kept:.4f}")




df.to_csv(os.path.join(OUTPUT_DIR, "dataset_with_linguistic_features.csv"), index=False)

print("\nSaved outputs to:", OUTPUT_DIR)
print("Analysis complete.")

