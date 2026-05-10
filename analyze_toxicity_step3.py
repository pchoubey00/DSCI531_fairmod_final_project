import os
import pandas as pd




INPUT_PATH = "reddit_fairness_with_toxicity.csv"
OUTPUT_DIR = "toxicity_analysis_outputs"

TEXT_COL = "BODY"
GROUP_COL = "speech_group"
LABEL_COL = "removed"
TOX_COL = "toxicity"

os.makedirs(OUTPUT_DIR, exist_ok=True)




print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)

print("Loaded dataset successfully.")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())




df[TOX_COL] = pd.to_numeric(df[TOX_COL], errors="coerce")

if GROUP_COL in df.columns:
    df[GROUP_COL] = df[GROUP_COL].astype(str).str.strip().str.lower()

if LABEL_COL in df.columns:
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")


df = df.dropna(subset=[TOX_COL, GROUP_COL, LABEL_COL])
df[LABEL_COL] = df[LABEL_COL].astype(int)
df = df[df[GROUP_COL].isin(["political", "non-political"])]
df = df[df[LABEL_COL].isin([0, 1])]

print("\nAfter cleaning:")
print("Dataset shape:", df.shape)
print("NaN count in toxicity:", df[TOX_COL].isna().sum())


# Mean/median toxicity for kept vs removed

print("\n=== TOXICITY BY REMOVAL STATUS ===")
tox_by_removed = (
    df.groupby(LABEL_COL)[TOX_COL]
    .agg(["mean", "median", "count"])
    .rename(index={0: "kept", 1: "removed"})
)

print(tox_by_removed)

tox_by_removed.to_csv(os.path.join(OUTPUT_DIR, "toxicity_by_removal.csv"))


# Mean/median toxicity for speech group

print("\n=== TOXICITY BY SPEECH GROUP ===")
tox_by_group = (
    df.groupby(GROUP_COL)[TOX_COL]
    .agg(["mean", "median", "count"])
    .sort_index()
)

print(tox_by_group)

tox_by_group.to_csv(os.path.join(OUTPUT_DIR, "toxicity_by_speech_group.csv"))


# Mean/median toxicity by speech_group and removed

print("\n=== TOXICITY BY SPEECH GROUP AND REMOVAL ===")
tox_by_group_removed = (
    df.groupby([GROUP_COL, LABEL_COL])[TOX_COL]
    .agg(["mean", "median", "count"])
)

print(tox_by_group_removed)

tox_by_group_removed.to_csv(
    os.path.join(OUTPUT_DIR, "toxicity_by_speech_group_and_removal.csv")
)



print("\n=== SUMMARY ===")

for group in ["non-political", "political"]:
    subset = df[df[GROUP_COL] == group]

    kept = subset[subset[LABEL_COL] == 0][TOX_COL]
    removed = subset[subset[LABEL_COL] == 1][TOX_COL]

    print(f"\n--- {group.upper()} ---")
    print(f"Kept comments    -> mean: {kept.mean():.4f}, median: {kept.median():.4f}, n: {len(kept)}")
    print(f"Removed comments -> mean: {removed.mean():.4f}, median: {removed.median():.4f}, n: {len(removed)}")

    if len(kept) > 0 and len(removed) > 0:
        diff = removed.mean() - kept.mean()
        print(f"Difference (removed - kept): {diff:.4f}")




overall_kept_mean = df[df[LABEL_COL] == 0][TOX_COL].mean()
overall_kept_median = df[df[LABEL_COL] == 0][TOX_COL].median()
overall_removed_mean = df[df[LABEL_COL] == 1][TOX_COL].mean()
overall_removed_median = df[df[LABEL_COL] == 1][TOX_COL].median()

np_kept_mean = df[(df[GROUP_COL] == "non-political") & (df[LABEL_COL] == 0)][TOX_COL].mean()
np_removed_mean = df[(df[GROUP_COL] == "non-political") & (df[LABEL_COL] == 1)][TOX_COL].mean()

pol_kept_mean = df[(df[GROUP_COL] == "political") & (df[LABEL_COL] == 0)][TOX_COL].mean()
pol_removed_mean = df[(df[GROUP_COL] == "political") & (df[LABEL_COL] == 1)][TOX_COL].mean()

print("\n=== SUMMARY ===")
print(
    f"Across the full dataset, kept comments had mean toxicity {overall_kept_mean:.4f} "
    f"(median {overall_kept_median:.4f}), while removed comments had mean toxicity "
    f"{overall_removed_mean:.4f} (median {overall_removed_median:.4f})."
)
print(
    f"For non-political comments, kept comments had mean toxicity {np_kept_mean:.4f}, "
    f"while removed comments had mean toxicity {np_removed_mean:.4f}."
)
print(
    f"For political comments, kept comments had mean toxicity {pol_kept_mean:.4f}, "
    f"while removed comments had mean toxicity {pol_removed_mean:.4f}."
)

if pd.notna(pol_removed_mean) and pd.notna(np_removed_mean):
    if pol_removed_mean < np_removed_mean:
        print(
            "Removed political comments had lower average toxicity than removed non-political comments, "
            "which may suggest that political comments were removed at a lower toxicity threshold."
        )
    elif pol_removed_mean > np_removed_mean:
        print(
            "Removed political comments had higher average toxicity than removed non-political comments, "
            "which may suggest stricter toxicity alignment for political removals."
        )
    else:
        print(
            "Removed political and non-political comments had very similar average toxicity."
        )

print(f"\nSaved outputs to: {OUTPUT_DIR}")
print("Analysis complete.")