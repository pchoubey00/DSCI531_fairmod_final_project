import os
import pandas as pd


INPUT_PATH = "pushshift_with_toxicity.csv"
OUTPUT_DIR = "pushshift_subreddit_outputs"

TEXT_COL = "body"
SUBREDDIT_COL = "subreddit"
GROUP_COL = "speech_group"
POLITICAL_COL = "political"
TOX_COL = "toxicity"

TOP_N = 10
MIN_SUBREDDIT_SIZE = 20
MIN_GROUP_SIZE_WITHIN_SUBREDDIT = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)


print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)

print("Loaded dataset successfully.")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


required_cols = [SUBREDDIT_COL, GROUP_COL, TOX_COL]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df[SUBREDDIT_COL] = df[SUBREDDIT_COL].fillna("").astype(str).str.strip().str.lower()
df[GROUP_COL] = df[GROUP_COL].fillna("").astype(str).str.strip().str.lower()
df[TOX_COL] = pd.to_numeric(df[TOX_COL], errors="coerce")

df = df.dropna(subset=[SUBREDDIT_COL, GROUP_COL, TOX_COL])
df = df[df[SUBREDDIT_COL] != ""]
df = df[df[GROUP_COL].isin(["political", "non-political"])]

print("\nAfter cleaning:")
print("Dataset shape:", df.shape)


#  Top subreddits by volume

subreddit_counts = (
    df[SUBREDDIT_COL]
    .value_counts()
    .reset_index()
)
subreddit_counts.columns = [SUBREDDIT_COL, "comment_count"]

top_subreddits = subreddit_counts.head(TOP_N)

print(f"\n=== TOP {TOP_N} SUBREDDITS BY VOLUME ===")
print(top_subreddits)

top_subreddits.to_csv(
    os.path.join(OUTPUT_DIR, "top_subreddits_by_volume.csv"),
    index=False
)

top_subreddit_names = top_subreddits[SUBREDDIT_COL].tolist()
top_df = df[df[SUBREDDIT_COL].isin(top_subreddit_names)].copy()


# Mean toxicity by subreddit

subreddit_toxicity = (
    top_df.groupby(SUBREDDIT_COL)
    .agg(
        comment_count=(SUBREDDIT_COL, "size"),
        mean_toxicity=(TOX_COL, "mean"),
        median_toxicity=(TOX_COL, "median")
    )
    .sort_values("comment_count", ascending=False)
    .reset_index()
)

print("\n=== MEAN TOXICITY BY TOP SUBREDDIT ===")
print(subreddit_toxicity)

subreddit_toxicity.to_csv(
    os.path.join(OUTPUT_DIR, "mean_toxicity_by_subreddit.csv"),
    index=False
)


# Mean toxicity by speech_group within subreddit

group_counts = (
    top_df.groupby([SUBREDDIT_COL, GROUP_COL])
    .size()
    .reset_index(name="group_count")
)

valid_groups = group_counts[group_counts["group_count"] >= MIN_GROUP_SIZE_WITHIN_SUBREDDIT]

group_df = top_df.merge(
    valid_groups[[SUBREDDIT_COL, GROUP_COL]],
    on=[SUBREDDIT_COL, GROUP_COL],
    how="inner"
)

subreddit_group_toxicity = (
    group_df.groupby([SUBREDDIT_COL, GROUP_COL])
    .agg(
        comment_count=(GROUP_COL, "size"),
        mean_toxicity=(TOX_COL, "mean"),
        median_toxicity=(TOX_COL, "median")
    )
    .reset_index()
    .sort_values([SUBREDDIT_COL, GROUP_COL])
)

print("\n=== MEAN TOXICITY BY SPEECH GROUP WITHIN SUBREDDIT ===")
print(subreddit_group_toxicity)

subreddit_group_toxicity.to_csv(
    os.path.join(OUTPUT_DIR, "mean_toxicity_by_group_within_subreddit.csv"),
    index=False
)


# Pivot tables for easier interpretation

toxicity_pivot = subreddit_group_toxicity.pivot(
    index=SUBREDDIT_COL,
    columns=GROUP_COL,
    values="mean_toxicity"
)

count_pivot = subreddit_group_toxicity.pivot(
    index=SUBREDDIT_COL,
    columns=GROUP_COL,
    values="comment_count"
)

print("\n=== TOXICITY PIVOT TABLE ===")
print(toxicity_pivot)

print("\n=== COMMENT COUNT PIVOT TABLE ===")
print(count_pivot)

toxicity_pivot.to_csv(
    os.path.join(OUTPUT_DIR, "toxicity_pivot_by_subreddit.csv")
)
count_pivot.to_csv(
    os.path.join(OUTPUT_DIR, "count_pivot_by_subreddit.csv")
)


# Difference between political and non-political mean toxicity

if {"political", "non-political"}.issubset(toxicity_pivot.columns):
    toxicity_pivot["difference_political_minus_nonpolitical"] = (
        toxicity_pivot["political"] - toxicity_pivot["non-political"]
    )

    print("\n=== TOXICITY DIFFERENCE (POLITICAL - NON-POLITICAL) ===")
    print(
        toxicity_pivot[["political", "non-political", "difference_political_minus_nonpolitical"]]
        .sort_values("difference_political_minus_nonpolitical", ascending=False)
    )

    toxicity_pivot.to_csv(
        os.path.join(OUTPUT_DIR, "toxicity_pivot_with_difference.csv")
    )




print("\n=== SUMMARY ===")
for _, row in subreddit_toxicity.iterrows():
    print(
        f"r/{row[SUBREDDIT_COL]} had {int(row['comment_count'])} comments "
        f"with mean toxicity {row['mean_toxicity']:.4f} "
        f"and median toxicity {row['median_toxicity']:.4f}."
    )

print(f"\nSaved outputs to: {OUTPUT_DIR}")
print("Analysis complete.")