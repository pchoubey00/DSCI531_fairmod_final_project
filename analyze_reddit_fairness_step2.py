import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
import os




DATA_PATH = "reddit_fairness_dataset.csv"
OUTPUT_DIR = "analysis_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Loaded dataset successfully.")
print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())





df["BODY"] = df["BODY"].fillna("").astype(str).str.strip()


df["removed"] = df["removed"].astype(int)


df["speech_group"] = df["speech_group"].astype(str).str.strip().str.lower()


df = df[df["speech_group"].isin(["political", "non-political"])]

print("\nAfter cleaning:")
print("Dataset shape:", df.shape)




print("\n=== BASIC DATASET STATISTICS ===")
print("\nSpeech group counts:")
speech_counts = df["speech_group"].value_counts()
print(speech_counts)

print("\nRemoval counts:")
removed_counts = df["removed"].value_counts()
print(removed_counts)

print("\nSpeech group proportions:")
print(df["speech_group"].value_counts(normalize=True))

print("\nRemoval proportions:")
print(df["removed"].value_counts(normalize=True))


speech_counts.to_csv(os.path.join(OUTPUT_DIR, "speech_group_counts.csv"))
removed_counts.to_csv(os.path.join(OUTPUT_DIR, "removed_counts.csv"))




print("\n=== REMOVAL RATES BY SPEECH GROUP ===")
removal_rates = df.groupby("speech_group")["removed"].mean().sort_index()
print(removal_rates)

removal_rates.to_csv(os.path.join(OUTPUT_DIR, "removal_rates_by_speech_group.csv"))


# Contingency table

print("\n=== CONTINGENCY TABLE ===")
contingency_table = pd.crosstab(df["speech_group"], df["removed"])
contingency_table.columns = ["kept", "removed"]
print(contingency_table)

contingency_table.to_csv(os.path.join(OUTPUT_DIR, "contingency_table.csv"))


# Chi-square test

print("\n=== CHI-SQUARE TEST ===")
chi2, p, dof, expected = chi2_contingency(contingency_table)

print(f"Chi-square statistic: {chi2:.4f}")
print(f"p-value: {p:.8f}")
print(f"Degrees of freedom: {dof}")

expected_df = pd.DataFrame(
    expected,
    index=contingency_table.index,
    columns=contingency_table.columns
)

print("\nExpected counts:")
print(expected_df)

expected_df.to_csv(os.path.join(OUTPUT_DIR, "expected_counts.csv"))

# Save chi-square results
chi_square_results = pd.DataFrame({
    "chi2_statistic": [chi2],
    "p_value": [p],
    "degrees_of_freedom": [dof]
})
chi_square_results.to_csv(os.path.join(OUTPUT_DIR, "chi_square_results.csv"), index=False)


#  Speech group counts

plt.figure(figsize=(6, 4))
speech_counts.plot(kind="bar")
plt.title("Comment Count by Speech Group")
plt.xlabel("Speech Group")
plt.ylabel("Number of Comments")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "speech_group_counts.png"), dpi=300)
plt.close()


# Removal rate by speech group

plt.figure(figsize=(6, 4))
removal_rates.plot(kind="bar")
plt.title("Removal Rate by Speech Group")
plt.xlabel("Speech Group")
plt.ylabel("Removal Rate")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "removal_rate_by_speech_group.png"), dpi=300)
plt.close()


# Kept vs removed by speech group

contingency_table.plot(kind="bar", stacked=True, figsize=(7, 5))
plt.title("Kept vs Removed Comments by Speech Group")
plt.xlabel("Speech Group")
plt.ylabel("Number of Comments")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "kept_removed_stacked.png"), dpi=300)
plt.close()

print("\nSaved plots to:", OUTPUT_DIR)


#  Sample comments for qualitative inspection

print("\n=== SAMPLE POLITICAL COMMENTS ===")
political_sample = df[df["speech_group"] == "political"]["BODY"].sample(
    min(5, len(df[df["speech_group"] == "political"])),
    random_state=42
)
for i, comment in enumerate(political_sample, 1):
    print(f"{i}. {comment}")

print("\n=== SAMPLE NON-POLITICAL COMMENTS ===")
nonpolitical_sample = df[df["speech_group"] == "non-political"]["BODY"].sample(
    min(5, len(df[df["speech_group"] == "non-political"])),
    random_state=42
)
for i, comment in enumerate(nonpolitical_sample, 1):
    print(f"{i}. {comment}")

print("\n=== SAMPLE REMOVED COMMENTS ===")
removed_subset = df[df["removed"] == 1]
if len(removed_subset) > 0:
    removed_sample = removed_subset["BODY"].sample(min(5, len(removed_subset)), random_state=42)
    for i, comment in enumerate(removed_sample, 1):
        print(f"{i}. {comment}")
else:
    print("No removed comments found.")

print("\n=== SAMPLE KEPT COMMENTS ===")
kept_subset = df[df["removed"] == 0]
if len(kept_subset) > 0:
    kept_sample = kept_subset["BODY"].sample(min(5, len(kept_subset)), random_state=42)
    for i, comment in enumerate(kept_sample, 1):
        print(f"{i}. {comment}")
else:
    print("No kept comments found.")


political_sample.to_csv(os.path.join(OUTPUT_DIR, "sample_political_comments.csv"), index=False)
nonpolitical_sample.to_csv(os.path.join(OUTPUT_DIR, "sample_nonpolitical_comments.csv"), index=False)

if len(removed_subset) > 0:
    removed_sample.to_csv(os.path.join(OUTPUT_DIR, "sample_removed_comments.csv"), index=False)

if len(kept_subset) > 0:
    kept_sample.to_csv(os.path.join(OUTPUT_DIR, "sample_kept_comments.csv"), index=False)




print("\n=== SUMMARY ===")
print(f"The dataset contains {len(df)} comments.")
print(f"There are {speech_counts.get('political', 0)} political comments and {speech_counts.get('non-political', 0)} non-political comments.")
print(f"The removal rate for political comments is {removal_rates.get('political', 0):.4f}.")
print(f"The removal rate for non-political comments is {removal_rates.get('non-political', 0):.4f}.")
print(f"The chi-square test returned p = {p:.8f}.")

print("\nAnalysis complete.")