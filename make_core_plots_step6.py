import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns




INPUT_PATH = "reddit_fairness_with_toxicity.csv"
OUTPUT_DIR = "core_plots_outputs"

TEXT_COL = "BODY"
GROUP_COL = "speech_group"
LABEL_COL = "removed"
TOX_COL = "toxicity"

LOW_TOX_THRESHOLDS = [0.1, 0.2, 0.3]

os.makedirs(OUTPUT_DIR, exist_ok=True)




print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)



df[TOX_COL] = pd.to_numeric(df[TOX_COL], errors="coerce")
df = df.dropna(subset=[TOX_COL, GROUP_COL, LABEL_COL])

df[GROUP_COL] = df[GROUP_COL].astype(str).str.strip().str.lower()
df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce").astype(int)

df = df[df[GROUP_COL].isin(["political", "non-political"])]
df = df[df[LABEL_COL].isin([0, 1])]

# labels for plots
df["removal_label"] = df[LABEL_COL].map({0: "Kept", 1: "Removed"})

print("Dataset shape after cleaning:", df.shape)


# Histogram / density of toxicity for kept vs removed

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x=TOX_COL,
    hue="removal_label",
    bins=50,
    stat="density",
    common_norm=False,
    element="step",
    fill=False
)

plt.title("Toxicity Distribution for Kept vs Removed Comments")
plt.xlabel("Toxicity Score")
plt.ylabel("Density")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "toxicity_distribution_kept_vs_removed.png"), dpi=300)
plt.close()

sns.histplot(
    data=df,
    x="toxicity",
    hue="removal_label",
    bins=50,
    stat="density",
    common_norm=False,
    element="step",
    fill=False
)

plt.yscale("log") 

plt.title("Toxicity Distribution (Log-Scaled Y)")
plt.xlabel("Toxicity Score")
plt.ylabel("Density (log scale)")

plt.tight_layout()
plt.savefig("toxicity_distribution_log.png", dpi=300)
plt.close()


plt.figure(figsize=(8, 5))

sns.kdeplot(
    data=df[df["removal_label"] == "Kept"],
    x=TOX_COL,
    label="Kept",
    fill=False
)
sns.kdeplot(
    data=df[df["removal_label"] == "Removed"],
    x=TOX_COL,
    label="Removed",
    fill=False
)

plt.title("Toxicity Density for Kept vs Removed Comments")
plt.xlabel("Toxicity Score")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "toxicity_density_kept_vs_removed.png"), dpi=300)
plt.close()

print("Saved Plot 1.")


#  Boxplot of toxicity by speech_group and removed

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x=GROUP_COL,
    y=TOX_COL,
    hue="removal_label"
)

plt.title("Toxicity by Speech Group and Removal Status")
plt.xlabel("Speech Group")
plt.ylabel("Toxicity Score")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "toxicity_boxplot_by_group_and_removal.png"), dpi=300)
plt.close()

print("Saved Plot 2.")


# Bar chart of low-toxicity removal rates by group

results = []

for threshold in LOW_TOX_THRESHOLDS:
    low_tox_df = df[df[TOX_COL] < threshold]

    rates = (
        low_tox_df.groupby(GROUP_COL)[LABEL_COL]
        .mean()
        .reset_index()
    )
    rates["threshold"] = threshold
    rates["low_toxicity_removal_rate"] = rates[LABEL_COL]

    results.append(rates[[GROUP_COL, "threshold", "low_toxicity_removal_rate"]])

fp_plot_df = pd.concat(results, ignore_index=True)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=fp_plot_df,
    x="threshold",
    y="low_toxicity_removal_rate",
    hue=GROUP_COL
)

plt.title("Removal Rate for Low-Toxicity Comments by Speech Group")
plt.xlabel("Low-Toxicity Threshold")
plt.ylabel("Removal Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "low_toxicity_removal_rates_by_group.png"), dpi=300)
plt.close()

fp_plot_df.to_csv(os.path.join(OUTPUT_DIR, "low_toxicity_removal_rates_by_group.csv"), index=False)

print("Saved Plot 3.")



print("\nSaved all plots to:", OUTPUT_DIR)
print("Files created:")
for f in os.listdir(OUTPUT_DIR):
    print("-", f)

print("\nDone.")