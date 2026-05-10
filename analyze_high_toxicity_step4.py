import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns




INPUT_PATH = "reddit_fairness_with_toxicity.csv"
OUTPUT_DIR = "high_toxicity_outputs"

GROUP_COL = "speech_group"
LABEL_COL = "removed"
TOX_COL = "toxicity"

THRESHOLDS = [0.5, 0.7, 0.9]

os.makedirs(OUTPUT_DIR, exist_ok=True)




print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)


df[TOX_COL] = pd.to_numeric(df[TOX_COL], errors="coerce")
df = df.dropna(subset=[TOX_COL, GROUP_COL, LABEL_COL])

df[LABEL_COL] = df[LABEL_COL].astype(int)
df[GROUP_COL] = df[GROUP_COL].astype(str).str.lower()

df = df[df[GROUP_COL].isin(["political", "non-political"])]

print("Dataset shape:", df.shape)


# analysis for each threshold

results = []

print("\n=== HIGH TOXICITY ANALYSIS ===")

for t in THRESHOLDS:
    col_name = f"high_tox_{str(t).replace('.', '_')}"
    
    # Define high toxicity
    df[col_name] = (df[TOX_COL] > t).astype(int)
    
    high_tox_df = df[df[col_name] == 1]
    
    if len(high_tox_df) == 0:
        print(f"\n--- Threshold {t}: no high-toxicity samples ---")
        continue
    
    removal_rates = (
        high_tox_df.groupby(GROUP_COL)[LABEL_COL]
        .mean()
    )
    
    print(f"\n--- Threshold: {t} ---")
    print(removal_rates)
    
    for group in removal_rates.index:
        results.append({
            "threshold": t,
            "speech_group": group,
            "removal_rate": removal_rates[group]
        })




results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(OUTPUT_DIR, "high_toxicity_removal_rates.csv"), index=False)

print("\nSaved results to CSV.")


# Plot

plt.figure(figsize=(7,5))

sns.barplot(
    data=results_df,
    x="threshold",
    y="removal_rate",
    hue="speech_group"
)

plt.title("Removal Rate for High-Toxicity Comments")
plt.ylabel("Removal Rate")
plt.xlabel("Toxicity Threshold")
plt.legend(title="Speech Group")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "high_toxicity_removal.png"), dpi=300)
plt.close()

print("Saved plot.")



print("\n=== SUMMARY ===")

for t in THRESHOLDS:
    subset = results_df[results_df["threshold"] == t]
    
    pol = subset[subset["speech_group"] == "political"]["removal_rate"].values
    nonpol = subset[subset["speech_group"] == "non-political"]["removal_rate"].values
    
    if len(pol) > 0 and len(nonpol) > 0:
        pol = pol[0]
        nonpol = nonpol[0]
        
        print(f"\nThreshold {t}:")
        print(f"Political removal rate (high toxicity): {pol:.4f}")
        print(f"Non-political removal rate (high toxicity): {nonpol:.4f}")
        
        if pol > nonpol:
            print("→ Political high-toxicity comments are more likely to be removed.")
        elif pol < nonpol:
            print("→ Non-political high-toxicity comments are more likely to be removed.")
        else:
            print("→ Both groups have similar removal rates for high toxicity.")

print("\nAnalysis complete.")