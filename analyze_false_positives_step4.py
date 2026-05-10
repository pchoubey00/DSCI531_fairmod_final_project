import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns




INPUT_PATH = "reddit_fairness_with_toxicity.csv"
OUTPUT_DIR = "false_positive_outputs"

GROUP_COL = "speech_group"
LABEL_COL = "removed"
TOX_COL = "toxicity"

THRESHOLDS = [0.1, 0.2, 0.3]

os.makedirs(OUTPUT_DIR, exist_ok=True)


print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)

# Clean
df[TOX_COL] = pd.to_numeric(df[TOX_COL], errors="coerce")
df = df.dropna(subset=[TOX_COL, GROUP_COL, LABEL_COL])

df[LABEL_COL] = df[LABEL_COL].astype(int)
df[GROUP_COL] = df[GROUP_COL].astype(str).str.lower()

df = df[df[GROUP_COL].isin(["political", "non-political"])]

print("Dataset shape:", df.shape)


results = []

print("\n=== FALSE POSITIVE ANALYSIS ===")

for t in THRESHOLDS:
    col_name = f"low_tox_{str(t).replace('.', '_')}"
    
    # Define low toxicity
    df[col_name] = (df[TOX_COL] < t).astype(int)
    
    # Subset low toxicity comments
    low_tox_df = df[df[col_name] == 1]
    
    # Compute removal rate within low-toxicity comments
    fp_rates = (
        low_tox_df.groupby(GROUP_COL)[LABEL_COL]
        .mean()
    )
    
    print(f"\n--- Threshold: {t} ---")
    print(fp_rates)
    

    for group in fp_rates.index:
        results.append({
            "threshold": t,
            "speech_group": group,
            "false_positive_rate": fp_rates[group]
        })


results_df = pd.DataFrame(results)

results_df.to_csv(os.path.join(OUTPUT_DIR, "false_positive_rates.csv"), index=False)

print("\nSaved results to CSV.")


# Plot results

plt.figure(figsize=(7,5))

sns.barplot(
    data=results_df,
    x="threshold",
    y="false_positive_rate",
    hue="speech_group"
)

plt.title("Proxy False Positive Rate by Speech Group")
plt.ylabel("Removal Rate (Low Toxicity Comments)")
plt.xlabel("Toxicity Threshold")
plt.legend(title="Speech Group")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "false_positive_rates.png"), dpi=300)
plt.close()

print("Saved plot.")


print("\n=== SUMMARY ===")

for t in THRESHOLDS:
    subset = results_df[results_df["threshold"] == t]
    
    pol = subset[subset["speech_group"] == "political"]["false_positive_rate"].values
    nonpol = subset[subset["speech_group"] == "non-political"]["false_positive_rate"].values
    
    if len(pol) > 0 and len(nonpol) > 0:
        pol = pol[0]
        nonpol = nonpol[0]
        
        print(f"\nThreshold {t}:")
        print(f"Political removal rate (low toxicity): {pol:.4f}")
        print(f"Non-political removal rate (low toxicity): {nonpol:.4f}")
        
        if pol > nonpol:
            print("→ Political comments are more likely to be removed despite low toxicity.")
        elif pol < nonpol:
            print("→ Non-political comments are more likely to be removed despite low toxicity.")
        else:
            print("→ Both groups have similar low-toxicity removal rates.")

print("\nAnalysis complete.")