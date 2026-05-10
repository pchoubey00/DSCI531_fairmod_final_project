import pandas as pd

df = pd.read_csv("reddit_fairness_with_toxicity.csv")

df["toxicity"] = pd.to_numeric(df["toxicity"], errors="coerce")
df = df.dropna(subset=["toxicity"])

# Only removed comments
removed = df[df["removed"] == 1]

# Compute means
pol_mean = removed[removed["speech_group"] == "political"]["toxicity"].mean()
nonpol_mean = removed[removed["speech_group"] == "non-political"]["toxicity"].mean()

# Difference
diff = pol_mean - nonpol_mean

print("\n=== REMOVED COMMENT TOXICITY COMPARISON ===")
print(f"Political (removed) mean toxicity: {pol_mean:.4f}")
print(f"Non-political (removed) mean toxicity: {nonpol_mean:.4f}")
print(f"Difference (political - non-political): {diff:.4f}")