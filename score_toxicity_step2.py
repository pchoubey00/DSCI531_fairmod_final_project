import os
import re
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_NAME = "unitary/toxic-bert"
INPUT_PATH = "reddit_fairness_dataset.csv"
OUTPUT_PATH = "reddit_fairness_with_toxicity.csv"

TEXT_COL = "BODY"
GROUP_COL = "speech_group"
LABEL_COL = "removed"

SAMPLE_SIZE = None 
MAX_LENGTH = 256
BATCH_SIZE = 32


print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print(f"Using device: {device}")


print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)

df = df.drop(columns=["Unnamed: 0", "X"], errors="ignore")
if "REMOVED" in df.columns and "removed" in df.columns:
    df = df.drop(columns=["REMOVED"])
elif "REMOVED" in df.columns and "removed" not in df.columns:
    df = df.rename(columns={"REMOVED": "removed"})
print("Loaded dataset successfully.")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())



def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"u/\w+|r/\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str).map(clean_text)

if GROUP_COL in df.columns:
    df[GROUP_COL] = df[GROUP_COL].astype(str).str.strip().str.lower()

if LABEL_COL in df.columns:
    df[LABEL_COL] = df[LABEL_COL].astype(int)

# Drop damaged text rows
df = df[~df[TEXT_COL].isin(["", "[removed]", "[deleted]"])]
df = df[df[TEXT_COL].str.len() > 15]

print("\nAfter cleaning:")
print("Dataset shape:", df.shape)


# Optional sample for speed

if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(df):
    df = df.sample(SAMPLE_SIZE, random_state=42).copy()
    print(f"\nSampled {len(df)} rows for toxicity scoring.")
else:
    print(f"\nScoring full dataset: {len(df)} rows.")

# Reset index so output is clean
df = df.reset_index(drop=True)


# Batched toxicity scoring

print(model.config.id2label)
def score_batch(texts):
    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.sigmoid(logits)[:, 0]   # 0 = toxic

    probs = probs.detach().cpu().numpy().astype(float)
    return probs.tolist()


print("\nScoring toxicity...")
all_scores = []

for start_idx in tqdm(range(0, len(df), BATCH_SIZE), desc="Scoring toxicity"):
    batch_texts = df[TEXT_COL].iloc[start_idx:start_idx + BATCH_SIZE].tolist()
    batch_scores = score_batch(batch_texts)
    all_scores.extend(batch_scores)

df["toxicity"] = all_scores

print("\nFinished scoring.")

df["toxicity"] = pd.to_numeric(df["toxicity"], errors="coerce")

print(df["toxicity"].head())
print(df["toxicity"].apply(type).value_counts())
print(df["toxicity"].describe())

print("NaN count in toxicity:", df["toxicity"].isna().sum())




print("\n=== TOXICITY SUMMARY BY REMOVAL ===")
if LABEL_COL in df.columns:
    print(df.groupby(LABEL_COL)["toxicity"].describe())

print("\n=== TOXICITY SUMMARY BY SPEECH GROUP ===")
if GROUP_COL in df.columns:
    print(df.groupby(GROUP_COL)["toxicity"].describe())

print("\n=== TOXICITY SUMMARY BY SPEECH GROUP AND REMOVAL ===")
if GROUP_COL in df.columns and LABEL_COL in df.columns:
    print(df.groupby([GROUP_COL, LABEL_COL])["toxicity"].describe())


# Identity term check

IDENTITY_TERMS = {
    "gay", "lesbian", "trans", "transgender",
    "muslim", "jewish", "christian",
    "black", "white", "asian", "latino",
    "immigrant", "immigration",
    "women", "men", "female", "male"
}

def has_identity_term(text: str) -> bool:
    return any(re.search(rf"\b{re.escape(term)}\b", text) for term in IDENTITY_TERMS)

df["has_identity_term"] = df[TEXT_COL].map(has_identity_term)

print("\n=== TOXICITY BY IDENTITY TERM PRESENCE ===")
print(df.groupby("has_identity_term")["toxicity"].describe())

if GROUP_COL in df.columns:
    identity_bias = (
        df.groupby([GROUP_COL, "has_identity_term"])["toxicity"]
        .mean()
        .unstack()
    )

    if True in identity_bias.columns and False in identity_bias.columns:
        identity_bias["gap"] = identity_bias[True] - identity_bias[False]
        print("\n=== IDENTITY TERM TOXICITY GAP BY SPEECH GROUP ===")
        print(identity_bias.sort_values("gap", ascending=False))


# High-toxicity examples

examples = df[
    (df["has_identity_term"]) &
    (df["toxicity"] > 0.8)
].sort_values("toxicity", ascending=False)

print("\n=== HIGH-TOXICITY IDENTITY-TERM EXAMPLES ===")
if len(examples) > 0:
    print(examples[[TEXT_COL, "toxicity"]].head(10).to_string(index=False))
else:
    print("No examples found.")




print("\nAbout to save...")
print("Columns before save:", df.columns.tolist())
print(df[["BODY", "toxicity"]].head())

df.to_csv(OUTPUT_PATH, index=False)
df.to_pickle("reddit_fairness_with_toxicity.pkl")

print(f"\nSaved scored dataset to {OUTPUT_PATH}")

check_df = pd.read_csv(OUTPUT_PATH)
print("\nReloaded saved file columns:", check_df.columns.tolist())
print(check_df[["BODY", "toxicity"]].head())
print("Reloaded toxicity dtype:", check_df["toxicity"].dtype)
print(pd.read_csv("reddit_fairness_with_toxicity.csv").columns.tolist())