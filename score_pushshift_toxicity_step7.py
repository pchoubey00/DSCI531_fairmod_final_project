import os
import re
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_NAME = "unitary/toxic-bert"
INPUT_PATH = "pushshift_speech_classified.csv"
OUTPUT_PATH = "pushshift_with_toxicity.csv"

TEXT_COL = "body"
SUBREDDIT_COL = "subreddit"
GROUP_COL = "speech_group"
POLITICAL_COL = "political"
TOX_COL = "toxicity"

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
print("Model labels:", model.config.id2label)



print(f"Loading dataset from {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)

print("Loaded dataset successfully.")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


required_cols = [TEXT_COL, SUBREDDIT_COL, GROUP_COL, POLITICAL_COL]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"u/\w+|r/\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str).map(clean_text)
df[SUBREDDIT_COL] = df[SUBREDDIT_COL].fillna("").astype(str).str.strip().str.lower()
df[GROUP_COL] = df[GROUP_COL].fillna("").astype(str).str.strip().str.lower()
df[POLITICAL_COL] = pd.to_numeric(df[POLITICAL_COL], errors="coerce")

# Drop damaged text rows
df = df[~df[TEXT_COL].isin(["", "[removed]", "[deleted]"])]
df = df[df[TEXT_COL].str.len() > 15]
df = df[df[SUBREDDIT_COL] != ""]
df = df[df[GROUP_COL].isin(["political", "non-political"])]
df = df.dropna(subset=[POLITICAL_COL])
df[POLITICAL_COL] = df[POLITICAL_COL].astype(int)

print("\nAfter cleaning:")
print("Dataset shape:", df.shape)




if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(df):
    df = df.sample(SAMPLE_SIZE, random_state=42).copy()
    print(f"\nSampled {len(df)} rows for toxicity scoring.")
else:
    print(f"\nScoring full dataset: {len(df)} rows.")

df = df.reset_index(drop=True)


# Batched toxicity scoring

# Using label index 0 = 'toxic'
TOXIC_INDEX = 0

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
        probs = torch.sigmoid(logits)[:, TOXIC_INDEX]

    probs = probs.detach().cpu().numpy().astype(float)
    return probs.tolist()

print("\nScoring toxicity...")
all_scores = []

for start_idx in tqdm(range(0, len(df), BATCH_SIZE), desc="Scoring toxicity"):
    batch_texts = df[TEXT_COL].iloc[start_idx:start_idx + BATCH_SIZE].tolist()
    batch_scores = score_batch(batch_texts)
    all_scores.extend(batch_scores)

df[TOX_COL] = all_scores
df[TOX_COL] = pd.to_numeric(df[TOX_COL], errors="coerce")

print("\nFinished scoring.")
print("NaN count in toxicity:", df[TOX_COL].isna().sum())
print(df[TOX_COL].describe())


output_df = df[[TEXT_COL, SUBREDDIT_COL, GROUP_COL, POLITICAL_COL, TOX_COL]].copy()

print("\nPreview of output:")
print(output_df.head())




output_df.to_csv(OUTPUT_PATH, index=False)

print(f"\nSaved scored dataset to {OUTPUT_PATH}")


check_df = pd.read_csv(OUTPUT_PATH)
print("\nReloaded saved file columns:", check_df.columns.tolist())
print(check_df.head())