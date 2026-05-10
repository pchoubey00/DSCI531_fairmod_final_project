import pandas as pd
import re

INPUT_PATH = "pushshift_speech_classified.csv"
OUTPUT_PATH = "bert_political_training_data.csv"

TEXT_COL = "body"
SUBREDDIT_COL = "subreddit"

# High-confidence subreddit labels
POLITICAL_SUBREDDITS = {
    "politics", "conservative", "democrats", "republican",
    "moderatepolitics", "politicaldiscussion", "worldpolitics",
    "askpolitics", "uspolitics", "liberal", "socialism",
    "anarchism", "communism", "geopolitics"
}

NONPOLITICAL_SUBREDDITS = {
    "funny", "gaming", "movies", "television", "books",
    "music", "askreddit", "todayilearned", "pics", "science",
    "technology", "sports", "food", "fitness", "relationships",
    "aww", "mildlyinteresting", "diy", "art", "travel"
}

df = pd.read_csv(INPUT_PATH)

df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str).str.strip()
df[SUBREDDIT_COL] = df[SUBREDDIT_COL].fillna("").astype(str).str.strip().str.lower()


df = df[df[SUBREDDIT_COL].isin(POLITICAL_SUBREDDITS | NONPOLITICAL_SUBREDDITS)].copy()

# labels
df["label"] = df[SUBREDDIT_COL].apply(
    lambda s: 1 if s in POLITICAL_SUBREDDITS else 0
)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"u/\w+|r/\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df[TEXT_COL] = df[TEXT_COL].map(clean_text)
df = df[df[TEXT_COL].str.len() > 15]


pos = df[df["label"] == 1]
neg = df[df["label"] == 0]

n = min(len(pos), len(neg), 5000)
train_df = pd.concat([
    pos.sample(n, random_state=42),
    neg.sample(n, random_state=42)
]).sample(frac=1, random_state=42).reset_index(drop=True)

print(train_df["label"].value_counts())
print(train_df.head())

train_df[[TEXT_COL, "label", SUBREDDIT_COL]].to_csv(OUTPUT_PATH, index=False)
print(f"Saved to {OUTPUT_PATH}")