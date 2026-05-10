import requests
import pandas as pd
import time
import re

url = "https://datasets-server.huggingface.co/rows"
all_rows = []

for offset in range(0, 10000, 100):
    params = {
        "dataset": "fddemarco/pushshift-reddit-comments",
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": 100
    }

    max_retries = 5
    success = False

    for attempt in range(max_retries):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=30,
                headers={"User-Agent": "Mozilla/5.0"}
            )

            print(f"Offset {offset} | Attempt {attempt+1} | Status: {response.status_code}")

            if response.status_code == 200:
                data = response.json()
                rows = [row["row"] for row in data.get("rows", [])]
                all_rows.extend(rows)
                success = True
                time.sleep(2)
                break

            elif response.status_code == 429:
                wait_time = 5 * (attempt + 1)
                print(f"Rate limited. Sleeping for {wait_time} seconds...")
                time.sleep(wait_time)

            else:
                print("Non-200 response:")
                print(response.text[:300])
                break

        except Exception as e:
            print(f"Error at offset {offset}, attempt {attempt+1}: {e}")
            time.sleep(5)

    if not success:
        print(f"Skipping offset {offset} after retries.")

df = pd.DataFrame(all_rows)

print("\nNumber of rows loaded:", len(df))
print(df.head())


df["body"] = df["body"].fillna("").astype(str).str.strip().str.lower()
df["subreddit"] = df["subreddit"].fillna("").astype(str).str.strip().str.lower()

# political speech classifier 

# Political subreddits
political_subreddits = {
    "politics",
    "conservative",
    "democrats",
    "republican",
    "moderatepolitics",
    "politicaldiscussion",
    "worldpolitics",
    "askpolitics",
    "uspolitics",
    "liberal",
    "socialism",
    "anarchism",
    "communism",
    "geopolitics",
    "news",
    "worldnews"
}

# Political keywords
political_keywords = [
    "trump", "biden", "obama", "election", "vote", "voting", "ballot",
    "democrat", "democrats", "republican", "republicans", "senate",
    "congress", "president", "white house", "governor", "policy",
    "government", "campaign", "supreme court", "liberal", "conservative",
    "leftist", "right wing", "right-wing", "progressive", "maga",
    "immigration", "tax", "taxes", "abortion", "gun control", "healthcare"
]

def classify_speech(row):
    text = row["body"]
    subreddit = row["subreddit"]

   
    if subreddit in political_subreddits:
        return "political"

   
    for keyword in political_keywords:
        if re.search(rf"\b{re.escape(keyword)}\b", text):
            return "political"

    return "non-political"

# Apply classifier 
df["speech_group"] = df.apply(classify_speech, axis=1)

# Binary version
df["political"] = (df["speech_group"] == "political").astype(int)


print("\nSpeech group counts:")
print(df["speech_group"].value_counts())

print("\nExamples of political comments:")
print(df[df["speech_group"] == "political"][["subreddit", "body"]].head(10))

print("\nExamples of non-political comments:")
print(df[df["speech_group"] == "non-political"][["subreddit", "body"]].head(10))


df.to_csv("pushshift_speech_classified.csv", index=False)
print("\nSaved to pushshift_speech_classified.csv")