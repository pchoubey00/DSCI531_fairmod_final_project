import pandas as pd
import spacy
from collections import Counter

df = pd.read_csv(
    "main.csv",
    sep="\t",
    engine="python",
    quoting=3,          
    on_bad_lines="skip" 
)

print(df.head())
comment_cols = ["comment1", "comment2", "comment3"]

texts = (
    df[comment_cols]
    .astype(str)
    .stack()
    .reset_index(drop=True)
)

# remove junk
texts = texts[~texts.isin(["[removed]", "[deleted]", "nan", "None", ""])]
texts = texts[texts.str.len() > 20]
nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "lemmatizer"])
nlp.max_length = 2_000_000

entity_counts = Counter()

for doc in nlp.pipe(texts.tolist(), batch_size=200):
    for ent in doc.ents:
        if ent.label_ in {"PERSON", "ORG", "GPE", "NORP", "EVENT"}:
            entity_counts[ent.text.strip()] += 1
print("\nTop 20 entities:\n")
for entity, count in entity_counts.most_common(20):
    print(f"{count:>5}  {entity}")
