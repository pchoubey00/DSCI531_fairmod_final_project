import pandas as pd
import re




pushshift_df = pd.read_csv("pushshift_speech_classified.csv")


train = pd.read_csv("archive/reddit_train.csv", encoding="latin-1")
test = pd.read_csv("archive/reddit_test.csv", encoding="latin-1")

kaggle_df = pd.concat([train, test], ignore_index=True)

#print(kaggle_df.shape)
#print(kaggle_df.head())
print(kaggle_df.columns)

print("Dataset shape:", kaggle_df.shape)
print(kaggle_df.head())



kaggle_df["BODY"] = kaggle_df["BODY"].fillna("").astype(str).str.strip().str.lower()



# Political keywords

political_keywords = [
    "trump","biden","obama","election","vote","voting","ballot",
    "democrat","republican","senate","congress","president",
    "white house","government","policy","campaign",
    "liberal","conservative","maga","immigration",
    "tax","taxes","abortion","gun control","healthcare"
]



# Speech classifier

def classify_speech(text):

    for keyword in political_keywords:
        if re.search(rf"\b{keyword}\b", text):
            return "political"

    return "non-political"


kaggle_df["speech_group"] = kaggle_df["BODY"].apply(classify_speech)

kaggle_df["political"] = (kaggle_df["speech_group"] == "political").astype(int)




kaggle_df["removed"] = kaggle_df["REMOVED"].astype(int)





print("\nSpeech group counts:")
print(kaggle_df["speech_group"].value_counts())

print("\nRemoval counts:")
print(kaggle_df["removed"].value_counts())

print("\nRemoval rate by speech group:")
print(kaggle_df.groupby("speech_group")["removed"].mean())





kaggle_df.to_csv("reddit_fairness_dataset.csv", index=False)

print("\nSaved to reddit_fairness_dataset.csv")