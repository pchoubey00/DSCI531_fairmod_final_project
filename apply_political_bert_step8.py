import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import re

MODEL_DIR = "./political_bert_model"

FILES = [
    {
        "input": "pushshift_with_toxicity.csv",
        "text_col": "body",
        "output": "pushshift_with_toxicity_bertpolitical.csv"
    },
    {
        "input": "reddit_fairness_with_toxicity.csv",
        "text_col": "BODY",
        "output": "reddit_fairness_with_toxicity_bertpolitical.csv"
    }
]

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"u/\w+|r/\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict_batch(texts):
    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

    return preds.cpu().tolist(), probs.cpu().tolist()

for file_cfg in FILES:
    print(f"\nProcessing {file_cfg['input']} ...")
    df = pd.read_csv(file_cfg["input"])

    text_col = file_cfg["text_col"]
    df[text_col] = df[text_col].fillna("").astype(str).map(clean_text)

    texts = df[text_col].tolist()

    preds = []
    probs = []

    batch_size = 32
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i+batch_size]
        batch_preds, batch_probs = predict_batch(batch)
        preds.extend(batch_preds)
        probs.extend(batch_probs)

    df["bert_political_pred"] = preds
    df["bert_political_prob"] = probs
    df["bert_speech_group"] = df["bert_political_pred"].map({
        1: "political",
        0: "non-political"
    })

    df.to_csv(file_cfg["output"], index=False)
    print(f"Saved to {file_cfg['output']}")