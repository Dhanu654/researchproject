
from pathlib import Path

import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

MODEL_DIR = Path("model/sqli-distilbert-robust-v2")
TEST_FILE = Path("data/test.csv")
MAX_LENGTH = 128
BATCH_SIZE = 16

print("=" * 60)
print("ROBUST DISTILBERT: ORIGINAL TEST SET EVALUATION")
print("=" * 60)

if not (MODEL_DIR / "config.json").exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_DIR}. "
        "Check whether fine-tuning saved the model."
    )

if not TEST_FILE.exists():
    raise FileNotFoundError(f"Test dataset not found: {TEST_FILE}")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)

# Load the original test set; do not retrain on this data.
df = pd.read_csv(TEST_FILE)

if not {"full_query", "label"}.issubset(df.columns):
    raise ValueError(
        f"Expected columns full_query and label. "
        f"Found: {list(df.columns)}"
    )

df = df.dropna(subset=["full_query", "label"]).copy()
texts = df["full_query"].astype(str).tolist()
labels = df["label"].astype(int).tolist()

print("Original test samples:", len(texts))
print("Loading robust model...")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_DIR)
).to(device)
model.eval()

predictions = []

print("Running predictions...")

with torch.no_grad():
    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)
        batch_predictions = outputs.logits.argmax(dim=1)

        predictions.extend(
            batch_predictions.cpu().tolist()
        )

accuracy = accuracy_score(labels, predictions)

precision, recall, f1, _ = (
    precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )
)

print("\n" + "=" * 60)
print("ORIGINAL TEST SET RESULTS")
print("=" * 60)
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1-score : {f1 * 100:.2f}%")

print("\nConfusion Matrix")
print("Rows = Actual; Columns = Predicted")
print("Order: Normal (0), SQL Injection (1)")
print(confusion_matrix(labels, predictions, labels=[0, 1]))

print("\nDetailed Classification Report:")
print(
    classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "SQL Injection"],
        zero_division=0,
        digits=4,
    )
)

print("Evaluation completed.")
