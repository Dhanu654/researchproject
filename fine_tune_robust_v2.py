
import pandas as pd
import numpy as np
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

BASE_MODEL = "model/sqli-distilbert-controlled"
TRAIN_FILE = "data/train_robust_v2.csv"
VALIDATION_FILE = "data/validation_controlled.csv"
OUTPUT_DIR = "model/sqli-distilbert-robust-v2"

MAX_LENGTH = 128

print("=" * 60)
print("ROBUST DISTILBERT FINE-TUNING V2")
print("=" * 60)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)


# --------------------------------------------------
# LOAD AND CHECK DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_FILE)
valid_df = pd.read_csv(VALIDATION_FILE)

required_columns = {"full_query", "label"}

for name, df in [
    ("Training", train_df),
    ("Validation", valid_df),
]:
    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{name} data must contain "
            f"full_query and label. Found: {list(df.columns)}"
        )

    df.dropna(subset=["full_query", "label"], inplace=True)
    df["full_query"] = df["full_query"].astype(str)
    df["label"] = df["label"].astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{name} labels must be 0 or 1.")

print("\nTraining samples:", len(train_df))
print("Validation samples:", len(valid_df))

print("\nTraining label distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nValidation label distribution:")
print(valid_df["label"].value_counts().sort_index())


# --------------------------------------------------
# LOAD CONTROLLED MODEL AND TOKENIZER
# --------------------------------------------------

print("\nLoading controlled DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL
)


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def tokenize_function(batch):
    return tokenizer(
        batch["full_query"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )


train_dataset = Dataset.from_pandas(
    train_df[["full_query", "label"]].reset_index(drop=True),
    preserve_index=False,
)

valid_dataset = Dataset.from_pandas(
    valid_df[["full_query", "label"]].reset_index(drop=True),
    preserve_index=False,
)

print("\nTokenizing training data...")
train_dataset = train_dataset.map(
    tokenize_function,
    batched=True,
)

print("\nTokenizing validation data...")
valid_dataset = valid_dataset.map(
    tokenize_function,
    batched=True,
)

train_dataset = train_dataset.rename_column("label", "labels")
valid_dataset = valid_dataset.rename_column("label", "labels")


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-6,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    save_total_limit=1,
    report_to="none",
    fp16=False,
    seed=42,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

print("\nStarting V2 fine-tuning...")
print("The existing models will not be overwritten.")

trainer.train()

print("\nSaving V2 model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\nFinal validation metrics:")
metrics = trainer.evaluate()

for name, value in metrics.items():
    if isinstance(value, (int, float)):
        print(f"{name}: {value:.4f}")

print("\nModel saved to:", OUTPUT_DIR)
print("Fine-tuning V2 completed.")
