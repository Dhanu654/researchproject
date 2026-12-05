import pandas as pd
import numpy as np
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "model/sqli-distilbert-controlled"

TRAIN_FILE = "data/train_robust_augmented.csv"
VALIDATION_FILE = "data/validation_controlled.csv"

OUTPUT_DIR = "model/sqli-distilbert-robust"

MAX_LENGTH = 128


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("ROBUST DISTILBERT FINE-TUNING")
print("=" * 60)
print("Device:", device)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

train_df = pd.read_csv(TRAIN_FILE)
validation_df = pd.read_csv(VALIDATION_FILE)

required_columns = {"full_query", "label"}

if not required_columns.issubset(train_df.columns):
    raise ValueError("Training CSV must contain full_query and label.")

if not required_columns.issubset(validation_df.columns):
    raise ValueError("Validation CSV must contain full_query and label.")

train_df = train_df.dropna(subset=["full_query", "label"]).copy()
validation_df = validation_df.dropna(
    subset=["full_query", "label"]
).copy()

train_df["full_query"] = train_df["full_query"].astype(str)
validation_df["full_query"] = validation_df["full_query"].astype(str)

train_df["label"] = train_df["label"].astype(int)
validation_df["label"] = validation_df["label"].astype(int)

print("\nTraining samples:", len(train_df))
print("Validation samples:", len(validation_df))

print("\nTraining distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nValidation distribution:")
print(validation_df["label"].value_counts().sort_index())

if set(train_df["label"].unique()) != {0, 1}:
    raise ValueError("Training data must contain labels 0 and 1.")


# ============================================================
# TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)


def tokenize_function(examples):
    return tokenizer(
        examples["full_query"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )


train_dataset = Dataset.from_pandas(
    train_df[["full_query", "label"]],
    preserve_index=False
)

validation_dataset = Dataset.from_pandas(
    validation_df[["full_query", "label"]],
    preserve_index=False
)

print("\nTokenizing training data...")

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenizing validation data...")

validation_dataset = validation_dataset.map(
    tokenize_function,
    batched=True
)


# ============================================================
# LOAD EXISTING CONTROLLED MODEL
# ============================================================

print("\nLoading controlled DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL
)

model.to(device)


# ============================================================
# METRICS
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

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
    fp16=False
)


# ============================================================
# TRAINER
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)


# ============================================================
# TRAIN
# ============================================================

print("\nStarting targeted fine-tuning...")
print("This may take around 1–2 hours on your CPU.")

trainer.train()


# ============================================================
# SAVE NEW MODEL
# ============================================================

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 60)
print("FINE-TUNING COMPLETED")
print("=" * 60)

print("New model saved to:", OUTPUT_DIR)
print("Original controlled model has not been overwritten.")

print("\nFinal validation metrics:")
print(trainer.evaluate())