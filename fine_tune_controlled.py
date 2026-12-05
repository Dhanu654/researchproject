import os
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
# CONFIG
# ============================================================

BASE_MODEL = "model/sqli-distilbert"

TRAIN_FILE = "data/train_controlled_split.csv"
VALIDATION_FILE = "data/validation_controlled.csv"

OUTPUT_DIR = "model/sqli-distilbert-controlled"

MAX_LENGTH = 128


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("CONTROLLED FINE-TUNING")
print("=" * 60)

print("Device:", device)


# ============================================================
# LOAD DATA
# ============================================================

train_df = pd.read_csv(TRAIN_FILE)
validation_df = pd.read_csv(VALIDATION_FILE)

print("\nTraining samples:", len(train_df))
print("Validation samples:", len(validation_df))

print("\nTraining distribution:")
print(train_df["label"].value_counts())

print("\nValidation distribution:")
print(validation_df["label"].value_counts())


# ============================================================
# HUGGING FACE DATASETS
# ============================================================

train_dataset = Dataset.from_pandas(
    train_df[["full_query", "label"]],
    preserve_index=False
)

validation_dataset = Dataset.from_pandas(
    validation_df[["full_query", "label"]],
    preserve_index=False
)


# ============================================================
# TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL
)


def tokenize_function(examples):

    return tokenizer(
        examples["full_query"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )


print("Tokenizing training data...")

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
# LOAD YOUR EXISTING 99.40% MODEL
# ============================================================

print("\nLoading original trained model...")

model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL
)

model.to(device)

model.eval()

print("Original model loaded successfully.")


# ============================================================
# METRICS
# ============================================================

def compute_metrics(eval_pred):

    predictions, labels = eval_pred

    predictions = np.argmax(
        predictions,
        axis=1
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# TRAINING
# ============================================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=1e-5,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    num_train_epochs=1,

    weight_decay=0.01,

    logging_steps=100,

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    greater_is_better=True,

    report_to="none",

    fp16=False,

    save_total_limit=1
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
# FINE-TUNE
# ============================================================

print("\n")
print("=" * 60)
print("STARTING CONTROLLED FINE-TUNING")
print("=" * 60)

trainer.train()


# ============================================================
# SAVE
# ============================================================

print("\nSaving controlled model...")

trainer.save_model(
    OUTPUT_DIR
)

tokenizer.save_pretrained(
    OUTPUT_DIR
)


print("\n")
print("=" * 60)
print("FINE-TUNING COMPLETE")
print("=" * 60)

print("Saved model:")
print(OUTPUT_DIR)