import pandas as pd
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# ============================================================
# SETTINGS
# ============================================================

MODEL_NAME = "distilbert-base-uncased"

TRAIN_FILE = "data/train.csv"
VAL_FILE = "data/validation.csv"

MAX_LENGTH = 128

# ============================================================
# DEVICE
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("DISTILBERT SQL INJECTION DETECTION")
print("=" * 60)

print("\nDevice:", device)
print("Model:", MODEL_NAME)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading training dataset...")

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))

# Keep only required columns
train_df = train_df[["full_query", "label"]]
val_df = val_df[["full_query", "label"]]

# ============================================================
# CONVERT TO HUGGING FACE DATASETS
# ============================================================

train_dataset = Dataset.from_pandas(
    train_df,
    preserve_index=False
)

val_dataset = Dataset.from_pandas(
    val_df,
    preserve_index=False
)

# ============================================================
# TOKENIZER
# ============================================================

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_function(examples):
    return tokenizer(
        examples["full_query"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )

print("Tokenizing training data...")

tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenizing validation data...")

tokenized_val = val_dataset.map(
    tokenize_function,
    batched=True
)

# Remove original SQL text
tokenized_train = tokenized_train.remove_columns(["full_query"])
tokenized_val = tokenized_val.remove_columns(["full_query"])

# Rename label column if necessary
if "label" in tokenized_train.column_names:
    tokenized_train = tokenized_train.rename_column(
        "label", "labels"
    )

if "label" in tokenized_val.column_names:
    tokenized_val = tokenized_val.rename_column(
        "label", "labels"
    )

tokenized_train.set_format("torch")
tokenized_val.set_format("torch")

# ============================================================
# MODEL
# ============================================================

print("\nLoading DistilBERT classification model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

# ============================================================
# TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(
    output_dir="model/checkpoints",

    eval_strategy="epoch",
    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,

    num_train_epochs=2,

    weight_decay=0.01,

    logging_steps=100,

    load_best_model_at_end=True,

    report_to="none"
)

# ============================================================
# TRAINER
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    processing_class=tokenizer
)

# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

trainer.train()

# ============================================================
# SAVE MODEL
# ============================================================

FINAL_MODEL_PATH = "model/sqli-distilbert"

print("\nSaving trained model...")

trainer.save_model(FINAL_MODEL_PATH)
tokenizer.save_pretrained(FINAL_MODEL_PATH)

print("\nModel saved to:")
print(FINAL_MODEL_PATH)

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)