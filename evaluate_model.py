import pandas as pd
import numpy as np
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "model/sqli-distilbert"
TEST_FILE = "data/test.csv"

print("=" * 60)
print("DISTILBERT SQL INJECTION DETECTION - EVALUATION")
print("=" * 60)

# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test dataset...")

test_df = pd.read_csv(TEST_FILE)

print("Test samples:", len(test_df))

test_df = test_df[["full_query", "label"]]

# ============================================================
# LOAD TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# ============================================================
# CONVERT TO DATASET
# ============================================================

test_dataset = Dataset.from_pandas(
    test_df,
    preserve_index=False
)

# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_function(examples):
    return tokenizer(
        examples["full_query"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

print("Tokenizing test data...")

tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True
)

# Remove original text
tokenized_test = tokenized_test.remove_columns(
    ["full_query"]
)

# Rename label
tokenized_test = tokenized_test.rename_column(
    "label",
    "labels"
)

tokenized_test.set_format("torch")

# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\nLoading trained DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

# ============================================================
# PREDICTION
# ============================================================

print("\nRunning predictions...")

trainer = Trainer(
    model=model
)

predictions = trainer.predict(tokenized_test)

# Convert logits to predicted class
logits = predictions.predictions

y_pred = np.argmax(logits, axis=1)

y_true = np.array(test_df["label"])

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION RESULTS")
print("=" * 60)

print(f"\nAccuracy :  {accuracy:.4f}")
print(f"Precision:  {precision:.4f}")
print(f"Recall   :  {recall:.4f}")
print(f"F1-Score :  {f1:.4f}")

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Normal",
            "SQL Injection"
        ],
        zero_division=0
    )
)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nMatrix format:")
print("[[TN, FP]")
print(" [FN, TP]]")

# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}

results_df = pd.DataFrame([results])

results_df.to_csv(
    "results/evaluation_metrics.csv",
    index=False
)

# Save predictions
prediction_df = pd.DataFrame({
    "full_query": test_df["full_query"],
    "actual_label": y_true,
    "predicted_label": y_pred
})

prediction_df.to_csv(
    "results/test_predictions.csv",
    index=False
)

print("\nResults saved to:")
print("results/evaluation_metrics.csv")
print("results/test_predictions.csv")

print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)