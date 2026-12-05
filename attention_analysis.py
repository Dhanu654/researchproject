import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "model/sqli-distilbert"
TEST_FILE = "data/test.csv"
OUTPUT_FILE = "results/attention_heatmap.png"

MAX_LENGTH = 64


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("ATTENTION ANALYSIS - SQL INJECTION EXPLAINABILITY")
print("=" * 60)

print("\nDevice:", device)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    output_attentions=True
)

model.to(device)
model.eval()

print("Model loaded successfully.")


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test dataset...")

df = pd.read_csv(TEST_FILE)

print("Test samples:", len(df))


# ============================================================
# SELECT SQL QUERY
# ============================================================

# Select the first SQL injection query
sample = df[df["label"] == 1].iloc[0]

query = sample["full_query"]
actual_label = int(sample["label"])

print("\nSelected query:")
print(query)

print("\nActual label:", actual_label)


# ============================================================
# TOKENIZATION
# ============================================================

print("\nTokenizing query...")

inputs = tokenizer(
    query,
    return_tensors="pt",
    truncation=True,
    max_length=MAX_LENGTH
)

input_ids = inputs["input_ids"].to(device)
attention_mask = inputs["attention_mask"].to(device)


# ============================================================
# MODEL PREDICTION + ATTENTION
# ============================================================

print("\nRunning model with attention output...")

with torch.no_grad():

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True
    )

logits = outputs.logits

prediction = torch.argmax(logits, dim=1).item()

probabilities = torch.softmax(logits, dim=1)

confidence = probabilities[0][prediction].item()


if prediction == 1:
    prediction_name = "SQL Injection"
else:
    prediction_name = "Normal"


print("\n" + "=" * 60)
print("MODEL PREDICTION")
print("=" * 60)

print("\nPredicted:", prediction_name)
print("Confidence:", f"{confidence:.4f}")

if actual_label == 1:
    print("Actual: SQL Injection")
else:
    print("Actual: Normal")


# ============================================================
# GET ATTENTION
# ============================================================

print("\nExtracting attention weights...")

# DistilBERT returns attention from all transformer layers.
# Shape:
# (batch, heads, sequence, sequence)

attentions = outputs.attentions

print("Number of attention layers:", len(attentions))

# Use the final transformer layer
last_layer_attention = attentions[-1]

# Average attention across all attention heads
mean_attention = last_layer_attention.mean(dim=1)

# Remove batch dimension
attention_matrix = mean_attention[0].cpu().numpy()


# ============================================================
# GET TOKENS
# ============================================================

tokens = tokenizer.convert_ids_to_tokens(
    input_ids[0]
)

# Number of actual tokens
num_tokens = len(tokens)

# Limit attention matrix to actual tokens
attention_matrix = attention_matrix[
    :num_tokens,
    :num_tokens
]


print("\nTokens:")
print(tokens)


# ============================================================
# CREATE ATTENTION HEATMAP
# ============================================================

print("\nCreating attention heatmap...")

plt.figure(
    figsize=(14, 12)
)

sns.heatmap(
    attention_matrix,
    xticklabels=tokens,
    yticklabels=tokens,
    cmap="viridis",
    square=True,
    cbar=True
)

plt.title(
    "DistilBERT Attention Heatmap for SQL Injection Detection"
)

plt.xlabel("Attended Token")

plt.ylabel("Attending Token")

plt.xticks(
    rotation=90,
    fontsize=8
)

plt.yticks(
    rotation=0,
    fontsize=8
)

plt.tight_layout()


# ============================================================
# SAVE RESULT
# ============================================================

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nAttention heatmap saved to:")

print(OUTPUT_FILE)

print("\n" + "=" * 60)
print("ATTENTION ANALYSIS COMPLETED")
print("=" * 60)