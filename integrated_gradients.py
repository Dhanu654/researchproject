import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from captum.attr import IntegratedGradients


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "model/sqli-distilbert"
TEST_FILE = "data/test.csv"
OUTPUT_FILE = "results/integrated_gradients.csv"

MAX_LENGTH = 128
N_STEPS = 100


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("=" * 60)
print("INTEGRATED GRADIENTS - SQL INJECTION EXPLAINABILITY")
print("=" * 60)

print("\nDevice:", device)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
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
# SELECT ONE QUERY
# ============================================================

query = df.iloc[0]["full_query"]

actual_label = int(
    df.iloc[0]["label"]
)


print("\nSelected query:")
print(query)

print("\nActual label:", actual_label)


# ============================================================
# TOKENIZE
# ============================================================

inputs = tokenizer(
    query,
    return_tensors="pt",
    padding="max_length",
    truncation=True,
    max_length=MAX_LENGTH
)

input_ids = inputs["input_ids"].to(device)

attention_mask = inputs["attention_mask"].to(device)


# ============================================================
# NORMAL MODEL PREDICTION
# ============================================================

with torch.no_grad():

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    )

    logits = outputs.logits

    probabilities = torch.softmax(
        logits,
        dim=-1
    )

    predicted_label = torch.argmax(
        probabilities,
        dim=-1
    ).item()

confidence = probabilities[
    0,
    predicted_label
].item()


label_names = {
    0: "Normal",
    1: "SQL Injection"
}


print("\n" + "=" * 60)
print("MODEL PREDICTION")
print("=" * 60)

print(
    "\nPredicted:",
    label_names[predicted_label]
)

print(
    "Confidence:",
    f"{confidence:.4f}"
)

print(
    "Actual:",
    label_names[actual_label]
)


# ============================================================
# WORD EMBEDDINGS
# ============================================================

print("\nPreparing word embeddings...")

word_embeddings = model.distilbert.embeddings.word_embeddings(
    input_ids
)


# ============================================================
# FORWARD FUNCTION FOR CAPTUM
# ============================================================

def forward_func(
    inputs_embeds,
    attention_mask
):

    outputs = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask
    )

    return outputs.logits


# ============================================================
# BASELINE
# ============================================================

# Use the PAD token embedding as the baseline
pad_token_id = tokenizer.pad_token_id

baseline_ids = torch.full_like(
    input_ids,
    pad_token_id
)

baseline = model.distilbert.embeddings.word_embeddings(
    baseline_ids
)


# ============================================================
# INTEGRATED GRADIENTS
# ============================================================

print("\nCalculating Integrated Gradients...")
print(
    f"Steps: {N_STEPS}"
)

print(
    "This may take some time on CPU..."
)


ig = IntegratedGradients(
    forward_func
)


attributions, delta = ig.attribute(
    inputs=word_embeddings,
    baselines=baseline,
    additional_forward_args=(
        attention_mask,
    ),
    target=predicted_label,
    n_steps=N_STEPS,
    return_convergence_delta=True
)


# ============================================================
# CALCULATE TOKEN IMPORTANCE
# ============================================================

# Sum attribution values across the 768
# embedding dimensions.

token_scores = attributions.sum(
    dim=-1
).squeeze(0)


# ============================================================
# CONVERT TOKEN IDS TO TOKENS
# ============================================================

tokens = tokenizer.convert_ids_to_tokens(
    input_ids.squeeze(0)
)


# ============================================================
# CREATE RESULTS
# ============================================================

results = []

scores = token_scores.detach().cpu().numpy()


for token, score in zip(
    tokens,
    scores
):

    results.append({
        "token": token,
        "importance": float(score)
    })


# ============================================================
# REMOVE SPECIAL TOKENS
# ============================================================

special_tokens = {
    "[CLS]",
    "[SEP]",
    "[PAD]"
}


results = [
    item
    for item in results
    if item["token"] not in special_tokens
]


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)


results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# TOP IMPORTANT TOKENS
# ============================================================

print("\n" + "=" * 60)
print("TOP IMPORTANT TOKENS")
print("=" * 60)


top_tokens = (
    results_df
    .assign(
        abs_importance=lambda x:
        x["importance"].abs()
    )
    .sort_values(
        "abs_importance",
        ascending=False
    )
    .head(20)
)


for _, row in top_tokens.iterrows():

    print(
        f"{row['token']:20s}"
        f"{row['importance']:.6f}"
    )


# ============================================================
# CONVERGENCE DELTA
# ============================================================

print(
    "\nConvergence delta:",
    delta
)


# ============================================================
# OUTPUT
# ============================================================

print("\nExplanation saved to:")

print(
    OUTPUT_FILE
)


print("\n" + "=" * 60)
print("INTEGRATED GRADIENTS COMPLETED")
print("=" * 60)