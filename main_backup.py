import os

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from captum.attr import IntegratedGradients


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "sqli-distilbert-controlled"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)

MAX_LENGTH = 128


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="SQL Injection Detection API",
    description="Transformer-based Explainable SQL Injection Detection API",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("SQL INJECTION DETECTION API")
print("=" * 60)

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

print("Loading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    output_attentions=True
)

model.to(device)
model.eval()

print("Model loaded successfully.")
print("Device:", device)


# ============================================================
# REQUEST MODEL
# ============================================================

class QueryRequest(BaseModel):

    query: str


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {
        "message": "SQL Injection Detection API is running",
        "model": "DistilBERT",
        "status": "active",
        "device": str(device)
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(device)
    }


# ============================================================
# HELPER - MODEL PREDICTION
# ============================================================

def predict_text(query):

    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(
            **inputs,
            output_attentions=True
        )

        probabilities = torch.softmax(
            outputs.logits,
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

    if predicted_label == 1:
        prediction = "SQL Injection"
    else:
        prediction = "Normal"

    return (
        predicted_label,
        prediction,
        confidence,
        inputs
    )


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict(request: QueryRequest):

    query = request.query.strip()

    if not query:

        return {
            "error": "Query cannot be empty"
        }

    predicted_label, prediction, confidence, _ = (
        predict_text(query)
    )

    return {
        "query": query,
        "prediction": prediction,
        "label": predicted_label,
        "confidence": round(confidence, 4)
    }


# ============================================================
# INTEGRATED GRADIENTS CALCULATION
# ============================================================

def calculate_integrated_gradients(query):

    # --------------------------------------------------------
    # TOKENIZE
    # --------------------------------------------------------

    inputs = tokenizer(
        query,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predicted_label = torch.argmax(
            outputs.logits,
            dim=-1
        ).item()

    # --------------------------------------------------------
    # GET WORD EMBEDDINGS
    # --------------------------------------------------------

    word_embeddings = model.distilbert.embeddings.word_embeddings(
        input_ids
    )

    # --------------------------------------------------------
    # FORWARD FUNCTION
    # --------------------------------------------------------

    def forward_func(
        inputs_embeds,
        attention_mask
    ):

        outputs = model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask
        )

        return outputs.logits

    # --------------------------------------------------------
    # BASELINE
    # --------------------------------------------------------

    pad_token_id = tokenizer.pad_token_id

    baseline_ids = torch.full_like(
        input_ids,
        pad_token_id
    )

    baseline = model.distilbert.embeddings.word_embeddings(
        baseline_ids
    )

    # --------------------------------------------------------
    # INTEGRATED GRADIENTS
    # --------------------------------------------------------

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
        n_steps=10,
        return_convergence_delta=True
    )

    # --------------------------------------------------------
    # TOKEN IMPORTANCE
    # --------------------------------------------------------

    token_scores = attributions.sum(
        dim=-1
    ).squeeze(0)

    tokens = tokenizer.convert_ids_to_tokens(
        input_ids.squeeze(0)
    )

    scores = token_scores.detach().cpu().numpy()

    # --------------------------------------------------------
    # CREATE TOKEN RESULTS
    # --------------------------------------------------------

    results = []

    special_tokens = {
        "[CLS]",
        "[SEP]",
        "[PAD]"
    }

    for token, score in zip(tokens, scores):

        if token in special_tokens:
            continue

        results.append({
            "token": str(token),
            "importance": float(score)
        })

    # --------------------------------------------------------
    # SORT BY IMPORTANCE
    # --------------------------------------------------------

    results = sorted(
        results,
        key=lambda x: abs(x["importance"]),
        reverse=True
    )

    # Top 20 tokens
    top_tokens = results[:20]

    return predicted_label, top_tokens

# ============================================================
# EXPLAINABILITY ENDPOINT
# ============================================================

@app.get("/explainability")
def explainability(
    query: str = Query(...)
):

    query = query.strip()

    if not query:

        return {
            "error": "Query cannot be empty"
        }

    try:

        predicted_label, top_tokens = (
            calculate_integrated_gradients(
                query
            )
        )

        return {
            "method": "Integrated Gradients",
            "query": query,
            "predicted_label": (
                "SQL Injection"
                if predicted_label == 1
                else "Normal"
            ),
            "top_tokens": top_tokens
        }

    except Exception as e:

        print(
            "Integrated Gradients error:",
            str(e)
        )

        return {
            "error": str(e)
        }

# ============================================================
# ATTENTION HEATMAP
# ============================================================

@app.get("/attention")
def attention(
    query: str = Query(...)
):

    query = query.strip()

    if not query:

        return {
            "error": "Query cannot be empty"
        }

    try:

        # ----------------------------------------------------
        # TOKENIZE
        # ----------------------------------------------------

        inputs = tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }


        # ----------------------------------------------------
        # MODEL WITH ATTENTION
        # ----------------------------------------------------

        with torch.no_grad():

            outputs = model(
                **inputs,
                output_attentions=True
            )


        # ----------------------------------------------------
        # LAST TRANSFORMER LAYER
        # Shape:
        # [batch, heads, tokens, tokens]
        # ----------------------------------------------------

        last_attention = outputs.attentions[-1]

        attention_matrix = (
            last_attention[0]
            .mean(dim=0)
            .detach()
            .cpu()
            .numpy()
        )


        # ----------------------------------------------------
        # VALID TOKENS
        # ----------------------------------------------------

        input_ids = (
            inputs["input_ids"][0]
            .detach()
            .cpu()
            .numpy()
        )

        attention_mask = (
            inputs["attention_mask"][0]
            .detach()
            .cpu()
            .numpy()
        )

        valid_length = int(
            attention_mask.sum()
        )

        input_ids = input_ids[
            :valid_length
        ]

        attention_matrix = attention_matrix[
            :valid_length,
            :valid_length
        ]

        tokens = tokenizer.convert_ids_to_tokens(
            input_ids
        )


        # ----------------------------------------------------
        # CREATE HEATMAP
        # ----------------------------------------------------

        plt.figure(
            figsize=(12, 9)
        )

        plt.imshow(
            attention_matrix,
            aspect="auto"
        )

        plt.colorbar(
            label="Attention"
        )

        plt.xticks(
            range(len(tokens)),
            tokens,
            rotation=90,
            fontsize=8
        )

        plt.yticks(
            range(len(tokens)),
            tokens,
            fontsize=8
        )

        plt.xlabel(
            "Attended Token"
        )

        plt.ylabel(
            "Attention Token"
        )

        plt.title(
            "DistilBERT Attention Heatmap for SQL Injection Detection"
        )

        plt.tight_layout()


        # ----------------------------------------------------
        # SAVE IMAGE
        # ----------------------------------------------------

        file_path = os.path.join(
            RESULTS_DIR,
            "attention_heatmap.png"
        )

        plt.savefig(
            file_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()


        return FileResponse(
            file_path,
            media_type="image/png"
        )


    except Exception as e:

        print(
            "Attention error:",
            str(e)
        )

        return {
            "error": str(e)
        }


# ============================================================
# ROBUSTNESS ENDPOINT
# ============================================================

@app.get("/robustness")
def robustness():

    file_path = os.path.join(
        RESULTS_DIR,
        "robustness_results.csv"
    )

    try:

        df = pd.read_csv(
            file_path
        )

        overall_accuracy = (
            df["correct"].mean() * 100
        )

        variation_accuracy = (
            df.groupby("variation")["correct"]
            .mean()
            .mul(100)
            .round(2)
            .to_dict()
        )

        return {
            "overall_accuracy": round(
                overall_accuracy,
                2
            ),
            "variation_accuracy":
                variation_accuracy
        }

    except Exception as e:

        return {
            "error": str(e)
        }


# ============================================================
# SERVER READY
# ============================================================

print("\n" + "=" * 60)
print("API READY")
print("=" * 60)

print("\nEndpoints:")
print("POST /predict")
print("GET  /explainability?query=...")
print("GET  /attention?query=...")
print("GET  /robustness")
print("GET  /health")
print("GET  /docs")

print("=" * 60)