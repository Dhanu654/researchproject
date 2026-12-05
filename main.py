import re
import sqlite3
import hashlib
import hmac
from datetime import datetime, timezone

import os

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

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
# RULE-BASED SAFEGUARD FOR OBVIOUS SQLI TAUTOLOGIES
# ============================================================


SQLI_TAUTOLOGY_PATTERN = re.compile(
    r"""(?is)\bOR\b(?:\s|/\*.*?\*/)*(?P<value>'[^']*'|"[^"]*"|\d+)\s*=\s*(?P=value)"""
)



def detect_with_safeguard(query):
    # Original Transformer prediction
    model_label, model_prediction, model_confidence, inputs = (
        predict_text(query)
    )

    # Supplemental detection rule
    rule_triggered = bool(
        SQLI_TAUTOLOGY_PATTERN.search(query)
    )

    if rule_triggered:
        final_label = 1
        final_prediction = "SQL Injection"
        detection_method = "Rule-based safeguard"
    else:
        final_label = model_label
        final_prediction = model_prediction
        detection_method = "DistilBERT"

    return {
        "label": final_label,
        "prediction": final_prediction,
        "model_label": model_label,
        "model_prediction": model_prediction,
        "model_confidence": model_confidence,
        "detection_method": detection_method,
        "rule_triggered": rule_triggered,
        "inputs": inputs,
    }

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

    decision = detect_with_safeguard(query)

    return {
        "query": query,
        "prediction": decision["prediction"],
        "label": decision["label"],
        "confidence": (
            None
            if decision["rule_triggered"]
            else round(decision["model_confidence"], 4)
        ),
        "model_prediction": decision["model_prediction"],
        "model_confidence": round(
            decision["model_confidence"], 4
        ),
        "detection_method": decision["detection_method"],
        "rule_triggered": decision["rule_triggered"],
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
# REAL-TIME REQUEST MONITORING DEMO
# ============================================================

MONITOR_DB_PATH = os.path.join(
    BASE_DIR,
    "data",
    "monitoring.db"
)


class DemoLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=200)


class DemoSearchRequest(BaseModel):
    term: str = Field(min_length=1, max_length=200)


# ------------------------------------------------------------
# PASSWORD HASHING FOR THE DEMO ACCOUNT
# ------------------------------------------------------------

def _password_digest(password, salt_hex):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        120000
    ).hex()


# ------------------------------------------------------------
# INITIALIZE MONITORING DATABASE
# ------------------------------------------------------------

def init_monitoring_db():
    os.makedirs(
        os.path.dirname(MONITOR_DB_PATH),
        exist_ok=True
    )

    conn = sqlite3.connect(MONITOR_DB_PATH)

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS demo_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS demo_products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                category TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS monitoring_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                input_summary TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                action TEXT NOT NULL,
                details TEXT
            )
        """)

        # Add a demo account only if none exists.
        count = conn.execute(
            "SELECT COUNT(*) FROM demo_users"
        ).fetchone()[0]

        if count == 0:
            salt_hex = os.urandom(16).hex()

            password_hash = _password_digest(
                "Demo@123",
                salt_hex
            )

            conn.execute(
                """
                INSERT INTO demo_users
                (username, password_salt, password_hash)
                VALUES (?, ?, ?)
                """,
                ("demo", salt_hex, password_hash)
            )

        # Add demonstration products only once.
        product_count = conn.execute(
            "SELECT COUNT(*) FROM demo_products"
        ).fetchone()[0]

        if product_count == 0:
            conn.executemany(
                """
                INSERT INTO demo_products (name, category)
                VALUES (?, ?)
                """,
                [
                    ("Laptop", "Electronics"),
                    ("Keyboard", "Accessories"),
                    ("Mobile Phone", "Electronics"),
                    ("Monitor", "Electronics"),
                    ("Notebook", "Stationery"),
                ]
            )

        conn.commit()

    finally:
        conn.close()


# ------------------------------------------------------------
# AUDIT LOG HELPER
# Password values are deliberately never logged.
# ------------------------------------------------------------

def log_monitoring_event(
    endpoint,
    input_summary,
    predicted_label,
    confidence,
    action,
    details=""
):
    prediction = (
        "SQL Injection"
        if predicted_label == 1
        else "Normal"
    )

    # Remove control characters and limit the logged summary.
    safe_summary = (
        str(input_summary)
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\t", " ")
    )[:160]

    conn = sqlite3.connect(MONITOR_DB_PATH)

    try:
        conn.execute(
            """
            INSERT INTO monitoring_events
            (
                timestamp,
                endpoint,
                input_summary,
                prediction,
                confidence,
                action,
                details
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                endpoint,
                safe_summary,
                prediction,
                float(confidence),
                action,
                str(details)[:200]
            )
        )

        conn.commit()

    finally:
        conn.close()



# ------------------------------------------------------------
# SUPPLEMENTAL SQL INJECTION RULES
# ------------------------------------------------------------

UNION_SELECT_PATTERN = re.compile(
    r"\bUNION\b\s+(?:ALL\s+)?\bSELECT\b",
    re.IGNORECASE
)

QUOTED_TAUTOLOGY_PATTERN = re.compile(
    r"""(?i)\bOR\b\s*['"]?\s*\d+\s*['"]?\s*=\s*['"]?\s*\d+\s*['"]?"""
)

COMMENT_TAUTOLOGY_PATTERN = re.compile(
    r"""(?is)
    (?:/\*.*?\*/\s*)*
    \bOR\b\s*
    (?:/\*.*?\*/\s*)*
    (?:'[^']*'|"[^"]*"|\d+)\s*=\s*
    (?:'[^']*'|"[^"]*"|\d+)
    """,
    re.VERBOSE
)


def detect_search_input(term):
    """Detect selected SQL injection patterns in a product search term."""
    return bool(
        UNION_SELECT_PATTERN.search(term)
        or COMMENT_TAUTOLOGY_PATTERN.search(term)
        or QUOTED_TAUTOLOGY_PATTERN.search(term)
    )



# ------------------------------------------------------------
# DEMO LOGIN ENDPOINT
# ------------------------------------------------------------


@app.post("/demo/login")
def demo_login(request: DemoLoginRequest):
    username = request.username
    password = request.password

    # Construct a candidate query for classification only.
    candidate_sql = (
        "SELECT id FROM demo_users WHERE username = '"
        + username
        + "' AND password = '"
        + password
        + "'"
    )

    decision = detect_with_safeguard(candidate_sql)

    label = decision["label"]
    prediction = decision["prediction"]
    confidence = decision["model_confidence"]

    summary = (
        f"username={username[:100]}; "
        f"password_length={len(password)}"
    )

    # Block only when the detector identifies SQL injection.
    if label == 1:
        log_monitoring_event(
            "/demo/login",
            summary,
            label,
            confidence,
            "BLOCKED",
            "The classifier or safeguard flagged the candidate SQL."
        )

        return {
            "status": "blocked",
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "message": "Request blocked by the SQLi detector.",
            "detection_method": decision["detection_method"],
            "model_prediction": decision["model_prediction"],
            "model_confidence": round(
                decision["model_confidence"], 4
            )
        }

    # Verify credentials using a parameterized query.
    conn = sqlite3.connect(MONITOR_DB_PATH)

    try:
        user = conn.execute(
            """
            SELECT id, username, password_salt, password_hash
            FROM demo_users
            WHERE username = ?
            """,
            (username,)
        ).fetchone()
    finally:
        conn.close()

    authenticated = False

    if user:
        submitted_hash = _password_digest(password, user[2])
        authenticated = hmac.compare_digest(
            submitted_hash, user[3]
        )

    if authenticated:
        status = "authenticated"
        action = "AUTHENTICATED"
        message = "Demo login successful."
        details = "Demo login successful."
    else:
        status = "denied"
        action = "LOGIN_DENIED"
        message = "Invalid username or password."
        details = "Invalid demo credentials."

    log_monitoring_event(
        "/demo/login",
        summary,
        label,
        confidence,
        action,
        details
    )

    return {
        "status": status,
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "message": message,
        "detection_method": decision["detection_method"],
        "model_prediction": decision["model_prediction"],
        "model_confidence": round(
            decision["model_confidence"], 4
        )
    }




# ------------------------------------------------------------
# DEMO PRODUCT SEARCH ENDPOINT
# ------------------------------------------------------------

@app.post("/demo/search")
def demo_search(request: DemoSearchRequest):
    term = request.term

    if not term.strip():
        return {
            "status": "invalid",
            "message": "Search term cannot be empty."
        }

    # Candidate SQL is for classification only.
    # Never execute this constructed string directly.
    candidate_sql = (
        "SELECT id, name, category FROM demo_products "
        "WHERE name LIKE '%"
        + term
        + "%'"
    )

    # Run the model and its existing safeguard.
    decision = detect_with_safeguard(candidate_sql)

    # Apply supplemental rules directly to the raw search term.
    if detect_search_input(term):
        decision["label"] = 1
        decision["prediction"] = "SQL Injection"
        decision["detection_method"] = "Search input safeguard"
        decision["rule_triggered"] = True

    # Extract the final decision after all safeguards.
    label = decision["label"]
    prediction = decision["prediction"]
    confidence = decision["model_confidence"]
    detection_method = decision["detection_method"]
    model_prediction = decision["model_prediction"]

    # Block suspicious requests before database searching.
    if label == 1:
        log_monitoring_event(
            "/demo/search",
            f"search_term={term[:100]}",
            label,
            confidence,
            "BLOCKED",
            "The model or a supplemental rule flagged the request."
        )

        return {
            "status": "blocked",
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "message": "Suspicious search request blocked.",
            "results": [],
            "analysis_query": candidate_sql,
            "detection_method": detection_method,
            "model_prediction": model_prediction,
            "model_confidence": round(confidence, 4)
        }

    # Execute only a parameterized product search.
    conn = sqlite3.connect(MONITOR_DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute(
    """
    SELECT id, name, category
    FROM demo_products
    WHERE LOWER(name) = LOWER(?)
    """,
    (term.strip(),)
).fetchall()

        products = [dict(row) for row in rows]

    finally:
        conn.close()

    log_monitoring_event(
        "/demo/search",
        f"search_term={term[:100]}",
        label,
        confidence,
        "SEARCH_ALLOWED",
        "Parameterized product search completed."
    )

    return {
        "status": "allowed",
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "message": "Search completed.",
        "results": products,
        "analysis_query": candidate_sql,
        "detection_method": detection_method,
        "model_prediction": model_prediction,
        "model_confidence": round(confidence, 4)
    }



# ------------------------------------------------------------
# RECENT MONITORING EVENTS
# ------------------------------------------------------------

@app.get("/monitor/events")
def get_monitoring_events(
    limit: int = Query(100, ge=1, le=500)
):
    conn = sqlite3.connect(MONITOR_DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute(
            """
            SELECT
                id,
                timestamp,
                endpoint,
                input_summary,
                prediction,
                confidence,
                action,
                details
            FROM monitoring_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

        events = [dict(row) for row in rows]

    finally:
        conn.close()

    return {
        "total_returned": len(events),
        "events": events
    }


# ------------------------------------------------------------
# MONITORING SUMMARY
# ------------------------------------------------------------

@app.get("/monitor/summary")
def get_monitoring_summary():
    conn = sqlite3.connect(MONITOR_DB_PATH)

    try:
        row = conn.execute("""
            SELECT
                COUNT(*),
                COALESCE(SUM(
                    CASE WHEN action = 'BLOCKED'
                    THEN 1 ELSE 0 END
                ), 0),
                COALESCE(SUM(
                    CASE WHEN action IN (
                        'AUTHENTICATED',
                        'SEARCH_ALLOWED'
                    )
                    THEN 1 ELSE 0 END
                ), 0),
                COALESCE(SUM(
                    CASE WHEN action = 'LOGIN_DENIED'
                    THEN 1 ELSE 0 END
                ), 0)
            FROM monitoring_events
        """).fetchone()

    finally:
        conn.close()

    return {
        "total_events": row[0],
        "blocked_requests": row[1],
        "allowed_requests": row[2],
        "denied_requests": row[3]
    }


# Create the monitoring database when FastAPI starts.
init_monitoring_db()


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