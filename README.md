
<div align="center">

# Explainable DistilBERT-Based SQL Injection Detection

### Intelligent Cybersecurity Through Deep Learning and Explainable AI

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/DistilBERT-NLP-orange">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi">
  <img src="https://img.shields.io/badge/Explainable%20AI-XAI-8A2BE2">
</p>

**Detect. Analyze. Explain.**

An AI-powered system that identifies SQL Injection attacks and provides insights into model predictions using Integrated Gradients and Attention Analysis.

</div>

---

## About the Project

SQL Injection is a critical web application security vulnerability that can allow attackers to manipulate database queries through malicious inputs.

This project develops an intelligent SQL Injection detection system using **DistilBERT** to classify SQL queries as malicious or normal.

What makes this project different is its integration of **Explainable Artificial Intelligence (XAI)**. Instead of presenting only a prediction, the system uses Integrated Gradients and Attention Analysis to provide insights into the tokens and patterns influencing the model's decisions.

## Key Features

| Feature | Description |
|---|---|
| AI-Based Detection | DistilBERT-based SQL Injection classification |
| Query Classification | Identifies malicious and normal SQL queries |
| Integrated Gradients | Highlights influential input tokens |
| Attention Analysis | Visualizes model attention patterns |
| Confidence Analysis | Displays prediction confidence |
| Interactive Dashboard | Presents detection and explanation results |

## System Workflow

```mermaid
flowchart TD
    A["SQL Query Input"] --> B["Preprocessing & Tokenization"]
    B --> C["Fine-Tuned DistilBERT"]
    C --> D["SQLi Classification"]
    D --> E["Prediction & Confidence"]
    C --> F["Integrated Gradients"]
    C --> G["Attention Analysis"]
    E --> H["Interactive Dashboard"]
    F --> H
    G --> H
```

## Technology Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat&logo=huggingface&logoColor=black">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white">
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=flat&logo=javascript&logoColor=black">
  <img src="https://img.shields.io/badge/Node.js-339933?style=flat&logo=nodedotjs&logoColor=white">
</p>

- **Programming:** Python
- **Deep Learning:** DistilBERT, PyTorch
- **NLP:** Hugging Face Transformers
- **Explainability:** Integrated Gradients, Attention Analysis
- **Backend:** FastAPI
- **Frontend:** JavaScript / TypeScript
- **Runtime:** Node.js

## Model Performance

The following are the reported experimental results:

| Evaluation Metric | Performance |
|---|---:|
| Accuracy | 99.31% |
| Precision | 99.24% |
| Recall | 99.37% |
| F1-Score | 99.30% |

### Dataset Distribution

| Dataset | Samples |
|---|---:|
| Training | 14,000 |
| Validation | 3,000 |
| Testing | 3,000 |
| **Total** | **20,000** |

**Additional Evaluation:** 20/20 correct predictions in an independent evaluation.

> These results must be verified against the final DistilBERT model and its evaluation records before publication.

## Explainability & Results

### 1. Attention Analysis

Visualizes attention patterns to provide insights into how the model processes SQL query tokens.

![Attention Analysis](attention_heatmap.png)

### 2. Integrated Gradients

Highlights input tokens that contribute to the model's prediction.

![Integrated Gradients](integrated_gradients_visualization.png)

### 3. Model Evaluation

Confusion matrix illustrating classification performance.

![Confusion Matrix](confusion_matrix.png)

## Project Structure

```text
researchproject/
│
├── backend/
├── frontend/
│
├── attention_analysis.py
├── integrated_gradients.py
├── visualize_explanation.py
│
├── train_model.py
├── train_augmented.py
├── fine_tune_controlled.py
├── fine_tune_robust.py
├── fine_tune_robust_v2.py
│
├── evaluate_model.py
├── evaluate_robust_model.py
│
├── attention_heatmap.png
├── integrated_gradients_visualization.png
├── confusion_matrix.png
│
├── requirements.txt
├── package.json
├── README.md
└── .gitignore
```

## Installation & Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Git

### Steps:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

### Step 5: Start the Frontend

Navigate to the frontend directory and run the configured npm development command.


## Future Enhancements

- Extend detection across diverse SQL Injection patterns.
- Improve generalization across different SQL query structures.
- Enhance token-level explanation visualizations.
- Explore real-time SQL query monitoring.
- Investigate integration with web application security systems.

## Project Contribution

This project explores the integration of contextual language modelling and Explainable AI for cybersecurity applications.

By combining DistilBERT-based detection with Integrated Gradients and Attention Analysis, it aims to make automated SQL Injection predictions more interpretable.

---

<div align="center">

