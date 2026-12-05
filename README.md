
# Explainable DistilBERT-Based SQL Query Intelligence Using Integrated Gradients and Attention Analysis

## Project Overview

This project presents an intelligent SQL Injection (SQLi) detection system using the DistilBERT-based deep learning model. It identifies potentially malicious SQL queries and distinguishes them from normal SQL queries.

The system integrates Explainable Artificial Intelligence (XAI) techniques, including Integrated Gradients and Attention Analysis, to understand the model's prediction process and improve interpretability.

## Objectives

- Detect SQL Injection attacks using DistilBERT.
- Distinguish malicious SQL queries from legitimate SQL queries.
- Utilize DistilBERT's contextual language representations.
- Explain model predictions using Integrated Gradients.
- Analyze attention patterns to identify important query tokens.
- Provide an interactive dashboard for prediction and explanation.

## Key Features

- DistilBERT-Based SQL Injection Detection
- Contextual SQL Query Representation
- Multi-Head Self-Attention Analysis
- Integrated Gradients for Feature Attribution
- Explainable AI-Based Predictions
- Malicious and Normal Query Classification
- Confidence Score Visualization
- Interactive Dashboard Integration

## System Architecture

The project consists of the following major components:

1. **Data Processing:** Prepares and processes SQL query datasets for model training and evaluation.

2. **DistilBERT Model:** Utilizes the pretrained DistilBERT architecture to capture contextual patterns and representations in SQL queries.

3. **Classification:** Predicts whether an input SQL query is malicious or normal.

4. **Explainable AI:** Uses Integrated Gradients and Attention Analysis to identify important tokens influencing model predictions.

5. **Dashboard:** Displays prediction results, confidence scores and explanation visualizations.

## Technologies Used

- Python
- DistilBERT
- Hugging Face Transformers
- PyTorch
- Deep Learning
- Integrated Gradients
- Explainable Artificial Intelligence (XAI)
- FastAPI
- JavaScript / TypeScript
- Node.js
- HTML and CSS

## Model Performance

The reported evaluation results are:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.31% |
| Precision | 99.24% |
| Recall | 99.37% |
| F1-Score | 99.30% |

### Dataset Distribution

- Training: 14,000 samples
- Validation: 3,000 samples
- Testing: 3,000 samples

An additional independent evaluation achieved 20/20 correct predictions.

*Note: These are reported experimental results. Ensure they correspond to the final DistilBERT model before publishing.*

## Project Structure

```text
researchproject/
│
├── backend/
├── frontend/
├── evaluate_robust_model.py
├── fine_tune_controlled.py
├── fine_tune_robust.py
├── fine_tune_robust_v2.py
├── train_augmented.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/researchproject.git
```

### 2. Navigate to the Project Directory

```bash
cd researchproject
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Backend

```bash
python -m uvicorn backend.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. Run the Frontend

```bash
cd frontend
npm install
npm run dev
```

## Applications

- Web Application Security
- SQL Injection Detection
- Malicious Query Identification
- Explainable Cybersecurity Systems
- AI-Based Threat Analysis

## Future Enhancements

- Improve detection across diverse SQL Injection attack patterns.
- Enhance model generalization using diverse datasets.
- Improve explanation visualizations.
- Explore real-time SQL query monitoring.
- Integrate with existing web application security systems.



This project is developed for academic and research purposes. It is intended to support SQL Injection detection and security analysis and should not be considered a replacement for established security controls.
