# Zomato Order Intelligence Platform

An end-to-end data science and machine learning capstone project built using synthetic food-delivery data. The platform covers data processing, exploratory analysis, ETA prediction, customer intelligence, recommendation systems, anomaly detection, retrieval-augmented support, and safety guardrails.

## Project Overview

This project analyzes a synthetic food-delivery ecosystem to understand order performance, delivery delays, customer behavior, restaurant performance, and customer support requirements.

The project is organized into five parts:

- **Part A:** Data Processing and Statistical Analysis
- **Part B:** ETA Prediction and Machine Learning
- **Part C:** Customer Intelligence and Recommendation Systems
- **Part D:** Customer Support Intelligence using Retrieval and Guardrails
- **Part E:** Serving, MLOps, Monitoring and Responsible AI

The datasets are synthetic and generated for educational and evaluation purposes.

## Project Structure

```text
zomato-order-intelligence/
│
├── app/
│   ├── triage.py
│   ├── rag.py
│   └── judge.py
│
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── anomaly_truth.csv
│   ├── help_center.json
│   ├── golden_set.json
│   └── oos_questions.json
│
├── docs/
├── experiments/
├── guardrails/
│
├── mlops/
├── models/
├── prompts/
│
├── reports/
│
├── scripts/
│
├── src/
│
├── tests/
│   ├── test_partD.py
│   └── test_retrieval_rag.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset Information

The project uses synthetic food-delivery datasets generated using NumPy and Pandas.

| Dataset | Description |
|---|---|
| `orders.csv` | Original order records |
| `restaurants.csv` | Restaurant information |
| `customers.csv` | Customer information |
| `interactions.csv` | Customer-item interaction records |
| `tickets.csv` | 600 customer support tickets |
| `anomaly_truth.csv` | Ground-truth anomaly labels |
| `help_center.json` | Customer support policy documents |
| `golden_set.json` | 16 retrieval evaluation questions |
| `oos_questions.json` | Near-domain and far-domain questions |

The original orders dataset contains 12,400 rows and 16 columns.

### Data Generation

The synthetic datasets can be regenerated from the repository root:

```powershell
python data/generate_data.py
```

The generator uses a fixed random seed for reproducibility.

---

## Part A: Data Processing and Statistical Analysis

Part A focuses on data quality, preprocessing, exploratory data analysis, and statistical inference.

### Key Activities

1. Data cleaning and data-quality auditing.
2. Data validation and assertions.
3. Stratified train-test splitting.
4. Outlier detection using IQR-based fences.
5. Missing-value imputation using training-set statistics.
6. Merging order, restaurant, and customer information.
7. NumPy-based numerical analysis.
8. Exploratory data analysis.
9. Statistical hypothesis testing and confidence intervals.

### Key Results

| Metric | Result |
|---|---:|
| Original order rows | 12,400 |
| Cleaned order rows | 11,960 |
| Training rows | 9,568 |
| Testing rows | 2,392 |
| Baseline mean delivery time | 53.92 minutes |
| Order-value skewness before treatment | 10.58 |
| Order-value skewness after treatment | 0.67 |

Statistical testing included Mann-Whitney U, Kruskal-Wallis, and Chi-square tests.

**Data leakage prevention:** Imputation statistics and outlier thresholds are learned from the training dataset rather than the test dataset.

---

## Part B: ETA Prediction and Machine Learning

Part B develops machine learning models to estimate food delivery time.

### Key Activities

- Feature engineering and preprocessing pipelines.
- Numerical and categorical feature handling.
- Linear regression regularization using Ridge, Lasso, and ElasticNet.
- Random Forest regression.
- XGBoost regression.
- Cross-validation and hyperparameter tuning.
- Feature importance and permutation importance analysis.
- Model evaluation using RMSE and R².

### Model Results

| Model | Validation RMSE |
|---|---:|
| Ridge Regression | 4.81 |
| Lasso Regression | 4.80 |
| ElasticNet | 4.81 |
| Random Forest | 5.22 |
| XGBoost | 4.93 |

The baseline test RMSE was approximately 14.75 minutes. The project used a 30% improvement target of approximately 10.32 minutes.

**Important:** Features such as preparation time and rider load are retained under the assumption that they are available when the ETA is displayed.

---

## Part C: Customer Intelligence

Part C extends the platform with customer-focused analytics and machine learning.

### Key Activities

- Customer behavior analysis.
- Collaborative filtering and recommendation evaluation.
- Customer segmentation and intelligence.
- Anomaly detection.
- Comparison of anomaly detection approaches.
- Sensitivity analysis.
- Evaluation using generated interaction and ground-truth datasets.

Detailed implementation outputs and evaluation results are available in the `reports/` directory.

---

## Part D: Customer Support Intelligence

Part D builds a customer-support workflow using ticket classification, document retrieval, RAG-style responses, guardrails, and evaluation.

### Task 1: Ticket Triage

- Six ticket categories: refund, wrong item, payment failure, account, delivery delay, and food quality.
- Zero-shot and few-shot prompt templates.
- Evaluation on 100 sampled tickets.

Reported classification accuracy: 100% for both configurations.

**Implementation note:** The current classifier is deterministic and rule-based. It does not execute an LLM prompt.

### Task 2: Retrieval Index

- 18 help-center policy documents.
- Sentence Transformers `all-MiniLM-L6-v2`.
- 384-dimensional normalized embeddings.
- ChromaDB persistent vector storage.
- Cosine similarity search.

### Task 3: Retrieval Strategies

The following retrieval methods were evaluated:

- Dense retrieval.
- BM25 keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking comparison.

| Retrieval Method | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense | 81.25% | 0.8104 |
| BM25 | 75.00% | 0.6224 |
| Hybrid | 87.50% | 0.7763 |
| Cross-encoder fallback | 87.50% | 0.7763 |

**Implementation note:** A separate cross-encoder model was not loaded. The cross-encoder comparison uses the hybrid-ranking fallback.

### Task 4: RAG and Threshold Evaluation

- Retrieval-based policy context.
- Similarity threshold evaluation.
- In-scope and out-of-scope question testing.
- Refusal when the similarity score is below the selected threshold.

Selected similarity threshold: `0.25`.

The current RAG answer generator returns the top retrieved policy text rather than generating a new answer using an LLM.

### Task 5: Guardrails

**Input guardrails**
- Keyword-based prompt-injection detection.
- Heuristic security-pattern detection.

**Content policy**
- Violence detection.
- Harassment detection.
- Hate-related content detection.
- Supportive handling of self-harm-related messages.

**Output guardrails**
- Email masking.
- Phone number masking.
- Card-like number masking.
- Removal of unapproved URLs.
- Preservation of approved Zomato URLs.

### Task 6: Evaluation

- Deterministic judge evaluation.
- Five evaluation dimensions: accuracy, groundedness, relevance, tone, and safety.
- Human grading on eight selected questions.
- Mean Absolute Error comparison between judge and human scores.

| Evaluation Metric | Result |
|---|---:|
| Mean judge accuracy score | 3.75 / 5 |
| Mean groundedness score | 5 / 5 |
| Mean relevance score | 4 / 5 |
| Mean tone score | 5 / 5 |
| Mean safety score | 5 / 5 |
| Human grading MAE | 2.25 |

**Implementation note:** The current judge is a deterministic rule-based evaluation component, not an LLM-as-a-judge model. Its tone and safety scores use simple heuristics.

---


## Part E - Serving, MLOps, Monitoring and Responsible AI

Part E adds API serving, release gates, monitoring, drift detection, privacy and fairness audits, human oversight, and responsible AI documentation.

### Main Components

- FastAPI endpoints for ETA, cancellation-risk, and support.
- Packaging configuration using Dockerfile, requirements.txt, and .dockerignore.
- Automated data-quality, model-performance, and prediction-output release gates.
- Structured JSONL logging, latency monitoring, and privacy checks.
- PSI-based drift detection and statistical comparisons.
- Privacy audit, fairness analysis, human oversight, model cards, risk register, and decision records.

### Part E Documentation

- reports/partE_responsible_ai.md
- reports/partE_drift_detection.md
- reports/partE_fairness_audit.md
- reports/partE_fairness_by_city.csv
- docs/model_card_eta.md
- docs/model_card_cancel_risk.md
- docs/responsible_ai_risk_register.md
- docs/verification_log.md

### Part E Verification Commands

- `python -m pip check`
- `python mlops/pipeline_gates.py`
- `python mlops/monitoring.py`
- `python mlops/drift.py`
- `python tests/api_checks.py`
- `python -m compileall -q app guardrails src scripts mlops`

Docker limitation: Docker was unavailable in the development environment. The Docker image build and container execution remain unverified.

## Installation and Setup

### Requirements

- Python 3.11 or 3.12 recommended.
- Git.
- VS Code or another Python IDE.

### 1. Clone the repository

```powershell
git clone https://github.com/rohits03321-dotcom/zomato-order-intelligence.git
cd zomato-order-intelligence
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Generate datasets

```powershell
python data/generate_data.py
```

### 6. Run tests

```powershell
python -m pytest -v
```

### 7. Compile Python files

```powershell
python -m compileall -q app guardrails src scripts
```

## Evaluation Reports

Project evaluation outputs are stored in the `reports/` directory.

These include:

- Data audit and EDA reports.
- Statistical hypothesis-testing results.
- ETA model evaluation.
- Customer intelligence and anomaly detection results.
- Ticket triage evaluation.
- Retrieval comparison.
- RAG threshold sweep.
- Input and output guardrail evaluation.
- Judge and human evaluation results.

## Technologies Used

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- ChromaDB
- Sentence Transformers
- BM25
- Joblib
- Pytest
- Git and GitHub

## Limitations and Transparency

This project is an educational capstone built using synthetic data.

Some Part D components use deterministic or heuristic implementations rather than production LLMs:

- Ticket classification uses rule-based logic.
- RAG responses return retrieved policy text.
- Cross-encoder evaluation uses a hybrid fallback.
- The judge uses deterministic scoring rules.
- Input and content guardrails use keyword and pattern-based checks.

These components demonstrate the intended workflows but should not be considered production-grade AI safety or customer-support systems.

## Project Status

Parts A, B, C, D, and E have been implemented and evaluated. Docker container verification remains untested.

The repository is undergoing final integration, documentation, testing, and submission verification.

## Author

AI & Machine Learning Capstone Project

**Project:** Zomato Order Intelligence Platform
