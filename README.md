# FraudGuard — AI-Powered Credit Card Fraud Detection System

A full-stack fraud detection application that combines a PyTorch neural network classifier with a Retrieval-Augmented Generation (RAG) pipeline to detect and explain suspicious credit card transactions in real time.

---

## Overview

FraudGuard takes a 30-feature transaction vector (Time, V1–V28 via PCA, Amount), runs it through a trained binary classifier, and — when fraud is detected — queries a vector database of known fraud cases to generate a natural-language explanation via Google Gemini.

The web interface has two pages:

- **Transaction Analysis** — manually enter or pick a sample transaction, get an instant fraud probability and an AI-generated explanation for flagged transactions.
- **Admin Monitoring** — stream the entire synthetic dataset through the model in real time, watch live metrics update (total, normal, fraud count, fraud rate), and receive toast notifications for every detected fraud.

---

## Architecture

```
creditcard.csv
     │
     ▼
FraudClassifier.ipynb          ← training, evaluation, artefact export
     │
     ├── outputs/models/fraud_classifier.pt   (PyTorch weights)
     ├── outputs/models/scaler.pkl            (StandardScaler)
     └── outputs/reports/fraud_predictions.csv
                  │
                  ▼
     build_knowledge_base.py   ← embeds fraud cases → ChromaDB
                  │
                  ▼
          outputs/chroma_db/   (vector store, git-ignored)

HTTP Request
     │
     ▼
src/api/main.py  (FastAPI)
     ├── GET  /          → index.html  (Transaction Analysis UI)
     ├── GET  /admin     → admin.html  (Live Monitoring UI)
     ├── POST /predict   → classifier + RAG pipeline
     │        └── src/rag/rag_pipeline.py
     │               ├── ChromaDB  (semantic search, top-5 cases)
     │               └── Gemini 2.5 Flash  (explanation generation)
     └── GET  /stream    → Server-Sent Events from synthetic dataset
```

---

## Model

**Architecture** — Feed-forward neural network

| Layer | Units | Activation |
|-------|-------|------------|
| Input | 30 | — |
| Linear | 64 | ReLU + Dropout 0.3 |
| Linear | 32 | ReLU + Dropout 0.3 |
| Output | 1 | Sigmoid (BCEWithLogitsLoss) |

**Training details**

| Setting | Value |
|---------|-------|
| Dataset | Kaggle Credit Card Fraud (284,807 transactions, 492 fraud) |
| Train / Test split | 80 / 20 |
| Optimizer | Adam (lr = 0.001) |
| Loss | BCEWithLogitsLoss (pos_weight = 40) |
| Epochs | 100 |
| Device | CUDA |

**Results (epoch 100)**

| Metric | Score |
|--------|-------|
| Precision | ~0.81 |
| Recall | ~0.82 |
| F1 | ~0.81 |

The high `pos_weight` compensates for the extreme class imbalance (fraud is ~0.17 % of all transactions).

---

## RAG Pipeline

1. **Knowledge base** — `build_knowledge_base.py` reads `fraud_predictions.csv`, embeds each row's `explanation` text with `all-MiniLM-L6-v2`, and stores the vectors in a persistent ChromaDB collection (`fraud_cases`).
2. **Query** — When the model flags a transaction, `rag_pipeline.py` encodes the contextual question (amount, hour, probability), retrieves the 5 most similar fraud cases from ChromaDB, and sends a structured prompt to Gemini 2.5 Flash.
3. **Response** — Gemini returns a Turkish-language analysis comparing the flagged transaction to historical patterns.

---

## Project Structure

```
Proje.V2/
├── data/
│   ├── raw/                        # creditcard.csv — place here manually (git-ignored)
│   └── synthetic/                  # generated synthetic dataset
├── src/
│   ├── api/
│   │   ├── main.py                 # FastAPI application
│   │   ├── templates/
│   │   │   ├── index.html          # Transaction Analysis UI
│   │   │   └── admin.html          # Admin Monitoring UI
│   │   └── static/
│   ├── model/
│   │   ├── FraudClassifier.py      # Model class definition
│   │   └── FraudClassifier.ipynb  # Training & evaluation notebook
│   └── rag/
│       ├── build_knowledge_base.py # Builds ChromaDB vector store
│       └── rag_pipeline.py         # Semantic search + Gemini generation
├── outputs/
│   ├── models/                     # fraud_classifier.pt, scaler.pkl (git-ignored)
│   └── reports/                    # confusion_matrix.png, fraud_predictions.csv
├── requirements.txt
├── .env                            # API keys — never committed
└── .gitignore
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/furkanckbln/AIM-Project-V2.git
cd AIM-Project-V2
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU / CUDA:** `requirements.txt` installs the CPU build of PyTorch. For CUDA 12.6 support run:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu126
> ```

### 3. Configure environment variables

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_google_api_key_here
```

### 4. Place the dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at:

```
data/raw/creditcard.csv
```

### 5. Train the model

Open and run all cells in `src/model/FraudClassifier.ipynb`. This produces:

- `outputs/models/fraud_classifier.pt`
- `outputs/models/scaler.pkl`
- `outputs/reports/fraud_predictions.csv`
- `outputs/reports/confusion_matrix.png`

### 6. Build the knowledge base

```bash
python src/rag/build_knowledge_base.py
```

### 7. Start the server

Run from the project root so Python resolves the `src.*` package imports correctly:

```bash
uvicorn src.api.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Transaction Analysis UI |
| `GET` | `/admin` | Admin Monitoring UI |
| `POST` | `/predict` | Predict fraud for a single transaction |
| `GET` | `/stream?interval=1.0` | SSE stream of synthetic dataset predictions |
| `POST` | `/monitoring/start` | Set monitoring state to running |
| `POST` | `/monitoring/stop` | Stop the monitoring stream |

### `POST /predict` — request body

```json
{
  "features": [52200, -0.31, 1.11, 1.07, ..., 43.25]
}
```

`features` is a list of **30 floats** in this order: `Time`, `V1`–`V28`, `Amount`.

### `POST /predict` — response (fraud case)

```json
{
  "is_fraud": true,
  "fraud_probability": 97.3,
  "rag_explanation": "Bu işlem gece saatlerinde ...",
  "warning": "⚠️ Bu işlem fraud olabilir. Lütfen müşteri temsilcinize ulaşın."
}
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Deep Learning | PyTorch 2.11 + CUDA |
| Metrics | TorchMetrics 1.9 |
| ML Utilities | scikit-learn 1.8 |
| Data | pandas 2.3, numpy 2.4 |
| Web Framework | FastAPI 0.135, Uvicorn |
| Vector Database | ChromaDB 1.5 |
| Embeddings | sentence-transformers 5.4 (`all-MiniLM-L6-v2`) |
| LLM | Google Gemini 2.5 Flash (`google-genai`) |
| Frontend | Vanilla HTML/CSS/JS, Jinja2 templates |

---

## Notes

- The `data/raw/` directory and all trained model artefacts (`.pt`, `.pkl`) are excluded from version control via `.gitignore`.
- The `outputs/chroma_db/` vector store is also git-ignored; rebuild it with `build_knowledge_base.py` after cloning.
- The Admin Monitoring page reads `data/synthetic/synthetic_fraud_data.csv` and streams predictions via Server-Sent Events at a configurable interval (0.2 s – 2 s).
