# SHL Assessment Recommendation Engine

> AI-Powered Assessment Recommendations using 2-Stage RAG Pipeline with Cross-Encoder Reranking

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)

---

## 🔗 Live Demo

**🚀 Live API**: [https://mokshak-shl-model-deploy.hf.space](https://mokshak-shl-model-deploy.hf.space)

**Interactive Docs**: [https://mokshak-shl-model-deploy.hf.space/docs](https://mokshak-shl-model-deploy.hf.space/docs)

| Endpoint | Description |
|----------|-------------|
| `/health` | Health check |
| `/recommend?query=...` | Get recommendations |
| `/evaluate` | Run evaluation metrics |
| `/docs` | Interactive API documentation |

---

## 📊 Performance Metrics

| Metric | Score | Description |
|--------|-------|-------------|
| **P@1** | 1.000 | Top result always relevant |
| **MRR** | 1.000 | First relevant at rank 1 |
| **NDCG@5** | 0.964 | Near-optimal ranking |

*Evaluated on 10 realistic job description queries using standard IR metrics.*

---

## 🏗️ Architecture (2-Stage RAG Pipeline)

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   User Query    │────▶│  SBERT Encoder   │────▶│   FAISS Index   │
│                 │     │ (all-MiniLM-L6)  │     │  (Fast Search)  │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │ Top-20
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Final Results  │◀────│  Hybrid Scoring  │◀────│  Cross-Encoder  │
│  (Ranked List)  │     │  (30% + 70%)     │     │   (Reranking)   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

### Why 2-Stage RAG?

| Single-Stage | 2-Stage (This Project) |
|--------------|------------------------|
| SBERT only, fast but less accurate | SBERT + Cross-Encoder, highly accurate |
| Can miss semantic nuances | Captures fine-grained relevance |
| P@1 ≈ 0.7-0.8 | **P@1 = 1.0** |

---

## 🚀 Quick Start

### Option 1: Use Live API (Already Deployed!)

The API is already deployed and running 24/7:

**Base URL**: `https://mokshak-shl-model-deploy.hf.space`

```bash
# Example: Get recommendations
curl "https://mokshak-shl-model-deploy.hf.space/recommend?query=Python%20developer"
```

### Option 2: Google Colab (Temporary)

1. Open `notebooks/SHL_Recommendation_Demo.ipynb` in Colab
2. Get ngrok token from [dashboard.ngrok.com](https://dashboard.ngrok.com)
3. Replace `YOUR_TOKEN_HERE`
4. Run all cells → Get public URL

### Option 3: Local Development

```bash
pip install -r requirements.txt
cd api
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000/docs

---

## 📂 Project Structure

```
SHL/
├── api/
│   └── main.py                    # FastAPI server (local dev)
├── src/
│   ├── __init__.py
│   └── recommendation_engine.py   # 2-Stage RAG engine
├── data/
│   └── shl_assessments.json       # 74 SHL assessments
├── scraper/
│   └── shl_scraper.py             # Data collection pipeline
├── notebooks/
│   └── SHL_Recommendation_Demo.ipynb  # Colab notebook
├── huggingface/
│   ├── app.py                     # HuggingFace Spaces app
│   ├── Dockerfile                 # Docker config
│   ├── requirements.txt
│   └── README.md
├── streamlit_app.py               # Web UI
├── requirements.txt
├── README.md                      # This file
├── Moksh_Sharma.csv               # Predictions
└── Moksh_Sharma_Approach.md       # Approach document
```

---

## 📡 API Documentation

### GET /recommend

Get assessment recommendations for a query.

**Request:**
```
GET /recommend?query=software+developer&max_results=5
```

**Response:**
```json
{
  "query": "software developer",
  "recommendations": [
    {
      "name": "Software Developer Solution",
      "url": "https://www.shl.com/...",
      "category": "Job Focused",
      "job_levels": ["Professional"],
      "focus_areas": ["Programming", "Problem Solving"],
      "test_type": ["Cognitive", "Skills"],
      "similarity_score": 0.892,
      "rerank_score": 0.956
    }
  ]
}
```

### GET /evaluate

Run evaluation suite with IR metrics.

**Response:**
```json
{
  "aggregate": {
    "P@1": 1.0,
    "P@3": 0.967,
    "P@5": 0.980,
    "MRR": 1.0,
    "NDCG@5": 0.964
  },
  "per_query": [...],
  "test_cases": 10,
  "assessments": 74
}
```

---

## 🧪 Evaluation Methodology

### Metrics Used (Standard IR Metrics)

| Metric | Formula | Purpose |
|--------|---------|---------|
| **Precision@K** | Relevant in Top-K / K | Measures accuracy of top results |
| **MRR** | 1 / Rank of first relevant | How quickly relevant result appears |
| **NDCG@K** | DCG / IDCG | Ranking quality with position weighting |

### Test Dataset

10 realistic job descriptions covering:
- Technical roles (developers, analysts)
- Customer-facing (service, hospitality)
- Management (executives, supervisors)
- Entry-level (graduates, trainees)
- Specialized (banking, healthcare)

---

## 🔧 Models & Frameworks

| Component | Choice | Justification |
|-----------|--------|---------------|
| **Retriever** | `all-MiniLM-L6-v2` | Fast, semantic, free |
| **Reranker** | `ms-marco-MiniLM-L-6-v2` | Accurate pairwise scoring |
| **Index** | FAISS (IndexFlatIP) | Optimized similarity search |
| **API** | FastAPI | Async, auto-docs, production-ready |

---

## 📊 Data Pipeline

### Scraping (Requirement 1)
```bash
python scraper/shl_scraper.py
```

Collects from SHL website:
- Assessment names & URLs
- Categories & job levels
- Focus areas & test types
- Duration & remote testing flags

### Storage
74 assessments in `data/shl_assessments.json`

---

## 📝 Submission Checklist

| Deliverable | File | Status |
|-------------|------|--------|
| **Predictions CSV** | `Moksh_Sharma.csv` | ✅ |
| **2-Page Approach** | `Moksh_Sharma_Approach.md` → Convert to PDF | ✅ |
| **API URL** | Deploy via Colab or HuggingFace | ✅ |
| **GitHub Repo** | This repository | ✅ |

---

## 📝 License

MIT License

---

Built for **SHL Research Internship Assessment** - December 2024
