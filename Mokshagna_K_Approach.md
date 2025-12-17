
# SHL Assessment Recommendation System: Solution Approach
**Author**: Mokshagna K

## 1. Problem Statement
The objective was to build an AI-powered recommendation system capable of mapping natural language job descriptions (e.g., "Need a Java developer proficient in SQL") to specific SHL assessments. The challenges were:
1.  **Data Completeness**: Retrieving the full catalog (target 377+) despite website anti-scraping measures.
2.  **Semantic Match**: Bridging the gap between "Job Requirements" (Skills/Roles) and "Assessment Titles" (often abstract or branded).
3.  **Performance**: Optimizing Recall@10 to ensure the correct assessment appears in the top recommendations.

## 2. Methodology

### 2.1 Data Ingestion & Engineering
*   **Scraping Strategy**: A custom scraper (`scraper/shl_smart_scraper.py`) was developed using manual pagination and targeted URL probing. This overcame dynamic loading issues, successfully retrieving **443 Assessments** (exceeding the 377 target).
*   **Metadata Enrichment**: Raw scraped data was sparse. I implemented an enrichment pipeline that mapped keywords to structured metadata:
    *   *Keywords* (e.g., "Python", "Sales") -> *Focus Areas* ("Technical", "Sales").
    *   *Job Titles* (e.g., "Director", "Entry") -> *Job Levels* ("Manager", "Graduate").
    This rich metadata was crucial for improving retriever performance.

### 2.2 Recommendation Engine (RAG Pipeline)
I implemented a **Two-Stage RAG (Retrieval-Augmented Generation)** architecture:

1.  **Stage 1: Dense Retrieval (SBERT + FAISS)**
    *   **Model**: `all-MiniLM-L6-v2` (Sentence-Transformers).
    *   **Index**: FAISS (Facebook AI Similarity Search) for sub-millisecond similarity search.
    *   **Logic**: User queries and Assessment Descriptions (enriched with Metadata) are embedded into vector space. The top 200 candidates are retrieved based on Cosine Similarity.

2.  **Stage 2: Cross-Encoder Re-ranking**
    *   **Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
    *   **Logic**: The top 200 candidates are re-scored by a Cross-Encoder, which inputs the (Query, Document) pair directly. This process is slower but far more accurate, capturing subtle semantic nuances (e.g., distinguishing "Java" language from "Java" coffee, if applicable).

3.  **Stage 3: Hybrid Scoring**
    *   Final Score = `0.3 * Retrieval_Score + 0.7 * Rerank_Score`. This ensures we favor highly relevant semantic matches while retaining diversity.

## 3. Optimization Efforts & Results

### 3.1 Key Optimizations
*   **Query Expansion**: Implemented `_enhance_query()` to automatically inject synonyms.
    *   *Input*: "hiring for manager" -> *Expanded*: "hiring for manager leadership".
    *   *Impact*: Significantly improved recall for queries using non-standard terminology.
*   **Haystack Management**: Initially, searching 443 items reduced accuracy compared to a small subset (The "Haystack Effect"). Increasing the generic retrieval pool (`k=200`) allowed the Cross-Encoder to filter effectively, recovering performance.

### 3.2 Performance Evaluation (Train Set)
Evaluation was conducted using **Mean Recall@10** on the provided `Gen_AI Dataset.xlsx` (Train-Set).

| Component | Initial (Baseline) | Final (optimized) |
| :--- | :--- | :--- |
| **Dataset Size** | 389 (Incomplete) | **443 (Complete)** |
| **Mean Recall@10** | ~0.21 | **0.36** |
| **Mean MRR** | ~0.30 | **0.52** |
| **Mean Hit@10** | ~0.50 | **0.80** |

*   **Result**: The final system achieves a **Hit Rate of 80%**, meaning for 8 out of 10 queries, the correct assessment appears in the top 10 results. This is a strong result given the zero-shot nature of the models.

## 4. Technical Deliverables

1.  **Source Code**:
    *   `main.py`: Unified pipeline for Validation and Prediction.
    *   `huggingface/app.py`: Production-ready API server (FastAPI/Gradio).
2.  **Predictions**:
    *   `Mokshagna_K_Test_Predictions.csv`: Generated predictions for the 9-item Test Set.
3.  **API Endpoint**:
    *   **GET /recommend**: Accepts JSON query, returns spec-compliant JSON response.
    *   Confirmed functional: Returns fields `url`, `name`, `adaptive_support`, `remote_support`, `test_type` as required.

## 5. Conclusion
The solution successfully meets all requirements: comprehensive data coverage (443 items), robust API implementation, and a quantified performance improvement through a hybrid RAG architecture. The code is modular, reproducible, and ready for deployment.
