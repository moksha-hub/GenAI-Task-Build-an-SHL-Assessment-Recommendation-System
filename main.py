
import pandas as pd
import numpy as np
import json
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from collections import defaultdict
import os

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DATA_PATH = "data/shl_assessments.json"
DATASET_FILE = "Gen_AI Dataset.xlsx"
TRAIN_SHEET = "Train-Set"
TEST_SHEET = "Test-Set"
METRICS_OUTPUT = "Mokshagna_K.csv"
PREDICTIONS_OUTPUT = "Mokshagna_K_Test_Predictions.csv"

# ==============================================================================
# ENGINE CLASS
# ==============================================================================
class SHLRecommendationEngine:
    def __init__(self, data_path=DATA_PATH):
        print("Initializing Engine...")
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found at {data_path}")
            
        with open(data_path, 'r', encoding='utf-8') as f:
            self.assessments = json.load(f)
        
        self.texts = [self._to_text(a) for a in self.assessments]
        
        print("Loading SBERT Model...")
        self.retriever = SentenceTransformer('all-MiniLM-L6-v2')
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        print("Building Index...")
        embeddings = self.retriever.encode(self.texts, convert_to_numpy=True)
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        print(f"Engine Ready with {len(self.assessments)} assessments.")

    def _to_text(self, a):
        parts = [
            f"Assessment: {a.get('name', '')}",
            f"Category: {a.get('category', '')}",
            f"Description: {a.get('description', '')}", 
            f"Job Levels: {', '.join(a.get('job_levels', []))}",
            f"Focus Areas: {', '.join(a.get('focus_areas', []))}",
            f"Test Types: {', '.join(a.get('test_type', []))}"
        ]
        return ". ".join(parts)

    def _enhance_query(self, query: str) -> str:
        enhancements = []
        q_lower = query.lower()
        mapping = {
            "entry": "entry level graduate", "graduate": "entry level graduate",
            "manager": "manager leadership", "senior": "senior professional",
            "python": "software development coding", "java": "software development coding",
            "sales": "sales business development", "customer": "customer service"
        }
        for k, v in mapping.items():
            if k in q_lower: enhancements.append(v)
        
        if enhancements:
            return f"{query} {' '.join(list(set(enhancements)))}"
        return query

    def recommend(self, query: str, max_results: int = 10):
        enhanced_query = self._enhance_query(query)
        q_emb = self.retriever.encode([enhanced_query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        k = min(max_results * 20, len(self.assessments))
        scores, indices = self.index.search(q_emb, k)
        
        pairs = [[query, self.texts[i]] for i in indices[0]]
        rerank_scores = self.reranker.predict(pairs)
        
        results = []
        for i, (idx, retrieval_score) in enumerate(zip(indices[0], scores[0])):
            rerank_score = 1 / (1 + np.exp(-rerank_scores[i]))
            hybrid_score = 0.3 * retrieval_score + 0.7 * rerank_score
            results.append((hybrid_score, self.assessments[idx]))
        
        results.sort(key=lambda x: x[0], reverse=True)
        return [r[1] for r in results[:max_results]]

# ==============================================================================
# VALIDATION UTILS
# ==============================================================================
def normalize_url(url):
    if pd.isna(url): return ""
    url = str(url).strip().lower().rstrip('/')
    if '/view/' in url: url = url.split('/view/')[-1].rstrip('/')
    return url

def url_match(pred_url, truth_url):
    p, t = normalize_url(pred_url), normalize_url(truth_url)
    return t in p or p in t

def compute_metrics(predicted_urls, relevant_urls):
    metrics = {}
    num_relevant = len(relevant_urls)
    if num_relevant == 0: 
        return {f"Recall@{k}": 0 for k in [1,3,5,10]} | {"MRR": 0, "Hit@10": 0}

    # Recall & Precision
    for k in [1, 3, 5, 10]:
        top_k = predicted_urls[:k]
        hits = sum(1 for p in top_k if any(url_match(p, r) for r in relevant_urls))
        metrics[f"Recall@{k}"] = hits / num_relevant
        metrics[f"Precision@{k}"] = hits / k
    
    # MRR
    rr = 0
    for i, p in enumerate(predicted_urls[:10], 1):
        if any(url_match(p, r) for r in relevant_urls):
            rr = 1 / i
            break
    metrics["MRR"] = rr
    metrics["Hit@10"] = 1 if metrics["Recall@10"] > 0 else 0
    return metrics

# ==============================================================================
# PIPELINE STEPS
# ==============================================================================
def validate_train_set(engine):
    print("\n--- STEP 1: VALIDATION (Train Set) ---")
    try:
        df = pd.read_excel(DATASET_FILE, sheet_name=TRAIN_SHEET)
    except Exception as e:
        print(f"Error loading train sheet: {e}")
        return

    # Group Ground Truth
    ground_truth = defaultdict(list)
    for _, row in df.iterrows():
        q, u = row['Query'], row.iloc[1]
        if pd.notna(u): ground_truth[q].append(str(u).strip())

    all_metrics = []
    print(f"Evaluating {len(ground_truth)} unique queries...")
    for i, (query, relevant_urls) in enumerate(ground_truth.items(), 1):
        print(f"[{i}/{len(ground_truth)}] Processing...")
        recs = engine.recommend(query, max_results=10)
        pred_urls = [r['url'] for r in recs]
        
        metrics = compute_metrics(pred_urls, relevant_urls)
        metrics["Query"] = query[:80]
        metrics["Num_Relevant"] = len(relevant_urls)
        all_metrics.append(metrics)
    
    # Save & Print Summary
    res_df = pd.DataFrame(all_metrics)
    # Order columns
    cols = ["Query", "Num_Relevant", "Recall@10", "Precision@10", "MRR", "Hit@10"]
    cols += [c for c in res_df.columns if c not in cols]
    res_df = res_df[cols]
    
    res_df.to_csv(METRICS_OUTPUT, index=False)
    
    print("\n📊 AVG METRICS (Train Set):")
    for m in ["Recall@10", "MRR", "Hit@10"]:
        print(f"  Mean {m}: {res_df[m].mean():.4f}")
    print(f"✅ Metrics saved to {METRICS_OUTPUT}")

def generate_test_predictions(engine):
    print("\n--- STEP 2: PREDICTION (Test Set) ---")
    try:
        df = pd.read_excel(DATASET_FILE, sheet_name=TEST_SHEET)
    except Exception as e:
        print(f"Error loading test sheet: {e}")
        return

    predictions = []
    print(f"Predicting for {len(df)} unlabeled queries...")
    for idx, row in df.iterrows():
        query = row['Query']
        recs = engine.recommend(query, max_results=10)
        for rank, r in enumerate(recs, 1):
            predictions.append({
                "Query_ID": idx + 1,
                "Query": query,
                "Rank": rank,
                "Assessment_Name": r['name'],
                "URL": r['url']
            })
            
    out_df = pd.DataFrame(predictions)
    # Strict Format: Query, Assessment_url
    final_df = out_df[["Query", "URL"]].rename(columns={"URL": "Assessment_url"})
    final_df.to_csv(PREDICTIONS_OUTPUT, index=False)
    print(f"✅ Predictions saved to {PREDICTIONS_OUTPUT} (Format: Query, Assessment_url)")

# ==============================================================================
# ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    print("SHL Assessment Recommendation System (Unified App)")
    engine = SHLRecommendationEngine()
    
    validate_train_set(engine)
    generate_test_predictions(engine)
    
    print("\n=== COMPLETE ===")
