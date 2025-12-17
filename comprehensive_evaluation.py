"""
Comprehensive Model Evaluation on Gen_AI Dataset.xlsx
Computes ALL possible metrics for the SHL Recommendation Model
"""

import pandas as pd
import numpy as np
import json
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from collections import defaultdict

# ============================================================================
# RECOMMENDER ENGINE
# ============================================================================
class SHLRecommendationEngine:
    def __init__(self, data_path="data/shl_assessments.json"):
        print("Initializing Engine...")
        with open(data_path, 'r', encoding='utf-8') as f:
            self.assessments = json.load(f)
        
        self.texts = [self._to_text(a) for a in self.assessments]
        self.retriever = SentenceTransformer('all-MiniLM-L6-v2')
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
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
        if any(w in q_lower for w in ["entry", "junior", "fresh", "graduate"]):
            enhancements.append("entry level graduate")
        if any(w in q_lower for w in ["manager", "lead", "director", "executive"]):
            enhancements.append("manager leadership")
        if any(w in q_lower for w in ["senior", "experienced"]):
            enhancements.append("senior professional")
        if any(w in q_lower for w in ["code", "program", "develop", "software", "python", "java", ".net", "sql"]):
            enhancements.append("software development programming technical coding")
        if any(w in q_lower for w in ["sales", "account", "business development"]):
            enhancements.append("sales business development")
        if any(w in q_lower for w in ["customer", "service", "support"]):
            enhancements.append("customer service support contact center")
        if enhancements:
            return f"{query} {' '.join(enhancements)}"
        return query

    def recommend(self, query: str, max_results: int = 10):
        enhanced_query = self._enhance_query(query)
        q_emb = self.retriever.encode([enhanced_query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        k = min(max_results * 20, len(self.assessments))  # Fetch top 200 for reranking to improve recall
        scores, indices = self.index.search(q_emb, k)
        
        pairs = [[query, self.texts[i]] for i in indices[0]]
        rerank_scores = self.reranker.predict(pairs)
        
        results = []
        for i, (idx, retrieval_score) in enumerate(zip(indices[0], scores[0])):
            rerank_score = 1 / (1 + np.exp(-rerank_scores[i]))
            hybrid_score = 0.3 * retrieval_score + 0.7 * rerank_score
            results.append((hybrid_score, self.assessments[idx]['url']))
        
        results.sort(key=lambda x: x[0], reverse=True)
        return [r[1] for r in results[:max_results]]

# ============================================================================
# METRICS UTILS
# ============================================================================
def normalize_url(url):
    if pd.isna(url): return ""
    url = str(url).strip().lower().rstrip('/')
    if '/view/' in url:
        url = url.split('/view/')[-1].rstrip('/')
    return url

def url_match(pred_url, truth_url):
    pred = normalize_url(pred_url)
    truth = normalize_url(truth_url)
    return truth in pred or pred in truth

def compute_metrics(predicted_urls, relevant_urls):
    """Compute all metrics for a single query"""
    metrics = {}
    
    # Convert relevant to set for lookup
    relevant_normalized = {normalize_url(u) for u in relevant_urls if u}
    num_relevant = len(relevant_normalized)
    
    if num_relevant == 0:
        return {f"Recall@{k}": 0 for k in [1,3,5,10]} | {f"Precision@{k}": 0 for k in [1,3,5,10]} | {"MRR": 0, "AP": 0, "Hit@10": 0}
    
    # Recall@K and Precision@K
    for k in [1, 3, 5, 10]:
        top_k = predicted_urls[:k]
        hits = sum(1 for p in top_k if any(url_match(p, r) for r in relevant_urls))
        metrics[f"Recall@{k}"] = hits / num_relevant
        metrics[f"Precision@{k}"] = hits / k
    
    # MRR (Mean Reciprocal Rank)
    rr = 0
    for i, p in enumerate(predicted_urls[:10], 1):
        if any(url_match(p, r) for r in relevant_urls):
            rr = 1 / i
            break
    metrics["MRR"] = rr
    
    # Average Precision (AP)
    ap = 0
    hits = 0
    for i, p in enumerate(predicted_urls[:10], 1):
        if any(url_match(p, r) for r in relevant_urls):
            hits += 1
            ap += hits / i
    metrics["AP"] = ap / num_relevant if num_relevant > 0 else 0
    
    # Hit@10 (1 if any relevant in top 10, else 0)
    metrics["Hit@10"] = 1 if metrics["Recall@10"] > 0 else 0
    
    return metrics

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 60)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("Dataset: Gen_AI Dataset.xlsx (Train-Set)")
    print("=" * 60)
    
    # Load data
    df = pd.read_excel('Gen_AI Dataset.xlsx', sheet_name='Train-Set')
    print(f"Loaded {len(df)} rows from Train-Set")
    
    # Group by query to get all relevant URLs per query
    ground_truth = defaultdict(list)
    for _, row in df.iterrows():
        query = row['Query']
        url = row.iloc[1]  # 2nd column is URL
        if pd.notna(url) and str(url).strip():
            ground_truth[query].append(str(url).strip())
    
    print(f"Found {len(ground_truth)} unique queries\n")
    
    # Initialize engine
    engine = SHLRecommendationEngine()
    
    # Evaluate each query
    all_results = []
    all_metrics = []
    
    for i, (query, relevant_urls) in enumerate(ground_truth.items(), 1):
        print(f"[{i}/{len(ground_truth)}] Processing query...")
        
        # Get predictions
        predicted_urls = engine.recommend(query, max_results=10)
        
        # Compute metrics
        metrics = compute_metrics(predicted_urls, relevant_urls)
        metrics["Query"] = query[:100]
        metrics["Num_Relevant"] = len(relevant_urls)
        metrics["Predicted_URL_1"] = predicted_urls[0] if predicted_urls else ""
        
        all_metrics.append(metrics)
    
    # Create DataFrame
    results_df = pd.DataFrame(all_metrics)
    
    # Reorder columns
    col_order = ["Query", "Num_Relevant", "Predicted_URL_1", 
                 "Recall@1", "Recall@3", "Recall@5", "Recall@10",
                 "Precision@1", "Precision@3", "Precision@5", "Precision@10",
                 "MRR", "AP", "Hit@10"]
    results_df = results_df[col_order]
    
    # Save to CSV
    results_df.to_csv("Mokshagna_K.csv", index=False)
    
    # Print Summary
    print("\n" + "=" * 60)
    print("📊 AGGREGATE METRICS (Mean across all queries)")
    print("=" * 60)
    
    metric_cols = ["Recall@1", "Recall@3", "Recall@5", "Recall@10",
                   "Precision@1", "Precision@3", "Precision@5", "Precision@10",
                   "MRR", "AP", "Hit@10"]
    
    for col in metric_cols:
        mean_val = results_df[col].mean()
        print(f"  Mean {col}: {mean_val:.4f}")
    
    print(f"\n✅ Detailed results saved to: Mokshagna_K.csv")
    print(f"   Total Queries: {len(ground_truth)}")
    print(f"   Total Assessments: {len(engine.assessments)}")

if __name__ == "__main__":
    main()
