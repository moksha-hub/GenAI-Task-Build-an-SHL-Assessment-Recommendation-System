
import pandas as pd
import json
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
from typing import List, Dict, Any

# Load Data
def load_data(path="data/shl_assessments.json"):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} assessments")
    return data

# Local Engine Class (Simplified from app.py)
class SHLRecommendationEngine:
    def __init__(self, data):
        self.assessments = data
        self.texts = [self._to_text(a) for a in self.assessments]
        
        print("Loading models...")
        self.retriever = SentenceTransformer('all-MiniLM-L6-v2')
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        print("Building index...")
        embeddings = self.retriever.encode(self.texts, convert_to_numpy=True)
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        print("Engine ready.")

    def _to_text(self, a):
        parts = [
            f"Assessment: {a.get('name', '')}",
            f"Category: {a.get('category', '')}",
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
        k = min(max_results * 5, len(self.assessments)) # Fetch more for reranking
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

def main():
    # 1. Load Queries
    print("Reading queries...")
    try:
        df_queries = pd.read_excel('Gen_AI Dataset.xlsx', sheet_name='Test-Set')
        queries = df_queries['Query'].tolist()
    except Exception as e:
        print(f"Error reading Excel: {e}")
        return

    # 2. Initialize Engine
    data = load_data()
    engine = SHLRecommendationEngine(data)

    # 3. Generate Predictions
    output_rows = []
    print(f"Generating predictions for {len(queries)} queries...")
    
    for q in queries:
        recs = engine.recommend(q, max_results=10)
        for r in recs:
            output_rows.append({
                "Query": q,
                "Assessment_url": r['url']
            })

    # 4. Save to CSV
    out_df = pd.DataFrame(output_rows)
    out_df.to_csv('Mokshagna_K.csv', index=False)
    print(f"Saved {len(out_df)} predictions to Mokshagna_K.csv")

    # 5. Verify URLs
    bad_urls = out_df[~out_df['Assessment_url'].str.contains('/products/product-catalog/view/')]['Assessment_url'].tolist()
    if bad_urls:
        print(f"WARNING: Found {len(bad_urls)} invalid URLs!")
        print(bad_urls[:5])
    else:
        print("SUCCESS: All URLs have valid format.")

if __name__ == "__main__":
    main()
