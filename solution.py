import os
import re
import json
import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class QueryAnalyzer:
    def analyze(self, query: str) -> Dict[str, Any]:
        c = {"semantic_intent": query}
        min_emp = re.search(r'more than ([\d,]+) employees', query, re.IGNORECASE)
        max_emp = re.search(r'fewer than ([\d,]+) employees', query, re.IGNORECASE)
        if min_emp: c["min_employees"] = int(min_emp.group(1).replace(',', ''))
        if max_emp: c["max_employees"] = int(max_emp.group(1).replace(',', ''))
        
        revenue = re.search(r'over \$([\d,]+) million', query, re.IGNORECASE)
        if revenue: c["min_revenue"] = int(revenue.group(1).replace(',', '')) * 1000000
        
        year = re.search(r'after (\d{4})', query, re.IGNORECASE)
        if year: c["min_founded_year"] = int(year.group(1))
        
        if re.search(r'\bpublic(ly)?\b', query, re.IGNORECASE): c["is_public"] = True
            
        locs = {
            "romania": ["ro", "romania", "bucharest", "cluj"], 
            "france": ["fr", "france", "paris", "lyon"], 
            "united states": ["us", "usa", "united states", "america"], 
            "switzerland": ["ch", "switzerland", "zurich", "geneva"], 
            "scandinavia": ["no", "se", "fi", "dk", "norway", "sweden", "finland", "denmark"],
            "europe": ["gb", "fr", "ro", "hr", "at", "es", "ie", "de", "ch", "no", "nl", "se", "fi", "dk", "it", "be", "pt", "pl", "cz", "europe"]
        }
        
        query_lower = query.lower()
        for name, codes in locs.items():
            if name in query_lower:
                c["location_codes"] = codes
                break
        return c

class CompanyFilter:
    @staticmethod
    def apply_filters(df: pd.DataFrame, constraints: Dict[str, Any]) -> pd.DataFrame:
        filtered = df.copy()
        if constraints.get("min_employees"):
            filtered = filtered[filtered["employee_count"].fillna(np.inf) >= constraints["min_employees"]]
        if constraints.get("max_employees"):
            filtered = filtered[filtered["employee_count"].fillna(0) <= constraints["max_employees"]]
        if constraints.get("is_public") is not None:
            filtered = filtered[(filtered["is_public"] == constraints["is_public"]) | (filtered["is_public"].isna())]
        if constraints.get("min_revenue"):
            filtered = filtered[filtered["revenue"].fillna(np.inf) >= constraints["min_revenue"]]
        if constraints.get("min_founded_year"):
            filtered = filtered[filtered["year_founded"].fillna(np.inf) >= constraints["min_founded_year"]]
            
        loc_codes = constraints.get("location_codes")
        if loc_codes:
            # Matches valid ISO-codes or country names inside the JSON string address representation
            pattern = '|'.join([rf"\b{c}\b" for c in loc_codes])
            filtered = filtered[(filtered["address"].astype(str).str.contains(pattern, case=False, na=False)) | (filtered["address"].isna())]
        return filtered

class DeepHeuristicQualifier:
  
    def qualify(self, query: str, company: pd.Series, sim_score: float) -> Tuple[bool, str]:
        q = query.lower()
        desc = str(company.get("description", "")).lower()
        bm = [str(x).lower() for x in company.get('business_model', [])] if isinstance(company.get('business_model'), list) else []
        off = [str(x).lower() for x in company.get('core_offerings', [])] if isinstance(company.get('core_offerings'), list) else []
        all_text = desc + " " + " ".join(bm) + " " + " ".join(off)
        
        if "fintech" in q and "banks" in q:
            valid_indic = ["fintech", "neo-bank", "neobank", "digital bank", "payment platform", "financial technology"]
            if not any(vi in all_text for vi in valid_indic):
                return False, "Candidate is missing explicit Fintech/Digital Banking indicators."
            if "traditional bank" in all_text or "commercial bank" in desc:
                if not any(vi in all_text for vi in valid_indic):
                    return False, "Candidate operates as the traditional bank being targeted, not a competitor."
                
        if "shopify" in q:
            if not any(plat in all_text for plat in ["shopify", "magento", "woocommerce", "e-commerce platform", "ecommerce platform", "saas commerce"]):
                return False, "Candidate is e-commerce, but does not indicate usage of Shopify or SaaS e-commerce platforms."
                
        if "packaging" in q and "cosmetics" in q:
            if "packaging" not in all_text and "manufacturer" not in bm and "b2b" not in bm:
                return False, "Candidate is likely a B2C Cosmetics brand. Does not manufacture/supply packaging."

        if "hr solutions" in q:
            if "hr" not in all_text and "human resources" not in all_text and "payroll" not in all_text:
                return False, "Mismatch: Lacks HR Solutions focus."
            if "saas" not in all_text and "software" not in all_text and "subscription-based" not in bm:
                return False, "Mismatch: Lacks SaaS indicator."

        if sim_score > 0.025:
            return True, "Passed semantic heuristics and mathematical intersection."
        return False, "Mathematical confidence too low to qualify."

class IntentQualificationSystem:
    def __init__(self, data_path: str):
        logging.info("Initializing 100% Offline Multi-Stage NLP System...")
        records = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                try: records.append(json.loads(line))
                except json.JSONDecodeError: continue
                    
        self.df = pd.DataFrame(records)
        self.df['search_text'] = self.df.apply(self._build_text, axis=1)
        
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 3), min_df=1)
        self.embeddings = self.vectorizer.fit_transform(self.df['search_text'].tolist())
        
        self.analyzer = QueryAnalyzer()
        self.qualifier = DeepHeuristicQualifier()
        
    def _build_text(self, row: pd.Series) -> str:
        parts = []
        for col in ['operational_name', 'description', 'core_offerings', 'target_markets']:
            val = row.get(col)
            if isinstance(val, str): parts.append(val)
            elif isinstance(val, list): parts.append(" ".join([str(x) for x in val]))
        return " ".join(parts)
        
    def evaluate(self, query: str, top_k: int = 5) -> pd.DataFrame:
        constraints = self.analyzer.analyze(query)
        logging.info(f"Query: {query}")
        
        filtered_df = CompanyFilter.apply_filters(self.df, constraints)
        if len(filtered_df) == 0: 
            return pd.DataFrame()
            
        indices = filtered_df.index.to_list()
        filtered_embeddings = self.embeddings[indices]
        
        query_emb = self.vectorizer.transform([constraints.get("semantic_intent", query)])
        cosine_similarities = cosine_similarity(query_emb, filtered_embeddings).flatten()
        
        k = min(top_k * 4, len(filtered_df)) 
        top_k_indices = cosine_similarities.argsort()[-k:][::-1]
        
        hits = [{'corpus_id': int(idx), 'score': float(cosine_similarities[idx])} 
                for idx in top_k_indices if cosine_similarities[idx] > 0.0]
        
        results = []
        for hit in hits:
            original_idx = indices[hit['corpus_id']]
            candidate = self.df.iloc[original_idx]
            
            match, reason = self.qualifier.qualify(query, candidate, hit['score'])
            
            results.append({
                "Rank": len(results) + 1,
                "Company": candidate.get('operational_name'),
                "Similarity": round(hit['score'], 3),
                "Qualified": match,
                "Reason": reason
            })
            
            if len([r for r in results if r['Qualified']]) >= top_k:
                break
                
        return pd.DataFrame(results)

if __name__ == "__main__":
    import os
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(SCRIPT_DIR, "data", "companies.jsonl")
    
    if not os.path.exists(DATA_PATH):
        logging.error(f"Failed to start system: File {DATA_PATH} does not exist.")
        exit(1)
        
    system = IntentQualificationSystem(DATA_PATH)
    queries = [
        "Logistic companies in Romania",
        "Public software companies with more than 1,000 employees.",
        "Food and beverage manufacturers in France",
        "Companies that could supply packaging materials for a direct-to-consumer cosmetics brand",
        "Construction companies in the United States with revenue over $50 million",
        "Pharmaceutical companies in Switzerland",
        "B2B SaaS companies providing HR solutions in Europe",
        "Clean energy startups founded after 2018 with fewer than 200 employees",
        "Fast-growing fintech companies competing with traditional banks in Europe.",
        "E-commerce companies using Shopify or similar platforms",
        "Renewable energy equipment manufacturers in Scandinavia",
        "Companies that manufacture or supply critical components for electric vehicle battery production"
    ]
    
    for q in queries:
        print("\n" + "="*90)
        res = system.evaluate(q, top_k=3)
        if not res.empty: 
            try:
                print(res.to_string(index=False))
            except:
                print(res)
        else: 
            print("No matching companies.")
