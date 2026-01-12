from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse

from .utils_text import clean_text

RISK_KEYWORDS = {
    "revenue_cutoff": ["cut-off", "cutoff", "period end", "prior to delivery", "recognized prior"],
    "manual_journal_entries": ["manual journal", "journal entries", "posted within two days"],
    "control_override": ["bypassed", "override", "disabled", "bypassed for", "was disabled"],
    "duplicate_invoices": ["duplicate invoice", "duplicate invoices", "duplicate invoice check"],
    "three_way_match": ["three-way match", "three way match"],
    "access_controls": ["access review", "terminated users", "deprovisioned", "privileged accounts", "MFA"],
}

CONTROL_GAP_PATTERNS = [
    ("Duplicate invoice check", r"duplicate invoice.*(disabled|not|bypass|bypassed)"),
    ("Three-way match", r"three-way match.*(bypass|bypassed|not|required)"),
    ("Revenue cutoff review", r"revenue.*(recognized prior|prior to delivery|cut[- ]?off)"),
    ("User access review", r"(access reviews were not performed|not performed)"),
    ("Timely deprovisioning", r"(terminated users).*?(after|removed after).*?(days|7\+ days)"),
]

def load_mock_index(artifacts_dir: str = "artifacts"):
    art = Path(artifacts_dir)
    if not (art / "tfidf_vectorizer.json").exists():
        raise FileNotFoundError("Mock index not found. Run: python -m src.build_index")

    vec_cfg = json.loads((art / "tfidf_vectorizer.json").read_text(encoding="utf-8"))
    meta = json.loads((art / "doc_meta.json").read_text(encoding="utf-8"))
    texts = json.loads((art / "doc_texts.json").read_text(encoding="utf-8"))
    X = sparse.load_npz(art / "tfidf_matrix.npz")

    # Rebuild vectorizer
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=tuple(vec_cfg["ngram_range"]), max_features=vec_cfg["max_features"])
    vectorizer.vocabulary_ = {k: int(v) for k, v in vec_cfg["vocabulary_"].items()}
    vectorizer.idf_ = np.array(vec_cfg["idf_"], dtype=float)
    vectorizer._tfidf._idf_diag = sparse.spdiags(vectorizer.idf_, diags=0, m=len(vectorizer.idf_), n=len(vectorizer.idf_))

    return vectorizer, X, meta, texts

def retrieve(query: str, k: int = 5, artifacts_dir: str = "artifacts"):
    vectorizer, X, meta, texts = load_mock_index(artifacts_dir)
    q = clean_text(query)
    qv = vectorizer.transform([q])
    scores = (X @ qv.T).toarray().ravel()
    top_idx = np.argsort(-scores)[:k]
    results = []
    for i in top_idx:
        results.append({
            "score": float(scores[i]),
            "meta": meta[i],
            "text": texts[i]
        })
    return results

def extract_evidence_snippet(text: str, keyword_list: List[str]) -> str:
    # Return a cleaner sentence-level snippet around the first keyword hit.
    for kw in keyword_list:
        m = re.search(re.escape(kw), text, flags=re.IGNORECASE)
        if not m:
            continue
        i = m.start()

        # find sentence boundary before i
        left = text.rfind(".", 0, i)
        left = text.rfind("\n", 0, i) if left == -1 else left
        left = 0 if left == -1 else left + 1

        # find sentence boundary after i
        right = text.find(".", i)
        right_nl = text.find("\n", i)
        if right == -1 or (right_nl != -1 and right_nl < right):
            right = right_nl
        right = len(text) if right == -1 else right + 1

        snippet = " ".join(text[left:right].split())
        return snippet[:260]
    return ""

def build_output(query: str, retrieved: List[Dict[str, Any]]) -> Dict[str, Any]:
    # Build summary bullets from top docs (metadata-driven)
    summary = []
    for r in retrieved[:3]:
        m = r["meta"]
        summary.append(f"{m['company']} FY{m['year']} ({m['process']}): risk_level={m['risk_level']}")

    # Risk indicators
    risk_indicators = []
    combined_text = "\n\n".join([r["text"] for r in retrieved])

    for risk_area, kws in RISK_KEYWORDS.items():
        snippet = extract_evidence_snippet(combined_text, kws)
        if snippet:
            risk_indicators.append({
                "risk_area": risk_area,
                "evidence_quote": snippet[:240],
                "why_it_matters": "May indicate elevated audit risk; requires further investigation and evidence."
            })

    # Control gaps
    control_gaps = []
    for control, pattern in CONTROL_GAP_PATTERNS:
        m = re.search(pattern, combined_text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            evidence = " ".join(m.group(0).split())
            control_gaps.append({
                "control": control,
                "issue": "Potential control weakness or exception observed in excerpts.",
                "evidence_quote": evidence[:240]
            })

    # Overall risk: use retrieved doc risk_level majority + presence of indicators
    levels = [r["meta"]["risk_level"] for r in retrieved]
    level_score = {"Low": 0, "Medium": 1, "High": 2}
    avg = sum(level_score.get(x, 0) for x in levels) / max(1, len(levels))
    overall = "Low" if avg < 0.7 else ("Medium" if avg < 1.5 else "High")
    if len(risk_indicators) >= 3 or len(control_gaps) >= 2:
        overall = "High" if overall != "High" else "High"

    return {
        "summary_bullets": summary[:6],
        "risk_indicators": risk_indicators,
        "control_gaps": control_gaps,
        "overall_risk": overall,
        "mode": "mock_offline_tfidf"
    }

def analyze_query(query: str, artifacts_dir: str = "artifacts", top_k: int = 5) -> Dict[str, Any]:
    retrieved = retrieve(query, k=top_k, artifacts_dir=artifacts_dir)
    return build_output(query, retrieved)

if __name__ == "__main__":
    q = "Identify control weaknesses related to duplicate invoices and three-way match."
    out = analyze_query(q, top_k=6)
    print(json.dumps(out, indent=2))