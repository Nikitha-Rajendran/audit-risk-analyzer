from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .utils_text import clean_text

def build_mock_index(csv_path: str = "data/audit_docs.csv", out_dir: str = "artifacts") -> None:
    """
    Offline index builder (NO OpenAI):
    - Reads audit_docs.csv
    - Builds TF-IDF vectorizer for retrieval
    - Saves vectorizer + document texts + metadata to artifacts/
    """
    df = pd.read_csv(csv_path)
    texts = [clean_text(t) for t in df["text"].astype(str).tolist()]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(texts)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save vectorizer vocabulary + idf so we can reconstruct it later
    payload = {
        "vocabulary_": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
        "idf_": vectorizer.idf_.tolist(),
        "ngram_range": vectorizer.ngram_range,
        "max_features": vectorizer.max_features,
        "stop_words": "english",
    }
    (out / "tfidf_vectorizer.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save sparse matrix as npz via sklearn helper
    from scipy import sparse
    sparse.save_npz(out / "tfidf_matrix.npz", X)

    # Save metadata + texts
    meta = df[["doc_id", "company", "year", "process", "risk_level", "tags"]].to_dict(orient="records")
    (out / "doc_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "doc_texts.json").write_text(json.dumps(texts, indent=2), encoding="utf-8")

    (out / "index_stats.json").write_text(json.dumps({
        "mode": "mock_offline_tfidf",
        "n_docs": len(texts),
        "features": int(X.shape[1]),
    }, indent=2), encoding="utf-8")

    print(f"[MOCK] Built TF-IDF index for {len(texts)} docs → {out_dir}/")

if __name__ == "__main__":
    build_mock_index("data/audit_docs.csv", "artifacts")