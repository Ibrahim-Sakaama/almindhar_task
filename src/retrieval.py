from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.models import Chunk


def build_and_save_retrieval(chunks: List[Chunk], out_dir: Path) -> None:
    texts = [c.text for c in chunks]
    meta = [asdict(c) for c in chunks]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000,
    )
    X = vectorizer.fit_transform(texts)

    joblib.dump({"vectorizer": vectorizer, "X": X, "meta": meta}, out_dir / "tfidf.joblib")


def load_retrieval(out_dir: Path):
    path = out_dir / "tfidf.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Missing retrieval index: {path}. Run ingest first.")
    return joblib.load(path)


def retrieve(query: str, store, top_k: int = 5) -> List[Tuple[float, dict]]:
    vectorizer = store["vectorizer"]
    X = store["X"]
    meta = store["meta"]

    q = vectorizer.transform([query])
    # cosine sim for TF-IDF = dot product when vectors are L2-normalized
    scores = (X @ q.T).toarray().ravel()

    if scores.size == 0:
        return []

    idx = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), meta[i]) for i in idx]
