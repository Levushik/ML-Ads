from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

_MODEL_NAME: str = "deepvk/USER-bge-m3"
_WORDSTAT_PATH: Path = Path("data/wordstat_keywords.csv")
TOP_KEYWORDS_PER_GROUP: int = 20

_model: SentenceTransformer | None = None
_reference_texts: Dict[Tuple[str, str], List[str]] = {}
_reference_embeddings: Dict[Tuple[str, str], np.ndarray] = {}


def get_model() -> SentenceTransformer:
    """Lazily loads and returns the SentenceTransformer model."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def _load_reference_texts_from_csv() -> Dict[Tuple[str, str], List[str]]:
    """
    Reads wordstat_keywords.csv and returns a mapping
    (segment, product) -> list of top keywords by impressions.
    """
    try:
        df = pd.read_csv(_WORDSTAT_PATH)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return {}

    required = {"keyword", "impressions", "segment", "product"}
    if not required.issubset(df.columns):
        return {}

    df = df.dropna(subset=["keyword", "impressions", "segment", "product"])
    df["impressions"] = pd.to_numeric(df["impressions"], errors="coerce").fillna(0).astype(int)

    result: Dict[Tuple[str, str], List[str]] = {}
    for (segment, product), group in df.groupby(["segment", "product"]):
        top_keywords = (
            group.sort_values("impressions", ascending=False)
            .head(TOP_KEYWORDS_PER_GROUP)["keyword"]
            .tolist()
        )
        result[(segment, product)] = top_keywords
    return result


def _ensure_reference_texts() -> None:
    """Ensures that _reference_texts is loaded from the CSV file."""
    global _reference_texts
    if not _reference_texts:
        _reference_texts = _load_reference_texts_from_csv()


def _ensure_reference_embeddings() -> None:
    """
    Ensures that reference embeddings are computed for all (segment, product)
    pairs that have non‑empty keyword lists.
    """
    _ensure_reference_texts()
    if not _reference_texts:
        return

    model = get_model()
    for key, texts in _reference_texts.items():
        if key in _reference_embeddings or not texts:
            continue
        embs = model.encode(texts, normalize_embeddings=True)  # shape (n, dim)
        _reference_embeddings[key] = embs


def embed_text(text: str) -> np.ndarray:
    """
    Computes a normalized embedding vector for the given text.
    Returns a 1D numpy array.
    """
    model = get_model()
    vec = model.encode([text], normalize_embeddings=True)[0]
    return np.asarray(vec).flatten()


def compute_relevance_score(
    ad_text: str,
    segment: str,
    product: str,
) -> float:
    """
    Computes semantic relevance of ad_text for a given (segment, product)
    based on cosine similarity to top Wordstat keywords for that pair.
    Returns a score in [-1.0, 1.0] (0.0 if the pair is unknown).
    """
    _ensure_reference_embeddings()

    key = (segment, product)
    if key not in _reference_embeddings:
        return 0.0

    ad_vec = embed_text(ad_text)
    ref_vecs = _reference_embeddings[key]          # shape (n, dim)
    similarities = ref_vecs @ ad_vec                # shape (n,)
    score = float(np.max(similarities))
    return float(np.clip(score, -1.0, 1.0))
    