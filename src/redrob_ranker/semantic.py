"""
Semantic similarity layer.

The compute constraints (CPU only, no network, 5 minute wall-clock budget for
100K candidates) rule out calling a hosted embedding API and rule out
shipping a multi-hundred-MB transformer checkpoint that has to be downloaded
at ranking time. We use TF-IDF + cosine similarity instead: it is a genuine
semantic-*ish* layer (it captures which candidates use JD-relevant vocabulary
in context, weighted by corpus-wide term rarity, not just raw keyword
counts) while being deterministic, dependency-light (scikit-learn only), and
fast enough to fit 100K documents and score them in well under a minute on a
laptop CPU.

This is intentionally the *second* signal in the final score, not the only
one -- features.py's rule-based skill/title/career checks do the heavy
lifting on catching keyword-stuffer and plain-language-tier-5 traps that a
bag-of-words similarity alone would get wrong in either direction. TF-IDF
here mainly rewards candidates whose free-text descriptions closely mirror
the *substance* of the JD (retrieval, ranking, embeddings, evaluation,
production ML) beyond what the discrete rule buckets capture.
"""

from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_similarity(jd_text: str, candidate_texts: list[str]) -> np.ndarray:
    """Fit TF-IDF on the candidate corpus (+ JD), return cosine similarity of
    every candidate to the JD as a 1D numpy array in the same order as
    candidate_texts."""
    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.6,
        sublinear_tf=True,
        stop_words="english",
    )
    corpus = candidate_texts + [jd_text]
    tfidf = vectorizer.fit_transform(corpus)
    jd_vec = tfidf[-1]
    cand_matrix = tfidf[:-1]

    # cosine similarity via normalized dot product (rows are already L2-able)
    jd_norm = jd_vec.multiply(1.0 / (np.sqrt(jd_vec.multiply(jd_vec).sum()) or 1.0))
    cand_sq_sums = np.asarray(cand_matrix.multiply(cand_matrix).sum(axis=1)).ravel()
    cand_norms = np.sqrt(np.maximum(cand_sq_sums, 1e-12))

    dot = cand_matrix.dot(jd_vec.T).toarray().ravel()
    jd_mag = float(np.sqrt(jd_vec.multiply(jd_vec).sum()))
    sims = dot / (cand_norms * (jd_mag if jd_mag > 0 else 1.0))
    sims = np.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0)

    # Min-max normalize into 0-1 so it combines cleanly with the other
    # 0-1 rule-based scores (raw cosine values on sparse TF-IDF are usually
    # small and heavily right-skewed).
    lo, hi = sims.min(), sims.max()
    if hi > lo:
        sims = (sims - lo) / (hi - lo)
    return sims
