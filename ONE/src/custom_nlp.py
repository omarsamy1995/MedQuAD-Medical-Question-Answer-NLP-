"""
From-scratch ("Write It Yourselves") core NLP algorithms in pure NumPy & Python.

Implemented without delegating to scikit-learn similarity or summarization shortcuts:
1. custom_cosine_similarity     : Vectorized dense & sparse cosine similarity with zero-norm safety.
2. custom_jaccard_similarity    : Lexical token-set Jaccard similarity baseline.
3. custom_euclidean_similarity  : Distance-to-similarity conversion via vectorized L2 distance.
4. custom_extractive_summarizer : Query-aware TF-ISF + position + MMR-diversity extractive summarizer.
5. rank_candidates, hit_at_k, mrr_score, evaluate_retrieval_metrics : Custom retrieval evaluation suite.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

try:
    from scipy import sparse as sp_sparse
except ImportError:  # pragma: no cover
    sp_sparse = None

from src.preprocessing import FALLBACK_STOPWORDS, MEDICAL_NEGATIONS

# Common clinical/English abbreviations that must not trigger a sentence boundary
_ABBREVIATIONS: Set[str] = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "vs", "etc", "approx",
    "e.g", "i.e", "u.s", "u.s.a", "no", "fig", "vol", "mg", "ml", "kg",
    "inc", "ltd", "dept", "st", "al",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)?")


def _is_sparse(matrix: Any) -> bool:
    return sp_sparse is not None and sp_sparse.issparse(matrix)


def custom_cosine_similarity(
    query_vecs: Any,
    corpus_vecs: Any,
    eps: float = 1e-12,
) -> Union[float, np.ndarray]:
    """
    Compute exact cosine similarity from scratch without sklearn.metrics.pairwise.

    Formula:
        cos(u, v) = (u · v) / (||u||_2 * ||v||_2)

    Safely returns 0.0 whenever either vector has L2 norm <= eps (no NaN / divide-by-zero).

    Parameters
    ----------
    query_vecs : array-like or scipy.sparse matrix
        Shape (d,) for a single query vector or (M, d) for M queries.
    corpus_vecs : array-like or scipy.sparse matrix
        Shape (d,) for a single document vector or (N, d) for N documents.
    eps : float
        Numerical stability floor for zero-norm detection.

    Returns
    -------
    float or np.ndarray
        - Scalar float if both inputs are 1D.
        - 1D np.ndarray of shape (N,) if query_vecs is 1D and corpus_vecs is 2D.
        - 2D np.ndarray of shape (M, N) if query_vecs is 2D and corpus_vecs is 2D.
    """
    q_sparse = _is_sparse(query_vecs)
    c_sparse = _is_sparse(corpus_vecs)

    # Sparse path (keeps memory O(M * N) instead of materializing dense N x V TF-IDF matrices)
    if q_sparse or c_sparse:
        if not q_sparse:
            q_arr = np.asarray(query_vecs, dtype=np.float64)
            q_was_1d = q_arr.ndim == 1
            if q_was_1d:
                q_arr = q_arr.reshape(1, -1)
            q_mat = sp_sparse.csr_matrix(q_arr)
        else:
            q_was_1d = False
            q_mat = query_vecs.tocsr()

        if not c_sparse:
            c_arr = np.asarray(corpus_vecs, dtype=np.float64)
            c_was_1d = c_arr.ndim == 1
            if c_was_1d:
                c_arr = c_arr.reshape(1, -1)
            c_mat = sp_sparse.csr_matrix(c_arr)
        else:
            c_was_1d = False
            c_mat = corpus_vecs.tocsr()

        if q_mat.shape[1] != c_mat.shape[1]:
            raise ValueError(
                f"Dimension mismatch: query dim {q_mat.shape[1]} != corpus dim {c_mat.shape[1]}"
            )
        if q_mat.shape[0] == 0 or c_mat.shape[0] == 0:
            return np.zeros((q_mat.shape[0], c_mat.shape[0]), dtype=np.float64)

        # Manual L2 norms from elementwise squares
        q_norms = np.sqrt(np.asarray(q_mat.multiply(q_mat).sum(axis=1), dtype=np.float64).ravel())
        c_norms = np.sqrt(np.asarray(c_mat.multiply(c_mat).sum(axis=1), dtype=np.float64).ravel())

        dot_products = (q_mat @ c_mat.T).toarray().astype(np.float64, copy=False)
        denom = np.outer(q_norms, c_norms)
        valid = denom > eps
        safe_denom = np.where(valid, denom, 1.0)
        sim = np.where(valid, dot_products / safe_denom, 0.0)
        sim = np.clip(sim, -1.0, 1.0)

        if q_was_1d and c_was_1d:
            return float(sim[0, 0])
        if q_was_1d:
            return sim[0]
        if c_was_1d:
            return sim[:, 0]
        return sim

    # Dense NumPy path
    q = np.asarray(query_vecs, dtype=np.float64)
    c = np.asarray(corpus_vecs, dtype=np.float64)

    q_was_1d = q.ndim == 1
    c_was_1d = c.ndim == 1

    if q_was_1d:
        q = q.reshape(1, -1)
    if c_was_1d:
        c = c.reshape(1, -1)

    if q.ndim != 2 or c.ndim != 2:
        raise ValueError(f"Expected 1D or 2D arrays, got shapes {q.shape} and {c.shape}")
    if q.shape[1] != c.shape[1]:
        raise ValueError(f"Dimension mismatch: query dim {q.shape[1]} != corpus dim {c.shape[1]}")
    if q.shape[0] == 0 or c.shape[0] == 0:
        return np.zeros((q.shape[0], c.shape[0]), dtype=np.float64)

    # Replace any non-finite entries defensively
    q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
    c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)

    q_norms = np.sqrt(np.sum(q * q, axis=1))
    c_norms = np.sqrt(np.sum(c * c, axis=1))

    dot_products = q @ c.T
    denom = np.outer(q_norms, c_norms)
    valid = denom > eps
    safe_denom = np.where(valid, denom, 1.0)
    sim = np.where(valid, dot_products / safe_denom, 0.0)
    sim = np.clip(sim, -1.0, 1.0)

    if q_was_1d and c_was_1d:
        return float(sim[0, 0])
    if q_was_1d:
        return sim[0]
    if c_was_1d:
        return sim[:, 0]
    return sim


def custom_jaccard_similarity(tokens_a: Iterable[str], tokens_b: Iterable[str]) -> float:
    """Compute token-set Jaccard similarity |A ∩ B| / |A ∪ B| safely."""
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def custom_euclidean_similarity(query_vecs: np.ndarray, corpus_vecs: np.ndarray) -> np.ndarray:
    """
    Compute bounded similarity 1 / (1 + ||u - v||_2) from scratch in NumPy.
    Useful as a secondary Similarity Measures (SM) comparison baseline.
    """
    q = np.asarray(query_vecs, dtype=np.float64)
    c = np.asarray(corpus_vecs, dtype=np.float64)
    q_was_1d = q.ndim == 1
    if q_was_1d:
        q = q.reshape(1, -1)
    if c.ndim == 1:
        c = c.reshape(1, -1)

    # ||u - v||^2 = ||u||^2 + ||v||^2 - 2 u·v
    q_sq = np.sum(q * q, axis=1, keepdims=True)
    c_sq = np.sum(c * c, axis=1, keepdims=True).T
    dist_sq = np.maximum(q_sq + c_sq - 2.0 * (q @ c.T), 0.0)
    dist = np.sqrt(dist_sq)
    sim = 1.0 / (1.0 + dist)
    return sim[0] if q_was_1d else sim


def split_sentences(text: str) -> List[str]:
    """
    Split clinical prose into clean sentences while protecting abbreviations
    (e.g., Dr., e.g., U.S., approx.) and bullet-separated lines.
    """
    if not text or not isinstance(text, str):
        return []

    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    # Treat paragraph breaks as sentence boundaries
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    sentences: List[str] = []

    for para in paragraphs:
        para = re.sub(r"\s+", " ", para).strip()
        raw_parts = _SENTENCE_SPLIT_RE.split(para)

        merged: List[str] = []
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            if merged:
                prev = merged[-1]
                # Check if previous chunk ended with a known abbreviation
                prev_word_match = re.search(r"([A-Za-z.]+)\.$", prev)
                if prev_word_match:
                    abbrev = prev_word_match.group(1).lower().rstrip(".")
                    if abbrev in _ABBREVIATIONS or len(abbrev) == 1:
                        merged[-1] = f"{prev} {part}"
                        continue
            merged.append(part)
        sentences.extend(merged)

    return [s for s in sentences if s.strip()]


def _tokenize_for_summary(text: str, stopwords: Set[str]) -> List[str]:
    words = _WORD_RE.findall(text.lower())
    return [w for w in words if (w not in stopwords or w in MEDICAL_NEGATIONS) and len(w) >= 2]


def score_sentences(
    text: str,
    query: Optional[str] = None,
    stopwords: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Score each sentence in a medical answer using a transparent, from-scratch
    extractive scoring model combining:
      1. TF-ISF (Term Frequency x Inverse Sentence Frequency) salience
      2. Query-term lexical overlap (if a user question is supplied)
      3. Clinical lead-position prior (opening sentences often state core clinical facts)
      4. Mild length normalization to avoid bias toward overly short or run-on sentences
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    sw = stopwords if stopwords is not None else FALLBACK_STOPWORDS.difference(MEDICAL_NEGATIONS)
    sent_tokens = [_tokenize_for_summary(s, sw) for s in sentences]
    n_sents = len(sentences)

    # Document-internal sentence frequency for ISF weighting
    sf: Counter = Counter()
    for toks in sent_tokens:
        for unique_tok in set(toks):
            sf[unique_tok] += 1

    isf = {
        tok: math.log((1.0 + n_sents) / (1.0 + count)) + 1.0
        for tok, count in sf.items()
    }

    # Global term frequency within the answer (captures central clinical entities)
    doc_tf: Counter = Counter(tok for toks in sent_tokens for tok in toks)
    max_doc_tf = max(doc_tf.values()) if doc_tf else 1

    query_terms = set(_tokenize_for_summary(query, sw)) if query else set()

    raw_salience = []
    scored_rows: List[Dict[str, Any]] = []

    for idx, (sent, toks) in enumerate(zip(sentences, sent_tokens)):
        if not toks:
            tf_isf_score = 0.0
            query_overlap = 0.0
        else:
            tf_counts = Counter(toks)
            # Combine normalized global salience with ISF distinctiveness
            weighted_sum = sum(
                (0.5 + 0.5 * (doc_tf[t] / max_doc_tf)) * (1.0 + math.log(tf_counts[t])) * isf.get(t, 1.0)
                for t in tf_counts
            )
            # Mild sublinear length normalization
            tf_isf_score = weighted_sum / (len(toks) ** 0.65 + 1e-9)

            # Penalize fragments that are too short to be informative clinical sentences
            if len(toks) < 4:
                tf_isf_score *= 0.55

            if query_terms:
                overlap_count = len(set(toks) & query_terms)
                query_overlap = overlap_count / max(len(query_terms), 1)
            else:
                query_overlap = 0.0

        position_score = 1.0 / (1.0 + 0.18 * idx)
        raw_salience.append(tf_isf_score)
        scored_rows.append(
            {
                "index": idx,
                "sentence": sent,
                "tokens": toks,
                "tf_isf_raw": tf_isf_score,
                "query_overlap": query_overlap,
                "position_score": position_score,
            }
        )

    max_sal = max(raw_salience) if raw_salience and max(raw_salience) > 0 else 1.0
    for row in scored_rows:
        norm_sal = row["tf_isf_raw"] / max_sal
        row["tf_isf_norm"] = norm_sal
        if query_terms:
            row["total_score"] = (
                0.55 * norm_sal + 0.30 * row["query_overlap"] + 0.15 * row["position_score"]
            )
        else:
            row["total_score"] = 0.78 * norm_sal + 0.22 * row["position_score"]

    return scored_rows


def custom_extractive_summarizer(
    text: str,
    query: Optional[str] = None,
    num_sentences: int = 2,
    stopwords: Optional[Set[str]] = None,
    diversity_penalty: float = 0.35,
) -> str:
    """
    Generate a concise extractive summary (default: 2 sentences) from scratch.

    Uses greedy Maximal Marginal Relevance (MMR)-style selection over our custom
    sentence scores so the selected sentences are both informative and non-redundant,
    then reorders them into their original document sequence for readability.
    """
    if not text or not isinstance(text, str) or not text.strip():
        return ""
    if num_sentences <= 0:
        return ""

    scored = score_sentences(text=text, query=query, stopwords=stopwords)
    if not scored:
        return text.strip()
    if len(scored) <= num_sentences:
        return " ".join(row["sentence"] for row in scored)

    selected: List[Dict[str, Any]] = []
    remaining = list(scored)

    while len(selected) < num_sentences and remaining:
        best_candidate = None
        best_mmr = -float("inf")

        for cand in remaining:
            if not selected:
                redundancy = 0.0
            else:
                redundancy = max(
                    custom_jaccard_similarity(cand["tokens"], prev["tokens"])
                    for prev in selected
                )
            mmr_score = cand["total_score"] - diversity_penalty * redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_candidate = cand

        if best_candidate is None:
            break
        selected.append(best_candidate)
        remaining.remove(best_candidate)

    # Restore original reading order
    selected.sort(key=lambda r: r["index"])
    return " ".join(row["sentence"] for row in selected)


def rank_candidates(
    scores: np.ndarray,
    top_k: int = 5,
    allowed_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rank candidate document indices by descending similarity score from scratch.

    Returns
    -------
    top_indices : np.ndarray of int
        Indices into the original corpus array.
    top_scores : np.ndarray of float
        Corresponding similarity scores sorted descending.
    """
    scores_arr = np.asarray(scores, dtype=np.float64).ravel()
    n_docs = scores_arr.shape[0]
    if n_docs == 0 or top_k <= 0:
        return np.array([], dtype=int), np.array([], dtype=np.float64)

    if allowed_indices is not None:
        pool = np.asarray(list(allowed_indices), dtype=int)
        if pool.size == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float64)
        pool_scores = scores_arr[pool]
        k = min(top_k, pool.size)
        # Stable descending sort using negative scores
        order = np.argsort(-pool_scores, kind="mergesort")[:k]
        return pool[order], pool_scores[order]

    k = min(top_k, n_docs)
    order = np.argsort(-scores_arr, kind="mergesort")[:k]
    return order, scores_arr[order]


def _normalize_ground_truth(gt: Any) -> Set[Any]:
    if isinstance(gt, (set, list, tuple)):
        return set(gt)
    return {gt}


def hit_at_k(
    ranked_ids: Sequence[Sequence[Any]],
    ground_truth_ids: Sequence[Any],
    k: int = 1,
) -> float:
    """
    Compute Hit@k (Recall@k for single/multi-target QA retrieval) from scratch.

    Hit@k = (1 / Q) * sum_{q=1..Q} I( any relevant id in ranked_ids[q][:k] )
    """
    if len(ranked_ids) != len(ground_truth_ids):
        raise ValueError(
            f"Length mismatch: {len(ranked_ids)} predictions vs {len(ground_truth_ids)} ground truths."
        )
    if len(ranked_ids) == 0 or k <= 0:
        return 0.0

    hits = 0
    for preds, gt in zip(ranked_ids, ground_truth_ids):
        gt_set = _normalize_ground_truth(gt)
        top_k_preds = preds[:k]
        if any(item in gt_set for item in top_k_preds):
            hits += 1
    return float(hits / len(ranked_ids))


def mrr_score(
    ranked_ids: Sequence[Sequence[Any]],
    ground_truth_ids: Sequence[Any],
    k: Optional[int] = None,
) -> float:
    """
    Compute Mean Reciprocal Rank (MRR) from scratch.

    MRR = (1 / Q) * sum_{q=1..Q} (1 / rank_q), where rank_q is the 1-based position
    of the first relevant retrieved item (0 contribution if not found within top k).
    """
    if len(ranked_ids) != len(ground_truth_ids):
        raise ValueError(
            f"Length mismatch: {len(ranked_ids)} predictions vs {len(ground_truth_ids)} ground truths."
        )
    if len(ranked_ids) == 0:
        return 0.0

    rr_total = 0.0
    for preds, gt in zip(ranked_ids, ground_truth_ids):
        gt_set = _normalize_ground_truth(gt)
        candidates = preds[:k] if k is not None else preds
        for rank_idx, item in enumerate(candidates, start=1):
            if item in gt_set:
                rr_total += 1.0 / rank_idx
                break
    return float(rr_total / len(ranked_ids))


def evaluate_retrieval_metrics(
    ranked_ids: Sequence[Sequence[Any]],
    ground_truth_ids: Sequence[Any],
    ks: Sequence[int] = (1, 5),
) -> Dict[str, float]:
    """Compute Hit@k for requested k values plus MRR."""
    metrics: Dict[str, float] = {}
    for k in ks:
        metrics[f"Hit@{k}"] = hit_at_k(ranked_ids, ground_truth_ids, k=k)
    metrics["MRR"] = mrr_score(ranked_ids, ground_truth_ids)
    metrics["n_queries"] = float(len(ground_truth_ids))
    return metrics
