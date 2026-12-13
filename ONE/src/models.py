"""
Classical NLP text representations, Word2Vec embeddings, question-type classifiers,
and Hybrid Medical QA Retrieval engine.

Strictly classical NLP & ML ONLY:
- Sparse TF-IDF (unigrams & bigrams via scikit-learn)
- Dense Word2Vec / FastText trained from scratch on the MedQuAD corpus (gensim)
- Averaged & TF-IDF-Weighted Word2Vec document embeddings
- Classical question_type classifiers: Logistic Regression, Linear SVM, Multinomial NB
- Retrieval powered by our from-scratch `custom_cosine_similarity` and
  `custom_extractive_summarizer` in `src/custom_nlp.py`
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse as sp_sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from src.custom_nlp import (
    custom_cosine_similarity,
    custom_extractive_summarizer,
    rank_candidates,
)
from src.preprocessing import PreprocessingConfig, TextPreprocessor


class SparseTfidfRepresentation:
    """Wrapper around scikit-learn TfidfVectorizer with reproducible settings."""

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: int = 25000,
        min_df: int = 2,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
    ) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
            lowercase=False,  # Preprocessing is already handled explicitly by TextPreprocessor
            token_pattern=r"(?u)\b\w+(?:-\w+)?\b",
        )
        self._is_fitted = False

    def fit(self, texts: Sequence[str]) -> "SparseTfidfRepresentation":
        # Guard min_df for tiny fallback corpora
        n_docs = len(texts)
        if n_docs < 20 and self.vectorizer.min_df > 1:
            self.vectorizer.min_df = 1
        self.vectorizer.fit(texts)
        self._is_fitted = True
        return self

    def transform(self, texts: Sequence[str]) -> sp_sparse.csr_matrix:
        if not self._is_fitted:
            raise RuntimeError("SparseTfidfRepresentation must be fitted before transform().")
        return self.vectorizer.transform(texts)

    def fit_transform(self, texts: Sequence[str]) -> sp_sparse.csr_matrix:
        self.fit(texts)
        return self.transform(texts)

    @property
    def idf_lookup(self) -> Dict[str, float]:
        if not self._is_fitted:
            return {}
        vocab = self.vectorizer.vocabulary_
        idfs = self.vectorizer.idf_
        return {term: float(idfs[idx]) for term, idx in vocab.items()}


class Word2VecEmbedder:
    """
    Train a classical Word2Vec (or FastText) embedding model from scratch on the
    MedQuAD training corpus using `gensim`, and build dense document vectors via:
      - mode="mean"           : simple mean of in-vocabulary word vectors
      - mode="tfidf_weighted" : IDF-weighted average of in-vocabulary word vectors

    Handles unseen/OOV words and empty token lists safely by returning zero vectors.
    """

    def __init__(
        self,
        vector_size: int = 200,
        window: int = 5,
        min_count: int = 2,
        sg: int = 1,  # 1 = Skip-gram (stronger for rarer medical terms), 0 = CBOW
        epochs: int = 15,
        workers: int = 4,
        seed: int = 42,
        architecture: Literal["word2vec", "fasttext"] = "word2vec",
    ) -> None:
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg
        self.epochs = epochs
        self.workers = workers
        self.seed = seed
        self.architecture = architecture
        self.model = None
        self.idf_weights: Dict[str, float] = {}
        self.default_idf: float = 1.0

    def fit(
        self,
        tokenized_docs: Sequence[Sequence[str]],
        idf_weights: Optional[Dict[str, float]] = None,
    ) -> "Word2VecEmbedder":
        from gensim.models import FastText, Word2Vec

        non_empty = [list(doc) for doc in tokenized_docs if doc]
        if not non_empty:
            raise ValueError("Cannot train Word2Vec on empty tokenized corpus.")

        effective_min_count = 1 if len(non_empty) < 100 else self.min_count
        model_cls = FastText if self.architecture == "fasttext" else Word2Vec

        # workers=1 guarantees strict determinism when reproducibility is needed
        self.model = model_cls(
            sentences=non_empty,
            vector_size=self.vector_size,
            window=self.window,
            min_count=effective_min_count,
            sg=self.sg,
            epochs=self.epochs,
            workers=1 if self.seed is not None else self.workers,
            seed=self.seed,
        )

        if idf_weights:
            self.idf_weights = dict(idf_weights)
            self.default_idf = float(np.median(list(idf_weights.values()))) if idf_weights else 1.0
        else:
            # Compute corpus document frequencies for IDF weighting from scratch
            n_docs = len(non_empty)
            df_counts: Dict[str, int] = {}
            for doc in non_empty:
                for tok in set(doc):
                    df_counts[tok] = df_counts.get(tok, 0) + 1
            self.idf_weights = {
                tok: float(np.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0)
                for tok, cnt in df_counts.items()
            }
            self.default_idf = float(np.log(1.0 + n_docs) + 1.0)

        return self

    @property
    def vocab_size(self) -> int:
        if self.model is None:
            return 0
        return len(self.model.wv)

    def has_word(self, word: str) -> bool:
        return self.model is not None and word in self.model.wv

    def encode_document(
        self,
        tokens: Sequence[str],
        mode: Literal["mean", "tfidf_weighted"] = "tfidf_weighted",
    ) -> np.ndarray:
        """Convert a single tokenized document into a dense vector (zero vector if all OOV/empty)."""
        if self.model is None:
            raise RuntimeError("Word2VecEmbedder must be fitted before encoding documents.")
        if not tokens:
            return np.zeros(self.vector_size, dtype=np.float64)

        wv = self.model.wv
        vectors: List[np.ndarray] = []
        weights: List[float] = []

        for tok in tokens:
            if tok in wv:
                vectors.append(wv[tok])
                if mode == "tfidf_weighted":
                    weights.append(self.idf_weights.get(tok, self.default_idf))
                else:
                    weights.append(1.0)

        if not vectors:
            return np.zeros(self.vector_size, dtype=np.float64)

        mat = np.asarray(vectors, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            return np.zeros(self.vector_size, dtype=np.float64)
        return (mat * w[:, None]).sum(axis=0) / w_sum

    def transform(
        self,
        tokenized_docs: Sequence[Sequence[str]],
        mode: Literal["mean", "tfidf_weighted"] = "tfidf_weighted",
    ) -> np.ndarray:
        """Convert a batch of tokenized documents into a (N, vector_size) float64 matrix."""
        if not tokenized_docs:
            return np.zeros((0, self.vector_size), dtype=np.float64)
        return np.vstack([self.encode_document(doc, mode=mode) for doc in tokenized_docs])

    def most_similar_terms(
        self,
        word: str,
        topn: int = 10,
    ) -> Tuple[List[Tuple[str, float]], List[str]]:
        """
        Look up top-N nearest medical neighbors in Word2Vec space.

        Returns
        -------
        neighbors : list of (term, cosine_sim)
            Empty if word is out-of-vocabulary.
        suggestions : list of str
            Close vocabulary spelling suggestions if word is OOV.
        """
        if self.model is None:
            return [], []
        clean_w = word.strip().lower()
        if not clean_w:
            return [], []
        if clean_w in self.model.wv:
            raw_neighbors = self.model.wv.most_similar(clean_w, topn=topn)
            return [(str(t), float(s)) for t, s in raw_neighbors], []

        vocab_words = list(self.model.wv.key_to_index.keys())
        suggestions = difflib.get_close_matches(clean_w, vocab_words, n=5, cutoff=0.6)
        return [], suggestions


class QuestionTypeClassifier:
    """
    Classical multi-class classifier for MedQuAD `question_type`.
    Supports:
      - 'logistic_regression'
      - 'linear_svm' (with optional probability calibration for UI charts)
      - 'multinomial_nb' (falls back to GaussianNB automatically for signed dense inputs)
      - 'complement_nb'
    """

    def __init__(
        self,
        model_type: Literal[
            "logistic_regression", "linear_svm", "multinomial_nb", "complement_nb"
        ] = "linear_svm",
        C: float = 1.0,
        alpha: float = 0.5,
        calibrate_svm: bool = True,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.C = C
        self.alpha = alpha
        self.calibrate_svm = calibrate_svm
        self.random_state = random_state
        self.label_encoder = LabelEncoder()
        self.estimator = None
        self._is_dense_fallback = False

    def _build_estimator(self, X: Any, y_enc: np.ndarray):
        is_sparse = sp_sparse.issparse(X)
        has_negative = False
        if not is_sparse:
            arr = np.asarray(X)
            has_negative = bool(arr.size > 0 and np.min(arr) < 0)

        if self.model_type == "logistic_regression":
            return LogisticRegression(
                C=self.C,
                max_iter=1000,
                class_weight="balanced",
                random_state=self.random_state,
            )

        if self.model_type == "linear_svm":
            base_svm = LinearSVC(
                C=self.C,
                class_weight="balanced",
                random_state=self.random_state,
                max_iter=3000,
            )
            if self.calibrate_svm:
                min_class_count = int(np.min(np.bincount(y_enc)))
                cv_folds = min(3, min_class_count)
                if cv_folds >= 2:
                    return CalibratedClassifierCV(base_svm, cv=cv_folds, method="sigmoid")
            return base_svm

        if self.model_type == "multinomial_nb":
            if has_negative:
                self._is_dense_fallback = True
                return GaussianNB()
            return MultinomialNB(alpha=self.alpha)

        if self.model_type == "complement_nb":
            if has_negative:
                self._is_dense_fallback = True
                return GaussianNB()
            return ComplementNB(alpha=self.alpha)

        raise ValueError(f"Unsupported model_type: {self.model_type}")

    def fit(self, X: Any, y: Sequence[str]) -> "QuestionTypeClassifier":
        y_enc = self.label_encoder.fit_transform(list(y))
        self.estimator = self._build_estimator(X, y_enc)
        if self._is_dense_fallback and sp_sparse.issparse(X):
            self.estimator.fit(X.toarray(), y_enc)
        else:
            self.estimator.fit(X, y_enc)
        return self

    def predict(self, X: Any) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("QuestionTypeClassifier must be fitted before predict().")
        X_in = X.toarray() if (self._is_dense_fallback and sp_sparse.issparse(X)) else X
        y_enc = self.estimator.predict(X_in)
        return self.label_encoder.inverse_transform(y_enc)

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("QuestionTypeClassifier must be fitted before predict_proba().")
        X_in = X.toarray() if (self._is_dense_fallback and sp_sparse.issparse(X)) else X
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(X_in)
        # Softmax over decision_function if uncalibrated LinearSVC
        scores = self.estimator.decision_function(X_in)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict_single_with_proba(self, X_single: Any) -> Tuple[str, Dict[str, float]]:
        probs = self.predict_proba(X_single)[0]
        classes = list(self.label_encoder.classes_)
        prob_dict = {str(c): float(p) for c, p in zip(classes, probs)}
        pred_label = classes[int(np.argmax(probs))]
        return str(pred_label), dict(sorted(prob_dict.items(), key=lambda kv: kv[1], reverse=True))

    def evaluate(self, X: Any, y_true: Sequence[str]) -> Dict[str, Any]:
        y_pred = self.predict(X)
        labels = list(self.label_encoder.classes_)
        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        return {
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "labels": labels,
            "confusion_matrix": cm,
            "classification_report": report,
            "y_pred": y_pred,
        }


@dataclass
class RetrievedMatch:
    """Structured QA retrieval result returned by MedicalQARetriever."""

    rank: int
    qa_id: int
    question: str
    answer: str
    summary: str
    question_type: str
    focus: str
    source: str
    score: float
    tfidf_score: float
    w2v_score: float


class MedicalQARetriever:
    """
    End-to-end Classical Medical QA Retrieval & Summarization Engine.

    Combines:
      - TextPreprocessor (medical negation-preserving pipeline)
      - Sparse TF-IDF representation (unigrams + bigrams)
      - Dense Word2Vec embeddings (mean or TF-IDF-weighted)
      - Classical QuestionTypeClassifier (triage + optional candidate filtering)
      - From-scratch `custom_cosine_similarity` for ranking
      - From-scratch `custom_extractive_summarizer` for 2-sentence clinical summaries
    """

    def __init__(
        self,
        preprocessor: Optional[TextPreprocessor] = None,
        tfidf: Optional[SparseTfidfRepresentation] = None,
        w2v: Optional[Word2VecEmbedder] = None,
        classifier: Optional[QuestionTypeClassifier] = None,
        w2v_doc_mode: Literal["mean", "tfidf_weighted"] = "tfidf_weighted",
        hybrid_alpha: float = 0.70,
    ) -> None:
        self.preprocessor = preprocessor or TextPreprocessor()
        self.tfidf = tfidf or SparseTfidfRepresentation()
        self.w2v = w2v or Word2VecEmbedder()
        self.classifier = classifier or QuestionTypeClassifier(model_type="linear_svm")
        self.w2v_doc_mode = w2v_doc_mode
        self.hybrid_alpha = hybrid_alpha

        self.kb_df: Optional[pd.DataFrame] = None
        self.kb_tfidf_matrix: Optional[sp_sparse.csr_matrix] = None
        self.kb_w2v_matrix: Optional[np.ndarray] = None
        self._type_to_indices: Dict[str, np.ndarray] = {}

    def fit(
        self,
        kb_df: pd.DataFrame,
        train_w2v_on_answers: bool = True,
    ) -> "MedicalQARetriever":
        """Fit TF-IDF, Word2Vec, QuestionTypeClassifier, and index the Q&A Knowledge Base."""
        self.kb_df = kb_df.reset_index(drop=True).copy()
        if "qa_id" not in self.kb_df.columns:
            self.kb_df.insert(0, "qa_id", np.arange(len(self.kb_df), dtype=int))

        # Preprocess questions (and optionally include focus term for richer indexing)
        q_texts = self.kb_df["question"].astype(str).tolist()
        q_tokens = self.preprocessor.transform_tokens(q_texts)
        q_clean = [" ".join(toks) for toks in q_tokens]

        # 1. Fit Sparse TF-IDF on questions
        self.kb_tfidf_matrix = self.tfidf.fit_transform(q_clean)

        # 2. Fit Word2Vec on training questions + answers (richer medical vocabulary!)
        w2v_corpus = list(q_tokens)
        if train_w2v_on_answers and "answer" in self.kb_df.columns:
            a_tokens = self.preprocessor.transform_tokens(self.kb_df["answer"].astype(str).tolist())
            w2v_corpus.extend(a_tokens)
        self.w2v.fit(w2v_corpus, idf_weights=self.tfidf.idf_lookup)

        # 3. Build dense KB question vectors
        self.kb_w2v_matrix = self.w2v.transform(q_tokens, mode=self.w2v_doc_mode)

        # 4. Fit Question-Type Classifier on TF-IDF features
        y_types = self.kb_df["question_type"].astype(str).tolist()
        self.classifier.fit(self.kb_tfidf_matrix, y_types)

        # 5. Pre-index row indices per question_type for fast optional filtering
        self._type_to_indices = {}
        for qtype, grp in self.kb_df.groupby("question_type"):
            self._type_to_indices[str(qtype)] = grp.index.to_numpy(dtype=int)

        return self

    def predict_question_type(self, query: str) -> Tuple[str, Dict[str, float]]:
        """Predict `question_type` and class probabilities for a raw user query."""
        q_clean = self.preprocessor.preprocess_text(query)
        q_tfidf = self.tfidf.transform([q_clean])
        return self.classifier.predict_single_with_proba(q_tfidf)

    def retrieve(
        self,
        query: str,
        method: Literal["tfidf", "word2vec", "hybrid"] = "hybrid",
        top_k: int = 5,
        filter_by_predicted_type: bool = False,
        explicit_type_filter: Optional[str] = None,
        hybrid_alpha: Optional[float] = None,
        summary_sentences: int = 2,
    ) -> Dict[str, Any]:
        """
        Retrieve top-K stored Q&A pairs for any user question using our from-scratch
        `custom_cosine_similarity` and generate 2-sentence extractive summaries.
        """
        if self.kb_df is None or self.kb_tfidf_matrix is None or self.kb_w2v_matrix is None:
            raise RuntimeError("MedicalQARetriever must be fitted before retrieve().")

        tokens = self.preprocessor.preprocess_tokens(query)
        cleaned_query = " ".join(tokens)

        q_tfidf = self.tfidf.transform([cleaned_query])
        q_w2v = self.w2v.encode_document(tokens, mode=self.w2v_doc_mode)

        pred_type, type_probs = self.classifier.predict_single_with_proba(q_tfidf)

        # Compute similarity arrays using our from-scratch NumPy implementation
        tfidf_sims = np.asarray(custom_cosine_similarity(q_tfidf, self.kb_tfidf_matrix), dtype=np.float64).ravel()
        w2v_sims = np.asarray(custom_cosine_similarity(q_w2v, self.kb_w2v_matrix), dtype=np.float64).ravel()

        alpha = self.hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha)
        if method == "tfidf":
            combined_scores = tfidf_sims
        elif method == "word2vec":
            combined_scores = w2v_sims
        elif method == "hybrid":
            combined_scores = alpha * tfidf_sims + (1.0 - alpha) * w2v_sims
        else:
            raise ValueError(f"Unknown retrieval method: {method}")

        # Optional question_type candidate pool filtering (with safe fallback if pool too small)
        active_filter: Optional[str] = None
        allowed_indices: Optional[np.ndarray] = None

        target_type = explicit_type_filter or (pred_type if filter_by_predicted_type else None)
        if target_type and target_type in self._type_to_indices:
            pool = self._type_to_indices[target_type]
            if len(pool) >= 1:
                allowed_indices = pool
                active_filter = target_type

        top_indices, top_scores = rank_candidates(
            combined_scores,
            top_k=top_k,
            allowed_indices=allowed_indices,
        )

        # If filtered pool had fewer than top_k items, backfill from remaining corpus
        if allowed_indices is not None and len(top_indices) < top_k:
            all_idx, all_sc = rank_candidates(combined_scores, top_k=top_k + len(top_indices))
            seen = set(top_indices.tolist())
            extra_idx = []
            extra_sc = []
            for idx, sc in zip(all_idx, all_sc):
                if int(idx) not in seen:
                    extra_idx.append(int(idx))
                    extra_sc.append(float(sc))
                    if len(top_indices) + len(extra_idx) >= top_k:
                        break
            if extra_idx:
                top_indices = np.concatenate([top_indices, np.asarray(extra_idx, dtype=int)])
                top_scores = np.concatenate([top_scores, np.asarray(extra_sc, dtype=np.float64)])

        matches: List[RetrievedMatch] = []
        sw = self.preprocessor.stopwords
        for rank_num, (row_idx, score_val) in enumerate(zip(top_indices, top_scores), start=1):
            row = self.kb_df.iloc[int(row_idx)]
            ans_text = str(row["answer"])
            summary_text = custom_extractive_summarizer(
                text=ans_text,
                query=query,
                num_sentences=summary_sentences,
                stopwords=sw,
            )
            matches.append(
                RetrievedMatch(
                    rank=rank_num,
                    qa_id=int(row["qa_id"]),
                    question=str(row["question"]),
                    answer=ans_text,
                    summary=summary_text,
                    question_type=str(row["question_type"]),
                    focus=str(row.get("focus", "")),
                    source=str(row.get("source", "NIH MedQuAD")),
                    score=float(score_val),
                    tfidf_score=float(tfidf_sims[int(row_idx)]),
                    w2v_score=float(w2v_sims[int(row_idx)]),
                )
            )

        return {
            "query": query,
            "preprocessed_tokens": tokens,
            "predicted_question_type": pred_type,
            "question_type_probabilities": type_probs,
            "active_type_filter": active_filter,
            "method": method,
            "matches": matches,
        }

    def batch_retrieve_ids(
        self,
        queries: Sequence[str],
        method: Literal["tfidf", "word2vec", "hybrid"] = "hybrid",
        top_k: int = 10,
        filter_by_predicted_type: bool = False,
        hybrid_alpha: Optional[float] = None,
    ) -> List[List[int]]:
        """Fast vectorized batch retrieval returning ranked `qa_id` lists for evaluation."""
        if self.kb_df is None or self.kb_tfidf_matrix is None or self.kb_w2v_matrix is None:
            raise RuntimeError("MedicalQARetriever must be fitted before batch_retrieve_ids().")

        if not queries:
            return []

        tok_lists = self.preprocessor.transform_tokens(queries)
        clean_queries = [" ".join(toks) for toks in tok_lists]

        q_tfidf = self.tfidf.transform(clean_queries)
        q_w2v = self.w2v.transform(tok_lists, mode=self.w2v_doc_mode)

        alpha = self.hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha)
        pred_types = self.classifier.predict(q_tfidf) if filter_by_predicted_type else None
        qa_ids = self.kb_df["qa_id"].to_numpy(dtype=int)

        # Compute similarities in chunks to keep peak memory small on 47k corpora
        batch_size = 256
        all_ranked_ids: List[List[int]] = []

        for start in range(0, len(queries), batch_size):
            end = min(start + batch_size, len(queries))
            if method in {"tfidf", "hybrid"}:
                sim_tfidf = np.asarray(
                    custom_cosine_similarity(q_tfidf[start:end], self.kb_tfidf_matrix),
                    dtype=np.float64,
                )
            else:
                sim_tfidf = None

            if method in {"word2vec", "hybrid"}:
                sim_w2v = np.asarray(
                    custom_cosine_similarity(q_w2v[start:end], self.kb_w2v_matrix),
                    dtype=np.float64,
                )
            else:
                sim_w2v = None

            if method == "tfidf":
                scores_mat = sim_tfidf
            elif method == "word2vec":
                scores_mat = sim_w2v
            else:
                scores_mat = alpha * sim_tfidf + (1.0 - alpha) * sim_w2v

            for local_i in range(end - start):
                row_scores = scores_mat[local_i]
                allowed = None
                if filter_by_predicted_type and pred_types is not None:
                    p_type = str(pred_types[start + local_i])
                    if p_type in self._type_to_indices:
                        allowed = self._type_to_indices[p_type]

                top_idx, _ = rank_candidates(row_scores, top_k=top_k, allowed_indices=allowed)
                all_ranked_ids.append(qa_ids[top_idx].tolist())

        return all_ranked_ids

    def save(self, artifact_dir: str | Path) -> None:
        """Persist fitted classical models and indexed matrices using joblib."""
        import joblib

        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_dir / "medical_qa_retriever.joblib", compress=3)
        meta = {
            "kb_size": int(len(self.kb_df)) if self.kb_df is not None else 0,
            "w2v_vocab_size": self.w2v.vocab_size,
            "w2v_doc_mode": self.w2v_doc_mode,
            "hybrid_alpha": self.hybrid_alpha,
            "classifier_type": self.classifier.model_type,
            "preprocessing_config": self.preprocessor.config.to_dict(),
        }
        (out_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "MedicalQARetriever":
        import joblib

        model_path = Path(artifact_dir) / "medical_qa_retriever.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Saved retriever not found at {model_path}")
        return joblib.load(model_path)
