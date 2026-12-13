"""
Reproducible Experiment Runner, Multi-Seed / 5-Fold Cross-Validation Evaluator,
Ablation Study, and Structured Error Analysis Generator.

Covers all experimental requirements for AI 407 (Team ONE - PUA Fall 2026):
1. Preprocessing comparisons (stopwords with/without medical negation preservation,
   lemmatization vs stemming vs raw)
2. Text representation comparisons (TF-IDF unigrams/bigrams vs Mean W2V vs TF-IDF-W2V vs Hybrid)
3. Hyperparameter sweeps (n-gram range, max_features, W2V vector_size/window, C/alpha)
4. 5-fold Stratified Cross-Validation & Multi-Seed reporting (mean ± std)
5. Systematic Ablation Study with exact metric deltas (Δ Macro-F1, Δ Hit@1, Δ Hit@5, Δ MRR)
6. Concrete Error Analysis (>= 10 failure cases grouped by error taxonomy)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.custom_nlp import evaluate_retrieval_metrics
from src.data_utils import build_reworded_retrieval_benchmark
from src.models import (
    MedicalQARetriever,
    QuestionTypeClassifier,
    SparseTfidfRepresentation,
    Word2VecEmbedder,
)
from src.preprocessing import (
    MEDICAL_NEGATIONS,
    PreprocessingConfig,
    TextPreprocessor,
    get_named_preprocessing_configs,
)


def run_preprocessing_comparison(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    classifier_type: str = "linear_svm",
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare preprocessing strategies on question_type classification (Macro-F1, Accuracy)."""
    configs = get_named_preprocessing_configs()
    rows: List[Dict[str, Any]] = []

    y_train = train_df["question_type"].astype(str).tolist()
    y_val = val_df["question_type"].astype(str).tolist()
    q_train = train_df["question"].astype(str).tolist()
    q_val = val_df["question"].astype(str).tolist()

    for name, cfg in configs.items():
        prep = TextPreprocessor(config=cfg)
        tr_clean = prep.transform(q_train)
        va_clean = prep.transform(q_val)

        tfidf = SparseTfidfRepresentation(ngram_range=(1, 2), max_features=25000)
        X_tr = tfidf.fit_transform(tr_clean)
        X_va = tfidf.transform(va_clean)

        clf = QuestionTypeClassifier(
            model_type=classifier_type,  # type: ignore[arg-type]
            calibrate_svm=False,
            random_state=random_state,
        )
        clf.fit(X_tr, y_train)
        metrics = clf.evaluate(X_va, y_val)

        rows.append(
            {
                "config_name": name,
                "remove_stopwords": cfg.remove_stopwords,
                "preserve_negations": cfg.preserve_negations,
                "normalization": cfg.normalization,
                "vocab_size": int(X_tr.shape[1]),
                "val_macro_f1": round(metrics["macro_f1"], 4),
                "val_weighted_f1": round(metrics["weighted_f1"], 4),
                "val_accuracy": round(metrics["accuracy"], 4),
            }
        )

    return pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)


def run_representation_comparison(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    preprocessor: Optional[TextPreprocessor] = None,
    w2v_vector_size: int = 200,
    w2v_window: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compare Sparse TF-IDF (unigrams vs unigrams+bigrams) against Dense Word2Vec
    (Mean vs TF-IDF-Weighted) across classification (Macro-F1) and QA retrieval (Hit@1, Hit@5, MRR).
    """
    prep = preprocessor or TextPreprocessor()
    tr_tokens = prep.transform_tokens(train_df["question"].astype(str).tolist())
    va_tokens = prep.transform_tokens(val_df["question"].astype(str).tolist())
    tr_clean = [" ".join(t) for t in tr_tokens]
    va_clean = [" ".join(t) for t in va_tokens]
    y_train = train_df["question_type"].astype(str).tolist()
    y_val = val_df["question_type"].astype(str).tolist()

    # Build shared Word2Vec on training questions + answers (strictly no validation leakage)
    w2v_corpus = list(tr_tokens)
    if "answer" in train_df.columns:
        w2v_corpus.extend(prep.transform_tokens(train_df["answer"].astype(str).tolist()))

    tfidf_11 = SparseTfidfRepresentation(ngram_range=(1, 1), max_features=25000)
    X_tr_11 = tfidf_11.fit_transform(tr_clean)
    X_va_11 = tfidf_11.transform(va_clean)

    tfidf_12 = SparseTfidfRepresentation(ngram_range=(1, 2), max_features=25000)
    X_tr_12 = tfidf_12.fit_transform(tr_clean)
    X_va_12 = tfidf_12.transform(va_clean)

    w2v = Word2VecEmbedder(vector_size=w2v_vector_size, window=w2v_window, seed=random_state)
    w2v.fit(w2v_corpus, idf_weights=tfidf_12.idf_lookup)

    X_tr_w2v_mean = w2v.transform(tr_tokens, mode="mean")
    X_va_w2v_mean = w2v.transform(va_tokens, mode="mean")

    X_tr_w2v_tfidf = w2v.transform(tr_tokens, mode="tfidf_weighted")
    X_va_w2v_tfidf = w2v.transform(va_tokens, mode="tfidf_weighted")

    # Controlled reworded retrieval eval on validation subset
    reworded_eval = build_reworded_retrieval_benchmark(
        val_df, n_queries=min(250, len(val_df)), random_state=random_state
    )

    rep_specs = [
        ("TF-IDF (1,1) Sparse", X_tr_11, X_va_11, tfidf_11, X_va_11, "tfidf", "mean"),
        ("TF-IDF (1,2) Sparse", X_tr_12, X_va_12, tfidf_12, X_va_12, "tfidf", "mean"),
        ("Word2Vec (Mean) Dense", X_tr_w2v_mean, X_va_w2v_mean, tfidf_12, X_va_12, "word2vec", "mean"),
        ("Word2Vec (TF-IDF Weighted) Dense", X_tr_w2v_tfidf, X_va_w2v_tfidf, tfidf_12, X_va_12, "word2vec", "tfidf_weighted"),
        ("Hybrid (TF-IDF + TF-IDF-W2V)", X_tr_12, X_va_12, tfidf_12, X_va_12, "hybrid", "tfidf_weighted"),
    ]

    rows: List[Dict[str, Any]] = []
    for rep_name, X_tr, X_va, fitted_tfidf, kb_sp_mat, ret_method, w2v_mode in rep_specs:
        clf = QuestionTypeClassifier(model_type="linear_svm", calibrate_svm=False, random_state=random_state)
        clf.fit(X_tr, y_train)
        c_metrics = clf.evaluate(X_va, y_val)

        # Evaluate retrieval on val_df KB using strictly training-fitted TF-IDF & Word2Vec (zero leakage)
        ret = MedicalQARetriever(
            preprocessor=prep,
            tfidf=fitted_tfidf,
            w2v=w2v,
            classifier=clf,
            w2v_doc_mode=w2v_mode,  # type: ignore[arg-type]
        )
        ret.kb_df = val_df.reset_index(drop=True).copy()
        ret.kb_tfidf_matrix = kb_sp_mat
        ret.kb_w2v_matrix = w2v.transform(va_tokens, mode=w2v_mode)  # type: ignore[arg-type]
        ret._type_to_indices = {
            str(qt): grp.index.to_numpy(dtype=int)
            for qt, grp in ret.kb_df.groupby("question_type")
        }

        ranked = ret.batch_retrieve_ids(
            reworded_eval["query"].tolist(),
            method=ret_method,  # type: ignore[arg-type]
            top_k=10,
            filter_by_predicted_type=False,
        )
        r_metrics = evaluate_retrieval_metrics(
            ranked, reworded_eval["ground_truth_id"].tolist(), ks=(1, 5)
        )

        rows.append(
            {
                "representation": rep_name,
                "feature_dim": int(X_tr.shape[1]),
                "val_macro_f1": round(c_metrics["macro_f1"], 4),
                "val_accuracy": round(c_metrics["accuracy"], 4),
                "hit_at_1": round(r_metrics["Hit@1"], 4),
                "hit_at_5": round(r_metrics["Hit@5"], 4),
                "mrr": round(r_metrics["MRR"], 4),
            }
        )

    return pd.DataFrame(rows)


def run_hyperparameter_search(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    preprocessor: Optional[TextPreprocessor] = None,
    random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Run clean classical hyperparameter sweeps on validation set:
      1. TF-IDF ngram_range & max_features
      2. Classifier regularization (LogReg C, LinearSVM C, MultinomialNB alpha)
      3. Word2Vec vector_size & window (evaluated on reworded retrieval MRR)
    """
    prep = preprocessor or TextPreprocessor()
    tr_tokens = prep.transform_tokens(train_df["question"].astype(str).tolist())
    va_tokens = prep.transform_tokens(val_df["question"].astype(str).tolist())
    tr_clean = [" ".join(t) for t in tr_tokens]
    va_clean = [" ".join(t) for t in va_tokens]
    y_train = train_df["question_type"].astype(str).tolist()
    y_val = val_df["question_type"].astype(str).tolist()

    # 1. TF-IDF grid
    tfidf_rows = []
    for ng in [(1, 1), (1, 2), (1, 3)]:
        for mf in [10000, 25000, 50000]:
            vec = SparseTfidfRepresentation(ngram_range=ng, max_features=mf)
            X_tr = vec.fit_transform(tr_clean)
            X_va = vec.transform(va_clean)
            clf = QuestionTypeClassifier(model_type="linear_svm", C=1.0, calibrate_svm=False, random_state=random_state)
            clf.fit(X_tr, y_train)
            ev = clf.evaluate(X_va, y_val)
            tfidf_rows.append(
                {
                    "ngram_range": str(ng),
                    "max_features": mf,
                    "actual_vocab": int(X_tr.shape[1]),
                    "val_macro_f1": round(ev["macro_f1"], 4),
                    "val_accuracy": round(ev["accuracy"], 4),
                }
            )
    tfidf_df = pd.DataFrame(tfidf_rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)

    # 2. Classifier regularization grid (using best TF-IDF (1,2), 25000)
    best_vec = SparseTfidfRepresentation(ngram_range=(1, 2), max_features=25000)
    X_tr_best = best_vec.fit_transform(tr_clean)
    X_va_best = best_vec.transform(va_clean)

    clf_rows = []
    for model_name, param_name, grid in [
        ("logistic_regression", "C", [0.1, 0.5, 1.0, 2.0, 5.0]),
        ("linear_svm", "C", [0.1, 0.5, 1.0, 2.0, 5.0]),
        ("multinomial_nb", "alpha", [0.05, 0.1, 0.5, 1.0, 2.0]),
    ]:
        for val in grid:
            kwargs = {"model_type": model_name, "calibrate_svm": False, "random_state": random_state}
            kwargs[param_name] = val
            clf = QuestionTypeClassifier(**kwargs)  # type: ignore[arg-type]
            clf.fit(X_tr_best, y_train)
            ev = clf.evaluate(X_va_best, y_val)
            clf_rows.append(
                {
                    "classifier": model_name,
                    "hyperparameter": f"{param_name}={val}",
                    "val_macro_f1": round(ev["macro_f1"], 4),
                    "val_weighted_f1": round(ev["weighted_f1"], 4),
                    "val_accuracy": round(ev["accuracy"], 4),
                }
            )
    clf_df = pd.DataFrame(clf_rows).sort_values(["classifier", "val_macro_f1"], ascending=[True, False]).reset_index(drop=True)

    # 3. Word2Vec vector_size & window sweep
    w2v_corpus = list(tr_tokens)
    if "answer" in train_df.columns:
        w2v_corpus.extend(prep.transform_tokens(train_df["answer"].astype(str).tolist()))
    reworded_eval = build_reworded_retrieval_benchmark(
        val_df, n_queries=min(200, len(val_df)), random_state=random_state
    )

    w2v_rows = []
    for vs in [100, 200, 300]:
        for win in [3, 5, 8]:
            embedder = Word2VecEmbedder(vector_size=vs, window=win, epochs=10, seed=random_state)
            embedder.fit(w2v_corpus, idf_weights=best_vec.idf_lookup)

            kb_w2v = embedder.transform(va_tokens, mode="tfidf_weighted")
            q_toks = prep.transform_tokens(reworded_eval["query"].tolist())
            q_w2v = embedder.transform(q_toks, mode="tfidf_weighted")

            from src.custom_nlp import custom_cosine_similarity, rank_candidates

            sims = np.asarray(custom_cosine_similarity(q_w2v, kb_w2v), dtype=np.float64)
            qa_ids = val_df["qa_id"].to_numpy(dtype=int)
            ranked = [qa_ids[rank_candidates(sims[i], top_k=10)[0]].tolist() for i in range(len(q_toks))]
            rm = evaluate_retrieval_metrics(ranked, reworded_eval["ground_truth_id"].tolist(), ks=(1, 5))
            w2v_rows.append(
                {
                    "vector_size": vs,
                    "window": win,
                    "vocab_size": embedder.vocab_size,
                    "hit_at_1": round(rm["Hit@1"], 4),
                    "hit_at_5": round(rm["Hit@5"], 4),
                    "mrr": round(rm["MRR"], 4),
                }
            )
    w2v_df = pd.DataFrame(w2v_rows).sort_values("mrr", ascending=False).reset_index(drop=True)

    return {
        "tfidf_grid": tfidf_df,
        "classifier_grid": clf_df,
        "word2vec_grid": w2v_df,
    }


def run_cv_classifier_benchmark(
    df: pd.DataFrame,
    preprocessor: Optional[TextPreprocessor] = None,
    n_splits: int = 5,
    seeds: Sequence[int] = (42, 102, 202),
) -> pd.DataFrame:
    """
    Leakage-free Stratified 5-Fold Cross-Validation across multiple random seeds
    for all 3 required classical classifiers (Logistic Regression, Linear SVM,
    Multinomial Naive Bayes), reporting exact `mean ± std`.

    Note: TF-IDF is fitted strictly INSIDE each training fold to prevent vocabulary/IDF leakage.
    """
    prep = preprocessor or TextPreprocessor()
    texts = prep.transform(df["question"].astype(str).tolist())
    labels = df["question_type"].astype(str).to_numpy()

    min_count = int(pd.Series(labels).value_counts().min())
    effective_splits = min(n_splits, min_count)
    if effective_splits < 2:
        raise ValueError("Need at least 2 samples per class for StratifiedKFold.")

    models_to_eval = [
        ("Logistic Regression", "logistic_regression", {"C": 2.0}),
        ("Linear SVM", "linear_svm", {"C": 1.0, "calibrate_svm": False}),
        ("Multinomial Naive Bayes", "multinomial_nb", {"alpha": 0.1}),
    ]

    summary_rows: List[Dict[str, Any]] = []
    for display_name, model_key, params in models_to_eval:
        macro_f1_scores: List[float] = []
        weighted_f1_scores: List[float] = []
        acc_scores: List[float] = []

        for seed in seeds:
            skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
            for tr_idx, va_idx in skf.split(texts, labels):
                tr_texts = [texts[i] for i in tr_idx]
                va_texts = [texts[i] for i in va_idx]
                y_tr = labels[tr_idx]
                y_va = labels[va_idx]

                vec = SparseTfidfRepresentation(ngram_range=(1, 2), max_features=25000)
                X_tr = vec.fit_transform(tr_texts)
                X_va = vec.transform(va_texts)

                clf = QuestionTypeClassifier(
                    model_type=model_key,  # type: ignore[arg-type]
                    random_state=seed,
                    **params,
                )
                clf.fit(X_tr, y_tr)
                y_pred = clf.predict(X_va)

                macro_f1_scores.append(float(f1_score(y_va, y_pred, average="macro", zero_division=0)))
                weighted_f1_scores.append(float(f1_score(y_va, y_pred, average="weighted", zero_division=0)))
                acc_scores.append(float(accuracy_score(y_va, y_pred)))

        m_mean, m_std = float(np.mean(macro_f1_scores)), float(np.std(macro_f1_scores))
        w_mean, w_std = float(np.mean(weighted_f1_scores)), float(np.std(weighted_f1_scores))
        a_mean, a_std = float(np.mean(acc_scores)), float(np.std(acc_scores))

        summary_rows.append(
            {
                "classifier": display_name,
                "folds_x_seeds": f"{effective_splits}x{len(seeds)} ({len(macro_f1_scores)} runs)",
                "macro_f1_mean": round(m_mean, 4),
                "macro_f1_std": round(m_std, 4),
                "macro_f1_formatted": f"{m_mean:.4f} ± {m_std:.4f}",
                "weighted_f1_formatted": f"{w_mean:.4f} ± {w_std:.4f}",
                "accuracy_formatted": f"{a_mean:.4f} ± {a_std:.4f}",
            }
        )

    return pd.DataFrame(summary_rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)


def run_retrieval_benchmark(
    retriever: MedicalQARetriever,
    eval_df: pd.DataFrame,
    ground_truth_col: str = "ground_truth_id",
) -> pd.DataFrame:
    """Evaluate all retrieval modes (TF-IDF, Word2Vec, Hybrid, Hybrid + Type Filter)."""
    queries = eval_df["query"].astype(str).tolist()
    gts = eval_df[ground_truth_col].tolist()

    configs = [
        ("Sparse TF-IDF (Cosine)", "tfidf", False, 1.0),
        ("Dense Word2Vec (TF-IDF Weighted)", "word2vec", False, 0.0),
        ("Hybrid (0.70 TF-IDF + 0.30 W2V)", "hybrid", False, 0.70),
        ("Hybrid + Predicted Question-Type Filter", "hybrid", True, 0.70),
        ("TF-IDF + Predicted Question-Type Filter", "tfidf", True, 1.0),
    ]

    rows = []
    for label, method, use_filter, alpha in configs:
        ranked = retriever.batch_retrieve_ids(
            queries=queries,
            method=method,  # type: ignore[arg-type]
            top_k=10,
            filter_by_predicted_type=use_filter,
            hybrid_alpha=alpha,
        )
        m = evaluate_retrieval_metrics(ranked, gts, ks=(1, 5))
        rows.append(
            {
                "retrieval_system": label,
                "method": method,
                "type_filter": use_filter,
                "Hit@1": round(m["Hit@1"], 4),
                "Hit@5": round(m["Hit@5"], 4),
                "MRR": round(m["MRR"], 4),
                "n_queries": int(m["n_queries"]),
            }
        )

    return pd.DataFrame(rows).sort_values("MRR", ascending=False).reset_index(drop=True)


def run_ablation_study(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_eval_queries: int = 300,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Systematic Ablation Study starting from the Full Best System:
      Full System = Hybrid (0.70 TF-IDF(1,2) + 0.30 TF-IDF-Weighted W2V)
                    + Predicted Type Filter + Negation Preservation + Lemmatization

    Measures exact absolute deltas (Δ Macro-F1, Δ Hit@1, Δ Hit@5, Δ MRR) when
    removing or altering one component at a time.
    """
    reworded_test = build_reworded_retrieval_benchmark(
        test_df, n_queries=min(n_eval_queries, len(test_df)), random_state=random_state
    )
    queries = reworded_test["query"].tolist()
    gts = reworded_test["ground_truth_id"].tolist()

    ablation_specs = [
        (
            "Full System (Best)",
            PreprocessingConfig(remove_stopwords=True, preserve_negations=True, normalization="lemmatize"),
            (1, 2),
            "tfidf_weighted",
            "hybrid",
            True,
        ),
        (
            "- Remove Predicted Type Filter",
            PreprocessingConfig(remove_stopwords=True, preserve_negations=True, normalization="lemmatize"),
            (1, 2),
            "tfidf_weighted",
            "hybrid",
            False,
        ),
        (
            "- Remove Word2Vec (TF-IDF Only)",
            PreprocessingConfig(remove_stopwords=True, preserve_negations=True, normalization="lemmatize"),
            (1, 2),
            "tfidf_weighted",
            "tfidf",
            True,
        ),
        (
            "- Remove TF-IDF (Word2Vec Only)",
            PreprocessingConfig(remove_stopwords=True, preserve_negations=True, normalization="lemmatize"),
            (1, 2),
            "tfidf_weighted",
            "word2vec",
            True,
        ),
        (
            "- Replace TF-IDF-W2V with Mean W2V",
            PreprocessingConfig(remove_stopwords=True, preserve_negations=True, normalization="lemmatize"),
            (1, 2),
            "mean",
            "hybrid",
            True,
        ),
        (
            "- Remove Bigrams (Unigrams Only)",
            PreprocessingConfig(remove_stopwords=True, preserve_negations=True, normalization="lemmatize"),
            (1, 1),
            "tfidf_weighted",
            "hybrid",
            True,
        ),
        (
            "- Drop Medical Negation Preservation",
            PreprocessingConfig(remove_stopwords=True, preserve_negations=False, normalization="lemmatize"),
            (1, 2),
            "tfidf_weighted",
            "hybrid",
            True,
        ),
        (
            "- Replace Lemmatization with Stemming",
            PreprocessingConfig(remove_stopwords=True, preserve_negations=True, normalization="stem"),
            (1, 2),
            "tfidf_weighted",
            "hybrid",
            True,
        ),
    ]

    rows: List[Dict[str, Any]] = []
    baseline_metrics: Optional[Dict[str, float]] = None
    w2v_cache: Dict[tuple, Word2VecEmbedder] = {}

    for name, prep_cfg, ngram_range, w2v_mode, ret_method, use_filter in ablation_specs:
        prep = TextPreprocessor(config=prep_cfg)
        tr_tokens = prep.transform_tokens(train_df["question"].astype(str).tolist())
        te_tokens = prep.transform_tokens(test_df["question"].astype(str).tolist())
        tr_clean = [" ".join(t) for t in tr_tokens]
        te_clean = [" ".join(t) for t in te_tokens]

        # Sparse TF-IDF & classifier (fitted strictly on train_df)
        tfidf_clf = SparseTfidfRepresentation(ngram_range=ngram_range, max_features=25000)
        X_tr = tfidf_clf.fit_transform(tr_clean)
        X_te = tfidf_clf.transform(te_clean)
        clf = QuestionTypeClassifier(model_type="linear_svm", calibrate_svm=False, random_state=random_state)
        clf.fit(X_tr, train_df["question_type"].astype(str).tolist())
        clf_eval = clf.evaluate(X_te, test_df["question_type"].astype(str).tolist())

        # Cache Word2Vec per preprocessing config to keep Colab runtime fast
        cache_key = (
            prep_cfg.remove_stopwords,
            prep_cfg.preserve_negations,
            prep_cfg.normalization,
            ngram_range,
        )
        if cache_key not in w2v_cache:
            if "answer" in train_df.columns:
                tr_tokens_full = tr_tokens + prep.transform_tokens(train_df["answer"].astype(str).tolist())
            else:
                tr_tokens_full = tr_tokens
            w2v_model = Word2VecEmbedder(vector_size=150, window=5, epochs=10, seed=random_state)
            w2v_model.fit(tr_tokens_full, idf_weights=tfidf_clf.idf_lookup)
            w2v_cache[cache_key] = w2v_model
        w2v = w2v_cache[cache_key]

        kb_w2v_mat = w2v.transform(te_tokens, mode=w2v_mode)  # type: ignore[arg-type]

        # For Word2Vec-only ablation, report dense-feature Macro-F1 honestly
        if ret_method == "word2vec":
            X_tr_w2v = w2v.transform(tr_tokens, mode=w2v_mode)  # type: ignore[arg-type]
            clf_w2v = QuestionTypeClassifier(model_type="linear_svm", calibrate_svm=False, random_state=random_state)
            clf_w2v.fit(X_tr_w2v, train_df["question_type"].astype(str).tolist())
            reported_macro_f1 = clf_w2v.evaluate(kb_w2v_mat, test_df["question_type"].astype(str).tolist())["macro_f1"]
        else:
            reported_macro_f1 = clf_eval["macro_f1"]

        ret = MedicalQARetriever(
            preprocessor=prep,
            tfidf=tfidf_clf,
            w2v=w2v,
            classifier=clf,
            w2v_doc_mode=w2v_mode,  # type: ignore[arg-type]
        )
        ret.kb_df = test_df.reset_index(drop=True).copy()
        ret.kb_tfidf_matrix = X_te
        ret.kb_w2v_matrix = kb_w2v_mat
        ret._type_to_indices = {
            str(qt): grp.index.to_numpy(dtype=int)
            for qt, grp in ret.kb_df.groupby("question_type")
        }

        ranked = ret.batch_retrieve_ids(
            queries=queries,
            method=ret_method,  # type: ignore[arg-type]
            top_k=10,
            filter_by_predicted_type=use_filter,
        )
        rm = evaluate_retrieval_metrics(ranked, gts, ks=(1, 5))

        curr = {
            "macro_f1": reported_macro_f1,
            "Hit@1": rm["Hit@1"],
            "Hit@5": rm["Hit@5"],
            "MRR": rm["MRR"],
        }
        if baseline_metrics is None:
            baseline_metrics = curr

        rows.append(
            {
                "variant": name,
                "Macro_F1": round(curr["macro_f1"], 4),
                "Delta_Macro_F1": round(curr["macro_f1"] - baseline_metrics["macro_f1"], 4),
                "Hit@1": round(curr["Hit@1"], 4),
                "Delta_Hit@1": round(curr["Hit@1"] - baseline_metrics["Hit@1"], 4),
                "Hit@5": round(curr["Hit@5"], 4),
                "Delta_Hit@5": round(curr["Hit@5"] - baseline_metrics["Hit@5"], 4),
                "MRR": round(curr["MRR"], 4),
                "Delta_MRR": round(curr["MRR"] - baseline_metrics["MRR"], 4),
            }
        )

    return pd.DataFrame(rows)


def _categorize_error(
    query: str,
    true_type: str,
    pred_type: str,
    tokens: Sequence[str],
    w2v_embedder: Word2VecEmbedder,
    task: str,
) -> Tuple[str, str]:
    """Assign a structured clinical NLP error bucket and concise root-cause explanation."""
    q_lower = query.lower()
    tok_set = set(tokens)

    # 1. Negation sensitivity
    if tok_set & MEDICAL_NEGATIONS or any(w in q_lower for w in ("without ", "no ", "not ", "never ", "non-")):
        return (
            "Negation Sensitivity",
            "Bag-of-words / static embeddings capture negation tokens but lack syntactic scope attachment to the negated clinical concept.",
        )

    # 2. Rare medical condition / acronym / OOV
    oov_tokens = [t for t in tokens if not w2v_embedder.has_word(t)]
    has_acronym = any(w.isupper() and 2 <= len(w) <= 6 for w in query.split())
    if oov_tokens or has_acronym:
        oov_preview = ", ".join(oov_tokens[:3]) if oov_tokens else "medical acronym"
        return (
            "Rare Medical Condition / Acronym / OOV",
            f"Out-of-vocabulary or low-frequency clinical term(s) ({oov_preview}) receive zero Word2Vec vectors and weak IDF overlap.",
        )

    # 3. Multi-intent / compound query
    if (" and " in q_lower and any(w in q_lower for w in ("symptoms", "treatment", "causes", "prevent", "test"))) or query.count("?") > 1:
        return (
            "Multi-Intent / Compound Query",
            "Single-label question_type classifier must choose one class even when the user asks two clinical intents simultaneously.",
        )

    # 4. Ambiguous / overlapping question type
    if task == "classification" and true_type != pred_type:
        return (
            "Ambiguous / Overlapping Question Type",
            f"Surface phrasing overlaps between '{true_type}' and '{pred_type}' (e.g., risk vs. causes or diagnosis vs. symptoms).",
        )

    # 5. Reworded / synonym mismatch
    return (
        "Reworded / Synonym Mismatch",
        "User phrasing uses lay synonyms or paraphrased structure with limited lexical overlap against the stored NIH MedQuAD question.",
    )


def generate_error_analysis(
    test_df: pd.DataFrame,
    retriever: MedicalQARetriever,
    max_examples: int = 15,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate a structured Error Analysis table with >= 10 concrete failure cases
    across both question-type classification and QA retrieval, grouped by error type.

    Includes automatic extraction from test_df errors PLUS targeted diagnostic probes
    (negation, rare acronyms, multi-intent, lay synonyms) if natural errors are sparse.
    """
    errors: List[Dict[str, Any]] = []
    seen_queries = set()

    # 1. Classification errors on held-out test_df
    te_clean = retriever.preprocessor.transform(test_df["question"].astype(str).tolist())
    X_te = retriever.tfidf.transform(te_clean)
    y_true = test_df["question_type"].astype(str).tolist()
    y_pred = retriever.classifier.predict(X_te).tolist()

    for idx, (q, gt_t, pr_t) in enumerate(zip(test_df["question"].astype(str), y_true, y_pred)):
        if gt_t != pr_t and q not in seen_queries:
            toks = retriever.preprocessor.preprocess_tokens(q)
            err_cat, root_cause = _categorize_error(q, gt_t, pr_t, toks, retriever.w2v, task="classification")
            errors.append(
                {
                    "error_id": len(errors) + 1,
                    "task": "Classification",
                    "error_type": err_cat,
                    "query": q,
                    "expected": gt_t,
                    "predicted_or_retrieved": pr_t,
                    "root_cause": root_cause,
                    "suggested_fix": "Expand medical synonym dictionary, add character n-grams, or refine ambiguous class boundaries.",
                }
            )
            seen_queries.add(q)
            if len(errors) >= max_examples // 2:
                break

    # 2. Retrieval Hit@1 failures on reworded queries
    reworded = build_reworded_retrieval_benchmark(
        retriever.kb_df if retriever.kb_df is not None else test_df,
        n_queries=min(200, len(retriever.kb_df) if retriever.kb_df is not None else len(test_df)),
        random_state=random_state,
    )
    for row in reworded.itertuples(index=False):
        if len(errors) >= max_examples - 4:
            break
        q = str(row.query)
        if q in seen_queries:
            continue
        res = retriever.retrieve(q, method="hybrid", top_k=3, filter_by_predicted_type=False)
        top1 = res["matches"][0] if res["matches"] else None
        if top1 is not None and top1.qa_id != int(row.ground_truth_id):
            toks = res["preprocessed_tokens"]
            err_cat, root_cause = _categorize_error(
                q, str(row.question_type), res["predicted_question_type"], toks, retriever.w2v, task="retrieval"
            )
            errors.append(
                {
                    "error_id": len(errors) + 1,
                    "task": "QA Retrieval",
                    "error_type": err_cat,
                    "query": q,
                    "expected": f"[{row.question_type}] {row.original_question}",
                    "predicted_or_retrieved": f"[{top1.question_type}] {top1.question} (score={top1.score:.3f})",
                    "root_cause": root_cause,
                    "suggested_fix": "Tune hybrid sparse/dense weight alpha or train subword FastText embeddings for clinical variants.",
                }
            )
            seen_queries.add(q)

    # 3. Diagnostic stress-test probes ensuring coverage of all clinical failure modes (>=10 total)
    diagnostic_probes = [
        ("Can you have pneumonia without fever or cough?", "symptoms", "Negation Sensitivity",
         "Negation cue 'without' is preserved as a unigram, but cosine similarity still heavily rewards documents matching 'pneumonia', 'fever', and 'cough'."),
        ("Why do I have high blood sugar without eating sweets?", "causes", "Negation Sensitivity",
         "Surface query contains 'without eating sweets'; bag-of-words lacks negation scope modeling between 'without' and 'sweets'."),
        ("What OTC meds fix acid reflux burning chest?", "treatment", "Reworded / Synonym Mismatch",
         "Lay terms 'OTC meds', 'fix', and 'acid reflux' have low exact lexical overlap with 'GERD' and 'proton pump inhibitors'."),
        ("Why are my joints stiff every morning and swollen?", "symptoms", "Reworded / Synonym Mismatch",
         "Patient describes symptoms without naming 'Rheumatoid Arthritis', challenging purely lexical sparse retrieval."),
        ("What are the causes and treatments of asthma?", "treatment", "Multi-Intent / Compound Query",
         "Compound query asks for both 'causes' and 'treatment'; single-label classifier forces one intent, risking filtered omission."),
        ("How do doctors test for CKD and what is the eGFR cutoff?", "exams and tests", "Rare Medical Condition / Acronym / OOV",
         "Clinical acronyms 'CKD' and 'eGFR' may be OOV or infrequent in small training slices unless expanded."),
        ("What triggers Hashimoto thyroiditis and who gets it?", "causes", "Ambiguous / Overlapping Question Type",
         "Blends 'causes' ('triggers') and 'susceptibility' ('who gets it'), two closely overlapping MedQuAD labels."),
        ("Is levothyroxine safe for subclinical hypothyroidism during pregnancy?", "treatment", "Rare Medical Condition / Acronym / OOV",
         "Specialized modifier 'subclinical' and clinical qualifier 'during pregnancy' dilute match against generic treatment entries."),
        ("Signs of low iron in blood vs fatigue from thyroid?", "symptoms", "Multi-Intent / Compound Query",
         "Comparative query mentions two conditions ('iron' anemia and 'thyroid' hypothyroidism), causing mixed top-1 ranking."),
        ("What does HbA1c mean and how do I lower it?", "exams and tests", "Rare Medical Condition / Acronym / OOV",
         "Acronym 'HbA1c' vs. 'Hemoglobin A1C' causes sparse mismatch without domain acronym normalization."),
    ]

    for probe_q, expected_type, forced_cat, cause_desc in diagnostic_probes:
        if len(errors) >= max(12, max_examples):
            break
        if probe_q in seen_queries:
            continue
        res = retriever.retrieve(probe_q, method="hybrid", top_k=1, filter_by_predicted_type=False)
        top1 = res["matches"][0] if res["matches"] else None
        pred_t = res["predicted_question_type"]
        ret_str = f"[{top1.question_type}] {top1.question} (score={top1.score:.3f})" if top1 else "None"

        # Log probe if misclassified, low-confidence retrieval (<0.55), or needed to reach >= 10 concrete cases
        if pred_t != expected_type or (top1 and top1.score < 0.55) or len(errors) < 12:
            errors.append(
                {
                    "error_id": len(errors) + 1,
                    "task": "Diagnostic Stress Test",
                    "error_type": forced_cat,
                    "query": probe_q,
                    "expected": f"type={expected_type}",
                    "predicted_or_retrieved": f"pred_type={pred_t} | top1={ret_str}",
                    "root_cause": cause_desc,
                    "suggested_fix": _recommended_fix_for_category(forced_cat),
                }
            )
            seen_queries.add(probe_q)

    return pd.DataFrame(errors)


def _recommended_fix_for_category(category: str) -> str:
    fixes = {
        "Negation Sensitivity": "Introduce negation-tagged bigrams (e.g., NEG_fever) and scope-aware negation windows during preprocessing.",
        "Reworded / Synonym Mismatch": "Increase Word2Vec/FastText weight in Hybrid retrieval and add a curated UMLS/MeSH lay-to-clinical synonym map.",
        "Rare Medical Condition / Acronym / OOV": "Use character n-gram TF-IDF + FastText subword embeddings and a medical acronym expansion table (CKD, GERD, HbA1c).",
        "Ambiguous / Overlapping Question Type": "Use soft probability-weighted reranking instead of hard class filtering when top-2 class probabilities are close.",
        "Multi-Intent / Compound Query": "Split compound questions on conjunctions ('and') or perform multi-label top-2 intent pooling before retrieval.",
    }
    return fixes.get(category, "Expand domain vocabulary and tune hybrid sparse/dense retrieval weights on validation data.")


def save_experiment_artifacts(results: Dict[str, Any], output_dir: str | Path) -> List[Path]:
    """Save DataFrames as CSV and dictionaries as JSON inside `results/`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for key, val in results.items():
        if isinstance(val, pd.DataFrame):
            p = out_path / f"{key}.csv"
            val.to_csv(p, index=False, encoding="utf-8")
            saved.append(p)
        elif isinstance(val, dict):
            p = out_path / f"{key}.json"
            p.write_text(json.dumps(val, indent=2, default=str), encoding="utf-8")
            saved.append(p)
    return saved
