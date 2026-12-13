"""
Headless CLI Results & Plot Generator for Team ONE (PUA AI 407 — Fall 2026)
===========================================================================
Runs the complete classical NLP experiment pipeline end-to-end (matching Notebooks 01-04)
and writes all tables (`*.csv`), confusion matrix (`confusion_matrix.png`),
ablation chart (`ablation_deltas.png`), error taxonomy (`error_taxonomy.png`),
and the saved `MedicalQARetriever` artifact (`results/artifacts/`) cleanly.

Usage (from inside `ONE/`):
    python results/export_results.py
    python results/export_results.py --data data/medquad_clean.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_utils import (
    build_reworded_retrieval_benchmark,
    clean_medquad_dataframe,
    create_leakage_free_splits,
    get_fallback_sample_dataframe,
    load_medquad_dataset,
)
from src.experiments import (
    generate_error_analysis,
    run_ablation_study,
    run_cv_classifier_benchmark,
    run_hyperparameter_search,
    run_preprocessing_comparison,
    run_representation_comparison,
    run_retrieval_benchmark,
    save_experiment_artifacts,
)
from src.models import (
    MedicalQARetriever,
    QuestionTypeClassifier,
    SparseTfidfRepresentation,
    Word2VecEmbedder,
)
from src.preprocessing import PreprocessingConfig, TextPreprocessor


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.8), max(6, len(labels) * 0.65)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted question_type")
    ax.set_ylabel("True question_type")
    ax.set_title("Confusion Matrix — Linear SVM (Held-Out Test Split)")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_deltas(ablation_df: pd.DataFrame, out_path: Path) -> None:
    plot_abl = ablation_df[ablation_df["variant"] != "Full System (Best)"]
    if plot_abl.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = np.arange(len(plot_abl))
    ax.barh(y_pos - 0.18, plot_abl["Delta_MRR"], height=0.35, label="Delta MRR", color="#0d9488")
    ax.barh(y_pos + 0.18, plot_abl["Delta_Hit@1"], height=0.35, label="Delta Hit@1", color="#0284c7")
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_abl["variant"])
    ax.set_xlabel("Metric Change vs. Full Best System")
    ax.set_title("Ablation Study — Component Removal Impact (Team ONE)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_taxonomy(error_df: pd.DataFrame, out_path: Path) -> None:
    counts = error_df["error_type"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(counts.index[::-1], counts.values[::-1], color="#d97706")
    ax.set_xlabel("Number of Logged Failure / Diagnostic Cases")
    ax.set_title("Error Analysis Taxonomy Breakdown — Team ONE")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Team ONE AI 407 experiment suite and export results.")
    parser.add_argument("--data", type=str, default=str(ROOT_DIR / "data" / "medquad_clean.csv"))
    parser.add_argument("--out", type=str, default=str(ROOT_DIR / "results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data)

    if data_path.exists():
        print(f"[1/6] Loading NIH MedQuAD from {data_path}...")
        raw_df = load_medquad_dataset(data_path)
        clean_df, _ = clean_medquad_dataframe(raw_df, min_class_count=20)
    else:
        print(f"[1/6] {data_path} not found. Running on built-in clinical sample corpus.")
        clean_df = get_fallback_sample_dataframe()

    train_df, val_df, test_df = create_leakage_free_splits(clean_df, random_state=args.seed)
    print(f"      Splits -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    print("[2/6] Running preprocessing, representation, and hyperparameter experiments...")
    prep_df = run_preprocessing_comparison(train_df, val_df, random_state=args.seed)
    rep_df = run_representation_comparison(train_df, val_df, random_state=args.seed)
    hp_dict = run_hyperparameter_search(train_df, val_df, random_state=args.seed)

    print("[3/6] Running 5-fold x 3-seed Stratified CV benchmark...")
    cv_df = run_cv_classifier_benchmark(pd.concat([train_df, val_df], ignore_index=True))

    print("[4/6] Fitting best MedicalQARetriever & evaluating held-out test split...")
    prep = TextPreprocessor(PreprocessingConfig(remove_stopwords=True, preserve_negations=True, normalization="lemmatize"))
    retriever = MedicalQARetriever(
        preprocessor=prep,
        tfidf=SparseTfidfRepresentation(ngram_range=(1, 2), max_features=25000, min_df=2 if len(train_df) >= 200 else 1),
        w2v=Word2VecEmbedder(vector_size=200 if len(train_df) >= 200 else 100, window=5, epochs=15, seed=args.seed),
        classifier=QuestionTypeClassifier(model_type="linear_svm", C=1.0, calibrate_svm=True, random_state=args.seed),
        w2v_doc_mode="tfidf_weighted",
        hybrid_alpha=0.70,
    ).fit(train_df, train_w2v_on_answers=True)

    X_te = retriever.tfidf.transform(prep.transform(test_df["question"].tolist()))
    test_eval = retriever.classifier.evaluate(X_te, test_df["question_type"].tolist())
    plot_confusion_matrix(test_eval["confusion_matrix"], test_eval["labels"], out_dir / "confusion_matrix.png")

    reworded_eval = build_reworded_retrieval_benchmark(train_df, n_queries=min(300, len(train_df)), random_state=args.seed)
    ret_df = run_retrieval_benchmark(retriever, reworded_eval)

    print("[5/6] Running systematic ablation study & structured error analysis...")
    ablation_df = run_ablation_study(train_df, test_df, n_eval_queries=min(250, len(test_df)), random_state=args.seed)
    plot_ablation_deltas(ablation_df, out_dir / "ablation_deltas.png")

    error_df = generate_error_analysis(test_df, retriever, max_examples=15, random_state=args.seed)
    plot_error_taxonomy(error_df, out_dir / "error_taxonomy.png")

    print("[6/6] Exporting CSV tables and fitted artifact...")
    save_experiment_artifacts(
        {
            "preprocessing_comparison": prep_df,
            "representation_comparison": rep_df,
            "tfidf_grid": hp_dict["tfidf_grid"],
            "classifier_grid": hp_dict["classifier_grid"],
            "word2vec_grid": hp_dict["word2vec_grid"],
            "cv_classifier_results": cv_df,
            "retrieval_benchmark": ret_df,
            "ablation_study": ablation_df,
            "error_analysis": error_df,
        },
        out_dir,
    )
    retriever.save(out_dir / "artifacts")
    print(f"Done! All outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
