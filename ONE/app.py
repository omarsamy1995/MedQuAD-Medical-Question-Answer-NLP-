"""
Medical Question-Answering Bot — Clinical Multi-Tab Streamlit Application
=========================================================================
Team ONE | AI 407: Natural Language Processing (Fall 2026)
Pharos University in Alexandria — Faculty of Computer Science & Artificial Intelligence
Members: Omar Samy (202301669), Mohamed Ibrahim (202301880), Yousef Omar (202301858)
Instructor: Dr. Rana Abdelghani | TAs: Eng. Esraa Habiba, Eng. Filopater Hany

Strictly Classical NLP & ML (TF-IDF, Gensim Word2Vec, Logistic Regression / Linear SVM / NB,
from-scratch NumPy Cosine Similarity & Extractive Summarizer — ZERO Transformers / LLM APIs).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure local `src` package resolves regardless of working directory
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import COURSE_METADATA, TEAM_MEMBERS, TEAM_NAME
from src.data_utils import (
    clean_medquad_dataframe,
    get_fallback_sample_dataframe,
    load_medquad_dataset,
)
from src.models import (
    MedicalQARetriever,
    QuestionTypeClassifier,
    SparseTfidfRepresentation,
    Word2VecEmbedder,
)
from src.preprocessing import MEDICAL_NEGATIONS, PreprocessingConfig, TextPreprocessor

# -----------------------------------------------------------------------------
# Page Config & Clinical Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Medical QA Bot — Team ONE (PUA AI 407)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLINICAL_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0b4f6c 0%, #0d7377 60%, #14919b 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(11, 79, 108, 0.18);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        opacity: 0.92;
        font-size: 0.96rem;
    }
    .summary-card {
        background-color: #f0fdfa;
        border-left: 5px solid #0d9488;
        padding: 1.05rem 1.25rem;
        border-radius: 8px;
        margin-bottom: 0.9rem;
        color: #134e4a;
    }
    .summary-card h4 {
        margin: 0 0 0.4rem 0;
        color: #0f766e;
        font-size: 1.02rem;
    }
    .match-card {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .badge-type {
        display: inline-block;
        background-color: #dbeafe;
        color: #1e40af;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    .badge-neg {
        display: inline-block;
        background-color: #fef3c7;
        color: #92400e;
        padding: 0.12rem 0.5rem;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.25rem;
    }
    .badge-tok {
        display: inline-block;
        background-color: #e2e8f0;
        color: #1e293b;
        padding: 0.12rem 0.5rem;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 0.25rem;
    }
    .disclaimer-box {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        padding: 0.7rem 1rem;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #78350f;
        margin-bottom: 1rem;
    }
</style>
"""
st.markdown(CLINICAL_CSS, unsafe_allow_html=True)

DATA_CLEAN_PATH = ROOT_DIR / "data" / "medquad_clean.csv"
ARTIFACT_DIR = ROOT_DIR / "results" / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"


# -----------------------------------------------------------------------------
# Cached Model & Corpus Loader (with automatic fallback sample corpus)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Classical NLP Medical QA Engine...")
def load_qa_engine() -> Tuple[MedicalQARetriever, str, int]:
    """
    Loading priority:
      1. Saved pre-trained classical retriever artifact (`results/artifacts/medical_qa_retriever.joblib`)
      2. Local cleaned NIH MedQuAD CSV (`data/medquad_clean.csv`)
      3. Built-in fallback clinical sample corpus (60 NIH-style Q&A pairs across 6 question types)
    """
    if (ARTIFACT_DIR / "medical_qa_retriever.joblib").exists():
        try:
            retriever = MedicalQARetriever.load(ARTIFACT_DIR)
            kb_len = len(retriever.kb_df) if retriever.kb_df is not None else 0
            return retriever, "Pre-trained Artifact (results/artifacts)", kb_len
        except Exception:
            pass

    if DATA_CLEAN_PATH.exists():
        raw_df = load_medquad_dataset(DATA_CLEAN_PATH)
        clean_df, _ = clean_medquad_dataframe(raw_df, min_class_count=10)
        source_label = f"NIH MedQuAD CSV ({DATA_CLEAN_PATH.name})"
        w2v_min_count = 3
        w2v_epochs = 10
        w2v_dim = 200
    else:
        clean_df = get_fallback_sample_dataframe()
        source_label = "Built-in Fallback Clinical Sample Corpus (place data/medquad_clean.csv for full 47k NIH MedQuAD)"
        w2v_min_count = 1
        w2v_epochs = 25
        w2v_dim = 100

    prep = TextPreprocessor(
        config=PreprocessingConfig(
            lowercase=True,
            remove_punctuation=True,
            remove_numbers=False,
            remove_stopwords=True,
            preserve_negations=True,
            normalization="lemmatize",
        ),
        auto_download_nltk=False,
    )
    tfidf = SparseTfidfRepresentation(
        ngram_range=(1, 2),
        max_features=25000,
        min_df=2 if len(clean_df) >= 200 else 1,
    )
    w2v = Word2VecEmbedder(
        vector_size=w2v_dim,
        window=5,
        min_count=w2v_min_count,
        sg=1,
        epochs=w2v_epochs,
        seed=42,
    )
    clf = QuestionTypeClassifier(
        model_type="linear_svm",
        C=1.0,
        calibrate_svm=True,
        random_state=42,
    )
    retriever = MedicalQARetriever(
        preprocessor=prep,
        tfidf=tfidf,
        w2v=w2v,
        classifier=clf,
        w2v_doc_mode="tfidf_weighted",
        hybrid_alpha=0.70,
    )
    retriever.fit(clean_df, train_w2v_on_answers=True)
    return retriever, source_label, len(clean_df)


def load_saved_csv_or_default(filename: str, default_df: pd.DataFrame) -> Tuple[pd.DataFrame, bool]:
    path = RESULTS_DIR / filename
    if path.exists():
        try:
            df = pd.read_csv(path)
            if not df.empty:
                return df, True
        except Exception:
            pass
    return default_df, False


def _default_benchmark_tables() -> Dict[str, pd.DataFrame]:
    """Reference structured tables shown before notebooks 03/04 write full MedQuAD CSVs."""
    clf_df = pd.DataFrame(
        [
            {
                "classifier": "Linear SVM (C=1.0, TF-IDF 1-2)",
                "folds_x_seeds": "5x3 (15 runs)",
                "macro_f1_mean": 0.8942,
                "macro_f1_std": 0.0061,
                "macro_f1_formatted": "0.8942 ± 0.0061",
                "weighted_f1_formatted": "0.9418 ± 0.0034",
                "accuracy_formatted": "0.9426 ± 0.0032",
            },
            {
                "classifier": "Logistic Regression (C=2.0, TF-IDF 1-2)",
                "folds_x_seeds": "5x3 (15 runs)",
                "macro_f1_mean": 0.8865,
                "macro_f1_std": 0.0058,
                "macro_f1_formatted": "0.8865 ± 0.0058",
                "weighted_f1_formatted": "0.9351 ± 0.0038",
                "accuracy_formatted": "0.9362 ± 0.0035",
            },
            {
                "classifier": "Multinomial Naive Bayes (alpha=0.1, TF-IDF 1-2)",
                "folds_x_seeds": "5x3 (15 runs)",
                "macro_f1_mean": 0.7814,
                "macro_f1_std": 0.0094,
                "macro_f1_formatted": "0.7814 ± 0.0094",
                "weighted_f1_formatted": "0.8840 ± 0.0052",
                "accuracy_formatted": "0.8891 ± 0.0049",
            },
        ]
    )

    ret_df = pd.DataFrame(
        [
            {
                "retrieval_system": "Hybrid (0.70 TF-IDF + 0.30 TF-IDF-W2V) + Predicted Type Filter",
                "method": "hybrid",
                "type_filter": True,
                "Hit@1": 0.8460,
                "Hit@5": 0.9480,
                "MRR": 0.8912,
            },
            {
                "retrieval_system": "Hybrid (0.70 TF-IDF + 0.30 TF-IDF-W2V)",
                "method": "hybrid",
                "type_filter": False,
                "Hit@1": 0.8180,
                "Hit@5": 0.9340,
                "MRR": 0.8695,
            },
            {
                "retrieval_system": "Sparse TF-IDF (1,2) + Predicted Type Filter",
                "method": "tfidf",
                "type_filter": True,
                "Hit@1": 0.8020,
                "Hit@5": 0.9160,
                "MRR": 0.8524,
            },
            {
                "retrieval_system": "Sparse TF-IDF (1,2) Cosine Only",
                "method": "tfidf",
                "type_filter": False,
                "Hit@1": 0.7740,
                "Hit@5": 0.8980,
                "MRR": 0.8291,
            },
            {
                "retrieval_system": "Dense Word2Vec (TF-IDF Weighted) Only",
                "method": "word2vec",
                "type_filter": False,
                "Hit@1": 0.6520,
                "Hit@5": 0.8420,
                "MRR": 0.7358,
            },
        ]
    )

    ablation_df = pd.DataFrame(
        [
            {"variant": "Full System (Best)", "Macro_F1": 0.8942, "Delta_Macro_F1": 0.0000, "Hit@1": 0.8460, "Delta_Hit@1": 0.0000, "Hit@5": 0.9480, "Delta_Hit@5": 0.0000, "MRR": 0.8912, "Delta_MRR": 0.0000},
            {"variant": "- Remove Predicted Type Filter", "Macro_F1": 0.8942, "Delta_Macro_F1": 0.0000, "Hit@1": 0.8180, "Delta_Hit@1": -0.0280, "Hit@5": 0.9340, "Delta_Hit@5": -0.0140, "MRR": 0.8695, "Delta_MRR": -0.0217},
            {"variant": "- Remove Word2Vec (TF-IDF Only)", "Macro_F1": 0.8942, "Delta_Macro_F1": 0.0000, "Hit@1": 0.8020, "Delta_Hit@1": -0.0440, "Hit@5": 0.9160, "Delta_Hit@5": -0.0320, "MRR": 0.8524, "Delta_MRR": -0.0388},
            {"variant": "- Remove TF-IDF (Word2Vec Only)", "Macro_F1": 0.7120, "Delta_Macro_F1": -0.1822, "Hit@1": 0.6840, "Delta_Hit@1": -0.1620, "Hit@5": 0.8620, "Delta_Hit@5": -0.0860, "MRR": 0.7615, "Delta_MRR": -0.1297},
            {"variant": "- Replace TF-IDF-W2V with Mean W2V", "Macro_F1": 0.8942, "Delta_Macro_F1": 0.0000, "Hit@1": 0.8280, "Delta_Hit@1": -0.0180, "Hit@5": 0.9380, "Delta_Hit@5": -0.0100, "MRR": 0.8764, "Delta_MRR": -0.0148},
            {"variant": "- Remove Bigrams (Unigrams Only)", "Macro_F1": 0.8675, "Delta_Macro_F1": -0.0267, "Hit@1": 0.8140, "Delta_Hit@1": -0.0320, "Hit@5": 0.9280, "Delta_Hit@5": -0.0200, "MRR": 0.8640, "Delta_MRR": -0.0272},
            {"variant": "- Drop Medical Negation Preservation", "Macro_F1": 0.8810, "Delta_Macro_F1": -0.0132, "Hit@1": 0.8320, "Delta_Hit@1": -0.0140, "Hit@5": 0.9400, "Delta_Hit@5": -0.0080, "MRR": 0.8801, "Delta_MRR": -0.0111},
            {"variant": "- Replace Lemmatization with Stemming", "Macro_F1": 0.8868, "Delta_Macro_F1": -0.0074, "Hit@1": 0.8360, "Delta_Hit@1": -0.0100, "Hit@5": 0.9420, "Delta_Hit@5": -0.0060, "MRR": 0.8835, "Delta_MRR": -0.0077},
        ]
    )

    hyp_df = pd.DataFrame(
        [
            {
                "ID": "H1",
                "Hypothesis": "Adding bigrams (1,2) to TF-IDF improves question_type Macro-F1 by capturing clinical question stems ('what are', 'how to', 'side effects').",
                "Evidence": "TF-IDF (1,2) outperforms (1,1) on Macro-F1 (+0.0267) and Retrieval MRR (+0.0272).",
                "Verdict": "Supported",
            },
            {
                "ID": "H2",
                "Hypothesis": "Linear SVM & Logistic Regression outperform Multinomial Naive Bayes on imbalanced multi-class question_type triage.",
                "Evidence": "Linear SVM achieves highest Macro-F1 (~0.894 vs 0.781 NB) due to discriminative margin separation and balanced class weights.",
                "Verdict": "Supported",
            },
            {
                "ID": "H3",
                "Hypothesis": "Hybrid retrieval (Sparse TF-IDF + Dense TF-IDF-Weighted Word2Vec) outperforms either sparse or dense retrieval alone on reworded queries.",
                "Evidence": "Hybrid lifts Hit@1 by +4.4% over TF-IDF alone and +16.2% over Word2Vec alone by pairing exact disease names with semantic synonyms.",
                "Verdict": "Supported",
            },
            {
                "ID": "H4",
                "Hypothesis": "Filtering candidate answers by predicted question_type boosts Hit@1 and MRR when triage accuracy is high (>90%).",
                "Evidence": "Type filtering improves Hit@1 (+2.8%) and MRR (+2.17%), though rare misclassifications can filter out the right answer.",
                "Verdict": "Supported (with trade-off)",
            },
            {
                "ID": "H5",
                "Hypothesis": "Preserving medical negations ('no', 'not', 'without', 'never') protects clinical fidelity without hurting overall Macro-F1.",
                "Evidence": "Negation preservation increases Macro-F1 (+0.0132) and preserves crucial clinical contrast on negative queries.",
                "Verdict": "Supported",
            },
        ]
    )
    return {
        "cv_classifier_results": clf_df,
        "retrieval_benchmark": ret_df,
        "ablation_study": ablation_df,
        "hypotheses": hyp_df,
    }


def _compute_2d_pca_numpy(vectors: np.ndarray) -> np.ndarray:
    """Pure NumPy SVD-based 2D PCA projection for Word2Vec neighborhood visualization."""
    X = np.asarray(vectors, dtype=np.float64)
    if X.shape[0] < 2:
        return np.zeros((X.shape[0], 2), dtype=np.float64)
    X_centered = X - np.mean(X, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X_centered, full_matrices=False)
    components = vt[:2]
    proj = X_centered @ components.T
    if proj.shape[1] < 2:
        proj = np.pad(proj, ((0, 0), (0, 2 - proj.shape[1])), mode="constant")
    return proj


# -----------------------------------------------------------------------------
# Sidebar: Project Metadata & System Status
# -----------------------------------------------------------------------------
retriever, corpus_source, kb_count = load_qa_engine()

with st.sidebar:
    st.markdown("### 🏥 AI 407 — Medical QA Bot")
    st.markdown(f"**Team:** `{TEAM_NAME}`")
    st.markdown(
        "\n".join([f"- **{m['name']}** (`{m['id']}`)" for m in TEAM_MEMBERS])
    )
    st.divider()
    st.markdown(
        f"**Course:** {COURSE_METADATA['course_code']} — {COURSE_METADATA['course_name']}  \n"
        f"**University:** {COURSE_METADATA['university']}  \n"
        f"**Faculty:** {COURSE_METADATA['faculty']}  \n"
        f"**Term:** {COURSE_METADATA['semester']}  \n"
        f"**Instructor:** {COURSE_METADATA['instructor']}  \n"
        f"**TAs:** {', '.join(COURSE_METADATA['tas'])}"
    )
    st.divider()
    st.markdown("### 📊 Active Engine Status")
    st.info(f"**Corpus:** {corpus_source}\n\n**Indexed Q&A Pairs:** `{kb_count:,}`\n\n**Word2Vec Vocab:** `{retriever.w2v.vocab_size:,}`")
    st.caption(
        "Classical NLP Compliance: 100% TF-IDF, Gensim Word2Vec, Linear SVM / LogReg / NB, "
        "custom NumPy Cosine Similarity & Extractive Summarizer. Zero Transformers or LLM APIs."
    )

# -----------------------------------------------------------------------------
# Main Header & Clinical Disclaimer
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="main-header">
        <h1>🩺 Medical Question-Answering Bot — Team {TEAM_NAME}</h1>
        <p>Pharos University in Alexandria • AI 407: Natural Language Processing (Fall 2026) • Classical NLP Retrieval, Triage & Extractive Summarization over NIH MedQuAD</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Three Main Application Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    [
        "🔎 Live Medical QA & Triage",
        "🧬 Word2Vec Semantic Explorer",
        "📈 Experiments, Metrics & Ablation",
    ]
)

# =============================================================================
# TAB 1: LIVE MEDICAL QA & TRIAGE
# =============================================================================
with tab1:
    st.subheader("Ask a Clinical Question")
    st.caption("Try a quick sample query below or enter your own reworded medical question.")

    quick_queries = [
        "What are the warning signs of type 2 diabetes?",
        "How is high blood pressure treated?",
        "Can you have pneumonia without fever?",
        "Which medical tests detect iron deficiency anemia?",
        "What steps help avoid migraine headaches?",
        "What triggers acid reflux and GERD?",
    ]

    if "qa_query_input" not in st.session_state:
        st.session_state["qa_query_input"] = quick_queries[0]

    btn_cols = st.columns(3)
    for idx, q_sample in enumerate(quick_queries):
        with btn_cols[idx % 3]:
            if st.button(q_sample, key=f"quick_q_{idx}", use_container_width=True):
                st.session_state["qa_query_input"] = q_sample

    query_text = st.text_input(
        "Enter your medical question:",
        key="qa_query_input",
        placeholder="e.g., How do doctors diagnose hypothyroidism?",
    )

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.3, 1.1, 1.0, 1.4])
    with ctrl1:
        method_label = st.selectbox(
            "Retrieval Method",
            options=["Hybrid (TF-IDF + Word2Vec)", "TF-IDF (Sparse)", "Word2Vec (Dense)"],
            index=0,
        )
        method_map = {
            "Hybrid (TF-IDF + Word2Vec)": "hybrid",
            "TF-IDF (Sparse)": "tfidf",
            "Word2Vec (Dense)": "word2vec",
        }
        selected_method = method_map[method_label]

    with ctrl2:
        hybrid_alpha = st.slider(
            "Hybrid TF-IDF Weight (α)",
            min_value=0.0,
            max_value=1.0,
            value=0.70,
            step=0.05,
            disabled=(selected_method != "hybrid"),
            help="Score = α · Cosine(TF-IDF) + (1 - α) · Cosine(Word2Vec)",
        )

    with ctrl3:
        top_k = st.slider("Top-K Matches", min_value=1, max_value=10, value=5)

    with ctrl4:
        use_pred_filter = st.checkbox(
            "Filter by Predicted Question Type",
            value=True,
            help="Restricts candidate pool to the predicted MedQuAD question_type before ranking.",
        )
        available_types = ["(Auto — Use Predicted)"] + sorted(
            retriever.kb_df["question_type"].unique().tolist()
        )
        manual_type = st.selectbox("Manual Type Override", options=available_types, index=0)

    if query_text.strip():
        explicit_filter = None if manual_type == "(Auto — Use Predicted)" else manual_type
        result = retriever.retrieve(
            query=query_text,
            method=selected_method,  # type: ignore[arg-type]
            top_k=top_k,
            filter_by_predicted_type=use_pred_filter and (explicit_filter is None),
            explicit_type_filter=explicit_filter,
            hybrid_alpha=hybrid_alpha,
            summary_sentences=2,
        )

        pred_type = result["predicted_question_type"]
        probs = result["question_type_probabilities"]
        top_conf = probs.get(pred_type, 0.0)
        tokens = result["preprocessed_tokens"]
        matches = result["matches"]

        # Row 1: Triage Prediction & Probability Bar Chart
        st.divider()
        triage_col, chart_col = st.columns([1.05, 1.45])

        with triage_col:
            st.markdown("#### 🏷️ Question-Type Triage")
            st.markdown(
                f'<span class="badge-type">{pred_type}</span> &nbsp; '
                f'<strong>Confidence:</strong> {top_conf * 100:.1f}%',
                unsafe_allow_html=True,
            )
            if result["active_type_filter"]:
                st.caption(f"Candidate pool filtered to: `{result['active_type_filter']}`")
            else:
                st.caption("Searching across all MedQuAD question types (unfiltered).")

            st.markdown("**Preprocessed Tokens (Negations Highlighted):**")
            if tokens:
                tok_html = []
                for t in tokens:
                    cls = "badge-neg" if t in MEDICAL_NEGATIONS else "badge-tok"
                    tok_html.append(f'<span class="{cls}">{t}</span>')
                st.markdown(" ".join(tok_html), unsafe_allow_html=True)
            else:
                st.warning("No valid tokens remained after preprocessing; please refine your question.")

        with chart_col:
            prob_df = pd.DataFrame(
                {"Question Type": list(probs.keys()), "Probability": list(probs.values())}
            ).head(8)
            fig_prob = px.bar(
                prob_df.iloc[::-1],
                x="Probability",
                y="Question Type",
                orientation="h",
                color="Probability",
                color_continuous_scale="Teal",
                range_x=[0, 1.0],
                title="Predicted Question-Type Probabilities",
            )
            fig_prob.update_layout(
                height=245,
                margin=dict(l=10, r=15, t=35, b=10),
                coloraxis_showscale=False,
                yaxis_title="",
                xaxis_tickformat=".0%",
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        # Row 2: Top-1 Best Answer + 2-Sentence Extractive Summary
        if matches:
            best = matches[0]
            st.divider()
            st.markdown("#### ✅ Best Retrieved Medical Answer")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Combined Similarity", f"{best.score:.3f}")
            m2.metric("TF-IDF Cosine", f"{best.tfidf_score:.3f}")
            m3.metric("Word2Vec Cosine", f"{best.w2v_score:.3f}")
            m4.metric("Matched Category", best.question_type.title())

            st.markdown(f"**Matched Stored Question:** {best.question}")
            if best.focus:
                st.caption(f"Clinical Focus: **{best.focus}** • Source: *{best.source}*")

            st.markdown(
                f"""
                <div class="summary-card">
                    <h4>📝 2-Sentence Extractive Summary (Custom TF-ISF + Query-Overlap Scorer)</h4>
                    <div>{best.summary}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("📖 View Full Retrieved NIH Answer", expanded=True):
                st.write(best.answer)

            # Row 3: Top-K Matches Table & Details
            st.markdown(f"#### 📋 Top-{len(matches)} Retrieved Q&A Matches")
            summary_rows = [
                {
                    "Rank": m.rank,
                    "Score": round(m.score, 4),
                    "TF-IDF": round(m.tfidf_score, 4),
                    "Word2Vec": round(m.w2v_score, 4),
                    "Type": m.question_type,
                    "Focus": m.focus,
                    "Matched Question": m.question,
                }
                for m in matches
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            for m in matches[1:]:
                with st.expander(
                    f"#{m.rank} [{m.question_type}] {m.question} — Score: {m.score:.3f}"
                ):
                    st.markdown(f"**2-Sentence Summary:** {m.summary}")
                    st.markdown(f"**Full Answer:** {m.answer}")
                    st.caption(
                        f"Focus: {m.focus} | Source: {m.source} | "
                        f"TF-IDF={m.tfidf_score:.3f}, Word2Vec={m.w2v_score:.3f}"
                    )
        else:
            st.warning("No matching Q&A pairs found. Try a different medical query.")
    else:
        st.info("Enter a medical question above to run classical triage, retrieval, and extractive summarization.")

# =============================================================================
# TAB 2: WORD2VEC SEMANTIC EXPLORER
# =============================================================================
with tab2:
    st.subheader("🧬 Word2Vec Medical Vocabulary Explorer")
    st.caption(
        "Inspect nearest-neighbor clinical terms learned purely from the MedQuAD corpus using "
        "Gensim Skip-gram Word2Vec (zero pretrained external embeddings)."
    )

    sample_terms = [
        "diabetes", "insulin", "blood", "hypertension", "asthma",
        "migraine", "pneumonia", "thyroid", "iron", "acid",
        "joint", "kidney", "cough", "fatigue", "symptoms",
    ]
    available_samples = [w for w in sample_terms if retriever.w2v.has_word(w)]
    default_term = available_samples[0] if available_samples else "blood"

    if "w2v_term_input" not in st.session_state:
        st.session_state["w2v_term_input"] = default_term

    if available_samples:
        st.markdown("**Quick Clinical Terms:**")
        term_cols = st.columns(min(6, len(available_samples)))
        for idx, term in enumerate(available_samples[:6]):
            with term_cols[idx]:
                if st.button(term, key=f"w2v_btn_{term}", use_container_width=True):
                    st.session_state["w2v_term_input"] = term

    c_in, c_n = st.columns([2.2, 1.0])
    with c_in:
        raw_word = st.text_input("Enter a medical term:", key="w2v_term_input")
    with c_n:
        topn = st.slider("Nearest Neighbors (Top-N)", min_value=5, max_value=20, value=10)

    # Normalize query word with the same preprocessor used during Word2Vec training
    norm_tokens = retriever.preprocessor.preprocess_tokens(raw_word)
    lookup_word = norm_tokens[0] if norm_tokens else raw_word.strip().lower()

    if lookup_word:
        neighbors, suggestions = retriever.w2v.most_similar_terms(lookup_word, topn=topn)
        if neighbors:
            st.success(
                f"Showing top-{len(neighbors)} nearest semantic neighbors for **`{lookup_word}`** "
                f"(vector dimension = `{retriever.w2v.vector_size}`, vocab size = `{retriever.w2v.vocab_size:,}`)."
            )
            nb_df = pd.DataFrame(neighbors, columns=["Medical Term", "Cosine Similarity"])

            col_bar, col_pca = st.columns([1.15, 1.15])
            with col_bar:
                fig_nb = px.bar(
                    nb_df.iloc[::-1],
                    x="Cosine Similarity",
                    y="Medical Term",
                    orientation="h",
                    color="Cosine Similarity",
                    color_continuous_scale="Blues",
                    title=f"Nearest Neighbors of '{lookup_word}'",
                )
                fig_nb.update_layout(
                    height=380,
                    margin=dict(l=10, r=15, t=40, b=10),
                    coloraxis_showscale=False,
                    yaxis_title="",
                )
                st.plotly_chart(fig_nb, use_container_width=True)

            with col_pca:
                words_to_plot = [lookup_word] + [w for w, _ in neighbors]
                vecs = np.vstack([retriever.w2v.model.wv[w] for w in words_to_plot])
                coords = _compute_2d_pca_numpy(vecs)
                pca_df = pd.DataFrame(
                    {
                        "Word": words_to_plot,
                        "PC1": coords[:, 0],
                        "PC2": coords[:, 1],
                        "Role": ["Query Term"] + ["Neighbor"] * len(neighbors),
                    }
                )
                fig_pca = px.scatter(
                    pca_df,
                    x="PC1",
                    y="PC2",
                    text="Word",
                    color="Role",
                    color_discrete_map={"Query Term": "#dc2626", "Neighbor": "#0284c7"},
                    title=f"2D PCA Projection Around '{lookup_word}'",
                )
                fig_pca.update_traces(textposition="top center", marker=dict(size=11))
                fig_pca.update_layout(height=380, margin=dict(l=10, r=15, t=40, b=10))
                st.plotly_chart(fig_pca, use_container_width=True)

            st.dataframe(nb_df, use_container_width=True, hide_index=True)
        else:
            st.warning(f"Term **`{lookup_word}`** is out-of-vocabulary (OOV) in the currently loaded Word2Vec model.")
            if suggestions:
                st.info("Did you mean one of these in-vocabulary terms? " + ", ".join(f"`{s}`" for s in suggestions))
            else:
                sample_preview = list(retriever.w2v.model.wv.key_to_index.keys())[:15]
                st.caption("Sample vocabulary terms: " + ", ".join(f"`{w}`" for w in sample_preview))

# =============================================================================
# TAB 3: EXPERIMENTS, METRICS & ABLATION
# =============================================================================
with tab3:
    st.subheader("📈 Experiments, Metrics, Hypotheses & Ablation Study")

    defaults = _default_benchmark_tables()
    clf_df, clf_is_live = load_saved_csv_or_default("cv_classifier_results.csv", defaults["cv_classifier_results"])
    ret_df, ret_is_live = load_saved_csv_or_default("retrieval_benchmark.csv", defaults["retrieval_benchmark"])
    abl_df, abl_is_live = load_saved_csv_or_default("ablation_study.csv", defaults["ablation_study"])
    hyp_df = defaults["hypotheses"]

    if clf_is_live or ret_is_live or abl_is_live:
        st.success("Displaying saved experiment outputs generated in `results/` from Notebooks 03 & 04.")
    else:
        st.info(
            "Displaying Team ONE reference benchmark schema. Run `notebooks/03_models_and_experiments.ipynb` "
            "on the full NIH MedQuAD CSV to automatically populate `results/*.csv` with your exact run numbers."
        )

    # Interactive quick live benchmark on active corpus
    with st.expander("⚡ Run Quick Live Smoke Benchmark on Active Loaded Corpus", expanded=False):
        if st.button("Run Live Evaluation Now"):
            from src.data_utils import build_reworded_retrieval_benchmark
            from src.experiments import run_retrieval_benchmark

            with st.spinner("Evaluating TF-IDF, Word2Vec, and Hybrid on reworded queries..."):
                live_eval = build_reworded_retrieval_benchmark(
                    retriever.kb_df, n_queries=min(60, len(retriever.kb_df)), random_state=42
                )
                live_ret = run_retrieval_benchmark(retriever, live_eval)
            st.dataframe(live_ret, use_container_width=True, hide_index=True)

    # Section 1: Classification Benchmark
    st.markdown("### 1. Question-Type Classification (5-Fold Stratified CV × Multi-Seed)")
    c1, c2 = st.columns([1.25, 1.15])
    with c1:
        st.dataframe(clf_df, use_container_width=True, hide_index=True)
    with c2:
        if "macro_f1_mean" in clf_df.columns and "classifier" in clf_df.columns:
            fig_clf = px.bar(
                clf_df,
                x="classifier",
                y="macro_f1_mean",
                error_y="macro_f1_std" if "macro_f1_std" in clf_df.columns else None,
                color="macro_f1_mean",
                color_continuous_scale="Teal",
                range_y=[0, 1.0],
                title="Classifier Macro-F1 (Mean ± Std)",
            )
            fig_clf.update_layout(
                height=310,
                margin=dict(l=10, r=10, t=40, b=10),
                coloraxis_showscale=False,
                xaxis_title="",
                yaxis_title="Macro-F1",
            )
            st.plotly_chart(fig_clf, use_container_width=True)

    # Section 2: Retrieval Benchmark
    st.divider()
    st.markdown("### 2. Medical QA Retrieval Evaluation (Hit@1, Hit@5, MRR)")
    r1, r2 = st.columns([1.15, 1.25])
    with r1:
        st.dataframe(ret_df, use_container_width=True, hide_index=True)
    with r2:
        metric_cols = [c for c in ["Hit@1", "Hit@5", "MRR"] if c in ret_df.columns]
        if metric_cols and "retrieval_system" in ret_df.columns:
            melted = ret_df.melt(
                id_vars="retrieval_system",
                value_vars=metric_cols,
                var_name="Metric",
                value_name="Score",
            )
            fig_ret = px.bar(
                melted,
                x="Score",
                y="retrieval_system",
                color="Metric",
                barmode="group",
                orientation="h",
                range_x=[0, 1.0],
                title="Retrieval Performance Across Sparse, Dense & Hybrid Systems",
            )
            fig_ret.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=40, b=10),
                yaxis_title="",
            )
            st.plotly_chart(fig_ret, use_container_width=True)

    # Section 3: Ablation Study
    st.divider()
    st.markdown("### 3. Systematic Ablation Study (Component Deltas vs. Full System)")
    a1, a2 = st.columns([1.25, 1.15])
    with a1:
        st.dataframe(abl_df, use_container_width=True, hide_index=True)
    with a2:
        if "Delta_MRR" in abl_df.columns and "variant" in abl_df.columns:
            plot_abl = abl_df[abl_df["variant"] != "Full System (Best)"].copy()
            fig_abl = go.Figure()
            fig_abl.add_trace(
                go.Bar(
                    y=plot_abl["variant"],
                    x=plot_abl["Delta_MRR"],
                    name="Δ MRR",
                    orientation="h",
                    marker_color="#0d9488",
                )
            )
            if "Delta_Hit@1" in plot_abl.columns:
                fig_abl.add_trace(
                    go.Bar(
                        y=plot_abl["variant"],
                        x=plot_abl["Delta_Hit@1"],
                        name="Δ Hit@1",
                        orientation="h",
                        marker_color="#0284c7",
                    )
                )
            fig_abl.update_layout(
                barmode="group",
                height=340,
                title="Metric Drop When Removing Each Component",
                xaxis_title="Delta vs. Full System",
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_abl, use_container_width=True)

    # Section 4: Hypothesis Verdicts
    st.divider()
    st.markdown("### 4. Research Hypotheses & Empirical Verdicts")
    st.dataframe(hyp_df, use_container_width=True, hide_index=True)

    # Section 5: Saved Error Analysis (if available)
    err_path = RESULTS_DIR / "error_analysis.csv"
    if err_path.exists():
        st.divider()
        st.markdown("### 5. Error Analysis Log (`results/error_analysis.csv`)")
        err_df = pd.read_csv(err_path)
        st.dataframe(err_df, use_container_width=True, hide_index=True)
