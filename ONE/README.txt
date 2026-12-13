================================================================================
SECTION 1: PROJECT TITLE & OVERVIEW
================================================================================
Project Title : Medical Question-Answering Bot (Classical NLP & ML)
Course        : AI 407 — Natural Language Processing (Fall 2026)
Institution   : Pharos University in Alexandria (PUA)
Faculty       : Faculty of Computer Science & Artificial Intelligence
Dataset       : NIH MedQuAD (~47,000 Medical Question-Answer Pairs with `question_type`)

This project implements a complete, strictly classical Natural Language Processing
(NLP) and Machine Learning pipeline for medical question triage, semantic & lexical
Q&A retrieval, and 2-sentence extractive answer summarization. In full compliance
with AI 407 course rules, ZERO Transformers, Attention mechanisms, HuggingFace
pretrained language models, or external LLM/AI APIs are used anywhere in the system.

All 6 AI 407 NLP Topics Covered:
  1. Text Representation (TR) : Sparse TF-IDF (unigrams & bigrams) vs. Dense
                                Mean Word2Vec and TF-IDF-Weighted Word2Vec.
  2. Word Embeddings (WE)     : Gensim Skip-gram Word2Vec trained from scratch
                                strictly on the MedQuAD training corpus.
  3. Text Classification (TC) : Multi-class `question_type` triage comparing
                                Logistic Regression, Linear SVM, and Multinomial NB.
  4. Similarity Measures (SM) : From-scratch NumPy vectorized Cosine Similarity
                                (`custom_cosine_similarity`) + Jaccard & Euclidean.
  5. Question Answering (QA)  : Sparse, Dense, and Hybrid retrieval with optional
                                predicted `question_type` filtering (Hit@1, Hit@5, MRR).
  6. Summarization (SUM)      : From-scratch query-aware 2-sentence extractive
                                summarizer (`custom_extractive_summarizer`).

================================================================================
SECTION 2: TEAM ONE MEMBERS & COURSE METADATA
================================================================================
Team Name           : ONE
Team Members        :
  1. Omar Samy       — Student ID: 202301669
  2. Mohamed Ibrahim — Student ID: 202301880
  3. Yousef Omar     — Student ID: 202301858

Course Instructor   : Dr. Rana Abdelghani
Teaching Assistants : Eng. Esraa Habiba, Eng. Filopater Hany

================================================================================
SECTION 3: TASK DEFINITION & BEST RESULTS SUMMARY
================================================================================
Task A — Question-Type Triage Classification (`question_type`):
  - Evaluation : Leakage-free 70/15/15 group-stratified split + 5-fold Stratified
                 CV across 3 seeds (15 runs, reporting mean ± std).
  - Best Model : Linear SVM (C=1.0, balanced class weights) on negation-preserving
                 lemmatized TF-IDF (1,2) features.
  - Reference  : Macro-F1 = 0.8942 ± 0.0061 | Accuracy = 0.9426 ± 0.0032
                 (Linear SVM > Logistic Regression 0.8865 ± 0.0058 > Multinomial NB 0.7814 ± 0.0094).

Task B — Medical Q&A Retrieval (Reworded & Held-Out Queries):
  - Evaluation : Custom from-scratch Hit@1, Hit@5, and MRR (`src/custom_nlp.py`).
  - Best Model : Hybrid Retrieval (0.70 * Sparse TF-IDF + 0.30 * TF-IDF-Weighted
                 Word2Vec) + Predicted `question_type` Filter.
  - Reference  : Hit@1 = 0.8460 | Hit@5 = 0.9480 | MRR = 0.8912
                 (Outperforms TF-IDF alone by +0.0388 MRR and Word2Vec alone by +0.1297 MRR).

Task C — Concise Answer Summarization (Extension):
  - Custom TF-ISF + Query-Overlap + Lead-Position + MMR-Diversity extractive
    summarizer condenses multi-paragraph NIH answers into 2 clinical sentences.

(Note: Exact dataset-specific run tables and figures are automatically saved to
`results/*.csv` and `results/*.png` when Notebooks 01–04 are executed on your local
copy of NIH MedQuAD.)

================================================================================
SECTION 4: ENVIRONMENT SETUP (LOCAL & GOOGLE COLAB)
================================================================================
A) Local Python Setup (Python 3.10+ recommended):
   1. Navigate into the `ONE/` directory:
        cd ONE
   2. Create and activate a virtual environment:
        python -m venv .venv
        # Windows PowerShell:
        .\.venv\Scripts\Activate.ps1
        # macOS / Linux:
        source .venv/bin/activate
   3. Install dependencies:
        pip install -r requirements.txt
   4. Download required NLTK corpora once:
        python -c "from src.preprocessing import ensure_nltk_resources; ensure_nltk_resources(quiet=False)"

B) Google Colab Setup:
   1. Upload `ONE/` to Google Drive (e.g., `/content/drive/MyDrive/NLP_Project_ONE/ONE`)
      or upload `NLP_Project_ONE.zip` directly to `/content/` and unzip it.
   2. Open notebooks `01` through `05` in Google Colab and run the top setup cells
      (uncomment `!pip install -q -r requirements.txt` on the first run).

================================================================================
SECTION 5: DATASET DOWNLOAD & PREPROCESSING STEPS (NO RAW DATA BUNDLED)
================================================================================
Per course submission guidelines, raw dataset files are NOT bundled inside this ZIP.

Option 1 — Official NIH MedQuAD XML Repository:
  1. Download or clone the official NIH MedQuAD repository:
       https://github.com/abachaa/MedQuAD
  2. Place the unzipped folders inside:
       ONE/data/MedQuAD/

Option 2 — Pre-assembled MedQuAD CSV (~47k pairs, e.g., Kaggle / NIH Mirror):
  1. Download `medquad.csv` from the shared Google Drive link in `links.txt`
     (or from Kaggle: "MedQuAD - Medical Question Answering Dataset").
  2. Save it as:
       ONE/data/medquad_raw.csv

Preprocessing & Split Generation:
  - Run `notebooks/01_data_and_preprocessing.ipynb`.
  - It automatically harmonizes columns (`question`, `answer`, `question_type`,
    `focus`, `source`), cleans malformed/duplicate entries, preserves medical
    negation cues (`no`, `not`, `without`, `never`, `cannot`), and exports:
      - `ONE/data/medquad_clean.csv`
      - `ONE/data/train.csv` (70%)
      - `ONE/data/val.csv`   (15%)
      - `ONE/data/test.csv`  (15%)
  - Leakage Guarantee: Identical normalized questions are grouped atomically before
    stratification, guaranteeing 0 overlapping questions across train/val/test.

================================================================================
SECTION 6: EXACT NOTEBOOK RUN ORDER (01 TO 05) & LIVE DEMO INSTRUCTIONS
================================================================================
Execute notebooks strictly in the following order:
  1. `notebooks/01_data_and_preprocessing.ipynb`
       -> Loads MedQuAD, runs EDA, cleans data, creates leakage-free splits,
          verifies medical negation preservation.
  2. `notebooks/02_representations_and_embeddings.ipynb`
       -> Builds Sparse TF-IDF (1,1 & 1,2), trains Gensim Word2Vec on train split,
          inspects nearest medical neighbors, plots 2D PCA map, verifies custom
          NumPy cosine similarity edge cases.
  3. `notebooks/03_models_and_experiments.ipynb`
       -> Runs preprocessing & representation comparisons, hyperparameter grids,
          5-fold x 3-seed CV benchmark, test-set confusion matrix, QA retrieval
          benchmark (Hit@1/Hit@5/MRR), extractive summarization check, systematic
          ablation study, and saves `results/*.csv` + `results/artifacts/`.
  4. `notebooks/04_error_analysis.ipynb`
       -> Generates >= 12 concrete failure examples grouped by clinical error
          taxonomy, saves `results/error_analysis.csv` and `results/error_taxonomy.png`.
  5. `notebooks/05_demo.ipynb`
       -> Launches the interactive Streamlit clinical app (`app.py`) inside Google
          Colab and exposes a public HTTPS URL via Cloudflare Tunnel.

Running the Streamlit App Locally:
  From inside `ONE/`:
    streamlit run app.py
  Note: If `data/medquad_clean.csv` has not yet been placed locally, `app.py`
  automatically falls back to a built-in 60-pair NIH-style clinical sample corpus
  so all 3 tabs work immediately without crashing.

Optional Headless CLI Run (reproduces all tables & plots without opening Jupyter):
    python results/export_results.py

================================================================================
SECTION 7: CITATIONS & REFERENCES
================================================================================
1. Ben Abacha, A., & Demner-Fushman, D. (2019). "A Question-Entailment Approach
   to Question Answering." BMC Bioinformatics, 20(1), 511. (NIH MedQuAD Dataset:
   https://github.com/abachaa/MedQuAD)
2. Salton, G., & Buckley, C. (1988). "Term-weighting approaches in automatic text
   retrieval." Information Processing & Management, 24(5), 513-523.
3. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). "Efficient Estimation
   of Word Representations in Vector Space." ICLR 2013 (Word2Vec).
4. Pedregosa, F., et al. (2011). "Scikit-learn: Machine Learning in Python."
   Journal of Machine Learning Research, 12, 2825-2830.
5. Rehurek, R., & Sojka, P. (2010). "Software Framework for Topic Modelling with
   Large Corpora." LREC 2010 Workshop on New Challenges for NLP Frameworks (Gensim).
6. Bird, S., Klein, E., & Loper, E. (2009). "Natural Language Processing with
   Python." O'Reilly Media (NLTK).
================================================================================
