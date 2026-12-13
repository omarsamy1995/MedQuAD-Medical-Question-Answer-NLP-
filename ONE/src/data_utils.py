"""
Dataset loading, cleaning, leakage-free splitting, and retrieval benchmark utilities
for the NIH MedQuAD Medical Question-Answering dataset.

Supports:
1. Pre-cleaned CSV (`data/medquad_clean.csv`)
2. Raw CSV / Parquet exports (e.g., Kaggle or HuggingFace MedQuAD CSV/Parquet exports)
3. Official NIH MedQuAD XML directory structure (`*.xml` with `<Document>` / `<QAPair>`)
4. Built-in fallback clinical sample corpus so `app.py` and smoke tests run out-of-the-box.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Canonical question_type label normalization map
QUESTION_TYPE_ALIASES: Dict[str, str] = {
    "symptom": "symptoms",
    "symptoms": "symptoms",
    "signs and symptoms": "symptoms",
    "treatment": "treatment",
    "treatments": "treatment",
    "therapy": "treatment",
    "cause": "causes",
    "causes": "causes",
    "etiology": "causes",
    "prevention": "prevention",
    "prevent": "prevention",
    "information": "information",
    "overview": "information",
    "definition": "information",
    "exams and tests": "exams and tests",
    "exam and tests": "exams and tests",
    "diagnosis": "exams and tests",
    "tests": "exams and tests",
    "outlook": "outlook",
    "prognosis": "outlook",
    "susceptibility": "susceptibility",
    "risk factors": "susceptibility",
    "genetic changes": "genetic changes",
    "inheritance": "inheritance",
    "frequency": "frequency",
    "complications": "complications",
    "stages": "stages",
    "considerations": "considerations",
    "research": "research",
    "support groups": "support groups",
}

# Realistic medical question-type inference heuristics when a raw CSV omits `question_type`
_QTYPE_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("symptoms", re.compile(r"\b(symptoms?|signs?|feel like|warning signs?|manifestations?)\b", re.I)),
    ("treatment", re.compile(r"\b(treatments?|treat|treated|cure|manage|management|therapy|medications?|drugs?)\b", re.I)),
    ("causes", re.compile(r"\b(causes?|why do|what triggers?|origin|lead to)\b", re.I)),
    ("prevention", re.compile(r"\b(prevent|prevention|avoid|reduce (?:my |the )?risk|protect)\b", re.I)),
    ("exams and tests", re.compile(r"\b(diagnos\w*|tests?|exams?|screen\w*|detect\w*|check for)\b", re.I)),
    ("outlook", re.compile(r"\b(outlook|prognosis|survival|life expectancy|recover|long-term)\b", re.I)),
    ("susceptibility", re.compile(r"\b(who is at risk|risk factors?|susceptib\w*|more likely to get)\b", re.I)),
    ("inheritance", re.compile(r"\b(inherit\w*|passed down|hereditary|runs? in families)\b", re.I)),
    ("genetic changes", re.compile(r"\b(genetic changes?|genes? related|mutations?|chromosom\w*)\b", re.I)),
    ("frequency", re.compile(r"\b(how many people|how common|prevalence|frequency)\b", re.I)),
    ("complications", re.compile(r"\b(complications?|side effects?|problems caused)\b", re.I)),
]


def infer_question_type(question: str) -> str:
    """Fallback heuristic if an external MedQuAD CSV export lacks explicit `question_type`."""
    if not isinstance(question, str) or not question.strip():
        return "information"
    for label, pattern in _QTYPE_PATTERNS:
        if pattern.search(question):
            return label
    return "information"


def normalize_question_type(label: object, fallback_question: str = "") -> str:
    """Canonicalize raw MedQuAD `qtype` strings."""
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return infer_question_type(fallback_question)
    cleaned = re.sub(r"\s+", " ", str(label).strip().lower())
    if not cleaned or cleaned in {"nan", "none", "null", "unknown", ""}:
        return infer_question_type(fallback_question)
    return QUESTION_TYPE_ALIASES.get(cleaned, cleaned)


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_medquad_from_xml(root_dir: str | Path) -> pd.DataFrame:
    """
    Parse the official NIH MedQuAD XML repository directory into a structured DataFrame.
    Scans all subdirectories (e.g., 1_CancerGov_QA .. 12_MPlusHerbsSupplements_QA).
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        raise FileNotFoundError(f"MedQuAD XML directory not found: {root_path}")

    records: List[Dict[str, str]] = []
    xml_files = sorted(root_path.rglob("*.xml"))
    if not xml_files:
        raise ValueError(f"No .xml files found under {root_path}")

    for xml_file in xml_files:
        source_folder = xml_file.parent.name
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
        except ET.ParseError:
            continue

        doc_source = root.attrib.get("source", source_folder)
        focus_el = root.find("Focus")
        focus_text = (focus_el.text or "").strip() if focus_el is not None else ""

        for qa in root.findall(".//QAPair"):
            q_el = qa.find("Question")
            a_el = qa.find("Answer")
            if q_el is None or a_el is None:
                continue
            q_text = "".join(q_el.itertext()).strip()
            a_text = "".join(a_el.itertext()).strip()
            qtype = q_el.attrib.get("qtype", "")
            if not q_text or not a_text:
                continue
            records.append(
                {
                    "question": q_text,
                    "answer": a_text,
                    "question_type": normalize_question_type(qtype, fallback_question=q_text),
                    "focus": focus_text,
                    "source": doc_source,
                }
            )

    return pd.DataFrame(records)


def load_medquad_dataset(path: str | Path) -> pd.DataFrame:
    """
    Load MedQuAD from a CSV file, Parquet file, or official XML directory,
    harmonizing column names across common MedQuAD distributions.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset path not found: {p}")

    if p.is_dir():
        df = load_medquad_from_xml(p)
    elif p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    elif p.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if p.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(p, sep=sep, low_memory=False)
    else:
        raise ValueError(f"Unsupported MedQuAD format: {p.suffix}")

    return standardize_medquad_columns(df)


def standardize_medquad_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonize column names from CSV/Parquet/HuggingFace exports into a standard schema."""
    col_map: Dict[str, str] = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}

    def _pick(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            if cand in lower_cols:
                return lower_cols[cand]
        return None

    q_col = _pick(["question", "query", "q_text", "questions"])
    a_col = _pick(["answer", "response", "a_text", "answers"])
    qt_col = _pick(["question_type", "qtype", "q_type", "type", "category", "label"])
    focus_col = _pick(["focus", "focus_area", "disease", "topic", "entity"])
    src_col = _pick(["source", "nih_source", "dataset", "website"])

    if q_col is None or a_col is None:
        raise ValueError(
            f"Dataset must contain question and answer columns. Found columns: {list(df.columns)}"
        )

    out = pd.DataFrame()
    out["question"] = df[q_col].astype(str)
    out["answer"] = df[a_col].astype(str)

    if qt_col is not None:
        out["question_type"] = [
            normalize_question_type(val, fallback_question=q)
            for val, q in zip(df[qt_col], out["question"])
        ]
    else:
        out["question_type"] = [infer_question_type(q) for q in out["question"]]

    out["focus"] = df[focus_col].fillna("").astype(str) if focus_col is not None else ""
    out["source"] = df[src_col].fillna("NIH MedQuAD").astype(str) if src_col is not None else "NIH MedQuAD"
    return out


def clean_medquad_dataframe(
    df: pd.DataFrame,
    min_question_chars: int = 8,
    min_answer_chars: int = 20,
    min_class_count: int = 20,
    top_k_classes: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean raw MedQuAD DataFrame:
    - Drop missing/whitespace-only/too-short questions or answers
    - Deduplicate exact normalized (question, answer) pairs
    - Normalize `question_type`
    - Filter rare `question_type` classes below `min_class_count` (or keep `top_k_classes`)
    - Assign deterministic integer `qa_id`
    """
    stats: Dict[str, int] = {"raw_rows": int(len(df))}
    cleaned = standardize_medquad_columns(df).copy()

    # Strip whitespace and handle literal 'nan'/'none' strings
    for col in ["question", "answer", "question_type", "focus", "source"]:
        cleaned[col] = cleaned[col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    invalid_mask = (
        cleaned["question"].str.lower().isin({"", "nan", "none", "null"})
        | cleaned["answer"].str.lower().isin({"", "nan", "none", "null"})
        | (cleaned["question"].str.len() < min_question_chars)
        | (cleaned["answer"].str.len() < min_answer_chars)
    )
    cleaned = cleaned.loc[~invalid_mask].copy()
    stats["after_missing_and_length_filter"] = int(len(cleaned))

    # Deduplicate on normalized question + answer
    cleaned["_norm_q"] = cleaned["question"].map(_normalize_for_dedup)
    cleaned["_norm_a"] = cleaned["answer"].map(_normalize_for_dedup)
    cleaned = cleaned.drop_duplicates(subset=["_norm_q", "_norm_a"], keep="first").copy()
    stats["after_exact_qa_dedup"] = int(len(cleaned))

    # Filter ultra-rare question_type classes for reliable stratified classification
    counts = cleaned["question_type"].value_counts()
    if top_k_classes is not None:
        valid_classes = set(counts.head(top_k_classes).index)
    else:
        valid_classes = set(counts[counts >= min_class_count].index)

    if valid_classes:
        cleaned = cleaned[cleaned["question_type"].isin(valid_classes)].copy()
    stats["after_class_filter"] = int(len(cleaned))
    stats["num_classes"] = int(cleaned["question_type"].nunique())

    cleaned = cleaned.drop(columns=["_norm_a"]).rename(columns={"_norm_q": "norm_question"})
    cleaned = cleaned.reset_index(drop=True)
    cleaned.insert(0, "qa_id", np.arange(len(cleaned), dtype=int))
    return cleaned, stats


def create_leakage_free_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    stratify_col: str = "question_type",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create deterministic, leakage-free train / validation / test splits.

    Leakage prevention guarantee:
    - All rows sharing the exact same normalized question text are assigned as an
      atomic group, so identical or punctuation-variant questions NEVER appear in
      both train and val/test.
    - Stratified by `question_type` so class distributions remain aligned across splits.
    """
    if not (0.0 < val_size < 0.5 and 0.0 < test_size < 0.5 and (val_size + test_size) < 0.8):
        raise ValueError("val_size and test_size must be positive and sum to < 0.8")

    work = df.copy()
    if "norm_question" not in work.columns:
        work["norm_question"] = work["question"].map(_normalize_for_dedup)

    # Collapse to unique normalized question groups with majority label
    group_df = (
        work.groupby("norm_question", sort=True)[stratify_col]
        .agg(lambda s: s.value_counts().index[0])
        .reset_index()
    )

    rng = np.random.default_rng(random_state)
    train_groups: List[str] = []
    val_groups: List[str] = []
    test_groups: List[str] = []

    for label, sub in group_df.groupby(stratify_col, sort=True):
        q_keys = sub["norm_question"].to_numpy().copy()
        rng.shuffle(q_keys)
        n = len(q_keys)

        if n < 3:
            train_groups.extend(q_keys.tolist())
            continue

        n_test = max(1, int(round(n * test_size)))
        n_val = max(1, int(round(n * val_size)))
        # Always preserve at least 1 training item per class
        if n_test + n_val >= n:
            n_test = 1
            n_val = 1 if n >= 3 else 0

        test_groups.extend(q_keys[:n_test].tolist())
        val_groups.extend(q_keys[n_test : n_test + n_val].tolist())
        train_groups.extend(q_keys[n_test + n_val :].tolist())

    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups)

    # Assert zero question overlap across splits
    assert len(train_set & val_set) == 0, "Data leakage detected between train and val!"
    assert len(train_set & test_set) == 0, "Data leakage detected between train and test!"
    assert len(val_set & test_set) == 0, "Data leakage detected between val and test!"

    train_df = work[work["norm_question"].isin(train_set)].reset_index(drop=True)
    val_df = work[work["norm_question"].isin(val_set)].reset_index(drop=True)
    test_df = work[work["norm_question"].isin(test_set)].reset_index(drop=True)
    return train_df, val_df, test_df


# Deterministic medical paraphrase rules for controlled reworded-query QA evaluation
_PARAPHRASE_REPLACEMENTS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bWhat are the symptoms of\b", re.I), "What signs indicate"),
    (re.compile(r"\bWhat are the signs and symptoms of\b", re.I), "How do you recognize"),
    (re.compile(r"\bWhat are the treatments for\b", re.I), "How is it managed and treated for"),
    (re.compile(r"\bHow is\b(.+?)\btreated\b", re.I), r"What medical therapy is used for\1"),
    (re.compile(r"\bWhat causes\b", re.I), "What triggers and leads to"),
    (re.compile(r"\bHow to prevent\b", re.I), "What steps help avoid"),
    (re.compile(r"\bHow can I prevent\b", re.I), "How can someone reduce the risk of"),
    (re.compile(r"\bHow is\b(.+?)\bdiagnosed\b", re.I), r"Which medical tests detect\1"),
    (re.compile(r"\bWhat is \(are\)\b", re.I), "Can you explain"),
    (re.compile(r"\bWhat is\b", re.I), "Explain the condition"),
    (re.compile(r"\bWho is at risk for\b", re.I), "Which individuals are most susceptible to"),
    (re.compile(r"\bWhat is the outlook for\b", re.I), "What is the long-term prognosis of"),
    (re.compile(r"\bsymptoms\b", re.I), "clinical warning signs"),
    (re.compile(r"\btreatment\b", re.I), "medical care"),
    (re.compile(r"\bprevent\b", re.I), "avoid"),
    (re.compile(r"\bdiagnosed\b", re.I), "tested and identified"),
    (re.compile(r"\bcauses\b", re.I), "underlying factors"),
]


def reword_medical_question(question: str, variant: int = 0) -> str:
    """
    Create a realistic reworded/paraphrased query without using any LLM or external API.
    Tests whether retrieval generalizes beyond exact surface strings.
    """
    reworded = question.strip()
    applied = False
    for idx, (pattern, repl) in enumerate(_PARAPHRASE_REPLACEMENTS):
        if pattern.search(reworded):
            reworded = pattern.sub(repl, reworded, count=1)
            applied = True
            if idx < 12:
                break

    if not applied:
        prefixes = [
            "Please explain: ",
            "Medical information regarding ",
            "Patient question about ",
        ]
        reworded = prefixes[variant % len(prefixes)] + reworded.rstrip("?") + "?"

    return re.sub(r"\s+", " ", reworded).strip()


def build_reworded_retrieval_benchmark(
    kb_df: pd.DataFrame,
    n_queries: int = 300,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Sample `n_queries` Q&A items from `kb_df` (stratified by `question_type`) and
    generate realistic reworded user queries paired with their exact ground-truth `qa_id`.
    """
    rng = np.random.default_rng(random_state)
    n_target = min(n_queries, len(kb_df))
    if n_target == 0:
        return pd.DataFrame(columns=["query", "original_question", "ground_truth_id", "question_type", "focus"])

    # Stratified sampling proportional to question_type
    sampled_indices: List[int] = []
    counts = kb_df["question_type"].value_counts()
    for qtype, cnt in counts.items():
        pool = kb_df.index[kb_df["question_type"] == qtype].to_numpy()
        take = max(1, int(round(n_target * (cnt / len(kb_df)))))
        take = min(take, len(pool))
        chosen = rng.choice(pool, size=take, replace=False)
        sampled_indices.extend(chosen.tolist())

    rng.shuffle(sampled_indices)
    sampled_indices = sampled_indices[:n_target]

    rows = []
    for i, idx in enumerate(sampled_indices):
        row = kb_df.loc[idx]
        rows.append(
            {
                "query": reword_medical_question(str(row["question"]), variant=i),
                "original_question": str(row["question"]),
                "ground_truth_id": int(row["qa_id"]),
                "question_type": str(row["question_type"]),
                "focus": str(row.get("focus", "")),
            }
        )
    return pd.DataFrame(rows)


def build_cross_question_retrieval_benchmark(
    train_kb_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_queries: int = 500,
) -> pd.DataFrame:
    """
    Build a strict zero-leakage cross-question retrieval benchmark:
    For each held-out test question whose (focus, question_type) also exists in
    `train_kb_df`, the ground truth is the set of `qa_id`s in `train_kb_df` matching
    the exact same (focus, question_type).
    """
    if "focus" not in train_kb_df.columns or "focus" not in test_df.columns:
        return pd.DataFrame(columns=["query", "ground_truth_ids", "question_type", "focus"])

    kb_lookup: Dict[Tuple[str, str], List[int]] = {}
    for row in train_kb_df.itertuples(index=False):
        focus_key = str(getattr(row, "focus", "")).strip().lower()
        qtype_key = str(getattr(row, "question_type", "")).strip().lower()
        if not focus_key:
            continue
        kb_lookup.setdefault((focus_key, qtype_key), []).append(int(getattr(row, "qa_id")))

    rows = []
    for row in test_df.itertuples(index=False):
        focus_key = str(getattr(row, "focus", "")).strip().lower()
        qtype_key = str(getattr(row, "question_type", "")).strip().lower()
        if (focus_key, qtype_key) in kb_lookup:
            rows.append(
                {
                    "query": str(getattr(row, "question")),
                    "ground_truth_ids": set(kb_lookup[(focus_key, qtype_key)]),
                    "question_type": qtype_key,
                    "focus": str(getattr(row, "focus")),
                }
            )
        if len(rows) >= max_queries:
            break

    return pd.DataFrame(rows)


def get_fallback_sample_dataframe() -> pd.DataFrame:
    """
    Rich, curated, NIH-style clinical fallback corpus (~60 Q&A pairs across 6 core
    question types) used ONLY when `data/medquad_clean.csv` has not yet been placed locally.
    Ensures the Streamlit demo and quick smoke tests run immediately without crashing.
    """
    raw_items = [
        # --- TYPE 2 DIABETES ---
        ("What is Type 2 Diabetes?", "information", "Type 2 Diabetes",
         "Type 2 diabetes is a chronic metabolic condition in which the body becomes resistant to insulin or does not produce enough insulin to maintain normal blood glucose levels. Over time, persistently elevated blood sugar can damage blood vessels, nerves, kidneys, and eyes. It is the most common form of diabetes in adults and is increasingly seen in younger populations. Early recognition and sustained lifestyle and medical care significantly reduce long-term complications."),
        ("What are the symptoms of Type 2 Diabetes?", "symptoms", "Type 2 Diabetes",
         "Common symptoms of type 2 diabetes include increased thirst, frequent urination, unexplained fatigue, blurred vision, and slow-healing sores or cuts. Some patients also experience tingling or numbness in the hands and feet, increased hunger, and recurrent skin or urinary infections. Because symptoms often develop slowly over several years, many individuals have no noticeable warning signs at the time of diagnosis. Regular blood glucose screening is essential for adults with risk factors."),
        ("What are the treatments for Type 2 Diabetes?", "treatment", "Type 2 Diabetes",
         "Treatment for type 2 diabetes centers on healthy nutrition, regular physical activity, weight management, and blood glucose monitoring. Metformin is typically the first-line oral medication prescribed to lower liver glucose production and improve insulin sensitivity. Depending on HbA1c targets and cardiovascular risk, clinicians may add sulfonylureas, SGLT2 inhibitors, DPP-4 inhibitors, or insulin therapy. Routine foot exams, eye exams, and blood pressure control are vital parts of comprehensive diabetes care."),
        ("What causes Type 2 Diabetes?", "causes", "Type 2 Diabetes",
         "Type 2 diabetes develops primarily from a combination of insulin resistance in muscle, fat, and liver cells and progressive decline in pancreatic beta-cell insulin secretion. Excess abdominal fat, physical inactivity, and a diet high in refined carbohydrates strongly contribute to insulin resistance. Inherited genetic susceptibility also plays a major role, meaning individuals with a family history face higher risk. Hormonal changes and advancing age further influence disease onset."),
        ("How to prevent Type 2 Diabetes?", "prevention", "Type 2 Diabetes",
         "You can prevent or delay type 2 diabetes by maintaining a healthy body weight, engaging in at least 150 minutes of moderate aerobic exercise weekly, and choosing fiber-rich whole foods over sugary drinks. Losing even 5 to 7 percent of body weight substantially reduces progression from prediabetes to diabetes. Avoiding tobacco and limiting sedentary sitting time also improve insulin sensitivity. Periodic blood sugar screening helps catch prediabetes early when lifestyle changes are most effective."),
        ("How is Type 2 Diabetes diagnosed?", "exams and tests", "Type 2 Diabetes",
         "Clinicians diagnose type 2 diabetes using standardized blood tests including the Hemoglobin A1C test, fasting plasma glucose test, and oral glucose tolerance test. An A1C level of 6.5 percent or higher on two separate tests indicates diabetes, while 5.7 to 6.4 percent indicates prediabetes. A fasting blood sugar of 126 mg/dL or higher also confirms the diagnosis. Repeat testing is commonly performed unless classic symptoms of hyperglycemia are already present."),

        # --- HYPERTENSION ---
        ("What is High Blood Pressure (Hypertension)?", "information", "Hypertension",
         "Hypertension, or high blood pressure, occurs when the force of blood pushing against artery walls remains consistently too high. Blood pressure is recorded as systolic pressure over diastolic pressure in millimeters of mercury, with readings at or above 130/80 mm Hg generally classified as hypertension. Untreated high blood pressure forces the heart to work harder and accelerates atherosclerosis. Controlling hypertension lowers the risk of stroke, heart attack, heart failure, and kidney disease."),
        ("What are the symptoms of High Blood Pressure?", "symptoms", "Hypertension",
         "High blood pressure is widely called the silent killer because most people have no symptoms even when readings reach dangerously elevated levels. Rarely, people with severely elevated blood pressure may experience morning headaches, shortness of breath, chest discomfort, vision changes, or nosebleeds. Because warning signs are usually absent, relying on symptoms to detect hypertension is unsafe. Routine blood pressure measurement is the only reliable way to identify the condition."),
        ("What are the treatments for High Blood Pressure?", "treatment", "Hypertension",
         "Managing high blood pressure begins with sodium reduction, following the DASH eating plan, regular aerobic exercise, weight control, and limiting alcohol intake. When lifestyle measures are insufficient, physicians prescribe antihypertensive medications such as thiazide diuretics, ACE inhibitors, angiotensin receptor blockers, or calcium channel blockers. Many patients require a combination of two low-dose medications to achieve target blood pressure safely. Home blood pressure logs help clinicians adjust dosages effectively."),
        ("What causes High Blood Pressure?", "causes", "Hypertension",
         "Primary hypertension develops gradually over many years without a single identifiable cause, driven by genetics, aging, high dietary sodium, obesity, and chronic stress. Secondary hypertension results from an underlying medical condition such as chronic kidney disease, obstructive sleep apnea, thyroid disorders, or adrenal gland tumors. Certain medications including NSAIDs, decongestants, and corticosteroids can also raise blood pressure. Identifying secondary causes allows targeted medical management."),
        ("How to prevent High Blood Pressure?", "prevention", "Hypertension",
         "Preventing hypertension involves keeping daily sodium intake below 2,300 mg, eating potassium-rich fruits and vegetables, exercising regularly, and maintaining a healthy weight. Avoiding smoking and moderating alcohol consumption protect arterial elasticity over time. Managing stress through adequate sleep and relaxation practices also supports healthier blood pressure readings. Checking blood pressure at least once a year helps detect upward trends early."),
        ("How is High Blood Pressure diagnosed?", "exams and tests", "Hypertension",
         "High blood pressure is diagnosed by taking accurate cuff readings on two or more separate clinical visits using an appropriately sized arm cuff. Ambulatory 24-hour blood pressure monitoring or validated home monitoring is frequently recommended to rule out white-coat hypertension. Once confirmed, clinicians often order urinalysis, blood chemistry panels, lipid profiles, and an electrocardiogram to evaluate organ health. These baseline exams guide medication choice and cardiovascular risk assessment."),

        # --- ASTHMA ---
        ("What is Asthma?", "information", "Asthma",
         "Asthma is a chronic inflammatory disorder of the airways that causes reversible narrowing, swelling, and excess mucus production in the bronchial tubes. During an asthma flare-up, tightened smooth muscles around the airways make breathing difficult. Asthma can begin in childhood or adulthood and ranges from mild intermittent episodes to severe persistent disease. With proper controller therapy and trigger avoidance, most people with asthma live active, normal lives."),
        ("What are the symptoms of Asthma?", "symptoms", "Asthma",
         "Classic symptoms of asthma include wheezing, shortness of breath, chest tightness, and a persistent cough that frequently worsens at night or early in the morning. Symptoms often intensify during exercise, viral respiratory infections, cold air exposure, or contact with allergens. Some patients have cough-variant asthma in which a dry cough occurs without audible wheezing. Severe attacks cause rapid breathing, difficulty speaking in full sentences, and require urgent emergency care."),
        ("What are the treatments for Asthma?", "treatment", "Asthma",
         "Asthma treatment relies on two main classes of inhalers: daily long-term controller medications and quick-relief rescue bronchodilators. Inhaled corticosteroids are the cornerstone of long-term control because they calm airway inflammation and prevent exacerbations. Short-acting beta-agonists such as albuterol relax airway muscles rapidly during sudden symptoms. Every patient should follow a written asthma action plan and review proper inhaler spacer technique regularly."),
        ("What causes Asthma?", "causes", "Asthma",
         "Asthma arises from an interaction between inherited allergic predisposition and environmental exposures early in life. Common triggers include house dust mites, pollen, pet dander, mold spores, tobacco smoke, air pollution, and viral respiratory illnesses. Occupational exposure to chemical fumes or industrial dust can also induce adult-onset asthma. Airway hyperresponsiveness causes the bronchi to constrict excessively in response to these stimuli."),
        ("How to prevent Asthma attacks?", "prevention", "Asthma",
         "Preventing asthma flare-ups requires taking daily controller inhalers consistently even when breathing feels normal and identifying personal environmental triggers. Encasing mattresses against dust mites, avoiding secondhand smoke, and receiving annual influenza vaccinations reduce exacerbation rates. Using a prescribed pre-exercise inhaler can prevent exercise-induced bronchospasm. Monitoring peak expiratory flow helps recognize early airway narrowing before severe attacks occur."),
        ("How is Asthma diagnosed?", "exams and tests", "Asthma",
         "Asthma is diagnosed through medical history, physical examination, and objective lung function testing called spirometry. Spirometry measures how much air you can exhale and how quickly, and a significant improvement after inhaling a bronchodilator confirms reversible airway obstruction. When spirometry is normal, physicians may use fractional exhaled nitric oxide testing or a methacholine challenge test. Allergy skin or blood tests also help identify allergic triggers."),

        # --- MIGRAINE ---
        ("What is a Migraine?", "information", "Migraine",
         "A migraine is a primary neurological headache disorder characterized by recurrent episodes of moderate-to-severe throbbing head pain, typically affecting one side of the head. Attacks can last from 4 to 72 hours if untreated and often interfere with daily work and study. Roughly one-quarter of people with migraine experience a temporary sensory warning phase called an aura before the headache starts. Migraine involves complex neurovascular signaling rather than simple muscle tension."),
        ("What are the symptoms of Migraine?", "symptoms", "Migraine",
         "Migraine symptoms commonly include pulsating unilateral head pain, nausea, vomiting, and marked sensitivity to light, sound, and strong odors. Patients with aura may see shimmering zigzag lines, blind spots, or feel temporary tingling in the face or hand prior to pain onset. Many people also report prodrome fatigue, neck stiffness, or yawning hours before the headache begins. A postdrome phase of exhaustion and concentration difficulty often follows as pain subsides."),
        ("What are the treatments for Migraine?", "treatment", "Migraine",
         "Migraine care includes acute abortive treatments taken at headache onset and preventive therapies for frequent attacks. Mild attacks may respond to NSAIDs or acetaminophen, while moderate-to-severe episodes are commonly treated with triptans and anti-nausea medications. Patients experiencing four or more migraine days monthly may benefit from preventive agents such as beta-blockers, topiramate, or amitriptyline. Resting in a dark quiet room and maintaining hydration complement pharmacological therapy."),
        ("What causes Migraine?", "causes", "Migraine",
         "Migraine is linked to inherited variations in brain excitability and activation of the trigeminal nerve pathway, which releases inflammatory neuropeptides around cranial blood vessels. Common attack triggers include sleep disruption, skipped meals, dehydration, hormonal fluctuations, bright glare, and sudden stress changes. Certain foods such as aged cheeses, red wine, or artificial sweeteners trigger attacks in sensitive individuals. Keeping a headache diary helps separate coincidental patterns from genuine triggers."),
        ("How to prevent Migraine headaches?", "prevention", "Migraine",
         "Preventing migraine episodes involves maintaining consistent sleep and meal schedules, staying well hydrated, and exercising moderately several times per week. Limiting excess caffeine and avoiding frequent overuse of acute pain relievers helps prevent medication-overuse headaches. Stress management techniques such as biofeedback and relaxation training reduce attack frequency. For frequent migraines, daily preventive medication prescribed by a neurologist provides sustained relief."),
        ("How is Migraine diagnosed?", "exams and tests", "Migraine",
         "Migraine is diagnosed clinically based on headache characteristics, frequency, associated nausea or light sensitivity, and a normal neurological examination. No single blood test confirms migraine, so a detailed symptom diary is the most valuable diagnostic tool. Physicians order brain MRI or CT imaging only when red-flag features appear, such as sudden thunderclap onset, fever, weakness, or new headaches after age 50. Imaging primarily rules out secondary structural causes of headache."),

        # --- PNEUMONIA ---
        ("What is Pneumonia?", "information", "Pneumonia",
         "Pneumonia is an acute infection of the lung parenchyma in which the microscopic air sacs, or alveoli, become inflamed and filled with fluid or pus. This fluid accumulation impairs oxygen transfer into the bloodstream and makes breathing labored. Pneumonia can affect one lobe or both lungs and ranges from mild walking pneumonia to life-threatening respiratory failure. Infants, older adults, and immunocompromised individuals carry the highest risk of severe illness."),
        ("What are the symptoms of Pneumonia?", "symptoms", "Pneumonia",
         "Typical symptoms of pneumonia include a productive cough with yellow, green, or rust-colored mucus, fever, shaking chills, shortness of breath, and sharp chest pain that worsens with deep breaths. Fatigue, rapid heartbeat, and loss of appetite frequently accompany the infection. Older adults may present with confusion or low body temperature without a prominent fever. Bluish lips or severe breathing distress require immediate emergency medical evaluation."),
        ("What are the treatments for Pneumonia?", "treatment", "Pneumonia",
         "Treatment for pneumonia depends on the causative organism and clinical severity. Bacterial pneumonia is treated with targeted oral or intravenous antibiotics, and patients must complete the full prescribed course even after fever resolves. Viral pneumonia is managed with rest, fluids, fever reducers, and antiviral medications when caused by influenza. Hospitalization with supplemental oxygen and intravenous fluids is necessary for severe cases or low blood oxygen levels."),
        ("What causes Pneumonia?", "causes", "Pneumonia",
         "Pneumonia can be caused by bacteria such as Streptococcus pneumoniae, respiratory viruses including influenza and respiratory syncytial virus, or fungi in immunocompromised hosts. Aspiration pneumonia occurs when food, liquid, or stomach acid is accidentally inhaled into the lungs. Smoking, chronic lung disease, and recent viral upper respiratory infections weaken airway defenses and invite secondary bacterial invasion. Hospital-acquired strains often differ from community-acquired organisms."),
        ("How to prevent Pneumonia?", "prevention", "Pneumonia",
         "Vaccination is the most effective way to prevent pneumonia, including pneumococcal vaccines for young children, older adults, and high-risk patients, as well as annual flu shots. Frequent handwashing, avoiding cigarette smoke, and managing chronic illnesses like diabetes and asthma strengthen respiratory immunity. Good oral hygiene also lowers aspiration pneumonia risk in elderly patients. Seeking prompt care for persistent respiratory infections helps prevent complications."),
        ("How is Pneumonia diagnosed?", "exams and tests", "Pneumonia",
         "A chest X-ray is the standard diagnostic test used to confirm pneumonia and show the location and extent of lung infiltration. During the physical exam, clinicians listen for crackling sounds or diminished breath sounds using a stethoscope and check blood oxygen saturation with pulse oximetry. Blood tests measure white blood cell counts, and sputum or blood cultures help identify the specific bacterial pathogen in hospitalized patients. CT scans are reserved for unclear or complicated cases."),

        # --- HYPOTHYROIDISM ---
        ("What is Hypothyroidism?", "information", "Hypothyroidism",
         "Hypothyroidism is an endocrine disorder in which the thyroid gland produces insufficient thyroid hormone to sustain the body's normal metabolic rate. Because thyroid hormones regulate heart rate, body temperature, energy metabolism, and brain function, deficiency affects multiple organ systems. It is significantly more common in women and older adults. Daily hormone replacement restores normal metabolism and resolves symptoms reliably."),
        ("What are the symptoms of Hypothyroidism?", "symptoms", "Hypothyroidism",
         "Symptoms of hypothyroidism typically develop gradually and include persistent fatigue, cold intolerance, unexplained weight gain, dry skin, brittle hair, and constipation. Patients may also notice muscle aches, slowed heart rate, hoarse voice, puffy face, depressed mood, and heavy menstrual periods. Because these signs overlap with normal aging and stress, laboratory testing is essential to confirm the condition. Untreated severe deficiency can impair memory and cholesterol balance."),
        ("What are the treatments for Hypothyroidism?", "treatment", "Hypothyroidism",
         "The standard treatment for hypothyroidism is daily oral levothyroxine, a synthetic version of the natural thyroid hormone T4. Clinicians begin with an individualized dose and recheck blood TSH levels after 6 to 8 weeks to fine-tune the dosage. Levothyroxine is best absorbed on an empty stomach separated from calcium, iron supplements, and antacids by several hours. Most patients require lifelong monitoring once a stable therapeutic dose is reached."),
        ("What causes Hypothyroidism?", "causes", "Hypothyroidism",
         "The most common cause of hypothyroidism worldwide in iodine-sufficient regions is Hashimoto thyroiditis, an autoimmune condition in which antibodies gradually damage thyroid tissue. Other causes include previous thyroid surgery, radioactive iodine therapy, neck radiation, and certain medications such as lithium or amiodarone. Worldwide, severe dietary iodine deficiency remains an important preventable cause. Rarely, pituitary gland disorders reduce thyroid-stimulating hormone production."),
        ("How to prevent Hypothyroidism?", "prevention", "Hypothyroidism",
         "Autoimmune hypothyroidism such as Hashimoto disease cannot currently be prevented, but ensuring adequate dietary iodine prevents iodine-deficiency hypothyroidism. Patients receiving neck radiation, thyroid surgery, or medications like amiodarone should undergo scheduled thyroid function screening to catch deficiency early. Prompt treatment prevents progression to severe complications such as myxedema coma or elevated LDL cholesterol. Balanced nutrition without excessive kelp or iodine megadoses protects thyroid stability."),
        ("How is Hypothyroidism diagnosed?", "exams and tests", "Hypothyroidism",
         "Hypothyroidism is diagnosed through simple blood tests measuring Thyroid-Stimulating Hormone (TSH) and Free Thyroxine (Free T4). An elevated TSH combined with a low Free T4 confirms primary hypothyroidism because the pituitary signals harder to stimulate an underactive gland. Testing for thyroid peroxidase (TPO) antibodies identifies autoimmune Hashimoto thyroiditis. Routine imaging is usually unnecessary unless a thyroid nodule or goiter is palpated."),

        # --- ANEMIA (IRON DEFICIENCY) ---
        ("What is Iron-Deficiency Anemia?", "information", "Iron-Deficiency Anemia",
         "Iron-deficiency anemia is a common hematologic condition in which the body lacks sufficient iron to produce hemoglobin, the oxygen-carrying protein inside red blood cells. Without adequate hemoglobin, tissues and muscles receive less oxygen than they require for normal cellular activity. It is the most prevalent nutritional deficiency anemia worldwide, particularly among menstruating women, pregnant individuals, and growing children. Identifying and correcting the underlying source of iron loss is critical."),
        ("What are the symptoms of Iron-Deficiency Anemia?", "symptoms", "Iron-Deficiency Anemia",
         "Common symptoms of iron-deficiency anemia include fatigue, weakness, pale skin or pale inner eyelids, shortness of breath on exertion, dizziness, and cold hands and feet. Some patients experience headaches, brittle spoon-shaped nails, sore tongue, or unusual cravings for ice or non-food items known as pica. Mild anemia may produce no obvious symptoms initially and appear only on routine lab work. Progressive deficiency can cause rapid heartbeat during light activity."),
        ("What are the treatments for Iron-Deficiency Anemia?", "treatment", "Iron-Deficiency Anemia",
         "Treatment involves replenishing iron stores with oral iron supplements such as ferrous sulfate alongside addressing the underlying cause of iron loss. Taking iron with vitamin C enhances intestinal absorption, whereas tea, coffee, and calcium can reduce uptake. Intravenous iron therapy is reserved for patients with malabsorption, intolerance to oral tablets, or severe ongoing blood loss. Hemoglobin typically rises within several weeks, though supplementation continues for months to restore ferritin reserves."),
        ("What causes Iron-Deficiency Anemia?", "causes", "Iron-Deficiency Anemia",
         "Iron-deficiency anemia results from chronic blood loss, insufficient dietary iron intake, increased physiologic demand during pregnancy, or impaired gut absorption. Heavy menstrual bleeding is a frequent cause in reproductive-age women, while silent gastrointestinal bleeding from ulcers, polyps, or colon lesions must be evaluated in men and postmenopausal adults. Celiac disease and bariatric surgery also impair iron absorption in the duodenum. Determining the root cause prevents recurrence."),
        ("How to prevent Iron-Deficiency Anemia?", "prevention", "Iron-Deficiency Anemia",
         "You can lower the risk of iron-deficiency anemia by consuming iron-rich foods including lean red meat, poultry, fish, lentils, beans, spinach, and iron-fortified cereals. Pairing plant-based iron sources with vitamin C-rich citrus fruits or bell peppers improves absorption. Pregnant individuals should take prenatal vitamins containing iron as directed by their clinician. Evaluating heavy menstrual bleeding or chronic digestive symptoms early prevents progressive iron depletion."),
        ("How is Iron-Deficiency Anemia diagnosed?", "exams and tests", "Iron-Deficiency Anemia",
         "Diagnosis begins with a Complete Blood Count (CBC), which reveals low hemoglobin, low hematocrit, and small pale red blood cells (low MCV). Serum ferritin is the most specific blood test for depleted body iron stores, complemented by serum iron, total iron-binding capacity (TIBC), and transferrin saturation. In adults without obvious menstrual blood loss, physicians often recommend stool occult blood testing or endoscopy to locate gastrointestinal bleeding. Follow-up blood counts verify response to therapy."),

        # --- GERD ---
        ("What is Gastroesophageal Reflux Disease (GERD)?", "information", "GERD",
         "Gastroesophageal reflux disease (GERD) is a chronic digestive condition in which stomach acid repeatedly flows backward into the esophagus, irritating its protective lining. Reflux occurs when the lower esophageal sphincter relaxes inappropriately or weakens over time. While occasional heartburn is common, persistent twice-weekly reflux or esophageal tissue injury defines GERD. Long-standing untreated GERD can lead to esophagitis, strictures, or Barrett esophagus."),
        ("What are the symptoms of GERD?", "symptoms", "GERD",
         "The hallmark symptoms of GERD are heartburn—a burning sensation behind the breastbone after eating—and acid regurgitation into the throat or mouth. Symptoms frequently worsen when lying flat, bending over, or eating large fatty meals late at night. Extra-esophageal symptoms may include chronic dry cough, hoarseness, sore throat, or a sensation of a lump in the throat. Difficulty swallowing, unintended weight loss, or chest pain require prompt medical evaluation."),
        ("What are the treatments for GERD?", "treatment", "GERD",
         "GERD treatment combines lifestyle modifications with acid-suppressing medications such as antacids, H2-receptor blockers, and proton pump inhibitors (PPIs). Elevating the head of the bed, avoiding meals within three hours of sleep, and reducing excess abdominal weight decrease nocturnal reflux. PPIs provide the strongest acid suppression and promote healing of erosive esophagitis when taken before breakfast. Surgical fundoplication is considered for severe refractory reflux."),
        ("What causes GERD?", "causes", "GERD",
         "GERD is primarily caused by dysfunction of the lower esophageal sphincter, which normally acts as a one-way valve between the esophagus and stomach. Hiatal hernia, obesity, pregnancy, smoking, and delayed stomach emptying increase upward abdominal pressure and promote reflux. Dietary triggers such as fatty foods, chocolate, peppermint, caffeine, alcohol, and spicy dishes can relax the sphincter further. Certain medications like NSAIDs and calcium channel blockers may also aggravate reflux."),
        ("How to prevent GERD symptoms?", "prevention", "GERD",
         "Preventing GERD flares includes eating smaller, more frequent meals, remaining upright for at least two to three hours after eating, and avoiding tight waistbands. Maintaining a healthy body weight and quitting smoking significantly reduce reflux frequency. Identifying and limiting personal food triggers like carbonated drinks, fried dishes, and late-night snacks helps protect the esophageal lining. Raising the bed head by 6 inches uses gravity to keep acid in the stomach overnight."),
        ("How is GERD diagnosed?", "exams and tests", "GERD",
         "Uncomplicated GERD is frequently diagnosed clinically based on typical heartburn symptoms and improvement during a short trial of acid-suppressing medication. Upper gastrointestinal endoscopy (EGD) is performed when alarm symptoms exist or reflux persists, allowing direct visualization and biopsy of the esophagus. Ambulatory 24-hour esophageal pH monitoring measures exact acid exposure over a full day. Esophageal manometry evaluates swallowing muscle motility before considering surgery."),

        # --- RHEUMATOID ARTHRITIS ---
        ("What is Rheumatoid Arthritis?", "information", "Rheumatoid Arthritis",
         "Rheumatoid arthritis is a chronic systemic autoimmune disease in which the immune system mistakenly attacks the synovial lining of joints, causing painful swelling and progressive cartilage erosion. Unlike osteoarthritis, which results from mechanical wear and tear, rheumatoid arthritis typically affects joints symmetrically on both sides of the body. Beyond the joints, chronic inflammation can involve the lungs, eyes, blood vessels, and heart. Early disease-modifying therapy prevents permanent joint deformity."),
        ("What are the symptoms of Rheumatoid Arthritis?", "symptoms", "Rheumatoid Arthritis",
         "Key symptoms of rheumatoid arthritis include tender, warm, swollen joints—especially in the fingers, wrists, and feet—accompanied by morning joint stiffness lasting longer than 30 to 60 minutes. Patients also frequently experience systemic fatigue, low-grade fever, and reduced grip strength. Symptoms commonly flare and remit over time and affect corresponding joints symmetrically. Firm painless bumps called rheumatoid nodules may develop beneath the skin near elbows."),
        ("What are the treatments for Rheumatoid Arthritis?", "treatment", "Rheumatoid Arthritis",
         "Early initiation of disease-modifying antirheumatic drugs (DMARDs), particularly methotrexate, is the foundation of rheumatoid arthritis treatment to halt joint damage. Short courses of corticosteroids or NSAIDs relieve acute pain and swelling while slower-acting DMARDs take effect. Biologic agents targeting inflammatory cytokines such as TNF-alpha are added for moderate-to-severe unresponsive disease. Physical therapy, joint-protection exercises, and smoking cessation support long-term mobility."),
        ("What causes Rheumatoid Arthritis?", "causes", "Rheumatoid Arthritis",
         "Rheumatoid arthritis stems from a complex interplay between genetic susceptibility markers such as HLA-DR4 and environmental triggers that provoke immune self-reactivity. Cigarette smoking is the strongest modifiable environmental risk factor, particularly in people carrying susceptible genes. Hormonal factors and certain mucosal infections may also contribute to triggering synovial autoimmunity. Activated immune cells release cytokines that inflame and gradually erode joint tissue."),
        ("How to prevent Rheumatoid Arthritis complications?", "prevention", "Rheumatoid Arthritis",
         "While genetic predisposition cannot be altered, quitting smoking is the single most effective step to reduce the risk of developing rheumatoid arthritis and worsening disease severity. Early rheumatology referral and strict adherence to DMARD therapy prevent irreversible bone erosion and disability. Low-impact exercise such as swimming preserves muscle strength around affected joints. Routine cardiovascular screening is recommended because chronic inflammation raises heart disease risk."),
        ("How is Rheumatoid Arthritis diagnosed?", "exams and tests", "Rheumatoid Arthritis",
         "Diagnosing rheumatoid arthritis combines physical joint examination with blood tests for Rheumatoid Factor (RF), anti-cyclic citrullinated peptide (anti-CCP) antibodies, and inflammatory markers ESR and CRP. Anti-CCP antibodies are highly specific and can appear even early in the disease course. Hand and foot X-rays, musculoskeletal ultrasound, or MRI detect early synovial inflammation and bone erosions. Clinicians integrate symptom duration, joint count, and serology using standardized classification criteria."),

        # --- CHRONIC KIDNEY DISEASE ---
        ("What is Chronic Kidney Disease?", "information", "Chronic Kidney Disease",
         "Chronic kidney disease (CKD) is the gradual, long-term loss of kidney function over months or years, reducing the kidneys' ability to filter metabolic waste and excess fluid from the blood. CKD is categorized into five stages based on estimated glomerular filtration rate (eGFR) and degree of urine albumin leakage. As kidney filtering declines, fluid, electrolytes, and waste products accumulate in the body. Early detection and blood pressure control can dramatically slow progression toward kidney failure."),
        ("What are the symptoms of Chronic Kidney Disease?", "symptoms", "Chronic Kidney Disease",
         "Early-stage chronic kidney disease usually produces no noticeable symptoms, earning it a reputation as a silent condition. As kidney function drops significantly, patients may develop swollen ankles and feet, persistent fatigue, nausea, loss of appetite, foamy urine, itchy skin, and muscle cramps. Shortness of breath can arise from fluid buildup or renal anemia. Relying on lab screening rather than waiting for symptoms is critical for people with diabetes or hypertension."),
        ("What are the treatments for Chronic Kidney Disease?", "treatment", "Chronic Kidney Disease",
         "Treatment for chronic kidney disease focuses on slowing progression by tightly controlling blood pressure and blood sugar, typically using ACE inhibitors, ARBs, and SGLT2 inhibitors to protect kidney filters. Dietary adjustments often limit sodium and, in advanced stages, potassium and phosphorus intake. Clinicians also treat complications such as anemia, bone mineral imbalance, and metabolic acidosis. In end-stage kidney failure, dialysis or kidney transplantation replaces lost filtration."),
        ("What causes Chronic Kidney Disease?", "causes", "Chronic Kidney Disease",
         "Diabetes and high blood pressure are the two leading causes of chronic kidney disease, together accounting for roughly two-thirds of all cases. Other causes include glomerulonephritis, inherited polycystic kidney disease, recurrent kidney infections, and prolonged urinary tract obstruction. Chronic heavy use of NSAID painkillers can also injure kidney blood flow and tubules over time. Identifying the primary cause allows targeted renoprotective therapy."),
        ("How to prevent Chronic Kidney Disease?", "prevention", "Chronic Kidney Disease",
         "Preventing chronic kidney disease centers on keeping blood pressure and blood glucose within target ranges, maintaining a healthy weight, and avoiding tobacco. Limiting over-the-counter NSAID pain relievers and staying adequately hydrated protect delicate kidney nephrons. Reducing excess dietary salt lowers glomerular pressure and proteinuria. Annual urine albumin and blood creatinine checks are recommended for anyone with diabetes, hypertension, or a family history of kidney disease."),
        ("How is Chronic Kidney Disease diagnosed?", "exams and tests", "Chronic Kidney Disease",
         "Chronic kidney disease is diagnosed using two simple tests: a blood test for serum creatinine to calculate the estimated Glomerular Filtration Rate (eGFR) and a urine albumin-to-creatinine ratio (uACR) test. Persistent eGFR below 60 mL/min/1.73m2 or elevated urine albumin lasting three months or longer confirms CKD. Kidney ultrasound imaging checks kidney size and rules out urinary blockage. A kidney biopsy is occasionally needed when the underlying glomerular cause is uncertain."),
    ]

    rows = []
    for idx, (q, qtype, focus, ans) in enumerate(raw_items):
        rows.append(
            {
                "qa_id": idx,
                "question": q,
                "answer": ans,
                "question_type": qtype,
                "focus": focus,
                "source": "NIH MedQuAD (Built-in Fallback Sample)",
                "norm_question": _normalize_for_dedup(q),
            }
        )
    return pd.DataFrame(rows)
