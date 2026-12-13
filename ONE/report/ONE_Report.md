# Medical Question-Answering Bot: Classical Information Retrieval, Word Embeddings, and Intent Triage on NIH MedQuAD

**Pharos University in Alexandria**  
Faculty of Computer Science & Artificial Intelligence — Artificial Intelligence Department  
**Course:** Natural Language Processing (`AI 407`) — Fall 2026  
**Instructor:** Dr. Rana Abdelghani  
**Teaching Assistants:** Eng. Esraa Habiba, Eng. Filopater Hany  
**Team Name:** `ONE`  
**Team Members:** Omar Samy (`202301669`) · Mohamed Ibrahim (`202301880`) · Yousef Omar (`202301858`)

---

## 1. Abstract

Accessing trustworthy, concise medical information is difficult for patients who express clinical concerns in everyday phrasing rather than formal medical terminology. While neural generative models risk clinical hallucinations and require heavy GPU infrastructure, classical Natural Language Processing (NLP) enables fast, deterministic, auditable, and strictly grounded retrieval over authoritative medical corpora. This technical report presents the design, implementation, and empirical evaluation of **Team ONE's Medical Question-Answering Bot**, built on the official **NIH MedQuAD** XML corpus (**16,407 raw** / **16,357 cleaned** medical Q&A pairs across **15** `question_type` classes, **9** active NIH health portals, and **5,125** unique clinical focus topics) in strict compliance with AI 407 course guidelines: **zero Transformers, zero Attention mechanisms, zero pretrained HuggingFace language models, and zero external LLM/AI APIs** are used anywhere in the system.

Our modular Python pipeline covers all **six** AI 407 NLP topics: (1) **Text Representation (TR)** comparing sparse TF-IDF unigrams/bigrams against dense Mean and TF-IDF-Weighted Word2Vec document vectors; (2) **Word Embeddings (WE)** via corpus-trained Gensim Skip-gram (`sg=1`) Word2Vec (`18,770`-word vocabulary); (3) **Text Classification (TC)** comparing Majority Baseline, Multinomial Naive Bayes, Logistic Regression, and Calibrated Linear SVM under leakage-free 5-fold × 3-seed Stratified Cross-Validation; (4) **Similarity Measures (SM)** powered by our from-scratch NumPy/SciPy `custom_cosine_similarity` alongside custom Jaccard and Euclidean similarity kernels; (5) **Question Answering (QA)** via Hybrid Sparse–Dense retrieval (`α = 0.70`) with optional predicted `question_type` filtering; and (6) **Summarization (SUM — Extension)** via a from-scratch 2-sentence query-aware extractive summarizer (`custom_extractive_summarizer`) combining TF-ISF, query overlap, lead-position bias, and Maximal Marginal Relevance (MMR) Jaccard diversity.

Under strictly leakage-free atomic question-grouped splits (**11,507** Train / **2,441** Validation / **2,409** Test; zero cross-split question overlap), **Linear SVM** achieves the strongest multi-seed 5-fold CV performance (**Macro-F1 = 0.9609 ± 0.0038**, **Accuracy = 0.9793 ± 0.0020**), far surpassing Multinomial Naive Bayes (**Macro-F1 = 0.5114 ± 0.0195**) and the Majority baseline (**Macro-F1 = 0.0280**), and reaching **Macro-F1 = 0.9288** / **Accuracy = 0.9751** on the held-out test set. On paraphrased QA retrieval across the 11,507-pair training knowledge base (`n = 299` reworded queries), **unfiltered Hybrid retrieval (`0.70` TF-IDF + `0.30` TF-IDF-Weighted Word2Vec)** outperforms both Sparse TF-IDF alone and Dense Word2Vec alone (**Hit@1 = 0.6254**, **Hit@5 = 0.9164**, **MRR = 0.7469** vs. TF-IDF `MRR = 0.6923` and Word2Vec `MRR = 0.7107`). Crucially, our systematic ablation and 15-case error audit reveal two high-value empirical insights: (i) removing stopwords collapses the template-driven `considerations` class (*"What to do for X?"*) to `F1 = 0.0000`, whereas retaining stopwords lifts validation Macro-F1 to `0.9993`; and (ii) **hard predicted `question_type` filtering** degrades retrieval on paraphrased queries (`Δ MRR = +0.3610` when removed on test ablation), motivating soft probability re-ranking in production. Finally, our custom extractive summarizer condenses answers averaging **33.8 sentences** into exactly **2.0 coherent clinical sentences** with a mean word compression ratio of **0.3727**.

---

## 2. Introduction and Problem Statement

### 2.1 Clinical Motivation

Patients, caregivers, and medical students routinely turn to online health resources to understand symptoms, compare treatment options, prepare for diagnostic exams, and learn preventive measures. The U.S. National Institutes of Health (NIH) publishes authoritative consumer-health articles across specialized institutes—including Genetics Home Reference (GHR), Genetic and Rare Diseases Information Center (GARD), NIDDK, NINDS, MedlinePlus, CancerGov, NHLBI, and CDC—compiled in the **MedQuAD** benchmark (Ben Abacha & Demner-Fushman, 2019). Yet static health portals suffer from three usability bottlenecks:

1. **Intent Ambiguity & Triage Overhead:** A single condition such as *Type 2 Diabetes* or *Rheumatoid Arthritis* has distinct clinical articles covering overview information, warning symptoms, medications, genetic causes, diagnostic exams, and prognosis. Routing a user's free-text question to the correct clinical intent (`question_type`) is essential for focused triage.
2. **Lexical Paraphrase Gap:** Real patients rarely mirror formal NIH phrasing (for example, asking *"What signs indicate Type 2 Diabetes?"* or *"What OTC meds fix acid reflux?"* rather than *"What are the symptoms of Type 2 Diabetes?"* or *"What are the treatments for GERD?"*). Pure keyword lookup struggles when surface wording shifts.
3. **Information Overload in Multi-Paragraph Answers:** In our cleaned NIH MedQuAD corpus, answers have a **median length of 138 words**, a **mean of 200.4 words**, and a **95th percentile of 517.2 words** (with clinical cancer answers reaching over 1,800 words and 90+ sentences). Presenting a faithful **2-sentence extractive clinical summary** directly above the expandable verbatim NIH reference dramatically improves scanability without risking generative hallucinations.

### 2.2 Formal Problem Definition

Given a curated medical Knowledge Base $\mathcal{K} = \{(q_i, a_i, y_i, f_i, s_i)\}_{i=1}^{N}$ consisting of stored questions $q_i$, authoritative NIH answers $a_i$, canonical intent labels $y_i \in \mathcal{Y}$ ($|\mathcal{Y}| = 15$), clinical focus entities $f_i$, and NIH sources $s_i$, our system processes any incoming user query $q^*$ through three coupled classical NLP stages:

$$\text{User Question } q^* \;\longrightarrow\; \Big(\,\hat{y} \in \mathcal{Y} \text{ with } P(y \mid q^*),\;\; \text{Top-}K\text{ NIH Matches } \{(q_i, a_i, S_i)\},\;\; \text{2-Sentence Extractive Summary } E(a_{\hat{i}}, q^*)\,\Big)$$

Specifically, the pipeline covers all **six** AI 407 course topics (exceeding the minimum four required) using strictly classical methods: **Text Representation (TR)**, **Word Embeddings (WE)**, **Text Classification (TC)**, **Similarity Measures (SM)**, **Question Answering (QA)**, and **Extractive Summarization (SUM — Extension)**, deployed interactively in a 3-tab clinical Streamlit application (`app.py`) with Google Colab public tunnel support (`notebooks/05_demo.ipynb`).

### 2.3 Research Hypotheses

Before running our experiments, Team ONE formulated five falsifiable empirical hypotheses:

- **H1 (Bigram Discrimination):** Adding bigrams `(1,2)` to sparse TF-IDF improves `question_type` Macro-F1 and retrieval MRR over unigrams `(1,1)` alone by capturing multi-word clinical intent stems.
- **H2 (Discriminative vs. Generative Triage):** Discriminative linear classifiers (**Linear SVM** and **Logistic Regression** with balanced class weights) substantially outperform **Multinomial Naive Bayes** in Macro-F1 across the imbalanced 15-class NIH MedQuAD taxonomy.
- **H3 (Sparse–Dense Hybrid Complementarity):** **Hybrid retrieval** ($\alpha \cdot \cos_{\text{TF-IDF}} + (1 - \alpha) \cdot \cos_{\text{TF-IDF-W2V}}$) outperforms both pure Sparse TF-IDF and pure Dense Word2Vec on reworded medical queries by combining exact disease-entity precision with distributional synonym recall.
- **H4 (Predicted Question-Type Filtering):** Applying a hard filter to restrict retrieval candidates to the predicted `question_type` improves `Hit@1` and `MRR` on paraphrased user queries.
- **H5 (Medical Negation Preservation):** Preserving clinical negation tokens (`no`, `not`, `without`, `never`, `cannot`, `absent`) during stopword filtering safeguards clinical polarity without hurting classification Macro-F1 or retrieval MRR.

---

## 3. Dataset and Split Strategy

### 3.1 NIH MedQuAD Corpus & Cleaning Pipeline

Our experiments use the official **NIH MedQuAD XML corpus** (Ben Abacha & Demner-Fushman, 2019; `github.com/abachaa/MedQuAD`, released under the Creative Commons Attribution 4.0 license for research over public-domain U.S. NIH consumer-health portals). Our loader (`src/data_utils.py: load_medquad_from_xml`) recursively parses all XML `<Document>` and `<QAPair>` nodes via Python's standard `xml.etree.ElementTree`, extracting `<Focus>`, `<Question qtype="...">`, `<Answer>`, and NIH institute metadata.

Starting from **16,407 raw Q&A pairs**, our deterministic cleaning function (`clean_medquad_dataframe`) executes four auditable filtering stages:
1. **Missing & Length Filtering:** Removes malformed stubs (`question < 8` characters or `answer < 20` characters), retaining **16,406** pairs.
2. **Exact Normalized `(Question, Answer)` Deduplication:** Lowercases and strips punctuation to eliminate exact portal duplicates, retaining **16,358** pairs.
3. **Canonical Label Harmonization & Tail Filtering:** Normalizes `qtype` spelling variants (`QUESTION_TYPE_ALIASES`) and enforces `min_class_count = 30`, removing 1 ultra-rare outlier row to yield **16,357 cleaned Q&A pairs** spanning **15 `question_type` classes**, **5,125 unique clinical focus entities**, and **9 active NIH portals**: GHR (`5,430`), GARD (`5,389`), NIDDK (`1,144`), NINDS (`1,088`), MPlusHealthTopics (`981`), NIHSeniorHealth (`768`), CancerGov (`729`), NHLBI (`559`), and CDC (`269`).
4. **Built-In Fallback Corpus:** Because raw dataset files are excluded from submission archives per course rules, `src/data_utils.py` also includes a 60-pair NIH-style fallback sample so `app.py` runs safely out-of-the-box if `data/medquad_clean.csv` is absent. All results reported in this paper were computed on the full **16,357-pair NIH MedQuAD corpus**.

### Table 1 — Dataset Summary

| Dataset Attribute | Specification / Exact Observed Value |
|---|---|
| **Dataset Name** | NIH MedQuAD (Medical Question Answering Dataset) |
| **Source & Citation** | U.S. National Institutes of Health via `github.com/abachaa/MedQuAD` (Ben Abacha & Demner-Fushman, *BMC Bioinformatics*, 2019); 9 active NIH portals (GHR, GARD, NIDDK, NINDS, MPlusHealthTopics, NIHSeniorHealth, CancerGov, NHLBI, CDC) |
| **Raw / Cleaned Size** | **16,407** raw XML Q&A pairs → **16,357** cleaned Q&A pairs (`49` exact duplicates, `1` malformed stub, `1` ultra-rare class removed) |
| **Language** | English (clinical & consumer health prose) |
| **Classes & Fields** | **15** `question_type` classes (`information`: 4,520; `symptoms`: 2,747; `treatment`: 2,440; `inheritance`: 1,446; `frequency`: 1,120; `genetic changes`: 1,087; `causes`: 708; `exams and tests`: 650; `research`: 395; `outlook`: 361; `susceptibility`: 324; `considerations`: 228; `prevention`: 208; `stages`: 77; `complications`: 46); fields: `qa_id`, `question`, `answer`, `question_type`, `focus` (5,125 unique), `source`, `norm_question` |
| **Length Statistics** | Question: median **8.0** words (mean **8.2**); Answer: median **138.0** words (mean **200.4**, 95th percentile **517.2** words) |
| **License** | CC BY 4.0 (MedQuAD annotations over public-domain NIH health articles; non-commercial educational/research use) |
| **Split Role (70 / 15 / 15)** | **Train:** `11,507` (70.35%) · **Validation:** `2,441` (14.92%) · **Test:** `2,409` (14.73%) — atomic `norm_question` group-stratified split (`random_state=42`, **0** overlapping questions) |

### 3.2 Leakage-Free Split Strategy

In medical Q&A corpora, near-identical questions differing only in trailing whitespace or punctuation can silently leak across random splits, inflating classification accuracy. To eliminate this risk completely, `create_leakage_free_splits()` groups all records sharing the exact same alphanumeric normalized string (`norm_question`) into atomic units before executing stratified sampling (`70%` Train / `15%` Validation / `15%` Test, fixed `random_state = 42`). Explicit assertions verify `len(train_q & val_q) == 0`, `len(train_q & test_q) == 0`, and `len(val_q & test_q) == 0`. Furthermore, TF-IDF vectorizers and Gensim Word2Vec models are fitted strictly on `train.csv` (and inside each fold during cross-validation), guaranteeing zero vocabulary or distributional leakage into validation or test partitions.

![Figure 1: NIH MedQuAD Question-Type Class Distribution and Answer Word-Length Histogram](../results/eda_distributions.png)
*Figure 1: Exploratory analysis of the cleaned 16,357-pair NIH MedQuAD corpus. Left: Severe class imbalance across `question_type` (from 4,520 `information` pairs down to 46 `complications` pairs), motivating `class_weight="balanced"` and Macro-F1 evaluation. Right: Heavily right-skewed answer lengths (median 138 words, 95th percentile 517.2 words), motivating 2-sentence extractive summarization.*

---

## 4. Text Preprocessing Pipeline

Medical queries present unique linguistic pitfalls compared to general news or product reviews. Standard stopword removal deletes critical polarity cues—turning *"pneumonia **without** fever"* into *"pneumonia fever"*—while naive punctuation stripping splits clinical contractions (`can't`, `don't`) and deletes numbers (`Type 2`, `B12`). Our configurable `TextPreprocessor` (`src/preprocessing.py`) implements a deterministic six-step pipeline:

1. **Unicode Normalization & Artifact Stripping:** Applies NFKC normalization and strips residual HTML tags (`<[^>]+>`) and URLs (`https?://\S+`).
2. **Lowercasing:** Normalizes case (`"Type 2 Diabetes"` → `"type 2 diabetes"`).
3. **Pre-Punctuation Negation Contraction Expansion:** Before any punctuation is removed, regex rules expand English negation contractions (`"can't" → "cannot"`, `"won't" → "will not"`, `"don't" → "do not"`, `"isn't" → "is not"`), preventing silent deletion of negation cues.
4. **Medical-Safe Punctuation & Number Retention:** Retains alphanumeric clinical tokens and intra-word hyphens (`x-ray`, `quick-relief`, `c-reactive`) while keeping numbers (`remove_numbers = False`) so `type 2`, `vitamin b12`, and `d3` stay intact.
5. **Negation-Preserving Stopword Filtering:** Loads NLTK English stopwords and explicitly subtracts our 24-term **`MEDICAL_NEGATIONS`** whitelist (`no`, `not`, `nor`, `neither`, `never`, `none`, `nothing`, `nowhere`, `hardly`, `scarcely`, `barely`, `without`, `cannot`, `lack`, `lacks`, `lacking`, `absent`, `absence`, `negative`, `non`, `unable`, `unlikely`, `avoid`, `prevent`) while retaining clinically salient short acronyms via **`MEDICAL_KEEP_SHORT`** (`ct`, `bp`, `hr`, `iv`, `er`, `ms`, `tb`, `ph`, `rh`, `b1`, `b2`, `b6`, `b12`, `d3`, vitamin letters).
6. **Morphological Normalization:** Compares NLTK WordNet noun+verb lemmatization (`symptoms → symptom`, `treating → treat`) against Porter stemming (`diabetes → diabet`, `hypertension → hypertens`) and raw unnormalized tokens, while shielding `MEDICAL_NEGATIONS` from morphological distortion.

### Exhibit A — Validation Preprocessing Comparison (`results/preprocessing_comparison.csv`)

Evaluating all five preprocessing configurations with Linear SVM (`C = 1.0`, TF-IDF `(1,2)`) on the 2,441-pair validation set uncovered a striking corpus-level finding:

| Preprocessing Configuration | Stopwords Removed? | Negations Preserved? | Normalization | Vocab Size | Val Macro-F1 | Val Weighted-F1 | Val Accuracy |
|---|---:|---:|---|---:|---:|---:|---:|
| `no_stopword_removal` | No | Yes | Lemmatize | 8,383 | **0.9993** | **0.9992** | **0.9992** |
| `minimal_lowercase_only` | No | Yes | None | 8,302 | 0.9988 | 0.9988 | 0.9988 |
| `full_lemma_neg_preserved` (Default) | Yes | Yes | Lemmatize | 7,065 | 0.9448 | 0.9776 | 0.9787 |
| `stopwords_without_negations` | Yes | No | Lemmatize | 7,064 | 0.9448 | 0.9776 | 0.9787 |
| `porter_stemming` | Yes | Yes | Stem | 7,030 | 0.9448 | 0.9776 | 0.9787 |

**Why did `no_stopword_removal` jump by `+0.0545` Macro-F1 over stopword removal?** Inspection of `per_class_metrics.csv` and `error_analysis.csv` immediately solves this puzzle: in NIH MedQuAD, every `considerations` question uses the template **`"What to do for <Disease> ?"`**. Because all four template words (`what`, `to`, `do`, `for`) are standard stopwords, stopword removal strips `"What to do for Crohn's Disease ?"` down to `"crohn disease"`—making it lexically indistinguishable from `"What is (are) Crohn's Disease ?"` (`information`). Keeping our `full_lemma_neg_preserved` pipeline as the default for retrieval prevents high-frequency function words (*"what"*, *"is"*, *"are"*, *"of"*, *"the"*) from dominating cosine similarity on reworded user queries, while this validation discovery reveals an immediate improvement for intent triage: retaining interrogative/template function words specifically for classification while filtering them for retrieval.

---

## 5. Methodology: Representations, Embeddings, and Task Methods

### Table 2 — Topic Coverage Matrix (All 6 AI 407 Course Topics Covered)

| Code | NLP Course Topic | Used | Exact Notebook & Report Section | Classical Method Implemented | Tool / Library |
|---|---|:---:|---|---|---|
| **TR** | Text Representation | **Yes** | `02_representations_and_embeddings.ipynb` · Sec. 5.1 | Sparse TF-IDF `(1,1)` & `(1,2)` (`sublinear_tf=True`) vs. Dense Mean & TF-IDF-Weighted Word2Vec | `scikit-learn` (`TfidfVectorizer`), `numpy`, `scipy.sparse` |
| **WE** | Word Embedding | **Yes** | `02_representations_and_embeddings.ipynb` · Sec. 5.2 | Corpus-trained Skip-gram Word2Vec (`sg=1`, `d=200`, `window=5`, `18,770` vocab), nearest neighbors & SVD 2D PCA | `gensim.models.Word2Vec`, `numpy.linalg.svd` |
| **TC** | Text Classification | **Yes** | `03_models_and_experiments.ipynb` · Sec. 5.3 | Multi-class 15-way `question_type` triage: Majority, Multinomial NB, Logistic Regression, Calibrated Linear SVM | `scikit-learn` (`LinearSVC`, `CalibratedClassifierCV`, `LogisticRegression`, `MultinomialNB`) |
| **SM** | Similarity Measures | **Yes** | `02_representations_and_embeddings.ipynb` · Sec. 5.4 | **From-scratch** vectorized dense/sparse Cosine Similarity (`custom_cosine_similarity`) + Jaccard & Euclidean | Pure `numpy` & `scipy.sparse` (`src/custom_nlp.py`) |
| **QA** | Question Answering | **Yes** | `03_models_and_experiments.ipynb`, `05_demo.ipynb` · Sec. 5.5 | Hybrid Sparse–Dense QA retrieval (`α = 0.70`) + optional predicted `question_type` filtering + custom `Hit@k`/`MRR` | `src/models.py`, `src/custom_nlp.py`, `streamlit` |
| **SUM** | Summarization *(Extension)* | **Yes** | `03_models_and_experiments.ipynb`, `05_demo.ipynb` · Sec. 5.6 | **From-scratch** 2-sentence query-aware extractive clinical summarizer (TF-ISF + Query Overlap + Position + MMR) | Pure Python & `numpy` (`src/custom_nlp.py`) |

### 5.1 Sparse TF-IDF Text Representation (`SparseTfidfRepresentation`)

For each preprocessed question $d$, `SparseTfidfRepresentation` (`src/models.py`) constructs a sparse TF-IDF vector using sublinear term-frequency scaling and smooth inverse document frequency:

$$\text{tfidf}(t, d) = \big(1 + \log \text{tf}(t, d)\big) \cdot \left(\log \frac{1 + N}{1 + \text{df}(t)} + 1\right)$$

On our 11,507 training questions (`min_df = 2`, `max_df = 0.95`, `max_features = 25,000`), TF-IDF `(1,1)` yields **2,816** active unigram features (`99.83%` sparsity), while TF-IDF `(1,2)` yields **7,065** active unigram+bigram features (`99.88%` sparsity). Its fitted `.idf_lookup` dictionary is exported directly to weight dense Word2Vec embeddings.

### 5.2 Corpus-Trained Skip-gram Word2Vec & Document Pooling (`Word2VecEmbedder`)

To capture medical synonymy without any pretrained Transformer or external word vector file, we train **Gensim Skip-gram Word2Vec** (`sg = 1`, `vector_size = 200`, `window = 5`, `min_count = 3`, `epochs = 15`, deterministic `seed = 42`, `workers = 1`) exclusively on the **training questions and training answers** (`train_q_tokens + train_a_tokens`). Including training answers expands clinical co-occurrence context dramatically, producing **16,247** in-vocabulary medical terms on the training split (and **18,770** on the full production index).

Given token sequence $T_d$ and learned word embeddings $\mathbf{e}_w \in \mathbb{R}^d$, we construct dense document embeddings under two classical pooling schemes:

$$\mathbf{v}_{\text{mean}}(d) = \frac{1}{|T_d \cap V|} \sum_{w \in T_d \cap V} \mathbf{e}_w, \qquad \mathbf{v}_{\text{idf}}(d) = \frac{\sum_{w \in T_d \cap V} \text{idf}(w)\,\mathbf{e}_w}{\sum_{w \in T_d \cap V} \text{idf}(w)}$$

Whenever a query contains only out-of-vocabulary (OOV) tokens or is empty ($|T_d \cap V| = 0$), `encode_document()` safely returns the zero vector $\mathbf{0} \in \mathbb{R}^d$. In Tab 2 of `app.py`, `most_similar_terms()` catches OOV lookups cleanly and offers close in-vocabulary spelling suggestions via `difflib.get_close_matches`.

#### Exhibit B — Qualitative Medical Nearest Neighbors Learned Purely From MedQuAD (`results/w2v_nearest_neighbors.csv`)

| Clinical Term | Top-6 Learned Skip-gram Word2Vec Neighbors (Cosine Similarity) |
|---|---|
| `diabetes` | `mellitus` (0.66), `prediabetes` (0.58), `insulin` (0.52), `dm` (0.52), `18008608747` (0.51), `type2` (0.51) |
| `insulin` | `resistance` (0.76), `prediabetes` (0.57), `glucagon` (0.56), `glucose` (0.53), `diabetes` (0.52), `glipizide` (0.51) |
| `asthma` | `quick-relief` (0.60), `atopic` (0.55), `copd` (0.50), `hyperresponsiveness` (0.49), `theophylline` (0.48), `allergic` (0.47) |
| `migraine` | `hemiplegic` (0.74), `aura` (0.58), `fhm` (0.57), `triptans` (0.55), `headache` (0.54), `fhm1` (0.51) |
| `fatigue` | `tiredness` (0.78), `malaise` (0.63), `nervousness` (0.61), `shortness` (0.61), `achiness` (0.59), `stomachache` (0.58) |
| `thyroid` | `underactive` (0.61), `hyperthyroidism` (0.57), `hypothyroidism` (0.56), `butterfly-shaped` (0.55), `gland` (0.53), `thyroxine` (0.53) |

![Figure 2: 2D SVD-PCA Projection of Clinical Concepts Learned by MedQuAD Word2Vec](../results/w2v_semantic_map.png)
*Figure 2: Pure-NumPy 2D SVD-PCA projection of 22 clinical terms from our corpus-trained Word2Vec space. Distinct organ-system and symptom clusters emerge organically (e.g., endocrine/metabolic `diabetes–insulin–glucose–sugar`, thyroid `thyroid–hormone`, respiratory `asthma–airway–lung–cough–pneumonia`, and neurological `migraine–headache–nausea`).*

### 5.3 Classical Intent Triage Classifiers (`QuestionTypeClassifier`)

We compare three classical families in `src/models.py`:
- **Calibrated Linear SVM (`LinearSVC` + `CalibratedClassifierCV`):** Maximizes the $L_2$-regularized hinge-loss margin with `class_weight="balanced"` to protect rare classes (`complications`, `stages`, `prevention`). Wrapping `LinearSVC` inside 3-fold sigmoid `CalibratedClassifierCV` provides calibrated class probability distributions for Tab 1's triage chart while maintaining full linear margin accuracy.
- **Logistic Regression (`LogisticRegression`):** Optimizes $L_2$-regularized multinomial cross-entropy with `class_weight="balanced"` and `max_iter=1000`.
- **Multinomial Naive Bayes (`MultinomialNB`):** Fast generative probabilistic baseline assuming conditional feature independence with additive Laplace smoothing $\alpha$. (Automatically switches to `GaussianNB` if evaluated on signed dense Word2Vec inputs.)

### Table 3 — Method Comparison Across Pipeline Components

| Method / Component | Representation | Classifier or Algorithm | Main Configured Settings |
|---|---|---|---|
| Majority Class Baseline | None (prior only) | Most-frequent class (`information`) | Predicts training majority class for all test queries |
| Random Retrieval Baseline | None | Uniform random permutation | Expected `Hit@k = k / N_KB` (`N_KB = 11,507`) |
| Multinomial Naive Bayes Triage | Sparse TF-IDF `(1,2)` | `MultinomialNB` | `alpha = 0.1` (CV) / `0.5` (best val grid), `max_features = 25,000` |
| Logistic Regression Triage | Sparse TF-IDF `(1,2)` | `LogisticRegression` | `C = 2.0` (CV) / `0.5` (best val grid), `class_weight = "balanced"`, `max_iter = 1000` |
| **Linear SVM Triage (Selected)** | Sparse TF-IDF `(1,2)` | `LinearSVC` + 3-fold sigmoid calibration | `C = 1.0` (prod/CV) / `0.1` (best val grid), `class_weight = "balanced"` |
| Sparse QA Retrieval | Sparse TF-IDF `(1,2)` | `custom_cosine_similarity` + `rank_candidates` | `sublinear_tf = True`, `min_df = 2`, `max_df = 0.95` |
| Dense QA Retrieval | Dense Word2Vec (`d = 200`) | `custom_cosine_similarity` + `rank_candidates` | Skip-gram `sg = 1`, `window = 5`, `epochs = 15`, `mean` vs. `tfidf_weighted` |
| **Hybrid QA Retrieval (Selected)** | Sparse TF-IDF + Dense W2V | Weighted linear score blend (`α = 0.70`) | `S = 0.70 · cos_TFIDF + 0.30 · cos_W2V`, optional type filter toggle |
| **Extractive Summarizer (Extension)** | Local TF-ISF + Query Overlap | `custom_extractive_summarizer` (Greedy MMR) | `num_sentences = 2`, weights `0.55 / 0.30 / 0.15`, `diversity_penalty = 0.35` |

### 5.4 "Write It Yourselves" Similarity & Ranking Core (`src/custom_nlp.py`)

To satisfy the course *"Write It Yourselves"* requirement without delegating to `sklearn.metrics.pairwise.cosine_similarity`, we implemented the full retrieval and metric engine from scratch in pure NumPy and SciPy sparse primitives:

1. **Vectorized Sparse & Dense Cosine Similarity (`custom_cosine_similarity`):**
   $$\cos(\mathbf{u}, \mathbf{v}) = \begin{cases} \dfrac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \,\|\mathbf{v}\|_2} & \text{if } \|\mathbf{u}\|_2 \,\|\mathbf{v}\|_2 > \epsilon \;\;(\epsilon = 10^{-12}) \\ 0.0 & \text{otherwise} \end{cases}$$
   For sparse TF-IDF matrices $A \in \mathbb{R}^{M \times V}$ and $B \in \mathbb{R}^{N \times V}$, row norms are computed manually via `np.sqrt(A.multiply(A).sum(axis=1))` and inner products via `A @ B.T`, keeping peak memory $O(M \times N)$ instead of materializing huge dense $N \times V$ matrices. Zero-norm vectors (empty queries or all-OOV Word2Vec inputs) return exact `0.0` with zero `NaN`s and zero divide-by-zero warnings, clipped cleanly to $[-1.0, 1.0]$. We also implemented `custom_jaccard_similarity` ($|A \cap B|/|A \cup B|$) and `custom_euclidean_similarity` ($1/(1 + \|\mathbf{u}-\mathbf{v}\|_2)$) for multi-metric comparison in Notebook `02`.
2. **Custom Retrieval Ranking & Metrics (`rank_candidates`, `hit_at_k`, `mrr_score`):** Deterministic descending `mergesort` ranking over full or type-filtered index pools, paired with exact `Hit@k` and Mean Reciprocal Rank:
   $$\text{Hit@}k = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \mathbb{I}\!\left(\text{Rel}(q) \cap \hat{R}_{1:k}(q) \neq \emptyset\right), \qquad \text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$$

### 5.5 Hybrid QA Retrieval & Optional Question-Type Filtering (`MedicalQARetriever`)

For any user query $q^*$, `MedicalQARetriever.retrieve()` computes both sparse TF-IDF cosine similarity $s_{\text{tfidf}}(q^*, q_i)$ and dense TF-IDF-weighted Word2Vec cosine similarity $s_{\text{w2v}}(q^*, q_i)$ against every indexed knowledge-base question $q_i$, forming the hybrid relevance score:

$$S_{\text{hybrid}}(q^*, q_i) = \alpha \cdot s_{\text{tfidf}}(q^*, q_i) + (1 - \alpha) \cdot s_{\text{w2v}}(q^*, q_i), \qquad \alpha = 0.70$$

When optional `question_type` filtering is enabled, candidate ranking is constrained to $\mathcal{I}_{\hat{y}} = \{i : y_i = \hat{y}\}$ (with automatic fallback backfill if $|\mathcal{I}_{\hat{y}}| < K$). Batch evaluation (`batch_retrieve_ids`) processes queries in chunks of 256 to maintain low memory usage on large NIH corpora.

### 5.6 From-Scratch 2-Sentence Extractive Summarizer (`custom_extractive_summarizer`)

To condense lengthy NIH answers (up to 183 sentences in our test sample) into an instant 2-sentence clinical takeaway without generative hallucinations, `custom_extractive_summarizer` executes four deterministic steps:
1. **Abbreviation-Safe Sentence Segmentation (`split_sentences`):** Protects 25 clinical/English abbreviations (`Dr.`, `Mr.`, `e.g.`, `i.e.`, `U.S.`, `approx.`, `mg.`, `ml.`, `kg.`) so clinical dosages and citations never trigger false sentence breaks.
2. **Composite Sentence Scoring (`score_sentences`):** Computes local Term Frequency–Inverse Sentence Frequency ($\text{isf}(t) = \log\frac{1+N_s}{1+\text{sf}(t)} + 1$) with sublinear length normalization ($|T_s|^{0.65}$) and fragment damping (`×0.55` for `< 4` tokens), combined with query-term lexical overlap and a clinical lead-position prior:
   $$\text{Score}(s_j \mid q^*) = 0.55\,\widehat{\text{TF-ISF}}(s_j) + 0.30\,\frac{|T_{s_j} \cap T_{q^*}|}{\max(|T_{q^*}|, 1)} + 0.15\,\frac{1}{1 + 0.18\,j}$$
3. **Greedy MMR Diversity Selection:** Iteratively selects $K = 2$ sentences maximizing $\text{Score}(s_j \mid q^*) - 0.35 \cdot \max_{s_m \in \mathcal{S}} \text{Jaccard}(T_{s_j}, T_{s_m})$ so the second sentence introduces complementary facts rather than repeating the first.
4. **Chronological Restoration:** Reorders selected sentences by their original document index for natural clinical readability.

---

## 6. Baselines

Establishing transparent, non-trivial baselines ensures that gains from classical feature engineering and hybrid retrieval are rigorously quantified:

1. **Majority Class Baseline (Classification):** Always predicts the most frequent training class (`information`, 3,219 of 11,507 training examples). On the 2,409-pair held-out test set, it achieves **Accuracy = 0.2661** (641/2,409) and **Macro-F1 = 0.0280** across the 15 classes—highlighting why Accuracy alone is misleading on imbalanced multi-class medical data and why **Macro-F1** is our primary triage metric.
2. **Random Retrieval Baseline (QA):** Uniformly samples stored Q&A pairs from the 11,507-entry training knowledge base without text matching, yielding an expected **Hit@1 = 0.000087** (`1 / 11,507`) and **Hit@5 = 0.000435** (`5 / 11,507`).
3. **Generative Classifier Baseline:** Multinomial Naive Bayes (`alpha = 0.1`) on TF-IDF `(1,2)` features provides a classic probabilistic text-classification baseline against discriminative linear margins.
4. **Single-Representation Retrieval Baselines:** Pure **Sparse TF-IDF Cosine** (`α = 1.0`) and pure **Dense TF-IDF-Weighted Word2Vec Cosine** (`α = 0.0`) serve as strong individual-view baselines against which Hybrid retrieval (`α = 0.70`) is evaluated.

---

## 7. Experimental Setup and Hyperparameters

### 7.1 Reproducibility & Evaluation Protocol

All experiments were executed reproducibly via `notebooks/03_models_and_experiments.ipynb` and `src/experiments.py` on the cleaned 16,357-pair NIH MedQuAD corpus:
- **Deterministic Random Seeds:** `seed = 42` for dataset splitting, Word2Vec training (`workers = 1`), and reworded benchmark sampling; three seeds `(42, 102, 202)` across **5-fold Stratified Cross-Validation (15 total runs)** on `train + val` (`13,948` pairs) for `mean ± std` classifier reporting.
- **Strict In-Fold Fitting:** Inside `run_cv_classifier_benchmark()`, a fresh TF-IDF vectorizer is fitted inside each training fold only—eliminating fold-to-fold IDF leakage.
- **Validation-Only Hyperparameter Tuning:** All grid sweeps (`tfidf_grid.csv`, `classifier_grid.csv`, `word2vec_grid.csv`) were evaluated strictly on the 2,441-pair validation split (`val.csv`) before touching the 2,409-pair held-out test split (`test.csv`).
- **Controlled Reworded QA Retrieval Evaluation:** To measure retrieval beyond verbatim string copying without using any external LLM paraphraser, `build_reworded_retrieval_benchmark()` applies deterministic clinical frame and synonym rewriting (`"What are the symptoms of X?" → "What signs indicate X?"`, `"What are the treatments for X?" → "How is it managed and treated for X?"`, `"What causes X?" → "What triggers and leads to X?"`) across stratified queries (`n = 299` against the 11,507-entry train KB; `n = 250` on the 2,409-entry test KB for ablation).

### Table 4 — Hyperparameters Tuned & Final Choice

| Component | Parameter | Grid Explored (Validation) | Best Observed on Val Grid | Final Choice in Pipeline & Rationale |
|---|---|---|---|---|
| **Sparse TF-IDF** | `ngram_range` | `(1,1)`, `(1,2)`, `(1,3)` | `(1,1)` (`Macro-F1 = 0.9488`, vocab `2,816`) | **`(1, 2)`** (`Macro-F1 = 0.9448`, vocab `7,065`) — preserves clinical two-word phrases (`blood pressure`, `side effects`) for retrieval & live QA |
| **Sparse TF-IDF** | `max_features` | `10,000`, `25,000`, `50,000` | Identical (`actual_vocab = 7,065 < 10k`) | **`25,000`** — headroom for full 16k–47k corpora without pruning rare disease names |
| **Sparse TF-IDF** | `sublinear_tf`, `min_df`, `max_df` | Fixed classical IR defaults | `True`, `2`, `0.95` | **`sublinear_tf=True, min_df=2, max_df=0.95`** — dampens repeated tokens and removes singleton typos |
| **Word2Vec** | `sg` (architecture) | Skip-gram (`1`) | `sg = 1` | **`sg = 1` (Skip-gram)** — superior embeddings for low-frequency clinical terms |
| **Word2Vec** | `vector_size` | `100`, `200`, `300` | `300` (`MRR = 0.8460`) | **`200`** (`MRR = 0.8320` at `win=8`, `0.8108` at `win=5`) — best accuracy-to-RAM/latency balance for Streamlit & Colab |
| **Word2Vec** | `window` | `3`, `5`, `8` | `8` (`Hit@1 = 0.780 / 0.755`) | **`5`** (default) — captures local clinical phrase neighborhoods cleanly; `window=8` noted as top future tuning upgrade |
| **Word2Vec** | `min_count`, `epochs` | `min_count = 3`, `epochs = 15` | Vocab `16,247` (train) / `18,770` (full) | **`min_count = 3`, `epochs = 15`** — filters OCR/typo noise while retaining rare syndromes |
| **Linear SVM** | `C` | `0.1, 0.5, 1.0, 2.0, 5.0` | `C = 0.1` (`Val Macro-F1 = 0.9514`) | **`C = 1.0`** (`CV Macro-F1 = 0.9609 ± 0.0038`, `class_weight="balanced"`, 3-fold sigmoid calibration) |
| **Logistic Reg.** | `C` | `0.1, 0.5, 1.0, 2.0, 5.0` | `C = 0.5` (`Val Macro-F1 = 0.9533`) | **`C = 2.0`** (`CV Macro-F1 = 0.9553 ± 0.0044`, `class_weight="balanced"`) |
| **Multinomial NB** | `alpha` | `0.05, 0.1, 0.5, 1.0, 2.0` | `alpha = 0.5` (`Val Macro-F1 = 0.4188`) | **`alpha = 0.1`** (`CV Macro-F1 = 0.5114 ± 0.0195`) — stronger minority recall than heavy smoothing |
| **Hybrid QA** | Blend weight `α` | `0.0` (W2V), `0.70` (Hybrid), `1.0` (TF-IDF) | `α = 0.70` (`MRR = 0.7469` unfiltered) | **`α = 0.70`** (adjustable live from `0.0–1.0` in Streamlit Tab 1) |

---

## 8. Results

### 8.1 Main Classification & Retrieval Results

Table 5 consolidates all primary and secondary metrics observed directly from `results/cv_classifier_results.csv`, `results/retrieval_benchmark.csv`, and our held-out test evaluations.

### Table 5 — Main Results Across Classification (`5-Fold × 3-Seed CV`) and QA Retrieval (`n = 299` Reworded Queries, `N_KB = 11,507`)

| Task | Method / System | Primary Metric | Secondary Metrics |
|---|---|---|---|
| **TC (Baseline)** | Majority Class (`information`, Test `n=2,409`) | **Macro-F1:** `0.0280` | **Accuracy:** `0.2661` |
| **TC (5×3 CV)** | Multinomial Naive Bayes (`alpha = 0.1`, TF-IDF 1–2) | **Macro-F1:** `0.5114 ± 0.0195` | **Weighted-F1:** `0.5839 ± 0.0105` · **Accuracy:** `0.5901 ± 0.0099` |
| **TC (5×3 CV)** | Logistic Regression (`C = 2.0`, balanced, TF-IDF 1–2) | **Macro-F1:** `0.9553 ± 0.0044` | **Weighted-F1:** `0.9777 ± 0.0017` · **Accuracy:** `0.9731 ± 0.0021` |
| **TC (5×3 CV)** | **Linear SVM (`C = 1.0`, balanced, TF-IDF 1–2)** | **Macro-F1:** **`0.9609 ± 0.0038`** | **Weighted-F1:** **`0.9817 ± 0.0017`** · **Accuracy:** **`0.9793 ± 0.0020`** |
| **TC (Held-Out)** | **Calibrated Linear SVM (Test Split `n = 2,409`)** | **Macro-F1:** **`0.9288`** | **Weighted-F1:** `0.9725` · **Accuracy:** `0.9751` |
| **QA (Baseline)** | Random Retrieval (`N_KB = 11,507`) | **MRR:** `~0.0009` | **Hit@1:** `0.0001` · **Hit@5:** `0.0004` |
| **QA (Retrieval)** | TF-IDF + Hard Predicted Type Filter | **MRR:** `0.5219` | **Hit@1:** `0.4816` · **Hit@5:** `0.5686` |
| **QA (Retrieval)** | Hybrid + Hard Predicted Type Filter | **MRR:** `0.5373` | **Hit@1:** `0.4950` · **Hit@5:** `0.5853` |
| **QA (Retrieval)** | Sparse TF-IDF `(1,2)` Cosine Only (Unfiltered) | **MRR:** `0.6923` | **Hit@1:** `0.5585` · **Hit@5:** `0.8763` |
| **QA (Retrieval)** | Dense Word2Vec (TF-IDF Weighted, Unfiltered) | **MRR:** `0.7107` | **Hit@1:** `0.6054` · **Hit@5:** `0.8796` |
| **QA (Retrieval)** | **Hybrid (`0.70` TF-IDF + `0.30` W2V, Unfiltered)** | **MRR:** **`0.7469`** | **Hit@1:** **`0.6254`** · **Hit@5:** **`0.9164`** |

### 8.2 Per-Class Held-Out Test Performance & Confusion Matrix

On the 2,409-pair held-out test split, our calibrated Linear SVM achieves near-perfect separation across **14 out of 15** classes (`per_class_metrics.csv`): nine classes reach an exact **F1 = 1.0000** (`symptoms` [408], `inheritance` [218], `genetic changes` [163], `exams and tests` [94], `outlook` [53], `susceptibility` [42], `prevention` [29], `stages` [12], `complications` [6]), four more exceed **0.99 F1** (`treatment`: `0.9987`, `frequency`: `0.9970`, `research`: `0.9912`, `causes`: `0.9911`), and `information` reaches **F1 = 0.9536** (Precision `0.9449`, Recall `0.9626`, Support `641`). The sole failure class is **`considerations`** (`Precision = 0.0000`, `Recall = 0.0000`, `F1 = 0.0000`, Support `34`), whose 34 test instances all map to `information` after stopword removal—dragging overall Macro-F1 from `0.995` down to `0.9288` (see Figure 3 and Section 11).

![Figure 3: Confusion Matrix of Calibrated Linear SVM on Held-Out Test Split (n = 2,409)](../results/confusion_matrix.png)
*Figure 3: 15×15 held-out test confusion matrix (`n = 2,409`). Strong diagonal concentration confirms high triage reliability across 14 classes, while the off-diagonal block at `(true = considerations, pred = information)` visually pinpoints the stopword-induced template collision.*

### 8.3 Extractive Summarization Evaluation (`results/summarization_eval.csv`)

Evaluating `custom_extractive_summarizer` across 25 held-out medical Q&A pairs (spanning 2 to **183** original sentences per answer, mean **33.8 sentences**) confirms strict structural adherence and strong compression:
- **Exact Sentence Count Fidelity:** `2.0 ± 0.0` sentences returned across all 25 test answers (`100%` compliance).
- **Compression Ratio:** Mean **0.3727** (`± 0.2904`), median **0.3450**, compressing long answers (e.g., *Adult Acute Lymphoblastic Leukemia* treatment: **94 sentences / 1,828 words → 2 sentences / 152 words**, ratio `0.083`) into concise 2-sentence clinical key-point summaries while leaving naturally brief 2-sentence answers intact (ratio `1.000`).
- **Clinical Faithfulness:** Because selection is 100% extractive, zero factual hallucinations or altered dosages can occur.

---

## 9. Method Comparison and Hypothesis Verdicts

### 9.1 Comparative Analysis

1. **Why Linear SVM Dominates Multinomial Naive Bayes (`+0.4495` Macro-F1):** On 5-fold × 3-seed CV, Linear SVM (`0.9609 ± 0.0038`) and Logistic Regression (`0.9553 ± 0.0044`) outperform Multinomial NB (`0.5114 ± 0.0195`) by over 44 Macro-F1 points. Naive Bayes multiplies per-token likelihoods under a strong conditional independence assumption and is heavily biased by class priors (`information` is 98× larger than `complications`), causing severe recall collapse on minority classes. Linear SVM optimizes maximum-margin hyperplanes in sparse space with inverse-frequency class weighting, isolating exact clinical intent tokens cleanly.
2. **Sparse TF-IDF vs. Dense Word2Vec vs. Hybrid (`representation_comparison.csv` & `retrieval_benchmark.csv`):**
   - For **classification**, sparse TF-IDF `(1,1)` / `(1,2)` (`0.9488` / `0.9448` Val Macro-F1) beats dense Mean Word2Vec (`0.9315`) and TF-IDF-Weighted Word2Vec (`0.8530`), because linear classifiers directly leverage individual intent tokens without averaging noise from disease names.
   - For **reworded QA retrieval** over the full 11,507-entry KB (`retrieval_benchmark.csv`), Dense Word2Vec (`Hit@1 = 0.6054`, `MRR = 0.7107`) actually surpasses Sparse TF-IDF (`Hit@1 = 0.5585`, `MRR = 0.6923`) because paraphrased queries substitute key intent words (*"warning signs"* for *"symptoms"*), which dense embeddings bridge smoothly. Combining both in **Unfiltered Hybrid (`0.70` TF-IDF + `0.30` W2V)** achieves the best score across every metric (**Hit@1 = 0.6254**, **Hit@5 = 0.9164**, **MRR = 0.7469**)—a **+6.69% Hit@1 / +5.46% MRR** gain over TF-IDF alone and **+2.00% Hit@1 / +3.62% MRR** over Word2Vec alone.
   - *Nuance on Pooling:* On validation (`representation_comparison.csv`, `n = 250`), unweighted Mean Word2Vec (`MRR = 0.8858`) slightly edged out TF-IDF-Weighted Word2Vec (`MRR = 0.8428`) because short MedQuAD questions (~8 words) contain very few filler words after stopword removal, so heavy IDF weighting occasionally over-concentrates on a single rare word. On the test ablation (`ablation_study.csv`), both pooling modes tied (`MRR = 0.5416`).

### 9.2 Explicit Empirical Verdicts for Hypotheses H1–H5

- **H1 (Bigrams `(1,2)` improve Macro-F1 & MRR over `(1,1)`) — REFUTED (on stopword-filtered NIH MedQuAD):** On both validation (`0.9488` vs. `0.9448`) and test ablation (`0.9283` vs. `0.9254` Macro-F1; `+0.0035` MRR when removing bigrams), unigrams slightly outperformed bigrams. Because stopword removal strips functional bigram stems (*"what are"*, *"how to"*), bigrams mainly added 4,249 sparser disease-pair features on short 8-word queries.
- **H2 (Linear SVM & LogReg outperform Multinomial NB on Macro-F1) — STRONGLY CONFIRMED:** Linear SVM (`0.9609 ± 0.0038`) and Logistic Regression (`0.9553 ± 0.0044`) crush Multinomial NB (`0.5114 ± 0.0195`) across all 15 CV runs with tiny variance (`SD ≤ 0.0044`).
- **H3 (Hybrid Sparse + Dense retrieval outperforms either view alone) — CONFIRMED:** Unfiltered Hybrid (`Hit@1 = 0.6254`, `Hit@5 = 0.9164`, `MRR = 0.7469`) beats both TF-IDF alone (`0.5585 / 0.8763 / 0.6923`) and Word2Vec alone (`0.6054 / 0.8796 / 0.7107`), and test ablation confirms drops when removing either Word2Vec (`-0.0257 MRR`) or TF-IDF (`-0.0703 MRR`).
- **H4 (Hard predicted `question_type` filtering improves retrieval on paraphrased queries) — REFUTED:** Contrary to our initial expectation, hard type filtering severely **hurt** retrieval on reworded queries (`-0.2096 MRR` on `retrieval_benchmark.csv`; removing it in `ablation_study.csv` surged performance by **`+0.3160 Hit@1`**, **`+0.4160 Hit@5`**, and **`+0.3610 MRR`** to `0.9026 MRR`!). Paraphrased queries shift away from NIH's rigid training templates, causing hard-filter false rejections. This directly validates switching to **unfiltered Hybrid** or **soft probability boosting**.
- **H5 (Medical negation preservation protects clinical polarity without harming metrics) — CONFIRMED:** Dropping negation preservation caused zero Macro-F1 gain (`0.0000`) while degrading retrieval (`Δ Hit@1 = -0.0040`, `Δ MRR = -0.0020`), proving that retaining `MEDICAL_NEGATIONS` is strictly beneficial.

---

## 10. Ablation Study

To isolate the exact contribution of every pipeline module, `run_ablation_study()` evaluates eight controlled variants on the held-out test set (`n = 250` reworded queries against the `2,409`-pair test KB; TF-IDF and Word2Vec fitted strictly on `train.csv`), changing one component at a time relative to the baseline `Full System` configuration.

### Table 6 — Ablation Study (`results/ablation_study.csv` — Exact Deltas vs. Full System)

| System Variant (Component Removed or Changed) | Macro-F1 | $\Delta$ Macro-F1 | Hit@1 | $\Delta$ Hit@1 | Hit@5 | $\Delta$ Hit@5 | MRR | $\Delta$ MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full System** *(Hybrid + Hard Type Filter + Bigrams + Negation + Lemma + TF-IDF-W2V)* | `0.9254` | `0.0000` | `0.5200` | `0.0000` | `0.5680` | `0.0000` | `0.5416` | `0.0000` |
| **- Remove Predicted Type Filter** *(Unfiltered Hybrid)* | `0.9254` | `0.0000` | **`0.8360`** | **`+0.3160`** | **`0.9840`** | **`+0.4160`** | **`0.9026`** | **`+0.3610`** |
| **- Remove Word2Vec (TF-IDF Only)** | `0.9254` | `0.0000` | `0.4920` | `-0.0280` | `0.5480` | `-0.0200` | `0.5160` | `-0.0257` |
| **- Remove TF-IDF (Word2Vec Only)** | `0.8772` | `-0.0481` | `0.4280` | `-0.0920` | `0.5160` | `-0.0520` | `0.4713` | `-0.0703` |
| **- Replace TF-IDF-W2V with Mean W2V** | `0.9254` | `0.0000` | `0.5200` | `0.0000` | `0.5680` | `0.0000` | `0.5416` | `0.0000` |
| **- Remove Bigrams (Unigrams Only)** | `0.9283` | `+0.0030` | `0.5240` | `+0.0040` | `0.5720` | `+0.0040` | `0.5451` | `+0.0035` |
| **- Drop Medical Negation Preservation** | `0.9254` | `0.0000` | `0.5160` | `-0.0040` | `0.5680` | `0.0000` | `0.5396` | `-0.0020` |
| **- Replace Lemmatization with Stemming** | `0.9242` | `-0.0012` | `0.5200` | `0.0000` | `0.5680` | `0.0000` | `0.5423` | `+0.0007` |

![Figure 4: Ablation Study — Metric Deltas When Removing or Swapping Each Component](../results/ablation_deltas.png)
*Figure 4: Exact `Δ MRR` and `Δ Hit@1` shifts across all 7 ablated variants (`results/ablation_deltas.png`). Removing hard type filtering produces a dramatic positive gain (`+0.3610 MRR`) on paraphrased queries, while removing either TF-IDF (`-0.0703 MRR`) or Word2Vec (`-0.0257 MRR`) causes substantial degradation.*

**Key Engineering Takeaways from Table 6:**
1. **Both Sparse & Dense Branches Are Indispensable:** Dropping TF-IDF inflicts the largest performance penalty (`-0.0481 Macro-F1`, `-0.0920 Hit@1`, `-0.0703 MRR`), and dropping Word2Vec causes the second-largest drop (`-0.0280 Hit@1`, `-0.0257 MRR`), proving true Hybrid synergy.
2. **Hard Type Filtering Is Brittle Under Paraphrase Shift:** Because reworded queries replace NIH's canonical question templates, any misclassification acts as an unrecoverable hard gate (`Hit@5` collapses from `0.9840` to `0.5680`). Disabling hard filtering unlocks **`Hit@1 = 0.8360`, `Hit@5 = 0.9840`, `MRR = 0.9026`**!
3. **Lemmatization & Negation Preservation:** WordNet lemmatization slightly beats Porter stemming on Macro-F1 (`+0.0012`) while keeping readable clinical vocabulary, and negation preservation protects retrieval (`+0.0040 Hit@1`, `+0.0020 MRR`).

---

## 11. Error Analysis

Using `notebooks/04_error_analysis.ipynb` (`results/error_analysis.csv`), we audited **15 concrete failure and clinical stress-test cases** across held-out classification errors, reworded QA retrieval errors, and targeted clinical stress probes, grouped into three observed error categories.

### Table 7 — Error Analysis Taxonomy (`results/error_analysis.csv`, `n = 15` Logged Cases)

| Error Type | Count | Concrete Query Example | Predicted / Retrieved vs. Expected | Likely Root Cause & Classical Fix |
|---|---:|---|---|---|
| **Ambiguous / Overlapping Question Type** | **7** | *(a)* `"What to do for Crohn's Disease ?"` *(also Gastritis, Diverticular Disease, Addison's Disease, Urologic Diabetes)*; *(b)* `"Do you have information about Clinical Trials"`; *(c)* `"What is (are) Causes of Diabetes ?"` | *(a)* Pred: `information` vs. Exp: `considerations` (5 cases); *(b)* Pred: `research` vs. Exp: `information`; *(c)* Pred: `causes` vs. Exp: `information` | **Root Cause:** Stopword removal erased all 4 template tokens of `"What to do for X?"`, making `considerations` identical to `information`; lexical cue `"Clinical Trials"` / `"Causes"` overrides outer `"What is (are)"` frame. **Fix:** Retain interrogative/template words for the classifier (keeping stopword removal only for retrieval) and add phrase-level intent features. |
| **Reworded / Synonym Mismatch** | **6** | *(a)* `"How is it managed and treated for granulomatosis with polyangiitis ?"` *(and congenital insensitivity to pain)*; *(b)* `"What OTC meds fix acid reflux burning chest?"`; *(c)* `"Why are my joints stiff every morning and swollen?"` | *(a)* Retrieved `[information]` overview (`score=0.778`) instead of `[treatment]`; *(b)* Retrieved `[information] Chest Pain` (`score=0.560`) instead of `GERD` treatment; *(c)* Retrieved `[information] Prosthetic joint infection` (`score=0.632`) instead of `Rheumatoid Arthritis` symptoms | **Root Cause:** Rare disease tokens dominate cosine similarity over paraphrased intent words (`managed and treated`), while lay expressions (`OTC meds`, `acid reflux`) or symptom-only queries omitting the disease name have low question-to-question overlap. **Fix:** Add UMLS/MeSH lay-to-clinical synonym expansion, index answer bodies via BM25, and increase subword FastText weight. |
| **Negation Sensitivity** | **2** | *(a)* `"Can you have pneumonia without fever or cough?"`; *(b)* `"Why do I have high blood sugar without eating sweets?"` | *(a)* Pred: `information`, Top-1: `[information] Whooping Cough` (`score=0.609`) vs. Exp: `type=symptoms` (`Pneumonia`); *(b)* Pred: `information`, Top-1: `[symptoms] Telfer Sugar Jaeger syndrome` (`score=0.545`) vs. Exp: `type=causes` (`Diabetes`) | **Root Cause:** Although `"without"` is preserved as a unigram, bag-of-words cosine similarity still rewards documents sharing `"cough"`, `"fever"`, or `"sugar"` (even matching rare syndrome surname `"Sugar"`) without syntactic negation scope attachment. **Fix:** Implement classical **NegEx** scope-window tagging (`NEG_fever`, `NEG_cough`, `NEG_sweets`) and clinical entity normalization. |

![Figure 5: Error Analysis Taxonomy Breakdown Across 15 Audited Failure Cases](../results/error_taxonomy.png)
*Figure 5: Distribution of the 15 audited failure and stress-test cases (`results/error_taxonomy.png`): 7 Ambiguous / Overlapping Question Type (46.7%), 6 Reworded / Synonym Mismatch (40.0%), and 2 Negation Sensitivity (13.3%).*

---

## 12. Discussion and Limitations

1. **Template Over-Reliance & Hard Filtering Trade-Off:** NIH MedQuAD questions were semi-automatically generated from NIH web section headings, creating sharp lexical templates (*"What is (are) X?"*, *"What to do for X?"*, *"What are the treatments for X?"*). Consequently, a linear classifier achieves near-perfect `0.9793` CV accuracy on in-distribution NIH templates, yet misclassifies out-of-template reworded queries (`"How is it managed..."` → `information`). Using predicted `question_type` as a **hard filter** therefore severely harms recall on paraphrased user queries (`-0.3610 MRR`), whereas leaving retrieval unfiltered—or applying a mild soft probability boost—preserves **0.9840 Hit@5** and **0.9026 MRR** on the test KB.
2. **Separate Preprocessing Optimalities for Triage vs. Retrieval:** Our preprocessing comparison revealed a subtle dual requirement: **classification** benefits from keeping functional interrogatives (`"what to do for"`, `"how to"`, `"who is at risk"`), achieving `0.9993` Val Macro-F1, whereas **retrieval** requires stopword filtering so common function words do not inflate cosine similarity between unrelated diseases. Decoupling the classifier preprocessor from the retrieval preprocessor is a clean classical architectural improvement.
3. **Bag-of-Words Negation Scope & Symptom-Only Queries:** Preserving negation words prevents catastrophic polarity erasure, but static unigrams cannot bind `"without"` to `"fever"` specifically. Likewise, when patients describe symptoms (*"joints stiff every morning and swollen"*) without naming the disease (*Rheumatoid Arthritis*), question-to-question matching misses clinical descriptions residing inside the **answer** text.
4. **OOV Clinical Acronyms & Rare Variants:** Standard Word2Vec assigns zero vectors to unseen abbreviations (`CKD`, `eGFR`, `HbA1c` if absent from training tokens) or typos, making subword FastText and acronym canonicalization high-leverage classical extensions.

---

## 13. Ethical Considerations

Deploying any automated system in the healthcare domain demands explicit ethical safeguards:

1. **Medical Misinformation & Mis-Triage Risks:** As demonstrated in our Error Analysis, lexical collisions (e.g., matching `"high blood sugar"` to rare *Telfer Sugar Jaeger syndrome* or `"stiff swollen joints"` to *Prosthetic joint infection*) can return clinically irrelevant pages if users mistake a retrieval bot for a diagnostic engine. To mitigate harm, our Streamlit interface (`app.py`) displays a permanent, high-visibility **Clinical & Educational Disclaimer** above every tab stating that the system retrieves educational NIH material only and is **not** a substitute for licensed clinical diagnosis or emergency care.
2. **Dataset & Portal Source Bias:** Our EDA shows that two genetics/rare-disease portals—**GHR (5,430 pairs)** and **GARD (5,389 pairs)**—account for **66.1%** of the cleaned NIH MedQuAD XML corpus, whereas common primary-care portals like CDC (`269`) and NHLBI (`559`) represent a much smaller fraction. Consequently, retrieval without rare-disease prior calibration can occasionally surface rare genetic syndromes ahead of common conditions.
3. **Patient Privacy:** Because every component (TF-IDF, Word2Vec, Linear SVM, custom NumPy cosine similarity, extractive summarizer) executes locally on CPU with **zero external LLM API calls**, sensitive user health queries are never transmitted to third-party commercial AI servers.
4. **Why Zero-Hallucination Extractive Retrieval Is Safer Than Generative LLMs:** Unlike autoregressive LLMs that can fluently fabricate drug interactions, fake citations, or unsafe dosages, our classical system returns verbatim NIH prose and strictly extractive 2-sentence summaries—guaranteeing 100% source provenance and auditability.

---

## 14. Conclusion and Future Work

Team ONE designed, implemented, and rigorously audited a complete, modular, and strictly classical **Medical Question-Answering Bot** over the official **16,357-pair NIH MedQuAD** corpus covering all **six** AI 407 NLP topics without Transformers, Attention, or external LLM APIs. Our key deliverables include: (i) a leakage-free atomic question-grouped data pipeline (`src/data_utils.py`); (ii) a medical negation-preserving preprocessing engine (`src/preprocessing.py`); (iii) three from-scratch core algorithms (`custom_cosine_similarity`, `custom_extractive_summarizer`, `hit_at_k`/`mrr_score` in `src/custom_nlp.py`); (iv) rigorous 5-fold × 3-seed CV benchmarking (**Linear SVM Macro-F1 = 0.9609 ± 0.0038**), Hybrid retrieval evaluation (**Hit@1 = 0.6254**, **Hit@5 = 0.9164**, **MRR = 0.7469** on 11,507 KB; **0.9026 MRR** on 2,409 test KB), an 8-variant ablation study, and a 15-case error analysis; and (v) an interactive 3-tab clinical Streamlit web application (`app.py`) with Google Colab live deployment (`notebooks/05_demo.ipynb`).

### Concrete Classical NLP Future Work
1. **Soft Intent Probability Boosting:** Replace hard `question_type` filtering with soft re-ranking $S_{\text{final}} = S_{\text{hybrid}} + \beta \cdot P(y_i \mid q^*)$ (with $\beta \approx 0.10$) to retain type guidance without discarding misclassified paraphrased or multi-intent queries.
2. **Decoupled Triage vs. Retrieval Preprocessing:** Keep interrogative template words (`what`, `to`, `do`, `for`, `how`, `who`) for `question_type` classification (eliminating the `considerations` 0.00 F1 failure and lifting Macro-F1 toward `0.99+`) while retaining stopword removal for QA retrieval.
3. **NegEx Scope Windowing:** Apply Chapman et al.'s (2001) classical NegEx rules to prefix negated clinical terms within a 3-token window (`without fever or cough → NEG_fever NEG_cough`).
4. **Corpus-Trained FastText & UMLS/MeSH Synonym Expansion:** Replace Word2Vec with character n-gram **Gensim FastText** plus a curated medical acronym/lay-synonym map (`GERD ↔ acid reflux`, `HbA1c ↔ hemoglobin a1c`, `CKD ↔ chronic kidney disease`).
5. **Multi-Field Okapi BM25 Indexing:** Index both stored **questions** and **answer bodies** (weighted `0.75 Q + 0.25 A`) so symptom-only queries without explicit disease names retrieve the right condition accurately.

---

## 15. References

1. Ben Abacha, A., & Demner-Fushman, D. (2019). A question-entailment approach to question answering. *BMC Bioinformatics*, 20(1), 511. https://doi.org/10.1186/s12859-019-3119-4
2. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python: Analyzing Text with the Natural Language Toolkit*. O'Reilly Media.
3. Carbonell, J., & Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. In *Proceedings of the 21st Annual International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 335–336).
4. Chapman, W. W., Bridewell, W., Hanbury, P., Cooper, G. F., & Buchanan, B. G. (2001). A simple algorithm for identifying negated findings and diseases in discharge summaries. *Journal of Biomedical Informatics*, 34(5), 301–310.
5. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
6. Joachims, T. (1998). Text categorization with Support Vector Machines: Learning with many relevant features. In *European Conference on Machine Learning (ECML)* (pp. 137–142). Springer.
7. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. In *International Conference on Learning Representations (ICLR) Workshop*.
8. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
9. Řehůřek, R., & Sojka, P. (2010). Software framework for topic modelling with large corpora. In *Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks* (pp. 45–50).
10. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management*, 24(5), 513–523.
11. Streamlit Inc. (2024). *Streamlit: A faster way to build and share data apps*. https://streamlit.io
