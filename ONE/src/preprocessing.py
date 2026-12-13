"""
Configurable classical NLP text preprocessing pipeline for medical Q&A.

Key clinical design choice:
- Preserves medical negation cues (e.g., "no", "not", "without", "never",
  "cannot", "absent") even when stopword removal is enabled, because dropping
  negation reverses clinical meaning ("without fever" vs. "fever").
- Supports lemmatization (WordNet), Porter stemming, or raw tokens.
- Includes graceful offline fallback if NLTK corpora have not been downloaded.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, asdict
from typing import Iterable, List, Literal, Optional, Set

# Medical negation terms that MUST be preserved during stopword filtering
MEDICAL_NEGATIONS: Set[str] = {
    "no",
    "not",
    "nor",
    "neither",
    "never",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "without",
    "cannot",
    "lack",
    "lacks",
    "lacking",
    "absent",
    "absence",
    "negative",
    "non",
    "unable",
    "unlikely",
    "avoid",
    "prevent",
}

# Clinically important short tokens/acronyms to retain even with min_token_len >= 2
MEDICAL_KEEP_SHORT: Set[str] = {
    "no",
    "ct",
    "bp",
    "hr",
    "iv",
    "er",
    "ms",
    "tb",
    "ph",
    "rh",
    "b1",
    "b2",
    "b6",
    "b12",
    "d3",
    "k1",
    "k2",
    "a",
    "b",
    "c",
    "d",
    "e",
    "k",
}

# Compact fallback English stopword list (used only if NLTK stopwords are unavailable)
FALLBACK_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "could", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your", "yours", "yourself", "yourselves",
}

# Negation contraction expansions applied BEFORE punctuation stripping
NEGATION_CONTRACTIONS = [
    (re.compile(r"\bcan['’]t\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwon['’]t\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bshan['’]t\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bain['’]t\b", re.IGNORECASE), "is not"),
    (re.compile(r"\b([a-z]+)n['’]t\b", re.IGNORECASE), r"\1 not"),
]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9\s\-]")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s\-]")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)?")


def ensure_nltk_resources(quiet: bool = True) -> bool:
    """Download required NLTK resources if available; returns True if NLTK is ready."""
    try:
        import nltk
    except ImportError:
        return False

    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    all_ok = True
    for lookup_path, package_name in resources:
        try:
            nltk.data.find(lookup_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=quiet)
            except Exception:
                all_ok = False
    return all_ok


@dataclass
class PreprocessingConfig:
    """Configuration flags for reproducible preprocessing experiments & ablations."""

    lowercase: bool = True
    expand_negation_contractions: bool = True
    remove_punctuation: bool = True
    remove_numbers: bool = False
    remove_stopwords: bool = True
    preserve_negations: bool = True
    normalization: Literal["lemmatize", "stem", "none"] = "lemmatize"
    min_token_len: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


class _SimpleFallbackLemmatizer:
    """Minimal suffix lemmatizer used only if NLTK WordNet is unavailable."""

    def lemmatize(self, token: str) -> str:
        if len(token) <= 3:
            return token
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("sses") or token.endswith("ches") or token.endswith("shes"):
            return token[:-2]
        if token.endswith("s") and not token.endswith(("ss", "us", "is")):
            return token[:-1]
        return token


class _SimpleFallbackStemmer:
    """Minimal suffix stemmer used only if NLTK PorterStemmer is unavailable."""

    def stem(self, token: str) -> str:
        for suffix in ("ational", "tional", "ization", "fulness", "iveness", "ing", "ed", "ly", "es", "s"):
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                return token[: -len(suffix)]
        return token


class TextPreprocessor:
    """
    Classical NLP text cleaning, tokenization, stopword filtering, and
    lemmatization/stemming pipeline designed for clinical Q&A text.
    """

    def __init__(
        self,
        config: Optional[PreprocessingConfig] = None,
        auto_download_nltk: bool = False,
    ) -> None:
        self.config = config or PreprocessingConfig()
        if auto_download_nltk:
            ensure_nltk_resources(quiet=True)

        self._stopwords = self._load_stopwords()
        self._lemmatizer = self._load_lemmatizer()
        self._stemmer = self._load_stemmer()

    def _load_stopwords(self) -> Set[str]:
        base_sw: Set[str] = set(FALLBACK_STOPWORDS)
        try:
            from nltk.corpus import stopwords as nltk_stopwords

            base_sw = set(nltk_stopwords.words("english"))
        except Exception:
            pass

        if self.config.preserve_negations:
            base_sw = base_sw.difference(MEDICAL_NEGATIONS)
        else:
            # Explicitly ensure core negation stopwords are included when testing ablation
            base_sw = base_sw.union({"no", "not", "nor", "neither", "without", "never"})
        return base_sw

    def _load_lemmatizer(self):
        try:
            from nltk.stem import WordNetLemmatizer

            lemmatizer = WordNetLemmatizer()
            # Probe WordNet corpus once so we know it is accessible
            lemmatizer.lemmatize("symptoms")
            return lemmatizer
        except Exception:
            return _SimpleFallbackLemmatizer()

    def _load_stemmer(self):
        try:
            from nltk.stem import PorterStemmer

            return PorterStemmer()
        except Exception:
            return _SimpleFallbackStemmer()

    @property
    def stopwords(self) -> Set[str]:
        return set(self._stopwords)

    def clean_text(self, text: object) -> str:
        """Normalize unicode, remove HTML/URLs, expand negation contractions, and clean text."""
        if text is None:
            return ""
        if not isinstance(text, str):
            # Safely handle NaN floats or numeric fields
            if text != text:  # NaN check
                return ""
            text = str(text)

        cleaned = unicodedata.normalize("NFKC", text)
        cleaned = _HTML_TAG_RE.sub(" ", cleaned)
        cleaned = _URL_RE.sub(" ", cleaned)

        if self.config.lowercase:
            cleaned = cleaned.lower()

        if self.config.expand_negation_contractions:
            for pattern, replacement in NEGATION_CONTRACTIONS:
                cleaned = pattern.sub(replacement, cleaned)

        if self.config.remove_punctuation:
            if self.config.remove_numbers:
                cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
            else:
                cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
            # Split stray hyphens surrounded by spaces while keeping intra-word hyphens like "x-ray"
            cleaned = re.sub(r"(?<!\w)-|-(?!\w)", " ", cleaned)
        elif self.config.remove_numbers:
            cleaned = re.sub(r"\d+", " ", cleaned)

        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        return cleaned

    def tokenize(self, cleaned_text: str) -> List[str]:
        """Tokenize cleaned text using NLTK word_tokenize when available, else regex."""
        if not cleaned_text:
            return []
        try:
            from nltk.tokenize import word_tokenize

            raw_tokens = word_tokenize(cleaned_text)
        except Exception:
            raw_tokens = _TOKEN_RE.findall(cleaned_text)

        tokens: List[str] = []
        for tok in raw_tokens:
            tok = tok.strip("-_")
            if not tok:
                continue
            if self.config.remove_punctuation and not any(ch.isalnum() for ch in tok):
                continue
            if self.config.remove_numbers and tok.isdigit():
                continue
            tokens.append(tok)
        return tokens

    def normalize_token(self, token: str) -> str:
        """Apply lemmatization, stemming, or identity normalization to a single token."""
        if self.config.preserve_negations and token in MEDICAL_NEGATIONS:
            # Keep medical negation cues intact so "cannot" or "without" never gets mangled
            return token
        if self.config.normalization == "lemmatize":
            # Lemmatize noun form, then verb form for action queries ("treating" -> "treat")
            noun_lem = self._lemmatizer.lemmatize(token)
            if noun_lem == token and hasattr(self._lemmatizer, "lemmatize"):
                try:
                    return self._lemmatizer.lemmatize(token, pos="v")
                except TypeError:
                    return noun_lem
            return noun_lem
        if self.config.normalization == "stem":
            return self._stemmer.stem(token)
        return token

    def preprocess_tokens(self, text: object) -> List[str]:
        """Full pipeline returning normalized tokens."""
        cleaned = self.clean_text(text)
        if not cleaned:
            return []

        tokens = self.tokenize(cleaned)
        processed: List[str] = []
        for tok in tokens:
            if self.config.remove_stopwords and tok in self._stopwords:
                continue
            if (
                len(tok) < self.config.min_token_len
                and tok not in MEDICAL_NEGATIONS
                and tok not in MEDICAL_KEEP_SHORT
            ):
                continue
            norm = self.normalize_token(tok)
            if not norm:
                continue
            if self.config.remove_stopwords and norm in self._stopwords:
                continue
            processed.append(norm)
        return processed

    def preprocess_text(self, text: object) -> str:
        """Full pipeline returning a whitespace-joined string."""
        return " ".join(self.preprocess_tokens(text))

    def transform(self, texts: Iterable[object]) -> List[str]:
        """Preprocess an iterable of strings into cleaned text strings."""
        return [self.preprocess_text(t) for t in texts]

    def transform_tokens(self, texts: Iterable[object]) -> List[List[str]]:
        """Preprocess an iterable of strings into token lists."""
        return [self.preprocess_tokens(t) for t in texts]


def get_named_preprocessing_configs() -> dict[str, PreprocessingConfig]:
    """Standard configurations used across preprocessing & ablation experiments."""
    return {
        "full_lemma_neg_preserved": PreprocessingConfig(
            lowercase=True,
            remove_punctuation=True,
            remove_numbers=False,
            remove_stopwords=True,
            preserve_negations=True,
            normalization="lemmatize",
        ),
        "no_stopword_removal": PreprocessingConfig(
            lowercase=True,
            remove_punctuation=True,
            remove_numbers=False,
            remove_stopwords=False,
            preserve_negations=True,
            normalization="lemmatize",
        ),
        "stopwords_without_negations": PreprocessingConfig(
            lowercase=True,
            remove_punctuation=True,
            remove_numbers=False,
            remove_stopwords=True,
            preserve_negations=False,
            normalization="lemmatize",
        ),
        "porter_stemming": PreprocessingConfig(
            lowercase=True,
            remove_punctuation=True,
            remove_numbers=False,
            remove_stopwords=True,
            preserve_negations=True,
            normalization="stem",
        ),
        "minimal_lowercase_only": PreprocessingConfig(
            lowercase=True,
            remove_punctuation=True,
            remove_numbers=False,
            remove_stopwords=False,
            preserve_negations=True,
            normalization="none",
        ),
    }
