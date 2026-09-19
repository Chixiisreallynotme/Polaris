"""Polaris Theory of Mind — 32-Dimensional Stylometric Feature Extractor.

Extracts a 32-dimensional stylometric feature vector Psi in [0, 1]^32 capturing:
- Lexical diversity (Yule's K, Simpson's D, Hapax legomena/dislegomena, Brunet's W, Honore's R)
- Syntactic complexity (Sentence length variance, Subordination ratio, Clause length, Parse depth)
- Formality & Pragmatics (Heylighen formality, Hedges, Boosters, Contractions, Punctuation)

Calibrates user centroid strictly from direct user turns and enforces style distance:
Dist(Psi_draft, Psi_user) <= 0.22.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# Conjunction lists for subordination / coordination
SUBORDINATE_CONJUNCTIONS = {
    "after", "although", "as", "because", "before", "even if", "even though",
    "if", "in order that", "once", "provided that", "rather than", "since",
    "so that", "than", "that", "though", "unless", "until", "when",
    "whenever", "where", "whereas", "wherever", "whether", "while", "why",
}

COORDINATE_CONJUNCTIONS = {
    "and", "but", "for", "nor", "or", "so", "yet",
}

HEDGE_MARKERS = {
    "maybe", "perhaps", "possibly", "might", "could", "seems", "seemed",
    "suggests", "likely", "unlikely", "presumably", "partially", "somewhat",
    "apparently", "conceivably", "doubtful", "supposedly",
}

BOOSTER_MARKERS = {
    "definitely", "clearly", "always", "crucial", "must", "certainly",
    "undoubtedly", "proven", "strictly", "absolute", "absolutely",
    "essential", "unquestionably", "invariably", "decisive", "fundamental",
}

FIRST_PERSON_PRONOUNS = {
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
}

SECOND_PERSON_PRONOUNS = {
    "you", "your", "yours", "yourself", "yourselves",
}

CONTRACTIONS = {
    "don't", "can't", "won't", "it's", "i'm", "i've", "i'll", "i'd",
    "you're", "you've", "you'll", "you'd", "he's", "she's", "we're",
    "we've", "they're", "they've", "didn't", "doesn't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "couldn't",
    "shouldn't", "wouldn't", "let's", "that's", "there's", "what's",
}

# POS / lexical approximations for Heylighen formality metric
FORMAL_MARKERS = {
    "the", "a", "an", "this", "that", "these", "those",
    "of", "in", "to", "for", "with", "on", "at", "from", "by", "about",
    "into", "through", "after", "over", "between", "out", "against", "during",
}


@dataclass
class StylometricProfile:
    """32-dimensional stylometric vector representation."""
    features: np.ndarray  # Shape: (32,), dtype=np.float64
    dimension_names: Sequence[str]
    sample_size: int = 1


DIMENSION_NAMES: Tuple[str, ...] = (
    # Lexical (0 - 9)
    "yules_k",
    "simpsons_d",
    "hapax_legomena_ratio",
    "hapax_dislegomena_ratio",
    "type_token_ratio",
    "brunets_w",
    "honores_r",
    "mean_word_length",
    "word_length_variance",
    "polysyllabic_ratio",
    # Syntactic (10 - 20)
    "mean_sentence_length",
    "sentence_length_variance",
    "subordination_ratio",
    "mean_clause_length",
    "syntactic_parse_depth",
    "passive_voice_ratio",
    "comma_freq",
    "semicolon_freq",
    "colon_freq",
    "dash_freq",
    "parenthesis_freq",
    # Formality & Pragmatic (21 - 31)
    "heylighen_formality",
    "hedge_freq",
    "booster_freq",
    "hedge_to_booster_ratio",
    "contraction_freq",
    "first_person_ratio",
    "second_person_ratio",
    "technical_density",
    "exclamation_freq",
    "question_freq",
    "ellipsis_freq",
)


class StylometryEngine:
    """32-dimensional Stylometric Feature Extractor and Distance Gate."""

    def __init__(self, distance_threshold: float = 0.22) -> None:
        self.distance_threshold = distance_threshold
        self.user_centroid: Optional[np.ndarray] = None
        self.calibration_history: List[np.ndarray] = []

    def extract_features(self, text: str) -> np.ndarray:
        """Extract a 32-dimensional feature vector Psi in [0, 1]^32 from text."""
        vec = np.zeros(32, dtype=np.float64)
        clean = text.strip()
        if not clean:
            return vec

        # Tokenization
        raw_words = re.findall(r"\b[\w'-]+\b", clean.lower())
        N = len(raw_words)
        if N == 0:
            return vec

        word_counts = Counter(raw_words)
        V = len(word_counts)
        freq_spectrum = Counter(word_counts.values())

        # V1: hapax legomena (words occurring exactly once)
        v1 = freq_spectrum.get(1, 0)
        # V2: hapax dislegomena (words occurring exactly twice)
        v2 = freq_spectrum.get(2, 0)

        # -------------------------------------------------------------
        # 1. Lexical Dimensions (0 - 9)
        # -------------------------------------------------------------
        # 0: Yule's Characteristic K = 10^4 * (sum(i^2 * V_i) - N) / N^2
        sum_i2_vi = sum((freq ** 2) * count for freq, count in freq_spectrum.items())
        raw_k = 10000.0 * (sum_i2_vi - N) / (N ** 2) if N > 1 else 0.0
        vec[0] = min(1.0, max(0.0, raw_k / 300.0))

        # 1: Simpson's Diversity D = sum(n_i * (n_i - 1)) / (N * (N - 1))
        if N > 1:
            raw_d = sum(cnt * (cnt - 1) for cnt in word_counts.values()) / (N * (N - 1))
        else:
            raw_d = 0.0
        vec[1] = min(1.0, max(0.0, raw_d * 5.0))

        # 2: Hapax Legomena Ratio = V1 / N
        vec[2] = min(1.0, max(0.0, v1 / N))

        # 3: Hapax Dislegomena Ratio = V2 / N
        vec[3] = min(1.0, max(0.0, v2 / N))

        # 4: Type-Token Ratio = V / N
        vec[4] = min(1.0, max(0.0, V / N))

        # 5: Brunet's Measure W = N^(V^(-0.172))
        try:
            raw_w = (N ** (V ** -0.172)) if V > 1 else 10.0
            vec[5] = min(1.0, max(0.0, (raw_w - 5.0) / 25.0))
        except (ValueError, OverflowError, ZeroDivisionError):
            vec[5] = 0.5

        # 6: Honore's Statistic R = 100 * ln(N) / (1 - V1/V)
        try:
            denom = 1.0 - (v1 / V) if V > 0 and (v1 / V) < 0.999 else 0.01
            raw_r = (100.0 * math.log(max(2, N))) / denom
            vec[6] = min(1.0, max(0.0, raw_r / 2000.0))
        except (ValueError, OverflowError, ZeroDivisionError):
            vec[6] = 0.5

        # 7: Mean word length
        word_lengths = [len(w) for w in raw_words]
        mean_wl = sum(word_lengths) / N
        vec[7] = min(1.0, max(0.0, mean_wl / 12.0))

        # 8: Word length variance
        wl_var = sum((wl - mean_wl) ** 2 for wl in word_lengths) / N
        vec[8] = min(1.0, max(0.0, wl_var / 16.0))

        # 9: Polysyllabic ratio (words with >= 3 syllables)
        polysyllabic = sum(1 for w in raw_words if self._count_syllables(w) >= 3)
        vec[9] = min(1.0, max(0.0, polysyllabic / N))

        # -------------------------------------------------------------
        # 2. Syntactic Dimensions (10 - 20)
        # -------------------------------------------------------------
        sentences = [s.strip() for s in re.split(r"[.!?]+", clean) if s.strip()]
        S = max(1, len(sentences))
        sentence_word_counts = [len(re.findall(r"\b[\w'-]+\b", s)) for s in sentences]
        mean_sl = sum(sentence_word_counts) / S
        vec[10] = min(1.0, max(0.0, mean_sl / 40.0))

        # 11: Sentence length variance
        sl_var = sum((sl - mean_sl) ** 2 for sl in sentence_word_counts) / S
        vec[11] = min(1.0, max(0.0, sl_var / 250.0))

        # 12: Subordination ratio (hypotaxis vs parataxis)
        sub_count = sum(1 for w in raw_words if w in SUBORDINATE_CONJUNCTIONS)
        coord_count = sum(1 for w in raw_words if w in COORDINATE_CONJUNCTIONS)
        sub_ratio = (sub_count + 0.1) / (coord_count + 0.1)
        vec[12] = min(1.0, max(0.0, sub_ratio / 4.0))

        # 13: Mean clause length (clauses demarcated by commas, semicolons, dashes)
        clauses = [c.strip() for c in re.split(r"[,;:\-—\(\)]+", clean) if c.strip()]
        C = max(1, len(clauses))
        clause_lengths = [len(re.findall(r"\b[\w'-]+\b", c)) for c in clauses]
        mean_cl = sum(clause_lengths) / C
        vec[13] = min(1.0, max(0.0, mean_cl / 25.0))

        # 14: Syntactic parse depth (nesting levels of parentheses, brackets, quotes)
        max_depth, mean_depth = self._compute_nesting_depth(clean)
        vec[14] = min(1.0, max(0.0, mean_depth / 4.0))

        # 15: Passive voice ratio
        passive_count = len(re.findall(
            r"\b(is|are|was|were|been|being|be)\s+([a-z]+ed|[a-z]+en|done|seen|made|built|run)\b",
            clean.lower()
        ))
        vec[15] = min(1.0, max(0.0, (passive_count * 100.0) / (N * 5.0)))

        # 16 - 20: Punctuation frequencies (per 100 words)
        vec[16] = min(1.0, (clean.count(",") * 100.0) / (N * 10.0))
        vec[17] = min(1.0, (clean.count(";") * 100.0) / (N * 3.0))
        vec[18] = min(1.0, (clean.count(":") * 100.0) / (N * 3.0))
        vec[19] = min(1.0, ((clean.count("-") + clean.count("—")) * 100.0) / (N * 8.0))
        vec[20] = min(1.0, ((clean.count("(") + clean.count("[")) * 100.0) / (N * 5.0))

        # -------------------------------------------------------------
        # 3. Formality & Pragmatic / Tone Dimensions (21 - 31)
        # -------------------------------------------------------------
        # 21: Heylighen Formality Metric F: (formal_markers vs conversational)
        formal_hits = sum(1 for w in raw_words if w in FORMAL_MARKERS)
        pronoun_hits = sum(1 for w in raw_words if w in FIRST_PERSON_PRONOUNS or w in SECOND_PERSON_PRONOUNS)
        f_ratio = (formal_hits + 1.0) / (pronoun_hits + formal_hits + 2.0)
        vec[21] = min(1.0, max(0.0, f_ratio))

        # 22: Hedge frequency (per 100 words)
        hedge_count = sum(1 for w in raw_words if w in HEDGE_MARKERS)
        vec[22] = min(1.0, (hedge_count * 100.0) / (N * 5.0))

        # 23: Booster frequency (per 100 words)
        booster_count = sum(1 for w in raw_words if w in BOOSTER_MARKERS)
        vec[23] = min(1.0, (booster_count * 100.0) / (N * 5.0))

        # 24: Hedge-to-booster ratio
        hb_ratio = (hedge_count + 1.0) / (booster_count + 1.0)
        vec[24] = min(1.0, max(0.0, hb_ratio / 3.0))

        # 25: Contraction frequency (per 100 words)
        contraction_count = sum(1 for w in raw_words if w in CONTRACTIONS)
        vec[25] = min(1.0, (contraction_count * 100.0) / (N * 6.0))

        # 26: First-person pronoun ratio (per 100 words)
        fp_count = sum(1 for w in raw_words if w in FIRST_PERSON_PRONOUNS)
        vec[26] = min(1.0, (fp_count * 100.0) / (N * 6.0))

        # 27: Second-person pronoun ratio (per 100 words)
        sp_count = sum(1 for w in raw_words if w in SECOND_PERSON_PRONOUNS)
        vec[27] = min(1.0, (sp_count * 100.0) / (N * 6.0))

        # 28: Technical density (acronyms, code identifiers with underscores/camelCase)
        tech_tokens = len(re.findall(r"\b[A-Z0-9_]{2,}\b|\b[a-z]+[A-Z][a-zA-Z0-9]*\b", clean))
        vec[28] = min(1.0, (tech_tokens * 100.0) / (N * 8.0))

        # 29: Exclamation frequency (per 100 words)
        vec[29] = min(1.0, (clean.count("!") * 100.0) / (N * 4.0))

        # 30: Question frequency (per 100 words)
        vec[30] = min(1.0, (clean.count("?") * 100.0) / (N * 4.0))

        # 31: Ellipsis frequency (per 100 words)
        ellipsis_count = len(re.findall(r"\.\.\.|…", clean))
        vec[31] = min(1.0, (ellipsis_count * 100.0) / (N * 3.0))

        return vec

    def calibrate_from_turns(self, turns: Sequence[str]) -> np.ndarray:
        """Compute stylometric centroid Psi_user strictly from direct user turns."""
        valid_vectors: List[np.ndarray] = []
        for turn in turns:
            t = turn.strip()
            # Ignore empty or command turns (e.g. /command, short confirmations)
            if not t or t.startswith("/") or len(t.split()) < 3:
                continue
            v = self.extract_features(t)
            valid_vectors.append(v)

        if not valid_vectors:
            # Nominal default baseline centroid (balanced technical engineer)
            default_centroid = np.array([
                0.25, 0.20, 0.60, 0.20, 0.70, 0.40, 0.50, 0.45, 0.35, 0.25,
                0.35, 0.25, 0.30, 0.35, 0.30, 0.10, 0.40, 0.05, 0.10, 0.15,
                0.10, 0.55, 0.10, 0.20, 0.25, 0.15, 0.10, 0.05, 0.35, 0.02,
                0.15, 0.02
            ], dtype=np.float64)
            self.user_centroid = default_centroid
            return default_centroid

        centroid = np.mean(valid_vectors, axis=0)
        self.user_centroid = centroid
        self.calibration_history = valid_vectors
        return centroid

    def compute_distance(
        self,
        psi_draft: np.ndarray,
        psi_user: Optional[np.ndarray] = None,
        metric: str = "normalized_euclidean",
    ) -> float:
        """Compute style distance Dist(Psi_draft, Psi_user) in [0, 1]."""
        target = psi_user if psi_user is not None else self.user_centroid
        if target is None:
            return 0.0

        if metric == "cosine":
            norm_a = np.linalg.norm(psi_draft)
            norm_b = np.linalg.norm(target)
            if norm_a == 0.0 or norm_b == 0.0:
                return 0.0
            cos_sim = float(np.dot(psi_draft, target) / (norm_a * norm_b))
            return float(max(0.0, min(1.0, 1.0 - cos_sim)))

        # Normalized Euclidean distance scaled by 1/sqrt(32)
        diff = psi_draft - target
        eucl = float(np.linalg.norm(diff) / math.sqrt(32.0))
        return float(max(0.0, min(1.0, eucl)))

    def check_style_distance(
        self,
        draft_text: str,
        user_centroid: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
    ) -> Tuple[bool, float, Dict[str, Any]]:
        """Validate whether outbound draft satisfies Dist(Psi_draft, Psi_user) <= threshold."""
        thresh = threshold if threshold is not None else self.distance_threshold
        target = user_centroid if user_centroid is not None else self.user_centroid
        if target is None:
            # If uncalibrated, pass by default
            return True, 0.0, {"status": "uncalibrated"}

        draft_vec = self.extract_features(draft_text)
        dist = self.compute_distance(draft_vec, target)
        passes = bool(dist <= thresh)

        # Identify top drifting dimensions
        drift = np.abs(draft_vec - target)
        top_indices = np.argsort(drift)[::-1][:3]
        top_drifts = {
            DIMENSION_NAMES[i]: {
                "draft": float(draft_vec[i]),
                "target": float(target[i]),
                "delta": float(drift[i]),
            }
            for i in top_indices
        }

        details = {
            "distance": dist,
            "threshold": thresh,
            "passes": passes,
            "top_drifting_dimensions": top_drifts,
        }
        return passes, dist, details

    @staticmethod
    def _count_syllables(word: str) -> int:
        """Heuristic syllable counter."""
        w = word.lower()
        if len(w) <= 3:
            return 1
        w = re.sub(r"(?:[^laeiouy]|ed|es|e)$", "", w)
        w = re.sub(r"^y", "", w)
        matches = re.findall(r"[aeiouy]{1,2}", w)
        return max(1, len(matches))

    @staticmethod
    def _compute_nesting_depth(text: str) -> Tuple[int, float]:
        """Compute maximum and mean syntactic nesting depth."""
        current_depth = 0
        depths = [0]
        for char in text:
            if char in "([{":
                current_depth += 1
                depths.append(current_depth)
            elif char in ")]}":
                current_depth = max(0, current_depth - 1)
                depths.append(current_depth)
        max_d = max(depths)
        mean_d = sum(depths) / max(1, len(depths))
        return max_d, mean_d
