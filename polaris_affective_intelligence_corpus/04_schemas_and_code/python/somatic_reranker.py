"""
polaris/systems/memory_reranker.py
Affective Congruence Memory Reranker & Somatic Indexing Engine.
Implements Damasio's Somatic Marker hypothesis over dense vector retrieval.
"""

from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple


@dataclass
class SomaticEnvelope:
    valence: float
    arousal: float
    dominance: float
    allostatic_cost: float
    prediction_error_magnitude: float
    somatic_outcome_score: float  # R in [-1.0, 1.0]
    flashbulb_flag: bool
    consolidation_priority: float


@dataclass
class MemoryEpisode:
    memory_id: str
    content: str
    timestamp: float
    semantic_similarity: float  # Raw cosine similarity in [0, 1]
    somatic_envelope: SomaticEnvelope


@dataclass
class RerankedMemory:
    memory_id: str
    content: str
    effective_score: float
    semantic_score: float
    affective_congruence: float
    somatic_reward_component: float


class AffectiveMemoryReranker:
    def __init__(
        self,
        weight_valence: float = 0.40,
        weight_arousal: float = 0.40,
        weight_dominance: float = 0.20,
    ) -> None:
        self.w_v = weight_valence
        self.w_a = weight_arousal
        self.w_d = weight_dominance

    def compute_affective_distance(
        self,
        curr_v: float, curr_a: float, curr_d: float,
        mem_v: float, mem_a: float, mem_d: float,
    ) -> float:
        quad_diff = (
            self.w_v * ((curr_v - mem_v) ** 2)
            + self.w_a * ((curr_a - mem_a) ** 2)
            + self.w_d * ((curr_d - mem_d) ** 2)
        )
        return math.sqrt(quad_diff) / 2.0  # Normalized to [0.0, 1.0]

    def rerank(
        self,
        candidates: List[MemoryEpisode],
        current_valence: float,
        current_arousal: float,
        current_dominance: float,
        allostatic_load: float,
        top_k: int = 5,
    ) -> List[RerankedMemory]:
        """
        Reranks raw semantic search candidates using Damasio Somatic Marker scoring:
        S_eff = alpha * Cosine + beta * (1 - D_affect) + gamma * R_somatic
        """
        # Dynamic scheduling of coefficients based on load and arousal
        alpha = 1.0 - 0.35 * math.tanh(2.0 * allostatic_load)
        beta = 0.20 + 0.30 * math.tanh(2.0 * current_arousal)
        gamma = 0.15 + 0.45 * math.tanh(2.5 * allostatic_load)

        reranked_results: List[RerankedMemory] = []

        for candidate in candidates:
            env = candidate.somatic_envelope

            # 1. Affective distance calculation
            d_affect = self.compute_affective_distance(
                current_valence, current_arousal, current_dominance,
                env.valence, env.arousal, env.dominance,
            )
            congruence = 1.0 - d_affect

            # 2. Somatic outcome score (with flashbulb multiplier)
            outcome_score = env.somatic_outcome_score
            if env.flashbulb_flag:
                outcome_score = math.copysign(
                    min(1.0, abs(outcome_score) * 1.3),
                    outcome_score
                )

            # 3. Composite effective score calculation
            s_eff = (
                alpha * candidate.semantic_similarity
                + beta * congruence
                + gamma * outcome_score
            )

            reranked_results.append(
                RerankedMemory(
                    memory_id=candidate.memory_id,
                    content=candidate.content,
                    effective_score=round(s_eff, 5),
                    semantic_score=round(candidate.semantic_similarity, 5),
                    affective_congruence=round(congruence, 5),
                    somatic_reward_component=round(outcome_score, 5),
                )
            )

        # Sort descending by effective score
        reranked_results.sort(key=lambda x: x.effective_score, reverse=True)
        return reranked_results[:top_k]