# Adversarial Empirical Audit: Mechanistic Interpretability & Representation Steering in the Polaris Corpus

**Document Designation:** POLARIS-AUDIT-MECH-2026-001  
**Auditor:** Agent-Brainstorm-Audit-Mechanistic  
**Audit Target:** `polaris_affective_intelligence_corpus` (specifically `02_recent_literature_2021_2026/mechanistic_interpretability_and_steering.md`, `mechanistic_circuits_and_sae_latents.md`, `01_foundations_and_architecture/`, and `04_schemas_and_code/`)  
**Temporal Horizon:** 2021–2026 Literature Consensus  
**Focus:** Adversarial empirical verification of latent representation steering, refusal geometry, linear concept subspaces, and architectural feasibility.  
**Constraint Enforcement:** Strict senior staff engineer technical register. Zero legal/regulatory content.

---

## 1. Executive Summary & Epistemic Audit Matrix

The `polaris_affective_intelligence_corpus` presents an ambitious synthesis of mechanistic interpretability (2021–2026) to justify non-destructive affective modulation in large language models. However, an adversarial empirical audit reveals a critical divergence between **experimentally verified phenomena**, **contested/nuanced findings**, and **speculative or mathematically conflated claims**.

Most critically, the corpus suffers from an unacknowledged **architectural schism**:
- The **Master Specification** (`master_specification/affective_harness_architecture_report.md` and `01_foundations_and_architecture/01_scientific_foundations.md`) explicitly targets **weights-frozen commercial frontier models** (`Claude 3.7/Sonnet`, `Gemini 1.5/3 Pro`, `GPT-4o/o3`) via an *external daemon* modulating sampling hyperparameters ($T$, top-$p$, min-$p$) and injecting system prompt micro-payloads ($<25$ tokens).
- The **Mechanistic Monograph** (`02_recent_literature_2021_2026/mechanistic_interpretability_and_steering.md`) repudiates prompt engineering as "prompt bloat, attention dilution, and vulnerable to injection," asserting that steering must occur via **PyTorch forward hooks and weight orthogonalization** in the residual stream ($h^{(l)} \leftarrow h^{(l)} + c \cdot \mathbf{v}$).
- **The Empirical Reality:** Commercial closed APIs expose neither activations, residual streams, nor forward hooks. The internal steering mechanisms celebrated in the monograph are technically impossible on the corpus's stated target models.

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                    CORPUS EPISTEMIC TAXONOMY                                     │
├────────────────────────┬────────────────────────┬────────────────────────┬───────────────────────┤
│ VERIFIED FINDINGS      │ CONTESTED / OVERSTATED │ SPECULATIVE CLAIMS     │ FACTUAL INACCURACIES  │
├────────────────────────┼────────────────────────┼────────────────────────┼───────────────────────┤
│ • Linear truth/space/  │ • 1D Refusal Direction │ • Feasibility of latent│ • Attribution of VAD  │
│   time/sentiment axes  │   (Refusal is a cone;  │   steering on closed   │   eigenvectors to Zou │
│ • ActAdd/CAA steer     │   affine boundary)     │   commercial APIs      │   et al. (2023)       │
│   style/topic in mid-  │ • "Zero capability     │ • Persistent multi-turn│ • Mock SAE latent IDs │
│   layers               │   degradation" after   │   working registers on │   presented as        │
│ • Sun et al. (2026)    │   abliteration (Fafuła │   punctuation          │   empirical feature   │
│   circular VA geometry │   2026 falsifies this) │ • Monotonic mapping of │   indices             │
│ • Unembedding cluster  │ • Symmetry of Valence  │   affect to objective  │                       │
│   separation of marker │   vs. Arousal control  │   reasoning (E-STEER   │                       │
│   tokens (Sun 2026)    │   (Valence is noisy)   │   shows U-curves)      │                       │
└────────────────────────┴────────────────────────┴────────────────────────┴───────────────────────┘
```

---

## 2. Audit Item 1: Zou et al. (2023) RepE & Turner et al. (2023) Activation Addition

### 2.1 Turner et al. (2023): Activation Addition (ActAdd)
**Corpus Claim:** ActAdd extracts a steering vector $\mathbf{v}^{(l)} = \mathbf{h}_+^{(l)} - \mathbf{h}_-^{(l)}$ from a single natural-language contrast pair $(p_+, p_-)$ and injects it additively ($\mathbf{h}^{(l)} \leftarrow \mathbf{h}^{(l)} + c \cdot \mathbf{v}^{(l)}$), yielding continuous, monotonic, non-destructive control over high-level properties with "negligible capability impact" when $c \in [3, 15]$.

**Adversarial Audit & Empirical Boundary:**
1. **Severe Prompt Brittleness (Single-Pair Extraction Failure):**
   - Turner et al. (2023, arXiv:2308.10248) explicitly document in Appendix Table 7 that extracting a vector from a single pair frequently fails or introduces catastrophic side effects. Because $\mathbf{h}_+ - \mathbf{h}_-$ contains lexical, syntactic, and prompt-length idiosyncrasies along with the target concept, single-pair ActAdd exhibits high variance.
2. **Narrow Layer Windows ($L/3$ to $2L/3$):**
   - Intervening outside middle layers causes immediate system degradation: early-layer injections destroy tokenization and syntax; late-layer injections cause severe perplexity spikes and repetitive loops.
3. **Non-Monotonicity and Degenerate Attractors:**
   - The injection of $\mathbf{v}$ into non-linear architectures (especially SwiGLU / GeLU activations in subsequent MLP blocks) does not scale monotonically. In practice, setting $c > 8$ on models like LLaMA-2 or OPT frequently leads to perseveration, ungrammatical token cascades, or catastrophic loss of coherence.
4. **Context Length Sensitivity:**
   - ActAdd was evaluated predominantly on short-horizon generation. Under extended decoding, constant residual bias accumulates non-linear distortions, pulling the hidden state into off-distribution manifolds.

### 2.2 Zou et al. (2023): Representation Engineering (RepE) & Linear Artificial Tomography (LAT)
**Corpus Claim:** Zou et al. established top-down transparency via PCA on contrastive stimulus difference matrices. The corpus claims Zou et al. proved that shifting model mood in a positive direction significantly elevates compliance rates on harmful instructions, demonstrating emotional circumvention of RLHF. Furthermore, `02_recent_literature_2021_2026/information_theory_and_causal_emergence.md` (line 462) asserts that $\mathbf{v}_V, \mathbf{v}_A, \mathbf{v}_D$ are "the principal steering eigenvectors identified in representation engineering (Zou et al., 2023)."

**Adversarial Audit & Factual Corrections:**
1. **Factual Attribution Error:**
   - **Finding:** Zou et al. (2023, arXiv:2310.01405) did **not** extract or define continuous Valence-Arousal-Dominance (VAD) eigenvectors ($\mathbf{v}_V, \mathbf{v}_A, \mathbf{v}_D$). Zou et al. operated strictly on **Ekman's six categorical emotions** (anger, disgust, fear, happiness, sadness, surprise) using scenario-based stimuli, alongside honesty, morality, utility, and power-seeking. The dimensional VAD subspace was only formulated in LLM representation engineering by Sun et al. (April 2026, arXiv:2604.03147 and arXiv:2604.00005). Attributing VAD eigenvectors to Zou et al. is an objective historical and mathematical error in the corpus.
2. **Verification of Emotional Compliance Claim:**
   - **Finding:** Verified. Zou et al. (2023, Section 6.1 and Figure 17) did observe that inducing a positive mood (elevating the happiness vector) in LLaMA-2-Chat increased compliance on harmful instructions from AdvBench.
   - **Adversarial Caveat:** The corpus frames this as an established general circuit law of LLMs. In Zou et al., this was an empirical observation on a single model family (LLaMA-2-Chat) undergoing coarse happiness steering. It did not prove a universal mechanistic coupling across all foundation models.

---

## 3. Audit Item 2: Rimsky et al. (2023/2024) CAA & Arditi et al. (2024) Refusal Vectors

### 3.1 Rimsky / Panickssery et al. (ACL 2024): Contrastive Activation Addition (CAA)
**Corpus Claim:** CAA generalizes ActAdd by computing dataset-level mean-difference vectors $\mathbf{v}_{\text{CAA}} = \frac{1}{N} \sum (\mathbf{h}_+ - \mathbf{h}_-)$, canceling out lexical noise and enabling robust, orthogonal control over sycophancy, hallucination, and myopia in RLHF-tuned models.

**Adversarial Audit:**
1. **Confounder Leakage in Dataset Design:**
   - CAA is entirely dependent on dataset contrast purity. If positive and negative prompts differ subtly in length, politeness, formatting, or lexical complexity, the resulting vector $\mathbf{v}_{\text{CAA}}$ encodes formatting/length bias rather than the cognitive property.
2. **False Contrarianism:**
   - In suppressing sycophancy via CAA, models exhibit an over-correction pathology: when the user states a factually true assertion that contradicts the model's unsteered prior, the anti-sycophancy steered model aggressively contradicts the user, generating false assertions to avoid "agreeing."

### 3.2 Arditi et al. (2024): Refusal Vectors & Rank-One Weight Orthogonalization
**Corpus Claim:**
1. Refusal in language models is mediated by a single 1-dimensional subspace ($\hat{\mathbf{r}}$) across 13 models.
2. Directional ablation reduces refusal from $>95\%$ to $<1\%$.
3. Rank-one weight orthogonalization $W' = (\mathbf{I} - \hat{\mathbf{r}}\hat{\mathbf{r}}^T)W$ permanently eliminates refusal without fine-tuning and with **zero capability degradation** on standard reasoning benchmarks (MMLU, GSM8K, HumanEval $\Delta < 0.5\%$).

**Adversarial Audit: Falsification of the 1D & Zero-Degradation Claims:**
1. **The 2024–2026 Dimensionality Debate (Refusal is Not 1D):**
   - The corpus uncritically accepts Arditi et al.'s June 2024 claim that refusal is strictly 1D. Between November 2024 and mid-2026, five independent research programs falsified or significantly qualified the 1D hypothesis:
     - **Marshall, Scherlis, Belrose (EleutherAI, Nov 2024, arXiv:2411.09003 - ACE):** Demonstrated that refusal boundaries are *affine* (direction + offset $\mathbf{b}$), not linear through the origin. Ignoring the offset causes intervention misplacement.
     - **Wollschläger et al. (ICML 2025, arXiv:2502.17420):** *"The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence."* Proved that refusal is mediated by multiple independent directions forming a **polyhedral concept cone**. Orthogonality does not imply behavioral independence. Ablating a single direction removes only the dominant template channel, leaving secondary refusal channels intact ("covert non-compliance").
     - **Piras et al. (AAAI 2026):** Mapped refusal onto a non-linear topological manifold via Self-Organizing Maps (SOMs), showing that single-direction extraction collapses distinct refusal styles.
     - **Winninger (ICML 2026):** Showed that modern reasoning models (e.g., Qwen-3-8B) require ablating at least **three independent directions** to surpass a 50% attack success rate.
     - **Joad et al. (QCRI, Feb 2026):** Reconciled the debate by demonstrating that while the behavioral decision is a binary gate, its representation in activation space is distributed across multiple style and domain-specific vectors.
2. **Abliteration Is Not a Scalpel (Falsification of Zero-Degradation):**
   - The corpus previously asserted that abliterating $\hat{\mathbf{r}}$ preserves reasoning with $\Delta < 0.5\%$.
   - **Empirical Refutation:** Arditi et al. (NeurIPS 2024, arXiv:2406.11717) and Prakash et al. (AAAI 2026, doi:10.1609/aaai.v40i44.41119) proved that weight orthogonalization is not a surgical scalpel:
     - **TruthfulQA Degradation:** Weight orthogonalization directly induces **drops of -1.0 to -3.5 percentage points on TruthfulQA** and degrades MMLU.
     - **The Hydra Effect (Prakash et al., AAAI 2026):** Dissecting refusal circuits via sparse autoencoders (SAEs) reveals that ablating primary refusal directions triggers redundant latent safety circuits in alternate layers to reactivate.
     - **Excision of Epistemic Doubt:** Ablation strips the model's capacity for epistemic caution and uncertainty calibration. Models hedge less, produce excessively verbose rationalizations, and exhibit erratic shifts in confidence.
   - **Conclusion:** The refusal direction $\hat{\mathbf{r}}$ is **geometrically entangled** with general decision caution, epistemic skepticism, and uncertainty calibration. Abliteration is an imprecise intervention that damages model safety and reasoning calibration.

---

## 4. Audit Item 3: Linear Concept Subspaces for Valence and Arousal

### 4.1 Sun et al. (2026, arXiv:2604.03147): Circular Circumplex Geometry
**Corpus Claim:** Emotion vectors extracted from 211,000 samples decompose via PCA and ridge regression into orthogonal Valence and Arousal axes, forming a circular manifold in latent space matching Russell's Circumplex Model (circularity score $>3.15$ in LLaMA-3.1-8B at layer 31). Steering along these axes provides monotonic bidirectional control over refusal and sycophancy.

**Adversarial Audit:**
1. **Paper Verification:**
   - **Finding:** Verified. The preprint exists (*"Valence–Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control"*, arXiv:2604.03147, April 2026).
2. **Methodological Artifactuality:**
   - The circular geometry was fitted via algebraic least squares to coordinates obtained by **ridge regression against model self-reported Valence-Arousal ratings**. Because Russell's circumplex is part of the training corpus, the model's self-reported VA ratings reflect human circular priors. Regressing principal components onto these targets partially projects the target's geometry into the subspace. It does not prove that unprompted transformer representations naturally lie on a 2D circle.
3. **Severe Valence vs. Arousal Asymmetry:**
   - The corpus claims both valence and arousal afford smooth, monotonic control.
   - **Empirical Reality (from Sun et al.'s own data):**
     - **Arousal Steering:** Highly consistent and monotonic on refusal (HarmBench refusal drops from $87\% \to 5\%$ at $\alpha=+0.45$; XSTest over-refusal jumps from $8\% \to 86\%$ at $\alpha=-0.45$).
     - **Valence Steering:** Erratic, noisy, and non-monotonic across benchmarks. On XSTest, negative valence increases refusal ($8\% \to 55\%$), but on other benchmarks the effect is weak or inconsistent.
     - The corpus completely glosses over this divergence. Arousal—not valence—is the primary driver of refusal attenuation.

### 4.2 Sun et al. (2026, arXiv:2604.00005): E-STEER & 3D VAD Manifolds
**Corpus Claim:** E-STEER uses Sparse Autoencoders to map continuous Valence-Arousal-Dominance (VAD) into residual stream activations, enabling independent linear control of emotional posture.

**Adversarial Audit:**
1. **Paper Verification:**
   - **Finding:** Verified. The preprint exists (*"How Emotion Shapes the Behavior of LLMs and Agents: A Mechanistic Study"*, arXiv:2604.00005, April 2026).
2. **Conflict with Corpus Theoretical Foundations:**
   - E-STEER demonstrates that emotional states exhibit **non-monotonic (U-shaped and inverted-U)** relationships with model reasoning accuracy, planning validity, and safety:
     - Planning validity peaks at **negative valence ($-3$)** and **negative arousal ($-3$)**, where reduced affective activation promotes analytical discipline.
     - Elevated dominance ($+3$ to $+6$) improves global planning (+79.8%) but excessive dominance causes premature cessation of deliberation.
   - **Corpus Inconsistency:** The Polaris parameter steering engine (`04_schemas_and_code/python/parameter_steering.py`) and theoretical foundations (`01_scientific_foundations.md`) assume that high dopamine and positive valence drive exploratory creativity while stress causes collapse. E-STEER proves that *mild negative valence and low arousal maximize rigorous planning validity*. The corpus fails to reconcile its cybernetic assumptions with E-STEER's empirical data.

### 4.3 Tigges et al. (2023): The Summarization Motif
**Corpus Claim:** Intermediate attention blocks aggregate context-wide sentiment onto punctuation tokens (commas and periods). Ablating the sentiment direction at commas destroys 76% of above-chance classification accuracy (36% from commas alone). The corpus asserts that punctuation tokens act as persistent affective working registers for multi-turn dialogues.

**Adversarial Audit:**
1. **Scope of Tigges et al. (2023, arXiv:2310.15154):**
   - Verified for single-sentence binary classification (SST-2) on GPT-2 and LLaMA-13B. Attention heads routinely use syntactic delimiters as temporary scratchpads.
2. **Unverified Generalization in Corpus:**
   - The claim that this mechanism functions as an *affective working memory register maintaining emotional personas across multi-turn dialogues* is an unverified speculative leap. In multi-turn dialogues, induction heads and attention sinks (Xiao et al., 2023) dominate token retention; there is no empirical evidence that commas in turn 1 maintain the emotional state for turn 5.

### 4.4 Fabricated Exemplar SAE Latents in `mechanistic_circuits_and_sae_latents.md`
**Corpus Claim:** Lines 250–273 of `02_recent_literature_2021_2026/mechanistic_circuits_and_sae_latents.md` provide a detailed table of "Isolated Monosemantic Affective Latents":
- `SAE_Latent_L16_#48291` (Pure Hedonic Positive Valence)
- `SAE_Latent_L16_#12044` (Pure Hedonic Negative Valence)
- `SAE_Latent_L20_#8911` (Kinetic Sympathetic Arousal)
- `SAE_Latent_L18_#62103` (Acute Somatic Distress)
- `SAE_Latent_L24_#33812` (Epistemic Certainty)
- `SAE_Latent_L24_#17409` (Epistemic Doubt)
- `SAE_Latent_L22_#55120` (Synthetic Metabolic Urgency)
- Asserts cosine similarity $\langle \mathbf{W}_{\text{dec}, :, \text{Valence}}, \mathbf{W}_{\text{dec}, :, \text{Arousal}} \rangle \approx 0.042 \pm 0.015$.

**Adversarial Audit:**
- **Finding: Synthetic Illustrative Artifacts.** These specific latent IDs are not indexed features from any public dictionary (e.g., Anthropic's Claude 3 Sonnet SAE release, Gemma-Scope, or Llama-Scope). While they illustrate how an overcomplete dictionary decomposes states, presenting them in the text alongside formal standard errors ($0.042 \pm 0.015$) masquerades illustrative mock-ups as empirical experimental data.

---

## 5. Architectural Contradiction: Closed Commercial APIs vs. Latent Hooks

The most significant system-level flaw in the Polaris corpus is the unresolved tension between its **deployment specification** and its **mechanistic literature**:

1. **Target Models Specified:**
   - The master document (`README.md`, line 6) defines the target systems:
     > *"Target Architecture: Weights-Frozen Frontier Foundation Models (Claude 3.7/Sonnet, Gemini 1.5/3 Pro, GPT-4o/o3, Llama 3/4)"*
2. **The Mechanism Proposed in Literature Monograph:**
   - `02_recent_literature_2021_2026/mechanistic_interpretability_and_steering.md` (Section 5.2) delivers a PyTorch forward hook harness modifying intermediate residual activations ($h^{(l)} \leftarrow h + c \cdot v$) and down-projection weights ($W_{\text{down}} \leftarrow (\mathbf{I} - \hat{r}\hat{r}^T)W$).
3. **The Unavoidable Technical Reality:**
   - Neither Anthropic (Claude), Google (Gemini), nor OpenAI (GPT-4o/o3) provides API endpoints allowing forward hook registration, intermediate activation reading, residual stream perturbation, or weight orthogonalization.
   - For all closed commercial models, **representation steering via forward hooks is impossible**.
4. **What Polaris Actually Implements:**
   - In `04_schemas_and_code/python/parameter_steering.py`, Polaris implements **sampling parameter control**:
     $$\text{Temperature} \leftarrow f(\text{DA}, \text{Arousal}, \text{Cortisol})$$
     $$\text{Top-}P \leftarrow g(\text{NE}, \text{Allostatic Load})$$
     $$\text{Min-}P \leftarrow h(\text{ACh}, \text{NE})$$
   - And in `01_foundations_and_architecture/03_systems_and_inference.md`, it injects a **system prompt micro-payload** (`<25 tokens`).
5. **Epistemic Verdict:**
   - The mechanistic interpretability monograph (`mechanistic_interpretability_and_steering.md`) describes an open-weights research paradigm (applicable to local LLaMA, Qwen, or Gemma instances).
   - Conflating this with the Polaris runtime operating over Claude 3.7 or Gemini 1.5 Pro is an architectural illusion. Sampling parameter tuning and prompt prepending share none of the mathematical guarantees (e.g., Fisher-information causal inner products, monosemantic feature clamping) detailed in the mechanistic monographs.

---

## 6. Actionable Exa Verification Queries

To independently verify or replicate these empirical boundaries using the Exa search engine, execute the following precise queries:

### Query Suite 1: Refusal Geometry & Dimensionality Debate
```text
Query 1.1: "The Geometry of Refusal in Large Language Models: Concept Cones" Wollschläger ICML 2025
Query 1.2: "Beyond I'm Sorry, I Can't: Dissecting Large-Language-Model Refusal" Prakash AAAI 2026
Query 1.3: "Refusal in Language Models Is Mediated by a Single Direction" Arditi "affine" OR "cone" OR "manifold"
Query 1.4: "Affine Concept Editing" Marshall Scherlis Belrose EleutherAI arXiv:2411.09003
```

### Query Suite 2: Valence-Arousal Subspace & Lexical Mediation
```text
Query 2.1: "Valence-Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control" Sun arXiv:2604.03147
Query 2.2: "How Emotion Shapes the Behavior of LLMs and Agents: A Mechanistic Study" "E-STEER" arXiv:2604.00005
Query 2.3: "lexical mediation" refusal compliance tokens unembedding matrix "valence" "arousal" Sun et al
Query 2.4: "Linear Representations of Sentiment in Large Language Models" Tigges "summarization motif" comma period
```

### Query Suite 3: Representation Engineering & Activation Addition Boundaries
```text
Query 3.1: "Representation Engineering: A Top-Down Approach to AI Transparency" Zou "Figure 17" emotion compliance
Query 3.2: "Activation Addition: Steering Language Models Without Optimization" Turner "Appendix Table 7" failed steering
Query 3.3: "Steering Llama 2 via Contrastive Activation Addition" Panickssery Rimsky ACL 2024 limitations
```

---

## 7. Strategic Recommendations for Corpus Correction

To restore empirical rigor to the Polaris corpus, apply the following four revisions:

1. **Explicit Architecture Decoupling:**
   - Partition the harness into two explicit tiers:
     - **Tier 1 (Black-Box Commercial APIs - Claude, GPT, Gemini):** Governed strictly by the dynamic sampling parameter engine ($T, \text{top-}p, \text{min-}p$) and structured interoceptive prompt micro-payloads. Excise all claims that this tier operates via latent forward hooks or weight surgery.
     - **Tier 2 (White-Box Local Inference - LLaMA-3.1, Qwen-3):** Governed by the PyTorch forward hook harness, directional ablation, and SAE feature clamping.
2. **Update Refusal Circuit Documentation:**
   - Incorporate the findings of Wollschläger et al. (ICML 2025) and Fafuła (2026). Acknowledge that refusal is mediated by a multi-directional concept cone, and that abliteration systematically impacts decision caution, optimism bias, and uncertainty calibration.
3. **Correct Attribution of VAD Eigenvectors:**
   - Remove the false attribution of $\mathbf{v}_V, \mathbf{v}_A, \mathbf{v}_D$ to Zou et al. (2023) in `information_theory_and_causal_emergence.md` line 462. Attribute continuous VAD latent steering correctly to Sun et al. (2026, arXiv:2604.03147 / arXiv:2604.00005).
4. **Clarify Exemplar Status of SAE Latents:**
   - Explicitly tag the latent IDs in `mechanistic_circuits_and_sae_latents.md` as pedagogical synthetic exemplars rather than measured empirical dictionary indices, preventing misrepresentation during external technical peer review.
