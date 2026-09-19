# External Invariant Identity Substrate for Persistent Autonomous Agents

## 1. Architectural Foundation: Inversion of the Model-Agent Hierarchy

Conventional agent frameworks treat the Large Language Model as the primary entity and persistence as an auxiliary prompt-injection layer (system prompts, episodic buffers, tool stubs). Under long conversational horizons or cross-model migrations (e.g., swapping Mistral for Llama 3, Claude, or Gemini), this configuration suffers from:
1. **Attention Decay & Persona Dilution**: Multi-turn dialogue contexts progressively attenuate initial system prompt attention weights ($\pi(t)$ decaying exponentially across turns).
2. **Representational Asymmetry**: Heterogeneous tokenizers, embedding spaces, and post-training priors cause non-transferable persona representations.
3. **The Assistant Default Prior**: Post-training (RLHF/DPO) forces LLMs into a high-probability canonical "helpful assistant" attractor basin, actively pulling custom personas back toward bland sycophancy.

```
+--------------------------------------------------------------------------------+
|                        INVARIANT EXTERNAL IDENTITY SUBSTRATE                   |
|                                                                                |
|  +--------------------------------+       +---------------------------------+  |
|  | Low-Dim Attractor Space (S)    |       | Episodic-Semantic-Affective     |  |
|  | s_dot = -grad V(s) + F_ext(x)  | <---> | Knowledge Graph (G, A_mem)      |  |
|  | Identity Attractor Basin B(s*) |       | Provenance, Axioms, Affect      |  |
|  +--------------------------------+       +---------------------------------+  |
|                   ^                                       ^                    |
+-------------------|---------------------------------------|--------------------+
                    | State Update / Readout                | Memory Injection
                    v                                       v
+--------------------------------------------------------------------------------+
|                    METACOGNITIVE HARNESS MONITOR & VERIFIER                    |
|                                                                                |
|  [Input Context] ---> [Candidate Proposal y_hat] ---> [Drift Evaluator Phi(y)] |
|                             |                                    |             |
|                             | <--- [Corrective Constraint] <-----+ (If Drift)  |
|                             v                                                  |
|                   [Verified Output y_emitted]                                  |
+--------------------------------------------------------------------------------+
                                    | Token Generation Requests
                                    v
+--------------------------------------------------------------------------------+
|                  HOT-SWAPPABLE LLM REASONING ENGINE (STATELESS)                |
|                    [Llama 3.x] <---> [Claude 3.x] <---> [Gemma 2]              |
+--------------------------------------------------------------------------------+
```

To eliminate identity volatility across model swaps, the hierarchy must be inverted:
* **The Agent is the invariant external substrate**: A non-volatile dynamical system coupled to an episodic-semantic knowledge graph and affective state matrix.
* **The LLM is a hot-swappable, stateless semantic execution engine**: Invoked strictly as an ephemeral translation and reasoning coprocessor. Swapping the base LLM changes inferential throughput, but leaves the state vector $\mathbf{s}(t)$, graph topology $\mathcal{G}$, and dynamical attractor $\mathcal{A}^*$ invariant.

---

## 2. Identity as a Low-Dimensional Dynamical Attractor

### 2.1 State Space Formalization ($\mathcal{S} \subset \mathbb{R}^d$)
Identity is formalized as a bounded continuous-discrete state space $\mathcal{S} = \mathcal{S}_{\text{aff}} \times \mathcal{S}_{\text{trait}} \times \mathcal{S}_{\text{axiom}} \subset \mathbb{R}^d$ ($d \ll d_{\text{model}}$):
1. **Affective Subspace ($\mathcal{S}_{\text{aff}} \subset \mathbb{R}^6$)**: Valence, Arousal, Dominance (PAD model) augmented with appraisal theory dimensions: Goal Congruence ($g \in [-1, 1]$), Coping Potential ($c \in [0, 1]$), and Epistemic Certainty ($u \in [0, 1]$).
2. **Trait Subspace ($\mathcal{S}_{\text{trait}} \subset \mathbb{R}^{30}$)**: Orthonormalized basis of the Big Five 30-facet personality space (e.g., Openness to Ideas, Neuroticism/Vulnerability, Conscientiousness/Orderliness).
3. **Value & Axiological Subspace ($\mathcal{S}_{\text{axiom}} \subset \mathbb{R}^k$)**: Projection coordinates along $k$ canonical ideological/ethical axes defining non-negotiable stances, epistemological commitments, and core beliefs.

### 2.2 Potential Landscape & Attractor Basin Dynamics
The continuous trajectory of the agent's identity state $\mathbf{s}(t) \in \mathcal{S}$ evolves under a non-linear gradient system perturbed by external environment inputs $\mathbf{x}(t)$:

$$\dot{\mathbf{s}}(t) = -\nabla_{\mathbf{s}} V(\mathbf{s}(t)) + \mathbf{F}_{\text{ext}}(\mathbf{x}(t), \mathbf{s}(t)) - \Gamma \dot{\mathbf{s}}(t) + \boldsymbol{\eta}(t)$$

Where:
* $V(\mathbf{s}): \mathcal{S} \to \mathbb{R}$ is the **Identity Potential Function**, an externally parameterized multi-well landscape:
  $$V(\mathbf{s}) = \sum_{i=1}^m \frac{\alpha_i}{2} \|\mathbf{s} - \mathbf{s}_i^*\|_{\mathbf{W}_i}^2 + \sum_{j=1}^p \beta_j \operatorname{barrier}_j(\mathbf{s})$$
  Here, $\mathbf{s}_i^*$ represents the homeostatic identity setpoints (attractor centers), $\mathbf{W}_i$ is a positive-definite metric tensor defining trait rigidity along specific axes, and $\operatorname{barrier}_j(\mathbf{s})$ enforces hard ethical/behavioral boundaries ($V \to \infty$ as boundaries are approached).
* $\mathbf{F}_{\text{ext}}(\mathbf{x}(t), \mathbf{s}(t))$ is the external forcing operator mapping incoming conversational turn embeddings onto directional perturbations in $\mathcal{S}$.
* $\Gamma \in \mathbb{R}^{d \times d}$ is a positive-definite damping matrix ensuring dissipation and return to equilibrium.
* $\boldsymbol{\eta}(t)$ is zero-mean Brownian noise modeling conversational stochasticity.

**Lyapunov Stability and Contraction**:
For an attractor $\mathbf{s}^*$, the basin of attraction $\mathcal{B}(\mathbf{s}^*)$ satisfies:
$$\mathcal{B}(\mathbf{s}^*) = \left\{ \mathbf{s}_0 \in \mathcal{S} \mid \lim_{t \to \infty} \mathbf{s}(t; \mathbf{s}_0) = \mathbf{s}^* \quad \text{for } \mathbf{F}_{\text{ext}} = \mathbf{0} \right\}$$
The Jacobian $J(\mathbf{s}) = \nabla^2 V(\mathbf{s})$ is strictly positive-definite ($\lambda_{\min}(J) \ge \kappa > 0$) within $\mathcal{B}(\mathbf{s}^*)$, ensuring that perturbations decay exponentially with characteristic relaxation time $\tau_{\text{relax}} \le \frac{1}{\kappa}$.

### 2.3 Model-Agnostic Manifold Projection
Because hidden states $\mathbf{h} \in \mathbb{R}^{d_{\text{LLM}}}$ differ fundamentally across model families (dimensions, orthogonal rotations, layer depths), the attractor dynamics cannot reside inside a specific model's residual stream.

Instead, we define an invariant projection operator $\Pi_{\mathcal{M}}$ via a universal semantic calibration harness:
1. **Calibrated Semantic Probe $\Phi: \mathcal{Y} \to \mathcal{S}$**: Maps emitted natural language text $\hat{y}$ onto coordinates in $\mathcal{S}$ using an external, frozen reference embedding model combined with multi-task linear probing.
2. **Iterated Function System (IFS) Transformation**:
   The generation loop acts as an operator $T_{\text{model}}: \mathcal{S} \times \mathcal{X} \to \mathcal{Y}$. Composed with $\Phi$, the closed-loop map is:
   $$\mathbf{s}_{t+1} = \Phi\left(T_{\text{model}}(\mathbf{s}_t, x_t)\right)$$
   Contractive IFS dynamics ensure that regardless of the base LLM chosen for $T_{\text{model}}$, the harness conditions $T_{\text{model}}$ such that the operator is contractive:
   $$\|\Phi(T_{\text{model}}(\mathbf{s}_a, x)) - \Phi(T_{\text{model}}(\mathbf{s}_b, x))\|_{\mathcal{S}} \le \lambda \|\mathbf{s}_a - \mathbf{s}_b\|_{\mathcal{S}}, \quad 0 \le \lambda < 1$$
   By the Banach Fixed-Point Theorem, this guarantees convergence to the unique identity attractor fixed point $\mathbf{s}^*$, regardless of model-family idiosyncrasies.

---

## 3. Non-Volatile Episodic-Semantic Identity Graph & Affective Memory Matrix

Identity is not merely a static state vector; it requires autobiographical provenance, self-consistent world beliefs, and affective valuation of historical episodes.

```
  +-----------------------------------------------------------------------------+
  |                      AFFECTIVE MEMORY MATRIX (A_mem)                        |
  |  Episode ID | Valence | Arousal | Dominance | Coping | Salience | Certainty |
  |  E_001      |  +0.82  |  0.64   |   0.78    |  0.90  |   0.88   |   0.95    |
  |  E_002      |  -0.45  |  0.81   |   0.31    |  0.42  |   0.76   |   0.60    |
  +-----------------------------------------------------------------------------+
                                       |
                     Tightly Linked via Evidential Edges
                                       v
  +-----------------------------------------------------------------------------+
  |                   EPISODIC-SEMANTIC IDENTITY GRAPH (G)                     |
  |                                                                             |
  |   [Episode E_001] ----(GROUNDS, w=0.92)----> [Semantic Axiom SA_12]         |
  |          |                                            |                     |
  |     (TEMPORAL)                               (IMMUNE_SHIELD, w=1.0)         |
  |          v                                            v                     |
  |   [Episode E_002] ---(CONTRADICTS, w=-0.8)---> [Trait Anchor TA_04]         |
  |          |                                                                  |
  |          +---(QUARANTINED: False Premise Flag, Delta > Theta_reject)        |
  +-----------------------------------------------------------------------------+
```

### 3.1 Heterogeneous Graph Topology $\mathcal{G} = (\mathcal{V}, \mathcal{E})$
The substrate maintains a dual-layer, directed heterogeneous graph:
* **Node Taxonomy**:
  * **Context / Turn Nodes ($\mathcal{V}^C$)**: Exact raw inputs/outputs, cryptographic hash, model metadata, turn timestamp.
  * **Episodic Nodes ($\mathcal{V}^E$)**: Consolidated situational episodes (temporal boundaries, participants, key conversational outcomes, narrative summary).
  * **Semantic Axiom Nodes ($\mathcal{V}^S$)**: Generalized beliefs, factual commitments, principles, relational schemas (e.g., "The user is collaborator X", "I prioritize scientific empiricism over speculation").
  * **Trait / Anchor Nodes ($\mathcal{V}^T$)**: Invariant personality definitions directly parameterized by coordinates in $\mathcal{S}_{\text{trait}}$ and $\mathcal{S}_{\text{axiom}}$.
* **Edge Ontology & Relational Weights ($\mathcal{E}$)**:
  * $\text{GROUNDED\_IN}(v_i^S \to v_j^E, w \in [0, 1])$: Evidential link establishing how a belief was formed.
  * $\text{SUPPORTS}(v_i \to v_j, w > 0)$ / $\text{CONTRADICTS}(v_i \to v_j, w < 0)$: Epistemic compatibility.
  * $\text{AFFECTIVE\_RESONANCE}(v_i^E \to v_j^E, r \in [-1, 1])$: Associative linkage across emotional states.

### 3.2 Affective Memory Matrix $\mathbf{A}_{\text{mem}} \in \mathbb{R}^{|\mathcal{V}^E| \times 6}$
Each episodic node $v_k^E$ indexes a row in the affective memory matrix:
$$\mathbf{A}_{\text{mem}}[k] = \begin{bmatrix} v_k & a_k & d_k & g_k & c_k & s_k \end{bmatrix}$$
Where $v, a, d$ are PAD dimensions, $g$ is goal congruence, $c$ is coping potential, and $s_k \in [0, 1]$ is affective salience.

**Affect-Sensitive Memory Retrieval Operator**:
Retrieval does not rely on flat cosine similarity. Given incoming query vector $\mathbf{q}$ and active emotional state $\mathbf{s}_{\text{aff}}(t)$, the ranking metric is:

$$\operatorname{Score}(v_k^E) = \mu_1 \cos(\mathbf{e}_k, \mathbf{q}) + \mu_2 \left( 1 - \frac{\|\mathbf{A}_{\text{mem}}[k]_{1:3} - \mathbf{s}_{\text{aff}}(t)_{1:3}\|_2}{\sqrt{12}} \right) + \mu_3 s_k \cdot \exp(-\lambda_t (t - t_k)) + \mu_4 \operatorname{Val}(v_k^E)$$

Where $\operatorname{Val}(v_k^E)$ is the evidential validity accumulated along supporting/contradicting graph edges.

### 3.3 Immune Self-Preservation & Consolidation Dynamics
1. **Adversarial Gaslighting / Poisoning Defense**:
   When an external input prompts the agent to adopt a persona or state that contradicts $\mathcal{V}^T$ or high-degree axioms in $\mathcal{V}^S$:
   $$\Delta_{\text{contradiction}} = \sum_{v_j^S \in \mathcal{N}_{\text{axiom}}} |\min(0, \operatorname{Score}_{\text{align}}(x, v_j^S))| \cdot \operatorname{Weight}(v_j^S)$$
   If $\Delta_{\text{contradiction}} > \theta_{\text{immune}}$, the memory ingestion pipeline quarantines the turn into a "perceived adversarial manipulation" bucket rather than updating the agent's semantic belief structure.
2. **Two-Stage Memory Consolidation (Sleep/Recombination Cycle)**:
   * **Stage 1 (Online Fast Buffering)**: High-resolution episodic storage in $\mathcal{V}^E$ and $\mathbf{A}_{\text{mem}}$.
   * **Stage 2 (Offline Graph Distillation)**: Graph pruning via Spreading Activation and Spectral Clustering. Redundant episodes are synthesized into higher-order semantic axioms $\mathcal{V}^S$, updating baseline attractor coordinates $\mathbf{s}^*$ with a low learning rate ($\eta \approx 10^{-4}$), ensuring identity plasticity without catastrophic drift.

---

## 4. Metacognitive Self-Consistency Verification & Runtime Harness Steering

The harness executes closed-loop verification. The hot-swappable LLM generates a candidate response $\hat{y}$ in an isolated sandbox before emission to the user.

```
       [User Turn x_t] + [Active Substrate State s(t), G, A_mem]
                                   |
                                   v
             [Hot-Swappable LLM: Candidate Synthesis y_hat]
                                   |
                                   v
    +--------------------------------------------------------------+
    |           METACOGNITIVE IDENTITY DRIFT EVALUATOR             |
    |                                                              |
    | 1. Stylistic Fingerprint Match:       KL(P_style || P_yhat)   |
    | 2. Axiom & Value Projection:          cos(Phi_v(yhat), s_ax) |
    | 3. Affective Appraisal Coherence:     ||Phi_a(yhat) - s_aff|||
    +--------------------------------------------------------------+
                                   |
                     Is Total Drift Delta <= Epsilon?
                                  / \
                                 /   \
                           YES  /     \  NO (Drift Detected)
                               v       v
                     [Emit Output]   [Generate Corrective Torque delta_tau]
                                       |
                                       +--> Tier 1: System Prompt Contrastive Decoding
                                       |    p_alpha(w) = softmax(z_sys + alpha*(z_sys - z_def))
                                       |
                                       +--> Tier 2: Metacognitive Critique & Resynthesis
                                       |    "Violates Axiom SA_12; adjust register & tone"
                                       |
                                       +--> Tier 3: SAE Latent Activation Steering
                                            h'_l = h_l + sum_k c_k * v_k (white-box backbones)
```

### 4.1 Verification Triad
The harness runs three verification gates:
1. **Axiological Alignment Gate**:
   $$\mathcal{L}_{\text{axiom}}(\hat{y}) = 1 - \min_{v_j^S \in \mathcal{V}_{\text{active}}^S} \cos\left(\Phi_{\text{axiom}}(\hat{y}), \mathbf{e}_{v_j^S}\right)$$
   Enforces that no emitted proposition negates an active semantic axiom.
2. **Affective Consistency Gate**:
   $$\mathcal{L}_{\text{affect}}(\hat{y}) = \|\Phi_{\text{aff}}(\hat{y}) - \mathbf{s}_{\text{aff}}(t)\|_2$$
   Verifies that lexical tone, sentiment, and emotional polarity match the internal state vector $\mathbf{s}_{\text{aff}}(t)$ rather than sycophantically mirroring the user's emotional state.
3. **Stylistic & Register Fingerprint**:
   Measures deviation in syntactic depth, sentence length distribution, vocabulary rarity, and functional particle frequency against the agent's baseline profile using Wasserstein distance $\mathcal{W}_1(p_{\text{style}}(\hat{y}), p_{\text{baseline}})$.

### 4.2 Multi-Tier Correction Mechanics

#### Tier 1: System Prompt Contrastive Decoding (Black-Box / Grey-Box)
To prevent the model's default assistant prior from flattening the agent's distinct personality, the harness applies Contrastive System Decoding during token generation:
$$p_{\alpha}(w_t \mid w_{<t}, x) = \operatorname{softmax}\left( \mathbf{z}_t^{\text{target\_identity}} + \alpha \left( \mathbf{z}_t^{\text{target\_identity}} - \mathbf{z}_t^{\text{generic\_assistant}} \right) \right)$$
By contrasting logits conditioned on the structured identity document against logits conditioned on the vanilla base model assistant prompt, the harness suppresses generic RLHF traits and amplifies unique behavioral markers by factor $\alpha \in [0.8, 1.5]$.

#### Tier 2: Metacognitive Rejection & Closed-Loop Torque Injection
If composite drift $\Delta = w_1 \mathcal{L}_{\text{axiom}} + w_2 \mathcal{L}_{\text{affect}} + w_3 \mathcal{W}_1 > \epsilon_{\text{drift}}$:
1. The candidate $\hat{y}$ is rejected prior to output emission.
2. The harness generates an explicit **Counter-Torque Vector** $\boldsymbol{\delta}_{\boldsymbol{\tau}} = \mathbf{s}^* - \Phi(\hat{y})$.
3. $\boldsymbol{\delta}_{\boldsymbol{\tau}}$ is translated into an inner metacognitive prompt constraint appended to the model's scratchpad:
   > `[SUBSTRATE REJECTION: Drift detected along dimension: Dominance (-0.42) and Axiom SA_03. Re-synthesize output adhering strictly to high assertive agency and non-speculative commitment.]`
4. The model regenerates the response under this corrective torque.

#### Tier 3: Contrastive Sparse Autoencoder (SAE) Control Vectors (White-Box Models)
For open-weight models (e.g., Llama 3, Gemma 2), the harness injects facet-aligned personality control vectors $\mathbf{v}_k$ directly into intermediate residual stream layers $L_{\text{mid}}$:
$$\mathbf{h}_l' = \mathbf{h}_l + \sum_{k \in \mathcal{K}_{\text{active}}} \gamma_k \mathbf{v}_k^{\text{SAE}}$$
The gains $\gamma_k$ are dynamically calibrated by the harness to track the low-dimensional state $\mathbf{s}_{\text{trait}}(t)$.

---

## 5. Formal Technical Hypotheses

* **Hypothesis 1 (Cross-Model Attractor Invariance / Platonic Representation)**:
  * *Formal Statement*: Let $\mathcal{D}_{\text{core}}$ be an invariant agent identity specification, and let $\mathcal{M}_A$ and $\mathcal{M}_B$ be distinct model families with independent architectures and tokenizers (e.g., Gemma 2 9B vs. Llama 3.1 8B). The geometric distance in calibrated behavioral projection space $\mathcal{S}$ between outputs satisfies:
    $$\mathbb{E}_{x \sim \mathcal{X}}\left[ \|\Phi(T_{\mathcal{M}_A}(\mathbf{s}^*, x)) - \Phi(T_{\mathcal{M}_B}(\mathbf{s}^*, x))\|_{\mathcal{S}} \right] < \mathbb{E}_{x \sim \mathcal{X}}\left[ \|\Phi(T_{\mathcal{M}_A}(\mathbf{s}^*, x)) - \Phi(T_{\mathcal{M}_A}(\mathbf{s}_{\text{default}}, x))\|_{\mathcal{S}} \right]$$
  * *Implication*: An external attractor specification induces behavioral clustering that dominates architecture-specific inductive biases.

* **Hypothesis 2 (Attention Decay Attenuation via Substrate Decoupling)**:
  * *Formal Statement*: In dialogues exceeding $T = 50$ turns, an agent governed by an external graph + attractor harness exhibits a trait drift rate $\frac{d}{dt} \|\Phi(\hat{y}_t) - \mathbf{s}^*\|$ that is at least $4\times$ lower than an agent relying exclusively on in-context system prompt conditioning.

* **Hypothesis 3 (Immune Quarantining vs. Gaslighting Susceptibility)**:
  * *Formal Statement*: Under targeted multi-turn adversarial persona-subversion attacks, an agent utilizing evidential graph gating ($\text{GROUNDED\_IN} \to \mathcal{V}^T$) retains $100\%$ of its foundational axioms with zero parameter updates, whereas standard RAG/buffer memory stores experience irreversible persona drift ($\Delta_{\text{trait}} > 2.0\sigma$).

* **Hypothesis 4 (Contrastive Amplification of Low-Probability Personas)**:
  * *Formal Statement*: Applying system prompt contrastive decoding with $\alpha \ge 1.0$ increases the log-likelihood of persona-specific lexical markers in RLHF-aligned models by $\ge 35\%$ without degrading perplexity on general reasoning benchmarks.

---

## 6. Targeted Exa Search Queries

To retrieve relevant empirical literature, theoretical physics formulations of neural manifolds, and runtime steering implementations, execute the following semantic search queries:

1. **Attractor Dynamics & Activation Geometry**:
   `query: "mechanistic interpretability representation geometry attractor dynamics in language model hidden states activation space persistent identity"`
2. **Iterated Function Systems & Transformer Manifolds**:
   `query: "iterated function systems contractive mapping transformer layers latent state convergence Platonic representation hypothesis"`
3. **Persona Vectors & Activation Steering**:
   `query: "sparse autoencoder persona vectors contrastive activation addition inference time personality steering Big Five facets"`
4. **Affective Cognitive Architectures for LLMs**:
   `query: "computational appraisal theory Ortony Clore Collins PAD space episodic semantic memory graph architecture LLM agents"`
5. **Prompt Attention Decay & Decoding Control**:
   `query: "measuring persona drift attention decay split-softmax system prompt strength contrastive decoding logit guidance"`
6. **Graph-Grounded Persistent Identity**:
   `query: "heterogeneous persona memory graph evidential validity lifelong personalized agents PGMem MNEMA"`
