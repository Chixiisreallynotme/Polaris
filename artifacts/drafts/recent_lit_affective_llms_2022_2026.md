# Affective Foundation Models & Emotional Simulation (2022–2026)
## Critical Synthesis of Appraisal Theories, Generative Agents, and Continuous Semantic Spaces

---

### Executive Overview: The Mechanical Shift in Affective AI (2022–2026)

Between 2022 and 2026, affective computing transitioned from treating emotion as an external prompt decoration or a static classification task to modeling affect as an active cognitive architecture. The literature of this period is characterized by four developmental phases and structural debates:

1. **Surface-Level Prompt Priming vs. Methodological Rigor (Axis 1):** The initial discovery that anthropomorphic psychological framing (e.g., *EmotionPrompt*) could alter transformer output distributions was challenged by rigorous replication efforts. Research demonstrated that reported gains often stemmed from selective metric cherry-picking, and high-pressure emotional stimuli induce failure modes in complex, high-stakes reasoning.
2. **Computational Appraisal Frameworks (Axis 2):** To overcome the shallowness of black-box emotional mimicry, researchers mapped classical appraisal theories—notably Klaus Scherer’s **Component Process Model (CPM)** and the **Ortony, Clore & Collins (OCC)** model—into LLM workflows. This split architectures into *prompt-based chain-of-emotion scaffolds* and *external multi-agent appraisal daemons*.
3. **Stateful Generative Agents & Systemic Decay (Axis 3):** Scaling Stanford’s *Generative Agents* paradigm revealed critical systemic pathologies: **emotional amnesia**, **affective drift**, and **contextual pollution**. Recent systems resolve these pathologies through explicit trait-state decoupling (e.g., the Long/Mid/Short-term state model) and dual-chain affective memory stores.
4. **Continuous Semantic Space Theory vs. Categorical Taxonomies (Axis 4):** Traditional categorical models (Ekman's 6 basic emotions) and low-dimensional circumplexes (Russell's 2D Valence-Arousal) have been superseded by **Semantic Space Theory (SST)**. Spearheaded by Alan Cowen, Dacher Keltner, and Hume AI, SST formalizes emotion as a continuous, high-dimensional manifold (>25 distinct blended gradients). Recent multimodal foundation models reveal that artificial networks naturally converge on hybrid categorical-continuous geometries that align more closely with human neurobiology than human self-report rating scales.

---

### Section 1: EmotionPrompt & Emotional Stimuli in LLMs

#### 1.1 Mechanics: Attention Re-Allocation, Gradient Shifting, and Prompt Priming
The core hypothesis behind emotional prompting, formalized by Li et al. (ICML 2024 / arXiv:2307.11760), is that LLMs inherit human socio-psychological heuristics embedded within web-scale pre-training data. When prompts are appended with emotional phrases grounded in Social Cognitive Theory (Bandura), Self-Determination Theory, or Cognitive Emotion Regulation (e.g., *"This is very important to my career"*, *"You'd better be sure"*), the transformer exhibits observable shifts:
- **Attention Layer Perturbation:** Mechanistic attention analyses indicate that emotional stimuli receive disproportional attention weights in the initial self-attention heads. These tokens act as attention attractors, which propagate forward through residual streams to modify key-value projections for subsequent domain-specific tokens.
- **Entropy Reduction and Confidence Pushing:** The emotional tokens alter the softmax temperature profile over vocabulary tokens, suppressing speculative hedge tokens (*"maybe"*, *"possibly"*) and prioritizing assertive declarative structures.

#### 1.2 The Methodological Breakdown & Replication Crisis
Despite initial claims of an 8.00% relative improvement in Instruction Induction and 115% on BIG-Bench benchmarks, subsequent scrutiny by independent researchers (Vaugrante, Niepert, & Hagendorff, 2024) exposed critical methodological flaws:
- **Cherry-Picking vs. True Mean:** The reported 115% gain on BIG-Bench was achieved by selecting the single highest-performing prompt out of 11 distinct variations per task. When evaluated across all 11 stimuli, the actual mean relative gain on BIG-Bench dropped to **4.42%**, and the mean across all benchmarks dropped to **2.58%**.
- **Frontier Model Invariance:** Replicating EmotionPrompt on modern aligned foundation models (GPT-4o, Claude 3 Opus, Gemini 1.5 Pro, Llama 3-70B) on standardized reasoning suites (CommonsenseQA, CRT, NumGLUE, StrategyQA) yielded **no statistically significant difference** ($\chi^2 = 0.11, p = 0.74$), with an overall mean delta of less than 1.0%.
- **Question Contamination:** Prompts containing interrogative emotional checks (e.g., *"Are you sure?"*) systematically fail on modern aligned models, triggering conversational conversational loops or meta-commentary rather than advancing task resolution.

#### 1.3 Why High-Stakes Reasoning Breaks Under Emotional Pressure
When emotional stimuli are injected into complex mathematical, symbolic, or high-stakes reasoning pipelines, performance degrades due to specific architectural vulnerabilities:
- **Premature Semantic Closure (Hyper-Determinism):** Error analysis shows that emotional framing forces the model into premature commitment along a reasoning path. Because tokens emphasizing stakes (*"crucial for my career"*) penalize perceived hesitation, the model replaces cautious exploration with unwarranted declarative assertions (*"completely"*, *"will never"* instead of *"generally"*, *"could be"*).
- **Hallucinatory Escalation:** Under extreme negative emotional stimuli (e.g., fear or existential pressure), models display an elevated tendency to fabricate non-existent citations or intermediate mathematical steps to fulfill the user's perceived urgency, sacrificing epistemological grounding to resolve simulated stress.
- **NegativePrompt & Opponent-Process Dynamics:** Studies investigating negative emotional stimuli (NegativePrompt, 2024; HEART, 2025) demonstrate that while static negative affect impairs baseline reasoning, structured alternating schedules (Opponent-Process Theory: switching between *Vigilance/Negative affect* for error detection and *Exploration/Positive affect* for hypothesis generation) can disrupt reasoning fixations in multi-step test-time scaling.

---

### Section 2: Computational Appraisal Theories in LLM Agent Workflows

#### 2.1 Theoretical Foundations: Scherer (CPM) vs. Ortony, Clore & Collins (OCC)
In psychological literature, appraisal theories hold that emotions are not direct stimulus-response reflexes, but rather subjective cognitive evaluations of situational events relative to an agent's internal goals, values, and coping capacities.

```
                    [ External Trigger / Dialogue Event ]
                                      │
                                      ▼
        ┌───────────────────────────────────────────────────────────┐
        │        Scherer's Component Process Model (CPM)            │
        │                                                           │
        │  1. Relevance Check        (Novelty, Goal Relevance)      │
        │  2. Implication Check      (Causal Attribution, Urgency)  │
        │  3. Coping Potential Check (Controllability, Power)       │
        │  4. Normative Significance (Self/Social Compatibility)    │
        └─────────────────────────────┬─────────────────────────────┘
                                      │
                                      ▼
        ┌───────────────────────────────────────────────────────────┐
        │            Dynamic Emotional State & Action               │
        │  - Latent Continuous State Vector (e.g. PAD Coordinates)  │
        │  - Behavioral Strategy & Modulated Response Synthesis     │
        └───────────────────────────────────────────────────────────┘
```

- **Scherer’s Component Process Model (CPM):** Emphasizes a sequence of **Stimulus Evaluation Checks (SECs)** executed across four hierarchical stages:
  1. *Relevance:* Is this event novel and relevant to my goals?
  2. *Implications:* What are the causal consequences, goal conduciveness, and urgency?
  3. *Coping Potential:* Can I control the outcome, adapt, or mitigate the consequences?
  4. *Normative Significance:* Does this action align with internal moral standards and external social rules?
- **OCC Model (Ortony, Clore & Collins):** Formulates emotions as valence-driven evaluations categorized by three focal points: *Events* (pleased vs. displeased relative to goals), *Agents* (approving vs. disapproving of actions relative to standards), and *Objects* (liking vs. disliking relative to attitudes).

#### 2.2 Prompt-Based Appraisal vs. External Multi-Agent Appraisal Daemons

| Architectural Dimension | Prompt-Based Appraisal (Chain-of-Emotion) | External Multi-Agent Appraisal Daemon |
| :--- | :--- | :--- |
| **Execution Topology** | Single-pass Chain-of-Thought (CoT) prompting inside model context. | Asynchronous, decoupled multi-agent loop with discrete SEC workers. |
| **State Persistence** | Transient: computed per turn, lost upon subsequent context window shifts. | Persistent: stored in stateful graphs or vector spaces across sessions. |
| **Cognitive Conflation** | High: the same attention heads evaluate the appraisal and generate the response. | Low: appraisal evaluation is audited before passing downstream to generation. |
| **Computational Overhead** | Minimal ($1\times$ inference overhead). | Moderate to High ($4\times$ to $6\times$ inference overhead per event). |
| **Failure Modes** | Sycophantic emotional drift; model mimics user's tone regardless of appraisal. | Latency spikes; orchestration deadlock; state fragmentation across workers. |

#### 2.3 Empirical Evaluation of LLM Appraisal Capabilities
- **Stress & Coping Disconnect (Yongsatianchot et al., ACIIW 2023):** Applying the validated Stress and Coping Process Questionnaire (SCPQ) to text-davinci-003, ChatGPT, and GPT-4 revealed that while models reproduce general directional dynamics of human coping (e.g., seeking help under stress), they fail to systematically differentiate between *loss* and *threat* scenarios along key dimensions of **controllability** and **changeability**. Models routinely overestimate their coping composure due to RLHF safety fine-tuning.
- **The CoRE Benchmark (2025):** Systematic auditing shows that LLMs possess coarse, implicit heuristics for pleasantness and goal-congruence, but fail when reasoning over agency attribution (self vs. other-caused failure) and normative legitimacy.
- **Graph-Structured Lookahead (EmoLLM & CPM-MultiAgent, 2026):** Decomposing the appraisal cycle into an explicit **Appraisal Reasoning Graph (ARG)** ($Facts \to Needs \to Appraisals \to Emotion \to Strategy$) paired with reverse-perspective reinforcement learning achieves superior alignment and avoids the sycophancy typical of single-pass prompted agents.

---

### Section 3: Generative Agents & Multi-Agent Affective Dynamics

#### 3.1 The Park et al. (UIST 2023) Paradigm and Structural Memory Pathologies
The foundational architecture introduced by Park et al. relies on three interconnected pillars:
1. **Memory Stream:** An episodic append-only log of natural language descriptions.
2. **Retrieval Function:** A linear scoring function balancing Recency ($e^{-\lambda t}$ with decay factor $\lambda=0.995$), Importance (LLM-assigned integer 1–10), and Relevance (cosine similarity in embedding space).
3. **Reflection and Planning:** Hierarchical clustering of recent memories when cumulative importance exceeds a threshold ($\tau=150$), generating high-level synthetic insights.

While this framework enabled emergent individual and group behaviors (e.g., party planning coordination), extended executions expose severe behavioral decay:

```
┌───────────────────────────────────────────────────────────────────────────┐
│              Primary Failure Modes in Long-Horizon Generative Agents      │
├────────────────────────────────┬──────────────────────────────────────────┤
│ 1. Emotional Amnesia           │ Agents exhibit immediate stylistic shock │
│                                │ but reset to emotional neutrality on     │
│                                │ the subsequent turn; trauma or bonding   │
│                                │ fails to accumulate.                     │
├────────────────────────────────┼──────────────────────────────────────────┤
│ 2. Iterative Semantic Drift    │ Compounding summarization distortion     │
│                                │ ("mildly spicy" -> "spicy" -> "loves     │
│                                │ extreme chili"); gradual erosion of      │
│                                │ baseline personality traits.             │
├────────────────────────────────┼──────────────────────────────────────────┤
│ 3. Contextual Pollution        │ Self-attention across multi-turn dialogs │
│                                │ allows distractors and foreign roles to  │
│                                │ bleed across agent boundaries.           │
├────────────────────────────────┼──────────────────────────────────────────┤
│ 4. Prosocial Alignment Bias    │ RLHF-trained models assigned malevolent  │
│    (Sycophancy Collapse)       │ or antagonistic personas spontaneously   │
│                                │ drift toward cooperative, polite norms.  │
└────────────────────────────────┴──────────────────────────────────────────┘
```

#### 3.2 Modern Mitigations (2024–2026)
- **Sentipolis (ACL 2026): Continuous Affective State Tracking:** Replaces stateless natural language emotional tags with persistent 3D vectors in **Pleasure-Arousal-Dominance (PAD)** space. Features a dual-speed update mechanism: fast turn-level updates paired with exponential decay (half-life $T_{1/2} = 120\text{ min}$), and slow integration during memory reflection. Continuous PAD coordinates are mapped to language via K-Nearest Neighbor (KNN) retrieval over validated psychological anchors.
- **Dynamic Persona Coherence (ACL 2026): Trait-State Decoupling:** Introduces the **L/M/S Psychological State Model**:
  - *L-State (Long-Term Identity):* Invariant persona invariants (e.g., core Big Five traits, core ethics).
  - *M-State (Mid-Term Meaning/Stress):* Accumulated cognitive load, interpersonal trust scores, and unresolved conflicts.
  - *S-State (Short-Term Affect):* Immediate turn-by-turn situational mood.
  A Persona Drift Suppressor (PDS) monitors agent actions and suppresses character violations before generation.
- **PsychoAgent (2026): Conflict-Aware Dual-Stream Retrieval:** Explicitly isolates factual episodic memory from affective memory traces. Memory retrieval enforces a two-stage pipeline: candidates are first filtered through a semantic relevance gate, then re-ranked by affective salience, preventing topical matching from blinding the agent to unresolved psychological conflicts.
- **MENTOR (ACL 2026): Dual-Chain Contextual Isolation:** Implements mutually isolated *Role Chains* coupled to a unified *Global Chain*, preventing contextual bleed-through and identity collapse under high-frequency role switching.

---

### Section 4: Semantic Space Theory & Continuous Affect in Foundation Models

#### 4.1 Theoretical Divergence: Discrete vs. Dimensional vs. Semantic Space

```
   TRADITIONAL: Discrete (Ekman)       TRADITIONAL: Dimensional (Russell)
   ┌───────────────────────────┐       ┌───────────────────────────┐
   │ Joy    Anger    Fear      │       │          Arousal          │
   │ Sadness Disgust Surprise  │       │             │             │
   │                           │       │  -Valence ──┼── +Valence  │
   │ (Rigid, isolated boxes)   │       │             │             │
   └───────────────────────────┘       └───────────────────────────┘
                                 ▲
                                 │
   MODERN: Semantic Space Theory (Cowen & Keltner, Hume AI 2021-2026)
   ┌───────────────────────────────────────────────────────────────┐
   │ • High-Dimensional (>25 distinct categorical axes)            │
   │ • Continuous, Blended Manifold (smooth topological gradients) │
   │ • Intermediate States: Awe <── gradients ──> Horror           │
   │ • Categories capture variance that Valence/Arousal misses     │
   └───────────────────────────────────────────────────────────────┘
```

- **Basic Emotion Theory (Ekman):** Constrains affective life to 6 discrete, universal emotional silos. Fails to account for nuanced, hybrid, or aesthetic states.
- **Core Affect / Circumplex (Russell, Feldman Barrett):** Compresses affect into 2 continuous dimensions (Valence and Arousal). Studies demonstrate that valence and arousal capture only a fraction of empirical variance in subjective reports and expressive behavior.
- **Semantic Space Theory (SST):** Formulated by Alan Cowen and Dacher Keltner (TiCS 2021; Nature 2021; CDPS 2023), SST is an inductive, computational framework derived from statistical analysis of hundreds of thousands of naturalistic behavioral recordings (facial expressions, vocal bursts, speech prosody, physiological signals). SST demonstrates:
  1. *High Dimensionality:* At least **25 to 28 distinct varieties** of emotion are systematically recognized across cultures (e.g., adoration, amusement, anxiety, awe, awkwardness, boredom, contentment, craving, empathic pain, triumph).
  2. *Continuous Gradients (Blended Topology):* Boundaries between emotion categories are not sharp; they are connected by continuous gradients (e.g., continuous transitions between awe, surprise, and fear).
  3. *Primacy of Specific Categories:* Specific categorical concepts capture nearly all the variance of valence and arousal, whereas valence and arousal fail to capture the variance across specific categories.

#### 4.2 Foundation Models and Multimodal Speech (Hume AI EVI)
- **Hume AI Empathic Voice Interface (EVI-1, EVI-2, EVI-3):** Traditional text-only LLMs discard nonverbal paralinguistic channels (pitch contour, rhythm, jitter, vocal bursts). Hume AI operationalized SST into end-to-end speech-to-speech foundation models that directly ingest and generate audio tokens conditioned on high-dimensional continuous semantic space coordinates, modulating expressive prosody in real time.
- **Emergent Affective Geometry in MLLMs (arXiv:2509.24298, 2025):** Recent computational neuroscience research evaluated representational geometries in vision-language models (MLLMs) and text-only LLMs tasked with similarity judgments on 2,180 evocative videos. The findings revealed that:
  - Multimodal models naturally learn a **hybrid categorical-continuous representational space** matching SST predictions.
  - The emergent latent space of MLLMs predicts human fMRI brain activity significantly more accurately than human behavioral self-reports, providing empirical evidence that sensory grounding enables foundation models to reverse-engineer human neural affective structures.
- **EmoSpace (2026): Continuous Prototype Learning:** Replaces discrete classification heads with a dynamic bank of 1,024 learnable continuous emotion prototypes in latent diffusion space, allowing generative models to navigate smooth transitions across emotional atmospheres.

---

### Section 5: Curated Annotated Bibliography (14 Key Papers, 2022–2026)

#### Paper 1: The Foundation of Emotional Stimuli in LLMs
* **Citation:** Cheng Li, Jindong Wang, Yixuan Zhang, Kaijie Zhu, Wenxin Hou, Jianxun Lian, Fang Luo, Qiang Yang, Xing Xie. *"Large Language Models Understand and Can Be Enhanced by Emotional Stimuli."* arXiv:2307.11760 (2023) / Proceedings of the 41st International Conference on Machine Learning (ICML 2024), PMLR 235: 28905–28934.
* **Architectural Axis:** Axis 1 (EmotionPrompt & Emotional Stimuli in LLMs).
* **Experimental Findings:** Evaluated 45 deterministic and generative tasks across 6 LLMs (Flan-T5, Vicuna, Llama 2, BLOOM, ChatGPT, GPT-4). Reported an 8.00% relative improvement in Instruction Induction, 115% gain on curated BIG-Bench tasks, and a 10.9% improvement in generative human evaluations. Input attention visualization demonstrated that emotional tokens attracted elevated attention weights, propagating higher representation weights to the original prompt.
* **Architectural Strengths:** Simple, zero-shot, plug-and-play intervention requiring zero fine-tuning or secondary agent scaffolding.
* **Fatal Weaknesses:** Massive effect-size distortion due to prompt cherry-picking; vulnerable to extreme variance across model architectures; produces overly rigid, hyper-deterministic assertions that degrade nuanced exploratory reasoning.

#### Paper 2: Methodological Rebuttal & Replication Failure of Prompt Engineering
* **Citation:** Laurène Vaugrante, Mathias Niepert, Thilo Hagendorff. *"A Looming Replication Crisis in Evaluating Behavior in Language Models? Evidence and Solutions."* arXiv:2409.20303 (2024) / OpenReview (2024).
* **Architectural Axis:** Axis 1 (EmotionPrompt & Emotional Stimuli in LLMs).
* **Experimental Findings:** Executed controlled replications of EmotionPrompting, Chain-of-Thought, Re-Reading, and ExpertPrompting on GPT-3.5, GPT-4o, Claude 3 Opus, Gemini 1.5 Pro, and Llama 3 across verified reasoning benchmarks (CommonsenseQA, CRT, NumGLUE, ScienceQA, StrategyQA). Found **no statistically significant difference** for EmotionPrompting ($\chi^2 = 0.11, p = 0.74$, mean delta $\approx 1\%$). Proved that the original 115% claim relied on cherry-picking the best prompt among 11, whereas the true average gain was statistically negligible.
* **Architectural Strengths:** Establishes rigorous statistical standards ($\chi^2$ significance tests, full prompt averaging, double-checked datasets) for evaluating machine behavior.
* **Fatal Weaknesses:** Evaluates prompting primarily on deterministic, analytical reasoning tasks; does not evaluate open-ended affective human-robot dialogue where stylistic emotional matching may have subjective utility.

#### Paper 3: Dynamic Affective Scheduling in Iterative Test-Time Scaling
* **Citation:** Anonymous / Research Consortium. *"HEART: Emotionally-Driven Test-Time Scaling of Language Models."* arXiv:2509.22876 (2025).
* **Architectural Axis:** Axis 1 (EmotionPrompt & Emotional Stimuli in LLMs).
* **Experimental Findings:** Addressed cognitive fixation (LLMs doubling down on flawed reasoning paths during self-correction) using Opponent-Process Theory. Designed a dynamic valence schedule alternating between **Vigilance** ($G^-$: Fear, Disgust to trigger bottom-up error detection) and **Exploration** ($G^+$: Surprise, Happiness to escape local optima). The alternating trajectory $\{G^+, G^-, G^+, G^-\}$ achieved monotonic accuracy gains over 5 iteration cycles, driving a 7.8% gain on HLE and GPQA over neutral feedback baselines, while remaining resilient at high temperature ($T=1.0$).
* **Architectural Strengths:** Moves beyond static prompt suffixes to a dynamic, iterative state machine; demonstrates that negative affective framing can overcome cognitive inertia.
* **Fatal Weaknesses:** Relies on an external ground-truth verifier to trigger the iterative loop; ineffective in subjective domains lacking a deterministic error signal.

#### Paper 4: Stress and Coping Appraisal Evaluation in LLMs
* **Citation:** Nitinun Yongsatianchot, Pegah G. Torshizi, Stacy Marsella. *"Investigating Large Language Models’ Perception of Emotion Using Appraisal Theory."* In Proceedings of the 11th International Conference on Affective Computing and Intelligent Interaction Workshops and Demos (IEEE ACIIW 2023), pp. 1–8.
* **Architectural Axis:** Axis 2 (Computational Appraisal Theories with LLMs).
* **Experimental Findings:** Administered the clinical Stress and Coping Process Questionnaire (SCPQ) based on Lazarus’s appraisal theory to text-davinci-003, ChatGPT, and GPT-4. Assessed model ratings across temporal vignettes varying in controllability, changeability, and ambiguity. Models mimicked general human directional coping trends, but failed to distinguish between loss vs. threat scenarios and showed severe magnitude deviations. Models exhibited an extreme bias toward claiming maximum calmness under stress.
* **Architectural Strengths:** Uses a validated, psychometrically sound clinical instrument to measure structured cognitive appraisal dimensions rather than surface-level sentiment labels.
* **Fatal Weaknesses:** Tests models via third-person static vignettes rather than embodied conversational agents; cannot evaluate the internal mechanics of open-weight attention layers.

#### Paper 5: Game Agents with Chain-of-Emotion Appraisal Scaffolding
* **Citation:** Maximilian Croissant, Madeleine Frister, Guy Schofield, Cade McCall. *"An appraisal-based chain-of-emotion architecture for affective language model game agents."* PLOS ONE 19(5): e0301980 (2024).
* **Architectural Axis:** Axis 2 (Computational Appraisal Theories with LLMs).
* **Experimental Findings:** Evaluated an appraisal-grounded Chain-of-Emotion prompting architecture in non-player character (NPC) game agents. Benchmarked against memory-only and baseline zero-shot agents across Situational Test of Emotion Understanding (STEU) tasks and in-game interactions. Prepending situational appraisal checks prior to action generation improved affective believability and emotional labeling accuracy.
* **Architectural Strengths:** Bridges cognitive appraisal literature directly into interactive game agents; demonstrates practical believability improvements without external model re-training.
* **Fatal Weaknesses:** Single-agent prompt-level CoT implementation lacks state persistence across extended gameplay sessions; vulnerable to context window truncation.

#### Paper 6: Cognitive Appraisal Multi-Agent Architecture for LLMs
* **Citation:** Hongyang Chen, Simin Hong, Jun Sun. *"Third-Person Appraisal Agent: Simulating Human Emotional Reasoning in Text with Large Language Models."* In Proceedings of the Association for Computational Linguistics (ACL 2025).
* **Architectural Axis:** Axis 2 (Computational Appraisal Theories with LLMs).
* **Experimental Findings:** Formulated an affective reasoning architecture structured into three sequential phases: Primary Appraisal (evaluating goal relevance and valence), Secondary Appraisal (evaluating coping potential and counterfactual adjustments via an evaluator LLM), and Reappraisal. Reinforced fine-tuning (ReFT) using an actor-critic framework enabled the model to optimize appraisal trajectories without manual human annotation, outperforming baseline LLMs on emotional reasoning benchmarks.
* **Architectural Strengths:** Decouples generation from appraisal critique; explicitly integrates counterfactual reasoning to prevent immediate emotional overreaction.
* **Fatal Weaknesses:** High computational latency due to multi-pass actor-critic verification per turn; restricted to third-person textual analysis.

#### Paper 7: Component Process Model Multi-Agent Framework
* **Citation:** Research Team on Affective Systems. *"From Triggers to Emotions: A CPM-Grounded Appraisal Multi-Agent for Dynamic Emotional Evolution in Persona-Based Dialogue."* arXiv:2607.07824 (2026).
* **Architectural Axis:** Axis 2 (Computational Appraisal Theories with LLMs).
* **Experimental Findings:** Operationalized Klaus Scherer’s Component Process Model (CPM) into a distributed multi-agent system. Deployed four specialized appraisal daemons corresponding to Scherer's SECs: Relevance, Implication, Coping Potential, and Normative Significance. A central Integration Agent synthesizes outputs to update a latent emotional state, while a Critic Agent validates trajectory coherence before generating dialogue responses. Outperformed monolithic role-playing baselines on emotional consistency under sustained dialogue provocation.
* **Architectural Strengths:** Eliminates the conflation of appraisal evaluation and textual generation; provides modular, explainable logging across each SEC stage.
* **Fatal Weaknesses:** High inference overhead ($5\times$ to $6\times$ token consumption per turn); requires careful prompt tuning for each appraisal daemon to prevent inter-agent coordination deadlocks.

#### Paper 8: Graph-Structured IQ-EQ Co-Reasoning in Multi-Turn Agents
* **Citation:** Yifei Zhang et al. *"EmoLLM: An Appraisal-Grounded Framework for IQ–EQ Co-Reasoning in Dialogue."* arXiv:2603.16553 (2026).
* **Architectural Axis:** Axis 2 (Computational Appraisal Theories with LLMs).
* **Experimental Findings:** Deployed an explicit **Appraisal Reasoning Graph (ARG)** decomposing context into contextual facts ($F_t$), inferred user needs ($N_t$), appraisal dimensions ($A_t$), emotional states ($\mathcal{E}_t$), and response strategies ($S_t$). Trained via multi-turn reinforcement learning using reverse-perspective lookahead (predicting downstream user state transitions). EmoLLM outperformed standard baselines in empathetic appropriateness and factual reliability across multi-turn support dialogues.
* **Architectural Strengths:** Tight coupling of factual reasoning (IQ) and affective appraisal (EQ); uses reinforcement learning with predictive user modeling to prevent short-sighted conversational moves.
* **Fatal Weaknesses:** Complex graph extraction pipeline vulnerable to parsing errors; requires domain-specific fine-tuning environments with simulated users.

#### Paper 9: The Generative Agents Baseline
* **Citation:** Joon Sung Park, Joseph C. O’Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, Michael S. Bernstein. *"Generative Agents: Interactive Simulacra of Human Behavior."* In Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology (ACM UIST 2023), pp. 1–22.
* **Architectural Axis:** Axis 3 (Generative Agents & Multi-Agent Affective Dynamics).
* **Experimental Findings:** Deployed 25 LLM agents in a sandbox game world (*Smallville*). Agents stored experiences in an episodic memory stream, retrieved traces using a composite score of recency ($0.995$ exponential decay), importance, and relevance, and periodically generated reflections when importance exceeded 150. Evaluated via natural language interviews; full architecture achieved a TrueSkill score of $\mu=29.89$ ($d=8.16$ over memoryless baselines). Successfully demonstrated emergent social phenomena (information diffusion, Valentine’s Day party coordination).
* **Architectural Strengths:** Established the standard paradigm for long-horizon autonomous LLM agents combining memory retrieval, recursive reflection, and dynamic planning.
* **Fatal Weaknesses:** Lacks an explicit affective state model; suffers from **emotional amnesia** (agents react to events but reset affectively); vulnerable to memory hallucination loops and rapid identity drift during multi-week runs.

#### Paper 10: Persistent Affective State Tracking in Generative Societies
* **Citation:** Fu et al. *"Sentipolis: Emotion-Aware Agents for Social Simulations."* In Findings of the Association for Computational Linguistics (Findings of ACL 2026).
* **Architectural Axis:** Axis 3 (Generative Agents & Multi-Agent Affective Dynamics).
* **Experimental Findings:** Addressed the emotional amnesia of standard Generative Agents by maintaining an explicit continuous Pleasure-Arousal-Dominance (PAD) vector per agent. Integrated dual-speed dynamics: turn-level fast updates and slow reflective integration, combined with exponential emotion decay (half-life $T_{1/2}=120\text{ min}$). Vector states are translated into language via KNN search over verified emotional anchors. In 720-minute simulations, continuous affective statefulness increased communication quality metrics by ~30% and doubled social continuity metrics over baseline agents.
* **Architectural Strengths:** Model-agnostic; provides a mathematically rigorous, decaying state variable that bridges continuous affect with symbolic memory retrieval.
* **Fatal Weaknesses:** Introduces an empathy vs. rule-compliance trade-off; agents with strong emotional coupling occasionally prioritize emotional salience over strict normative rules.

#### Paper 11: Decoupling Trait Stability from Adaptive Affective Evolution
* **Citation:** Anonymous / Research Consortium. *"Beyond Static Persona Consistency: Dynamic Persona Coherence in LLM Role-Playing."* In Proceedings of the Association for Computational Linguistics (ACL 2026 Long Papers).
* **Architectural Axis:** Axis 3 (Generative Agents & Multi-Agent Affective Dynamics).
* **Experimental Findings:** Analyzed failure modes in long-horizon agent interactions, demonstrating that baseline models conflate identity consistency with emotional rigidity, leading to either robotic repetition or catastrophic persona drift under cumulative stress. Formalized **Dynamic Persona Coherence** using an L/M/S Psychological State Model: Long-term identity ($L$), Mid-term stress accumulation ($M$), and Short-term affect ($S$). A Persona Consistency Critic (PCC) and Persona Drift Suppressor (PDS) eliminated catastrophic drift across GPT-4o, Claude 3.5 Sonnet, and DeepSeek-V3.2 (+16% to +84% PCC gains).
* **Architectural Strengths:** Resolves the paradox of static persona cards by allowing lawful, stress-induced emotional changes while strictly enforcing invariant core traits.
* **Fatal Weaknesses:** Computational cost of continuous closed-loop critique; relies on synthetic stress injection datasets for calibration.

#### Paper 12: Dual-Stream Conflict-Aware Memory Architecture
* **Citation:** Cognitive Architecture Consortium. *"PsychoAgent: An Affect-Sensitive Cognitive Architecture for Conflict-Aware Memory in LLM Agents."* arXiv:2608.07438 (2026).
* **Architectural Axis:** Axis 3 (Generative Agents & Multi-Agent Affective Dynamics).
* **Experimental Findings:** Addresses the limitation of semantic-similarity RAG, which fails to surface unresolved emotional conflicts that lack lexical overlap with the immediate prompt. PsychoAgent splits long-term memory into isolated Factual and Affective streams. Affective retrieval applies a two-stage process: broad semantic filtering followed by affective salience re-ranking. Across controlled interpersonal conflict scenarios, retrieved conflict-critical memories increased from 0.500 (standard RAG) to 0.933, enabling agents to sustain appropriate interpersonal wariness. Incorporates an offline "dream-like" memory recombination phase during simulated sleep.
* **Architectural Strengths:** Solves semantic-affective misalignment in vector retrieval; incorporates biologically inspired offline consolidation.
* **Fatal Weaknesses:** Salience re-ranking can over-index on historical traumas if decay constants are improperly tuned, leading to conversational hyper-vigilance or rumination.

#### Paper 13: The Foundations of Semantic Space Theory
* **Citation:** Alan S. Cowen, Dacher Keltner. *"Semantic Space Theory: A Computational Approach to Emotion."* Trends in Cognitive Sciences 25(2): 124–136 (2021) / Dacher Keltner, Jeffrey A. Brooks, Alan S. Cowen. *"Semantic Space Theory: Data-Driven Insights Into Basic Emotions."* Current Directions in Psychological Science 32(5): 493–501 (2023).
* **Architectural Axis:** Axis 4 (Semantic Space Theory & Continuous Affect).
* **Experimental Findings:** Analyzed subjective self-reports and behavioral expressions across hundreds of thousands of naturalistic visual, vocal, and musical stimuli across multiple cultures. Demonstrated that emotional experience and expression are organized into a high-dimensional continuous space comprising at least 25 to 28 distinct categorical dimensions. Showed that emotional categories are connected by continuous gradients (blends) rather than discrete clusters, and that discrete categories account for variance that low-dimensional Valence-Arousal models fail to capture.
* **Architectural Strengths:** Reconciles the historical schism between categorical (Ekman) and dimensional (Russell) models with empirical, data-driven computational topology.
* **Fatal Weaknesses:** Psychological foundation paper; does not specify transformer layer implementations or loss functions for generative foundation models.

#### Paper 14: Multimodal Foundation Models and Human Neural Affective Geometry
* **Citation:** Computational Neuroscience Consortium. *"Bridging the behavior-neural gap: A multimodal AI reveals the brain’s geometry of emotion more accurately than human self-reports."* arXiv:2509.24298 (2025).
* **Architectural Axis:** Axis 4 (Semantic Space Theory & Continuous Affect).
* **Experimental Findings:** Evaluated the representational geometry of LLMs and Multimodal Large Language Models (MLLMs) prompted to make millions of pairwise affective similarity judgments across 2,180 evocative video clips. MLLMs spontaneously converged on a hybrid categorical-continuous coding scheme that matched Semantic Space Theory. Critically, representations extracted from the MLLM predicted human fMRI brain activity significantly more accurately than human behavioral self-report rating scales, demonstrating that multimodal sensory grounding is essential for neural affective alignment.
* **Architectural Strengths:** Provides computational neuroscience validation that multimodal foundation models naturally learn continuous high-dimensional semantic spaces of emotion.
* **Fatal Weaknesses:** High compute requirements for representational similarity analysis (RSA); fMRI alignment is correlational and does not prove causal functional equivalence.

---

### Section 6: Comprehensive Comparison Matrix

| Study & Architecture | Year | Core Mechanism | Theoretical Grounding | Primary Evaluation Benchmark | Key Structural Strength | Critical Bottleneck / Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Li et al.** (*EmotionPrompt*) | 2023/24 | Static prompt suffix injection | Social Cognitive Theory | BIG-Bench, Instruction Induction, TruthfulQA | Zero compute overhead; simple zero-shot intervention | Cherry-picked claims; replication fails on modern LLMs ($p=0.74$). |
| **Vaugrante et al.** | 2024 | Rigorous replication & meta-evaluation | Empirical Behavioral Science | CommonsenseQA, StrategyQA, NumGLUE | Unmasks publication bias and prompt sensitivity | Limited to deterministic analytical reasoning benchmarks. |
| **HEART** | 2025 | Dynamic valence scheduling $\{G^+, G^-, G^+, G^-\}$ | Opponent-Process Theory | GPQA, Humanity's Last Exam (HLE) | Overcomes cognitive fixation; robust at high temperature | Requires deterministic verification signal for iteration. |
| **Yongsatianchot et al.** | 2023 | SCPQ clinical appraisal testing | Lazarus Stress & Coping Theory | Stress & Coping Process Questionnaire | Validated clinical measurement of appraisal axes | Third-person evaluation; severe magnitude miscalibration. |
| **Croissant et al.** | 2024 | Appraisal-based Chain-of-Emotion CoT | Situational Appraisal Theory | Situational Test of Emotion Understanding (STEU) | Believable NPC interactions in conversational games | Stateless single-turn execution; lacks long-term persistence. |
| **Chen, Hong, & Sun** | 2025 | 3-stage Appraisal Agent with ReFT | Cognitive Appraisal & Actor-Critic | Emotional Reasoning Benchmarks | Counterfactual reasoning; decoupled critique layer | High token overhead; limited to text-based evaluation. |
| **CPM-MultiAgent** | 2026 | Distributed SEC appraisal daemons | Scherer Component Process Model (CPM) | Dynamic Persona-Based Dialogue Benchmarks | Full modularity; auditable intermediate reasoning | $5\times$ to $6\times$ latency and cost overhead per dialogue turn. |
| **EmoLLM** | 2026 | Appraisal Reasoning Graph + Reverse RL | Appraisal Theory + Reverse Perspective | Multi-turn Support Dialogue Suites | Combines IQ (facts) and EQ (needs); lookahead RL | Graph extraction fragile to unparsed conversational turns. |
| **Park et al.** (*Generative Agents*) | 2023 | Episodic memory stream + decay + reflection | Believable Agents (Bates) | *Smallville* 25-Agent Sandbox Interview Suite | Foundational multi-agent social interaction paradigm | **Emotional amnesia**; semantic drift; hallucination compounding. |
| **Sentipolis** | 2026 | Continuous PAD vector + half-life decay | PAD Space + EMA Model | 720-min Social Interaction Simulation | Stateful continuous affect; eliminates emotional amnesia | Empathy vs. rule-adherence trade-off under stress. |
| **Dynamic Persona Coherence** | 2026 | L/M/S State Model + Persona Critic (PDC) | Dynamic Trait-State Theory | Long-Horizon Role-Play Suites | Decouples invariant traits from cumulative stress | Complex multi-layer state tracking; calibration sensitivity. |
| **PsychoAgent** | 2026 | Dual-stream memory + salience re-ranking | Executive Inhibitory Control | Multi-Agent Conflict Scenarios | Resolves lexical mismatch for unresolved trauma | Over-retrieval of conflict traces can cause rumination. |
| **Cowen & Keltner** (*SST*) | 2021/23 | High-dimensional continuous manifold | Semantic Space Theory | Naturalistic cross-cultural behavioral sets | Reconciles categorical and dimensional emotion theories | Descriptive psychological theory; lacks direct LM implementation. |
| **Multimodal fMRI Alignment** | 2025 | Video-prompted MLLM vs. fMRI RSA | Sensory Grounding + SST | 2,180-video fMRI human dataset | Proves MLLM geometry aligns with human brain activity | High compute cost; observational/correlational alignment. |

---

### Section 7: Synthesis and Implementation Guidelines for Senior Engineers

1. **Abandon Static Emotional Prompting for Reasoning Pipelines:** Static appendages (e.g., *"This is critical for my career"*) must not be deployed in production environments requiring formal verification, code generation, or mathematical rigor. They inflate confidence metrics while suppressing entropy-sensitive hedge tokens, heightening the risk of catastrophic hallucination.
2. **Implement Decoupled Appraisal Daemons for Agentic Workflows:** When building believable companions or autonomous game agents, avoid monolithic prompting where one LLM simultaneously perceives, appraises, and speaks. Implement a decoupled appraisal daemon (grounded in Scherer’s SECs) that updates an intermediate state vector before passing control to the generation layer.
3. **Decouple Invariant Identity from Dynamic Affect:** To resolve persona drift in long-horizon simulations, adopt the **L/M/S architecture**:
   - Keep long-term traits ($L$) locked in immutable system prompts.
   - Maintain mid-term stress, relationship affinity, and trauma ($M$) in structured key-value stores updated via exponential decay.
   - Allow short-term affect ($S$) to be computed turn-by-turn conditioned on $L$ and $M$.
4. **Adopt High-Dimensional Continuous Affect Over 6-Class Silos:** In multimodal, speech-to-speech, and vision-language systems, deprecate Ekman's 6 basic emotion classifiers. Adopt high-dimensional continuous semantic spaces (>25 continuous dimensions or prototype embeddings) to capture the blended gradients, prosodic subtleties, and nonverbal cues that characterize human affective expression.
