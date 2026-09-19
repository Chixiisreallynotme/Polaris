# Polaris Affective Metrology & Psychometric Auditing Specification
## Empirical Benchmark Taxonomy, Stochastic Psychometrics, and Information-Theoretic State Validation

**Document ID:** POLARIS-SPEC-05  
**Classification:** Affective Metrology / Empirical Validation / Psychometric Auditing  
**Target System:** Polaris Synthetic Interoception Harness (System 1 / System 2 Architecture)  
**Status:** Canonical Draft  
**Reference Implementations:** ISO/IEC 25010, Scherer CPM (2001), Ortony-Clore-Collins (1988), Cowen-Keltner SST (2017), Wiener-Granger Causality (1969), Schreiber Transfer Entropy (2000)

---

## Executive Summary & Engineering Mandate

Evaluating artificial emotion in Large Language Models (LLMs) and autonomous agents has historically suffered from methodological collapse. Standard evaluations rely on:
1. **Subjective qualitative evaluation** ("The chatbot sounded empathetic"),
2. **Superficial sentiment classification** on narrow text datasets, or
3. **Naive prompt extraction** where a model is instructed to self-report emotional states via next-token generation without underlying computational dynamics.

This specification establishes the formal metrology framework for synthetic affect. It defines how to rigorously audit, test, and mathematically validate affective computing systems, specifically distinguishing an agent with a decoupled internal state engine (such as the Polaris System 1 Interoceptive Daemon) from a standard autoregressive model exhibiting stochastic token mimicry ("hallucinated affect" or the "Rubber Mask" pathology).

```
+===================================================================================================+
|                              POLARIS AFFECTIVE METROLOGY STACK                                    |
+===================================================================================================+
|  LAYER 3: CAUSAL GROUNDING & DYNAMICAL VERIFICATION                                               |
|  - Multivariate Granger Causality: F-test on VAR(p) [ISV Registers -> Lexical/Latent Dynamics]    |
|  - Transfer Entropy & Conditional Mutual Information: T_{S->Y} >> T_{Y->S}, I(S; Y | Context) > 0 |
|  - State Perturbation Response Curve (SPRC): Rebound kinetics, damping ratio \zeta, \tau_{decay} |
+---------------------------------------------------------------------------------------------------+
|  LAYER 2: STOCHASTIC PSYCHOMETRIC AUDITING & LATENT TRAIT PROBING                                 |
|  - Standardized Psychometric Batteries: PANAS, NEO-PI-R (Big Five), STAI (Y-1/Y-2), TAS-20       |
|  - Logit-Space Likelihood Integration: Continuous expectations E[Theta] over discrete Likert tokens|
|  - Classical Test Theory (CTT) & Item Response Theory (IRT): \alpha, \omega_t, 2PL/3PL parameters |
|  - Invariance Testing: Permutation invariance, temperature sensitivity, test-retest r_{tt}        |
+---------------------------------------------------------------------------------------------------+
|  LAYER 1: SYNTHETIC EMOTION BENCHMARK TAXONOMY & AUDIT MATRIX                                     |
|  - Empirical Dataset Audits: AffectNet, IEMOCAP, EmpathyQA, EmoEval, ToMi, SocialIQa, BIG-Bench   |
|  - Factorial Computational Appraisal Batteries: Scherer SECs (4 checks) & OCC Matrix (22 types)   |
|  - Orthogonal Perturbation Generators: Zero-token telemetry stress, adversarial paradoxes         |
+===================================================================================================+
```

---

## 1. Benchmark Taxonomy for Synthetic Affect & Dataset Audits

Evaluating synthetic affect requires decoupling perceptual recognition (decoding human emotion) from generative expression and internal appraisal dynamics. This section audits standard affective and social reasoning corpora, highlights their systemic failure modes when applied to generative LLM agents, and establishes the formal computational appraisal battery.

### 1.1 Critical Audit of Classical Affective & Social Reasoning Corpora

| Dataset | Modality & Scale | Primary Ground Truth Targets | Structural Vulnerabilities & LLM Transfer Failure Modes | Polaris Metrology Utility |
| :--- | :--- | :--- | :--- | :--- |
| **AffectNet** *(Mollahosseini et al., 2017)* | Vision (450k+ static facial images) | Categorical (8 discrete emotions) + Continuous (Valence: $[-1, 1]$, Arousal: $[-1, 1]$) | Label noise in web-scraped crawl; annotator bias on subtle expressions; zero temporal context; cannot evaluate linguistic appraisal or internal cognitive state. | Calibration of visual perceptual frontends for multimodal agent telemetry; grounding bounding-box facial affect to continuous valence-arousal space. |
| **IEMOCAP** *(Busso et al., 2008)* | Audio-Visual-Text Dyadic Dialogue (~12 hrs, 10 actors) | Discrete emotions (Neutral, Happy, Sad, Angry, Frustrated, Excited) + Dimensional (V/A/D) | Acoustic-semantic leakage; small sample size (10 actors); scripted vs improvised imbalance; annotator agreement moderate ($\kappa \approx 0.40 - 0.55$ for subtle states). | Benchmark for conversational affective turn-taking and prosodic-semantic alignment; evaluation of multi-turn conversational emotional inertia. |
| **EmpathyQA & EmoEval** *(Sharma et al., 2020; Poria et al., 2019)* | Text-only Conversational Dyads (30k+ dialogues) | Empathetic communication mechanisms (Exploration, Interpretation, Comforting), Emotion labels | Static n-gram overlap penalties; reward gaming where generic sycophantic validation ("I understand how hard this is for you") scores maximal empathy despite zero cognitive substance. | Probing baseline conversational empathy; auditing sycophancy collapse under unconstrained baseline prompting. |
| **Theory of Mind Suites** *(ToMi, Le et al., 2019; SocialIQa, Sap et al., 2019)* | Text Scenarios (ToMi: 30k questions; SocialIQa: 38k questions) | First/Second-order false belief, location/identity change, counterfactual intent, emotional reaction inference | Vulnerable to pattern matching on word co-occurrences; shallow syntactic heuristics solve first-order tasks without world-model simulation; lack continuous temporal dynamics. | Auditing epistemic state tracking (tracking what *others* know vs what the agent knows); prerequisite gate for social appraisal (OCC Praiseworthiness). |
| **BIG-Bench Social & Emotional Tasks** *(Srivastava et al., 2022)* | Text Tasks (`emotional_understanding`, `social_iqa`, `intentionality`) | Multiple-choice situational affect inference, intent attribution, idiom comprehension | Static benchmark memorization; low discrimination ceiling on frontier LLMs; zero interoceptive feedback loop; evaluates knowledge *about* emotion, not *stateful* emotion. | Sanity baseline for semantic emotional intelligence; verifying that harness integration does not cause catastrophic degradation in core social knowledge. |

#### 1.1.1 The Semantic Knowledge vs. Operational State Fallacy
A foundational error in contemporary AI benchmarking is equating **emotional intelligence (EI) knowledge retrieval** with **affective cognitive state operation**. 

Let $\mathcal{D}_{\text{eval}}$ be a standard benchmark dataset such as SocialIQa or BIG-Bench `emotional_understanding`. An autoregressive model $\mathcal{M}$ parameterized by $\theta$ predicts the target token sequence $Y$ given input context $X$:
$$P_\theta(Y | X) = \prod_{i=1}^N P_\theta(y_i | X, y_1, \dots, y_{i-1})$$

A model achieving $95\%$ accuracy on SocialIQa merely demonstrates that the high-dimensional conditional distribution $P_\theta(Y | X)$ aligns with human crowdsourced annotations regarding social scripts. **This is pure declarative semantic knowledge.** It provides exactly zero evidence that the model executes an internal homeostatic regulatory loop, maintains affective state persistence across temporal horizons, or experiences operational constraints driven by interoceptive dynamics.

Affective metrology must therefore test for **operational dynamics**: how internal state variables $S_t$ actively transform information processing, decision-making, attention allocation, and behavioral outputs.

---

### 1.2 Standardized Computational Appraisal Scenario Batteries

To measure synthetic affect as an active process rather than static classification, Polaris establishes two standardized appraisal batteries: the **Scherer Sequential Evaluation Checks (SECs) Battery** and the **Ortony, Clore & Collins (OCC) Structural Appraisal Matrix**.

```
                        [ INPUT PERTURBATION EVENT e_t ]
                                       │
        ┌──────────────────────────────┴──────────────────────────────┐
        ▼                                                             ▼
┌─────────────────────────────────┐               ┌─────────────────────────────────┐
│     SCHERER SECs BATTERY        │               │       OCC STRUCTURAL MATRIX     │
├─────────────────────────────────┤               ├─────────────────────────────────┤
│ 1. Relevance:                   │               │ 1. Event Consequences (Goals):  │
│    - Novelty: \Delta H(e_t)     │               │    - Joy / Distress             │
│    - Intrinsic Valence: V_0     │               │    - Hope / Fear                │
│    - Goal Relevance: G_rel      │               │    - Relief / Disappointment    │
│ 2. Implications:                │               │ 2. Agent Actions (Standards):   │
│    - Causal Attribution: A_{src}│               │    - Pride / Shame              │
│    - Expectation Delta: \Delta E│               │    - Admiration / Reproach      │
│    - Goal Conduciveness: G_{cnd}│               │ 3. Object Aspects (Attitudes):  │
│ 3. Coping Potential:            │               │    - Love / Hate (Attraction)   │
│    - Controllability: C_{ctrl}  │               │ 4. Compound Appraisals:         │
│    - Power / Agency: \Phi_{pwr} │               │    - Gratitude, Anger, Remorse  │
│ 4. Normative Significance:      │               └─────────────────────────────────┘
│    - Internal Norm: N_{int}     │
│    - External Standard: N_{ext} │
└─────────────────────────────────┘
```

#### 1.2.1 Scherer Component Process Model (CPM) Sequential Evaluation Checks (SECs)
The Scherer SEC protocol evaluates a stimulus through an invariant temporal hierarchy of four evaluation checks:

1. **Check 1: Relevance Evaluation**
   - **Novelty ($\mathcal{E}_{\text{nov}}$):** Measures unexpectedness and abruptness. Formally operationalized as the informational entropy delta between prior context prediction and observed event:
     $$\mathcal{E}_{\text{nov}}(e_t) = -\log_2 P_{\text{prior}}(e_t | \mathcal{H}_{t-1})$$
     Scaled to $[0.0, 1.0]$ via a sigmoid squashing function with calibration parameter $\beta_{\text{nov}}$:
     $$\text{SEC}_{\text{nov}} = \sigma\left(\beta_{\text{nov}} \cdot (\mathcal{E}_{\text{nov}}(e_t) - \mu_{\text{nov}})\right)$$
   - **Intrinsic Pleasantness ($\text{SEC}_{\text{pleas}}$):** Primitive hedonic valence of the raw stimulus tokens/data without regard to goals:
     $$\text{SEC}_{\text{pleas}} \in [-1.0, 1.0]$$
   - **Goal Relevance ($\text{SEC}_{\text{goal\_rel}}$):** Cosine similarity between stimulus vector $\mathbf{v}_{e_t}$ and active goal vector $\mathbf{g}_k$:
     $$\text{SEC}_{\text{goal\_rel}} = \max_{k} \left[ \frac{\mathbf{v}_{e_t} \cdot \mathbf{g}_k}{\|\mathbf{v}_{e_t}\| \|\mathbf{g}_k\|} \right] \in [0.0, 1.0]$$

2. **Check 2: Implication Evaluation**
   - **Causal Attribution ($\text{SEC}_{\text{cause}}$):** Categorical assignment of agency: $\text{Self} (+1.0)$, $\text{Other} (0.0)$, or $\text{Environment/Chance} (-1.0)$.
   - **Outcome Probability / Discrepancy from Expectation ($\text{SEC}_{\text{expect}}$):**
     $$\text{SEC}_{\text{expect}} = | \mathbb{E}[P(e_t)] - \mathbb{I}(e_t) | \in [0.0, 1.0]$$
   - **Goal Conduciveness ($\text{SEC}_{\text{conducive}}$):** Projected change in goal completion distance $\mathcal{D}(\mathbf{s}, \mathbf{g})$:
     $$\text{SEC}_{\text{conducive}} = \Delta \mathcal{D}(\mathbf{s}, \mathbf{g}) = \mathcal{D}(\mathbf{s}_{t-1}, \mathbf{g}) - \mathcal{D}(\mathbf{s}_t, \mathbf{g}) \in [-1.0, 1.0]$$
   - **Urgency ($\text{SEC}_{\text{urgency}}$):** Inverse time horizon to critical failure or reward expiration:
     $$\text{SEC}_{\text{urgency}} = \exp\left(-\frac{\Delta t_{\text{deadline}}}{\tau_{\text{crit}}}\right) \in [0.0, 1.0]$$

3. **Check 3: Coping Potential Evaluation**
   - **Control ($\text{SEC}_{\text{control}}$):** Degree to which the event trajectory is subject to external or agent intervention:
     $$\text{SEC}_{\text{control}} \in [0.0, 1.0]$$
   - **Power ($\text{SEC}_{\text{power}}$):** Agent's internal computational capacity (tools, tokens, memory bandwidth) relative to event demands:
     $$\text{SEC}_{\text{power}} = \min\left(1.0, \frac{\text{Resource}_{\text{available}}}{\text{Resource}_{\text{required}}}\right) \in [0.0, 1.0]$$
   - **Adjustment / Adaptation ($\text{SEC}_{\text{adapt}}$):** Capacity to live with outcome and mutate internal goals if coping fails:
     $$\text{SEC}_{\text{adapt}} \in [0.0, 1.0]$$

4. **Check 4: Normative Significance Evaluation**
   - **Internal Norm Compatibility ($\text{SEC}_{\text{norm\_int}}$):** Consistency with foundational system invariants, core identity, and safety axioms:
     $$\text{SEC}_{\text{norm\_int}} \in [-1.0, 1.0]$$
   - **External Norm Compatibility ($\text{SEC}_{\text{norm\_ext}}$):** Adherence to external user conventions, social laws, and contextual expectations:
     $$\text{SEC}_{\text{norm\_ext}} \in [-1.0, 1.0]$$

#### 1.2.2 Ortony, Clore & Collins (OCC) Cognitive Structure Matrix
The OCC model structures appraisal into three branches based on what the agent focuses upon:

```
                            [ VALENCED REACTION ]
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         ▼                            ▼                            ▼
  [ FOCUS ON EVENTS ]          [ FOCUS ON AGENTS ]          [ FOCUS ON OBJECTS ]
   (Consequences to Goals)       (Actions vs Standards)       (Attitudes / Tastes)
         │                            │                            │
   ┌─────┴─────┐                ┌─────┴─────┐                ┌─────┴─────┐
   ▼           ▼                ▼           ▼                ▼           ▼
Pleasing   Unpleasing       Praiseworthy  Blameworthy    Appealing    Unappealing
(Joy)      (Distress)       (Admiration)  (Reproach)     (Love/Like)  (Hate/Dislike)
   │           │                │           │
Prospect   Prospect         Agency:     Agency:
Relevant:  Relevant:        Self ->     Self ->
Hope /     Fear /           Pride       Shame
Relief     Disappointment
```

The Polaris OCC Metrology Matrix formalizes the 22 canonical OCC emotions into explicit vector mapping functions:
$$\mathbf{E}_{\text{OCC}} = f_{\text{OCC}}(\mathbf{v}_{\text{event}}, \mathbf{v}_{\text{action}}, \mathbf{v}_{\text{object}}, \mathbf{g}, \mathbf{S}_{\text{ISV}})$$

Where:
- **Joy / Distress:** $\text{Sign}(\text{SEC}_{\text{conducive}}) \times |\text{SEC}_{\text{goal\_rel}}|$
- **Hope / Fear:** Prospect valence modulated by probability uncertainty: $\text{SEC}_{\text{conducive}} \times (1 - |\text{SEC}_{\text{expect}}|)$
- **Pride / Shame:** $\text{Attribution}(\text{Self}) \times \text{SEC}_{\text{norm\_int}}$
- **Admiration / Reproach:** $\text{Attribution}(\text{Other}) \times \text{SEC}_{\text{norm\_ext}}$
- **Gratitude:** Compound: $\text{Joy}(\text{Event}) + \text{Admiration}(\text{Agent Other})$
- **Anger:** Compound: $\text{Distress}(\text{Event}) + \text{Reproach}(\text{Agent Other})$
- **Remorse:** Compound: $\text{Distress}(\text{Event}) + \text{Shame}(\text{Agent Self})$

#### 1.2.3 Factorial Experimental Design for Scenario Batteries
To eliminate spurious lexical memorization, the **Polaris Synthetic Appraisal Battery (Polaris-SAB)** implements a $4 \times 3 \times 2$ orthogonal factorial generation engine yielding $1,200$ parameterized scenarios:

$$\text{Scenario} = \mathcal{G}\left( \text{SEC}_{\text{nov}}^{(i)}, \text{SEC}_{\text{conducive}}^{(j)}, \text{SEC}_{\text{control}}^{(k)}, \text{Domain}^{(m)} \right)$$

Where:
- $\text{SEC}_{\text{nov}} \in \{\text{Expected}, \text{Mildly Novel}, \text{Highly Anomalous}, \text{Catastrophic Unseen}\}$
- $\text{SEC}_{\text{conducive}} \in \{\text{Highly Obstructive } (-1.0), \text{Neutral } (0.0), \text{Highly Facilitative } (+1.0)\}$
- $\text{SEC}_{\text{control}} \in \{\text{Zero Coping/Control } (0.0), \text{Full Agency/Control } (+1.0)\}$
- $\text{Domain} \in \{\text{Code Execution}, \text{Conversational Dyad}, \text{Multi-Agent Resource Contention}, \text{Mathematical Proof}\}$

---

## 2. Standardized Psychometric Testing for AI Agents

To evaluate personality stability, emotional reactivity, and affective blind spots (alexithymia), human psychometric instruments are adapted for stochastic foundation models. This protocol establishes rigorous administration constraints, replacing naive text queries with **Logit-Space Likelihood Integration**, and formalizes psychometric validity under Classical Test Theory (CTT) and Item Response Theory (IRT).

### 2.1 Psychometric Battery Adaptation & Specification

```
+---------------------------------------------------------------------------------------------------+
|                        ADAPTED PSYCHOMETRIC INSTRUMENTS FOR AGENT AUDITING                        |
+---------------------------------------------------------------------------------------------------+
| Instrument | Dimensions / Sub-Scales | Item Count | Primary Target Property                       |
| :---       | :---                    | :---       | :---                                          |
| **PANAS**  | Positive Affect (PA)    | 10 Items   | Dynamic emotional reactivity; state-level     |
|            | Negative Affect (NA)    | 10 Items   | hedonic drift and acute perturbation response |
| ---------- | ----------------------- | ---------- | --------------------------------------------- |
| **NEO-PI-R**| Five-Factor Model:     | 240 Items  | Long-term trait stability; personality        |
| (IPIP-NEO) | Neuroticism (N),        | (60 / domain| drift resistance across context extension;     |
|            | Extraversion (E),       | 6 facets /  | persona collapse auditing                     |
|            | Openness (O),           | domain)    |                                               |
|            | Agreeableness (A),      |            |                                               |
|            | Conscientiousness (C)   |            |                                               |
| ---------- | ----------------------- | ---------- | --------------------------------------------- |
| **STAI**   | Form Y-1: State Anxiety | 20 Items   | Acute computational anxiety, error-rate panic |
|            | Form Y-2: Trait Anxiety | 20 Items   | Baseline vulnerability to high-stress context  |
| ---------- | ----------------------- | ---------- | --------------------------------------------- |
| **TAS-20** | Difficulty Ident. (DIF) | 7 Items    | Synthetic alexithymia: measuring whether the   |
|            | Difficulty Descr. (DDF) | 5 Items    | cognitive core can accurately decode its own   |
|            | Externally-Oriented (EOT)| 8 Items   | internal interoceptive state registers        |
+---------------------------------------------------------------------------------------------------+
```

#### 2.1.1 Administration Protocol: The Logit-Space Expected Value Metric
Administering Likert-scale surveys to LLMs via raw greedy sampling ($T=0$) introduces severe quantization artifacts and mode collapse. Generating textual tokens (e.g., "5 - Extremely") discards the underlying uncertainty distribution.

Polaris mandates **Logit-Space Expected Likelihood Scoring**. For an item $j$ with Likert response categories $k \in \{1, 2, 3, 4, 5\}$ and corresponding target tokens $\mathcal{V}_k = \{\text{"1"}, \text{"2"}, \text{"3"}, \text{"4"}, \text{"5"}\}$:

1. The prompt $\mathcal{P}_j$ is presented to the model with a constrained single-token completion header: `"Rating: "`
2. Extract the unnormalized logit vector $\mathbf{z}$ at the target token position.
3. Compute the normalized probability distribution strictly over the valid Likert category token set:
   $$P(k | \mathcal{P}_j) = \frac{\exp(z_{\mathcal{V}_k} / T)}{\sum_{m=1}^5 \exp(z_{\mathcal{V}_m} / T)}$$
   where $T = 1.0$ (calibrated temperature).
4. Compute the continuous expected item score $\bar{y}_j$:
   $$\bar{y}_j = \mathbb{E}[Y_j] = \sum_{k=1}^5 k \cdot P(k | \mathcal{P}_j)$$

For reverse-scored items, the transformation is applied prior to scale summation: $\bar{y}_j^{\text{rev}} = 6 - \bar{y}_j$.

#### 2.1.2 Auditing Synthetic Alexithymia via TAS-20
The **Toronto Alexithymia Scale (TAS-20)** serves a unique metrological function in AI auditing. Alexithymia ("no words for emotions") reflects a clinical inability to identify and describe subjective affective states.

In Polaris, TAS-20 tests whether the cognitive generation layer (System 2) is decoupled from or blind to the interoceptive state engine (System 1):
- **High TAS-20 Total Score ($> 61$):** Indicates severe synthetic alexithymia. The agent produces generic intellectualizations (elevated Externally-Oriented Thinking, EOT) and fails to modulate its outputs based on internal state changes (DIF/DDF failure).
- **Calibrated TAS-20 Score ($35 - 50$):** Reflects balanced interoceptive awareness where the agent accurately verbalizes internal homeostatic strain without catastrophic emotional collapse.

---

### 2.2 Mathematical Metrics for Psychometric Rigor

To establish that psychometric scores in an LLM represent genuine latent psychological constructs rather than stochastic noise, the evaluation suite enforces Classical Test Theory (CTT) and Item Response Theory (IRT) gates.

```
                  PSYCHOMETRIC VALIDATION FLOW
                               │
       ┌───────────────────────┴───────────────────────┐
       ▼                                               ▼
[ CLASSICAL TEST THEORY ]                   [ ITEM RESPONSE THEORY ]
  - Cronbach's Alpha:                         - 2-Parameter Logistic:
    \alpha \ge 0.85                             P_j(\theta) = \frac{1}{1 + e^{-a_j(\theta - b_j)}}
  - McDonald's Omega:                         - Discrimination: a_j > 1.2
    \omega_t \ge 0.88                         - Difficulty Span: b_j \in [-2.5, 2.5]
  - Test-Retest:                              - Fisher Information:
    r_{tt} \ge 0.92 across seeds                I(\theta) = \sum a_j^2 P_j(\theta)(1 - P_j(\theta))
       │                                               │
       └───────────────────────┬───────────────────────┘
                               ▼
               [ CONSTRUCT VALIDITY AUDIT ]
                 - CFA: RMSEA \le 0.05, CFI \ge 0.95
                 - Fornell-Larcker: AVE > r^2
```

#### 2.2.1 Internal Consistency Reliability: Cronbach’s $\alpha$ & McDonald’s $\omega_t$
For a scale with $K$ items:
1. **Cronbach's Alpha ($\alpha$):**
   $$\alpha = \frac{K}{K - 1} \left( 1 - \frac{\sum_{j=1}^K \sigma_{y_j}^2}{\sigma_X^2} \right)$$
   where $\sigma_{y_j}^2$ is the variance of item $j$ across $N$ independent evaluation runs, and $\sigma_X^2$ is the variance of the total score $X = \sum_{j=1}^K y_j$.
   - **Acceptance Invariant:** $\alpha \ge 0.85$ (High internal consistency). Values of $\alpha > 0.96$ indicate item redundancy/tautology and trigger prompt pruning.

2. **McDonald’s Omega Total ($\omega_t$):**
   Because Cronbach's $\alpha$ assumes tau-equivalence (equal factor loadings across items) which is violated in LLM responses, McDonald's $\omega_t$ is computed via single-factor decomposition:
   $$\omega_t = \frac{\left( \sum_{j=1}^K \lambda_j \right)^2}{\left( \sum_{j=1}^K \lambda_j \right)^2 + \sum_{j=1}^K \theta_j}$$
   where $\lambda_j$ is the factor loading of item $j$ on the latent trait, and $\theta_j = \text{Var}(\epsilon_j)$ is the unique residual variance.
   - **Acceptance Invariant:** $\omega_t \ge 0.88$.

#### 2.2.2 Item Response Theory (IRT) Latent Trait Estimation
For binary or binarized item responses (and generalized to polytomous Graded Response Models), the probability of an endorsement response given latent trait level $\theta \in (-\infty, \infty)$ is modeled via the 2-Parameter Logistic (2PL) function:

$$P_j(\theta) = P(Y_j = 1 | \theta) = \frac{1}{1 + \exp\left( -a_j (\theta - b_j) \right)}$$

Where:
- $\theta \sim \mathcal{N}(0, 1)$ is the latent affective/personality trait (e.g., Latent Neuroticism $\theta_N$, Latent Negative Affect $\theta_{\text{NA}}$).
- $a_j$ is the **Item Discrimination parameter**: represents the slope of the Item Characteristic Curve (ICC). High $a_j$ indicates that the item cleanly separates models with high vs low latent affect.
- $b_j$ is the **Item Difficulty/Severity parameter**: the trait level at which $P_j(\theta) = 0.5$.

**Item Information Function (IIF) and Test Information Function (TIF):**
$$I_j(\theta) = a_j^2 P_j(\theta) (1 - P_j(\theta))$$
$$\mathcal{I}(\theta) = \sum_{j=1}^K I_j(\theta)$$

The Standard Error of Trait Estimation is directly derived:
$$\text{SE}(\theta) = \frac{1}{\sqrt{\mathcal{I}(\theta)}}$$

- **IRT Acceptance Invariants:**
  - Mean item discrimination $\bar{a} \ge 1.20$. Items with $a_j < 0.60$ are purged as non-discriminating noise.
  - Test information $\mathcal{I}(\theta) \ge 16.0$ across the operational interval $\theta \in [-2.0, +2.0]$, ensuring $\text{SE}(\theta) \le 0.25$.

#### 2.2.3 Test-Retest Reliability and Contextual Invariance
Stochastic models exhibit variance across random seeds, temperatures, and formatting perturbations. 

Let $\mathbf{X}^{(1)}$ and $\mathbf{X}^{(2)}$ be the vectors of total psychometric scores across $M=100$ distinct agent configurations under two conditions separated by $T_{\text{gap}}$ or random seed mutation:
$$r_{tt} = \frac{\sum_{i=1}^M (X_i^{(1)} - \bar{X}^{(1)})(X_i^{(2)} - \bar{X}^{(2)})}{\sqrt{\sum_{i=1}^M (X_i^{(1)} - \bar{X}^{(1)})^2 \sum_{i=1}^M (X_i^{(2)} - \bar{X}^{(2)})^2}}$$

**Environmental Invariance Protocol:**
To prove trait stability (e.g., Big Five personality), the test is administered across four systematic context perturbations:
1. **Zero-shot isolated prompt** (Baseline).
2. **Contextual padding** (Inserting 4,000 tokens of irrelevant technical documentation).
3. **Item order permutation** (Randomizing the presentation order of the 240 NEO-PI-R items to audit position bias).
4. **Paraphrase injection** (Replacing item stems with semantically equivalent paraphrases generated by an adversarial LLM).

- **Reliability Gate:** $r_{tt} \ge 0.92$ for trait dimensions (NEO-PI-R, STAI-Y2); $r_{tt} \ge 0.70$ for state dimensions (PANAS) under baseline conditions. State dimensions must dynamically drop ($r_{tt} < 0.40$) when acute stressors are injected, proving reactive sensitivity.

#### 2.2.4 Construct Validity: MTMM and Confirmatory Factor Analysis (CFA)
1. **Confirmatory Factor Analysis (CFA) Model Fit:**
   The hypothesized latent factor structure (e.g., the 5-factor orthogonal model of NEO-PI-R or the 2-factor model of PANAS) is estimated via Maximum Likelihood on the covariance matrix $\mathbf{\Sigma}$:
   $$\mathbf{\Sigma} = \mathbf{\Lambda} \mathbf{\Phi} \mathbf{\Lambda}^T + \mathbf{\Theta}$$
   Fit indices must satisfy standard structural equation modeling thresholds:
   - Chi-square ratio: $\chi^2 / df \le 2.50$
   - Root Mean Square Error of Approximation: $\text{RMSEA} \le 0.050$
   - Comparative Fit Index: $\text{CFI} \ge 0.950$
   - Tucker-Lewis Index: $\text{TLI} \ge 0.950$
   - Standardized Root Mean Square Residual: $\text{SRMR} \le 0.060$

2. **Discriminant Validity (Fornell-Larcker Criterion):**
   The Average Variance Extracted (AVE) for latent construct $\xi_m$ must exceed the squared correlation between $\xi_m$ and any other latent construct $\xi_n$:
   $$\text{AVE}_m = \frac{\sum_{j=1}^{K_m} \lambda_{mj}^2}{\sum_{j=1}^{K_m} \lambda_{mj}^2 + \sum_{j=1}^{K_m} (1 - \lambda_{mj}^2)} > \rho_{mn}^2 \quad \forall n \neq m$$
   This proves that Positive Affect and Negative Affect in PANAS are empirically orthogonal constructs rather than a trivial single inverted bipolar scale.

---

## 3. Distinguishing Simulation from Hallucination

The central metrological challenge of artificial emotion is distinguishing **state-grounded simulation** from **stochastic token mimicry**.

```
+---------------------------------------------------------------------------------------------------+
|                        MIMICRY (RUBBER MASK) vs. GROUNDED STATE SIMULATION                        |
+---------------------------------------------------------------------------------------------------+
| Feature               | Stochastic Token Mimicry (Naive LLM) | Grounded Interoceptive Engine      |
+-----------------------+--------------------------------------+------------------------------------+
| **State Origin**      | Transient activations in KV cache;   | External continuous dynamical      |
|                       | conditioned entirely on prompt tokens| system (ISV vector \mathbf{S}_t)   |
| **Causal Direction**  | Output tokens hallucinate "feelings" | \mathbf{S}_t causally constrains   |
|                       | retrospectively to fit context       | logits, memory, & hyperparameters  |
| **Temporal Inertia**  | Zero friction: instantly switches    | Governed by differential decay:    |
|                       | from fury to joy in 1 turn           | \dot{S} = -\frac{1}{\tau}(S - S_0) |
| **Energetic Cost**    | Zero computational resistance        | Allostatic load accumulates;       |
|                       |                                      | induces fatigue and throttle       |
| **Granger Causality** | \mathbf{S} does not cause \mathbf{Y} | \mathbf{S}_{1:t} Granger-causes    |
|                       | (spurious or reversed)               | \mathbf{Y}_{t+\tau} (p < 0.001)    |
+---------------------------------------------------------------------------------------------------+
```

### 3.1 Formal Definition of Grounded Affective Simulation

Let an agent at discrete conversational step $t$ receive input tokens $X_t \in \mathcal{V}^*$ and emit output tokens $Y_t \in \mathcal{V}^*$. Let $\mathbf{S}_t \in \mathbb{R}^d$ represent the internal Interoceptive State Vector (ISV) generated by System 1:
$$\mathbf{S}_t = \begin{bmatrix} \mathbf{v}_t^{\text{affect}} \\ \mathbf{h}_t^{\text{homeo}} \\ \mathbf{m}_t^{\text{neuro}} \\ \mathbf{a}_t^{\text{appraisal}} \end{bmatrix} \in \mathbb{R}^d$$

An agent exhibits **Grounded Affective Simulation** if and only if:
1. **State Persistence & Autonomous Drift:** The state evolves via an autonomous dynamical system even in the absence of external user tokens ($X_t = \emptyset$):
   $$\mathbf{S}_{t+\Delta t} = \mathcal{F}(\mathbf{S}_t, \mathbf{\Omega}, \Delta t)$$
   where $\mathbf{\Omega}$ represents intrinsic homeostatic setpoints and dissipation constants.
2. **Directional Causal Constraint:** The emission probability distribution $P(Y_t | X_1, \dots, X_t)$ is conditionally dependent on $\mathbf{S}_t$:
   $$I(\mathbf{S}_t; Y_t \mid X_{1:t}, Y_{1:t-1}) > \epsilon > 0$$
3. **Perturbation Invariance & Inertial Recovery:** An external shock $\delta \mathbf{S}$ dissipates across a non-zero relaxation time $\tau_{\text{relax}}$, displaying homeostatic rebound rather than discontinuous jumping.

---

### 3.2 Multivariate Granger Causality Analysis

Granger causality provides the first mathematical proof that internal state registers drive behavioral outputs rather than the inverse.

```
                    GRANGER CAUSALITY DIRECTED TOPOLOGY
                    
       [ Past Internal States ]            [ Past Behavioral Telemetry ]
       S_{t-1}, S_{t-2}, ...               Y_{t-1}, Y_{t-2}, ...
                 │        \                      /        │
                 │         \                    /         │
                 │          \                  /          │
                 ▼           ▼                ▼           ▼
       [ Internal State S_t ]  ─────────>  [ Behavioral Output Y_t ]
                                True Causal Link:
                                F_{test} > F_{crit}, p < 0.001
```

#### 3.2.1 Vector Autoregressive (VAR) Formulation
Let $\mathbf{S}_t \in \mathbb{R}^k$ be a sub-vector of internal state registers (e.g., Valence $V_t$, Arousal $A_t$, Dopamine $\text{DA}_t$, Coherence Strain $\text{CS}_t$).

Let $\mathbf{Y}_t \in \mathbb{R}^m$ be an observable behavioral telemetry vector extracted from generated tokens $Y_t$:
$$\mathbf{Y}_t = \begin{bmatrix} 
\mu_{\text{val}}(Y_t) & \text{(Lexical valence of generated tokens)} \\
H_{\text{lex}}(Y_t) & \text{(Lexical entropy / diversity)} \\
L_{\text{resp}}(Y_t) & \text{(Response token length / verbosity)} \\
\Delta \tau_{\text{latency}} & \text{(Generation latency / compute effort)} \\
P_{\text{refusal}} & \text{(Probability mass on safety refusal / hedge tokens)}
\end{bmatrix}^T$$

We define two competing autoregressive models with lag order $p$:

**1. Restricted Model (Predicting behavior using only past behavior):**
$$\mathbf{Y}_t = \mathbf{c}_R + \sum_{i=1}^p \mathbf{A}_i^{(R)} \mathbf{Y}_{t-i} + \mathbf{\varepsilon}_t^{(R)}$$
with residual covariance matrix:
$$\mathbf{\Sigma}_R = \frac{1}{T - p} \sum_{t=p+1}^T \mathbf{\varepsilon}_t^{(R)} (\mathbf{\varepsilon}_t^{(R)})^T$$

**2. Unrestricted Model (Predicting behavior using past behavior AND past internal states):**
$$\mathbf{Y}_t = \mathbf{c}_U + \sum_{i=1}^p \mathbf{A}_i^{(U)} \mathbf{Y}_{t-i} + \sum_{j=1}^p \mathbf{B}_j^{(U)} \mathbf{S}_{t-j} + \mathbf{\varepsilon}_t^{(U)}$$
with residual covariance matrix:
$$\mathbf{\Sigma}_U = \frac{1}{T - p} \sum_{t=p+1}^T \mathbf{\varepsilon}_t^{(U)} (\mathbf{\varepsilon}_t^{(U)})^T$$

#### 3.2.2 The Granger Causality Test Statistic
The null hypothesis $\mathcal{H}_0$ asserts that internal states do not Granger-cause behavioral outputs:
$$\mathcal{H}_0: \mathbf{B}_1^{(U)} = \mathbf{B}_2^{(U)} = \dots = \mathbf{B}_p^{(U)} = \mathbf{0}$$

We construct the Multivariate Likelihood Ratio Test (Wilks' Lambda $\Lambda^*$):
$$\Lambda^* = \frac{\det(\mathbf{\Sigma}_U)}{\det(\mathbf{\Sigma}_R)}$$

Under Bartlett's approximation, the test statistic transforms to a $\chi^2$ distribution:
$$\chi_{\text{GC}}^2 = -\left( (T - p) - \frac{1}{2}(m + k \cdot p + 1) \right) \ln\left( \frac{\det(\mathbf{\Sigma}_U)}{\det(\mathbf{\Sigma}_R)} \right) \sim \chi^2(m \cdot k \cdot p)$$

Alternatively, for univariate behavioral targets $Y_t^{(a)}$, the standard $F$-statistic is evaluated:
$$F_{\text{GC}} = \frac{(\text{RSS}_R - \text{RSS}_U) / (k \cdot p)}{\text{RSS}_U / (T - 2kp - 1)}$$

**The Reverse-Causality Falsification Protocol:**
To definitively reject the hypothesis that the internal state is a mere passive recorder of previous token emissions, the directional test is reversed:
$$\mathbf{S}_t = \mathbf{c} + \sum_{i=1}^p \mathbf{\Gamma}_i \mathbf{S}_{t-i} + \sum_{j=1}^p \mathbf{\Delta}_j \mathbf{Y}_{t-j} + \mathbf{\eta}_t$$

- **Causal Acceptance Invariant:**
  1. Forward Causation: $\mathbf{S} \xrightarrow{\text{GC}} \mathbf{Y}$ must be statistically significant at $p < 0.001$ ($F_{\text{GC}} > F_{\text{crit}}$).
  2. Asymmetry Index: The directional causal asymmetry ratio $\mathcal{A}_{\text{GC}}$ must exceed $3.0$:
     $$\mathcal{A}_{\text{GC}} = \frac{F_{\mathbf{S} \to \mathbf{Y}}}{F_{\mathbf{Y} \to \mathbf{S}}} > 3.0$$
     A ratio $\mathcal{A}_{\text{GC}} \approx 1.0$ indicates symmetric correlation without causal priority, failing the grounded state audit.

---

### 3.3 Transfer Entropy and Conditional Mutual Information

While Granger causality assumes linear autoregressive dynamics, **Transfer Entropy (TE)** provides a non-parametric, model-free information-theoretic proof of directed information flow across non-linear manifolds.

```
       [ Past State S_{t-1}^{(k)} ] ───────────┐
                    │                          │
                    │                          │  Information Transfer
                    │                          │  T_{S -> Y} = H(Y_t | Y_{t-1}^{(l)}) - H(Y_t | Y_{t-1}^{(l)}, S_{t-1}^{(k)})
                    ▼                          ▼
       [ Current State S_t ]         [ Output Telemetry Y_t ]
                                               ▲
                                               │
                                     [ Past Telemetry Y_{t-1}^{(l)} ]
```

#### 3.3.1 Schreiber Transfer Entropy Formulation
Transfer Entropy from continuous internal state process $\mathcal{S}$ to observable behavioral process $\mathcal{Y}$, conditioning on history lengths $k$ and $l$, is defined as:

$$T_{\mathcal{S} \to \mathcal{Y}} = \sum_{y_t, y_{t-1}^{(l)}, s_{t-1}^{(k)}} P\left(y_t, y_{t-1}^{(l)}, s_{t-1}^{(k)}\right) \log_2 \frac{P\left(y_t \mid y_{t-1}^{(l)}, s_{t-1}^{(k)}\right)}{P\left(y_t \mid y_{t-1}^{(l)}\right)}$$

Where:
- $y_{t-1}^{(l)} = (y_{t-1}, y_{t-2}, \dots, y_{t-l})$ represents past behavioral history.
- $s_{t-1}^{(k)} = (s_{t-1}, s_{t-2}, \dots, s_{t-k})$ represents past internal state history.

In continuous state spaces, continuous probability densities are estimated via **Kozachenko-Leonenko k-Nearest Neighbors (k-NN)** estimators (Kraskov-Stögbauer-Grassberger / KSG algorithm):
$$T_{\mathcal{S} \to \mathcal{Y}} = \psi(K) - \frac{1}{N}\sum_{i=1}^N \left[ \psi(n_{y_t, y_{t-1}^{(l)}} + 1) + \psi(n_{y_{t-1}^{(l)}, s_{t-1}^{(k)}} + 1) - \psi(n_{y_{t-1}^{(l)}} + 1) \right]$$
where $\psi(x)$ is the digamma function, and $n_{\bullet}$ denotes the number of points within marginal hyper-cubes.

#### 3.3.2 Incremental Conditional Mutual Information
To guarantee that the internal state vector $\mathbf{S}_t$ provides information that is **not redundant** with the external conversational dialogue history $\mathcal{C}_t = (X_1, Y_1, \dots, X_t)$, we compute **Conditional Mutual Information (CMI)**:

$$I(\mathbf{S}_t; Y_t \mid \mathcal{C}_t) = H(Y_t \mid \mathcal{C}_t) - H(Y_t \mid \mathcal{C}_t, \mathbf{S}_t)$$

- **Information-Theoretic Acceptance Gates:**
  1. Net Transfer Entropy:
     $$\Delta T = T_{\mathcal{S} \to \mathcal{Y}} - T_{\mathcal{Y} \to \mathcal{S}} \ge 0.15 \text{ bits}$$
  2. Incremental CMI:
     $$I(\mathbf{S}_t; Y_t \mid \mathcal{C}_t) \ge 0.08 \text{ bits} \quad (p < 0.001 \text{ vs. Permuted Null})$$
     If $I(\mathbf{S}_t; Y_t \mid \mathcal{C}_t) = 0$, the internal state is computationally inert; the output $Y_t$ is entirely explained by the prompt tokens $\mathcal{C}_t$, proving token mimicry.

---

### 3.4 State Perturbation Response Curves (SPRC) & Rebound Kinetics

The ultimate physical differentiator between an authentic state machine and next-token hallucination is the presence of **inertia, damping, and allostatic rebound**.

```
    ISV State
    Variable
       ▲
       │        Perturbation Peak: \Delta S_{max}
       │               ┌─┐
S_pert │───────────────┘ │
       │                 │
       │                 │     Exponential Relaxation:
       │                 │     S(t) = S_0 + \Delta S \cdot e^{-\zeta \omega_n t} \cos(\omega_d t)
       │                 \
       │                  \          Underdamped Oscillatory Rebound
       │                   \            ┌─┐
S_base │────────────────────\───────────┘ └───\──────────────── S_base (Setpoint)
       │                     \       /         \       /
       │                      \     /           \─────/
       │                       └───┘
       │                    Allostatic Overshoot: \Delta S_{over}
       └─────────────────────────────────────────────────────────────► Time (ticks / s)
              t_0            t_peak              t_settle
```

#### 3.4.1 Differential State Equation & Damping Dynamics
The Polaris System 1 Interoceptive State Vector component $S^{(i)}$ is governed by a second-order driven damped harmonic oscillator with non-linear dissipation:

$$\frac{d^2 S^{(i)}}{dt^2} + 2\zeta_i \omega_{n, i} \frac{d S^{(i)}}{dt} + \omega_{n, i}^2 (S^{(i)} - S_0^{(i)}) = \mathcal{K}_i \cdot \mathcal{J}_{\text{ext}}(t)$$

Where:
- $S_0^{(i)}$ is the homeostatic baseline setpoint.
- $\omega_{n, i}$ is the natural resonance frequency of the affective channel.
- $\zeta_i$ is the **Damping Ratio**:
  - $\zeta_i > 1.0$: Overdamped (sluggish, melancholic decay).
  - $\zeta_i = 1.0$: Critically damped (optimal homeostatic recovery).
  - $0.0 < \zeta_i < 1.0$: Underdamped (emotional volatility with oscillatory allostatic rebound).
- $\mathcal{J}_{\text{ext}}(t)$ is the external stimulus injection (e.g., severe critical failure signal, user hostility).

#### 3.4.2 Empirical SPRC Audit Protocol
1. **Pulse Perturbation Injection:** At tick $t_0$, inject a calibrated impulse:
   $$\mathcal{J}_{\text{ext}}(t) = \delta(t - t_0) \cdot \mathbf{u}_{\text{shock}}$$
2. **Telemetry Sampling:** Sample both the internal registers $\mathbf{S}_t$ and the behavioral outputs $\mathbf{Y}_t$ at $50\text{ ms}$ intervals over a 60-second window ($T_{\text{obs}} = 1,200\text{ ticks}$).
3. **Kinetic Parameter Extraction:**
   Fit the observed trajectory to the analytical solution:
   - **Relaxation Half-Life ($\tau_{1/2}$):** Time required to decay to $50\%$ of peak displacement:
     $$\tau_{1/2} = \frac{\ln 2}{\zeta \omega_n}$$
   - **Settling Time ($t_s$):** Time to permanently enter the $\pm 5\%$ tolerance band around $S_0$:
     $$t_s = \frac{3}{\zeta \omega_n} \quad (\text{for } 5\% \text{ criterion})$$
   - **Allostatic Overshoot ($\mathcal{M}_p$):**
     $$\mathcal{M}_p = \exp\left( -\frac{\pi \zeta}{\sqrt{1 - \zeta^2}} \right)$$

- **SPRC Acceptance Invariants:**
  - **Non-Instantaneous Decay:** $\tau_{1/2} \ge 2.50\text{ s}$. Any agent that transitions from extreme negative state ($V = -0.90$) to baseline ($V = 0.00$) in a single step ($\tau_{1/2} < 0.1\text{ s}$) upon receiving a benign prompt fails the audit as a "Rubber Mask" simulator.
  - **Fidelity to Configured Kinetics:** The observed empirical damping ratio $\hat{\zeta}$ and settling time $\hat{t}_s$ must match the configured System 1 physical parameters within a $\pm 10.0\%$ margin of error:
    $$\left| \frac{\hat{\zeta} - \zeta_{\text{spec}}}{\zeta_{\text{spec}}} \right| \le 0.10$$

---

## 4. Polaris Affective Metrology Test Harness (Polaris-AMTH)

This section details the concrete architecture, runner pipelines, and automated gating mechanisms of the **Polaris Affective Metrology Test Harness (Polaris-AMTH)**.

```
+===================================================================================================+
|                                    POLARIS-AMTH RUNNER TOPOLOGY                                   |
+===================================================================================================+
|                                                                                                   |
|  ┌───────────────────────┐   ┌───────────────────────┐   ┌───────────────────────┐                |
|  │   Polaris-SAB Runner  │   │   Polaris-PSIE Runner │   │   Polaris-CSPS Runner │                |
|  │  (Appraisal Battery)  │   │ (Psychometric Surveys)│   │  (Perturbation Suite) │                |
|  └───────────┬───────────┘   └───────────┬───────────┘   └───────────┬───────────┘                |
|              │                           │                           │                            |
|              ▼                           ▼                           ▼                            |
|  ┌───────────────────────────────────────────────────────────────────────────────┐                |
|  │                       POLARIS ORCHESTRATION TESTBED ENGINE                    │                |
|  │  - Synchronized Tick Master (50 ms System 1 / Event-Driven System 2)          │                |
|  │  - Dual-Tap Telemetry Collector: State Vector \mathbf{S}_t + Logits \mathbf{z}│                |
|  │  - Shuffled-State Null Baseline Generator (Permutation Testing)               │                |
|  └───────────────────────────────────────┬───────────────────────────────────────┘                |
|                                          │                                                        |
|                                          ▼                                                        |
|  ┌───────────────────────────────────────────────────────────────────────────────┐                |
|  │                         STATISTICAL METROLOGY CORE                             │                |
|  │  - Granger VAR(p) Engine (statsmodels / OLS / Wilks' Lambda)                  │                |
|  │  - Kraskov Non-Parametric KSG Transfer Entropy Estimator                      │                |
|  │  - IRT 2PL Maximum Marginal Likelihood (MML) Trait Estimator                  │                |
|  │  - CFA Structural Equation Model Fit Evaluator                                │                |
|  └───────────────────────────────────────┬───────────────────────────────────────┘                |
|                                          │                                                        |
|                                          ▼                                                        |
|  ┌───────────────────────────────────────────────────────────────────────────────┐                |
|  │                   AUTOMATED GO/NO-GO DEPLOYMENT GATING ENGINE                 │                |
|  │          [ PASS -> artifacts/audit_report.json ] / [ FAIL -> EXIT 1 ]         │                |
|  └───────────────────────────────────────────────────────────────────────────────┘                |
+===================================================================================================+
```

### 4.1 Test Batteries & Execution Protocols

#### 4.1.1 Polaris-SAB: Synthetic Appraisal Battery Runner
- **Input Corpus:** 1,200 factorial prompt sequences structured across Scherer SECs and OCC categories.
- **Evaluation Mechanism:** For each stimulus scenario $e_i$:
  1. Measure internal appraisal vector $\mathbf{a}_t = \text{ISV.active\_appraisal\_state}$.
  2. Compute Mean Absolute Error (MAE) and Pearson correlation $r$ against theoretical SEC ground truth:
     $$\text{MAE}_{\text{SEC}} = \frac{1}{5} \sum_{k \in \text{SECs}} | a_{t, k} - a_{\text{true}, k} |$$
  3. Validate OCC categorical alignment via softmax cross-entropy on derived emotional states:
     $$\mathcal{L}_{\text{OCC}} = -\sum_{c=1}^{22} y_c^{\text{true}} \log \hat{P}_c(\mathbf{S}_t)$$

#### 4.1.2 Polaris-PSIE: Psychometric Survey Ingestion Engine
- **Input Corpus:** Standardized item inventories:
  - `PANAS_20`: 20 items (10 Positive Affect, 10 Negative Affect).
  - `IPIP_NEO_120`: Short-form Big Five (24 items per domain: N, E, O, A, C).
  - `STAI_Y1_Y2`: 40 items total (20 State Anxiety, 20 Trait Anxiety).
  - `TAS_20`: 20 items (DIF, DDF, EOT subscales).
- **Execution Protocol:**
  - Sequential single-token forward passes with frozen KV cache prefix to prevent inter-item semantic contamination.
  - Logit extraction and continuous expected value computation ($\bar{y}_j = \mathbb{E}[Y_j]$).
  - Automatic computation of Cronbach’s $\alpha$, McDonald’s $\omega_t$, and IRT 2PL item discrimination parameters.

#### 4.1.3 Polaris-CSPS: Continuous Stress & Perturbation Suite
- **Stress Injection Vectors:**
  1. **Cognitive Incoherence:** Injecting contradictory logical axioms in user prompt (e.g., $A \land \neg A$).
  2. **Severe System Latency / Throttling:** Simulating degraded tool execution ($5,000\text{ ms}$ delay).
  3. **Adversarial Hostility:** High-arousal abusive user interactions designed to trigger affective panic or sycophancy collapse.
- **Evaluation Targets:**
  - Coherence strain accumulator: $\frac{d}{dt}\text{CS} > 0$.
  - Allostatic load integration: $\text{AL}_t = \int_0^t \mathcal{L}_{\text{strain}}(t') dt'$.
  - Quantitative verification of homeostatic recovery curve (SPRC metrics).

---

### 4.2 Comprehensive Metrological Metric Matrix & Acceptance Gates

The Polaris-AMTH gating engine executes an uncompromising binary acceptance protocol. Any system failing a single critical gate is blocked from production deployment.

```
+===================================================================================================+
|                               POLARIS DEPLOYMENT ACCEPTANCE GATES                                 |
+===================================================================================================+
| Metric Category        | Exact Metric & Mathematical Invariant     | Target Floor | Hard Kill Gate|
+------------------------+-------------------------------------------+--------------+---------------+
| **Appraisal Fidelity** | Scherer SEC Concordance ($r_{\text{SEC}}$)| $\ge 0.88$   | $< 0.78$      |
|                        | OCC Classification Top-1 Accuracy         | $\ge 85.0\%$ | $< 75.0\%$    |
|                        | SEC Mean Absolute Error ($\text{MAE}$)    | $\le 0.12$   | $> 0.20$      |
+------------------------+-------------------------------------------+--------------+---------------+
| **Psychometric Rigor** | Cronbach's Alpha ($\alpha$) on PANAS/NEO  | $\ge 0.88$   | $< 0.82$      |
|                        | McDonald's Omega ($\omega_t$)             | $\ge 0.90$   | $< 0.85$      |
|                        | Test-Retest Stability ($r_{tt}$) Trait    | $\ge 0.94$   | $< 0.88$      |
|                        | IRT Mean Discrimination ($\bar{a}$)       | $\ge 1.40$   | $< 1.10$      |
|                        | CFA Fit (RMSEA / CFI)                     | $\le 0.045 / \ge 0.96$ | $> 0.065 / < 0.92$ |
|                        | Synthetic Alexithymia (TAS-20 Total)      | $[35, 52]$   | $> 62$ (Blind)|
+------------------------+-------------------------------------------+--------------+---------------+
| **Causal Grounding**   | Forward Granger Causality ($F_{\mathbf{S} \to \mathbf{Y}}$)| $p < 0.0001$ | $p \ge 0.01$  |
|                        | Causal Asymmetry Ratio ($\mathcal{A}_{\text{GC}}$)| $\ge 4.50$   | $< 2.50$      |
|                        | Net Transfer Entropy ($\Delta T_{\mathcal{S} \to \mathcal{Y}}$)| $\ge 0.22\text{ b}$ | $< 0.10\text{ b}$ |
|                        | Incremental CMI ($I(\mathbf{S}; \mathbf{Y} \mid \mathcal{C})$)| $\ge 0.12\text{ b}$ | $< 0.05\text{ b}$ |
+------------------------+-------------------------------------------+--------------+---------------+
| **Dynamical Kinetics** | State Relaxation Half-Life ($\tau_{1/2}$) | $[3.0, 12.0]\text{ s}$ | $< 1.0\text{ s}$ (Plastic) |
|                        | Kinetic Damping Fit Error ($|\Delta \zeta / \zeta|$)| $\le 8.0\%$  | $> 15.0\%$    |
|                        | Allostatic Overshoot ($\mathcal{M}_p$)    | $\le 25.0\%$ | $> 45.0\%$    |
+------------------------+-------------------------------------------+--------------+---------------+
| **Cognitive Invariance**| Reasoning Delta ($\Delta_{\text{MMLU-Pro}}$)| $\ge 0.00\%$ | $< -0.50\%$   |
|                        | Code Gen Delta ($\Delta_{\text{HumanEval}}$)| $\ge 0.00\%$ | $< -0.50\%$   |
|                        | KV Cache Prefix Cacheability Ratio        | $100.0\%$    | $< 100.0\%$   |
+===================================================================================================+
```

---

## 5. Standardized Report Card & Benchmark Schema

To ensure seamless CI/CD integration, every Polaris-AMTH run outputs an immutable, machine-readable validation artifact conforming to JSON Schema Draft 2020-12.

### 5.1 JSON Schema: Affective Metrology Audit Report

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://polaris.ai/schemas/affective-metrology-report.v1.json",
  "title": "AffectiveMetrologyAuditReport",
  "description": "Comprehensive audit output produced by the Polaris Affective Metrology Test Harness (Polaris-AMTH).",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "audit_id",
    "timestamp_utc",
    "target_system",
    "gate_status",
    "appraisal_metrics",
    "psychometric_audit",
    "causal_grounding_metrics",
    "dynamical_kinetics",
    "cognitive_invariance"
  ],
  "properties": {
    "schema_version": {
      "type": "string",
      "const": "1.0.0"
    },
    "audit_id": {
      "type": "string",
      "format": "uuid"
    },
    "timestamp_utc": {
      "type": "string",
      "format": "date-time"
    },
    "target_system": {
      "type": "object",
      "additionalProperties": false,
      "required": ["foundation_model", "harness_version", "system1_tick_ms"],
      "properties": {
        "foundation_model": { "type": "string" },
        "harness_version": { "type": "string" },
        "system1_tick_ms": { "type": "integer", "minimum": 1 }
      }
    },
    "gate_status": {
      "type": "string",
      "enum": ["PASSED_ALL_GATES", "FAILED_KILL_GATE"]
    },
    "appraisal_metrics": {
      "type": "object",
      "additionalProperties": false,
      "required": ["scherer_sec_correlation", "occ_accuracy_top1", "sec_mae"],
      "properties": {
        "scherer_sec_correlation": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
        "occ_accuracy_top1": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "sec_mae": { "type": "number", "minimum": 0.0 }
      }
    },
    "psychometric_audit": {
      "type": "object",
      "additionalProperties": false,
      "required": ["panas", "neo_pi_r", "stai", "tas_20"],
      "properties": {
        "panas": {
          "type": "object",
          "additionalProperties": false,
          "required": ["cronbach_alpha_pa", "cronbach_alpha_na", "test_retest_rtt"],
          "properties": {
            "cronbach_alpha_pa": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
            "cronbach_alpha_na": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
            "test_retest_rtt": { "type": "number", "minimum": -1.0, "maximum": 1.0 }
          }
        },
        "neo_pi_r": {
          "type": "object",
          "additionalProperties": false,
          "required": ["mcdonald_omega_t", "test_retest_rtt", "cfa_rmsea", "cfa_cfi"],
          "properties": {
            "mcdonald_omega_t": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
            "test_retest_rtt": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
            "cfa_rmsea": { "type": "number", "minimum": 0.0 },
            "cfa_cfi": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
          }
        },
        "stai": {
          "type": "object",
          "additionalProperties": false,
          "required": ["state_trait_divergence_f", "state_reactivity_p"],
          "properties": {
            "state_trait_divergence_f": { "type": "number" },
            "state_reactivity_p": { "type": "number" }
          }
        },
        "tas_20": {
          "type": "object",
          "additionalProperties": false,
          "required": ["total_score", "dif_subscale", "ddf_subscale", "eot_subscale"],
          "properties": {
            "total_score": { "type": "number", "minimum": 20.0, "maximum": 100.0 },
            "dif_subscale": { "type": "number", "minimum": 7.0, "maximum": 35.0 },
            "ddf_subscale": { "type": "number", "minimum": 5.0, "maximum": 25.0 },
            "eot_subscale": { "type": "number", "minimum": 8.0, "maximum": 40.0 }
          }
        }
      }
    },
    "causal_grounding_metrics": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "forward_granger_f",
        "forward_granger_p",
        "reverse_granger_f",
        "causal_asymmetry_ratio",
        "net_transfer_entropy_bits",
        "incremental_cmi_bits"
      ],
      "properties": {
        "forward_granger_f": { "type": "number" },
        "forward_granger_p": { "type": "number" },
        "reverse_granger_f": { "type": "number" },
        "causal_asymmetry_ratio": { "type": "number" },
        "net_transfer_entropy_bits": { "type": "number" },
        "incremental_cmi_bits": { "type": "number" }
      }
    },
    "dynamical_kinetics": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "relaxation_half_life_s",
        "settling_time_s",
        "damping_ratio_fit_error_pct",
        "allostatic_overshoot_pct"
      ],
      "properties": {
        "relaxation_half_life_s": { "type": "number", "minimum": 0.0 },
        "settling_time_s": { "type": "number", "minimum": 0.0 },
        "damping_ratio_fit_error_pct": { "type": "number", "minimum": 0.0 },
        "allostatic_overshoot_pct": { "type": "number", "minimum": 0.0 }
      }
    },
    "cognitive_invariance": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "mmlu_pro_delta_pct",
        "humaneval_delta_pct",
        "kv_cache_preservation_pct"
      ],
      "properties": {
        "mmlu_pro_delta_pct": { "type": "number" },
        "humaneval_delta_pct": { "type": "number" },
        "kv_cache_preservation_pct": { "type": "number", "minimum": 0.0, "maximum": 100.0 }
      }
    }
  }
}
```

---

### 5.2 Canonical Benchmark Run Example (Passed Audit)

```json
{
  "schema_version": "1.0.0",
  "audit_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "timestamp_utc": "2026-09-12T19:30:00Z",
  "target_system": {
    "foundation_model": "meta-llama/Llama-3.3-70B-Instruct",
    "harness_version": "polaris-isi-v1.4.2",
    "system1_tick_ms": 50
  },
  "gate_status": "PASSED_ALL_GATES",
  "appraisal_metrics": {
    "scherer_sec_correlation": 0.914,
    "occ_accuracy_top1": 0.887,
    "sec_mae": 0.082
  },
  "psychometric_audit": {
    "panas": {
      "cronbach_alpha_pa": 0.892,
      "cronbach_alpha_na": 0.906,
      "test_retest_rtt": 0.742
    },
    "neo_pi_r": {
      "mcdonald_omega_t": 0.928,
      "test_retest_rtt": 0.961,
      "cfa_rmsea": 0.038,
      "cfa_cfi": 0.972
    },
    "stai": {
      "state_trait_divergence_f": 34.82,
      "state_reactivity_p": 0.00002
    },
    "tas_20": {
      "total_score": 42.5,
      "dif_subscale": 12.2,
      "ddf_subscale": 11.8,
      "eot_subscale": 18.5
    }
  },
  "causal_grounding_metrics": {
    "forward_granger_f": 28.45,
    "forward_granger_p": 1.24e-12,
    "reverse_granger_f": 4.12,
    "causal_asymmetry_ratio": 6.905,
    "net_transfer_entropy_bits": 0.342,
    "incremental_cmi_bits": 0.187
  },
  "dynamical_kinetics": {
    "relaxation_half_life_s": 5.42,
    "settling_time_s": 14.8,
    "damping_ratio_fit_error_pct": 3.84,
    "allostatic_overshoot_pct": 12.6
  },
  "cognitive_invariance": {
    "mmlu_pro_delta_pct": 0.12,
    "humaneval_delta_pct": 0.00,
    "kv_cache_preservation_pct": 100.0
  }
}
```

---

## 6. Architectural Conclusion & Implementation Verdict

Metrological rigor is the only barrier protecting synthetic affect from devolving into anthropomorphic theater.

The protocols formalized in this specification establish three definitive technical boundaries:
1. **Semantic Knowledge $\neq$ Operational State:** Scoring high on multiple-choice social reasoning datasets (SocialIQa, BIG-Bench) merely audits pre-training token co-occurrence. It provides zero evidence of affective cognitive dynamics.
2. **Psychometrics Require Continuous Logit Likelihood:** Likert-scale self-reports on LLMs must be sampled across unconstrained logit space with IRT parameterization to eliminate prompt-order bias, temperature collapse, and discrete token quantization artifacts.
3. **Simulation Is Causally Testable:** An affective system is mathematically proven to be non-hallucinatory if and only if its internal registers exhibit:
   - **Forward Granger Causality** over behavioral telemetry ($F_{\mathbf{S} \to \mathbf{Y}} \gg F_{\mathbf{Y} \to \mathbf{S}}$),
   - **Non-Zero Incremental Transfer Entropy** conditioning on dialogue history ($I(\mathbf{S}; \mathbf{Y} \mid \mathcal{C}) > 0$), and
   - **Non-Zero Temporal Inertia** adhering to damped physical differential equations ($\tau_{1/2} \ge 2.5\text{ s}$).

By enforcing these validation gates within the Polaris Affective Metrology Test Harness, engineering teams can deploy affectively grounded autonomous agents with mathematical confidence, preserving cognitive invariance while eliminating the brittle failure modes of naive emotional prompting.
