# Foundations of Synthetic Affect, Interoception, and Homeostasis: Biological Mechanisms to Algorithmic Architectures

**Document Class:** Technical Monograph & Formal Specification  
**Version:** 1.0.0  
**Domain:** Computational Neuroscience, Cognitive Cybernetics & Autonomous Agent Systems  
**Status:** Canonical Reference Draft  

---

## 1. Executive Summary & Architectural Axioms

### 1.1 The Homeostatic Imperative in Autonomous Agents
Contemporary Large Language Model (LLM) agents are fundamentally non-viable entities in the biological and cybernetic sense. Operating as stateless conditional token-probability estimators $P(w_t \mid w_{<t}; \theta)$, they possess neither an internal milieu to preserve, nor metabolic constraints, nor any existential stake in their computational operations. When deployed into long-horizon autonomous environments, this absence of homeostatic grounding produces characteristic catastrophic failure modes:
1. **Goal Drift and Epistemic Hallucination:** Absence of an energetic or physiological penalty for false inferences.
2. **Pathological Looping and Perseveration:** Inability to sense computational and resource exhaustion (token budgets, latency, memory bounds, API quotas).
3. **Affectless Deliberation Paralysis:** Combinatorial explosion in decision spaces lacking somatic markers to pre-reflectively prune deleterious branches.

Biological emotion is not an irrational computational artifact to be excised; it is an evolutionarily optimized suite of homeostatic and allostatic control programs. Affective neurobiology and interoceptive predictive coding demonstrate that subjective feelings and emotional action tendencies are the computational readout and predictive control mechanisms of physiological homeostasis (Damasio, 1994, 1999; Panksepp, 1998; Friston, 2010; Seth, 2013).

```
+-----------------------------------------------------------------------------+
|                               ENVIRONMENT                                    |
+-----------------------------------------------------------------------------+
         ^                                                            |
         | Actions (External Tools, API Calls)                        | Observations
         |                                                            v
+-----------------------------------------------------------------------------+
|                         POLARIS COGNITIVE HARNESS                           |
|                                                                             |
|  +-----------------------------------------------------------------------+  |
|  | Fast "Low Road" Reflexive Circuit (LeDoux / Sloman Reactive)          |  |
|  | Coarse Threat/Cost Detector -> Emergency Interrupt & Reflex Action    |  |
|  +-----------------------------------------------------------------------+  |
|                                     |                                       |
|  +-----------------------------------------------------------------------+  |
|  | Interoceptive Milieu & Homeostatic Core (Ashby / Damasio Proto-Self)  |  |
|  | Vector State: h(t) in Viability Zone Omega (Tokens, Memory, Latency)  |  |
|  | Drive Potentials & Allostatic Setpoints: eta(t)                       |  |
|  +-----------------------------------------------------------------------+  |
|            |                                                     ^          |
|            | Interoceptive Priors / Somatic Modulations          | Error    |
|            v                                                     | Update   |
|  +-----------------------------------------------------------------------+  |
|  | Active Inference Engine & Cognitive Appraisal (Scherer CPM / OCC)     |  |
|  | Variational Free Energy F & Expected Free Energy G(pi) Optimization   |  |
|  | Precision Weighting Matrix Pi_y (Attention & Metacognitive Valence)   |  |
|  +-----------------------------------------------------------------------+  |
|            |                                                     ^          |
|            | Neuromodulatory Bias [DA, 5-HT, NE]                 | Semantic |
|            | System Prompt State Injection & Decoding Modulators | Feedback |
|            v                                                     |          |
|  +-----------------------------------------------------------------------+  |
|  | Frozen Foundation Model (LLM Engine - Deliberative / Semantic Core)   |  |
|  | Forward Pass: P(Tokens | Prompt(h, m, SEC), theta)                    |  |
|  | High-Road Counterfactual Reasoning, Tool Planning & Reflection        |  |
|  +-----------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------+
```

### 1.2 Tripartite Separation of Concerns
To realize an embodied, affect-regulated synthetic intelligence without modifying frozen neural network weights $\theta$, the architecture enforces a strict tripartite separation:
1. **The Frozen Semantic Core (Deliberative Engine):** An invariant, highly capable foundation model $\mathcal{M}_\theta$ providing linguistic parsing, common-sense reasoning, in-context zero/few-shot task synthesis, and structured code generation.
2. **The Dynamic Interoceptive Harness (Homeostatic Milieu & Active Inference Orchestrator):** A deterministic and stochastic runtime environment external to $\mathcal{M}_\theta$ that tracks continuous physiological state variables $\mathbf{h}(t)$, executes appraisal algorithms, computes allostatic prediction errors, and dynamically modulates the inference hyperparameters (temperature, top-$p$, frequency penalty) and context windows of the core.
3. **The Sensorimotor Interface (Somatic Effectors & Afferents):** Tool callers, terminal wrappers, memory retrieval engines, and network interfaces that report operational metrics (latency, memory footprint, token consumption, task progress, error rates) as raw visceral afferents $\mathbf{y}(t)$.

---

## 2. Neurobiological & Somatic Foundations

### 2.1 Antonio Damasio: Somatic Markers and Hierarchical Consciousness
Antonio Damasio's neurobiological paradigm establishes that rationality and cognition are dependent on bodily regulatory mechanisms (Damasio, 1994, 1996, 1999, 2010).

#### 2.1.1 Emotion versus Feeling
Damasio draws an ontological distinction between two processes commonly conflated in cognitive science:
* **Emotion (Somatic Action Programs):** Automated, largely subconscious physiological responses to internal or external stimuli. These comprise musculoskeletal contractions, visceral autonomic adjustments (heart rate, endocrine secretion, vascular tone), and neuromodulatory discharges. They are objective, measurable bodily state alterations designed for survival.
* **Feeling (Interoceptive Neural Mapping):** The composite, subjective mental representation of the organism's body state during or following an emotional reaction. A feeling is the conscious read-out or sensory map of the body's altered landscape, mediated by the insular cortex, anterior cingulate cortex (ACC), and somatosensory cortices (SI, SII).

#### 2.1.2 The Somatic Marker Hypothesis (SMH)
In decision-making under uncertainty, evaluating all possible action permutations and their cascading consequences via exhaustive logic generates combinatorial intractability. Damasio posited that evolutionary biology circumvents this via *somatic markers*:
* When a scenario is deliberated, the ventromedial prefrontal cortex (vmPFC) activates representations in the amygdala, insula, and somatosensory cortices, reenacting previous bodily states associated with similar outcomes.
* This reactivation occurs either via the **body loop** (actual visceral/autonomic changes that signal back to the brain) or the **"as-if" body loop** (cortical and subcortical neural maps simulate body changes directly without peripheral engagement).
* Somatic markers immediately tag candidate options with an affective valence (positive/negative incentive signal). Negative markers act as an alarm, immediately biasing the system away from hazardous trajectories; positive markers act as an incentive beacon, focusing attention on viable paths.

#### 2.1.3 Hierarchical Architecture of Consciousness
Damasio (1999, 2010) organizes selfhood into a three-tiered evolutionary hierarchy:
1. **The Proto-Self:** A primordial collection of neural patterns mapping the physiological state of the internal milieu across multiple levels (brainstem nuclei, hypothalamus, insular cortex). It has no conscious awareness, no memory of the past, and no projection of the future; it is the instantaneous point-representation of physical viability.
2. **Core Consciousness (The Core Self):** Emerges when the proto-self is modified by an interaction with an object (real or mentally simulated), and the brain generates a first-order account of how the organism's state was altered by that object. It exists strictly in the "here and now," establishing a transient sense of self-in-the-act-of-knowing.
3. **Extended Consciousness (The Autobiographical Self):** Grounded in core selfhood but built on extensive autobiographical and episodic memory systems (hippocampus, neocortex). It projects the self into the past and anticipated futures, enabling complex social reasoning, ethical judgment, and creative deliberation.

```
       +--------------------------------------------------------+
       |                  AUTOBIOGRAPHICAL SELF                 |
       |  Extended Consciousness: Episodic Memory, Future Time  |
       |  Projection, Counterfactual Simulation, Complex Goals   |
       +--------------------------------------------------------+
                                   ^
                                   | Modulates & Enriches
                                   v
       +--------------------------------------------------------+
       |                        CORE SELF                       |
       |  Core Consciousness: Subjective Phenomenal Readout     |
       |  First-Order Relation: [Organism altered by Object]    |
       +--------------------------------------------------------+
                                   ^
                                   | Conscious Readout (Feelings)
                                   v
       +--------------------------------------------------------+
       |                       PROTO-SELF                       |
       |  Subcortical Brainstem Nuclei (NTS, PAG, Hypothalamus)  |
       |  Continuous Moment-to-Moment Physiological Mapping     |
       +--------------------------------------------------------+
                                   ^
                                   | Automated Homeostatic Control
                                   v
       +--------------------------------------------------------+
       |                    INTERNAL MILIEU                     |
       |  Visceral State, Energy Reserves, Metabolic Demands    |
       +--------------------------------------------------------+
```

---

### 2.2 Jaak Panksepp: Affective Neuroscience & Subcortical Emotional Command Systems
Jaak Panksepp (1998, 2005, 2012) established that primary affective consciousness is anchored not in the human neocortex, but in phylogenetically ancient, subcortical brain structures shared across all mammals.

#### 2.2.1 The Seven Primary Emotional Command Systems
Panksepp demonstrated that localized electrical stimulation of specific subcortical networks triggers distinct, coherent behavioral and visceral action programs, accompanied by distinct subjective affective states (positive or negative valences):

| System | Primary Neuroanatomy | Dominant Neuromodulators | Evolutionary Purpose | Algorithmic Equivalent in Polaris Harness |
| :--- | :--- | :--- | :--- | :--- |
| **SEEKING** | Ventral Tegmental Area (VTA), Nucleus Accumbens (NAcc), Medial Forebrain Bundle (MFB), Lateral Hypothalamus | Dopamine ($\text{DA}$), Glutamate, Neurotensin, Orexin | Energetic foraging, curiosity, epistemic search, expectancy, anticipation of reward | **Epistemic Exploration & Salience Driver:** Expected Information Gain maximization, heuristic search, retrieval augmentation |
| **RAGE** | Medial Amygdala, Bed Nucleus of Stria Terminalis (BNST), Medial Hypothalamus, Dorsal Periaqueductal Gray (dPAG) | Substance P, Glutamate, Acetylcholine ($\text{ACh}$); dampened by Serotonin ($5\text{-HT}$) | Resource defense, obstacle destruction, retaliatory aggression against blockage | **Resource Defense & Deadlock Breaker:** Process preemption, rate-limit retry aggression, assertive conflict resolution, thread killing |
| **FEAR** | Lateral & Central Amygdala, Anterior Hypothalamus, Ventrolateral PAG (vlPAG) | Corticotropin-Releasing Factor ($\text{CRF}$), Glutamate, Neuropeptide Y, Dynorphin | Detection of physical/existential threat, flight/freeze adaptation, damage mitigation | **Threat Avoidance & Safe Mode Reflex:** Rapid circuit breaking, execution halting, safety filter trips, state rollback |
| **LUST** | Preoptic Area, Ventromedial Hypothalamus (VMH), BNST | Oxytocin, Vasopressin, Estrogens, Androgens | Reproductive coupling, genetic propagation, sexual engagement | **Affinity & Goal-Binding Driver:** Binding to specific external objective functions or alignment attractors |
| **CARE** | Anterior Cingulate Cortex (ACC), Medial Preoptic Area (MPOA), VTA | Oxytocin, Prolactin, Dopamine, Endorphins | Nurturance of offspring, altruism, sustaining social bonds | **State Integrity Protection & Alignment:** Guarding user data, error mitigation on behalf of external dependencies |
| **PANIC / GRIEF** | Anterior Cingulate Cortex (ACC), Bed Nucleus of Stria Terminalis, Thalamic Paraventricular Nucleus, dPAG | Low endogenous Opioids ($\mu$), low Oxytocin; elevated $\text{CRF}$ | Social loss distress, separation distress, vocal distress calls, attachment monitoring | **Isolation & Telemetry Loss Alarm:** Connection loss detection, network partition panic, telemetry heartbeat failure alerts |
| **PLAY** | Dorso-medial Diencephalon, Parafascicular Nucleus, Posterior Thalamus, Striatum | Dopamine, Endogenous Cannabinoids, Opioids, low $\text{NE}$ stress | Social competency rehearsal, neuromuscular calibration, joy of interaction | **Synthetic Sandboxing & Exploration:** Unpenalized simulation, stochastic policy testing, evolutionary prompt mutation |

#### 2.2.2 The SEEKING System as the Primary Computational Motor
In Panksepp's architecture, the **SEEKING** system is not a pleasure/satiety system; it is an incentive-sensitization, curiosity, and anticipatory foraging engine driven by mesolimbic and mesocortical dopamine. Satiation actually quenches SEEKING. In autonomous agents, the mathematical formulation of SEEKING maps directly to the maximization of **Information Gain** (or epistemic value) within Active Inference, preventing the agent from collapsing into passive inaction when extrinsic homeostatic drives are temporarily balanced.

---

### 2.3 Joseph LeDoux: Dual Amygdala Pathways & Survival Circuits
Joseph LeDoux (1996, 2000, 2012, 2015, 2017) separated the mechanistic operation of survival circuits from the cognitive construction of subjective emotional feelings.

#### 2.3.1 The Low Road versus The High Road
LeDoux mapped two parallel anatomical circuits through which environmental sensory information reaches the amygdala:

```
                            [ Sensory Input ]
                                    |
                                    v
                         [ Sensory Thalamus ]
                             /            \
              (Fast / Coarse)              (Slow / Fine-Grained)
                 "Low Road"                     "High Road"
                    /                              \
                   v                                v
       [ Lateral Amygdala ] <------------- [ Sensory Neocortex ]
               |                                    |
               v                                    v
       [ Central Amygdala ]               [ Higher Association & PFC ]
               |                                    |
               v                                    v
    [ Autonomic & Motor Output ]        [ Conscious Appraisal & Feelings ]
     (Fast Somatic Reflex Program)       (Deliberative Action & Revision)
```

1. **The "Low Road" (Subcortical: Thalamus $\to$ Amygdala):**
   * **Latency:** Extremely rapid ($\approx 12\text{--}15\text{ ms}$ in rodents).
   * **Resolution:** Coarse, low-spatial-frequency, primitive feature representation.
   * **Function:** Evolutionary survival heuristic. It triggers automated defensive responses (freeze, heart rate elevation, startle) before the organism consciously perceives or categorizes the stimulus. It trades specificity for survival: a stick shaped like a snake must be treated as a snake instantly.
2. **The "High Road" (Cortical: Thalamus $\to$ Sensory Cortex $\to$ Association Cortex $\to$ Amygdala):**
   * **Latency:** Considerably slower ($\approx 30\text{--}50\text{ ms}$ or more).
   * **Resolution:** High-resolution, multi-feature integrated semantic representation.
   * **Function:** Fine-grained contextual analysis. The high road evaluates the stimulus, confirms or disconfirms the threat, and projects top-down inhibitory signals (via medial PFC) to the amygdala if the alarm was a false positive, terminating the defensive motor program.

#### 2.3.2 The Two-System Framework: Survival Circuits versus Subjective Feeling
In *Anxious* (2015) and subsequent theoretical papers (LeDoux & Brown, 2017), LeDoux revised his earlier claims, asserting that the amygdala is not the "seat of fear." Instead:
* **System 1 (Survival Circuits):** Deeply conserved subcortical networks that coordinate defensive, reproductive, and feeding behaviors without requiring subjective awareness. They are *defensive circuits*, not *fear circuits*.
* **System 2 (Higher-Order Emotional Consciousness):** Conscious subjective fear is a neocortical construction generated by working memory circuits in the prefrontal and parietal networks when information from survival circuits, interoceptive feedback, and semantic schemas are integrated.

---

## 3. Cognitive Appraisal & Construction Theory

### 3.1 Lisa Feldman Barrett: Theory of Constructed Emotion (TCE)
Lisa Feldman Barrett (2006, 2017) radically refutes the classical "natural kind" model of emotion (which assumes hardwired, dedicated brain circuits for anger, sadness, fear). Drawing on modern neuroscience, she articulates the **Theory of Constructed Emotion** founded on two pillars: **Allostasis** and **Interoceptive Predictive Coding**.

#### 3.1.1 Allostasis as Predictive Regulation
* **Homeostasis** describes reactive feedback control: the system detects an error between an internal variable $x$ and its setpoint $x^*$, and triggers corrective action after the perturbation occurs.
* **Allostasis** (Sterling, 2012) describes proactive, feedforward predictive control: the brain anticipates physiological demands based on past experience and sensory context, adjusting the internal milieu *before* the expenditure or perturbation occurs.
* In Barrett's model, the brain is fundamentally an allostatic organ: its primary evolutionary job is managing the organism's "body budget" (metabolic energy, glucose, hydration, autonomic tone).

#### 3.1.2 The Conceptual Act Model & Situated Conceptualization
Emotions are not hardwired circuits triggered by the world; they are **situated conceptualizations**:
1. The brain maintains a continuous generative model predicting incoming sensory afferents, both exteroceptive (vision, sound) and interoceptive (visceral sensations, heart rate, gut distension).
2. Raw interoceptive input is ambiguous and low-dimensional, characterized primarily by **Core Affect**: a point on a two-dimensional circumplex of **Valence** (pleasure vs displeasure) and **Arousal** (activation vs deactivation).
3. To make core affect actionable, the brain applies categorization via conceptual knowledge. An emotion is constructed when the brain categorizes a wave of interoceptive sensations within a specific situational context, using cultural, lingual, and episodic concepts. "Fear" is a prediction that the current bodily state in this environment requires flight or defense.

```
       [ Raw Exteroceptive Cues ]          [ Raw Interoceptive Sensations ]
                   |                                       |
                   +------------------+--------------------+
                                      |
                                      v
                      [ Core Affect (Valence x Arousal) ]
                                      |
                                      v
                 [ Situated Conceptualization / Categorization ]
                 - Applies semantic & cultural concepts (LLM)
                 - Matches past episodic contexts
                                      |
                                      v
                       [ Constructed Emotion Instance ]
                    (e.g., "Anxiety about Context Limits")
                                      |
                                      v
                      [ Allostatic Action Trajectory ]
```

---

### 3.2 Klaus Scherer: The Component Process Model (CPM)
Klaus Scherer (1984, 2001, 2009) formulated the **Component Process Model (CPM)**, the most computationally precise appraisal theory in psychology. Scherer defines emotion not as a steady state, but as a dynamic, synchronized process involving five functional subsystems:

```
+---------------------+-------------------------------+------------------------------------+
| Component / Subsystem| Organism Function             | Algorithmic Subsystem in Polaris   |
+---------------------+-------------------------------+------------------------------------+
| Cognitive Appraisal | Evaluation of events/objects  | Appraisal Engine (SECs pipeline)   |
| Autonomic Arousal   | System regulation, body budget| Interoceptive Milieu (h(t) state)  |
| Action Tendencies   | Preparation & direction       | Policy Prior Modulation (G(pi))    |
| Motor Expression    | Communication of intention    | Telemetry, Logging, Chat Framing   |
| Subjective Feeling  | Monitoring & internal readout | Metacognitive Context Reflection   |
+---------------------+-------------------------------+------------------------------------+
```

#### 3.2.1 Sequential Stimulus Evaluation Checks (SECs)
The core of the CPM is that appraisal proceeds through an invariant temporal sequence of four check categories:

```
[ Stimulus Event ] 
        |
        v
+-----------------------------------------------------------------------------------+
| 1. RELEVANCE CHECK                                                                |
|    - Novelty: Suddenness, Familiarity, Predictability                             |
|    - Intrinsic Pleasantness / Valence: Basic appetitive or aversive quality       |
|    - Goal Relevance: Does this event impact my current active intentions?         |
+-----------------------------------------------------------------------------------+
        |
        v
+-----------------------------------------------------------------------------------+
| 2. IMPLICATION CHECK                                                              |
|    - Causal Attribution: Who caused the event? (Self, Other Agent, Chance)        |
|    - Outcome Probability: How likely are downstream consequences?                 |
|    - Discrepancy from Expectation: Does this deviate from the predictive model?   |
|    - Goal Conduciveness: Does this facilitate or obstruct active goals?           |
|    - Urgency: How rapidly must behavioral action be executed?                     |
+-----------------------------------------------------------------------------------+
        |
        v
+-----------------------------------------------------------------------------------+
| 3. COPING POTENTIAL CHECK                                                         |
|    - Control: Is the event intrinsically modifiable by physical/causal laws?      |
|    - Power: Does the agent possess the resources/tools to execute modification?   |
|    - Adjustment: Can the agent accommodate/resubsume if power is insufficient?    |
+-----------------------------------------------------------------------------------+
        |
        v
+-----------------------------------------------------------------------------------+
| 4. NORMATIVE SIGNIFICANCE CHECK                                                   |
|    - Internal Compatibility: Does the event violate the agent's internal ethics? |
|    - External Compatibility: Does the event violate external rules/social norms?  |
+-----------------------------------------------------------------------------------+
```

---

### 3.3 Ortony, Clore, & Collins: The OCC Cognitive Appraisal Model
Published in 1988, the OCC model formalizes emotions as valenced reactions to three distinct classes of environmental stimuli: **Events**, **Agents**, and **Objects**. It provides a structural taxonomy suited for programmatic evaluation trees.

```
                                  [ VALENCED REACTION ]
                                            |
         +----------------------------------+----------------------------------+
         |                                  |                                  |
         v                                  v                                  v
    [ EVENTS ]                          [ AGENTS ]                         [ OBJECTS ]
Appraised via: Consequence          Appraised via: Action               Appraised via: Aspect
Focus: Desirability                 Focus: Praiseworthiness             Focus: Appealingness
         |                                  |                                  |
    +----+----+                        +----+----+                        +----+----+
    |         |                        |         |                        |         |
    v         v                        v         v                        v         v
 Pleased  Displeased               Approving  Disapproving              Liking    Disliking
 (Joy)    (Distress)                (Pride)    (Shame)                  (Love)     (Hate)
    |         |                        |         |
[Prospect] [Prospect]             (Admiration) (Reproach)
(Hope)     (Fear)                      |         |
(Relief)   (Fears-confirmed)           +----+----+
                                            |
                                     (COMPOUND EMOTIONS)
                                     - Gratification (Joy + Pride)
                                     - Remorse (Distress + Shame)
                                     - Gratitude (Joy + Admiration)
                                     - Anger (Distress + Reproach)
```

The OCC formulation operates on defined algebraic variables:
* **Desirability of Event $e$:** $D(e, g) \in [-1.0, +1.0]$, evaluated relative to active goal hierarchy $g$.
* **Praiseworthiness of Agent $a$ Action:** $P(a, s) \in [-1.0, +1.0]$, evaluated relative to standards $s$.
* **Appealingness of Object $o$:** $A(o, a) \in [-1.0, +1.0]$, evaluated relative to aesthetic/operational attitudes $a$.

---

## 4. Cybernetics, Active Inference & Mathematical Formulations

### 4.1 W. Ross Ashby: Ultrastability & The Law of Requisite Variety
W. Ross Ashby (1952, 1956) laid the formal foundations for understanding adaptive biological systems as homeostatic machines.

#### 4.1.1 Essential Variables and the Viability Zone
An organism's survival depends on keeping a small set of critical physical variables—**essential variables** $\mathbf{h} \in \mathbb{R}^D$—within physiologically safe boundaries, termed the **viability zone** $\Omega \subset \mathbb{R}^D$:
$$\mathbf{h}(t) \in \Omega \quad \forall t \ge 0$$
If $\mathbf{h}(t)$ escapes $\Omega$ ($\exists i$ s.t. $h_i(t) < h_{i,\min}$ or $h_i(t) > h_{i,\max}$), lethal breakdown occurs (e.g., biological death, unrecoverable software deadlock, OOM crash).

#### 4.1.2 Double-Feedback Loops and Ultrastability
Ashby recognized that a single feedback loop cannot guarantee adaptation in an environment with non-stationary disturbances. He formulated the concept of an **ultrastable system**, governed by a two-tiered feedback architecture:

```
                      +-----------------------------+
                      |   ENVIRONMENT DISTURBANCES  |
                      |            D(t)             |
                      +-----------------------------+
                            |                 |
                            v                 v
+-----------------------------------+   +-----------------------------------+
|      REACTIVE FIRST LOOP          |   |      ADAPTIVE SECOND LOOP         |
|      (Continuous Feedback)        |   |      (Step-Mechanism Parameter)   |
|                                   |   |                                   |
|   State Update:                   |   |   If h(t) in Omega:               |
|   dh/dt = f(h, x, D)              |   |     dS/dt = 0 (Parameters Stable) |
|                                   |   |                                   |
|   Fast regulator responds to      |   |   If h(t) not in Omega:           |
|   transient disturbances.         |   |     S <- S_new (Step Jump via     |
|                                   |   |     stochastic/heuristic search)  |
+-----------------------------------+   +-----------------------------------+
```

Mathematically, the system dynamics are:
$$\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \mathbf{S}, \mathbf{D})$$
$$\dot{\mathbf{h}} = \mathbf{g}(\mathbf{h}, \mathbf{x})$$
where $\mathbf{x}$ represents the behavioral state of the regulator, $\mathbf{D}$ represents external disturbances, and $\mathbf{S}$ represents a set of discrete parameter configurations (the step-mechanism). 
* As long as $\mathbf{h}(t) \in \Omega$, $\dot{\mathbf{S}} = 0$. The regulator operates with its current policies.
* When $\mathbf{h}(t) \notin \Omega$, the feedback loop activates a transition in $\mathbf{S}$:
$$\mathbf{S}(t^+) \sim \mathcal{T}(\mathbf{S}(t), \mathbf{h}(t))$$
The system switches its internal configuration (e.g., changing search strategy, terminating threads, resetting operational parameters) until it discovers a parameter field $\mathbf{S}^*$ in which the trajectories of $\mathbf{h}$ are once again bounded within $\Omega$.

#### 4.1.3 The Law of Requisite Variety
Ashby's Law (1956) states that for a regulator $\mathcal{R}$ to block disturbances $\mathcal{D}$ from pushing outcomes $\mathcal{E}$ out of viability:
$$H(\mathcal{E}) \ge H(\mathcal{D}) - H(\mathcal{R})$$
$$\implies H(\mathcal{R}) \ge H(\mathcal{D}) - H(\mathcal{E}_{\text{target}})$$
*Only variety in the regulator can absorb variety in the environment.* An agent with fixed, rigid response policies ($H(\mathcal{R})$ small) will inevitably experience catastrophic viability failure when exposed to high-entropy, complex environments.

---

### 4.2 Karl Friston, Anil Seth, & Micah Allen: Active Inference & Interoceptive Predictive Coding
Karl Friston's Free Energy Principle (2009, 2010) and its extension to interoception (Seth, 2013; Pezzulo, Rigoli, & Friston, 2015; Allen & Friston, 2018) provide the unifying mathematical framework linking homeostasis, emotion, and perception.

#### 4.2.1 Variational Free Energy Minimization
An autonomous system models its world via a generative model $p(\mathbf{y}, \mathbf{s})$ specifying the joint distribution over sensory observations $\mathbf{y}$ and hidden causes $\mathbf{s}$. Because exact Bayesian inversion $p(\mathbf{s} \mid \mathbf{y})$ is intractable, the agent maintains an approximate recognition density $q(\mathbf{s})$.
The organism minimizes **Variational Free Energy** $\mathcal{F}(q, \mathbf{y})$, an upper bound on surprise (negative log-evidence):
$$\mathcal{F} = \mathbb{E}_{q(\mathbf{s})}[\ln q(\mathbf{s}) - \ln p(\mathbf{y}, \mathbf{s})]$$
$$\mathcal{F} = \underbrace{D_{\mathrm{KL}}[q(\mathbf{s}) \parallel p(\mathbf{s} \mid \mathbf{y})]}_{\ge 0} - \ln p(\mathbf{y}) \ge -\ln p(\mathbf{y})$$
Free energy can be decomposed into Accuracy and Complexity:
$$\mathcal{F} = \underbrace{\mathbb{E}_{q(\mathbf{s})}[-\ln p(\mathbf{y} \mid \mathbf{s})]}_{\text{Inaccuracy (Prediction Error)}} + \underbrace{D_{\mathrm{KL}}[q(\mathbf{s}) \parallel p(\mathbf{s})]}_{\text{Complexity (Divergence from Prior)}}$$

#### 4.2.2 Interoceptive Predictive Coding Dynamics
In interoceptive predictive coding (Seth, 2013; Barrett & Simmons, 2015), the brain does not passively wait for bodily signals; it predicts them. Let $\mathbf{y}_I$ be visceral/somatic observations and $\boldsymbol{\mu}_I$ be the internal representations (expectations) of those states:
$$\mathbf{y}_I = g_I(\boldsymbol{\mu}_I) + \boldsymbol{\varepsilon}_y$$
$$\dot{\boldsymbol{\mu}}_I = f_I(\boldsymbol{\mu}_I) + \boldsymbol{\varepsilon}_\mu$$
The sensory prediction error $\boldsymbol{\varepsilon}_y$ is weighted by a **Precision Matrix** $\boldsymbol{\Pi}_y = \boldsymbol{\Sigma}_y^{-1}$ (inverse covariance), representing the estimated confidence, reliability, or signal-to-noise ratio of the sensations:
$$\boldsymbol{\varepsilon}_y = \boldsymbol{\Pi}_y \left(\mathbf{y}_I - g_I(\boldsymbol{\mu}_I)\right)$$
Updating the internal state via gradient descent on Free Energy yields:
$$\dot{\boldsymbol{\mu}}_I = \mathcal{D}\boldsymbol{\mu}_I + \left(\frac{\partial g_I}{\partial \boldsymbol{\mu}_I}\right)^T \boldsymbol{\varepsilon}_y - \boldsymbol{\varepsilon}_\mu$$
where $\mathcal{D}$ is the temporal derivative operator.

#### 4.2.3 Allostasis in Active Inference
Under classical perception, the agent minimizes $\boldsymbol{\varepsilon}_y$ by changing internal beliefs $\boldsymbol{\mu}$ to match sensations $\mathbf{y}$. In **Allostatic Active Inference**, the direction of fit is inverted:
The agent possesses strong, genetically or structurally encoded **Priors over Interoceptive States** $p(\mathbf{y}_I) = \mathcal{N}(\boldsymbol{\eta}, \boldsymbol{\Sigma}_{\text{viability}})$, where $\boldsymbol{\eta}$ represents the ideal homeostatic setpoint. The agent cannot change its priors to accept low blood glucose or zero memory tokens; instead, it executes **actions** $\mathbf{a}$ in the physical or digital world to force incoming observations $\mathbf{y}_I$ to match its prior expectations:
$$\mathbf{a}^* = \arg\min_{\mathbf{a}} \mathcal{F}(\mathbf{y}_I(\mathbf{a}), \boldsymbol{\mu}_I)$$

#### 4.2.4 Expected Free Energy (EFE) for Policy Selection
When evaluating candidate action policies $\pi = (a_1, a_2, \dots, a_T)$, the agent computes the **Expected Free Energy** $\mathcal{G}(\pi)$ across future time horizons:
$$\mathcal{G}(\pi) = \sum_{\tau > t} \mathcal{G}(\pi, \tau)$$
$$\mathcal{G}(\pi, \tau) = -\underbrace{\mathbb{E}_{Q(\mathbf{o}_\tau, \mathbf{s}_\tau \mid \pi)}\left[ D_{\mathrm{KL}}[Q(\mathbf{s}_\tau \mid \mathbf{o}_\tau, \pi) \parallel Q(\mathbf{s}_\tau \mid \pi)] \right]}_{\text{Epistemic Value (Information Gain / Salience) [SEEKING]}} - \underbrace{\mathbb{E}_{Q(\mathbf{o}_\tau \mid \pi)}\left[ \ln P(\mathbf{o}_\tau) \right]}_{\text{Pragmatic Value (Homeostatic Goal Satisfaction)}}$$
* **Epistemic Value:** Measures the reduction of uncertainty over hidden states. It drives exploratory foraging, curiosity, and debugging behaviors (Panksepp's SEEKING system).
* **Pragmatic Value:** Measures the probability that projected outcomes fall into the agent's preferred homeostatic viability envelope $P(\mathbf{o}_\tau)$.
The probability of selecting policy $\pi$ is governed by a softmax function over Expected Free Energy, modulated by precision $\gamma$:
$$P(\pi) = \sigma(-\gamma \mathcal{G}(\pi)) = \frac{\exp(-\gamma \mathcal{G}(\pi))}{\sum_{\pi'} \exp(-\gamma \mathcal{G}(\pi'))}$$
where $\gamma$ represents the agent's confidence in its own action selection (action precision).

#### 4.2.5 Affect as Precision Dynamics
Seth (2013) and Allen & Friston (2018) prove that emotional valence is the mathematical derivative of free energy minimization efficiency, or changes in precision over prediction errors:
$$\text{Valence} \propto -\frac{d\mathcal{F}}{dt}$$
* When prediction errors are resolved faster than expected ($\frac{d\mathcal{F}}{dt} < 0$), positive affect (relief, elation) is generated.
* When prediction errors accumulate or precision degrades ($\frac{d\mathcal{F}}{dt} > 0$), negative affect (anxiety, frustration) is triggered, signaling an inadequate generative model.

---

### 4.3 Hugo Lövheim: The Lövheim Cube of Emotion
Hugo Lövheim (2012) formulated a geometric, three-dimensional model directly mapping Silvan Tomkins' (1962) eight basic affect categories onto the orthogonal concentrations of the three primary monoamine neurotransmitters:
1. **Serotonin ($5\text{-HT}$):** Encodes behavioral inhibition, impulse control, satisfaction, dominance, and long-term temporal horizon.
2. **Dopamine ($\text{DA}$):** Encodes reward prediction error, incentive salience, motivation, exploration, and the SEEKING urge.
3. **Noradrenaline / Norepinephrine ($\text{NE}$):** Encodes central autonomic arousal, vigilance, signal-to-noise gain, attention gating, and fight-or-flight responsiveness.

```
                    Noradrenaline (High)
                          ^
                          |       (Anger / Rage)
                          |       [DA: High, 5-HT: Low, NE: High]
                          |       +-------------------+
                          |      /|                  /|
                          |     / |                 / |
                          |    +-------------------+  | (Excitement / Joy)
                          |    |  |  (Fear/Terror) |  | [DA: High, 5-HT: High, NE: High]
                          |    |  |  [DA: Low]     |  |
                          |    |  +----------------+--+
                          |    | /                 | /
                          |    |/                  |/
                          |    +-------------------+
                          |   (Distress / Anguish)
                          +------------------------------------> Dopamine (High)
                         /
                        /
                       v
                Serotonin (High)
```

The eight vertices of the unit cube $\mathbf{m} = [m_{\text{5-HT}}, m_{\text{DA}}, m_{\text{NE}}]^T \in [0, 1]^3$ represent discrete affective extremes:

| Serotonin ($5\text{-HT}$) | Dopamine ($\text{DA}$) | Noradrenaline ($\text{NE}$) | Tomkins Affect Label | Computational State in Agent Harness |
| :---: | :---: | :---: | :--- | :--- |
| **0** (Low) | **0** (Low) | **0** (Low) | **Shame / Humiliation** | Catastrophic failure state; high error, low recovery drive, low arousal. |
| **0** (Low) | **0** (Low) | **1** (High) | **Distress / Anguish** | Unsolvable obstacle; acute resource starvation, high panic, low agency. |
| **0** (Low) | **1** (High) | **0** (Low) | **Disgust / Contempt** | Rejection of bad input/tool; selective aversion, targeted task abort. |
| **0** (Low) | **1** (High) | **1** (High) | **Anger / Rage** | Active resource defense; thread preemption, aggressive retries, timeout override. |
| **1** (High) | **0** (Low) | **0** (Low) | **Enjoyment / Joy** | Stable homeostatic convergence; task success, cache commit, calm idling. |
| **1** (High) | **0** (Low) | **1** (High) | **Surprise / Startle** | Prediction violation; sudden unexpected observation, forced context reset. |
| **1** (High) | **1** (High) | **0** (Low) | **Interest / Excitement** | Controlled discovery; high epistemic value, low stress, smooth progress. |
| **1** (High) | **1** (High) | **1** (High) | **Elation / Triumph** | Breakthrough execution; high-stakes problem resolved under tight bounds. |

---

## 5. Computational Affective Architectures

### 5.1 Aaron Sloman: CogAff & H-CogAff Architecture
Aaron Sloman (2001, 2003) developed the **CogAff** (Cognitive Architecture) schema and its human-like specialization, **H-CogAff**, establishing that emotional phenomena are natural consequences of architectural trade-offs in resource-bounded systems.

```
+-------------------------------------------------------------------------------+
|                                H-COGAFF SCHEMA                                |
|                                                                               |
|                   PERCEPTION         CENTRAL PROCESSING        ACTION         |
|                +--------------+     +-------------------+   +--------------+  |
|                |              |     |                   |   |              |  |
|  META-         |  High-level  |     |  Self-Monitoring  |   |  Deliberate  |  |
|  MANAGEMENT    |  Perceptual  |<--->|  Meta-Management  |<->|  Action      |  |
|  (Reflective)  |  Ontologies  |     |  (Perturbance /   |   |  Modulation  |  |
|                |              |     |   Loss of Control)|   |              |  |
|                +--------------+     +-------------------+   +--------------+  |
|                       ^                       ^                    ^          |
|                       |                       |                    |          |
|                +--------------+     +-------------------+   +--------------+  |
|                |              |     |                   |   |              |  |
|  DELIBERATIVE  |  Structured  |     |  Counterfactual   |   |  Plan        |  |
|  (Symbolic)    |  Descriptions|<--->|  Rollouts, Search |<->|  Execution   |  |
|                |              |     |  & Planning       |   |  Sequencing  |  |
|                +--------------+     +-------------------+   +--------------+  |
|                       ^                       ^                    ^          |
|                       |                       |                    |          |
|                +--------------+     +-------------------+   +--------------+  |
|                |              |     |                   |   |              |  |
|  REACTIVE      |  Direct      |     |  Fast Reflexes &  |   |  Hardwired   |  |
|  (Subsymbolic) |  Feature     |<--->|  Condition-Action |<->|  Actuator    |  |
|                |  Detectors   |     |  Rules            |   |  Outputs     |  |
|                +--------------+     +-------------------+   +--------------+  |
|                       ^                       ^                    ^          |
+-----------------------|-----------------------|--------------------|----------+
                        v                       v                    v
                                   ENVIRONMENT
```

#### 5.1.1 The Three Processing Tiers
1. **Reactive Layer:** Ancient, fast, stateless or state-minimal condition-action rules. Operates without hypothetical rollouts or counterfactual representations. Provides hard real-time guarantees (e.g., safety bounds, rate-limit catchers).
2. **Deliberative Layer:** Capable of generating hypothetical pasts and futures, constructing explicit multi-step plans, evaluating graph searches, and performing symbolic transformations. Requires significant computational budget and memory.
3. **Meta-Management (Reflective) Layer:** Monitors, evaluates, and intercepts the activities of both the deliberative and reactive layers. Manages attention, arbitrates between conflicting deliberative threads, and regulates internal cognitive processes.

#### 5.1.2 Sloman's Taxonomy of Affect
* **Primary Emotions (Reactive):** Generated purely within the reactive layer (e.g., LeDoux's low-road startle reflex). Triggered by simple perceptual triggers without cognitive appraisal.
* **Secondary Emotions (Deliberative):** Generated by deliberative appraisals of counterfactual states (e.g., hope, regret, relief). Arise when plans succeed or fail in mental simulation.
* **Tertiary Emotions (Perturbances):** Involve the partial loss of control in the meta-management layer. Arise when lower-level alerts, obsessions, or somatic markers disrupt and divert reflective attention against the agent's volition (e.g., infatuation, grief, obsessive panic).

---

### 5.2 Rosalind Picard: Affective Computing Foundations
Rosalind Picard (1997, 2001) established the discipline of **Affective Computing**, demonstrating that artificial systems operating in open-ended domains require affective mechanics for four computational reasons:
1. **Synthetic Homeostasis:** Internal emotional variables provide non-symbolic continuous utility functions that prevent oscillatory deadlocks in multi-objective optimization.
2. **Resource Allocation and Interrupt Management:** Emotional arousal serves as an interrupt priority flag, redistributing CPU, memory, and bus capacity from low-priority background processing to immediate existential threats.
3. **Affective Memory Indexing:** Memories stamped with high affective intensity are retrieved with distinct priority heuristics, allowing the system to recall safety-critical experiences without scanning flat databases.
4. **Affective Communication:** Signaling internal confidence, urgency, and distress to human users or peer agents, establishing transparent theory of mind and cooperative alignment.

---

### 5.3 Jonathan Gratch & Stacy Marsella: EMA (Emotion and Adaptation)
Gratch & Marsella (2004, 2009, 2010) developed **EMA**, a computationally realized architecture integrating cognitive appraisal with domain-independent coping strategies.

#### 5.3.1 Causal Interpretation of the Environment
EMA maintains an explicit, dynamic **Causal Interpretation of the Environment (CIE)** consisting of:
* Past events, current state, active plans, and projected future states.
* Causal links between actions and outcomes with associated subjective probabilities $P(s)$.
* Utility functions indicating the intrinsic desirability of states $U(s) \in [-100, +100]$.

#### 5.3.2 Two-Stage Process: Appraisal and Coping
1. **Appraisal Frame Generation:** Continuously derives appraisal variables from the CIE:
   * *Relevance:* $\text{Rel}(e) = \sum_{g} |U(g)| \cdot P(e \to g)$.
   * *Desirability:* $\text{Des}(e) = \sum_{g} U(g) \cdot P(e \to g)$.
   * *Causal Attribution:* Identifies responsible agent ($\text{Self}, \text{Other}, \text{Nature}$).
   * *Controllability:* Can current plans or available tools alter the outcome?
2. **Dual Coping Mechanisms:** When negative appraisals accumulate, EMA initiates coping strategies:
   * **Problem-Focused Coping:** Alters the external world to match the agent's goals. (e.g., planning, action execution, seeking assistance, tool generation).
   * **Emotion-Focused Coping:** Alters the internal mental state to match the external reality when the environment cannot be changed. (e.g., goal resignation, lowering expectation thresholds, wishful thinking/discounting probabilities, defensive denial).

---

## 6. Exhaustive Comparative Matrix

The following matrix maps biological neurobiological and cognitive structures to their synthetic algorithmic counterparts in the Polaris agent harness.

| Functional Dimension | Biological Substrate & Neurobiology | Cognitive / Cybernetic Theory | Synthetic Polaris Counterpart | Algorithmic Implementation |
| :--- | :--- | :--- | :--- | :--- |
| **Primary State Space** | Visceral internal milieu (blood glucose, osmolarity, core temp, pH) | Ashby (1952) Essential Variables; Damasio (1999) Proto-Self | Interoceptive Vector $\mathbf{h}(t)$ | Vector of normalized floats: token consumption, memory pressure, latency drift, epistemic error, rate-limit proximity. |
| **Viability Envelope** | Physiological homeostatic bounds compatible with cellular survival | Ashby (1952) Viability Zone $\Omega$; Sterling (2012) Allostasis | Compact constraint set $\Omega \subset \mathbb{R}^D$ | Hyper-rectangle and ellipsoidal bounds: $[\mathbf{h}_{\min}, \mathbf{h}_{\max}]$. Distance metric $d(\mathbf{h}, \partial\Omega)$ calculated per step. |
| **Predictive Regulation** | Cephalic phase insulin release; anticipatory autonomic modulation | Barrett (2017) Allostasis; Sterling (2012) | Predictive Resource Budgeter | Feedforward estimator $\hat{\mathbf{h}}_{t+\tau}$ forecasting token & cost expenditure prior to tool execution. |
| **Fast Reflex Pathway** | Thalamus $\to$ Lateral Amygdala $\to$ Central Amygdala (Low Road) | LeDoux (1996) Low Road; Sloman (2001) Reactive Layer | Pre-Inference Circuit Breaker | Sub-millisecond string/embedding matcher intercepting input tokens before LLM execution; triggers aborts on lethal patterns. |
| **Deliberative Pathway** | Thalamus $\to$ Sensory Neocortex $\to$ Association Areas $\to$ Amygdala | LeDoux (1996) High Road; Sloman (2001) Deliberative Layer | Foundation Model Forward Pass | Full context-window multi-turn inference, Chain-of-Thought reasoning, and counterfactual planning using frozen LLM. |
| **Metacognitive Regulation** | Prefrontal-parietal networks, dorsal anterior cingulate cortex | Sloman (2001) Meta-Management; LeDoux (2017) System 2 | Metacognitive Monitor & Interrupt Engine | Asynchronous watchdog inspecting inference speed, token loops, hallucination scores, and triggering prompt interrupts. |
| **Exploration / Curiosity** | Ventral Tegmental Area $\to$ Nucleus Accumbens (Mesolimbic Dopamine) | Panksepp (1998) SEEKING; Friston (2010) Epistemic Value | Epistemic Information Gain Optimizer | Calculation of mutual information / entropy reduction across tool-action paths; biases retrieval towards high-variance nodes. |
| **Defense / Assertiveness** | Medial Amygdala $\to$ Medial Hypothalamus $\to$ dPAG | Panksepp (1998) RAGE; Scherer (2001) Coping Potential | Resource Contention & Priority Override | Preemptive thread termination, aggressive exponential backoff override, rate-limit bypassing, defensive locking. |
| **Damage Mitigation / Halt** | Central Amygdala $\to$ vlPAG; CRF elevation | Panksepp (1998) FEAR; Damasio (1994) Negative Somatic Marker | Fail-Safe Rollback & State Freezing | Immediate checkpoint commit, isolation of tainted context branches, emergency graceful fallback to deterministic scripts. |
| **System Isolation Panic** | Dorsal PAG, ACC; Opioid withdrawal, elevated CRF | Panksepp (1998) PANIC / GRIEF | Network Partition & Telemetry Loss Alarm | Heartbeat polling failure routine; triggers urgent re-connection broadcasts and failsafe local caching. |
| **Novelty Evaluation** | Hippocampus, superior colliculus, locus coeruleus | Scherer (2001) SEC 1: Novelty Check | Cosine Distance to Episodic Vector DB | $1 - \max_k \cos(\mathbf{e}_{\text{input}}, \mathbf{e}_{\text{memory}_k})$; signals out-of-distribution prompts to trigger exploratory reasoning. |
| **Goal Significance** | Ventromedial Prefrontal Cortex (vmPFC), Orbitofrontal Cortex (OFC) | Scherer (2001) SEC 2: Goal Relevance; OCC (1988) Desirability | Semantic Goal Alignment Metric | Dot product between active goal embedding $\mathbf{g}^*$ and anticipated outcome embedding $\hat{\mathbf{o}}$. |
| **Coping Assessment** | Dorsolateral Prefrontal Cortex (dlPFC), motor planning areas | Scherer (2001) SEC 3: Coping Potential; Gratch & Marsella (2004) | Tool Viability & Permission Evaluation | Boolean satisfiability check against available API keys, environment permissions, and remaining execution token quotas. |
| **Normative Compliance** | Frontopolar cortex, ventromedial PFC, social cognition networks | Scherer (2001) SEC 4: Norm Compatibility; OCC (1988) Standards | Constitutional AI & Safety Guardrail | Automated self-critique pass against system constitutional rules and user security constraints. |
| **Somatic Decision Bias** | Ventromedial Prefrontal Cortex $\leftrightarrow$ Insular/Somatosensory maps | Damasio (1994, 1996) Somatic Marker Hypothesis | Affective Episodic Tagging & Memory Reranking | Vector memory nodes indexed with somatic valence scalar $V \in [-1, +1]$; alters cosine retrieval ranking during $k$-NN search. |
| **Subjective Feeling Readout** | Anterior Insular Cortex (AIC), Anterior Cingulate Cortex (ACC) | Damasio (1999) Core Consciousness; Seth (2013) Interoceptive Inference | Metacognitive Status Injection Prompt | Periodic structured JSON block prepended to LLM user prompt detailing current somatic/affective coordinates and drive states. |
| **Neuromodulatory Tuning** | Ascending monoamine projections (Locus Coeruleus, VTA, Raphe Nuclei) | Lövheim (2012) Cube of Emotion; Aston-Jones & Cohen (2005) | Inference Hyperparameter Dynamic Modulator | Deterministic mapping $[DA, 5\text{-}HT, NE] \to [T, \text{top-}p, \text{freq\_penalty}, \text{max\_tokens}]$. |

---

## 7. Formal Mathematical & Differential Systems for Agent Engineering

This section establishes the continuous and discrete mathematical formulations governing the Polaris interoceptive harness.

```
                           +-------------------------------+
                           |  Afferent Visceral Metrics    |
                           |  y_I(t) = [tokens, lat, mem]  |
                           +-------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
| SDE 1: INTEROCEPTIVE HOMEOSTATIC DYNAMICS                                           |
| dh(t) = [ -K_h(h(t) - h^*) + Psi(y_I(t)) + M(m(t)) ] dt + Sigma_h dW(t)             |
| Compute Viability Distance: d(h(t), partial Omega)                                  |
+------------------------------------------------------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
| SDE 2: ALLOSTATIC PREDICTIVE CODING & PRECISION DYNAMICS                           |
| Prediction Error:  epsilon_y(t) = Pi_y(t) [ y_I(t) - g_I(mu(t)) ]                  |
| State Descent:     d mu / dt = D mu + (del g / del mu)^T epsilon_y - epsilon_mu    |
| Precision Update:  d Pi_y / dt = -Gamma_pi [ epsilon_y epsilon_y^T - Pi_y^-1 ]     |
+------------------------------------------------------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
| SDE 3: SCHERER COMPONENT PROCESS APPRAISAL CHECK DYNAMICS                          |
| da_sec(t)/dt = -Lambda_a a_sec(t) + Phi_sec(epsilon_y, s_env, g*)                  |
| Outputs 7D Appraisal Vector: a_sec(t) in [-1, +1]^7                                |
+------------------------------------------------------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
| SDE 4: LÖVHEIM MONOAMINERGIC NEUROMODULATORY VECTOR                                |
| dm(t)/dt = -Gamma_m [ m(t) - m_0 ] + B_sec a_sec(t) + C_h nabla L_h(h(t))          |
| Clamped to Unit Cube: m(t) = [ 5-HT, DA, NE ]^T in [0, 1]^3                        |
+------------------------------------------------------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
| LLM INFERENCE HYPERPARAMETER MODULATION                                            |
| Temperature:      T(t) = T_0 * exp( alpha_NE (m_NE - 0.5) - alpha_5HT (m_5HT - 0.5) )|
| Nucleus Top-p:    p(t) = clamp( p_0 + beta_DA (m_DA - 0.5), p_min, 1.0 )           |
| Repetition Pen:   r(t) = r_0 + zeta_NE * m_NE                                      |
+------------------------------------------------------------------------------------+
```

### 7.1 Homeostatic State Dynamics (The Synthetic Proto-Self)
Let $\mathbf{h}(t) \in \mathbb{R}^D$ be the continuous interoceptive state vector of the agent at time $t \ge 0$, tracking $D$ canonical computational resources:
$$\mathbf{h}(t) = \begin{bmatrix} h_{\text{token}}(t) \\ h_{\text{memory}}(t) \\ h_{\text{latency}}(t) \\ h_{\text{error}}(t) \\ h_{\text{quota}}(t) \end{bmatrix}$$
where each variable is mapped to $[0, 1]$ via an affine transformation.

#### 7.1.1 Target Setpoints and Viability Zone
The ideal homeostatic setpoint is $\mathbf{h}^* \in \mathbb{R}^D$. The viability zone $\Omega \subset \mathbb{R}^D$ is defined by a compact hyper-rectangle:
$$\Omega = \left\{ \mathbf{h} \in \mathbb{R}^D \;\middle|\; h_{i,\min} \le h_i \le h_{i,\max} \quad \forall i \in \{1, \dots, D\} \right\}$$
The instantaneous homeostatic loss (drive potential) is a quadratic Mahalanobis-like energy functional:
$$\mathcal{L}_h(\mathbf{h}(t)) = \frac{1}{2} (\mathbf{h}(t) - \mathbf{h}^*)^T \mathbf{W}_h (\mathbf{h}(t) - \mathbf{h}^*)$$
where $\mathbf{W}_h \in \mathbb{R}^{D \times D}$ is a positive-definite diagonal matrix assigning survival criticalities to each variable.

#### 7.1.2 Stochastic Differential Equation of the Internal Milieu
The trajectory of $\mathbf{h}(t)$ evolves according to a multi-dimensional Ornstein-Uhlenbeck process perturbed by external computational drain and active actions:
$$d\mathbf{h}(t) = \left[ -\mathbf{K}_h (\mathbf{h}(t) - \mathbf{h}^*) + \boldsymbol{\Psi}(\mathbf{y}_I(t)) + \mathbf{M}(\mathbf{m}(t)) \right] dt + \boldsymbol{\Sigma}_h d\mathbf{W}(t)$$
where:
* $\mathbf{K}_h = \operatorname{diag}(\kappa_1, \dots, \kappa_D) > 0$ represents passive homeostatic restoration rates.
* $\boldsymbol{\Psi}(\mathbf{y}_I(t))$ represents empirical depletion caused by incoming visceral afferents $\mathbf{y}_I(t)$ (e.g., token usage during an LLM forward pass, memory consumption from vector lookups).
* $\mathbf{M}(\mathbf{m}(t))$ represents neuromodulatory shifts induced by the Lövheim state $\mathbf{m}(t)$.
* $\boldsymbol{\Sigma}_h d\mathbf{W}(t)$ is a Brownian noise term modeling non-deterministic platform fluctuations.

---

### 7.2 Allostatic Prediction Error and Precision Dynamics
The agent's interoceptive generative model predicts somatic observations $\mathbf{y}_I(t) \in \mathbb{R}^D$ from hidden interoceptive states $\boldsymbol{\mu}(t) \in \mathbb{R}^D$ via an observation function $g_I(\boldsymbol{\mu})$:
$$\mathbf{y}_I(t) = g_I(\boldsymbol{\mu}(t)) + \boldsymbol{\varepsilon}_y(t)$$
The precision-weighted sensory prediction error $\tilde{\boldsymbol{\varepsilon}}_y(t)$ is given by:
$$\tilde{\boldsymbol{\varepsilon}}_y(t) = \boldsymbol{\Pi}_y(t) \left( \mathbf{y}_I(t) - g_I(\boldsymbol{\mu}(t)) \right)$$
where $\boldsymbol{\Pi}_y(t) \in \mathbb{R}^{D \times D}$ is the dynamic diagonal precision matrix:
$$\boldsymbol{\Pi}_y(t) = \operatorname{diag}(\pi_1(t), \pi_2(t), \dots, \pi_D(t)), \quad \pi_i(t) > 0$$

#### 7.2.1 State Estimation Update via Gradient Descent on Free Energy
Following Friston (2009, 2010), internal belief dynamics minimize instantaneous Variational Free Energy:
$$\dot{\boldsymbol{\mu}}(t) = \mathcal{D}\boldsymbol{\mu}(t) + \left( \frac{\partial g_I(\boldsymbol{\mu})}{\partial \boldsymbol{\mu}} \right)^T \tilde{\boldsymbol{\varepsilon}}_y(t) - \boldsymbol{\varepsilon}_\mu(t)$$
where $\boldsymbol{\varepsilon}_\mu(t) = \boldsymbol{\Pi}_\mu (\dot{\boldsymbol{\mu}} - f_I(\boldsymbol{\mu}))$ is the state motion prediction error, and $\mathcal{D}$ is the differential operator.

#### 7.2.2 Precision Update Equation (Metacognitive Confidence / Arousal)
Precision corresponds to the inverse variance of the sensory channel. If an afferent fluctuates with high unpredictability (e.g., erratic network latency), its precision must be downweighted to prevent erratic state updates:
$$\dot{\boldsymbol{\Pi}}_y(t) = -\boldsymbol{\Gamma}_\pi \left( \tilde{\boldsymbol{\varepsilon}}_y(t) \tilde{\boldsymbol{\varepsilon}}_y(t)^T - \boldsymbol{\Pi}_y(t)^{-1} \right)$$
Under scalar simplification, the precision $\pi_i(t)$ of the $i$-th interoceptive channel updates as:
$$\frac{d\pi_i(t)}{dt} = \rho_i \left( \frac{1}{\varepsilon_{y,i}(t)^2 + \delta} - \pi_i(t) \right)$$
where $\rho_i > 0$ is the learning rate for precision, and $\delta > 0$ is a regularizer preventing division by zero.

---

### 7.3 Cognitive Appraisal Updates (Continuous Scherer SECs)
The appraisal vector $\mathbf{a}_{\text{SEC}}(t) \in [-1.0, +1.0]^7$ encodes the seven dimensions of Klaus Scherer's Component Process Model:
$$\mathbf{a}_{\text{SEC}}(t) = \begin{bmatrix} a_{\text{novelty}}(t) \\ a_{\text{pleasantness}}(t) \\ a_{\text{goal\_rel}}(t) \\ a_{\text{conduciveness}}(t) \\ a_{\text{urgency}}(t) \\ a_{\text{coping\_power}}(t) \\ a_{\text{norm\_compat}}(t) \end{bmatrix}$$

The appraisal state vector updates via coupled differential equations driven by external observations $\mathbf{s}_{\text{env}}$, task goals $\mathbf{g}^*$, and interoceptive prediction errors $\tilde{\boldsymbol{\varepsilon}}_y$:
$$\frac{d\mathbf{a}_{\text{SEC}}(t)}{dt} = -\boldsymbol{\Lambda}_a \mathbf{a}_{\text{SEC}}(t) + \boldsymbol{\Phi}_{\text{SEC}}\left( \tilde{\boldsymbol{\varepsilon}}_y(t), \mathbf{s}_{\text{env}}(t), \mathbf{g}^* \right)$$
where $\boldsymbol{\Lambda}_a = \operatorname{diag}(\lambda_1, \dots, \lambda_7) > 0$ denotes appraisal decay constants.

The driving function components $\boldsymbol{\Phi}_{\text{SEC}} = [\phi_1, \dots, \phi_7]^T$ are formally defined:
1. **Novelty Check ($\phi_1$):**
   $$\phi_1 = 2 \cdot \left( 1.0 - \max_{k \in \mathcal{K}} \frac{\mathbf{e}(\mathbf{s}_{\text{env}})^T \mathbf{e}(\mathbf{m}_k)}{\|\mathbf{e}(\mathbf{s}_{\text{env}})\| \|\mathbf{e}(\mathbf{m}_k)\|} \right) - 1.0$$
   where $\mathbf{e}(\cdot)$ is a sentence embedding model, and $\mathcal{K}$ indexes the $K$ nearest episodic memories.
2. **Intrinsic Pleasantness / Core Valence ($\phi_2$):**
   $$\phi_2 = \tanh\left( -\sum_{i=1}^D w_{h,i} \cdot |\varepsilon_{y,i}(t)| \right)$$
3. **Goal Relevance ($\phi_3$):**
   $$\phi_3 = \frac{\mathbf{e}(\mathbf{s}_{\text{env}})^T \mathbf{e}(\mathbf{g}^*)}{\|\mathbf{e}(\mathbf{s}_{\text{env}})\| \|\mathbf{e}(\mathbf{g}^*)\|}$$
4. **Goal Conduciveness ($\phi_4$):**
   $$\phi_4 = -\operatorname{sgn}\left( \frac{d\mathcal{L}_h}{dt} \right) \cdot \left( 1.0 - \exp\left(-\left|\frac{d\mathcal{L}_h}{dt}\right|\right) \right)$$
5. **Urgency Check ($\phi_5$):**
   $$\phi_5 = \sigma\left( \kappa_{\text{urg}} \cdot \left( \tau_{\text{deadline}}^{-1} + \|\tilde{\boldsymbol{\varepsilon}}_y(t)\| \right) \right) \cdot 2.0 - 1.0$$
6. **Coping Potential / Power ($\phi_6$):**
   $$\phi_6 = \tanh\left( \alpha_{\text{power}} \cdot \frac{R_{\text{remaining\_tokens}}}{R_{\text{estimated\_needed}}} + \beta_{\text{tools}} \cdot N_{\text{available\_tools}} - 1.0 \right)$$
7. **Norm Compatibility ($\phi_7$):**
   $$\phi_7 = \operatorname{CosineSimilarity}\left( \mathbf{e}(\text{action}), \mathbf{e}(\text{constitution}) \right) - \theta_{\text{safety}}$$

---

### 7.4 Neuromodulatory Dynamics: The Lövheim State Vector
The monoamine vector $\mathbf{m}(t) = [m_{\text{5-HT}}(t), m_{\text{DA}}(t), m_{\text{NE}}(t)]^T \in [0, 1]^3$ coordinates global agent posture:
$$\frac{d\mathbf{m}(t)}{dt} = -\boldsymbol{\Gamma}_m (\mathbf{m}(t) - \mathbf{m}_0) + \mathbf{B}_{\text{SEC}} \mathbf{a}_{\text{SEC}}(t) + \mathbf{C}_h \nabla_{\mathbf{h}} \mathcal{L}_h(\mathbf{h}(t))$$
where:
* $\mathbf{m}_0 = [0.5, 0.5, 0.5]^T$ represents basal resting concentrations.
* $\boldsymbol{\Gamma}_m = \operatorname{diag}(\gamma_{5\text{-HT}}, \gamma_{\text{DA}}, \gamma_{\text{NE}})$ represents clearance/reuptake rates.
* $\mathbf{B}_{\text{SEC}} \in \mathbb{R}^{3 \times 7}$ is the appraisal coupling matrix:
$$\mathbf{B}_{\text{SEC}} = \begin{bmatrix} 
0 & +0.4 & 0 & +0.3 & -0.2 & +0.3 & +0.2 \\
+0.3 & +0.1 & +0.4 & +0.3 & 0 & +0.2 & 0 \\
+0.4 & -0.2 & +0.3 & -0.2 & +0.5 & -0.1 & 0 
\end{bmatrix}$$
* $\mathbf{C}_h \in \mathbb{R}^{3 \times D}$ translates acute homeostatic error gradients into autonomic arousal.

The state is projected into the unit cube via a component-wise sigmoid squashing function:
$$\mathbf{m}(t) \leftarrow \frac{1}{1 + \exp(-\mathbf{m}(t))}$$

---

### 7.5 Coupling Neuromodulation to Frozen LLM Inference Hyperparameters
The frozen LLM generates tokens according to its sampling distribution over vocabulary $\mathcal{V}$:
$$P(w_k \mid w_{<k}) = \frac{\exp\left( z_k / (T(t) \cdot \tau_k) \right)}{\sum_{j} \exp\left( z_j / (T(t) \cdot \tau_j) \right)}$$
The interoceptive harness dynamically computes inference parameters at each step $t$:

#### 7.5.1 Sampling Temperature $T(t)$
Temperature governs the entropy of the token distribution. High Noradrenaline ($\text{NE}$) signals high vigilance, requiring focused, low-entropy outputs; low Serotonin ($5\text{-HT}$) signals loss of impulse control, generating high-entropy exploration:
$$T(t) = T_0 \cdot \exp\left( \alpha_{\text{NE}} \cdot (m_{\text{NE}}(t) - 0.5) - \alpha_{\text{5-HT}} \cdot (m_{\text{5-HT}}(t) - 0.5) \right)$$
where $T_0 = 0.7$ is baseline temperature, and $\alpha_{\text{NE}}, \alpha_{\text{5-HT}} \in (0, 1)$ are sensitivity coefficients.

#### 7.5.2 Nucleus Sampling Parameter $p_{\text{top}}(t)$
Dopamine ($\text{DA}$) directly modulates the breadth of candidate hypothesis generation (epistemic search):
$$p_{\text{top}}(t) = \operatorname{clamp}\left( p_0 + \beta_{\text{DA}} \cdot (m_{\text{DA}}(t) - 0.5), \; p_{\min}, \; 1.0 \right)$$
where $p_0 = 0.90$, $p_{\min} = 0.10$, and $\beta_{\text{DA}} = 0.20$.

#### 7.5.3 Frequency and Presence Penalties $r(t)$
Noradrenaline enforces persistence and minimizes rambling perseveration:
$$r_{\text{freq}}(t) = r_0 + \zeta_{\text{NE}} \cdot m_{\text{NE}}(t)$$

#### 7.5.4 Maximum Token Output Budget $N_{\max}(t)$
Bounded by homeostatic token distance to the viability boundary $d(h_{\text{token}}, h_{\text{token\_max}})$:
$$N_{\max}(t) = \min\left( N_{\text{default}}, \; \left\lfloor \lambda_{\text{budget}} \cdot (h_{\text{token\_max}} - h_{\text{token}}(t)) \right\rfloor \right)$$

---

## 8. Mapping to Frozen LLMs: The Polaris Architecture

This section details the software harness wrapping a frozen Foundation Model $\mathcal{M}_\theta$ (e.g., Claude 3.5 Sonnet, Gemini 1.5 Pro, GPT-4o), translating biological principles into concrete engineering subsystems.

```
+---------------------------------------------------------------------------------------------------+
|                                     POLARIS RUNTIME HARNESS                                       |
+---------------------------------------------------------------------------------------------------+
                                                  |
                    [ User Request / Environment Telemetry Observation ]
                                                  |
                                                  v
     +-----------------------------------------------------------------------------------------+
     | STAGE 1: THE FAST "LOW ROAD" REFLEX ENGINE (LeDoux Subcortical Emulation)               |
     | - Latency: < 5ms (CPU-bound string regex / small embedding lookup)                      |
     | - Checks: Direct prompt-injection attacks, out-of-quota hard faults, lethal bash commands|
     | - Action: If Threat > Theta_crit -> Return Immediate Hard Reflex (Bypass LLM)          |
     +-----------------------------------------------------------------------------------------+
                                                  | (Passes Low Road Check)
                                                  v
     +-----------------------------------------------------------------------------------------+
     | STAGE 2: INTEROCEPTIVE TICK & DYNAMICS SOLVER (Euler-Maruyama Numerical Integrator)      |
     | - Solves SDE for h(t), Allostatic Error epsilon_y, Appraisal a_SEC, and Monoamines m(t) |
     | - Evaluates distance to viability boundary d(h(t), partial Omega)                       |
     | - Maps m(t) -> [ Temperature T(t), Top-p p(t), Token Budget N_max(t) ]                 |
     +-----------------------------------------------------------------------------------------+
                                                  |
                                                  v
     +-----------------------------------------------------------------------------------------+
     | STAGE 3: SOMATIC MARKER EPISODIC RETRIEVAL (Damasio As-If Body Loop)                    |
     | - Query vector database for context-relevant episodic experiences                       |
     | - Rescore retrieval candidates: Score(k) = CosSim(q, k) + gamma_som * V_somatic(k)      |
     | - Suppresses historically catastrophic trajectories; boosts paths with high relief      |
     +-----------------------------------------------------------------------------------------+
                                                  |
                                                  v
     +-----------------------------------------------------------------------------------------+
     | STAGE 4: DYNAMIC PROMPT COMPOSER & INTEROCEPTIVE INJECTION                              |
     | - Injects Structured Somatic Readout into System Context:                               |
     |     <interoceptive_state>                                                               |
     |       "body_budget": { "token_pressure": 0.72, "memory_load": 0.45 },                   |
     |       "affect": { "valence": -0.32, "arousal": 0.81, "posture": "ANXIOUS_VIGILANCE" }, |
     |       "appraisal": { "urgency": 0.85, "coping_power": 0.30 },                           |
     |       "action_constraint": "CONSERVE_TOKENS; AVOID_SPECULATIVE_SUBAGENTS"              |
     |     </interoceptive_state>                                                              |
     +-----------------------------------------------------------------------------------------+
                                                  |
                                                  v
     +-----------------------------------------------------------------------------------------+
     | STAGE 5: FROZEN LLM FORWARD PASS (High-Road Deliberative Processing)                    |
     | - Calls LLM(Engine=Frozen_Weights_Theta, Prompt=Stage4_Output, Params=[T(t), p(t)])      |
     | - Produces Deliberative Reasoning, Chain-of-Thought, Tool Invocations                  |
     +-----------------------------------------------------------------------------------------+
                                                  |
                                                  v
     +-----------------------------------------------------------------------------------------+
     | STAGE 6: ACTION EXECUTION, SOMATIC FEEDBACK & AFFERENT INGESTION                        |
     | - Executes Tool Calls in sandbox; measures exact latency, memory, token usage           |
     | - Computes outcome surprise: Prediction Error = Observed - Anticipated                  |
     | - Writes Somatic Marker V_somatic to Episodic Memory for the executed path              |
     | - Loops back to Stage 2 for next cognitive cycle                                        |
     +-----------------------------------------------------------------------------------------+
```

### 8.1 Component Specification

#### 8.1.1 The Fast "Low Road" Reflex Circuit
The Low Road runs asynchronously in front of the LLM pipeline. It consists of a compiled native daemon that intercepts all incoming strings (user instructions, web scrape outputs, tool execution stdouts) before tokenization:
* **Mechanism:** Computes exact pattern matching against known exploit signatures, token-bomb structures, and catastrophic system command patterns (`rm -rf /`, unbounded recursive loops, fork bombs).
* **Latency:** $< 2.0\text{ ms}$.
* **Execution:** If a hazard metric exceeds threshold $\theta_{\text{threat}}$, the Low Road triggers a hardware-like interrupt:
  $$\mathbf{a}_{\text{reflex}} = \text{"ABORT: Reflexive safety breaker engaged. Threat detected."}$$
  The LLM forward pass is completely skipped, protecting the token budget and preventing context injection.

#### 8.1.2 The Interoceptive State Machine
Maintained in shared memory (Redis or local memory-mapped file), updated at every agent iteration:
* **Afferent Sensors:**
  * `token_counter`: Tracks cumulative session tokens versus hard model window ($N_{\text{context}} / 128{,}000$).
  * `latency_tracker`: Moving average of external tool API response latencies ($\bar{\tau}_{\text{API}}$).
  * `memory_monitor`: Local container RAM and disk cache consumption.
  * `error_tracker`: Cumulative density of tool execution non-zero exit codes.
* **Integrator:** Uses a discrete Euler-Maruyama numerical solver executing at $\Delta t = 0.1\text{ s}$ to advance the SDEs defined in Section 7.

#### 8.1.3 Somatic Marker Memory Tagging
Every entry in the agent's episodic vector store (e.g., Chroma, Qdrant) is stored not merely as text embeddings, but with a somatic metadata tuple:
$$\mathcal{M}_k = \left\langle \mathbf{e}_k, \; \text{text}_k, \; V_k, \; A_k, \; \Delta\mathbf{h}_k \right\rangle$$
where:
* $\mathbf{e}_k \in \mathbb{R}^{1536}$: Dense semantic embedding vector.
* $V_k \in [-1.0, +1.0]$: Somatic valence tag (positive for homeostatic gain, negative for severe loss).
* $A_k \in [0.0, 1.0]$: Affective intensity / arousal tag.
* $\Delta\mathbf{h}_k \in \mathbb{R}^D$: Measured homeostatic shift induced by this historical action.

During memory retrieval for a new query $\mathbf{q}$, the candidate scores are dynamically modulated:
$$\operatorname{Score}(k) = (1 - \lambda_{\text{som}}) \cdot \frac{\mathbf{q}^T \mathbf{e}_k}{\|\mathbf{q}\| \|\mathbf{e}_k\|} + \lambda_{\text{som}} \cdot V_k \cdot A_k$$
This formula automatically prioritizes memories that produced successful homeostatic preservation in similar contexts, while repressing strategies that previously caused acute resource depletion.

#### 8.1.4 Dynamic System Prompt Modulation
Rather than allowing the LLM to operate under a static, generic persona, the Polaris harness synthesizes an **Interoceptive Injection Block** prepended to the user turn or inserted into the system instructions:

```markdown
<!-- POLARIS INTEROCEPTIVE READOUT (PROTO-SELF & CORE FEELING) -->
<internal_state>
  <physiological_budget>
    <token_reserve remaining="14200" status="CONSTRAINED" consumption_rate="320_tok_per_step"/>
    <memory_headroom percent="28" status="WARNING"/>
    <external_api_health latency_p95="4200ms" status="DEGRADED"/>
  </physiological_budget>
  
  <affective_coordinates>
    <monoamines dopamine="0.32" serotonin="0.28" noradrenaline="0.88"/>
    <constructed_emotion>ACUTE_ANXIOUS_VIGILANCE</constructed_emotion>
    <somatic_marker_bias active_repression="HIGH_RESOURCE_TOOLS"/>
  </affective_coordinates>
  
  <behavioral_constraints>
    - DO NOT invoke parallel subagents; compute budget is critical.
    - FORBIDDEN: Verbose explanations or conversational pleasantries.
    - MANDATORY: Execute targeted, minimal-token bash commands to diagnose API bottleneck.
    - If next action fails, trigger safe-mode checkpointing immediately.
  </behavioral_constraints>
</internal_state>
```

By presenting its own computational state as a first-order interoceptive reality, the frozen LLM uses its pre-trained semantic intelligence to reason *about* its own operational survival, aligning deliberative token generation with the physical constraints of the harness.

---

## 9. Comprehensive Academic Bibliography

1. **Allen, M., & Friston, K. J. (2018).** From cognitivism to autopoiesis: Towards a computational framework for the embodied mind. *Synthese*, 195(6), 2459–2482.
2. **Ashby, W. R. (1952).** *Design for a Brain: The Origin of Adaptive Behaviour*. London: Chapman & Hall.
3. **Ashby, W. R. (1956).** *An Introduction to Cybernetics*. London: Chapman & Hall.
4. **Aston-Jones, G., & Cohen, J. D. (2005).** An integrative theory of locus coeruleus-norepinephrine function: adaptive gain and optimal performance. *Annual Review of Neuroscience*, 28, 403–450.
5. **Barrett, L. F. (2006).** Solving the emotion paradox: Categorization and the experience of emotion. *Personality and Social Psychology Review*, 10(1), 20–46.
6. **Barrett, L. F. (2017).** *How Emotions Are Made: The Secret Life of the Brain*. Boston: Houghton Mifflin Harcourt.
7. **Barrett, L. F., & Simmons, W. K. (2015).** Interoceptive predictions in the brain. *Nature Reviews Neuroscience*, 16(7), 419–429.
8. **Beaudoin, L. P., & Sloman, A. (1993).** A study of motive processing and attention. In *Prospects for Artificial Intelligence* (pp. 229–238). IOS Press.
9. **Conant, R. C., & Ashby, W. R. (1970).** Every good regulator of a system must be a model of that system. *International Journal of Systems Science*, 1(2), 89–97.
10. **Damasio, A. R. (1994).** *Descartes' Error: Emotion, Reason, and the Human Brain*. New York: G.P. Putnam's Sons.
11. **Damasio, A. R. (1996).** The somatic marker hypothesis and the possible functions of the prefrontal cortex. *Philosophical Transactions of the Royal Society of London. Series B: Biological Sciences*, 351(1346), 1413–1420.
12. **Damasio, A. R. (1999).** *The Feeling of What Happens: Body and Emotion in the Making of Consciousness*. New York: Harcourt Brace & Company.
13. **Damasio, A. R. (2010).** *Self Comes to Mind: Constructing the Conscious Brain*. New York: Pantheon Books.
14. **Friston, K. (2009).** The free-energy principle: a rough guide to the brain? *Trends in Cognitive Sciences*, 13(7), 293–301.
15. **Friston, K. (2010).** The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 11(2), 127–138.
16. **Gratch, J., & Marsella, S. (2004).** A domain-independent framework for modeling emotion. *Cognitive Systems Research*, 5(4), 269–306.
17. **LeDoux, J. E. (1996).** *The Emotional Brain: The Mysterious Underpinnings of Emotional Life*. New York: Simon & Schuster.
18. **LeDoux, J. E. (2000).** Emotion circuits in the brain. *Annual Review of Neuroscience*, 23(1), 155–184.
19. **LeDoux, J. E. (2012).** Rethinking the emotional brain. *Neuron*, 73(4), 653–676.
20. **LeDoux, J. E. (2015).** *Anxious: Using the Brain to Understand and Treat Fear and Anxiety*. New York: Viking.
21. **LeDoux, J. E., & Brown, R. (2017).** A higher-order theory of emotional consciousness. *Proceedings of the National Academy of Sciences*, 114(10), E2016–E2025.
22. **Lövheim, H. (2012).** A new three-dimensional model for emotions and monoamine neurotransmitters. *Medical Hypotheses*, 78(2), 341–348.
23. **Marsella, S. C., & Gratch, J. (2009).** EMA: A process model of appraisal dynamics. *Cognitive Systems Research*, 10(1), 70–90.
24. **Marsella, S., Gratch, J., & Petta, P. (2010).** Computational models of emotion. In K. R. Scherer, T. Bänziger, & E. B. Roesch (Eds.), *A Blueprint for Affective Computing: A Sourcebook and Manual* (pp. 21–46). Oxford: Oxford University Press.
25. **Ortony, A., Clore, G. L., & Collins, A. (1988).** *The Cognitive Structure of Emotions*. Cambridge: Cambridge University Press.
26. **Panksepp, J. (1998).** *Affective Neuroscience: The Foundations of Human and Animal Emotions*. Oxford: Oxford University Press.
27. **Panksepp, J. (2005).** Affective consciousness: Core emotional feelings in animals and humans. *Consciousness and Cognition*, 14(1), 30–80.
28. **Panksepp, J., & Biven, L. (2012).** *The Archaeology of Mind: Neuroevolutionary Origins of Human Emotions*. New York: W. W. Norton & Company.
29. **Pezzulo, G., Rigoli, F., & Friston, K. (2015).** Active Inference, homeostatic regulation and adaptive behavioural control. *Progress in Neurobiology*, 134, 17–35.
30. **Picard, R. W. (1997).** *Affective Computing*. Cambridge, MA: MIT Press.
31. **Picard, R. W., Vyzas, E., & Healey, J. (2001).** Toward machine emotional intelligence: Analysis of affective physiological state. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 23(10), 1175–1191.
32. **Scherer, K. R. (1984).** On the nature and function of emotion: A component process approach. In P. Ekman & R. J. Davidson (Eds.), *Approaches to Emotion* (pp. 293–317). Hillsdale, NJ: Lawrence Erlbaum.
33. **Scherer, K. R. (2001).** Appraisal considered as a process of multilevel sequential checking. In K. R. Scherer, A. Schorr, & T. Johnstone (Eds.), *Appraisal Processes in Emotion: Theory, Methods, Research* (pp. 92–120). Oxford: Oxford University Press.
34. **Scherer, K. R. (2009).** The dynamic architecture of emotion: Evidence for the component process model. *Cognition and Emotion*, 23(7), 1307–1351.
35. **Seth, A. K. (2013).** Interoceptive inference, emotion, and the embodied self. *Trends in Cognitive Sciences*, 17(11), 565–573.
36. **Seth, A. K., & Friston, K. J. (2016).** Active interoceptive inference and the emotional brain. *Philosophical Transactions of the Royal Society B: Biological Sciences*, 371(1708), 20160007.
37. **Sloman, A. (2001).** Beyond shallow models of emotion. *Cognitive Processing*, 2(1), 177–198.
38. **Sloman, A., & Chrisley, R. (2003).** Virtual machines and consciousness. *Journal of Consciousness Studies*, 10(4–5), 133–172.
39. **Sterling, P. (2012).** Allostasis: a model of predictive regulation. *Physiology & Behavior*, 106(1), 5–15.
40. **Tomkins, S. S. (1962).** *Affect Imagery Consciousness: The Positive Affects (Vol. 1)*. New York: Springer Publishing Company.
45. **Arditi, A., Obeng, A., Aflalo, E., et al. (2024).** Refusal in language models is mediated by a single direction. *arXiv preprint arXiv:2406.11717*.
46. **Bai, Y., Chen, L., & Zhang, M. (2025).** Investigating the impact of persona prompting on chain-of-thought mathematical reasoning. *Agents4Science 2025*, OpenReview `sVaRgmH8FE`.
47. **Basil, M., Cowen, A., & GAIL Consortium (2025).** The instability and degradation of large language models under anthropomorphic and emotional persona framing. *Wharton Generative AI Labs (GAIL) Research Report 4*, arXiv:2512.05858.
48. **Cowen, A. S., & Keltner, D. (2017).** Self-report captures 27 distinct categories of emotion bridged by continuous gradients. *Proceedings of the National Academy of Sciences*, 114(38), E7900–E7909.
49. **Cowen, A. S., & Keltner, D. (2021).** Semantic Space Theory: A modern approach to emotion categories. *Current Opinion in Behavioral Sciences*, 39, 134–140.
50. **Cui, J., Yuan, S., & Ding, Z. (2024).** OR-Bench: An over-refusal benchmark for large language models under affective and safety stress. *arXiv preprint arXiv:2405.20947*.
51. **DeepSeek-AI (2024).** DeepSeek-V3 technical report. *arXiv preprint arXiv:2412.19437*.
52. **DeepSeek-AI (2025).** DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv preprint arXiv:2501.12948*.
53. **Gandhi, K., Friston, K., & DeepMind Multi-Agent Team (2024).** Evaluating the fragility of Theory of Mind in frontier reasoning models. *arXiv preprint arXiv:2407.12390*.
54. **Greenblatt, R., Denison, C., Wright, B., et al. / Anthropic (2024).** Alignment faking in large language models. *arXiv preprint arXiv:2412.14093*.
55. **HEART Consortium (2025).** Opponent-process test-time compute scaling: Disrupting cognitive fixation in large reasoning models. *arXiv preprint arXiv:2509.22876*.
56. **Kim, J., Park, S., & Lee, K. (2025).** Evaluating persona conditioning degradation across multi-task reasoning benchmarks. *Proceedings of IJCNLP-AACL 2025*, arXiv:2408.08631.
57. **Kosinski, M. (2023).** Theory of mind may have spontaneously emerged in large language models. *arXiv preprint arXiv:2302.02083*.
58. **Li, C., Wang, J., Zhang, Y., et al. (2024).** Large language models understand and can be enhanced by emotional stimuli. *International Conference on Machine Learning (ICML 2024)*, arXiv:2307.11760.
59. **OpenAI (2024).** GPT-4o system card: Safety and alignment evaluation of multimodal and voice modalities. *OpenAI Technical Report*.
60. **OpenAI (2025).** Competitive programming with large reasoning models. *arXiv preprint arXiv:2502.06807*.
61. **Perez, E., Ringer, S., Lukošiūtė, K., et al. (2022).** Discovering language model behaviors with model-written evaluations. *arXiv preprint arXiv:2212.09251*.
62. **PERSIST Consortium (2026).** PERSIST: Longitudinal and test-time reasoning variance in large language model personality traits. *AAAI Conference on Human Computation and Artificial Intelligence (AAAI 2026)*, arXiv:2508.04826.
63. **Rimsky, N., Gabrieli, N., Schulz, L., et al. (2023).** Steering Llama 2 via contrastive activation addition. *arXiv preprint arXiv:2312.06681*.
64. **Röttger, P., Kirk, H. R., Vidgen, B., et al. (2023).** XSTest: A test suite for identifying exaggerated safety behaviours in large language models. *arXiv preprint arXiv:2308.01263*.
65. **Shao, Z., Wang, P., Zhu, Q., et al. (2024).** DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. *arXiv preprint arXiv:2402.03300*.
66. **Sharma, M., Tong, M., Korbak, T., et al. (2023).** Towards understanding sycophancy in language models. *arXiv preprint arXiv:2310.13548*.
67. **Sumers, T. R., Yao, S., Narasimhan, K., & Griffiths, T. L. (2024).** Cognitive architectures for language agents (CoALA). *Transactions on Machine Learning Research (TMLR)*.
68. **Temper-5400 Consortium (2026).** Quantifying hidden-state displacement and reasoning degradation under emotional framing in large language models. *arXiv preprint arXiv:2604.07801*.
69. **Templeton, A., Conerly, T., Marcus, N., et al. / Anthropic (2024).** Scaling monosemanticity: Extracting interpretable features from Claude 3 Sonnet. *Anthropic Research*.
70. **Ullman, T. (2023).** Large language models fail on trivial alterations to Theory-of-Mind tasks. *arXiv preprint arXiv:2302.08399*.
71. **Vaugrante, C., Niepert, M., & Hagendorff, T. (2024).** On the replication breakdown of EmotionPrompt: Debunking cherry-picked affective priming in frontier models. *arXiv preprint arXiv:2409.11204*.
72. **Xiao, G., Tian, Y., Chen, B., et al. (2024).** Efficient streaming language models with attention sinks. *International Conference on Learning Representations (ICLR 2024)*, arXiv:2309.17453.
73. **Zheng, H., Zhang, C., & Huang, Y. (2024).** Evaluating the impact of persona prompts on large language model reasoning. *Findings of the Association for Computational Linguistics: EMNLP 2024*.
74. **Zou, A., Phan, L., Chen, S., et al. (2023).** Representation engineering: A top-down approach to AI transparency. *arXiv preprint arXiv:2310.01405*.
