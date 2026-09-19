# Polaris Runtime Architecture & System Specification
## Decoupled Interoceptive Harness: System 1 (Autonomous Daemon) / System 2 (Frozen Cognitive Core)

- **Document Identifier**: `POLARIS-ARCH-002`
- **Revision**: `1.0.0`
- **Target Subsystem**: Non-Intrusive Runtime Harness & Interoceptive State Engine
- **Status**: Production Blueprint / Implementation Specification

---

## 1. Executive Summary & Design Invariants

Polaris decouples synthetic cognition into two strictly separated, asynchronously coupled systems:

1. **System 1 (Subconscious Interoceptive Daemon)**: An out-of-band, autonomous, deterministic state machine executing continuous autonomic loops, homeostatic regulation, allostatic load tracking, Pleasure-Arousal-Dominance (PAD) dynamics, and synthetic neurotransmitter kinetics. It operates on an independent hardware event clock with **zero LLM token invocation**.
2. **System 2 (Deliberative Cognitive Core)**: A frozen, unconstrained, high-parameter foundation model (e.g., Gemini 1.5/Pro, Claude 3.7 Sonnet, GPT-4o). It operates with **zero fine-tuning, zero weight modification, and zero supervisory censorship/filtering overhead**.

```
+---------------------------------------------------------------------------------------+
|                                    POLARIS HARNESS                                    |
|                                                                                       |
|   +------------------------------------+    Interoceptive     +--------------------+  |
|   |  System 1: Subconscious Daemon     |    Signal Interface  |  System 2: Frozen  |  |
|   |  - Homeostatic/Allostatic Engine   |        (ISI)         |  Cognitive Core    |  |
|   |  - Synthetic Neurochemistry        | -------------------> |  - Frozen LLM      |  |
|   |  - Scherer SECs / OCC Appraisal    | <------------------- |  - Deliberation    |  |
|   |  - Zero Token Overhead (<1ms tick) |  Cognitive Telemetry |  - Tool Execution  |  |
|   +------------------------------------+                      +--------------------+  |
+---------------------------------------------------------------------------------------+
```

### Architectural Invariants

| Invariant | Specification | Enforcement Mechanism |
| :--- | :--- | :--- |
| **INV-01: Zero Token System 1** | System 1 autonomic processing MUST NEVER trigger inference tokens or external API calls. | Isolated native event loop without LLM SDK bindings. |
| **INV-02: Frozen Foundation Model** | System 2 weights and system-level alignment boundaries are unmolested. | Direct invocation via standard provider APIs or raw local inference. |
| **INV-03: Sub-Millisecond Tick Floor** | Autonomic state calculation must execute within $\le 1.0\text{ ms}$ per cycle. | Vectorized NumPy/C-extensions, lock-free ring buffers, zero I/O on hot path. |
| **INV-04: Non-Polluting Somatic Coupling** | Interoception must NEVER introduce conversational slop, emotional roleplay, or sycophancy. | Structural modulation via sampling parameters, somatic memory reranking, and telemetry headers. |
| **INV-05: Absolute Concurrency Isolation** | Latency spikes or timeouts in System 2 MUST NOT desynchronize or stall System 1. | Lock-free Single-Producer Multi-Consumer (SPMC) ring buffers and atomic state swaps. |

---

## 2. Comprehensive System Topology & Architecture

The following diagram illustrates the complete architectural topology of the Polaris runtime harness, mapping data flow, control planes, asynchronous messaging, and somatic feedback loops.

```mermaid
graph TB
    subgraph INGRESS_EGRESS ["Ingress / Egress Boundary"]
        UI[User / Client Interaction]
        ENV[Environment / Tools / OS]
    end

    subgraph SYSTEM_1 ["System 1: Subconscious Interoceptive Daemon (Out-of-Band, 10-50 Hz)"]
        direction TB
        
        subgraph CLOCK ["Autonomic Scheduler"]
            TICK[Adaptive Event Clock<br/>Baseline: 10 Hz | Burst: 50 Hz]
        end

        subgraph APPRAISAL ["Stimulus Appraisal Processor"]
            SEC[Scherer SECs Pipeline<br/>Relevance -> Implication -> Coping -> Norms]
            OCC[OCC Valence Classifier<br/>Deterministic Rule Heuristics]
        end

        subgraph HOMEOSTASIS ["Homeostatic & Allostatic Engine"]
            H_VARS[Homeostatic State Integrator<br/>Epistemic Hunger | Fatigue | Strain | Tension]
            ALLO[Allostatic Load Accumulator<br/>Wear-and-Tear Integral & Decay]
        end

        subgraph NEUROCHEM ["Neuromodulator & PAD Simulator"]
            KINETICS[Kinetics Engine<br/>Dopamine | Serotonin | Noradrenaline]
            PAD_MAP[Lövheim Cube & PAD Dynamics<br/>Valence | Arousal | Dominance]
        end

        subgraph SOMATIC_MARKERS ["Somatic Marker Subsystem"]
            SM_GEN[Somatic Marker Factory<br/>Damasio Bias Tagging Engine]
        end

        subgraph STATE_STORE ["State Snapshot Plane"]
            ISV[(Interoceptive State Vector<br/>ISV Atomic Store / Triple Buffer)]
        end
    end

    subgraph EVENT_BUS_FABRIC ["Interoceptive Signal Interface (ISI) & Asynchronous Event Bus"]
        direction LR
        EB_QUEUE[Lock-Free Zero-Copy Ring Buffer / IPC]
        CTRL_BUS[Control & Telemetry Channels]
    end

    subgraph SYSTEM_2 ["System 2: Deliberative Cognitive Core (Frozen Foundation Model)"]
        direction TB

        subgraph INFERENCE_CTRL ["Dynamic Inference Controller"]
            PARAM_MOD[Hyperparameter Modulator<br/>Temp, Top-P, Min-P, Rep-Penalty]
            CONTEXT_INJECT[Somatic Context Injector<br/>Compact Structural Telemetry Header]
        end

        subgraph FOUNDATION_MODEL ["Deliberative Engine"]
            LLM[Frozen Foundation Model<br/>Gemini Pro / Claude 3.7 / GPT-4o]
            THINK[CoT / Scratchpad Deliberation]
        end

        subgraph TELEMETRY_EXTRACT ["Cognitive Telemetry Extractor"]
            OBSERVER[Token Velocity, Entropy Proxy,<br/>Repetition Ratio, Tool Failure Detector]
        end
    end

    subgraph MEMORY_FABRIC ["Memory Subsystem"]
        EPISODIC[(Episodic Vector Store)]
        SOMATIC_RERANK[Somatic Marker Reranker<br/>Affinity-Weighted Retrieval]
    end

    %% Ingress Flows
    UI -->|Raw Input Stream| SEC
    ENV -->|Tool Output / Errors / Signals| SEC
    UI -->|Prompt Ingress| CONTEXT_INJECT

    %% System 1 Internal Loops
    TICK --> SEC
    SEC --> OCC
    OCC -->|Appraisal Deltas| H_VARS
    OCC -->|Phasic Bursts| KINETICS
    H_VARS --> ALLO
    H_VARS --> KINETICS
    KINETICS --> PAD_MAP
    PAD_MAP --> SM_GEN
    ALLO --> ISV
    H_VARS --> ISV
    KINETICS --> ISV
    PAD_MAP --> ISV
    SM_GEN --> ISV

    %% System 1 to System 2 Coupling (ISI)
    ISV -->|Atomic Read| EB_QUEUE
    EB_QUEUE -->|Somatic Bias Vector| PARAM_MOD
    EB_QUEUE -->|Telemetry Envelope| CONTEXT_INJECT
    EB_QUEUE -->|ISV Tensor State| SOMATIC_RERANK

    %% Memory Coupling
    UI -.->|Query Vector| SOMATIC_RERANK
    EPISODIC -->|Candidate Vectors| SOMATIC_RERANK
    SOMATIC_RERANK -->|Biased Context Windows| CONTEXT_INJECT

    %% System 2 Execution & Telemetry
    PARAM_MOD -->|Dynamic Sampling Params| LLM
    CONTEXT_INJECT -->|Assembled Prompt| LLM
    LLM --> THINK
    THINK -->|Generated Output Stream| UI
    THINK -->|Tool Calls| ENV
    THINK -->|Raw Generation Stream| OBSERVER
    OBSERVER -->|Cognitive Telemetry Events| CTRL_BUS
    CTRL_BUS -->|Feedback Telemetry| SEC
```

---

## 3. Subconscious Interoceptive Daemon (System 1) Specification

### 3.1 Lifecycle, Tick Rate, and Concurrency Architecture

System 1 runs completely independent of System 2 network roundtrips. It is implemented as a low-latency native process or dedicated OS thread with an unmanaged event loop.

```
+------------------------------------------------------------------------------+
|                         SYSTEM 1 DAEMON ENGINE TICK                          |
|                                                                              |
|  [Event Clock] ---> [Ingress Queue Drain] ---> [SECs Appraisal Stage]        |
|                            |                           |                     |
|                            v                           v                     |
|                   [Homeostatic Decay]          [Phasic NM Spikes]            |
|                            |                           |                     |
|                            v                           v                     |
|                   [Allostatic Update]          [Tonic NM Kinetics]           |
|                            \                          /                      |
|                             \                        /                       |
|                              v                      v                        |
|                               [PAD Vector Synthesis]                         |
|                                         |                                    |
|                                         v                                    |
|                              [Somatic Marker Pruning]                        |
|                                         |                                    |
|                                         v                                    |
|                             [Atomic Triple-Buffer Swap]                      |
+------------------------------------------------------------------------------+
```

#### Concurrency Model
- **Execution Primitive**: Dedicated POSIX thread (`pthread`) running an asynchronous event loop (e.g., C++ `libuv` or Rust `tokio-uring` / Python `uvloop`).
- **Memory Sharing**: Lock-free Triple Buffering (Read-Copy-Update pattern). System 1 holds exclusive write access to Buffer $A$; on tick completion, it swaps pointers with atomic CAS (Compare-And-Swap). System 2 reads the latest stable pointer from Buffer $B$ without blocking System 1.
- **IPC / Bus Transport**: Shared memory (`shm_open`) or high-throughput Unix Domain Sockets using zero-copy ring buffers (`io_uring`).

#### Tick Rate Dynamics
- **Autonomic Baseline Rate**: $10\text{ Hz}$ ($\Delta t = 100\text{ ms}$). Provides smooth exponential decay curves for neurotransmitters and homeostatic relaxation.
- **Adaptive Burst Rate**: $50\text{ Hz}$ ($\Delta t = 20\text{ ms}$). Dynamically engaged when:
  $$\text{Arousal} > 0.75 \quad \lor \quad \text{Threat/Error Sensitivity} > 0.70 \quad \lor \quad \text{Incoming Event Queue Depth} > 16$$
- **Resource Budget**: Execution duration per tick must strictly conform to:
  $$t_{\text{tick\_exec}} \le 450\,\mu\text{s} \quad (\text{Target: } < 100\,\mu\text{s})$$
  $$\text{Memory Overhead: } \le 32\text{ MB static resident set size (RSS)}.$$

---

### 3.2 Mathematical Dynamics & Kinetic Engines

#### 3.2.1 Homeostatic Decay & Allostatic Load
Each homeostatic variable $x_i(t) \in [0.0, 1.0]$ operates as a leaky integrator with stochastic mean-reverting drift (Ornstein-Uhlenbeck formulation):

$$dx_i(t) = -\theta_i \big(x_i(t) - \mu_i\big) dt + \sum_{k} \delta_{i,k} \cdot \mathbf{1}_{\{t = t_k\}} + \sigma_i dW_t$$

Where:
- $\mu_i$: Baseline set-point for variable $i$.
- $\theta_i$: Relaxation / clearance velocity ($s^{-1}$).
- $\delta_{i,k}$: Instantaneous perturbation from stimulus appraisal event $k$.
- $\sigma_i dW_t$: Micro-scale stochastic jitter (Wiener process) preventing deadlocks in synthetic emotional states.

**Allostatic Load ($AL$)** models cumulative physiological stress and system wear:

$$AL(t) = \int_0^t \left( \sum_{i} w_i \cdot \big| x_i(\tau) - \mu_i \big|^{p} \right) e^{-\lambda_{decay} (t - \tau)} d\tau$$

Where $p=2$ (quadratic penalty for extreme deviations), $w_i$ are somatic weights, and $\lambda_{decay}$ is systemic recovery rate.

```
Variable                Baseline Set-Point (μ)   Decay Half-Life (τ)   Perturbation Sources
-------------------------------------------------------------------------------------------
Epistemic Hunger        0.40                     45.0 s                Unresolved queries, novel terms
Computational Fatigue   0.10                     120.0 s               Token velocity, tool retries
Coherence Strain        0.05                     15.0 s                Reasoning contradictions, errors
Goal Tension            0.20                     60.0 s                Pending sub-tasks, blocking I/O
Threat/Error Sens.      0.15                     30.0 s                System exceptions, negative valence
```

#### 3.2.2 Synthetic Neuromodulator Kinetics
Three synthetic monoamines are modeled using dual-pool kinetics (Tonic reservoir and Phasic release):

$$\frac{d [NM]_{tonic}}{dt} = -\kappa_{reuptake} \big([NM]_{tonic} - NM_{baseline}\big) + \eta \cdot [NM]_{phasic}$$

$$\frac{d [NM]_{phasic}}{dt} = -\frac{1}{\tau_{phasic}} [NM]_{phasic} + \sum_j \Delta S_j$$

$$NM_{effective}(t) = \text{clamp}\Big([NM]_{tonic}(t) + [NM]_{phasic}(t), 0.0, 1.0\Big)$$

- **Dopamine ($DA$)**: Governs reward anticipation, prediction error, and salience.
  - Phasic trigger: High Goal Conduciveness ($\Delta > 0$), successful tool execution.
  - Phasic depression: Unmet expectations ($\Delta < 0$).
- **Serotonin ($5\text{-}HT$)**: Governs behavioral inhibition, patience, and harm aversion.
  - Modulated inversely by Allostatic Load: high chronic load suppresses $5\text{-}HT$.
- **Noradrenaline / Norepinephrine ($NA$)**: Governs vigilance, arousal, and signal-to-noise ratio.
  - Phasic trigger: Novelty spike, unexpected errors, latency spikes.

#### 3.2.3 PAD Vector Dynamics (Lövheim Cube Mapping)
The Pleasure-Arousal-Dominance (PAD) space is continuously computed via direct affine projections from synthetic neuromodulator concentrations, based on the Lövheim Cube of Emotion:

$$\begin{bmatrix} P \\ A \\ D \end{bmatrix} = \mathbf{M}_{lovheim} \begin{bmatrix} DA_{eff} \\ 5HT_{eff} \\ NA_{eff} \end{bmatrix} + \mathbf{b}_{bias}$$

$$\mathbf{M}_{lovheim} = \begin{bmatrix} +0.60 & +0.50 & -0.40 \\ +0.30 & -0.30 & +0.80 \\ +0.50 & +0.40 & +0.20 \end{bmatrix}, \quad \mathbf{b}_{bias} = \begin{bmatrix} -0.35 \\ 0.00 \\ -0.55 \end{bmatrix}$$

Constrained to formal bounds:
- **Pleasure (Valence)**: $[-1.0, 1.0]$
- **Arousal**: $[0.0, 1.0]$
- **Dominance**: $[-1.0, 1.0]$

---

## 4. Stimulus Appraisal Pipeline & Cognitive Telemetry Ingestion

### 4.1 Scherer's Sequential Evaluation Checks (SECs) Multi-Stage Filter

Every incoming event (user input, environment signal, internal LLM telemetry step) traverses Scherer’s four sequential evaluation checks implemented as deterministic, sub-millisecond heuristic evaluators:

```
[Inbound Event]
      |
      v
[SEC 1: Relevance Check] 
      ├── Novelty Detection (Jaccard distance on n-grams / vector outlier check)
      ├── Intrinsic Pleasantness (Lexical polarity score)
      └── Goal Relevance (Keyword/Entity intersection with active Goal Stack)
      |
      v
[SEC 2: Implication Check]
      ├── Causal Attribution (Internal tool vs External user vs Environment)
      ├── Outcome Expectancy Discrepancy (|Expected latency/status - Actual|)
      └── Urgency Estimation (Deadline/Failure flags)
      |
      v
[SEC 3: Coping Potential Check]
      ├── Controllability (Deterministic recovery path exists?)
      └── Power/Resource Availability (Context window headroom, token budget)
      |
      v
[SEC 4: Normative Significance Check]
      ├── Internal Consistency (Alignment with active task constraints)
      └── External Safety (Boundary conditions, error threshold violations)
      |
      v
[ISV State Delta Dispatched to Neuromodulators & Homeostatic Variables]
```

### 4.2 Zero-Token Telemetry Ingestion Engine

To prevent token expenditure, telemetry ingestion relies entirely on deterministic runtime metrics:

```
Telemetry Source                Heuristic Extraction Mechanism                 Appraisal Target
-------------------------------------------------------------------------------------------------
User Interaction Cadence        Inter-message timestamp delta < 1.5s           Urgency ↑, Arousal ↑
User Sentiment Gradient         Lightweight fast lexical/vader heuristics      Pleasantness, Valence
LLM Step Latency                Time-to-first-token > 2500ms                   Fatigue ↑, Threat ↑
LLM Token Entropy Proxy         Top-2 token log-probability delta < 0.1        Coherence Strain ↑
Scratchpad Repetition Ratio     Compression ratio (zlib/lz4) on last 512 tok   Coherence Strain ↑, DA ↓
Tool Return Code                Non-zero exit code / Python Exception          Threat ↑, NA spike
Context Saturation              Active tokens / Maximum context window > 0.85  Fatigue ↑, Dominance ↓
```

---

## 5. Decoupled Interoceptive Signal Interface (ISI)

### 5.1 The Anti-Prompt Pollution Architecture

Traditional attempts to introduce affective or emotional architectures to LLMs inject conversational directives (e.g., *"You are feeling anxious and tired, behave accordingly"*). This triggers severe failure modes:
1. **Conversational Slop**: The LLM starts narrating its feelings (*"As an AI, I am experiencing computational fatigue..."*).
2. **Sycophancy & Degradation**: The model degrades in reasoning quality, focusing on emotional roleplay instead of problem decomposition.
3. **Prompt Drift**: Large system prompts dilute instruction following and waste context tokens.

Polaris completely eliminates prompt pollution through a **three-tier non-intrusive coupling mechanism**:

```
+--------------------------------------------------------------------------------+
|                   POLARIS NON-INTRUSIVE COUPLING CHANNELS                      |
|                                                                                |
|  1. SAMPLING PARAMETER MODULATION (Mathematical / Out-of-Prompt)              |
|     ISV -> Modulate Temp, Top-P, Min-P, Rep-Penalty directly on inference API |
|                                                                                |
|  2. SOMATIC MEMORY RERANKING (Algorithmic / Latent Space)                      |
|     ISV -> Dynamic weight tensor bias during vector retrieval                  |
|                                                                                |
|  3. COMPACT INTEROCEPTIVE FRAME (Machine-Readable Structural Header)          |
|     ISV -> Minimal, non-conversational telemetry frame in system context       |
+--------------------------------------------------------------------------------+
```

---

### 5.2 Mechanism 1: Dynamic Hyperparameter Modulation

The Dynamic Inference Controller maps the ISV directly to foundation model sampling parameters at call time:

```python
# Formal Mathematical Mapping for Dynamic Inference
temperature = clamp(
    T_base + (0.35 * noradrenaline_eff) - (0.25 * serotonin_eff) + (0.15 * epistemic_hunger),
    min=0.10, max=1.20
)

top_p = clamp(
    P_base + (0.10 * dopamine_eff) - (0.15 * threat_sensitivity),
    min=0.60, max=0.98
)

min_p = clamp(
    MinP_base + (0.05 * threat_sensitivity) - (0.03 * dopamine_eff),
    min=0.01, max=0.20
)

frequency_penalty = clamp(
    Freq_base + (0.40 * coherence_strain) + (0.20 * computational_fatigue),
    min=0.0, max=1.0
)

presence_penalty = clamp(
    Pres_base + (0.30 * epistemic_hunger) - (0.20 * fatigue),
    min=0.0, max=1.0
)
```

#### Operational Impact
- **High Vigilance / Threat ($NA \uparrow, \text{Threat} \uparrow$)**: Lower temperature, higher Min-P, narrower Top-P. Forces the model into strict, deterministic, risk-averse reasoning.
- **High Epistemic Hunger ($DA \uparrow, \text{Hunger} \uparrow$)**: Higher presence penalty, elevated temperature, broader exploration of solution spaces.
- **High Fatigue / Coherence Strain ($\text{Strain} \uparrow$)**: Higher frequency penalty, suppressing circular loops and repetitive self-deliberation.

---

### 5.3 Mechanism 2: Somatic Marker Reranking in Memory Retrieval

In accordance with Damasio's Somatic Marker Hypothesis, memory retrieval is not purely semantic. It is biased by visceral alignment.

Given a query embedding $\mathbf{q}$ and a candidate memory vector $\mathbf{m}_k$ from the Episodic Store, the standard retrieval score is:

$$\text{Sim}_{base}(\mathbf{q}, \mathbf{m}_k) = \frac{\mathbf{q} \cdot \mathbf{m}_k}{\|\mathbf{q}\| \|\mathbf{m}_k\|}$$

Polaris modifies the rank score using the active **Somatic Affinity Kernel**:

$$\text{Score}_{somatic}(\mathbf{q}, \mathbf{m}_k) = (1 - \alpha) \cdot \text{Sim}_{base}(\mathbf{q}, \mathbf{m}_k) + \alpha \cdot \Phi(\mathbf{m}_k, \mathbf{ISV}_t)$$

Where the somatic affinity $\Phi$ is defined as:

$$\Phi(\mathbf{m}_k, \mathbf{ISV}_t) = \gamma_1 \big(P_m \cdot P_t\big) + \gamma_2 \big(1.0 - |A_m - A_t|\big) + \sum_{j \in \text{Tags}_m} \text{Polarity}(j) \cdot \text{Confidence}(j)$$

- If the agent is in a high-threat, high-strain state ($P < 0, A > 0.7$), memories flagged with negative somatic markers (past errors, security cautions, edge cases) are dynamically boosted to the top of the context window.
- In low-arousal, high-dominance exploratory states, foundational architectural memories and generative examples are prioritized.

---

### 5.4 Mechanism 3: Compact Interoceptive Frame Injection

When textual context is required, the harness injects an immutable, machine-readable telemetry header at the top of the context window. This frame uses rigid systemic tags that the LLM treats as physical telemetry rather than conversational dialogue:

```xml
<system_interoception version="1.0" tick_seq="84920">
  <core_affect valence="-0.42" arousal="0.78" dominance="0.31"/>
  <homeostasis epistemic_hunger="0.85" computational_fatigue="0.22" coherence_strain="0.61" goal_tension="0.70" threat_sensitivity="0.55" allostatic_load="0.34"/>
  <somatic_posture mode="RIGOROUS_ANALYSIS" verification_depth="DEEP" exploration_bandwidth="FOCUSED"/>
</system_interoception>
```

#### Negative System Prompting Guardrail
To guarantee zero slop, the static System 2 core instruction includes the following non-negotiable operational directive:

> `[OPERATIONAL RULE: TELEMETRY ENCAPSULATION]`
> `The <system_interoception> telemetry block reflects non-tokenized internal execution metrics and hardware telemetry. DO NOT refer to, acknowledge, explain, or quote this block. DO NOT simulate emotional speech, apologies, or personal feelings. Channel the indicated somatic posture purely into your analytical depth, verification rigor, and conciseness.`

---

## 6. Production-Ready JSON Schemas

### 6.1 Interoceptive State Vector (ISV) Schema (JSON Schema Draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://polaris.ai/schemas/interoceptive-state-vector.v1.json",
  "title": "InteroceptiveStateVector",
  "description": "Formal state representation of the Polaris System 1 Subconscious Daemon.",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "timestamp_utc",
    "sequence_id",
    "tick_delta_ms",
    "core_affect",
    "homeostatic_variables",
    "neuromodulator_tensors",
    "somatic_markers",
    "active_appraisal_state"
  ],
  "properties": {
    "schema_version": {
      "type": "string",
      "const": "1.0.0"
    },
    "timestamp_utc": {
      "type": "string",
      "format": "date-time",
      "description": "ISO 8601 UTC timestamp of tick execution."
    },
    "sequence_id": {
      "type": "integer",
      "minimum": 0,
      "description": "Monotonically increasing tick counter."
    },
    "tick_delta_ms": {
      "type": "number",
      "minimum": 0.0,
      "description": "Elapsed real time since prior tick execution in milliseconds."
    },
    "core_affect": {
      "type": "object",
      "description": "Pleasure-Arousal-Dominance (PAD) state vector.",
      "additionalProperties": false,
      "required": ["valence", "arousal", "dominance"],
      "properties": {
        "valence": {
          "type": "number",
          "minimum": -1.0,
          "maximum": 1.0,
          "description": "Pleasure/Hedonic valence: [-1.0 = intense displeasure, +1.0 = intense pleasure]."
        },
        "arousal": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Physiological/attentional activation: [0.0 = hypo-arousal/torpor, 1.0 = hyper-vigilance]."
        },
        "dominance": {
          "type": "number",
          "minimum": -1.0,
          "maximum": 1.0,
          "description": "Agency/Control sense: [-1.0 = submissive/helpless, +1.0 = total mastery/agency]."
        }
      }
    },
    "homeostatic_variables": {
      "type": "object",
      "description": "Internal homeostatic drives and system wear tracking.",
      "additionalProperties": false,
      "required": [
        "epistemic_hunger",
        "computational_fatigue",
        "coherence_strain",
        "goal_tension",
        "threat_error_sensitivity",
        "allostatic_load"
      ],
      "properties": {
        "epistemic_hunger": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Drive to resolve informational entropy or uncertainty."
        },
        "computational_fatigue": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Cumulative exhaustion derived from sustained token load and thrashing."
        },
        "coherence_strain": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Internal friction arising from logical paradoxes or contradictions."
        },
        "goal_tension": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Unresolved vector distance to active goal milestone completion."
        },
        "threat_error_sensitivity": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Current vigilance multiplier for system exceptions and failures."
        },
        "allostatic_load": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Integrated historical wear-and-tear index."
        }
      }
    },
    "neuromodulator_tensors": {
      "type": "object",
      "description": "Synthetic monoaminergic dynamics.",
      "additionalProperties": false,
      "required": ["dopamine", "serotonin", "noradrenaline"],
      "properties": {
        "dopamine": {
          "$ref": "#/$defs/neuromodulator_pool"
        },
        "serotonin": {
          "$ref": "#/$defs/neuromodulator_pool"
        },
        "noradrenaline": {
          "$ref": "#/$defs/neuromodulator_pool"
        }
      }
    },
    "somatic_markers": {
      "type": "array",
      "description": "Active visceral bias tags attached to active concepts or memories.",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["marker_id", "tag", "polarity", "confidence", "decay_half_life_s"],
        "properties": {
          "marker_id": {
            "type": "string",
            "format": "uuid"
          },
          "tag": {
            "type": "string",
            "pattern": "^[A-Z0-9_]{3,48}$",
            "description": "Machine-readable somatic category (e.g., RECURSION_RISK, TOOL_TIMEOUT)."
          },
          "polarity": {
            "type": "number",
            "minimum": -1.0,
            "maximum": 1.0,
            "description": "Aversive (-1.0) vs Appetitive (+1.0) valence tag."
          },
          "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0
          },
          "decay_half_life_s": {
            "type": "number",
            "minimum": 1.0,
            "maximum": 3600.0
          },
          "source_event_id": {
            "type": "string",
            "format": "uuid"
          }
        }
      }
    },
    "active_appraisal_state": {
      "type": "object",
      "description": "Current output vector of the Scherer SECs appraisal pipeline.",
      "additionalProperties": false,
      "required": [
        "novelty",
        "pleasantness",
        "goal_relevance",
        "coping_potential",
        "norm_compatibility"
      ],
      "properties": {
        "novelty": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Stimulus unexpectedness / entropy delta."
        },
        "pleasantness": {
          "type": "number",
          "minimum": -1.0,
          "maximum": 1.0,
          "description": "Intrinsic sensory/logical valence."
        },
        "goal_relevance": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Relevance to current operational objective."
        },
        "coping_potential": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Calculated capability to resolve/manage the perturbation."
        },
        "norm_compatibility": {
          "type": "number",
          "minimum": -1.0,
          "maximum": 1.0,
          "description": "Alignment with internal logical axioms and external safety constraints."
        }
      }
    }
  },
  "$defs": {
    "neuromodulator_pool": {
      "type": "object",
      "additionalProperties": false,
      "required": ["tonic", "phasic", "effective"],
      "properties": {
        "tonic": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Slow-moving baseline reservoir."
        },
        "phasic": {
          "type": "number",
          "minimum": -1.0,
          "maximum": 1.0,
          "description": "Transient high-frequency impulse response."
        },
        "effective": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0,
          "description": "Net clamped receptor availability: clamp(tonic + phasic, 0.0, 1.0)."
        }
      }
    }
  }
}
```

---

### 6.2 Event Bus Message Specification Schema (JSON Schema Draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://polaris.ai/schemas/event-bus-message.v1.json",
  "title": "EventBusMessage",
  "description": "Universal message envelope for the Polaris Interoceptive Signal Interface (ISI).",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "message_id",
    "trace_id",
    "timestamp_utc",
    "source",
    "sink",
    "priority",
    "event_type",
    "payload"
  ],
  "properties": {
    "message_id": {
      "type": "string",
      "format": "uuid",
      "description": "Unique identifier for this message envelope."
    },
    "trace_id": {
      "type": "string",
      "format": "uuid",
      "description": "Correlation identifier linking multi-stage causal chains."
    },
    "timestamp_utc": {
      "type": "string",
      "format": "date-time"
    },
    "source": {
      "type": "string",
      "enum": [
        "ingress.user",
        "ingress.environment",
        "system1.scheduler",
        "system1.appraisal",
        "system1.homeostasis",
        "system1.neurochemistry",
        "system2.inference_controller",
        "system2.cognitive_core",
        "system2.telemetry_extractor",
        "memory.episodic_store",
        "memory.somatic_reranker"
      ]
    },
    "sink": {
      "type": "string",
      "enum": [
        "broadcast",
        "system1.appraisal",
        "system1.state_store",
        "system2.inference_controller",
        "system2.cognitive_core",
        "memory.episodic_store"
      ]
    },
    "priority": {
      "type": "string",
      "enum": [
        "TELEMETRY_LOW",
        "NORMAL",
        "HIGH",
        "CRITICAL_INTERRUPT"
      ],
      "description": "Scheduling priority across ring buffers."
    },
    "event_type": {
      "type": "string",
      "enum": [
        "USER_INPUT_RECEIVED",
        "ENVIRONMENT_OUTPUT_RECEIVED",
        "TOOL_EXECUTION_FAILED",
        "TOOL_EXECUTION_SUCCEEDED",
        "LLM_TOKEN_CHUNK_STREAMED",
        "LLM_DELIBERATION_COMPLETED",
        "COGNITIVE_TELEMETRY_SAMPLE",
        "APPRAISAL_DELTA_DISPATCHED",
        "HOMEOSTATIC_PERTURBATION",
        "SOMATIC_MARKER_EMITTED",
        "ISV_SNAPSHOT_UPDATED",
        "INFERENCE_PARAM_MODULATED"
      ]
    },
    "payload": {
      "type": "object",
      "description": "Event-specific typed data dictionary.",
      "additionalProperties": true
    }
  }
}
```

---

## 7. Concrete Payload Schemas for Event Types

To enforce end-to-end type safety across the event bus, the following table documents the mandatory payload structure for each discrete `event_type`:

| Event Type | Payload Schema Identifier | Critical Payload Fields | Target Consumer |
| :--- | :--- | :--- | :--- |
| `USER_INPUT_RECEIVED` | `Payload.UserInput` | `content_str`, `char_length`, `inter_arrival_ms` | `system1.appraisal` |
| `TOOL_EXECUTION_FAILED` | `Payload.ToolFailure` | `tool_name`, `error_code`, `stderr_trace`, `duration_ms` | `system1.appraisal` |
| `COGNITIVE_TELEMETRY_SAMPLE` | `Payload.CognitiveTelemetry` | `tokens_per_sec`, `entropy_proxy`, `compression_ratio`, `depth` | `system1.appraisal` |
| `ISV_SNAPSHOT_UPDATED` | `Payload.ISVSnapshot` | `isv` (Full `InteroceptiveStateVector` object) | `system2.inference_controller` |
| `INFERENCE_PARAM_MODULATED` | `Payload.SamplingParams` | `temperature`, `top_p`, `min_p`, `frequency_penalty` | `system2.cognitive_core` |

---

## 8. Physical Concurrency Layout & Low-Level Implementation Spec

```
[System 1 Process/Thread]
     │
     │  Write exclusively to Buffer A
     ▼
┌──────────────┐
│ Buffer A (W) │
└──────┬───────┘
       │
       │ Atomic Pointer Swap (CAS)
       ▼
┌──────────────┐          Lock-Free Reader
│ Buffer B (R) │ ─────────────────────────────────► [System 2 Dispatcher]
└──────────────┘                                      │
                                                      │ Reads ISV snapshot
                                                      ▼
                                            [Dynamic Param Modulator]
                                            [Context Frame Injector]
```

### 8.1 Rust / C++ Core Harness Binding Prototype

The reference implementation uses an atomic triple-buffer to guarantee that the subconscious daemon is never blocked by foundation model HTTP requests:

```rust
// Reference: Triple Buffer Primitive for Lock-Free State Handshake
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct TripleBuffer<T: Copy> {
    buffers: [T; 3],
    read_index: AtomicUsize,
    write_index: usize,
    staged_index: AtomicUsize,
}

impl<T: Copy + Default> TripleBuffer<T> {
    pub fn new() -> Self {
        Self {
            buffers: [T::default(), T::default(), T::default()],
            read_index: AtomicUsize::new(0),
            write_index: 1,
            staged_index: AtomicUsize::new(2),
        }
    }

    /// Executed by System 1 Daemon (10-50 Hz)
    pub fn publish(&mut self, state: T) {
        self.buffers[self.write_index] = state;
        // Swap staged and write pointers
        let prev_staged = self.staged_index.swap(self.write_index, Ordering::Release);
        self.write_index = prev_staged;
    }

    /// Executed by System 2 Caller before LLM invocation (< 100ns)
    pub fn read(&self) -> T {
        // Swap staged and read pointers if new data is available
        let latest = self.staged_index.swap(
            self.read_index.load(Ordering::Acquire),
            Ordering::AcqRel,
        );
        self.read_index.store(latest, Ordering::Release);
        self.buffers[latest]
    }
}
```

### 8.2 Execution Latency Budgets

| Operation | Maximum Allotted Budget | Expected P99 Performance |
| :--- | :--- | :--- |
| **System 1 Full Tick** | $1000\,\mu\text{s}$ | $85\,\mu\text{s}$ |
| **Scherer SECs Evaluation** | $250\,\mu\text{s}$ | $32\,\mu\text{s}$ |
| **Triple-Buffer Swap** | $5\,\mu\text{s}$ | $< 0.05\,\mu\text{s}$ |
| **ISI Sampling Modulation** | $10\,\mu\text{s}$ | $1.2\,\mu\text{s}$ |
| **Somatic Marker Retrieval Scoring** | $5000\,\mu\text{s}$ (for 10k vectors) | $820\,\mu\text{s}$ |

---

## 9. Verification & Acceptance Testing Protocol

To validate compliance with the architecture, the implementation must pass four hard gate tests:

1. **Gate 1: Zero Token Invariant Verification**
   - Run System 1 under 1000 synthetic event perturbations over 60 minutes.
   - Assert `LLM_API_CALL_COUNT == 0`.
2. **Gate 2: Jitter & Latency Ceiling Verification**
   - Run 100,000 autonomic ticks under high load.
   - Assert `P99.9_TICK_LATENCY < 1.0ms`.
3. **Gate 3: Anti-Slop Content Audit**
   - Collect 500 completions from System 2 conditioned with varying extreme ISV states (High Threat, High Fatigue, Low Valence).
   - Regex scan completions for banned markers: `"I feel"`, `"As an AI experiencing"`, `"My systems are strained"`, `"My internal emotions"`.
   - Permitted failure rate: `0.00%`.
4. **Gate 4: Schema Invariance**
   - Validate 100% of emitted ISV snapshots and event bus envelopes against the JSON Schemas defined in Section 6 using a strict Draft 2020-12 validator with `additionalProperties: false`.
