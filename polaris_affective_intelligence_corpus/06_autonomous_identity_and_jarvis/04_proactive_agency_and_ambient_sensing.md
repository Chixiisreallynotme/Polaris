# Engineering Specification: Autonomous Proactive Agency & Ambient Sensing

## 1. Continuous Subconscious Event Clock (Decoupled Background Ticking)

### Architectural Topology
To break free from synchronous user-turn execution ($\tau_k \leftarrow \text{Prompt}_k$), the architecture decouples perception and deliberation into a two-tier asynchronous execution loop:
1. **Tier-A (Subconscious Ambient Daemon)**: High-frequency ($10-100\text{ Hz}$), $O(1)$ compute, lightweight sensory polling (FS watchers, git head, IPC sockets, process tables, calendar/webhooks).
2. **Tier-B (Deliberative Cognitive Engine)**: Event-driven LLM inference, spawned conditionally when sensory aggregations breach thermodynamic/homeostatic activation hurdles.

```
       [ Ambient Sensory Ingestion ]
      (FS, Git, OS telemetry, Chrono)
                     │
                     ▼
  ┌─────────────────────────────────────┐
  │ Tier-A: Subconscious Event Clock    │
  │ - Hawkes process intensity tracking │
  │ - Dynamic tick frequency adaptation │
  │ - Ambient state representation S_t   │
  └──────────────────┬──────────────────┘
                     │ Activation Threshold Breached: V(t) >= Θ
                     ▼
  ┌─────────────────────────────────────┐
  │ Action Gating & Safety Governor     │
  │ - Leaky bucket cost control         │
  │ - Interruption cost hurdle          │
  │ - Dynamic refractory elevation      │
  └──────────────────┬──────────────────┘
                     │ Gating Passed
                     ▼
  ┌─────────────────────────────────────┐
  │ Tier-B: Deliberative Action Engine  │
  │ (LLM Inference / UI Interventions)  │
  └─────────────────────────────────────┘
```

### Mathematical Formulation of the Event Clock
The ambient event arrival stream is modeled as a **Multivariate Marked Hawkes Process** with intensity vector $\boldsymbol{\lambda}(t) = [\lambda_1(t), \dots, \lambda_M(t)]^T$ across $M$ sensory modalities:

$$\lambda_m(t) = \mu_m(t) + \sum_{t_i < t} \alpha_{m, m_i} \cdot \kappa_m(t - t_i)$$

Where:
- $\mu_m(t)$: Baseline ticking intensity for sensory channel $m$.
- $\alpha_{m, m_i}$: Cross-excitation coefficient (e.g., a file edit triggers elevated git status polling).
- $\kappa_m(\Delta t) = e^{-\beta_m \Delta t}$: Memory decay kernel with relaxation rate $\beta_m$.

### Dynamic Tick Rate Adaptation
The subconscious tick interval $\Delta t_{\text{tick}}$ dynamically scales inversely with environmental drift rate $\|\nabla \mathcal{S}_t\|$:

$$\Delta t_{\text{tick}}(t) = \max \left( \Delta t_{\min}, \, \frac{\Delta t_{\max}}{1 + \gamma \cdot \|\mathcal{S}_t - \mathcal{S}_{t - \Delta t}\|_2} \right)$$

Where $\mathcal{S}_t \in \mathbb{R}^D$ is the compressed feature embedding of environmental state at time $t$.

---

## 2. Homeostatic & Ambient Triggering Dynamics

### State Space & Internal Tension Vector
Let the agent's internal homeostatic vector be $\mathbf{x}(t) \in \mathbb{R}^K$. Homeostasis requires maintaining $\mathbf{x}(t)$ within an operational manifold centered at target setpoint $\mathbf{x}^*$:

$$\mathbf{x}(t) = \begin{bmatrix}
H_{\text{epistemic}}(t) & \text{(System state entropy / uncertainty)} \\
D_{\text{goal}}(t) & \text{(Distance to long-term objective states)} \\
\Upsilon_{\text{staleness}}(t) & \text{(Temporal degradation of cached artifacts/builds)} \\
A_{\text{anomaly}}(t) & \text{(Surprise / Outlier score of environment)}
\end{bmatrix}$$

1. **Epistemic Entropy**:
   $$H_{\text{epistemic}}(t) = -\sum_{j} p(s_j \mid o_{1:t}) \ln p(s_j \mid o_{1:t})$$
2. **Artifact Staleness**:
   $$\Upsilon_{\text{staleness}}(t) = \sum_{k} w_k \left(1 - e^{-\eta_k (t - t_{\text{verified}, k})}\right)$$
3. **Environmental Surprise (Active Inference)**:
   $$A_{\text{anomaly}}(t) = -\ln p(o_t \mid \mathcal{S}_{<t})$$

### Activation Potential & Action Triggering
The total unprompted tension potential $V(t)$ integrates homeostatic drive with expected information gain:

$$V(t) = \mathbf{w}^T \Phi(\mathbf{x}(t) - \mathbf{x}^*) + \mathcal{G}_{\text{epistemic}}(t)$$

Where:
- $\Phi(\mathbf{z}) = \frac{1}{2} \mathbf{z}^T \mathbf{Q} \mathbf{z}$ represents quadratic homeostatic strain ($\mathbf{Q} \succ 0$).
- $\mathcal{G}_{\text{epistemic}}(t) = \mathbb{E}_{q(\phi)} \left[ D_{\mathrm{KL}}(q(\theta \mid o_t, a) \,\|\, q(\theta))\right]$ is Friston's Expected Free Energy for intrinsic curiosity / epistemic gain.

**Trigger Condition**: Tier-B deliberation fires if and only if:

$$V(t) \ge \Theta_{\text{act}}(t)$$

Where $\Theta_{\text{act}}(t)$ is the time-varying threshold modulated by safety governors.

---

## 3. Action Gating and Safety Bounds

To eliminate infinite self-exciting agent loops, spam notifications, and runaway token drain:

### 1. Dual-Leaky-Bucket Resource Governor
Spontaneous actions consume tokens, compute cycles, and network budget governed by a continuous leaky bucket:

$$\frac{d B(t)}{dt} = \rho_{\text{inflow}} - \sum_{k} c(a_k) \delta(t - t_k)$$

Subject to $B(t) \in [0, B_{\max}]$. If $B(t) < c(a_{\text{candidate}})$, autonomous execution is hard-gated.

### 2. User Disturbance & Cognitive Friction Cost
Any unprompted user-facing action (notification, opening panel, proactive query) must clear an interruption hurdle:

$$\Delta \text{Expected Value}(a) > \mathcal{C}_{\text{interrupt}}(U_t, \mathcal{K}_t)$$

The interruption cost $\mathcal{C}_{\text{interrupt}}$ is conditioned on user focus state $U_t \in [0, 1]$ (derived from keystroke frequency, active IDE buffer focus, calendar):

$$\mathcal{C}_{\text{interrupt}}(U_t, \mathcal{K}_t) = c_0 \cdot \exp\left(\frac{U_t}{\tau_u}\right) \cdot (1 + \beta_{\text{context}} \cdot \mathbb{I}(\text{FocusModeActive}))$$

### 3. Exponential Refractory Damping
Following an executed action $a_k$ at time $t_k$, the activation threshold spikes to prevent burst oscillations:

$$\Theta_{\text{act}}(t) = \Theta_0 + \sum_{t_k < t} R_k \cdot \exp\left(-\frac{t - t_k}{\tau_{\text{refract}}}\right)$$

Where $R_k$ is the severity penalty of action $k$, and $\tau_{\text{refract}}$ is the cooling half-life.

### 4. Deterministic Action Tier Partitioning
- **Tier 0 (Ambient Sensing)**: Compute $O(1)$, zero external side effects, threshold $\Theta = 0$, unrestricted.
- **Tier 1 (Subconscious Pre-computation)**: Sandboxed AST linting, test pre-runs, cache warming. Gated purely by $B(t)$ and local CPU quotas. Zero user visibility.
- **Tier 2 (Ambient UI Badging)**: Subtle non-modal status update. Requires $V(t) \ge \Theta_{\text{act}}$ and $U_t \le 0.7$.
- **Tier 3 (Active Interruption / Autonomous Mutation)**: Code modification, UI focus stealing, modal prompt. Requires:
  $$\left( V(t) \ge \Theta_{\text{act}} \right) \;\wedge\; \left( B(t) \ge c(a) \right) \;\wedge\; \left( \Delta \mathbb{E}[V] > \mathcal{C}_{\text{interrupt}} \right) \;\wedge\; \text{DeterministicCircuitBreaker}(\text{LoopCount} \le N)$$

---

## 4. Curated Exa Search Queries

### Core Architectures & Continuous Event Sensing
```text
"continuous event loop" AND "proactive agent" AND ("Hawkes process" OR "event-driven") AND "autonomous trigger"
```
```text
"ambient sensing" AND "unprompted AI agent" AND "daemon" filetype:pdf
```

### Homeostatic Drives & Active Inference
```text
"active inference" AND "expected free energy" AND "curiosity-driven exploration" AND "homeostatic control" AND "agent architecture"
```
```text
"homeostatic regulation" AND "autonomous agent" AND "action selection threshold" site:arxiv.org
```

### Mixed-Initiative & Interruption Modeling
```text
"mixed-initiative systems" AND "interruption cost model" AND "proactive interaction" AND "human-AI teaming"
```
```text
"safety bounds" AND "runaway loop prevention" AND ("autonomous agent" OR "LLM agent") AND "rate limiter" site:openreview.net
```
