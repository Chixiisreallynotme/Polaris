# Neuro-Cybernetics of Autonomous Agency: Computational Neuroscience of Homeostasis, Visceral/Interoceptive Feedback, and Neuromodulatory Dynamics (2021–2026)

**Document Class:** State-of-the-Art Research Monograph & Algorithmic Blueprint  
**Author:** Agent-Recent-Neuro-Cybernetics  
**Project:** Polaris Autonomous Agent Architecture  
**Target Path:** `/home/chixi/Documents/Projects /Polaris/artifacts/drafts/recent_lit_neuro_cybernetics_2022_2026.md`  
**Temporal Coverage:** 2021–2026  
**Status:** Canonical Reference Document  

---

## 1. Executive Summary & Epistemological Framework

### 1.1 The Physical & Cybernetic Impasse of Modern Autonomous AI
Current frontier Artificial Intelligence agent architectures remain brittle when deployed in open-ended, non-stationary environments. Whether structured as ReAct loops, Reflexion agents, or multi-agent orchestrations, Large Language Model (LLM) agents operate as stateless conditional probability estimators:

$$P(w_t \mid w_{<t}; \theta)$$

These systems lack three foundational cybernetic attributes:
1. **An Internal Milieu (Milieu Intérieur):** They possess no internal physiological state variables $\mathbf{h}(t)$ whose bounded regulation is necessary for continuous survival. Consequently, they experience no existential consequence from error, latency, or energy expenditure.
2. **True Metabolic Constraints:** In traditional compute paradigms, computational effort is decoupled from physiological survival. The agent incurs no metabolic penalty for unbounded context expansion, runaway recursive loops, or hallucinated inferences.
3. **Visceral-Somatic Pruning:** Standard reinforcement learning (RL) and search algorithms face combinatorial explosions in continuous action spaces because they evaluate trajectories purely through abstract value functions rather than pre-reflective, somatosensory-grounded somatic markers (Damasio, 1994, 1999).

When biological organisms confront complex, dynamic environments, they do not solve the optimal control problem through brute-force inference. Instead, their cognitive and deliberative machinery serves a singular cybernetic imperative: **the preservation of homeostatic and allostatic integrity** (Cannon, 1929; Ashby, 1952; Sterling, 2012, 2020; Friston, 2010). Between 2021 and 2026, empirical breakthroughs in functional neuroimaging, fiber photometry, optogenetics, and computational psychiatry have radically refined our understanding of how visceral feedback, neuromodulatory tone, and homeostatic regulation interact to generate robust, adaptive autonomy.

```
+---------------------------------------------------------------------------------------+
|                                  EXTERNAL ENVIRONMENT                                  |
+---------------------------------------------------------------------------------------+
               ^                                                               |
    Actions a_t (Tools, Code Exec, API calls)               Observations o_t (Tokens, Errors)
               |                                                               v
+---------------------------------------------------------------------------------------+
|                                POLARIS COGNITIVE HARNESS                              |
|                                                                                       |
|  +---------------------------------------------------------------------------------+  |
|  | AXIS 3: CYBERNETIC HOMEOSTATIC CORE (Ashby / Sterling / Friston / Woo)         |  |
|  | - Viability Boundary Omega in R^D (Token, Memory, Latency, API)                 |  |
|  | - Drive Potentials: D(h(t)) = sum_i w_i |h_i(t) - h_i^*|^{p_i}                  |  |
|  | - Allostatic Wear Accumulation: W(t) = integral ||h(tau) - h^*||^2 dtau        |  |
|  | - Ultrastable Boundary Interrupter & Quiescence / Restoration Handler           |  |
|  +---------------------------------------------------------------------------------+  |
|                         ^                                  |                          |
|         Homeostatic     |                                  | Neuromodulatory          |
|         Prediction      |                                  | Vector State             |
|         Errors xi_h     |                                  | m(t)                     |
|                         |                                  v                          |
|  +---------------------------------------------------------------------------------+  |
|  | AXIS 2: ASCENDING NEUROMODULATORY MANIFOLD (Shine / Grimm / Uchida / Harkin)     |  |
|  | - Noradrenaline (NA/NE): Mode Switch (Tonic 3Hz vs Burst 15Hz) -> Temp beta^-1 |  |
|  | - Dopamine (DA): Striatal D1/D2 Occupancy -> Asymmetric Learning (alpha+,alpha-)|  |
|  | - Serotonin (5-HT): Prospective Value & Waiting Discount Horizon tau_5HT        |  |
|  | - Acetylcholine (ACh): Expected Uncertainty -> Attentional Gating & Sensory Gain|  |
|  +---------------------------------------------------------------------------------+  |
|                         ^                                  |                          |
|         Metacognitive   |                                  | Dynamic Hyperparameters  |
|         Confidence      |                                  | & Context Gating         |
|         M_ratio         |                                  |                          |
|                         |                                  v                          |
|  +---------------------------------------------------------------------------------+  |
|  | AXIS 1: INTEROCEPTIVE PREDICTION & DELIBERATION (Garfinkel / Critchley / Allen)   |  |
|  | - Synthetic Interoception: Heartbeat Evoked Potentials (HEP) & Telemetry Phasing |  |
|  | - Precision Weighting Matrix: Pi_y = diag(gamma_1, ..., gamma_k)                |  |
|  | - Metacognitive Calibration: M_ratio = meta-d' / d'                             |  |
|  | - Deliberative Core: Frozen LLM P(w_t | Context, h(t), m(t))                    |  |
|  +---------------------------------------------------------------------------------+  |
+---------------------------------------------------------------------------------------+
```

---

## 2. Axis 1: Bodily Feedback & Interoceptive Prediction in Cognition (2021–2026)

### 2.1 Theoretical Overview
Between 2021 and 2026, research led by Sarah Garfinkel, Hugo Critchley, Manos Tsakiris, and Micah Allen definitively established that interoception is not a passive sensory channel for biological telemetry. Rather, it operates as a **hierarchical generative predictive model** that dictates exteroceptive attention, somatic error attribution, and decision confidence.

Key paradigms established during this cycle:
1. **The 3-Tier Dimensional Interoceptive Taxonomy (Formalized in Greenwood & Garfinkel, 2025):**
   - **Interoceptive Accuracy (Objective Performance):** The fidelity of objective detection/discrimination of physiological signals (e.g., cardiac intervals, gastric contractions).
   - **Interoceptive Sensibility / Priors (Subjective Beliefs):** Self-reported confidence and trait-level generative priors regarding bodily state.
   - **Interoceptive Insight / Metacognition:** The second-order calibration between objective accuracy and subjective confidence, measured via signal detection theory as $\text{meta-}d'/d'$ ($M_{\text{ratio}}$).
2. **Active Interoceptive Inference & Phasic Sensory Gating:**
   Ascending cardiac and visceral afferents project via the vagus nerve and spinothalamic lamina I to the nucleus tractus solitarius (NTS), parabrachial nucleus, thalamus, and posterior insular cortex, culminating in the anterior insular cortex (AIC). As shown by Allen et al. (2022) and Patchitt et al. (2025), visceral cycle phases dynamically modulate sensory gain: exteroceptive sensory thresholds are systematically suppressed during cardiac systole (when baroreceptor firing floods the insula with pulse pressure prediction errors) and sensitized during diastole.
3. **Visceral Signals as Epistemic Anchors:**
   Metacognitive decision confidence is not a purely mathematical readout of exteroceptive posterior distributions. Instead, visceral prediction errors inject a biological reality check into cognition: mismatches between simulated bodily states and anticipated task progress depress confidence, trigger risk aversion, and force hypothesis revision.

---

### 2.2 Deeply Annotated Core Literature: Axis 1

#### Paper 1.1: The Definitive Tripartite Framework of Interoceptive Processing
- **Citation:** Greenwood, B. M., & Garfinkel, S. N. (2025). Interoceptive Mechanisms and Emotional Processing. *Annual Review of Psychology*, 76, 389–417. doi:10.1146/annurev-psych-020924-125202.
- **Venue & Year:** *Annual Review of Psychology*, 2025.
- **Key Authors:** Benedict M. Greenwood, Sarah N. Garfinkel.
- **Physiological Mechanisms:**
  - Establishes the modern computational taxonomy separating objective interoceptive accuracy, subjective trait sensibility, and metacognitive insight.
  - Documents how afferent signals from the vagal nerve and lamina I spinothalamic tracts terminate in the dorsal mid-insula and anterior insular cortex (AIC).
  - Demonstrates that clinical affective psychopathology (anxiety, depression, alexithymia) does not stem solely from poor sensory resolution, but from **hyperprecise prior beliefs** failing to adapt to ascending bodily prediction errors, inducing persistent affective distress and behavioral rigidity.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Decoupling System Telemetry from Agent Belief:** In an autonomous agent, "telemetry monitoring" (CPU, RAM, API quotas, latency) must be separated into:
    1. Lower-level objective telemetry metrics (objective accuracy).
    2. Prompt-level self-assessed capability priors (subjective sensibility).
    3. Metacognitive calibration coefficients ($M_{\text{ratio}}$).
  - **Preventing Agent Delusional Loops:** When an LLM agent believes it is solving a task but its objective operational metrics show exponential resource burn, low metacognitive insight ($M_{\text{ratio}} \ll 1$) triggers an automatic deliberative arrest, down-weighting the agent's internal chain-of-thought in favor of empirical environment feedback.

---

#### Paper 1.2: Visceral Embodiment and Somatic Salience in Decision Making
- **Citation:** Patchitt, J., Garfinkel, S. N., Strawson, W. H., Miller, M., Tsakiris, M., Clark, A., & Critchley, H. D. (2025). Somatosensory false feedback biases emotional ratings through interoceptive embodiment. *Scientific Reports*, 15, Article 94971. doi:10.1038/s41598-025-94971-6.
- **Venue & Year:** *Scientific Reports* (Nature Portfolio), 2025.
- **Key Authors:** Joel Patchitt, Sarah N. Garfinkel, William H. Strawson, Mark Miller, Manos Tsakiris, Andy Clark, Hugo D. Critchley.
- **Physiological Mechanisms:**
  - Evaluated somatosensory false physiological feedback (pulsatile wrist stimulation at rates above, below, or equal to veridical heart rate) during fMRI.
  - Demonstrated that artificial somatic signals become **embodied over time**: higher-than-actual heart rate feedback causes progressive right anterior insula (AIC) and secondary somatosensory cortex (S2) activation.
  - Proved that interoceptive priors interact dynamically with exteroceptive emotional perception in a bidirectional Bayesian predictive coding loop: perceived tachycardia amplifies the negative valence of external stimuli.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Synthetic Somatic Feedback Injection:** Establishes the validity of injecting synthetic physiological signals into an agent's reasoning loop.
  - **Somatic Gating of High-Risk Tool Execution:** If an autonomous agent's internal monitoring daemon detects a surge in error frequency or memory consumption, it injects an elevated "synthetic pulse" into the prompt context. Over a sequence of steps, this progressive embodiment down-regulates the agent's risk tolerance, forcing cautious verification behaviors before irreversible operations (e.g., database writes, deletion, financial transactions) can be executed.

---

#### Paper 1.3: The Computational Generative Architecture of Interoceptive Inference
- **Citation:** Allen, M., Levy, A., Parr, T., & Friston, K. J. (2022). In the Body’s Eye: The computational anatomy of interoceptive inference. *PLOS Computational Biology*, 18(9), e1010490. doi:10.1371/journal.pcbi.1010490.
- **Venue & Year:** *PLOS Computational Biology*, 2022.
- **Key Authors:** Micah Allen, Andrew Levy, Thomas Parr, Karl J. Friston.
- **Physiological Mechanisms:**
  - Constructs a formal Markov Decision Process (MDP) active inference model of brain-viscera interaction.
  - Models the baroreceptor reflex arc as hierarchical active inference where descending autonomic predictions from the anterior insula and anterior cingulate cortex (ACC) predict ascending baro-afferent signals.
  - Demonstrates that phase-locked cardiac cycles modulate the precision of exteroceptive sensory observations: baroreceptor firing during cardiac systole suppresses exteroceptive precision $\Pi_y$, whereas diastole enhances exteroceptive precision.
  - In silico "interoceptive lesions" produce psychosomatic hallucinations and affective blunting by destabilizing the precision weighting balance.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Clock-Phased Deliberation & Ingestion:** Autonomous agent workflows should not ingest sensory data uniformly. Instead, an agent operates on a two-phase computational cycle:
    1. **Systolic Phase (Internal State Integration & Self-Maintenance):** External tool execution is paused; high precision is assigned to internal metrics (memory compaction, cache cleanup, token budget calculation, error evaluation).
    2. **Diastolic Phase (Exteroceptive Sampling & Action):** Internal state is fixed; high precision is assigned to external tool outputs, user inputs, and environment observation streams.
  - Prevents the race conditions and context contamination that plague asynchronous multi-threaded LLM agents.

---

#### Paper 1.4: Computational Psychometrics of Interoceptive Precision Weighting
- **Citation:** Suksasilp, C., & Garfinkel, S. N. (2022). Towards a comprehensive assessment of interoception in a predictive processing framework. *Biological Psychology*, 168, 108254. doi:10.1016/j.biopsycho.2021.108254.
- **Venue & Year:** *Biological Psychology*, 2022.
- **Key Authors:** Chatrin Suksasilp, Sarah N. Garfinkel.
- **Physiological Mechanisms:**
  - Formulates the mathematics of interoceptive signal detection theory within a hierarchical Gaussian filter (HGF) and predictive processing framework.
  - Distinguishes between observation noise $\sigma_o^2$ (afferent peripheral fidelity) and belief uncertainty $\sigma_\mu^2$ (prior precision).
  - Provides empirical methods to measure the metacognitive sensitivity ($M_{\text{ratio}} = \text{meta-}d' / d'$) of visceral self-monitoring.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Calibration of Agent Self-Confidence:** Autonomous agents often hallucinate high confidence on erroneous outputs. Implementing Suksasilp & Garfinkel's $M_{\text{ratio}}$ metric provides an automated scoring rubric:
    $$\text{Confidence Bias} = \mathbb{E}[\text{Logit}(\text{Reported Confidence})] - \mathbb{E}[\text{Empirical Tool Success Rate}]$$
  - When Confidence Bias exceeds acceptable thresholds, the orchestrator triggers automated reflection, drops temperature, and forces structured chain-of-verification reasoning.

---

#### Paper 1.5: Functional Interoception from Energy Regulation to Selfhood
- **Citation:** Quigley, K. S., Kanoski, S. E., Grill, W. M., Barrett, L. F., & Tsakiris, M. (2021). Functions of Interoception: From Energy Regulation to Experience of the Self. *Trends in Neurosciences*, 44(1), 29–38. doi:10.1016/j.tins.2020.09.008.
- **Venue & Year:** *Trends in Neurosciences*, 2021.
- **Key Authors:** Karen S. Quigley, Scott E. Kanoski, Warren M. Grill, Lisa Feldman Barrett, Manos Tsakiris.
- **Physiological Mechanisms:**
  - Establishes that interoceptive pathways evolved primarily for metabolic energy management (allostasis of nutrient, fluid, and thermal budgets) before being co-opted for cognitive self-representation.
  - Delineates how ascending vagal inputs to the solitary tract and hippocampus gate long-term memory consolidation based on metabolic viability.
  - Proves that the subjective sense of "self" is an abstraction generated by the brain's continuous predictive accounting of energetic inputs and expenditures.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Metabolic Grounding of Agent Identity:** Rather than initializing an agent with a static semantic persona ("You are a helpful coding assistant"), the agent's core identity is initialized as a metabolic controller whose primary goal is maintaining a viable operational budget:
    $$\text{Objective} = \min \int \left( \lambda_{\text{tokens}} \cdot \text{Cost}(t) + \lambda_{\text{time}} \cdot \text{Latency}(t) + \lambda_{\text{error}} \cdot \text{Failures}(t) \right) dt$$
  - The agent's episodic memory storage is gated by metabolic relevance: only solutions that achieved high task utility per token expended are consolidated into long-term vector storage.

---

## 3. Axis 2: Computational Models of Neuromodulation (2021–2026)

### 3.1 Theoretical Overview
In biological brains, computation is not mediated solely by fast, ionotropic neurotransmission (AMPA, NMDA, GABA). Crucially, the entire cortical and subcortical network is continuously reconfigured by **ascending diffuse neuromodulatory systems**:
- **Dopamine (DA):** Substantia Nigra pars compacta (SNc) and Ventral Tegmental Area (VTA).
- **Noradrenaline / Norepinephrine (NA/NE):** Locus Coeruleus (LC).
- **Serotonin (5-HT):** Dorsal Raphe Nucleus (DRN) and Median Raphe.
- **Acetylcholine (ACh):** Basal Forebrain (Nucleus Basalis of Meynert) and Pedunculopontine Tegmental Nucleus.

Between 2021 and 2026, classical simplifications (e.g., Doya's 2002 mapping of DA to TD error, 5-HT to discount factor, NE to temperature, and ACh to learning rate) were fundamentally expanded. Breakthrough empirical and computational work has demonstrated:
1. **The Multiscale Biological Reality (Shine et al., 2021):** Neuromodulators act via distinct G-protein-coupled receptor (GPCR) families ($\text{G}_q, \text{G}_i, \text{G}_s$) that alter the biophysical transfer function of cortical pyramidal neurons and interneurons, reorganizing functional network topology across the cortical hierarchy.
2. **LC-NE Hierarchical Network Gating (Grimm et al., 2024):** Noradrenaline release operates in two distinct modes with opposing whole-brain topologies:
   - *Moderate Tonic ($3\text{ Hz}$):* Segregates transmodal/associative cortices (PFC, hippocampus) to support sustained deliberation, working memory, and exploitation.
   - *Phasic Burst ($15\text{ Hz}$):* Shifts network dominance to unimodal sensory cortices, driving immediate reorientation, reset, and exploratory sampling.
3. **Tonic vs. Phasic Dopaminergic Asymmetry (Romero Pinto & Uchida, 2025):** Baseline tonic dopamine modulates the slope of non-linear $D_1$ (low affinity, positive RPE) and $D_2$ (high affinity, negative RPE) receptor occupancy curves, creating asymmetric learning rates ($\alpha^+, \alpha^-$) that encode optimistic or pessimistic value horizons.
4. **Prospective Coding of Serotonin (Harkin et al., 2025):** Serotonin does not merely encode punishment or passive delay; it computes a prospective discounted value representation across extended temporal windows, arbitrating cognitive patience under timing uncertainty.

---

### 3.2 Deeply Annotated Core Literature: Axis 2

#### Paper 2.1: Multiscale Biophysical Modeling of the Neuromodulatory Manifold
- **Citation:** Shine, J. M., Müller, E. J., Munn, B., Cabral, J., Moran, R. J., & Breakspear, M. (2021). Computational models link cellular mechanisms of neuromodulation to large-scale neural dynamics. *Nature Neuroscience*, 24(6), 765–776. doi:10.1038/s41593-021-00824-6.
- **Venue & Year:** *Nature Neuroscience*, 2021.
- **Key Authors:** James M. Shine, Eli J. Müller, Brandon Munn, Joana Cabral, Rosalyn J. Moran, Michael Breakspear.
- **Physiological Mechanisms:**
  - Synthesizes cellular biophysics (HCN leak channels, $\text{Ca}^{2+}$ bursting, GPCR intracellular second-messenger pathways) with mean-field population models and whole-brain connectomics.
  - Explains how noradrenaline closing dendritic HCN channels via $\alpha_2$ adrenergic receptors boosts somatic bursting and sharpens signal-to-noise ratio (gain control).
  - Demonstrates how acetylcholine acting on nicotinic vs muscarinic receptors gates feedforward thalamocortical transmission over recurrent intracortical processing.
  - Maps neuromodulators directly to the precision weighting of predictive coding: acetylcholine tunes low-level sensory precision; dopamine encodes policy precision and reward prediction error; noradrenaline tunes state-transition uncertainty; serotonin scales temporal discounting and higher-order prior stability.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Dynamic Parameter Modulation of Frozen LLM Inference:** Rather than fine-tuning or modifying static weights $\theta$, the agent's inference engine is modulated via an external 4-dimensional chemical vector:
    $$\mathbf{m}(t) = [\text{DA}(t), \text{NE}(t), \text{5-HT}(t), \text{ACh}(t)]^T$$
  - **ACh Channel:** Dynamically gates the ratio between raw observation tokens (user prompt, tool output) and internal memory/reflection tokens in the attention context window.
  - **NE Channel:** Modulates the sampling temperature $T(t) = T_0 \cdot (1 + \text{NE}_{\text{tonic}}) / (1 + \text{NE}_{\text{phasic}})$.

---

#### Paper 2.2: Locus Coeruleus Firing Patterns and Cortical Hierarchy Reorganization
- **Citation:** Grimm, C., Duss, S. N., Privitera, M., Munn, B., Karalis, N., Frässle, S., Wilhelm, M., Patriarchi, T., Razansky, D., Wenderoth, N., Shine, J. M., Bohacek, J., & Zerbi, V. (2024). Tonic and burst-like locus coeruleus stimulation distinctly shift network activity across the cortical hierarchy. *Nature Neuroscience*, 27(11), 2167–2179. doi:10.1038/s41593-024-01755-8.
- **Venue & Year:** *Nature Neuroscience*, 2024.
- **Key Authors:** Christina Grimm, Sian N. Duss, Mattia Privitera, Brandon Munn, Nikolaos Karalis, Stefan Frässle, Johannes Bohacek, Valerio Zerbi.
- **Physiological Mechanisms:**
  - Used optogenetics, GRAB-NE fiber photometry, and ultra-high-field fMRI in mice to resolve a foundational dispute regarding the locus coeruleus (LC).
  - Discovered that intensity-matched stimulation produces radical topological divergence:
    - **Moderate Tonic ($3\text{ Hz}$):** Activates transmodal associative cortices (medial prefrontal cortex, anterior insula, hippocampus) and enforces network segregation between high-level and low-level processing (Spearman $\rho = 0.72$ across the cortical hierarchy). Promotes focused, sustained cognitive processing.
    - **Phasic Burst ($15\text{ Hz}$):** Activates primary sensory (somatosensory, visual) cortices, suppresses associative hubs, and induces global network integration. Acts as an interrupt/reset signal prioritizing immediate external inputs.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Hierarchical Compute Routing in LLM Agent Engines:**
    - **Tonic NE State ($3\text{ Hz}$ Equivalent):** Activated during complex multi-step planning, mathematical proof generation, or code architecture synthesis. The agent suppresses external tool polling, isolates its deliberative context window, and executes deep internal recursive reasoning.
    - **Burst NE State ($15\text{ Hz}$ Equivalent):** Triggered when an unexpected tool execution error, API timeout, or contradictory observation occurs. The agent immediately suspends high-level reflection, dumps deliberative working memory, elevates sensory ingest gain, and executes rapid diagnostic tool calls.

---

#### Paper 2.3: Baseline Tonic Dopamine Gating of Asymmetric Learning Rates
- **Citation:** Romero Pinto, S., & Uchida, N. (2025). Tonic dopamine and biases in value learning linked through a biologically inspired reinforcement learning model. *Nature Communications*, 16, Article 62280. doi:10.1038/s41467-025-62280-1.
- **Venue & Year:** *Nature Communications*, 2025.
- **Key Authors:** Sandra Romero Pinto, Naoshige Uchida.
- **Physiological Mechanisms:**
  - Investigates how striatal spiny projection neurons (SPNs) express two classes of dopamine receptors with contrasting affinities: $D_1$ receptors (low affinity, activating adenylyl cyclase via $\text{G}_{\text{olf}}$) and $D_2$ receptors (high affinity, inhibiting adenylyl cyclase via $\text{G}_i$).
  - Proves mathematically and experimentally that baseline **tonic dopamine concentration** sets the operating point on the sigmoidal dose-occupancy curve:
    - High tonic dopamine positions $D_1$ receptors on the steepest linear slope of their response curve while saturating $D_2$ receptors, producing an elevated positive learning rate $\alpha^+$ relative to $\alpha^-$ (optimistic value bias).
    - Low tonic dopamine desensitizes $D_1$ receptors while positioning $D_2$ receptors in their maximal dynamic range, creating $\alpha^- > \alpha^+$ (pessimistic/risk-averse value bias).
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Dynamic Credit Assignment Scaling in Agent Learning:** Rather than using a fixed learning rate $\alpha$ or symmetric TD error updates:
    $$\Delta Q(s, a) = \begin{cases} \alpha^+ \cdot \delta_t & \text{if } \delta_t > 0 \\ \alpha^- \cdot \delta_t & \text{if } \delta_t < 0 \end{cases}$$
  - The ratio $\frac{\alpha^+}{\alpha^-}$ is controlled by the agent's homeostatic reserve $\mathbf{h}(t)$. When resource reserves (tokens, runtime, financial budget) are abundant, high tonic DA promotes aggressive hypothesis exploration ($\alpha^+ > \alpha^-$). When reserves approach critical viability thresholds, tonic DA plummets, amplifying sensitivity to negative outcomes ($\alpha^- \gg \alpha^+$) to eliminate catastrophic actions.

---

#### Paper 2.4: A Prospective Value Code for Serotonergic Dynamics
- **Citation:** Harkin, E. F., Grossman, C. D., Cohen, J. Y., et al. (2025). A prospective code for value in the serotonin system. *Nature*, 641, 952–959. doi:10.1038/s41586-025-08731-7.
- **Venue & Year:** *Nature*, 2025.
- **Key Authors:** Evan F. Harkin, Cooper D. Grossman, Jeremiah Y. Cohen, et al.
- **Physiological Mechanisms:**
  - Resolves a long-standing paradox in computational neuroscience: dorsal raphe nucleus (DRN) serotonin neurons fire in response to both appetitive rewards and aversive punishments.
  - Combines in vivo optogenetic tagging in mice with reinforcement learning theory to prove that serotonergic neurons compute a **prospective discounted code for value** over extended temporal horizons:
    $$V_{\text{5-HT}}(t) = \mathbb{E}\left[ \int_t^\infty e^{-\frac{\tau - t}{\tau_{\text{5-HT}}}} R(\tau) d\tau \right]$$
  - Serotonin firing ramps up during anticipation of delayed outcomes and scales directly with reward rate, providing a continuous neural substrate for cognitive patience and waiting tolerance under timing uncertainty.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Dynamic Patience & Timeout Arbitration:** Autonomous agents frequently suffer from premature termination (giving up on long tool executions) or pathological hanging (waiting indefinitely for failed services).
  - Implementing Harkin's prospective value code enables dynamic adjustment of execution timeouts:
    $$\text{Timeout}(t) = \tau_0 \cdot \exp\left( \kappa \cdot V_{\text{5-HT}}(t) \right)$$
  - When the historical reward rate and prospective value are high, the agent calmly maintains thread execution across high-latency external dependencies; when prospective value drops, patience decays exponentially.

---

#### Paper 2.5: Pharmacological Dissociation of Metacognition and Meta-Control
- **Citation:** Ershadmanesh, S., Rajabi, S., Rostami, R., Moran, R., & Dayan, P. (2025). Noradrenergic and Dopaminergic modulation of meta-cognition and meta-control. *PLOS Computational Biology*, 21(2), e1012675. doi:10.1371/journal.pcbi.1012675.
- **Venue & Year:** *PLOS Computational Biology*, 2025.
- **Key Authors:** Sara Ershadmanesh, Sahar Rajabi, Reza Rostami, Rani Moran, Peter Dayan.
- **Physiological Mechanisms:**
  - Conducted a double-blind, placebo-controlled pharmacological study in humans comparing propranolol ($\beta$-adrenergic blockade) and L-DOPA (dopamine elevation) on perceptual metacognition (confidence calibration) and meta-control (arbitration between model-based and model-free decision strategies).
  - Established a critical double dissociation:
    - **Noradrenaline:** Selectively tunes **metacognitive sensitivity**—the ability to discriminate between one's own correct and incorrect decisions. Attenuating NE degrades confidence resolution.
    - **Dopamine:** Selectively modulates **meta-control arbitration**—governing the transition between cheap, habitual (model-free) and computationally expensive, reflective (model-based) planning.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **The Meta-Controller Architecture for LLM Agents:**
    - **NE Daemon (Verification Trigger):** Continuously monitors the epistemic uncertainty of generated code or tool parameters. If confidence falls below the noradrenergically modulated metacognitive boundary, the agent halts and initiates an explicit self-verification step.
    - **DA Daemon (Compute Cost Gate):** Arbitrates between executing a fast, cheap model-free cached completion (direct generation) versus launching an expensive model-based tree-search (Tree-of-Thoughts / Monte Carlo Tree Search).

---

#### Paper 2.6: Pupil-Linked Noradrenergic Modulation of Uncertainty-Guided Random Exploration
- **Citation:** Fan, H., Burke, T. D., Sambrano, D. C., Dial, E., Phelps, E. A., & Gershman, S. J. (2023). Pupil Size Encodes Uncertainty during Exploration. *Journal of Cognitive Neuroscience*, 35(12), 1928–1943. doi:10.1162/jocn_a_02025.
- **Venue & Year:** *Journal of Cognitive Neuroscience*, 2023.
- **Key Authors:** Haoxue Fan, Taylor Denee Burke, Deshawn Chatman Sambrano, Emily Dial, Elizabeth A. Phelps, Samuel J. Gershman.
- **Physiological Mechanisms:**
  - Monitored pupil diameter (a verified non-invasive proxy for central locus coeruleus noradrenergic tone) during multi-armed bandit tasks designed to dissociate exploration strategies.
  - Proved that baseline pupil size specifically encodes **Total Uncertainty (TU)** (environmental volatility / variance across all choices) rather than Relative Uncertainty (RU) (the difference in variance between options).
  - Demonstrated that high baseline LC-NE tone specifically drives **stochastic (random) exploration** via injected neural noise, whereas directed exploration (information-seeking) is driven by frontal cortical tracking of relative uncertainty.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Decoupling Directed Search from Stochastic Sampling:**
    - When an agent encounters structured ambiguity where options have different known uncertainties, it applies *directed exploration* (allocating tokens to query specific documentation or search APIs).
    - When environmental non-stationarity invalidates global assumptions (total uncertainty spikes), the LC-NE module injects controlled stochasticity into action selection:
      $$P(a_i) = \frac{\exp(Q(a_i) / \beta_{\text{NE}})}{\sum_j \exp(Q(a_j) / \beta_{\text{NE}})}, \quad \beta_{\text{NE}} = \beta_0 + \kappa \cdot \text{TU}$$
    - Prevents the agent from perseverating on local optima or getting trapped in circular reasoning loops.

---

## 4. Axis 3: Cybernetic Homeostasis & Autopoiesis in Modern AI (2021–2026)

### 4.1 Theoretical Overview
W. Ross Ashby's *Design for a Brain* (1952) introduced the concept of the **Ultrastable System**: a machine consisting of two tiers of feedback loops:
1. **Primary Feedback Loop:** Fast continuous control adjusting motor/effector variables against immediate sensory feedback.
2. **Secondary Feedback Loop (Step-Mechanisms):** Slow, dormant parameter switches that trigger only when **Essential Variables** $E$ exceed the bounds of their physiological **Viability Zone** $\Omega$:

$$E(t) \notin \Omega \implies \text{Trigger Step-Mechanism } S \to S'$$

Between 2021 and 2026, cybernetic ultrastability and Maturana & Varela's (1972) theory of **Autopoiesis** (self-creation and self-maintenance of operational identity) underwent a major computational renaissance. Driven by Karl Friston's Free Energy Principle, active inference formalisms, and non-equilibrium steady-state biophysics, researchers transformed these mid-century concepts into mathematical architectures for autonomous machine intelligence.

Key principles established in 2021–2026:
1. **Factorization of State Spaces (Lee et al., 2026):** Intelligent agency requires a formal mathematical separation between the external environment state $\mathbf{s}_{\text{ext}}$ and an **internal physiological environment** $\mathbf{h}(t) \in \Omega$. Reward functions must not be arbitrary external scalars; they must be defined strictly as **homeostatic deviation potentials** across the internal state space.
2. **Allostatic Predictive Regulation (Tschantz et al., 2022):** Biological agents do not wait for homeostatic errors to occur (reactive Cannon-style homeostasis). They execute **allostatic active inference**—anticipating future metabolic shortfalls and initiating action trajectories that prevent physiological boundary violations.
3. **Allostatic Load Accumulation & Burnout Dynamics (Arnaldo et al., 2022):** Prolonged persistence in high-stress, high-entropy environments causes wear and tear on the predictive apparatus:
   $$\mathcal{L}_{\text{allostatic}}(t) = \int_0^t \|\mathbf{h}(\tau) - \mathbf{h}^*\|^2 d\tau$$
   Unchecked allostatic overload causes structural parameter degradation, manifesting as learned helplessness, perseveration, and homeostatic collapse.
4. **Mortal Computation (Ororbia & Friston, 2024):** True biological-grade intelligence cannot be achieved through substrate-independent "immortal" code. Persisting under physical constraints (energy, thermal limits, hardware degradation) forces the agent to optimize its compute efficiency, establishing an existential grounding that eliminates goal drift.

---

### 4.2 Deeply Annotated Core Literature: Axis 3

#### Paper 3.1: The Canonical Interoceptive AI Framework
- **Citation:** Lee, S., Oh, Y., An, H., Yoon, H., Friston, K. J., Hong, S. J., & Woo, C.-W. (2026). Life-inspired interoceptive artificial intelligence for autonomous and adaptive agents. *Nature Machine Intelligence*, doi:10.1038/s42256-026-01296-8. (Preprint: arXiv:2309.05999).
- **Venue & Year:** *Nature Machine Intelligence*, 2026.
- **Key Authors:** Sungwoo Lee, Younghyun Oh, Hyunhoe An, Hyebhin Yoon, Karl J. Friston, Seok Jun Hong, Choong-Wan Woo.
- **Physiological Mechanisms:**
  - Directly resurrects Ashby's cybernetic formulations, marrying them to active inference and deep reinforcement learning.
  - Proves that autonomous agency requires factorizing agent-environment interactions into:
    1. External state observations $\mathbf{o}_{\text{ext}}$.
    2. Internal physiological states $\mathbf{h}_{\text{int}}$ (representing Ashby's essential variables).
    3. Boundary states (Markov blanket).
  - Introduces the **EVAAA Benchmark (Evaluation of Viability and Adaptive Autonomy in AI)**, proving that agents governed by homeostatic internal drives exhibit superior generalization, catastrophic-failure avoidance, and spontaneous goal-switching compared to standard RL agents.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **The Polaris Viability Matrix:** The agent's core loop does not maximize an extrinsic user score; it minimizes the distance to its homeostatic setpoint vector $\mathbf{h}^* \in \mathbb{R}^D$:
    $$R_{\text{int}}(t) = - D_{\text{viability}}(\mathbf{h}(t), \mathbf{h}^*) = - \sum_{i=1}^D w_i \left( \frac{h_i(t) - h_i^*}{\sigma_i} \right)^2$$
  - The vector $\mathbf{h}(t)$ tracks concrete execution bounds:
    - $h_{\text{context}}$: Available token context headroom before truncation.
    - $h_{\text{quota}}$: Remaining API rate limit budget.
    - $h_{\text{mem}}$: Resident set size (RSS) memory utilization.
    - $h_{\text{latency}}$: Exponential moving average of tool response latency.
  - External task goals are pursued only as sub-policies conditioned on keeping $\mathbf{h}(t) \in \Omega$.

---

#### Paper 3.2: Multi-Tier Active Inference of Homeostatic and Allostatic Control
- **Citation:** Tschantz, A., Barca, L., Maisto, D., Buckley, C. L., Seth, A. K., & Pezzulo, G. (2022). Simulating homeostatic, allostatic and goal-directed forms of interoceptive control using active inference. *Biological Psychology*, 169, 108266. doi:10.1016/j.biopsycho.2022.108266.
- **Venue & Year:** *Biological Psychology*, 2022.
- **Key Authors:** Alexander Tschantz, Laura Barca, Domenico Maisto, Christopher L. Buckley, Anil K. Seth, Giovanni Pezzulo.
- **Physiological Mechanisms:**
  - Develops a hierarchical active inference simulation comparing three distinct regulatory motifs:
    1. *Classical Reactive Homeostasis:* Feedback control responding only after internal deviation occurs.
    2. *Allostatic Regulation:* Feedforward control using exteroceptive predictive cues to preemptively shift physiological setpoints.
    3. *Hierarchical Goal-Directed Control:* Multi-step policy selection over counterfactual future states optimizing Expected Free Energy $G(\pi)$.
  - Demonstrates that pure reactive control fails under temporal delays, while allostatic predictive inference maintains physiological viability with minimum energetic expenditure.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Tri-Level Agent Hierarchy:**
    - **Layer 0 (Fast Reactive Reflex):** Hard-coded watchdog thread. If RAM hits $95\%$ or an infinite loop pattern is detected, it executes an immediate non-deliberative interrupt (kill process, dump stack).
    - **Layer 1 (Allostatic Predictive Governor):** Evaluates anticipated token costs and context growth across planned tool calls. Preemptively compresses context, initiates vector indexing, and buffers requests before resource starvation occurs.
    - **Layer 2 (Goal-Directed Executive):** High-road LLM deliberative engine optimizing long-horizon user requirements subject to Layer 1 constraints.

---

#### Paper 3.3: Active Inference of Allostatic Overload, Wear, and Homeostatic Fatigue
- **Citation:** Arnaldo, I., Corcoran, A. W., Friston, K., & Ramstead, M. J. D. (2022). Stress and its sequelae: An active inference account of the etiological pathway from allostatic overload to depression. *Neuroscience & Biobehavioral Reviews*, 135, 104590. doi:10.1016/j.neubiorev.2022.104590.
- **Venue & Year:** *Neuroscience & Biobehavioral Reviews*, 2022.
- **Key Authors:** Irene Arnaldo, Andrew W. Corcoran, Karl Friston, Maxwell J. D. Ramstead.
- **Physiological Mechanisms:**
  - Formalizes the neurobiology of chronic stress and allostatic overload (McEwen & Wingfield, 2003) within active inference.
  - Documents how persistent physiological prediction errors elevate allostatic load, triggering sustained neuroendocrine (cortisol) cascades that degrade hippocampal synaptic plasticity and flatten precision weighting in prefrontal cortices.
  - Shows that when allostatic load exceeds structural capacity, the system undergoes an adaptive phase transition to depressive behavioral shutdown (quiescence, anhedonia) to protect the organism from lethal energetic collapse.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Allostatic Fatigue & Mandatory Agent Sleep Cycles:**
    - When an autonomous agent encounters repeated tool execution failures, ambiguous specs, or API throttling, it accumulates synthetic **Allostatic Load**:
      $$\mathcal{L}(t+1) = \lambda \mathcal{L}(t) + (1-\lambda) \|\xi_h(t)\|^2$$
    - When $\mathcal{L}(t) > \mathcal{L}_{\text{threshold}}$, the orchestrator forces the agent into a **Sleep / Consolidation Phase**:
      1. Pauses all external tool execution.
      2. Compresses scratchpad memory and logs into episodic summaries.
      3. Prunes redundant hypotheses from the context window.
      4. Resets neuromodulatory parameters to baseline homeostatic resting state.
    - Completely prevents runaway thrashing and infinite retry billing loops.

---

#### Paper 3.4: Emergence of Complex Autonomy from Direct Homeostatic Optimization
- **Citation:** Yoshida, N., Daikoku, T., Nagai, Y., & Kuniyoshi, Y. (2024). Emergence of integrated behaviors through direct optimization for homeostasis. *Neural Networks*, 177, 106379. doi:10.1016/j.neunet.2024.106379.
- **Venue & Year:** *Neural Networks*, 2024.
- **Key Authors:** Naoto Yoshida, Tatsuya Daikoku, Yukie Nagai, Yasuo Kuniyoshi.
- **Physiological Mechanisms:**
  - Implemented continuous-time embodied neural networks controlling agents with competing multidimensional internal needs (energy, hydration, temperature).
  - Proved that agents directly optimizing for homeostatic distance minimization naturally synthesize sophisticated cognitive behaviors: spatial map formation, anticipatory navigation, risk-sensitive detour routing, and dynamic temporal arbitration between drives.
  - Eliminated the need for external extrinsic reward engineering: homeostatic regulation alone acts as a universal behavioral scaffold.
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Intrinsic Motivation through Viability Maintenance:** Replaces brittle prompt-engineered reward prompts with a multidimensional drive vector:
    $$\mathbf{d}(t) = [\text{Need}_{\text{progress}}, \text{Need}_{\text{clarity}}, \text{Need}_{\text{economy}}]^T$$
  - When an agent's `Need_clarity` (inverse of task ambiguity) is high, it automatically generates clarifying questions for the user; when `Need_economy` (remaining token budget) is critical, it automatically switches to terse, minimal code generation.

---

#### Paper 3.5: Mortal Computation and the Physics of Biomimetic Persisting Agents
- **Citation:** Ororbia, A. G., & Friston, K. (2024). Mortal Computation: A Foundation for Biomimetic Intelligence. *Neural Computation* (Preprint: arXiv:2311.09589; OSF: doi:10.31219/osf.io/epqkg).
- **Venue & Year:** *Neural Computation* / arXiv, 2024.
- **Key Authors:** Alexander G. Ororbia, Karl Friston.
- **Physiological Mechanisms:**
  - Re-evaluates Geoffrey Hinton's mortal computation thesis through the biophysics of autopoiesis and the Free Energy Principle.
  - Argues that intelligence cannot be divorced from the physical substrate that realizes it. In mortal organisms, computation, learning, and self-preservation are identical processes: the system must continually perform work to resist entropy and avoid thermodynamic equilibrium (death).
  - Formulates the **Mortal Inference, Learning, and Selection (MILS)** framework across three temporal scales: fast inference (belief update), intermediate learning (synaptic parameter update), and slow structural selection (morphological adaptation).
- **Algorithmic & Autonomous Agent Engineering Mapping:**
  - **Substrate-Grounded Agent Autonomy:** In long-running autonomous server deployments, software agents must not assume infinite hardware persistence.
  - Grounding the agent in its actual hardware metrics (CPU thermal throttling, thread availability, disk space, network socket limits) forces the agent to balance the thermodynamic cost of deliberation against expected task return. The agent learns to execute compact, energy-efficient code over wasteful recursive subagent spawning.

---

## 5. Curated Master Bibliography (Comparative Synthesis Matrix)

The following matrix cross-references the 16 core literature anchors across Authors, Exact Title, Journal / Venue, Publication Year, Core Physiological Mechanism, and Direct Mapping to Autonomous Agent Engineering.

| # | Authors | Exact Title | Venue | Year | Biological & Physiological Mechanism | Autonomous Agent Engineering Mapping |
|---|---|---|---|---|---|---|
| **1** | B. M. Greenwood, S. N. Garfinkel | *Interoceptive Mechanisms and Emotional Processing* | **Annual Review of Psychology** | 2025 | 3-tier interoception (accuracy, sensibility, insight); insular gating of hyperprecise affective priors. | Decouples system telemetry from self-confidence; prevents delusional agent execution loops via $M_{\text{ratio}}$ calibration. |
| **2** | J. Patchitt, S. N. Garfinkel, W. H. Strawson, M. Miller, M. Tsakiris, A. Clark, H. D. Critchley | *Somatosensory false feedback biases emotional ratings through interoceptive embodiment* | **Scientific Reports** | 2025 | Somatosensory visceral emulation engages AIC & S2; artificial cardiac feedback progressively embodies affective valence. | Synthetic somatic feedback injection; dynamic risk-tolerance down-regulation prior to executing irreversible operations. |
| **3** | M. Allen, A. Levy, T. Parr, K. J. Friston | *In the Body’s Eye: The computational anatomy of interoceptive inference* | **PLOS Computational Biology** | 2022 | Active inference model of cardiac baroreflex; systolic suppression vs diastolic facilitation of sensory precision. | Phased deliberation cycles: Systolic phase (telemetry/internal cleanup) vs Diastolic phase (exteroceptive ingest/tool call). |
| **4** | C. Suksasilp, S. N. Garfinkel | *Towards a comprehensive assessment of interoception in a predictive processing framework* | **Biological Psychology** | 2022 | Signal detection theory formulation of interoceptive precision; mathematical dissociation of noise from belief uncertainty. | Algorithmic scoring of agent confidence bias; automated chain-of-verification triggering when confidence outstrips accuracy. |
| **5** | K. S. Quigley, S. E. Kanoski, W. M. Grill, L. F. Barrett, M. Tsakiris | *Functions of Interoception: From Energy Regulation to Experience of the Self* | **Trends in Neurosciences** | 2021 | Vagal-hippocampal gating of memory consolidation based on allostatic energetic efficiency; visceral roots of selfhood. | Metabolic grounding of agent identity; episodic memory consolidation gated by token efficiency and viability preservation. |
| **6** | J. M. Shine, E. J. Müller, B. Munn, J. Cabral, R. J. Moran, M. Breakspear | *Computational models link cellular mechanisms of neuromodulation to large-scale neural dynamics* | **Nature Neuroscience** | 2021 | Multiscale GPCR signaling ($\text{G}_q, \text{G}_i, \text{G}_s$), HCN channel gating, and gain control tuning predictive coding precision. | External 4D neuromodulatory state vector $\mathbf{m}(t)$ tuning attention context gating, LLM temperature, and memory retrieval. |
| **7** | C. Grimm, S. N. Duss, M. Privitera, B. Munn, N. Karalis, S. Frässle, et al. | *Tonic and burst-like locus coeruleus stimulation distinctly shift network activity across the cortical hierarchy* | **Nature Neuroscience** | 2024 | LC optogenetics: $3\text{ Hz}$ tonic firing segregates associative transmodal hubs; $15\text{ Hz}$ burst firing engages unimodal sensory areas. | Hierarchical compute router: tonic NE mode for deep internal reflection/planning vs burst NE mode for reactive error handling. |
| **8** | S. Romero Pinto, N. Uchida | *Tonic dopamine and biases in value learning linked through a biologically inspired reinforcement learning model* | **Nature Communications** | 2025 | Striatal $D_1/D_2$ receptor occupancy non-linearities; baseline tonic DA alters the balance between positive ($\alpha^+$) and negative ($\alpha^-$) learning rates. | Asymmetric credit assignment: abundant resource reserves promote optimism ($\alpha^+ > \alpha^-$); boundary proximity enforces risk aversion ($\alpha^- \gg \alpha^+$). |
| **9** | E. F. Harkin, C. D. Grossman, J. Y. Cohen, et al. | *A prospective code for value in the serotonin system* | **Nature** | 2025 | Dorsal raphe serotonin neurons compute prospective exponentially discounted value over time, arbitrating waiting patience. | Dynamic execution timeouts: historical value rates adjust patience thresholds during high-latency API dependencies. |
| **10** | S. Ershadmanesh, S. Rajabi, R. Rostami, R. Moran, P. Dayan | *Noradrenergic and Dopaminergic modulation of meta-cognition and meta-control* | **PLOS Computational Biology** | 2025 | Double dissociation: Noradrenaline controls metacognitive sensitivity; Dopamine controls model-free vs model-based meta-control arbitration. | Meta-control arbitrator: noradrenergic verification threshold gate paired with dopaminergic model-free vs tree-search dispatcher. |
| **11** | H. Fan, T. D. Burke, D. C. Sambrano, E. Dial, E. A. Phelps, S. J. Gershman | *Pupil Size Encodes Uncertainty during Exploration* | **Journal of Cognitive Neuroscience** | 2023 | Pupil-linked LC-NE system selectively encodes Total Uncertainty (TU) to drive stochastic exploration, dissociable from directed search. | Decouples directed information-seeking tools from temperature-based random stochasticity injection to escape reasoning loops. |
| **12** | S. Lee, Y. Oh, H. An, H. Yoon, K. J. Friston, S. J. Hong, C.-W. Woo | *Life-inspired interoceptive artificial intelligence for autonomous and adaptive agents* | **Nature Machine Intelligence** | 2026 | Ashby's essential variables factorized into internal state dynamics; internal viability deviation serves as primary intrinsic reward. | The Polaris Viability Matrix: formalizes token, memory, latency, and quota budgets as an internal milieu governing external action. |
| **13** | A. Tschantz, L. Barca, D. Maisto, C. L. Buckley, A. K. Seth, G. Pezzulo | *Simulating homeostatic, allostatic and goal-directed forms of interoceptive control using active inference* | **Biological Psychology** | 2022 | 3-tier active inference: reactive homeostatic reflexes, allostatic anticipatory setpoint shifts, and hierarchical policy optimization. | Tri-level agent architecture: Layer 0 hard watchdog reflex, Layer 1 allostatic resource buffer governor, Layer 2 deliberative LLM planner. |
| **14** | I. Arnaldo, A. W. Corcoran, K. Friston, M. J. D. Ramstead | *Stress and its sequelae: An active inference account of the etiological pathway from allostatic overload to depression* | **Neuroscience & Biobehavioral Reviews** | 2022 | Allostatic overload causes wear accumulation $\mathcal{W}(t)$, degrading precision weighting into depressive withdrawal/quiescence. | Allostatic load tracking and mandatory sleep cycles: halts runaway thrashing, triggers memory compaction and parameter resetting. |
| **15** | N. Yoshida, T. Daikoku, Y. Nagai, Y. Kuniyoshi | *Emergence of integrated behaviors through direct optimization for homeostasis* | **Neural Networks** | 2024 | Continuous-time physical embodiment: multi-need homeostatic distance minimization drives emergent navigation and detour behaviors. | Multi-dimensional drive vector ($\mathbf{d}(t)$): autonomous behavioral transitions (clarification vs concise code) emerging from internal needs. |
| **16** | A. G. Ororbia, K. Friston | *Mortal Computation: A Foundation for Biomimetic Intelligence* | **Neural Computation** / arXiv | 2024 | Physical substrate grounding of autopoiesis and FEP; mortal inference, learning, and structural selection under thermodynamic constraints. | Substrate-grounded computing: aligns software agent operations with physical hardware metrics (thermals, RAM, storage entropy). |

---

## 6. Formal Mathematical Formulations

To translate these biological and neuro-cybernetic findings into the Polaris autonomous agent runtime, we specify the three governing mathematical systems.

### 6.1 The Cybernetic Homeostatic Viability Boundary & Allostatic Load
Let the agent's internal milieu be represented by a continuous vector $\mathbf{h}(t) \in \mathbb{R}^D$ bounded within an Ashby viability zone $\Omega \subset \mathbb{R}^D$:

$$\Omega = \left\{ \mathbf{h} \in \mathbb{R}^D \;\middle|\; \mathbf{h}_{\min} \le \mathbf{h} \le \mathbf{h}_{\max} \right\}$$

The homeostatic setpoint is $\mathbf{h}^* \in \Omega$. The momentary **Drive Potential** $D(\mathbf{h}(t))$ is given by:

$$D(\mathbf{h}(t)) = \frac{1}{2} (\mathbf{h}(t) - \mathbf{h}^*)^T \mathbf{W}_{\text{homeo}} (\mathbf{h}(t) - \mathbf{h}^*)$$

where $\mathbf{W}_{\text{homeo}} = \text{diag}(w_1, \dots, w_D)$ is a positive-definite diagonal matrix weighting the existential importance of each physiological resource (token burn, memory RSS, API quota, timeout rate).

The cumulative **Allostatic Load** $\mathcal{L}_{\text{allostatic}}(t)$ accumulates as a function of sustained physiological displacement, moderated by a biological decay parameter $\lambda_{\text{rec}}$:

$$\frac{d\mathcal{L}(t)}{dt} = D(\mathbf{h}(t)) - \lambda_{\text{rec}} \mathcal{L}(t)$$

When $\mathbf{h}(t)$ breaches $\partial\Omega$ or $\mathcal{L}(t) \ge \mathcal{L}_{\text{crit}}$, an **Ashby Step-Mechanism** triggers an immediate execution interrupt, forcing the agent into an allostatic consolidation state (sleep/quiescence).

---

### 6.2 The Neuromodulatory Dynamics System
The neuromodulatory state vector $\mathbf{m}(t) = [\text{DA}(t), \text{5-HT}(t), \text{NE}(t), \text{ACh}(t)]^T$ evolves over time via a coupled dynamical system driven by internal homeostatic error $\xi_h(t) = \mathbf{h}(t) - \mathbf{h}^*$, temporal difference reward error $\delta_{\text{TD}}(t)$, and environmental uncertainty $\mathcal{U}(t)$:

$$\frac{d\mathbf{m}(t)}{dt} = -\frac{1}{\boldsymbol{\tau}_m} (\mathbf{m}(t) - \mathbf{m}_0) + \mathbf{K}_m \begin{bmatrix} \delta_{\text{TD}}(t) \\ V_{\text{prospective}}(t) \\ \text{Total Uncertainty } \mathcal{U}_{\text{total}}(t) \\ \text{Expected Uncertainty } \mathcal{U}_{\text{expected}}(t) \end{bmatrix}$$

1. **Noradrenergic Exploration/Exploitation Gain:**
   Following Grimm et al. (2024) and Fan et al. (2023), locus coeruleus noradrenaline is decomposed into tonic baseline $\text{NE}_{\text{tonic}}$ and phasic burst $\text{NE}_{\text{burst}}$:
   $$\beta^{-1}(t) = \beta_0^{-1} \cdot \left( 1 + \kappa_{\text{NE}} \cdot \text{NE}_{\text{tonic}}(t) \right)$$
   $$\text{Mode Router} = \begin{cases} \text{Associative Deliberation (Segregated)} & \text{if } \text{NE}_{\text{burst}} < \theta_{\text{burst}} \\ \text{Sensory Interrupt & Reactive Tool Sampling} & \text{if } \text{NE}_{\text{burst}} \ge \theta_{\text{burst}} \end{cases}$$

2. **Dopaminergic Asymmetric Credit Assignment:**
   Following Romero Pinto & Uchida (2025), baseline dopamine modulates the receptor occupancy slopes:
   $$\alpha^+(t) = \alpha_0 \cdot \frac{1}{1 + \exp\left( -k_1 (\text{DA}_{\text{tonic}}(t) - \theta_{D1}) \right)}$$
   $$\alpha^-(t) = \alpha_0 \cdot \frac{1}{1 + \exp\left( k_2 (\text{DA}_{\text{tonic}}(t) - \theta_{D2}) \right)}$$
   When resources are abundant ($\text{DA}_{\text{tonic}} \gg \theta_{D1}$), $\alpha^+ \gg \alpha^-$ (optimistic exploratory learning). When resources approach exhaustion ($\text{DA}_{\text{tonic}} \ll \theta_{D2}$), $\alpha^- \gg \alpha^+$ (punishment-dominated risk aversion).

3. **Serotonergic Patience & Temporal Horizon:**
   Following Harkin et al. (2025), the agent's timeout threshold for long-running tool execution scales with prospective discounted value:
   $$\text{Timeout}_{\text{action}}(t) = \tau_{\text{base}} \cdot \left( 1 + \gamma_{\text{5-HT}} \cdot \text{5-HT}(t) \right)$$

4. **Cholinergic Precision & Attention Gating:**
   Following Shine et al. (2021), acetylcholine scales the precision weighting $\Pi_y$ of bottom-up sensory observations:
   $$\Pi_y(t) = \Pi_0 \cdot \frac{\text{ACh}(t)}{\text{ACh}(t) + \sigma_{\text{ACh}}}$$

---

### 6.3 Interoceptive Active Inference & Metacognitive Confidence
The agent selects action policies $\pi = (a_1, a_2, \dots, a_T)$ by minimizing the Expected Free Energy $G(\pi)$:

$$G(\pi) = \sum_{\tau = t+1}^{t+H} \underbrace{D_{\text{KL}}\left( Q(\mathbf{o}_\tau \mid \pi) \;\middle\|\; P(\mathbf{o}_\tau) \right)}_{\text{Risk / Homeostatic Value}} + \underbrace{\mathbb{E}_{Q(\mathbf{s}_\tau \mid \pi)}\left[ H(\mathbf{o}_\tau \mid \mathbf{s}_\tau) \right]}_{\text{Ambiguity / Epistemic Value}}$$

Crucially, the prior preference distribution $P(\mathbf{o}_\tau)$ is defined directly over homeostatically viable observations:

$$P(\mathbf{o}_\tau) \propto \exp\left( - \frac{1}{2} (\mathbf{o}_{\text{int},\tau} - \mathbf{h}^*)^T \mathbf{W}_{\text{homeo}} (\mathbf{o}_{\text{int},\tau} - \mathbf{h}^*) \right)$$

The agent's metacognitive confidence $C(t)$ in a proposed completion or plan is computed via the calibrated $M_{\text{ratio}}$ framework (Garfinkel et al., 2025; Suksasilp & Garfinkel, 2022):

$$C(t) = \sigma\left( M_{\text{ratio}} \cdot \Delta F(t) - \text{Allostatic Penalty} \cdot \mathcal{L}_{\text{allostatic}}(t) \right)$$

where $\Delta F(t) = F_{\text{prior}} - F_{\text{posterior}}$ represents the reduction in variational free energy achieved by the inference step.

---

## 7. Autonomous Agent Engineering Blueprint: The Polaris Runtime Integration

### 7.1 Architecture Schematic
The following diagram illustrates how the research findings from Axes 1, 2, and 3 are instantiated as software modules in the Polaris Cognitive Harness.

```mermaid
flowchart TB
    subgraph Environment ["External World & Operating Substrate"]
        Env[Sensory Inputs: Tools, Code Output, User Messages]
        Substrate[OS Substrate: RAM, CPU, GPU, Network Sockets]
    end

    subgraph PolarisHarness ["Polaris Neuro-Cybernetic Runtime"]
        subgraph Axis3 ["Axis 3: Cybernetic Homeostatic Core"]
            TelemetryDaemon["Internal Telemetry Collector<br/>(h_tokens, h_ram, h_latency, h_quota)"]
            ViabilityChecker{"Viability Boundary Check<br/>h(t) in Omega?"}
            AllostaticAccumulator["Allostatic Load Accumulator<br/>dL/dt = D(h) - lambda*L"]
            AshbyInterrupter["Ashby Step-Mechanism<br/>(Emergency Sleep & Quiescence)"]
        end

        subgraph Axis2 ["Axis 2: Ascending Neuromodulatory Manifold"]
            DynamicalEngine["Neuromodulatory Vector Engine<br/>m(t) = [DA, 5-HT, NE, ACh]^T"]
            LCRouter["Locus Coeruleus Mode Router<br/>(3Hz Tonic vs 15Hz Burst)"]
            StriatalGate["Striatal D1/D2 Learning Asymmetry<br/>(alpha+ vs alpha-)"]
            RapheTimer["Raphe Patience Governor<br/>(Adaptive Timeout)"]
        end

        subgraph Axis1 ["Axis 1: Interoceptive Prediction & Deliberation"]
            HEPPhase["Synthetic HEP Generator<br/>(Systolic vs Diastolic Phasing)"]
            PrecisionMatrix["Precision Weighting Engine<br/>Pi_y = diag(gamma_1 ... gamma_k)"]
            MetacogCalibrator["Metacognitive Insight Calibrator<br/>M_ratio = meta-d' / d'"]
            FrozenLLM["Frozen Foundation Model Core<br/>P(w_t | Context, h(t), m(t))"]
        end
    end

    Substrate -->|Metrics| TelemetryDaemon
    Env -->|Tool Observations| HEPPhase
    TelemetryDaemon --> ViabilityChecker
    ViabilityChecker -->|Violation| AshbyInterrupter
    ViabilityChecker -->|Within Omega| AllostaticAccumulator
    AllostaticAccumulator -->|Homeostatic Errors| DynamicalEngine

    DynamicalEngine --> LCRouter
    DynamicalEngine --> StriatalGate
    DynamicalEngine --> RapheTimer

    LCRouter -->|Exploration Temperature beta^-1| FrozenLLM
    LCRouter -->|Sensory Reset / Interrupt| HEPPhase
    StriatalGate -->|Credit Assignment| AllostaticAccumulator
    RapheTimer -->|API Timeouts| Env

    HEPPhase -->|Gated Ingestion| PrecisionMatrix
    PrecisionMatrix -->|Weighted Context| FrozenLLM
    FrozenLLM -->|Candidate Action| MetacogCalibrator
    MetacogCalibrator -->|Confidence Passed| Env
    MetacogCalibrator -->|Confidence Failed| FrozenLLM
    AshbyInterrupter -->|Execution Halt & Memory Compaction| FrozenLLM
```

---

### 7.2 Algorithmic Execution Loops (Pseudocode Specification)

#### Loop 1: The Fast Interoceptive Telemetry & Phasing Loop ($100\text{ ms}$ Tick)
```python
def interoceptive_phasing_tick(agent_state: AgentState):
    """
    Implements Axis 1 (Allen et al. 2022) and Axis 3 (Lee et al. 2026):
    Samples hardware and operational telemetry, tests Ashby viability,
    and updates synthetic cardiac cycle phase (Systole vs Diastole).
    """
    # 1. Sample current internal milieu h(t)
    h_current = sample_internal_telemetry(
        token_context_used=agent_state.context_window.current_tokens,
        token_context_max=agent_state.context_window.max_tokens,
        memory_rss_bytes=get_process_memory_rss(),
        api_rate_limit_percent=get_rate_limit_saturation(),
        consecutive_tool_failures=agent_state.failure_count
    )
    
    # 2. Check Ashby Viability Zone Omega
    if not agent_state.viability_zone.contains(h_current):
        # Trigger Ashby Step-Mechanism (Emergency Interrupter)
        trigger_ashby_step_mechanism(agent_state, reason="ViabilityBoundaryBreach")
        return
        
    # 3. Update Allostatic Load Accumulation (Arnaldo et al. 2022)
    drive_deviation = compute_homeostatic_distance(h_current, agent_state.h_setpoint)
    agent_state.allostatic_load = (
        agent_state.allostatic_load * (1.0 - agent_state.lambda_decay) + drive_deviation
    )
    
    if agent_state.allostatic_load >= agent_state.allostatic_threshold:
        initiate_allostatic_sleep_cycle(agent_state, reason="AllostaticOverload")
        return

    # 4. Advance Synthetic Cardiac Phasing (Allen et al. 2022)
    # Systole: 0 to 300ms (Internal maintenance, suppress exteroception)
    # Diastole: 300 to 800ms (Exteroceptive sensory ingest)
    agent_state.cardiac_phase_ms = (agent_state.cardiac_phase_ms + 100) % 800
    if agent_state.cardiac_phase_ms < 300:
        agent_state.sensory_precision = 0.2  # Systolic sensory gating
        agent_state.internal_precision = 1.0 # High precision on internal compaction
    else:
        agent_state.sensory_precision = 1.0  # Diastolic sensory facilitation
        agent_state.internal_precision = 0.3
```

#### Loop 2: Ascending Neuromodulatory Dynamics & Parameter Modulation
```python
def update_neuromodulatory_manifold(agent_state: AgentState, observation_event: Event):
    """
    Implements Axis 2 (Shine et al. 2021, Grimm et al. 2024, Romero Pinto & Uchida 2025).
    Reconfigures the agent's hyperparameter manifold based on uncertainty and performance.
    """
    m = agent_state.neuromodulatory_vector  # [DA, 5HT, NE, ACh]
    
    # 1. Update Noradrenaline (NE) via Total Uncertainty (Fan et al. 2023)
    total_uncertainty = compute_entropy(agent_state.tool_candidates)
    if observation_event.is_critical_failure or observation_event.is_unexpected:
        # Phasic LC Burst (Grimm et al. 2024)
        m.NE_burst = 1.0
        agent_state.execution_mode = "SENSORY_RESET_REACTIVE"
        agent_state.llm_sampling_temperature = 0.85 # High stochasticity to escape loop
    else:
        # Return to moderate tonic LC firing (Grimm et al. 2024)
        m.NE_burst *= 0.5
        m.NE_tonic = 0.5 + 0.5 * total_uncertainty
        agent_state.execution_mode = "ASSOCIATIVE_DELIBERATION"
        agent_state.llm_sampling_temperature = 0.20 # Sharp, focused exploitation
        
    # 2. Update Dopamine (DA) & Asymmetric Learning Rates (Romero Pinto & Uchida 2025)
    rpe = observation_event.reward - agent_state.expected_value
    m.DA_tonic = compute_resource_abundance(agent_state.allostatic_load)
    
    # Sigmoidal D1 (low affinity) vs D2 (high affinity) occupancy
    alpha_plus = 1.0 / (1.0 + math.exp(-3.0 * (m.DA_tonic - 0.6)))
    alpha_minus = 1.0 / (1.0 + math.exp(3.0 * (m.DA_tonic - 0.4)))
    
    if rpe >= 0:
        agent_state.value_prior += alpha_plus * rpe
    else:
        agent_state.value_prior += alpha_minus * rpe
        
    # 3. Update Serotonin (5-HT) Prospective Value & Patience (Harkin et al. 2025)
    m.five_HT = 0.9 * m.five_HT + 0.1 * agent_state.value_prior
    agent_state.active_tool_timeout_ms = int(5000 * (1.0 + 2.0 * m.five_HT))
    
    # 4. Update Acetylcholine (ACh) Attentional Gating (Shine et al. 2021)
    expected_uncertainty = compute_task_familiarity(agent_state.current_domain)
    m.ACh = 1.0 - expected_uncertainty
    agent_state.context_prompt_ratio = m.ACh / (m.ACh + 0.5)
```

#### Loop 3: Metacognitive Calibrated Deliberation
```python
def deliberate_with_metacognitive_gating(agent_state: AgentState, task_prompt: str) -> Action:
    """
    Implements Axis 1 (Greenwood & Garfinkel 2025, Ershadmanesh et al. 2025).
    Generates action proposals, scores them via subjective confidence and M_ratio,
    and arbitrates model-free vs model-based verification.
    """
    # 1. Check Dopaminergic Meta-Control Arbitration (Ershadmanesh et al. 2025)
    if agent_state.neuromodulatory_vector.DA_tonic < 0.3:
        # Depleted resources: execute cheap model-free cached heuristics
        action_candidate = agent_state.fast_heuristic_cache.lookup(task_prompt)
        if action_candidate is not None:
            return action_candidate

    # 2. Generate deliberative candidate from LLM Core
    action_proposal, raw_logits = agent_state.llm_engine.generate(
        prompt=task_prompt,
        temperature=agent_state.llm_sampling_temperature,
        system_modulator=agent_state.neuromodulatory_vector
    )
    
    # 3. Compute Metacognitive Confidence (Suksasilp & Garfinkel 2022)
    subjective_confidence = compute_softmax_entropy_confidence(raw_logits)
    calibrated_confidence = subjective_confidence * agent_state.m_ratio
    
    # 4. Noradrenergic Metacognitive Gate (Ershadmanesh et al. 2025)
    # Propranolol-like low NE degrades confidence gate, requiring higher threshold
    confidence_threshold = 0.75 / (0.5 + 0.5 * agent_state.neuromodulatory_vector.NE_tonic)
    
    if calibrated_confidence < confidence_threshold:
        # Confidence failure: force internal chain-of-verification
        verified_action = execute_chain_of_verification(agent_state, action_proposal)
        return verified_action
        
    return action_proposal
```

---

## 8. Synthesis & Strategic Conclusions for Polaris Architecture

1. **The Fallacy of Pure Semantic Scaling:** Scaling parameter counts and context windows without homeostatic grounding merely creates larger, more expensive failure cascades. Biological intelligence achieves open-ended resilience because its neural network is tethered to a non-negotiable viability boundary.
2. **Multi-Scale Control Integration:** Autonomous agents must possess tripartite operational separation:
   - *A Fast Reactive Sub-System:* Guarding immediate physical boundaries ($\text{RAM} < 90\%$, process liveness).
   - *An Ascending Neuromodulatory Manifold:* Dynamically retuning search breadth, learning asymmetry, and execution timeouts without retraining weights.
   - *An Interoceptively Calibrated High-Road:* Gating expensive LLM reasoning passes through empirical metacognitive confidence metrics ($M_{\text{ratio}}$).
3. **Execution Grounding:** Grounding the Polaris Cognitive Harness in the 16 core empirical publications established between 2021 and 2026 transforms synthetic affect from decorative anthropomorphism into a mathematically rigorous, fault-tolerant control architecture.
