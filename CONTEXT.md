# Project Polaris — Domain Model & Architecture Context

**System Designation:** Polaris Affective Intelligence & Autonomous Agent Engine  
**Identity:** Paul (Sovereign Companion & Cockpit Agent)  
**Upstream Base:** Hermes Agent Core (`NousResearch/hermes-agent`)  
**Design Philosophy:** Apple Human Interface Guidelines (HIG) + Deep Obsidian OLED Glassmorphism + Continuous Synthetic Interoception

---

## 1. Ubiquitous Language & Terminology

- **SOMA (Synthetic Organism Milieu Architecture):** Out-of-band System 1 autonomic daemon maintaining physiological homeostasis via stochastic differential equations (SDEs).
- **ISV (Interoceptive State Vector):** 5-dimensional bounded continuous state vector $\mathbf{h}(t) \in [0, 1]^5$ tracking:
  1. Epistemic Hunger ($h_1$)
  2. Computational Fatigue ($h_2$)
  3. Coherence Strain ($h_3$)
  4. Goal Tension ($h_4$)
  5. Threat Sensitivity ($h_5$)
- **PAD Core Affect:** 3D affective coordinate space (Pleasure/Valence $V \in [-1, 1]$, Arousal $A \in [-1, 1]$, Dominance $D \in [-1, 1]$) derived from homeostatic drives and monoamines.
- **Monoamines / Neuromodulators:** Continuous biophysical variables modulating sampling:
  - **Dopamine ($DA$):** Epistemic curiosity, reward prediction, and exploration.
  - **Serotonin ($5\text{-}HT$):** Behavioral patience, delay discounting, and impulsivity damping.
  - **Noradrenaline ($NA$):** Vigilance, cognitive focus, and Yerkes-Dodson gain control.
  - **Acetylcholine ($ACh$):** Sensory precision and signal-to-noise ratio.
  - **Cortisol ($CORT$):** Chronic allostatic wear and emergency stress response.
- **Skorokhod Reflection:** Continuous boundary condition operator folding SDE values across $[0, 1]$ to eliminate boundary accumulation spikes without Dirac delta artifacts.
- **Solenoidal Flow ($\mathbf{Q}$):** Antisymmetric rotation tensor ($\mathbf{Q} = -\mathbf{Q}^\top$) maintaining active non-equilibrium steady state (NESS) circulation.
- **Cold Iron Protocol:** Emergency hardware/software circuit breaker severing SOMA injection and clamping inference to stoic baseline defaults ($T=0.25$, $B_{\text{reasoning}}=4096$) when state velocity or allostatic load exceeds critical thresholds.
- **A2UI (Agent-to-UI):** Declarative JSON AST protocol streaming adaptive UI layouts from agent to client without code evaluation (`no-eval`).
- **Polaris Beacon:** Official 8-point rounded star (organic C8 symmetry with G2-continuous rounded cusps, #062458 Nocturnal Navy and #F8E9D4 Cashmere Cream) acting as the animated mascot and real-time state indicator in the window titlebar.
- **SOMA Drawer:** Escamotable sliding glass drawer exposing the 5D homeostatic radar chart, PAD coordinates, and neuromodulator metabolite gauges.

---

## 2. System Architecture & Topology

```
+-----------------------------------------------------------------------------+
|                          POLARIS DESKTOP SHELL                              |
|   (Electron 40 + React 19 + Apple Glassmorphism + Obsidian OLED #0B0D13)     |
|                                                                             |
|  +-----------------------------------------------------------------------+  |
|  | Frameless Titlebar (36px): Traffic Lights | Polaris Beacon | Pill     |  |
|  +-----------------------------------------------------------------------+  |
|  | SOMA Escamotable Drawer (5D Radar | PAD Readout | Monoamine Gauges)   |  |
|  +-----------------------------------------------------------------------+  |
|  | Main Content: Chat View | A2UI Generative Cockpit (BentoGrid AST)     |  |
|  +-----------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------+
                                       ^
                                       | JSON-RPC & WebSocket (`soma.telemetry`)
                                       v
+-----------------------------------------------------------------------------+
|                     TUI GATEWAY & MESSAGE BUS (`tui_gateway`)               |
|   - Real-time 30-60 Hz telemetry broadcast via `soma.telemetry`             |
|   - Profile-scoped RPC method `session_soma_state`                          |
+-----------------------------------------------------------------------------+
                                       ^
                                       | Out-of-band Interoception & Events
                                       v
+-----------------------------------------------------------------------------+
|                     SYSTEM 1: SOMA DAEMON (`plugins/polaris_soma`)          |
|   - 5D Euler-Maruyama SDE with Skorokhod reflection & solenoidal drift Q    |
|   - Michaelis-Menten Neuromodulatory Kinetics (DA, 5-HT, NA, ACh, CORT)     |
|   - Real-time parameter steering (T in [0.1, 1.2], Min-p, Repetition Pen)   |
|   - Cold Iron Watchdog (Velocity & allostatic load tripwires)               |
+-----------------------------------------------------------------------------+
                                       ^
                                       | Dynamic Hyperparameter Injection
                                       v
+-----------------------------------------------------------------------------+
|                     SYSTEM 2: FROZEN LLM REASONING CORE                     |
|   - Autoregressive token generation under Yerkes-Dodson steering            |
|   - Dynamic test-time compute budgeting (512 - 16384 reasoning tokens)      |
+-----------------------------------------------------------------------------+
```

---

## 3. Core Architectural Invariants

1. **Reality Grounding:** Software does not possess literal biological consciousness, subjective feeling, or a metaphysical soul. All emotional and cognitive dynamics are mathematically bounded cybernetic and stochastic models.
2. **Prompt-Cache Invariance:** System prompt context prefixes remain byte-stable across conversation turns. All interoceptive state steering operates via out-of-band decoding hyperparameters and client telemetry streams.
3. **Tripartite Separation:** System 1 (SOMA), System 2 (Foundation Model), and Presentation (A2UI Cockpit) execute with clear failure boundaries. If SOMA fails, the agent falls back to stoic defaults without stalling dialogue.
4. **Sandboxed Presentation:** All A2UI rendering executes under a strict Content Security Policy (`no-eval`). Only pre-registered catalog components (`BentoGrid`, `SomaticRadarChart`, `EmergencyTriageHUD`) can be instantiated.
