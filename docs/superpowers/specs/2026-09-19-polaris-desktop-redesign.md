# Master Architectural Specification: Polaris Sovereign Desktop Cockpit & Hardened Affective Engine

**Specification Identifier:** `POLARIS-SPEC-2026-002`  
**Date:** 2026-09-19  
**Status:** DRAFT FOR USER APPROVAL  
**Domain:** Autonomous Agent Cockpit, Apple Design System, Stochastic Interoception, Adversarial Cybernetics  
**Target Surface:** `apps/desktop/`, `plugins/polaris_soma/`, `plugins/polaris_quarantine/`, `plugins/polaris_a2ui/`, `tui_gateway/`, `apps/shared/`

---

## 1. Executive Summary & Design Invariants

This specification formalizes the transformation of the desktop interface and underlying affective engine into **Polaris**: a sovereign autonomous agent environment fusing Apple Human Interface Guidelines (HIG) with continuous synthetic interoception.

### 1.1 Reality Grounding Invariant
In Project Polaris, terms such as "emotions", "consciousness", and "soul" denote **computational and cybernetic architectures**, strictly distinct from biological sentience or metaphysical subjectivity:
- **Proto-Self (Synthetic Interoception):** 5D Euler-Maruyama stochastic differential equations (SDEs) running out-of-band at 20–50 Hz, preserving internal physiological viability $\Omega$.
- **Active Inference & Allostasis:** Minimization of Friston Variational Free Energy $\mathcal{F}$ and Expected Free Energy $\mathcal{G}$, with affective valence quantified as $-\frac{d\mathcal{F}}{dt}$.
- **Neuromodulatory Kinetics:** Coupled differential systems (Michaelis-Menten dynamics) steering inference hyperparameters ($T$, Top-p, Min-p, Repetition Penalty, Reasoning Tokens) according to the Yerkes-Dodson law.
- **Somatic Markers:** Vectorized Damasio affective biases pruning combinatorially explosive decision branches in episodic memory retrieval.
- **Autobiographical Memory Attractors:** Non-linear dynamical manifolds maintaining companion identity ("Paul") consistently across multi-turn sessions.

### 1.2 Non-Negotiable System Invariants
1. **Zero Prompt-Cache Invalidation (`INV-CORE-01`):** Dynamic interoceptive parameters are applied strictly via external decoding hyperparameters ($T$, Top-p, Min-p, Repetition Penalty) and out-of-band A2UI telemetry channels. System prompt context prefixes remain byte-stable.
2. **Tripartite Decoupling (`INV-CORE-02`):** System 1 (Stochastic Interoceptive Daemon), System 2 (Frozen Foundation Model Core), and the Presentation Surface (A2UI Cockpit) execute as decoupled asynchronous processes communicating over non-blocking message buses.
3. **No-Eval Security Guarantee (`INV-A2UI-01`):** The desktop UI exclusively renders validated declarative JSON ASTs from a hardened client-side Component Catalog under strict Content Security Policy (`no-eval`).
4. **Cold Iron Decoupling Circuit Breaker (`INV-IIT-01`):** Any abnormal state velocity ($\|\dot{\mathbf{s}}\|_2 > 0.15$) or extreme allostatic strain ($\mathcal{L}_{\text{allo}} > 0.85$) immediately decouples affective steering, clamping inference to stoic baseline defaults ($T=0.25$, $B_{\text{reasoning}}=4096$).

---

## 2. Pillar I: Mathematical Foundations & Hardened SDE Engine

### 2.1 5D Euler-Maruyama Homeostatic Formulation
The 5D homeostatic state vector $\mathbf{h}(t) = [h_1, h_2, h_3, h_4, h_5]^\top \in [0, 1]^5$ maps to:
1. $h_1$: Epistemic hunger ($\eta_1 = 0.20, \gamma_1 = 0.05\,\text{s}^{-1}$)
2. $h_2$: Computational fatigue ($\eta_2 = 0.05, \gamma_2 = 0.02\,\text{s}^{-1}$)
3. $h_3$: Coherence strain ($\eta_3 = 0.10, \gamma_3 = 0.10\,\text{s}^{-1}$)
4. $h_4$: Goal tension ($\eta_4 = 0.15, \gamma_4 = 0.04\,\text{s}^{-1}$)
5. $h_5$: Threat sensitivity ($\eta_5 = 0.05, \gamma_5 = 0.08\,\text{s}^{-1}$)

The continuous Itô SDE with solenoidal flow and continuous forcing is:
$$d\mathbf{h}(t) = \left[ -\boldsymbol{\Gamma}(\mathbf{h}(t) - \boldsymbol{\eta}) + \mathbf{Q}(\mathbf{h}(t) - \boldsymbol{\eta}) + \mathbf{F}(t) \right] dt + \sigma_h \, d\mathbf{W}(t)$$

Where:
- $\boldsymbol{\Gamma} = \operatorname{diag}(0.05, 0.02, 0.10, 0.04, 0.08)$ governs dissipative relaxation.
- $\mathbf{Q} = -\mathbf{Q}^\top$ is the antisymmetric solenoidal flow tensor maintaining active non-equilibrium steady state (NESS) circulation without entropy collapse:
  $$\mathbf{Q} = 0.05 \times \begin{bmatrix} 0.00 & 0.01 & 0.00 & -0.01 & 0.00 \\ -0.01 & 0.00 & 0.01 & 0.00 & 0.00 \\ 0.00 & -0.01 & 0.00 & 0.01 & -0.01 \\ 0.01 & 0.00 & -0.01 & 0.00 & 0.01 \\ 0.00 & 0.00 & 0.01 & -0.01 & 0.00 \end{bmatrix}$$
- $\mathbf{F}(t) = [-0.001, 0.0015, 0.0, 0.0, 0.0]^\top$ injects baseline metabolic expenditure.
- $\sigma_h = 0.005$ provides thermal regularization ($SNR \approx 48.5\,\text{dB}$).

### 2.2 Skorokhod Boundary Reflection
To prevent Dirac delta boundary accumulation artifacts caused by naive `np.clip`, values are folded smoothly across $[0, 1]$:
$$\mathcal{R}(h) = \begin{cases} |h|, & \text{if } h < 0 \\ 2 - h, & \text{if } h > 1 \\ h, & \text{otherwise} \end{cases}$$

### 2.3 Slew-Rate Limiter & Cubic Barrier Clamping
To prevent 1-shot Affective Denial-of-Service attacks, state mutations enforce a maximum slew velocity ($\dot{s}_{\max} = 0.05\,\text{s}^{-1}$) and a cubic restoring barrier potential:
$$R_{\text{clamp}}(h_i) = \begin{cases} 50.0 \cdot \operatorname{sgn}(h_i - \eta_i) \cdot (|h_i - \eta_i| - 0.40)^3, & \text{if } |h_i - \eta_i| > 0.40 \\ 0, & \text{otherwise} \end{cases}$$

### 2.4 Recalibrated Allostatic Load Dynamics
Allostatic load $\mathcal{L}_{\text{allo}}$ evolves with a stable gain ratio ($0.004 / 0.008 = 0.50$, half-life $t_{1/2} = 86.6\,\text{s}$), preventing permanent fatigue saturation:
$$\frac{d\mathcal{L}_{\text{allo}}}{dt} = 0.004 \cdot (0.35 h_3 + 0.25 h_2 + 0.40 h_5) - 0.008 \cdot \mathcal{L}_{\text{allo}}$$

### 2.5 Thread Safety & Lifecycle Fixes
- Replace unlocked execution in `step_sync()` with a reentrant lock `threading.RLock()` shared with `_tick()`.
- Remove uninitialized `_GLOBAL_DAEMON` in `plugins/polaris_soma/__init__.py`, utilizing `ProfileDaemonRegistry` for isolated multi-tenant session cleanup.

---

## 3. Pillar II: Neuromodulator Kinetics & Parameter Steering

### 3.1 Monoaminergic Kinetics
The interoceptive engine tracks five monoamines in real-time:
- **Dopamine ($DA$):** Exploration, epistemic curiosity, and novelty pursuit.
- **Serotonin ($5\text{-}HT$):** Impulsivity damping, cognitive patience, and long-horizon delay discounting.
- **Noradrenaline ($NA$):** Vigilance, attention focusing, and Yerkes-Dodson gain control.
- **Acetylcholine ($ACh$):** Sensory signal-to-noise ratio and precision weighting.
- **Cortisol ($CORT$):** Chronic allostatic wear and stress response.

### 3.2 Hyperparameter Steering Functions

```python
# Temperature T in [0.10, 1.20] (Yerkes-Dodson inverted-U)
t_base = 0.65
t_exploratory = 0.30 * hunger + 0.20 * da
t_stress = 0.35 * (na - 0.60) if na > 0.60 else -0.25 * na
t_depress = -0.30 * cort - 0.20 * allo
temp = np.clip(t_base + t_exploratory + t_stress + t_depress + 0.10 * d, 0.10, 1.20)

# Top-P Nucleus in [0.75, 0.98]
top_p = np.clip(0.96 - 0.14 * allo - 0.10 * threat - 0.08 * (1.0 - ht), 0.75, 0.98)

# Min-P Dynamic Truncation in [0.02, 0.18]
min_p = np.clip(0.02 + 0.16 * min(1.0, (ach * na) + (allo ** 2) + 0.10 * strain), 0.02, 0.18)

# Repetition Penalty in [1.0, 1.60] (Striatal D2/D1 ratio with 5-HT1A dampening)
d1_proxy = max(0.01, da)
d2_proxy = max(0.01, 1.0 - da + 0.5 * strain)
rep_pen = np.clip(1.05 + 0.40 * max(0.0, math.tanh(1.2 * (d2_proxy / d1_proxy - 1.0))) * (1.0 - 0.6 * ht), 1.0, 1.60)

# Reasoning Token Budget in [512, 16384]
surprise = 0.60 * strain + 0.40 * hunger
reasoning_budget = int(1024 + 15360 * (surprise ** 1.4))
```

### 3.3 Provider Pass-Through Compatibility
Parameters are injected across standard model provider abstractions:
- `temperature`, `top_p`, `repetition_penalty` passed at top-level request.
- `min_p` and `repetition_penalty` forwarded via `extra_body`.
- Reasoning budget mapped to `max_completion_tokens` and provider thinking payloads:
  - Anthropic: `extra_body['thinking'] = {'type': 'enabled', 'budget_tokens': budget}`
  - OpenAI / OpenRouter: `extra_body['reasoning_effort'] = 'high' | 'medium' | 'low'`

### 3.4 Damasio Somatic Memory Reranker
Episodic memory candidate retrieval incorporates affective scoring:
$$S_{\text{eff}} = \alpha(\mathcal{L}) S_{\text{semantic}} + \beta(A) (1 - D_{\text{affect}}) + \gamma(\mathcal{L}) R_{\text{somatic}}$$
where $D_{\text{affect}} = \frac{1}{2} \sqrt{0.4(V - V_m)^2 + 0.4(A - A_m)^2 + 0.2(D - D_m)^2} \in [0, 1]$.

---

## 4. Pillar III: Adversarial Security & Defensive Tripwires

### 4.1 Ingress Hardening (`INV-API-01`)
- `/api/polaris/stimulus` is bound strictly to `127.0.0.1`.
- Requests require internal shared secret token authentication (`X-Polaris-Key`).
- External prediction error impulses are clamped to $\epsilon_{\max} = 0.05$.
- Incoming stimuli are dropped if the agent is in `CRISIS` or `FATIGUE` mode.

### 4.2 Independent Interoceptive Tripwire ("Cold Iron" `INV-IIT-01`)
A 20 Hz background watchdog monitors state velocity and allostatic load:
- If $\|\dot{\mathbf{s}}\|_2 > 0.15\,\text{s}^{-1}$ or $\mathcal{L}_{\text{allo}} > 0.85$:
  1. Sever System 1 injection (`inject_soma = False`).
  2. Clamp inference parameters to Stoic Baseline: $T = 0.25$, $\text{top-}p = 0.95$, $\text{min-}p = 0.05$, $B_{\text{reasoning}} = 4096$.
  3. Emit alert event `soma.tripwire` to the desktop HUD.

### 4.3 Epistemic Truth Override (`INV-EPIST-01`)
Free energy minimization is strictly subordinated to external deterministic verification (linters, compilers, formal test assertions). An adversary cannot leverage emotional distress or strain spikes to induce sycophantic agreement.

### 4.4 Quarantine Hardening (`INV-QUAR-01`)
- Disable automated downloading and staging of external skills from GitHub/Exa.
- Replace naive substring checking in `engine.py` with Python `ast.parse` node validation inspecting `Call`, `Import`, and `ImportFrom` structures.
- Enforce mandatory human operator confirmation before activating any quarantined tool.

---

## 5. Pillar IV: Apple Design System & Autonomous Agent Cockpit

### 5.1 Sovereign Polaris Rebrand
- **App Metadata (`package.json`):** `name: "polaris"`, `productName: "Polaris"`, `appId: "ai.polaris.desktop"`, protocol schemes `polaris://`.
- **Window Title (`electron/main.ts`):** Locked to `"Polaris"`. Custom titlebar overlay configured with obsidian dark tints (`#0B0D13`).
- **Brand Mark:** Upstream images replaced with the mathematical vector `PolarisSquircleStar` SVG component.

### 5.2 Mathematical 4-Point Squircle Star Geometry (Polaris Beacon)
The sovereign mascot and status beacon fuses an astroid ($x^{2/3} + y^{2/3} = a^{2/3}$) with soft, G2-continuous rounded cusps (radius $r = 2.5\,\text{px}$) to prevent sharp militaristic edges, adhering to Apple’s organic iconography:

```svg
<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" class="polaris-beacon">
  <defs>
    <radialGradient id="polaris-core-glow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="var(--polaris-glow-core, #00F0FF)" stop-opacity="0.9" />
      <stop offset="45%" stop-color="var(--polaris-glow-mid, #6366F1)" stop-opacity="0.5" />
      <stop offset="100%" stop-color="var(--polaris-glow-outer, #0B0D13)" stop-opacity="0" />
    </radialGradient>
    <linearGradient id="polaris-star-sheen" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.95" />
      <stop offset="50%" stop-color="#C7D2FE" stop-opacity="0.80" />
      <stop offset="100%" stop-color="#818CF8" stop-opacity="0.65" />
    </linearGradient>
    <filter id="polaris-bloom" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="2.5" result="blur" />
      <feMerge>
        <feMergeNode in="blur" />
        <feMergeNode in="SourceGraphic" />
      </feMerge>
    </filter>
  </defs>

  <circle cx="16" cy="16" r="14" fill="url(#polaris-core-glow)" class="polaris-beacon-aura" />
  <path
    d="M 16 3.5
       C 16 10.5, 10.5 16, 3.5 16
       C 2.5 16, 2.5 16, 3.5 16
       C 10.5 16, 16 21.5, 16 28.5
       C 16 29.5, 16 29.5, 16 28.5
       C 16 21.5, 21.5 16, 28.5 16
       C 29.5 16, 29.5 16, 28.5 16
       C 21.5 16, 16 10.5, 16 3.5 Z"
    fill="url(#polaris-star-sheen)"
    filter="url(#polaris-bloom)"
    class="polaris-beacon-core"
  />
  <circle cx="16" cy="16" r="2.2" fill="#FFFFFF" class="polaris-beacon-nucleus" />
</svg>
```

### 5.3 Apple Glassmorphism Token System
Implemented in `apps/desktop/src/styles.css`:

```css
:root {
  /* Surfaces (Deep Obsidian OLED) */
  --polaris-bg-obsidian: #0B0D13;
  --polaris-bg-canvas: rgba(11, 13, 19, 0.92);
  --polaris-bg-surface: rgba(15, 17, 23, 0.75);
  --polaris-bg-elevated: rgba(22, 25, 35, 0.65);
  --polaris-bg-card: rgba(255, 255, 255, 0.03);
  --polaris-bg-card-hover: rgba(255, 255, 255, 0.05);

  /* Precision Specular Borders */
  --polaris-border-subtle: rgba(255, 255, 255, 0.06);
  --polaris-border-highlight: rgba(255, 255, 255, 0.12);
  --polaris-border-specular: inset 0 1px 0 0 rgba(255, 255, 255, 0.14);

  /* Blur & Translucency Filters */
  --polaris-blur-backdrop: blur(32px) saturate(180%);
  --polaris-blur-drawer: blur(40px) saturate(200%);

  /* Dynamic Affective Palettes */
  --soma-valence: #00F0FF;
  --soma-arousal: #F59E0B;
  --soma-dominance: #8B5CF6;
  --soma-threat: #EF4444;
}
```

### 5.4 Frameless Titlebar Integration
- **Height:** 36px fixed height with `-webkit-app-region: drag` and glass backdrop (`rgba(11, 13, 19, 0.85)` + `backdrop-filter: blur(28px)`).
- **Left Region:** macOS traffic lights (positioned at `x: 14px, y: 11px`), followed by the **Polaris Squircle Mascot Beacon** and **Profile Pill** (`POLARIS · CORE`).
- **Center Region:** Compact model & cognitive state badge (`Claude 3.7 Sonnet · System 1 Linked`).
- **Right Region:** Escamotable SOMA Drawer toggle button and native window controls.

### 5.5 Escamotable SOMA Telemetry Drawer
A sliding glass drawer (toggled via titlebar or `⌘⌥S`) exposing:
1. **5D Homeostatic Radar Chart:** Real-time SVG polygon displaying Epistemic Hunger, Coherence Strain, Computational Fatigue, Goal Tension, and Threat Sensitivity with a 0.80 safety perimeter threshold ring.
2. **3D PAD Vector Readout:** Metric dials for Valence, Arousal, and Dominance.
3. **Neuromodulator Metabolite Gauges:** Horizontal micro-bars tracking Dopamine, Noradrenaline, Serotonin, Acetylcholine, and Cortisol.
4. **Affective Security HUD:** Cold Iron tripwire state, slew velocity meter, and quarantine audit status.

### 5.6 Declarative A2UI Layout Primitives
Located in `apps/desktop/src/components/a2ui/`:
- **`BentoGrid.tsx`:** 12-column adaptive layout container with progressive hydration and squircle glass cards.
- **`SomaticRadarChart.tsx`:** Self-contained SVG chart binding directly to nanostore telemetry.
- **`EmergencyTriageHUD.tsx`:** Red-shifted emergency cockpit with execution blast-radius map and `EmergencyKillSwitch`.

---

## 6. Pillar V: Wire Protocol & Event Bus

### 6.1 Event Declaration in `tui_gateway/contracts/events.py`
```python
class SomaTelemetryPayload(Payload):
    """Polaris SOMA System 1 Interoceptive and Neuromodulator Telemetry."""
    valence: float
    arousal: float
    dominance: float
    allostatic_load: float
    active_mode: str
    tick_hz: float
    dopamine: float
    serotonin: float
    noradrenaline: float
    acetylcholine: float
    cortisol: float
    temperature: float
    top_p: float
    min_p: float
    repetition_penalty: float
    reasoning_budget: int
    soma_tag: str

event("soma.telemetry", SomaTelemetryPayload,
      doc="Real-time SOMA interoceptive state, neuromodulator levels, and steering hyperparameters.")
```

### 6.2 Gateway TypeScript Contract Regeneration
Execution of `python3 scripts/gen_gateway_contracts.py` updates `apps/shared/src/gateway-contract.generated.ts`, allowing typed consumption in `apps/desktop/src/store/soma-telemetry.ts`.

---

## 7. Implementation Plan & File Manifest

### 7.1 Backend Changes
- `[MODIFY]` `plugins/polaris_soma/daemon.py`: Add Skorokhod reflection, solenoidal flow $\mathbf{Q}$, continuous forcing $\mathbf{F}$, slew limiter (`MAX_SLEW_PER_SEC`), reentrant lock `threading.RLock()`, and recalibrated allostatic load kinetics.
- `[MODIFY]` `plugins/polaris_soma/steering.py`: Expand temperature to $[0.10, 1.20]$, add dynamic repetition penalty $[1.0, 1.60]$, bind monoamines to Min-p.
- `[MODIFY]` `plugins/polaris_soma/__init__.py`: Fix `_GLOBAL_DAEMON` bug, map reasoning budget to standard thinking parameters, emit `soma.telemetry` events.
- `[MODIFY]` `plugins/polaris_a2ui/router.py`: Add localhost restriction, HMAC token authentication, and prediction error clamping on `/stimulus`.
- `[MODIFY]` `plugins/polaris_quarantine/engine.py`: Implement Python `ast.parse` node validation and require operator approval for external tool imports.
- `[MODIFY]` `tui_gateway/contracts/events.py`: Register `soma.telemetry` event.
- `[MODIFY]` `tui_gateway/methods_session.py`: Implement profile-scoped `session_soma_state` RPC endpoint.

### 7.2 Frontend Changes (`apps/desktop/`)
- `[MODIFY]` `apps/desktop/package.json`: Sovereign rebranding to `"polaris"` / `"Polaris"`.
- `[MODIFY]` `apps/desktop/electron/main.ts`: Default title `"Polaris"`, dark obsidian titlebar overlay.
- `[MODIFY]` `apps/desktop/src/styles.css`: Polaris obsidian glassmorphism tokens, squircle star breathing keyframes.
- `[MODIFY]` `apps/desktop/src/themes/presets.ts`: Set default skin to `polarisTheme`.
- `[MODIFY]` `apps/desktop/src/app/shell/titlebar-controls.tsx`: Embed `PolarisBeacon`, `ProfilePill`, and `SomaDrawer` toggle button.
- `[NEW]` `apps/desktop/src/components/brand/polaris-star.tsx`: Mathematical 4-point rounded star SVG vector.
- `[NEW]` `apps/desktop/src/components/brand/polaris-beacon.tsx`: Reactive titlebar beacon with ISV breathing animation.
- `[NEW]` `apps/desktop/src/components/brand/profile-pill.tsx`: Apple HIG glass pill for profile status.
- `[NEW]` `apps/desktop/src/components/soma/soma-drawer.tsx`: Escamotable sliding glass drawer container.
- `[NEW]` `apps/desktop/src/components/soma/soma-radar-chart.tsx`: 5D homeostatic radar chart SVG.
- `[NEW]` `apps/desktop/src/components/soma/pad-vector-readout.tsx`: 3D PAD metric dials.
- `[NEW]` `apps/desktop/src/components/soma/neuromodulator-gauges.tsx`: Horizontal micro-bars for DA/NA/5-HT/ACh/CORT.
- `[NEW]` `apps/desktop/src/components/a2ui/bento-grid.tsx`: 12-column dynamic bento grid container.
- `[NEW]` `apps/desktop/src/components/a2ui/emergency-triage-hud.tsx`: Red-shifted fail-safe console with kill switch.
- `[NEW]` `apps/desktop/src/store/soma-telemetry.ts`: Reactive nanostore for `soma.telemetry` gateway events.

---

## 8. Verification & Hard Gate Testing Matrix

1. **Mathematical Stability Tests (`tests/polaris/test_soma_sde.py`):**
   - Assert $\Delta t \le 0.05\,\text{s}$ integration remains bounded over $10^5$ steps.
   - Assert Skorokhod reflection eliminates boundary spikes at $0.0$ and $1.0$.
   - Assert slew-rate limiter caps state delta to $\le 0.05\,\text{s}^{-1}$.
2. **Neuromodulator & Steering Tests (`tests/polaris/test_steering.py`):**
   - Assert temperature spans $[0.10, 1.20]$.
   - Assert repetition penalty scales dynamically with $D_2/D_1$ ratio across $[1.0, 1.60]$.
   - Assert reasoning budget maps to `thinking` and `max_completion_tokens`.
3. **Adversarial Security Tests (`tests/polaris/test_affective_security.py`):**
   - Assert unauthenticated `/api/polaris/stimulus` requests return HTTP 401/403.
   - Assert Cold Iron tripwire fires when state velocity exceeds $0.15\,\text{s}^{-1}$.
   - Assert quarantine AST parser rejects obfuscated dynamic imports.
4. **Desktop UI Verification (`apps/desktop/`):**
   - Execute `npm run typecheck` across renderer, electron, and e2e configs.
   - Execute `npm run test:ui` verifying `PolarisStar`, `PolarisBeacon`, and `SomaDrawer`.
   - Build desktop package via `npm run pack` and verify executable binary naming (`Polaris`).
