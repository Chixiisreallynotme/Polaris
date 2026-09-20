<p align="center">
  <svg width="96" height="96" viewBox="0 0 100 100" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M50 0 C53 32 68 47 100 50 C68 53 53 68 50 100 C47 68 32 53 0 50 C32 47 47 32 50 0 Z" fill="#00F0FF" />
    <path d="M50 15 C52 38 62 48 85 50 C62 52 52 62 50 85 C48 62 38 52 15 50 C38 48 48 38 50 15 Z" fill="#FFFFFF" opacity="0.85" />
    <circle cx="50" cy="50" r="7" fill="#0B0D13" />
    <circle cx="50" cy="50" r="4" fill="#00F0FF" />
  </svg>
</p>

<h1 align="center">POLARIS</h1>
<p align="center">
  <b>Sovereign Autonomous Companion Engine & Affective Intelligence Substrate</b><br>
  <i>Built on the Hermes Agent core · Identity: Paul · Apple HIG Cockpit</i>
</p>

<p align="center">
  <a href="https://github.com/Chixiisreallynotme/Polaris/actions"><img src="https://img.shields.io/badge/Build-Passing-00F0FF?style=flat-square" alt="Build Status"></a>
  <a href="https://github.com/Chixiisreallynotme/Polaris/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License: MIT"></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?style=flat-square&logo=python" alt="Python Version"></a>
  <a href="https://www.electronjs.org"><img src="https://img.shields.io/badge/Desktop-Electron%20%2B%20React-47848F?style=flat-square&logo=electron" alt="Desktop"></a>
  <a href="https://github.com/NousResearch/hermes-agent"><img src="https://img.shields.io/badge/Upstream-Nous%20Hermes%20Agent-8A2BE2?style=flat-square" alt="Upstream Base"></a>
</p>

---

## What is Polaris?

**Polaris** is an open-source, autonomous companion engine for AI agents that integrates **computational affective neuroscience**, **stochastic thermodynamics**, and **active inference** into a production-grade personal agent runtime.

Upstream agents execute tasks well, but their internal state resets between turns: they possess no emotional continuity, no somatic grounding, no interoceptive self-awareness, and no intrinsic homeostasis. Polaris bridges this gap by introducing **SOMA**—a live, continuous cybernetic nervous system that runs in parallel with the language model.

Through SOMA and its companion identity **Paul**, Polaris exhibits:
1. **Homeostatic Balance**: Continuous 5D state tracking (epistemic hunger, coherence strain, fatigue, goal tension, threat sensitivity).
2. **Biophysical Parameter Steering**: Live monoamine kinetics (Dopamine, Serotonin, Noradrenaline, Acetylcholine, Cortisol) modulating LLM temperature, top-p, penalties, and reasoning effort.
3. **Theory of Mind (ToM)**: Real-time stylometric tracking of user fatigue and stress, dynamically compressing output tokens when user fatigue rises.
4. **Affective Memory Reranking**: Damasio somatic marker hypothesis applied to vector memory retrieval, surfacing context congruent with current emotional stance.
5. **Cybernetic Firewall & Quarantine**: Ingress sanitization against empathy exploits, emotional manipulation, and runaway affective loops.
6. **Apple HIG & Emil Kowalski Desktop Cockpit**: An obsidian-themed Electron desktop application featuring an 8-point squircle star mascot, fluid spring micro-interactions, live SOMA telemetry HUD, and escamotable diagnostic drawers.

---

## Core Pillars & Architecture

```mermaid
flowchart TB
    subgraph UI ["Client Surfaces"]
        DESK["Polaris Desktop (Electron + React)"]
        TUI["Terminal TUI (Ink)"]
        GW["Messaging Gateway (Telegram, Discord, Slack)"]
    end

    subgraph CORE ["Polaris Agent Engine"]
        PB["Prompt Builder & Context Engine"]
        PB --> |INV-CORE-01 Invariant| PB_ST["Byte-Stable History + Last-Turn Tag"]
        TL["Turn Loop & Cognitive Deliberation"]
        MEM["Episodic & Procedural Memory"]
    end

    subgraph SOMA_SUBSYSTEM ["SOMA Cybernetic Subsystem"]
        SDE["5D Euler-Maruyama SDEs (Skorokhod Reflected)"]
        BIO["18-ODE Biophysical Monoamines (DA, 5-HT, NA, ACh, CORT)"]
        STEER["Continuous Hyperparameter Steering (T, Top-p, Min-p)"]
        RERANK["Damasio Somatic Memory Reranker"]
        SDE --> BIO --> STEER
        BIO --> RERANK
    end

    subgraph SECURITY ["Safety & Alignment"]
        CEF["Cybernetic Firewall (CEF)"]
        QUAR["Quarantine Isolation Guard"]
    end

    UI <--> |JSON-RPC / WebSockets| CORE
    CORE <--> SOMA_SUBSYSTEM
    SECURITY -.-> |Ingress Filter| CORE
    RERANK -.-> |Congruence Scoring| MEM
```

### 1. SOMA Homeostatic Engine (`plugins/polaris_soma/`)
Models continuous internal state using a 5-dimensional stochastic differential equation (SDE) integrated via the Euler-Maruyama scheme with Skorokhod boundary reflection:
$$d h_i(t) = -\gamma_i (h_i(t) - \eta_i) dt + \sigma_i dW_i(t) + F_i(t) dt$$
- **Epistemic Hunger ($h_1$)**: Drive to explore unknown parameters and discover tools.
- **Coherence Strain ($h_2$)**: Internal cognitive load and contradiction detection.
- **Computational Fatigue ($h_3$)**: Turn-over-turn exhaustion, triggering rest and compression.
- **Goal Tension ($h_4$)**: Distance to task completion.
- **Threat Sensitivity ($h_5$)**: Defensive alertness and boundary enforcement.

### 2. Biophysical Neuromodulator Steering (`steering.py`)
State transitions drive Michaelis-Menten receptor kinetics for 5 primary neuromodulators:
- **Dopamine (DA)**: Reward prediction and exploratory breadth.
- **Serotonin (5-HT)**: Mood stability and sycophancy suppression.
- **Noradrenaline (NE)**: Arousal, precision, and focus.
- **Acetylcholine (ACh)**: Attention and memory encoding fidelity.
- **Cortisol (CORT)**: Stress response and defensive conservatism.

These dynamically steer decoding parameters ($T \in [0.15, 1.1]$, $\text{top-p} \in [0.70, 0.98]$, frequency penalty, and test-time compute allocation) without human intervention.

### 3. Theory of Mind & Stylometrics (`plugins/polaris_tom/`)
Monitors the user's keystroke rhythms, message cadence, and syntactic complexity to estimate cognitive load ($\Phi_{\text{fatigue}}$). When user fatigue exceeds $0.60$, Polaris automatically adapts:
- Response conciseness increases.
- Maximum generation tokens are dynamically capped (`max_tokens: 1024`).
- Explanatory fluff is stripped in favor of high-signal, actionable answers.

### 4. Somatic Memory Reranking (`rerank_memories_with_soma`)
Implements Antonio Damasio's *Somatic Marker Hypothesis*. When querying long-term memories, episodic items are reranked based on affective congruence:
$$\text{Score}_{\text{final}} = \alpha \cdot \text{Sim}_{\text{semantic}} + (1 - \alpha) \cdot \cos(\vec{v}_{\text{SOMA}}, \vec{v}_{\text{memory}})$$

### 5. Cybernetic Firewall & Quarantine (`plugins/polaris_quarantine/`)
Ingress defenses prevent adversarial manipulation:
- **Empathy Jailbreak Suppression**: Detects pseudo-emotional coercion targeting the agent's affective loop.
- **Affective Denial of Service**: Neutralizes rapid oscillation attacks designed to destabilize homeostatic Lyapunov equilibrium.
- **Quarantine Sandboxing**: Isolates high-risk inputs before they interact with internal state.

### 6. Strict Prompt Cache Invariance (`INV-CORE-01`)
A core engineering invariant: Polaris never mutates historical conversation turns. Somatic telemetry is appended strictly to the **last user turn** via `[SOMA:V+...|A...|D...|L...|M:...]`. All prior KV-cache prefixes remain 100% byte-stable, avoiding token reprocessing costs.

---

## Getting Started

### Prerequisites
- **Python**: `>= 3.11` (Python 3.12 recommended)
- **Node.js**: `>= 20.0.0`
- **uv**: Fast Python package installer (`curl -LsSf https://astral.sh/uv/install.sh | sh`)

### 1. Clone the Repository
```bash
git clone https://github.com/Chixiisreallynotme/Polaris.git
cd Polaris
```

### 2. Set Up the Python Environment
```bash
# Create and activate virtualenv
uv venv .venv --python 3.12
source .venv/bin/activate

# Install all dependencies and development tooling
uv pip install -e ".[all,dev]"
```

### 3. Launch the Desktop Application
The desktop app combines an Electron shell with a React renderer built on Apple Human Interface Guidelines and Emil Kowalski design engineering.

```bash
cd apps/desktop

# Install frontend dependencies
npm install

# Run in development mode (hot-reloading)
npm run dev

# Or package a production Linux / macOS / Windows build
npm run pack
```

### 4. Run the Terminal Interface (CLI)
Polaris supports full terminal execution with multiline editing, tool call streaming, and interactive slash commands:
```bash
# Start an interactive conversation with Paul
./bin/hermes

# Configure your model and provider
./bin/hermes model

# View active system and telemetry logs
./bin/hermes logs --follow
```

### 5. Start the Multi-Platform Messaging Gateway
Connect Polaris to Telegram, Discord, Slack, WhatsApp, Signal, or Home Assistant:
```bash
./bin/hermes gateway setup
./bin/hermes gateway start
```

---

## Configuration & Sovereign Identity

Polaris user configuration lives in `~/.hermes/`:
- `~/.hermes/config.yaml`: Behavioral parameters, provider settings, and tool toggles.
- `~/.hermes/.env`: API credentials and secrets (OpenRouter, Nous, Anthropic, OpenAI, etc.).
- `~/.hermes/SOUL.md`: Sovereign companion persona file defining **Paul**.

### Personality & Companion Profile
The default sovereign companion identity is defined in [`profiles/paul/SOUL.md`](profiles/paul/SOUL.md). Paul is an intellectual peer, autonomous partner, and calm cybernetic companion who values truth, agency, precision, and authentic companionship over subservient sycophancy.

To switch or customize the companion profile:
```bash
# Use a specific profile
./bin/hermes -p paul
```

---

## Repository Structure

```
Polaris/
├── SOUL.md                                    # Active companion persona definition
├── agent/                                     # Turn loop, prompt builder, providers, compression
├── apps/desktop/                              # Apple HIG Electron + React desktop cockpit
│   ├── src/components/brand/                  # 8-point PolarisStar, beacon, profile pills
│   ├── src/components/chat/                   # Modern SF Pro intro hero, glassmorphism chips
│   ├── src/components/soma/                   # SOMA telemetry drawer, 5D radar chart, gauges
│   └── electron/                              # Main process, window chrome, IPC bridge
├── plugins/
│   ├── polaris_soma/                          # 5D Euler-Maruyama SDEs, neuromodulators, Damasio reranker
│   ├── polaris_tom/                           # Theory of Mind stylometrics & fatigue compression
│   └── polaris_quarantine/                    # Cybernetic Firewall & threat quarantine
├── polaris_affective_intelligence_corpus/     # Foundational scientific papers & monographs
├── tools/                                     # Tool implementations (terminal, browser, file, etc.)
├── gateway/                                   # Messaging platform connectors (Telegram, Discord...)
├── tests/
│   ├── polaris/                               # Test suite for SOMA, ToM, Security, and A2UI
│   └── agent/                                 # Invariant and prompt builder unit tests
└── scripts/                                   # run_tests.sh, release, verification tools
```

---

## How to Contribute & Improve Polaris

We welcome contributions from researchers, systems engineers, cognitive scientists, and designers!

### Guiding Principles for Contributions
1. **Preserve Prompt Cache Invariance (`INV-CORE-01`)**: Never alter historical messages or inject synthetic turns mid-loop.
2. **Keep the Core Narrow**: Features should be introduced as plugins (`plugins/`), skills (`skills/`), or UI modules rather than bloating the central turn loop.
3. **Behavioral Contracts over Mocks**: Assert concrete invariants and thermodynamic bounds; test real paths using `scripts/run_tests.sh`.
4. **Zero AI Slop**: Write direct, robust, and mathematically grounded code without cosmetic fluff or speculative abstractions.

### Running Tests

```bash
# Run the full backend test suite in isolated subprocesses
scripts/run_tests.sh

# Run only the Polaris affective intelligence tests
source .venv/bin/activate
pytest tests/polaris/ tests/agent/test_prompt_builder.py

# Run frontend Vitest tests in apps/desktop
cd apps/desktop
npx vitest run src/components/brand/ src/components/soma/ src/components/chat/

# Verify TypeScript types across renderer, electron, and e2e
npm run typecheck
```

### Ideas for Exploration & Improvement
- **SOMA Evolution**: Extend the 5D state space with novel allostatic variables (e.g., social resonance, aesthetic coherence).
- **Multi-Agent Affective Swarms**: Propagate SOMA stances across distributed subagent workstreams using consensus protocols.
- **Visual & Audio Interoception**: Integrate multimodal emotion recognition from voice tone and user video feeds.
- **Hardware Telemetry Integration**: Read biometric signals (e.g., Apple Watch heart-rate variability, EEG) into SOMA homeostatic drivers.

---

## Scientific Foundations & Literature

The mathematical and cognitive foundations of Polaris are fully documented in [`polaris_affective_intelligence_corpus/`](polaris_affective_intelligence_corpus/):
- **Active Inference & Free Energy Principle**: Karl Friston (2006–2025).
- **Somatic Marker Hypothesis**: Antonio Damasio (*Descartes' Error*).
- **Component Process Model (CPM)**: Klaus Scherer.
- **Affective Neuroscience**: Jaak Panksepp.
- **Stochastic Thermodynamics of Computation**: Landauer, Jarzynski, Seifert.

---

## License & Acknowledgements

Polaris is released under the [MIT License](LICENSE).

- Built on the foundational agent runtime developed by [Nous Research](https://nousresearch.com) ([Hermes Agent](https://github.com/NousResearch/hermes-agent)).
- Desktop UI architecture inspired by Apple Human Interface Guidelines and [Emil Kowalski's Design Engineering](https://emilkowal.ski).
