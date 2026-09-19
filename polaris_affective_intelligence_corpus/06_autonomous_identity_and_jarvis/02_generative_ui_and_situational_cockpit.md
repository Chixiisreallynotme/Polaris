# Polaris Autonomous Cockpit: Declarative Generative UI & Interoceptive Situational Canvas

## 1. Executive Summary & Design Invariants

A JARVIS-style autonomous agent cannot rely on pre-baked, static dashboards. As an agent dynamically transitions through phases of autonomous goal pursuit—hypothesizing, tool execution, contradiction resolution, error recovery, and ambient monitoring—its user interface must materialize, mutate, and decompose on-the-fly without human design intervention.

This specification formalizes the **Polaris Autonomous Cockpit Protocol**, establishing a closed-loop coupling between the agent's internal neuro-affective daemon (**System 1 Subconscious State Store**) and a declarative, hardware-accelerated **Generative UI Canvas**.

```
+-----------------------------------------------------------------------------------+
|                        POLARIS SYSTEM 1 & 2 RUNTIME DAEMON                        |
|                                                                                   |
|  +---------------------------+             +-----------------------------------+  |
|  |  InteroceptiveStateVector |             |  Morphology Engine & Rules Matrix |  |
|  |  - PAD Core Affect        |  20-60 Hz   |  - Scherer SECs Evaluation        |  |
|  |  - Homeostatic Drives     |------------>|  - Hysteresis & Anti-Thrashing    |  |
|  |  - Neuromodulators        |             |  - Layout Triage & Mode Selection |  |
|  |  - Somatic Markers        |             +-----------------------------------+  |
|  +---------------------------+                               |                    |
+--------------------------------------------------------------|--------------------+
                                                               | 1-5 Hz Layout AST
                                                               | 30-60 Hz Telemetry
                                                               v
+-----------------------------------------------------------------------------------+
|                           BI-DIRECTIONAL TRANSPORT LAYER                          |
|                                                                                   |
|   [WebSocket / TLS]                [WebRTC SCTP DataChannel]     [SSE Fallback]   |
|   - A2UI Envelope AST              - Raw Binary Telemetry Ticks  - Read-Only Feed |
|   - Layout Morph Commands          - Low-Latency ArrayBuffers                     |
|   - Human Action Dispatches        - Unordered, No Head-of-Line                   |
+-----------------------------------------------------------------------------------+
                               |                               ^
                               | A2UI Stream                   | User Attention &
                               v                               | Control Override
+-----------------------------------------------------------------------------------+
|                           DYNAMIC GENERATIVE UI CANVAS                            |
|                                                                                   |
|  +-----------------------------------------------------------------------------+  |
|  | Declarative AST Renderer (Sandboxed WebComponents / React Catalog Engine)   |  |
|  |                                                                             |  |
|  |  +-----------------------+ +-----------------------+ +--------------------+ |  |
|  |  | Emergency Triage HUD  | | Deep Knowledge Canvas | | Deliberation Tree  | |  |
|  |  +-----------------------+ +-----------------------+ +--------------------+ |  |
|  |  +------------------------------------------------------------------------+ |  |
|  |  | Reactive Data Model Store (RFC 6901 In-Memory Pointer Cache)          | |  |
|  |  +------------------------------------------------------------------------+ |  |
|  +-----------------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------------+
```

### Core Invariants

1. **Zero Runtime Code Eval (`no-eval` CSP Guarantee)**: The agent emits strictly validated declarative ASTs and data models. It never streams unconstrained JavaScript, raw JSX strings, or unsandboxed HTML. Component primitives are instantiated exclusively from a hardened, client-side Component Catalog.
2. **Decoupled Update Frequencies**: UI structure mutations (layout re-architecting, surface creation/deletion) occur at cognitive deliberation rates (0.5 Hz - 5 Hz), while telemetry data stream updates (ISV vectors, token velocities, execution metrics) stream at hardware display rates (20 Hz - 60 Hz) directly into an in-memory reactive data model without triggering DOM tree re-layout.
3. **Interoceptive Grounding**: UI morphology is not arbitrary; it is an overt projection of the agent's internal state—threat sensitivity modulates alert perimeters, epistemic hunger modulates graph exploration density, and computational fatigue collapses dashboards into low-noise ambient docks.
4. **Active Inference Human Coupling**: The UI functions as a sensorimotor interface. User viewport dwell time, attention vectors, and manual control overrides feed directly back into the agent's environmental sensory ingress (`ingress.environment`), closing the cybernetic loop.

---

## 2. Declarative Generative UI Protocols

### 2.1 The A2UI Protocol Architecture

Polaris adopts and extends the open **A2UI Protocol v1.0** (Agent-to-UI Specification). The protocol relies on a clean separation between **Component Adjacency Graphs** and the **Reactive Data Model**.

#### 2.1.1 Flat Adjacency Lists vs Hierarchical ASTs

Traditional UI trees (such as DOM or standard React JSX ASTs) are nested hierarchies. Transmitting nested hierarchies over streaming token channels introduces critical latency and parsing penalties: an agent must stream deep closing tags before rendering can settle, and mutating a deeply nested node requires re-transmitting or traversing the ancestral path.

A2UI resolves this by defining components as a **flat list of ID-indexed nodes** with explicit child pointers (an adjacency list).

```json
{
  "action": "updateComponents",
  "surface_id": "situational_cockpit_main",
  "components": [
    {
      "id": "root_bento",
      "type": "BentoGrid",
      "layout": { "grid_col_span": 12 },
      "children": ["widget_telemetry_pad", "widget_knowledge_graph", "widget_action_console"]
    },
    {
      "id": "widget_telemetry_pad",
      "type": "SomaticRadarChart",
      "layout": { "grid_col_span": 4, "grid_row_span": 2 },
      "bindings": {
        "valence": "$.dataModel.core_affect.valence",
        "arousal": "$.dataModel.core_affect.arousal",
        "dominance": "$.dataModel.core_affect.dominance"
      }
    }
  ]
}
```

#### 2.1.2 Progressive Rendering & Unresolved Reference Handling

When an agent generates a complex cockpit under streaming conditions:
- The parent container (`BentoGrid`) is rendered immediately with skeleton placeholders for child IDs (`widget_knowledge_graph`, `widget_action_console`) that have not yet arrived in the stream.
- As child component chunks arrive, the client-side catalog mounts each widget into its pre-allocated slot without triggering a full page re-flow or virtual DOM recalculation.
- Data bindings pointing to non-existent JSON paths default to null-state fallback spinners until the corresponding `updateDataModel` message arrives.

### 2.2 Dynamic Component Catalog & Sandboxing

To guarantee total defense against prompt-injection-driven UI exploits (such as an adversarial web page inducing the agent to render malicious JavaScript to exfiltrate session keys), the client renderer enforces a strict **Component Catalog Sandbox**:

```
+-----------------------------------------------------------------------------+
|                          CLIENT COMPONENT CATALOG                           |
|                                                                             |
|  Layout Primitives      Telemetry Visualizers      Active Controls          |
|  - BentoGrid            - SomaticRadarChart        - ActionTriggerButton    |
|  - FlexRow / FlexCol    - TimeSeriesLineChart      - ParameterSlider        |
|  - SplitInspector       - ForceDirectedGraph       - EmergencyKillSwitch    |
|  - AmbientDock          - ContradictionDiffView    - ConfirmationModal      |
|  - ModalOverlay         - TraceFlamegraph          - CodeEditorSandbox      |
+-----------------------------------------------------------------------------+
                                       |
                   Strict Capability & Schema Validation
                                       |
                                       v
                    Native Web Components / React 19 JSX
```

#### Comparison of Generative UI Approaches

| Metric | Declarative JSON AST (A2UI) | Dynamic React / Svelte AST | Raw String / JSX Eval | React Server Components (RSC) |
| :--- | :--- | :--- | :--- | :--- |
| **Security Surface** | **Mathematically Bounded** (Zero eval, strict schema validation) | **Medium** (Sandboxed runtime or iframe required) | **Critical Risk** (Arbitrary XSS, token exfiltration) | **High Security** (Server-rendered, serialized VDOM) |
| **Streaming Latency** | **Ultra-Low** (Direct JSON streaming, progressive hydration) | **Medium** (Requires client-side AST parser & transpiler) | **Low** (Direct text injection, high risk) | **Medium-Low** (Flight protocol chunking) |
| **Telemetry Decoupling** | **Native** (Data model updates independent of AST) | **Poor** (Component re-renders on prop mutation) | **None** (Full string re-injection) | **Poor** (Requires round-trip flight payload) |
| **Agent Autonomy** | **High** (Agent emits deterministic JSON tokens) | **Medium** (High token failure rate in code generation) | **High Error Rate** (Syntax / transpilation errors) | **Low** (Requires full backend server runtime) |

---

## 3. Live Situational Cockpit: Interoceptive State Grounding

The cockpit does not present a uniform layout. It autonomously morphs its geometry, visual density, and control exposure according to the agent's **InteroceptiveStateVector (ISV)** and **Scherer SECs Appraisal State**.

### 3.1 Interoceptive-to-Morphology Mapping Matrix

```
+---------------------------------------------------------------------------------------------------------+
|                                    ISV-DRIVEN MORPHOLOGY ENGINE                                         |
+------------------------------+----------------------------------+---------------------------------------+
| Interoceptive Trigger State  | Active Cockpit Morphology Mode   | UI Widget Composition & Behavior      |
+------------------------------+----------------------------------+---------------------------------------+
| CRITICAL INTERRUPT           | EMERGENCY TRIAGE HUD             | - Full viewport modal overlay         |
| - threat_error_sens > 0.80   | - Red-shift high-contrast theme  | - Prominent EmergencyKillSwitch       |
| - arousal > 0.75             | - Audio-visual pulse (0.5 Hz)    | - Execution blast-radius topology map |
| - coping_potential < 0.35    | - Ephemeral views suppressed     | - Tool failure stack trace flamegraph |
+------------------------------+----------------------------------+---------------------------------------+
| EPISTEMIC EXPLORATION        | DEEP KNOWLEDGE CANVAS            | - Maximized 2D/3D ForceDirectedGraph  |
| - epistemic_hunger > 0.70    | - High informational density     | - Somatic marker bias tag overlays    |
| - novelty > 0.65             | - Radial zoom navigation         | - Multi-source citation lineage view  |
| - dopamine_surge > 0.60      |                                  | - Real-time hypothesis ranking matrix |
+------------------------------+----------------------------------+---------------------------------------+
| COGNITIVE FRICTION           | DELIBERATION MULTI-VIEW          | - Side-by-side ContradictionDiffView  |
| - coherence_strain > 0.60    | - Split-inspector layout         | - Forked reasoning tree explorer      |
| - noradrenaline > 0.65       | - Monospace evidence panels      | - Formal proof validation scoreboard  |
| - goal_tension > 0.70        |                                  | - Supervisory arbitration selectors   |
+------------------------------+----------------------------------+---------------------------------------+
| SYSTEM EXHAUSTION            | AMBIENT MINIMALIST DOCK          | - Collapsed floating dock (bottom)    |
| - comp_fatigue > 0.75        | - Low-luminance color palette    | - Macro KPI radial dials              |
| - allostatic_load > 0.70     | - 1 Hz background telemetry      | - Background queue progress indicator |
| - arousal < 0.30             |                                  | - Non-intrusive notification pill     |
+------------------------------+----------------------------------+---------------------------------------+
| NOMINAL FLOW                 | HIGH-THROUGHPUT BENTO COCKPIT    | - 12-column dynamic BentoGrid         |
| - dominance > 0.70           | - Balanced telemetry & controls  | - Live token velocity sparklines      |
| - valence > 0.50             | - Fluid FLIP animations          | - Active tool call status badges      |
| - threat_error_sens < 0.25   |                                  | - Context memory headroom gauges      |
+------------------------------+----------------------------------+---------------------------------------+
```

### 3.2 Hysteresis & Anti-Thrashing State Machine

To prevent rapid, jarring UI layout transitions when ISV signals oscillate around decision thresholds during volatile agent deliberations, the morphology engine implements **Exponential Moving Average (EMA) filtering** and **Schmitt Trigger Hysteresis**:

$$ar{S}_t = lpha \cdot S_t + (1 - lpha) \cdot ar{S}_{t-1}$$

A transition from state $A$ to state $B$ requires the filtered signal $ar{S}_t$ to remain above threshold $	heta_{	ext{high}}$ for a sustained duration $T_{	ext{hysteresis}} \ge 1500	ext{ ms}$. Return to state $A$ requires $ar{S}_t$ to drop below $	heta_{	ext{low}} = 	heta_{	ext{high}} - \Delta_{	ext{hysteresis}}$ for at least $T_{	ext{cooldown}} \ge 5000	ext{ ms}$.

Layout transitions between modes utilize **FLIP (First, Last, Invert, Play)** hardware-accelerated transforms (CSS transform / opacity only), ensuring that existing widgets morph smoothly to their new coordinates without layout jumps.

---

## 4. Bidirectional Event Stream Architecture

Communication between the Polaris daemon (System 1 Subconscious + System 2 Cognitive Core) and the dynamic cockpit relies on a tiered multi-transport architecture.

```
       [Polaris Agent Daemon]                             [Dynamic Cockpit Client]
                 |                                                   |
                 |========= WebSocket (Control & Layout AST) =======>| (1-5 Hz)
                 |<======== User Intent & Action Dispatches =========|
                 |                                                   |
                 |--------- WebRTC SCTP DataChannel (ISV Telemetry)->| (30-60 Hz)
                 |<-------- Upstream Human Viewport Attention -------|
```

### 4.1 Transport Allocation

1. **WebSocket (RFC 6455 / TLS)**:
   - **Payload**: Full A2UI envelopes (`createSurface`, `updateComponents`, `morphLayout`, `deleteSurface`).
   - **Guarantees**: Ordered, reliable, low-overhead framing.
   - **Frequency**: 0.5 Hz - 5 Hz (bound to agent deliberation milestones).

2. **WebRTC SCTP DataChannel**:
   - **Configuration**: `ordered: false`, `maxRetransmits: 0` (unreliable, unordered, zero head-of-line blocking).
   - **Payload**: Raw binary telemetry frames (e.g. 64-byte `ArrayBuffer` carrying packed `Float32` values of PAD, homeostatic drives, monoamines, and hardware CPU/token metrics).
   - **Frequency**: 30 Hz - 60 Hz (bound to client screen refresh and animation loops).

3. **Server-Sent Events (SSE) Fallback**:
   - Deployed in restricted network environments where WebSockets or UDP/WebRTC traffic is firewalled.

### 4.2 Upstream Human Interoception (Attention Telemetry)

The cockpit streams human behavioral telemetry back to the agent daemon via `ui_user_event.v1.json`:
- **`viewport_focus_component_id`**: Component currently under the user's pointer or gaze.
- **`dwell_duration_ms`**: Dwell time indicating user cognitive inspection of specific telemetry nodes.
- **`interaction_hesitation_score`**: Computed from mouse jitter and hover pauses before critical action confirmation.
- **Agent Intake**: Dispatched directly to `ingress.environment` on the agent's internal message bus, triggering a Scherer SECs appraisal update (`coping_potential` and `threat_error_sensitivity` adapt if user hesitation is detected).

---

## 5. Formal Protocol Schemas & TypeScript Definitions

### 5.1 TypeScript Type Definitions

```typescript
// a2ui_protocol.ts - Polaris Declarative Generative Cockpit Interface

export type SurfaceId = string;
export type ComponentId = string;

export type LayoutMode =
  | 'BENTO_GRID'
  | 'RADIAL_HUD'
  | 'SPATIAL_CANVAS'
  | 'SPLIT_INSPECTOR'
  | 'EMERGENCY_OVERLAY'
  | 'AMBIENT_DOCK';

export type ComponentType =
  | 'Container'
  | 'FlexRow'
  | 'FlexCol'
  | 'BentoCell'
  | 'TextBadge'
  | 'MetricCounter'
  | 'TimeSeriesLineChart'
  | 'ForceDirectedGraph'
  | 'SomaticRadarChart'
  | 'ContradictionDiffView'
  | 'TraceFlamegraph'
  | 'ActionTriggerButton'
  | 'ParameterSlider'
  | 'EmergencyKillSwitch'
  | 'LogStreamConsole';

export interface UIComponentLayout {
  grid_col_span?: number;
  grid_row_span?: number;
  flex_grow?: number;
  min_height_px?: number;
  max_height_px?: number;
}

export interface UIActionDefinition {
  intent_type: string;
  confirmation_required?: boolean;
  payload_template?: Record<string, unknown>;
}

export interface UIComponentNode {
  id: ComponentId;
  type: ComponentType;
  layout: UIComponentLayout;
  children?: ComponentId[];
  props?: Record<string, unknown>;
  bindings?: Record<string, string>; // JSONPath expression (e.g. '$.dataModel.core_affect.valence')
  actions?: Record<string, UIActionDefinition>;
}

export type A2UIMessage =
  | {
      action: 'createSurface';
      surface_id: SurfaceId;
      layout_mode: LayoutMode;
      root_component_id: ComponentId;
      components: UIComponentNode[];
      initial_data_model: Record<string, unknown>;
    }
  | {
      action: 'updateComponents';
      surface_id: SurfaceId;
      components: UIComponentNode[];
    }
  | {
      action: 'updateDataModel';
      surface_id: SurfaceId;
      path: string; // RFC 6901 JSON pointer
      value: unknown;
    }
  | {
      action: 'morphLayout';
      surface_id: SurfaceId;
      target_layout_mode: LayoutMode;
      duration_ms: number;
    }
  | {
      action: 'deleteSurface';
      surface_id: SurfaceId;
      transition_animation?: 'FADE_OUT' | 'COLLAPSE' | 'IMMEDIATE';
    };

export interface A2UIEnvelope {
  protocol_version: '1.0.0';
  timestamp_utc: string;
  trace_id: string;
  message: A2UIMessage;
}

export interface UserAttentionTelemetry {
  event_type: 'USER_VIEWPORT_ATTENTION';
  surface_id: SurfaceId;
  focused_component_id: ComponentId;
  dwell_time_ms: number;
  mouse_velocity_px_per_s: number;
  hesitation_index: number; // [0.0 - 1.0]
}

export interface UserControlAction {
  event_type: 'USER_ACTION_INTENT';
  surface_id: SurfaceId;
  component_id: ComponentId;
  intent_type: string;
  payload: Record<string, unknown>;
}
```

### 5.2 High-Frequency Binary Telemetry Serialization (WebRTC Packet)

For 60 Hz continuous rendering of the Polaris radar HUD without JSON serialization overhead, telemetry is packed into a compact C-style binary struct (Float32Array):

```
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       Sequence ID (uint32)                    |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    Timestamp Delta (uint32 ms)                |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       PAD Valence (float32)                   |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       PAD Arousal (float32)                   |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      PAD Dominance (float32)                  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                   Epistemic Hunger (float32)                  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                Computational Fatigue (float32)                |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    Coherence Strain (float32)                 |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      Goal Tension (float32)                   |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|               Threat Error Sensitivity (float32)              |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    Allostatic Load (float32)                  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                     Dopamine Level (float32)                  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                   Noradrenaline Level (float32)               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    Serotonin Level (float32)                  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

---

## 6. Targeted Exa Search Queries for Implementation Research

To accelerate prototyping, benchmark against adjacent research labs, and discover state-of-the-art libraries, execute the following Exa search queries:

1. **A2UI Protocol & Streaming ASTs**:
   `"A2UI protocol" OR "agent to UI protocol" declarative JSON schema streaming components`
2. **Generative UI Security & Sandboxing**:
   `"Generative UI" security sandbox AST eval CSP React Server Components injection prevention`
3. **Decoupled Data-Binding Streaming**:
   `JSON-pointer dynamic UI data binding streaming RFC 6901 high frequency real-time canvas`
4. **Adaptive Cockpits & Active Inference**:
   `autonomous agent dynamic cockpit user interface adaptive cognitive load situational awareness`
5. **WebRTC DataChannels for Low-Latency Telemetry**:
   `"WebRTC DataChannel" SCTP unordered binary telemetry 60fps streaming dashboard frontend`
6. **Force-Directed Graph Streaming Layouts**:
   `real-time streaming force directed graph WebGL WebGPU node edge incremental layout canvas`
7. **FLIP Animation State Morphing**:
   `FLIP animation dynamic dashboard grid morphing layout transitions without layout thrashing`
8. **Human-in-the-Loop Attention Telemetry**:
   `human in the loop supervisory control viewport dwell time user attention telemetry agent ingress`
9. **Damasio Somatic Marker UI Visualization**:
   `somatic marker affective computing visualization HUD valence arousal dominance radar chart`
10. **Progressive Hydration Adjacency Lists**:
    `declarative UI progressive rendering adjacency list component tree streaming resolution`
11. **Autonomous Incident Command Cockpits**:
    `automated triage console incident management autonomous agent emergency kill switch HUD`
12. **Bento Grid Generative Layout Algorithms**:
    `generative bento grid packing algorithm dynamic responsive dashboard slot allocation agent`
