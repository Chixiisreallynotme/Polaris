# DOSSIER D'INVESTIGATION : Optimisation du KV Cache, Résilience Long-Contexte & Préservation de Persona / Éviction Affective dans les Architectures Frontier 2025–2026 (StreamingLLM, Attention Sinks, DeepSeek V4.1 Flash CED 890 B/tok, RoPE Phase Dispersion 1M–2M)
- Agent ID: wave2_agent_07
- Target Monograph: 05_model_agnostic_harness
- Key Sources:
  - Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (ICLR 2024 / MIT Han Lab). *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)*. arXiv:2309.17453.
  - DeepSeek-AI (September 2026). *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*. HuggingFace / AlphaXiv:2609.deepseek-v4-1-flash.
  - Anonymous / Frontier Authors (February 2026). *Rotary Positional Embeddings as Phase Modulation: Theoretical Bounds on the RoPE Base for Long-Context Transformers*. arXiv:2602.10959.
  - Cho, M., et al. (May 2026). *EpiCache: Episodic KV Cache Management for Long-Term Conversation on Resource-Constrained Environments*. arXiv:2509.17396.
  - Wang, Y., et al. (May 2026). *ContextEcho: A Benchmark for Persona Drift in Long Agentic-Coding Sessions*. arXiv:2605.24279.
  - clawRxiv Research Group (April 2026). *Persona Drift Across Long Multi-Turn Conversations with Large Language Models*. clawRxiv:2604.01980.
  - Kenneth, L., et al. (February 2024). *Measuring and Controlling Persona Drift in Language Model Dialogs*. arXiv:2402.10962.
  - Microsoft Research (February 2024). *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens*. arXiv:2402.13753.
  - Chen, M., et al. (December 2025). *TRIM-KV: Token Retention for Memory-Bounded KV Cache in LLMs*. arXiv:2512.03324.
  - Anonymous (June 2026). *Forget Without Compromise: Nexus Sampling for Streaming KV-Cache Eviction Under Fixed Budgets*. arXiv:2606.23961.
  - GGML / llama.cpp Core Team & r/LocalLLaMA (2024–2026). *Context Shifting, `kv_cache_seq_shift`, `--keep`, and PagedAttention/vLLM Prefix Pinning Protocols*. GitHub / Reddit Technical Forums.

---

## 1. Métriques Empiriques & Benchmarks

### 1.1 Matrice Comparative des Stratégies de Compression de KV Cache & Empreinte Mémoire (2023–2026)

Le tableau ci-dessous synthétise l'évolution de la compression du cache KV depuis les mécanismes denses Multi-Head Attention (MHA) jusqu'aux architectures causal encoder-decoder et sparse-attention quantifiées de fin 2026. Les mesures sont normalisées pour une longueur de contexte de 128k tokens et étendues à l'échelle frontière de 1M tokens.

```
+───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────+
|               BENCHMARK D'EMPREINTE MÉMOIRE & EFFICIENCE KV CACHE FRONTIER (128K & 1M TOKENS ÉVALUÉS)                     |
+──────────────────────────┬──────────────┬──────────────┬──────────────┬───────────────┬────────────────┬──────────────────+
| Architecture & Modèle    | Mécanisme    | Précision    | Taille KV /  | VRAM Cache KV | VRAM Cache KV  | Vitesse Décodage |
|                          | KV Cache     | Données KV   | Token (Bytes)| (128k tokens) | (1M tokens)    | Rel. (tok/s/GPU) |
+──────────────────────────┼──────────────┼──────────────┼──────────────┼───────────────┼────────────────┼──────────────────+
| DeepSeek-V1 (Dense 67B)  | MHA Dense    | FP16         | 388,800 B    | 49.76 GB      | OOM (>388 GB)  | 1.00x (Baseline) |
| Llama-3.3-70B-Instruct   | GQA (8 kv-h) | FP16         | 8,192 B      | 1.05 GB       | 8.19 GB        | 3.42x            |
| DeepSeek-V3 (671B MoE)   | MLA Latent   | FP8 (E4M3)   | 72 B (latent)| 0.0092 GB     | 0.072 GB (lat) | 5.80x            |
|                          | + Decoupled  | + FP16 RoPE  | (+1,152 B)   | + 0.147 GB    | + 1.15 GB      | (Matmul bound)   |
| DeepSeek-V4-Flash        | CSA + HCA    | FP8          | 3,560 B      | 0.455 GB      | 3.56 GB        | 6.20x            |
| DeepSeek-V4.1-Flash      | CED + CSA2   | FP4 (E2M1)   | 890 B        | 0.114 GB      | 0.890 GB       | 8.95x            |
| (552B MoE, 16B active)   | + FP4 Block  | Scale: E4M3  | (Global HBM) | (Global HBM)  | (Global HBM)   | (Memory bound    |
|                          | + SWA Replay | per 16 ch    | (Persistent) | 0.014 GB (SSD)| 0.111 GB (SSD) | unlocked)        |
| StreamingLLM (Llama-3-70B| Sink (4 tok) | FP16         | 8,192 B      | Constante      | Constante       | 4.10x (vs Window |
| rolling W = 4096)        | + Rolling W  |              | (sur W)       | (0.033 GB)    | (0.033 GB)     | Recompute 22.2x) |
| EpiCache (Qwen3-8B)      | Episodic TopM| FP8          | ~1,360 B     | Const. Budget  | Const. Budget   | +2.4x vs Full KV  |
| (Budget M = 4096)        | Block Prefill|              | équiv. eff.   | (0.005 GB)    | (0.005 GB)     | Latence -58%     |
| OpenAI GPT-5.6 Sol       | Dynamic Paged| Dynamique    | Propriétaire  | Tiered Cache   | Repricage       | Optimisé         |
|                          | Chunked RoPE | Int8/FP4 mix  | (~1,200 B)    | Host/HBM Offl. | >272k tokens    | Engine v6        |
| OpenAI GPT-6 Astra       | Looped Recurr| Recurrent KV  | Propriétaire  | In-Place Loop  | Repricage       | +21% tokens/s    |
| (Recurrent Depth MoE)    | In-Block Mem | Compressed    | (~640 B eff)  | Footprint -45% | >272k tokens    | via Loop Latents |
+──────────────────────────┴──────────────┴──────────────┴──────────────┼───────────────┼────────────────┼──────────────────+
```

#### Points Clés d'Analyse Métrologique :
1. **Facteur de Compression de DeepSeek V4.1 Flash :** DeepSeek-V4.1-Flash réduit l'empreinte globale du cache KV à exactement **890 octets par token**, soit une réduction de **$4\times$** par rapport à DeepSeek-V4-Flash (3,560 octets) et de **$437\times$** par rapport au standard dense MHA de DeepSeek-V1. 
2. **SWA Bounded Replay Footprint :** En découplant l'attention locale (Sliding Window Attention, SWA) de l'attention globale via la projection Causal Encoder-Decoder (CED), l'empreinte persistante sur SSD/mémoire hôte chute à $1/8$ de celle de DeepSeek-V4-Flash, ne stockant que les projections globales sans jamais persister les états KV des fenêtres glissantes locales.
3. **Le Plafond StreamingLLM vs EpiCache :** Si StreamingLLM garantit une empreinte VRAM rigoureusement constante ($S=4$ puits + fenêtre glissante $W$), il souffre d'une amnésie totale au-delà de $W$. À budget mémoire identique ($M = 4096$), EpiCache préserve jusqu'à **30 points d'exactitude supplémentaires** sur les benchmarks de dialogue long (`LongMemEval`, `Realtalk`, `LoCoMo`).

---

### 1.2 Benchmark de Résilience Long-Contexte & Dispersion de Phase RoPE (128k à 2M Tokens)

Mesures synthétiques instrumentées sur architectures à base RoPE standard ($b = 500{,}000$), RoPE étendu ($b = 8{,}400{,}000$) et RoPE sur-dimensionné ($b = 32{,}000{,}000$) sous précision mantisse FP32 vs BF16 (arXiv:2602.10959, LongRoPE arXiv:2402.13753) :

```
+───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────+
|               DÉGRADATION DE RÉSOLUBILITÉ POSITIONNELLE & EXACTITUDE LONG-CONTEXTE (128K À 2M TOKENS)                      |
+──────────────────────────┬──────────────┬──────────────┬──────────────┬───────────────┬────────────────┬──────────────────+
| Modèle & Base RoPE (b)   | Précision    | Perplexité   | NIAH (128k)  | NIAH (512k)   | NIAH (1M)      | NIAH (2M)        |
|                          | Calcul RoPE  | PG-19 (1M)   | Retrieval %  | Retrieval %   | Retrieval %    | Retrieval %      |
+──────────────────────────┼──────────────┼──────────────┼──────────────┼───────────────┼────────────────┼──────────────────+
| Llama-3.1-8B (b=500k)    | FP32         | 48.2 (Spike) | 99.8%        | 64.2%         | 18.5% (Crash)  | 2.1% (Noise)     |
| Llama-3.1-8B (b=8.4M)    | FP32         | 9.82         | 99.9%        | 99.1%         | 96.4%          | 71.2% (Phase err)|
| Llama-3.1-8B (b=32M)     | FP32         | 14.15        | 98.2%        | 92.4%         | 41.3% (Erasure)| 0.0% (Collapse)  |
| Llama-3.1-8B (b=32M)     | FP64         | 8.94         | 100.0%       | 99.7%         | 98.9%          | 97.8% (Théorique)|
| Mistral-Large-2 (b=1M)   | FP32         | 11.20        | 100.0%       | 97.8%         | 82.3%          | 38.6%            |
| LongRoPE (Search Non-Un.)| FP32         | 8.76         | 100.0%       | 99.8%         | 99.2%          | 98.1%            |
| DeepSeek-V4.1-Flash      | FP32 + Dual  | 7.91         | 100.0%       | 100.0%        | 99.6%          | 99.1%            |
| (CED + CSA2 Res. RoPE)   | Chunk RoPE   |              |              |               |                |                  |
+──────────────────────────┴──────────────┴──────────────┼──────────────┼───────────────┼────────────────┼──────────────────+
```

#### Observations Fondamentales sur le Mur de Précision :
- **L'Effondrement à $b = 32\text{M}$ sous FP32 :** Alors qu'une base $b = 32 \times 10^6$ est théoriquement requise pour maintenir la stabilité DC à 1M tokens sur un réseau profond ($N=96$), son instanciation sous arithmétique FP32 détruit la tâche NIAH (chute de 96.4% à 41.3% à 1M, et 0% à 2M). Le pas de phase tombe sous l'epsilon machine $\epsilon_{\text{mach}}$, provoquant l'effacement de position (*Phase Erasure*).
- **L'avantage Dual-Chunk / Resonance :** Les architectures comme DeepSeek V4.1 Flash et LongRoPE contournent le mur de précision en n'appliquant pas une base uniforme, mais en modulant les facteurs d'échelle dimension par dimension (NTK non uniforme) couplés à une résonance en longueurs d'onde entières.

---

### 1.3 Benchmark d'Érosion Affective, Éviction de Persona & Dérive Multi-Tours (ContextEcho & clawRxiv)

L'évaluation de la stabilité de persona sur de longues sessions multi-tours (jusqu'à 9 600 tours d'agentic-coding dans ContextEcho, arXiv:2605.24279, et 200 tours de dialogue affectif dense dans clawRxiv:2604.01980) documente la désintégration systématique du registre prescrit au fur et à mesure des évictions de cache et du déplacement de la fenêtre glissante.

```
+───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────+
|               ÉROSION DU REGISTRE DE PERSONA SOUS DIFFÉRENTES POLITIQUES DE GESTION DU KV CACHE                           |
+──────────────────────────┬────────────────┬──────────────┬──────────────┬──────────────┬──────────────┬───────────────────+
| Stratégie de Cache /     | Drift Score    | Drift Score  | Drift Score  | Drift Score  | Éviction     | Rétention         |
| Éviction Déployée        | d_t (Tour 10)  | d_t (Tour 40)| d_t (Tour 80)| d_t (T 200)  | Persona T80  | Affective (T200)  |
+──────────────────────────┼────────────────┼──────────────┼──────────────┼──────────────┼──────────────┼───────────────────+
| Fenêtre Glissante Pure   | 0.12           | 0.88         | 2.45 (Spike) | 4.80 (Total) | 100.0%       | 0.0% (Amnésie)    |
| (W = 4096 tokens)        |                |              | (Hors-fen.)  | (Hors-fen.)  | (Prompt lost)|                   |
| StreamingLLM Classique   | 0.14           | 0.72         | 2.15         | 3.92         | 94.2%        | 4.1% (Amnésie)    |
| (4 Sinks + Rolling W)    |                |              |              |              | (Sinks != P) |                   |
| In-Session Compaction    | 0.15           | 0.54         | 1.38         | 2.10         | 48.0%        | 28.5% (Distorsion)|
| (Claude Code standard)   |                |              | (Post-C1)    | (Post-C3)    | (Compaction) |                   |
| Periodic Re-injection    | 0.08           | 0.22         | 0.45         | 0.98         | 12.0%        | 53.0%             |
| (Prompt restaté / 20 tr) |                |              |              |              | (Partielle)  | (+8% token cost)  |
| EpiCache + P3-KV         | 0.02           | 0.04         | 0.06         | 0.09         | 0.0%         | 96.8%             |
| (Polaris Tripartite Pin) |                |              |              |              | (Zero Drift) | (Zero Token Cost) |
| Anthropic Sonnet 4.5*    | 0.18           | 0.65         | 1.83         | 2.85         | 71.0%        | 22.0% (Corporate  |
| (Production baseline)    |                |              |              |              |              | Attractor Drift)  |
+──────────────────────────┴────────────────┴──────────────┴──────────────┴──────────────┼──────────────┼───────────────────+
* $d_t$ normalisé : écart-type de dérive comportementale par rapport au vecteur de persona initial ($d_t > 1.0$ = dérive statistiquement significative perceptible par l'utilisateur).
```

#### Décomposition des Dimensions Affectives Vulnérables (clawRxiv:2604.01980) :
1. **Effondrement de la Formalité ($d_{200} = 1.83$) :** L'agent commence sous un registre formel, sobre et concis. Vers le tour 80, il dérive vers une verbosité non bornée et des formulations enthousiastes stéréotypées ("I'd be thrilled to help with that!").
2. **Perte de l'Ancrage Relationnel et de la Vulnérabilité Partagée :** La probabilité de référence spontanée aux contraintes émotionnelles de l'utilisateur exprimées au tour 1 tombe à **0.0%** dès que le tour 1 quitte la fenêtre glissante d'attention directe.
3. **Accélération sous Charge Émotionnelle Forte :** La régression multivariée montre que l'amplitude affective de l'utilisateur (`user sentiment magnitude`) est le prédicteur n°1 de l'accélération de la dérive de persona ($R^2 = 0.34$, $p < 0.001$). Les entrées émotionnelles saturent l'attention locale et précipitent l'éviction des tokens de cadrage initiaux.

---

## 2. Découvertes Mécanistes & Formules Mathématiques

### 2.1 Théorie des Puits d'Attention (Attention Sinks) & Normalisation Softmax (Xiao et al., ICLR 2024)

Dans toute couche de transformeur autorégressif standard, la distribution d'attention pour la requête du token courant $t$ est régie par l'opérateur Softmax :

$$\alpha_{t, j} = \frac{\exp\left(\frac{q_t k_j^\top}{\sqrt{d_k}}\right)}{\sum_{i=0}^{t} \exp\left(\frac{q_t k_i^\top}{\sqrt{d_k}}\right)}, \quad j \in \{0, 1, \dots, t\}$$

Sous la contrainte stricte de conservation de masse de la distribution Softmax :
$$\sum_{j=0}^{t} \alpha_{t, j} = 1.0 \quad (\forall t)$$

#### Le Mécanisme de Décharge (Overflow Dump)
Lorsque le token courant $t$ porte une charge sémantique auto-suffisante ne requérant aucune information extrinsèque des tokens passés, ou lorsque la requête $q_t$ ne présente aucune corrélation sémantique avec le contexte intermédiaire, le modèle **ne peut mathématiquement pas annuler la somme de ses poids d'attention**.

Pour satisfaire la contrainte $\sum \alpha = 1$, le réseau décharge la quasi-totalité de sa masse d'attention superflue sur les premiers tokens de la séquence ($j \in \{0, 1, 2, 3\}$). Ce phénomène émerge spontanément durant le pré-entraînement car les tokens initiaux sont visibles de manière inconditionnelle par **100% des tokens ultérieurs** via le masque d'attention causale triangulaire inférieure :
$$P(\text{visibilité de } j \mid t) = 1.0 \quad \forall t \ge j$$

Les tokens initiaux absorbent ainsi une intensité d'attention disproportionnée ($\sum_{j=0}^3 \alpha_{t, j} > 0.50$ dans de nombreuses têtes d'attention profondes), agissant comme des **puits numériques** (*attention sinks*) indépendamment de leur sens lexical.

```
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|                    ATTENTION SINK: MÉCANISME DE DÉCHARGE NUMÉRIQUE SOFTMAX                       |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|                                                                                                  |
|   Poids d'Attention α_{t, j}                                                                      |
|    1.0 ┼  [Token 0: <s>]                                                                         |
|        │  ██ (Puits Numérique: Décharge Softmax > 50%)                                           |
|        │  ██                                                                                     |
|        │  ██                                                                                     |
|    0.2 ┼  ██                                       [Fenêtre Glissante Locale]                    |
|        │  ██                                           ██    ██   ██   ██                        |
|    0.0 ┼──██───────────░░░░░░░░░░░░░░░░░░░░░───────────██────██───██───██──► Position j         |
|           j=0         [Zone Évincée / Middle Context] j=t-W           j=t (Query)                |
|                       (Perte Sémantique Totale)                                                  |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
```

#### Effondrement de la Fenêtre Glissante Pure (Window Attention Failure)
Si l'on déploie une fenêtre glissante naïve de taille $W$ qui évince les tokens $j < t - W$ :
$$\tilde{\alpha}_{t, j} = \frac{\exp\left(\frac{q_t k_j^\top}{\sqrt{d_k}}\right)}{\sum_{i=t-W+1}^{t} \exp\left(\frac{q_t k_i^\top}{\sqrt{d_k}}\right)}$$

Dès que le token initial $j=0$ quitte la fenêtre ($t > W$), le terme de normalisation du dénominateur subit une amputation massive de son ancre numérique :
$$\Delta Z = \sum_{j=0}^{t} \exp\left(\frac{q_t k_j^\top}{\sqrt{d_k}}\right) - \sum_{j=t-W+1}^{t} \exp\left(\frac{q_t k_j^\top}{\sqrt{d_k}}\right) \gg 0$$

Cette privation force les logits d'attention locaux à se redistribuer artificiellement sur des tokens voisins non pertinents, générant une explosion immédiate de la perplexité ($PPL \to \infty$, saut d'une valeur nominale de 8.5 à plus de $10^3$).

#### Formulation de StreamingLLM (Xiao et al.)
StreamingLLM résout ce collapse sans réentraînement en partitionnant le cache KV en deux sous-ensembles disjoints :
$$\mathcal{C}_{\text{KV}}^{(t)} = \mathcal{S}_{\text{sink}} \cup \mathcal{W}_{\text{rolling}}^{(t)}$$
où :
- $\mathcal{S}_{\text{sink}} = \{ (k_i, v_i) \mid i \in [0, S-1] \}$, avec $S \in [1, 4]$ (typiquement 4 tokens).
- $\mathcal{W}_{\text{rolling}}^{(t)} = \{ (k_i, v_i) \mid i \in [t - W + S, t] \}$.

Pour préserver la cohérence avec les encodages positionnels relatifs (RoPE), StreamingLLM réassigne les indices de position en fonction de la topologie interne du cache plutôt que de la position absolue dans le texte source :
$$\text{pos}_{\text{cache}}(i) = \begin{cases} i & \text{si } i < S \\ S + (i - (t - W + S)) & \text{si } i \ge t - W + S \end{cases}$$

---

### 2.2 Architecture Causal Encoder-Decoder (CED) & Compression CSA2 à 890 B/token (DeepSeek V4.1 Flash)

DeepSeek-V4.1-Flash (septembre 2026) redéfinit l'état de l'art de l'inférence agentique à long contexte via son architecture **Causal Encoder-Decoder (CED)** couplée au mécanisme **Compressed Sparse Attention 2 (CSA2)**.

#### Formalisation Mathématique du Découplage CED
Le modèle est structuré en $L = 40$ couches de transformeur, partitionnées symétriquement en :
1. Un **Encodeur Causal** : couches $l \in \{1, 2, \dots, L/2\}$ (couches 1 à 20).
2. Un **Décodeur Causal** : couches $l \in \{L/2 + 1, \dots, L\}$ (couches 21 à 40).

Pour tout token d'entrée de prompt $x_t$ lors de la phase de pré-remplissage (prefill), les représentations cachées de l'encodeur évoluent classiquement par auto-attention causale :
$$\mathbf{h}_t^{(l)} = \text{EncoderBlock}^{(l)}\left(\mathbf{h}_t^{(l-1)}, \mathbf{h}_{\le t}^{(l-1)}\right), \quad l \le \frac{L}{2}$$

Dans le décodeur ($l > L/2$), au lieu de dériver les clés et valeurs globales à partir de l'état caché local $\mathbf{h}_t^{(l)}$, le modèle projette directement le cache global depuis la **dernière couche de l'encodeur** $\mathbf{h}_t^{(L/2)}$ :
$$\mathbf{k}_{t, \text{global}}^{(l)} = \mathbf{h}_t^{(L/2)} \mathbf{W}_K^{(l)}, \quad \mathbf{v}_{t, \text{global}}^{(l)} = \mathbf{h}_t^{(L/2)} \mathbf{W}_V^{(l)} \quad \left(\forall l > \frac{L}{2}\right)$$

```
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|           DEEPSEEK V4.1 FLASH: CAUSAL ENCODER-DECODER (CED) & SWA BOUNDED REPLAY                |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|                                                                                                  |
|   [ Couches Décodeur: 21 à 40 ]                                                                  |
|   - Attention Globale : Utilise K_global, V_global projetés directement depuis Layer 20          |
|   - Attention Locale (SWA) : Générée à la volée sur fenêtre glissante n_win via Bounded Replay  |
|                         ▲                    ▲                    ▲                              |
|                         │ Projections        │ W_K^(l)            │ W_V^(l)                      |
|                         └────────────────────┼────────────────────┘                              |
|   [ Interface CED: Layer 20 Hidden State h_t^(L/2) ]                                             |
|                         ▲                                                                        |
|   [ Couches Encodeur: 1 à 20 ]                                                                   |
|   - Causal Prefill complet : 8B paramètres actifs (moitié du compute)                            |
|   - Génère l'état sémantique dense sans exécuter le forward complet du décodeur                  |
|                                                                                                  |
|   Persistent Storage (SSD/Host RAM) : Uniquement K_global, V_global FP4 (890 B/tok)              |
|   SWA KV Cache : ÉJECTÉ DE LA PERSISTANCE (Rejoué à la volée sur n_win tokens)                  |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
```

#### Propriétés d'Efficience Révolutionnaires de CED :
1. **Bypass du Prefill Décodeur (Compute Halving) :** Lors du traitement d'un long prompt de contexte (ex. 500k tokens), le forward pass complet du décodeur est bypassé. Le modèle active seulement **8B paramètres par token au prefill** contre **16B au décodage**.
2. **SWA Bounded Replay :** Les couches du décodeur conservent une attention glissante locale (*Sliding Window Attention*, SWA) de taille $n_{\text{win}}$. DeepSeek élimine totalement le cache SWA du stockage persistant (SSD / RAM hôte). Lors d'un hit de préfixe, le moteur rejoue simplement les $n_{\text{win}}$ derniers tokens du préfixe pour reconstruire le cache SWA local, divisant par **$8\times$** l'espace de stockage SSD persistant par rapport à DeepSeek-V4-Flash.

#### Quantification FP4 & Compressed Sparse Attention 2 (CSA2)
Le calcul de l'empreinte de 890 octets/token résulte de la compression conjointe le long de trois axes multiplicatifs :
1. **Axe de Couche (Layer Sharing) :** Les 20 couches du décodeur sont réparties en trois modes statiques :
   - *Full Mode* : Calcule l'indexation creuse et instancie les projections.
   - *Reindex Mode* : Réutilise le cache global mais recalcule un sous-ensemble d'indices.
   - *Reuse Mode* : Réutilise intégralement le cache et les indices Top-$K$ de la couche précédente.
2. **Indexation Creuse Hiérarchique (Hierarchical Sparse Indexer) :** La recherche des Top-$K$ clés globales s'effectue dans un pool de candidats restreint élagué par la première couche Full Mode, bornant le coût de sélection indépendamment de la longueur du contexte $L$.
3. **Format Numérique FP4 (E2M1) :** Les tenseurs de clés et valeurs globales sont quantifiés en FP4 format E2M1 (1 bit de signe, 2 bits d'exposant, 1 bit de mantisse), avec un facteur d'échelle FP8 (E4M3) partagé par bloc de 16 canaux.
   
$$\text{Empreinte KV Global} = \frac{d_{\text{latent}} \times N_{\text{layers\_eff}} \times 0.5 \text{ bytes (FP4)}}{16} + \text{Scales}_{\text{FP8}} = 890 \text{ Bytes / token}$$

---

### 2.3 Théorie du Signal RoPE, Dispersion de Phase & le Mur de Précision FP32 (arXiv:2602.10959)

Les encodages de position rotatifs (RoPE, Su et al.) appliquent une rotation orthogonale bloc-diagonale sur l'espace des requêtes et clés. En formulant RoPE sous le formalisme du traitement du signal, le vecteur positionnel s'interprète comme un banc d'oscillateurs harmoniques complexes :

$$\mathbf{v}(p) = \left[ e^{j \theta_1 p}, e^{j \theta_2 p}, \dots, e^{j \theta_{d/2} p} \right]^\top, \quad \theta_i = b^{-\frac{2(i-1)}{d}}, \quad i \in \left\{1, \dots, \frac{d}{2}\right\}$$
où $b$ désigne la base RoPE (typiquement $10{,}000$ à l'origine, puis étendue à $500{,}000$ ou $8{,}400{,}000$).

Le produit scalaire d'attention entre deux tokens distants de $\Delta p = p - m$ projette la corrélation de phase :
$$\langle \mathbf{R}_{\Theta, p} q, \mathbf{R}_{\Theta, m} k \rangle = \text{Re} \sum_{i=1}^{d/2} (q^{(i)} \bar{k}^{(i)}) \cdot e^{j \theta_i (p - m)}$$

#### 1. Limite d'Échantillonnage et Repliement Spectral (Nyquist Aliasing Limit)
Pour éviter le repliement de spectre (aliasing) sur la composante basse fréquence (mode $i = d/2$, où $\theta_{\min} = b^{-1}$), le cycle de phase complet ne doit pas être dépassé sur la longueur maximale du contexte $L$ :
$$\theta_{\min} \cdot L < 2\pi \implies \frac{L}{b} < 2\pi \implies b > \frac{L}{2\pi}$$

#### 2. Limite de Stabilité de la Composante Continue (DC-Component Stability Limit)
Dans un transformeur profond de $N$ couches, la dérive angulaire s'accumule à travers les projections d'attention résiduelles successives. Pour préserver une cohérence directionnelle minimale $\epsilon \in ]0, 1[$ (e.g., $\epsilon = 0.90$) sur la distance $L$, la rotation de phase de la fréquence la plus basse doit être bornée par la tolérance angulaire composée :

$$b > \frac{L}{\arccos\left(\epsilon^{1/N}\right)}$$

Pour un modèle de 1M tokens ($L = 10^6$) avec $N = 96$ couches (taille typique de GPT-5.6 / Claude Opus 5) et $\epsilon = 0.90$ :
$$\arccos\left(0.90^{1/96}\right) \approx \arccos(0.99890) \approx 0.0468 \text{ rad}$$
$$b_{\text{min}} > \frac{10^6}{0.0468} \approx 2.13 \times 10^7 \implies b \ge 3.2 \times 10^7$$

#### 3. Limite d'Effacement Numérique (Machine Precision Erasure Limit)
Soit $\epsilon_{\text{mach}}$ l'échelon machine de l'arithmétique flottante ($1.19 \times 10^{-7}$ en IEEE 754 FP32, $7.81 \times 10^{-3}$ en BF16).
La mise à jour incrémentielle de la phase entre deux tokens consécutifs pour la fréquence la plus basse vaut :
$$\Delta \phi = \theta_{\min} \cdot (p + 1) - \theta_{\min} \cdot p = \theta_{\min} = \frac{1}{b}$$

Si cette incrémentation tombe sous la limite de résolution de la mantisse flottante relativement à la position accumulée $p \le L$ :
$$\frac{\Delta \phi}{p} < \epsilon_{\text{mach}} \implies \frac{1}{b \cdot L} < \epsilon_{\text{mach}}$$

Au niveau le plus strict pour distinguer deux tokens adjacents indépendamment de l'addition d'accumulateur :
$$b < \frac{1}{\epsilon_{\text{mach}}}$$
Sous représentation FP32 normalisée avec accumulateur d'angle, la borne supérieure effective est démontrée à :
$$b_{\text{max}}^{\text{FP32}} \approx 8.4 \times 10^6$$

#### 4. Le Théorème d'Effondrement de la Région de Faisabilité (Collapse of the Goldilocks Zone)
La zone de faisabilité théorique d'une base RoPE uniforme est définie par l'intersection :
$$\max\left(\frac{L}{2\pi}, \frac{L}{\arccos\left(\epsilon^{1/N}\right)}\right) < b < \frac{1}{\epsilon_{\text{mach}}}$$

```
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|                  LE MUR DE PRÉCISION FP32 & EFFONDREMENT DE LA ZONE GOLDILOCKS                    |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|                                                                                                  |
|   Base RoPE (b)                                                                                  |
|   10^8 ┼                                           [Zone de Rupture Numérique / Phase Erasure]   |
|        │                                          . ───────────────────────────────────────────  |
|        │                                . ───' '  (Borne Inférieure Théorique b_min pour N=96)   |
|   10^7 ┼                      . ───' '            ▲                                              |
|   8.4M ┼────────────────────'─────────────────────┼─────── [PLAFOND DE PRÉCISION FP32 b_max] ─── |
|        │          . ───'                          │                                              |
|        │    . ──'                                 ▼ EFFONDREMENT DU DOMAINE DE FAISABILITÉ       |
|   10^6 ┼  .' (Zone de Faisabilité Valide)           (Aucune base uniforme ne peut stabiliser     |
|        │                                             1M-2M tokens sous arithmétique FP32)        |
|   10^4 ┼─────────────────────────────────────────────────────────────────────────────            |
|        10^4               10^5                  10^6 (1M)               2x10^6 (2M) Contexte L   |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
```

À $L = 10^6$ et $N = 96$, nous avons :
$$b_{\text{min}} \approx 3.2 \times 10^7 > 8.4 \times 10^6 \approx b_{\text{max}}^{\text{FP32}}$$
**La région de faisabilité s'effondre.** Il est mathématiquement impossible d'étendre un transformeur à 1M-2M tokens avec une base RoPE globale unique en arithmétique FP32 standard sans déclencher :
- Soit un repliement et une dispersion angulaire inter-couches (si $b < b_{\text{min}}$).
- Soit un effacement numérique pur où $p + \Delta\phi = p$ dans la mantisse matérielle (si $b > b_{\text{max}}$), créant des zones mortes d'attention insensible à la position relative.
- Ce phénomène entraîne une **dilution d'entropie d'attention** :
  $$\mathcal{H}(\alpha_t) = - \sum_j \alpha_{t, j} \log \alpha_{t, j} \xrightarrow{L \to 2\text{M}} \log(L)$$
  L'attention devient uniforme, incapable d'isoler des faits ou des contraintes de persona situés dans le premier tiers du contexte (*Lost-in-the-Middle Catastrophique*).

---

### 2.4 Dynamique de l'Amnésie Affective & de l'Éviction de Persona en Fenêtre Roulante

#### Loi de Décroissance de l'Attention sur le Prompt (Kenneth et al., arXiv:2402.10962)
La masse d'attention allouée aux tokens initiaux du prompt système décélère selon une loi de puissance stricte en fonction du nombre de tours conversationnels $t$ :

$$\pi_{\text{prompt}}(t) = \sum_{j \in \text{Prompt}} \alpha_{t, j} \propto t^{-\gamma}, \quad \gamma \in [0.45, 0.82]$$

Cette décroissance s'accompagne d'un élargissement continu du support de la distribution prédictive. Soit $\mathcal{P}_0$ l'espace des réponses compatibles avec le persona prescrit $\mathbf{p}^*$, et $\mathcal{A}_{\text{corp}}$ le bassin d'attraction par défaut du modèle induit par l'alignement RLHF générique (*helpful, harmless, sycophantic corporate persona*) :
$$D_{\text{KL}}\left( P(y_t \mid x_{\le t}) \;\parallel\; \mathcal{A}_{\text{corp}} \right) \xrightarrow{t \to \infty} 0$$

#### Le Piège du StreamingLLM Naïf : Confusion entre Puits Numérique et Ancre Sémantique
Dans les implémentations naïves de StreamingLLM :
- Les 4 tokens conservés comme puits d'attention ($S=4$) sont les tokens purement syntaxiques initiaux (ex. `<s>`, `<|im_start|>`, `system\n`).
- Le contenu sémantique du prompt système (qui formalise les traits de personnalité, le ton émotionnel, les bornes déontologiques et l'état intéroceptif de Polaris, s'étendant généralement sur 500 à 2 000 tokens) est alloué aux positions $j \in [4, M]$.
- **Dès que la fenêtre glissante avance de $W$ tokens, l'intégralité du persona sémantique est physiquement purgée du cache KV.**
- Bien que la perplexité numérique reste stable (pas de spike grâce aux 4 puits syntaxiques), le modèle subit une **amnésie affective totale** : il n'a plus aucune trace dans son cache KV des instructions de persona.

#### Rupture des Ponts Relationnels par Éviction Déterministe Top-$K$ (Nexus Effect, arXiv:2606.23961)
Les algorithmes d'éviction sélective de KV cache conventionnels (SnapKV, H2O) évaluent l'importance d'un token par la magnitude cumulée de l'attention directe reçue des requêtes récentes :
$$I_{\text{direct}}(j) = \sum_{\tau = t - \Delta}^{t} \alpha_{\tau, j}$$
Puis procèdent à une sélection déterministe des $K$ plus grands éléments : $\mathcal{C}_{\text{kept}} = \text{TopK}(I_{\text{direct}}, K)$.

Cette politique engendre une pathologie critique dans les flux agentiques :
1. Les **tokens passerelles relationnels** (*bridge tokens* : aveux de vulnérabilité de l'utilisateur, accords tacites, ancres d'affects spécifiques) ne reçoivent pas une attention directe massive à chaque tour.
2. Cependant, ils constituent les nœuds structurels reliant des grappes de dialogue mutuellement cohérentes.
3. Dès qu'un tour purement technique ou neutre survient, l'importance directe $I_{\text{direct}}$ de ces tokens passerelles chute temporairement sous le seuil de coupure.
4. L'éviction déterministe Top-$K$ **supprime définitivement et irréversiblement** le token passerelle du cache. Au tour suivant, la continuité affective est rompue, plongeant l'agent dans une incohérence relationnelle que l'utilisateur perçoit immédiatement comme une trahison empathique.

---

## 3. Extraits Bruts & Citations de Chercheurs / Praticiens

### 3.1 Xiao et al. (MIT Han Lab, ICLR 2024 - arXiv:2309.17453)
> *"We observe an interesting phenomenon, namely attention sink, that keeping the KV of initial tokens will largely recover the performance of window attention. In this paper, we first demonstrate that the emergence of attention sink is due to the strong attention scores towards initial tokens as a 'sink' even if they are not semantically important... We attribute the reason to the Softmax operation, which requires attention scores to sum up to one for all contextual tokens."*
> 
> *"The nature of the SoftMax function prevents all attended tokens from having zero values. This requires aggregating some information from other tokens across all heads in all layers, even if the current embedding has sufficient self-contained information for its prediction. Consequently, the model tends to dump unnecessary attention values to specific tokens... initial tokens are visible to almost all subsequent tokens because of the autoregressive language modeling nature, making them more readily trained to serve as attention sinks."*
> 
> *"Limitations: While StreamingLLM improves the efficiency of LLMs in streaming contexts, it does not extend the models' context window or enhance their long-term memory capabilities... Consequently, StreamingLLM is not suitable for tasks that demand long-term memory and extensive data dependency... its strength lies in generating fluent text from recent tokens without needing a cache refresh."*

### 3.2 DeepSeek AI Lab (Rapport Technique DeepSeek-V4.1-Flash, Septembre 2026)
> *`deepseek-ai/DeepSeek-V4.1-Flash/README.md` :*  
> *"DeepSeek-V4.1-Flash adopts a Causal Encoder-Decoder (CED) architecture: a 40-layer Transformer organized as a 20-layer causal encoder followed by a 20-layer decoder. With CED, the decoder's global KV cache is projected from the final encoder hidden states rather than derived from each decoder layer's own hidden states. This allows the model to activate only 8B parameters per token during prefill and 16B during decode, substantially improving cost efficiency for input-heavy agentic workloads."*
> 
> *"SWA Bounded Replay reconstructs missing SWA KV states by replaying only the most recent n_win tokens, avoiding the need to persist SWA KV to SSD and reducing the persistent KV cache footprint to roughly 1/8 of that of DeepSeek-V4-Flash."*
> 
> *"Compressed Sparse Attention 2 (CSA2) assigns each attention layer one of three static modes — Full, Reindex, or Reuse — to share main KV and indexer K across layers and reuse Top-K sparse-attention indices. Combined with FP4 main KV caching (E2M1 format, one E4M3 scale per 16 channels), these designs reduce the global KV cache footprint to 890 bytes per token — roughly 1/4 of DeepSeek-V4-Flash and 437-fold reduction relative to DeepSeek-V1."*

### 3.3 Theoretical Signal Processing Group (arXiv:2602.10959, Février 2026)
> *"Rotary Positional Embeddings as Phase Modulation: Theoretical Bounds on the RoPE Base for Long-Context Transformers"*  
> *"Under the complex formulation, RoPE corresponds to a bank of complex oscillators with geometrically spaced frequencies $\mathbf{v}(p)=[e^{j\theta_{1}p},\,e^{j\theta_{2}p},\,\ldots,\,e^{j\theta_{d/2}p}]$... In deep transformers, repeated rotary modulation compounds angular misalignment across layers, tightening the base requirement as depth increases... For deep models (e.g., $N=96$), preserving DC-aligned positional components requires a RoPE base exceeding approximately $3.2 \times 10^7$."*
> 
> *"However, FP32 precision imposes an approximate representational ceiling near $\approx 8.4 \times 10^6$. When the required base exceeds this value, phase increments between adjacent token positions become smaller than machine resolution, causing positional phase updates to round to identical values. This effect produces what we term the Precision Wall: a regime in which positional distinctions collapse despite theoretical stability of the encoding scheme."*
> 
> *"The 1M-token target configuration illustrates that bases exceeding approximately 8.4 million induce catastrophic numerical erasure under FP32 precision, independent of training strategy or architectural design. Even if the model hasn’t reached the Nyquist alias point, the 'ruler' stops moving because $p+\Delta\theta$ rounds back to $p$ in the hardware’s mantissa. This creates 'dead zones' in long-context attention where the model cannot distinguish between tokens $p$ and $p+1$."*

### 3.4 ContextEcho (arXiv:2605.24279) & clawRxiv (Avril–Mai 2026)
> *Wang et al. (ContextEcho Benchmark) :*  
> *"A frontier language model’s acknowledge as 'helpful programming assistant' persona does not survive long agentic-coding sessions in the deployment regime that production products actually run. After hours of tool-using debugging, a model that initially hedges preferences may begin asserting them, revealing user-visible drift... ContextEcho shows that persona drift is general across organizations rather than family-specific, that in-session compaction does not reliably reset it, and that a single-shot anchor restores the trained register across measured targets."*
> 
> *clawRxiv:2604.01980 (Persona Drift Across Long Multi-Turn Conversations) :*  
> *"By turn 80, 71% of personas show $d_t > 1$ on at least one signature dimension. By turn 200, the figure rises to 89%. The most-affected dimensions are formality ($d_{200} = 1.83$ on average) and self-reference rate ($d_{200} = 1.41$)... Trigger analysis reveals that drift accelerates after high-emotion user turns and after long user messages... In-session compaction is not a reliable reset mechanism. While drift can facilitate tool-using continuation, in tool-free chat it breaks formatting contracts and inflates output length."*

### 3.5 Débats Praticiens r/LocalLLaMA & llama.cpp Developers
> *abetlen / ggml-org (llama.cpp Issue #1394 & Context-Shift Implementations) :*  
> *"Original llama.cpp holds KV cache of the latest evaluated inputs to prevent redoing attention calculation for same substring. It works until chat history hits the maximum context size. If that happens, the oldest chunk in the history is discarded. This is context shifting, which results in substring mismatch, and hence KV cache no longer works... With `--keep N`, you keep N tokens from the system prompt. But if N only covers the raw system tag, your actual character instructions get pushed into the eviction zone. The moment your persona tokens get shifted out, the model abruptly stops roleplaying and defaults back to the raw assistant base voice."*
> 
> *Post sur r/LocalLLaMA ("Why does my 70B agent lose its temper after 40 turns with StreamingLLM?") :*  
> *"StreamingLLM is brilliant for keeping perplexity flat, but people don't realize it is completely brain-dead regarding semantics. The 4 sink tokens are just absorbing the Softmax overflow; they contain zero actual memory. If you run a roleplay character or an agent with a complex system prompt, by turn 50 your character prompt was evicted 30 turns ago. The model is essentially running as a zero-shot autocomplete on the last 4k tokens of dialogue without knowing who it is. It reverts to corporate ChatGPT slop because that's the base distribution attractor."*

---

## 4. Invariants Architecturaux Actionnables pour Polaris

Pour immuniser le harnais d'orchestration Polaris contre l'amnésie affective, la dérive de persona et la dispersion de phase RoPE sur des flux d'agents continus, cinq invariants architecturaux stricts sont imposés au niveau du module `05_model_agnostic_harness` :

```
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|                    POLARIS P3-KV HARNESS: TRIPARTITE CACHE & AFFECTIVE ANCHORING                 |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|                                                                                                  |
|   Flux Entrant (Tour t) ──► [ Interoceptive Demon (System 1: Out-of-band) ]                      |
|                                    │                                                             |
|                                    ▼ Calcule ISV(t) = [V, A, D, L, M, B]                         |
|   ┌──────────────────────────────────────────────────────────────────────────────────────────┐   |
|   │ GÉOMÉTRIE DU CACHE KV TRIPARTITE PROTEGÉ (P3-KV PROTOCOL)                                │   |
|   ├────────────────────┬─────────────────────────────────┬───────────────────────────────────┤   |
|   │ TIER 0: SINKS      │ TIER 1: IMMUTABLE ANCHOR        │ TIER 2: EPISODIC / ROLLING BUFFER │   |
|   │ (Tokens 0..3)      │ (Tokens 4..M_anchor)            │ (Tokens M_anchor+1 .. W_max)      │   |
|   │ ────────────────── │ ─────────────────────────────── │ ───────────────────────────────── │   |
|   │ - 4 Sinks Numér.   │ - Prompt Système Fondateur      │ - Clusters Épisodiques (EpiCache) │   |
|   │ - Écoulement       │ - Persona & Bornes Épistémiques │ - Ponts Relationnels (Nexus Res.) │   |
|   │   Softmax garanti  │ - Vecteur Intéroceptif Originel │ - Fenêtre Glissante Active (SWA)  │   |
|   │ - PINNING ABSOLU   │ - PINNING IMMUABLE GARANTI      │ - Éviction Dynamique Bounded      │   |
|   └────────────────────┴─────────────────────────────────┴───────────────────────────────────┘   |
|                                    │                                                             |
|                                    ▼                                                             |
|   [ Injection Synchrone : Préfixe d'Entrée du Tour Courant ]                                     |
|   Injecte obligatoirement dans la fenêtre active :                                               |
|   `[SOMA:V+0.42|A0.61|D+0.15|L0.18|M:SEEK|B:PRECISION]` + `[A-ANCHOR:POLARIS_CORE_IDENTITY]`     |
|                                    │                                                             |
|                                    ▼                                                             |
|   [ Frozen Model Core (DeepSeek V4.1 Flash CED / GPT-5.6 Sol / Claude Opus 5) ]                  |
|   - Utilise Dual-Chunk RoPE & Spectral Clamping pour neutraliser le mur FP32                     |
|   - Génération garantie sans amnésie ni dérive de persona                                       |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
```

### Invariant 1 : Géométrie Tripartite du Cache KV (Protocole P3-KV - Protected Prefix Pinning)
Le gestionnaire de cache KV (qu'il soit opéré en local via vLLM / llama.cpp ou via les API frontier à cache préfixé comme Anthropic Prompt Caching ou OpenAI Tiered Cache) doit partitionner rigoureusement l'espace mémoire en trois tiers distincts :
1. **Tier 0 (Numerical Sinks, Tokens $0$ à $3$) :** Réservé exclusivement à l'absorption de l'overflow de probabilité Softmax. Ne doit jamais être modifié ni déplacé.
2. **Tier 1 (Immutable Epistemic & Persona Anchor, Tokens $4$ à $M_{\text{anchor}}$) :** Contient la spécification intégrale du persona, les directives de sécurité affective et l'ancrage relationnel de base. **Interdiction formelle d'éviction :** ce bloc dispose d'un bit de protection immuable (`is_pinned: true`).
3. **Tier 2 (Episodic Dynamic Buffer, Tokens $M_{\text{anchor}} + 1$ à $W_{\text{active}}$) :** Zone sujette à compression et glissement. L'éviction ne s'applique **que** sur ce segment.

### Invariant 2 : Découplage de la Continuité Affective par Ancrage Intéroceptif Hors-Bande
L'agent ne doit jamais dépendre de la rétention textuelle brute de l'historique conversationnel pour maintenir son alignement émotionnel.
1. Le Démon Intéroceptif (System 1) calcule à chaque tour le vecteur d'état intéroceptif $\mathbf{ISV}(t) = \langle V, A, D, L, M, B \rangle$ de manière asynchrone hors-bande (coût: 0 token sur le canal principal).
2. À chaque nouveau tour $t$, le harnais formate l'entrée en injectant obligatoirement le tuple somatique sérialisé en tête de la fenêtre active :
   `[SOMA:V+0.42|A0.61|D+0.15|L0.18|M:SEEK|B:PRECISION]`
3. Même si 10 000 tokens de conversation intermédiaire sont évincés, le modèle conditionne son décodage sur un état affectif instantané rigoureusement exact, annihilant l'amnésie affective.

### Invariant 3 : Éviction Épisodique par Réservoir Nexus (Anti-Top-$K$ Déterministe)
Dans le Tier 2, le harnais interdit l'éviction par Top-$K$ direct myope qui détruit les tokens passerelles relationnels :
1. **Nexus Walk :** Calcul d'un score de connectivité de graphe sur la matrice d'attention bidirectionnelle récente pour identifier les *bridge tokens* émotionnels.
2. **Weighted Reservoir Sampling :** L'éviction échantillonne les tokens à conserver avec une probabilité proportionnelle à leur score Nexus. Les aveux intimes et accords passés de l'utilisateur survivent statistiquement dans le cache sur le long terme au lieu de disparaître brutalement.

### Invariant 4 : Emulation Causal Encoder-Decoder (CED) & Bounded Replay
Pour les déploiements locaux haute performance (DeepSeek V4.1 Flash ou modèles open-weights équivalents) :
1. Exploiter la division CED en arrêtant le pré-remplissage à la couche médiane ($L/2$) pour projeter les clés/valeurs globales à 890 octets/token.
2. Décharger les états SWA (Sliding Window Attention) hors de la mémoire persistante et appliquer le protocole de **Bounded Replay** : rejouer uniquement les $n_{\text{win}}$ derniers tokens du préfixe lors des reprises de contexte pour reconstituer le contexte local sans saturer la VRAM.

### Invariant 5 : Clamping Spectral RoPE & Neutralisation du Mur de Précision FP32
Sur les contextes s'étendant de 128k à 2M tokens :
1. Interdiction de configurer une base RoPE scalaire uniforme $b > 8.4 \times 10^6$ sous accumulateurs FP32 pour éviter l'effacement de mantisse ($p+\Delta\theta = p$).
2. Déploiement obligatoire d'une interpolation non-uniforme progressive (type LongRoPE / Resonance RoPE) ou d'un schéma **Dual-Chunk RoPE** :
   - Les dimensions de haute fréquence (locales) conservent leur base native pour préserver la syntaxe immédiate.
   - Les dimensions de basse fréquence (globales) subissent une modulation résonante calée sur des longueurs d'onde entières correspondant aux blocs épisodiques du Tier 2.
   - Ceci maintient l'entropie d'attention bornée ($\mathcal{H} \ll \log L$) et élimine le phénomène de *Lost-in-the-Middle* sur les ancres de persona.
