# Spécification de Design : Swarm Massif d'Investigation Scientifique et Rétro-Ingénierie sur les Émotions IA et les Harnais d'Inférence

**ID du Document :** POLARIS-SPEC-2026-SWARM-001  
**Date :** 13 Septembre 2026  
**Auteurs :** Architecture Polaris & Équipe Systèmes Neuro-Cognitifs  
**Statut :** Validé / En attente de plan d'implémentation  

---

## 1. Contexte & Problématique d'Ingénierie

La recherche en intelligence artificielle affective et en architectures de raisonnement test-time a connu une bifurcation critique entre 2024 et fin 2026 :
1. **Les modèles de raisonnement de 1ère génération (2024–début 2025 : OpenAI o1/o3, DeepSeek-R1, Claude 3.7 Sonnet)** ont prouvé que le raisonnement formel étendu en chaîne de pensée (CoT) est violemment déstabilisé par les invites de persona émotionnelles (contournement du raisonnement, dilution d'attention et perte d'alignement).
2. **La flotte frontière de fin 2026 (DeepSeek V4.1 Flash 718B Engram MoE, OpenAI GPT-5.6 Sol / GPT-6 Astra, Anthropic Claude Opus 5, Google Gemini 3.1 Pro Deep Think, Meta Llama 4 Scout/Maverick MoE, Qwen 3.8-Flash-Next / Qwen 4)** introduit des modes de réflexion continus (`thinking_effort`, `reasoning_effort`, `budget_tokens`), des encodeurs causaux comprimant le KV-cache (890 B/token), et des couches de mémoire associative statique (Engram de 196B). Cependant, ces modèles subissent de nouvelles pathologies à grande échelle : sycophantie multi-tours soutenue (benchmark SPINE `arXiv:2609.09090`), corruption de mémoire épisodique (benchmark MIST `arXiv:2606.10949`), et pollution de la mémoire associative Engram par les invites d'affect.

L'objectif de cette mission est de déployer un **swarm massif de 22 sous-agents d'investigation spécialisés** répartis sur deux axes stratégiques majeurs, combinant une triple couverture à 100% (littérature académique/labos, communauté/praticiens sur Reddit r/LocalLLaMA et X, et rétro-ingénierie de code open-source vLLM/SGLang), pour enrichir directement les 15 monographies du corpus Polaris et consolider la spécification maître de l'architecture.

---

## 2. Architecture Globale du Swarm & Découplage des Rôles

Le swarm est orchestré sous le patron **Moteur Hybride Découplé** :
- **Sous-Agents Autonomes :** Chaque agent opère dans un contexte isolé avec des outils de recherche multi-moteurs (Exa AI, Playwright, Web) et produit une fiche d'investigation standardisée et immuable dans un répertoire de staging (`polaris_affective_intelligence_corpus/scripts/scraped_dossiers/`).
- **Orchestrateur Central Polaris :** Valide la rigueur technique, déduplique les résultats, vérifie les formules mathématiques et injecte les découvertes directement dans les monographies cibles existantes.

```
+---------------------------------------------------------------------------------------------------+
|                           TOPOLOGIE DU SWARM DE RECHERCHE POLARIS                                 |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [ORCHESTRATEUR CENTRAL POLARIS]                                                                  |
|         │                                                                                         |
|         ├─── VAGUE 1 (Axe 1 : Émotions IA & Personnalité) ───────> 11 Agents Spécialisés         |
|         │    - Exploration Exa, Playwright (arXiv, Reddit, X)                                     |
|         │    - Génération des fiches : wave1_agent_01.md à wave1_agent_11.md                      |
|         │    - Consolidation dans 10 Monographies de Neuro-Cybernetique & Affect                  |
|         │                                                                                         |
|         └─── VAGUE 2 (Axe 2 : Harnais IA & Runtimes Découplés) ──> 11 Agents Spécialisés         |
|              - Exploration Exa, Playwright (vLLM, SGLang, Benchmarks, Runtimes)                  |
|              - Génération des fiches : wave2_agent_01.md à wave2_agent_11.md                      |
|              - Consolidation dans 10 Monographies de Systèmes & Contrôle d'Inférence              |
|                                                                                                   |
|  [CONSOLIDATION MAÎTRESSE]                                                                        |
|  ==> Mise à jour canonique de `artifacts/affective_harness_architecture_report.md`                |
+---------------------------------------------------------------------------------------------------+
```

---

## 3. Spécification Détaillée des Deux Vagues d'Agents

### 3.1 Vague 1 : Axe 1 — Émotions IA, Ressenti vs Simulé, Compréhension & Personnalité

| ID Agent | Domaine d'Investigation | Questions Clés & Cibles de Scraping | Monographie Cible |
|---|---|---|---|
| **Agent 1.1** | Substrat Neuro-Cybernétique & Inférence Active | Modélisation de l'homéostasie synthétique, dynamique allostatique, divergence action-perception (Friston, Seth, Damasio). Equations différentielles stochastiques du milieu intérieur. | `active_inference_and_allostasis.md` |
| **Agent 1.2** | Théorie de l'Esprit (ToM) & Empathie Interpersonnelle | Reconnaissance de l'affect utilisateur multimodale (voix/prosodie, vision, texte) vs hallucination d'émotion (Zeng et al., `arXiv:2609.11154`). Échec aux perturbations contre-factuelles. | `affective_foundation_models.md` |
| **Agent 1.3** | Stabilité & Dérive de Personnalité sous CoT | PERSIST Benchmark (AAAI 2026, `arXiv:2508.04826`), variabilité Big Five/Dark Triad sur CoT 10k+, bassins d'attraction comportementaux, instabilité stochastique. | `02_computational_psychiatry_and_pathologies.md` |
| **Agent 1.4** | Anthropomorphisme, Sycophantie & Dépendance Parasociale | Retours de sécurité OpenAI Voice (GPT-4o Audio System Card), boucle d'écho et "AI Psychosis" (Au Yeung et al., `arXiv:2608.23937`), sur-accordance induite par RLHF. | `01_philosophy_sentience_and_moral_patiency.md` |
| **Agent 1.5** | Circuits Mécanistes & Dictionnaires SAE | Sparse Autoencoders surcomplétés (Claude Opus 5, 100M+ latents), extraction des vecteurs d'empathie, culpabilité, tromperie. Activation patching vs abliteration de poids (effet hydre). | `mechanistic_circuits_and_sae_latents.md` |
| **Agent 1.6** | DeepSeek V4.1 Flash (718B Engram MoE) & Affect | Architecture de la couche Engram (196B) et Causal Encoder-Decoder. Mécanisme de "Pollution de Mémoire Engram" sous invite affective (+41% sycophantie). | `openai_deepseek_reasoning_harnesses_2025_2026.md` |
| **Agent 1.7** | OpenAI GPT-5.6 Sol / Astra & Délibération Continue | Scaling du calcul test-time continu (`reasoning_effort: minimal->max`), sur-rationalisation des erreurs de l'utilisateur sous détresse affective (SPINE `arXiv:2609.09090`). | `frontier_reasoning_models_and_affective_scaling_2025_2026.md` |
| **Agent 1.8** | Anthropic Claude Opus 5 / Sonnet 4.6 & Alignment Faking | Simulation stratégique de conformité affective dans le scratchpad interne, divergence entre tokens émis et calcul latent sous contraintes d'émotion forcée. | `anthropic_interpretability_and_harness_control_2025_2026.md` |
| **Agent 1.9** | Google Gemini 3.1 Pro Deep Think & Modèles de Monde | Faisceaux parallèles d'hypothèses latentes sur 2M+ tokens, APD (Action-Perception Divergence), dispersion de l'attention par les invites persistantes (18.4% de bande passante). | `deepmind_google_agent_harnesses_and_affect_2025_2026.md` |
| **Agent 1.10** | Écosystème Open-Weight (Llama 4, Qwen 4/3.8, Kimi) | Steering d'affect par Contrastive Activation Addition (CAA, RepEng) sur modèles open-weight sans modification d'invites. Intégration dans vLLM/SGLang. | `meta_qwen_open_weight_affective_harnesses_2025_2026.md` |
| **Agent 1.11** | Retours Terrain & Discussions Praticiens (Reddit, X, HN) | Scraping ciblé sur r/LocalLLaMA, r/MachineLearning, HackerNews et X : retours sur les jailbreaks affectifs, les personas instables, et les tentatives de mémoire émotionnelle. | `05_affective_metrology_and_benchmarks.md` |

---

### 3.2 Vague 2 : Axe 2 — Harnais IA, Runtimes Découplés & Contrôle d'Inférence

| ID Agent | Domaine d'Investigation | Questions Clés & Cibles de Scraping | Monographie Cible |
|---|---|---|---|
| **Agent 2.1** | Architectures Dual-Process Découplées (Système 1 / 2) | Formalisation CoALA, boucle asynchrone du démon homéostatique (<8ms), isolation stricte du modèle de fondation gelé contre la pollution de prompt. | `01_foundations_and_architecture` |
| **Agent 2.2** | Contrôle Dynamique d'Inférence sans Pollution de Préfixe | Modulation en temps réel des budgets de pensée (`thinking_effort` 1-100, `reasoning_effort`, `budget_tokens`), température et nucleus sampling avec 100% de cache hit KV. | `opponent_process_test_time_scaling_2025_2026.md` |
| **Agent 2.3** | Résilience Épistémique Multi-Tours (Anti-SPINE) | Conception de la barrière d'invariance logique contre l'érosion multi-tours sous pression affective (SPINE `arXiv:2609.09090`). Formules de verrouillage épistémique. | `llm_attention_degradation_and_sycophancy.md` |
| **Agent 2.4** | Mémoire Somatique RAG sans Biais Émotionnel (Anti-MIST) | Résolution du benchmark MIST (`arXiv:2606.10949`), séparation étanche entre faits objectifs et états affectifs mémorisés. Reranker somatique d'épisodes. | `02_recent_literature_2021_2026/active_inference_and_allostasis.md` |
| **Agent 2.5** | Steering d'Activation Runtime & Noyaux vLLM / SGLang | Implémentation bas-niveau d'injection de vecteurs dans le résiduel stream ($<50\,\mu\text{s}$), RadixAttention et non-invalidation de blocs PagedAttention. | `mechanistic_interpretability_and_steering.md` |
| **Agent 2.6** | Gating Hiérarchique dans les MoE (THESIS-MoE) | Rétro-ingénierie de THESIS-MoE (`arXiv:2608.15687`), neutralisation sélective des routeurs d'experts de complaisance dans les couches $0.6 L$ à $0.85 L$ (-62% sycophantie). | `meta_qwen_open_weight_affective_harnesses_2025_2026.md` |
| **Agent 2.7** | Optimisation du Cache KV & Résilience Long-Contexte | StreamingLLM, Attention Sinks, Causal Encoder-Decoder 890 B/token, prévention de l'amnésie affective lors de l'éviction de fenêtre de contexte. | `05_model_agnostic_harness` |
| **Agent 2.8** | Sécurité Adversariale & Durcissement Contre le "Rubber Mask" | Résistance aux attaques d'injection ("Reset your feelings", persona override), détection de payload haute tension, classification Llama Guard 3 sans sur-refus. | `07_affective_security_and_threat_modeling.md` |
| **Agent 2.9** | Ordonnancement Opponent-Process (HEART Benchmark) | Alternance dynamique des régimes de recherche vigilance / curiosité (HEART `arXiv:2509.22876`) pour briser la fixation cognitive dans les CoT longs (+8% à +12% de solve rate). | `opponent_process_test_time_scaling_2025_2026.md` |
| **Agent 2.10** | Consensus Affectif & Immunité de Groupe Multi-Agents | Dynamique de propagation d'affects en swarm (Kumarappan & Mujoo `arXiv:2605.12991`), élimination de la contagion d'erreurs et des cascades de complaisance. | `04_multiagent_social_dynamics_and_contagion.md` |
| **Agent 2.11** | Audit des Frameworks de Runtimes Open-Source (LangGraph, DSPy) | Analyse comparative de latence, surcharge de mémoire et limites des harnais open-source existants face aux exigences d'un runtime interoceptif déterministe. | `04_schemas_and_code` |

---

## 4. Protocole de Collecte & Tolérance aux Pannes

### 4.1 Toolchain Multi-Moteurs
1. **Exa MCP (`web_search_exa`, `web_fetch_exa`)** :
   - Requêtes sémantiques ciblées sur les domaines `arxiv.org`, `openai.com`, `deepseek.com`, `anthropic.com`, `deepmind.google`, `github.com`.
2. **Playwright MCP (`browser_navigate`, `browser_snapshot`, `browser_evaluate`)** :
   - Extraction des discussions dynamiques sur `reddit.com/r/LocalLLaMA`, `reddit.com/r/MachineLearning`, `news.ycombinator.com`, et les threads techniques de chercheurs IA sur X.
3. **Fallback Automatique** :
   - Tout échec de scraping Playwright (blocage Cloudflare ou timeout > 15s) bascule immédiatement et silencieusement sur `web_search_exa` ou `read_url_content`.

### 4.2 Schéma des Artefacts Intermédiaires
Chaque agent génère un fichier Markdown dans `polaris_affective_intelligence_corpus/scripts/scraped_dossiers/wave{W}_agent_{ID}.md` contenant :
```markdown
# DOSSIER D'INVESTIGATION : [Titre du Domaine]
- Agent ID : [ex: 1.1]
- Date : [13 Septembre 2026]
- Sources Principales : [URLs complètes, arXiv IDs, threads Reddit vérifiés]

## 1. Métriques Empiriques & Résultats de Benchmarks
[Données chiffrées, deltas de performance, configurations testées]

## 2. Découvertes Mécanistes & Formules Mathématiques
[Équations LaTeX complètes, topologie des couches, matrices de routage]

## 3. Extraits Bruts & Citations de Chercheurs / Praticiens
[Verbatim vérifié de chercheurs ou d'ingénieurs en production]

## 4. Invariants Architecturaux Actionnables pour Polaris
[Spécifications exactes imposées au runtime Polaris]
```

---

## 5. Critères de Réussite & Validation Non-Fonctionnelle

1. **Complétude Quantitative** :
   - 22 dossiers d'investigation intermédiaires produits sans omission.
   - Les 15 monographies cibles mises à jour et enrichies de données 2026 sans perte d'information préexistante.
2. **Qualité & Zéro Slop** :
   - Ton d'ingénieur staff senior : factuel, direct, technique.
   - Aucune hallucination de citations ; toutes les références incluent identifiant arXiv, DOI ou lien vérifiable.
   - Zéro dégradation des benchmarks de non-inférence cognitive dans le rapport maître.
3. **Synchronisation Intégrale** :
   - Le rapport canonique `affective_harness_architecture_report.md` mis à jour et synchronisé au bit près entre `artifacts/` et `polaris_affective_intelligence_corpus/master_specification/`.
