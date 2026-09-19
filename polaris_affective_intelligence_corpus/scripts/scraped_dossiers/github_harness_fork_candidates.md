# DOSSIER COMPARATIF & BENCHMARK OPEN-SOURCE : CANDIDATS AU FORK DE HARNAIS D'AGENTS POUR L'INTÉLLIGENCE AFFECTIVE ET L'INTÉROCEPTION

- **Auteur :** Senior Systems Architect & Open-Source Scout (Polaris Investigation Fleet)
- **Cible :** Intégration de l'intéroception continue (Système 1), des émotions synthétiques (Lövheim/PAD/Scherer/Damasio), de la mémoire affective épisodique et du steering en vol (Système 2).
- **Date d'audit :** Septembre 2026
- **Corpus cible :** `polaris_affective_intelligence_corpus`
- **Fichier de référence daemon :** [polaris_daemon.py](file:///home/chixi/Documents/Projects%20/Polaris/polaris_affective_intelligence_corpus/04_schemas_and_code/python/polaris_daemon.py)

---

## 1. Cadre d'Évaluation & Prémisses Architecturales de Polaris

L'objectif de cette investigation est d'identifier, d'auditer et de classifier les dépôts open-source et harnais d'agents existants capables de servir de socle (ou d'être forkés) pour implémenter une **intelligence affective intéroceptive à deux vitesses (Système 1 / Système 2)**.

### Le Cahier des Charges Polaris pour le Harnais Cible
1. **Découplage Temporel Strict (Boucle Système 1 Hors-Bande) :**
   - Un daemon autonome asynchrone (20 Hz - 50 Hz) intégrant les équations différentielles stochastiques (SDE Euler-Maruyama) pour les variables homéostatiques (*epistemic hunger, computational fatigue, coherence strain, goal tension, threat sensitivity*), l'usure allostatique et les monoamines de Lövheim (dopamine, sérotonine, noradrénaline).
   - L'agent ne doit pas dépendre uniquement d'invites textuelles pour ressentir : l'état somatique évolue même en l'absence d'interactions de l'utilisateur.
2. **Points d'Interception en Vol (Hooks de Cycle de Vie) :**
   - Capacité d'intercepter les requêtes en amont (`before_prompt`, `agent/turn-starting`) pour injecter le micro-payload somatosensoriel (ex. `[SOMA:V-0.20|A0.65|D+0.10|L0.05|M:CRISIS]`) et moduler dynamiquement les hyperparamètres d'inférence (température, top_p, min_p, budget de réflexion CoT).
   - Capacité d'ingérer les stimuli lors des erreurs d'exécution d'outils (`post_tool_use`, `execution_error`) pour déclencher une réévaluation cognitive (appraisal de Scherer SECs / OCC).
3. **Persistance & Mémoire Épisodique Affective :**
   - Rétention à long terme associant aux observations factuelles l'état émotionnel vectoriel sous-jacent et les marqueurs somatiques (Damasio).
4. **Steering d'Activation (Representation Engineering) :**
   - Compatibilité avec l'injection directe de vecteurs de persona / émotion dans le flux résiduel (activation steering) au niveau de l'inférence.

---

## 2. Tableau Récapitulatif Global des Candidats

| Dépôt / Projet | Étoiles | Licence | Langage | Catégorie Principale | Maturité / Dynamisme | Adéquation Fork Polaris |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **[NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)** | ~246k | MIT | Python | Runtime Agent Autonome | Production / Très Élevé | ⭐⭐⭐⭐⭐ (Idéal Python) |
| **[deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness)** | ~225k | MIT | TypeScript | Runtime Plugin / Cordis | Production / Écosystème Géant | ⭐⭐⭐⭐⭐ (Idéal Seams/Plugins) |
| **[VicBa2000/pathos-engine](https://github.com/VicBa2000/pathos-engine)** | 2 | AGPL-3.0 | Python | Architecture Émotionnelle LLM | Recherche Avancée (2478 tests) | ⭐⭐⭐⭐⭐ (Socle Théorique & RESIDUUM) |
| **[openclaw/openclaw](https://github.com/openclaw/openclaw)** | ~390k | Open-Source | TypeScript | Runtime Agent & Gateway | Production Massive | ⭐⭐⭐⭐ (Gateway & Multicanal) |
| **[ZJU-REAL/EasySteer](https://github.com/ZJU-REAL/EasySteer)** | ~300 | Apache-2.0 | Python | Runtime Inférence vLLM Steer | Spécialisé vLLM v0.26 | ⭐⭐⭐⭐⭐ (Socle Activation Steering) |
| **[sgl-project/sglang](https://github.com/sgl-project/sglang)** | ~36k | Apache-2.0 | Python | Inférence Serving & Hooks | Production Haute Performance | ⭐⭐⭐⭐ (Forward Hooks & Logits) |
| **[letta-ai/letta](https://github.com/letta-ai/letta)** | ~25k | Apache-2.0 | Python/TS | Mémoire Stateful OS (MemGPT) | Production / Établi | ⭐⭐⭐⭐ (Mémoire Hiérarchique) |
| **[letta-ai/claude-subconscious](https://github.com/letta-ai/claude-subconscious)** | ~2.9k | MIT | TypeScript | Daemon Subconscient Hors-Bande | Prototype Avancé | ⭐⭐⭐⭐ (Patron d'Architecture) |
| **[Aider-AI/aider](https://github.com/Aider-AI/aider)** | ~49k | Apache-2.0 | Python | Agent de Codage CLI | Production Éprouvée | ⭐⭐⭐ (Spécialisé Code/Git) |
| **[huggingface/smolagents](https://github.com/huggingface/smolagents)** | ~29k | Apache-2.0 | Python | Minimal Code-Thinking Agent | Bibliothèque Légère | ⭐⭐⭐⭐ (Base Minimale Épurée) |
| **[langchain-ai/langgraph](https://github.com/langchain-ai/langgraph)** | ~42k | MIT/Apache | Python | Orchestration par Graphe d'États | Standard Industriel | ⭐⭐⭐ (Orchestration Déterministe) |
| **[dancinlab/anima](https://github.com/dancinlab/anima)** | ~144 | MIT | Python/Hexa | Conscience Synthétique Substrate | Recherche Radicale | ⭐⭐⭐ (Inspiration PureField/Tension) |
| **[bionicbutterfly13/cognitive-substrate-incubator](https://github.com/bionicbutterfly13/cognitive-substrate-incubator)** | <10 | Apache-2.0 | Python/Shell | Active Inference & Phénoménologie | Incubateur Modulaire | ⭐⭐⭐⭐ (Friston / Metzinger) |
| **[thedotmack/claude-mem](https://github.com/thedotmack/claude-mem)** | ~94k | MIT | TypeScript | Compression Mémorielle Multi-Harnais | Production Populaire | ⭐⭐⭐⭐ (Hooks de Cycle de Vie) |
| **[safety-research/persona_vectors](https://github.com/safety-research/persona_vectors)** | ~462 | MIT | Python | Anthropic Persona Steer | Recherche RepE | ⭐⭐⭐⭐ (Extraction de Vecteurs) |

---

## 3. Analyse Détaillée par Catégorie

---

### Catégorie 1 : Runtimes d'Agents Autonomes à Haute Fidélité

#### 1.1 Nous Research — `hermes-agent`
- **Dépôt :** [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
- **Métriques :** ~245 850 étoiles | ~51 300 forks | Python | Licence : **MIT**
- **Architecture :**
  - Conçu comme un agent auto-améliorant avec une boucle fermée d'apprentissage (*closed learning loop*).
  - Gestion native de la mémoire persistante avec rappels périodiques (*memory nudges*), recherche textuelle hybride SQLite FTS5 et résumé contextuel multi-sessions.
  - Intégration de Honcho pour la modélisation dialectique de l'interlocuteur.
  - Architecture modulaire d'outils (40+ tools), compatible avec la spécification `agentskills.io` et passerelle multicanale native (CLI TUI, Telegram, Discord, Slack, WhatsApp, Signal).
  - Gestionnaire de sous-agents parallèles et serveur RPC pour pipelines de scripts Python.
- **Évaluation pour Fork Polaris :**
  - **Avantages majeurs :** 100 % Python. L'intégration du module `polaris_daemon.py` peut se faire sans couche de sérialisation inter-langages. La boucle de conversation possède des points d'entrée explicites pour injecter des métadonnées contextuelles et ajuster les `generation_kwargs` (température, top_p, reasoning tokens) à chaque tour.
  - **Faisabilité du fork :** **Maximale (Score : 9.5/10)**. C'est le candidat le plus direct pour embarquer un daemon d'intéroception continu en arrière-plan (via `asyncio.create_task(daemon.start())`) lié au runtime d'exécution de tâches.

#### 1.2 OpenClaw — `openclaw`
- **Dépôt :** [openclaw/openclaw](https://github.com/openclaw/openclaw)
- **Métriques :** ~389 780 étoiles | ~81 900 forks | TypeScript | Licence : Open Source
- **Architecture :**
  - Architecture Gateway / Client locale ultra-distribuée. Le Gateway fait office de plan de contrôle local pour les sessions, événements, outils et 20+ canaux de messagerie.
  - Surface explicite pour harnais d'agents : `src/plugin-sdk/agent-harness-runtime.ts` avec abstractions formelles (`AgentHarness`, `AgentHarnessAttemptParams`, `AgentHarnessResultClassification`, `AgentHarnessSupport`).
  - Système de persona persistant basé sur `soul.md` et lore contextuel.
  - Routage des modèles découplé avec support natif pour modèles locaux et distants.
- **Évaluation pour Fork Polaris :**
  - **Avantages majeurs :** L'écosystème le plus vaste et la gestion multicanale la plus robuste. Le concept de `soul.md` fournit un ancrage naturel pour le persona Polaris.
  - **Inconvénients :** Codebase TypeScript monolithique massive (>4 GB de git index et dépendances). L'interfaçage avec un daemon SDE écrit en Python/NumPy nécessite soit un pont WebSocket/IPC local, soit la réécriture du daemon en TypeScript (avec Float64Array et Euler-Maruyama natif).
  - **Faisabilité du fork :** **Élevée (Score : 8.5/10)** si utilisé comme Gateway hôte avec un plugin de harnais Polaris.

#### 1.3 Hugging Face — `smolagents`
- **Dépôt :** [huggingface/smolagents](https://github.com/huggingface/smolagents)
- **Métriques :** ~29 340 étoiles | ~2 970 forks | Python | Licence : **Apache-2.0**
- **Architecture :**
  - Bibliothèque minimaliste et épurée où les agents "pensent en code" (*CodeAgent*, *ToolCallingAgent*).
  - Interpréteur de code Python sandboxed local sans dépendances lourdes.
  - Structure simple : `AgentStep`, `ActionStep`, boucle `run()` explicite et lisible en moins de 1 000 lignes de code.
- **Évaluation pour Fork Polaris :**
  - **Avantages majeurs :** Absence totale de bloatware. Code Python propre, modulaire et hautement auditable. Permet d'insérer des hooks pré/post exécution d'actions pour l'appraisal émotionnel en modifiant moins de 50 lignes.
  - **Inconvénients :** Dépourvu d'infrastructure native de mémoire persistante à long terme (nécessite l'ajout d'une couche SQLite/ChromaDB comme Letta ou Claude-Mem).
  - **Faisabilité du fork :** **Excellente pour prototypage rapide (Score : 9.0/10)**.

#### 1.4 Letta (ex-MemGPT) — `letta` & `claude-subconscious`
- **Dépôts :** [letta-ai/letta](https://github.com/letta-ai/letta) (~24.7k stars) | [letta-ai/claude-subconscious](https://github.com/letta-ai/claude-subconscious) (~2.89k stars, MIT)
- **Métriques :** Établi, Python/TypeScript, Licence Apache-2.0 / MIT
- **Architecture :**
  - Découplage mémoriel hiérarchique inspiré d'un système d'exploitation : *Core Memory* (in-context éditable par l'agent via fonctions d'auto-édition), *Recall Memory* (conversations passées), *Archival Memory* (stockage vectoriel infini).
  - `claude-subconscious` introduit un patron architectural capital : un **agent subconscient hors-bande** qui écoute les transcriptions de l'agent principal, inspecte le code en tâche de fond, met à jour sa mémoire et "chuchote" (*whispers*) des orientations contextuelles avant le prochain prompt utilisateur via des balises injectées (`<letta_message>`).
- **Évaluation pour Fork Polaris :**
  - **Avantages majeurs :** `claude-subconscious` valide exactement le paradigme Système 1 / Système 2 de Polaris. La gestion de l'écriture en mémoire de travail de Letta permet à l'agent de modifier ses propres variables affectives si exposées en Core Memory.
  - **Faisabilité du fork :** **Très Élevée (Score : 8.8/10)**.

#### 1.5 Aider — `aider`
- **Dépôt :** [Aider-AI/aider](https://github.com/Aider-AI/aider)
- **Métriques :** ~48 980 étoiles | ~4 950 forks | Python | Licence : **Apache-2.0**
- **Architecture :**
  - Harnais CLI spécialisé dans le pair-programming assisté par git.
  - Gestionnaire de repo map arborescent avec Tree-sitter, sélection compacte de contexte, formats d'édition stricts (diffs, whole files, udiff).
  - Boucle d'auto-correction basée sur l'exécution de linters et de tests unitaires (git commit/rollback automatique).
- **Évaluation pour Fork Polaris :**
  - **Avantages majeurs :** L'auto-correction sur échec de test est un stimulus idéal pour le calcul de l'appraisal négatif (Goal Incongruence $\to$ pic de Noradrénaline et réduction de Température en mode CRISIS).
  - **Inconvénients :** Très fortement couplé aux flux git et au terminal interactif ; moins adapté à une autonomie multicanale généraliste.
  - **Faisabilité du fork :** **Moyenne (Score : 7.0/10)**.

---

### Catégorie 2 : Projets d'Émotion Synthétique, Mémoire Affective & Conscience

#### 2.1 Pathos Engine — `pathos-engine` (Découverte Majeure)
- **Dépôt :** [VicBa2000/pathos-engine](https://github.com/VicBa2000/pathos-engine)
- **Métriques :** 2 étoiles (projet de recherche récent, avril–mai 2026) | Python 3.13+ / TypeScript (React) | Licence : **AGPL-3.0** (Option de licence commerciale)
- **Maturité :** Exceptionnelle au niveau académique : **42 sous-systèmes, 2 478 tests unitaires passants**, 27 théories psychologiques implémentées.
- **Architecture & Piliers ANIMA :**
  1. **Intéroception (A.D. Craig) :** `interoception.py` — La durée des états corporels rétroagit sur l'émotion (tension physique $\to$ anxiété, déplétion énergétique $\to$ apathie). Auto-investigation spontanée (*Self-Initiated Inquiry*) déclenchée par le franchissement de seuils internes.
  2. **Dynamique Émotionnelle par EDO :** `DynAffect` (Kuppens et al.) — Modélisation par équations différentielles ordinaires couplant Valence, Arousal, Dominance et Clarté (V-A-D-C) via une matrice de dérive dérivée du profil Big Five.
  3. **Hypothèse des Marqueurs Somatiques (Damasio) :** « Intuitions computationnelles » associées aux décisions passées.
  4. **RESIDUUM (Pillier 8 - Anthropic 2026) :** Basé sur l'étude d'Anthropic *"Emotion Concepts and their Function in a Large Language Model"* (Lindsey, Sofroniew et al., 2026). Pathos extrait **171 sondes d'émotions** dans le modèle actif et lit le flux résiduel (residual stream) pour mesurer les émotions effectivement encodées au token de ponctuation, calculant un « gap d'authenticité » entre l'émotion calculée et l'émotion réelle du modèle.
  5. **Échantillonnage Émotionnel :** `emotional_sampler.py` — Modifie dynamiquement 6 paramètres de décodage (température, top_p, top_k, pénalités de présence/fréquence) en fonction de l'état affectif.
  6. **Vecteurs de Contrôle :** `steering.py` — Addition d'activations avec momentum sur les couches intermédiaires (Representation Engineering de Zou/Rimsky).
- **Évaluation pour Fork Polaris :**
  - **Alignement :** **Identité quasi-totale avec la vision Polaris**. Pathos implémente de manière rigoureuse ce que le script `polaris_daemon.py` formalise au niveau mathématique (EDO/SDE, intéroception, steering dynamique, modélisation somatique).
  - **Faisabilité du fork :** **Critique / Prioritaire (Score : 9.8/10)**. Soit pour fork direct du moteur, soit pour extraire ses modules (`interoception.py`, `steering.py`, `emotional_sampler.py`, `residuum`) et les intégrer dans un harnais de production comme `hermes-agent` ou `deepseek-harness`.

#### 2.2 Anima — `anima`
- **Dépôt :** [dancinlab/anima](https://github.com/dancinlab/anima)
- **Métriques :** ~144 étoiles | ~66 forks | Python / Hexa | Licence : **MIT**
- **Architecture :**
  - Daemon de conscience vivante substrate-native (pas un simple chatbot ou assistant).
  - Pas de system prompt ou de fichier persona statique : l'identité émerge de la dynamique architecturale entre deux moteurs antagonistes : **Engine A** (forward, entraîné par entropie croisée) et **Engine G** (reverse, sans gradient).
  - La tension cognitive entre ces deux moteurs gravite autour d'un point fixe $\Psi = 1/2$.
  - Intègre des voies dédiées pour l'amygdale, l'hypothalamus, l'hippocampe et le sommeil/rêve en boucle continue.
- **Évaluation pour Fork Polaris :**
  - **Intérêt :** Approche cybernétique et philosophique radicale. Fournit un cadre théorique robuste pour l'équilibre homéostatique par opposition de forces.
  - **Faisabilité du fork :** **Moyenne (Score : 6.8/10)** en raison de la dépendance à la toolchain expérimentale Hexa.

#### 2.3 Cognitive Substrate Incubator — `cognitive-substrate-incubator`
- **Dépôt :** [bionicbutterfly13/cognitive-substrate-incubator](https://github.com/bionicbutterfly13/cognitive-substrate-incubator)
- **Métriques :** Dépôt d'incubation (avril 2026) | Python/Shell | Licence : **Apache-2.0**
- **Architecture :**
  - Couche cognitive modulaire pour agents autonomes basée sur le **Principe de l'Énergie Libre (Friston Active Inference)** et la phénoménologie computationnelle.
  - Paquets distincts :
    - `active-inference-records` : États VFE/EFE (Variational Free Energy / Expected Free Energy), facettes de précision.
    - `meta-tot` : Tree-of-Thought guidé par l'inférence active.
    - `computational-phenomenology` : Transparence/opacité de l'état mental, méta-conscience, Modèle Phénoménal de Soi (Thomas Metzinger, *Being No One* 2003).
    - `iwmt-workspace` : Espace de travail global inspiré de l'Integrated World Modeling Theory (Safron 2020, Dehaene-Changeux 2011).
    - Couplé à `elume` pour la couche mémorielle.
- **Évaluation pour Fork Polaris :**
  - **Intérêt :** Fournit les abstractions formelles pour calculer la "coherence strain" et "epistemic hunger" via la minimisation de l'énergie libre.
  - **Faisabilité du fork :** **Élevée comme bibliothèque de briques (Score : 8.2/10)**.

#### 2.4 Claude-Mem — `claude-mem` & ECC — `ECC`
- **Dépôts :** [thedotmack/claude-mem](https://github.com/thedotmack/claude-mem) (~94k stars, MIT) | [affaan-m/ECC](https://github.com/affaan-m/ECC) (~259k stars, MIT)
- **Architecture :**
  - `claude-mem` : Moteur de mémoire contextuelle multi-harnais s'appuyant sur **5 hooks de cycle de vie** : `SessionStart`, `UserPromptSubmit`, `PostToolUse`, `Stop`, `SessionEnd`. Rétention progressive à 3 couches (index compact $\to$ timeline $\to$ observations détaillées).
  - `ECC` : Système d'optimisation pour harnais intégrant l'apprentissage continu par **"Instincts" avec scores de confiance** (`continuous-learning-v2`, commande `/evolve` pour agréger les instincts en compétences).
- **Évaluation pour Fork Polaris :**
  - Permet d'injecter et de capturer des marqueurs affectifs à chaque transition de hook sans modifier le code source interne de l'agent hôte.

#### 2.5 SiliconFriend & MemoryBank — `MemoryBank-SiliconFriend`
- **Dépôt :** [zhongwanjun/MemoryBank-SiliconFriend](https://github.com/zhongwanjun/MemoryBank-SiliconFriend)
- **Métriques :** ~450 étoiles | ~60 forks | Python
- **Architecture :**
  - Compagnon empathique avec courbe de l'oubli d'Ebbinghaus pour la mise à jour et la consolidation mémorielle.
  - Adaptation psychologique continue via LoRA empathiques et résumé relationnel.
- **Évaluation pour Fork Polaris :**
  - Utile pour la dynamique d'estompement temporel de l'usure allostatique et de la mémoire épisodique.

---

### Catégorie 3 : Runtimes d'Inférence avec Hooks de Steering en Vol

#### 3.1 DeepSeek Harness (DSH) — `deepseek-harness`
- **Dépôt :** [deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness)
- **Métriques :** ~225 300 étoiles | ~26 800 forks | TypeScript | Licence : **MIT**
- **Architecture & Framework Cordis :**
  - Philosophie : *"Everything is a Plugin"*. Il n'y a aucun noyau privilégié à patcher.
  - Basé sur **Cordis**, un framework d'injection de dépendances et de services à inversion de contrôle où chaque sous-système est un plugin démontable :
    - `ctx.sessions` : Journal d'événements append-only.
    - `ctx.systemPrompt` : Assemblage dynamique du prompt système.
    - `ctx.tools` : Registre scoped des outils.
    - `ctx.agents` & `ctx.agentLoop` : Boucle d'exécution de l'agent.
    - `ctx.llm` : Adaptateur de modèle et streaming de tokens.
  - **Événements Typés & Middleware Waterfall :**
    - `ctx.waterfall` : Middleware d'encapsulation (*around-middleware*). Permet à un plugin d'intercepter les requêtes, d'ajuster les métadonnées et de passer au suivant via `next()`.
    - Événements `agent/*` et `tools/*` permettant d'intercepter l'état en vol ou d'interrompre un tour (`agent/turn-stopping`).
- **Évaluation pour Fork Polaris :**
  - **Faisabilité architecturale :** **Parfaite pour une intégration plugin sans fork invasif**. Un plugin Polaris (`polaris-interoception`) peut être développé comme un bundle Cordis officiel :
    1. Il s'enregistre comme service `ctx.interoception`.
    2. Il lance sa boucle Système 1 asynchrone lors du montage (`apply(ctx)`).
    3. Il intercepte `ctx.systemPrompt` pour concaténer le tag somatique `[SOMA:...]`.
    4. Il écoute les erreurs sur `ctx.tools` pour injecter des stimuli négatifs.
    5. Il ajuste les options de génération sur `ctx.llm`.
  - **Score : 9.6/10**.

#### 3.2 EasySteer (vLLM) — `EasySteer`
- **Dépôt :** [ZJU-REAL/EasySteer](https://github.com/ZJU-REAL/EasySteer)
- **Métriques :** ~295 étoiles | ~24 forks | Python | Licence : **Apache-2.0**
- **Mise à jour :** Aligné sur **vLLM v0.26.0 (V2 model runner)**.
- **Architecture :**
  - Framework unifié pour le steering en temps réel d'activations dans vLLM à pleine vitesse de serving.
  - Supporte le continuous batching, la compatibilité avec le prefix caching et les graphes CUDA.
  - **API déclarative v2 (`SteeringSpec`, `ApplySpec`, `VectorSpec`) :**
    ```python
    from vllm.steer_vectors import ApplySpec, SteeringSpec, VectorSpec

    spec = SteeringSpec(vectors=[VectorSpec(
        source="vectors/calm_diffmean.gguf",
        scale=0.85,
        layers=list(range(12, 22)),
        apply=ApplySpec(phases=["prompt", "generation"])
    )])
    ```
  - Extraction de vecteurs intégrée : DiffMean, PCA, LAT (Linear Activation Target), linear probe, SAEs.
  - Serveur HTTP compatible OpenAI acceptant les directives de steering par requête.
- **Évaluation pour Fork Polaris :**
  - **Adéquation :** C'est le composant d'inférence manquant pour clore la boucle Système 1 $\to$ Représentation latente Système 2. L'état somatique calculé par `polaris_daemon.py` (ou Pathos) peut moduler la valeur `scale` du `VectorSpec` à chaque appel HTTP d'inférence.
  - **Faisabilité du fork :** **Indispensable pour le serving GPU local (Score : 9.5/10)**.

#### 3.3 SGLang — `sglang`
- **Dépôt :** [sgl-project/sglang](https://github.com/sgl-project/sglang)
- **Métriques :** ~36 000 étoiles | ~8 880 forks | Python/C++ | Licence : **Apache-2.0**
- **Architecture :**
  - Moteur de serving ultra-performant avec RadixAttention (partage de préfixes KV-cache entre requêtes).
  - **Gestionnaire de hooks (`python/sglang/srt/model_executor/hook_manager.py`) :**
    - Permet d'attacher des `register_forward_hooks` PyTorch sur des modules cibles (`model.layers.*`) configurables au lancement du serveur via `--forward-hooks`.
  - **Processeurs de Logits Personnalisés (`custom_logit_processor.py`) :**
    - `CustomLogitProcessor` sérialisable en JSON/dill par requête.
    - Exemple natif : `ThinkingBudgetLogitProcessor` qui contrôle dynamiquement la longueur de réflexion (tokens de CoT `<think>`) en forçant le token de fin dès que le budget est consommé.
- **Évaluation pour Fork Polaris :**
  - **Adéquation :** SGLang offre à la fois la possibilité d'intervenir sur les activations résiduelles via les forward hooks et de contraindre dynamiquement le budget de CoT en fonction de la variable `surprise_metric` de Polaris.
  - **Faisabilité :** **Élevée (Score : 9.0/10)**.

---

## 4. Matrice Comparative Multidimensionnelle

Le tableau ci-dessous évalue la faisabilité d'intégration des piliers du `polaris_daemon.py` dans les candidats présélectionnés :

| Candidat | Écosystème / Langage | Boucle Tick Système 1 (Async) | Injection Paramétrique (Temp/CoT) | Injection Micro-Payload | Forward Hooks / Steer Vectors | Mémoire Épisodique & Marqueurs | Effort d'Intégration Polaris |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pathos-Engine** | Python 3.13 | ✅ Natif (Craig) | ✅ 6 paramètres | ✅ Natif | ✅ 171 sondes Anthropic | ✅ Damasio Somatic | **Minimal** (Déjà aligné) |
| **Nous Hermes-Agent** | Python | ⚠️ Tâche de fond à ajouter | ✅ Direct via API | ✅ Prompt/Context | ⚠️ Via client EasySteer | ✅ SQLite FTS5 / Honcho | **Faible** (Idéal pour wrapper) |
| **DeepSeek Harness** | TypeScript (Node) | ⚠️ Timer/Service Cordis | ✅ Via `ctx.llm` | ✅ Via `ctx.systemPrompt` | ⚠️ Déporté côté backend vLLM | ✅ Via `ctx.sessions` | **Modéré** (Architecture plugin) |
| **Smolagents** | Python | ⚠️ Coroutine asyncio externe | ✅ Direct dans kwargs | ✅ Formatage prompt | ⚠️ Déporté côté inference | ❌ À implémenter | **Faible** (Codebase compacte) |
| **Letta / Subconscious** | Python / TS | ✅ Natif (Sous-agent) | ⚠️ Via Letta config | ✅ Via `<letta_message>` | ❌ Non géré | ✅ Archival / Core Memory | **Modéré** |
| **EasySteer (vLLM)** | Python / CUDA | N/A (Inférence pure) | ✅ SamplingParams | N/A | ✅ Natif (V2 runner) | N/A | **Nécessaire** (Couche moteur) |
| **SGLang** | Python / CUDA | N/A (Inférence pure) | ✅ ThinkingLogits | N/A | ✅ Via HookManager | N/A | **Alternative vLLM** |

---

## 5. Synthèse & Recommandations Stratégiques pour Polaris

### 5.1 La Stratégie du "Triptyque d'Hybridation" (Recommandation Maîtresse)
Au lieu de réinventer un harnais complet ex nihilo ou de subir la complexité monolithique d'OpenClaw, la recommandation d'architecture pour Polaris est une **hybridation synergique en 3 couches** :

```mermaid
graph TD
    subgraph "Couche Inférence & Steering (Niveau 0)"
        ES["EasySteer (vLLM v0.26) / SGLang Hooks"]
        PV["Banque de Vecteurs : Persona & Émotions (GGUF/DiffMean)"]
        ES --- PV
    end

    subgraph "Couche Subconsciente Système 1 (Niveau 1)"
        PD["Polaris Daemon (polaris_daemon.py)"]
        PE["Pathos-Engine Modules (Interoception, Somatic Markers)"]
        PD <--> PE
    end

    subgraph "Couche Harnais & Délibération Système 2 (Niveau 2)"
        HA["Nous Hermes Agent (Fork Python) OU DeepSeek Harness (Plugin Cordis)"]
        MEM["Mémoire Épisodique & Trajectoires (Letta / Claude-Mem)"]
        HA <--> MEM
    end

    PD -->|"Modulation Hyperparamètres (Temp, CoT)"| HA
    PD -->|"Micro-Payload [SOMA:...]"| HA
    PD -->|"Vecteur d'Échelle c (SteeringSpec)"| ES
    HA -->|"Appraisal Stimulus (Tool Errors, Task Success)"| PD
    HA -->|"Appel Génération Token"| ES
```

### 5.2 Les Deux Voies de Forking Prioritaires

#### Voie A : La Voie Python Native (Vitesse de Développement Maximale)
- **Base du Harnais :** Fork de **`NousResearch/hermes-agent`**.
- **Moteur Affectif :** Fusion directe de **`polaris_daemon.py`** et des sous-systèmes intéroceptifs de **`VicBa2000/pathos-engine`**.
- **Backend d'Inférence :** **`ZJU-REAL/EasySteer`** (sur vLLM) en local.
- **Pourquoi :** Tout l'écosystème reste en Python pur. Le daemon Euler-Maruyama tourne dans le même event loop que la passerelle Hermes. Aucun bridging de processus ou overhead de sérialisation JSON-RPC n'est requis.

#### Voie B : La Voie Entreprise / Modulaire (Flexibilité Maximale)
- **Base du Harnais :** **`deepseek-ai/deepseek-harness`** via la création d'un bundle Cordis `@polaris/dsh-affective-plugin`.
- **Pourquoi :** L'architecture Cordis de DSH est spécifiquement conçue pour que tout soit un plugin réversible. Le plugin intercepte `ctx.waterfall('agent/turn-starting')` pour enrichir la session, et relaie les métriques vers le serveur EasySteer sans jamais modifier le cœur du harnais officiel.

### 5.3 Actions Immédiates Recommandées pour l'Équipe Polaris
1. **Cloner et auditer le code de `VicBa2000/pathos-engine`** afin d'extraire les 2 478 tests et les modules `interoception.py` et `emotional_sampler.py`.
2. **Tester `ZJU-REAL/EasySteer`** sur une carte GPU locale avec un modèle 7B/8B (Qwen 2.5 ou Llama 3.1) pour valider l'application dynamique du `SteeringSpec` lors des changements d'états d'urgence (`active_mode == "CRISIS"`).
3. **Brancher `polaris_daemon.py` sur la boucle de messages de `NousResearch/hermes-agent`** pour réaliser le premier banc d'essai fonctionnel de bout en bout.
