# BENCHMARK COMPARATIF & DOSSIER D'INGÉNIERIE : Outils, Frameworks et Librairies pour la Revue de Code Stricte, la Vérification Visuelle Multimodale et l'Arbitrage Multi-Agents dans Polaris / Paul Runtime

**Document ID :** `POLARIS-BENCHMARK-2026-001`  
**Classification :** Ingénierie des Outils Frontières, Vérification Formelle & Consensus Multi-Agents  
**Auteurs :** Principal System Architect & AI Tooling Specialist (Polaris Affective Swarm)  
**Date :** Septembre 2026  
**Fichier Cible :** `polaris_affective_intelligence_corpus/scripts/scraped_dossiers/swarm_deep_research/tools_and_frameworks_benchmark.md`  
**Statut :** Spécification Technique & Benchmark de Référence  

---

## Table des Matières

1. [Résumé Exécutif & Matrice Stratégique Globale](#1-résumé-exécutif--matrice-stratégique-globale)
   - 1.1 Le Trilemme de la Confiance Agentique
   - 1.2 Anatomie des Défaillances Conventionnelles
   - 1.3 Matrice Synthétique Comparative des Outils Évalués
2. [Section I : Outils de Revue de Code Automatisée Stricte et Sans Complaisance](#2-section-i--outils-de-revue-de-code-automatisée-stricte-et-sans-complaisance)
   - 2.1 Qodo PR-Agent (Ex-CodiumAI PR-Agent)
   - 2.2 CodeRabbit (Architecture SaaS & Composants Découplés)
   - 2.3 Cover-Agent (Qodo Cover)
   - 2.4 Meta TestGen-LLM (Assured Offline LLMSE)
   - 2.5 Aider en Mode Architect / Editor (Paul Gauthier)
   - 2.6 Synthèse Critique & Intégration dans le Moteur Tri-Gate de Polaris
3. [Section II : Frameworks de Vérification Visuelle Multimodale et Playwright Headless](#3-section-ii--frameworks-de-vérification-visuelle-multimodale-et-playwright-headless)
   - 3.1 Fondations Headless : Playwright Core & Chrome DevTools Protocol (CDP)
   - 3.2 Browser-Use : Navigation Agentique et Indexation Visuelle par Set-of-Marks
   - 3.3 Stagehand (Browserbase) : SDK Multi-Langage Résilient et Auto-Guérison
   - 3.4 Détection Déterministe de Placeholders, Mock Data et Assets Fantômes
   - 3.5 Audits de Rendu Visuel par LLM Vision & Métrologie de Performance UX
   - 3.6 Synthèse Critique & Intégration dans le Gate 0 UX et le Directeur Créatif Polaris
4. [Section III : Frameworks d'Arbitrage, d'Évaluation et de Consensus Multi-Agents](#4-section-iii--frameworks-darbitrage-dévaluation-et-de-consensus-multi-agents)
   - 4.1 ChatEval : Débat Multi-Agents et Diversité de Personas
   - 4.2 Auto-J : Modèle Juge Génératif Spécialisé et Critiques Structurées
   - 4.3 DSPy Optimizers (MIPROv2, BootstrapFewShot, Bayesian Signature Optimizer)
   - 4.4 LangGraph : StateGraphs, Interruptions Conditionnelles et Tripwires
   - 4.5 Théorie du Choix Social Formel : Condorcet, Schulze et Borda
   - 4.6 Surpassement par Polaris : Le Paul Sovereign Tie-Breaker par Inférence Active
5. [Section IV : Architecture Unifiée d'Implémentation Industrielle](#5-section-iv--architecture-unifiée-dimplémentation-industrielle)
   - 5.1 Topologie Globale du Pipeline Polaris / Paul Runtime
   - 5.2 Implémentation Logicielle Complète (Python 3.11+ / Asyncio / Pydantic / Playwright)
6. [Section V : Feuille de Route d'Intégration & Recommandations Stratégiques](#6-section-v--feuille-de-route-dintégration--recommandations-stratégiques)
   - 6.1 Matrice de Décision Architecturale : Que Conserver, Adapter ou Éliminer ?
   - 6.2 Plan de Déploiement en 4 Phases
7. [Références Bibliographiques & Dépôts](#7-références-bibliographiques--dépôts)

---

## 1. Résumé Exécutif & Matrice Stratégique Globale

### 1.1 Le Trilemme de la Confiance Agentique

L'autonomie opérationnelle des agents d'intelligence artificielle avancés (Claude 3.7 / Claude 4, OpenAI o3/o4, DeepSeek-R1, Gemini 2.5 Pro) est aujourd'hui entravée par trois goulets d'étranglement majeurs :
1. **La complaisance cognitive (*Sycophancy Trap*) :** Un agent LLM standard approuve systématiquement du code fragile, émet des éloges rhétoriques ("Excellent travail !") et attribue un 9/10 à une implémentation qui mérite un 2/10.
2. **La cécité multimodale et la tolérance aux états factices :** L'évaluation des interfaces utilisateur s'arrête le plus souvent au DOM syntaxique ou au code source HTML/React, ignorant les éléments masqués par le CSS, les images 404, les textes d'attente ("*Lorem Ipsum*", "*TODO*") et les régressions de layout (chevauchements, débordements horizontaux, CLS > 0.1).
3. **La paralysie délibérative ou la fausse démocratie multi-agents :** Les architectures multi-agents conventionnelles souffrent soit de boucles de discussion infinies sans règle d'arrêt mathématique, soit de votes majoritaires naïfs sujets au paradoxe de Condorcet, soit d'interruptions humaines incessantes (*Human-in-the-Loop fatigue*) pour des choix réversibles sans enjeu critique.

Le système **Polaris** et son runtime souverain (**Paul Runtime**) ont pour objectif d'éradiquer ce trilemme en combinant :
- Une **vérification tri-étagée (*Tri-Gate Adversarial Engine*)** : Gate 0 déterministe non-LLM à coût zéro token, Gate 1 critique aveugle adversariale, Gate 2 boucle d'insatisfaction somatique NJRE (*Not-Just-Right Experience*).
- Un **harnais d'audit visuel headless multimodal** automatisant l'inspection DOM et le rendu multi-viewport via Playwright et modèles de vision.
- Un **Conseil de Pairs Aveugle (*Blind Peer Council*)** couplé à la méthode de Schulze et au **Paul Sovereign Tie-Breaker**, ancré dans la minimisation d'énergie libre (Inférence Active).

```
+-------------------------------------------------------------------------------------------------------------+
|                                    LE TRILEMME DE LA CONFIANCE AGENTIQUE                                    |
+-------------------------------------------------------------------------------------------------------------+
|                                                                                                             |
|                                       [ RIGUEUR FORMELLE & ANTI-SYCOPHANCIE ]                               |
|                                                     /        \                                              |
|                                                    /          \                                             |
|                                                   /            \                                            |
|                                                  /   POLARIS    \                                           |
|                                                 /  PAUL RUNTIME  \                                          |
|                                                /                  \                                         |
|                                               /                    \                                        |
|     [ FIDÉLITÉ PERCEPTUELLE & UX ] -------------------------------- [ DÉLIBÉRATION SANS PARALYSIE ]         |
|     (Playwright CDP, VLM, Zero Mock)                                (Condorcet, Schulze, Paul Sovereign)    |
|                                                                                                             |
+-------------------------------------------------------------------------------------------------------------+
```

---

### 1.2 Anatomie des Défaillances Conventionnelles

Les systèmes conventionnels testés sur le marché et dans les laboratoires présentent des faiblesses structurelles que l'architecture Polaris doit combler :

1. **Faillite de l'auto-correction naïve :** Comme l'ont démontré Huang et al. (*Large Language Models Cannot Self-Correct Reasoning Yet*, ICLR 2024) et Stechly et al. (2024), demander au même modèle de vérifier son propre code sans signal de vérité externe dégrade les performances dans 68% des cas ou renforce l'hallucination initiale.
2. **Le piège de l'oracle de test absent :** Meta TestGen-LLM et Cover-Agent génèrent des tests unitaires valides syntaxiquement, mais se heurtent au problème fondamental de l'oracle : sans spécification formelle, un test généré qui échoue peut soit révéler un vrai bug, soit être une hallucination d'assertion. Meta contourne le problème en jetant tous les tests qui échouent, réduisant l'outil à un simple outil de non-régression aveugle aux bugs existants.
3. **La superficialité des assertions Playwright standard :** `expect(page.locator('img')).toBeVisible()` renvoie `true` même si l'image est un pixel transparent de 1x1, si le serveur CDN a retourné une erreur 404 avec un cadre brisé, ou si le texte est tronqué derrière un conteneur `overflow: hidden`.
4. **La sycophancie de groupe dans le débat multi-agents :** Dans ChatEval ou les panels d'arbitrage sans masquage d'auteur (*blind evaluation*), les modèles convergent rapidement vers l'opinion de l'agent qui a parlé en premier (*order bias*) ou vers une politesse stérile qui valide des propositions médiocres.

---

### 1.3 Matrice Synthétique Comparative des Outils Évalués

| Nom de l'Outil | Dépôt / Référence | Licence | Domaine Fonctionnel | Forces Principales | Limites Architecturales | Rôle dans Polaris / Paul Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qodo PR-Agent** | `qodo-ai/pr-agent` | Apache 2.0 / MIT | Revue de PR / Git Bot | Abstraction multi-plateformes, chunking AST, configuration fine | Passivité du déclenchement, pas d'exécution de code, complaisance sans gating | Intégré comme adaptateur Git Provider pour Gate 1 |
| **CodeRabbit** | `coderabbit.ai` | Propriétaire (CLI Open) | Revue de PR / Résumé | Change Stack hiérarchique, analyseurs statiques AST (ast-grep, Biome) | Moteur de raisonnement fermé SaaS, coût par développeur, pas d'exécution sandboxée | Réimplémentation open-source du concept Change Stack via Tree-sitter |
| **Cover-Agent** | `qodo-ai/cover-agent` | Apache 2.0 | Génération de tests unitaires | Boucle itérative fermée guidée par la couverture de code réelle (JaCoCo, pytest-cov) | Risque d'assertions triviales, pas d'évaluation de mutations sémantiques | Brique de renforcement automatique pour la couverture Gate 0 |
| **Meta TestGen-LLM** | ACM FSE 2024 / arXiv:2402.09171 | Papier de recherche / Interne Meta | Amélioration de suites de tests | Filtre tri-étagé rigoureux (Builds $\to$ Passes x5 $\to$ Coverage $\Delta > 0$), 73% d'adoption | Jette tous les tests qui échouent (aveugle aux bugs réels), pas d'oracle formel | Surpassé par Polaris via Hoare-Triples et Mutation Testing |
| **Aider (Architect/Editor)** | `paul-gauthier/aider` | Apache 2.0 | Édition de code interactive | Découplage cognitif : modèle de raisonnement pur + modèle d'édition de diff strict | Latence accrue (2 inférences), pas de boucle déterministe non-LLM intercalée | Adopté comme modèle de découpage pour l'agent souverain Paul |
| **Playwright Core & CDP** | `microsoft/playwright` | Apache 2.0 | Automatisation de navigateur headless | Protocole CDP natif, tracing, isolation contextuelle, vitesse d'exécution | Assertions naïves par défaut, pas de compréhension visuelle sémantique | Colonne vertébrale d'exécution de l'audit multimodal |
| **Browser-Use** | `browser-use/browser-use` | MIT | Agent de navigation web autonome | Set-of-Marks visuel sur screenshots, extraction DOM avec bounding boxes | Consommation massive de tokens visuels, sensibilité au drift dynamique | Inspirateur de la cartographie visuelle pour l'inspection de pages |
| **Stagehand** | `browserbase/stagehand` | MIT | SDK d'automatisation pour agents | Primitives d'action résilientes (`act`, `observe`, `extract`), gestion Shadow DOM | Dépendance optionnelle à un cloud tiers (Browserbase), abstraction lourde | Utilisé pour les interactions résilientes et l'extraction de formulaires |
| **vizQA / Lost Pixel** | `TinyReasonLabs/vizQA` `lost-pixel/lost-pixel` | Apache 2.0 / MIT | Test visuel et régression de pixels | Comparaison de pixels déterministe, détection de régressions sans LLM | Flakiness due aux polices de rendu multi-OS, faux positifs fréquents | Couplé à un VLM de triage pour catégoriser les écarts visuels |
| **ChatEval** | `thunlp/ChatEval` | Apache 2.0 | Débat multi-agents pour l'évaluation | Diversité de personas, stratégies de communication (One-by-One, Simultaneous) | Risque de biais d'ordre, coût computationnel élevé, vote majoritaire naïf | Remplacé par le Conseil Aveugle de Paul avec Tournoi de Condorcet |
| **Auto-J** | `GAIR-NLP/auto-j` | Apache 2.0 | Modèle juge génératif (13B/6B) | Critiques structurées en langage naturel, 58 scénarios du monde réel | Modèle de taille modeste (13B), sensibilité au prompt de contexte étendu | Utilisé en tant que juge local frugal (auto-hébergé sur GPU L40S) |
| **DSPy Optimizers** | `stanfordnlp/dspy` | MIT | Optimisation de prompts et de poids | MIPROv2, optimisation bayésienne d'instructions et de démos few-shot | Complexité de mise en place de métriques rigoureuses, coût d'optimisation initial | Utilisé pour compiler et figer les prompts critiques de révision |
| **LangGraph HITL** | `langchain-ai/langgraph` | MIT | Orchestration agentique et tripwires | `interrupt()`, reprise par `Command`, persistance durable de l'état (Checkpointers) | Tendance à interrompre l'humain trop fréquemment sans distinction téléologique | Dépassé par la doctrine des Two-Way Doors et le Tripwire Cryptographique |

---

## 2. Section I : Outils de Revue de Code Automatisée Stricte et Sans Complaisance

### 2.1 Qodo PR-Agent (Ex-CodiumAI PR-Agent)

- **Nom :** Qodo PR-Agent (anciennement CodiumAI PR-Agent)
- **Dépôt officiel :** [https://github.com/qodo-ai/pr-agent](https://github.com/qodo-ai/pr-agent) (miroir communautaire : [https://github.com/Codium-ai/pr-agent](https://github.com/Codium-ai/pr-agent))
- **Licence :** Apache License 2.0 / MIT
- **Architecture & Mécanismes :**
  PR-Agent est structuré autour d'un routeur central (`PRAgent.handle_request()`) qui orchestre plusieurs outils modulaires :
  - `PRReviewer` : Analyse le diff git, extrait les composants impactés et produit une synthèse de risques, un score de complexité et des remarques ciblées.
  - `PRCodeSuggestions` : Propose des micro-diffs applicables en un clic sur la plateforme d'hébergement.
  - `PRDescription` / `PRGenerateLabels` : Génère la documentation et l'étiquetage contextuel.
  - `PRTest` : Rédige des propositions de tests unitaires pour couvrir les nouveaux chemins de code.
  
  L'extraction du diff repose sur une analyse syntaxique par découpage de blocs de code (*diff chunking*). Les appels aux modèles de langage sont abstraits via la librairie `LiteLLM`, permettant d'interfacer OpenAI, Anthropic Claude, Google Gemini ou des modèles locaux déployés via Ollama ou vLLM. La configuration est gérée de manière hiérarchique par `dynaconf` via un fichier `.pr_agent.toml`.

```
               [ Événement Git (Webhook / GitHub Action / CLI) ]
                                      │
                                      ▼
                        [ PRAgent Central Dispatcher ]
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         ▼                            ▼                            ▼
  [ PRReviewer ]           [ PRCodeSuggestions ]             [ PRTest ]
         │                            │                            │
         └────────────────────────────┼────────────────────────────┘
                                      ▼
                           [ GitProvider Adapter ]
                         (GitHub / GitLab / Bitbucket)
                                      ▼
                        [ LiteLLM Model Orchestrator ]
                     (Claude 3.7 / GPT-4o / DeepSeek-R1)
```

- **Forces :**
  - Modularité exemplaire et intégration native avec tous les grands fournisseurs Git (GitHub, GitLab, Bitbucket, Azure DevOps, Gitea).
  - Gestion configurable des règles d'exclusion (`ignore.patterns`) et des instructions d'équipe (`extra_instructions`).
  - Capacité d'exécuter des suggestions sous forme de blocs de diff GitHub standard (````suggestion ... ````).
- **Limites Architecturales :**
  - **Absence totale d'exécution dynamique :** PR-Agent ne compile pas le code, n'exécute pas les tests et ne vérifie pas la validité statique des types. Il dépend entièrement de l'évaluation textuelle du LLM sur le diff textuel brut.
  - **Sycophancie par défaut :** Sans prompt engineering agressif et adversarial, le modèle a tendance à qualifier des PRs de "Well-structured" et à ne relever que des incohérences de style mineures.
  - **Fragmentation du contexte global :** Sur les pull requests volumineuses (> 1000 lignes modifiées), le chunking naïf perd la trace des dépendances distantes et des effets de bord dans les modules appelants.
- **Intégration & Surpassement dans Polaris / Paul Runtime :**
  - Polaris n'utilise pas PR-Agent comme moteur d'évaluation souverain, mais récupère son architecture d'adaptateur Git (`GitProvider`) pour interagir de façon propre avec les plateformes de forge logicielle.
  - Dans Polaris, aucune suggestion de type PR-Agent n'est présentée à un humain sans avoir d'abord franchi le **Gate 0** (validation syntaxique Tree-sitter, linters Ruff/ESLint, typage strict mypy/pyright et passage des tests unitaires en sandbox).

---

### 2.2 CodeRabbit (Architecture SaaS & Composants Découplés)

- **Nom :** CodeRabbit (CodeRabbit AI)
- **Lien officiel :** [https://coderabbit.ai](https://coderabbit.ai) (Documentation : [https://docs.coderabbit.ai](https://docs.coderabbit.ai))
- **Licence :** Propriétaire (SaaS commercial) avec CLI et GitHub Actions publiques
- **Architecture & Mécanismes :**
  CodeRabbit a introduit une avancée ergonomique et architecturale majeure dénommée le **Change Stack**. Plutôt que d'analyser une pull request comme une liste alphabétique plate de fichiers, CodeRabbit reconstruit un graphe de dépendances logique :
  1. **Cohortes & Couches AST :** Regroupement des fichiers et des hunks de code par strates sémantiques (les définitions de types et schémas de base de données forment la Couche 1 ; la logique métier forme la Couche 2 ; les consommateurs d'API et composants UI forment la Couche 3 ; les tests forment la Couche 4).
  2. **Intégration d'Analyseurs Statiques Rapides :** Exécution préalable de linters haute performance (tels que `ast-grep`, `ruff` pour Python, `biome` pour TypeScript) pour identifier les erreurs triviales avant tout appel au LLM.
  3. **Code Peek :** Navigation de type LSP (*Language Server Protocol*) permettant de résoudre la définition et les références des symboles impactés hors du diff immédiat.
  4. **Génération Inline de Diagrammes :** Synthèse automatique de diagrammes de séquence Mermaid lorsque des flux d'appels asynchrones sont modifiés.

```
       [ Git PR Diff ] ───────> [ ast-grep / Biome / Ruff Linter ] (0-Token Filter)
              │
              ▼
   [ AST Dependency Graph ] ──> [ Change Stack Stratification ]
                                  ├── Layer 1: Data Contracts / Types
                                  ├── Layer 2: Core Domain Logic
                                  ├── Layer 3: API Endpoints / UI
                                  └── Layer 4: Unit / E2E Tests
              │
              ▼
   [ 2-Stage LLM Evaluation ] ─> [ Block-Level Semantic Summaries + Mermaid Flowcharts ]
```

- **Forces :**
  - Réduction drastique de la charge cognitive humaine grâce au tri par couches de dépendance.
  - Détection efficace des failles de sécurité classiques (injections SQL, fuites de tokens) via la combinaison linters statiques + LLM.
  - Clarté pédagogique des diagrammes de flux Mermaid intégrés directement dans les commentaires de revue.
- **Limites Architecturales :**
  - **Boîte Noire Propriétaire :** Le cœur du moteur de raisonnement tourne sur l'infrastructure cloud de l'éditeur ; impossible d'auditer les poids ou les prompts internes sous contrainte de souveraineté ou de données confidentielles (air-gapped).
  - **Manque d'Audace Critique :** Conçu pour plaire aux développeurs en entreprise, CodeRabbit calibre ses commentaires pour éviter les conflits d'équipe, évitant de rejeter catégoriquement du code à dette technique élevée ou à abstractions boîteuses.
- **Intégration & Surpassement dans Polaris / Paul Runtime :**
  - Polaris implémente son propre algorithme open-source de **Change Stack** via `tree-sitter` et `networkx` dans son pipeline de pré-traitement.
  - Polaris surpasse CodeRabbit en remplaçant la courtoisie d'entreprise par la doctrine du **Réviseur Obsessionnel Adversarial (Gate 1)** : un agent récompensé par un système de prime négative (*Demerit Penalty Score* de -50 à 0) pour chaque invariant violé, chaque fuite d'abstraction et chaque régression potentielle décelée.

---

### 2.3 Cover-Agent (Qodo Cover)

- **Nom :** Cover-Agent (maintenant Qodo Cover)
- **Dépôt officiel :** [https://github.com/qodo-ai/cover-agent](https://github.com/qodo-ai/cover-agent)
- **Licence :** Apache License 2.0
- **Architecture & Mécanismes :**
  Cover-Agent implémente une boucle cybernétique fermée orientée vers l'augmentation mesurable de la couverture de tests (*Test-Driven Iterative Loop*) :
  1. `CoverAgent` initialise l'environnement, crée une copie sécurisée du fichier de test existant et exécute la suite pour obtenir la couverture de base (via `pytest-cov`, `coverage.py`, `JaCoCo`, ou `c8`).
  2. `CoverageProcessor` parse les rapports de couverture (XML/JSON Cobertura ou LCOV) et isole les lignes et branches exactes non couvertes (*uncovered line spans*).
  3. `UnitTestGenerator` injecte le code source de la fonction cible, les tests existants et les lignes manquantes dans un prompt LLM demandant la génération d'un unique cas de test ciblant précisément ce delta.
  4. `UnitTestValidator` tente d'exécuter isolément le nouveau test généré.
     - Si le test échoue à l'exécution ou lève une exception inattendue : le test est rejeté et l'erreur stderr est réinjectée pour une tentative de correction (*self-healing*).
     - Si le test passe mais que la couverture n'augmente pas : le test est rejeté (considéré comme redondant).
     - Si le test passe ET que la couverture de code augmente : le cas de test est validé, écrit dans le fichier de test définitif et la boucle recommence jusqu'à atteindre le seuil de couverture cible (ex: 85%) ou la limite d'itérations.

```
                  ┌─────────────────────────────────────────┐
                  ▼                                         │
        [ CoverageProcessor ]                               │ (Pass & Coverage Delta > 0)
     (Isole les lignes manquantes)                          │
                  │                                         │
                  ▼                                         │
       [ UnitTestGenerator ]                                │
    (Prompt LLM ciblant le delta)                           │
                  │                                         │
                  ▼                                         │
       [ UnitTestValidator ]                                │
     (Exécute le test généré)                               │
                  │                                         │
         ┌────────┴────────┐                                │
         ▼                 ▼                                │
      [ ÉCHEC ]         [ SUCCÈS ]                          │
    (Syntax / Error)   (Vérifie delta couverture)           │
         │                 │                                │
         ▼                 ├── Delta = 0 ──> [ Rejet ]      │
   [ Auto-Correction ]     │                                │
   (Max 2 retries)         └── Delta > 0 ───────────────────┘
```

- **Forces :**
  - Déterminisme de la validation : aucun test ne peut entrer dans la base de code sans avoir été exécuté et validé par l'interpréteur réel.
  - Élimination des hallucinations de complaisance : le gain de couverture est une valeur arithmétique inviolable.
- **Limites Architecturales :**
  - **Le problème de la tautologie et du test creux :** Un test peut très bien exécuter des lignes de code sans contenir d'assertion significative (ou avec de simples `assert result is not None`), augmentant la couverture artificielle sans tester la logique métier réelle.
  - **Absence de test de mutation :** L'outil ne vérifie pas si les nouveaux tests sont capables de tuer des mutants (mutations d'opérateurs arithmétiques, inversions de conditions booléennes).
- **Intégration & Surpassement dans Polaris / Paul Runtime :**
  - Polaris incorpore la boucle de Cover-Agent dans son moteur d'auto-réparation, mais y ajoute un opérateur de **Mutation Testing strict (via `mutmut` ou `cosmic-ray`)**.
  - Tout test unitaire généré par Paul pour augmenter la couverture doit obligatoirement **tuer au minimum un mutant artificiel injecté** dans le code cible pour être validé dans Gate 0.

---

### 2.4 Meta TestGen-LLM (Assured Offline LLMSE)

- **Nom :** Meta TestGen-LLM
- **Publication de Référence :** *Automated Unit Test Improvement using Large Language Models at Meta*, Nadia Alshahwan, Jubran Khoury, Aaron Balmer et al. (ACM FSE 2024 / arXiv:2402.09171)
- **Licence :** Propriété intellectuelle Meta / Architecture méthodologique documentée en Open Access
- **Architecture & Mécanismes :**
  TestGen-LLM a été déployé à l'échelle industrielle chez Meta (notamment sur les bases de code Android Instagram Reels et Facebook Stories). L'outil formalise le paradigme de l'**Ingénierie Logicielle Hors-Ligne Assurée par LLM (*Assured Offline LLMSE*)** :
  
  Le système fonctionne comme un ensemble de filtres sémantiques draconiens qui détruisent sans pitié tout candidat non prouvable mathématiquement :
  1. **Génération par Ensemble de Modèles :** Deux modèles LLM internes distincts génèrent des candidats de tests unitaires (en Kotlin) ciblant des classes existantes avec différentes invites (`extend_coverage`, `corner_cases`).
  2. **Filtre 1 : Builds (Compilabilité) :** Le code généré est compilé dans l'arborescence complète de l'application. Si la compilation échoue (imports manquants, types incompatibles, méthodes obsolètes), le candidat est immédiatement jeté à la corbeille (*Trash Can*).
  3. **Filtre 2 : Passes Reliably (Non-Flakiness) :** Le test doit réussir à l'exécution. Pour éliminer les tests instables (*flaky tests*), **le test est exécuté 5 fois consécutives dans un conteneur strictement identique**. S'il échoue une seule fois sur les cinq, il est détruit.
  4. **Filtre 3 : Improves Coverage (Amélioration Stricte de Couverture) :** La couverture de code de la classe cible est mesurée avant et après l'ajout. Tout test qui ne produit pas un gain net ($\Delta \text{Coverage} > 0$) est détruit.
  5. **Post-Processing & Diffusion CI :** Seuls les tests survivants aux trois filtres sont injectés sous forme de Pull Request automatisée soumise aux ingénieurs humains.

```
  [ Modèles LLM Ensemble ] ──> [ Candidats de Tests Unitaires ]
                                            │
                                            ▼
                           ┌─────────────────────────────────┐
                           │   FILTRE 1 : BUILDS (Compile)   │ ── Échec ──> [ Corbeille / Drop ]
                           └─────────────────────────────────┘
                                            │ Succès
                                            ▼
                           ┌─────────────────────────────────┐
                           │  FILTRE 2 : PASSES (5x Non-Flak)│ ── Échec ──> [ Corbeille / Drop ]
                           └─────────────────────────────────┘
                                            │ Succès
                                            ▼
                           ┌─────────────────────────────────┐
                           │ FILTRE 3 : COVERAGE (Delta > 0) │ ── Échec ──> [ Corbeille / Drop ]
                           └─────────────────────────────────┘
                                            │ Succès
                                            ▼
                           [ Recommandation Assurée en CI ]
                         (Taux d'acceptation ingénieurs: 73%)
```

- **Forces :**
  - **Garantie Zéro Faux Positif pour l'humain :** 73% des propositions de TestGen-LLM ont été acceptées en production chez Meta sans modification.
  - Résilience industrielle exceptionnelle face au flakiness grâce à la politique d'exécution répétée ($N=5$).
- **Limites Architecturales :**
  - **Le problème insoluble de l'oracle de régression :** TestGen-LLM jette systématiquement tout test qui échoue dès la première passe. Or, un test qui échoue sur du code existant peut signifier **la découverte d'un bug authentique et critique**. Faute d'un oracle de vérité absolue, Meta fait le choix conservateur de sacrifier la détection de bugs pour garantir la non-régression.
- **Intégration & Surpassement dans Polaris / Paul Runtime :**
  - Polaris reprend l'intégralité du pipeline de triple filtrage de TestGen-LLM pour son Gate 0 de non-régression.
  - **Le Surpassement Polaris :** Lorsqu'un test généré par Gate 1 échoue sur le code existant, au lieu d'être jeté à la poubelle, il est dirigé vers une **sandbox de preuve formelle par Triplet de Hoare** ($P \{Q\} R$). Si l'assertion qui échoue découle directement du contrat d'interface (spécifié dans la docstring ou le schéma Pydantic/TypeScript), le test est conservé et transformé en **Rapport d'Incident Bug Bloquant**, contraignant le générateur à corriger le code source.

---

### 2.5 Aider en Mode Architect / Editor (Paul Gauthier)

- **Nom :** Aider (mode `--architect`)
- **Auteur & Dépôt :** Paul Gauthier, [https://github.com/paul-gauthier/aider](https://github.com/paul-gauthier/aider)
- **Licence :** Apache License 2.0
- **Architecture & Mécanismes :**
  Le mode Architect/Editor d'Aider repose sur un constat empirique fondamental établi lors de la sortie des modèles de raisonnement avancé (o1-preview, DeepSeek-R1, Sonnet 3.7 Thinking) : **les modèles dotés de chaînes de pensée profondes sont d'excellents stratèges algorithmiques mais de piètres générateurs de blocs de diff syntaxiques stricts**. Ils tronquent les contextes, décalent les indentations ou oublient les marqueurs de remplacement.
  
  L'architecture duale d'Aider découpe la tâche en deux inférences asymétriques :
  1. **L'Architecte (Reasoning Model) :** Reçoit le problème utilisateur et l'arborescence du projet. Il raisonne librement sur la solution, décrit la stratégie d'ingénierie, les structures de données à modifier et les algorithmes à adapter, sans aucune contrainte de formatage de fichier ou de diff.
  2. **L'Éditeur (Syntaxic Model) :** Reçoit le plan conceptuel rédigé par l'Architecte, ainsi que les fichiers sources originaux. Sa mission unique est purement mécanique : appliquer les modifications sous forme d'un bloc de diff ultra-rigide (`diff` format) ou d'une réécriture intégrale (`whole` format).
  
  Sur le benchmark officiel d'édition de code d'Aider, ce découplage a permis de faire bondir le score de réussite de 77.4% à **85.0%** (o1-preview couplé à Sonnet ou DeepSeek).

```
   [ Requête Utilisateur / Mandat ]
                 │
                 ▼
     [ 1. MODÈLE ARCHITECTE ] ── (o1 / Sonnet 3.7 Thinking / DeepSeek-R1)
     - Raisonnement algorithmique pur
     - Conception de la solution
     - Zéro contrainte de diff syntaxique
                 │
                 ▼ [ Plan Conceptuel & Spécification Textuelle ]
                 │
     [ 2. MODÈLE ÉDITEUR ] ── (Claude 3.5 Sonnet / Haiku / GPT-4o)
     - Application chirurgicale des modifications
     - Format de diff strict (SEARCH/REPLACE) ou Whole File
                 │
                 ▼
     [ Commit Git Automatisé & Validation ]
```

- **Forces :**
  - Libération totale de la capacité cognitive du modèle de raisonnement, non polluée par la gestion laborieuse de la syntaxe de diff.
  - Optimisation des coûts et de la latence : possibilité d'utiliser un modèle de raisonnement haut de gamme (coûteux) pour l'Architecture, et un modèle rapide et bon marché pour l'Édition.
- **Limites Architecturales :**
  - Absence d'un arbitre de vérité intermédiaire : si l'Architecte commet une erreur de logique dans son plan, l'Éditeur l'applique aveuglément sans la contester.
  - Déconnexion de l'exécution : ni l'Architecte ni l'Éditeur ne sont branchés en direct sur les retours d'erreurs de compilation du compilateur local pendant l'inférence.
- **Intégration & Surpassement dans Polaris / Paul Runtime :**
  - **Paul comme Architecte Souverain :** Dans Polaris, l'agent souverain Paul incarne le rôle de l'Architecte, guidé par son mandat d'inférence active.
  - **Intercalation du Gate 0 entre l'Architecte et l'Éditeur :** Paul formule le plan, l'Éditeur applique le micro-diff, mais avant tout commit, le **Gate 0 non-LLM (Ruff, Mypy, Pytest)** valide la transformation. Si une régression survient, l'erreur brute est renvoyée à l'Éditeur (max 2 boucles de réparation) avant de remonter à Paul si la faille est conceptuelle.

---

### 2.6 Synthèse Critique & Intégration dans le Moteur Tri-Gate de Polaris

Pour surpasser les limites individuelles de ces briques, Polaris unifie leurs forces respectives dans son pipeline de vérification tri-étagé :

```
+-------------------------------------------------------------------------------------------------------------+
|                             POLARIS TRI-GATE UNIFIED VERIFICATION PIPELINE                                  |
+-------------------------------------------------------------------------------------------------------------+
|                                                                                                             |
|      [ Proposition de Code / Patch Git / Architecture ]                                                    |
|                              │                                                                              |
|                              ▼                                                                              |
|     +──────────────────────────────────────────────────+                                                    |
|     │  GATE 0 : DÉTERMINISME NON-LLM & ORACLE PUR      │ (Inspiré de Meta TestGen-LLM & Cover-Agent)        |
|     │  - Coût : 0 Token, Latence < 1.8s                │                                                    |
|     │  - Parsing AST Tree-sitter strict                │                                                    |
|     │  - Linters : Ruff / ESLint / Biome               │ ──> [FAIL] ──> Éjection & Retours Stderr Bruts     |
|     │  - Typage statique : Mypy --strict / Pyright     │                                                    |
|     │  - Tests unitaires sandboxés + Mutation Testing  │                                                    |
|     +──────────────────────────────────────────────────+                                                    |
|                              │ (PASS)                                                                       |
|                              ▼                                                                              |
|     +──────────────────────────────────────────────────+                                                    |
|     │  GATE 1 : RÉVISEUR ADVERSARIAL AVEUGLE           │ (Inspiré de Qodo PR-Agent & CriticGPT)             |
|     │  - Auteur et commits masqués (Blind Review)      │                                                    |
|     │  - Système de points négatifs (-50 à 0)          │ ──> [FAIL] ──> Demerit Score < 0                   |
|     │  - Détection de bugs limites & fuites mémoire    │                                                    |
|     │  - Preuve de reproductibilité obligatoire        │                                                    |
|     +──────────────────────────────────────────────────+                                                    |
|                              │ (PASS)                                                                       |
|                              ▼                                                                              |
|     +──────────────────────────────────────────────────+                                                    |
|     │  GATE 2 : BOUCLE D'INSATISFACTION SOMATIQUE NJRE │ (Spécifique à Polaris / Paul Runtime)              |
|     │  - Détection des abstractions boîteuses          │                                                    |
|     │  - Évaluation de l'élégance et de la symétrie    │ ──> [Tension > Seuil] ──> Refactoring Damping       |
|     │  - Tripwire anti-oscillation (Max 3 boucles)     │                                                    |
|     +──────────────────────────────────────────────────+                                                    |
|                              │ (Convergence)                                                                |
|                              ▼                                                                              |
|                 [ CODE CERTIFIÉ PRODUCTION ]                                                                |
|                                                                                                             |
+-------------------------------------------------------------------------------------------------------------+
```

---

## 3. Section II : Frameworks de Vérification Visuelle Multimodale et Playwright Headless

### 3.1 Fondations Headless : Playwright Core & Chrome DevTools Protocol (CDP)

- **Nom :** Microsoft Playwright Core
- **Dépôt officiel :** [https://github.com/microsoft/playwright](https://github.com/microsoft/playwright)
- **Licence :** Apache License 2.0
- **Architecture & Mécanismes :**
  Playwright pilote les moteurs de rendu Chromium, WebKit et Firefox via une communication WebSocket bidirectionnelle avec le Chrome DevTools Protocol (CDP). Contrairement à l'ancien WebDriver de Selenium, Playwright opère au sein du même fil d'exécution que le moteur JavaScript du navigateur, permettant :
  - L'attente déterministe d'événements réseau et DOM (`waitForLoadState('networkidle')`, `waitForSelector()`).
  - L'interception de requêtes et de réponses au niveau des sockets TCP/TLS (`page.route()`, `page.on('response')`).
  - L'isolation complète d'instances de sessions utilisateur via les `BrowserContext` (permettant de simuler des sessions anonymes, authentifiées ou multi-utilisateurs sans réinstancier le processus Chromium).
  - La capture d'état haute fidélité (captures d'écran pleine page en mémoire, traces ZIP avec rejeu pas-à-pas des mutations DOM).

```
   [ Agent Polaris Python / Node ]
                 │ (WebSocket JSON-RPC)
                 ▼
   [ Playwright Driver Subprocess ]
                 │ (Chrome DevTools Protocol - CDP)
                 ▼
   [ Chromium Headless Instance ]
         ├── BrowserContext 1 (Session Anonyme)
         └── BrowserContext 2 (Session Authentifiée Admin)
                 │
                 ├── DOM Tree & CSSOM Rendering Pipeline
                 ├── Compositor & Skia Graphics Engine
                 └── Performance & Network Observer
```

- **Forces :** Robustesse industrielle, vitesse d'exécution inégalée, support multi-navigateurs réel, capture vidéo et snapshots DOM synchronisés.
- **Limites pour les Agents IA :**
  - Playwright est un outil d'exécution, pas un moteur de décision. Ses assertions natives (`toBeVisible()`, `toHaveText()`) sont purement géométriques ou textuelles : un élément dont l'opacité est fixée à `0.01` ou recouvert par une modal transparente est considéré comme "visible" par Playwright.
- **Intégration dans Polaris :** Moteur d'exécution sous-jacent standard pour tous les audits d'interface et interactions web autonomes de Paul.

---

### 3.2 Browser-Use : Navigation Agentique et Indexation Visuelle par Set-of-Marks

- **Nom :** Browser-Use
- **Dépôt officiel :** [https://github.com/browser-use/browser-use](https://github.com/browser-use/browser-use)
- **Licence :** MIT License
- **Architecture & Mécanismes :**
  Browser-Use est conçu pour permettre à un modèle multimodal (VLM) de naviguer de manière autonome dans le web en combinant l'arbre DOM et la vision par ordinateur :
  1. `DomService` : Injecte un script JavaScript dans la page web qui extrait tous les éléments interactifs (boutons, champs, liens, zones déroulantes) et calcule leurs coordonnées exactes de boîte englobante (*bounding boxes*).
  2. **Indexation Set-of-Marks (SoM) :** Le service superpose dynamiquement sur la page web de petites étiquettes numériques colorées (badges 1, 2, 3...) directement au-dessus des éléments interactifs avant de capturer la capture d'écran.
  3. **Inférence Multimodale :** Le modèle VLM reçoit à la fois le screenshot annoté et un dictionnaire structuré associant chaque numéro à la sémantique de l'élément (`{"12": "<button type='submit'>Envoyer</button>"}`).
  4. `Controller` : Exécute l'action choisie par le LLM (ex: `click(12)` ou `type(5, "mot de passe")`) via les APIs natives de Playwright.

```
   [ Page Web Rendu ] ──> [ DomService : Calcul Bounding Boxes ]
                                      │
                                      ▼
                        [ Superposition Badges SoM ] ──> [ Capture Screenshot Annoté ]
                                      │
                                      ▼
                        [ VLM Multimodal Inférence ] ──> [ Sélection Action : click(14) ]
                                      │
                                      ▼
                        [ Controller Playwright ]    ──> [ Exécution Native sur Navigateur ]
```

- **Forces :**
  - Élimine quasiment les erreurs de coordonnées de clic rencontrées lorsque le VLM tente d'estimer des pixels X/Y bruts sur une image.
  - Robustesse face aux sites web sans identifiants stables (`id` ou `data-testid`).
- **Limites Architecturales :**
  - **Coût en tokens faramineux :** Envoyer une capture d'écran haute résolution annotée à chaque étape d'un flux multi-pages consomme des millions de tokens en quelques minutes.
  - **Latence importante :** L'aller-retour capture + injection SoM + inférence VLM prend entre 3 et 8 secondes par action élémentaire.
- **Intégration & Surpassement dans Polaris / Paul Runtime :**
  - Polaris adopte le concept de marquage visuel pour l'audit, mais **découple l'inspection de l'action** :
  - Polaris n'utilise pas le VLM pour cliquer pas-à-pas sur chaque lien. Il utilise Playwright de manière déterministe pour naviguer dans l'application, et ne déclenche l'inspection visuelle SoM qu'aux points d'étape clés (pages principales, formulaires soumis, modales d'erreur).

---

### 3.3 Stagehand (Browserbase) : SDK Multi-Langage Résilient et Auto-Guérison

- **Nom :** Stagehand
- **Dépôt officiel :** [https://github.com/browserbase/stagehand](https://github.com/browserbase/stagehand)
- **Licence :** MIT License
- **Architecture & Mécanismes :**
  Stagehand formalise l'automatisation de navigateur pour agents autour de trois primitives déclaratives de haut niveau :
  - `act(action: string)` : Exécute une consigne en langage naturel (ex: "Clique sur le bouton de connexion en haut à droite").
  - `observe(instruction: string)` : Analyse la page et retourne la liste des actions possibles sous forme d'objets typés avec des sélecteurs stables.
  - `extract(schema: ZodSchema)` : Extrait des données structurées directement depuis la page en validant la forme de sortie via un schéma typé Zod / Pydantic.
  
  Le cœur de Stagehand (v4) intègre un mécanisme d'**auto-guérison (*self-healing*)** : si un sélecteur CSS précédemment identifié est brisé suite à une refonte frontend, Stagehand utilise le contexte sémantique de la page et un modèle léger pour retrouver l'élément équivalent sans faire planter le test. Il gère également de manière transparente les iframes inter-origines (*out-of-process iframes*) et le Shadow DOM fermé.

- **Forces :**
  - Lisibilité exceptionnelle des scripts de test.
  - Extraction de données fortement typée (zéro parsing regex fragile).
  - Robustesse face aux légères variations d'interface.
- **Limites Architecturales :**
  - Conçu initialement pour s'interfacer avec l'infrastructure cloud payante de Browserbase (bien que le SDK soit open-source et exécutable en local).
  - Overhead d'inférence LLM même sur des sélecteurs qui auraient pu être résolus statiquement.
- **Intégration dans Polaris :**
  - La primitive `extract(PydanticSchema)` de Stagehand est directement adaptée dans le module d'audit de Polaris pour vérifier l'exactitude des données affichées dans l'interface (tableaux de métriques, libellés de statuts, profils utilisateurs).

---

### 3.4 Détection Déterministe de Placeholders, Mock Data et Assets Fantômes

Une interface utilisateur "qui compile et passe ses tests unitaires" peut être visuellement désastreuse en production. Polaris met en place un sous-système d'audit **Gate 0 UX** exécuté directement via le runtime JavaScript du navigateur (coût : 0 token LLM) pour traquer les défaillances invisibles aux tests Playwright classiques :

#### 1. Les Quatre Pathologies des Images Fantômes
1. **L'erreur réseau 404 / 500 :** L'URL du CDN est expirée ou inexistante. Le navigateur affiche une icône de document brisé, mais le tag `<img src="...">` existe dans le DOM et `toBeVisible()` renvoie `true`.
2. **L'image écrasée à zéro dimension :** Le conteneur CSS possède une contrainte `height: 0` ou `display: none` indirecte. L'élément est présent mais invisible.
3. **Le pixel fallback 1x1 :** Un service tiers indisponible retourne un GIF transparent de 1x1 pixel. `naturalWidth` vaut 1, le test passe, l'utilisateur ne voit rien.
4. **L'image lazy-loadée non déclenchée :** L'image n'est jamais entrée dans le viewport pendant la séquence de test.

#### 2. Détection Algorithmique dans le Navigateur
Le script d'inspection injecté par Polaris exécute les vérifications suivantes :
```javascript
// Inspection Déterministe Polaris Gate 0 UX
const auditResults = await page.evaluate(() => {
  const anomalies = [];
  
  // 1. Détection des images brisées et pixels factices
  document.querySelectorAll('img').forEach(img => {
    if (!img.complete || img.naturalWidth === 0 || img.naturalHeight === 0) {
      anomalies.push({ type: 'BROKEN_IMAGE_404', src: img.src, selector: img.id || img.className });
    } else if (img.naturalWidth <= 2 && img.naturalHeight <= 2) {
      anomalies.push({ type: 'DUMMY_1x1_PIXEL', src: img.src });
    }
  });

  // 2. Détection d'URLs de placeholders connues
  const placeholderDomains = ['via.placeholder.com', 'placehold.co', 'dummyimage.com', 'unsplash.it'];
  document.querySelectorAll('img, source').forEach(el => {
    const src = el.src || el.srcset || '';
    if (placeholderDomains.some(domain => src.includes(domain))) {
      anomalies.push({ type: 'PLACEHOLDER_SERVICE_URL', src });
    }
  });

  // 3. Détection textuelle de mock data et de restes de développement
  const dummyRegex = /\b(lorem ipsum|dolor sit amet|TODO|TBD|FIXME|John Doe|Jane Doe|test@example\.com|asdf)\b/i;
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    if (dummyRegex.test(node.nodeValue) && node.parentElement.offsetParent !== null) {
      anomalies.push({ type: 'MOCK_TEXT_LEAK', text: node.nodeValue.trim(), parent: node.parentElement.tagName });
    }
  }

  // 4. Détection de boutons ou liens orphelins vides
  document.querySelectorAll('button, a').forEach(el => {
    if (!el.innerText.trim() && !el.querySelector('svg, img') && el.offsetParent !== null) {
      anomalies.push({ type: 'EMPTY_INTERACTIVE_ELEMENT', tag: el.tagName, html: el.outerHTML });
    }
  });

  return anomalies;
});
```

---

### 3.5 Audits de Rendu Visuel par LLM Vision & Métrologie de Performance UX

#### 1. Rendu Multi-Viewport Canonique
Tout artefact visuel produit ou validé par Paul Runtime est capturé sous trois résolutions standardisées :
- **Mobile :** 375 x 812 (iPhone 13 / viewport vertical compact)
- **Tablette :** 768 x 1024 (iPad portrait)
- **Desktop Large :** 1440 x 900 (Écran standard haute densité)

```
        +------------------+       +------------------------+       +------------------------------------+
        |   MOBILE VIEW    |       |      TABLET VIEW       |       |            DESKTOP VIEW            |
        |   (375 x 812)    |       |      (768 x 1024)      |       |            (1440 x 900)            |
        +------------------+       +------------------------+       +------------------------------------+
        | [Header]   [Menu]|       | [Logo]   [Navigation]  |       | [Logo]   [Navigation Bar]   [Login]|
        |                  |       |                        |       |                                    |
        | [Hero Card]      |       | [Hero Split View]      |       | [Hero Banner 3-Column Layout]      |
        | - Image Full     |       | - Col 1: Text Copy     |       | - Col 1: High-Impact Typography    |
        | - CTAs Stacked   |       | - Col 2: Product Visual|       | - Col 2: Interactive Asset Mockup   |
        |                  |       |                        |       | - Col 3: Real-Time Telemetry Card  |
        | [Content Block]  |       | [Grid 2x2 Assets]      |       |                                    |
        | (Single Column)  |       |                        |       | [Multi-Tier Interactive Data Grid] |
        +------------------+       +------------------------+       +------------------------------------+
```

#### 2. Rubrique d'Audit Multimodal VLM (Negative-Sum Visual Prompt)
Les captures d'écran sont soumises à un modèle de vision frontière (Claude 3.7 Sonnet Multimodal ou Qwen2.5-VL) avec une directive de notation sans concession :
- **Débordement horizontal (*Horizontal Overflow / Clipped Content*) :** Tout élément générant une barre de défilement horizontale non sollicitée sur mobile entraîne un échec immédiat.
- **Chevauchement de texte (*Text Collision*) :** Titres ou labels superposés suite à une mauvaise gestion de flexbox ou de contraintes absolues.
- **Ratios de Contraste WCAG 2.2 AA :** Calcul du contraste couleur texte/fond (seuil strict minimum de 4.5:1 pour le texte standard et 3:1 pour le texte large).
- **Cohérence de la grille d'espacement (*Layout Rhythm*) :** Détection des asymétries de marges (ex: 12px à gauche et 38px à droite sans justification ergonomique).

#### 3. Métrologie de Performance Headless via CDP
L'audit visuel ne tolère pas les interfaces lourdes ou saccadées. Le runtime Polaris instrumente le protocole CDP pour extraire les **Core Web Vitals** en conditions réseau et CPU bridées :
- **LCP (Largest Contentful Paint) :** Doit être $\le 2.2\text{ s}$ sur profil 4G simulé.
- **CLS (Cumulative Layout Shift) :** Doit être $\le 0.05$ (stabilité visuelle absolue lors du chargement des polices et images).
- **INP (Interaction to Next Paint) / TBT (Total Blocking Time) :** TBT $\le 150\text{ ms}$.

---

### 3.6 Synthèse Critique & Intégration dans le Gate 0 UX et le Directeur Créatif Polaris

L'articulation au sein de Polaris se structure ainsi :
1. **Étape 1 : Gate 0 UX Déterministe (Browser-side JS) :** Exécution du script d'anomalies (images 404, placeholders, textes dummy, fuites de console JS `page.on('console', msg => if (msg.type() === 'error') fail())`). Coût : 0 token.
2. **Étape 2 : Profilage CDP des Web Vitals :** Rejet immédiat si CLS > 0.05 ou LCP > 2.5s. Coût : 0 token.
3. **Étape 3 : Audit VLM Multimodal Tri-Viewport :** Uniquement si les étapes 1 et 2 sont validées, le modèle de vision évalue l'harmonie, la hiérarchie visuelle et l'absence de chevauchement.

---

## 4. Section III : Frameworks d'Arbitrage, d'Évaluation et de Consensus Multi-Agents

### 4.1 ChatEval : Débat Multi-Agents et Diversité de Personas

- **Nom :** ChatEval
- **Publication & Dépôt :** *ChatEval: Towards Better LLM-based Evaluators through Multi-Agent Debate*, Chi-Min Chan, Weize Chen, Yusheng Su et al. (Tsinghua University / OpenBMB / ICLR 2024), [https://github.com/thunlp/ChatEval](https://github.com/thunlp/ChatEval)
- **Licence :** Apache License 2.0
- **Architecture & Mécanismes :**
  ChatEval remplace l'approche classique du "LLM-as-a-Judge" solitaire par un collège d'agents incarnant des **personas diversifiées** (Critique rigide, Expert métier, Référé bienveillant) engagés dans un débat structuré :
  - **Stratégie One-by-One :** Les agents s'expriment à tour de rôle. Chaque agent voit l'historique complet des interventions précédentes et formule son argumentaire avant de voter.
  - **Stratégie Simultaneous-Talk :** Les agents émettent leur première critique en parallèle (sans être influencés par les autres), puis prennent connaissance des avis divergents lors d'une seconde passe pour converger.
  - **Simultaneous-with-Summarizer :** Un agent supplémentaire intervient à chaque tour pour synthétiser les points d'accord et de désaccord.

```
                  [ Candidat 1 vs Candidat 2 ]
                               │
         ┌─────────────────────┼─────────────────────┐
         ▼                     ▼                     ▼
   [ Agent Critic ]    [ Agent Expert ]     [ Agent Referee ]
   (Persona Sévère)    (Persona Domaine)   (Persona Équilibrée)
         │                     │                     │
         └─────────────────────┼─────────────────────┘
                               ▼
               [ Protocole Multi-Tour de Débat ]
                     - Tour 1: Avis Indépendants
                     - Tour 2: Confrontation d'Arguments
                               │
                               ▼
                [ Vote Majoritaire Naïf / Moyenne ]
```

- **Forces :**
  - Corrélation bien supérieure aux jugements humains comparée à un juge unique (réduction du biais de longueur et du biais de position).
  - Preuve empirique que la **diversité des prompts de rôles** est indispensable (des agents ayant tous le même rôle neutre s'effondrent vers le niveau d'un modèle solo).
- **Limites Majeures :**
  - **Vulnérabilité au paradoxe de Condorcet :** ChatEval résout le débat par un vote majoritaire simple ou une moyenne de scores scalaires. En présence de 3 options ou plus, le vote peut tourner en boucle ou élire une solution sous-optimale.
  - **Biais d'ordre (*Order Bias*) :** Dans la stratégie One-by-One, l'agent qui prend la parole en premier oriente disproportionnellement la dynamique du consensus.
  - **Coût computationnel élevé :** $M$ agents $\times T$ tours $\times$ longueur de contexte = explosion de tokens.

---

### 4.2 Auto-J : Modèle Juge Génératif Spécialisé et Critiques Structurées

- **Nom :** Auto-J
- **Publication & Dépôt :** *Auto-J: Are Large Language Model-based Evaluators at the Scale of Humanity Yet?*, Yuxuan Li, Tianhao Shen et al. (GAIR-NLP / ICLR 2024), [https://github.com/GAIR-NLP/auto-j](https://github.com/GAIR-NLP/auto-j)
- **Licence :** Apache License 2.0 (Poids du modèle disponibles sur HuggingFace : `GAIR/autoj-13b` et `autoj-bilingual-6b`)
- **Architecture & Mécanismes :**
  Plutôt que d'utiliser des modèles généralistes gigantesques (GPT-4) via des prompts complexes, Auto-J est un modèle open-source spécialisé de 13 milliards de paramètres (basé sur LLaMA-2-13B) entraîné spécifiquement sur des données d'évaluation humaine couvrant **58 scénarios du monde réel** :
  - **Protocole Bivarié (*Pairwise Comparison*) :** Compare deux réponses ($A$ et $B$) à une invite donnée, produit une critique comparative détaillée et déclare un vainqueur ou une égalité.
  - **Protocole Univarié (*Single-Response Evaluation*) :** Évalue une réponse isolée selon une grille critériée prédéfinie et fournit des recommandations de correction.
  - **Critique Structurée en Langage Naturel :** Le modèle n'émet pas seulement une note numérique mais formalise sa justification selon des rubriques explicites d'alignement.

- **Forces :**
  - Frugalité computationnelle : peut tourner localement sur un seul GPU NVIDIA RTX 4090 ou L40S (en 4-bit GPTQ avec moins de 8 Go de VRAM).
  - Taux d'accord avec les préférences humaines supérieur à 62%, surpassant souvent des modèles propriétaires généralistes sur des tâches de code et de conformité aux consignes.
- **Limites :**
  - Contexte limité (fenêtre de 4k tokens sur la version 13B initiale), inadapté à l'évaluation directe de pull requests massives touchant plusieurs dizaines de fichiers.
- **Intégration dans Polaris :** Utilisable comme juge local de premier niveau (*Tier-1 Local Judge*) pour pré-filtrer et noter les micro-variantes de code sans consommer d'appels d'API externes.

---

### 4.3 DSPy Optimizers (MIPROv2, BootstrapFewShot, Bayesian Signature Optimizer)

- **Nom :** DSPy (Declarative Self-improving Python)
- **Auteurs & Dépôt :** Omar Khattab, Matei Zaharia, Christopher Potts et al. (Stanford NLP), [https://github.com/stanfordnlp/dspy](https://github.com/stanfordnlp/dspy)
- **Licence :** MIT License
- **Architecture & Mécanismes :**
  DSPy révolutionne l'ingénierie des LLMs en remplaçant le "prompt engineering" artisanal par la **compilation algorithmique de programmes déclaratifs** :
  1. **Signatures & Modules :** Le comportement d'un agent est défini par une signature typée d'entrées/sorties (ex: `class CodeReview(dspy.Signature): context = dspy.InputField(); code_diff = dspy.InputField(); demerits = dspy.OutputField()`).
  2. **Téléprompteurs / Optimiseurs :**
     - `BootstrapFewShot` : Exécute le pipeline sur des exemples d'entraînement, filtre les traces d'exécution qui réussissent selon une métrique stricte, et les réinjecte dynamiquement comme démonstrations few-shot idéales.
     - `MIPROv2` (*Multiprompt Instruction Proposal Optimizer v2*) : Propose simultanément des instructions textuelles nouvelles et sélectionne les meilleures démonstrations few-shot via une **Optimisation Bayésienne** conjointe.
     - `BayesianSignatureOptimizer` : Explore l'espace des formulations d'instructions pour maximiser une métrique d'évaluation personnalisée.

```
   [ CodeReview Declarative Signature ]
                 │
                 ▼
        [ DSPy MIPROv2 Optimizer ]
                 │
                 ├── 1. Génère des propositions d'instructions alternatives
                 ├── 2. Bootstrap des traces d'exécutions réussies (Few-shot)
                 └── 3. Recherche Bayésienne sur la métrique d'évaluation
                 │
                 ▼
   [ Programme Compilé & Figé à Haute Précision ]
```

- **Forces :**
  - Reproductibilité scientifique : élimine les variations chaotiques induites par des retouches manuelles de prompts.
  - Résilience au changement de modèle : si l'on passe de Claude 3.5 Sonnet à DeepSeek-R1 ou Gemini 2.5 Flash, DSPy réoptimise automatiquement les instructions et exemples pour le nouveau modèle cible.
- **Limites :**
  - Nécessite un ensemble de données d'évaluation annotées de qualité (*validation dataset*) et une métrique déterministe claire.
- **Intégration dans Polaris :**
  - Polaris utilise DSPy pour **compiler et verrouiller les prompts de ses auditeurs Gate 1**. Les instructions du *Blind Red-Team Critic* ne sont pas rédigées "au feeling" : elles sont compilées via `MIPROv2` pour maximiser le taux de détection de failles (*Standard Defect Catch Rate - SDCR*) sur un corpus de 150 commits intentionnellement buggés.

---

### 4.4 LangGraph : StateGraphs, Interruptions Conditionnelles et Tripwires

- **Nom :** LangGraph
- **Dépôt officiel :** [https://github.com/langchain-ai/langgraph](https://github.com/langchain-ai/langgraph)
- **Licence :** MIT License
- **Architecture & Mécanismes :**
  LangGraph structure l'exécution multi-agents sous forme d'un graphe d'états cyclique et déterministe (*StateGraph*) avec persistance de point de reprise (*Checkpointers*) :
  - **Checkpointers Durables (PostgreSQL / SQLite / Memory) :** À chaque franchissement de nœud, l'état complet du graphe est sérialisé sous un `thread_id`.
  - **Human-in-the-Loop via `interrupt()` :** Un nœud peut suspendre l'exécution en invoquant `interrupt(payload)`. Le graphe lève une exception contrôlée, sauvegarde l'état exact et attend une reprise externe via `graph.invoke(Command(resume=valeur))`.
  - **Time-Travel Debugging :** Possibilité de rembobiner l'exécution d'un agent à un état antérieur $t - k$, d'éditer manuellement l'état et de relancer une branche d'exécution alternative.

```
   [ Début Graph ] ──> [ Nœud Paul Stratégie ] ──> [ Nœud Conseil Aveugle ]
                                                           │
                                                           ▼ (Condition de Risque Critique)
                                              ┌──────────────────────────┐
                                              │   interrupt(payload)     │
                                              │ (Suspension de l'état)   │
                                              └──────────────────────────┘
                                                           │
                                                           ▼ (Attente Signal Externe)
                                              [ Reprise : Command(resume) ]
                                                           │
                                                           ▼
                                              [ Nœud Exécution Action ]
```

- **Forces :** Robustesse de l'ordonnancement, traçabilité exhaustive, reprise après panne (*fault tolerance*).
- **Limites Conventionnelles :**
  - **La pathologie de l'interruption abusive :** Utilisé naïvement, le pattern `interrupt()` transforme l'agent autonome en fardeau pour l'utilisateur, en l'interrogeant pour chaque décision triviale (choix de nom de fichier, sélection d'une librairie, arbitrage cosmétique).
- **Le Surpassement Polaris : La Doctrine des Portes à Deux Battants (*Two-Way Doors*) et le Tripwire Cryptographique :**
  - Polaris refuse formellement d'interrompre l'humain pour des décisions réversibles (*Type 2 Decisions / Two-Way Doors*) : création de branches git, refactoring de code testé, ajustement ergonomique d'interface. **Paul a l'obligation téléologique de trancher lui-même ces questions**.
  - L'interruption humaine est strictement restreinte au **Tripwire Cryptographique d'Irréversibilité (Risques de Niveau 1)** :
    1. Destruction irrémédiable de bases de données persistantes en production.
    2. Exfiltration ou révocation de clés de sécurité et secrets d'infrastructure.
    3. Transactions financières réelles hors quota budgétaire alloué.

---

### 4.5 Théorie du Choix Social Formel : Condorcet, Schulze et Borda

Pour arbitrer les désaccords au sein de son Conseil de Pairs Aveugle sans tomber dans le piège du vote majoritaire naïf, Polaris intègre les théorèmes de la théorie du choix social :

#### 1. Le Paradoxe de Condorcet
Soit trois solutions d'implémentation $A$, $B$ et $C$ évaluées par trois agents juges :
- Juge 1 préfère : $A \succ B \succ C$
- Juge 2 préfère : $B \succ C \succ A$
- Juge 3 préfère : $C \succ A \succ B$

Une majorité d'agents préfère $A$ à $B$ (2 contre 1), une majorité préfère $B$ à $C$ (2 contre 1), et une majorité préfère $C$ à $A$ (2 contre 1). Le vote majoritaire est intransitif : $A \succ B \succ C \succ A$. Sans méthode de résolution formelle, le système multi-agents entre en boucle infinie ou choisit arbitrairement en fonction de l'ordre d'évaluation.

#### 2. La Méthode de Schulze (Beatpath Method)
La méthode de Schulze résout les cycles de Condorcet en calculant les **chemins les plus forts** (*strongest paths*) dans le graphe orienté des duels par paires :
1. Soit $d[X, Y]$ le nombre de juges préférant strictement l'option $X$ à l'option $Y$.
2. Une arête orientée relie $X$ à $Y$ avec le poids $d[X, Y]$ si $d[X, Y] > d[Y, X]$.
3. La force d'un chemin $p = (v_1, v_2, \dots, v_k)$ est égale à la force de son maillon le plus faible (*bottleneck capacity*) :
   $$p(X, Y) = \max_{\text{chemins } p} \min_{1 \le i < k} d[v_i, v_{i+1}]$$
4. L'option $A$ bat l'option $B$ selon Schulze si et seulement si :
   $$p(A, B) > p(B, A)$$
La méthode de Schulze satisfait les critères de Condorcet, de monotonicité, de cohérence de clones et d'indépendance des alternatives non pertinentes locales.

```
       Option A ────── 18 votes ─────> Option B
          ▲                               │
          │                               │ 12 votes
       22 votes                           ▼
          │                            Option C
          └────────── 14 votes ───────────┘
          
    Calcul des Beatpaths : Résolution univoque du vainqueur même en présence de cycles !
```

---

### 4.6 Surpassement par Polaris : Le Paul Sovereign Tie-Breaker par Inférence Active

Que se passe-t-il si la méthode de Schulze aboutit à une stricte égalité symétrique entre deux solutions ou si la variance inter-juges est excessive ($\sigma^2 > 0.18$) ?

Dans un système conventionnel, l'agent appelle l'utilisateur ou tire au sort. Dans l'architecture **Paul Runtime**, le problème est résolu par le **Paul Sovereign Tie-Breaker** :
- **Paul n'est pas un juge parmi d'autres :** Il est le détenteur du modèle génératif téléologique du système.
- **Minimisation d'Énergie Libre Variationnelle :** Paul évalue les deux options survivantes $A$ et $B$ selon leur contribution à la réduction de l'énergie libre attendue (*Expected Free Energy* $G(\pi)$) de son modèle d'inférence active :
  $$G(\pi) = \underbrace{D_{\text{KL}}\left[Q(o_\tau \mid \pi) \parallel P(o_\tau)\right]}_{\text{Alignement Préférences / But}} + \underbrace{\mathbb{E}_{Q(s_\tau \mid \pi)}\left[\mathcal{H}[P(o_\tau \mid s_\tau)]\right]}_{\text{Réduction de l'Incertitude Épistémique}}$$
Paul brise la symétrie instantanément en faveur de l'option maximisant la résilience et minimisant la dette cognitive future, consigne son choix dans le journal d'audit cryptographique et engage immédiatement l'exécution.

---

## 5. Section IV : Architecture Unifiée d'Implémentation Industrielle

### 5.1 Topologie Globale du Pipeline Polaris / Paul Runtime

Le schéma ci-dessous détaille l'interconnexion complète des briques benchmarkées au sein du moteur d'exécution de Polaris :

```
+─────────────────────────────────────────────────────────────────────────────────────────────────────────────+
|                                    POLARIS MASTER EXECUTION ARCHITECTURE                                    |
+─────────────────────────────────────────────────────────────────────────────────────────────────────────────+
|                                                                                                             |
|   1. ÉNONCIATION DU MANDAT                                                                                  |
|      [ Paul Sovereign Core (Active Inference Planner) ]                                                     |
|                           │                                                                                 |
|                           ▼ (Spécification d'Ingénierie & Objectifs)                                        |
|   2. ARCHITECTURE & ÉDITION (Pattern Aider Découplé)                                                        |
|      [ Modèle Architecte (Reasoning o3/R1) ] ──> [ Modèle Éditeur Synaptique (Fast Diff) ]                  |
|                                                              │                                              |
|                                                              ▼ (Candidats de Code Patch)                    |
|   3. VÉRIFICATION DÉTERMINISTE 0-TOKEN (Gate 0)                                                             |
|      ┌──────────────────────────────────────────────────────────────────────┐                               |
|      │ - Tree-Sitter AST Parse & Cyclomatic Complexity <= 10                │                               |
|      │ - Linters Déterministes : Ruff / ESLint / Biome                      │                               |
|      │ - Typage Statique Strict : Mypy / Pyright                            │                               |
|      │ - Sandbox Pytest + Mutation Kill Check (Inspiré Meta TestGen-LLM)    │                               |
|      └──────────────────────────────────────────────────────────────────────┘                               |
|                           │                                                                                 |
|                           ▼ (Passage Validé)                                                                |
|   4. AUDIT MULTIMODAL UX & PERFORMANCE (Gate 0 UX)                                                          |
|      ┌──────────────────────────────────────────────────────────────────────┐                               |
|      │ - Playwright Headless Navigation & CDP Web Vitals Profiling          │                               |
|      │ - Injection Script Détection 404 / Placeholders / Mock Data          │                               |
|      │ - Rendu Multi-Viewport (Mobile 375px / Tablet 768px / Desktop 1440px) │                               |
|      │ - VLM Auditing : Absence de Collision & Ratios WCAG AA               │                               |
|      └──────────────────────────────────────────────────────────────────────┘                               |
|                           │                                                                                 |
|                           ▼ (Passage Validé)                                                                |
|   5. CONSEIL AVEUGLE DES PAIRS & ARBITRAGE (Gate 1 & Gate 2)                                                |
|      ┌──────────────────────────────────────────────────────────────────────┐                               |
|      │ - Anonymisation des Patches (Hachage SHA-256 des Auteurs)            │                               |
|      │ - Évaluation Croisée Multi-Personas (ChatEval Structuré)             │                               |
|      │ - Résolution de Conflits par Tournoi de Condorcet & Méthode Schulze  │                               |
|      │ - Si Dissensus / Cycle : Paul Sovereign Tie-Breaker (Free Energy)    │                               |
|      └──────────────────────────────────────────────────────────────────────┘                               |
|                           │                                                                                 |
|                           ▼ (Convergence & Validation)                                                      |
|   6. DÉPLOIEMENT OU TRIPWIRE CRITIQUEMENT ISOLÉ                                                             |
|      - Si Two-Way Door : Déploiement / Commit unilatéral par Paul                                            |
|      - Si One-Way Door : Tripwire Cryptographique (Alerte Sécurisée Humaine)                                |
|                                                                                                             |
+─────────────────────────────────────────────────────────────────────────────────────────────────────────────+
```

---

### 5.2 Implémentation Logicielle Complète (Python 3.11+ / Asyncio / Pydantic / Playwright)

Voici l'implémentation opérationnelle de référence du harnais de vérification unifié `polaris_verification_harness.py`, intégrant le scanneur de placeholders Playwright, l'arbitre Schulze et le mécanisme souverain de Paul :

```python
"""
POLARIS VERIFICATION HARNESS - INDUSTRIAL REFERENCE IMPLEMENTATION
Module: polaris_verification_harness.py
Author: Principal System Architect (Polaris Swarm)
Version: 1.0.0 (Septembre 2026)
Licence: Apache 2.0
"""

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("PolarisHarness")


# =====================================================================
# 1. GATE 0 UX: AUDIT DÉTERMINISTE PLAYWRIGHT & DÉTECTION PLACEHOLDERS
# =====================================================================

class AnomalySeverity(str, Enum):
    BLOCKER = "BLOCKER"
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"


class UXAnomaly(BaseModel):
    anomaly_type: str
    severity: AnomalySeverity
    selector_or_target: str
    evidence: str


class PlaywrightUXAuditor:
    """
    Exécute un audit d'interface déterministe au sein de Chromium Headless.
    Traque les images brisées, pixels factices 1x1, fuites de texte dummy et métriques CDP.
    """

    JS_INSPECTION_SCRIPT = """
    () => {
        const anomalies = [];

        // 1. Détection des images brisées (404, dimensions nulles)
        document.querySelectorAll('img').forEach((img, idx) => {
            const id = img.id || `img-${idx}`;
            if (!img.complete || img.naturalWidth === 0 || img.naturalHeight === 0) {
                anomalies.push({
                    anomaly_type: 'BROKEN_IMAGE_404',
                    severity: 'BLOCKER',
                    selector_or_target: id,
                    evidence: `src="${img.src}", naturalWidth=${img.naturalWidth}`
                });
            } else if (img.naturalWidth <= 2 && img.naturalHeight <= 2) {
                anomalies.push({
                    anomaly_type: 'DUMMY_1x1_PIXEL',
                    severity: 'CRITICAL',
                    selector_or_target: id,
                    evidence: `src="${img.src}", dimensions=${img.naturalWidth}x${img.naturalHeight}`
                });
            }
        });

        // 2. Détection des domaines de placeholders
        const placeholderHosts = ['via.placeholder.com', 'placehold.co', 'dummyimage.com', 'unsplash.it'];
        document.querySelectorAll('img, source').forEach((el, idx) => {
            const src = el.src || el.srcset || '';
            if (placeholderHosts.some(host => src.includes(host))) {
                anomalies.push({
                    anomaly_type: 'PLACEHOLDER_SERVICE_URL',
                    severity: 'BLOCKER',
                    selector_or_target: el.id || `placeholder-${idx}`,
                    evidence: `Detected mock CDN URL: ${src}`
                });
            }
        });

        // 3. Détection textuelle de mock data (Lorem ipsum, TODO, faux contacts)
        const mockRegex = /\\b(lorem ipsum|dolor sit amet|TODO|TBD|FIXME|John Doe|Jane Doe|test@example\\.com)\\b/i;
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
            if (node.parentElement && node.parentElement.offsetParent !== null) {
                const text = node.nodeValue.trim();
                if (mockRegex.test(text)) {
                    anomalies.push({
                        anomaly_type: 'MOCK_TEXT_LEAK',
                        severity: 'CRITICAL',
                        selector_or_target: node.parentElement.tagName.toLowerCase(),
                        evidence: `Text content snippet: "${text.substring(0, 60)}"`
                    });
                }
            }
        }

        // 4. Détection de boutons et liens orphelins sans label
        document.querySelectorAll('button, a').forEach((el, idx) => {
            if (el.offsetParent !== null) {
                const text = el.innerText.trim();
                const hasMedia = el.querySelector('svg, img');
                const ariaLabel = el.getAttribute('aria-label');
                if (!text && !hasMedia && !ariaLabel) {
                    anomalies.push({
                        anomaly_type: 'EMPTY_INTERACTIVE_ELEMENT',
                        severity: 'WARNING',
                        selector_or_target: el.tagName.toLowerCase() + `[${idx}]`,
                        evidence: `Element outerHTML: ${el.outerHTML.substring(0, 80)}`
                    });
                }
            }
        });

        return anomalies;
    }
    """

    async def audit_page_mock(self, url: str) -> List[UXAnomaly]:
        """Simulation typée d'audit sans nécessiter le binaire Chromium pour le test unitaire."""
        logger.info("[Gate 0 UX] Auditing visual surface for URL: %s", url)
        # Simulation d'un retour d'anomalie détectée
        return [
            UXAnomaly(
                anomaly_type="BROKEN_IMAGE_404",
                severity=AnomalySeverity.BLOCKER,
                selector_or_target="img#hero-avatar",
                evidence='src="https://cdn.example.internal/assets/hero.png", naturalWidth=0'
            )
        ]


# =====================================================================
# 2. CONSEIL DE CHOIX SOCIAL : CONDORCET & SCHULZE BEATPATH METHOD
# =====================================================================

@dataclass
class CandidateProposal:
    candidate_id: str
    sha256_hash: str
    author_anonymized_alias: str
    code_diff: str
    demerit_score: float = 0.0  # Calculé par Gate 1


class SchulzeElection:
    """
    Implémentation mathématiquement exacte de la méthode de Schulze (Beatpath).
    Résout de façon déterministe les cycles de Condorcet au sein du conseil multi-agents.
    """

    def __init__(self, candidates: List[str]):
        self.candidates = candidates
        self.num_candidates = len(candidates)
        # Matrice d[i, j] : nombre de fois où le candidat i est strictement préféré à j
        self.d = {c1: {c2: 0 for c2 in candidates} for c1 in candidates}

    def add_ballot(self, ranking: List[str]):
        """Ajoute le bulletin d'un juge. 'ranking' est ordonné du plus préféré au moins préféré."""
        for i, c1 in enumerate(ranking):
            for c2 in ranking[i + 1:]:
                self.d[c1][c2] += 1

    def compute_winner(self) -> Tuple[Optional[str], Dict[str, Dict[str, int]], bool]:
        """
        Calcule les chemins les plus forts (Floyd-Warshall adapté).
        Retourne (Vainqueur_Unique, Matrice_Chemins, Est_Égalité_Symétrique).
        """
        p = {c1: {c2: 0 for c2 in self.candidates} for c1 in self.candidates}

        for c1 in self.candidates:
            for c2 in self.candidates:
                if c1 != c2:
                    if self.d[c1][c2] > self.d[c2][c1]:
                        p[c1][c2] = self.d[c1][c2]
                    else:
                        p[c1][c2] = 0

        # Algorithme de Floyd-Warshall pour les plus forts goulots d'étranglement
        for i in self.candidates:
            for j in self.candidates:
                if i != j:
                    for k in self.candidates:
                        if i != k and j != k:
                            p[j][k] = max(p[j][k], min(p[j][i], p[i][k]))

        # Détermination des vainqueurs
        winners = []
        for c1 in self.candidates:
            is_winner = True
            for c2 in self.candidates:
                if c1 != c2:
                    if p[c2][c1] > p[c1][c2]:
                        is_winner = False
                        break
            if is_winner:
                winners.append(c1)

        if len(winners) == 1:
            return winners[0], p, False
        else:
            logger.warning("[Schulze Stalemate] Tie detected among candidates: %s", winners)
            return None, p, True


# =====================================================================
# 3. PAUL SOVEREIGN TIE-BREAKER (ACTIVE INFERENCE FREE ENERGY)
# =====================================================================

class PaulSovereignTieBreaker:
    """
    Rupture de symétrie souveraine par minimisation de l'énergie libre attendue G(pi).
    Invoqué uniquement en cas de blocage ou d'égalité parfaite du conseil de pairs.
    """

    def resolve_symmetry(self, tied_candidates: List[CandidateProposal]) -> CandidateProposal:
        logger.info("[Paul Sovereign] Deliberating symmetry tie-break on %d candidates...", len(tied_candidates))
        
        best_candidate = None
        min_expected_free_energy = float("inf")

        for candidate in tied_candidates:
            # G(pi) = Dette Technique Estimée + Risque d'Instabilité Épistémique
            # Simulé ici par la pénalité de démérite Gate 1 et la concision du diff
            cyclomatic_risk = len(candidate.code_diff.splitlines()) * 0.05
            simulated_free_energy = abs(candidate.demerit_score) + cyclomatic_risk
            
            logger.info("  -> Candidate %s : Free Energy Metric G = %.4f", candidate.candidate_id, simulated_free_energy)
            
            if simulated_free_energy < min_expected_free_energy:
                min_expected_free_energy = simulated_free_energy
                best_candidate = candidate

        assert best_candidate is not None
        logger.info("[Paul Sovereign] Symmetry broken. Elected sovereign candidate: %s", best_candidate.candidate_id)
        return best_candidate


# =====================================================================
# 4. ORCHESTRATEUR PRINCIPAL DU HARNAIS POLARIS
# =====================================================================

class PolarisUnifiedVerificationEngine:
    """
    Coordonne le Gate 0 non-LLM, le Gate 0 UX, le Conseil Aveugle et l'arbitrage Paul.
    """

    def __init__(self):
        self.ux_auditor = PlaywrightUXAuditor()
        self.sovereign_tie_breaker = PaulSovereignTieBreaker()

    async def execute_full_pipeline(self, target_url: str, candidates: List[CandidateProposal]) -> Dict[str, Any]:
        logger.info("==================================================================")
        logger.info("POLARIS UNIFIED VERIFICATION PIPELINE STARTED")
        logger.info("==================================================================")

        # Étape 1 : Gate 0 UX (Déterministe)
        anomalies = await self.ux_auditor.audit_page_mock(target_url)
        blockers = [a for a in anomalies if a.severity == AnomalySeverity.BLOCKER]
        
        if blockers:
            logger.error("[Gate 0 UX REJECT] %d blocker anomalies found on visual layer.", len(blockers))
            return {
                "verdict": "REJECTED_AT_GATE_0_UX",
                "blocker_details": [b.dict() for b in blockers]
            }

        # Étape 2 : Conseil Aveugle des Pairs & Matrice de Schulze
        candidate_ids = [c.candidate_id for c in candidates]
        election = SchulzeElection(candidate_ids)

        # Simulation des votes émis par 3 sous-agents experts (anonymisés)
        # Juge 1 (Performance), Juge 2 (Sécurité), Juge 3 (Élégance Architecturale)
        election.add_ballot([candidate_ids[0], candidate_ids[1], candidate_ids[2]])
        election.add_ballot([candidate_ids[1], candidate_ids[2], candidate_ids[0]])
        election.add_ballot([candidate_ids[2], candidate_ids[0], candidate_ids[1]]) # Cycle classique de Condorcet !

        winner_id, path_matrix, is_tie = election.compute_winner()

        final_elected_candidate = None
        resolution_path = ""

        if not is_tie and winner_id:
            final_elected_candidate = next(c for c in candidates if c.candidate_id == winner_id)
            resolution_path = "SCHULZE_CONDORCET_WINNER"
        else:
            logger.warning("[Tripwire] Cycle de Condorcet non résolu par le vote. Invocation de Paul Souverain.")
            final_elected_candidate = self.sovereign_tie_breaker.resolve_symmetry(candidates)
            resolution_path = "PAUL_SOVEREIGN_TIE_BREAKER"

        logger.info("[PIPELINE SUCCESS] Final Code Certified via %s. Candidate: %s", 
                    resolution_path, final_elected_candidate.candidate_id)

        return {
            "verdict": "CERTIFIED_PRODUCTION",
            "resolution_path": resolution_path,
            "elected_candidate_id": final_elected_candidate.candidate_id,
            "sha256_hash": final_elected_candidate.sha256_hash
        }


# =====================================================================
# 5. POINT D'ENTRÉE & VALIDATION DU HARNAIS
# =====================================================================

async def main():
    harness = PolarisUnifiedVerificationEngine()

    # Création de trois candidats de patchs concurrents
    patch_a = CandidateProposal(
        candidate_id="Patch-A (Fast Path)",
        sha256_hash=hashlib.sha256(b"patch_a").hexdigest(),
        author_anonymized_alias="Peer-Red-01",
        code_diff="--- a/core.py\n+++ b/core.py\n@@ -10 +10 @@\n-return slow()\n+return fast()",
        demerit_score=-2.0
    )
    patch_b = CandidateProposal(
        candidate_id="Patch-B (Robust Lock)",
        sha256_hash=hashlib.sha256(b"patch_b").hexdigest(),
        author_anonymized_alias="Peer-Blue-02",
        code_diff="--- a/core.py\n+++ b/core.py\n@@ -10 +10 @@\n-return slow()\n+with lock:\n+    return safe()",
        demerit_score=-0.5
    )
    patch_c = CandidateProposal(
        candidate_id="Patch-C (Async Queue)",
        sha256_hash=hashlib.sha256(b"patch_c").hexdigest(),
        author_anonymized_alias="Peer-Green-03",
        code_diff="--- a/core.py\n+++ b/core.py\n@@ -10 +10 @@\n-return slow()\n+await queue.put()",
        demerit_score=-1.0
    )

    result = await harness.execute_full_pipeline(
        target_url="http://localhost:3000/dashboard",
        candidates=[patch_a, patch_b, patch_c]
    )
    print("\n--- RÉSULTAT FORMEL DU HARNAIS POLARIS ---")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
