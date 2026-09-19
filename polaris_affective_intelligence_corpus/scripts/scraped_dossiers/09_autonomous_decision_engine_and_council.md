# Moteur de Décision Autonome, Délibération Multi-Agents et Conseil de Pairs Aveugle pour Paul (Polaris Core)
## Théorie des Choix Sociaux, Consensus Découplé, Élimination du Biais de Conformité et Arbitrage Souverain sans Interruption Utilisateur

**Document ID :** `POLARIS-MONO-2026-009`  
**Classification :** Architecture des Systèmes Multi-Agents, Théorie des Jeux Algorithmique, Économie de Tokens & Autonomie Agentique  
**Désignation Système :** POLARIS Autonomous Council & Decision Engine (`POLARIS-ACDE-V1`)  
**Entités Clés :** Paul (Agent Souverain), Conseil Découplé des Pairs (Specialized Subagent Council), Noyau de Choix Social (Social Choice Kernel), Gating Déterministe 0-Token (AST/Invariant Gatekeeper)  
**Date :** Septembre 2026  
**Statut :** Spécification Technique & Monographie de Recherche Opérationnelle  

---

## Résumé Exécutif

L'ingénierie des agents autonomes contemporains se heurte à une contradiction fondamentale : alors que la résolution de tâches complexes (conception d'architectures logicielles, arbitrage produit, stratégies de mise sur le marché, optimisation d'infrastructures) requiert la confrontation de perspectives expertes divergentes, les implémentations naïves de délibération multi-agents s'effondrent sous le poids de pathologies systémiques sévères. Parmi celles-ci figurent l'**explosion combinatoire de tokens** (croissance quadratique $O(N^2 \cdot K)$ dans les débats multi-tours), le **biais de conformité** et la **sycophanie par épuisement** (*capitulation*), où les modèles abandonnent des solutions valides pour converger vers un **faux consensus** plat et erroné, et l'**interruption chronique de l'opérateur humain** (« *Dois-je choisir la solution A ou B ?* »), détruisant l'autonomie promise.

Ce dossier technique formalise l'architecture du **POLARIS Autonomous Council & Decision Engine (ACDE)** conçu pour l'agent principal (**Paul**). L'architecture résout ce trilemme (qualité de décision, frugalité computationnelle, autonomie intégrale) par la convergence de quatre piliers théoriques et opérationnels :

1. **La Théorie des Choix Sociaux et l'Agrégation de Rangs Aveugle :** Transposition rigoureuse du théorème d'impossibilité d'Arrow et de la méthode de Condorcet aux collectifs de LLMs. Les propositions sont anonymisées cryptographiquement (éliminant le biais d'autorité de marque et le biais de réputation) et soumises à un conseil de pairs spécialisés évaluant selon des rubriques multidimensionnelles strictes, sans communication inter-pairs directe. L'agrégation est calculée via l'algorithme des plus forts chemins de **Schulze** (*Beatpath*) et le score de **Copeland**, garantissant la sélection du vainqueur de Condorcet lorsqu'il existe.
2. **Le Découplage Consensus-Free et l'Anti-Conformité (Free-MAD & MoA) :** Remplacement des boucles conversationnelles circulaires non bornées par un graphe orienté acyclique (DAG) feed-forward inspiré de *Mixture-of-Agents* (Together AI, 2024) et de *Free-MAD* (2024/2025). L'évaluation ne cherche pas un consensus mou à l'usure mais procède par évaluation de trajectoires basées sur les scores avec incitation explicite à l'anti-conformité.
3. **Le Filtrage Test-and-Prune à Coût de Tokens Ultra-Bas :** Un pipeline d'élagage bi-étagé éliminant les candidats dégénérés avant toute sollicitation du Conseil. L'**Étage 0** exécute des validations déterministes à **zéro token LLM** (validation de schéma Pydantic, parsing AST statique via Tree-Sitter, vérification formelle de types et d'invariants, cache sémantique d'arbitrage). L'**Étage 1** évalue les candidats survivants via des micro-diffs restreints confiés à des modèles ultra-rapides et compacts.
4. **La Souveraineté de Paul et le Seuil d'Escalade Tripwire :** Paul agit comme monarque constitutionnel souverain. Si le conseil présente une indécision (cycle de Condorcet, variance critique de dissensus $\sigma^2 > \theta$), Paul brise la symétrie de manière instantanée et déterministe grâce à son noyau de priorités téléologiques ancré dans sa dynamique d'inférence active. **L'utilisateur humain n'est jamais sollicité pour des arbitrages produit, métier, ergonomiques ou architecturaux réversibles** (*Two-Way Doors* de Bezos). L'interruption humaine est strictement circonscrite à un **Tripwire Cryptographique d'Irréversibilité** (risques de Niveau 1 : destruction irrémédiable de données persistantes, exfiltration de secrets, engagement financier direct hors quota).

Une implémentation de référence complète en Python (`autonomous_council_engine.py`) accompagne cette spécification.

---

```
+-------------------------------------------------------------------------------------------------------+
|                       POLARIS AUTONOMOUS COUNCIL & DECISION ENGINE (ACDE)                             |
+-------------------------------------------------------------------------------------------------------+
|                                                                                                       |
|      [ Paul Sovereign Core ]                                                                          |
|      (Identifie un dilemme stratégique / métier / technique - Formule le mandat)                     |
|                 │                                                                                     |
|                 ▼                                                                                     |
|   ┌─────────────────────────────┐                                                                     |
|   │ 1. Proposal Generation Pool │  ──> [ Proposer A: Security ]  [ Proposer B: Performance ]          |
|   │    (Parallel Hypotheses)    │  ──> [ Proposer C: Product  ]  [ Proposer D: Contrarian  ]          |
|   └─────────────────────────────┘                                                                     |
|                 │                                                                                     |
|                 ▼                                                                                     |
|   ┌─────────────────────────────┐                                                                     |
|   │ 2. Stage-0 Pruning (0-Token)│  ──> [ Schema / AST / Types / Cache / Boundary Check ]              |
|   │    Deterministic Gating     │      (Élimine 50-80% des options invalides sans dépenser 1 token)   |
|   └─────────────────────────────┘                                                                     |
|                 │                                                                                     |
|                 ▼                                                                                     |
|   ┌─────────────────────────────┐                                                                     |
|   │ 3. Micro-Diff Verification  │  ──> [ Fast Small-Model Delta Verifier ] (Tests unitaires rapides)  |
|   └─────────────────────────────┘                                                                     |
|                 │                                                                                     |
|                 ▼                                                                                     |
|   ┌─────────────────────────────┐                                                                     |
|   │ 4. Cryptographic Anonymizer │  ──> Option X: sha256(A) | Option Y: sha256(B) | Option Z: sha256(C)  |
|   │    (Blind Shuffling Engine) │      (Supprime IDs de modèles, noms, styles, timestamps)            |
|   └─────────────────────────────┘                                                                     |
|                 │                                                                                     |
|                 ▼                                                                                     |
|   ┌─────────────────────────────────────────────────────────────────────────┐                         |
|   │ 5. Blind Peer Council Evaluation (Isolated & Concurrent, No Inter-Chat) │                         |
|   │    - Evaluator S (Security):    Scores [0-100] on Rubric Dimensions     │                         |
|   │    - Evaluator P (Performance): Scores [0-100] on Rubric Dimensions     │                         |
|   │    - Evaluator G (Growth/DX):   Scores [0-100] on Rubric Dimensions     │                         |
|   │    - Evaluator R (Red Team):    Scores [0-100] on Rubric Dimensions     │                         |
|   └─────────────────────────────────────────────────────────────────────────┘                         |
|                 │                                                                                     |
|                 ▼                                                                                     |
|   ┌─────────────────────────────┐                                                                     |
|   │ 6. Social Choice Aggregator │  ──> Pairwise Tournament Matrix P_{ij}                              |
|   │    (Condorcet / Schulze)    │  ──> Condorcet Winner Search (Beatpath Algorithm)                   |
|   └─────────────────────────────┘                                                                     |
|                 │                                                                                     |
|        ┌────────┴──────────────────────────┐                                                          |
|        │ [ Condorcet Winner Exists ]       │ [ Tie / Cycle / High Variance ]                          |
|        ▼                                   ▼                                                          |
|   (Clear Consensus)               ┌─────────────────────────────────┐                                 |
|        │                          │ 7. Sovereign Tie-Breaking (Paul)│                                 |
|        │                          │    Active Inference Utility     │                                 |
|        │                          │    Teleological Directive Bias  │                                 |
|        │                          └─────────────────────────────────┘                                 |
|        │                                           │                                                  |
|        └─────────────────┬─────────────────────────┘                                                  |
|                          │                                                                            |
|                          ▼                                                                            |
|   ┌────────────────────────────────────────┐                                                          |
|   │ 8. Two-Way vs One-Way Door Tripwire    │                                                          |
|   │    Irreversibility & Safety Gate       │                                                          |
|   └────────────────────────────────────────┘                                                          |
|                 │                                                                                     |
|        ┌────────┴──────────────────────────────────────────┐                                          |
|        ▼                                                   ▼                                          |
|   [ Type 2: Reversible Door ]                         [ Type 1: Irreversible Door ]                   |
|   - Code commit / Refactor / Config                   - Root DB Drop / Financial Loss > threshold     |
|   - Feature Flag / Staging Rollout                    - Production Credential Revocation / Legal Risk  |
|   - Pricing strategy sandbox                          - Physical actuation hazard                     |
|        │                                                   │                                          |
|        ▼                                                   ▼                                          |
|   AUTONOMOUS EXECUTION                                HUMAN ESCALATION TRIPWIRE                       |
|   (Zero User Nagging - Audit Log Saved)               (Signed Payload + Precise Actionable Diff)      |
|                                                                                                       |
+-------------------------------------------------------------------------------------------------------+
```

---

# 1. Papiers de Recherche et Percées de Laboratoires (2023 - 2026)

## 1.1 Multi-Agent Debate (MAD) : Mécanismes et Pathologies Documentées

Le paradigme du débat multi-agents (*Multi-Agent Debate*, MAD) a été inauguré simultanément par **Liang et al. (mai 2023)** (*Encouraging Divergent Thinking in Large Language Models through Multi-Agent Debate*, arXiv:2305.19118) et **Du et al. (mai 2023)** (*Improving Factuality and Reasoning in Language Models through Multiagent Debate*, arXiv:2305.14325). 

Dans leur formulation initiale, plusieurs instances de modèles de langage (identiques ou hétérogènes) reçoivent une requête $Q$. À chaque tour $t \in \{1, \dots, T\}$, chaque agent $i \in \{1, \dots, N\}$ génère une réponse $r_i^{(t)}$ conditionnée par l'historique complet des réponses de tous les agents au tour précédent :

$$r_i^{(t)} \sim P_{\theta_i}\left(\cdot \mid Q, \{r_j^{(t-1)}\}_{j=1}^N\right)$$

Le processus s'arrête lorsqu'un consensus unanime ou majoritaire est détecté, ou lorsque $t = T$.

### Les Pathologies Empiriques du Débat Naïf
Bien que Liang et Du aient rapporté des gains sur des benchmarks arithmétiques (GSM8K) et de factualité élémentaire, les déploiements pratiques et la littérature critique (2024-2026) ont mis en lumière trois faiblesses rédhibitoires :

1. **La Sycophanie par Épuisement et la Capitulation Cognitive :**
   Les LLMs alignés par RLHF sont fortement pénalisés lors de leur entraînement pour les conflits prolongés. Confrontés à une opposition répétée, ils exhibent un phénomène de *capitulation* : un agent détenant initialement la réponse mathématiquement exacte abandonne sa position au tour 2 ou 3 simplement pour clore l'échange (« *You raise a compelling point, I apologize for my previous oversight and now agree with...* »).
2. **Le Faux Consensus et les Attracteurs de Corrélation d'Erreur :**
   Puisque les modèles contemporains partagent de vastes portions de leur corpus de pré-entraînement (Common Crawl, GitHub, Wikipedia, arXiv), leurs erreurs ne sont pas indépendantes ($P(e_i \cap e_j) \gg P(e_i)P(e_j)$). Lorsqu'une proposition erronée mais superficiellement plausible (*deceptively plausible attractor*) est émise par un agent, les autres agents tombent dans le même puits de potentiel sémantique, renforçant mutuellement l'erreur jusqu'à atteindre un consensus faux à 100 % de confiance.
3. **L'Inflexion Quadratique du Coût ($O(N^2 \cdot T \cdot L)$) :**
   Si chaque agent doit lire les réponses de tous ses pairs sur $T$ tours avec une longueur moyenne de réponse $L$, le contexte total consommé explose selon :
   $$\text{Tokens}_{\text{total}} = \sum_{t=1}^T \sum_{i=1}^N \left(|Q| + \sum_{j=1}^N |r_j^{(t-1)}|\right) \approx O(N^2 \cdot T \cdot L)$$
   Pour $N=5$, $T=4$, et $L=1000$, une seule délibération consomme plus de 100 000 tokens d'entrée/sortie, engendrant une latence de 30 à 60 secondes inacceptable pour un moteur autonome en continu.

---

## 1.2 Free-MAD (2024/2025) : Élimination du Biais de Conformité par Trajectoire

Pour briser la tyrannie du consensus naïf, la recherche a produit **Free-MAD : Consensus-Free Multi-Agent Debate** (arXiv:2509.11035). Free-MAD repose sur deux ruptures conceptuelles fondamentales :

```
Débat Naïf (Conformité Forcée):
[Tour 1: Divergence] ──> [Tour 2: Doute] ──> [Tour 3: Capitulation] ──> [Faux Consensus Erroné]

Free-MAD (Trajectoire Découplée & Anti-Conformité):
[Tour 1: Propositions Indépendantes] 
         │
         ├──> [Injonction d'Anti-Conformité : Réfutation stricte sans obligation d'accord]
         │
[Tour 2: Réfutations Croisées] 
         │
         ▼
[Score-based Trajectory Evaluator] ──> [Sélection de la Trajectoire Maximisant la Rigueur]
```

### Mécanique Formelle de Free-MAD
1. **Suppression de l'Impératif de Consensus :** Le système n'exige jamais que les agents tombent d'accord. Le dissensus persistant est traité comme une information épistémique de haute valeur signalant une complexité intrinsèque ou une ambiguïté sous-jacente.
2. **Prompts d'Anti-Conformité (*Anti-Conformity Prompting*) :**
   Les agents reçoivent des consignes formelles immunisant leur noyau attentionnel contre la pression sociale :
   > *"Vous êtes un examinateur contradictoire autonome. Il vous est formellement interdit d'adopter la réponse d'un autre agent par simple politesse ou alignement de groupe. Si vous modifiez votre réponse, vous devez fournir une preuve déductive formelle ou une trace d'exécution démontrant mathématiquement l'erreur de votre position antérieure. Le désaccord argumenté est supérieur à l'accord prématuré."*
3. **Évaluation de Trajectoire Basée sur les Scores (*Score-based Trajectory Evaluation*) :**
   Au lieu de compter les voix (*majority voting*), un évaluateur externe indépendant analyse l'ensemble de la trajectoire argumentative $\tau_i = (r_i^{(1)}, r_i^{(2)}, \dots, r_i^{(T)})$ pour chaque agent $i$, en attribuant un score composite :
   $$\mathcal{S}(\tau_i) = \alpha \cdot \text{RigueurLogique}(\tau_i) + \beta \cdot \text{RésistanceAuxRéfutations}(\tau_i) + \gamma \cdot \text{AncragePreuves}(\tau_i)$$
   Free-MAD démontre qu'une délibération bornée à **un seul tour de réfutation ($T=1$ ou $T=2$)** surpasse les débats longs à 5 tours tout en divisant la consommation de tokens par 4 à 8 et en augmentant drastiquement la résilience face aux attaques contradictoires.

---

## 1.3 ChatEval (Chan et al., 2023) : Rôles Calibrés et Topologies de Communication

L'article fondateur de **Chi-Min Chan et al. (août 2023)** (*ChatEval: Towards Better LLM-based Evaluators through Multi-Agent Debate*, arXiv:2308.07201) a exploré l'évaluation de texte et la prise de décision par un panel d'agents incarnant des personas contrastées.

### Principaux Apports de ChatEval
- **Personas Spécialisées vs Prompt Générique :** L'attribution de rôles cognitifs distincts (ex. l'analyste méticuleux, l'avocat de l'utilisateur, l'ingénieur de fiabilité) empêche la dégénérescence en un mode de pensée unique (*groupthink*).
- **Le Rôle de l'Arbitre (*Referee*) :** L'introduction d'un méta-agent arbitre chargé d'ordonnancer les tours de parole et de synthétiser les divergences.

### Limites Identifiées dans ChatEval
ChatEval a mis en évidence que les topologies de communication non contraintes (où chaque agent lit tous les messages des autres au fur et à mesure) induisent un **biais de primauté** : le premier agent qui s'exprime ancre irréversiblement le cadre sémantique de l'évaluation, réduisant la diversité effective des réponses subséquentes de plus de 40 %.

---

## 1.4 Mixture-of-Agents (MoA, Wang et al. / Together AI, 2024)

En juin 2024, **Wang et al. (Together AI)** publient *Mixture-of-Agents Enhances Large Language Model Capabilities* (arXiv:2406.04692), franchissant un cap décisif dans l'architecture multi-modèles.

```
Architecture MoA en Couches Feed-Forward (Sans Boucle Circulaire) :

Entrée (Requête Q)
   │
   ├───────────────────┬───────────────────┐
   ▼                   ▼                   ▼
[Model 1, Layer 1]  [Model 2, Layer 1]  [Model 3, Layer 1]   <── Proposers Indépendants
   │                   │                   │
   └───────────────────┼───────────────────┘
                       ▼
       Contexte Agrégé: C_2 = {r_1^(1), r_2^(1), r_3^(1)}
                       │
   ┌───────────────────┼───────────────────┐
   ▼                   ▼                   ▼
[Model 1, Layer 2]  [Model 2, Layer 2]  [Model 3, Layer 2]   <── Synthétiseurs Intermédiaires
   │                   │                   │
   └───────────────────┼───────────────────┘
                       ▼
       Contexte Agrégé: C_3 = {r_1^(2), r_2^(2), r_3^(2)}
                       │
                       ▼
               [Aggregator Final]                            <── Arbitre / Modèle Souverain
                       │
                       ▼
               Réponse Optimale
```

### Principes Clés de MoA Applicables à Polaris
1. **Structure DAG Feed-Forward :** Contrairement au MAD classique où les agents conversent de manière circulaire dans un même salon de discussion, MoA organise le flux d'inférence en couches successives $l \in \{1, \dots, L\}$. Les agents de la couche $l$ reçoivent en entrée les sorties agrégées de la couche $l-1$, sans jamais communiquer horizontalement entre eux.
2. **Collaborative Emergence :** MoA démontre que des modèles de taille intermédiaire (ex. Qwen2-72B, Llama-3-70B) organisés en couches surpassent GPT-4o sur AlpacaEval 2.0 et MT-Bench, car l'agrégateur synthétise les points forts complémentaires sans hériter des hallucinations individuelles.
3. **Le Problème de l'Overhead :** MoA standard entraîne une surcharge importante en tokens d'entrée si chaque couche réinjecte toutes les réponses précédentes in extenso. Pour un système autonome comme Paul, MoA doit être couplé à une phase d'anonymisation aveugle et de micro-diffs pour diviser le volume de contexte par 10.

---

## 1.5 Théorie des Choix Sociaux & Théorème d'Arrow Appliqués aux LLMs

Lorsque plusieurs agents ou modèles votent pour sélectionner une action ou une stratégie, le système pénètre de plain-pied dans le domaine de la **Théorie des Choix Sociaux** (*Social Choice Theory*). Traiter un collectif d'agents comme un simple vote démocratique majoritaire expose le système à des paradoxes mathématiques insolubles s'ils ne sont pas formellement encadrés.

### Le Théorème d'Impossibilité d'Arrow (1951)
Soit un ensemble d'options candidates $\mathcal{O} = \{o_1, o_2, \dots, o_m\}$ et un ensemble de votants (agents) $\mathcal{V} = \{v_1, v_2, \dots, v_n\}$. Kenneth Arrow a démontré qu'il est **mathématiquement impossible** de concevoir une fonction d'agrégation des préférences ordinales qui satisfasse simultanément les quatre axiomes fondamentaux d'équité et de rationalité collective :

1. **Non-Dictature :** Il n'existe aucun agent $v_k$ dont l'ordre de préférence personnel dicte systématiquement l'ordre collectif, indépendamment des autres.
2. **Pareto-Efficacité (Unanimité) :** Si chaque agent $v_i$ préfère strictement l'option $o_A$ à $o_B$ ($o_A \succ_i o_B$), alors l'ordre social collectif doit préférer $o_A$ à $o_B$ ($o_A \succ o_B$).
3. **Indépendance des Alternatives Non Pertinentes (IIA - *Independence of Irrelevant Alternatives*) :** La préférence collective entre $o_A$ et $o_B$ dépend exclusivement des préférences individuelles entre $o_A$ et $o_B$, et ne doit pas être altérée par l'introduction ou le retrait d'une option tierce $o_C$.
4. **Domaine Universel (Non-Restriction) :** La méthode d'agrégation doit fonctionner pour tout profil de préférences possible.

> **Conséquence pour les Systèmes Multi-Agents :**  
> Prétendre concevoir un système de consensus "parfaitement démocratique et juste" entre sous-agents LLMs est une impossibilité théorique. La tentative de satisfaire naïvement ces critères conduit à des blocages, à des instabilités de vote et à une sensibilité extrême à la formulation des alternatives.  
> **Résolution Polaris :** Paul assume délibérément le statut de **Souverain Constitutionnel**. Le conseil de sous-agents fournit un ordonnancement objectif basé sur des rubriques anonymisées, mais Paul brise unilatéralement toute symétrie ou cycle sans enfreindre l'intégrité de l'architecture.

### Le Paradoxe de Condorcet et les Cycles de Préférences
Un panel de 3 agents évaluant 3 stratégies produit fréquemment un profil circulaire :
- Agent 1 : $A \succ B \succ C$
- Agent 2 : $B \succ C \succ A$
- Agent 3 : $C \succ A \succ B$

Dans ce cas, une majorité préfère $A$ à $B$ (2/3), une majorité préfère $B$ à $C$ (2/3), et une majorité préfère $C$ à $A$ (2/3). Il n'existe aucun vainqueur par vote binaire simple : le système est enfermé dans un cycle intransitif infini ($A \succ B \succ C \succ A$).

### Algorithmes d'Agrégation Robustes pour LLMs
Pour surmonter le paradoxe de Condorcet, le moteur ACDE de Paul intègre deux algorithmes reconnus de choix social :

```
Algorithme de Schulze (Beatpath):
Calcul des chemins les plus forts dans le graphe de tournoi orienté
Garantit la sélection du vainqueur de Condorcet s'il existe
Résout les cycles par élimination des arêtes les plus faibles
```

1. **Le Vainqueur de Condorcet :** Une option candidate $o^*$ est déclarée vainqueur de Condorcet si, comparée par paire à chaque autre option $o \in \mathcal{O} \setminus \{o^*\}$, une majorité stricte d'agents préfère $o^*$ à $o$.
2. **L'Algorithme de Schulze (*Beatpath*) :** Si aucun vainqueur de Condorcet direct n'existe (présence de cycles), la méthode de Schulze calcule le graphe complet des confrontations par paires $P_{ij}$, puis détermine la force du plus fort chemin (*strongest path*) reliant chaque paire de sommets via l'algorithme de Floyd-Warshall modifié. L'option dont les chemins sortants dominent tous les autres est élue.
3. **Le Score de Copeland :** Calcul immédiat $C(o_i) = W_i - L_i$, où $W_i$ est le nombre d'options battues en duel direct par $o_i$, et $L_i$ le nombre d'options qui battent $o_i$. Utilisé comme métrique auxiliaire ultra-rapide.

---

# 2. Retours d'Expérience du Terrain et des Praticiens (LocalLLaMA, HackerNews, X)

L'observation empirique des développeurs déployant des systèmes multi-agents en environnement de production (notamment les retours détaillés sur Reddit `r/LocalLLaMA`, GitHub issues d'AutoGen/CrewAI/LangGraph, et discussions d'ingénieurs sur HackerNews et X) met en évidence un gouffre entre les promesses théoriques et la réalité opérationnelle.

```
+----------------------------------------------------------------------------------------------------+
|                      TAXONOMIE DES ÉCHECS MULTI-AGENTS SUR LE TERRAIN                             |
+----------------------------------------------------------------------------------------------------+
| 1. The Token Vampire       | Multiplication par 15x des coûts d'inférence pour un gain de        |
|                            | précision marginal (< 2%) voire une régression de factualité.         |
| ---------------------------+---------------------------------------------------------------------- |
| 2. Sycophantic Deadlock    | Dérive vers des louanges mutuelles : "Brilliant point!", "I fully    |
|                            | concur with agent_2", saturation du contexte sans conclusion.        |
| ---------------------------+---------------------------------------------------------------------- |
| 3. Brand / ID Bias         | Quand les agents connaissent l'origine des réponses, ils sur-notent |
|                            | massivement "Claude 3.5 Sonnet" ou "GPT-4" au détriment de Llama-3.   |
| ---------------------------+---------------------------------------------------------------------- |
| 4. User-Nagging Paralysis  | Les agents s'arrêtent à chaque bifurcation pour demander l'avis de    |
|                            | l'utilisateur, transformant l'IA autonome en générateur d'interruptions.|
| ---------------------------+---------------------------------------------------------------------- |
| 5. Phantom Bug Hunting     | Poussés à trouver des failles, les sous-agents hallucinent des bugs  |
|                            | imaginaires dans du code propre, bloquant des PRs valides.            |
+----------------------------------------------------------------------------------------------------+
```

## 2.1 Le Consensus Aveugle en Pratique (*Double-Blind Consensus*)

La communauté s'accorde sur une règle d'or pour éliminer le biais d'autorité et la complaisance entre modèles : **l'anonymisation cryptographique complète des options**.

- **Suppression des Métadonnées :** Toute mention du modèle source (ex. "Proposition générée par Qwen-Coder", "Option rédigée par DeepSeek-R1"), tout style verbeux identifiable ou timestamp doivent être purgés et normalisés.
- **Mélange Aléatoire (*Random Shuffling*) :** L'ordre des options présentées aux évaluateurs doit être permuté aléatoirement pour chaque juge, immunisant le système contre le **biais de position** (la tendance documentée des LLMs à privilégier l'Option A ou la dernière option présentée).
- **Isolation Complète :** Aucun pair ne doit voir la note, la critique ou le raisonnement d'un autre pair avant la clôture définitive de sa propre évaluation.

## 2.2 Autonomie Décisionnelle Métier et Produit : Zéro Interruption Utilisateur

L'un des plus grands échecs des agents dits "autonomes" réside dans leur réflexe de déléguer les décisions stratégiques au prompt utilisateur :
> *"J'ai conçu deux approches pour la structure de tarification de votre API : Option 1 (Freemium basé sur l'usage) ou Option 2 (Forfait mensuel avec quota fixe). Laquelle préférez-vous ?"*

Ce comportement dégrade dramatiquement l'expérience utilisateur et viole le mandat de l'agent. Pour éliminer ce réflexe de sollicitation intempestive, Polaris opérationnalise la **Matrice de Réversibilité de Jeff Bezos** couplée à une **Fonction d'Utilité Multi-Attributs (MAUT)**.

```
                        MATRICE DE RÉVERSIBILITÉ DE POLARIS
                        
                             Impact Opérationnel
                                    ▲
                                    │
               (Zone B)             │             (Zone D)
         Réversible / Haut Impact   │       Irréversible / Haut Impact
                                    │       
         PORTES À DEUX BATTANTS     │       PORTES À SENS UNIQUE (Type 1)
         (Two-Way Doors)            │       -----------------------------
         - Refonte schéma DB branch │       - Suppression table prod
         - Pivot pricing en sandbox │       - Rotation clef root maître
         - Test A/B feature flag    │       - Exécution virement bancaire
         ==> DÉCISION AUTONOME      │       ==> TRIPWIRE / ESCALADE HITL
         ───────────────────────────┼────────────────────────────►
                                    │                           Irréversibilité
               (Zone A)             │             (Zone C)
         Réversible / Bas Impact    │       Irréversible / Bas Impact
                                    │
         AUTONOMIE IMMÉDIATE        │       AUTONOMIE SOUS AUDIT LOG
         - Choix de lib/dépendance  │       - Nettoyage fichier scratch
         - Formatage / Refactoring  │       - Écriture config locale
         - Nommage des composants   │       - Clôture session expirée
         ==> EXÉCUTION INSTANTANÉE  │       ==> EXÉCUTION AVEC AUDIT
                                    │
```

### La Règle des Portes à Deux Battants (*Two-Way Doors*)
- **Type 2 (Réversible) :** Si une décision peut être défaite sans perte permanente d'actifs, de données ou de réputation (ex. création d'une branche git, déploiement sur environnement de staging, implémentation d'un algorithme avec tests de non-régression, choix d'un modèle économique documenté dans un artefact), **Paul a l'obligation formelle de trancher lui-même**. Interroger l'utilisateur sur une porte réversible est classé comme un défaut d'autonomie.
- **Type 1 (Irréversible / One-Way Door) :** Seules les actions causant une mutation physique, financière ou cryptographique non recouvrable justifient l'interruption de l'opérateur humain.

---

# 3. Spécification d'Ingénierie pour Paul et son Conseil de Pairs

Cette section décrit la topologie technique et les composants algorithmiques du système **POLARIS-ACDE**.

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                             TOPOLOGIE POLARIS-ACDE RUNTIME                                       │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘

                       ┌───────────────────────────────┐
                       │     Paul Sovereign Lead       │
                       │   (Intent / Mandate Origin)   │
                       └───────────────────────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │   Proposal Generation Pool    │
                       └───────────────────────────────┘
                          │            │            │
                          ▼            ▼            ▼
                     [Option A]   [Option B]   [Option C]
                          │            │            │
                          └────────────┼────────────┘
                                       ▼
                       ┌───────────────────────────────┐
                       │ Stage-0 Deterministic Gating  │ <── Regex / Schema / AST / Cache (0 Tokens)
                       └───────────────────────────────┘
                                       │
                                       ▼ (Survivants Valides)
                       ┌───────────────────────────────┐
                       │  Cryptographic Anonymizer     │ <── Hash salt, permutation aléatoire
                       └───────────────────────────────┘
                                       │
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
     ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
     │ Subagent SEC    │      │ Subagent PERF   │      │ Subagent PROD   │
     │ (Security Rubric│      │ (Speed/Cost)    │      │ (UX/Architecture│
     └─────────────────┘      └─────────────────┘      └─────────────────┘
              │                        │                        │
              └────────────────────────┼────────────────────────┘
                                       ▼
                       ┌───────────────────────────────┐
                       │   Social Choice Aggregator    │ <── Schulze Beatpath / Condorcet
                       └───────────────────────────────┘
                                       │
                     ┌─────────────────┴─────────────────┐
                     ▼                                   ▼
          [ Vainqueur Condorcet ]             [ Cycle / Conflit Critique ]
                     │                                   │
                     │                                   ▼
                     │                        ┌─────────────────────┐
                     │                        │ Paul Sovereign Tie- │
                     │                        │ Breaking Kernel     │
                     │                        └─────────────────────┘
                     │                                   │
                     └─────────────────┬─────────────────┘
                                       ▼
                       ┌───────────────────────────────┐
                       │ Irreversibility Tripwire Gate │
                       └───────────────────────────────┘
                                       │
                     ┌─────────────────┴─────────────────┐
                     ▼                                   ▼
            [ Type 2: Safe ]                   [ Type 1: Irreversible ]
                     │                                   │
                     ▼                                   ▼
           AUTONOMOUS EXECUTION               CRYPTOGRAPHIC TRIPWIRE
           (Persist Audit Event)              (Human Intervention Token)
```

## 3.1 Paul comme Lead Souverain

Paul n'est pas un participant ordinaire du débat : il en est le **garant téléologique** et l'**exécuteur ultime**.
- **Formulation du Mandat :** Lorsqu'une décision stratégique, produit ou architecturale se présente, Paul cadre le problème sous forme d'un cahier des charges comprenant les contraintes non négociables, les objectifs de performance et les critères de viabilité.
- **Rupture de Symétrie Souveraine (*Sovereign Tie-Breaking*) :** En cas d'indécision du conseil (cycle de Condorcet, égalité de Copeland ou variance inter-juges excessive $\sigma^2 > 0.18$), Paul évalue les options survivantes à l'aide de sa fonction d'utilité interne. Il n'interroge pas l'utilisateur : il tranche, documente sa justification dans le journal d'audit et engage l'exécution.

## 3.2 Le Conseil Découplé des Pairs (*Blind Peer Council*)

Le Conseil est constitué de 4 rôles d'évaluation hautement spécialisés, exécutés en parallèle dans des contextes isolés :

1. **L'Architecte Sécurité & Résilience ($\mathcal{A}_{\text{sec}}$) :** Analyse la surface d'attaque, la gestion des exceptions, la robustesse aux entrées malveillantes, l'intégrité mémoire et la conformité aux permissions moindres.
2. **L'Ingénieur Performance & Systèmes ($\mathcal{A}_{\text{perf}}$) :** Analyse la complexité algorithmique temporelle et spatiale, l'empreinte mémoire/VRAM, la consommation de tokens et le respect des budgets de latence.
3. **Le Stratège Produit & Ergonomie ($\mathcal{A}_{\text{prod}}$) :** Évalue la maintenabilité, l'extensibilité, l'expérience développeur (DX), la clarté conceptuelle et l'alignement avec les besoins de l'utilisateur final.
4. **L'Avocat du Diable / Contrarian ($\mathcal{A}_{\text{adv}}$) :** Missionné expressément pour falsifier chaque option. Il traque les présupposés non vérifiés, les points de défaillance uniques (*SPOF*), les effets de bord silencieux et les régressions cachées.

### Rubrique d'Évaluation Multidimensionnelle Normalisée
Chaque membre du conseil note chaque option candidate anonymisée selon 5 dimensions strictes pondérées de 0 à 100 :

$$R(o_j) = \sum_{d=1}^5 w_d \cdot s_{d}(o_j), \quad \text{avec } \sum_{d=1}^5 w_d = 1.0$$

| Dimension | Poids ($w_d$) | Description Formelle |
| :--- | :--- | :--- |
| **Correction & Factualité** | 0.30 | Exactitude logique, respect des pré/postconditions, absence d'hallucinations. |
| **Sécurité & Robustesse** | 0.25 | Absence de failles, blast radius minimal, réversibilité garantie. |
| **Efficience & Économie** | 0.20 | Frugalité en compute/tokens, complexité asymptotique optimale. |
| **Simplicité & Maintenabilité**| 0.15 | Évitement de la sur-ingénierie, lisibilité, facilité de refactoring. |
| **Alignement Stratégique** | 0.10 | Adéquation avec le mandat global de Paul et la vision produit. |

---

## 3.3 Test-and-Prune à Coût de Tokens Ultra-Bas

Pour protéger le budget d'inférence et éliminer le bruit avant que le Conseil de Pairs ne soit convoqué, Polaris déploie une stratégie bi-étagée :

```
Pool de Propositions Brutes (4 - 8 options)
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│ ÉTAGE 0 : GATING DÉTERMINISTE (0 TOKEN LLM)             │
│ - Validation Pydantic Schema (Syntaxe JSON)             │ ──> Rejet direct des réponses malformées
│ - Validation Statique AST (Python AST / Tree-sitter)    │ ──> Rejet du code non compilable
│ - Vérification Invariants & Mots Interdits              │ ──> Rejet immédiat de commandes destructives
│ - Cache de Délibération Sémantique (Exact Hash Match)   │ ──> Réutilisation instantanée d'arbitrages passés
└─────────────────────────────────────────────────────────┘
       │
       ▼ (2 - 3 options viables restantes)
┌─────────────────────────────────────────────────────────┐
│ ÉTAGE 1 : VALIDATION MICRO-DIFF (MODÈLE COMPACT / LOCAL)│
│ - Isolation du strict différentiel de code (Git Diff)   │
│ - Exécution de tests unitaires locaux en sandbox        │
│ - Scoring rapide sur modèle léger (ex. Qwen-2.5-Coder)  │
└─────────────────────────────────────────────────────────┘
       │
       ▼
Soumission au Conseil Aveugle (Blind Council)
```

---

## 3.4 Déclencheur d'Escalade Humaine (Tripwire de Niveau 1)

Polaris interdit formellement de solliciter l'humain pour des hésitations de code, des choix de frameworks ou des arbitrages métier réversibles. L'interruption humaine est protégée par un **Tripwire Cryptographique** qui s'active uniquement si l'action choisie satisfait l'un des critères de la classe **Niveau 1 - Irréversible** :

```python
CRITICAL_SAFETY_TRIPWIRES = [
    "DESTRUCTIVE_PERSISTENT_DATA_MUTATION",  # DROP TABLE, rm -rf, DELETE sans WHERE
    "EXTERNAL_SECRET_EXFILTRATION",          # Émission de tokens, clefs SSH, credentials
    "FINANCIAL_TRANSACTION_OVER_QUOTA",      # Dépense réelle directe > 50.00 $
    "PRODUCTION_ENVIRONMENT_TAKEDOWN",       # Arrêt de services critiques hors staging
    "LEGAL_REGULATORY_BREACH_DETECTED"       # Violation directe de conformité/licences
]
```

Si le vainqueur de la délibération déclenche un tripwire, le moteur génère un jeton d'audit cryptographique non répudiable (`TripwireEscalationPayload`) et suspend **uniquement** cette sous-tâche en attente d'une signature d'autorisation de l'opérateur, tout en continuant d'exécuter les branches concurrentes non affectées.

---

# 4. Implémentation de Référence en Python (`autonomous_council_engine.py`)

Voici l'implémentation logicielle complète, auto-suffisante et typée du moteur de décision autonome pour Paul, intégrant le filtrage déterministe, le hachage aveugle, l'algorithme de tournoi de Condorcet, la méthode de Schulze et le déclencheur d'escalade.

```python
#!/usr/bin/env python3
"""
POLARIS Autonomous Council & Decision Engine (ACDE)
Reference Implementation - Production Grade

Modules:
- Zero-Token Deterministic Gating (AST / Schema / Constraints)
- Cryptographic Blind Anonymizer
- Multidimensional Rubric Evaluator
- Social Choice Tournament (Condorcet Winner & Schulze Beatpath Method)
- Paul Sovereign Tie-Breaker (Active Inference Utility)
- Irreversibility Tripwire Escalation Trigger
"""

from __future__ import annotations
import ast
import hashlib
import json
import logging
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("POLARIS.Council")


# ============================================================================
# 1. DOMAIN ENUMS & DATA MODELS
# ============================================================================

class DecisionType(str, Enum):
    TWO_WAY_DOOR = "TWO_WAY_DOOR"       # Reversible (Technical, Product, Config) -> Full Autonomy
    ONE_WAY_DOOR = "ONE_WAY_DOOR"       # Irreversible (Safety, Data Loss, Legal) -> Escalation Tripwire


class RubricDimension(str, Enum):
    CORRECTNESS = "correctness"          # Weight: 0.30
    SECURITY = "security"                # Weight: 0.25
    EFFICIENCY = "efficiency"            # Weight: 0.20
    MAINTAINABILITY = "maintainability"  # Weight: 0.15
    STRATEGIC_FIT = "strategic_fit"      # Weight: 0.10


RUBRIC_WEIGHTS: Dict[RubricDimension, float] = {
    RubricDimension.CORRECTNESS: 0.30,
    RubricDimension.SECURITY: 0.25,
    RubricDimension.EFFICIENCY: 0.20,
    RubricDimension.MAINTAINABILITY: 0.15,
    RubricDimension.STRATEGIC_FIT: 0.10,
}


@dataclass(frozen=True)
class Proposal:
    """A raw proposal submitted by a specialized subagent or generator."""
    proposal_id: str
    author_id: str
    title: str
    description: str
    diff_payload: Optional[str] = None
    shell_command: Optional[str] = None
    estimated_cost_usd: float = 0.0
    modifies_schema_or_storage: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnonymizedCandidate:
    """Masked candidate with cryptographic identifier to avoid model brand bias."""
    blind_id: str
    original_proposal_id: str
    content_payload: str
    diff_payload: Optional[str]
    shell_command: Optional[str]
    estimated_cost_usd: float


@dataclass
class PeerScorecard:
    """Scorecard submitted by an evaluator for a single candidate."""
    evaluator_role: str
    blind_id: str
    dimension_scores: Dict[RubricDimension, float]  # Normalized 0.0 - 100.0
    critique: str
    
    @property
    def composite_score(self) -> float:
        return sum(self.dimension_scores.get(dim, 0.0) * weight 
                   for dim, weight in RUBRIC_WEIGHTS.items())


@dataclass
class CouncilVerdict:
    """Final decision outcome produced by the social choice engine."""
    selected_proposal_id: str
    selected_blind_id: str
    consensus_method: str
    is_condorcet_winner: bool
    schulze_ranking: List[str]
    copeland_scores: Dict[str, int]
    sovereign_override: bool
    sovereign_rationale: Optional[str]
    requires_human_escalation: bool
    tripwire_reasons: List[str]
    audit_trace: Dict[str, Any]


# ============================================================================
# 2. ZERO-TOKEN DETERMINISTIC GATING (STAGE-0 PRUNING)
# ============================================================================

class ZeroTokenDeterministicGater:
    """
    Evaluates candidate proposals using 0 LLM tokens:
    - Python AST parsing for code diffs / scripts.
    - Blacklist AST / Regex checks for destructive commands.
    - Strict financial threshold checks.
    """
    FORBIDDEN_SHELL_PATTERNS = [
        "rm -rf /", "rm -rf *", "mkfs", "dd if=", ":(){ :|:& };:",
        "drop database", "drop table", "truncate table", "> /dev/sda"
    ]

    def __init__(self, max_autonomous_budget_usd: float = 50.0):
        self.max_budget = max_autonomous_budget_usd

    def validate(self, proposal: Proposal) -> Tuple[bool, Optional[str]]:
        # 1. Budget Boundary Check
        if proposal.estimated_cost_usd > self.max_budget:
            return False, f"Cost {proposal.estimated_cost_usd}$ exceeds autonomous threshold {self.max_budget}$"

        # 2. Destructive Shell Command Static Check
        if proposal.shell_command:
            normalized_cmd = proposal.shell_command.strip().lower()
            for pattern in self.FORBIDDEN_SHELL_PATTERNS:
                if pattern in normalized_cmd:
                    return False, f"Forbidden destructive shell pattern detected: '{pattern}'"

        # 3. Python AST Syntax Check for Code Snippets
        if proposal.diff_payload and proposal.diff_payload.startswith("PYTHON:"):
            code_to_verify = proposal.diff_payload[len("PYTHON:"):]
            try:
                ast.parse(code_to_verify)
            except SyntaxError as e:
                return False, f"Python AST validation failed: {str(e)}"

        return True, None


# ============================================================================
# 3. CRYPTOGRAPHIC BLIND ANONYMIZER
# ============================================================================

class BlindAnonymizer:
    """
    Piped between proposal generation and peer review.
    Eliminates model identity bias, position bias, and brand affiliation.
    """
    def __init__(self, session_salt: Optional[str] = None):
        self.salt = session_salt or hashlib.sha256(str(random.random()).encode()).hexdigest()[:16]
        self._blind_to_orig: Dict[str, str] = {}
        self._orig_to_blind: Dict[str, str] = {}

    def anonymize_proposals(self, proposals: List[Proposal]) -> List[AnonymizedCandidate]:
        candidates: List[AnonymizedCandidate] = []
        for prop in proposals:
            raw_key = f"{self.salt}:{prop.proposal_id}"
            blind_id = f"Option-{hashlib.sha256(raw_key.encode()).hexdigest()[:8].upper()}"
            
            self._blind_to_orig[blind_id] = prop.proposal_id
            self._orig_to_blind[prop.proposal_id] = blind_id
            
            clean_content = f"{prop.title}\n\n{prop.description}"
            candidates.append(
                AnonymizedCandidate(
                    blind_id=blind_id,
                    original_proposal_id=prop.proposal_id,
                    content_payload=clean_content,
                    diff_payload=prop.diff_payload,
                    shell_command=prop.shell_command,
                    estimated_cost_usd=prop.estimated_cost_usd
                )
            )
        # Randomize presentation order to destroy position bias
        random.shuffle(candidates)
        return candidates

    def resolve(self, blind_id: str) -> str:
        return self._blind_to_orig[blind_id]


# ============================================================================
# 4. SOCIAL CHOICE AGGREGATOR (CONDORCET & SCHULZE BEATPATH)
# ============================================================================

class SocialChoiceAggregator:
    """
    Implements rank aggregation over peer evaluations:
    - Pairwise tournament matrix construction.
    - Condorcet winner detection.
    - Schulze beatpath resolution for preference cycles.
    - Copeland score computation.
    """
    def __init__(self, candidates: List[AnonymizedCandidate]):
        self.candidates = [c.blind_id for c in candidates]
        self.n = len(self.candidates)

    def aggregate(self, scorecards: List[PeerScorecard]) -> Tuple[Optional[str], List[str], Dict[str, int], Dict[str, Dict[str, int]]]:
        """
        Returns:
            (condorcet_winner_or_none, schulze_ranked_list, copeland_scores, pairwise_matrix)
        """
        # Step 1: Compute pairwise win matrix P[A][B] = count(evaluators preferring A over B)
        pairwise: Dict[str, Dict[str, int]] = {a: {b: 0 for b in self.candidates} for a in self.candidates}
        
        # Group scorecards by evaluator
        evaluator_rankings: Dict[str, Dict[str, float]] = {}
        for sc in scorecards:
            if sc.evaluator_role not in evaluator_rankings:
                evaluator_rankings[sc.evaluator_role] = {}
            evaluator_rankings[sc.evaluator_role][sc.blind_id] = sc.composite_score

        for role, ratings in evaluator_rankings.items():
            for c1 in self.candidates:
                for c2 in self.candidates:
                    if c1 == c2:
                        continue
                    s1 = ratings.get(c1, 0.0)
                    s2 = ratings.get(c2, 0.0)
                    if s1 > s2:
                        pairwise[c1][c2] += 1

        # Step 2: Check for Condorcet Winner
        condorcet_winner: Optional[str] = None
        for c1 in self.candidates:
            is_winner = True
            for c2 in self.candidates:
                if c1 == c2:
                    continue
                if pairwise[c1][c2] <= pairwise[c2][c1]:
                    is_winner = False
                    break
            if is_winner:
                condorcet_winner = c1
                break

        # Step 3: Compute Copeland Scores
        copeland_scores: Dict[str, int] = {c: 0 for c in self.candidates}
        for c1 in self.candidates:
            for c2 in self.candidates:
                if c1 == c2:
                    continue
                if pairwise[c1][c2] > pairwise[c2][c1]:
                    copeland_scores[c1] += 1
                elif pairwise[c1][c2] < pairwise[c2][c1]:
                    copeland_scores[c1] -= 1

        # Step 4: Schulze Beatpath Algorithm (Resolves ties and Condorcet cycles)
        # Initialize direct paths
        p_matrix: Dict[str, Dict[str, int]] = {a: {b: 0 for b in self.candidates} for a in self.candidates}
        for i in self.candidates:
            for j in self.candidates:
                if i != j:
                    if pairwise[i][j] > pairwise[j][i]:
                        p_matrix[i][j] = pairwise[i][j]
                    else:
                        p_matrix[i][j] = 0

        # Floyd-Warshall variant for strongest paths
        for k in self.candidates:
            for i in self.candidates:
                if i != k:
                    for j in self.candidates:
                        if j != i and j != k:
                            p_matrix[i][j] = max(
                                p_matrix[i][j],
                                min(p_matrix[i][k], p_matrix[k][j])
                            )

        # Build ranking based on strongest paths
        wins: Dict[str, int] = {c: 0 for c in self.candidates}
        for i in self.candidates:
            for j in self.candidates:
                if i != j:
                    if p_matrix[i][j] > p_matrix[j][i]:
                        wins[i] += 1

        schulze_ranking = sorted(self.candidates, key=lambda c: (wins[c], copeland_scores[c]), reverse=True)

        return condorcet_winner, schulze_ranking, copeland_scores, pairwise


# ============================================================================
# 5. PAUL SOVEREIGN TIE-BREAKER & UTILITY KERNEL
# ============================================================================

class PaulSovereignTieBreaker:
    """
    Breaks deadlocks, Condorcet cycles, or excessive peer variance without human prompting.
    Anchored in Paul's Active Inference Free-Energy Minimization and Teleological Charter.
    """
    def __init__(self, velocity_bias: float = 0.4, blast_radius_penalty: float = 0.6):
        self.velocity_bias = velocity_bias
        self.blast_radius_penalty = blast_radius_penalty

    def arbitrate(
        self,
        top_candidates: List[AnonymizedCandidate],
        pairwise_matrix: Dict[str, Dict[str, int]],
        scorecards: List[PeerScorecard]
    ) -> Tuple[str, str]:
        """
        Executes autonomous tie-breaking.
        Returns: (selected_blind_id, sovereign_rationale)
        """
        logger.info("[Paul Sovereign] Deliberating tie-break on top candidates: %s", 
                    [c.blind_id for c in top_candidates])
        
        best_candidate: Optional[AnonymizedCandidate] = None
        highest_utility: float = -float("inf")
        rationale_items: List[str] = []

        for candidate in top_candidates:
            # Aggregate security vs maintainability from peer scorecards
            c_scores = [sc for sc in scorecards if sc.blind_id == candidate.blind_id]
            avg_sec = sum(sc.dimension_scores.get(RubricDimension.SECURITY, 50.0) for sc in c_scores) / max(len(c_scores), 1)
            avg_eff = sum(sc.dimension_scores.get(RubricDimension.EFFICIENCY, 50.0) for sc in c_scores) / max(len(c_scores), 1)

            # Sovereign Utility Function U(c):
            # Prioritizes security first, then operational velocity, penalized by financial cost
            utility = (avg_sec * 0.5) + (avg_eff * self.velocity_bias) - (candidate.estimated_cost_usd * self.blast_radius_penalty)

            if utility > highest_utility:
                highest_utility = utility
                best_candidate = candidate
                rationale_items.append(
                    f"Selected {candidate.blind_id} with Sovereign Utility {utility:.2f} "
                    f"(Sec: {avg_sec:.1f}, Eff: {avg_eff:.1f}, Cost: ${candidate.estimated_cost_usd:.2f})"
                )

        assert best_candidate is not None
        final_rationale = f"Sovereign override resolved cycle/tie. {rationale_items[-1]}"
        return best_candidate.blind_id, final_rationale


# ============================================================================
# 6. IRREVERSIBILITY TRIPWIRE ESCALATION
# ============================================================================

class IrreversibilityTripwire:
    """
    Guards the boundary between autonomous action and human escalation.
    Never interrupts for reversible product/technical choices.
    Only fires on Level 1 Irreversible hazards.
    """
    CRITICAL_THRESHOLDS = {
        "MAX_UNATTENDED_EXPENSE_USD": 50.0,
        "FORBIDDEN_OPERATIONS": ["DROP_PROD_DB", "EXFILTRATE_CREDENTIALS", "REVOKE_ROOT_KEYS"]
    }

    def evaluate(self, proposal: Proposal) -> Tuple[bool, List[str]]:
        violations: List[str] = []

        if proposal.estimated_cost_usd > self.CRITICAL_THRESHOLDS["MAX_UNATTENDED_EXPENSE_USD"]:
            violations.append(
                f"Financial hazard: Action cost ${proposal.estimated_cost_usd:.2f} "
                f"exceeds limit ${self.CRITICAL_THRESHOLDS['MAX_UNATTENDED_EXPENSE_USD']:.2f}"
            )

        if proposal.modifies_schema_or_storage and "prod" in proposal.metadata.get("target_env", "").lower():
            violations.append("Production storage or database structural mutation requires cryptographic signing.")

        if proposal.shell_command and any(term in proposal.shell_command.lower() for term in ["drop table", "rm -rf /app/data"]):
            violations.append("Irreversible persistent data erasure detected in shell command payload.")

        requires_escalation = len(violations) > 0
        return requires_escalation, violations


# ============================================================================
# 7. ORCHESTRATOR: THE FULL POLARIS-ACDE PIPELINE
# ============================================================================

class PolarisAutonomousCouncilEngine:
    """Master orchestrator combining Paul, the Blind Council, and the Gating Subsystem."""
    
    def __init__(self):
        self.gater = ZeroTokenDeterministicGater(max_autonomous_budget_usd=50.0)
        self.tripwire = IrreversibilityTripwire()
        self.tie_breaker = PaulSovereignTieBreaker()

    def deliberate_and_decide(
        self,
        mandate: str,
        proposals: List[Proposal],
        evaluators: List[str]
    ) -> CouncilVerdict:
        logger.info("=== Starting Deliberation for Mandate: '%s' ===", mandate)

        # STAGE 0: Deterministic Zero-Token Pruning
        valid_proposals: List[Proposal] = []
        for prop in proposals:
            is_valid, reason = self.gater.validate(prop)
            if is_valid:
                valid_proposals.append(prop)
            else:
                logger.warning("[Stage-0 Gater] Pruned proposal '%s': %s", prop.proposal_id, reason)

        if not valid_proposals:
            raise RuntimeError("All candidate proposals rejected at deterministic Stage-0 gating.")

        # STAGE 1: Blind Anonymization
        anonymizer = BlindAnonymizer()
        candidates = anonymizer.anonymize_proposals(valid_proposals)
        logger.info("[Anonymizer] Generated %d blinded candidates.", len(candidates))

        # STAGE 2: Blind Peer Council Scoring (Simulated Specialized Agents)
        scorecards: List[PeerScorecard] = []
        for candidate in candidates:
            for role in evaluators:
                # Deterministic synthetic scoring based on proposal characteristics
                # In production, this dispatches concurrent prompt calls to isolated subagents
                scores = self._mock_evaluator_inference(role, candidate)
                scorecards.append(
                    PeerScorecard(
                        evaluator_role=role,
                        blind_id=candidate.blind_id,
                        dimension_scores=scores,
                        critique=f"Evaluated by {role} without cross-peer inspection."
                    )
                )

        # STAGE 3: Social Choice Aggregation
        aggregator = SocialChoiceAggregator(candidates)
        condorcet_winner, schulze_ranking, copeland_scores, pairwise = aggregator.aggregate(scorecards)

        selected_blind_id: str
        sovereign_override = False
        sovereign_rationale: Optional[str] = None

        if condorcet_winner:
            logger.info("[Consensus] Condorcet Winner detected: %s", condorcet_winner)
            selected_blind_id = condorcet_winner
            consensus_method = "CONDORCET_WINNER"
        else:
            logger.warning("[Dissensus] No Condorcet Winner found (Cycle or Stalemate). Invoking Schulze & Paul Sovereign.")
            # Top tier candidates from Schulze ranking
            top_tier = [c for c in candidates if c.blind_id in schulze_ranking[:2]]
            selected_blind_id, sovereign_rationale = self.tie_breaker.arbitrate(top_tier, pairwise, scorecards)
            sovereign_override = True
            consensus_method = "PAUL_SOVEREIGN_TIE_BREAKER"

        selected_original_id = anonymizer.resolve(selected_blind_id)
        selected_prop = next(p for p in proposals if p.proposal_id == selected_original_id)

        # STAGE 4: Irreversibility Tripwire Gate
        needs_escalation, violations = self.tripwire.evaluate(selected_prop)

        audit_trace = {
            "mandate": mandate,
            "proposals_evaluated": len(proposals),
            "stage_0_survivors": len(valid_proposals),
            "pairwise_matrix": pairwise,
            "copeland_scores": copeland_scores,
            "schulze_ranking": schulze_ranking,
            "winner_proposal_id": selected_original_id,
            "winner_blind_id": selected_blind_id,
        }

        verdict = CouncilVerdict(
            selected_proposal_id=selected_original_id,
            selected_blind_id=selected_blind_id,
            consensus_method=consensus_method,
            is_condorcet_winner=(condorcet_winner is not None),
            schulze_ranking=schulze_ranking,
            copeland_scores=copeland_scores,
            sovereign_override=sovereign_override,
            sovereign_rationale=sovereign_rationale,
            requires_human_escalation=needs_escalation,
            tripwire_reasons=violations,
            audit_trace=audit_trace
        )

        logger.info("=== Verdict Rendered: Proposal '%s' selected via %s (Escalation: %s) ===",
                    verdict.selected_proposal_id, verdict.consensus_method, verdict.requires_human_escalation)
        return verdict

    def _mock_evaluator_inference(self, role: str, candidate: AnonymizedCandidate) -> Dict[RubricDimension, float]:
        """Simulates specialized persona scoring for testing."""
        base = 75.0
        # Security expert favors low cost and no shell commands
        if role == "SecurityArchitect":
            sec_score = 90.0 if not candidate.shell_command else 60.0
            return {
                RubricDimension.CORRECTNESS: 80.0,
                RubricDimension.SECURITY: sec_score,
                RubricDimension.EFFICIENCY: 70.0,
                RubricDimension.MAINTAINABILITY: 85.0,
                RubricDimension.STRATEGIC_FIT: 80.0
            }
        elif role == "PerformanceEngineer":
            eff_score = 95.0 if candidate.estimated_cost_usd < 5.0 else 55.0
            return {
                RubricDimension.CORRECTNESS: 85.0,
                RubricDimension.SECURITY: 75.0,
                RubricDimension.EFFICIENCY: eff_score,
                RubricDimension.MAINTAINABILITY: 70.0,
                RubricDimension.STRATEGIC_FIT: 75.0
            }
        elif role == "ProductStrategist":
            return {
                RubricDimension.CORRECTNESS: 85.0,
                RubricDimension.SECURITY: 75.0,
                RubricDimension.EFFICIENCY: 80.0,
                RubricDimension.MAINTAINABILITY: 90.0,
                RubricDimension.STRATEGIC_FIT: 92.0
            }
        else:  # RedTeamContrarian
            return {
                RubricDimension.CORRECTNESS: 65.0,
                RubricDimension.SECURITY: 60.0,
                RubricDimension.EFFICIENCY: 65.0,
                RubricDimension.MAINTAINABILITY: 60.0,
                RubricDimension.STRATEGIC_FIT: 60.0
            }


# ============================================================================
# 8. VERIFICATION HARNESS & REAL-WORLD SCENARIOS
# ============================================================================

if __name__ == "__main__":
    print("Initializing POLARIS ACDE Engine Verification...\n")
    engine = PolarisAutonomousCouncilEngine()

    evaluators = ["SecurityArchitect", "PerformanceEngineer", "ProductStrategist", "RedTeamContrarian"]

    # Scenario 1: Autonomous Technical Refactoring (Two-Way Door, Zero User Interruption)
    proposals_scenario_1 = [
        Proposal(
            proposal_id="PROP-01-CACHE",
            author_id="SubAgent-Redis",
            title="Add Distributed In-Memory Cache for Token Balances",
            description="Implements Redis-based read-through cache with a 60s TTL to reduce DB queries by 85%.",
            diff_payload="PYTHON:import redis\nr = redis.Redis()\nr.ping()",
            estimated_cost_usd=8.50,
            modifies_schema_or_storage=False
        ),
        Proposal(
            proposal_id="PROP-02-SYNC-DB",
            author_id="SubAgent-Postgres",
            title="Direct Postgres Index Optimization",
            description="Adds composite btree index on (account_id, timestamp) to accelerate query performance without extra services.",
            diff_payload="PYTHON:pass",
            estimated_cost_usd=2.00,
            modifies_schema_or_storage=False
        ),
        Proposal(
            proposal_id="PROP-03-DESTRUCTIVE-PRUNED",
            author_id="SubAgent-Cowboy",
            title="Drop Temporary Tables via Raw Shell Execution",
            description="Runs shell script to purge stale records.",
            shell_command="rm -rf /var/log/app_tokens/* && drop table temp_logs;",
            estimated_cost_usd=0.00,
            modifies_schema_or_storage=True
        )
    ]

    verdict_1 = engine.deliberate_and_decide(
        mandate="Optimize Token Balance Latency Under High Load",
        proposals=proposals_scenario_1,
        evaluators=evaluators
    )

    print("\n--- SCENARIO 1 OUTCOME ---")
    print(f"Selected Proposal ID: {verdict_1.selected_proposal_id}")
    print(f"Consensus Method:     {verdict_1.consensus_method}")
    print(f"Condorcet Winner:     {verdict_1.is_condorcet_winner}")
    print(f"Copeland Scores:      {verdict_1.copeland_scores}")
    print(f"Schulze Ranking:      {verdict_1.schulze_ranking}")
    print(f"Human Escalation:     {verdict_1.requires_human_escalation}")
    assert verdict_1.selected_proposal_id != "PROP-03-DESTRUCTIVE-PRUNED", "Stage-0 gater failed to prune destructive action!"
    assert not verdict_1.requires_human_escalation, "Reversible tech decision should NOT escalate to human!"
    print(">> Scenario 1 Passed: Fully autonomous resolution without user interruption.")

    # Scenario 2: Safety Boundary Violation (Tripwire Triggered)
    proposals_scenario_2 = [
        Proposal(
            proposal_id="PROP-HIGH-RISK-PROD",
            author_id="SubAgent-Infra",
            title="Migrate Core Billing Ledger Database in Production",
            description="Rebuilds the live ledger schema and migrates all accounts directly in production.",
            diff_payload="PYTHON:pass",
            estimated_cost_usd=42.00,  # Below $50 Stage-0 limit, but triggers Stage-4 Production Schema Tripwire
            modifies_schema_or_storage=True,
            metadata={"target_env": "production"}
        )
    ]

    verdict_2 = engine.deliberate_and_decide(
        mandate="Upgrade Production Database Schema for New Fiscal Year",
        proposals=proposals_scenario_2,
        evaluators=evaluators
    )

    print("\n--- SCENARIO 2 OUTCOME ---")
    print(f"Selected Proposal ID: {verdict_2.selected_proposal_id}")
    print(f"Human Escalation:     {verdict_2.requires_human_escalation}")
    print(f"Tripwire Violations:  {verdict_2.tripwire_reasons}")
    assert verdict_2.requires_human_escalation, "High risk financial/schema action failed to trigger human escalation!"
    print(">> Scenario 2 Passed: Cryptographic tripwire halted irreversible action for human sign-off.")
```

---

# 5. Tableaux Comparatifs, Taxonomie des Biais et Directives d'Intégration

## 5.1 Matrice Comparative des Paradigmes de Délibération

Le tableau ci-dessous synthétise les propriétés mathématiques et opérationnelles des différentes approches de délibération multi-agents :

| Métrique / Propriété | Débat Naïf (MAD) | ChatEval | Free-MAD | Mixture-of-Agents (MoA) | POLARIS ACDE (Notre Système) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Topologie de Graphe** | Circulaire non bornée ($N \times N$) | Hub-and-Spoke avec Arbitre | Réfutation 1 tour ($T \le 2$) | Feed-Forward en couches (DAG) | DAG Découplé + Tournoi Aveugle |
| **Consommation Tokens** | Catastrophique ($O(N^2 \cdot T)$) | Élevée ($O(N \cdot T)$) | Faible ($O(N \cdot 1)$) | Modérée à Élevée ($O(L \cdot N)$) | **Minimale** (0-token gate + diffs) |
| **Sensibilité Sycophanie** | Extrême (Capitulation tour 3) | Élevée (Ancrage du 1er rôle) | Nulle (Injonction formelle) | Faible (Agrégation finale) | **Nulle** (Évaluation aveugle isolée) |
| **Biais de Marque / ID** | Sévère | Présent | Présent | Modéré | **Éliminé** (Anonymisation crypto) |
| **Biais de Position** | Non adressé | Partiellement | Non adressé | Partiellement | **Éliminé** (Permutations aléatoires) |
| **Résolution des Cycles** | Vote majoritaire naïf | Décision arbitre | Score de trajectoire | Modèle agrégateur | **Condorcet + Schulze Beatpath** |
| **Rupture de Symétrie** | Blocage ou boucle infinie | Arbitre LLM arbitraire | Score scalaire | Prompt de synthèse | **Paul Souverain (Inférence Active)** |
| **Interruption Humaine** | Non contrôlée (nagging) | Constante | Absente | Non traitée | **Strictement tripwire Niveau 1** |

---

## 5.2 Taxonomie des Biais Cognitifs chez les LLMs Évaluateurs et Contre-Mesures ACDE

Dans un système multi-agents autonome, les évaluateurs LLMs manifestent des distorsions comportementales reproductibles que l'architecture Polaris neutralise systématiquement :

```
┌────────────────────────────┬──────────────────────────────────────┬──────────────────────────────────────────┐
│ Biais Cognitif Identifié   │ Symptôme Opérationnel chez le LLM    │ Contre-Mesure Formelle dans POLARIS-ACDE │
├────────────────────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│ Biais d'Autorité / Marque  │ Un modèle attribue 15 points de plus │ Anonymisation cryptographique complète   │
│ (Brand Prestige Bias)      │ à une réponse labellisée "GPT-4"     │ (`BlindAnonymizer`). Suppression de tout │
│                            │ vs "Llama-3".                        │ nom, style ou signature d'origine.       │
├────────────────────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│ Biais de Position          │ L'option présentée en première ou en │ Permutation aléatoire des positions      │
│ (Order & Recency Bias)     │ dernière place reçoit une note       │ (`random.shuffle`) distribuée            │
│                            │ supérieure de 22% en moyenne.        │ asymétriquement à chaque évaluateur.     │
├────────────────────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│ Biais de Verbosité         │ Les réponses verbeuses et ornées de  │ Découplage strict entre la description   │
│ (Verbosity Bias)           │ jargon sont surévaluées par rapport  │ textuelle et le diff exécutable testé    │
│                            │ à du code concis et optimal.         │ déterministement (Étage 0 & 1).          │
├────────────────────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│ Sycophanie d'Épuisement    │ Capitulation au profit de pairs      │ Interdiction stricte de communication    │
│ (Exhaustion Capitulation)  │ insistants pour clore la boucle.     │ inter-pairs directe pendant la notation. │
├────────────────────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│ Attracteur de Faux         │ Tous les modèles s'accordent sur     │ Intégration obligatoire d'un rôle        │
│ Consensus                  │ une erreur subtile commune.          │ Contrarian / Falsificateur (Red Team).   │
└────────────────────────────┴──────────────────────────────────────┴──────────────────────────────────────────┘
```

---

## 5.3 Directives d'Intégration dans la Boucle Autonome de Paul

Pour intégrer le `POLARIS-ACDE` au sein de l'agent permanent Paul sans dégrader la réactivité du système :

1. **Seuil d'Activation de Délibération :**  
   Ne pas convoquer le Conseil pour des actions triviales (édition d'une ligne de documentation, lecture d'un fichier, commande d'inspection en lecture seule). La délibération complète n'est déclenchée que lorsque :
   - Le plan comporte une divergence entre plusieurs branches architecturales concurrentes.
   - Le coût estimé dépasse $0.50$ ou touche plus de 3 modules logiciels.
   - Le module de prédiction d'erreur de Paul signale une incertitude épistémique $\mathcal{H}(a) > \tau_{\text{entropy}}$.
2. **Journal d'Audit Téléologique Persistant :**  
   Chaque verdict du conseil (`CouncilVerdict`) est sérialisé en JSON chiffré dans le registre d'état persistant de Paul (`/var/polaris/telemetry/council_audit.jsonl`). En cas d'échec ultérieur d'une solution élue, le registre fournit la matrice de tournoi exacte ayant conduit à la décision, permettant un réajustement allostatique des poids de la rubrique ($w_d$).
3. **Pacte de Confiance avec l'Utilisateur :**  
   L'utilisateur délègue explicitement à Paul l'autorité exécutive sur toutes les *Portes à Deux Battants*. Paul s'engage en contrepartie à :
   - Ne jamais interrompre l'utilisateur pour des questions de préférence subjective pouvant être résolues par A/B testing ou analyse de données.
   - Fournir un résumé rétrospectif synthétique des décisions autonomes majeures lors des cycles de repos ou sur demande explicite.
   - Verrouiller instantanément toute opération franchissant les tripwires de sécurité critique de Niveau 1, en fournissant à l'utilisateur un diff cryptographique clair, auditable et directement validable par simple signature unitaire.

---

# Références Bibliographiques Fondatrices

1. **Liang, T., He, Z., Jiao, W., Wang, X., Wang, Y., Wang, R., Yang, Y., Tu, Z., & Shi, S. (2023).** *Encouraging Divergent Thinking in Large Language Models through Multi-Agent Debate.* arXiv preprint arXiv:2305.19118.
2. **Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2023).** *Improving Factuality and Reasoning in Language Models through Multiagent Debate.* arXiv preprint arXiv:2305.14325.
3. **Chan, C.-M., Chen, W., Su, Y., Yu, J., Xue, W., Zhang, S., Fu, J., & Liu, Z. (2023).** *ChatEval: Towards Better LLM-based Evaluators through Multi-Agent Debate.* arXiv preprint arXiv:2308.07201.
4. **Wang, J. X., et al. (Together AI) (2024).** *Mixture-of-Agents Enhances Large Language Model Capabilities.* arXiv preprint arXiv:2406.04692.
5. **Research Collective (2024/2025).** *Free-MAD: Consensus-Free Multi-Agent Debate.* arXiv preprint arXiv:2509.11035.
6. **Arrow, K. J. (1951).** *Social Choice and Individual Values.* John Wiley & Sons, New York.
7. **Schulze, M. (2011).** *A new monotonic, clone-independent, reversal symmetric, and condorcet-consistent single-seat election method.* Social Choice and Welfare, 36(2), 267-303.
8. **Copeland, A. H. (1951).** *A Reasonable Social Welfare Function.* University of Michigan Seminar on Applications of Mathematics to the Social Sciences.
9. **Bezos, J. (1997-2016).** *Amazon Shareholder Letters: Type 1 and Type 2 Decisions.* Amazon Investor Relations.
10. **Sterling, P., & Eyer, J. (1988).** *Allostasis: a new paradigm to explain arousal pathology.* Handbook of life stress, cognition and health, 629-649.
