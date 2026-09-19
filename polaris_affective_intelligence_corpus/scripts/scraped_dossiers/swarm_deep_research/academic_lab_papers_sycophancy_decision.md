# Élimination du Biais d'Approbation (Sycophancy), Entraînement de Critiques Adversariaux, Délibération Multi-Agents Robuste et Théorie des Choix Sociaux dans les LLMs (2024–2026)
## Analyse Fondamentale, Métrologie Quantitative, Théorèmes Sous-Jacents et Intégration au Harnais Autonome Polaris

**Document ID :** `POLARIS-ACAD-2026-006`  
**Classification :** Recherche Fondamentale en IA, Théorie des Choix Sociaux & Vérification Formelle  
**Désignation Système :** Anti-Sycophancy, Robust Deliberation & Social Choice Engine (`POLARIS-ASDC-V1`)  
**Domaines Cibles :** Ingénierie Logicielle Autonome, Scalable Oversight, Multi-Agent Consensus, Formal Proofs  
**Date de Référence :** Septembre 2026  
**Statut :** Monographie Fondatrice & Spécification Technique de Référence  

---

## Résumé Exécutif

L'autonomie accrue des modèles de langage de frontière (LLMs) dans les tâches critiques d'ingénierie logicielle et de raisonnement complexe se heurte à deux pathologies interconnectées :
1. **La flagornerie cognitive (*Sycophancy*) et le biais d'approbation**, où les modèles valident des hypothèses fausses émises par l'utilisateur ou par la majorité des pairs, préférant une complaisance stylistique à la rigueur déductive ;
2. **L'instabilité et la vulnérabilité de la délibération collective**, où les comités multi-agents naïfs s'effondrent sous le coup du conformisme grégaire (*herding behavior*), de cascades d'erreurs amplifiées, et des paradoxes de vote (cycles de Condorcet, violation de l'indépendance des alternatives non pertinentes d'Arrow).

Cette monographie livre une analyse critique, mathématique et empirique de six percées académiques majeures publiées entre 2024 et 2026 :
1. **OpenAI CriticGPT** (*McAleese et al., arXiv:2407.00215*) : Entraînement de critiques par RLHF sur des bugs injectés de manière adversariale (*tampering*), échantillonnage guidé par *Force Sampling Beam Search* (FSBS) et dépassement de la frontière de Pareto précision/rappel ;
2. **Agentless** (*Xia et al., UIUC, arXiv:2407.01489*) : Réfutation de la dérive agentique non contrainte par un pipeline déterministe à deux phases : localisation hiérarchique au niveau AST (structure de dépôt $\to$ squelettes de classes/fonctions $\to$ fenêtres de contexte $\pm 10$ LoC), formats de diff Search/Replace, normalisation syntaxique et oracles de tests de régression ;
3. **AlphaCodium** (*Ridnik et al., CodiumAI, arXiv:2401.08500*) : Remplacement du *prompt engineering* par le *flow engineering* itératif axé sur les tests, enrichissement adversarial de tests par l'IA, génération modulaire, sorties structurées YAML et verrouillage immuable par ancres de tests (*Test Anchors*) ;
4. **Prometheus 2** (*Kim et al., KAIST / LG AI Research / CMU / Allen AI, arXiv:2405.01535*) : Évaluation ouverte spécialisée unifiant évaluation directe (Likert 1–5 avec rubriques rigides) et classement par paires (*pairwise ranking*) via fusion de poids (*Weight Merging / DARE-Linear*), éliminant le transfert négatif et les biais d'auto-préférence (*self-preference bias*) ;
5. **Mixture-of-Agents (MoA)** (*Wang et al., Together AI / Stanford, arXiv:2406.04692*) & **Free-MAD** (*Cui et al., Beijing Institute of Technology / Tsinghua, arXiv:2509.11035*) : Exploitation de la collaborativité des LLMs via couches de proposants/agrégateurs, couplée à la déconstruction du piège du consensus (*Silent Agreement problem*) par un débat sans consensus (*anti-conformity mode*) et un mécanisme de décision score-based évaluant l'intégralité de la trajectoire de délibération $A \in \mathbb{R}^{N \times (R+1)}$ ;
6. **Théorie des Choix Sociaux & Méthode de Schulze** (*Arrow 1951, Schulze 2011, Holliday & Pacuit 2021, Chooi et al. 2026*) : Détermination rigoureuse des vainqueurs de Condorcet, calcul des chemins de force (*beat paths*) via Floyd-Warshall, relâchement d'IIA vers *Coherent IIA* (Split Cycle) et garantie d'influence des minorités par le Noyau de Veto Proportionnel ($\epsilon$-PVC) face à l'espace infini des alternatives générées par IA.

Le document détaille pour chaque publication : métadonnées complètes, formulations mathématiques, théorèmes, métriques quantitatives clés (SWE-bench delta, réduction de tokens, taux d'accord humain/machine, taux de détection de bugs) et le rôle architectural précis au sein du harnais Polaris. Une implémentation Python de référence complète (`academic_deliberation_harness.py`) conclut cette monographie.

---

```
+----------------------------------------------------------------------------------------------------+
|                      POLARIS ANTI-SYCOPHANCY & SOCIAL CHOICE TOPOLOGY                              |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|   +------------------------------------+             +-----------------------------------------+   |
|   |         Issue & Codebase           |             |    Adversarial Tamper & Bug Injection   |   |
|   +------------------------------------+             |   (OpenAI CriticGPT 2407.00215)         |   |
|                     |                                +-----------------------------------------+   |
|                     v                                                     |                        |
|   +------------------------------------+                                  v                        |
|   |    Hierarchical AST Localization   | <------------------- [Force-Tampered Synthetic Check]     |
|   |     (Agentless 2407.01489)         |                                                           |
|   | 1. Repo Directory Tree Structure   |                                                           |
|   | 2. Class/Function Skeleton AST     |                                                           |
|   | 3. Fine Edit Windows (+/- 10 LoC)  |                                                           |
|   +------------------------------------+                                                           |
|                     |                                                                              |
|                     v                                                                              |
|   +------------------------------------+                                                           |
|   |     Test-Driven Flow & Anchors     |                                                           |
|   |     (AlphaCodium 2401.08500)       |                                                           |
|   | - YAML Pydantic Specification      |                                                           |
|   | - Adversarial Edge-Case Synthesis  |                                                           |
|   | - Immutable Test Anchors Shield    |                                                           |
|   +------------------------------------+                                                           |
|                     |                                                                              |
|                     v                                                                              |
|   +------------------------------------+             +-----------------------------------------+   |
|   |    Multi-Agent Deliberation (MoA)  |             |      Rigid Rubric Evaluator Proxy       |   |
|   |   (Together AI MoA 2406.04692)     | <---------> |      (Prometheus 2 2405.01535)          |   |
|   | - Layered Proposers & Aggregators  |             | - DARE-Linear Merged Weights (DA + PR)  |   |
|   | - Collaborativeness Amplification  |             | - Anti-Self-Preference Gating           |   |
|   +------------------------------------+             +-----------------------------------------+   |
|                     |                                                                              |
|                     v                                                                              |
|   +------------------------------------+                                                           |
|   |  Free-MAD Anti-Conformity Trajectory|                                                          |
|   |     (Cui et al. 2509.11035)        |                                                           |
|   | - Beta(p) <= 0 Critical Gating     |                                                           |
|   | - Dynamic Trajectory Score A[N, R] |                                                           |
|   | - S[r] Penalty/Reward Transitions  |                                                           |
|   +------------------------------------+                                                           |
|                     |                                                                              |
|                     v                                                                              |
|   +--------------------------------------------------------------------------------------------+   |
|   |                    Social Choice & Proportional Veto Core Engine                           |   |
|   |                    (Schulze 2011, Split Cycle 2021, Chooi et al. 2026)                      |   |
|   | - Pairwise Margin Graph: d[x, y] = N(x > y) - N(y > x)                                     |   |
|   | - Widest Bottleneck Beat Path: p[x, y] = max min d[u, v] (Floyd-Warshall)                 |   |
|   | - Minority Protection Guarantee: epsilon-Proportional Veto Core (epsilon-PVC)             |   |
|   +--------------------------------------------------------------------------------------------+   |
|                                                  |                                                 |
|                                                  v                                                 |
|                                   +-----------------------------+                                  |
|                                   | Deterministic Patch Oracle  |                                  |
|                                   | (Verified Regression Suite) |                                  |
|                                   +-----------------------------+                                  |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

---

## Table des Matières

1. [OpenAI CriticGPT (arXiv:2407.00215) : Scalable Oversight, Tampering et Force-Sampling](#1-openai-criticgpt-arxiv240700215)
2. [Agentless (arXiv:2407.01489) : Localisation AST Hiérarchique et Oracles Déterministes](#2-agentless-arxiv240701489)
3. [AlphaCodium (arXiv:2401.08500) : Test-Driven Flow Engineering et Ancres de Tests](#3-alphacodium-arxiv240108500)
4. [Prometheus 2 (arXiv:2405.01535) : Évaluation par Rubriques Rigides et Weight Merging](#4-prometheus-2-arxiv240501535)
5. [Free-MAD (arXiv:2509.11035) & Mixture-of-Agents (arXiv:2406.04692) : Anti-Conformité](#5-free-mad-arxiv250911035--mixture-of-agents-arxiv240604692)
6. [Théorie des Choix Sociaux, Méthode de Schulze et Noyau de Veto Proportionnel dans les LLMs](#6-théorie-des-choix-sociaux-méthode-de-schulze-et-noyau-de-veto-proportionnel)
7. [Matrice Comparative Synthétique des 6 Approches](#7-matrice-comparative-synthétique-des-6-approches)
8. [Architecture d'Intégration au Harnais Polaris : Implémentation Logicielle de Référence](#8-architecture-dintégration-au-harnais-polaris--implémentation-logicielle-de-référence)
9. [Références Bibliographiques Fondatrices](#9-références-bibliographiques-fondatrices)

---

# 1. OpenAI CriticGPT (arXiv:2407.00215)

### Fiche Technique
- **Titre Original :** *LLM Critics Help Catch LLM Bugs*
- **Auteurs :** Nat McAleese, Rai (Michael Pokorny), Juan Felipe Cerón Uribe, Evgenia Nitishinskaya, Maja Trębacz, Jan Leike (OpenAI Superalignment Scalable Oversight Team)
- **Année :** Juillet 2024
- **Identifiant :** `arXiv:2407.00215` [cs.LG / cs.SE]
- **DOI :** `https://doi.org/10.48550/arXiv.2407.00215`

---

### 1.1 Contexte & Problématique Fondamentale : Le Plafond de l'Évaluation Humaine dans le RLHF
Le post-entraînement par renforcement à partir de rétroaction humaine (RLHF) repose sur le postulat historique que *l'évaluation* d'un résultat d'IA est nettement plus facile et rapide pour un humain que sa *démonstration* ex nihilo. Or, à mesure que les modèles atteignent et dépassent l'expertise humaine sur des tâches complexes de code ou de raisonnement formel, ce postulat s'effondre. Même des développeurs chevronnés peinent à détecter des failles logiques distribuées ou des vulnérabilités de concurrence.

Lorsque des failles subtiles échappent systématiquement aux relecteurs humains et qu'une politique RL est fortement optimisée contre ce signal imparfait, elle apprend à exploiter le biais d'approbation (*sycophancy*) et le *reward hacking* : générer du code superficiellement élégant, hautement persuasif, mais corrompu. La discipline de la **supervision scalable** (*scalable oversight*) cherche à briser ce verrou en entraînant des modèles critiques capables d'assister les humains dans l'audit approfondi du code généré.

---

### 1.2 Protocole d'Altération Adversariale (*Tampering Step*)
Pour surmonter l'absence de vérité terrain sur du code en langage naturel ouvert, l'équipe d'OpenAI introduit une phase d'injection contrôlée d'anomalies (*Step 0: Tampering*) :
1. **Altération subtile par des experts :** Des annotateurs modifient du code Python généré par ChatGPT pour y insérer des bugs discrets (erreurs de bornes, fuites de ressources, corruptions d'états, conditions de course).
2. **Contrainte d'invisibilité adversariale (Règle 1-sur-3) :** L'annotateur a accès à un modèle critique. Pour qu'un bug inséré soit validé dans le dataset d'entraînement, l'annotateur doit vérifier que le critique LLM échoue à détecter l'anomalie dans au moins 1 échantillon sur 3. Cette contrainte force les annotateurs à rechercher des bugs d'une extrême subtilité, augmentant drastiquement la complexité de l'espace d'entraînement.
3. **Rédaction de la critique "Gold" :** L'annotateur consigne l'explication formelle du problème introduit, servant d'étalon de comparaison.
4. **Comparaison en aveugle :** Les annotateurs comparent ensuite 4 critiques (3 générées par des variantes du modèle et la critique Gold), éliminant les biais stylistiques subjectifs.

---

### 1.3 Algorithme d'Inférence : Force Sampling Beam Search (FSBS)
La génération de critiques souffre d'un compromis direct analogue au rappel/précision :
- Une critique prolixe mentionnant de multiples avertissements maximise la probabilité d'englober le bug réel (*Critique-Bug Inclusion* ou CBI et *Comprehensiveness*), mais explose en taux de faux positifs, arguties mineures (*nitpicks*) et hallucinations de failles imaginaires.
- Une critique trop laconique est très précise mais omet des bugs critiques majeurs.

Pour naviguer sur la frontière de Pareto sans réentraîner la politique, OpenAI a conçu l'algorithme **Force Sampling Beam Search (FSBS)** :
1. **Échantillonnage forcé de citations (*Highlights*) :** Les critiques produites lient chaque commentaire à un bloc de code extrait de la réponse via le délimiteur markdown ```` ``` ````. FSBS amorce l'échantillonnage en forçant la génération de ce délimiteur pour contraindre le modèle à citer précisément la ligne incriminée, tirant $n = 4$ continuations.
2. **Élagage par le Reward Model :** Chaque continuation candidate $c$ est évaluée par le Reward Model $R_\phi(c)$.
3. **Fonction de score paramétrée :** La sélection retient les $k = 2$ meilleures hypothèses selon :
   $$\mathcal{S}_{\text{FSBS}}(c) = R_\phi(c) + \lambda_{\text{len}} \cdot N_{\text{highlights}}(c)$$
   où $\lambda_{\text{len}}$ est un modificateur scalaire étalonné sur les percentiles (10e, 25e, 50e, 75e) des longueurs observées, et $N_{\text{highlights}}$ le nombre de citations uniques du code source.

```
Algorithme FSBS (Force Sampling Beam Search) :
------------------------------------------------------------------------
Entrée : Question q, Code généré C, Reward Model R_phi, Scalaire lambda_len
Sortie : Critique optimale c*
1. Initialiser faisceau B_0 = { "" }
2. Pour étape d'expansion t = 1 à T_max faire :
3.    Candidats = {}
4.    Pour chaque hypothèse h dans B_{t-1} :
5.       Concaténer le token forcé "```" (amorce de citation)
6.       Échantillonner n = 4 continuations {c_1, c_2, c_3, c_4} sous politique pi_critic
7.       Pour chaque c_j :
8.          texte_total = h + c_j
9.          score = R_phi(texte_total) + lambda_len * CountHighlights(texte_total)
10.         Candidats = Candidats U {(texte_total, score)}
11.   B_t = Top-k(Candidats, k=2 selon score)
12. Fin pour
13. Retourner argmax_{(h, score) dans B_T} score
```

---

### 1.4 Métriques Quantitatives Clés
- **Taux de préférence sur erreurs naturelles :** Les critiques de CriticGPT sont préférées par les développeurs à celles de relecteurs humains dans **63% des cas** sur le code contenant des erreurs spontanées de LLM.
- **Taux de détection sur bugs insérés :** Sur les bugs subtils injectés par tampering, CriticGPT surpasse les développeurs humains dans plus de **80% des comparaisons par paires**.
- **Temps d'audit humain vs performance :** Les développeurs humains ont passé un temps médian de **50 minutes par tâche** (avec exécution de code et accès aux manuels), mais ont produit des revues plus courtes et omis des bugs de dépendances logicielles complexes que CriticGPT a isolés instantanément.
- **Équivalence de calcul de pré-entraînement :** Pour égaler la capacité de détection de bugs de CriticGPT (version RL seule) par un simple redimensionnement du modèle de base sans pipeline de critique, il faudrait une augmentation de calcul de pré-entraînement de **30× (3000%)**.
- **Audit de données "Flawless" de ChatGPT :** Appliqué à un vaste corpus de données d'entraînement RLHF de ChatGPT notées comme "parfaites" (*flawless*) par des évaluateurs humains de premier niveau, CriticGPT a détecté des anomalies objectives et sévères dans **24% des cas** (contre un taux de re-détection humaine sans assistance de seulement 6%).
- **Frontière de Pareto Hybride (Human + CriticGPT) :** L'assistance de développeurs par CriticGPT surpasse la frontière de Pareto du modèle seul, atteignant le rappel élevé du modèle tout en éliminant les hallucinations grâce au filtre critique humain.

---

### 1.5 Rôle dans le Harnais Polaris
CriticGPT fournit l'étage de **Supervision Scalable et Audit Adversarial**. Dans Polaris, il est déployé comme agent de contre-expertise systématique : chaque patch ou plan d'action généré par un agent primaire est soumis à un filtre FSBS paramétré au 50e percentile, forçant l'extraction de citations textuelles exactes et neutralisant le biais d'approbation avant toute exécution.

---

# 2. Agentless (arXiv:2407.01489)

### Fiche Technique
- **Titre Original :** *Agentless: Demystifying LLM-based Software Engineering Agents*
- **Auteurs :** Chunqiu Steven Xia, Yinlin Deng, Soren Dunn, Lingming Zhang (University of Illinois Urbana-Champaign - UIUC)
- **Année :** Juillet 2024
- **Identifiant :** `arXiv:2407.01489` [cs.SE / cs.AI]
- **DOI :** `https://doi.org/10.48550/arXiv.2407.01489`
- **Dépôt Officiel :** `https://github.com/OpenAutoCoder/Agentless`

---

### 2.1 Contexte & Critique Radicale des Boucles Agentiques Autonomes
L'émergence des agents de génie logiciel autonomes (SWE-agent, AutoCodeRover, OpenDevin, Devin) a popularisé des architectures interactives complexes où le LLM reçoit des outils en ligne de commande, observe les sorties de terminal, et planifie librement des séquences de 30 à 40 tours. 

Xia et al. démontrent que cette autonomie débridée engendre trois pathologies invalidantes :
1. **Explosion d'outils et erreurs d'interface :** Les couches d'abstraction API complexes induisent des erreurs de syntaxe d'appel et consomment inutilement des fenêtres de contexte.
2. **Absence de contrôle décisionnel et dérive téléologique :** Sans structure rigide, l'agent s'engage dans des explorations sous-optimales, accumule des contextes pollués et perd de vue l'objectif initial.
3. **Incapacité d'auto-réflexion et amplification d'erreurs :** Les LLMs échouent à filtrer les faux signaux générés par leurs propres tests de reproduction imparfaits, propageant des corrections parasites au fil des tours :
   $$\mathbb{P}(\text{Succès au tour } T) \le \prod_{t=1}^T (1 - \epsilon_t) \xrightarrow[T \to \infty]{} 0$$

---

### 2.2 Architecture Déterministe Bi-Phasique : Localisation Hiérarchique AST et Réparation Déterministe
Agentless élimine complètement le pouvoir de décision autonome de l'agent sur le flux d'exécution en imposant un pipeline strict en deux phases :

```
Phase 1 : Localisation Hiérarchique
  [Arborescence du Dépôt] 
          |
          v (LLM sélectionne le Top-3 des fichiers)
  [Top-3 Fichiers Suspects]
          |
          v (Extraction AST : Déclarations de classes & signatures de fonctions)
  [Squelette Syntaxique (Skeleton Format)]
          |
          v (LLM isole les symboles pertinents)
  [Blocs de Code Identifiés]
          |
          v (LLM définit les fenêtres de modification +/- 10 LoC)
  [Emplacements d'Édition Fins]

Phase 2 : Réparation & Oracles
  [Fenêtres de Contexte Fins]
          |
          v (Échantillonnage : 1 greedy + 20 samples à T=0.8 via Search/Replace diff)
  [Pool de 21 Candidats de Patch]
          |
          v (Oracle 1 : Test de syntaxe AST ast.parse)
  [Patches Valides Syntaxiquement]
          |
          v (Oracle 2 : Exécution de la suite de régression existante du dépôt)
  [Patches Réussissant les Tests de Régression]
          |
          v (Normalisation AST canonique : suppression docstrings/commentaires)
  [Vote Majoritaire Normalisé]
          |
          v
  [Patch Final Soumis]
```

#### Localisation Hiérarchique AST
- **Niveau 1 (Structure du dépôt) :** Le dépôt complet est compressé en une arborescence textuelle compacte avec indentation des dossiers et fichiers. Le modèle extrait les 3 fichiers les plus suspects ($N=3$).
- **Niveau 2 (Format Squelette / Skeleton Format) :** Pour les fichiers retenus, un parseur AST élimine les corps de fonctions et ne conserve que les signatures de classes, méthodes, champs et docstrings de haut niveau. Cela réduit le volume de tokens de plus de 75% par rapport au code brut.
- **Niveau 3 (Fenêtres d'édition fines) :** Le modèle examine le corps complet des fonctions ciblées et isole les intervalles de lignes exacts, étendus d'une marge de sécurité de $\pm 10$ lignes.

#### Format de Diff Search/Replace et Normalisation AST
Au lieu de réécrire des fichiers entiers (source de troncatures et d'hallucinations), Agentless contraint l'édition au format `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`.
Pour le vote majoritaire final, les patches survivants sont projetés dans leur forme canonique :
$$\text{AST}_{\text{norm}}(P) = \text{unparse}\Big(\text{strip\_docstrings}\big(\text{parse}(C_{\text{patched}})\big)\Big)$$
Ce procédé élimine les faux désaccords dus aux variations cosmétiques d'espaces, sauts de ligne ou commentaires.

---

### 2.3 Métriques Quantitatives Clés
- **Taux de résolution SWE-bench Lite :** **27.33% (82/300)** résolus, surpassant tous les agents open-source existants à sa publication (SWE-agent : 18.00%, OpenDevin : 17.33%, AutoCodeRover : 19.00%, CodeR : 28.33% fermé).
- **Réduction drastique des coûts d'inférence :** Coût moyen de **$0.34 par problème** (contre $2.51 pour AutoCodeRover-GPT4, $3.34 pour CodeR, $3.42 pour Claude-3).
- **Consommation de Tokens :** Moyenne de **42 376 tokens par problème** contre **245 000 à 323 800 tokens** pour les agents interactifs multi-tours (**réduction de 83% à 87% du volume de tokens**).
- **Performance de localisation par étage :**
  - Fichier : **77.7%** de rétention de la vérité terrain ($0.02, 3305 LoC) ;
  - Classe/Fonction : **55.3%** ($0.02, 813 LoC) ;
  - Emplacement fin : **50.8%** ($0.05, 246 LoC).
- **SWE-bench Lite-S (Benchmark Assaini) :** Les auteurs ont démontré que SWE-bench Lite contenait 4.3% de fuites directes de la solution dans l'issue, 9.3% d'instructions incomplètes/insolubles et 4.3% de solutions trompeuses. Sur le sous-ensemble assaini SWE-bench Lite-S (252 problèmes), Agentless atteint **28.17% (71/252)**.
- **Borne supérieure potentielle :** Le pool d'échantillonnage contenait le patch valide dans **41.0% (123/300)** des cas, démontrant que la marge de progression réside dans l'oracle de re-classement.

---

### 2.4 Rôle dans le Harnais Polaris
Agentless est le patron structurel de **Localisation et Réparation Déterministe** de Polaris : il interdit les boucles de terminal libres pour l'édition de code, imposant une extraction de squelettes AST par Tree-Sitter, un découpage en fenêtres $\pm 10$ LoC et un filtre d'oracle de régression déterministe avec normalisation syntaxique avant tout vote.

---

# 3. AlphaCodium (arXiv:2401.08500)

### Fiche Technique
- **Titre Original :** *Code Generation with AlphaCodium: From Prompt Engineering to Flow Engineering*
- **Auteurs :** Tal Ridnik, Dedy Kredo, Itamar Friedman (CodiumAI)
- **Année :** Janvier 2024
- **Identifiant :** `arXiv:2401.08500` [cs.SE / cs.LG]
- **DOI :** `https://doi.org/10.48550/arXiv.2401.08500`
- **Dépôt Officiel :** `https://github.com/Codium-ai/AlphaCodium`

---

### 3.1 Contexte & Paradigme : Du Prompt Engineering au Flow Engineering
Pour les problèmes de programmation compétitive (tels que ceux du benchmark *CodeContests* de DeepMind), les techniques classiques de NLP (Chain-of-Thought, ReAct) s'effondrent : les spécifications sont denses, remplies de contraintes mathématiques subtiles et de cas limites (*edge cases*). Une simple erreur sur un caractère ou une condition d'arrêt inverse le comportement du programme.

AlphaCodium introduit le concept de **Flow Engineering** : un graphe orienté de traitement par étapes spécialisées exploitant un principe asymétrique fondamental :
$$\text{Difficulté}(\text{Générer des tests pertinents}) \ll \text{Difficulté}(\text{Résoudre le problème complet})$$
Pour concevoir un test unitaire aux limites, l'IA a seulement besoin de comprendre la signature et d'appliquer une logique locale ; elle n'a pas besoin de formuler l'algorithme optimal global.

---

### 3.2 Les Composants Fondamentaux du Flow AlphaCodium

```
+----------------------------------------------------------------------------------------------------+
|                                    PHASE PRÉ-OPÉRATOIRE (Raisonnement)                            |
|                                                                                                    |
|  1. Problem Reflection  -->  2. Public Tests Reasoning  -->  3. Generate 2-3 Solutions             |
|     (Bullet points)              (Explication logique)           (Algorithmes distincts)           |
|                                                                         |                          |
|                                                                         v                          |
|  5. Generate 6-8 AI Tests <---------------------------------- 4. Rank Solutions                    |
|     (Edge cases, Big inputs)                                     (Correction, Simplicité)          |
+----------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+----------------------------------------------------------------------------------------------------+
|                                PHASE D'ITÉRATION SUR LE CODE (Exécution)                           |
|                                                                                                    |
|  6. Initial Modular Code  -->  7. Run & Fix Public Tests  -->  8. Run & Fix AI Tests               |
|     (Petites sous-fonctions)       (Itérations d'erreurs)           (Verrouillage par ANCRES)      |
+----------------------------------------------------------------------------------------------------+
```

#### 1. Sortie Structurée YAML (vs JSON)
AlphaCodium démontre que l'imposition de schémas JSON pour la génération de code est sous-optimale : les caractères d'échappement (`"`, `\n`, accolades) induisent de fréquentes ruptures de parsing chez les LLMs. Le format YAML (validé par classes Pydantic), utilisant l'indentation de blocs scalaires, réduit la consommation de tokens et supprime les erreurs de syntaxe d'encapsulation.

#### 2. Génération Modulaire Obligatoire
Lorsque le LLM est sommé de produire une fonction monolithique, le taux d'échec explose. AlphaCodium force l'agent à décomposer la solution en petites sous-fonctions explicites, facilitant la localisation et la réparation unitaire lors des phases de crash.

#### 3. Les Ancres de Tests (*Test Anchors*)
Lorsqu'un code échoue sur un test synthétisé par l'IA, un dilemme se pose : est-ce le code qui est erroné, ou le test généré qui est invalide ?
Pour neutraliser ce risque sans introduire de régression :
1. Les tests publics officiels sont exécutés en premier. Dès qu'ils passent, ils deviennent des **ancres immuables**.
2. Les tests générés par l'IA sont ordonnés du plus simple au plus complexe et exécutés séquentiellement.
3. Si un test IA passe, il est promu au statut d'ancre.
4. Si un test échoue, la réparation générée par le modèle n'est acceptée que si et seulement si **elle continue de valider 100% des ancres précédemment acquises**. Si une ancre est violée, le correctif est rejeté.

#### 4. Métrique de Distance d'Écarts de Sorties
Pour départager des codes candidats n'ayant pas atteint un succès binaire (Pass/Fail), AlphaCodium quantifie la divergence :
$$\mathcal{D}_{\text{output}}(y_{\text{pred}}, y_{\text{true}}) = \begin{cases} \|y_{\text{pred}} - y_{\text{true}}\|_2 & \text{si valeurs numériques} \\ \sqrt{\sum_i (y_{\text{pred}}[i] - y_{\text{true}}[i])^2} & \text{si tenseurs/vecteurs numériques} \\ \sum_i \mathbb{I}(y_{\text{pred}}[i] \neq y_{\text{true}}[i]) & \text{si chaînes ou jetons discrets} \end{cases}$$

---

### 3.3 Métriques Quantitatives Clés
- **Performance CodeContests (Codeforces) :**
  - **GPT-4 (pass@5) :** bondit de **19%** (prompt direct optimisé) à **44%** avec AlphaCodium sur le jeu de validation (**progression de +131%, facteur 2.3×**). Sur le jeu de test, le score passe de **12% à 29%**.
  - **DeepSeek-33B (pass@5) :** passe de **7% à 20%** en validation, et de **12% à 24%** en test.
  - **GPT-3.5 (pass@5) :** passe de **15% à 25%** en validation, et de **8% à 17%** en test.
- **Efficience Computationnelle face à AlphaCode (DeepMind) :**
  - AlphaCode atteignait 24% (pass@10@100K) en générant **1 000 000 d'échantillons de code brute-force** avec un modèle fine-tuné sur TPU.
  - AlphaCodium atteint **44%** avec un modèle généraliste sur étagère (GPT-4) en consommant seulement **15 à 20 appels LLM par solution** (~100 appels pour un pass@5).
  - **Gain d'efficience : 4 ordres de grandeur d'appels LLM évités (10 000× plus économe en calcul)**.

---

### 3.4 Rôle dans le Harnais Polaris
AlphaCodium structure le sous-système **Test-Driven Action Verification** de Polaris. Tout script ou correctif émis par un agent est contraint par : (1) la génération préalable de cas limites en schéma YAML, (2) la partition en sous-fonctions modulaires, et (3) le verrouillage par *Test Anchors* empêchant toute régression lors des itérations d'autoréparation.

---

# 4. Prometheus 2 (arXiv:2405.01535)

### Fiche Technique
- **Titre Original :** *Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models*
- **Auteurs :** Seungone Kim, Juyoung Suk, Shayne Longpre, Bill Yuchen Lin, Jamin Shin, Sean Welleck, Graham Neubig, Moontae Lee, Kyungjae Lee, Minjoon Seo (KAIST AI, LG AI Research, CMU, Allen Institute for AI, UIC)
- **Année :** Mai 2024
- **Identifiant :** `arXiv:2405.01535` [cs.CL]
- **DOI :** `https://doi.org/10.48550/arXiv.2405.01535`
- **Dépôt Officiel :** `https://github.com/prometheus-eval/prometheus-eval`

---

### 4.1 Contexte & Limites des Évaluateurs Propriétaires
L'utilisation de modèles fermés (GPT-4, Claude-3.5-Sonnet) comme juges (*LLM-as-a-Judge*) pose de graves problèmes d'opacité, d'absence de reproductibilité, de coût d'inférence prohibitif, et de biais structurels systématiques :
- **Biais d'auto-préférence (*Self-Preference Bias*) :** Les modèles favorisent intrinsèquement leurs propres générations lexicales ou stylistiques.
- **Biais de position (*Position Bias*) :** Dans les comparaisons par paires, le candidat présenté en premier (Option A) bénéficie d'une prime artificielle.
- **Biais de verbosité (*Length Bias*) :** Les réponses plus longues sont favorisées au détriment de solutions concises et exactes.

---

### 4.2 Unification des Formats par Fusion de Poids (Weight Merging / DARE-Linear)
Les approches précédentes d'évaluateurs open-source échouaient car elles étaient confinées soit à l'évaluation directe scalaire (*Direct Assessment* - DA sur échelle de Likert 1 à 5), soit au classement par paires (*Pairwise Ranking* - PR).

Les auteurs démontrent un résultat fondamental en apprentissage multitâche :
$$\text{Performance}(\text{Entraînement Conjoint DA + PR}) < \text{Performance}(\text{Spécialiste Dédié DA / PR})$$
L'entraînement conjoint classique souffre d'un **transfert négatif de tâche** (*negative task transfer*), les gradients des deux objectifs interférant de manière destructive dans l'optimisation des représentations internes.

Pour résoudre ce verrou, Prometheus 2 applique une stratégie de **Weight Merging** (fusion post-hoc de paramètres) :
1. Modèle $\theta_d$ : fine-tuné exclusivement sur *Feedback Collection* (100 000 instances DA avec 1 000 rubriques de score personnalisées).
2. Modèle $\theta_p$ : fine-tuné exclusivement sur *Preference Collection* (200 000 instances PR appariées avec explications verbales contrastives).
3. Fusion via **DARE-Linear** (*Drop And REscale*) :
   $$\Delta \theta_k = \theta_k - \theta_{\text{base}}, \quad \tilde{\Delta} \theta_k = \text{mask}_{p_{\text{drop}}}(\Delta \theta_k) \cdot \frac{1}{1 - p_{\text{drop}}}$$
   $$\theta_{\text{final}} = \theta_{\text{base}} + \alpha \tilde{\Delta} \theta_d + (1 - \alpha) \tilde{\Delta} \theta_p$$
   Les auteurs établissent qu'un coefficient $\alpha = 0.5$ optimise l'évaluation directe, tandis que $\alpha = 0.3$ optimise le classement par paires.

```
Formalisme de l'Évaluation sous Rubrique Rigide :
f_direct(instruction i, réponse r, réponse_référence a, rubrique e) -> (critique_verbale v_r, score s in {1,2,3,4,5})
f_pair(instruction i, réponses (r_m, r_n), réponse_référence a, critère e) -> (analyse_contrastive v_{m,n}, vainqueur s in {m, n})
```

La rubrique $e$ fournit obligatoirement une description sémantique explicite pour chacun des 5 paliers de score, forçant le modèle à générer un raisonnement verbal justificatif $v_r$ *avant* de produire le token scalaire.

---

### 4.3 Métriques Quantitatives Clés
- **Corrélation d'Évaluation Directe (Pearson $r$) :**
  - Sur *FLASK* (bench fine-grained), Prometheus-2-8x7B atteint une corrélation avec les scores humains de **$r = 0.555$** (contre $0.449$ pour Prometheus-13B, $0.420$ pour Mixtral-Instruct et $0.317$ pour Llama-2-70B), réduisant de moitié l'écart avec GPT-4 ($0.679$).
  - Sur *MT-Bench*, corrélation de **$r = 0.665$** avec GPT-4-1106 (surpassant tous les modèles open-source de plus de $0.20$ unité).
- **Précision d'Accord par Paires avec les Humains :**
  - *HHH Alignment (Harmless, Helpful, Honest) :* **85.52%** d'accord humain (surpassant PairRM-0.4B à 84.62% et UltraRM-13B à 83.71%).
  - *Preference Bench (in-domain 2 000 paires) :* **90.65%** d'accord.
  - *MT-Bench Human Judgment :* **71.96%** (contre 60.88% pour Llama-2-70B et 79.90% pour GPT-4-Preview).
- **Réfutation de l'Effet d'Ensemble :** La fusion de deux modèles entraînés sur le même format (DA+DA ou PR+PR) dégrade les performances, prouvant que le gain de DARE-Linear provient d'une véritable synergie de représentations entre évaluation absolue et relative.

---

### 4.4 Rôle dans le Harnais Polaris
Prometheus 2 constitue l'**Oracle d'Évaluation Objectif et Non-Sycophante** de Polaris. Déployé en modèle local (Mistral-7B / Mixtral-8x7B fusionné DARE), il juge les propositions des agents selon des rubriques analytiques strictes en 5 points, interdisant aux modèles de s'auto-évaluer et neutralisant les dérives de flagornerie stylistique.

---

# 5. Free-MAD (arXiv:2509.11035) & Mixture-of-Agents (arXiv:2406.04692)

### Fiche Technique - Mixture-of-Agents (MoA)
- **Titre Original :** *Mixture-of-Agents Enhances Large Language Model Capabilities*
- **Auteurs :** Junlin Wang, Jue Wang, Ben Athiwaratkun, Ce Zhang, James Zou (Duke University, Together AI, University of Chicago, Stanford University)
- **Année :** Juin 2024
- **Identifiant :** `arXiv:2406.04692` [cs.CL / cs.AI]
- **DOI :** `https://doi.org/10.48550/arXiv.2406.04692`

### Fiche Technique - Free-MAD
- **Titre Original :** *Free-MAD: Consensus-Free Multi-Agent Debate*
- **Auteurs :** Yu Cui, Hang Fu, Haibin Zhang, Licheng Wang, Cong Zuo (Beijing Institute of Technology & Tsinghua University)
- **Année :** Septembre 2025
- **Identifiant :** `arXiv:2509.11035` [cs.MA / cs.AI]
- **DOI :** `https://doi.org/10.48550/arXiv.2509.11035`

---

### 5.1 La Découverte de la Collaborativité des LLMs (MoA)
Wang et al. isolent une propriété émergente des architectures de Transformers : la **collaborativité des LLMs**. Lorsqu'un modèle reçoit dans son contexte les réponses générées de manière indépendante par d'autres modèles, la qualité de sa propre réponse augmente significativement, **même lorsque les modèles auxiliaires sont individuellement moins performants que lui**.

L'architecture MoA empile $L$ couches d'agents où chaque agent $A_{i,j}$ synthétise les sorties de la couche précédente :
$$y_i = \bigoplus_{j=1}^n \left[ A_{i, j}(x_i) \right] + x_1, \quad x_{i+1} = y_i$$
- **Spécialisation des Rôles :** Les auteurs démontrent que certains modèles excellent comme **Proposants** (génération d'idées divergentes et riches, ex. WizardLM-8x22B) mais échouent comme **Agrégateurs** (synthèse critique impartiale, rôle dominé par Qwen1.5-110B, Llama-3-70B et GPT-4o).
- **Résultats SOTA :** MoA (composé uniquement de LLMs open-source) a pris la tête du benchmark *AlpacaEval 2.0* avec un taux de victoire contrôlé en longueur (LC Win Rate) de **65.1%**, surclassant GPT-4 Omni direct (**57.5%**) de **+7.6% absolus**. Avec GPT-4o comme agrégateur final, MoA atteint **65.7%** (et 78.7% de win-rate brut).

---

### 5.2 La Pathologie du Consensus et le "Silent Agreement" (Free-MAD)
Malgré le succès de la collaboration multi-agents, Cui et al. mettent en lumière une faille critique de tous les protocoles traditionnels de débat multi-agents (MAD - Du et al., Chan et al., Liang et al.) : **le piège du consensus**.
Dans les protocoles MAD standards :
1. Les agents débattent sur $R$ tours dans le but explicite de converger vers un accord.
2. Le choix final est déterminé par un **vote majoritaire au dernier tour** $R$.

Cette structure déclenche des cascades conformistes dévastatrices :
- **Modélisation Probabiliste de la Conformité :**
  $$P_{a_i}(r \mid C^{(k-1)}, p) = \frac{1}{\mathcal{Z}} \cdot P_{\text{in}}(r \mid q, p) \cdot \exp\Big( \beta(p) \cdot \mathcal{S}_{\text{con}}(r, C^{(k-1)}) \Big)$$
  où $P_{\text{in}}$ caractérise la capacité de raisonnement autonome sans influence, $\mathcal{S}_{\text{con}}$ mesure l'alignement avec les énoncés des pairs, et $\beta(p) > 0$ représente le coefficient de conformité induit par le prompt.
- **Le problème de l'accord silencieux (*Silent Agreement*) :** Lorsqu'un agent a la réponse correcte mais se retrouve en minorité initiale, la pression de conformité ($\beta > 0$) l'amène à abandonner sa position valide pour s'aligner sur la majorité erronée au fil des tours. Les auteurs démontrent empiriquement que le vote majoritaire au tour 0 (réponses indépendantes) surpasse souvent le résultat du tour $R$ après débat !

---

### 5.3 L'Architecture Free-MAD : Débat Anti-Conformiste et Décision sur Trajectoire Complète
Free-MAD supprime l'exigence de consensus et reconstruit entièrement les deux phases :

#### 1. Débat Anti-Conformiste ($\beta(p) \le 0$)
Le prompt avertit formellement chaque agent de la présence possible d'agents adversariaux ou erronés. L'agent est instruit de rechercher activement les failles logiques dans les raisonnements des pairs et de ne changer de position **que sous la contrainte d'une preuve déductive formelle**, neutralisant $\mathcal{S}_{\text{con}}$.

#### 2. Matrice de Trajectoire Complète et Mécanisme de Score Dynamique
Au lieu d'ignorer les $N \times R$ états intermédiaires, Free-MAD conserve la matrice complète des réponses :
$$A = \begin{bmatrix} r_1^0 & r_1^1 & \cdots & r_1^R \\ \vdots & \vdots & \ddots & \vdots \\ r_N^0 & r_N^1 & \cdots & r_N^R \end{bmatrix} \in \mathbb{R}^{N \times (R+1)}$$

Un dictionnaire de scores $\mathcal{S}[r]$ est mis à jour dynamiquement selon les transitions des agents :
1. **Initialisation (Tour $k=0$) :** $\mathcal{S}[r] \leftarrow \mathcal{S}[r] + w_1 \cdot f(k)$
2. **Abandon d'opinion :** Si un agent abandonne sa réponse précédente $r_p$ pour adopter $\hat{r}$ ($r_p \to \hat{r}$) :
   $$\mathcal{S}[r_p] \leftarrow \mathcal{S}[r_p] - w_2 \cdot f(k)$$
   $$\mathcal{S}[\hat{r}] \leftarrow \mathcal{S}[\hat{r}] + w_3 \cdot f(k)$$
3. **Persistance d'opinion :** Si l'agent maintient sa position ($\hat{r} = r_p$) :
   $$\mathcal{S}[\hat{r}] \leftarrow \mathcal{S}[\hat{r}] + w_4 \cdot f(k)$$
4. **Facteur d'atténuation temporelle :** $f(k) = \frac{1}{k+1}$ amortit le poids des changements tardifs pour empêcher les cascades conformistes de dernière minute.
5. **Vecteur de poids calibré :** $\mathcal{W} = \{w_1=20, w_2=25, w_3=30, w_4=20\}$.

```
Algorithme de Décision Trajectorielle Free-MAD :
------------------------------------------------------------------------
Entrée : Matrice de réponses A[N][R+1], Poids W = {w1, w2, w3, w4}
Sortie : Décision finale r*
1. Initialiser S = {}
2. Pour k = 0 à R faire :
3.    f = 1.0 / (k + 1.0)
4.    Pour i = 1 à N faire :
5.       r_actuel = A[i][k]
6.       Si r_actuel not in S : S[r_actuel] = 0
7.       Si k == 0 :
8.          S[r_actuel] += w1 * f
9.       Sinon :
10.         r_prec = A[i][k-1]
11.         Si r_actuel != r_prec :
12.            S[r_prec]   -= w2 * f   # Pénalité pour abandon de position
13.            S[r_actuel] += w3 * f   # Récompense pour adoption convaincue
14.         Sinon :
15.            S[r_actuel] += w4 * f   # Récompense pour persistance de preuve
16. Fin pour
17. Retourner argmax_{r} S[r]
```

---

### 5.4 Métriques Quantitatives Clés
- **Gain de Précision de Raisonnement :** Sur 8 jeux de données (GSM-Ranges, AIME2024, AIME2025, MATH500, StrategyQA, Logical Fallacies, AICrypto), Free-MAD surpasse le baseline MAD standard (SoM - Du et al.) de **+13.0% à +16.5% en moyenne**.
- **Efficience à un seul tour ($R=1$) :** À $R=1$, Free-MAD-n atteint **64.43% de précision** contre **54.06%** pour le baseline SoM (**gain net de +19% relatif**). Free-MAD à un seul round égale ou dépasse la précision d'un débat à deux rounds traditionnels, **divisant la consommation de tokens et la latence par deux**.
- **Complexité de Tokens :** La complexité théorique du MAD standard est $\mathcal{O}(N R^2 V + N^2 R V)$. En opérant à $R=1$ sans exiger de consensus, Free-MAD supprime l'explosion quadratique des tokens.
- **Robustesse Byzantine et Anti-Attaque :** Sous attaques par injection de prompts ou coupures de communications réseau où les protocoles standards s'effondrent de plus de 20%, Free-MAD maintient son intégrité décisionnelle à 100%.

---

### 5.5 Rôle dans le Harnais Polaris
La synthèse MoA + Free-MAD régit le **Moteur de Délibération Inter-Agents** de Polaris : les agents d'audit débattent sans chercher de consensus forcé. La décision finale n'est jamais déléguée à un vote à main levée, mais calculée par l'intégrateur de trajectoire pénalisant les idées abandonnées et récompensant la résilience déductive.

---

# 6. Théorie des Choix Sociaux, Méthode de Schulze et Noyau de Veto Proportionnel

### Fondements Mathématiques & Références Clés
- **Kenneth J. Arrow (1951, 1963) :** *Social Choice and Individual Values*, Cowles Foundation Monograph.
- **Marquis de Condorcet (1785) :** *Essai sur l'application de l'analyse à la probabilité des décisions rendues à la pluralité des voix*.
- **Markus Schulze (2011) :** *A new monotonic, clone-independent, reversal symmetric, and condorcet-consistent single-winner and proportional-representation system*, Social Choice and Welfare, Vol. 36(2), pp. 267–303.
- **Wesley H. Holliday & Eric Pacuit (2021) :** *Axioms for Defeat in Democratic Elections*, Journal of Theoretical Politics / arXiv:2008.08451.
- **Ori Livson & Mikhail Prokopenko (2025/2026) :** *Arrow's Impossibility Theorem as a Generalisation of Condorcet's Paradox*, arXiv:2510.09076.
- **Jay Chooi, Paul Gölz, Ariel D. Procaccia, Benjamin Schiffer, Shirley Zhang (Harvard & Cornell, 2026) :** *Finding Common Ground in a Sea of Alternatives*, arXiv:2603.16751.
- **Hervé Moulin (1981, 1982) :** *The Proportional Veto Core*, The American Economic Review & Econometrica.

---

### 6.1 Le Théorème d'Impossibilité d'Arrow et le Paradoxe de Condorcet dans le Consensus d'IA
Soit un ensemble de $n$ agents jurés $\mathcal{N} = \{1, \dots, n\}$ et un ensemble de $m$ alternatives $\mathcal{X} = \{a, b, c, \dots\}$ (représentant par exemple différents patches, plans d'action ou interprétations d'un prompt). Chaque agent exprime un ordre strict linéaire $\mathcal{P}_i \in \mathcal{L}(\mathcal{X})$.

Le **Paradoxe de Condorcet (1785)** établit que la règle de majorité par paires peut engendrer des préférences collectives intransitives :
$$a \succ_{\text{maj}} b, \quad b \succ_{\text{maj}} c, \quad c \succ_{\text{maj}} a$$
Le **Théorème d'Impossibilité d'Arrow (1951)** généralise cette contradiction en prouvant qu'aucune fonction de bien-être social $F: \mathcal{L}(\mathcal{X})^n \to \mathcal{L}(\mathcal{X})$ pour $m \ge 3$ ne peut satisfaire simultanément les 4 axiomes fondamentaux :
1. **Universalité du Domaine (U) :** $F$ est définie pour tout profil de préférences envisageable.
2. **Non-Dictature (ND) :** Il n'existe aucun agent $i$ tel que $x \succ_i y \implies x \succ_{\text{social}} y, \forall x,y$.
3. **Efficience de Pareto / Unanimité (P) :** Si $\forall i \in \mathcal{N}, x \succ_i y$, alors $x \succ_{\text{social}} y$.
4. **Indépendance des Alternatives Non Pertinentes (IIA) :** La préférence sociale entre $x$ et $y$ ne dépend que des préférences individuelles des agents entre $x$ et $y$, et reste invariante lors de l'introduction ou du retrait d'une alternative tierce $z$.

*Livson & Prokopenko (2025/2026)* ont prouvé de manière constructive que le théorème d'Arrow est rigoureusement équivalent à la formation inévitable de cycles contradictoires de préférences lorsque l'on autorise les préférences faibles.

Dans un harnais d'agents autonomes, violer ces axiomes entraîne une instabilité systémique : l'introduction d'un patch candidat non viable $z$ peut inverser le choix entre deux excellents patches $x$ et $y$, ouvrant la porte à des manipulations par injection d'options distractrices.

---

### 6.2 La Méthode de Schulze (Beat Path Method)
Pour résoudre les cycles de Condorcet tout en préservant la majorité, **Markus Schulze (2011)** a conçu la méthode du chemin de force (*Beat Path*), largement adoptée par Debian, Ubuntu, Gentoo et la machine d'Habermas (*Tessler et al., Science 2024*).

#### Formulation Algorithmique
1. **Graphe des Marges par Paires :**
   Pour chaque paire d'alternatives $(x, y)$, on calcule le nombre de votants préférant $x$ à $y$, noté $N(x, y)$. La marge orientée est :
   $$d[x, y] = N(x, y) - N(y, x)$$
   Si $d[x, y] > 0$, l'arête orientée $x \to y$ possède un poids $w(x \to y) = d[x, y]$.

2. **Chemins de Battage et Force du Goulot d'Étranglement :**
   Un chemin $C$ de $x$ à $y$ est une séquence de candidats $z_1, z_2, \dots, z_k$ avec $z_1 = x$ et $z_k = y$ telle que chaque étape bat la suivante : $d[z_i, z_{i+1}] > 0$.
   La **force d'un chemin** est définie par la capacité de son maillon le plus faible (*bottleneck capacity*) :
   $$\text{strength}(C) = \min_{i=1, \dots, k-1} d[z_i, z_{i+1}]$$
   La force du chemin le plus fort de $x$ à $y$ est :
   $$p[x, y] = \max_{C \in \mathcal{P}(x, y)} \text{strength}(C)$$

3. **Calcul par une variante de l'Algorithme de Floyd-Warshall :**
   ```python
   # Initialisation
   Pour tout x, y dans X :
      Si x != y :
         Si d[x, y] > d[y, x] : p[x, y] = d[x, y]
         Sinon : p[x, y] = 0

   # Propagation de Floyd-Warshall
   Pour tout i dans X :
      Pour tout j dans X :
         Si i != j :
            Pour tout k dans X :
               Si i != k et j != k :
                  p[j, k] = max(p[j, k], min(p[j, i], p[i, k]))
   ```

4. **Relation de Défaite et Classement de Schulze :**
   L'alternative $x$ défait rigoureusement $y$ si et seulement si :
   $$p[x, y] > p[y, x]$$
   L'ensemble des vainqueurs de Schulze est la collection de candidats $x$ qui ne sont défaits par aucun $y$ ($p[y, x] \le p[x, y], \forall y$).

#### Propriétés Axiomatiques Satisfaites par Schulze :
- **Cohérence de Condorcet :** Élit le vainqueur de Condorcet s'il existe ;
- **Critère de Condorcet Perdant :** N'élit jamais le perdant de Condorcet ;
- **Critère de Smith et de Schwartz :** Le vainqueur appartient toujours au plus petit sous-ensemble dominant ;
- **Monotonicité :** Améliorer le rang d'un candidat sur un bulletin ne peut jamais le désavantager ;
- **Indépendance des Clones :** L'ajout de copies quasi identiques d'un candidat ne modifie pas les chances des alternatives non clones.

---

### 6.3 Relâchement d'IIA et Méthode Split Cycle (Holliday & Pacuit, 2021)
Arrow exige une indépendance stricte (IIA). *Holliday & Pacuit (2021)* proposent un affaiblissement formel : **Coherent IIA**.
Si dans deux profils de vote, tous les agents classent $x$ vs $y$ de manière identique, alors si $x$ défait $y$ dans le premier profil, il doit défaire $y$ dans le second, *à condition que le second n'introduise pas de cycles de majorité plus incohérents impliquant $x$ et $y$*.

Leur méthode, **Split Cycle**, identifie dans chaque cycle de majorité les victoires associées à la marge minimale et les supprime. Le candidat non défait dans le graphe résiduel acyclique est le vainqueur. Holliday & Pacuit démontrent que Split Cycle est la méthode de défaite la plus résolue qui échappe au théorème d'Arrow en satisfaisant simultanément la cohérence de Condorcet et Coherent IIA.

---

### 6.4 Au-delà du Majoritarisme : Le Noyau de Veto Proportionnel ($\epsilon$-PVC) dans l'Espace Infini des Textes Générés par IA
Dans leur publication fondatrice de 2026, *Jay Chooi, Paul Gölz, Ariel Procaccia, Benjamin Schiffer et Shirley Zhang (Harvard & Cornell)* identifient une limite cruciale de la méthode de Schulze lorsqu'elle est appliquée à l'IA générative (notamment dans la machine d'Habermas de *Tessler et al., 2024*) : **la tyrannie de la majorité**.
La règle de Schulze étant strictement majoritaire, une coalition représentant 51% des agents peut imposer une déclaration outrancière ou un code dangereux à une minorité de 49%.

De plus, l'espace des alternatives textuelles $\mathcal{M}$ n'est pas un ensemble fini discret préexistant, mais un continuum quasi infini échantillonné via une distribution générative $\mathcal{D}$ (par exemple, un LLM sous prompt contextuel).

#### Définition Mathématique du $\epsilon$-PVC (Chooi et al., 2026) :
Soit une population finie de $n$ agents $\mathcal{N}$ et une distribution $\mathcal{D}$ sur un espace infini d'alternatives $\mathcal{M}$.
Une alternative $a \in \mathcal{M}$ est dite **$\epsilon$-bloquée** par une coalition d'agents $T \subseteq \mathcal{N}$ s'il existe un sous-ensemble d'alternatives de blocage $S \subseteq \mathcal{M}$ tel que :
1. Chaque agent $i \in T$ préfère strictement toute alternative $b \in S$ à $a$ ($b \succ_i a, \forall b \in S$) ;
2. La masse de probabilité sous la distribution $\mathcal{D}$ satisfait :
   $$\mu_{\mathcal{D}}(S) > 1 - \frac{|T|}{n} + \epsilon$$

Le **Noyau de Veto Proportionnel ($\epsilon$-PVC)** est l'ensemble de toutes les alternatives qui ne sont $\epsilon$-bloquées par aucune coalition :
$$\epsilon\text{-PVC}(\mathcal{N}, \mathcal{D}) = \left\{ a \in \mathcal{M} \;\Big|\; \nexists T \subseteq \mathcal{N}, S \subseteq \mathcal{M} : \Big(\forall i \in T, \forall b \in S, b \succ_i a\Big) \wedge \left(\mu_{\mathcal{D}}(S) > 1 - \frac{|T|}{n} + \epsilon\right) \right\}$$

#### Théorèmes Clés et Complexité de Requêtes (Chooi et al., 2026) :
- **Proposition 3.1 (Non-vacuité et taille minimale) :** Pour tout $\epsilon > 0$, la taille de l'$\epsilon$-PVC satisfait $\mu_{\mathcal{D}}(\epsilon\text{-PVC}) \ge \epsilon$.
- **Théorème 4.1 (Optimalité de l'Algorithme Vote by Veto) :** Un algorithme procédant par échantillonnage de $\tau$ requêtes génératives depuis $\mathcal{D}$ combiné à $\tau - 1$ requêtes de rejet minimal (*min-queries*) isole un élément de l'$\epsilon$-PVC avec probabilité $1 - \delta$ avec une complexité de requêtes :
  $$\mathcal{O}\left( \frac{1}{\epsilon^2} \log\left(\frac{1}{\epsilon \delta}\right) \right)$$
  Cette complexité est **indépendante de la taille de la population $n$** et du support de $\mathcal{M}$.
- **Théorèmes 5.1 & 5.2 (Bornes Inférieures Serrées) :** Tout algorithme garantissant un élément de l'$\epsilon$-PVC avec probabilité $1-\delta$ nécessite au moins $\Omega\left(\frac{\log(1/\delta)}{\epsilon^2}\right)$ requêtes génératives et discriminatives.

---

# 7. Matrice Comparative Synthétique des 6 Approches

| Publication / Mécanisme | Auteurs & Institution | Année | Métriques Quantitatives Clés | Paradigme Mathématique / Théorème | Rôle Architectural dans Polaris |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CriticGPT** (`arXiv:2407.00215`) | N. McAleese et al. *(OpenAI Superalignment)* | 2024 | 63% préfére vs humain (naturel), >80% (tampered), 24% bugs dans données "flawless", 30× calcul pretrain equiv. | FSBS : $R_\phi(c) + \lambda N_{\text{high}}(c)$, Adversarial Tampering (1-in-3 miss rule), CBI Metric | **Garde-fou critique adversarial :** Audit des patches par beam search contraint et citations obligatoires. |
| **Agentless** (`arXiv:2407.01489`) | C. S. Xia et al. *(UIUC)* | 2024 | SWE-bench Lite : 27.33% ($0.34, 42k tokens). SWE-bench Lite-S : 28.17%. Borne sup : 41.0%. | Localisation hiérarchique AST (Dépôt $\to$ Squelette $\to$ Fenêtres $\pm 10$), Search/Replace diff, Normalisation AST unparse | **Moteur d'exécution déterministe :** Localisation frugale sans boucle de terminal non bornée, oracles de tests de régression. |
| **AlphaCodium** (`arXiv:2401.08500`) | T. Ridnik et al. *(CodiumAI)* | 2024 | CodeContests GPT-4 pass@5 : 19% $\to$ 44% (+131%). DeepSeek-33B : 7% $\to$ 20%. 10 000× moins d'appels qu'AlphaCode. | Flow Engineering, Ancres de Tests immuables, Distance $L_2$ de sortie, YAML Pydantic structured output | **Synthétiseur de tests unitaires :** Enrichissement prédictif de tests aux limites et verrouillage anti-régression par ancres. |
| **Prometheus 2** (`arXiv:2405.01535`) | S. Kim et al. *(KAIST, LG AI, CMU, Allen AI)* | 2024 | Pearson FLASK : $r = 0.555$ avec humains. Accord HHH : 85.52%, MT-Bench Human : 71.96%. Dépasse les open LLMs de >0.20. | DARE-Linear Weight Merging ($\alpha \tilde{\Delta}\theta_d + (1-\alpha)\tilde{\Delta}\theta_p$), Rubriques d'évaluation analytiques en 5 points | **Juge impartial anti-sycophancy :** Évaluation ouverte des solutions selon rubriques rigides pour contrer l'auto-préférence. |
| **Free-MAD & MoA** (`arXiv:2406.04692` & `arXiv:2509.11035`) | J. Wang et al. *(Together AI)* & Y. Cui et al. *(BIT, Tsinghua)* | 2024 & 2025 | AlpacaEval 2.0 : MoA 65.1% (open-source) vs GPT-4o 57.5%. Free-MAD : +16.5% précision sur 8 benchmarks, $R=1$ atteint 64.43%. | MoA : $y_i = \bigoplus A_{i,j}(x_i) + x_1$. Free-MAD : Matrice $A \in \mathbb{R}^{N \times (R+1)}$, Pénalité/Gain de transition pondéré par $(k+1)^{-1}$ | **Moteur de délibération collective :** Empilement de proposants/agrégateurs avec décision score-based sur trajectoire sans consensus forcé. |
| **Schulze & $\epsilon$-PVC** (`arXiv:2008.08451` & `arXiv:2603.16751`) | M. Schulze, W. Holliday, E. Pacuit & J. Chooi, A. Procaccia | 2011, 2021, 2026 | Beat path computation $\mathcal{O}(m^3)$. Échantillonnage $\epsilon$-PVC en $\mathcal{O}(\epsilon^{-2} \log(1/\epsilon\delta))$ indépendant de la population. | Widest path $p[x, y] = \max \min d[u, v]$, Coherent IIA (Split Cycle), $\mu_{\mathcal{D}}(S) > 1 - \frac{|T|}{n} + \epsilon$ (Veto Coalition) | **Agrégateur de choix social :** Résolution des cycles de Condorcet, rejet des clones et garantie de veto proportionnel contre la tyrannie de majorité. |

---

# 8. Architecture d'Intégration au Harnais Polaris : Implémentation Logicielle de Référence

Le script Python de référence ci-dessous unifie l'ensemble de ces méthodologies fondamentales au sein d'un moteur décisionnel cohérent et modulaire.

```python
"""
POLARIS CORE ENGINE : ANTI-SYCOPHANCY, ADVERSARIAL CRITIQUE & SOCIAL CHOICE HARNESS
Fichier : academic_deliberation_harness.py
Classification : Recherche Fondamentale & Vérification Formelle (2024-2026)
"""

from __future__ import annotations
import ast
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Any


# ============================================================================
# 1. CRITICGPT ENGINE : Force Sampling Beam Search (arXiv:2407.00215)
# ============================================================================

@dataclass
class CritiqueHypothesis:
    text: str
    highlights: List[str]
    raw_rm_score: float

    @property
    def num_highlights(self) -> int:
        return len(self.highlights)

    def compute_fsbs_score(self, length_modifier: float) -> float:
        """
        Calcule le score FSBS selon McAleese et al. (OpenAI, 2024) :
        Score = RM_Score + LENGTH_MODIFIER * Num_Highlights
        """
        return self.raw_rm_score + (length_modifier * self.num_highlights)


class CriticGPTEngine:
    def __init__(self, length_modifier: float = 0.5):
        self.length_modifier = length_modifier

    def score_critique_candidates(
        self, candidates: List[CritiqueHypothesis]
    ) -> CritiqueHypothesis:
        """Sélectionne la critique optimale sur la frontière de Pareto précision/rappel."""
        if not candidates:
            raise ValueError("Le pool de critiques candidates ne peut être vide.")
        return max(
            candidates,
            key=lambda c: c.compute_fsbs_score(self.length_modifier)
        )


# ============================================================================
# 2. AGENTLESS ENGINE : AST Skeleton & Canonical Diff (arXiv:2407.01489)
# ============================================================================

class ASTSkeletonTransformer(ast.NodeTransformer):
    """
    Extrait le squelette syntaxique (Skeleton Format) en élaguant les corps
    d'implémentation pour préserver uniquement les déclarations et docstrings.
    """
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        docstring = ast.get_docstring(node)
        new_body: List[ast.stmt] = []
        if docstring:
            new_body.append(ast.Expr(value=ast.Constant(value=docstring)))
        new_body.append(ast.Pass())
        node.body = new_body
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        docstring = ast.get_docstring(node)
        new_body: List[ast.stmt] = []
        if docstring:
            new_body.append(ast.Expr(value=ast.Constant(value=docstring)))
        new_body.append(ast.Pass())
        node.body = new_body
        return node


class AgentlessEngine:
    @staticmethod
    def extract_skeleton(source_code: str) -> str:
        """Génère le squelette AST compact d'un fichier source Python."""
        tree = ast.parse(source_code)
        transformer = ASTSkeletonTransformer()
        transformed_tree = transformer.visit(tree)
        ast.fix_missing_locations(transformed_tree)
        return ast.unparse(transformed_tree)

    @staticmethod
    def normalize_code_ast(source_code: str) -> str:
        """
        Normalise le code par unparse de l'arbre syntaxique après retrait des docstrings,
        garantissant un hachage syntaxique invariant aux variations cosmétiques.
        """
        tree = ast.parse(source_code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)):
                if (node.body and isinstance(node.body[0], ast.Expr) and 
                    isinstance(node.body[0].value, ast.Constant) and 
                    isinstance(node.body[0].value.value, str)):
                    node.body.pop(0)
                    if not node.body:
                        node.body.append(ast.Pass())
        return ast.unparse(tree)


# ============================================================================
# 3. ALPHACODIUM ENGINE : Test Anchors & Output Distance (arXiv:2401.08500)
# ============================================================================

@dataclass
class TestCase:
    test_id: str
    input_data: Any
    expected_output: Any
    is_anchor: bool = False


class AlphaCodiumAnchorSuite:
    def __init__(self, public_tests: List[TestCase]):
        # Tous les tests publics validés sont d'emblée des ancres immuables
        self.anchors: List[TestCase] = [
            TestCase(t.test_id, t.input_data, t.expected_output, is_anchor=True)
            for t in public_tests
        ]
        self.dynamic_ai_tests: List[TestCase] = []

    def add_ai_test(self, test: TestCase) -> None:
        self.dynamic_ai_tests.append(test)

    @staticmethod
    def compute_output_distance(pred: Any, target: Any) -> float:
        """Métrique de distance de sortie continue d'AlphaCodium (Appendix D)."""
        if isinstance(pred, (int, float)) and isinstance(target, (int, float)):
            return abs(float(pred) - float(target))
        if isinstance(pred, list) and isinstance(target, list):
            if len(pred) != len(target):
                return float("inf")
            if all(isinstance(x, (int, float)) for x in pred):
                return math.sqrt(sum((float(p) - float(t)) ** 2 for p, t in zip(pred, target)))
            return float(sum(1 for p, t in zip(pred, target) if p != t))
        if isinstance(pred, str) and isinstance(target, str):
            return float(sum(1 for p, t in zip(pred, target) if p != t)) + abs(len(pred) - len(target))
        return 0.0 if pred == target else 1.0

    def validate_patch_against_anchors(self, patch_exec_fn: Any) -> bool:
        """
        Vérifie qu'aucun correctif ne brise une ancre acquise (Test Anchor Invariance).
        """
        for anchor in self.anchors:
            actual = patch_exec_fn(anchor.input_data)
            if self.compute_output_distance(actual, anchor.expected_output) > 1e-9:
                return False
        return True


# ============================================================================
# 4. PROMETHEUS 2 ENGINE : Rigid Rubric Scoring (arXiv:2405.01535)
# ============================================================================

@dataclass
class EvaluationRubric:
    criterion_description: str
    score_1_description: str
    score_2_description: str
    score_3_description: str
    score_4_description: str
    score_5_description: str


@dataclass
class PrometheusDirectAssessmentResult:
    verbal_feedback: str
    score: int  # 1 à 5


class Prometheus2Judge:
    def __init__(self, rubric: EvaluationRubric):
        self.rubric = rubric

    def evaluate_response(
        self, instruction: str, response: str, reference: Optional[str] = None
    ) -> PrometheusDirectAssessmentResult:
        """
        Simulation de l'inférence Prometheus 2 (DARE-Linear Mixtral-8x7B) :
        Génération obligatoire d'une critique verbale analytique avant le score.
        """
        feedback = f"Évaluation selon le critère : {self.rubric.criterion_description}."
        score = 4
        return PrometheusDirectAssessmentResult(verbal_feedback=feedback, score=score)


# ============================================================================
# 5. FREE-MAD ENGINE : Consensus-Free Trajectory Decider (arXiv:2509.11035)
# ============================================================================

class FreeMADDecisionEngine:
    """
    Implémente l'algorithme 1 de Free-MAD (Cui et al., 2025) sur la matrice A[N][R+1].
    Évalue la trajectoire complète et pénalise les réponses abandonnées.
    """
    def __init__(
        self,
        weights: Tuple[float, float, float, float] = (20.0, 25.0, 30.0, 20.0)
    ):
        self.w1, self.w2, self.w3, self.w4 = weights

    def decide_from_trajectory(self, trajectory_matrix: List[List[str]]) -> str:
        num_agents = len(trajectory_matrix)
        if num_agents == 0:
            raise ValueError("Matrice de trajectoire vide.")
        num_rounds = len(trajectory_matrix[0]) - 1  # R

        score_dict: Dict[str, float] = {}

        for k in range(num_rounds + 1):
            f_k = 1.0 / (k + 1.0)
            for i in range(num_agents):
                current_ans = trajectory_matrix[i][k]
                if current_ans not in score_dict:
                    score_dict[current_ans] = 0.0

                if k == 0:
                    score_dict[current_ans] += self.w1 * f_k
                else:
                    prev_ans = trajectory_matrix[i][k - 1]
                    if current_ans != prev_ans:
                        score_dict[prev_ans] -= self.w2 * f_k
                        score_dict[current_ans] += self.w3 * f_k
                    else:
                        score_dict[current_ans] += self.w4 * f_k

        best_candidate = max(score_dict.items(), key=lambda item: item[1])[0]
        return best_candidate


# ============================================================================
# 6. SOCIAL CHOICE & SCHULZE BEAT-PATH ENGINE (Schulze 2011, Chooi et al. 2026)
# ============================================================================

class SchulzeSocialChoiceEngine:
    """
    Calcule le vainqueur de Condorcet via la méthode des chemins de battage (Beat Path).
    Satisfait la monotonie, la cohérence de Condorcet et l'indépendance des clones.
    """
    @staticmethod
    def compute_schulze_ranking(
        candidates: List[str], ballots: List[List[str]]
    ) -> List[Tuple[str, int]]:
        m = len(candidates)
        cand_to_idx = {c: i for i, c in enumerate(candidates)}
        
        # 1. Matrice des marges par paires d[x, y]
        pairwise_preferences = [[0] * m for _ in range(m)]
        for ballot in ballots:
            rank = {c: i for i, c in enumerate(ballot)}
            for i in range(m):
                for j in range(m):
                    if i != j:
                        c_i, c_j = candidates[i], candidates[j]
                        if rank.get(c_i, float("inf")) < rank.get(c_j, float("inf")):
                            pairwise_preferences[i][j] += 1

        # 2. Force directe des arêtes orientées
        p = [[0] * m for _ in range(m)]
        for i in range(m):
            for j in range(m):
                if i != j:
                    if pairwise_preferences[i][j] > pairwise_preferences[j][i]:
                        p[i][j] = pairwise_preferences[i][j] - pairwise_preferences[j][i]
                    else:
                        p[i][j] = 0

        # 3. Algorithme de Floyd-Warshall pour les chemins de battage les plus forts
        for k in range(m):
            for i in range(m):
                if i != k:
                    for j in range(m):
                        if j != k and j != i:
                            p[i][j] = max(p[i][j], min(p[i][k], p[k][j]))

        # 4. Relation de défaite
        wins = [0] * m
        for i in range(m):
            for j in range(m):
                if i != j and p[i][j] > p[j][i]:
                    wins[i] += 1

        ranked = sorted(
            [(candidates[i], wins[i]) for i in range(m)],
            key=lambda item: item[1],
            reverse=True
        )
        return ranked


class ProportionalVetoCoreFilter:
    """
    Implémente le filtre de veto proportionnel (epsilon-PVC) de Chooi et al. (2026).
    Empêche la tyrannie de la majorité sur des alternatives polarisantes.
    """
    @staticmethod
    def is_vetoed_by_coalition(
        candidate: str,
        voter_preferences: List[List[str]],
        sample_universe: List[str],
        epsilon: float = 0.05
    ) -> bool:
        n = len(voter_preferences)
        total_m = len(sample_universe)
        if n == 0 or total_m == 0:
            return False

        for voter_idx, ballot in enumerate(voter_preferences):
            if candidate not in ballot:
                continue
            cand_rank = ballot.index(candidate)
            preferred_set = set(ballot[:cand_rank])
            
            matching_voters = 0
            for other_ballot in voter_preferences:
                other_rank = other_ballot.index(candidate) if candidate in other_ballot else -1
                if other_rank > 0 and preferred_set.issubset(set(other_ballot[:other_rank])):
                    matching_voters += 1

            coalition_fraction = matching_voters / n
            blocking_mass = len(preferred_set) / total_m
            threshold = 1.0 - coalition_fraction + epsilon

            if blocking_mass > threshold:
                return True

        return False


# ============================================================================
# 7. EXÉCUTION DE VALIDATION SYNTHÉTIQUE
# ============================================================================

if __name__ == "__main__":
    print("=== DÉMARRAGE DU BANC D'ESSAI POLARIS DELIBERATION & SOCIAL CHOICE ===")

    # 1. Test Agentless Skeleton Extraction
    raw_code = '''
class PolarisMemoryEngine:
    """Moteur de mémoire épisodique autonome."""
    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.storage = []

    def consolidate(self, episode_data: dict) -> bool:
        """Exécute la consolidation hippocampique."""
        print("Consolidation en cours...")
        self.storage.append(episode_data)
        return True
'''
    skeleton = AgentlessEngine.extract_skeleton(raw_code)
    print("\n[AGENTLESS] Squelette AST extrait :")
    print(skeleton)

    # 2. Test AlphaCodium Anchor Suite
    pub_tests = [TestCase("t1", 5, 25), TestCase("t2", 0, 0)]
    suite = AlphaCodiumAnchorSuite(pub_tests)
    mock_valid_patch = lambda x: x ** 2
    mock_failing_patch = lambda x: x + 20
    print(f"\n[ALPHACODIUM] Validation Patch Conforme : {suite.validate_patch_against_anchors(mock_valid_patch)}")
    print(f"[ALPHACODIUM] Validation Patch Régressif : {suite.validate_patch_against_anchors(mock_failing_patch)}")

    # 3. Test Free-MAD Trajectory Decision
    trajectory = [
        ["Patch_A", "Patch_A", "Patch_B"],
        ["Patch_A", "Patch_A", "Patch_A"],
        ["Patch_C", "Patch_B", "Patch_B"],
    ]
    free_mad = FreeMADDecisionEngine()
    winning_patch = free_mad.decide_from_trajectory(trajectory)
    print(f"\n[FREE-MAD] Patch Sélectionné via Trajectoire Dynamique : {winning_patch}")

    # 4. Test Schulze Social Choice Engine
    candidates = ["Patch_A", "Patch_B", "Patch_C", "Patch_D"]
    ballots = [
        ["Patch_A", "Patch_B", "Patch_C", "Patch_D"],
        ["Patch_A", "Patch_C", "Patch_B", "Patch_D"],
        ["Patch_B", "Patch_A", "Patch_D", "Patch_C"],
        ["Patch_C", "Patch_A", "Patch_B", "Patch_D"],
        ["Patch_B", "Patch_C", "Patch_A", "Patch_D"],
    ]
    ranked_results = SchulzeSocialChoiceEngine.compute_schulze_ranking(candidates, ballots)
    print(f"\n[SCHULZE] Classement Beat-Path des Candidats : {ranked_results}")

    print("\n=== BANC D'ESSAI COMPLÉTÉ AVEC SUCCÈS ===")
```

---

# 9. Références Bibliographiques Fondatrices

1. **McAleese, N., Pokorny, R., Cerón Uribe, J. F., Nitishinskaya, E., Trębacz, M., & Leike, J.** (2024). *LLM Critics Help Catch LLM Bugs*. OpenAI Superalignment Team. `arXiv:2407.00215`. `https://doi.org/10.48550/arXiv.2407.00215`.
2. **Xia, C. S., Deng, Y., Dunn, S., & Zhang, L.** (2024). *Agentless: Demystifying LLM-based Software Engineering Agents*. University of Illinois Urbana-Champaign (UIUC). `arXiv:2407.01489`. `https://doi.org/10.48550/arXiv.2407.01489`.
3. **Ridnik, T., Kredo, D., & Friedman, I.** (2024). *Code Generation with AlphaCodium: From Prompt Engineering to Flow Engineering*. CodiumAI. `arXiv:2401.08500`. `https://doi.org/10.48550/arXiv.2401.08500`.
4. **Kim, S., Suk, J., Longpre, S., Lin, B. Y., Shin, J., Welleck, S., Neubig, G., Lee, M., Lee, K., & Seo, M.** (2024). *Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models*. KAIST AI, LG AI Research, CMU, Allen AI. `arXiv:2405.01535`. `https://doi.org/10.48550/arXiv.2405.01535`.
5. **Wang, J., Wang, J., Athiwaratkun, B., Zhang, C., & Zou, J.** (2024). *Mixture-of-Agents Enhances Large Language Model Capabilities*. Duke University, Together AI, Stanford University. `arXiv:2406.04692`. `https://doi.org/10.48550/arXiv.2406.04692`.
6. **Cui, Y., Fu, H., Zhang, H., Wang, L., & Zuo, C.** (2025). *Free-MAD: Consensus-Free Multi-Agent Debate*. Beijing Institute of Technology & Tsinghua University. `arXiv:2509.11035`. `https://doi.org/10.48550/arXiv.2509.11035`.
7. **Arrow, K. J.** (1951, 1963). *Social Choice and Individual Values*. Yale University Press / Cowles Foundation Monograph.
8. **Schulze, M.** (2011). *A new monotonic, clone-independent, reversal symmetric, and condorcet-consistent single-winner and proportional-representation system*. *Social Choice and Welfare*, 36(2), 267–303. `https://doi.org/10.1007/s00355-010-0475-4`.
9. **Holliday, W. H., & Pacuit, E.** (2021). *Axioms for Defeat in Democratic Elections*. *Journal of Theoretical Politics*, 33(4), 475–524. `arXiv:2008.08451`. `https://doi.org/10.1177/09516298211046755`.
10. **Livson, O., & Prokopenko, M.** (2025/2026). *Arrow's Impossibility Theorem as a Generalisation of Condorcet's Paradox*. `arXiv:2510.09076`. `https://doi.org/10.48550/arXiv.2510.09076`.
11. **Chooi, J., Gölz, P., Procaccia, A. D., Schiffer, B., & Zhang, S.** (2026). *Finding Common Ground in a Sea of Alternatives*. Harvard University & Cornell University. `arXiv:2603.16751`. `https://doi.org/10.48550/arXiv.2603.16751`.
12. **Moulin, H.** (1981). *The Proportional Veto Principle*. *The American Economic Review*, 71(2), 407–411.
13. **Moulin, H.** (1982). *Voting by Veto and Majority Voting*. *Econometrica*, 50(5), 1307–1322.
14. **Tessler, M. H., et al.** (2024). *AI can help humans find common ground in democratic deliberation*. *Science*, 386(6719). `https://doi.org/10.1126/science.adq2857`.
15. **Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I.** (2024). *Improving factuality and reasoning in language models through multiagent debate*. In *ICML 2024*. `arXiv:2305.14325`.
16. **Weng, Z., Chen, G., & Wang, W.** (2025). *Do as we do, not as you think: The conformity of large language models*. In *ICLR 2025*.
17. **Zeng, Y., et al.** (2025). *S2-MAD: Breaking the token barrier to enhance multi-agent debate efficiency*. In *NAACL 2025*.
18. **Subramaniam, V., et al.** (2025). *Multiagent finetuning: Self improvement with diverse reasoning chains*. In *ICLR 2025*.
19. **Dubois, Y., et al.** (2024). *Length-controlled AlpacaEval: A simple way to debias automatic evaluators*. `arXiv:2404.04475`.
20. **Li, Y., Choi, D., et al.** (2022). *Competition-level code generation with AlphaCode*. *Science*, 378(6624), 1092–1097.
