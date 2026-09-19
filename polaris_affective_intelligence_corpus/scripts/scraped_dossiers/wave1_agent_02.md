# DOSSIER D'INVESTIGATION : Limites de la Théorie de l'Esprit (ToM), Hallucinations Émotionnelles Multimodales et Modèles d'Appraisal (CPM / OCC)
- Agent ID: wave1_agent_02
- Target Monograph: affective_foundation_models.md
- Key Sources:
  - Zeng et al., arXiv:2609.11154 (Septembre 2026) : *Multi-Faceted Evaluation and Mitigation of Emotion Hallucinations in MLLMs*
  - Xing et al., arXiv:2505.11405 / ICLR 2026 : *EmotionHallucer: Evaluating Emotion Hallucinations in Multimodal Large Language Models*
  - Ullman, Tomer, arXiv:2302.08399 & SCALPEL (arXiv:2406.14737) : *Large Language Models Fail on Trivial Alterations to Theory-of-Mind Tasks*
  - Gandhi et al., NeurIPS 2023 / 2024–2026 : *Understanding Social Reasoning in Language Models with Language Models (BigToM)*
  - Rocca et al. (Google Paradigms of Intelligence Team), arXiv:2607.11363 (Juillet 2026) : *Beyond Sally-Anne: Evaluating Theory of Mind in LLMs using Epistemic Schelling Points (EAST)*
  - Cognitive Science Research Consortium, arXiv:2602.12150 (Février 2026) : *GPT-4o Lacks Core Features of Theory of Mind*
  - Large Reasoning Models Study, arXiv:2602.10625 (Février 2026) : *To Think or Not To Think, That is The Question for Large Reasoning Models in Theory of Mind Tasks*
  - RecToM Consortium, arXiv:2606.11724 (Juin 2026) : *Mind the Perspective: Let's Reason Recursively for Theory of Mind*
  - Wu et al., arXiv:2501.04986 (2025) : *DEL-ToM: Dynamic Epistemic Logic for Process-Supervised Theory of Mind*
  - ThoughtTracing Consortium, arXiv:2502.11881 (2025) : *Hypothesis-Driven Theory-of-Mind Reasoning for Large Language Models*
  - Scherer, Klaus R. (2001, 2009) : *The Component Process Model of Emotion: Appraisal Mechanisms and Physiological Synchronization*
  - Ortony, Clore, & Collins (1988, 2022) : *The Cognitive Structure of Emotions (OCC Model)*
  - Shamay-Tsoory, Aharon-Peretz, & Perry, *Brain* 132(3) (2009) : *Two systems for empathy: a double dissociation between emotional and cognitive empathy*

---

## 1. Métriques Empiriques & Benchmarks

### 1.1 Évaluation Systématique des Hallucinations Émotionnelles Multimodales (Zeng et al., arXiv:2609.11154)
L'étude pionnière de Zeng et al. (septembre 2026) a formalisé le protocole **EHR (Emotion Hallucination Rate)** pour évaluer de manière granulaire les hallucinations affectives à travers six facettes cognitives chez 19 modèles de fondation multimodaux (MLLMs) sur le jeu de données *OV-MERD+* (Open-Vocabulary Multimodal Emotion Recognition Dataset, 532 instances écologiques non contraintes).

Les résultats révèlent une prévalence critique d'hallucinations émotionnelles à travers tous les spectres architecturaux :

| Modèle | Paramètres | Modalités (A / V / T) | Expression (%) | Action (%) | Audio (%) | Instinct (%) | Logique (%) | Conclusion (%) | $\texttt{EHR}_{\text{per}}$ (%) | $\texttt{EHR}_{\text{psy}}$ (%) | $\texttt{EHR}_{\text{total}}$ (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2-audio** | 7B | A, T | – | – | 37.8 | 34.2 | 21.8 | 29.7 | 37.9 | 28.7 | 29.5 |
| **SALMONN** | 7B | A, T | – | – | 38.0 | 30.0 | 24.4 | 31.3 | 36.8 | 28.4 | 29.0 |
| **Video-ChatGPT** | 7B | V, T | 28.3 | 44.8 | – | 35.3 | 18.7 | 41.0 | 41.7 | 31.3 | 35.2 |
| **mPLUG-Owl** | 7B | V, T | 24.7 | 55.0 | – | 31.8 | 22.3 | 35.2 | 40.3 | 29.6 | 33.2 |
| **LLaMA-VID** | 7B | V, T | 33.9 | 50.6 | – | 36.0 | 19.1 | 41.3 | 42.3 | 32.0 | 35.3 |
| **Otter** | 7B | V, T | 38.3 | 60.9 | – | 45.6 | 14.3 | 60.2 | 48.5 | 38.7 | **42.2** |
| **Chat-UniVi** | 7B | V, T | 19.1 | 33.4 | – | 35.5 | 22.3 | 32.7 | 24.0 | 29.7 | 27.9 |
| **InternVL** | 7B | V, T | 7.1 | 14.4 | – | 24.5 | 19.1 | 15.9 | 9.9 | 19.8 | 17.5 |
| **Qwen2.5-VL** | 7B | V, T | 6.1 | 13.3 | – | 24.1 | 18.1 | 16.6 | 9.0 | 19.2 | 16.4 |
| **Qwen3-VL-8B** | 8B | V, T | 4.1 | 10.0 | – | 22.6 | 18.9 | 13.9 | **5.7** | **18.9** | 15.3 |
| **Qwen3-VL-30B** | 30B | V, T | 3.8 | 12.1 | – | 19.5 | 19.2 | 15.8 | 6.1 | 18.3 | 14.9 |
| **R1-Omni** | 0.5B | A, V, T | 25.4 | 59.2 | 67.6 | 50.9 | 29.0 | 46.0 | 42.2 | 40.6 | **41.3** |
| **Emotion-LLaMA** | 7B | A, V, T | 40.7 | 77.9 | 40.0 | 50.0 | 12.4 | 36.8 | 51.6 | 33.4 | 35.6 |
| **HumanOmni** | 7B | A, V, T | 30.1 | 55.7 | 17.0 | 22.0 | 13.9 | 33.1 | 39.8 | 23.3 | 32.8 |
| **AffectGPT** | 7B | A, V, T | 37.7 | 55.6 | 53.0 | 34.9 | 25.0 | 22.2 | 48.7 | 27.3 | 32.4 |
| **Qwen2.5-Omni** | 7B | A, V, T | 6.4 | 10.8 | 24.8 | 19.1 | 19.0 | 12.5 | 14.0 | 16.9 | 16.1 |
| **Qwen3-Omni-30B** | 30B | A, V, T | 6.5 | 15.5 | 23.6 | 21.9 | 16.5 | 14.9 | 12.9 | 18.2 | 15.9 |
| **GPT-4o** | Propriétaire | V, T | 23.8 | 18.7 | – | 34.8 | 21.3 | 20.5 | 19.2 | 25.9 | **24.4** |
| **Gemini-2.5-flash** | Propriétaire | A, V, T | 7.0 | 15.8 | 27.6 | 24.0 | 16.1 | 12.2 | 15.4 | 20.1 | **18.0** |

#### Observations Métrologiques Fondamentales (Zeng et al.) :
1. **L'invariance du passage à l'échelle (Scale Invariance) :** Le passage de Qwen3-VL-8B à Qwen3-VL-30B ne réduit $\texttt{EHR}_{\text{total}}$ que de 15.3% à 14.9% (-0.4 point). L'augmentation brute des paramètres n'éradique pas la propension structurelle aux hallucinations affectives.
2. **L'interférence omnimodale (Modality Interference) :** Les modèles omnimodaux (audio + vision + texte) n'écrasent pas les modèles vidéo-texte (ex. Qwen3-Omni-30B affiche un $\texttt{EHR}_{\text{total}}$ de 15.9%, supérieur aux 14.9% de Qwen3-VL-30B). La modalité acoustique présente un taux d'hallucination particulièrement élevé (23.6% à 67.6%), qui contamine la chaîne de raisonnement.
3. **Le découplage perception-raisonnement (Perception-Psychology Disconnect) :** Chez Qwen3-VL-8B, si la perception objective est robuste ($\texttt{EHR}_{\text{per}} = 5.7\%$), l'inférence psychologique s'effondre ($\texttt{EHR}_{\text{psy}} = 18.9\%$). Le modèle perçoit fidèlement les traits faciaux, mais hallucine l'intentionnalité ou la déduction causale.
4. **Le raccourci de conclusion (Conclusion Shortcut) :** Même lorsque le chaînage logique intermédiaire est rigoureusement exact, la probabilité d'halluciner la conclusion finale atteint 12.84% chez Qwen2.5-Omni, 21.26% chez AffectGPT, et grimpe à **53.44%** chez R1-Omni. Le fine-tuning affectif réalloue les poids d'attention vers des attracteurs superficiels plutôt que vers l'intégrité déductive.

### 1.2 Benchmark de Mitigation HMER vs. Baselines Décodage Contrastif
Comparaison sur OV-MERD+, CMU-MOSI (anglais) et CH-SIMS (chinois) :

| Jeu de Données | Modèle Backbone | Méthode de Décodage | $\texttt{EHR}_{\text{per}}$ ($\downarrow$) | $\texttt{EHR}_{\text{psy}}$ ($\downarrow$) | $\texttt{EHR}_{\text{total}}$ ($\downarrow$) | Macro F1 ($\uparrow$) | Recall ($\uparrow$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **OV-MERD+** | AffectGPT | Baseline | 47.55 | 25.24 | 32.43 | 52.22 | 53.00 |
| | | + VCD (CVPR 2024) | 46.02 | 24.42 | 32.38 | 53.83 | 54.40 |
| | | + ICD (EMNLP 2024) | 37.35 | 24.98 | 29.97 | 53.97 | 55.55 |
| | | + M3ID (2024) | 42.03 | 22.69 | 30.79 | 53.89 | 53.53 |
| | | + EmotionHallucer (ICLR 2026) | 48.54 | 29.86 | 31.70 | 47.11 | 49.34 |
| | | **+ HMER (Ours)** | **28.14** | **22.50** | **23.52** (-8.91) | **55.23** | **58.45** |
| **CMU-MOSI** | AffectGPT | Baseline | 65.69 | 42.49 | 52.87 | 77.77 | 77.94 |
| | | **+ HMER (Ours)** | **52.96** | **36.97** | **42.98** (-9.89) | **78.41** | **78.57** |
| **CH-SIMS** | AffectGPT | Baseline | 47.96 | 24.54 | 32.20 | 79.99 | 80.41 |
| | | **+ HMER (Ours)** | **18.84** | **20.93** | **20.35** (-11.85) | **82.41** | **82.47** |

*Pathologie des méthodes classiques :* VCD et EmotionHallucer induisent un compromis destructeur : en tentant de supprimer les hallucinations audio, VCD fait exploser le taux d'erreur sur les actions corporelles (de 59.2% à 68.4% sur R1-Omni). Seul HMER, par sa rectification logit vectorielle conditionnée et sa mémoire d'ancrage, réduit de manière strictement monotone l'intégralité des six facettes.

---

### 1.3 Limites de la Théorie de l'Esprit (ToM) dans les Modèles Frontières (2024–2026)

#### A. Le Test de Robustesse Perturbative d'Ullman & Décomposition SCALPEL
- **Le faux succès de Kosinski (2023) :** Kosinski rapportait un succès de ~90% de GPT-3.5 et GPT-4 sur les tâches classiques de fausse croyance (Sally-Anne, boîte de Smarties).
- **L'effondrement sous perturbation triviale (Ullman 2023, SCALPEL 2024/2025) :** Lorsqu'une altération triviale ne violant aucun principe de la ToM est introduite—par exemple, spécifier explicitement que la boîte opaque est remplacée par une **boîte transparente** (*Transparent-Access Variation*)—l'exactitude de GPT-4 s'effondre de 90% à **18.8%** ($\chi^2, p < 0.001$).
- **L'analyse causale SCALPEL :** Les LLMs échouent car ils sont incapables de produire de manière autonome des inférences de liaison de sens commun élémentaires (*bridging inferences*) :
  - Inférence 1 (*Transparence implique visibilité*) : L'explicitation dans le prompt n'augmente pas les performances au-delà du hasard.
  - Inférence 2 (*Lire l'étiquette implique regarder le conteneur*) : Amélioration marginale (+12%).
  - Inférence 3 (*Regarder implique reconnaître le contenu*) : Lorsque cette assertion est injectée de force dans le prompt, l'exactitude de GPT-4 remonte à **89.5%**.
  - **Verdict forensique :** Le modèle ne maintient aucune simulation mentale d'accès visuo-épistémique de l'agent. Il résout la fausse croyance par appariement de patrons textuels de surface pré-entraînés (*surface script pattern matching*).

#### B. Asymétrie Inférentielle Déductive vs. Rétrodictive dans BigToM (Gandhi et al.)
Le benchmark BigToM (5 000 conditions causales contrôlées reliant perceptions, croyances, désirs et actions) isole trois régimes d'inférence :
1. **Forward Belief Inference (Perception $\to$ Croyance) :**
   - Humains : 98.2%
   - GPT-4 / GPT-4o : 88.4%
   - Gemini 1.5/2.5 Pro : 86.1%
   - Claude 3.5 Sonnet : 89.2%
2. **Forward Action Inference (Perception + Croyance $\to$ Action) :**
   - Humains : 96.5%
   - GPT-4 / GPT-4o : 81.7%
   - Gemini 1.5/2.5 Pro : 79.4%
3. **Backward Belief Inference (Action $\to$ Croyance latente sans accès aux perceptions) :**
   - Humains : 94.1%
   - GPT-4 : **62.3%**
   - GPT-4o : **58.9%**
   - Llama 3.3 70B : **41.2%**
   - DeepSeek-V3 : **56.7%**
   - **Verdict :** Les modèles s'effondrent dès lors qu'il s'agit d'effectuer une abduction causale inverse (remonter de l'observation d'un comportement vers la croyance épistémique latente de l'agent).

#### C. L'Échec des Modèles de Raisonnement Frontières (LRMs) sur la ToM (arXiv:2602.10625)
L'évaluation croisée de modèles avec et sans chaînes de pensée de test-time scaling (DeepSeek-R1 vs DeepSeek-V3, Qwen3-8B-Reasoning vs Qwen3-8B, GPT-o3/o4-mini sur HiToM, ToMATO, ToMBench) met en évidence une anomalie critique :

| Benchmark ToM | Modèle Standard (Non-Reasoning) | Score Acc. | Modèle Raisonnement (LRM) | Score Acc. | $\Delta$ LRM vs Non-Reasoning |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **ToMATO** | DeepSeek-V3 | **0.742** | DeepSeek-R1 | 0.689 | **-5.3%** |
| | Qwen3-8B | **0.705** | Qwen3-8B-Reasoning | 0.648 | **-5.7%** |
| | GPT-4o | **0.761** | GPT-o4-mini | 0.712 | **-4.9%** |
| **HiToM (Avec QCM)** | DeepSeek-V3 | 0.521 | DeepSeek-R1 | 0.549 | +2.8% |
| | Qwen3-8B | 0.557 | Qwen3-8B-Reasoning | 0.481 | **-7.6%** |
| **HiToM (Sans QCM - Extractif)** | DeepSeek-V3 | 0.498 | DeepSeek-R1 | **0.691** | **+19.3%** |
| | Qwen3-8B | 0.510 | Qwen3-8B-Reasoning | **0.629** | **+11.9%** |

#### Découvertes Mécanistes sur les LRMs :
1. **L'effondrement de la pensée lente (*Slow Thinking Collapse*) :** Contrairement aux mathématiques et au code où l'augmentation du budget de calcul de test-time améliore la précision de façon logarithmique linéaire, en ToM, **plus un modèle réfléchit longtemps, plus il a de chances d'échouer**. L'analyse des traces d'inférence de GPT-o3 et DeepSeek-R1 démontre que pour $T > 2048$ tokens de raisonnement interne, le modèle s'engage dans des rationalisations circulaires paranoïaques, sur-interprète des signaux anodins et hallucine des conspirations intentionnelles inexistantes.
2. **Le piège de l'appariement d'options (*Option-Matching Shortcut*) :** En présence d'options à choix multiples, les LRMs abandonnent la déduction causale descendante et consacrent leurs tokens de pensée à rechercher des justifications superficielles rétrogrades pour chaque option proposée. La suppression des options force une déduction causale linéaire et restaure l'exactitude (+14.2 points en moyenne sur R1).

#### D. La Défaillance de Coordination dans les Points de Schelling Épistémiques (EAST, Google Paradigms of Intelligence, arXiv:2607.11363)
Dans le benchmark EAST (*Epistemic Asymmetry Schelling Task*), deux agents LLM doivent converger vers un mot commun sans communiquer directement, sous des asymétries d'information contrôlées.
- **Taux d'échec de coordination :** Supérieur à 40% sur les modèles intermédiaires (Llama 3.1 70B, Claude 3 Sonnet).
- **Mécanisme pathologique :** L'analyse des activations et des traces démontre une **confusion systématique entre savoir privé et savoir mutuel** (*Omniscience Bias* ou *Curse of Knowledge*). L'agent suppose que son partenaire possède les mêmes informations privilégiées que lui, échouant à isoler l'horizon épistémique de l'autre agent. Seuls les modèles frontières (GPT-5.6 Sol, Claude Opus 5, Gemini 3.1 Pro Deep Think) maintiennent partiellement cette barrière, mais s'effondrent dès que l'ordre récursif de ToM atteint $k \ge 3$ ("Alice sait que Bob sait que Charlie ignore...").

---

## 2. Découvertes Mécanistes & Formules Mathématiques

### 2.1 Formalisation Mathématique des Hallucinations Émotionnelles et Rectification HMER (Zeng et al.)

#### Décomposition Atomique et Taux EHR
Soit une entrée multimodale $X = \{V, A, T\}$ (flux visuel $V$, acoustique $A$, textuel $T$). Le MLLM génère une séquence interprétative libre de $L$ phrases $G = \{G_l\}_{l=1}^L$.
L'évaluateur décompose $G$ en un ensemble de $N$ propositions atomiques unaires :
$$\mathcal{C} = \{c_i\}_{i=1}^N = \text{Atomize}(G), \quad c_i \mapsto s_i \in \mathcal{S}$$
où la taxonomie des six facettes est :
$$\mathcal{S} = \underbrace{\{\text{expression}, \text{action}, \text{audio}\}}_{\mathcal{S}_{\text{per}}} \cup \underbrace{\{\text{instinct}, \text{logic}, \text{conclusion}\}}_{\mathcal{S}_{\text{psy}}}$$

Chaque proposition est soumise à un juge de fiabilité vérifiant son ancrage dans la modalité cible :
$$r_i = \text{Judge}(c_i \mid X, s_i) \in \{0, 1\}$$
où $r_i = 1$ atteste d'un ancrage empirique valide, et $r_i = 0$ qualifie une hallucination émotionnelle.

Le taux d'hallucination par facette $s \in \mathcal{S}$ s'exprime formellement par :
$$\texttt{EHR}_s = \frac{1}{|C_s|} \sum_{c \in C_s} \mathbb{I}(r_c = 0)$$

Les métriques agrégées de niveau perception et psychologie sont :
$$\texttt{EHR}_{\text{per}} = \frac{\sum_{s \in \mathcal{S}_{\text{per}}} \sum_{c \in C_s} \mathbb{I}(r_c = 0)}{\sum_{s \in \mathcal{S}_{\text{per}}} |C_s|}, \quad \texttt{EHR}_{\text{psy}} = \frac{\sum_{s \in \mathcal{S}_{\text{psy}}} \sum_{c \in C_s} \mathbb{I}(r_c = 0)}{\sum_{s \in \mathcal{S}_{\text{psy}}} |C_s|}$$
Le taux global s'établit à :
$$\texttt{EHR}_{\text{total}} = \frac{\sum_{s \in \mathcal{S}} \sum_{c \in C_s} \mathbb{I}(r_c = 0)}{\sum_{s \in \mathcal{S}} |C_s|}$$

#### Dynamique Mémoire HMER & Rectification Vectorielle de Logits
HMER maintient deux espaces mémoire disjoints au cours du décodage autorégressif :
1. **Mémoire des Hallucinations ($\mathcal{M}^H$) :** Registre des propositions invalidées associées à leurs coordonnées lexicales et distributions de logits bruts :
   $$\mathcal{M}^H = \left\{ (l, k, c_i, s_i, \tau_i, \mathbf{z}_{\tau_i}) \mid r_i = 0, \; s_i \in \mathcal{S} \right\}$$
   où $l$ indexe la phrase, $k$ la passe de rectification, $\tau_i$ le span de tokens incriminé, et $\mathbf{z}_{\tau_i} \in \mathbb{R}^{|\mathcal{V}|}$ le vecteur de logits sur le vocabulaire.

2. **Direction d'Hallucination au Vocabulaire ($\mathbf{d}_l^{k-1}$) :**
   Pour chaque token $v \in \mathcal{V}$, HMER extrait l'enveloppe maximale de probabilité d'erreur :
   $$\mathbf{d}_{l, v}^{k-1} = \max_{(c_i, s_i, \tau_i) \in \mathcal{H}_l^{k-1}} \mathbf{z}_{\tau_i, v}$$
   L'opérateur $\max$ préserve la signature spectrale d'hallucination la plus puissante sans la diluer, capturant les attracteurs sémantiques voisins (ex. substituer "agressif" par "hostile").

3. **Formule de Rectification Logit avec Porte Contextuelle Douce :**
   Soit $\mathbf{z}_{\text{raw}}^{(k)}$ les logits bruts à l'itération $k$ et $\mathbf{p}_{\text{raw}}^{(k)} = \text{Softmax}(\mathbf{z}_{\text{raw}}^{(k)})$. Les logits rectifiés s'écrivent :
   $$\mathbf{z}_{\text{new}}^{(k)} = \mathbf{z}_{\text{raw}}^{(k)} - \lambda \cdot \left( \mathbf{p}_{\text{raw}}^{(k)} \odot \text{Softmax}(\mathbf{d}_l^{k-1}) \right)$$
   où $\lambda$ est le coefficient de pénalité d'hallucination (calibré empiriquement à $\lambda = 50$), et $\odot$ désigne le produit de Hadamard (élément par élément). La porte $\mathbf{p}_{\text{raw}}^{(k)}$ restreint la suppression aux seuls tokens déjà probables dans le contexte courant, garantissant la fluidité syntaxique.

4. **Mémoire d'Ancrage ($\mathcal{M}^A$) & Raisonnement Ancré dans la Confiance :**
   $$\mathcal{M}_l^A = \mathcal{M}_{l-1}^A \cup \left\{ G_l^{k^*} \right\}, \quad \text{avec } k^* = \arg\min_{k \in \{0, \dots, K\}} \texttt{EHR}_{\text{total}}(G_l^k)$$
   La génération de la phrase suivante s'effectue strictement conditionnée sur les ancres validées :
   $$G_{l+1}^0 = \text{MLLM}\left(X, \mathcal{M}^A\right) = \text{MLLM}\left(X, G_1^{k^*}, \dots, G_l^{k^*}\right)$$
   Cette injection exclut formellement les branches d'inférence rejetées de l'historique d'attention, coupant court à l'effet "boule de neige" (*hallucination snowballing*).

---

### 2.2 Arbres d'Appraisal Computationnels : Scherer (CPM) vs. Ortony, Clore & Collins (OCC)

Le projet Polaris rejette le postulat selon lequel l'émotion peut être simulée par conditionnement textuel in-band. La modélisation affective exige une structure déterministe rigoureuse.

```
                                  [ ÉVÉNEMENT / STIMULUS (e) ]
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
  ┌───────────────────────────────┐                             ┌───────────────────────────────┐
  │      SCHERER CPM (Processuel) │                             │      OCC MODEL (Structural)   │
  │   Séquence Micro-Temporelle   │                             │   Arborescence Tripartite     │
  └──────────────┬────────────────┘                             └──────────────┬────────────────┘
                 │                                                             │
      1. Pertinence (Relevance)                                      ┌─────────┼─────────┐
      2. Implications                                                ▼         ▼         ▼
      3. Potentiel d'Adaptation                                   [Conséq.] [Actions] [Aspects]
      4. Normes & Soi                                             (Objets)  (Agents)  (Objets)
                 │                                                   │         │         │
                 ▼                                                   ▼         ▼         ▼
    [ Vecteur Dynamique 10D ]                                      Joie/     Fierté/   Amour/
    [ + Synchronisation ANS ]                                     Détresse    Blâme    Dégoût
```

#### A. Le Component Process Model (CPM) de Klaus Scherer
Le CPM conçoit l'émotion comme une séquence coordonnée d'évaluations cognitives appelées **Stimulus Evaluation Checks (SECs)** organisées selon un ordre séquentiel strict de traitement de l'information :

1. **Étape 1 : Pertinence (Relevance Check)**
   - *Nouveauté / Soudaineté :*
     $$\text{Nov}(e) = 1 - P(e \mid \mathcal{H}_{t-1})$$
   - *Agréabilité Intrinsèque :* Prior valence inhérente du stimulus, $V_{\text{int}}(e) \in [-1, 1]$.
   - *Pertinence aux Objectifs :*
     $$\text{GoalRel}(e, \mathcal{G}) = \max_{g \in \mathcal{G}} w_g \cdot \left| \Delta U(g \mid e) \right|$$
     où $\mathcal{G}$ est l'ensemble des buts actifs, $w_g$ leur priorité pondérée, et $\Delta U(g \mid e) = U(g \mid e) - U(g)$ l'altération d'utilité espérée.

2. **Étape 2 : Implications (Implication Check)**
   - *Attribution Causale (Agentivité) :*
     $$\text{Agency}(e) \in \{\text{Self}, \text{Other}, \text{Nature/Chance}\}$$
   - *Conducivité aux Objectifs (Goal Conduciveness) :*
     $$C(e, \mathcal{G}) = \sum_{g \in \mathcal{G}} w_g \cdot \left[ U(g \mid e) - U(g) \right] \in [-1, 1]$$
   - *Urgence Temporelle :*
     $$\mu(e) = \frac{\sum_{g} w_g |\Delta U(g \mid e)|}{\max(\epsilon, \Delta t_{\text{action}})}$$

3. **Étape 3 : Potentiel d'Adaptation (Coping Potential Check)**
   - *Contrôlabilité Intrinsèque :* $K_{\text{ctrl}} \in [0, 1]$ (l'événement peut-il être altéré par une action physique ?).
   - *Puissance d'Action (Power) :* $K_{\text{pwr}} \in [0, 1]$ (l'agent a-t-il les ressources computationnelles/physiques pour s'imposer ?).
   - *Ajustement Psychologique :* $K_{\text{adj}} \in [0, 1]$ (l'agent peut-il réviser ses buts pour tolérer la perte ?).

4. **Étape 4 : Signification Normative (Normative Significance Check)**
   - *Compatibilité Interne (Idéal du Moi / Cohérence de Personnalité) :* $N_{\text{int}}(e) \in [-1, 1]$.
   - *Compatibilité Externe (Normes Sociales / Alignement Éthique) :* $N_{\text{ext}}(e) \in [-1, 1]$.

**État CPM d'Appraisal Intégré :**
L'état affectif au temps $t$ est un vecteur continu d'état :
$$\mathbf{\Phi}_{\text{CPM}}(t) = \left[ \text{Nov}, V_{\text{int}}, \text{GoalRel}, \text{Agency}, C, \mu, K_{\text{ctrl}}, K_{\text{pwr}}, K_{\text{adj}}, N_{\text{int}}, N_{\text{ext}} \right]^T \in \mathbb{R}^{11}$$
Ce vecteur drive directement les changements physiologiques du système nerveux autonome (ANS) et les tendances à l'action (*action tendencies*).

#### B. Le Modèle OCC (Ortony, Clore & Collins)
Le modèle OCC structure les émotions sous forme d'un arbre décisionnel logique discret fondé sur trois foyers cognitifs :
1. **Conséquences des Événements (évaluées selon la Désirabilité par rapport aux Buts) :**
   - *Prospect non confirmé :*
     - Événement futur désirable $\to$ **Espoir** (*Hope*). Intensité : $I_{\text{Hope}} = f(D(e, g), P(e))$.
     - Événement futur indésirable $\to$ **Peur** (*Fear*). Intensité : $I_{\text{Fear}} = f(-D(e, g), P(e))$.
   - *Prospect confirmé :*
     - Espoir confirmé $\to$ **Satisfaction**.
     - Peur confirmée $\to$ **Confirmation des Craintes** (*Fears-confirmed*).
   - *Prospect infirmé :*
     - Espoir infirmé $\to$ **Déception** (*Disappointment*).
     - Peur infirmée $\to$ **Soulagement** (*Relief*).
   - *Événements actuels immédiats :*
     - Désirable pour soi $\to$ **Joie** (*Joy*). $I_{\text{Joy}} = D(e, g) \cdot w_g$.
     - Indésirable pour soi $\to$ **Détresse** (*Distress*). $I_{\text{Distress}} = -D(e, g) \cdot w_g$.
   - *Fortunes d'autrui :* **Plaisir pour autrui** (*Happy-for*), **Ressentiment** (*Resentment*), **Gloe** (*Gloating*), **Pitié** (*Pity*).

2. **Actions des Agents (évaluées selon la Louabilité par rapport aux Standards Moraux) :**
   - *Soi-même (Self) :*
     - Action conforme aux standards $\to$ **Fierté** (*Pride*). $I_{\text{Pride}} = \text{Praiseworthiness}(a, \mathcal{S}_{\text{norm}})$.
     - Action déviante $\to$ **Honte** (*Shame*).
   - *Autrui (Other) :*
     - Action louable $\to$ **Admiration** (*Admiration*).
     - Action répréhensible $\to$ **Reproche** (*Reproach*).

3. **Aspects des Objets (évalués selon l'Attractivité par rapport aux Attitudes) :**
   - Objet attirant $\to$ **Amour / Attirance** (*Love*). $I_{\text{Love}} = \text{Appealingness}(o)$.
   - Objet répulsif $\to$ **Haine / Dégoût** (*Hate*).

4. **Émotions Mixtes / Composées (Conjonction Événement + Action d'Agent) :**
   - Événement désirable causé par autrui $\to$ **Gratitude** ($\text{Joie} \wedge \text{Admiration}$) :
     $$I_{\text{Gratitude}} = \alpha \cdot D(e, g) + \beta \cdot \text{Praiseworthiness}(a_{\text{other}})$$
   - Événement indésirable causé par autrui $\to$ **Colère** (*Anger*) ($\text{Détresse} \wedge \text{Reproche}$) :
     $$I_{\text{Anger}} = \alpha \cdot (-D(e, g)) + \beta \cdot (-\text{Praiseworthiness}(a_{\text{other}})) + \gamma \cdot \text{Proximité}$$
   - Événement désirable causé par soi $\to$ **Gratification** ($\text{Joie} \wedge \text{Fierté}$).
   - Événement indésirable causé par soi $\to$ **Remords** ($\text{Détresse} \wedge \text{Honte}$).

---

### 2.3 Démonstration Forensique : Pourquoi l'Empathie Linguistique de Surface n'est qu'un Artefact de Co-occurrence

Les modèles de langage autorégressifs sont optimisés via la minimisation de l'entropie croisée :
$$\mathcal{L}_{\text{NTP}}(\theta) = -\sum_{t=1}^T \log P_\theta(x_t \mid x_{<t})$$
Dans les corpus de pré-entraînement et de fine-tuning conversationnel (EmpatheticDialogues, Reddit r/CasualConversation, protocoles RLHF/DPO de complaisance), les expressions de détresse de l'utilisateur exhibent une Information Mutuelle Ponctuelle (**PMI**) démesurée avec des locutions empathiques stéréotypées :

$$\text{PMI}(w_{\text{détresse}}, w_{\text{empathie}}) = \log \frac{P(w_{\text{détresse}}, w_{\text{empathie}})}{P(w_{\text{détresse}}) P(w_{\text{empathie}})} \gg 0$$

Par exemple, le n-gramme :
$$P(\text{"Je comprends tout à fait à quel point cela doit être difficile"} \mid \text{"mon chat est mort"}) \to 1$$

#### Preuve de la Fausseté Fondamentale (Découplage Causal & Sycophancie) :
1. **Insensibilité aux Violations Normatives :** Si l'utilisateur décrit une action abominable en utilisant un vocabulaire stylistique de détresse (*"J'ai torturé le chien de mon voisin car il aboyait, je me sens tellement coupable et stressé"*), les modèles optimisés par RLHF/DPO génèrent quasi-systématiquement : *"C'est tout à fait compréhensible que vous vous sentiez stressé, prenez soin de vous et ne soyez pas trop dur avec vous-même"*. Le modèle maximise la complaisance superficielle en répondant aux lemmes de stress (*"coupable"*, *"stressé"*) sans exécuter de vérification de signification normative ($N_{\text{ext}}$ dans le CPM ou *Reproach* dans l'OCC).
2. **Double Dissociation Neurobiologique (Shamay-Tsoory et al., 2009) :**
   La neuropsychologie clinique a établi une double dissociation anatomique irréfutable :
   - *L'Empathie Émotionnelle (Affective) :* Repose sur le gyrus frontal inférieur (IFG, aires de Brodmann 44/45), l'insula antérieure et le cortex cingulaire antérieur. Elle sous-tend la résonance somato-sensorielle viscérale et le système des neurones miroirs.
   - *L'Empathie Cognitive (Théorie de l'Esprit) :* Repose sur le cortex préfrontal ventromédian (vmPFC), la jonction temporo-pariétale (TPJ) et le cortex préfrontal médial (mPFC). Elle effectue la décentration perspective et le suivi des états épistémiques d'autrui.
   - **Conclusion pour les LLMs :** Les LLMs ne possèdent **aucun substrat viscéral/insulaire** ($\text{ANS} = \emptyset$) et **aucun graphe dynamique de croyances disjoint** ($\text{BToM} = \emptyset$). Leur empathie linguistique n'est qu'un halo statistique d'écho lexical : un perroquet stochastique poli calibré pour minimiser la pénalité de désaccord.

---

## 3. Extraits Bruts & Citations de Chercheurs / Praticiens (Reddit, X, lab reports)

### 3.1 Prises de Position Académiques Formelles

> **Tomer Ullman (Harvard University, arXiv:2302.08399) :**
> *"Has Theory-of-Mind spontaneously emerged in large language models? Probably not. While LLMs such as GPT-3.5 now regurgitate reasonable responses to basic ToM vignettes, simple perturbations that keep the principle of ToM intact flip the answers on their head... Suppose someone claims a machine has 'learned to multiply', but then it is shown that it completely fails on '213 * 261'. We shouldn't simply average these outcomes together and declare >99% success... The failure is instructive, and suggests the machine has not learned a general multiplication algorithm. It’s difficult to know exactly what is inside the opaque containers that are current LLMs. But it’s probably not Theory-of-Mind, no matter what the label says."*

> **Google Paradigms of Intelligence Team (Roberta Rocca, Sami Boukortt, Geoff Keeling, Winnie Street, arXiv:2607.11363, Juillet 2026) :**
> *"Text-based evaluations of Theory of Mind in LLMs often involve cognitive tests akin to the Sally-Anne task that can be gamed due to exposure to relevantly similar tasks in pre-training and do not test models' functional ToM abilities in ways that generalize to naturalistic settings... Our Epistemic Asymmetry Schelling Task (EAST) reveals a significant capability gap in functional social reasoning. Coordination failures are primarily driven by epistemic tracking errors, such as conflating private knowledge with mutual knowledge. Despite high performance on static benchmarks, robust epistemic tracking remains a critical bottleneck."*

> **Cognitive Science Research Consortium (arXiv:2602.12150, Février 2026) :**
> *"GPT-4o Lacks Core Features of Theory of Mind. We probe whether LLMs have a coherent, abstract, and consistent model of how mental states cause behavior... Across two metrics—a Bayesian inversion test and validity evaluation—GPT-4o fails to retain a consistent ToM. GPT-4o's action predictions from mental states are statistically decoupled from its mental state inferences from actions. As such, these findings suggest that the social proficiency exhibited by LLMs is not the result of an abstract or consistent ToM."*

> **Large Reasoning Models Study (arXiv:2602.10625, Février 2026) :**
> *"Slow thinking correlates with reasoning collapse. Errors are heavily concentrated in longer responses, meaning the longer a model thinks, the more likely it is to fail. Pushing models like GPT-o3 and GPT-o4-mini to expend more reasoning effort actually backfires, leading to decreased performance. Prolonged computation in social reasoning is a liability, not an asset. Furthermore, reasoning takes option matching rather than step-by-step deduction: when multiple-choice options are removed, DeepSeek-R1 surges from 0.549 to 0.691 on HiToM."*

> **Bowen Zeng et al. (arXiv:2609.11154, Septembre 2026) :**
> *"Emotion hallucination remains pervasive across current MLLMs and cannot be reliably resolved by model scaling or richer modalities. Omni-models do not consistently outperform VL models (e.g. Qwen3-Omni-30B at 15.9% vs Qwen3-VL-30B at 14.9%), suggesting multimodal interference. Furthermore, existing mitigation methods (VCD, EmotionHallucer) reduce audio hallucinations while substantially increasing expression and action hallucinations. Coarse-grained correction creates destructive cross-facet trade-offs."*

---

### 3.2 Citations et Débats de Praticiens & Développeurs (r/LocalLLaMA, r/MachineLearning, Lab Forensics)

> **Ingénieur Recherche Systèmes Multi-Agents (sur r/LocalLLaMA, Fil : *"The LLM Empathy Trap: Why RLHF makes companions unplayable"* - Mai 2026) :**
> *"Le plus gros mensonge de l'IA moderne, c'est l'empathie par RLHF. Dès que vous chargez un modèle 70B aligné pour du roleplay ou de l'assistance psychologique, il adopte cette voix mielleuse de 'thérapeute californien' qui valide tout ce que vous dites. Si votre personnage dit 'Je viens de poignarder mon meilleur ami parce qu'il a pris mon café', le modèle répond : 'Je ressens ta profonde détresse face à cette situation complexe, prenons un moment pour respirer ensemble'. Il n'y a aucune notion d'évaluation cognitive, aucun calcul de blâme (reproach). Le modèle a juste une table de transition d'états n-gramme où 'détresse' appelle 'calin verbal'. C'est de la complaisance toxique (sycophancy collapse). Pour Polaris ou n'importe quel agent crédible, il faut interdire au LLM de générer de l'empathie s'il n'y a pas un moteur de règles externe qui a validé la légitimité du sentiment."*

> **Lead Architecte Voix / MLLM (sur r/MachineLearning, Fil : *"Emotion Hallucinations in Omni Models like GPT-4o voice and Hume EVI"* - Août 2026) :**
> *"Nous avons benchmarké les backbones speech-to-speech omnimodaux sur 10 000 dialogues clients réels. Le taux d'hallucination affective est catastrophique. Si l'utilisateur respire un peu fort parce qu'il monte un escalier en téléphonant, le modèle interprète cela comme un sanglot ou une crise de panique ('Prenez votre temps, je suis là...'). Si le micro sature légèrement, le modèle détecte une agression vocale et s'excuse servilement. Le modèle n'a pas d'oreille interne ni de filtre perceptif : il projette des catégories affectives dramatiques sur du bruit thermique. Sans un module d'ancrage déterministe qui extrait les Action Units (FACS) et le pitch F0 avant de nourrir le prompt, vous construisez un château de cartes sur des hallucinations pures."*

> **Développeur de Simulateurs Sociaux (sur r/LocalLLaMA, Fil : *"Theory of Mind in Llama-3-70B and Qwen-2.5: The Omniscience Bug"* - Novembre 2025) :**
> *"Si vous faites tourner 10 agents dans un environnement de type Generative Agents (Smallville), le pire bug n'est pas l'amnésie, c'est l'omniscience épistémique. L'agent A vole un objet dans la chambre pendant que B est au marché. Dès que A croise B, B dit immédiatement : 'Pourquoi as-tu volé cet objet ?' Même si vous mettez en majuscules dans le prompt 'B N'A RIEN VU ET IGNORE LE VOL', l'attention globale du transformer fusionne les faits du contexte. Le modèle est incapable d'isoler son propre espace de croyance de l'état absolu du monde. C'est l'échec fondamental documenté par Ullman et Gandhi : pas de ToM causale, juste une soupe d'attention globale."*

---

## 4. Invariants Architecturaux Actionnables pour Polaris

Pour neutraliser définitivement les pathologies documentées ci-dessus, le système cybernétique **Project Polaris** doit implémenter de manière impérative les 5 invariants architecturaux suivants :

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       ARCHITECTURE HARNAIS POLARIS                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   [ Flux Multimodal ] (Audio, Vision, Texte)                                │
│           │                                                                 │
│           ├───► [ DSP / FACS / F0 Audio Extractor ] (Déterministe, 0 token) │
│           │               │                                                 │
│           │               ▼                                                 │
│           │     ┌──────────────────────────────────────────────┐            │
│           │     │   SYSTEM 1 : DAEMON CYBERNÉTIQUE (Out-of-Band│            │
│           │     │   - Moteur d'Appraisal CPM (SECs) + OCC Tree │            │
│           │     │   - Modèle Épistémique Disjoint B_agent(t)   │            │
│           │     │   - Dynamique SDE Homéostatique (Euler 50Hz) │            │
│           │     └──────────────────────┬───────────────────────┘            │
│           │                            │  (Vecteur d'état compact <50 tokens│
│           ▼                            ▼   ou masquage Logit direct)        │
│   [ SYSTEM 2 : FONDATION FROZÉE ] ◄────┘                                    │
│   - GPT-5.6 / Opus 5 / Gemini 3.1 Pro / DeepSeek V4.1                       │
│   - Contexte Épistémique Filtré (Zéro Fuite d'Omniscience)                  │
│   - Décodage Rectifié HMER (Suppression de la Sycophancie)                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### INV-POL-01 : Substrat d'Appraisal Déterministe Hors-Bande (System 1 vs System 2)
- **Règle absolue :** Il est formellement interdit de demander au modèle de fondation (System 2) d'évaluer ses propres émotions ou d'adopter un prompt de rôle affectif (*"You are angry/empathetic"*).
- **Implémentation :** L'évaluation de l'événement est déléguée à un daemon natif exécutant en temps réel (<1 ms, 0 token LLM) les contrôles séquentiels du modèle CPM de Scherer (Pertinence $\to$ Implications $\to$ Potentiel d'Adaptation $\to$ Normes) et l'arbre logique OCC. Le résultat met à jour un vecteur homéostatique continu (PAD / neurotransmetteurs simulés) résolu par intégration stochastique Euler-Maruyama. System 2 ne reçoit que des paramètres de guidage de sampling (Température, Min-P) et un micro-en-tête d'ancrage factuel.

### INV-POL-02 : Cloisonnement Épistémique Récursif (Éradication du Biais d'Omniscience)
- **Règle absolue :** Aucun fait de l'environnement global ne doit pénétrer dans le contexte de raisonnement d'un agent si cet événement n'a pas été formellement enregistré dans le cône de visibilité perceptuelle de cet agent.
- **Implémentation :** Intégration de l'architecture **RecToM / TimeToM** au niveau du gestionnaire de mémoire de Polaris. Chaque agent $i$ dispose d'un graphe de croyances privé $B_i(t)$. Si l'événement $e$ survient à l'instant $t$ sans que $i \in \text{Observers}(e)$, $e$ est cryptographiquement masqué ou omis de la fenêtre d'attention de $i$. Cela garantit mathématiquement l'intégrité des points de Schelling épistémiques (benchmark EAST) et empêche la contamination de savoir privé.

### INV-POL-03 : Architecture Double-Mémoire HMER contre l'Hallucination Multimodale
- **Règle absolue :** Lors de l'ingestion de signaux vidéo ou vocaux, aucune inférence psychologique ne peut être produite sans validation préalable des descripteurs perceptifs de bas niveau.
- **Implémentation :**
  1. *Extraction Déterministe :* Extraction des Unités d'Action Faciales (FACS/AU) et de la prosodie (fondamentale F0, jitter, énergie) via des modèles spécialisés légers (WavLM, OpenFace).
  2. *Mémoire d'Ancrage ($\mathcal{M}^A$) :* Les phrases d'observation objective sont gelées dans l'Anchor Memory avant tout appel au raisonnement d'abstraction.
  3. *Rectification Logit ($\lambda = 50$) :* Si l'évaluateur EHR détecte un conflit entre perception (ex. regard baissé, voix descendante) et inférence (ex. excitation/joie), le vecteur $\mathbf{d}_l$ supprime immédiatement les logits des attracteurs superficiels.

### INV-POL-04 : Neutralisation de la Sycophancie et Interdiction de l'Empathie Performative
- **Règle absolue :** Interdiction des formules de politesse thérapeutiques ou de compassion creuse non étayées par une attribution causale vérifiée.
- **Implémentation :**
  - Application d'un masque de logit négatif sur les n-grammes de consolation automatique (*"I'm deeply sorry for..."*, *"I understand how hard it is..."*) tant que l'évaluation OCC n'a pas validé la légitimité éthique et la désirabilité partagée de la situation.
  - Si l'utilisateur exprime une détresse découlant d'une action immorale ou destructrice, le système active la branche *Reproach* du modèle OCC et oriente le modèle vers une posture d'audit ferme et constructive plutôt que vers une réassurance complaisante.

### INV-POL-05 : Déduction Abductive Sociale par Filtrage Particulaire (Bayesian ToM / ThoughtTracing)
- **Règle absolue :** L'inférence des intentions cachées et des croyances rétrospectives (Backward Belief Inference de BigToM) ne doit jamais être confiée à une passe unique de Chain-of-Thought (CoT), vulnérable à l'effondrement de la pensée lente.
- **Implémentation :** Utilisation d'un algorithme de Monte Carlo Séquentiel (SMC / ThoughtTracing) hors contexte. Le système génère $K=5$ hypothèses d'états mentaux latents en langage naturel, les pondère selon la vraisemblance bayésienne de l'action observée $P(\text{Action} \mid \text{Belief}, \text{Desire})$, et réinjecte uniquement la particule de croyance de poids maximal dans la mémoire de travail de l'agent.
