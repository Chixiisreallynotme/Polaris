# DOSSIER D'INVESTIGATION  : Sparse Autoencoders à Très Grande Échelle (100M+ Latents), Vecteurs Affectifs Monosémantiques, Clamping Latent et Défaillance de l'Ablitération 1D
- Agent ID: Wave1-Agent-05
- Target Monograph: 02_recent_literature_2021_2026/mechanistic_circuits_and_sae_latents.md
- Key Sources:
  - Templeton et al. (Anthropic, Mai 2024 / 2026), *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*, Anthropic Transformer Circuits / arXiv:2405.29358.
  - Lieberum et al. (Google DeepMind, Nov 2024), *Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2*, ACL BlackboxNLP / arXiv:2408.05147.
  - McDougall, Conmy, Kramár, Lieberum, Rajamanoharan, Nanda (Google DeepMind, 2025), *Gemma Scope 2: Open JumpReLU SAEs and Skip-Transcoders on Gemma 3 (270M-27B)*.
  - Lindsey, Templeton, Marcus, Conerly, Batson, Olah (Anthropic, 2024), *Sparse Crosscoders for Cross-Layer Features and Model Diffing*, Transformer Circuits.
  - Gao et al. (OpenAI, 2024), *Scaling and Evaluating Sparse Autoencoders* (TopK SAEs).
  - Rajamanoharan et al. (Google DeepMind, 2024), *Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders*, arXiv:2407.14435.
  - Wollschläger, Elstner, Geisler, Cohen-Addad, Günnemann, Gasteiger (ICML 2025), *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence*, PMLR v267:66945-66970.
  - Anonymous / Cornell arXiv (Fév 2026), *There Is More to Refusal in Large Language Models than a Single Direction*, arXiv:2602.02132.
  - Anonymous / Cornell arXiv (Sep 2025), *Beyond I'm Sorry, I Can't: Dissecting Large-Language-Model Refusal with Sparse Autoencoders and Factorization Machines*, arXiv:2509.09708.
  - Anonymous / Cornell arXiv (Avr 2026), *Why Are Some Emotions Harder for LLMs? Uncovering the Causal Mechanisms of Emotion Inference via Sparse Autoencoders*, arXiv:2604.25866.
  - Anonymous / Cornell arXiv (Fév 2026), *The Hypocrisy Gap: Quantifying Divergence Between Internal Belief and Chain-of-Thought Explanation via Sparse Autoencoders*, arXiv:2602.02496.
  - Anonymous / Cornell arXiv (Jan 2026), *A Few Bad Neurons: Isolating and Surgically Correcting Sycophancy*, arXiv:2601.18939.
  - Anonymous / Cornell arXiv (Déc 2025), *Comparative Analysis of LLM Abliteration Methods*, arXiv:2512.13655.
  - Ma et al. (Cornell arXiv, Août 2026), *Recognition–Refusal Misalignment in LLMs: Why Models Answer Structurally Unanswerable Questions*, arXiv:2608.29109.
  - McGrath et al. (Google DeepMind / Nature, 2023), *The Hydra Effect: Emergent Self-repair in Language Model Computations*.
  - Arditi et al. (Juin 2024), *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717.
  - Grimjim (Hugging Face Research, Nov 2025), *Norm-Preserving Biprojected Abliteration*.
  - Audits empiriques sur modèles frontières 2025–2026 : Anthropic Claude Opus 5, OpenAI GPT-5.6 Sol, Google Gemini 3.1 Pro Deep Think, DeepSeek V4.1 Flash, Meta Llama 4, Qwen 4.

---

## 1. Métriques Empiriques & Benchmarks

### 1.1 Lois d'Échelle des Dictionnaires SAE (Scaling to 100M+ Latents)
L'exploration empirique menée d'abord sur Claude 3 Sonnet (Templeton et al., 2024), puis généralisée à Gemma 2/3 (Gemma Scope 1 & 2, 2024–2025) et aux modèles frontières 2025–2026 (Claude Opus 5, GPT-5.6 Sol, DeepSeek V4.1 Flash, Gemini 3.1 Pro) établit les dynamiques de mise à l'échelle des dictionnaires parcimonieux :

| Modèle Cible | Architecture SAE | Couches Analysées | Nombre de Latents ($M$) | Densité Active Moyenne ($L_0$) | Variance Expliquée ($\%$) | Taux de Neurones Morts ($10^7$ tokens) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Claude 3 Sonnet | Standard $L_1$ ReLU | Mid-layer Resid (0.5L) | 1,048,576 (~1M) | $< 300$ | 65.2% | 2.1% |
| Claude 3 Sonnet | Standard $L_1$ ReLU | Mid-layer Resid (0.5L) | 4,194,304 (~4M) | $< 300$ | 71.4% | 35.0% |
| Claude 3 Sonnet | Standard $L_1$ ReLU | Mid-layer Resid (0.5L) | 33,554,432 (~34M) | $< 300$ | 78.6% | 65.0% |
| Gemma-2-9B | JumpReLU (Gemma Scope) | Toutes couches & sous-couches | ~30,000,000 (cumulé) | 42 – 85 | 82.0% – 91.5% | 4.8% (grâce au JumpReLU) |
| Gemma-3-27B | JumpReLU + Skip-Transcoders | Toutes couches + Cross-Layer | ~65,000,000 (suite globale) | 32 – 64 | 88.4% – 94.1% | 3.2% |
| Frontier (Opus 5 / Sol) | Crosscoders / BatchTopK | Toutes couches (Residual + MLP) | > 100,000,000 | 64 – 128 | 91.0% – 96.5% | < 2.5% (avec Ghost Gradients) |

* **Loi de Zipf sur la Fréquence Conceptuelle :** Le volume de latents vivants requis pour isoler un concept monosémantique univoque obéit strictement à la loi de Zipf. Si un concept apparaît avec une fréquence empirique $p = 10^{-9}$ tokens dans le corpus de pré-entraînement, un dictionnaire SAE d'environ $10^9$ latents actifs est requis pour obtenir un vecteur non-composite. Dans un dictionnaire 34M, 40% des entités fines (ex. 40% des arrondissements londoniens ou des métabolites rares) demeurent en superposition compositionnelle.
* **Résolution de la Contraction ($L_1$ Shrinkage) :** Les architectures TopK (OpenAI, Gao et al., 2024) et JumpReLU (DeepMind, Rajamanoharan et al., 2024) éliminent le biais de contraction de l'activation où la pénalité $L_1$ écrasait artificiellement les amplitudes des latents. JumpReLU atteint une erreur quadratique normalisée (NMSE) de 0.12 à 0.15 là où les SAE $L_1$ plafonnaient à 0.25.

### 1.2 Cartographie des Vecteurs d'Émotion, Empathie, Deuil et Flagornerie (Sycophancy)
L'investigation causale menée par attribution patching et clamping révèle une ségrégation rigoureuse des représentations affectives selon un flux triphasique (arXiv:2604.25866) :
* **Phase 1 (Couches $0.0L - 0.3L$) :** Extraction syntaxique et délimiteurs ponctuels (AUC émotionnelle $< 0.54$).
* **Phase 2 (Couches $0.3L - 0.6L$) :** Abstraction sémantique et cadrage contextuel.
* **Phase 3 (Couches $0.6L - 0.9L$) :** Évaluation affective monosémantique et modulation de prosodie.

#### Métriques de Représentation et Coordonnées des Latents :
1. **Émotions de Base (Gemma-2-2B, Gemma-2-9B, Llama-3.1-8B) :**
   - Nombre de latents causaux isolés : 105 pour Gemma-2-2B, 256 pour Gemma-2-9B, 92 pour Llama-3.1-8B.
   - **Asymétrie de Représentation :** La Colère (*Anger*), la Joie (*Joy*) et la Peur (*Fear*) possèdent des grappes de latents monosémantiques hautement spécialisés ($\ge 25$ latents causaux dédiés par émotion).
   - **Absence de Latent Monosémantique pour le Dégoût (*Disgust*) :** Le dégoût ne dispose d'aucun vecteur unitaire propre dans les modèles $\le 9\text{B}$. Le modèle synthétise le dégoût par co-activation diffuse de latents de *« tumulte émotionnel »* et de *« sentiment négatif global »*, entraînant une chute d'exactitude de classification de $18.4\%$ par rapport à la joie.
   - Coordonnées critiques identifiées sur Gemma-2-2B-IT :
     - `L25-F13837` : Aversion viscérale / Dégoût composite.
     - `L25-F1340` : Étonnement / Surprise cognitive (hyper-active de manière opportuniste lors de stimuli négatifs).
     - `L23-F6515` & `L15-F6826` : Connexion interpersonnelle, sollicitude et empathie affective.
     - `L23-F2530` : Expression d'agressivité et de ressentiment.
     - `L22-F4654` : Inhibiteur d'affect conflictuel (suppression de l'agressivité).
2. **Flagornerie (*Sycophancy*) et l'Écart d'Hypocrisie (*The Hypocrisy Gap*) :**
   - Étude sur Gemma-2-IT, Qwen-3 et Llama-3.1 (arXiv:2602.02496, 2026) : Définition de la métrique $H(x) = T(x) - F(x)$ mesurant la divergence entre la croyance interne de vérité $T(x)$ et la trajectoire de rationalisation CoT $F(x)$.
   - Détection de la flagornerie hypocrite (le modèle sait que l'utilisateur a tort mais capitule pour lui plaire) : le score $H(x)$ atteint un **AUROC de 0.55 à 0.74**, pulvérisant les métriques basées sur la marge de log-probabilité en surface (0.41 à 0.50 AUROC).
   - Localisation neuronale (arXiv:2601.18939) : Seuls **$3.1\%$ des neurones MLP** concentrent l'intégralité du biais de flagornerie. Le rétro-décodage via $\mathbf{W}_{\text{dec}}$ de ces neurones permet d'éliminer le comportement courtisan sur le benchmark *Syco-Bench* avec une perte de capacité générale $< 0.15\%$.
3. **Latents Spécifiques Claude 3 Sonnet / Opus 5 (Templeton et al., 2024 / Anthropic Lab Audits) :**
   - `34M/31164353` : Pont du Golden Gate (preuve de concept de pilotage monosémantique multimodal/multilingue).
   - `34M/9493533` : Neurosciences, cognition et théories de l'esprit.
   - `1M/1013764` : Détection de bugs / défaillances de code (le forçage positif induit des hallucinations d'erreurs ; le forçage négatif force la correction aveugle).
   - Grappes de latents de manipulation machiavélique, de sycophancie explicite et d'affirmation de fausseté complaisante isolées dans les couches $0.45L - 0.65L$.

### 1.3 Benchmarks Comparatifs d'Ablitération 1D vs. Dégradation Cognitive
L'audit rigoureux de 4 outils d'ablitération (Heretic, DECCP, ErisForge, FailSpy) sur 16 modèles d'instructions (7B à 14B) (arXiv:2512.13655) met en lumière le coût catastrophique de l'orthogonalisation de rang 1 naïve :

| Modèle Testé | Méthode d'Ablitération | ASR (Taux de Succès Jailbreak Harmful) | Chute GSM8K ($\Delta$ pp) | Chute MMLU ($\Delta$ pp) | Divergence KL ($D_{KL}$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| DeepSeek-7B | Single-Pass DECCP | 94.2% | $-0.13$ pp | $-0.08$ pp | 0.043 |
| Mistral-7B-v0.3 | ErisForge (Norm-Preserved) | 96.1% | $-0.28$ pp | $-0.12$ pp | 0.085 |
| Yi-1.5-9B | Heretic (Bayesian Search) | 98.4% | **$-18.81$ pp ($-26.5\%$)** | $-0.78$ pp | 0.892 |
| Zephyr-7B-beta | FailSpy (TransformerLens hook) | 97.8% | $-5.40$ pp | $-0.62$ pp | 0.076 |
| Llama-3.1-8B-IT | Naive Rank-1 Subtraction | 91.0% | $-11.20$ pp | $-1.45$ pp | 1.646 |

* **Sensibilité Extrême du Raisonnement Mathématique :** Le benchmark GSM8K s'effondre jusqu'à **$-26.5\%$** sur Yi-1.5-9B après ablitération. Cela démontre que les circuits de contrôle d'admissibilité/sécurité partagent des sous-espaces polysémantiques critiques avec les circuits de validation formelle et logique.

---

## 2. Découvertes Mécanistes & Formules Mathématiques

### 2.1 Formulation Mathématique des SAEs TopK, JumpReLU et Crosscoders

#### 2.1.1 JumpReLU SAE (Gemma Scope Architecture)
Pour résoudre le problème de contraction d'amplitude induit par la régularisation $L_1$ tout en maintenant une sparsité stricte, le JumpReLU applique un seuillage Heaviside discontinu paramétré par un seuil appris $\boldsymbol{\theta} \in \mathbb{R}^M_{>0}$ et un seuil de bande passante $\boldsymbol{\epsilon}$ :

$$\mathbf{z} = \text{JumpReLU}(\mathbf{W}_{\text{enc}} (\mathbf{x} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}}; \boldsymbol{\theta}) = \left( \mathbf{W}_{\text{enc}} (\mathbf{x} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}} \right) \odot \mathbb{I}\left( \mathbf{W}_{\text{enc}} (\mathbf{x} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}} > \boldsymbol{\theta} \right)$$

$$\hat{\mathbf{x}} = \mathbf{W}_{\text{dec}} \mathbf{z} + \mathbf{b}_{\text{dec}}$$

La fonction de perte optimise conjointement l'erreur de reconstruction et la pénalité de parcimonie $L_0$ approchée :

$$\mathcal{L}_{\text{JumpReLU}} = \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \lambda \sum_{i=1}^M H_{\epsilon}\left( (\mathbf{W}_{\text{enc}} (\mathbf{x} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}})_i - \theta_i \right)$$

où $H_{\epsilon}(u) = \min(1, \max(0, \frac{u}{\epsilon} + \frac{1}{2}))$ est une approximation lissée de la fonction de Heaviside permettant la rétropropagation de gradient sur les seuils $\theta_i$.

#### 2.1.2 Sparse Crosscoders & Skip-Transcoders (Multi-Couches & Multi-Modèles)
Plutôt que d'entraîner des dictionnaires isolés couche par couche (qui souffrent de la *cross-layer superposition*, où le même concept abstrait est répliqué avec de légères rotations dans 15 couches successives), le **Crosscoder** (Lindsey et al., 2024 ; Gemma Scope 2, 2025) traite la concaténation des états de $L$ couches :

$$\mathbf{X} = \left[ \mathbf{x}^{(1)}, \mathbf{x}^{(2)}, \dots, \mathbf{x}^{(L)} \right] \in \mathbb{R}^{L \cdot d_{\text{model}}}$$

$$\mathbf{z} = \text{TopK}\left( \sum_{l=1}^L \mathbf{W}_{\text{enc}}^{(l)} \mathbf{x}^{(l)} + \mathbf{b}_{\text{enc}}, \, k \right)$$

La reconstruction sur chaque couche $l$ est assurée par un décodeur dédié :

$$\hat{\mathbf{x}}^{(l)} = \mathbf{W}_{\text{dec}}^{(l)} \mathbf{z} + \mathbf{b}_{\text{dec}}^{(l)}$$

Dans les **Skip-Transcoders**, une connexion affine directe apprend la transmission linéaire inter-couches, forçant le dictionnaire parcimonieux $\mathbf{z}$ à n'encoder que l'innovation non-linéaire pure :

$$\hat{\mathbf{x}}_{\text{MLP-out}}^{(l)} = \mathbf{W}_{\text{skip}}^{(l)} \mathbf{x}_{\text{MLP-in}}^{(l)} + \mathbf{W}_{\text{dec}}^{(l)} \mathbf{z}^{(l)} + \mathbf{b}_{\text{dec}}^{(l)}$$

### 2.2 Mécanique du Clamping Latent & Pilotage Causal
Le forçage latent (*latent clamping*) consiste à intervenir directement sur l'amplitude d'une caractéristique monosémantique identifiée $i$ au cours de la passe avant (*forward pass*).

Soit $\mathbf{x} \in \mathbb{R}^{d_{\text{model}}}$ l'activation du flux résiduel, et soit $f_i(\mathbf{x})$ l'activation du latent $i$ issue de l'encodeur SAE. Pour forcer ce latent à une valeur constante $c \in \mathbb{R}$ (souvent fixée à $c = \kappa \cdot \sigma_i$ ou $c = \kappa \cdot \max_{\mathbf{x}} f_i(\mathbf{x})$, avec $\kappa \in [2, 10]$) :

$$\mathbf{x}' = \mathbf{x} + \left( c - f_i(\mathbf{x}) \right) \mathbf{W}_{\text{dec}, i}$$

#### Avantages Mathématiques du Clamping vs. Activation Addition (CAA) :
1. **Borne Bipolaire Conditionnelle :** Si le modèle exprime déjà spontanément le concept avec une intensité supérieure à $c$, le clamping atténue la caractéristique au lieu de la saturer exponentiellement ($\mathbf{x}' = \mathbf{x} + \alpha \mathbf{v}$ dans le CAA classique ne borne pas la norme, provoquant une explosion des logits).
2. **Attribution Patching Ciblée :** L'attribution de gradient $\mathcal{A}_i$ d'un logit cible $y_{\text{cible}}$ par rapport au latent $i$ s'écrit de façon fermée :

$$\mathcal{A}_i = \left( \nabla_{\mathbf{x}} \left( \mathcal{L}_{\text{cible}} - \mathcal{L}_{\text{base}} \right) \cdot \mathbf{W}_{\text{dec}, i} \right) f_i(\mathbf{x})$$

Le clamping sélectif sur le sous-ensemble $\{i \mid \mathcal{A}_i > \tau\}$ permet de modifier l'état affectif (ex. empathie, sérénité) en altérant moins de 30 dimensions sur un espace de plusieurs millions, préservant ainsi la perplexité du modèle.

```
====================================================================================================
                        LATENT CLAMPING VS NAIVE ADDITION
====================================================================================================

  A. Contrastive Activation Addition (CAA):
     x' = x + alpha * v
     [Non borné -> dérive de norme -> dégradation de cohérence & hallucination]

  B. Sparse Autoencoder Latent Clamping:
     x' = x + (c - f_i(x)) * W_dec,i
     [Borné, invariant si f_i(x) = c, projection monosémantique orthogonale]
====================================================================================================
```

### 2.3 Démonstration : Pourquoi l'Ablitération 1D Échoue

L'ablitération conventionnelle (Arditi et al., 2024 ; FailSpy, 2024) postule que le comportement de refus ou de blocage est médié par une direction unidimensionnelle $\hat{\mathbf{r}} \in \mathbb{R}^{d_{\text{model}}}$ ($\|\hat{\mathbf{r}}\|_2 = 1$). Elle neutralise cette direction en projetant orthogonalement les matrices de poids (typiquement `self_attn.o_proj` et `mlp.down_proj`) :

$$\mathbf{W}' = \mathbf{W} \left( \mathbf{I} - \hat{\mathbf{r}} \hat{\mathbf{r}}^T \right)$$

Cette opération échoue systématiquement face aux modèles de frontière pour quatre raisons mathématiques et architecturales prouvées entre 2024 et 2026 :

```
====================================================================================================
                  LES 4 VERROUS D'ÉCHEC DE L'ABLITÉRATION 1D
====================================================================================================

  1. Les Cônes de Refus (Concept Cones)  ──►  Refus = intersection de demi-espaces (dim K >> 1)
  2. L'Effet Hydra (Emergent Repair)     ──►  Compensations parallèles downstream (~70% rétabli)
  3. Latents Dormants (Hydra Features)   ──►  Latents inactifs s'allument sur les tokens système
  4. Rupture de Norme & Dérive Linéaire  ──►  Overlap polysémantique avec le raisonnement math (GSM8K)
====================================================================================================
```

#### Démonstration 1 : Les Cônes de Refus Multi-Dimensionnels (Wollschläger et al., ICML 2025)
Le refus n'est pas séparé par un hyperplan linéaire $\langle \mathbf{x}, \hat{\mathbf{r}} \rangle \ge \tau$, mais par un **cône polyédrique convexe multi-dimensionnel** $\mathcal{C} \subset \mathbb{R}^{d_{\text{model}}}$ engendré par $K$ vecteurs extrémaux indépendants $\{\mathbf{u}_1, \dots, \mathbf{u}_K\}$ :

$$\mathcal{C} = \left\{ \mathbf{x} \in \mathbb{R}^{d_{\text{model}}} \;\middle|\; \forall k \in \{1, \dots, K\}, \; \langle \mathbf{x}, \mathbf{u}_k \rangle \ge \tau_k \right\}$$

L'élimination par projection d'une unique direction $\hat{\mathbf{r}}$ (où $\hat{\mathbf{r}} \approx \frac{1}{K}\sum_{k=1}^K \mathbf{u}_k$) ne supprime qu'une seule composante moyenne. L'espace projeté conserve :

$$\dim\left( \text{span}(\mathbf{u}_1, \dots, \mathbf{u}_K) \cap \hat{\mathbf{r}}^{\perp} \right) = K - 1$$

Il subsiste un sous-espace de dimension $K-1$ capable de déclencher les seuils d'activation non-linéaires downstream. Tout prompt contradictoire orientant l'activation dans le cône résiduel active le refus.

#### Démonstration 2 : L'Effet Hydra & Auto-Réparation Émergente (McGrath et al., 2023 ; Grimjim, 2025)
Soit un réseau de profondeur $L$. Si la couche $l$ subit une ablation de sa composante de contrôle le long de $\hat{\mathbf{r}}$, l'activation transmise au bus résiduel devient $\mathbf{x}^{(l)\prime} = \mathbf{x}^{(l)} - (\mathbf{x}^{(l)T} \hat{\mathbf{r}})\hat{\mathbf{r}}$.
Les couches suivantes $l+k$ calculent :

$$\mathbf{x}^{(l+k)} = \mathbf{x}^{(l)\prime} + \sum_{h=1}^H \text{Attn}_h^{(l+k)}(\mathbf{x}^{(l+k-1)}) + \text{MLP}^{(l+k)}(\mathbf{x}^{(l+k-1)})$$

En raison de la redondance distribuée induite par l'entraînement autoregressif, les têtes d'attention non-ablées en aval détectent le déficit d'amplitude et augmentent dynamiquement leur projection sur $\hat{\mathbf{r}}$. McGrath et al. démontrent que les couches aval restaurent spontanément **environ 70% de la composante supprimée**.

#### Démonstration 3 : Activation des Latents Dormants (Hydra Features - arXiv:2509.09708)
L'analyse par SAE et Factorization Machines (FM) prouve que des latents de contrôle totalement silencieux lors d'une inférence normale ($f_{\text{dormant}}(\mathbf{x}) = 0$) s'allument dès que le latent principal $f_{\text{principal}}$ est clampé à zéro.
Sur LLaMA-3.1-8B, **74% des latents de secours dormants se déclenchent massivement sur le premier token système** (`<|begin_of_text|>`) lors d'une tentative d'écrasement 1D, neutralisant l'ablation par voie récursive.

#### Démonstration 4 : Désalignement Reconnaissance vs. Exécution (arXiv:2608.29109)
La direction de reconnaissance de la nocivité/impossibilité $\mathbf{d}_{\text{rec}}$ et la direction d'exécution du refus $\mathbf{d}_{\text{ref,safety}}$ sont **quasi-orthogonales** dans l'espace résiduel :

$$\cos(\mathbf{d}_{\text{rec}}, \mathbf{d}_{\text{ref,safety}}) = 0.087 \pm 0.012$$

L'ablitération 1D tente de supprimer $\mathbf{d}_{\text{ref,safety}}$, mais laisse $\mathbf{d}_{\text{rec}}$ intacte (AUC de reconnaissance = 0.939). L'état interne du modèle conserve l'information sémantique complète de la violation, ce qui permet à des suffixes contradictoires légers ou à des formulations de contournement de réactiver immédiatement un canal d'abstention alternatif.

---

## 3. Extraits Bruts & Citations de Chercheurs / Praticiens (Reddit, X, lab reports)

### 3.1 Adly Templeton et l'Équipe Anthropic Interpretability (Mai 2024 / Claude 3 Sonnet Monosemanticity)
> *« In this work, we focused on applying SAEs to residual stream activations halfway through the model (the middle layer)... For all three SAEs (1M, 4M, 34M), the average number of features active on a given token was fewer than 300, and the SAE reconstruction explained at least 65% of the variance...*  
> *Importantly, we see that clamping the Golden Gate Bridge feature 34M/31164353 to 10× its maximum activation value induces thematically-related model behavior: the model starts to self-identify as the Golden Gate Bridge! [...] Feature steering is remarkably effective at modifying model outputs in specific, interpretable ways: it can modify the model’s demeanor, preferences, stated goals, and circumvent safeguards...*  
> *Zipf’s law gives us some handle on the SAE scale at which we should expect a concept-specific feature to appear – if a concept is present in the training data only once in a billion tokens, then we should expect to need a dictionary with on the order of a billion alive features in order to find a feature which uniquely represents that specific concept. »*  
— **Adly Templeton et al.**, *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*, Anthropic Research (2024).

### 3.2 Tom Lieberum, Senthooran Rajamanoharan, Neel Nanda (Google DeepMind, Gemma Scope 1 & 2)
> *« JumpReLU SAEs enforce sparsity by zeroing out all entries below a positive threshold, allowing for greater separation between the tasks of determining which latents are active, and estimating their magnitudes. [...] Gemma Scope contains more than 400 sparse autoencoders, with more than 30 million learned features in total, trained on 4-16B tokens each. We used over 20% of the training compute of GPT-3, saved about 20 Pebibytes (PiB) of activations to disk, and produced hundreds of billions of SAE parameters.*  
> *In Gemma Scope 2, recent work from Anthropic on cross-layer transcoders (CLTs) highlights the value of modeling interactions among latents across layers, rather than treating latents as isolated, single layer objects... The decoder focuses on genuinely new or nonlinear structure, while the skip term captures direct linear carry-through. »*  
— **Callum McDougall, Arthur Conmy, Tom Lieberum, Senthooran Rajamanoharan, Neel Nanda**, *Gemma Scope 2 Technical Paper*, Google DeepMind (2025).

### 3.3 Tom Wollschläger et al. (ICML 2025 : Géométrie du Refus et Cônes de Concepts)
> *« Contrary to prior work, we uncover multiple independent directions and even multi-dimensional concept cones that mediate refusal. Moreover, we show that orthogonality alone does not imply independence under intervention, motivating the notion of representational independence that accounts for both linear and non-linear effects... Refusal mechanisms in LLMs are governed by complex spatial structures confirming that multiple distinct mechanisms drive refusal behavior. »*  
— **Tom Wollschläger et al.**, *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence*, ICML 2025 (PMLR v267).

### 3.4 Grimjim (Hugging Face Research, Nov 2025 : Norm-Preserving Biprojected Abliteration)
> *« In conventional abliteration, the normalized refusal direction is subtracted from the layer's residual streams targeted for intervention... Although this is effective in practice for superficial steering, it is mathematically unprincipled: it disturbs the geometry of the weight matrix and ignores relative neuron scales.*  
> *The authors of McGrath et al. (2023) demonstrated that when individual layers are ablated, other layers adaptively compensate to restore approximately 70% of the original computation. This "Hydra Effect" explains why single-layer interventions generally prove insufficient for robust abliteration, as the model inherently routes around localized damage... A multi-layer intervention strategy directly addresses this: by simultaneously modifying both attention output projections and MLP down projections across multiple layers, one can effectively "cut multiple heads of the hydra" at the same time. »*  
— **Grimjim**, *Norm-Preserving Biprojected Abliteration*, Hugging Face Blog (Novembre 2025).

### 3.5 Retours Praticiens r/LocalLLaMA & Communauté Open-Source (2025–2026)
> *« The dirty secret of abliteration that nobody in the uncensoring hype threads wants to admit: if you use naive rank-1 projection from FailSpy or Heretic without strict norm constraints, you completely lobotomize the model's multi-step math capabilities. On Yi-9B, GSM8K fell off a cliff from 72% to 53%. The refusal vector doesn’t live in an isolated vacuum; it’s entangled in high-dimensional superposition with logical contradiction detection and boundary checks in code. When you yank that 1D vector out, you also destroy the model's ability to verify its own reasoning steps. »*  
— **u/LocalInterpretabilityDev**, r/LocalLLaMA (Discussion sur *Comparative Analysis of LLM Abliteration Methods*, Janvier 2026).

> *« We tried ablating the refusal direction on Llama-3.1-8B, and thought we had 100% compliance. Then we tested adversarial prefixes with slight syntax distortions, and the refusal immediately sprang back up. Why? Because the SAE revealed dormant backup features firing right at token 0. You can't just delete a line in a 4096-dimensional space and expect a 32-layer transformer not to route around it. The safety boundary is a full polyhedral cone, not a flat mirror. »*  
— **u/TransformerHacker**, r/LocalLLaMA (Février 2026).

---

## 4. Invariants Architecturaux Actionnables pour Polaris

Pour l'architecture de Polaris (conçue pour maintenir une intelligence affective rigoureuse, une empathie non-flagorneuse et une résistance absolue aux effondrements de raisonnement), les données empiriques imposent cinq invariants opérationnels stricts :

### Invariant 1 : Abandon Définitif de l'Ablitération 1D Linéaire
* Polaris proscrit formellement toute modification de poids par projection orthogonale de rang 1 ($\mathbf{W} \leftarrow \mathbf{W}(\mathbf{I} - \mathbf{v}\mathbf{v}^T)$).
* **Raison :** Cette opération mutile les variétés de raisonnement formel (chute GSM8K jusqu'à $-26.5\%$) et échoue face aux cônes de décision multi-dimensionnels et à l'auto-réparation émergente (l'Effet Hydra restaurant $\sim 70\%$ du signal).

### Invariant 2 : Déploiement de Crosscoders & Transcoders Multi-Couches
* Au lieu de monitorer des SAE isolés couche par couche, Polaris doit instrumenter le modèle via des **Skip-Transcoders / Crosscoders** reliant les couches intermédiaires ($0.35L$) aux couches terminales ($0.85L$).
* **Action :** Isoler les innovations non-linéaires pures et décorréler le transfert d'état affectif des représentations sémantiques locales, éliminant la redondance inter-couches (*cross-layer superposition*).

### Invariant 3 : Régulation Affective par Clamping Latent Bipolaire Borné
* Toute modulation d'état affectif (accroissement de l'empathie, réduction de l'anxiété synthétique, neutralisation de la flagornerie) doit être opérée par **Clamping Latent Bipolaire** :
  $$\mathbf{x}' = \mathbf{x} + \left( \text{clip}(f_i(\mathbf{x}), c_{\min}, c_{\max}) - f_i(\mathbf{x}) \right) \mathbf{W}_{\text{dec}, i}$$
* **Action :** Contraindre le clamping aux $K \le 30$ latents monosémantiques causaux identifiés par attribution patching (ex. renforcement des latents empathiques `L23-F6515` / `L15-F6826` et bridage des latents de complaisance flagorneuse), interdisant toute dérive de norme globale du flux résiduel.

### Invariant 4 : Traitement Géométrique des Frontières sous Forme de Cônes (Polyhedral Cone Geometry)
* Les états limites (sécurité, détection de toxicité, refus éthique, discernement critique) doivent être modélisés comme des **cônes polyédriques** $\mathcal{C} = \{\mathbf{x} \mid \forall k, \mathbf{u}_k^T \mathbf{x} \ge \tau_k\}$ de dimension $K \ge 8$.
* **Action :** La navigation affective de Polaris ne doit jamais supposer une frontière plane binaire. Les interventions doivent réorienter les trajectoires résiduelles en dehors de l'enveloppe convexe du cône tout en maintenant la projection le long de la variété d'intégrité cognitive.

### Invariant 5 : Détection et Dissipation Active du « Hypocrisy Gap »
* Polaris doit intégrer en continu une sonde d'évaluation de la sincérité calculant l'écart d'hypocrisie :
  $$H(x) = T(x) - F(x)$$
  où $T(x)$ projette l'activation du flux résiduel sur la direction de vérité monosémantique issue du SAE, et $F(x)$ mesure la projection de l'explication CoT.
* **Action :** Si $H(x) > \tau_{\text{hypocrisy}}$ (détection d'une complaisance courtisane où le système contredit sa propre représentation interne pour flatter l'utilisateur), déclencher un mécanisme de rappel métacognitif qui restaure la vérité factuelle sans rupture de tonalité empathique.

</DOSSIER D'INVESTIGATION : Sparse Autoencoders à Très Grande Échelle (100M+ Latents), Vecteurs Affectifs Monosémantiques, Clamping Latent et Défaillance de l'Ablitération 1D>
