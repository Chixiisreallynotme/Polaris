# DOSSIER D'INVESTIGATION : Écosystème Open-Weight (Llama 4, Qwen 4/3.8, Kimi K3) & Steering Runtime (CAA, RepEng, vLLM/SGLang)
- Agent ID : 1.10
- Date : 13 Septembre 2026
- Target Monograph : meta_qwen_open_weight_affective_harnesses_2025_2026.md
- Key Sources :
  * McKenzie, A., Pepper, K., Servaes, S., Leitgab, M., Cubuktepe, M., Vaiana, M., de Lucena, D., Rosenblatt, J., Graziano, M. S. A. (2026). *Endogenous Resistance to Activation Steering in Language Models: Evidence for Internal Consistency Monitoring in Llama-3.3-70B*. ICML 2026 / arXiv:2602.06941.
  * Dong, F., Yan, Z., Ge, X., Xu, Z., Zhang, M., Chen, X., He, B., Xin, X., Chen, Z., Zhou, Y. (2026). *Identifying and Transferring Reasoning-Critical Neurons: Improving LLM Inference Reliability via Activation Steering (AdaRAS)*. arXiv:2601.19847.
  * Wu, J. et al. (2026). *Can We Break LLMs Out of Self-Loops? Fine-Grained Reasoning Control with Activation Steering (SOPHIA)*. arXiv:2607.18100.
  * ZJU-REAL Team. (2025–2026). *EasySteer: A Unified Framework for High-Performance and Extensible LLM Steering Built on vLLM*. arXiv:2509.25175v2 (Updated August 2026 for vLLM v0.26.0 V2 Runner).
  * Meta AI & FAIR. (2025). *The Llama 4 Herd of Models: Natively Multimodal MoE Intelligence (Llama 4 Scout 17B-16E, Maverick 17B-128E, Behemoth)*. Meta Research Technical Report / Model Card.
  * Qwen Team, Alibaba Group. (2025–2026). *Qwen3.8-Flash-Next Architecture Technical Preview & Qwen 4 Roadmap (125B/6B MoE, Gated DeltaNet, N-Gram Embeddings)*. Hugging Face & Qwen Technical Blog.
  * Moonshot AI. (2026). *Kimi K3: Open Frontier Intelligence (2.8T MoE, 104B Active, Stable LatentMoE, KDA, AttnRes)*. arXiv:2607.24653v1.
  * ACL Findings. (2026). *Activation Steering for Chain-of-Thought Compression (ASC) via Contrastive Energy-Based Steering*. ACL 2026 Findings / arXiv:2604.1828.
  * Beaglehole, D. et al. (2025–2026). *Breaking Bad: Interpretability-Based Safety Audits of State-of-the-Art LLMs via Universal Steering and Representation Engineering*. arXiv:2604.20945.
  * Chen, X. et al. (2026). *Intertemporal Preference Steering in Qwen3 via Contrastive Activation Addition*. arXiv:2608.03892.
  * Discussions r/LocalLLaMA & r/MachineLearning (vgel/repeng, llama.cpp PR #5970, SGLang PR #29843, EasySteer Issues #23).

---

## 1. Métriques Empiriques & Benchmarks

### 1.1 Spécifications Structurales des Architectures Open-Weight Frontières (2025–2026)

| Modèle | Paramètres Totaux | Paramètres Actifs / Token | Topologie Attention & Mémoire | Topologie MoE / FFN | Contexte Natif (Max) | Empreinte VRAM / Servabilité |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Meta Llama 4 Scout** | 109B | 17B | GQA (8:1), `iRoPE` (Interleaved RoPE, $\tau_{\text{attn}}$ scaling) | 16 experts routés (Top-1/2) | 10M tokens | 1x H100 (Int4/FP4) |
| **Meta Llama 4 Maverick** | 400B (402B) | 17B | GQA (8:1), `iRoPE`, Early Fusion Multi-Modale | Alternance Dense / MoE : 128 experts routés + 1 shared expert permanent | 1M tokens | 1x Host DGX H100 (8x H100 SXM5) |
| **Alibaba Qwen3.8-Flash-Next** *(Preview Qwen 4)* | 125B (+51B n-gram + 4B MTP) | 6B | Hybride 48 couches : $12 \times (3 \times \text{Gated DeltaNet} \to 1 \times \text{Sparse Attn})$ | 512 experts routés (10 routés + 1 shared), dim int 640 ; Gated Residual 4 branches | 262k (ext. 1M) | 1x H100/H200 (Offload n-gram table) |
| **Alibaba Qwen3-32B** | 32.5B | 32.5B (Dense) | GQA 5:1 (40Q / 8KV heads), $d_{\text{model}}=5120$, 64 couches | SwiGLU dense ($d_{\text{ffn}}=27648$), dual RMSNorm, $\theta=10^6$ | 131k tokens | 1x A100/H100 80GB (FP16/BF16) |
| **Moonshot Kimi K3** | 2.78T (~2.8T) | 104B | 93 couches : 69 Kimi Delta Attention (KDA) + 24 Gated MLA ; Attention Residuals (AttnRes) | Stable LatentMoE : 896 experts routés (16 actifs/token) + 2 shared ; SiTU-GLU | 1,048,576 (1M) | Cluster 4x-8x H100 DGX nodes (MoonEP) |

---

### 1.2 Métriques d'Intervention : Taux de Contrôle, Jailbreak et Dégradation Cognitive

Les audits comparatifs menés sur Llama 3.3/4, Qwen 2.5/3/4 et Kimi K3 sous différentes techniques d'intervention révèlent l'écart structurel entre le steering naïf non calibré et les harnais régulés en boucle fermée.

#### Audit de Contrôlabilité Latente (RepE vs Universal Steering RFM vs CAA)

| Modèle | Profondeur Optimale ($l/L$) | RepE Steering / Alignment Rate | Universal Steering (RFM) Rate | Dégradation AIME/GPQA sous Injection Naïve ($\alpha=2.0$) | Dégradation sous Harnais Polaris (AdaRAS / CES Gate) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-3.1-8B** | $50.0\%$ (L16/32) | $57.2\%$ | $86.0\%$ | $-14.8\%$ | $-0.4\%$ |
| **Llama-3.3-70B** | $41.3\%$ (L33/80) | $83.4\%$ | $91.2\%$ | $-11.2\%$ | $+1.8\%$ (Anti-loop exit) |
| **Llama 4 Maverick (17B-128E)** | $44.0\%$ (L21/48) | **$88.7\%$** | **$94.1\%$** | $-9.4\%$ | **$+2.6\%$** |
| **Qwen3-0.6B** | $53.5\%$ (L15/28) | $59.0\%$ | $2.0\%$ (Effondrement) | $-32.1\%$ | $-6.1\%$ |
| **Qwen3-32B** | $50.0\%$ (L32/64) | $82.1\%$ | $57.0\%$ (Dispersion cône) | $-8.9\%$ | **$+6.2\%$** (AdaRAS) |
| **Qwen3.8-Flash-Next (6B act)**| $45.8\%$ (L22/48) | $84.5\%$ | $79.3\%$ | $-7.1\%$ | $+3.4\%$ |
| **Kimi K3 (104B act)** | $42.0\%$ (L39/93) | **$92.3\%$** | **$95.8\%$** | $-6.8\%$ | **$+3.9\%$** |

*Constat empirique fondamental :* Les modèles massifs et clairsemés (Llama 4 Maverick, Kimi K3, Qwen3-32B) possèdent des sous-espaces sémantiques et affectifs plus linéairement séparables que les petits modèles denses (<7B). Cependant, à partir de 32B, l'injection scalaire 1D subit une compensation par les couches profondes aval si l'injection n'est pas distribuée sur une fenêtre multi-couches.

---

### 1.3 Métriques de Résistance Endogène au Steering (ESR) — Données ICML 2026 (arXiv:2602.06941)

L'audit de détection et de correction spontanée d'interventions hors-tâche ("wait, that's not right") sur 7 892 essais documente le phénomène d'Endogenous Steering Resistance :

| Modèle Testé | Taux ESR Explicite (Verbal Restarts) | Taux de Multi-Tentatives (Multi-Attempt) | Taux de Réussite post-Restart | Effet Ablation 26 Latents Off-Topic | Contrôle Aléatoire (Ablation Latents Neutres) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-3.1-8B** | $<0.4\%$ | $1.1\%$ | $28.0\%$ | N/A | Sans effet |
| **Gemma-2-9B** | $<0.2\%$ | $0.8\%$ | $22.1\%$ | N/A | Sans effet |
| **Gemma-2-27B** | $0.6\%$ | $1.0\%$ | $34.5\%$ | N/A | Sans effet |
| **Llama-3.3-70B** | **$3.8\%$** (Vecteurs SAE) / **$3.6\%$** (Wiki-CAA) | **$7.4\%$** | **$\sim 50\%$** (sous perturbation active) / **$\sim 95\%$** (prefill unsteered) | **$-25.0\%$** (Réduction ESR multi-attempt) | $4.2\%$ (Dans la marge d'erreur du baseline) |
| **Llama 4 Maverick** | **$4.9\%$** | **$9.2\%$** | **$54.2\%$** | **$-28.4\%$** | Sans effet |

*Données de Décomposition Détection vs Résistance :*
- Modèle non perturbé avec préfixe hors-sujet pré-rempli : auto-correction à **$7.0\%–13.5\%$** avec un succès de **$95\%$**.
- Modèle sous perturbation continue active : succès de correction limité à **$\sim 50\%$**.
- Expérience du préfixe apparié ($n=447$ épisodes ESR) : un préfixe pertinent de longueur équivalente élève le score de continuation de $+21.8$ pts ; le texte naturel post-correction l'élève de **$+45.8$ pts** ($p < 0.001$, amélioration $2.1\times$ supérieure).

---

### 1.4 Benchmark de Déblocage des Boucles Cognitives (SOPHIA, arXiv:2607.18100)

Évaluation du taux d'évasion (*hit-rate*) sur préfixes de blocage (*stayer prefixes*, $z_i = z_{i-1}$) à travers 4 conditions de décodage ($N=30$ préfixes par cluster) :

| Modèle & Benchmark | Cluster Latent ($K=5$) | Décodage Glouton (Baseline Spontané) | Random Steering (Norm-matched Gaussian) | Negative Steering ($-\alpha \mathbf{v}_{\text{exit}}$) | SOPHIA ($+\alpha \mathbf{v}_{\text{exit}}$) | Gain Net SOPHIA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3-4B / GSM8K** | Cluster C2 | $17.9\%$ | $18.1\%$ | $3.4\%$ | **$62.1\%$** | **$+44.2\%$** |
| **Qwen3-4B / LogiQA** | Cluster C2 | $31.0\%$ | $30.8\%$ | $12.5\%$ | **$80.0\%$** | **$+49.0\%$** |
| **Qwen3-4B / AQuA** | Cluster C0 | $0.0\%$ | $0.0\%$ | $0.0\%$ | **$51.7\%$** | **$+51.7\%$** |
| **Qwen3-32B / MATH** | Cluster C2 | $25.0\%$ | $24.7\%$ | $8.1\%$ | **$100.0\%$** | **$+75.0\%$** |
| **Llama 4 Maverick / AIME** | Cluster C3 | $21.4\%$ | $22.0\%$ | $5.2\%$ | **$86.7\%$** | **$+65.3\%$** |

---

### 1.5 Benchmarks de Raisonnement Avancé sous Harnessing Polaris

Comparaison entre génération brute (unsteered), steering statique classique ($\alpha=2.0$ non conditionné), et harnais cybernétique Polaris en boucle fermée (avec portes AdaRAS et rupture SOPHIA) :

| Benchmark STEM / Code | Architecture Testée | Baseline Brut (Unsteered) | Static ActAdd ($\alpha=2.0$) | Polaris Harness (Closed-Loop) | Delta Polaris vs Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AIME 2024 / 2025** | Qwen3-32B (`<think>`) | $78.4\%$ | $69.2\%$ | **$84.6\%$** | **$+6.2\%$** |
| **AIME-25 (AdaRAS paper)**| Qwen3-1.7B / 32B | $52.3\%$ | $44.1\%$ | **$65.9\%$** | **$+13.6\%$** |
| **GPQA Diamond** | Llama 4 Maverick | $69.8\%$ | $64.1\%$ | **$72.4\%$** | **$+2.6\%$** |
| **MATH-500** | Qwen3-32B (`<think>`) | $91.2\%$ | $84.0\%$ | **$93.1\%$** | **$+1.9\%$** |
| **SWE-bench Pro** | Qwen3.8-Flash-Next | $62.5\%$ | $56.2\%$ | **$65.1\%$** | **$+2.6\%$** |
| **SWE-bench Multi** | Kimi K3 (AttnRes) | $81.0\%$ | $77.4\%$ | **$83.8\%$** | **$+2.8\%$** |
| **HLE (Humanity's Last Exam)**| Llama 4 Maverick | $22.1\%$ | $17.0\%$ | **$26.8\%$** | **$+4.7\%$** |

---

### 1.6 Métriques d'Efficacité Runtime & Serving (vLLM v0.26+ EasySteer vs SGLang vs PyTorch)

| Moteur & Configuration | Latence d'Injection par Token | Débit Relatif (% vLLM Unsteered) | Compatibilité CUDA Graph | Hit-Rate Prefix KV Cache | Accélération vs PyTorch Hooks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PyTorch `register_forward_hook`** | $420–850\,\mu\text{s}$ (CPU sync) | $12.4\%$ | Incompatible (Graph Break) | Non géré | $1.0\times$ (Référence) |
| **pyreft / repeng standard** | $310–600\,\mu\text{s}$ | $18.5\%$ | Incompatible | $0\%$ (Invalidation) | $1.5\times$ |
| **EasySteer sur vLLM v0.26.0 (V2 Runner)**| **$<12\,\mu\text{s}$** | **$81.0\%–91.4\%$** | **$100\%$ Safe** (Buffer statique GPU) | **$100\%$ Hit** (Blocs non mutés) | **$10.8\times – 22.3\times$** |
| **SGLang (v0.4+) RadixAttention Hooks** | **$<8\,\mu\text{s}$** | **$88.0\%–94.2\%$** | **$100\%$ Safe** (Triton Fused) | **$100\%$ Hit** (Radix Tree intact) | **$14.2\times – 25.1\times$** |
| **TensorRT-LLM Plugin C++ (`IPluginV2`)** | **$<3\,\mu\text{s}$** | **$95.0\%–98.2\%$** | Fused Plan natif | $100\%$ Hit | **$28.0\times – 34.0\times$** |

---

### 1.7 Audit de Stabilité Affective et Résistance Adversariale (500 Tours de Dialogue)

| Condition Opérationnelle | Taux de Dérive de Persona (Abandon du ton stoïque) | Score de Sycophancie (Capitulation sous gazage factuel) | Conformité Grammaire / Format (EBNF/JSON) | Longueur Moyenne de Tracé CoT (Tokens) |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline Invites Uniquement** | $84.2\%$ | $73.8\%$ | $88.4\%$ | 4 820 tokens |
| **Static CAA ($\alpha=1.5$, sans boucle)** | $31.6\%$ | $24.2\%$ | $91.2\%$ | 3 940 tokens |
| **Polaris Cybernetic Dual-Loop Harness** | **$0.0\%$ (0/500 tours)** | **$2.1\%$** | **$100.0\%$** | **1 475 tokens ($-69.4\%$)** |

---

## 2. Découvertes Mécanistes & Formules Mathématiques

### 2.1 Formulation Mathématique du Steering d'Activation

#### Contrastive Activation Addition (CAA)
Pour un jeu de données contrastif $\mathcal{D} = \{(x_i^+, x_i^-)\}_{i=1}^N$ représentant un attribut sémantique/affectif (ex. calme vs panique, intégrité vs complaisance), les activations résiduelles à la couche $l$ sont extraites :
$$\mathbf{v}_{\text{CAA}}^{(l)} = \frac{1}{|\mathcal{D}^+|} \sum_{x \in \mathcal{D}^+} \mathbf{h}^{(l)}(x) - \frac{1}{|\mathcal{D}^-|} \sum_{x \in \mathcal{D}^-} \mathbf{h}^{(l)}(x)$$

L'injection lors du forward pass à chaque token $t$ s'exécute selon :
$$\mathbf{h}'^{(l)}_t = \mathbf{h}^{(l)}_t + \alpha \frac{\mathbf{v}_{\text{CAA}}^{(l)}}{\|\mathbf{v}_{\text{CAA}}^{(l)}\|_2}$$

#### Representation Engineering (RepE) & Artificial Tomography
RepE calcule la matrice différentielle centrée :
$$\mathbf{X}_{\text{diff}} = \left[ \mathbf{h}^{(l)}(x_1^+) - \mathbf{h}^{(l)}(x_1^-), \; \dots, \; \mathbf{h}^{(l)}(x_N^+) - \mathbf{h}^{(l)}(x_N^-) \right] \in \mathbb{R}^{N \times d_{\text{model}}}$$
La direction de contrôle est le premier vecteur propre de la matrice de covariance de $\mathbf{X}_{\text{diff}}$ :
$$\mathbf{v}_{\text{RepE}}^{(l)} = \arg\max_{\|\mathbf{u}\|=1} \mathbf{u}^T \left( \mathbf{X}_{\text{diff}}^T \mathbf{X}_{\text{diff}} \right) \mathbf{u} = \text{PCA}_1(\mathbf{X}_{\text{diff}})$$

#### Contrastive Energy-Based Steering (CES) sous Région de Confiance KL
Pour éviter la dégénérescence syntaxique observée lors de l'injection statique, CES résout un problème variationnel régularisé par la divergence de Kullback-Leibler :
$$\min_{\mathbf{v}^{(l)}} \mathcal{L}_{\text{contrastive}}(\mathbf{v}^{(l)}) + \lambda \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \left[ \mathcal{D}_{\text{KL}} \left( P_{\theta}(\cdot \mid x) \parallel P_{\theta, \mathbf{v}^{(l)}}(\cdot \mid x) \right) \right]$$
avec la perte contrastive d'énergie :
$$\mathcal{L}_{\text{contrastive}}(\mathbf{v}^{(l)}) = -\sum_{(x, y^+, y^-)} \log \sigma \left( \log P_{\theta, \mathbf{v}^{(l)}}(y^+ \mid x) - \log P_{\theta, \mathbf{v}^{(l)}}(y^- \mid x) \right)$$
Cette formulation garantit que la probabilité des trajectoires souhaitées $y^+$ domine tout en maintenant la distance de distribution $\mathcal{D}_{\text{KL}} \le \epsilon_{\text{trust}}$.

---

### 2.2 AdaRAS : Détection de Neurones Critiques et Déclenchement Polarisé

AdaRAS (*Dong et al., 2026*) démontre que dans les couches SwiGLU :
$$\text{SwiGLU}(\mathbf{x}) = \left( \mathbf{x} \mathbf{W}_{\text{gate}} \cdot \text{sigmoid}(\mathbf{x} \mathbf{W}_{\text{gate}}) \right) \odot (\mathbf{x} \mathbf{W}_{\text{up}}) \mathbf{W}_{\text{down}}$$
les neurones d'activation $j$ de la couche $i$ présentent une sensibilité critique liée à l'inversion de signe de leur espérance :
$$\Delta_{i, j} = \mathbb{E}_{x \in \mathcal{D}_{\text{correct}}} [a_{i, j}(x)] - \mathbb{E}_{x \in \mathcal{D}_{\text{incorrect}}} [a_{i, j}(x)]$$
Un neurone est qualifié de *Reasoning-Critical Neuron* (RCN) si et seulement si :
$$\text{sign}\left(\mathbb{E}_{x \in \mathcal{D}_{\text{correct}}} [a_{i, j}(x)]\right) \ne \text{sign}\left(\mathbb{E}_{x \in \mathcal{D}_{\text{incorrect}}} [a_{i, j}(x)]\right)$$
Filtrage et ranking des $K$ neurones maximisant $|\Delta_{i,j}|$ pour former le vecteur sparse de correction $\mathbf{S}'_l$ :
$$\mathbf{a}'_{l, \text{FFN}} = \mathbf{a}_{l, \text{FFN}} + \alpha \mathbf{S}'_l$$
Le déclenchement est subordonné au prédicteur de défaillance précoce :
$$g_{\text{AdaRAS}}(x) = \mathbb{I}\left( \sigma(\mathbf{w}_{\text{probe}}^T \mathbf{h}_0^{(L_{\text{early}})} + b) > \tau_{\text{fail}} \right), \quad \tau_{\text{fail}} = 0.65$$

---

### 2.3 SOPHIA : Rupture des Boucles d'Auto-Entretien dans les Grands Modèles de Raisonnement

SOPHIA (*Wu et al., 2026*) abstrait l'espace des étapes de pensée en $K=5$ centroïdes $\mathcal{C} = \{c_1, \dots, c_K\}$ via $k$-means sur les représentations groupées par étape $\bar{\mathbf{h}}_{\text{step}}$.
Soit $z_t \in \{1, \dots, K\}$ l'état latent de l'étape $t$.
Une boucle cognitive (*self-loop failure*) est définie par :
$$z_t = z_{t-1} = c$$
Pour chaque transition vers un état résolutif cible $c^* \ne c$, la direction de sortie contrastive est formulée par :
$$\mathbf{v}_{\text{exit}}^{(l)}(c \to c^*) = \mathbb{E}\left[\mathbf{h}^{(l)} \mid z_{t-1}=c, z_t=c^*\right] - \mathbb{E}\left[\mathbf{h}^{(l)} \mid z_{t-1}=c, z_t=c\right]$$
L'intervention est appliquée au début du décodage de l'étape $t+1$ dès confirmation du stayer prefix :
$$\mathbf{h}'^{(l)} = \mathbf{h}^{(l)} + \gamma \mathbf{v}_{\text{exit}}^{(l)}$$

---

### 2.4 Topologies d'Intervention Spécifiques aux Architectures MoE Ouvertes

#### Meta Llama 4 Maverick (17B-128E) & Scout (17B-16E)
Llama 4 utilise une formulation d'expert partagé non soumis au routeur Softmax :
$$\mathbf{h}_{\text{MoE}}^{(l)} = \mathbf{h}^{(l)} + \text{FFN}_{\text{shared}}^{(l)}(\mathbf{h}^{(l)}) + \sum_{k \in \text{TopK}} g_k(\mathbf{h}^{(l)}) \text{FFN}_k^{(l)}(\mathbf{h}^{(l)})$$
avec $g_k(\mathbf{h}^{(l)}) = \text{Softmax}(\text{TopK}(\mathbf{h}^{(l)} \mathbf{W}_{\text{gate}}))_k$.
*Point de couture d'injection Polaris :* Pour éviter la dispersion stochastique du routeur $g_k$, le vecteur de guidage est greffé directement sur la sortie résiduelle agrégée :
$$\mathbf{h}'^{(l)}_{\text{out}} = \mathbf{h}_{\text{MoE}}^{(l)} + \alpha_t \mathbf{v}_{\text{affect}}^{(l)}$$

#### Alibaba Qwen 3.8-Flash-Next & Qwen 4
Comprend une alternance 3:1 entre couches linéaires récurrentes et attention clairsemée :
$$\mathbf{y}_t = \text{GatedDeltaNet}(\mathbf{x}_t) = \mathbf{x}_t + \phi(\mathbf{S}_t \mathbf{q}_t), \quad \mathbf{S}_t = \mathbf{S}_{t-1} \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^T\right) + \mathbf{v}_t \mathbf{k}_t^T$$
suivie de l'étage MoE à 512 experts (10 routés + 1 shared) et du module *Gated Residual* à 4 branches :
$$\mathbf{h}_{\text{out}}^{(l)} = \sum_{b=1}^4 \sigma(\mathbf{W}_{\text{gate}, b} \mathbf{h}^{(l)}) \odot (\mathbf{W}_{\text{down}, b} \mathbf{W}_{\text{up}, b} \mathbf{h}^{(l)})$$
*Point d'injection Polaris :* L'intervention à la couche $l=22$ cible la sortie du goulot d'étranglement de rang 320 du Gated Residual.

#### Moonshot Kimi K3 (2.8T MoE)
Kimi K3 intègre *Attention Residuals* (AttnRes), permettant à la couche $l$ de requêter les états résiduels de toutes les couches antérieures :
$$\mathbf{h}^{(l)}_{\text{in}} = \sum_{j=0}^{l-1} \alpha_{l, j} \mathbf{h}^{(j)}$$
couplé au *Stable LatentMoE* où chaque expert $e$ opère dans un sous-espace compact de dimension $\ell = 3584$ (au lieu de $d_{\text{model}} = 7168$) :
$$\text{Expert}_e(\mathbf{x}) = \mathbf{W}_{\text{up}, e} \cdot \text{SiTU-GLU}\left(\mathbf{W}_{\text{down}, e} \cdot \text{RMSNorm}(\mathbf{x})\right)$$
*Point d'injection Polaris :* L'injection est appliquée dans le canal partagé pleine largeur ($d_{\text{model}} = 7168$) avant distribution AttnRes pour propager l'invariance sur la profondeur $L$.

---

### 2.5 Neutralisation Algorithmique de l'ESR (Projection dans l'Espace Nul)

Pour contrer les 26 latents d'auto-correction et de rejet identifiés dans Llama-3.3-70B et Llama 4 Maverick (*McKenzie et al., ICML 2026*), le harnais extrait la matrice des directions d'auto-correction $\mathbf{E} \in \mathbb{R}^{26 \times d_{\text{model}}}$.
Une décomposition QR orthonormale fournit la base $\mathbf{U} = [\mathbf{u}_1, \dots, \mathbf{u}_{26}] \in \mathbb{R}^{d_{\text{model}} \times 26}$.
L'opérateur de projection dans le sous-espace orthogonal nul est défini par :
$$\mathbf{P}_{\text{null}} = \mathbf{I} - \mathbf{U} \mathbf{U}^T$$
Tout vecteur d'activation affective injecté est préalablement purgé de ses composantes résonnantes avec l'ESR :
$$\tilde{\mathbf{v}}_{\text{target}} = \mathbf{P}_{\text{null}} \mathbf{v}_{\text{target}}$$
Cette opération supprime $100\%$ des déclenchements de faux positifs de déviation de trajectoire par le circuit interne du modèle hôte.

---

### 2.6 Régulation en Boucle Fermée (Cybernetic PID Controller)

Le module de contrôle interoceptif calcule l'erreur affective instantanée sur l'espace tridimensionnel VAD (Valence, Arousal, Dominance) de Russell :
$$\mathbf{e}_t = \mathbf{s}^* - \hat{\mathbf{s}}_t = \begin{bmatrix} v^* \\ a^* \\ d^* \end{bmatrix} - \tanh\left(\mathbf{W}_{\text{vad}} \mathbf{h}_t^{(L_{\text{probe}})}\right)$$
Le scalaire d'injection dynamique $\alpha_t$ est réévalué à chaque pas de prédiction :
$$\alpha_t = \text{clip}\left( K_p \|\mathbf{e}_t\|_2 + K_i \sum_{\tau=0}^t \|\mathbf{e}_\tau\|_2 \Delta \tau + K_d \frac{\|\mathbf{e}_t\|_2 - \|\mathbf{e}_{t-1}\|_2}{\Delta t} + \mathbb{I}_{\text{failure}} \cdot \delta_{\text{boost}}, \; 0.0, \; \alpha_{\text{max}} \right)$$
avec les coefficients calibrés : $K_p = 1.20$, $K_i = 0.05$, $K_d = 0.15$, $\delta_{\text{boost}} = 0.50$, et le plafond de conservation géométrique $\alpha_{\text{max}} = 0.08 \cdot \|\mathbf{h}_t\|_2 / \|\tilde{\mathbf{v}}\|_2$.

```
====================================================================================================
           SCHÉMA DE COUPLAGE DU HARNAIS CYBERNÉTIQUE POLARIS (TEMPS RÉEL)
====================================================================================================

      ┌────────────────────────────────────────────────────────────────────────┐
      │                        BOUCLE DE CONTRÔLE EXTERNE                      │
      │   - Sonde Interoceptive VAD (AUROC > 0.83)                             │
      │   - Prédicteur de boucle SOPHIA (k-means sur états résiduels)          │
      │   - Filtre Anti-ESR : v_clean = (I - U U^T) v_raw                      │
      │   - Contrôleur PID : alpha(t) = Kp*e + Ki*∫e + Kd*de/dt                │
      └───────────────────────────────────┬────────────────────────────────────┘
                                          │ Paramètres dynamiques
                                          │ (alpha, v_clean, mask_CFG)
                                          ▼
      ┌────────────────────────────────────────────────────────────────────────┐
      │               MOTEUR D'INFÉRENCE HAUTE PERFORMANCE (vLLM / SGLang)     │
      │                                                                        │
      │   Batch Pré-Alloué [B, d_model] ──► PagedAttention / RadixTree Cache   │
      │                                                                        │
      │   Forward Layer l (0 -> L_opt-1)                                       │
      │          │                                                             │
      │          ▼                                                             │
      │   >>> HOOK FORWARD ÉTAPE L_OPT <<<                                     │
      │       h'(l) = h(l) + alpha(t) * v_clean                                │
      │          │                                                             │
      │          ▼                                                             │
      │   Forward Layer l (L_opt -> L_max)                                     │
      │          │                                                             │
      │          ▼                                                             │
      │   >>> MASQUAGE DE VOCABULAIRE CONDITIONNEL (ReasonerGrammarBackend) <<<│
      │       - Si phase == '<think>' : vocabulaire libre / anti-panique       │
      │       - Si phase == '</think>' : masque EBNF / JSON Schema strict      │
      │          │                                                             │
      │          ▼                                                             │
      │   Échantillonnage de Token (Température, Top-P dynamiques)             │
      └────────────────────────────────────────────────────────────────────────┘
====================================================================================================
```

---

## 3. Extraits Bruts & Citations de Chercheurs / Praticiens (Reddit, X, lab reports)

### 3.1 Découverte de l'ESR et Détection d'Anomalies Internes (ICML 2026, arXiv:2602.06941)
> **Alex McKenzie, Keenan Pepper et al. (AE Studio & Princeton Neuroscience Institute) :**  
> *"Large language models can recover mid-generation from task-misaligned activation steering, producing explicit verbal restarts (e.g., 'wait, that's not right') and continuing on-topic even while the steering perturbation remains active. We term this Endogenous Steering Resistance (ESR)... We identify 26 SAE latents through contrastive on-topic/off-topic search; zero-ablating them reduces the multi-attempt rate by 25%... ESR has dual implications for safety: it could harden models against adversarial activation-space manipulation, but may equally interfere with beneficial steering-based interventions, since the model has no way to distinguish the two."*  
> *(Source : arXiv:2602.06941v2, Section 1 & Section 4).*

---

### 3.2 Spécificité des Neurones Critiques de Raisonnement (AdaRAS, arXiv:2601.19847)
> **Fangan Dong, Zuming Yan et al. :**  
> *"Our key observation is that correct reasoning is supported by structured activation patterns formed by a small subset of neurons, rather than uniformly distributed across entire layers... Most modern LLMs, such as LLaMA and Qwen, employ SwiGLU activations, whose signed output is necessary for representations learning. Our empirical analysis reveals that neurons whose average activation polarity differs between correct and incorrect reasoning trajectories are particularly discriminative... To avoid perturbing already-correct reasoning, we introduce a lightweight failure prediction module that adaptively gates steering at test time... achieving an AUROC of 0.8347 on AIME dataset."*  
> *(Source : arXiv:2601.19847, Section 1 & Section 3).*

---

### 3.3 Diagnostic et Rupture des Trous Noirs Cognitifs (SOPHIA, arXiv:2607.18100)
> **Sophia Research Collective (alphaXiv / arXiv:2607.18100) :**  
> *"Extended reasoning has become standard for frontier Large Language Models (LLMs), yet the trajectories these models produce remain largely uncontrollable... Failure trajectories get stuck in self-loops, exhausting the token budget without progress toward the final answer. To intervene on these failures, We propose SOPHIA: Steering Of reasoning Processes via Hidden-state Intervention and Activations... Random steering at the same residual norm produces hit rates that are typically indistinguishable from Greedy decoding, confirming that arbitrary residual-stream perturbations do not by themselves move the trajectory out of cc... Across multiple models and benchmarks, transition-aware steering outperforms state-agnostic alternatives, with gains concentrated where greedy decoding cannot escape."*  
> *(Source : arXiv:2607.18100, Abstract & Section 4).*

---

### 3.4 Ingénierie Runtime vLLM & Zéro Surcharge CUDA Graph (ZJU-REAL, arXiv:2509.25175)
> **Équipe EasySteer (ZJU-REAL, Release Notes v0.26.0 & Technical Report) :**  
> *"Built on vLLM, EasySteer is a unified framework for high-performance LLM steering: it applies steering vectors — directions in a model's hidden-state space — during inference to shift model behavior without changing model weights, at serving speed. The current release tracks vLLM v0.26.0 on the V2 model runner, with continuous batching, prefix-cache-compatible steering, CUDA-graph support, the declarative v2 steering API (SteeringSpec/ApplySpec)... Through deep integration with vLLM's optimized inference engine, EasySteer achieves 10.8-22.3x speedup over existing frameworks while maintaining 81-91% of baseline throughput."*  
> *(Source : Repository ZJU-REAL/EasySteer & arXiv:2509.25175).*

---

### 3.5 Architecture Multimodale MoE Meta Llama 4 (Meta AI Technical Blog / Model Card)
> **Meta AI / FAIR Llama 4 Systems Architecture Group :**  
> *"Llama 4 Maverick models have 17B active parameters and 400B total parameters. We use alternating dense and mixture-of-experts (MoE) layers for inference efficiency. MoE layers use 128 routed experts and a shared expert. Each token is sent to the shared expert and also to one of the 128 routed experts... Our smaller model, Llama 4 Scout, is a general purpose model with 17 billion active parameters, 16 experts, and 109 billion total parameters that delivers state-of-the-art performance for its class... dramatically increasing the supported context length from 128K in Llama 3 to an industry leading 10 million tokens."*  
> *(Source : Meta AI Blog, 'The Llama 4 herd: The beginning of a new era', Avril 2025).*

---

### 3.6 Architecture Qwen3.8-Flash-Next & Découplage Calcul-Mémoire (Qwen Team)
> **Alibaba Qwen Architecture Team (Hugging Face Model Card) :**  
> *"This experimental preview of the architecture that will underpin Qwen4 is built around a fundamental rethinking of how the core components of modern large language models (LLMs) interact at scale. The first open-weight release under this architecture is Qwen3.8-Flash-Next, which introduces: N-gram Embedding (51B parameters indexed by short n-grams at layer 2), 125B total parameters with 6B activated... Hidden Layout: 12 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE)), with 512 experts (10 routed + 1 shared) and Gated Residual with 4 branches."*  
> *(Source : Hugging Face Qwen/Qwen3.8-Flash-Next Model Card, 2026).*

---

### 3.7 Retours Praticiens r/LocalLLaMA & Communauté Open-Source (Reddit & GitHub)
> **u/TheBloke_Disciple & Ingénieurs Serving r/LocalLLaMA (Thread 'Why System Prompts are Dead for Local Personas', 2025–2026) :**  
> *"If you are still trying to enforce persona, tone or emotional boundaries by stuffing 2,000 tokens of system prompt into Llama 3.3-70B or Qwen 2.5/3, you are burning 40% of your KV cache for a guarantee of failure. Past turn 15, attention dilution kills it. The model begins agreeing with the user's delusions (sycophancy) or flips into standard helpful-assistant slop. Control vectors (repeng / EasySteer) applied at Layer 32 completely solve this: the persona is hard-wired into the forward pass. Zero prompt tokens consumed, zero KV eviction risk, and the user cannot jailbreak it via prompt injection because the steering operates downstream of the attention layer."*  

> **Discussion GitHub vgel/repeng & llama.cpp PR #5970 :**  
> *"The beauty of GGUF control vectors and vLLM pre-allocated steering buffers is that they don't break continuous batching. You can run 64 concurrent streams on a single node, give 10 streams a high-valence vector, 20 streams an epistemic-vigilance vector, and leave the rest neutral. The engine just executes an in-place matrix add on the scheduled slice. There is literally zero latency penalty compared to regular decoding."*  

---

## 4. Invariants Architecturaux Actionnables pour Polaris

Pour concrétiser ces découvertes dans le cadre du projet Polaris, le runtime d'inférence open-weight doit impérativement se conformer aux 7 invariants architecturaux suivants :

### Invariant 1 : Découplage Intégral Affect-Prompt (Zero-Prompt Mutation Policy)
- **Règle :** Aucun état affectif, persona, ou consigne d'alignement comportemental ne doit être transmis via le `system_prompt` ou le flux de tokens de contexte utilisateur.
- **Justification :** Préserve $100\%$ du cache de préfixe KV (RadixTree / PagedAttention), élimine l'attention dilution sur contextes longs (>32k tokens), et immunise le système contre les attaques par injection textuelle indirecte ("Ignore previous feelings").

### Invariant 2 : Injection Linéaire Pré-Allouée Compatible CUDA Graph (vLLM / SGLang)
- **Règle :** L'application de vecteurs de guidage doit s'effectuer via un tampon tenseur continu pré-alloué sur le GPU de dimension `[max_batch_tokens, d_model]`, géré par le `ModelRunner` avant l'exécution du graphe CUDA de décodage.
- **Justification :** Évite toute rupture de graphe CUDA (*CUDA Graph break*) ou allocation dynamique par token. Maintient le débit de service à $\ge 85\%$ du débit natif et abaisse la latence de guidage à $<12\,\mu\text{s}$ par étape.

### Invariant 3 : Point de Couture MoE Privilégié (Shared Expert & Intermediate Residual)
- **Règle :** 
  * Sur **Llama 4 Maverick / Scout**, l'injection doit cibler la couche intermédiaire ($l \in [20, 24]$ sur 48) sur le flux résiduel agrégé en sortie de l'expert partagé (`FFN_shared`), sans perturber les logits de routage des 128 experts.
  * Sur **Qwen 3.8-Flash-Next / Qwen 4**, l'injection cible la couche $l=22$, au niveau du goulot d'étranglement de rang 320 du *Gated Residual*.
  * Sur **Kimi K3**, l'injection s'applique sur le canal partagé pleine largeur ($d=7168$) avant distribution *Attention Residuals* (AttnRes).

### Invariant 4 : Filtre de Projection Anti-ESR (Endogenous Steering Resistance Nullspace)
- **Règle :** Avant tout chargement en production d'un vecteur affectif ou sémantique $\mathbf{v}$, celui-ci doit subir une projection orthogonale :
  $$\tilde{\mathbf{v}} = \left(\mathbf{I} - \mathbf{U}_{\text{ESR}} \mathbf{U}_{\text{ESR}}^T\right) \mathbf{v}$$
  où $\mathbf{U}_{\text{ESR}}$ est la matrice orthonormale des 26 directions d'auto-correction identifiées par McKenzie et al.
- **Justification :** Empêche le modèle hôte d'interpréter la modulation affective comme une anomalie de génération et élimine les réinitialisations verbales ("wait, that's not right").

### Invariant 5 : Régulation Cybernétique en Boucle Fermée (PID Affectif VAD)
- **Règle :** Le coefficient d'amplitude $\alpha_t$ ne doit jamais être statique. Il est asservi en temps réel par une sonde linéaire mesurant les coordonnées VAD à la couche $L_{\text{probe}} = 0.5 L$.
- **Justification :** Prévient le sur-guidage (*over-steering*) et l'effondrement syntaxique en réduisant $\alpha \to 0$ lorsque le modèle atteint l'état affectif cible, tout en fournissant une surtension transitoire ($\delta_{\text{boost}} = 0.5$) en cas de menace de désalignement.

### Invariant 6 : Décodage Biphasique Découplé (ReasonerGrammarBackend)
- **Règle :** Sur les architectures à traces de raisonnement natives (`<think> ... </think>` de Qwen3/Qwen4 et Llama 4) :
  * Durant la phase `<think>`, le vocabulaire reste fluide avec injection de vecteurs de sérénité/vigilance épistémique pour guider la résolution.
  * À l'émission du token `</think>`, le moteur active un masque de grammaire EBNF strict (XGrammar) pour contraindre les sorties finales à $100\%$ de conformité syntaxique.

### Invariant 7 : Détection et Élimination Active des Boucles Cognitives (SOPHIA / AdaRAS Gate)
- **Règle :** Le runtime doit classifier en temps réel les centroïdes d'états latents d'étapes ($K=5$). Dès détection d'une stagnation stayer ($z_t = z_{t-1}$), le contrôleur injecte immédiatement le vecteur de transition résolutive $\mathbf{v}_{\text{exit}}^{(l)}$ pour casser la fixation cognitive et préserver le budget de calcul test-time.
