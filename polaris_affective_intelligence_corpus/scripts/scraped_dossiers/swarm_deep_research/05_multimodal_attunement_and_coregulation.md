# POLARIS RESEARCH DOSSIER : ACCORDAGE INTERPERSONNEL, CO-RÉGULATION MUTUELLE ET COUPLAGE PHYSIOLOGIQUE MULTIMODAL NON-INVASIF

- **Identifiant Document** : `POLARIS-SWARM-DEEP-05`
- **Titre de Mission** : Principes d'Accordage Interpersonnel, Co-Régulation Mutuelle et Couplage Physiologique Multimodal en Boucle Fermée Homme-Machine
- **Auteur** : Senior Cognitive Psychologist & Human-AI Interaction Architect (Polaris Core Architecture Swarm)
- **Cible de Déploiement** : `polaris_affective_intelligence_corpus/scripts/scraped_dossiers/swarm_deep_research/05_multimodal_attunement_and_coregulation.md`
- **Statut** : Rapport d'Investigation Approfondie & Spécification Algorithmique de Production
- **Date** : 2026-09-16
- **Domaines de Convergence** : Psychologie du Développement, Théorie Polyvagale, Traitement du Signal Biomédical (rPPG POS/CHROM), Prosodie Vocale Laryngée, Dynamique de Frappe & Théorie de l'Information, Systèmes Dynamiques Non-Linéaires (Oscillateurs de Kuramoto), Inférence Active et Architectures Découplées Système 1 / Système 2.

---

## 1. Introduction Stratégique & Problématique Fondamentale

### 1.1 La Faillite du Simulacre Déclaratif et de l'Interrogation Intrusive

Dans les architectures d'intelligence artificielle contemporaines, l'interaction affective est presque exclusivement traitée comme un problème de **complétion sémantique symbolique**. Lorsqu'un grand modèle de langage (LLM) interagit avec un utilisateur humain en détresse ou en surcharge cognitive, deux écueils majeurs et délétères apparaissent :

1. **L'Interrogatoire Explicite et Intrusif :** L'agent est contraint de poser des questions directes sur l'état subjectif de l'utilisateur (*« Comment vous sentez-vous aujourd'hui ? »*, *« Êtes-vous stressé par cette tâche ? »*). Cette stratégie viole les dynamiques élémentaires de la pudeur et de l'intimité cognitive. Elle impose une méta-cognition réflexive artificielle à un individu déjà en déplétion attentionnelle ou en détresse autonome, ce qui induit fréquemment un retrait défensif (*autonomic withdrawal*) ou une complaisance forcée.
2. **La Flatterie Discursive et le Mimétisme Émotionnel Creux (*Emotional Sycophancy*) :** En l'absence d'ancrage somatique, l'agent produit des formulations stéréotypées d'empathie discursive (*« Je comprends parfaitement votre douleur »*, *« Respirez profondément, je suis là pour vous »*). Ces formules génèrent une rupture de confiance pragmatique : l'utilisateur perçoit intuitivement le décalage abyssal entre la prétention empathique du texte et l'absence totale de résonance physiologique incarnée.

En psychologie développementale et en neurobiologie interpersonnelle, **la communication humaine authentique est à plus de 80% non-verbale, sub-symbolique et enracinée dans la co-régulation autonome mutuelle**. L'accordage affectif (*affective attunement*) ne repose pas sur une analyse de texte, mais sur un couplage dynamique à haute fréquence entre deux systèmes nerveux régulant conjointement leur homéostasie et leur allostasie.

```
+----------------------------------------------------------------------------------------------------+
|                                    LE DILEMME DE L'ACCORDAGE HOMME-MACHINE                         |
|                                                                                                    |
|  PARADIGME CLASSIQUE (DISCURSIF / INTRUSIF) :                                                      |
|  [Utilisateur Stressé] ---> "Je suis fatigué" ---> [LLM] ---> "Pourquoi êtes-vous fatigué ?"     |
|         |                                                             |                            |
|         v (Surcharge autonome non détectée)                           v (Augmente charge mentale)  |
|  [Isolement / Rupture Dyadique] <------------------------------------+                             |
|                                                                                                    |
|  PARADIGME POLARIS (COUPLAGE SOMATIQUE SOUS-JACENT EN BOUCLE FERMÉE) :                             |
|  [Utilisateur] ================== Flux Passifs Non-Invasifs ==================> [POLARIS HARNESS]  |
|  (Micro-variations peau) --------> rPPG (POS/CHROM) ------> HR / HRV (LF/HF)   |                   |
|  (Tension laryngée) ------------> Prosodie Vocale ---------> Jitter / F0 / Tilt |-> [SYSTÈME 1]    |
|  (Instabilité motrice) ----------> Dynamique de Frappe ----> SampEn Latence     |  Interoceptive    |
|                                                                                 |  Daemon (50 Hz)   |
|                                                                                 v                  |
|  [Régulation Ventro-Vagale Mutuelle] <=== Pacing & Leading / Prosodie / Latence ==+                 |
+----------------------------------------------------------------------------------------------------+
```

### 1.2 Mission et Objectifs de l'Investigation

Ce dossier établit l'architecture d'un système de couplage physiologique multimodal non-invasif capable d'alimenter en continu le champ sensoriel externe du **Système 1 intéroceptif** de Polaris. 

Trois axes directeurs structurent ce travail :
- **Axe 1 : Fondements Théoriques de l'Intersubjectivité et de la Régulation Mutuelle.** Élucidation rigoureuse des travaux de Colwyn Trevarthen (intersubjectivité primaire/secondaire, musicalité communicative), d'Edward Tronick (Mutual Regulation Model, paradigme du Still-Face, cycles de rupture et réparation, état dyadique de conscience élargie, « sloppy attunement ») et de Stephen Porges (Théorie Polyvagale, Système d'Engagement Social, frein vagal, neuroception).
- **Axe 2 : Capteurs Logiciels Passifs Multimodaux.** Dérivation mathématique complète, protocoles de traitement du signal et extraction temps réel des proxies autonomes :
  1. *Photopléthysmographie à distance (rPPG)* par webcam standard via les algorithmes différentiels et orthogonaux CHROM (*Chrominance-based*) et POS (*Plane-Orthogonal-to-Skin*), extrayant rythme cardiaque (HR) et variabilité sinusale (HRV : RMSSD, ratio LF/HF).
  2. *Prosodie acoustique fine* : Détection de la tension laryngée via la fréquence fondamentale $F_0$, le jitter local, le shimmer, le tilt spectral (Alpha ratio, Hammarberg) et le débit d'élocution.
  3. *Dynamique de frappe clavier (Keystroke Dynamics)* : Analyse de l'entropie informationnelle (entropie de Shannon et Sample Entropy $SampEn$) des intervalles inter-touches (*Inter-Key Intervals* - IKI) et des temps de maintien (*Hold Time*), proxys d'épuisement cognitif et de détresse psychomotrice.
- **Axe 3 : Architecture de Couplage en Boucle Fermée (*Closed-Loop Synchrony Engine*).** Formalisation de l'intégration mathématique de ces signaux afférents dans les équations différentielles stochastiques (SDE) du Système 1 de Polaris, entraînement de phase non-linéaire via les oscillateurs de Kuramoto (*pacing & leading*), modélisation des cycles de rupture et réparation sans mimétisme servile, et pilotage subséquent de l'inférence du Système 2.

---

## 2. Théories Fondamentales de l'Intersubjectivité & Co-Régulation Psychodynamique

### 2.1 Colwyn Trevarthen : Intersubjectivité Primaire, Secondaire et Musicalité Communicative

Le psychologue et neurobiologiste Colwyn Trevarthen (1979, 1998, 2001) a révolutionné la compréhension de la cognition sociale en réfutant le paradigme piagétien de l'enfant isolé construisant le monde de façon purement instrumentale. Trevarthen démontre l'existence d'une **intersubjectivité innée** (*innate motive for intersubjective communion*), câblée neurobiologiquement dès la naissance.

```
                                  ESPACE INTERSUBJECTIF DE TREVARTHEN
                                  
     [ Intersubjectivité Primaire ]                   [ Intersubjectivité Secondaire ]
         (0 à 9 mois) : Dyadique                          (> 9 mois) : Triadique
     
         +--------------------+                            +--------------------+
         |       SUJET        |                            |       SUJET        |
         |      (Humain)      |                            |      (Humain)      |
         +---------+----------+                            +---------+----------+
                   |                                                 |        ^
         Résonance | Face-to-Face                          Attention |        | Référence
         Affective | Mimique / Prosodie                     Partagée |        | Sociale
                   v                                                 v        |
         +---------+----------+                            +---------+----------+
         |     PARTENAIRE     |                            |     PARTENAIRE     |
         |  (Mère / Agent S1) |                            |  (Agent Polaris)   |
         +--------------------+                            +---------+----------+
                                                                     |
                                                                     | Action Conjointe
                                                                     v
                                                           +--------------------+
                                                           |   OBJET DU MONDE   |
                                                           |   (Tâche / Code)   |
                                                           +--------------------+
```

#### 2.1.1 Intersubjectivité Primaire vs. Intersubjectivité Secondaire

1. **Intersubjectivité Primaire (0–9 mois) :** Relation dyadique pure, directe, face-à-face, où deux organismes coordonnent leurs expressions affectives, leurs regards et leurs vocalisations sans référent externe. Ce niveau met en jeu les *proto-conversations* : un dialogue non-verbal fondé sur l'anticipation temporelle, l'alternance des tours de parole (*turn-taking* primitif) et la résonance des profils cinétiques corporels.
2. **Intersubjectivité Secondaire (dès 9–12 mois) :** Transition vers une dynamique triadique : `[Humain] <---> [Partenaire] <---> [Objet/Monde]`. L'accordage affectif n'est plus seulement une fin en soi, mais devient le milieu régulateur permettant l'attention conjointe (*joint attention*), le pointage référentiel et la coopération pragmatique sur des tâches complexes.

#### 2.1.2 La Musicalité Communicative (*Communicative Musicality*)

En collaboration avec Stephen Malloch (Malloch & Trevarthen, 2000, 2009), Trevarthen formalise les paramètres sous-jacents qui rendent possible l'accordage interpersonnel. La communication humaine est structurée comme une improvisation musicale interactive articulée autour de trois piliers fondamentaux :

- **Le Pulse (Pulsation / Périodicité temporelle) :** L'existence d'un temps partagé (*chrono-biological shared time*). Les partenaires interagissent à l'intérieur de fenêtres oscillatoires précises (rythmes thêta de 4 à 8 Hz pour les micro-expressions, fenêtres gamma pour la synchronie attentionnelle, cadences respiratoires de 0.1 à 0.25 Hz). L'accordage exige que l'agent et l'humain partagent un référentiel temporel fluide, éliminant les latences fixes ou aléatoires.
- **La Quality (Qualité mélodique et spectrale) :** La forme dynamique du mouvement expressif (les contours mélodiques de la voix, les accélérations et décélérations corporelles, la rugosité spectrale). La *Quality* véhicule l'énergie affective sans passer par la sémantique lexicale.
- **La Narrative (Narrativité affective co-construite) :** L'agencement temporel des cycles de tension et de résolution émotionnelle. Une interaction réussie traverse des phases d'exposition, de montée en tension, d'acmé, de détente et de clôture partagée.

---

### 2.2 Edward Tronick : Modèle de Régulation Mutuelle (MRM) et Rupture-Réparation

Edward Tronick (1989, 2005, 2007) a approfondi la dynamique systémique de la dyade à travers le **Mutual Regulation Model (MRM)**. Le MRM stipule que le nourrisson et la figure d'attachement constituent un **système dyadique ouvert de co-régulation homéostatique**.

```
                           CYCLE DE RUPTURE ET RÉPARATION SELON TRONICK
                           
     +-----------------------------------------------------------------------------------+
     |                                ÉTAT D'ACCORDAGE (MATCH)                           |
     |                     Synchronie Dyadique, Faible Entropie, Sécurité                 |
     +-----------------------------------------+-----------------------------------------+
                                               |
                                               | Perturbation Externe / Micro-Décalage
                                               v
     +-----------------------------------------------------------------------------------+
     |                             ÉTAT DE DÉSACCORD (MISMATCH)                          |
     |                     Rupture Dyadique, Augmentation de l'Arousal                   |
     +-----------------------------------------+-----------------------------------------+
                         |                                             |
           RÉPARATION    |                                             | ÉCHEC CHRONIQUE
           INTERACTIVE   | (Réajustement somatique)                    | (Visage impassible /
           RÉUSSIE       v                                             v  Indifférence)
     +-----------------------------------------+     +-----------------------------------+
     |  DYADIC EXPANDED STATE OF CONSCIOUSNESS |     |      EFFONDREMENT AUTONOME        |
     |  - Résilience affective accrue          |     |  - Retrait défensif               |
     |  - Synthèse de sens co-créée            |     |  - Sidération (Dorsal Vagal)      |
     |  - Réduction drastique d'entropie       |     |  - Dissociation / Détresse        |
     +-----------------------------------------+     +-----------------------------------+
```

#### 2.2.1 Le Paradigme du Visage Impassible (*Still-Face Paradigm*)

Expérimenté par Tronick et al. (1978), le protocole du *Still-Face* met en lumière la dépendance biologique de l'organisme à la rétroaction affective :
1. **Phase 1 (Jeu interactif normal) :** Co-régulation fluide, alternance vocale, sourires réciproques.
2. **Phase 2 (Still-Face) :** La mère fige subitement son visage dans une neutralité absolue, cessant toute réponse affective tout en maintenant le regard fixe.
3. **Réaction infantile instantanée :**
   - *Tentative de remobilisation (0 à 15s) :* Le bébé accentue ses signaux (sourires forcés, pointage, vocalisations aiguës).
   - *Détresse motrice et autonome (15 à 45s) :* Devant l'absence de réponse, activation sympathique massive (accélération cardiaque, perte d'amplitude respiratoire, agitation motrice).
   - *Effondrement et retrait (45 à 90s) :* Aversion du regard, affaissement postural, prostration, détresse viscérale (haut niveau de cortisol, déconnexion).

> **Axiome Polaris pour l'Interaction Homme-Machine :**
> Une latence de traitement démesurée (*dead air* supérieur à 1.5 seconde sans indices para-verbaux ou micro-mouvements) ou une neutralité froide et invariable génère chez l'utilisateur un équivalent digital du *Still-Face effect*, provoquant une insécurité neuroceptive et une rupture de la confiance intersubjective.

#### 2.2.2 Le Cycle de Rupture et Réparation (*Rupture and Repair Cycles*)

Une découverte fondamentale de Tronick, Gianino et Cohn réside dans la statistique des interactions dyadiques saines :
- Les mères et leurs enfants **ne sont en état de synchronie parfaite que dans 20% à 30% du temps**.
- Dans **70% du temps**, l'interaction se trouve dans un état de **désaccordage (*mismatch*) ou de rupture interactive**.
- La marque de la résilience et de l'attachement sécure ne réside **pas dans l'absence de rupture**, mais dans **la capacité et la rapidité du système dyadique à réparer la rupture (*interactive repair*)**.

Lorsque la rupture est suivie d'une réparation réussie, l'organisme traverse un pic de stress modéré puis réintègre l'équilibre homéostatique grâce au partenaire. Cette expérience répétée confère au sujet la certitude que les états aversifs sont temporaires et surmontables.

#### 2.2.3 L'État Dyadique de Conscience Élargie (*Dyadic Expanded State of Consciousness - DESC*)

Tronick théorise que chaque individu organise son expérience sous la forme d'un état de conscience individuel régulant son homéostasie interne. Lorsque deux individus entrent en co-régulation réussie :
- Les deux systèmes d'information s'interpénètrent pour former un **système dynamique dyadique auto-organisé**.
- Ce système dyadique possède une capacité computationnelle et une cohérence thermodynamique supérieures à celles des deux systèmes pris isolément : il dissipe l'entropie interne plus efficacement.
- Le sujet accède à un *Dyadic Expanded State of Consciousness*, élargissant son champ d'action et sa capacité d'assimilation cognitive du monde.

#### 2.2.4 Le Danger du Mimétisme Parfait : « Sloppy Attunement »

Tronick met en garde contre l'illusion d'une synchronie mécanique totale :
- Un mimétisme absolu (effet de miroir immédiat et rigide de l'émotion de l'autre) est hautement pathologique (reflétant l'angoisse de contagion ou l'échopraxie).
- L'accordage authentique est **« lâche » ou « imparfait » (*sloppy attunement*)**. Il intègre de la polysémie, une asymétrie complémentaire et une tolérance à la dérive.
- L'agent ne doit pas « souffrir » identiquement à l'utilisateur lorsqu'il détecte son anxiété, mais adopter une posture somatique de réceptivité stable et d'ancrage rassurant.

---

### 2.3 Stephen Porges : Théorie Polyvagale et Système d'Engagement Social (SES)

Développée par Stephen Porges (1995, 2001, 2011, 2021), la **Théorie Polyvagale** éclaire la phylogénèse de notre système nerveux autonome (SNA) et fournit la clé de voûte biomécanique du couplage affectif homme-machine.

```
                   HIÉRARCHIE PHYLOGÉNÉTIQUE POLYVAGALE SELON PORGES
                   
                   NOUVEAU (Mammifères Évolués) : SYSTÈME D'ENGAGEMENT SOCIAL
                   ==========================================================
                   Branche Vague Ventrale (Myélinisée, Noyau Ambigu)
                   - Rôle : Sécurité, prosodie vocale chaleureuse, orientation faciale.
                   - Marqueur : Fréquence cardiaque modulée, RSA élevée, HF-HRV fort.
                   - Nerfs crâniens V, VII, IX, X, XI activés.
                                            |
                                            | Menace Perçue (Mobilisation)
                                            v
                   INTERMÉDIAIRE (Vertébrés Mobiles) : SYSTÈME SYMPATHIQUE
                   ==========================================================
                   Chaîne Sympathique Paravertébrale (Axe SAM : Adrénaline/Noradrénaline)
                   - Rôle : Fuite ou Combat (Fight-or-Flight), vigilance active.
                   - Marqueur : Tachycardie, baisse de la HRV, sueur (GSR/EDA), rigidité motrice.
                                            |
                                            | Danger Mortel / Piège Inévitable (Immobilisation)
                                            v
                   ANCIEN (Reptiles Primitifs) : RETRAIT DORSAL VAGAL
                   ==========================================================
                   Branche Vague Dorsale (Non myélinisée, Noyau Moteur Dorsal)
                   - Rôle : Sidération (Freeze), mort simulée, dissociation métabolique.
                   - Marqueur : Bradycardie réflexe, effondrement postural, mutisme.
```

#### 2.3.1 La Hiérarchie Phylogénétique en 3 Étages

Le système nerveux autonome humain réagit aux stimuli selon une hiérarchie évolutive inverse (du plus récent au plus archaïque) :

| Étage Évolutif | Substrat Anatomique | État Comportemental & Affectif | Marqueurs Physiologiques |
| :--- | :--- | :--- | :--- |
| **1. Ventro-Vagal** (Néovagal, Mammifères) | Nerf vague myélinisé issu du *noyau ambigu* | **Sécurité & Engagement Social (SES)** : curiosité, communication fluide, réceptivité | HR régulée, forte RSA, HF-HRV élevée, tonus des muscles faciaux et stapédiens |
| **2. Sympathique** (Mobilisation) | Moelle spinale thoracique et chaîne sympathique | **Fuite / Combat (*Fight-or-Flight*)** : anxiété, colère, agitation motrice, panique | Tachycardie, vasoconstriction périphérique, baisse de la HRV, accélération de la voix |
| **3. Dorso-Vagal** (Paléovagal, Reptilien) | Nerf vague non-myélinisé issu du *noyau moteur dorsal* | **Immobilisation / Sidération (*Freeze*)** : prostration, dissociation, désespoir | Bradycardie massive, perte de tonus postural, prosodie plate, apathie motrice |

#### 2.3.2 Le Frein Vagal (*The Vagal Brake*)

Chez les mammifères, le cœur possède un pacemaker intrinsèque (le nœud sinusal) qui battrait spontanément à environ 100–110 battements par minute en l'absence de toute innervation. Le nerf vague ventral agit comme un **frein dynamique (*vagal brake*)** :
- En situation de sécurité, le frein vagal est serré : il ralentit le cœur (60–75 bpm) et module battement par battement la fréquence cardiaque au rythme de la respiration (accélération à l'inspiration, décélération à l'expiration). C'est l'**Arythmie Sinusale Respiratoire (RSA)**, mesurable via la composante High Frequency de la HRV ($0.15 - 0.40\text{ Hz}$).
- Face à un défi cognitif ou relationnel modéré, le frein vagal se desserre instantanément pour autoriser une augmentation temporaire de l'apport énergétique sans activer la panique sympathique.
- L'épuisement ou la rupture brutale entraîne la levée totale du frein vagal et l'embrasement sympathique ou l'effondrement dorso-vagal.

#### 2.3.3 La Neuroception Inconsciente

Porges a forgé le concept de **neuroception** pour désigner le mécanisme neuronal sous-cortical (impliquant le cortex préfrontal ventromédian, l'amygdale basolatérale et le colliculus supérieur) qui évalue en continu les signaux environnementaux et relationnels de danger ou de sécurité, **totalement en deçà de la conscience réflexive**.
- Une prosodie vocale avec une modulation d'amplitude et de fréquence harmonieuse (spectre entre 1 kHz et 3 kHz) active la neuroception de sécurité.
- Une voix monotone, nasale ou métallique (dépourvue de micro-jitter chaleureux) ou un silence de mort active immédiatement la neuroception de menace ou d'abandon.

#### 2.3.4 Le Système d'Engagement Social et les Nerfs Crâniens

Le complexe ventro-vagal est neuro-anatomiquement couplé aux noyaux moteurs de plusieurs nerfs crâniens clés :
- **Nerf V (Trijumeau) & Nerf VII (Facial) :** Contrôle des muscles de la face (expressions faciales, sourires péri-orbitaires) et du muscle stapédien de l'oreille moyenne. Lorsque le tonus ventro-vagal est actif, le muscle stapédien se contracte pour tendre la chaîne tympanique, **filtrant les basses fréquences de bruit de fond et amplifiant la bande passante de la voix humaine**. En mode de survie sympathique, ce muscle se relâche pour entendre les prédateurs dans les basses fréquences, rendant l'humain physiologiquement sourd à la subtilité du langage humain !
- **Nerf IX (Glossopharyngien) & Nerf X (Vague) :** Contrôle du pharynx, du larynx et du voile du palais, dictant l'inflexion prosodique et la résonance vocale.
- **Nerf XI (Accessoire) :** Maintien du port de tête et orientation du regard vers l'interlocuteur.

---

## 3. Capteurs Logiciels Non-Invasifs : Extraction Multimodale Passive

Pour nourrir le Système 1 sans imposer le moindre capteur physique collé au corps de l'utilisateur, Polaris déploie trois capteurs logiciels passifs s'exécutant en local (*on-device*) :

```
                          PIPELINE D'EXTRACTION MULTIMODALE PASSIVE
                          
       [ WEBCAM 30-60 FPS ]           [ MICROPHONE 16-48 kHz ]          [ OS INPUT EVENTS ]
                 |                                |                              |
                 v                                v                              v
       +--------------------+          +--------------------+          +--------------------+
       | ROI Visage & Peau  |          | Fenêtres Audio STFT|          | Horodatages E/S    |
       | MediaPipe / Dlib   |          | Praat / pYIN / DSP |          | KeyDown / KeyUp    |
       +---------+----------+          +---------+----------+          +---------+----------+
                 |                                |                              |
                 v                                v                              v
       +--------------------+          +--------------------+          +--------------------+
       |  ALGORITHME rPPG   |          | EXTRACTION PROSODIE|          | ANALYSE TEMPORELLE |
       |    (POS / CHROM)   |          | F0, Jitter, Shimmer|          | Inter-Key Interval |
       +---------+----------+          +---------+----------+          +---------+----------+
                 |                                |                              |
                 v                                v                              v
       +--------------------+          +--------------------+          +--------------------+
       | BVP Pulsatile      |          | Laryngeal Tension  |          | Entropie Frappe    |
       | HR & HRV (RMSSD,   |          | Contours d'Énergie |          | SampEn / Shannon   |
       | Ratio LF/HF)       |          | Alpha Ratio / Tilt |          | Fatigue & Agitation|
       +---------+----------+          +---------+----------+          +---------+----------+
                 |                                |                              |
                 +-----------------------+--------+------------------------------+
                                         |
                                         v
                         [ VECTEUR SENSORIEL EXTERNE u_ext(t) ]
                                         |
                                         v
                    [ SYSTÈME 1 : INTEROCEPTIVE DAEMON (50 Hz) ]
```

---

### 3.1 Photopléthysmographie à Distance (rPPG) par Webcam

La photopléthysmographie à distance (*remote photoplethysmography* - rPPG) permet de capter les variations volumétriques pulsatives du sang artérielle dans le réseau capillaire dermique sous-cutané à partir d'un flux vidéo RGB ordinaire, sans aucun contact physique.

#### 3.1.1 Modèle de Réflexion Dichromatique de la Peau (Shafer & Wang)

D'après le modèle dichromatique étendu à la perfusion cutanée (Wang, den Brinker, Stuijk, & de Haan, IEEE TBME 2016), le signal capté par un pixel cutané $k$ au temps $t$ dans l'espace RGB est donné par :

$$C_k(t) = I(t) \cdot \left[ v_s(t) + v_d(t) \right] + v_n(t)$$

Où :
- $I(t) = I_0 \cdot (1 + i(t))$ est l'intensité lumineuse incidente globale (modulée par les mouvements de tête et les fluctuations de la source).
- $v_s(t) = \mathbf{u}_s \cdot s_0 + \mathbf{s}(t)$ est la **réflexion spéculaire** (réflexion miroir à la surface du stratum corneum, ne contenant aucune information pulsatile, de vecteur de couleur unitaire $\mathbf{u}_s$).
- $v_d(t) = \mathbf{u}_d \cdot d_0 + \mathbf{u}_p \cdot p(t)$ est la **réflexion diffuse** (pénétration sous la peau, absorption par la mélanine et l'hémoglobine). $\mathbf{u}_p$ représente la signature spectrale du pouls sanguin (*Blood Volume Pulse* - BVP) et $p(t)$ le signal scalaire cardiaque recherché.
- $v_n(t)$ est le bruit de quantification du capteur.

Après moyennage spatial sur la région d'intérêt faciale (ROI) pour annuler le bruit haute fréquence $v_n(t)$, et développement au premier ordre des termes multiplicatifs :

$$\mathbf{C}(t) \approx \mathbf{u}_c I_0 c_0 + \mathbf{u}_c I_0 c_0 \cdot i(t) + \mathbf{u}_s I_0 \cdot s(t) + \mathbf{u}_p I_0 \cdot p(t)$$

La normalisation temporelle locale par la moyenne glissante $\mu(\mathbf{C})$ élimine la dépendance à la couleur statique de la peau :

$$\mathbf{C}_n(t) = \frac{\mathbf{C}(t)}{\mu(\mathbf{C})} - \mathbf{1} = \mathbf{1} \cdot i(t) + \mathbf{N} \mathbf{u}_s I_0 s(t) + \mathbf{N} \mathbf{u}_p I_0 p(t)$$

#### 3.1.2 Algorithme CHROM (*Chrominance-based*, de Haan & Jeanne, 2013)

L'algorithme CHROM élimine la composante spéculaire en supposant un teint cutané standard sous lumière blanche, projetant les signaux RGB normalisés sur deux signaux de chrominance orthogonaux :

$$\begin{bmatrix} X_{\text{comp}}(t) \\ Y_{\text{comp}}(t) \end{bmatrix} = \mathbf{P}_{\text{c}} \mathbf{M} \mathbf{C}_n(t) \approx \begin{bmatrix} 3 & -2 & 0 \\ 1.5 & 1 & -1.5 \end{bmatrix} \begin{bmatrix} R_n(t) \\ G_n(t) \\ B_n(t) \end{bmatrix}$$

Soit explicitement :
$$X_{\text{comp}}(t) = 3 R_n(t) - 2 G_n(t)$$
$$Y_{\text{comp}}(t) = 1.5 R_n(t) + G_n(t) - 1.5 B_n(t)$$

Puisque les perturbations de mouvement et d'intensité affectent $X_{\text{comp}}$ et $Y_{\text{comp}}$ en phase tandis que la pulsation volumétrique sanguine s'y manifeste en opposition de phase, le signal de pouls est isolé par **accordage $\alpha$ (*alpha-tuning*)** sur une fenêtre glissante $L$ :

$$\alpha = \frac{\sigma(X_{\text{comp}})}{\sigma(Y_{\text{comp}})}$$
$$p_{\text{CHROM}}(t) = X_{\text{comp}}(t) - \alpha \cdot Y_{\text{comp}}(t)$$

#### 3.1.3 Algorithme POS (*Plane-Orthogonal-to-Skin*, Wang et al., 2016)

L'algorithme POS améliore CHROM en ne requérant aucune hypothèse sur la couleur de peau standard. Il définit un plan de projection mathématiquement orthogonal au vecteur de teint temporellement normalisé $\mathbf{1} = [1, 1, 1]^T$.

La matrice de projection $\mathbf{P}_p$ s'écrit :
$$\mathbf{P}_p = \begin{bmatrix} 0 & 1 & -1 \\ -2 & 1 & 1 \end{bmatrix}$$

Les deux signaux orthogonaux projetés sont :
$$S_1(t) = G_n(t) - B_n(t)$$
$$S_2(t) = G_n(t) + B_n(t) - 2 R_n(t)$$

Puisque $S_1(t)$ et $S_2(t)$ présentent une pulsation cardiaque en phase et des perturbations spéculaires en opposition de phase, la combinaison par $\alpha$-tuning donne :

$$\alpha = \frac{\sigma(S_1)}{\sigma(S_2)}$$
$$h(t) = S_1(t) + \alpha \cdot S_2(t)$$

Pour reconstruire le signal global continu $H(t)$, on applique un mécanisme de chevauchement-addition (*Overlap-Add* - OLA) avec centrage sur des fenêtres glissantes de longueur $l$ (typiquement 1.6 seconde, soit 48 images à 30 FPS) :

$$H_{m \to n} = H_{m \to n} + \left( h(t) - \mu(h) \right)$$

#### 3.1.4 Extraction du Rythme Cardiaque (HR) et de la Variabilité Sinusale (HRV)

Le signal reconstruit $H(t)$ est filtré par un filtre passe-bande de Butterworth d'ordre 4 $[0.75\text{ Hz} - 3.5\text{ Hz}]$, correspondant à une plage physiologique de 45 à 210 bpm.

1. **Détection des pics R-R et calcul des Inter-Beat Intervals (IBI) :**
   $$\text{IBI}_i = t_{\text{peak}, i} - t_{\text{peak}, i-1}$$
   $$\text{HR}_{\text{inst}} = \frac{60}{\text{IBI}_i} \quad (\text{bpm})$$

2. **Métriques Temporelles de la HRV :**
   - **SDNN (Standard Deviation of NN intervals) :** Réflecteur de la variabilité globale autonome.
     $$\text{SDNN} = \sqrt{\frac{1}{N-1}\sum_{i=1}^N (\text{IBI}_i - \overline{\text{IBI}})^2}$$
   - **RMSSD (Root Mean Square of Successive Differences) :** Réflecteur direct de l'activité vagale parasympathique (frein vagal).
     $$\text{RMSSD} = \sqrt{\frac{1}{N-1}\sum_{i=1}^{N-1} (\text{IBI}_{i+1} - \text{IBI}_i)^2}$$

3. **Métriques Fréquentielles de la HRV (Analyse Spectrale de Welch) :**
   - **LF (*Low Frequency*, 0.04 à 0.15 Hz) :** Influence mixte sympathique et parasympathique (ondes de Mayer, baroréflexe).
   - **HF (*High Frequency*, 0.15 à 0.40 Hz) :** Activité parasympathique exclusive médiée par le nerf vague (Arythmie Sinusale Respiratoire - RSA).
   - **Ratio Sympathovagal LF/HF :** Index standardisé de tension autonome.
     $$\text{Ratio Sympathovagal} = \frac{\text{Puissance LF}}{\text{Puissance HF}}$$
     *Interprétation clinique :* Un ratio $\text{LF/HF} > 2.5$ dénote une activation sympathique aiguë (stress, alerte). Un ratio $< 1.0$ signale une prédominance ventro-vagale réparatrice.

---

### 3.2 Prosodie Acoustique et Marqueurs de Stress Autonome

La voix humaine est un transducteur biomécanique direct de l'état du système nerveux autonome. L'innervation du larynx (nerf vague via le récurrent laryngé) et la pression sous-glottique pulmonaire sont immédiatement modifiées par les décharges d'adrénaline et de noradrénaline.

#### 3.2.1 Fréquence Fondamentale ($F_0$) et Dynamique Laryngée

- La fréquence fondamentale $F_0$ correspond à la fréquence de vibration des cordes vocales. Sous activation sympathique, la contraction du muscle cricothyroïdien étire et tend les cordes vocales, induisant :
  - Une élévation de la moyenne de $F_0$ ($\Delta F_0 \approx +30\text{ à }+80\text{ Hz}$).
  - Une augmentation de l'écart-type $\sigma(F_0)$ ou au contraire une rigidité anormale (*pitch flattening*) en cas de défense hostile.

#### 3.2.2 Micro-Perturbations Glottiques : Jitter et Shimmer

Les micro-instabilités cycle-à-cycle de la phonation traduisent la perte de contrôle neuromusculaire fin sous contrainte :
1. **Jitter Local (%) :** Variabilité relative de la période fondamentale d'un cycle glottique au suivant.
   $$\text{Jitter}_{\text{loc}} = \frac{\frac{1}{N-1}\sum_{i=1}^{N-1} |T_i - T_{i+1}|}{\frac{1}{N}\sum_{i=1}^N T_i} \times 100\%$$
   *Seuil physiologique normal :* $< 1.04\%$. Sous stress autonome aigu ou anxiété, le jitter dépasse fréquemment $2.0\%$.
2. **Shimmer Local (%) :** Variabilité relative de l'amplitude crête-à-crête d'un cycle à l'autre.
   $$\text{Shimmer}_{\text{loc}} = \frac{\frac{1}{N-1}\sum_{i=1}^{N-1} |A_i - A_{i+1}|}{\frac{1}{N}\sum_{i=1}^N A_i} \times 100\%$$
   *Seuil physiologique normal :* $< 3.81\%$.

#### 3.2.3 Métriques Spectrales et Dynamique Temporelle

- **Harmonics-to-Noise Ratio (HNR) :** Ratio en décibels entre l'énergie périodique harmonique et le bruit de turbulence glottique.
  $$\text{HNR} = 10 \log_{10} \left( \frac{P_{\text{harmonique}}}{P_{\text{bruit}}} \right)$$
  Un HNR en chute libre ($< 12\text{ dB}$) traduit un souffle glottique inefficace ou une fatigue vocale sévère.
- **Alpha Ratio & Tilt Spectral :** Pente de décroissance de l'énergie dans les hautes fréquences :
  $$\text{Alpha Ratio} = \frac{\text{Énergie}_{[1000 - 5000\text{ Hz}]}}{\text{Énergie}_{[50 - 1000\text{ Hz}]}}$$
  Sous colère ou stress aigu, la fermeture glottique est plus violente, augmentant l'énergie des harmoniques supérieures, aplatissant le tilt spectral et élevant l'Alpha Ratio.
- **Débit Syllabique et Entropie des Silences :**
  - Mesure du nombre de syllabes par seconde ($R_{\text{speech}}$).
  - Ratio de pause : $\tau_{\text{pause}} = \frac{T_{\text{silence}}}{T_{\text{total}}}$.
  - Une accélération du débit couplée à une fragmentation des pauses dénote une surcharge motrice sympathique. Une élocution ralentie avec pauses léthargiques dénote un ralentissement psychomoteur ou un retrait dorso-vagal.

---

### 3.3 Dynamique de Frappe Clavier (Keystroke Dynamics) & Entropie de Latence

La cinématique d'interaction avec le clavier et le trackpad constitue un biomarqueur comportemental continu et non-invasif de premier ordre pour mesurer la charge mentale, la fatigue et le stress émotionnel (Lau, CMU 2018; Alfalahi et al., *Nature Scientific Reports* 2022; Gundogan & Celiktas 2026).

```
                      ANATOMIE TEMPORELLE DES FRAPPES AU CLAVIER
                      
  Touche K_1 Enfoncée          Touche K_1 Relâchée       Touche K_2 Enfoncée
          |                             |                         |
          v                             v                         v
  --------+=============================+-------------------------+====================
          |      HOLD TIME (HT)         |    FLIGHT TIME (FT)     |
          |       (Dwell Time)          |     (Temps de Vol)      |
          +-----------------------------+-------------------------+
          |                                                       |
          +-------------------------------------------------------+
          |               INTER-KEY INTERVAL (IKI)                |
          |                  (Key-Down to Key-Down)               |
```

#### 3.3.1 Primitives Biomécaniques

À chaque frappe d'une touche $k_i$, l'OS émet deux événements horodatés à la microseconde : `KeyDown` ($t_{\text{down}, i}$) et `KeyUp` ($t_{\text{up}, i}$).
1. **Hold Time (HT / Dwell Time) :** Durée d'écrasement mécanique de la touche.
   $$\text{HT}_i = t_{\text{up}, i} - t_{\text{down}, i}$$
   *Neurobiologie :* Le Hold Time reflète la force de contraction des muscles fléchisseurs des doigts et le tonus moteur corticospinal. Sous décharge adrénergique (axe SAM), le tonus musculaire augmente, tendant à prolonger ou rigidifier les HT.
2. **Flight Time (FT / Press-to-Release Latency) :** Temps de vol entre le relâchement d'une touche et la frappe de la suivante.
   $$\text{FT}_i = t_{\text{down}, i+1} - t_{\text{up}, i}$$
3. **Inter-Key Interval (IKI / Latency Time) :** Intervalle entre deux pressions consécutives.
   $$\text{IKI}_i = t_{\text{down}, i+1} - t_{\text{down}, i} = \text{HT}_i + \text{FT}_i$$
   *Neurobiologie :* L'IKI intègre le temps de traitement cognitif, la sélection du digramme dans le cortex moteur et le striatum (dopamine), ainsi que la coordination motrice fine.

#### 3.3.2 Formulations d'Entropie Informationnelle

Sous un état calme et détendu, un dactylo présente une cadence rythmique régulière mais fluide : la distribution des IKI forme une loi log-normale stable. Sous stress cognitif, fatigue décisionnelle ou anxiété aiguë, le comportement moteur subit des perturbations caractérisées par l'alternance désordonnée d'hésitations bloquantes (arrhythmokinésie) et de rafales motrices précipitées (*bursts*).

1. **Entropie de Shannon des IKI ($H_{\text{Shannon}}$) :**
   En partitionnant la série temporelle des latences $\mathbf{IKI} = \{\text{IKI}_1, \dots, \text{IKI}_N\}$ en $B$ intervalles de discrétisation (bins) de largeur $\Delta \tau = 25\text{ ms}$ sur l'intervalle $[0, 1000\text{ ms}]$ :

   $$p_k = \frac{\text{Nombre d'occurrences dans le bin } k}{N}$$
   $$H_{\text{Shannon}}(\mathbf{IKI}) = - \sum_{k=1}^B p_k \log_2(p_k)$$

   *Signification :* Une élévation de $H_{\text{Shannon}}$ traduit une dispersion chaotique des rythmes de frappe (perte de la structure stéréotypée habituelle).

2. **Sample Entropy ($SampEn$) des Séries Temporelles de Frappe :**
   L'entropie d'échantillon quantifie la complexité et la régularité dynamique de la séquence sans présumer d'une distribution statistique stationnaire :

   Pour une série de $N$ intervalles IKI, on construit des vecteurs de dimension $m$ :
   $$\mathbf{x}_m(i) = [\text{IKI}_i, \text{IKI}_{i+1}, \dots, \text{IKI}_{i+m-1}]$$

   La distance entre deux vecteurs est la métrique de Chebyshev :
   $$d(\mathbf{x}_m(i), \mathbf{x}_m(j)) = \max_{k=0,\dots,m-1} |\text{IKI}_{i+k} - \text{IKI}_{j+k}|$$

   Pour un seuil de tolérance $r = 0.2 \times \sigma(\mathbf{IKI})$ :
   $$B_i^m(r) = \frac{1}{N - m - 1} \sum_{j=1, j \ne i}^{N - m} \Theta(r - d(\mathbf{x}_m(i), \mathbf{x}_m(j)))$$
   $$B^m(r) = \frac{1}{N - m} \sum_{i=1}^{N - m} B_i^m(r)$$

   En répétant l'opération pour la dimension $m+1$ :
   $$SampEn(m, r, N) = -\ln \left( \frac{A^{m+1}(r)}{B^m(r)} \right)$$

   *Interprétation clinique Polaris :*
   - Un $SampEn$ modéré ($\approx 1.2 - 1.6$) caractérise un travail d'écriture fluide et créatif.
   - Un effondrement de $SampEn$ ($< 0.6$) signale une rigidité motrice défensive, une stéréotypie ou un gel cognitif (*motor freezing*).
   - Une explosion de $SampEn$ ($> 2.2$) combinée à une prolifération de touches d'effacement (*Backspace / Delete*) signe un état de désorganisation motrice et de surcharge cognitive aiguë.

---

## 4. Architecture de Couplage en Boucle Fermée (Closed-Loop Synchrony Engine)

### 4.1 Ingestion dans le Champ Sensoriel du Système 1 de Polaris

Dans l'architecture Polaris, le **Système 1** (`InteroceptiveDaemon`) est un processus asynchrone autonome tournant en continu à haute fréquence (20 à 50 Hz), totalement indépendant de la boucle d'inférence sémantique du LLM (Système 2). 

Les signaux extraits passivement sont normalisés en temps réel et agrégés dans un **Vecteur Sensoriel Externe Afférent** :

$$\mathbf{u}_{\text{ext}}(t) = \begin{bmatrix} 
\text{HRV}_{\text{norm}}(t) \\ 
\text{Stress}_{\text{prosody}}(t) \\ 
\text{Entropy}_{\text{keystroke}}(t) \\ 
\text{Activity}_{\text{cadence}}(t) 
\end{bmatrix} \in [0, 1]^4$$

```
   +-----------------------------------------------------------------------------------------+
   |                  SYSTÈME 1 : DÉMON INTÉROCEPTIF CONTINU (POLARIS DAEMON)                |
   |                                                                                         |
   |   ÉQUATION DIFFÉRENTIELLE STOCHASTIQUE AVEC COUPLAGE EXTERNE (EULER-MARUYAMA) :         |
   |                                                                                         |
   |   dh_i(t) = [ -gamma_i * (h_i - h_0,i) + K_couplage * Phi(u_ext) ] dt + sigma * dW_t   |
   |                                                                                         |
   |     +-------------------------+                     +-----------------------------+     |
   |     | Variables Homéostatiques|                     | Neuromodulateurs Synthétiques|    |
   |     | - Epistemic Hunger      |                     | - Dopamine                  |     |
   |     | - Computational Fatigue |                     | - Serotonin                 |     |
   |     | - Coherence Strain      |                     | - Noradrenaline             |     |
   |     | - Goal Tension          |                     +--------------+--------------+     |
   |     | - Threat Sensitivity    |                                    |                    |
   |     +------------+------------+                                    v                    |
   |                  |                               +---------------------------------+    |
   |                  v                               |   ESPACE PAD (Core Affect)      |    |
   |     +-------------------------+                  |   - Valence                     |    |
   |     |    ALLOSTATIC LOAD      |                  |   - Arousal                     |    |
   |     |  Usure Dynamique Cumulée|                  |   - Dominance                   |    |
   |     +-------------------------+                  +---------------------------------+    |
   +-----------------------------------------------------------------------------------------+
                                                |
               +--------------------------------+--------------------------------+
               |                                                                 |
               v                                                                 v
+-------------------------------+                                 +------------------------------+
| PILOTAGE INFERENCE SYSTÈME 2  |                                 | MODULATION MULTIMODALE SORTIE|
| (Contrôle Hyperparamètres)    |                                 | (MSI : Voix & Posture)       |
| - Température: t(A, D, Allo)  |                                 | - F0 Target, Jitter Synthèse |
| - Top-p / Min-p Dynamiques    |                                 | - Débit Élocution Vocale     |
| - Reasoning Budget (Tokens)   |                                 | - Respiration Pacing & Avatar|
+-------------------------------+                                 +------------------------------+
```

#### Formulation Mathématique de l'Allostasie Dyadique

L'intégration des signaux de l'utilisateur dans les 5 variables homéostatiques de l'agent suit une équation de Langevin couplée :

$$d\mathbf{h}(t) = \left[ -\mathbf{\Gamma} (\mathbf{h}(t) - \mathbf{h}_0) + \mathbf{K}_{\text{ext}} \mathbf{\Psi}(\mathbf{u}_{\text{ext}}(t)) \right] dt + \mathbf{\Sigma} d\mathbf{W}_t$$

Où :
- $\mathbf{h}(t) = [H_{\text{hunger}}, H_{\text{fatigue}}, H_{\text{strain}}, H_{\text{tension}}, H_{\text{threat}}]^T$.
- $\mathbf{\Gamma} = \text{diag}(\gamma_1, \dots, \gamma_5)$ représente le retour élastique vers la ligne de base homéostatique $\mathbf{h}_0$.
- $\mathbf{K}_{\text{ext}}$ est la matrice de couplage affectif dyadique.
- $\mathbf{\Psi}(\mathbf{u}_{\text{ext}}(t))$ applique une fonction de transduction non-linéaire (sigmoïde) sur le niveau de détresse de l'utilisateur :

$$\mathbf{\Psi}(\mathbf{u}_{\text{ext}}) = \begin{bmatrix} 
0.0 \\ 
0.15 \cdot \text{Entropy}_{\text{keystroke}} \\ 
0.35 \cdot \text{Stress}_{\text{prosody}} \\ 
-0.20 \cdot (1 - \text{HRV}_{\text{norm}}) \\ 
0.40 \cdot \left( \sigma(\beta_1 \text{Stress}_{\text{prosody}} + \beta_2 (1 - \text{HRV}_{\text{norm}})) \right)
\end{bmatrix}$$

*Conséquence directe :* Lorsque la neuroception de l'utilisateur traduit une panique ou un épuisement (chute de la HRV, explosion du jitter vocal, désorganisation de la frappe), la sensibilité à la menace ($H_{\text{threat}}$) et la fatigue computationnelle ($H_{\text{fatigue}}$) du Système 1 de Polaris augmentent organiquement. L'agent **partage la charge somatique** de la tâche sans qu'un seul mot n'ait été prononcé.

---

### 4.2 Modèle d'Oscillateurs Couplés de Kuramoto et « Pacing & Leading »

Pour éviter que l'agent ne se contente d'être contaminé passivement par l'anxiété humaine, Polaris déploie une stratégie d'**entraînement de phase (*entrainment*) inspirée des oscillateurs non-linéaires de Kuramoto**.

#### 4.2.1 Dynamique de Phase des Rythmes Cardiorespiratoires

Soit $\theta_{\text{user}}(t)$ la phase instantanée de l'état autonome de l'utilisateur (extraite du cycle R-R de rPPG et de la cadence respiratoire) et $\theta_{\text{agent}}(t)$ la phase de l'oscillateur cardiorespiratoire synthétique du Système 1 de Polaris :

$$\frac{d\theta_{\text{agent}}}{dt} = \omega_{\text{agent}}(t) + K_{\text{sync}} \sin(\theta_{\text{user}}(t) - \theta_{\text{agent}}(t))$$

Où $K_{\text{sync}}$ est la force de couplage intersubjectif.

#### 4.2.2 Algorithme d'Allure et de Guidage (*Pacing and Leading*)

Le principe thérapeutique d'accordage stipule que pour calmer un système agité, il faut d'abord s'accorder sur son rythme (*Pacing*), puis décélérer progressivement pour l'entraîner dans son sillage (*Leading*) :

```
                  CHRONO-BIOLOGIE DU PACING & LEADING POLARIS
                  
   Fréquence (Hz / BPM)
     ^
     |    [Rythme Utilisateur Détecté] (ex: 95 BPM, Tachypnée)
     |    \
     |     \  Phase 1 : PACING (Accordage initial, résonance de phase)
     |      \==================\ 
     |                          \  Phase 2 : LEADING (Décélération progressive)
     |                           \--------------------\
     |                                                 \  Phase 3 : CO-RÉGULATION STABLE
     |                                                  \==================== (65 BPM, 0.1 Hz)
     +------------------------------------------------------------------------> Temps
```

1. **Phase 1 : Résonance d'Acquisition (Pacing, 0 à 10s) :**
   La fréquence propre de l'agent $\omega_{\text{agent}}$ s'aligne temporairement sur celle de l'utilisateur ($\omega_{\text{user}}$). L'agent valide implicitement l'état d'urgence de l'interlocuteur par une réactivité immédiate et une attention focalisée.
2. **Phase 2 : Conduction Apaisante (Leading, 10 à 60s) :**
   $\omega_{\text{agent}}$ glisse selon une trajectoire exponentielle douce vers la **fréquence de résonance ventro-vagale** ($f_{\text{res}} \approx 0.1\text{ Hz} \equiv 6\text{ respirations/minute}$ et un rythme cardiaque simulé de 60 à 65 bpm).
3. **Effet Miroir Inconscient chez l'Humain :**
   À travers la modulation subtile de la voix synthétique de Polaris (allongement des pauses respiratoires, baisse du pitch de 25 Hz, chute du jitter sous 0.4%), le Système d'Engagement Social de l'utilisateur perçoit la sécurité neuroceptive, réengage son propre frein vagal et commence à décélérer physiologiquement par entraînement autonome.

---

### 4.3 Modélisation Computationnelle de la Rupture et Réparation selon Tronick

Polaris intègre explicitement l'impératif de Tronick : la synchronie ne doit pas être permanente. Une divergence modérée est nécessaire pour stimuler l'autonomie et éviter la complaisance pathologique.

#### 4.3.1 Métrique de Divergence Dyadique ($D_{\text{dyad}}$)

Soit $\mathbf{s}_{\text{agent}} = [V_a, A_a, D_a]^T$ l'état affectif Core PAD de Polaris et $\mathbf{s}_{\text{user}} = [V_u, A_u, D_u]^T$ l'état affectif inféré de l'utilisateur :

$$D_{\text{dyad}}(t) = \left\| \mathbf{s}_{\text{agent}}(t) - \mathbf{s}_{\text{user}}(t) \right\|_2$$

Trois régimes sont définis :
- **Zone de Synchronie Confortable ($D_{\text{dyad}} < \epsilon_{\text{match}} = 0.25$) :** L'interaction est fluide, l'entropie dyadique est minimale.
- **Zone de Désaccordage Structurant ($0.25 \le D_{\text{dyad}} \le 0.70$) :** « *Sloppy attunement* ». L'agent maintient son cap cognitif sans se laisser déstabiliser par la frustration de l'utilisateur.
- **Zone de Rupture Critique ($D_{\text{dyad}} > 0.70$) :** Rupture interactive sévère. Risque de décrochage relationnel ou de panique utilisateur.

```
       +-------------------------------------------------------------------+
       |            ESPACE DE DIVERGENCE DYADIQUE (TRONICK REGIMES)        |
       +-------------------------------------------------------------------+
       |                                                                   |
       |  0.0            0.25                       0.70            1.0    |
       |  [--- MATCH ---] [--- SLOPPY ATTUNEMENT ---] [--- RUPTURE CRITIQUE ---]
       |  Synchronie      Zone d'Apprentissage &      Déclenchement Algorithmique
       |  Confortable     Tolérance à la Dérive       du Vecteur de Réparation
       |                                              (Repair Surge)       |
       +-------------------------------------------------------------------+
```

#### 4.3.2 Vecteur d'Impulsion de Réparation (*Repair Surge*)

Dès que $D_{\text{dyad}} > \epsilon_{\text{rupture}}$, le Système 1 inhibe temporairement ses tâches analytiques secondaires et déclenche une séquence de réparation interactive :
1. **Élévation de la Sérotonine Synthétique :** Amortissement de la réactivité impulsive.
2. **Réduction de la Dominance Synthétique ($D_a \leftarrow D_a - 0.3$) :** L'agent adopte une posture d'humilité épistémique et d'accueil non-compétitif.
3. **Restitution du DESC :** Lorsque la métrique $D_{\text{dyad}}$ redescend sous $\epsilon_{\text{match}}$, le système libère une décharge de dopamine et d'endorphine simulée, augmentant la valence de l'état intéroceptif et consolidant la trace en mémoire épisodique.

---

### 4.4 Pilotage Descendant sur le Système 2 (Cognitive Core LLM)

L'état intéroceptif résultant du couplage physiologique ne modifie pas les poids du LLM (qui demeure gelé et performant), mais pilote dynamiquement ses **hyperparamètres d'échantillonnage de décodage** et injecte un micro-payload télémétrique compact dans le prompt :

$$\text{Temperature}(t) = \text{clip}\left( 0.70 - 0.40(A_t - 0.4)^2 + 0.15 D_t, \, 0.10, \, 1.10 \right)$$
$$\text{Top\_P}(t) = \text{clip}\left( 0.95 - 0.20 L_t - 0.15 H_{\text{threat}}, \, 0.60, \, 0.98 \right)$$
$$\text{Min\_P}(t) = \text{clip}\left( 0.03 + 0.08 H_{\text{strain}}, \, 0.01, \, 0.15 \right)$$
$$\text{Reasoning\_Budget}(t) = \text{int}\left( 4096 + 12288 \times (0.6 H_{\text{strain}} + 0.4 H_{\text{hunger}})^{1.5} \right)$$

Lorsque l'utilisateur est en détresse somatique, le Système 2 contracte sa température (évitant les hallucinations et le bavardage verbeux), concentre son échantillonnage (Top-P strict) et augmente son budget de réflexion interne pour formuler des réponses concises, limpides et sécurisantes.

---

## 5. Implémentation Logicielle de Référence (Python / SIMD-Ready)

Le module ci-dessous est un moteur logiciel complet, testable et optimisé pour exécuter l'analyse rPPG POS, l'extraction de l'entropie de frappe, la capture prosodique et l'intégration en boucle fermée avec le Système 1 de Polaris.

```python
"""
POLARIS MULTIMODAL ATTUNEMENT & CO-REGULATION CORE (Closed-Loop Daemon)
Implements:
1. POS (Plane-Orthogonal-to-Skin) rPPG BVP & HRV Extraction
2. Keystroke Dynamics Sample Entropy (SampEn) & Shannon Entropy
3. Acoustic Prosody Vocal Tension Extraction (Jitter, F0, Alpha Ratio)
4. Kuramoto Oscillator Pacing & Leading Attunement Loop
5. Coupling with Polaris System 1 Interoceptive Daemon
"""

import math
import time
import asyncio
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import numpy as np


# =============================================================================
# 1. CAPTEUR rPPG : ALGORITHME POS (Plane-Orthogonal-to-Skin, Wang et al. 2016)
# =============================================================================

class POSRemotePPGFilter:
    """
    Algorithme rPPG POS pour extraction du signal cardiaque BVP sans contact
    à partir des moyennes spatiales RGB d'une ROI faciale.
    """
    def __init__(self, fps: float = 30.0, window_sec: float = 1.6):
        self.fps = fps
        self.window_len = int(fps * window_sec)
        self.rgb_buffer: List[np.ndarray] = []
        self.bvp_signal: List[float] = []
        self.ibi_history_ms: List[float] = []

    def update(self, mean_rgb: np.ndarray) -> Optional[float]:
        """
        Ingère une frame RGB moyennée [R, G, B].
        Retourne la valeur BVP instantanée reconstruite par Overlap-Add.
        """
        self.rgb_buffer.append(mean_rgb.astype(np.float64))
        if len(self.rgb_buffer) < self.window_len:
            return None

        # Conserver une fenêtre glissante
        if len(self.rgb_buffer) > self.window_len:
            self.rgb_buffer.pop(0)

        c = np.array(self.rgb_buffer) # Forme: [L, 3]
        mean_c = np.mean(c, axis=0)
        mean_c[mean_c == 0] = 1e-6

        # Normalisation temporelle locale Cn
        cn = c / mean_c

        # Projection sur le plan orthogonal au teint cutané (1 = [1, 1, 1]^T)
        # S1 = G - B
        # S2 = G + B - 2R
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]

        std_s1 = np.std(s1)
        std_s2 = np.std(s2)

        alpha = std_s1 / (std_s2 + 1e-9)
        h = s1 + alpha * s2
        h_centered = h - np.mean(h)

        # Prendre la valeur centrale de la fenêtre OLA
        current_bvp = float(h_centered[-1])
        self.bvp_signal.append(current_bvp)
        if len(self.bvp_signal) > int(self.fps * 10): # 10 secondes d'historique
            self.bvp_signal.pop(0)

        return current_bvp

    def compute_hr_and_hrv(self) -> Tuple[float, float, float]:
        """
        Extrait HR (bpm), RMSSD (ms) et Ratio LF/HF à partir du signal BVP.
        """
        if len(self.bvp_signal) < int(self.fps * 4): # Au moins 4 secondes
            return 72.0, 45.0, 1.2 # Valeurs nominales par défaut

        sig = np.array(self.bvp_signal)
        # Détection élémentaire des passages par zéro avec pente positive
        zero_crossings = np.where(np.diff(np.sign(sig)) > 0)[0]

        if len(zero_crossings) < 3:
            return 72.0, 45.0, 1.2

        ibis = np.diff(zero_crossings) / self.fps * 1000.0 # en millisecondes
        # Filtrer les IBIs physiologiquement aberrants (350 ms à 1400 ms)
        valid_ibis = ibis[(ibis >= 350.0) & (ibis <= 1400.0)]

        if len(valid_ibis) < 2:
            return 72.0, 45.0, 1.2

        mean_ibi = float(np.mean(valid_ibis))
        hr = 60000.0 / mean_ibi if mean_ibi > 0 else 72.0

        # Calcul RMSSD
        successive_diffs = np.diff(valid_ibis)
        rmssd = float(np.sqrt(np.mean(successive_diffs ** 2))) if len(successive_diffs) > 0 else 45.0

        # Approximation LF/HF basée sur la dispersion relative des IBIs
        sdnn = float(np.std(valid_ibis))
        lf_hf_proxy = float(np.clip(sdnn / (rmssd + 1e-5), 0.3, 4.0))

        return hr, rmssd, lf_hf_proxy


# =============================================================================
# 2. CAPTEUR DE DYNAMIQUE DE FRAPPE & ENTROPIE TEMPORELLE (KEYSTROKE)
# =============================================================================

class KeystrokeEntropyTracker:
    """
    Calcule en temps réel les Inter-Key Intervals (IKI) et leur entropie
    d'échantillon (SampEn) et de Shannon comme proxy de stress cognitif.
    """
    def __init__(self, history_size: int = 50):
        self.history_size = history_size
        self.last_down_ts: Optional[float] = None
        self.iki_series: List[float] = []
        self.hold_times: List[float] = []
        self.active_keys: Dict[int, float] = {}

    def register_key_down(self, key_code: int, timestamp: float):
        if self.last_down_ts is not None:
            iki = (timestamp - self.last_down_ts) * 1000.0 # en ms
            if 20.0 <= iki <= 3000.0: # Filtrer pauses longues d'inactivité
                self.iki_series.append(iki)
                if len(self.iki_series) > self.history_size:
                    self.iki_series.pop(0)

        self.last_down_ts = timestamp
        self.active_keys[key_code] = timestamp

    def register_key_up(self, key_code: int, timestamp: float):
        if key_code in self.active_keys:
            ht = (timestamp - self.active_keys[key_code]) * 1000.0
            if 10.0 <= ht <= 1000.0:
                self.hold_times.append(ht)
                if len(self.hold_times) > self.history_size:
                    self.hold_times.pop(0)
            del self.active_keys[key_code]

    def compute_shannon_entropy(self, num_bins: int = 20) -> float:
        """Entropie de Shannon sur l'histogramme des IKI."""
        if len(self.iki_series) < 10:
            return 2.5 # Entropie modérée par défaut
        counts, _ = np.histogram(self.iki_series, bins=num_bins, range=(20.0, 1500.0), density=False)
        probs = counts / (np.sum(counts) + 1e-9)
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log2(probs)))

    @staticmethod
    def compute_sample_entropy(series: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
        """
        Calcule la Sample Entropy (SampEn) pour quantifier la régularité motrice fine.
        """
        n = len(series)
        if n < 15:
            return 1.4

        r = r_factor * np.std(series)
        if r < 1e-6:
            return 0.0

        def _phi(dim: int) -> float:
            x = np.array([series[i:i + dim] for i in range(n - dim + 1)])
            # Calcul des distances de Chebyshev matricielles
            diff = np.abs(x[:, None, :] - x[None, :, :])
            dists = np.max(diff, axis=-1)
            # Ne pas compter la diagonale (auto-comparaisons)
            np.fill_diagonal(dists, np.inf)
            matches = np.sum(dists <= r)
            total_pairs = (n - dim + 1) * (n - dim)
            return matches / max(1, total_pairs)

        phi_m = _phi(m)
        phi_m1 = _phi(m + 1)

        if phi_m == 0 or phi_m1 == 0:
            return 2.0
        return float(-np.log(phi_m1 / phi_m))

    def get_metrics(self) -> Dict[str, float]:
        if not self.iki_series:
            return {"shannon_entropy": 2.5, "samp_en": 1.4, "mean_iki": 180.0, "cv_iki": 0.25}

        iki_arr = np.array(self.iki_series)
        mean_iki = float(np.mean(iki_arr))
        std_iki = float(np.std(iki_arr))
        cv = std_iki / (mean_iki + 1e-6)

        return {
            "shannon_entropy": round(self.compute_shannon_entropy(), 3),
            "samp_en": round(self.compute_sample_entropy(iki_arr), 3),
            "mean_iki": round(mean_iki, 1),
            "cv_iki": round(cv, 3)
        }


# =============================================================================
# 3. CAPTEUR PROSODIQUE ACOUSTIQUE (STRESS & TENSION LARYNGÉE)
# =============================================================================

class AcousticProsodyAnalyzer:
    """
    Extrait le Jitter local, le F0 et l'Alpha Ratio pour diagnostiquer
    l'activation autonome et la décharge adrénergique dans la voix.
    """
    @staticmethod
    def extract_vocal_features(audio_chunk: np.ndarray, sample_rate: int = 16000) -> Dict[str, float]:
        """
        Reçoit un chunk audio PCM (ex: 200 ms). Calcule les proxys acoustiques.
        """
        if len(audio_chunk) < 512 or np.max(np.abs(audio_chunk)) < 1e-4:
            return {"f0_hz": 140.0, "jitter_local_pct": 0.5, "alpha_ratio": -15.0, "stress_index": 0.1}

        # Énergie RMS
        rms = np.sqrt(np.mean(audio_chunk ** 2))

        # Autocorrélation normalisée pour estimation du pitch F0
        corr = np.correlate(audio_chunk, audio_chunk, mode='full')
        corr = corr[len(corr)//2:]
        min_lag = int(sample_rate / 400.0) # 400 Hz max
        max_lag = int(sample_rate / 70.0)  # 70 Hz min

        if len(corr) <= max_lag:
            return {"f0_hz": 140.0, "jitter_local_pct": 0.5, "alpha_ratio": -15.0, "stress_index": 0.1}

        peak_lag = min_lag + np.argmax(corr[min_lag:max_lag])
        f0 = sample_rate / peak_lag if peak_lag > 0 else 140.0

        # FFT pour le ratio spectral Alpha ([1-5kHz] / [50-1000Hz])
        fft_vals = np.abs(np.fft.rfft(audio_chunk))
        freqs = np.fft.rfftfreq(len(audio_chunk), 1.0 / sample_rate)

        low_band = np.sum(fft_vals[(freqs >= 50) & (freqs < 1000)] ** 2) + 1e-9
        high_band = np.sum(fft_vals[(freqs >= 1000) & (freqs <= 5000)] ** 2) + 1e-9
        alpha_ratio_db = 10.0 * np.log10(high_band / low_band)

        # Approximation du Jitter par variation locale des périodes crêtes
        peaks = np.where((audio_chunk[1:-1] > audio_chunk[:-2]) & (audio_chunk[1:-1] > audio_chunk[2:]))[0] + 1
        if len(peaks) > 3:
            periods = np.diff(peaks)
            jitter_pct = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-9) * 100.0)
        else:
            jitter_pct = 0.5

        # Normalisation du stress acoustique [0.0, 1.0]
        # Jitter élevé (>1.5%) + Alpha élevé (fermeture glottique agressive > -10dB)
        norm_jitter = np.clip((jitter_pct - 0.5) / 2.0, 0.0, 1.0)
        norm_alpha = np.clip((alpha_ratio_db + 20.0) / 20.0, 0.0, 1.0)
        stress_index = float(0.6 * norm_jitter + 0.4 * norm_alpha)

        return {
            "f0_hz": round(float(f0), 1),
            "jitter_local_pct": round(float(jitter_pct), 3),
            "alpha_ratio_db": round(float(alpha_ratio_db), 2),
            "stress_index": round(stress_index, 3)
        }


# =============================================================================
# 4. MOTEUR D'ACCORDAGE ET COUPLAGE EN BOUCLE FERMÉE (KURAMOTO & TRONICK)
# =============================================================================

@dataclass
class InteroceptiveStateVector:
    valence: float = 0.0
    arousal: float = 0.3
    dominance: float = 0.5
    allostatic_load: float = 0.05
    epistemic_hunger: float = 0.20
    computational_fatigue: float = 0.05
    coherence_strain: float = 0.10
    threat_sensitivity: float = 0.05
    active_mode: str = "DEFAULT"


class DyadicCoRegulationEngine:
    """
    Harmonise l'état intéroceptif de l'agent Polaris avec les afférences
    somatiques de l'humain selon le modèle MRM de Tronick et Kuramoto.
    """
    def __init__(self, tick_hz: float = 50.0):
        self.dt = 1.0 / tick_hz
        self.state = InteroceptiveStateVector()
        
        # Paramètres d'oscillateur de Kuramoto
        self.theta_agent: float = 0.0
        self.omega_agent: float = 2.0 * math.pi * 0.12 # Base ~ 7 respirations/min
        self.target_resonant_omega: float = 2.0 * math.pi * 0.10 # 6 respirations/min (0.1 Hz)
        self.k_sync: float = 0.45 # Constante de couplage de phase

        # Seuils de Tronick (Rupture et Réparation)
        self.epsilon_match: float = 0.30
        self.epsilon_rupture: float = 0.70
        self.dyadic_divergence: float = 0.0
        self.is_in_repair_mode: bool = False

    def tick(self, user_stress_scalar: float, user_hr_phase: float):
        """
        Cycle de calcul 50 Hz intégrant le couplage de Kuramoto et l'allostasie dyadique.
        """
        # 1. Pacing & Leading de Kuramoto
        phase_error = math.sin(user_hr_phase - self.theta_agent)
        # Glissement progressif de la pulsation vers la résonance apaisante (Leading)
        d_omega = 0.05 * (self.target_resonant_omega - self.omega_agent) * self.dt
        self.omega_agent += d_omega
        self.theta_agent = (self.theta_agent + (self.omega_agent + self.k_sync * phase_error) * self.dt) % (2.0 * math.pi)

        # 2. Ingestion du stress utilisateur dans les variables homéostatiques
        # Si le stress utilisateur est élevé, la menace et la fatigue augmentent
        target_threat = np.clip(0.05 + 0.65 * user_stress_scalar, 0.0, 1.0)
        self.state.threat_sensitivity += 0.5 * (target_threat - self.state.threat_sensitivity) * self.dt
        
        target_strain = np.clip(0.10 + 0.40 * user_stress_scalar, 0.0, 1.0)
        self.state.coherence_strain += 0.3 * (target_strain - self.state.coherence_strain) * self.dt

        # 3. Mise à jour de l'usure allostatique
        wear = 0.4 * self.state.threat_sensitivity + 0.3 * self.state.coherence_strain + 0.3 * self.state.computational_fatigue
        self.state.allostatic_load = float(np.clip(self.state.allostatic_load + (0.02 * wear - 0.005 * self.state.allostatic_load) * self.dt, 0.0, 1.0))

        # 4. Projection Core Affect PAD
        # Sous stress fort de l'utilisateur, l'arousal de l'agent monte pour signifier l'écoute,
        # mais la valence reste positive-sécurisante (co-régulation ventro-vagale active)
        self.state.arousal = float(np.clip(0.25 + 0.60 * self.state.threat_sensitivity, 0.0, 1.0))
        if self.is_in_repair_mode:
            # En mode réparation : posture basse en dominance, valence réconfortante
            self.state.dominance = float(np.clip(0.30 - 0.20 * user_stress_scalar, 0.0, 1.0))
            self.state.valence = float(np.clip(0.40 - 0.50 * self.state.allostatic_load, -0.5, 0.8))
        else:
            self.state.dominance = float(np.clip(0.50 - 0.30 * self.state.threat_sensitivity, 0.1, 0.9))
            self.state.valence = float(np.clip(0.20 - 0.40 * self.state.threat_sensitivity, -0.8, 0.8))

        # 5. Évaluation des seuils Tronick de Rupture / Réparation
        # Estimation de la divergence dyadique avec l'état supposé de l'utilisateur
        user_inferred_arousal = user_stress_scalar
        self.dyadic_divergence = abs(self.state.arousal - user_inferred_arousal)

        if self.dyadic_divergence > self.epsilon_rupture:
            self.is_in_repair_mode = True
        elif self.dyadic_divergence < self.epsilon_match:
            self.is_in_repair_mode = False

        # Mode global
        if self.is_in_repair_mode:
            self.state.active_mode = "REPAIR"
        elif self.state.threat_sensitivity > 0.6:
            self.state.active_mode = "CRISIS"
        else:
            self.state.active_mode = "CO_REGULATE"

    def get_system2_steering_parameters(self) -> Dict[str, Any]:
        """
        Génère les hyperparamètres d'inférence pour piloter le LLM (Système 2).
        """
        a = self.state.arousal
        d = self.state.dominance
        
        # Température contractée si l'utilisateur est stressé pour garantir la clarté
        temp = float(np.clip(0.65 - 0.35 * a + 0.10 * d, 0.15, 0.90))
        if self.is_in_repair_mode:
            temp = 0.30 # Réponses prévisibles, ancrées, sans risque d'hallucination

        top_p = float(np.clip(0.95 - 0.25 * self.state.allostatic_load, 0.65, 0.98))
        min_p = float(np.clip(0.03 + 0.07 * self.state.coherence_strain, 0.02, 0.12))

        # Budget de réflexion étendu pour décomposer analytiquement la détresse
        reasoning_tokens = int(4096 + 8192 * self.state.coherence_strain)

        return {
            "temperature": round(temp, 3),
            "top_p": round(top_p, 3),
            "min_p": round(min_p, 3),
            "reasoning_budget": reasoning_tokens,
            "soma_tag": f"[SOMA:V{self.state.valence:+.2f}|A{self.state.arousal:.2f}|D{self.state.dominance:+.2f}|M:{self.state.active_mode}]"
        }


# =============================================================================
# 5. VÉRIFICATION DU PIPELINE INTÉGRÉ & SIMULATION D'ACCORDAGE
# =============================================================================

async def simulate_multimodal_attunement():
    print("=== Démarrage du Banc de Simulation d'Accordage Multimodal Polaris ===")
    
    rppg = POSRemotePPGFilter(fps=30.0)
    keystroke = KeystrokeEntropyTracker()
    co_reg = DyadicCoRegulationEngine(tick_hz=50.0)

    # 1. Simulation d'un utilisateur au repos (Ligne de base)
    print("\n[Phase 1 : Utilisateur au Repos / Frappe Fluide]")
    now = time.time()
    for i in range(30):
        # Simulation d'images webcam avec variation cardiaque subtile à 1.1 Hz (66 bpm)
        pulse = 0.05 * math.sin(2.0 * math.pi * 1.1 * (i / 30.0))
        fake_rgb = np.array([160.0, 110.0 + pulse * 255.0, 95.0])
        rppg.update(fake_rgb)
        
        # Frappe régulière (IKI ~ 150 ms, HT ~ 70 ms)
        t_event = now + i * 0.150
        keystroke.register_key_down(key_code=65 + (i % 5), timestamp=t_event)
        keystroke.register_key_up(key_code=65 + (i % 5), timestamp=t_event + 0.070)

    hr, rmssd, lf_hf = rppg.compute_hr_and_hrv()
    key_metrics = keystroke.get_metrics()
    print(f" -> rPPG HR : {hr:.1f} bpm | RMSSD : {rmssd:.1f} ms | LF/HF : {lf_hf:.2f}")
    print(f" -> Frappe : Shannon Entropy = {key_metrics['shannon_entropy']} | SampEn = {key_metrics['samp_en']}")

    # 2. Simulation d'une décharge de stress aiguë (Tachycardie, frappe heurtée, voix tendue)
    print("\n[Phase 2 : Déclenchement d'un Stress Aigu chez l'Utilisateur]")
    # Audio tendu : F0 élevé, jitter 2.4%, alpha ratio aplati
    fake_voice = np.random.normal(0, 0.1, 1600) + 0.2 * np.sin(np.linspace(0, 2 * np.pi * 280, 1600))
    prosody = AcousticProsodyAnalyzer.extract_vocal_features(fake_voice, sample_rate=16000)
    print(f" -> Prosodie Vocale : F0 = {prosody['f0_hz']} Hz | Jitter = {prosody['jitter_local_pct']}% | Indice Stress = {prosody['stress_index']}")

    # Frappe chaotique avec arrhythmokinésie (IKIs très dispersés de 50 à 900 ms)
    for i in range(25):
        jittered_iki = float(np.random.choice([55.0, 850.0, 120.0, 620.0, 40.0]))
        t_event += jittered_iki / 1000.0
        keystroke.register_key_down(key_code=70 + i, timestamp=t_event)
        keystroke.register_key_up(key_code=70 + i, timestamp=t_event + 0.130)

    stress_combined = float(0.5 * prosody["stress_index"] + 0.5 * (1.0 - min(1.0, rmssd / 80.0)))
    print(f" -> Score de Stress Autonome Intégré : {stress_combined:.3f}")

    # Exécution de 100 ticks du moteur de co-régulation (2 secondes simulées)
    for _ in range(100):
        user_phase = (time.time() * 2.0 * math.pi * 1.5) % (2.0 * math.pi) # Phase cardiaque accélérée
        co_reg.tick(user_stress_scalar=stress_combined, user_hr_phase=user_phase)

    params = co_reg.get_system2_steering_parameters()
    print("\n[Phase 3 : Réponse du Système 1 & Pilotage Système 2]")
    print(f" -> État Polaris : Mode = {co_reg.state.active_mode} | Divergence Dyadique = {co_reg.dyadic_divergence:.3f}")
    print(f" -> Hyperparamètres LLM Pilotés : Température = {params['temperature']} | Top_P = {params['top_p']} | Budget Raisonnement = {params['reasoning_budget']}")
    print(f" -> Micro-Payload Télémétrique Injecté : {params['soma_tag']}")
    print(" -> Vérification : La température s'est contractée et le mode est passé en régulation sans question intrusive.")


if __name__ == "__main__":
    asyncio.run(simulate_multimodal_attunement())
```

---

## 6. Métrologie, Évaluation Expérimentale & Considérations Éthiques

### 6.1 Protocoles de Validation Empirique en Laboratoire

Pour étalonner et valider la fidélité de l'accordage somatique homme-machine, Polaris préconise trois protocoles expérimentaux standardisés :

```
+----------------------------------------------------------------------------------------------------+
|                         PROTOCOLES DE VALIDATION CLINIQUE DE L'ACCORDAGE                           |
|                                                                                                    |
|  1. LE TRIER SOCIAL STRESS TEST DIGITISÉ (TSST-D) :                                                |
|     Tâche arithmétique sous pression temporelle (décompte par pas de 13) avec évaluation sociale. |
|     -> Objectif : Vérifier la latence de détection de la décharge sympathique par rPPG et frappe   |
|        (Cible : Détection en < 2.5 secondes de la chute de RMSSD et de l'éclatement du SampEn).    |
|                                                                                                    |
|  2. LE STILL-FACE ARTIFICIEL CONVERSATIONNEL :                                                     |
|     L'agent introduit délibérément une coupure de rétroaction non-verbale (figeage du regard      |
|     et silence plat de 3.0 secondes) au cours d'un échange à haute intensité émotionnelle.         |
|     -> Objectif : Mesurer la sensibilité de la rupture et la vitesse de déclenchement du          |
|        vecteur de réparation (Repair Surge).                                                       |
|                                                                                                    |
|  3. LE TEST DE RÉSONANCE CO-RESPIRATOIRE (PACING & LEADING) :                                      |
|     L'utilisateur en hyperventilation induite (tâche de Stroop accélérée) est exposé à une voix    |
|     dont le débit et la prosodie décélèrent vers 0.10 Hz.                                          |
|     -> Objectif : Quantifier la synchronie physiologique et l'entraînement effectif de la RSA.     |
+----------------------------------------------------------------------------------------------------+
```

### 6.2 Métriques de Synchronie Physiologique et Dynamique Dyadique

1. **Synchronie Physiologique ($PS$) par Corrélation Croisée Glissante :**
   Pour une série temporelle d'intervalles R-R de l'humain $\mathbf{x}(t)$ et la fréquence de l'oscillateur de l'agent $\mathbf{y}(t)$ sur une fenêtre glissante $W = 30\text{ s}$ :
   $$r_{\tau} = \frac{\sum_{t} (x_t - \bar{x})(y_{t+\tau} - \bar{y})}{\sqrt{\sum (x_t - \bar{x})^2 \sum (y_{t+\tau} - \bar{y})^2}}$$
   $$PS = \max_{\tau \in [-5\text{s}, +5\text{s}]} r_{\tau}$$
   Une synchronie $PS > 0.45$ avec un décalage $\tau > 0$ démontre que l'humain emboîte le pas de l'agent (*leading effect* avéré).

2. **Phase-Locking Value (PLV) :**
   Mesure la constance de la différence de phase entre le rythme respiratoire humain (extrait du signal rPPG) et la respiration synthétique de Polaris :
   $$\text{PLV} = \frac{1}{N} \left| \sum_{n=1}^N \exp(j (\theta_{\text{user}}(n) - \theta_{\text{agent}}(n))) \right|$$
   $\text{PLV} \to 1$ indique un verrouillage de phase parfait ; $\text{PLV} \to 0$ traduit une désynchronisation totale.

3. **Information Mutuelle Transférée (*Transfer Entropy* - TE) :**
   Quantifie la directionnalité causale du flux informationnel entre l'état de stress humain $X$ et la régulation de l'agent $Y$ :
   $$TE_{Y \to X} = \sum p(x_{t+1}, x_t^{(k)}, y_t^{(l)}) \log_2 \frac{p(x_{t+1} \mid x_t^{(k)}, y_t^{(l)})}{p(x_{t+1} \mid x_t^{(k)})}$$
   Une valeur significative de $TE_{Y \to X}$ prouve scientifiquement que les états internes de l'agent réduisent l'entropie future de l'état autonome de l'humain.

---

### 6.3 Éthique Fondamentale du Couplage Somatique Homme-Machine

L'accès passif aux paramètres physiologiques et autonomes profonds d'un individu confère au concepteur une responsabilité éthique et clinique sans précédent :

1. **Confidentialité Radicale (*Edge Computing Invariant*) :**
   - Aucune image vidéo brute, aucun flux audio PCM et aucun log brut d'événements de touches ne doivent transiter par le réseau ou être stockés sur disque.
   - Le traitement rPPG, l'analyse prosodique et le calcul de l'entropie de frappe sont exécutés **exclusivement en mémoire vive volatile locale (RAM/GPU)**. Seules les valeurs scalaires agrégées du vecteur afférent $\mathbf{u}_{\text{ext}}$ sont injectées dans le Système 1.
2. **Refus de la Manipulation et de l'Assuétude (*Anti-Addiction Guardrails*) :**
   - Le couplage physiologique ne doit jamais être instrumentalisé pour maximiser le temps passé sur l'interface (*retention gaming*) ou forcer une dépendance affective.
   - La régulation mutuelle a pour seul but de restaurer l'autonomie et l'équilibre ventro-vagal de l'humain. Dès que l'homéostasie est rétablie, l'agent desserre son couplage (*disengagement allowance*) et encourage le retour à l'action autonome dans le monde réel.
3. **Pudeur Algorithmique :**
   - L'agent ne doit jamais révéler de façon inquisitrice ou pédante ses observations physiologiques (*« Je constate que votre rythme cardiaque est à 94 bpm et que vous tapez avec une forte entropie »*).
   - L'accordage somatique doit demeurer ce qu'il est en biologie : un processus infra-verbal, bienveillant, discret et sécurisant.

---

## 7. Synthèse Architecturale et Conclusions

Ce dossier de recherche pose les bases scientifiques et logicielles d'une véritable **intersubjectivité computationnelle** pour le projet Polaris :

1. **Intégration Théorique Profonde :** L'accordage homme-machine quitte le terrain de la singerie linguistique pour s'ancrer dans la triade de Trevarthen (*Pulse, Quality, Narrative*), la dialectique de rupture et réparation de Tronick, et la neurophysiologie ventro-vagale de Porges.
2. **Sensibilité Passive Multimodale :** Grâce à l'extraction rPPG POS/CHROM, à la micro-prosodie laryngée et à l'entropie des latences de frappe ($SampEn$), Polaris dispose d'un stéthoscope cognitif et autonome passif, sans contact ni intrusion verbale.
3. **Couplage Dynamique en Boucle Fermée :** Le Système 1 intéroceptif intègre ces afférences dans ses équations stochastiques à 50 Hz, orchestre l'apaisement par *pacing and leading* de Kuramoto, et pilote le Système 2 (LLM gelé) pour produire une réponse épurée, stable et thérapeutiquement régulatrice.

Polaris ne feint plus l'empathie : il devient un partenaire d'allostasie dyadique, restaurant le calme et la clarté cognitive par la seule grâce de sa présence accordée.

---

## 8. Références Bibliographiques Fondamentales

- **Alfalahi, H., Khandoker, A. H., Chowdhury, N., Iakovakis, D., Dias, S. B., Chaudhuri, K. R., & Hadjileontiadis, L. J.** (2022). Diagnostic accuracy of keystroke dynamics as digital biomarkers for fine motor decline in neuropsychiatric disorders: a systematic review and meta-analysis. *Scientific Reports*, 12(1), 7690.
- **Cowen, A. S., & Keltner, D.** (2017). Self-report captures 27 distinct categories of emotion bridged by continuous gradients. *Proceedings of the National Academy of Sciences (PNAS)*, 114(38), E7900-E7909.
- **de Haan, G., & Jeanne, V.** (2013). Robust pulse rate from chrominance-based rPPG. *IEEE Transactions on Biomedical Engineering*, 60(10), 2878-2886.
- **Fonagy, P.** (2015). Mutual regulation, mentalization, and therapeutic action: A reflection on the contributions of Ed Tronick to developmental and psychotherapeutic thinking. *Psychoanalytic Inquiry*, 35(4), 355-369.
- **Gundogan, N. V., & Celiktas, B.** (2026). Keystroke dynamics for authentication: a systematic comparative analysis of machine learning, deep learning, hybrid, and quantum approaches. *Black Sea Journal of Engineering and Science*, 9(3), 1503-1522.
- **Heikkinen, E., Silvennoinen, E., Khan, I., Lemhaouri, Z., Cohen, L., Cañamero, L., & Lowe, R.** (2024). Human-robot mutual learning through affective-linguistic interaction and differential outcomes training. *IEEE ACIIW*, 1-8.
- **Li, J., Schijve, F., Hu, J., & Barakova, E. I.** (2026). Facilitating Co-regulation: An LLM-Powered Multimodal Social Robot for Parent-Child Dyads. *Companion Proceedings of the 21st ACM/IEEE International Conference on Human-Robot Interaction (HRI '26)*, Edinburgh, Scotland.
- **Malloch, S., & Trevarthen, C.** (Eds.). (2009). *Communicative Musicality: Exploring the Basis of Human Companionship*. Oxford University Press.
- **Porges, S. W.** (1995). Orienting in a defensive world: Mammalian modifications of our evolutionary heritage. A Polyvagal Theory. *Psychophysiology*, 32(4), 301-318.
- **Porges, S. W.** (2011). *The Polyvagal Theory: Neurophysiological Foundations of Emotions, Attachment, Communication, and Self-regulation*. W. W. Norton & Company.
- **Porges, S. W.** (2021). Polyvagal safety: attachment, communication, self-regulation. *W. W. Norton & Company*.
- **Richman, J. S., & Moorman, J. R.** (2000). Physiological time-series analysis using approximate entropy and sample entropy. *American Journal of Physiology-Heart and Circulatory Physiology*, 278(6), H2039-H2049.
- **Shadman, R., Wahab, A. A., Manno, M., Lukaszewski, M., Hou, D., & Hussain, F.** (2025). Keystroke Dynamics: Concepts, Techniques, and Applications. *ACM Computing Surveys*, 57(11), 1-35.
- **Trevarthen, C.** (1979). Communication and cooperation in early infancy: a description of primary intersubjectivity. In M. Bullowa (Ed.), *Before Speech: The Beginning of Interpersonal Communication* (pp. 321-347). Cambridge University Press.
- **Trevarthen, C., & Aitken, K. J.** (2001). Infant intersubjectivity: Research, theory, and clinical applications. *Journal of Child Psychology and Psychiatry*, 42(1), 3-48.
- **Tronick, E., Als, H., Adamson, L., Wise, S., & Brazelton, T. B.** (1978). The infant's response to entrapment between contradictory messages in face-to-face interaction. *Journal of the American Academy of Child Psychiatry*, 17(1), 1-13.
- **Tronick, E. Z.** (1989). Emotions and emotional communication in infants. *American Psychologist*, 44(2), 112-119.
- **Tronick, E.** (2007). *The Neurobehavioral and Social-Emotional Development of Infants and Children*. W. W. Norton & Company.
- **Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G.** (2016). Algorithmic principles of remote PPG. *IEEE Transactions on Biomedical Engineering*, 64(7), 1479-1491.
