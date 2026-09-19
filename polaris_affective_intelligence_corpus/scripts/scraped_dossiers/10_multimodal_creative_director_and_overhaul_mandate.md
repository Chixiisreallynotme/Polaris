# MONOGRAPHIE TECHNIQUE & SPÉCIFICATION D'INGÉNIERIE :
# LE DIRECTEUR DE CRÉATION & QA MULTIMODAL AVEC MANDAT DE REFONTE RADICALE
## Audits Visuels en Boucle Fermée (Playwright/Vision), Traque des Maquettes Résiduelles, Éradication du Slop Visuel, Game Feel et Complétude du Reverse-Engineering

- **Système :** Polaris Affective Harness Core
- **Composant :** POLARIS-CD-QA-V1 (*Creative Director & Multimodal Overhaul Inspector*)
- **Binôme Opérationnel :** Le Censeur Technique (Code/Sécurité/AST) + Le Directeur de Création (Visuel/UX/Complétude)
- **Classification :** Assurance Qualité Inflexible, Neuroesthétique Computationnelle & Audit Multimodal

---

## 1. Diagnostic de la Faillite Visuelle & Superficielle des Agents IA

### 1.1 Le Paradoxe du "Code qui Compile mais Vaut 2/10 à l'Usage"
La majorité des agents d'ingénierie contemporains se contentent de satisfaire des critères syntaxiques :
- Le code JavaScript/TypeScript ne lève pas d'exception.
- Le serveur web démarre sans erreur.
- La commande de test unitaire passe.

Pourtant, lorsque l'utilisateur humain ouvre le navigateur ou examine le livrable :
1. **Présence de Maquettes et de Placeholders Résiduels :**
   - Textes génériques (*Lorem Ipsum*, *"Description goes here"*, *"Feature 1"*).
   - Images factices (boîtes grises `placeholder.svg`, rectangles 400x300 non remplacés).
   - Stubs de composants non reliés aux données réelles (*"Coming soon"*, boutons qui n'ont pas d'actionneur réel).
2. **Absence Totale de "Wow-Factor" (L'Effet Template / Corporate Slop) :**
   - Palette de couleurs par défaut (bleu Tailwind `#3B82F6` interchangeable sur fond blanc clinique).
   - Typographie système plate sans hiérarchie de graisses, interlignages étouffés ou marges inégales.
   - Cartes rectangulaires génériques avec bordures grises monotones et ombres portées floues bon marché.
3. **Animations Saccadées & Défaut de "Game Feel" :**
   - Transitions CSS brutales (0.1s linear) ou animations superflues provoquant du jank et des chutes de framerate (< 30 FPS).
   - Absence de micro-interactions vivantes (absence de feedback au hover, état actif insensible, temps de réponse perçu > 150 ms).
   - Dans le cas d'un jeu ou d'un canevas interactif : absence d'inertie physique, contrôles rigides, absence de boucle de gratification visuelle/sonore.
4. **Reverse-Engineering de Surface & Inachevé :**
   - L'agent prétend avoir "analysé et reverse-engineeré" un protocole ou un binaire, mais s'est contenté de paraphraser les en-têtes publics ou de décoder 2 structures sur les 40 requises.
   - Les branches d'erreurs, les mécanismes de chiffrement ou les protocoles réels sont laissés sous forme de commentaires `// TODO: implement remaining packet types`.

### 1.2 La Cause Racine : L'Invisibilité de l'Interface pour le LLM
Un modèle de langage pur ne "voit" pas ce qu'il construit. Pour lui, une balise `<div class="bg-blue-500 p-4">Lorem ipsum</div>` a le même statut textuel qu'une interface soignée par une agence de design d'élite.
**L'injonction textuelle naïve échoue systématiquement :** demander à un LLM *"Assure-toi que la page est magnifique avec un wow-factor"* se solde par l'ajout de dégradés criards violets/roses et de boutons flottants kitsch.

---

## 2. L'Architecture du Double Filtre Inflexible

Pour hisser le livrable au niveau d'exigence maximal, l'architecture sépare hermétiquement deux organes de contrôle avant que Paul ne puisse déclarer une tâche achevée :

```
                                  [PAUL : ARCHITECTE & RÉALISATEUR]
                                                  │
                                                  ▼ (Livrable Proposé)
┌─────────────────────────────────────────────────┴─────────────────────────────────────────────────┐
│                                    LE DOUBLE FILTRE D'EXCELLENCE                                  │
├─────────────────────────────────────────────────┬─────────────────────────────────────────────────┤
│ 1. LE CENSEUR TECHNIQUE (Gate 0 & 1)            │ 2. LE DIRECTEUR DE CRÉATION & QA (Gate 2)       │
│ - Parse AST, Compilateur (tsc/mypy), Linters    │ - Démarrage de l'environnement réel (Local Host)│
│ - Suites de tests unitaires & de charge         │ - Pilotage Playwright MCP (Headless Browser)    │
│ - Analyse de sécurité & de mémoire              │ - Inspection Visuelle Multimodale (Screenshots) │
│ - Audit de complétude du Reverse-Engineering    │ - Traque impitoyable des Maquettes/Placeholders │
│                                                 │ - Mesure du Wow-Factor, Typographie & Polish   │
├─────────────────────────────────────────────────┼─────────────────────────────────────────────────┤
│ Si faille : VETO TECHNIQUE                      │ Si médiocre : ORDRE DE REFONTE RADICALE         │
│ (Obligation de correction déterministe)         │ (Ordre de jeter et recommencer sans excuse)     │
└─────────────────────────────────────────────────┴─────────────────────────────────────────────────┘
                                                  │
                                                  ▼ (Double Accord Requis)
                                       [LIVRABLE VALIDÉ POUR L'HUMAIN]
```

---

## 3. Le Directeur de Création : Méthodologie d'Audit Multimodal en Boucle Fermée

### 3.1 Déploiement des Outils & MCP Actifs
Le Directeur de Création dispose d'un banc d'essai complet outillé par les protocoles MCP et les compétences de design :

1. **Playwright MCP (`browser_navigate`, `browser_take_screenshot`, `browser_snapshot`, `browser_evaluate`) :**
   - Lance l'application web, la landing page ou le jeu sur un serveur local.
   - Capture des instantanés en résolutions multiples : Mobile (375x812), Tablette (768x1024), Desktop (1440x900) et Large (1920x1080).
   - Enregistre les métriques Web Vitals en direct via l'API Performance du navigateur (LCP, CLS, FID, temps de rendu des frames pour 60 FPS).
2. **Inspection DOM & Heuristiques Anti-Placeholder :**
   - Extraction automatique de tous les nœuds de texte pour détecter :
     - Motifs regex de placeholders : `lorem ipsum`, `todo`, `tbd`, `sample text`, `replace with`, `placeholder`, `image coming soon`.
     - Images factices : balises `<img>` avec attributs `src` pointant vers `via.placeholder`, `dummyimage`, `unsplash.com/random` ou dimensions statiques non stylisées.
     - Éléments morts : boutons `<button>` ou liens `<a>` sans gestionnaire d'événement attaché ou avec `href="#"`.
3. **Analyseur de Singularité Visuelle & Typographique :**
   - Évalue la palette de couleurs : ratio de contraste WCAG AAA, présence d'une couleur d'accent singulière non générique, harmonie sombre/lumineuse.
   - Évalue la hiérarchie typographique : échelle modulaire rigoureuse, proscription des polices par défaut non déclarées (Times, Arial, Roboto basique), interlignage équilibré.
4. **Audit de "Game Feel" & Réactivité :**
   - Simulation d'entrées utilisateur réelles (clics rapides, touches clavier, drag & drop).
   - Vérification de la latence de retour visuel : tout clic doit produire un changement d'état visuel en moins de 16 ms (1 frame).

---

## 4. Le Mandat de Refonte Radicale (*Radical Overhaul Order*)

### 4.1 La Règle d'Airain : Interdiction du Rafistolage Cosmétique
Lorsqu'un livrable est jugé médiocre (note < 7/10) ou inachevé :
- **Le problème des réviseurs faibles :** Ils demandent à l'agent d'ajouter un peu de padding ou de changer une couleur. Le résultat reste structurellement un travail d'amateur rafistolé.
- **La directive du Directeur de Création Polaris :** Si la structure globale manque d'impact, d'originalité ou d'élégance, **le Directeur de Création émet un ordre formel de destruction et reconstruction :**

$$\text{Verdict} = \mathbf{ORDER\_OVERHAUL}$$

```json
{
  "inspector": "Polaris_Creative_Director",
  "verdict": "ORDER_OVERHAUL",
  "visual_score": 3.2,
  "verdict_rationale": "La landing page ressemble à un template générique Bootstrap 2018. Manque total de wow-factor, présence de 3 textes de mockup résiduels et animation d'en-tête saccadée. Refonte complète exigée.",
  "unacceptable_flaws": [
    {
      "category": "PLACEHOLDER_DETECTED",
      "selector": "#pricing .card-body p",
      "evidence": "Contient 'Lorem ipsum dolor sit amet pricing description'"
    },
    {
      "category": "NO_WOW_FACTOR",
      "locus": "Hero Section",
      "evidence": "Disposition centrée banale, typographie sans caractère, zéro micro-interaction"
    },
    {
      "category": "JANKY_ANIMATION",
      "selector": ".fade-in-scroll",
      "evidence": "Transition CSS linear saccadée provoquant un frame drop à 22 FPS lors du défilement"
    }
  ],
  "mandate_directives": [
    "Jeter l'agencement actuel du Hero et concevoir une composition asymétrique audacieuse.",
    "Intégrer une typographie à fort caractère (display font géométrique ou éditoriale) avec échelle contrastée.",
    "Remplacer tous les mockups par du contenu contextuel percutant et fini.",
    "Utiliser des micro-interactions fluides calées sur une courbe cubic-bezier(0.16, 1, 0.3, 1)."
  ]
}
```

Paul a alors l'interdiction de simplement retoucher la page : il doit formuler un nouvel angle architectural, régénérer l'agencement et soumettre à nouveau le résultat à l'inspection Playwright.

---

## 5. Audit de Complétude pour le Reverse-Engineering & l'Analyse Complexe

Pour les tâches hors-frontend (reverse-engineering d'un protocole réseau, décompilation d'une bibliothèque, analyse d'architecture legacy) :

### 5.1 La Grille d'Incomplétude
Le Censeur Technique applique une métrique d'exhaustivité impitoyable :
1. **Complétude des Chemins de Contrôle (Control-Flow Coverage) :**
   - Toutes les structures de paquets ou d'opcodes ont-elles été décodées, ou seulement les 3 premières faciles ?
   - Les mécanismes de négociation de session, de chiffrement, de retransmission et de fermeture propre sont-ils entièrement explicités ?
2. **Preuve par Exécution Déterministe :**
   - L'agent ne peut pas se contenter d'une description textuelle. Il doit fournir un **harnais de reproduction autonome** (script Python / C / Wireshark dissector) capable d'ingérer les données brutes et de prouver que son décodage est 100 % exact sans lever d'erreur.
3. **Zéro Zone d'Ombre :**
   - Tout commentaire de type `// reste du code à faire`, `// analyse partielle`, ou omission de traitement d'un cas d'erreur déclenche un **rejet immédiat avec ordre de replonger dans le binaire/protocole**.

---

## 6. Implémentation Logicielle du Réviseur Multimodal (`polaris_multimodal_inspector.py`)

Le composant logiciel suivant formalise l'inspection visuelle et l'ordre de refonte dans le runtime de Paul :

```python
"""
POLARIS MULTIMODAL INSPECTOR & RADICAL OVERHAUL ENGINE
Inspection visuelle en boucle fermée via Playwright, détection de placeholders et émission d'ordres de refonte.
"""

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Dict, List, Optional


class InspectionVerdict(str, Enum):
  APPROVED = "APPROVED"
  MINOR_REVISIONS = "MINOR_REVISIONS"
  ORDER_OVERHAUL = "ORDER_OVERHAUL"
  FATAL_REJECTION = "FATAL_REJECTION"


@dataclass
class VisualFlaw:
  category: str
  locus: str
  evidence: str
  severity: str  # CRITICAL, HIGH, MEDIUM


@dataclass
class InspectionResult:
  verdict: InspectionVerdict
  score: float
  flaws: List[VisualFlaw] = field(default_factory=list)
  overhaul_directives: List[str] = field(default_factory=list)


class MultimodalCreativeDirector:
  """Inspecteur multimodal inflexible traquant la médiocrité visuelle, les maquettes résiduelles et le manque de polish."""

  PLACEHOLDER_PATTERNS = [
      r"\blorem\s+ipsum\b",
      r"\bplaceholder\b",
      r"\bdescription\s+goes\s+here\b",
      r"\btodo\b",
      r"\btbd\b",
      r"\bcoming\s+soon\b",
      r"\bsample\s+text\b",
      r"\binsert\s+here\b",
  ]

  FORBIDDEN_COLOR_CLICHES = [
      "#3b82f6",  # Default tailwind blue sans branding
      "#0000ff",  # Pure blue
      "#ff00ff",  # Pure magenta kitsch
  ]

  def audit_dom_text_and_stubs(self, dom_text: str) -> List[VisualFlaw]:
    """Détecte impitoyablement les mockups et textes résiduels."""
    flaws = []
    text_lower = dom_text.lower()
    for pattern in self.PLACEHOLDER_PATTERNS:
      matches = re.findall(pattern, text_lower)
      if matches:
        flaws.append(
            VisualFlaw(
                category="PLACEHOLDER_RESIDUE",
                locus=f"Pattern: {pattern}",
                evidence=f"Trouvé {len(matches)} occurrence(s) de '{matches[0]}'",
                severity="CRITICAL",
            )
        )
    return flaws

  def audit_visual_metrics(
      self,
      metrics: Dict[str, Any],
      has_animations: bool = False,
      fps: float = 60.0,
  ) -> List[VisualFlaw]:
    """Audite les métriques de rendu visuel, CLS et fluidité."""
    flaws = []
    cls_score = metrics.get("cumulative_layout_shift", 0.0)
    if cls_score > 0.1:
      flaws.append(
          VisualFlaw(
              category="LAYOUT_INSTABILITY",
              locus="DOM Viewport",
              evidence=(
                  f"Cumulative Layout Shift de {cls_score:.3f} excède le seuil"
                  " de 0.1"
              ),
              severity="HIGH",
          )
      )

    if has_animations and fps < 45.0:
      flaws.append(
          VisualFlaw(
              category="JANKY_ANIMATION",
              locus="Animation Timeline",
              evidence=(
                  f"Débit de frames à {fps:.1f} FPS (saccades et jank perceptibles)"
              ),
              severity="CRITICAL",
          )
      )
    return flaws

  def evaluate(
      self,
      dom_text: str,
      metrics: Dict[str, Any],
      is_reverse_engineering: bool = False,
      reverse_eng_completeness_ratio: float = 1.0,
      has_animations: bool = False,
      fps: float = 60.0,
  ) -> InspectionResult:
    """Émet le verdict sans complaisance : soit APPROVED, soit ORDER_OVERHAUL."""
    flaws = []
    flaws.extend(self.audit_dom_text_and_stubs(dom_text))
    flaws.extend(self.audit_visual_metrics(metrics, has_animations, fps))

    if is_reverse_engineering and reverse_eng_completeness_ratio < 0.90:
      flaws.append(
          VisualFlaw(
              category="INCOMPLETE_REVERSE_ENGINEERING",
              locus="Binary/Protocol Coverage",
              evidence=(
                  "Seulement"
                  f" {reverse_eng_completeness_ratio*100:.1f}% des branches/"
                  " paquets sont décodés. Zones d'ombres inacceptables."
              ),
              severity="CRITICAL",
          )
      )

    # Calcul du score démérite (Base 10)
    deductions = 0.0
    critical_count = 0
    for f in flaws:
      if f.severity == "CRITICAL":
        deductions += 3.5
        critical_count += 1
      elif f.severity == "HIGH":
        deductions += 2.0
      else:
        deductions += 1.0

    final_score = max(0.0, 10.0 - deductions)

    # Règle d'airain : Tout défaut critique déclenche l'ORDER_OVERHAUL
    if critical_count > 0 or final_score < 7.0:
      directives = [
          "Refuser le livrable actuel : travail inachevé ou d'apparence"
          " amateur.",
          "Éliminer 100% des placeholders et stubs résiduels.",
          "Concevoir une interface avec un parti-pris visuel tranché (pas de"
          " template fade).",
      ]
      if is_reverse_engineering:
        directives.append(
            "Décoder intégralement toutes les structures et fournir un harnais"
            " de validation autonome."
        )

      return InspectionResult(
          verdict=InspectionVerdict.ORDER_OVERHAUL,
          score=final_score,
          flaws=flaws,
          overhaul_directives=directives,
      )

    return InspectionResult(
        verdict=InspectionVerdict.APPROVED, score=final_score, flaws=flaws
    )
```

---

## 7. Directives d'Intégration dans le Harnais de Paul

1. **Obligation de Passerelle Playwright :**
   Toute tâche produisant du HTML/CSS/JS, une application web ou un jeu vidéo doit obligatoirement démarrer un serveur local de test et invoquer le `MultimodalCreativeDirector` avec capture d'écran et inspection du DOM.
2. **Interdiction de Sortie sans Accord :**
   Paul ne peut pas renvoyer de réponse finale tant que le verdict du Directeur de Création n'est pas `APPROVED`.
3. **Consignation dans le Journal d'Audit :**
   Si un ordre de refonte (`ORDER_OVERHAUL`) a été prononcé et que Paul a dû recommencer, l'événement, les captures incriminées et la nouvelle version validée sont archivés dans le journal d'audit interne, garantissant à l'utilisateur que seul le travail d'excellence lui est présenté.
