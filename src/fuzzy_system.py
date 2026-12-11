"""
Système d'inférence flou de type Mamdani : priorité de prise en charge de la rétinopathie diabétique.

Entrées
    S : sévérité attendue,        S = sum_k k * p_k   dans [0, 4]   (sortie du CNN)
    C : confiance du CNN,         C = max_k p_k       dans [0, 1]   (sortie du CNN)
    A : ancienneté du diabète,    en années           dans [0, 30]  (saisie du médecin)
Sortie
    P : priorité de prise en charge dans [0, 100]
        -> Contrôle annuel | Contrôle rapproché | Consultation urgente

Inférence
    ET = min, implication = min (troncature), agrégation = max, défuzzification = centre de gravité.

Le moteur est écrit à la main (numpy + fonctions d'appartenance de scikit-fuzzy) plutôt qu'avec
skfuzzy.control, pour récupérer la force de chaque règle : c'est la base de l'explicabilité.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import skfuzzy as fuzz

# ---------------------------------------------------------------------------
# 1. Variables linguistiques
# ---------------------------------------------------------------------------
UNIVERSES = {
    "S": np.linspace(0.0, 4.0, 401),
    "C": np.linspace(0.0, 1.0, 201),
    "A": np.linspace(0.0, 30.0, 301),
    "P": np.linspace(0.0, 100.0, 1001),
}

VAR_NAMES = {
    "S": "la sévérité",
    "C": "la confiance",
    "A": "l'ancienneté du diabète",
    "P": "la priorité",
}

UNITS = {"S": "grade (0-4)", "C": "probabilité", "A": "années", "P": "score (0-100)"}

# (forme, paramètres) — 'trap' = trapèze [a, b, c, d], 'tri' = triangle [a, b, c].
# Calibré sur l'ensemble de validation (366 images, CNN EfficientNet-B3), voir calibration_report :
#   S médiane par grade réel : 0 -> 0,13 | 1 -> 1,33 | 2 -> 2,03 | 3 -> 2,98 | 4 -> 2,69 ; grade 2 q90 = 2,66
#   C : sous 0,7 le CNN se trompe 49 % du temps, au-dessus de 0,8 seulement 10 % -> frontière à 0,7
DEFAULT_MF = {
    "S": {
        "Faible": ("trap", [0.0, 0.0, 0.6, 1.5]),       # grade 0 : q90 = 0,43
        "Moyenne": ("tri", [1.0, 2.0, 3.0]),            # grade 2 : médiane 2,03
        "Élevée": ("trap", [2.4, 3.2, 4.0, 4.0]),       # grade 3 : médiane 2,98
    },
    "C": {
        "Faible": ("trap", [0.0, 0.0, 0.6, 0.8]),
        "Haute": ("trap", [0.6, 0.8, 1.0, 1.0]),        # croisement à 0,7
    },
    "A": {
        "Récente": ("trap", [0.0, 0.0, 5.0, 12.0]),
        "Ancienne": ("trap", [8.0, 15.0, 30.0, 30.0]),
    },
    "P": {
        "Contrôle annuel": ("trap", [0.0, 0.0, 20.0, 40.0]),
        "Contrôle rapproché": ("tri", [25.0, 50.0, 75.0]),
        "Consultation urgente": ("trap", [60.0, 80.0, 100.0, 100.0]),
    },
}

# ---------------------------------------------------------------------------
# 2. Base de règles : 3 termes (S) x 2 (C) x 2 (A) = 12 combinaisons, toutes couvertes.
#    "origine" = règle du cahier des charges dont la combinaison découle.
# ---------------------------------------------------------------------------
ANNUEL, RAPPROCHE, URGENT = "Contrôle annuel", "Contrôle rapproché", "Consultation urgente"

RULES = [
    # S          C         A           -> P         origine
    ("Faible",  "Haute",  "Récente",  ANNUEL,      "R5"),
    ("Faible",  "Haute",  "Ancienne", ANNUEL,      "R5"),
    ("Faible",  "Faible", "Récente",  RAPPROCHE,   "R6 (prudence)"),
    ("Faible",  "Faible", "Ancienne", RAPPROCHE,   "R6 (prudence)"),
    ("Moyenne", "Haute",  "Récente",  RAPPROCHE,   "R4"),
    ("Moyenne", "Faible", "Récente",  RAPPROCHE,   "R4"),
    ("Moyenne", "Haute",  "Ancienne", URGENT,      "R3"),
    ("Moyenne", "Faible", "Ancienne", URGENT,      "R3"),
    ("Élevée",  "Haute",  "Récente",  URGENT,      "R1"),
    ("Élevée",  "Haute",  "Ancienne", URGENT,      "R1"),
    # R2 du cahier des charges ("Élevée ET confiance Faible -> Contrôle rapproché") a été modifiée :
    #  1. avec R3, elle rendait un patient PLUS sévère MOINS prioritaire (P chutait de 82 à 64) ;
    #  2. sur le test, une confiance faible avec S élevée = CNN qui hésite entre les grades 3 et 4,
    #     tous deux urgents (ex. S = 3,50, C = 0,59) : R2 sous-triait ces patients.
    # Principe retenu (cohérent avec R6) : une confiance faible ne peut qu'AUGMENTER la priorité.
    ("Élevée",  "Faible", "Récente",  URGENT,      "R2 révisée (prudence)"),
    ("Élevée",  "Faible", "Ancienne", URGENT,      "R2 révisée (prudence)"),
]


def rule_text(rule) -> str:
    """Règle en langage naturel, lisible par un non-informaticien."""
    s, c, a, p, _ = rule
    return (f"SI {VAR_NAMES['S']} est {s} ET {VAR_NAMES['C']} est {c} "
            f"ET {VAR_NAMES['A']} est {a} ALORS {p}")


# ---------------------------------------------------------------------------
# 3. Résultat d'une inférence
# ---------------------------------------------------------------------------
@dataclass
class RuleActivation:
    number: int            # numéro de la règle (1 à 12)
    text: str              # règle en français
    origin: str            # règle du cahier des charges (R1 à R6)
    output: str            # terme de sortie
    strength: float        # force d'activation = min des degrés des conditions


@dataclass
class FuzzyResult:
    inputs: dict                      # {"S": .., "C": .., "A": ..}
    priority: float                   # score défuzzifié dans [0, 100]
    label: str                        # terme de sortie dominant au score obtenu
    memberships: dict                 # {var: {terme: degré}}
    rules: list                       # RuleActivation, triées par force décroissante
    aggregated: np.ndarray = field(repr=False)   # sortie agrégée (pour les graphiques)

    @property
    def active_rules(self) -> list:
        return [r for r in self.rules if r.strength > 0]


# ---------------------------------------------------------------------------
# 4. Moteur d'inférence Mamdani
# ---------------------------------------------------------------------------
class FuzzyPriority:
    def __init__(self, mf_params: dict | None = None, rules: list | None = None):
        self.mf_params = mf_params or DEFAULT_MF
        self.rules = rules or RULES
        self.mf = {var: {term: self._build(shape, params, UNIVERSES[var])
                         for term, (shape, params) in terms.items()}
                   for var, terms in self.mf_params.items()}

    @staticmethod
    def _build(shape: str, params, universe: np.ndarray) -> np.ndarray:
        if shape == "trap":
            return fuzz.trapmf(universe, params)
        if shape == "tri":
            return fuzz.trimf(universe, params)
        raise ValueError(f"Forme inconnue : {shape}")

    # -- étape 1 : fuzzification
    def fuzzify(self, S: float, C: float, A: float) -> dict:
        values = {"S": S, "C": C, "A": A}
        return {var: {term: float(fuzz.interp_membership(UNIVERSES[var], curve, values[var]))
                      for term, curve in self.mf[var].items()}
                for var in ("S", "C", "A")}

    # -- étapes 2 à 5 : règles, implication, agrégation, défuzzification
    def infer(self, S: float, C: float, A: float) -> FuzzyResult:
        S = float(np.clip(S, 0, 4))
        C = float(np.clip(C, 0, 1))
        A = float(np.clip(A, 0, 30))
        mu = self.fuzzify(S, C, A)

        universe = UNIVERSES["P"]
        aggregated = np.zeros_like(universe)
        activations = []
        for i, rule in enumerate(self.rules, start=1):
            s_term, c_term, a_term, p_term, origin = rule
            strength = min(mu["S"][s_term], mu["C"][c_term], mu["A"][a_term])        # ET = min
            clipped = np.fmin(strength, self.mf["P"][p_term])                          # implication = min
            aggregated = np.fmax(aggregated, clipped)                                  # agrégation = max
            activations.append(RuleActivation(i, rule_text(rule), origin, p_term, round(strength, 4)))

        if aggregated.sum() == 0:      # aucune règle active (impossible avec la base actuelle)
            priority = 50.0
        else:
            priority = float(fuzz.defuzz(universe, aggregated, "centroid"))           # centre de gravité

        out_mu = {term: float(fuzz.interp_membership(universe, curve, priority))
                  for term, curve in self.mf["P"].items()}
        label = max(out_mu, key=out_mu.get)
        mu["P"] = out_mu

        activations.sort(key=lambda r: -r.strength)
        return FuzzyResult({"S": S, "C": C, "A": A}, round(priority, 2), label, mu, activations, aggregated)

    def priority_grid(self, A: float, n: int = 41):
        """Surface de décision P(S, C) pour une ancienneté A fixée."""
        s_vals = np.linspace(0, 4, n)
        c_vals = np.linspace(0.2, 1, n)        # C >= 0,2 : avec 5 classes, max p_k >= 1/5
        grid = np.array([[self.infer(s, c, A).priority for s in s_vals] for c in c_vals])
        return s_vals, c_vals, grid


# ---------------------------------------------------------------------------
# 5. Graphiques (exigence EF6) — renvoient une figure matplotlib (utilisable dans Streamlit)
# ---------------------------------------------------------------------------
TERM_COLORS = ["#2e7d32", "#ef6c00", "#c62828"]


def plot_memberships(system: FuzzyPriority, result: FuzzyResult | None = None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, var in zip(axes.ravel(), ("S", "C", "A", "P")):
        for color, (term, curve) in zip(TERM_COLORS, system.mf[var].items()):
            ax.plot(UNIVERSES[var], curve, color=color, lw=2, label=term)
        if result is not None:
            x = result.priority if var == "P" else result.inputs[var]
            ax.axvline(x, color="black", ls="--", lw=1.2)
            if var == "P":
                ax.fill_between(UNIVERSES["P"], result.aggregated, color="gray", alpha=0.35,
                                label="Sortie agrégée")
        ax.set_title(f"{var} — {VAR_NAMES[var]}")
        ax.set_xlabel(UNITS[var])
        ax.set_ylabel("Degré d'appartenance")
        ax.set_ylim(-0.03, 1.08)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    return fig


def plot_surface(system: FuzzyPriority, ages=(3, 20), n: int = 41):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6 * len(ages), 5))
    for i, A in enumerate(ages, start=1):
        s_vals, c_vals, grid = system.priority_grid(A, n)
        Sg, Cg = np.meshgrid(s_vals, c_vals)
        ax = fig.add_subplot(1, len(ages), i, projection="3d")
        ax.plot_surface(Sg, Cg, grid, cmap="RdYlGn_r", vmin=0, vmax=100, edgecolor="none")
        ax.set_xlabel("Sévérité S")
        ax.set_ylabel("Confiance C")
        ax.set_zlabel("Priorité P")
        ax.set_zlim(0, 100)
        ax.set_title(f"Surface de décision — diabète depuis {A} ans")
        ax.view_init(elev=25, azim=-130)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Aide à la calibration sur la validation (val_predictions.csv du notebook)
# ---------------------------------------------------------------------------
def calibration_report(csv_path) -> "pd.DataFrame":
    """Quantiles de S et C par grade réel : base pour placer les fonctions d'appartenance."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    q = df.groupby("grade_reel")[["S", "C"]].quantile([0.1, 0.5, 0.9]).unstack()
    q.columns = [f"{v}_q{int(p * 100)}" for v, p in q.columns]
    q["n"] = df.groupby("grade_reel").size()
    return q.round(3)


if __name__ == "__main__":
    system = FuzzyPriority()
    # Deux vraies images du test (CNN v2) + un cas sûr et un cas grave
    cases = [
        ("Œil sain, CNN sûr", 0.07, 0.98, 5),
        ("9ad92f1c1542 : réel 2, CNN dit 1", 2.30, 0.43, 5),
        ("6531070bf03c : réel 2, CNN dit 4", 3.04, 0.41, 20),
        ("Cas grave, CNN sûr", 3.8, 0.92, 12),
    ]
    for name, S, C, A in cases:
        r = system.infer(S, C, A)
        print(f"\n{name}  (S={S}, C={C}, A={A} ans)")
        print(f"  -> Priorité {r.priority:.1f}/100 : {r.label}")
        for rule in r.active_rules[:3]:
            print(f"     [{rule.strength:.2f}] règle {rule.number} ({rule.origin}) : {rule.text}")
