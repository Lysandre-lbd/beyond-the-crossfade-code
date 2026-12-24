"""Figures du rapport et de la présentation.

Rôle : dessiner trois figures à partir des chiffres déjà mesurés, sans rien recalculer :
1. `tests_1_2_3.png` : réussite aux tests 1 à 3, sur le test, pour les témoins et le juge ;
2. `anti_raccourci.png` : le test 2 quand on laisse un blanc entre X et Y ;
3. `fuite_entrainement.png` : réussite au test 2 en validation, époque par époque, pour le juge sur les
   fenêtres encodées seules et pour le même juge sur l'encodage de l'extrait entier (la fuite).

Sources des chiffres (recopiés tels quels) :
- test : dernière cellule de `05_juge.ipynb` (fichier Drive `mesures/juge_test.csv`) ;
- courbes : fichiers Drive `juge_poids/juge_asym_seul_historique.csv` et sortie d'entraînement de
  `05_juge.ipynb` pour `juge_asym_entier`.

Sortie : `analysis/figures/*.png`, dans le dossier parent de `src/`. Usage : python3 figures.py (il faut matplotlib).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SORTIE = Path(__file__).resolve().parents[1] / "analysis" / "figures"
SORTIE.mkdir(parents=True, exist_ok=True)

# Palette catégorielle (ordre fixe), surface et encres claires
JUGE, SYM, MFCC, COS, ENTIER = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
SURFACE, ENCRE, ENCRE_2, GRILLE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRILLE, "axes.labelcolor": ENCRE_2, "xtick.color": ENCRE_2, "ytick.color": ENCRE_2,
    "text.color": ENCRE, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRILLE, "grid.linewidth": 0.8,
})

# ---------- 1. Tests 1 à 3 sur le test (841 titres) ----------
modeles = [("Témoin cosinus", COS, [97.5, 50.0, 68.0]),
           ("Témoin MFCC", MFCC, [93.7, 50.0, 70.2]),
           ("Juge symétrique", SYM, [99.8, 50.0, 77.6]),
           ("Juge asymétrique", JUGE, [100.0, 93.2, 91.3])]
tests = ["Test 1\nautre chanson", "Test 2\nordre inversé", "Test 3\nmême chanson, plus loin"]
fig, ax = plt.subplots(figsize=(9, 4.6))
largeur, ecart = 0.19, 0.02
for k, (nom, couleur, valeurs) in enumerate(modeles):
    xs = [i + (k - 1.5) * (largeur + ecart) for i in range(3)]
    ax.bar(xs, valeurs, largeur, color=couleur, label=nom, zorder=3)
    for x, v in zip(xs, valeurs):
        ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=ENCRE_2)
ax.axhline(50, color=ENCRE_2, linestyle=(0, (4, 3)), linewidth=1, zorder=2, label="Hasard : 50 %")
ax.set_xticks(range(3), tests)
ax.set_ylim(0, 110)
ax.set_yticks(range(0, 101, 25))
ax.set_ylabel("Paires bien classées (%)")
ax.set_title("Tests 1 à 3 sur 841 titres jamais vus : seul le juge asymétrique voit l'ordre", loc="left", fontsize=12)
ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9.5)
fig.tight_layout()
fig.savefig(SORTIE / "tests_1_2_3.png", dpi=200)
plt.close(fig)

# ---------- 2. Anti-raccourci : test 2 avec un blanc entre X et Y ----------
blancs = [0, 0.5, 1.0]
juge = [93.2, 75.7, 71.8]
bas = [92.4, 74.2, 70.2]
haut = [94.0, 77.2, 73.3]
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.fill_between(blancs, bas, haut, color=JUGE, alpha=0.18, linewidth=0, zorder=2)
ax.plot(blancs, juge, color=JUGE, linewidth=2, marker="o", markersize=8, zorder=3,
        markeredgecolor=SURFACE, markeredgewidth=2, label="Juge asymétrique")
for x, v in zip(blancs, juge):
    if x == 0:   # à gauche du point, pour ne pas toucher le losange de la fuite
        ax.text(x - 0.04, v, f"{v:.1f} %".replace(".", ","), ha="right", va="center", fontsize=10, color=ENCRE)
    else:
        ax.text(x, v + 2.2, f"{v:.1f} %".replace(".", ","), ha="center", fontsize=10, color=ENCRE)
ax.plot([0], [98.6], marker="D", markersize=8, color=ENTIER, linestyle="none", zorder=3,
        markeredgecolor=SURFACE, markeredgewidth=2, label="Même juge, extrait entier (fuite)")
ax.text(0.05, 98.6, "98,6 %", va="center", fontsize=10, color=ENCRE)
ax.axhline(50, color=ENCRE_2, linestyle=(0, (4, 3)), linewidth=1)
ax.text(1.0, 51, "témoins et hasard : 50 %", fontsize=9, color=ENCRE_2, ha="right", va="bottom")
ax.set_xticks(blancs, ["collés (0 s)", "blanc 0,5 s", "blanc 1 s"])
ax.set_xlim(-0.22, 1.12)
ax.set_ylim(40, 105)
ax.set_ylabel("Test 2 : ordre bien classé (%)")
ax.set_title("Avec un blanc, le juge perd la soudure mais garde une direction", loc="left", fontsize=12)
ax.legend(frameon=False, loc="lower left", fontsize=10)
fig.tight_layout()
fig.savefig(SORTIE / "anti_raccourci.png", dpi=200)
plt.close(fig)

# ---------- 3. Fuite : test 2 en validation, époque par époque ----------
seul = [85.4, 87.46, 88.67, 89.04, 90.4, 90.38, 90.85, 91.37, 91.13, 92.0, 90.52, 91.65, 91.58, 91.77, 91.83, 91.44,
        92.38, 91.62, 92.12, 92.21, 92.62, 92.71, 92.21, 92.33, 91.92, 92.67, 92.65, 92.27, 92.15, 92.9, 92.6, 92.75]
entier = [79.2, 96.5, 96.9, 98.1, 97.9, 98.4, 98.3, 98.6, 98.7, 98.8, 98.5, 98.6, 98.5, 98.7, 98.8, 98.9, 98.7, 98.9,
          98.6, 98.7, 99.0, 98.8, 98.9, 98.8, 98.9, 98.9, 98.7, 98.8]
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.plot(range(1, len(entier) + 1), entier, color=ENTIER, linewidth=2)
ax.plot(range(1, len(seul) + 1), seul, color=JUGE, linewidth=2)
ax.text(len(entier) + 0.5, entier[-1], "extrait entier\n(MERT voit Y)", va="center", fontsize=10, color=ENCRE)
ax.text(len(seul) + 0.5, seul[-1], "fenêtres seules", va="center", fontsize=10, color=ENCRE)
ax.axvline(26, color=JUGE, linewidth=1, linestyle=(0, (2, 2)))
ax.text(25.6, 80, "époque gardée\n(fenêtres seules)", ha="right", fontsize=9, color=ENCRE_2)
ax.set_xlim(0, 40)
ax.set_ylim(75, 101)
ax.set_xlabel("Époque")
ax.set_ylabel("Test 2 en validation (%)")
ax.set_title("La fuite de MERT : environ 6 points de trop au test 2", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(SORTIE / "fuite_entrainement.png", dpi=200)
plt.close(fig)

print("Figures écrites dans", SORTIE)
