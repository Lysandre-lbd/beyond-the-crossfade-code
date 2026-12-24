"""Répartir les titres en entraînement / validation / test, par artiste.

Rôle : écrire `repartition.csv`, qui dit pour chaque titre gardé dans quel paquet il va.

Règles :
- 80 % entraînement, 10 % validation, 10 % test, comptés en titres ;
- par artiste : tous les titres d'un même `artiste_principal` vont dans le même paquet, pour que le test ne
  porte que sur des artistes que le juge n'a jamais entendus ;
- aucun artiste ne doit peser plus de 5 % du test ou de la validation : les artistes qui ont plus de titres
  que ça (plus de 42) vont d'office en entraînement ;
- les autres artistes sont mélangés avec une graine fixe, puis versés un par un dans le test jusqu'à 10 %
  des titres, puis dans la validation jusqu'à 10 %, et le reste en entraînement.

Entrées : `manifeste.csv` (chemin en argument) et `instrumentaux.csv` (écrit par `instrumentaux.py` :
seuls les extraits gardés sont répartis).
Sortie : `repartition.csv` (dans le dossier parent de `src/`), colonnes `identifiant, partie`. Identifiants seulement.

Usage : python3 repartition.py <manifeste.csv>
"""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

GRAINE = 2026
PART_VALIDATION = 0.10
PART_TEST = 0.10
POIDS_MAX = 0.05          # part maximale d'un seul artiste dans le test ou la validation

dossier_juge = Path(__file__).resolve().parents[1]
manifeste = {x["identifiant"]: x["artiste_principal"]
             for x in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
gardes = [x["identifiant"] for x in csv.DictReader(open(dossier_juge / "instrumentaux.csv", encoding="utf-8"))
          if x["garde"] == "oui"]

# Titres de chaque artiste
titres_de = defaultdict(list)
for ident in gardes:
    titres_de[manifeste[ident]].append(ident)

n_total = len(gardes)
cible_test = round(PART_TEST * n_total)
cible_validation = round(PART_VALIDATION * n_total)
seuil = int(POIDS_MAX * cible_test)          # 5 % de 841 titres → 42

# 1. Les gros artistes vont d'office en entraînement.
gros = sorted(a for a, t in titres_de.items() if len(t) > seuil)
partie_de = {a: "entrainement" for a in gros}

# 2. Les autres sont mélangés (tri par nom d'abord, pour que le mélange ne dépende que de la graine).
autres = sorted(a for a in titres_de if a not in partie_de)
random.Random(GRAINE).shuffle(autres)

# 3. On remplit le test, puis la validation ; le reste va en entraînement.
compte = {"test": 0, "validation": 0}
for artiste in autres:
    if compte["test"] < cible_test:
        partie = "test"
    elif compte["validation"] < cible_validation:
        partie = "validation"
    else:
        partie = "entrainement"
    partie_de[artiste] = partie
    if partie in compte:
        compte[partie] += len(titres_de[artiste])

# Écriture
with open(dossier_juge / "repartition.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["identifiant", "partie"])
    for ident in sorted(gardes, key=int):
        w.writerow([ident, partie_de[manifeste[ident]]])

# Bilan et contrôles
print(f"Titres répartis : {n_total} (gardés à l'étape 1) | artistes : {len(titres_de)} | graine : {GRAINE}")
print(f"Seuil : plus de {seuil} titres → entraînement d'office : {len(gros)} artistes, "
      f"{sum(len(titres_de[a]) for a in gros)} titres")
for partie in ("entrainement", "validation", "test"):
    artistes = [a for a, p in partie_de.items() if p == partie]
    n = sum(len(titres_de[a]) for a in artistes)
    plus_gros = max(artistes, key=lambda a: len(titres_de[a]))
    print(f"  {partie:<13}: {n:5d} titres ({100 * n / n_total:4.1f} %), {len(artistes):4d} artistes, "
          f"plus gros : {plus_gros} ({len(titres_de[plus_gros])} titres, {100 * len(titres_de[plus_gros]) / n:.1f} %)")
assert sum(len(t) for t in titres_de.values()) == n_total
assert set(partie_de) == set(titres_de)   # chaque artiste a exactement un paquet
print("Écrit :", dossier_juge / "repartition.csv")
