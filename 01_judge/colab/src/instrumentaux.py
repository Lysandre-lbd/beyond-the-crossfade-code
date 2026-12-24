"""Liste des pistes sans voix gardées pour le juge.

Rôle : à partir du fichier de mesures de Demucs, écrire `instrumentaux.csv`, une ligne par extrait :
identifiant, niveau de la piste sans voix, gardé ou non, raison de l'exclusion.

Règle : un extrait est suspect si sa piste sans voix est à plus de 20 dB sous la médiane (même règle que le
bilan du carnet 01). Chaque suspect a été écouté (carnet 03, dossier Drive `ecoute/`) ; les verdicts
sont écrits ci-dessous, dans VERDICTS. Le script vérifie que les suspects qu'il trouve sont exactement ceux-là.

Entrée : demucs_mesures.csv (identifiants et chiffres seulement) ; on passe son chemin en argument.
Sortie : `instrumentaux.csv`, dans le dossier parent de `src/` (identifiants et chiffres seulement, aucun son).

Usage : python3 instrumentaux.py <demucs_mesures.csv>
"""
import csv
import statistics
import sys
from pathlib import Path

SEUIL_DB = 20

# Verdicts après écoute (numéros de ecoute/liste.csv).
VERDICTS = {
    "<identifiant 1>": ("non", "piste parlée, presque silencieuse sans voix"),  # faible 1
    "<identifiant 2>": ("non", "piste parlée, presque silencieuse sans voix"),  # faible 2
    "<identifiant 3>": ("non", "piste parlée, presque silencieuse sans voix"),  # faible 3
    "<identifiant 4>": ("non", "presque silencieux sans voix (-57 dBFS), écouté"),                               # faible 4
    "<identifiant 5>":   ("non", "presque silencieux sans voix, écouté"),                                         # faible 5
    "<identifiant 6>": ("non", "presque silencieux sans voix, écouté"),                                         # faible 6
    "<identifiant 7>": ("oui", ""),                                                                                     # faible 7
    "<identifiant 8>":   ("oui", ""),                                                                                     # faible 8
    "<identifiant 9>":   ("oui", ""),                                                                                     # faible 9
}

mesures = Path(sys.argv[1])
sortie = Path(__file__).resolve().parents[1] / "instrumentaux.csv"

lignes = {}
for x in csv.DictReader(open(mesures, encoding="utf-8")):
    if x["statut"] == "ok":
        lignes[x["identifiant"]] = x          # en cas de doublon, la dernière ligne gagne
mediane = statistics.median(float(x["niveau_sans_voix_db"]) for x in lignes.values())
suspects = {i for i, x in lignes.items() if float(x["niveau_sans_voix_db"]) < mediane - SEUIL_DB}

assert suspects == set(VERDICTS), f"suspects différents des extraits écoutés : {sorted(suspects ^ set(VERDICTS))}"

with open(sortie, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["identifiant", "niveau_sans_voix_db", "garde", "raison"])
    for ident in sorted(lignes, key=int):
        garde, raison = VERDICTS.get(ident, ("oui", ""))
        w.writerow([ident, lignes[ident]["niveau_sans_voix_db"], garde, raison])

exclus = [i for i, (g, _) in VERDICTS.items() if g == "non"]
print(f"Extraits ok : {len(lignes)} | médiane sans voix : {mediane:.1f} dBFS | suspects : {len(suspects)}")
print(f"Gardés : {len(lignes) - len(exclus)} | exclus : {len(exclus)} → {exclus}")
print("Écrit :", sortie)
