"""Architecture du juge, partagée entre l'entraînement et la fonction `score`.

Rôle : définir le juge (deux encodeurs de 16 vecteurs MERT, note bilinéaire) et son témoin symétrique.
C'est **exactement** l'architecture du carnet `05_juge.ipynb` (mêmes noms de couches), pour que les poids
enregistrés par ce carnet (`juge_poids/<essai>.pt`) se rechargent ici sans changement.

    X (16 × 768) → encodeur X → a ─┐
                                    ├→ note = échelle × (a · W · b)      (a et b normalisés)
    Y (16 × 768) → encodeur Y → b ─┘

Une note n'a de sens que comparée à une autre note du même juge : plus elle est haute, plus Y est jugé
une bonne suite de X.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VECTEURS = 16      # vecteurs MERT par fenêtre de 8 s (un par demi-seconde)
DIM_MERT = 768


class Encodeur(nn.Module):
    """Lit 16 vecteurs MERT et rend un vecteur : projection, position apprise, petit transformeur,
    moyenne pondérée apprise des 16 positions."""

    def __init__(self, dim=256, couches=2, tetes=4, abandon=0.1):
        super().__init__()
        self.entree = nn.Sequential(nn.LayerNorm(DIM_MERT), nn.Linear(DIM_MERT, dim))
        self.position = nn.Parameter(torch.randn(VECTEURS, dim) * 0.02)
        couche = nn.TransformerEncoderLayer(dim, tetes, 2 * dim, abandon, batch_first=True, norm_first=True)
        self.transformeur = nn.TransformerEncoder(couche, couches, enable_nested_tensor=False)
        self.requete = nn.Parameter(torch.randn(dim) * 0.02)
        self.sortie = nn.LayerNorm(dim)

    def forward(self, v):                                   # v : (lot, 16, 768)
        h = self.transformeur(self.entree(v.float()) + self.position)
        poids = torch.softmax(h @ self.requete, dim=1)      # importance de chaque demi-seconde
        return self.sortie((poids[..., None] * h).sum(1))   # (lot, dim)


class Juge(nn.Module):
    """Juge asymétrique (deux encodeurs, matrice W) ou symétrique (un encodeur, cosinus)."""

    def __init__(self, symetrique=False, dim=256, couches=2, tetes=4, abandon=0.1):
        super().__init__()
        self.symetrique = symetrique
        self.enc_x = Encodeur(dim, couches, tetes, abandon)
        self.enc_y = self.enc_x if symetrique else Encodeur(dim, couches, tetes, abandon)
        self.W = None if symetrique else nn.Parameter(torch.eye(dim))
        self.log_echelle = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def coder_x(self, X):
        return F.normalize(self.enc_x(X), dim=-1)

    def coder_y(self, Y):
        return F.normalize(self.enc_y(Y), dim=-1)

    def comparer(self, a, b, toutes=False):
        if self.W is not None:
            a = a @ self.W
        e = self.log_echelle.exp().clamp(max=100)
        return e * (a @ b.T if toutes else (a * b).sum(-1))

    def forward(self, X, Y):
        return self.comparer(self.coder_x(X), self.coder_y(Y))


def charger_juge(chemin, appareil="cpu"):
    """Recharge un juge enregistré par le carnet 05 ; rend le juge (en mode évaluation) et ses métadonnées."""
    sauve = torch.load(chemin, map_location=appareil)
    r = sauve["reglages"]
    juge = Juge(sauve["essai"]["symetrique"], r["DIM"], r["COUCHES"], r["TETES"], r["ABANDON"]).to(appareil)
    juge.load_state_dict(sauve["etat"])
    return juge.eval(), sauve
