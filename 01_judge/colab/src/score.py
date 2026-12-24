"""La fonction `score(x_audio, y_audio)` : Y est-il une bonne suite de X ?

Rôle : donner au reste du projet une note du juge pour deux sons quelconques, en refaisant
exactement la chaîne qui a servi à entraîner le juge :

1. retirer la voix avec Demucs `htdemucs` (mêmes réglages que le carnet 01), sur tout le son fourni ;
2. ramener le niveau sous 0,99 si besoin, passer en mono 24 kHz (comme la lecture des OGG au carnet 02) ;
3. garder **les 8 dernières secondes de X** et **les 8 premières secondes de Y** (le point de jonction) ;
4. encoder chaque fenêtre de 8 s **seule** avec MERT-v1-95M gelé (moyenne des 12 couches, 16 vecteurs) ;
5. donner les deux fenêtres au juge.

Utilisation, en trois lignes :

    from score import JugeAudio
    juge = JugeAudio("<poids>/juge_asym_seul.pt")
    note = juge.score("fin_de_A.wav", "debut_de_B.wav")

Chaque son est un chemin de fichier (tout format lu par librosa) ou un couple `(signal, frequence)`,
signal de forme (échantillons,) ou (canaux, échantillons). Il doit durer au moins 8 s.

**Lire une note** : un nombre sans unité. Plus il est haut, plus le juge trouve que Y suit bien X. Il ne
se compare qu'à d'autres notes du même juge (par exemple plusieurs interludes candidats pour la même
jonction). Pour des sons déjà sans voix, passer `retirer_voix=False` (plus rapide, et pas de second
passage de Demucs).

Dépendances : torch, demucs, transformers, nnAudio (pour MERT), librosa, numpy. Un GPU est conseillé ;
sur processeur, compter quelques dizaines de secondes par note (surtout Demucs).
"""
from pathlib import Path

import librosa
import numpy as np
import torch

from juge_modele import charger_juge

SR_DEMUCS = 44100
SR_MERT = 24000
DUREE_FENETRE_S = 8.0
NOM_MERT = "m-a-p/MERT-v1-95M"


class JugeAudio:
    def __init__(self, chemin_poids, appareil=None, retirer_voix=True):
        self.appareil = appareil or ("cuda" if torch.cuda.is_available() else "cpu")
        self.juge, self.infos = charger_juge(chemin_poids, self.appareil)
        self.retirer_voix = retirer_voix
        self._demucs = None
        self._mert = None

    # ---------- les deux modèles gelés, chargés à la première utilisation ----------

    def _charger_demucs(self):
        if self._demucs is None:
            from demucs.pretrained import get_model
            self._demucs = get_model("htdemucs").to(self.appareil).eval()
            assert self._demucs.samplerate == SR_DEMUCS
        return self._demucs

    def _charger_mert(self):
        if self._mert is None:
            from transformers import AutoModel, Wav2Vec2FeatureExtractor
            preparateur = Wav2Vec2FeatureExtractor.from_pretrained(NOM_MERT, trust_remote_code=True)
            mert = AutoModel.from_pretrained(NOM_MERT, trust_remote_code=True).to(self.appareil).eval()
            captees = []
            # Avec transformers récent, MERT rend hidden_states = None : on capte les 12 couches par crochets.
            assert len(mert.encoder.layers) == 12
            for couche in mert.encoder.layers:
                couche.register_forward_hook(lambda m, e, s: captees.append(s[0] if isinstance(s, tuple) else s))
            self._mert = (preparateur, mert, captees)
        return self._mert

    # ---------- la chaîne ----------

    @staticmethod
    def _lire(audio):
        """Son stéréo à 44,1 kHz, forme (2, échantillons)."""
        if isinstance(audio, (str, Path)):
            son, _ = librosa.load(audio, sr=SR_DEMUCS, mono=False)
        else:
            son, sr = audio
            son = np.asarray(son, dtype=np.float32)
            if sr != SR_DEMUCS:
                son = librosa.resample(son, orig_sr=sr, target_sr=SR_DEMUCS)
        if son.ndim == 1:
            son = np.stack([son, son])
        if son.shape[1] < DUREE_FENETRE_S * SR_DEMUCS:
            raise ValueError(f"son de {son.shape[1] / SR_DEMUCS:.1f} s : il faut au moins {DUREE_FENETRE_S:.0f} s")
        return son.astype(np.float32)

    @torch.no_grad()
    def _sans_voix(self, son):
        """Demucs, comme au carnet 01 : on garde la somme batterie + basse + autres."""
        from demucs.apply import apply_model
        modele = self._charger_demucs()
        x = torch.from_numpy(son).to(self.appareil)
        ref = x.mean(0)
        moyenne, ecart = ref.mean(), ref.std()
        sources = apply_model(modele, ((x - moyenne) / ecart)[None], device=self.appareil,
                              shifts=1, split=True, overlap=0.25, progress=False)[0]
        sources = sources * ecart + moyenne
        i_voix = modele.sources.index("vocals")
        return sum(sources[i] for i in range(len(modele.sources)) if i != i_voix).cpu().numpy()

    @staticmethod
    def _mono_24k(son):
        pic = float(np.abs(son).max())
        if pic > 0.99:                       # comme avant l'écriture des OGG au carnet 01
            son = son * (0.99 / pic)
        return librosa.resample(son.mean(0), orig_sr=SR_DEMUCS, target_sr=SR_MERT)

    @torch.no_grad()
    def _encoder(self, morceaux):
        """Fenêtres de 8 s → (n, 16, 768), chacune encodée seule, en demi-précision comme les données d'entraînement."""
        preparateur, mert, captees = self._charger_mert()
        captees.clear()
        entree = preparateur(morceaux, sampling_rate=SR_MERT, return_tensors="pt").to(self.appareil)
        mert(**entree)
        assert len(captees) == 12
        h = torch.stack(captees).mean(0)
        captees.clear()
        T, n = h.shape[1], 16
        bornes = [round(k * T / n) for k in range(n + 1)]
        v = torch.stack([h[:, bornes[k]:bornes[k + 1]].mean(1) for k in range(n)], dim=1)
        return v.half()

    def fenetre(self, audio, ou):
        """Les 8 s de jonction d'un son, sans voix, en mono 24 kHz : ou = 'fin' (pour X) ou 'debut' (pour Y)."""
        son = self._lire(audio)
        if self.retirer_voix:
            son = self._sans_voix(son)
        son = self._mono_24k(son)
        n = int(DUREE_FENETRE_S * SR_MERT)
        return son[-n:] if ou == "fin" else son[:n]

    @torch.no_grad()
    def score(self, x_audio, y_audio):
        """Note du juge pour « Y vient après X ». Plus elle est haute, meilleure est la suite."""
        v = self._encoder([self.fenetre(x_audio, "fin"), self.fenetre(y_audio, "debut")])   # (2, 16, 768)
        return float(self.juge(v[:1], v[1:]).item())


def score(x_audio, y_audio, chemin_poids="juge/poids/juge_asym_seul.pt", **options):
    """Version en une ligne (recharge les modèles à chaque appel : pour beaucoup de notes, utiliser JugeAudio)."""
    return JugeAudio(chemin_poids, **options).score(x_audio, y_audio)
