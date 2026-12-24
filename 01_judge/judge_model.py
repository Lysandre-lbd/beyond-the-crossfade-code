"""The precedence judge: does the 8 s window Y musically follow the 8 s window X?

    X (16 x 768 MERT vectors) -> "before" encoder -> a --+
                                                         +-> score = scale * (a . W . b)   (a, b unit length)
    Y (16 x 768 MERT vectors) -> "after" encoder  -> b --+

A score has no unit. It is only compared with another score of the same judge, for the same
junction: the higher, the better Y follows X.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- settings
VECTORS_PER_WINDOW = 16   # one MERT vector per half second of an 8 s window
MERT_DIM = 768            # width of MERT-v1-95M hidden states
MODEL_DIM = 256
LAYERS = 2
HEADS = 4
DROPOUT = 0.1
INITIAL_TEMPERATURE = 0.07  # the scale starts at 1 / 0.07, as in CLIP
MAX_SCALE = 100.0         # the learned scale is clamped at 100

# Name in this file -> name stored in the checkpoint, for each part of a parameter name.
ORIGINAL_NAME_PARTS = {
    "encoder_before": "enc_x",
    "encoder_after": "enc_y",
    "log_scale": "log_echelle",
    "input_projection": "entree",
    "transformer": "transformeur",
    "query": "requete",
    "output_norm": "sortie",
}


class WindowEncoder(nn.Module):
    """Reads the 16 MERT vectors of one window and returns one vector.

    Projection to 256, a learned position per half second, a small pre-norm transformer, then a
    learned weighted mean of the 16 positions (attention pooling with one learned query)."""

    def __init__(self, dim=MODEL_DIM, layers=LAYERS, heads=HEADS, dropout=DROPOUT):
        super().__init__()
        self.input_projection = nn.Sequential(nn.LayerNorm(MERT_DIM), nn.Linear(MERT_DIM, dim))
        self.position = nn.Parameter(torch.randn(VECTORS_PER_WINDOW, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, vectors):                                   # vectors: (batch, 16, 768)
        hidden = self.transformer(self.input_projection(vectors.float()) + self.position)
        weights = torch.softmax(hidden @ self.query, dim=1)       # importance of each half second
        return self.output_norm((weights[..., None] * hidden).sum(1))   # (batch, dim)


class PrecedenceJudge(nn.Module):
    """Asymmetric judge (two encoders and a matrix W) or its symmetric control (one encoder, cosine)."""

    def __init__(self, symmetric=False, dim=MODEL_DIM, layers=LAYERS, heads=HEADS, dropout=DROPOUT):
        super().__init__()
        self.symmetric = symmetric
        self.encoder_before = WindowEncoder(dim, layers, heads, dropout)
        # Why two encoders: with a single one, score(X, Y) = score(Y, X) and the order cannot be learned.
        self.encoder_after = self.encoder_before if symmetric else WindowEncoder(dim, layers, heads, dropout)
        self.W = None if symmetric else nn.Parameter(torch.eye(dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / INITIAL_TEMPERATURE)))

    def encode_before(self, x_vectors):
        return F.normalize(self.encoder_before(x_vectors), dim=-1)

    def encode_after(self, y_vectors):
        return F.normalize(self.encoder_after(y_vectors), dim=-1)

    def compare(self, a, b, all_pairs=False):
        """Score of each (a_i, b_i), or of every (a_i, b_j) when all_pairs is True."""
        if self.W is not None:
            a = a @ self.W
        scale = self.log_scale.exp().clamp(max=MAX_SCALE)
        return scale * (a @ b.T if all_pairs else (a * b).sum(-1))

    def forward(self, x_vectors, y_vectors):
        return self.compare(self.encode_before(x_vectors), self.encode_after(y_vectors))


def to_original_name(english_name):
    """'encoder_before.input_projection.0.weight' -> 'enc_x.entree.0.weight'."""
    return ".".join(ORIGINAL_NAME_PARTS.get(part, part) for part in english_name.split("."))


def to_english_state(original_state, model):
    """Rename every tensor of a checkpoint to the names of this model, and check names and shapes."""
    english_names = {to_original_name(name): name for name in model.state_dict()}
    missing = sorted(set(english_names) - set(original_state))
    unexpected = sorted(set(original_state) - set(english_names))
    if missing or unexpected:
        raise KeyError(f"checkpoint does not match the model: missing {missing}, unexpected {unexpected}")
    english_state = {english_names[name]: tensor for name, tensor in original_state.items()}
    for name, tensor in english_state.items():
        expected = model.state_dict()[name].shape
        if tensor.shape != expected:
            raise ValueError(f"{name}: shape {tuple(tensor.shape)} in the checkpoint, {tuple(expected)} in the model")
    return english_state


def load_judge(checkpoint_path, device="cpu"):
    """Reload a judge saved by train_judge.py .

    Returns the judge in evaluation mode and the checkpoint's metadata."""
    saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    settings = saved["reglages"]
    judge = PrecedenceJudge(saved["essai"]["symetrique"], settings["DIM"], settings["COUCHES"],
                            settings["TETES"], settings["ABANDON"]).to(device)
    judge.load_state_dict(to_english_state(saved["etat"], judge), strict=True)
    metadata = {"run": saved["essai"], "best_epoch": saved["epoque"], "settings": settings}
    return judge.eval(), metadata


def count_trained_parameters(judge):
    """Unique trained parameters (the symmetric judge shares one encoder)."""
    return sum(p.numel() for p in judge.parameters())
