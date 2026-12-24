"""The interlude mask of training phases 2 and 3: the pair model must write a gap between two real passages.

Per training window a gap of 12 to 24 s is drawn; the model sees the real sound around it and must write the gap.
Once in seven, plain generation, as in phase 1. Loss weights (0 outside the gap):
  phase 2: 1 inside the gap, 6 on its first and last 5 s.
  phase 3: first 5 s 1, middle 1, from 5 to 3 s before the end 12, last 3 s 32; scaled to a mean of 1 over the gap.
"""

import numpy as np

MASK_SEED = 7
PLAIN_PROBABILITY = 1 / 7  # no gap, plain generation
# gap length drawn in [129, 259) latents = 12 to 24 s (10.77 latents per second)
HOLE_LATENTS = (129, 259)
# at least 5 s of real context on each side; also the length of an "edge" of the gap
MARGIN_LATENTS = 54
END_LATENTS = 32  # the last 3 s of the gap
# end_weights: first 5 s, middle, 5→3 s before the end, last 3 s
PHASES = {
    2: dict(edge_weight=6.0, end_weights=None),
    3: dict(edge_weight=6.0, end_weights=(1.0, 1.0, 12.0, 32.0)),
}


def new_rng():
    return np.random.default_rng(MASK_SEED)


def draw(latents, rng, phase):
    """latents: float32 [B, C, T] of one batch. Returns (local conditioning [B, T, 1 + C], loss weights [B, T]);
    the conditioning is a keep-mask channel and the latents where they are kept."""
    settings = PHASES[int(phase)]
    B, T = latents.shape[0], latents.shape[2]
    keep = np.ones((B, 1, T), np.float32)
    w = np.ones((B, T), np.float32)
    plain = np.zeros(B, bool)
    for i in range(B):  # the gap and the phase-2 weights
        if rng.random() < PLAIN_PROBABILITY:
            plain[i] = True
            continue
        L = int(rng.integers(*HOLE_LATENTS))
        a = int(rng.integers(MARGIN_LATENTS, T - L - MARGIN_LATENTS))
        keep[i, 0, a : a + L] = 0
        w[i] = 0
        w[i, a : a + L] = 1
        w[i, a : a + MARGIN_LATENTS] = settings["edge_weight"]
        w[i, a + L - MARGIN_LATENTS : a + L] = settings["edge_weight"]
    if settings["end_weights"] is not None:  # phase 3: the end of the gap weighs most
        p_start, p_middle, p_5s, p_3s = settings["end_weights"]
        for i in range(B):
            if plain[i]:
                continue
            rng.random()  # unused draw: it keeps the random sequence of the later gaps unchanged
            hole = np.flatnonzero(keep[i, 0] == 0)
            a, L = int(hole[0]), len(hole)
            w[i] = 0
            w[i, a : a + L] = p_middle
            w[i, a : a + MARGIN_LATENTS] = p_start
            w[i, a + L - MARGIN_LATENTS : a + L] = p_5s
            w[i, a + L - END_LATENTS : a + L] = p_3s
            w[i] *= L / w[i].sum()  # mean weight 1 over the gap
    mask = keep.copy()
    context = latents * keep
    for i in range(B):  # plain generation: mask at 1, no context (the port's own conditioning)
        if plain[i]:
            mask[i] = 1
            context[i] = 0
    return np.concatenate([mask, context], axis=1).transpose(0, 2, 1), w
