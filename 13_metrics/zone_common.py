"""Can a measure throw away the failed renders? The criterion, the expected direction of every measure and the three numbers
of the "discard" table, between "bad" and "good" clips:
  auc_all           probability that a good clip is ranked above a bad one, in the expected direction (ties count half);
  auc_within_pair   the same, a good clip being compared only with the bad clips of the same pair of songs;
  discarded_at_90   share of the bad clips under the threshold that keeps at least 90 % of the good ones.
Criterion: a measure "discards" if auc_all >= 0.75 AND auc_within_pair >= 0.70.
A row with fewer than 10 clips in a class is not read (enough_clips = False).
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa
import correlations as R  # noqa

# ---- settings
AUC_ALL_MIN = 0.75  # criterion on all clips
AUC_PAIR_MIN = 0.70  # criterion within a same pair
KEEP_GOOD = 0.90  # "when 90 % of the good clips are kept"
# bad: mean grade <= 1.5; good: >= 3; clips in between are left out
GRADE_BAD, GRADE_GOOD = (1.5, 3.0)
MIN_PER_CLASS = 10  # guard: with one bad clip the AUC is 0 or 1 by construction

# French key -> key (see common.py).
ZONE_RENAMES = {
    "portes_passe": "gates_pass",
    "portes_n_echecs": "gates_failures",
    "porte_paz_s": "gate_dip_s",
    "porte_saut_entree_db": "gate_entry_jump_db",
    "porte_saut_sortie_db": "gate_exit_jump_db",
    "porte_voix_s": "gate_voice_s",
    "porte_voix_max_db": "gate_voice_peak_db",
    "chaine_passe": "chain_gates_pass",
    "chaine_n_portes": "chain_gates_failures",
    "ecart_tempo_zone_A": "tempo_gap_zone_A",
    "ecart_tempo_zone_B": "tempo_gap_zone_B",
}
# Expected direction of the added keys (+1 = better when larger). They come first.
ZONE_DIRECTIONS = [
    (r"^fifths_zone_A$", -1, "Key of the zone against A (fifths)"),
    (r"^fifths_zone_B$", -1, "Key of the zone against B (fifths)"),
    (r"^tempo_gap_zone_A$", -1, "Tempo of the zone against A (gap)"),
    (r"^tempo_gap_zone_B$", -1, "Tempo of the zone against B (gap)"),
    (r"^gates_pass$", +1, "Full-system gates: passes all three"),
    (r"^gates_failures$", -1, "Full-system gates: number of refusals"),
    (r"^gate_dip_s$", -1, "Gate: drop-out (s)"),
    (r"^gate_entry_jump_db$", -1, "Gate: entry jump (|dB|)"),
    (r"^gate_exit_jump_db$", -1, "Gate: exit jump (|dB|)"),
    (r"^gate_voice_s$", -1, "Gate: voice in the zone (s)"),
    (r"^gate_voice_peak_db$", -1, "Gate: voice in the zone (peak, dB)"),
    (r"^chain_gates_pass$", +1, "Gates of the render's own chain: passes"),
    (r"^chain_gates_failures$", -1, "Gates of the render's own chain: number of refusals"),
]
DIRECTIONS = ZONE_DIRECTIONS + R.DIRECTIONS
# Which measure is expected to answer which defect.
DEFECTS = {
    "false_notes": [r"^fifths_", r"^roughness_", r"^harmonicity_"],
    "not_in_rhythm": [r"^tempo_cv_", r"^phase_at_arrival$", r"^tempo_gap_zone_"],
    "damaged_sound": [
        r"^ab_PQ_",
        r"^ab_CE_",
        r"^ab_CU_",
        r"^fad_mert_",
        r"^kad_mert_",
        r"^kad_clap_",
        r"^muqeval_",
        r"^se_",
    ],
    "empty_or_hole": [r"^gate_dip_s$", r"^dip_", r"^level_jump_"],
    "invented_voice": [r"^gate_voice_", r"^cocola_vocals_"],
}
WINDOW_OF = {
    "J_entry": "entry",
    "J_arrival": "arrival",
    "J_inside_min": "Z",
    "J_inside_mean": "Z",
    "clap_AZ": "Z",
    "clap_ZB": "Z",
    "phase_at_arrival": "arrival",
    "fifths_zone_A": "Z",
    "fifths_zone_B": "Z",
    "tempo_gap_zone_A": "Z",
    "tempo_gap_zone_B": "Z",
}


def clean_key(key):
    return ZONE_RENAMES.get(key, C.clean_key(key))


def direction(key):
    for pattern, sign, name in DIRECTIONS:
        if re.search(pattern, key):
            return sign, name
    return None, None


def window(key):
    if key in WINDOW_OF:
        return WINDOW_OF[key]
    if key.startswith(("gate", "chain_gates")):
        return "Z"
    last = key.rsplit("_", 1)[-1]
    return last if last in ("E", "Z", "W8", "WA") else "-"


def expected_for(key, defect):
    return any(re.search(pattern, key) for pattern in DEFECTS[defect])


def load_measures(folders):
    """Every measure file of the folders -> {clip_id: {key: number}}; a later folder completes an earlier one."""
    values = defaultdict(dict)
    for folder in folders:
        raw, _ = C.load_measures(folder)
        for cid, v in raw.items():
            for k, x in v.items():
                if isinstance(x, (int, float)) and not isinstance(x, bool):
                    values[cid][clean_key(k)] = x
                elif isinstance(x, bool):
                    values[cid][clean_key(k)] = int(x)
    return values


def auc(good, bad):
    """Probability that a good clip has a higher oriented value than a bad one; None when a class is empty."""
    g, b = np.asarray(good, float), np.asarray(bad, float)
    if len(g) == 0 or len(b) == 0:
        return None
    d = g[:, None] - b[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def auc_within_pair(rows):
    """rows = [(pair, oriented value, is_good)]. Returns (auc, number of comparisons, number of pairs that hold both classes)."""
    by_pair = defaultdict(lambda: ([], []))
    for pair, x, good in rows:
        if pair:
            by_pair[pair][0 if good else 1].append(x)
    wins = total = 0.0
    pairs = 0
    for g, b in by_pair.values():
        if not g or not b:
            continue
        d = np.asarray(g, float)[:, None] - np.asarray(b, float)[None, :]
        wins += (d > 0).sum() + 0.5 * (d == 0).sum()
        total += d.size
        pairs += 1
    return (float(wins / total) if total else None), int(total), pairs


def discarded_at_90(good, bad, keep=KEEP_GOOD):
    """Threshold that keeps at least 90 % of the good clips (what is strictly under it is discarded); share of bad clips discarded."""
    g, b = np.sort(np.asarray(good, float)), np.asarray(bad, float)
    if len(g) == 0 or len(b) == 0:
        return None, None
    threshold = g[int(np.floor((1 - keep) * len(g) + 1e-9))]
    return float((b < threshold).mean()), float(threshold)


def discard_row(key, clips, values, is_good):
    """One row of the table. clips = [{"id", "pair"}], values = {id: {key: value}}, is_good = {id: True / False}."""
    sign, name = direction(key)
    rows = []
    for clip in clips:
        x = values.get(clip["id"], {}).get(key)
        if clip["id"] in is_good and x is not None and np.isfinite(x):
            rows.append((clip.get("pair") or "", sign * float(x), is_good[clip["id"]]))
    good = [x for _, x, g in rows if g]
    bad = [x for _, x, g in rows if not g]
    a_all = auc(good, bad)
    a_pair, comparisons, pairs = auc_within_pair(rows)
    share, threshold = discarded_at_90(good, bad)
    enough = len(good) >= MIN_PER_CLASS and len(bad) >= MIN_PER_CLASS
    passes = (
        enough
        and a_all is not None
        and a_pair is not None
        and a_all >= AUC_ALL_MIN
        and a_pair >= AUC_PAIR_MIN
    )
    return dict(
        measure=name,
        key=key,
        window=window(key),
        direction=sign,
        n_good=len(good),
        n_bad=len(bad),
        auc_all=a_all,
        auc_within_pair=a_pair,
        within_pair_comparisons=comparisons,
        pairs=pairs,
        bad_discarded_at_90=share,
        threshold_at_90=None if threshold is None else sign * threshold,
        enough_clips=bool(enough),
        discards=bool(passes),
    )


def discard_table(clips, values, is_good):
    """Every measure that has a direction and at least one clip in each class."""
    keys = sorted(
        {k for clip in clips for k in values.get(clip["id"], {}) if direction(k)[0] is not None}
    )
    rows = [discard_row(k, clips, values, is_good) for k in keys]
    return [r for r in rows if r["n_good"] and r["n_bad"]]


def rounded(rows, digits=4):
    return [
        {k: (round(v, digits) if isinstance(v, float) else v) for k, v in r.items()} for r in rows
    ]
