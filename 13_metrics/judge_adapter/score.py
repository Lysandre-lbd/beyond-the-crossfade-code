"""Adapter: gives the judge of `01_judge` the interface that `judge_measure.py` calls.
judge_measure.py was written against the French attribute names of 01_judge/colab/src/score.py; this file gives the
English 01_judge code those names.

`13_metrics/judge_measure.py` and `14_listening_study/run_measures.sh` do `import score` from the folder given as
`--judge-code` and call the class `JugeAudio` below; each method calls the function of `01_judge` named in its comment.
To score two sounds directly, use `01_judge/score_audio.py`. The weights come from `01_judge/train_judge.py`.

    python judge_measure.py --clips <clips CSV> --out <measure folder> --judge-code judge_adapter \
           --weights <judge checkpoint> --cache <folder>
"""

import sys
from pathlib import Path

import librosa
import torch

# ---- the code of 01_judge
JUDGE_FOLDER = Path(__file__).resolve().parents[2] / "01_judge"
sys.path.insert(0, str(JUDGE_FOLDER))
import extract_mert  # noqa
import remove_vocals  # noqa
from judge_model import load_judge  # noqa

sys.path.remove(str(JUDGE_FOLDER))

# ---- settings (values of 01_judge)
SR_DEMUCS = remove_vocals.DEMUCS_RATE  # 44.1 kHz, the rate Demucs reads
SR_MERT = extract_mert.MERT_RATE  # 24 kHz, the rate MERT reads


class OriginalNamesJudge:
    """The `PrecedenceJudge` of 01_judge (judge_model.load_judge), under the attribute names judge_measure.py reads."""

    def __init__(self, judge):
        self.clean = judge  # the 01_judge model itself
        self.W = judge.W
        self.log_echelle = judge.log_scale
        self.coder_x = judge.encode_before  # 16 MERT vectors of X -> unit vector a
        self.coder_y = judge.encode_after  # 16 MERT vectors of Y -> unit vector b


class JugeAudio:
    """The judge on audio: Demucs and MERT are loaded on first use."""

    def __init__(self, chemin_poids, appareil=None, retirer_voix=True):
        # The measure scripts always pass "cpu".
        self.appareil = appareil or ("cuda" if torch.cuda.is_available() else "cpu")
        judge, _ = load_judge(chemin_poids, self.appareil)
        self.juge = OriginalNamesJudge(judge)
        # stored only; the measure scripts call _sans_voix themselves
        self.retirer_voix = retirer_voix
        self._demucs = None
        self._mert = None

    def _demucs_model(self):
        if self._demucs is None:
            self._demucs = remove_vocals.load_demucs(self.appareil)
        return self._demucs

    def _mert_model(self):
        if self._mert is None:
            self._mert = extract_mert.load_mert(self.appareil)
        return self._mert

    def _sans_voix(self, stereo):
        """Stereo 44.1 kHz (2, samples) -> the same without the vocals (remove_vocals.without_vocals)."""
        return remove_vocals.without_vocals(self._demucs_model(), stereo, self.appareil)

    @staticmethod
    def _mono_24k(stereo):
        """Peak brought under 0.99 (remove_vocals.limit_peak), then mono 24 kHz."""
        limited, _ = remove_vocals.limit_peak(stereo)
        # same librosa call as in score_audio.AudioJudge.junction_window
        return librosa.resample(limited.mean(0), orig_sr=SR_DEMUCS, target_sr=SR_MERT)

    def _encoder(self, windows):
        """List of 8 s windows at 24 kHz -> (n, 16, 768) half-precision MERT vectors (extract_mert.encode_windows_alone)."""
        return extract_mert.encode_windows_alone(self._mert_model(), windows, self.appareil)
