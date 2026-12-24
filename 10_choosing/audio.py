"""Small audio tools shared by the files of this step: levels in dB, time-stretching with Rubber Band, the peak limiter,
and the storage precision of the files.
"""

import io
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf

SR = 44100

# Rubber Band is a command-line program. On macOS with Homebrew it lives in /opt/homebrew/bin, which a minimal PATH may miss.
if shutil.which("rubberband") is None and os.path.isdir("/opt/homebrew/bin"):
    os.environ["PATH"] = os.environ.get("PATH", "") + ":/opt/homebrew/bin"


# ---- levels


def level_db(x):
    """Mean power in dB, computed in float64. Most rules use this one."""
    return float(10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12))


def level_db_native(x):
    """Mean power in dB, computed in the array's own precision, usually float32.
    Used for the gates, the drum search and the loudness match of B; float32 sums round differently from float64 ones.
    """
    return float(10 * np.log10(np.mean(np.square(x)) + 1e-12))


def level_between(x, t0, t1):
    """level_db of x between t0 and t1 seconds."""
    return level_db(x[max(0, int(t0 * SR)) : int(t1 * SR)])


def db_to_gain(d):
    return 10 ** (d / 20)


# ---- time-stretching


def rubberband_warp(x, src_t, dst_t, pitch=0.0):
    """Map the audio x (which spans src_t[0]..src_t[-1]) onto the instants dst_t with Rubber Band R3.
    When the map is the identity (ratios within 0.15 %), the audio is returned as is, padded or cut to length.
    """
    src_t = np.asarray(src_t, float)
    dst_t = np.asarray(dst_t, float)
    length_s = float(dst_t[-1] - dst_t[0])
    n = int(round(length_s * SR))
    ratio = np.diff(dst_t) / np.maximum(np.diff(src_t), 1e-9)
    if (
        abs(pitch) < 1e-3
        and np.all(np.abs(ratio - 1) < 0.0015)
        and abs(length_s - (src_t[-1] - src_t[0])) < 0.004
    ):
        return np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n].astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        sf.write(f"{td}/i.wav", x, SR, subtype="FLOAT")
        with open(f"{td}/m.txt", "w") as f:  # the time map, in samples, strictly increasing
            last = (-1, -1)
            for p, q in zip(src_t, dst_t):
                a, c = int(round((p - src_t[0]) * SR)), int(round((q - dst_t[0]) * SR))
                if a > 0 and c > 0 and a > last[0] and c > last[1]:
                    f.write(f"{a} {c}\n")
                    last = (a, c)
        cmd = (
            ["rubberband", "-q", "-3", "-D", f"{length_s:.6f}", "-M", f"{td}/m.txt"]
            + (["-p", f"{pitch:.4f}"] if abs(pitch) > 1e-3 else [])
            + [f"{td}/i.wav", f"{td}/o.wav"]
        )
        r = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if "WARNING" in (r.stderr or "") or "NaN" in (r.stderr or ""):
            raise RuntimeError("rubberband: " + r.stderr.strip()[:300])
        y = sf.read(f"{td}/o.wav", dtype="float32", always_2d=True)[0]
    return np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]


def warp_raw(x, src, dst):
    """Rubber Band sometimes refuses pure digital silence; the stretch is then retried with a tiny fixed noise."""
    try:
        return rubberband_warp(x, src, dst).astype(np.float32)
    except RuntimeError:
        h = np.random.default_rng(0)
        return rubberband_warp(
            x + (1e-5 * h.standard_normal(x.shape)).astype(np.float32), src, dst
        ).astype(np.float32)


def warp_keep_level(x, src, dst):
    """Stretch, then bring the local level back to the source level (gain clipped to 0.5..2, smoothed over 0.5 s),
    because stretching can change the loudness of a passage."""
    out = warp_raw(x, src, dst)
    if len(out) < SR // 2:
        return out
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if np.allclose(src, dst, atol=1e-4):
        return out
    hop, half = int(0.05 * SR), int(0.1 * SR)
    mono_in, mono_out = x.mean(1) if x.ndim > 1 else x, out.mean(1) if out.ndim > 1 else out
    rms = lambda z, c: float(
        np.sqrt(np.mean(z[max(0, c - half) : c + half].astype(np.float64) ** 2) + 1e-12)
    )
    centres = np.arange(0, len(out), hop)
    g = np.ones(len(centres))
    for j, c in enumerate(centres):
        s = np.interp(c / SR, dst, src)
        ci = int(s * SR)
        a, b = rms(mono_in, ci), rms(mono_out, c)
        if a > 1e-4 and b > 1e-6:
            g[j] = np.clip(a / b, 0.5, 2.0)
    k = max(1, int(0.25 * SR / hop))
    g = np.convolve(np.pad(g, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")[
        : len(centres)
    ]
    gs = np.interp(np.arange(len(out)), centres, g).astype(np.float32)
    return out * (gs[:, None] if out.ndim > 1 else gs)


# ---- limiter


def limiter(y, thr=0.97, look=0.008):
    """Transparent peak limiter: returns (audio, minimum gain in dB, share of samples touched)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    pk = np.abs(y).max(1)
    g = np.minimum(1.0, thr / np.maximum(pk, 1e-9))
    n = int(look * SR)
    g = uniform_filter1d(
        minimum_filter1d(g, size=2 * n + 1, mode="nearest"), size=n, mode="nearest"
    )
    return (
        (y * g[:, None]).astype(np.float32),
        float(20 * np.log10(g.min() + 1e-12)),
        float(np.mean(g < 0.999)),
    )


# ---- storage precision


def as_stored_float16(x):
    """The skeleton arrays are saved as float16 .npy files and read back before building the guide and the gates.
    The same rounding, in memory."""
    return np.asarray(x).astype(np.float16).astype(np.float32)


def as_stored_flac16(x):
    """A render reaches the assembly as a 16-bit FLAC; the dry check gives the guide the same round trip, in memory."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1), SR, subtype="PCM_16", format="FLAC")
    buf.seek(0)
    return sf.read(buf, dtype="float32", always_2d=True)[0]
