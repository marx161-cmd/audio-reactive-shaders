#!/usr/bin/env python3
"""l4/stem_side.py -- the per-instrument band side file next to each pack (2026-12-03).

Source: ~/stems-work/stem_bands/<id>.npz (analysis/derive/derive_stem_bands_lib.py, library run 11-28..12-01): the
live-chain 120 bands of each separated stem, 60 frames/s, on the STEM timeline (+ drums at 200/s, NOT copied here --
it stays on comrade as the input of the drum hit-picker).

-> ~/.local/share/shader-backdrop/stem_bands_v2/<pack stem>.npz  (same basename as the song's pack)
   <stem>_bands_d8   int8 (120, F) for drums bass other vocals guitar piano -- pack_codec time-delta coding of u8
                     0..255 = -60..0 dB (read it as <stem>_bands_u8 through pack_codec.open_pack / SongPack.java)
                     frame k = k/60 s ORIGINAL time (shifted here: value at stem time k/60 + late_s), F = the pack's
                     bands frame count, so frame k lines up with the pack's bands_u8 frame k.
   provenance_json   song_id, late_s, source mtime, created, ver, F
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import pack_codec                                   # noqa: E402

VER = 1
SRC_DIR = os.path.join(os.path.expanduser(os.environ.get("SONGPACK_WORK", "~/stems-work")), "stem_bands")
OUT_DIR = os.path.expanduser("~/.local/share/shader-backdrop/stem_bands_v2")
STEMS6 = ("drums", "bass", "other", "vocals", "guitar", "piano")


def src_path(i):
    return os.path.join(SRC_DIR, i + ".npz")


def shift_rows(rows, late, F, rate=60.0):
    """(T, 120) u8 on the stem timeline -> (120, F) u8 on the original: y[k] = x(k/rate + late), linear, edge-clamped."""
    x = np.asarray(rows, np.float32)
    T = len(x)
    if T == 0:
        return np.zeros((120, F), np.uint8)
    pos = np.clip(np.arange(F, dtype=np.float64) + late * rate, 0.0, T - 1)
    k0 = np.floor(pos).astype(np.int64)
    k1 = np.minimum(k0 + 1, T - 1)
    w = (pos - k0).astype(np.float32)[:, None]
    y = x[k0] * (1.0 - w) + x[k1] * w
    return np.ascontiguousarray(np.clip(np.floor(y + 0.5), 0, 255).astype(np.uint8).T)


def build(i, F, late):
    """-> dict of arrays for the side file, or a str = why not."""
    f = src_path(i)
    if not os.path.exists(f):
        return "no stem bands"
    A = {}
    with np.load(f) as z:
        for s in STEMS6:
            k = s + "_rows60"
            if k not in z.files:
                return "stem bands lack " + k
            A[s + "_bands_d8"] = pack_codec.encode_d8(shift_rows(z[k], late, F))
        rate = float(z["out_hz"]) if "out_hz" in z.files else 60.0
    if abs(rate - 60.0) > 1e-6:
        return "stem bands rate %s != 60" % rate
    prov = {"ver": VER, "song_id": i, "late_s": late, "F": int(F), "rate": 60.0,
            "source": f, "source_mtime": os.path.getmtime(f), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "coding": "pack_codec d8: int8 time-delta of u8 along the last axis (read as <stem>_bands_u8)",
            "timeline": "original (stem frames shifted by +late_s, linear)"}
    A["provenance_json"] = np.frombuffer(json.dumps(prov).encode(), dtype=np.uint8)
    return A


def write(A, stem, out_dir=None):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, stem + ".npz")
    tmp = dst + ".tmp.npz"
    np.savez_compressed(tmp, **A)
    os.replace(tmp, dst)
    return dst


def current(i, stem, out_dir=None):
    out_dir = out_dir or OUT_DIR
    dst = os.path.join(out_dir, stem + ".npz")
    f = src_path(i)
    return os.path.exists(dst) and os.path.exists(f) and os.path.getmtime(dst) >= os.path.getmtime(f)
