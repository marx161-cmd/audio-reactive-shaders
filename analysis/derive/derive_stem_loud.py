"""Loudness curve per STEM (2026-11-18, operator: instead of 120 bands per stem). rework/bands/bands.py loudness_scales on
each of the 6 mono stems (raw K-weighted LUFS at 200 Hz + 60 Hz: punch 10 ms / momentary 400 ms / short-term 3 s).
Inputs for the v2 curves weight (bass + drums vs mix) and voice (vocals vs mix). STEM timeline (offset.json applies).
-> derived/<id>/loud_stems.npz: <stem>_<rate>_<scale>; tag 'stemloud'."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "rework", "bands"))
import common as C
import bands as BD
ONLY = os.environ.get("STEMLOUD_ONLY")      # file with ids: do only these (2026-11-18: Modal does the first batch)
only = set(open(ONLY).read().split()) if ONLY else None
while True:
    n = 0
    for i in C.ready_songs():
        if only is not None and i not in only:
            continue
        if C.seconds(i) > 20 * 60 or os.path.exists(os.path.join(C.DERIVED, i, "stemloud.done")) or not C.claim(i, "stemloud"):
            continue
        t0 = time.time(); out = {}
        for s in C.SOURCES:
            y = C.decode(os.path.join(C.STEMS, i, s + ".opus"), 1)
            if y is None:
                break
            for hz, d in BD.loudness_scales(y, C.SR).items():
                if isinstance(d, dict):
                    for k, v in d.items():
                        out[f"{s}_{hz}_{k}"] = np.asarray(v, dtype=np.float32)
        else:
            np.savez_compressed(os.path.join(C.DERIVED, i, "loud_stems.npz"), timeline="stems", **out)
            C.done(i, "stemloud"); n += 1
            print(f"{time.strftime('%T')} stemloud {i} ({time.time() - t0:.1f} s)", flush=True)
    if n == 0:
        if C.ONCE:
            break
        time.sleep(60)
