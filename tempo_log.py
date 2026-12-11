"""TEMPO LOG (2026-11-21, operator: "add the tempo logging"): is the live beat tracker's tempo a clean multiple of the
song's real tempo (x2, x1/2, 4:3, 3:2 ... = in harmony with the beat) or a drifting one (x1.27 ...)?

Once per second: the tracker's u_beat_bpm, and -- when the playing song has a cached v2 pack -- the song's LOCAL tempo
at the song clock (median beat interval of the pack's `beats` within +-4 s, so tempo changes are followed). Per song
(on a song change, and every 120 s) one summary line -> ~/.cache/shader-backdrop/tempo_log.jsonl + renderer.log:
median tracker bpm, its spread, the reference bpm, the median ratio, the nearest simple ratio and the share of samples
within 2 % of it ("locked"). Songs without a cache only log the tracker side (the reference appears once computed).
Cheap: one dict lookup per update, one small numpy op per second. Never raises into the audio thread."""
import json
import math
import os
import sys
import time

import numpy as np

OUT = os.path.expanduser("~/.cache/shader-backdrop/tempo_log.jsonl")
SAMPLE_S = 1.0
SUMMARY_S = 120.0
RATIOS = {"1:1": 1.0, "2:1": 2.0, "1:2": 0.5, "4:3": 4 / 3, "3:4": 0.75, "3:2": 1.5, "2:3": 2 / 3, "4:1": 4.0, "1:4": 0.25}
LOCK_TOL = 0.02


class TempoLog:
    def __init__(self):
        self.key, self.path, self.beats = None, None, None
        self.t_last, self.t_sum = 0.0, time.monotonic()
        self.trk, self.ref = [], []

    def _beats(self, path):
        if path != self.path:
            self.path, self.beats = path, None
            try:
                z = np.load(path)
                if "beats" in z.files:
                    b = np.asarray(z["beats"], dtype=np.float64).ravel()
                    self.beats = b[np.isfinite(b)]
            except Exception:
                self.beats = None
        return self.beats

    def _ref_bpm(self, t):
        b = self.beats
        if b is None or t is None or len(b) < 4:
            return None
        lo, hi = np.searchsorted(b, t - 4.0), np.searchsorted(b, t + 4.0)
        d = np.diff(b[max(lo - 1, 0):hi + 1])
        d = d[(d > 0.2) & (d < 2.0)]
        return float(60.0 / np.median(d)) if len(d) >= 2 else None

    def _summary(self, why):
        if len(self.trk) < 10:
            return
        trk = np.array(self.trk)
        rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "why": why, "key": self.key, "n": len(trk),
               "tracker_bpm": round(float(np.median(trk)), 1),
               "tracker_iqr": round(float(np.percentile(trk, 75) - np.percentile(trk, 25)), 1)}
        pairs = [(a, r) for a, r in zip(self.trk, self.ref) if r]
        if len(pairs) >= 10:
            rat = np.array([a / r for a, r in pairs])
            med = float(np.median(rat))
            name, val = min(RATIOS.items(), key=lambda kv: abs(math.log(med / kv[1])))
            locked = float(np.mean(np.abs(rat / val - 1.0) < LOCK_TOL))
            rec.update(ref_bpm=round(float(np.median([r for _, r in pairs])), 1), ratio=round(med, 3),
                       nearest=name, off_pct=round(100 * (med / val - 1.0), 1), locked=round(locked, 2))
        try:
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
            with open(OUT, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass
        msg = (f"tempo: {rec['key']} | tracker {rec['tracker_bpm']} (iqr {rec['tracker_iqr']})"
               + (f" | song {rec['ref_bpm']} | ratio {rec['ratio']} ~ {rec['nearest']} ({rec['off_pct']:+} %),"
                  f" locked {int(100 * rec['locked'])} %" if "ratio" in rec else " | no cached tempo"))
        print(msg, file=sys.stderr, flush=True)

    def update(self, live_fb, scalars, now=None):
        try:
            now = time.monotonic() if now is None else now
            key = getattr(live_fb, "key", None)
            if key != self.key:
                self._summary("song change")
                self.key, self.trk, self.ref, self.t_sum = key, [], [], now
            if key is None or str(key).startswith("replay:") or now - self.t_last < SAMPLE_S:
                return
            self.t_last = now
            bpm = float(scalars.get("u_beat_bpm", -1.0))
            if not (40.0 <= bpm <= 260.0):
                return
            song = getattr(live_fb, "song", None)
            ref = None
            if song is not None and getattr(song, "path", None):
                self._beats(song.path)
                ref = self._ref_bpm(getattr(live_fb, "song_t", None))
            self.trk.append(bpm)
            self.ref.append(ref)
            if now - self.t_sum >= SUMMARY_S:
                self._summary("periodic")
                self.trk, self.ref, self.t_sum = [], [], now
        except Exception as e:                       # never take the audio thread down
            print(f"tempo_log: {e}", file=sys.stderr)
