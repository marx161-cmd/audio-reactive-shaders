"""SongClock (director/RHYTHM_SPEC.md A + C/E, 2026-11-14): the recognised song's analysis -- its drum hits, rolls,
downbeats, drops, builds, bpm -- mapped into the director's LOCAL (raw) beat count, so the planner can land a shot's
moments on real hits and shape shots to the song's form.

Input: the renderer's `inputs["song"]` = (npz_path, song_pos_s) for a recognised song (music_state.MusicState.song),
None for live audio. The map song-seconds <-> raw beats goes through the analysis' own `beats` array (fractional beat
index, so tempo drift inside the song is followed), anchored every frame on (raw_b_now, song_pos_now). A song change
is a path change (reload); an unknown position (song_pos < 0) clears the anchor: `ok` is False and every query is
empty, so everything downstream degrades to the grid-quantised behaviour. (u_ms_change is a SECTION counter and is
not consulted -- plan-1 review, 2026-11-14.)
"""
import json

import numpy as np

WEIGHTS = {"kick": 1.0, "snare": 0.8, "hat": 0.5}       # hit weight by drum (user left the detail to us, 2026-11-14)
LOUD_FLOOR = 0.5                                         # x (LOUD_FLOOR + (1 - LOUD_FLOOR) * rel_energy(t)), so [0.5, 1]
# ROLLS (RHYTHM_SPEC C, §7.3): a bounded run of one drum's hits, even and fast
ROLL_MIN_HITS = 4                                        # a snare run
ROLL_MIN_HITS_GROOVE = 6                                 # a kick / hat run outside a build (review 2026-11-14: grooves fired as rolls)
ROLL_MIN_HITS_BUILD = 3                                  # ... inside a build or the DROP_LEAD_BEATS before a drop
ROLL_MAX_HITS = 32                                       # a continuous 16th stream is a texture, not a roll
ROLL_GAP_MAX = 0.5                                       # beats
ROLL_GAP_MIN = 0.1                                       # beats: closer = an onset double-trigger (flam), not a roll
ROLL_JITTER = 0.15                                       # every gap within this fraction of the run's median gap
ROLL_BOUND = 1.5                                         # the gap before / after the run > this x median (or the song's edge)
ROLL_GROOVE_TOL = 0.06                                   # beats: a hit this close to the same bar position a bar away ...
ROLL_GROOVE_FRAC = 0.8                                   # ... for this fraction of the run's hits = the figure repeats = groove, not a fill
DROP_LEAD_BEATS = 8.0


class SongClock:
    def __init__(self):
        self.path = None
        self.name = ""
        self.bpm = 0.0
        self.fps = 1.0
        self.beats = None
        self._downbeats = None
        self._hits = {}
        self._rel = None
        self._med = 0.5
        self.events = []
        self.bpb = 4                                     # beats per bar (meta), for the groove test
        self._runs = None                                # precomputed rolls in BEAT-INDEX units (review C1: never rescan per plan)
        self._runs_key = None
        self._anchor = None                              # (raw_b, song_pos_s)

    # ---- state
    @property
    def ok(self):
        return self.beats is not None and self._anchor is not None

    def update(self, song, raw_b):
        """per frame: `song` = (npz_path, song_pos_s) | None; `raw_b` = the director's raw beat now."""
        if not song or song[0] is None:
            self._anchor = None
            return
        path, pos = song
        if path != self.path:
            self._load(path)
        if pos is None or pos < 0.0 or self.beats is None:
            self._anchor = None
            return
        self._anchor = (float(raw_b), float(pos))

    def _load(self, path):
        self.path = path
        self.name, self.bpm, self.events = "", 0.0, []
        try:
            with np.load(path) as z:
                meta = json.loads(bytes(z["meta_json"]).decode())
                self.beats = np.asarray(z["beats"], dtype=np.float64)
                self._downbeats = np.asarray(z["downbeats"], dtype=np.float64)
                self._hits = {d: np.asarray(z["hits_" + d], dtype=np.float64) for d in WEIGHTS if "hits_" + d in z.files}
                self._rel = np.asarray(z["rel_energy"], dtype=np.float64) if "rel_energy" in z.files else None
            self.fps = float(meta.get("fps", 1.0)) or 1.0
            self.bpm = float(meta.get("bpm", 0.0))
            self.name = str(meta.get("source", path)).rsplit("/", 1)[-1]
            self.events = [e for e in meta.get("events", []) if isinstance(e, dict)]
            self.bpb = int(meta.get("beats_per_bar", 4) or 4)
            d = np.diff(self.beats)
            self._med = float(np.median(d)) if len(d) else 60.0 / max(self.bpm, 1.0)
            if len(self.beats) < 2:
                self.beats = None
        except Exception:
            self.beats = None
            self._downbeats, self._hits, self._rel = None, {}, None
        self._runs, self._runs_key = None, None
        self._anchor = None

    # ---- the map (scalars or numpy arrays)
    def beat_of(self, song_s):
        """fractional index into the analysis beat grid (linear beyond the ends, at the median beat)."""
        b = self.beats
        x = np.asarray(song_s, dtype=np.float64)
        inside = np.interp(x, b, np.arange(len(b), dtype=np.float64))
        out = np.where(x <= b[0], (x - b[0]) / self._med,
                       np.where(x >= b[-1], (len(b) - 1) + (x - b[-1]) / self._med, inside))
        return float(out) if out.ndim == 0 else out

    def _song_of_beat(self, beta):
        b = self.beats
        n = len(b)
        if beta <= 0.0:
            return b[0] + beta * self._med
        if beta >= n - 1:
            return b[-1] + (beta - (n - 1)) * self._med
        return float(np.interp(beta, np.arange(n, dtype=np.float64), b))

    def local_of(self, song_s):
        rb, pos = self._anchor
        return rb + self.beat_of(song_s) - self.beat_of(pos)

    def song_of(self, raw_b):
        rb, pos = self._anchor
        return self._song_of_beat(self.beat_of(pos) + (raw_b - rb))

    # ---- queries (raw beats in, raw beats out)
    def _loud(self, song_s):
        """loudness factor in [LOUD_FLOOR, 1] for a scalar or an array of song seconds."""
        x = np.asarray(song_s, dtype=np.float64)
        if self._rel is None or len(self._rel) == 0:
            return np.ones_like(x) if x.ndim else 1.0
        i = np.clip((x * self.fps).astype(int), 0, len(self._rel) - 1)
        r = self._rel[i]
        f = np.clip(LOUD_FLOOR + (1.0 - LOUD_FLOOR) * r, LOUD_FLOOR, 1.0)
        f = np.where(np.isfinite(r), f, 1.0)
        return float(f) if f.ndim == 0 else f

    def hits(self, b0, b1):
        if not self.ok or b1 <= b0:
            return []
        s0, s1 = self.song_of(b0), self.song_of(b1)
        out = []
        for drum, arr in self._hits.items():
            sel = arr[(arr >= s0) & (arr < s1)]
            if len(sel) == 0:
                continue
            bs = self.local_of(sel)
            ws = WEIGHTS[drum] * self._loud(sel)
            out += [(float(b), drum, float(w)) for b, w in zip(np.atleast_1d(bs), np.atleast_1d(ws))]
        out.sort(key=lambda h: h[0])
        return out

    def downbeats(self, b0, b1):
        if not self.ok or b1 <= b0 or self._downbeats is None:
            return []
        s0, s1 = self.song_of(b0), self.song_of(b1)
        sel = self._downbeats[(self._downbeats >= s0) & (self._downbeats < s1)]
        return [float(b) for b in np.atleast_1d(self.local_of(sel))] if len(sel) else []

    def drops(self, b0, b1):
        """raw beats of the song's `drop` events in [b0, b1)."""
        if not self.ok or b1 <= b0:
            return []
        out = [self.local_of(float(e["t"])) for e in self.events if e.get("type") == "drop" and "t" in e]
        return sorted(b for b in out if b0 <= b < b1)

    def builds(self, b0, b1):
        """raw-beat spans (start, end) of the song's `build` events overlapping [b0, b1), clipped to it."""
        if not self.ok or b1 <= b0:
            return []
        out = []
        for e in self.events:
            if e.get("type") != "build" or "t" not in e:
                continue
            a, z = self.local_of(float(e["t"])), self.local_of(float(e.get("until", e["t"])))
            a, z = max(a, b0), min(z, b1)
            if a < z:
                out.append((a, z))
        return sorted(out)

    # ---- rolls, precomputed in beat-index units (beta = beat_of(song_s)); local = beta + (raw_b - beat_of(pos))
    def _hot_beta(self, beta):
        """inside a build, or in the DROP_LEAD_BEATS before a drop (beat-index units): rolls are expected (lower threshold)."""
        for e in self.events:
            if "t" not in e:
                continue
            if e.get("type") == "build":
                a, z = self.beat_of(float(e["t"])), self.beat_of(float(e.get("until", e["t"])))
                if a <= beta <= z:
                    return True
            elif e.get("type") == "drop":
                d = self.beat_of(float(e["t"]))
                if 0.0 <= d - beta <= DROP_LEAD_BEATS:
                    return True
        return False

    def _rebuild_runs(self):
        """the song's rolls once: bounded runs of >= N hits of one drum with gaps in [ROLL_GAP_MIN, ROLL_GAP_MAX] beats, every
        gap within ROLL_JITTER of the run's FINAL median, silence (> ROLL_BOUND x median) or the song's edge on both sides,
        <= ROLL_MAX_HITS, not a figure that repeats one bar earlier or later (groove). N = ROLL_MIN_HITS_BUILD in a build /
        before a drop, ROLL_MIN_HITS for the snare, ROLL_MIN_HITS_GROOVE for kick / hat. Entries: dicts with beta (start,
        beat index), hits (beta list), gap, weight, count, drum."""
        runs = []
        if self.beats is None:
            self._runs, self._runs_key = runs, self._key()
            return runs
        for drum, arr in self._hits.items():
            arr = np.sort(np.asarray(arr, dtype=np.float64))
            n = len(arr)
            if n < ROLL_MIN_HITS_BUILD:
                continue
            bb = np.asarray(self.beat_of(arr), dtype=np.float64)
            g = np.diff(bb)
            i = 0
            while i < n - 1:
                if not (ROLL_GAP_MIN <= g[i] <= ROLL_GAP_MAX):
                    i += 1
                    continue
                j = i + 1
                med = g[i]
                while j < n - 1 and ROLL_GAP_MIN <= g[j] <= ROLL_GAP_MAX and abs(g[j] - med) <= ROLL_JITTER * med:
                    j += 1
                    med = float(np.median(g[i:j]))
                while j > i + 1 and np.any(np.abs(g[i:j] - med) > ROLL_JITTER * med):   # the FINAL median rules every gap
                    j -= 1
                    med = float(np.median(g[i:j]))
                cnt = j - i + 1
                before = bb[i] - bb[i - 1] if i > 0 else float("inf")
                after = bb[j + 1] - bb[j] if j + 1 < n else float("inf")
                if cnt >= ROLL_MIN_HITS_BUILD and cnt <= ROLL_MAX_HITS and before > ROLL_BOUND * med and after > ROLL_BOUND * med:
                    need = ROLL_MIN_HITS_BUILD if self._hot_beta(float(bb[i])) else (
                        ROLL_MIN_HITS if drum == "snare" else ROLL_MIN_HITS_GROOVE)
                    if cnt >= need and not self._groove(bb, bb[i:j + 1]):
                        loud = float(np.mean(np.atleast_1d(self._loud(arr[i:j + 1]))))
                        runs.append(dict(drum=drum, beta=float(bb[i]), hits=[float(x) for x in bb[i:j + 1]], gap=float(med),
                                         weight=float(WEIGHTS[drum] * loud), count=int(cnt)))
                i = j
        runs.sort(key=lambda r: r["beta"])
        self._runs, self._runs_key = runs, self._key()
        return runs

    def _groove(self, bb, run):
        """the run's figure repeats one bar earlier or later (>= ROLL_GROOVE_FRAC of its hits within ROLL_GROOVE_TOL)."""
        bpb = float(self.bpb or 4)
        for sign in (-1.0, 1.0):
            shifted = np.asarray(run) + sign * bpb
            k = np.searchsorted(bb, shifted)
            near = np.zeros(len(shifted), dtype=bool)
            for off in (-1, 0):
                kk = np.clip(k + off, 0, len(bb) - 1)
                near |= np.abs(bb[kk] - shifted) <= ROLL_GROOVE_TOL
            if near.mean() >= ROLL_GROOVE_FRAC:
                return True
        return False

    def _key(self):
        return (id(self._hits), tuple(sorted((d, len(a)) for d, a in self._hits.items())), id(self.events))

    def rolls(self, b0, b1):
        """the precomputed rolls whose first hit lies in [b0, b1), in raw beats: dicts drum / hits / gap / weight / count."""
        if not self.ok or b1 <= b0:
            return []
        if self._runs is None or self._runs_key != self._key():
            self._rebuild_runs()
        rb, pos = self._anchor
        shift = rb - self.beat_of(pos)
        out = []
        for r in self._runs:
            b = r["beta"] + shift
            if b0 <= b < b1:
                out.append(dict(drum=r["drum"], hits=[h + shift for h in r["hits"]], gap=r["gap"], weight=r["weight"],
                                count=r["count"]))
        return out

    def snapshot(self, b0, b1):
        """plain data for the planner (it crosses a process boundary): hits, rolls, downbeats, drops, builds in raw
        beats, bpm, name."""
        if not self.ok:
            return None
        return {"hits": self.hits(b0, b1), "downbeats": self.downbeats(b0, b1), "rolls": self.rolls(b0, b1),
                "drops": self.drops(b0, b1), "builds": self.builds(b0, b1), "bpm": self.bpm, "name": self.name}
