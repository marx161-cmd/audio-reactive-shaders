"""live_fallback.py -- the LIGHT live audio layer that replaces the median-window stem split (2026-11-21).

Operator decision (analysis/REWORK_TODO.md "2026-11-21 LIVE CHAIN = LIGHT FALLBACK"): for cached songs the GPU-chain
drum hits / stem curves drive everything; for songs without cache data the live chain only has to keep things running
in a way that LOOKS reasonable, and it must be light. Kept live: the beat tracker + the band taps (108 bands are enough).
Measured on MDB-Drums (analysis/rework/livefallback/RESULTS.md): the cheap band-range flux accents below beat the stem
split's drum row on every drum (held-out F kick 0.71 / snare 0.60 / hats 0.78 vs 0.33 / 0.49 / 0.33).

Produces the SAME names the shaders already read (nothing in GLSL changes):
  stems texture (4 x 120, norm_db 0..1), rows
    0 drums  = the live band levels, gated by the drum accents' envelopes (kick: bands 0..27, snare: 28..63,
               hats: 64..119) -- cached GPU hits when the song has them, the live flux accents otherwise
    1 bass   = the light harmonic estimate x bass register weight (stem_split.bass_weight, crossover 110 Hz)
    2 tonal  = the light harmonic estimate x (1 - that weight)   <- the 6 dwarf shaders' K_NOTES read this row
    3 onset  = per-band rise over a 0.25 s EMA baseline / 0.15 (stem_split's onset, EMA instead of a median)
  u_stem_drums / u_stem_bass / u_stem_tonal = max over rows 0 / 1 / 2 (live); for a cached song bass / tonal come from
    its stem loudness curves (loud_stems momentary at the playback level, calibrated to the live scale), drums stays
    the row max (that row is gated by the cached hits then).
The light harmonic estimate: per band h = min(x, h + (1 - a) (x - h)) -- it follows a sustained level within ~TAU_H
and drops at once, so a transient sticks out above it and is left out (HPSS-lite: no window, no median, O(bands)).

NOT replaced here (kept as they are): kick_detect.py (u_kick, u_drum_mid / u_drum_high, the kickflat texture -- the
tonnetz K_UNBLEED + KICK_FLAT cleanup depends on it), beat_track.py, held_tone.py, music_state.py.

    fb = LiveFallback(n_bands, np_source=..., delay_fn=...)
    tex, scalars, info = fb.step(rows_new, ts_new, drawn_row, drawn_ts, now)
"""
import math
import os
import sys
import threading
import time

import numpy as np

import kick_detect
from stem_split import bass_weight, to_linear, to_norm_db

STEM_ROWS = 4
N_USED = 108                      # band taps that matter (A0..G#9; the 10th octave is practically never hit)

# ---------------------------------------------------------------- accents (tuned on MDB-Drums odd tracks, step 1)
# per drum: band ranges [lo, hi), floor on the smoothed flux (norm_db per band), REL x its own 1 s EMA, min gap (s),
# OFFSET (s, added to the flux peak's time: the peak of the summed envelope rises sits this far from the annotated
# onset), the drums-row band span it gates, and the envelope decay (s).
ACCENTS = {
    "kick":  dict(ranges=((4, 28),), fmin=0.01, rel=1.0, gap=0.10, off=0.06, row=(0, 28), tau=0.12),
    "snare": dict(ranges=((30, 48),), fmin=0.0, rel=3.0, gap=0.10, off=0.03, row=(28, 64), tau=0.09),
    "hats":  dict(ranges=((100, 108),), fmin=0.01, rel=3.0, gap=0.05, off=-0.015, row=(64, 120), tau=0.05),
}
SMOOTH = 3                        # causal boxcar of the flux (frames)
PEAK_HALF = 3                     # a peak is the max of +-PEAK_HALF frames (16 ms at 187.5 Hz)
BASE_TAU_S = 1.0                  # the flux's own baseline (EMA)
ODF_KEEP = 2048                   # rows of kick-range flux kept for odf_window (~11 s at 187.5 Hz)
GAP_RESET_S = 0.5                 # rows further apart than this (sink idle, pause) restart the accent streams
STRENGTH_REF = {"kick": 0.53, "snare": 0.60, "hats": 0.32}   # strength = 1 - exp(-flux / this): the median library accent = 0.5

# ---------------------------------------------------------------- light split
TAU_H = 0.08                      # s: the harmonic follower's rise time (sweep 11-21: 0.3 -> pitch-class corr with the split 0.69, 0.08 -> 0.83, medians within 0.03)
TAU_F = 0.0                       # s: its fall time (0 = drops at once)
ONSET_TAU_S = 0.25                # stem_split.ONSET_BASELINE_S, as an EMA
ONSET_SPAN = 0.15                 # stem_split.ONSET_SPAN

# ---------------------------------------------------------------- cache
# u_stem_bass / u_stem_tonal from the cached stem loudness (LUFS momentary, at the -18 LUFS playback level) -> the
# live 0..1 scale: u = clip((L + gain + 60 + CAL) / 60). CAL (dB) = median(this module's live row max) - median(cached)
# on 15 library songs (calibrate_cache.py, 2026-11-21: live bass 0.468 / cache 0.470, live tonal 0.474 / cache 0.575).
# u_stem_drums = the drums row's max in both modes (the row is gated by the cached hits when the song has them).
TARGET_LUFS = -18.0
CACHE_CAL = {"bass": 0.0, "tonal": -6.1}
TONAL_STEMS = ("other", "vocals", "guitar", "piano")
CACHE_DRUMS = {"kick": "drum_kick", "snare": "drum_snare", "hats": "drum_hh"}


class AccentStream:
    """One drum's flux accents, streaming. feed(row, ts) per compensated band row (oldest first), in order; returns
    the accents confirmed by this row as [(t, strength)] -- a peak needs PEAK_HALF rows after it.
    Same maths as eval_fallback.flux / ema / pick (batch) in the interior of a track."""

    def __init__(self, name, p, rate_hz=187.5):
        self.name, self.p = name, p
        self.ranges = [(lo, hi) for lo, hi in p["ranges"]]
        self.nb = sum(hi - lo for lo, hi in self.ranges)
        self.rate = rate_hz
        self.prev = None
        self.d = [0.0] * SMOOTH                       # last raw flux values (causal boxcar)
        self.f = []                                   # (f, base_before, ts) of the last 2*PEAK_HALF+1 rows
        self.base = 0.0
        self.last_ev = -1e9
        self.n = 0

    def reset(self):
        self.__init__(self.name, self.p, self.rate)

    def feed(self, row, ts):
        if self.prev is None:
            dd = 0.0
        else:
            dd = 0.0
            for lo, hi in self.ranges:
                dd += float(np.maximum(row[lo:hi] - self.prev[lo:hi], 0.0).sum())
        self.prev = row
        self.last_dd = dd
        self.d = self.d[1:] + [dd]
        f = sum(self.d) / SMOOTH if self.n >= SMOOTH - 1 else dd
        self.n += 1
        a = math.exp(-1.0 / (self.rate * BASE_TAU_S))
        self.f.append((f, self.base, ts))
        self.base = a * self.base + (1.0 - a) * f
        W = 2 * PEAK_HALF + 1
        if len(self.f) > W:
            self.f.pop(0)
        if len(self.f) < W:
            return []
        fc, bc, tc = self.f[PEAK_HALF]
        p = self.p
        if fc < max(v[0] for v in self.f) or fc < p["fmin"] * self.nb or fc < p["rel"] * bc:
            return []
        if tc - self.last_ev < p["gap"] - 0.5 / self.rate:
            return []
        self.last_ev = tc
        return [(tc + p["off"], 1.0 - math.exp(-fc / STRENGTH_REF[self.name]))]


class CachedSong:
    """The playing song's cached GPU data, from its v2 pack (the same file the song layer loads: song_features.lookup
    on the NowPlaying key, identity = provenance song_id == sha1(realpath(index src))[:16]). Loaded on a thread."""

    def __init__(self, path):
        z = np.load(path)
        import json
        meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
        self.path = path
        self.prov = json.loads(bytes(z["provenance_json"]).decode("utf-8"))
        self.hits = {d: z[k].astype(np.float64).reshape(-1, 3) for d, k in CACHE_DRUMS.items() if k in z.files}
        L = {s: z[f"stemloud60_{s}_momentary"].astype(np.float64) for s in ("drums", "bass") + TONAL_STEMS
             if f"stemloud60_{s}_momentary" in z.files}
        self.ok = len(self.hits) == 3          # stem curves are optional (level() -> None = keep the live value)
        lufs = meta.get("loudness_integrated_lufs")
        self.gain = (TARGET_LUFS - float(lufs)) if lufs is not None else 0.0
        self.fps = 60.0
        ton = [10.0 ** (L[s] / 10.0) for s in TONAL_STEMS if s in L]
        self.curve = {"bass": L.get("bass"),
                      "tonal": 10.0 * np.log10(sum(ton) + 1e-12) if ton else None}

    def level(self, stem, t):
        c = self.curve.get(stem)
        if c is None or not len(c):
            return None
        L = float(c[int(np.clip(t * self.fps, 0, len(c) - 1))])
        if not math.isfinite(L):
            return 0.0
        return float(np.clip((L + self.gain + 60.0 + CACHE_CAL[stem]) / 60.0, 0.0, 1.0))

    def last_hit(self, drum, t):
        """(time, strength) of the newest hit at or before song time t, or None."""
        h = self.hits.get(drum)
        if h is None or not len(h):
            return None
        i = int(np.searchsorted(h[:, 0], t, side="right")) - 1
        return None if i < 0 else (float(h[i, 0]), float(np.clip(h[i, 1], 0.0, 1.0)))


def _find_pack(key, track=None):
    import song_features
    import song_inputs as si
    db = song_features.connect()
    try:
        path = song_features.lookup(db, key, track)
    finally:
        db.close()
    if path is None or "/features_v2/" not in path:
        return None
    song = CachedSong(path)
    src = si.index_src_of(path)
    if not song.ok or src is None or song.prov.get("song_id") != si.song_id_of(src):
        return None
    return song


class LiveFallback:
    def __init__(self, n_bands=120, np_source=None, delay_fn=None, use_cache=True, log=None):
        self.n_bands = n_bands
        self.bw = bass_weight(n_bands)
        self.acc = {d: AccentStream(d, p) for d, p in ACCENTS.items()}
        self.events = {d: [] for d in ACCENTS}           # live accents [(audio ts, strength)], newest last
        self.h = None
        self.onset_base = None
        self.last_drawn_ts = None
        self.last_ts_fed = -1e18
        self.log = log or (lambda m: print(m, file=sys.stderr, flush=True))
        self.src = None
        if use_cache and np_source is not None:
            try:
                import song_runtime
                self.src = song_runtime.NowPlayingSource(np_source, delay_fn or (lambda: 0.0))
            except Exception as e:
                self.log(f"live_fallback: no song clock ({e}) -- live accents only")
        self.key, self.song, self._loading = None, None, None
        self.song_t = None
        self.mode = "live"
        self.counts = {d: 0 for d in ACCENTS}
        # the kick range's per-row flux (bands 4..27 = kick_detect._flux's range), for the beat tracker's look-ahead
        # ODF without re-stacking ~525 history rows per update (odf_window)
        self.odf_t, self.odf_d = [], []
        self._odf_ok = tuple(ACCENTS["kick"]["ranges"]) == ((kick_detect.KICK_LO, kick_detect.KICK_HI),)

    # ------------------------------------------------------------ live accents
    def feed(self, rows, ts):
        """New delay-compensated band rows (oldest first) with their audio timestamps; rows already fed are skipped."""
        for row, t in zip(rows, ts):
            if t <= self.last_ts_fed:
                continue
            if t - self.last_ts_fed > GAP_RESET_S and self.last_ts_fed > -1e17:
                for a in self.acc.values():          # the audio stopped for a while: no flux across the hole
                    a.reset()
            self.last_ts_fed = t
            for d, a in self.acc.items():
                evs = a.feed(row, t)
                if d == "kick" and self._odf_ok:
                    self.odf_t.append(t); self.odf_d.append(a.last_dd if a.n > 1 else None)
                for ev in evs:
                    self.events[d].append(ev)
                    self.counts[d] += 1
                    if len(self.events[d]) > 64:
                        del self.events[d][:-32]

        if len(self.odf_t) > ODF_KEEP:
            del self.odf_t[:-ODF_KEEP // 2], self.odf_d[:-ODF_KEEP // 2]

    def reset_live(self):
        for a in self.acc.values():
            a.reset()
        self.events = {d: [] for d in ACCENTS}
        self.last_ts_fed = -1e18

    # ------------------------------------------------------------ cache
    def _poll_song(self, now):
        if self.src is None:
            return None, None
        sample, _ = self.src.sample(now)
        if sample.key != self.key:
            self.key, self.song = sample.key, None
            if sample.key is not None and not sample.key.startswith("replay:"):
                holder = {"key": sample.key}
                self._loading = holder
                try:
                    import song_features
                    holder["track"] = song_features.playing_track(self.src.np, sample.key)
                except Exception:
                    holder["track"] = None

                def load():
                    try:
                        holder["song"] = _find_pack(holder["key"], holder["track"])
                    except Exception as e:
                        holder["song"] = None
                        self.log(f"live_fallback: pack lookup failed ({e})")
                threading.Thread(target=load, daemon=True, name="fallback-pack").start()
        if self._loading is not None and "song" in self._loading:
            if self._loading["key"] == self.key:
                self.song = self._loading["song"]
                self.log(f"live_fallback: {'cached hits' if self.song else 'no cache, live accents'} for {self.key}")
            self._loading = None
        self.song_t = sample.t if (sample.anchored and sample.t is not None) else None   # tempo_log.py reads it
        if self.song is not None and sample.anchored and sample.t is not None:
            return self.song, sample.t
        return None, None

    # ------------------------------------------------------------ one 60 Hz step
    def step(self, drawn_row, drawn_ts, now, dt=None):
        """drawn_row: the delay-compensated band row being drawn (n_bands, norm_db); drawn_ts its audio timestamp.
        Call feed() with the newer rows first. -> (tex (4, n_bands) f4, scalars, info)."""
        x = np.nan_to_num(np.asarray(drawn_row, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        x[N_USED:] = 0.0
        if dt is None:
            dt = 1.0 / 60.0 if self.last_drawn_ts is None else float(np.clip(drawn_ts - self.last_drawn_ts, 0.0, 0.2))
        self.last_drawn_ts = drawn_ts
        a = 1.0 - math.exp(-dt / TAU_H) if dt > 0 else 0.0
        if self.h is None:
            self.h = x.copy()
            self.onset_base = x.copy()
        else:
            af = 1.0 - math.exp(-dt / TAU_F) if (dt > 0 and TAU_F > 0) else 1.0
            self.h = self.h + np.where(x > self.h, a, af) * (x - self.h)
        ab = 1.0 - math.exp(-dt / ONSET_TAU_S) if dt > 0 else 0.0
        onset = np.clip((x - self.onset_base) / ONSET_SPAN, 0.0, 1.0)
        self.onset_base += ab * (x - self.onset_base)
        hl = to_linear(self.h)
        bass = to_norm_db(hl * self.bw)
        tonal = to_norm_db(hl * (1.0 - self.bw))
        bass[N_USED:] = 0.0
        tonal[N_USED:] = 0.0

        song, st = self._poll_song(now)
        self.mode = "cache" if song is not None else "live"
        drums = np.zeros(self.n_bands)
        env = {}
        for d, p in ACCENTS.items():
            if song is not None:
                hit = song.last_hit(d, st)
                age = None if hit is None else st - hit[0]
                s = 0.0 if hit is None else 0.5 + 0.5 * hit[1]
            else:
                ev = None
                for e in reversed(self.events[d]):           # newest accent at or before the drawn frame
                    if e[0] <= drawn_ts:
                        ev = e
                        break
                age = None if ev is None else drawn_ts - ev[0]
                s = 0.0 if ev is None else ev[1]
            e = 0.0 if age is None or age < 0 else s * math.exp(-age / p["tau"])
            env[d] = e
            lo, hi = p["row"]
            drums[lo:hi] = x[lo:hi] * e
        tex = np.empty((STEM_ROWS, self.n_bands), dtype="f4")
        tex[0], tex[1], tex[2], tex[3] = drums, bass, tonal, onset
        scal = {"u_stem_drums": float(drums.max()), "u_stem_bass": float(bass.max()),
                "u_stem_tonal": float(tonal.max())}
        if song is not None:
            for s in ("bass", "tonal"):
                v = song.level(s, st)
                if v is not None:
                    scal["u_stem_" + s] = v
        return tex, scal, {"mode": self.mode, "env": env, "song_t": st}


def cache_overlay(fb, x, now):
    """Rust audio path (SHADER_AUDIO_RUST=1): only this module's CACHE branch. The live rows come from the Rust block;
    when the playing song has a v2 pack and NowPlaying is anchored, row 0 is gated by the pack's GPU hits and the
    stem levels come from its stem loudness, exactly as step() does. x: the drawn band row (n_bands).
    -> None (no cached song: keep the block's live values) or (drums row f4, {uniform: value})."""
    song, st = fb._poll_song(now)
    fb.mode = "cache" if song is not None else "live"
    if song is None:
        return None
    x = np.asarray(x, dtype=np.float64)
    drums = np.zeros(fb.n_bands)
    env = {}
    for d, p in ACCENTS.items():
        hit = song.last_hit(d, st)
        age = None if hit is None else st - hit[0]
        s = 0.0 if hit is None else 0.5 + 0.5 * hit[1]
        e = 0.0 if age is None or age < 0 else s * math.exp(-age / p["tau"])
        env[d] = e
        lo, hi = p["row"]
        drums[lo:hi] = x[lo:hi] * e
    scal = {"u_stem_drums": float(drums.max()), "u_kick": env["kick"], "u_drum_mid": env["snare"],
            "u_drum_high": env["hats"]}
    for stem in ("bass", "tonal"):
        v = song.level(stem, st)
        if v is not None:
            scal["u_stem_" + stem] = v
    return drums.astype("f4"), scal


def max_shift_frames(band_delay_s, rate_hz):
    return int(np.round(np.asarray(band_delay_s) * rate_hz).max())


def tick(fb, snap, idx, rate_hz, comp_rows, now, max_shift):
    """The renderer's per-update fallback work (renderer.audio_reader_thread calls exactly this; so does the bench).
    snap: the history snapshot (oldest first, dicts with 'timestamp' / '_b'), idx: the drawn (delay-aligned) row,
    comp_rows(snap, lo, hi, rate_hz): the renderer's delay compensation. Feeds the rows not fed yet whose compensation
    is complete (index <= len(snap) - 1 - max_shift), then steps at the drawn row.
    -> (tex (4, n) f4, u_stem_* dict, drawn compensated row, info)"""
    top = len(snap) - max_shift            # exclusive: rows whose every band's delayed source row exists
    lo = top
    while lo > 0 and snap[lo - 1]["timestamp"] > fb.last_ts_fed:
        lo -= 1
    lo = max(lo, idx + 1 - 4 * SMOOTH) if fb.last_ts_fed < -1e17 else lo    # first call: start near the drawn row
    if top > lo:
        rows = comp_rows(snap, lo, top, rate_hz)
        fb.feed(rows, [snap[k]["timestamp"] for k in range(lo, top)])
    drawn = comp_rows(snap, idx, idx + 1, rate_hz)[0]
    tex, scal, info = fb.step(drawn, snap[idx]["timestamp"], now)
    return tex, scal, drawn, info


# What feeds beat_track.BeatTracker.update() (its tempo comb reads the positive flux of bands 4..27 of this row) now
# that there is no stem-split drums row: see analysis/rework/livefallback/RESULTS.md "beat tracker feed".
TRACKER_FEED = "resid"


def tracker_row(tex, drawn_row, fb):
    if TRACKER_FEED == "raw":
        return drawn_row
    if TRACKER_FEED == "resid":
        return np.maximum(np.asarray(drawn_row) - fb.h, 0.0)
    return tex[0]


def odf_window(fb, snap, blo, bhi):
    """== kick_detect._flux(comp_rows(snap, blo, bhi, rate)) (the beat tracker's look-ahead ODF), from the per-row
    kick-range flux the accent stream already computed; None when the window is not fully covered (then the caller
    stacks the rows as before)."""
    import bisect
    if not fb._odf_ok or bhi - blo < 2 or not fb.odf_t:
        return None
    t0 = snap[blo]["timestamp"]
    j = bisect.bisect_left(fb.odf_t, t0)
    n = bhi - blo
    if j >= len(fb.odf_t) or fb.odf_t[j] != t0 or j + n > len(fb.odf_t) or fb.odf_t[j + n - 1] != snap[bhi - 1]["timestamp"]:
        return None
    d = fb.odf_d[j + 1:j + n]
    if any(v is None for v in d):
        return None
    f = np.concatenate([[0.0], np.asarray(d, dtype=np.float64)])
    k = np.ones(kick_detect.SMOOTH) / kick_detect.SMOOTH
    return np.convolve(f, k, mode="same")
