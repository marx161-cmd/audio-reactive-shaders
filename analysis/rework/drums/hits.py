"""hits.py -- L3 drum hits from the DrumSep tracks (analysis/REWORK_SPEC.md, R4: one event per hit, per drum).

Per drum track (mono = mean of the channels), at the song's -18 LUFS playback level (gain_db = -18 - integrated LUFS
of the MIX, the same gain song_loudness.lua gives mpv):
  1. level envelope: RMS over WIN_S, every HOP_S, in dBFS, clamped from below at FLOOR_DB - 12 (so noise / bleed
     under the floor can never make a "rise")
  2. candidates = local maxima of the rise r[n] = L[n] - min(L[n-RISE_N .. n-1]) that exceed RISE_DB
  3. a candidate is a hit when the level it rises to (max L over the next PEAK_S) is above FLOOR_DB (absolute scale)
  4. one event per hit: at most one hit per GAP_S per drum (the louder candidate wins); the hit time is the first frame
     of the rise that reaches half of its rise in dB (onset, not peak)
  5. strength = (peak dBFS - FLOOR_DB) / STRENGTH_RANGE_DB, clipped 0..1; peak_db stored raw too.

    events = hits(tracks, gain_db)   # {drum: np.array([(t_s, strength, peak_dbfs), ...])}
"""
import numpy as np

SR = 44100
HOP_S, WIN_S = 0.0025, 0.010            # 400 Hz envelope, 10 ms RMS window
RISE_S, PEAK_S = 0.030, 0.030           # rise measured against the last 30 ms; peak looked for in the next 30 ms
STRENGTH_RANGE_DB = 30.0

# per drum: floor (dBFS at -18 LUFS playback), rise (dB), min gap (s), mask (dB or None).
# floor / rise / mask: grid-tuned on MDB-Drums ODD tracks (full chain: mix -> htdemucs_6s -> DrumSep), max F at +-50 ms
# (results_mdb_tuning_run.json). gap: the grid preferred 0.03-0.12 s with F changing < 0.01 (gap_check.py), so it is
# set SHORT (40 ms = 25 hits/s) so fast double-kick / blast beats / 200 BPM breakcore keep every hit.
# kick fast-repeat rule (kick_rise_check.py): MDB kick F 0.927 -> 0.924, Meshuggah Bleed 4.1 -> 7.0 kicks/s, other songs
# unchanged (the 18 dB rise alone drops fast double-kick hits that land before the previous one decays).
# toms: few references (90 hits); the precision-first setting (toms_check.py) -- recall only ~0.33.
PARAMS = {
    "kick":    dict(floor_db=-39.0, rise_db=18.0, gap_s=0.040, mask_db=None, rise_repeat_db=10.0, repeat_near_db=3.0),
    "snare":   dict(floor_db=-54.0, rise_db=10.0, gap_s=0.040, mask_db=10.0),
    "toms":    dict(floor_db=-33.0, rise_db=18.0, gap_s=0.050, mask_db=None),
    "hh":      dict(floor_db=-48.0, rise_db=10.0, gap_s=0.040, mask_db=None),
    "cymbals": dict(floor_db=-57.0, rise_db=6.0, gap_s=0.060, mask_db=10.0),
}
DRUMS = tuple(PARAMS)
# cross-track bleed (DrumSep leaks a loud kick's tonal body into the toms track: hip-hop 808-style kicks): a toms hit
# within BLEED_WIN_S of a kick / snare hit more than BLEED_DB louder is that hit's leak. Neutral on MDB-Drums (toms F
# 0.492 with and without, bleed_check.py); applied to toms only because for hats / cymbals the same rule removes real
# hits (hh F 0.81 -> 0.69 at 10 dB).
BLEED = {"toms": ("kick", "snare")}
BLEED_DB, BLEED_WIN_S = 10.0, 0.020


def envelope_db(x, sr=SR):
    hop, win = int(round(HOP_S * sr)), int(round(WIN_S * sr))
    p = np.concatenate([np.zeros(win // 2), x.astype(np.float64) ** 2, np.zeros(win)])
    c = np.concatenate([[0.0], np.cumsum(p)])
    n = len(x) // hop
    idx = np.arange(n) * hop
    ms = (c[idx + win] - c[idx]) / win
    return 10.0 * np.log10(ms + 1e-20), sr / hop


MASK_DECAY_DB_S = 60.0   # masking threshold after a hit falls this fast


REPEAT_WIN_S = 0.25      # "repeat" = within this long after the previous hit


def detect(x, gain_db, floor_db, rise_db, gap_s, mask_db=None, rise_repeat_db=None, repeat_near_db=3.0, sr=SR):
    """one mono track -> array (k, 3): time s, strength 0..1, peak dBFS (at playback level)."""
    return detect_env(envelope_db(x, sr), gain_db, floor_db, rise_db, gap_s, mask_db, rise_repeat_db, repeat_near_db)


def detect_env(env, gain_db, floor_db, rise_db, gap_s, mask_db=None, rise_repeat_db=None, repeat_near_db=3.0):
    """detect() on a precomputed envelope_db() result (lets a parameter sweep skip the envelope)."""
    L, rate = env
    L = np.maximum(L + gain_db, floor_db - 12.0)
    rn, pn = max(1, int(round(RISE_S * rate))), max(1, int(round(PEAK_S * rate)))
    n = len(L)
    if n < rn + 2:
        return np.zeros((0, 3))
    # running min over the previous rn frames and running max over the next pn frames
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    lo = minimum_filter1d(L, rn, origin=(rn - 1) // 2)          # min L[n-rn+1 .. n]
    lo = np.concatenate([[L[0]], lo[:-1]])                      # -> min L[n-rn .. n-1]
    r = L - lo
    pk = maximum_filter1d(L, pn, origin=-(pn // 2))             # max L[n .. n+pn-1]
    rmin = rise_db if rise_repeat_db is None else min(rise_db, rise_repeat_db)
    cand = np.flatnonzero((r[1:-1] > rmin) & (r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:])) + 1
    cand = cand[pk[cand] > floor_db]
    # one event per hit: greedy by peak level, suppress others within gap
    gap = int(round(gap_s * rate))
    order = cand[np.argsort(-pk[cand], kind="stable")]
    taken = np.zeros(n, dtype=bool)
    keep = []
    for c in order:
        a, b = max(0, c - gap + 1), min(n, c + gap)
        if taken[a:b].any():
            continue
        taken[c] = True
        keep.append(c)
    keep.sort()
    if rise_repeat_db is not None and rise_repeat_db < rise_db:
        # fast repeats (double kick, blast beats): the previous hit has not decayed far when the next one lands, so its
        # rise is small. A small rise (>= rise_repeat_db) counts when the candidate is as loud as the previous hit
        # (within repeat_near_db) and comes within REPEAT_WIN_S of it; bounces / echoes are quieter and stay out.
        kept, lp, lt = [], -1e9, -1e9
        for c in keep:
            if r[c] > rise_db or (pk[c] >= lp - repeat_near_db and (c - lt) / rate <= REPEAT_WIN_S):
                kept.append(c)
                lp, lt = pk[c], c
        keep = kept
    if mask_db is not None:
        # echo / ring / bleed tail: right after a hit, a candidate must reach within mask_db (+ decay) of that hit's peak
        kept, lp, lt = [], -1e9, -1e9
        for c in keep:
            thr = lp - mask_db - MASK_DECAY_DB_S * (c - lt) / rate
            if pk[c] >= thr:
                kept.append(c)
                lp, lt = pk[c], c
        keep = kept
    out = []
    for c in keep:
        base = lo[c]
        half = base + 0.5 * (L[c] - base)
        s = c
        while s > 0 and s > c - rn and L[s - 1] >= half:
            s -= 1
        peak = float(pk[c])
        out.append((s / rate, float(np.clip((peak - floor_db) / STRENGTH_RANGE_DB, 0.0, 1.0)), peak))
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def hits(tracks, gain_db, params=None, sr=SR):
    """tracks: {drum: (2, N) or (N,)} from drumsep(); gain_db: to the -18 LUFS playback level. -> {drum: (k, 3)}"""
    params = params or PARAMS
    out = {}
    for d, p in params.items():
        if d not in tracks:
            continue
        x = tracks[d]
        x = x.mean(axis=0) if x.ndim == 2 else x
        out[d] = detect(x, gain_db, sr=sr, **p)
    for d, others in BLEED.items():
        e = out.get(d)
        if e is None or len(e) == 0:
            continue
        keep = np.ones(len(e), dtype=bool)
        for o in others:
            f = out.get(o)
            if f is None or len(f) == 0:
                continue
            for k, (t, _, pk) in enumerate(e):
                j = np.abs(f[:, 0] - t) <= BLEED_WIN_S
                if j.any() and f[j, 2].max() > pk + BLEED_DB:
                    keep[k] = False
        out[d] = e[keep]
    return out


def loudness_gain(mix_2xN, sr=SR, target=-18.0, path=None, table="~/.cache/shader-music/loudness.tsv"):
    """gain_db to the playback level: the stored integrated LUFS (loudness.tsv) when present, else BS.1770 (pyloudnorm)."""
    import os
    if path is not None:
        t = os.path.expanduser(table)
        if os.path.isfile(t):
            with open(t, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    p, _, v = line.rstrip("\n").rpartition("\t")
                    if p == path:
                        return target - float(v), float(v), "loudness.tsv"
    import pyloudnorm
    lufs = pyloudnorm.Meter(sr).integrated_loudness(np.asarray(mix_2xN, dtype=np.float64).T)
    return target - lufs, float(lufs), "pyloudnorm"
