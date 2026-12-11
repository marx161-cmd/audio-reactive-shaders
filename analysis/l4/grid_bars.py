#!/usr/bin/env python3
"""l4/grid_bars.py -- OPT-IN variant of grid.py: the bar step gets REPETITION evidence (2026-11-18, experiment).

STATUS (round 4, phase-free LENGTH metric): RECOMMENDED WITH THE SONG GATE (REP_SONG_GATE) -- bar-length match on
odd-meter charts +3 points, plain charts / Beatles unchanged, 99.3 % of library downbeats unchanged; GTZAN slightly
worse where the gate opens (grid_bars_RESULTS.md round 4). Rounds 1-3: not adopted on bars-correct / phase.

Same `compute(id) -> dict` and the same keys as grid.py. Beats, tempo, strengths: identical to grid.py (they are taken
from grid.compute). Only the bars change (downbeats, bar_idx, bar_len, bar_complete, downbeat_strength, meter_json).

Idea (CONTROL_RESULTS fix 1): downbeats_vmeter only sees beat_this's downbeat probability at each beat plus a bar-length
prior. It has no notion of "the music repeats with period L beats". Here every beat j gets, for every candidate bar
length L, a similarity score  sim(pattern of beat j, pattern of beat j-L)  -- the beat-sized onset pattern of the MIX
(the 120 live bands, bands_mix.npz rows200: positive band flux in band groups x sub-beat slots). The per-beat scores
are centred across L (only the RELATIVE period evidence counts), smoothed over a window of beats (a local period
salience), and added to the Viterbi emission of every state whose bar length is L. Because the term is paid PER BEAT
(not per bar start) a period that is a multiple of the true one (8 for 4) gets the same evidence, not more, and short
bars do not collect it more often: the downbeat curve and the length prior still decide between 4 and 8, 2 and 4.
Write-up and numbers: grid_bars.md, grid_bars_RESULTS.md.

    import grid_bars; d = grid_bars.compute(id)       # dict, or a str = skip reason (grid.py's reasons + 'no bands')
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grid as G            # noqa: E402
from grid import FPS, curves_orig, sig, shift_curve, _at   # noqa: E402,F401  (control.py uses G.curves_orig / G.sig)
import common as C          # noqa: E402
B = G.B

NAME = G.NAME
VER = G.VER * 100 + 1        # 201: grid ver 2 + repetition term v1 (never written to derived/ while opt-in)
METHOD = G.METHOD + " + bar repetition term (grid_bars.py v1)"

# ---- the repetition term; every constant is named here ----
LENGTHS = tuple(range(2, 10))    # bar lengths of the Viterbi (as downbeats_vmeter)
BAND_GROUPS = 6                  # the 120 bands summed into 6 equal groups (20 bands each, low -> high)
SUB_SLOTS = 4                    # each beat split into 4 equal slots: the pattern resolves 16ths at a quarter beat
REP_WEIGHT = 8.0                 # log-emission weight per beat of the centred comb salience (2-fold choice, RESULTS)
REP_SMOOTH = 16                  # +- beats of the box window that turns per-beat similarity into local period salience
COMB_SPAN = 1                    # a bar length L is judged at its multiples up to COMB_SPAN * 9 beats (lags 1..9)
# round 4 (phase-free length metric): SONG GATE. The term is used only when the song-wide mean salience prefers a bar
# length that is not 2/4/8 (an odd / compound-meter song); otherwise the song keeps grid.py's bars exactly.
REP_SONG_GATE = True
GATE_PLAIN_LENGTHS = (2, 4, 8)


def beat_patterns(beats, rows200, rate=200.0, groups=BAND_GROUPS, slots=SUB_SLOTS):
    """(n, groups*slots) onset pattern of each beat interval [b_j, b_j+1) (last beat: the previous interval length).
    Flux = positive frame-to-frame rise of the band level (norm-dB 0..1), summed over the bands of a group and over
    the frames of a slot; log1p-compressed, then z-scored per dimension over the song."""
    b = np.asarray(beats, float)
    n = len(b)
    if n < 2:
        return np.zeros((n, groups * slots))
    x = rows200.astype(np.float32) / 255.0 if rows200.dtype == np.uint8 else rows200.astype(np.float32)
    flux = np.maximum(np.diff(x, axis=0, prepend=x[:1]), 0.0)
    nb = x.shape[1] // groups
    fg = flux[:, :nb * groups].reshape(len(flux), groups, nb).sum(axis=2)          # (T, groups)
    cs = np.vstack([np.zeros((1, groups)), np.cumsum(fg, axis=0)])
    ends = np.append(b[1:], b[-1] + (b[-1] - b[-2]))
    edges = b[:, None] + (ends - b)[:, None] * np.arange(slots + 1)[None, :] / slots  # (n, slots+1) s
    fr = np.clip(np.round(edges * rate).astype(int), 0, len(fg))
    seg = cs[fr[:, 1:]] - cs[fr[:, :-1]]                                             # (n, slots, groups)
    f = np.log1p(seg.reshape(n, slots * groups) * 4.0)
    f = (f - f.mean(axis=0)) / (f.std(axis=0) + 1e-6)
    return f


def lag_similarity(feat, max_lag):
    """(n, max_lag): sim[j, l-1] = similarity of beat j's pattern to beat j-l's (negative mean absolute difference of
    z-scored patterns); NaN where j-l < 0."""
    n = len(feat)
    S = np.full((n, max_lag), np.nan)
    for l in range(1, max_lag + 1):
        if n > l:
            S[l:, l - 1] = -np.abs(feat[l:] - feat[:-l]).mean(axis=1)
    return S


def _box(S, smooth):
    """NaN-aware box mean over +-smooth beats along axis 0."""
    if smooth <= 0:
        return S
    n = len(S)
    ok = ~np.isnan(S)
    v = np.where(ok, S, 0.0)
    cs = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(v, axis=0)])
    cn = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(ok, axis=0)])
    lo = np.clip(np.arange(n) - smooth, 0, n)
    hi = np.clip(np.arange(n) + smooth + 1, 0, n)
    num, den = cs[hi] - cs[lo], cn[hi] - cn[lo]
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def period_evidence(feat, lengths=LENGTHS, smooth=REP_SMOOTH, comb=COMB_SPAN):
    """(n, nL) local period salience. Per beat and lag: lag_similarity, box-smoothed over +-smooth beats. A bar length
    L is credited with the MEAN smoothed similarity at its multiples L, 2L, ... up to comb*max(lengths) (a comb /
    harmonic sum): a true period repeats at all its multiples, while a sub-period (2 inside a 6-beat riff) fails at
    the multiples that are not multiples of the true period, and a wrong period (4 in a 6-riff) fails at most of
    them. The scores are centred across L at each beat (only relative evidence counts); undefined -> 0."""
    Ls = list(lengths)
    max_lag = comb * max(Ls)
    S = _box(lag_similarity(feat, max_lag), smooth)
    E = np.full((len(feat), len(Ls)), np.nan)
    for k, L in enumerate(Ls):
        cols = np.arange(L, max_lag + 1, L) - 1
        with np.errstate(invalid="ignore"):
            E[:, k] = np.nanmean(S[:, cols], axis=1) if np.isfinite(S[:, cols]).any() else np.nan
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(E, axis=1, keepdims=True)
    E = E - mu
    return np.nan_to_num(E, nan=0.0)


def downbeats_vmeter_rep(beat_times, downbeat_logit, extra=None, lengths=LENGTHS, switch=B.VMETER_SWITCH, win=2,
                         gamma=B.VMETER_GAMMA, len_prior=B.VMETER_PRIOR, extra1=None, db_scale=1.0):
    """beats.downbeats_vmeter (same states, transitions, emission, prior) plus `extra` (n, nL): a log-emission term
    added at beat i to every state whose bar length is lengths[k]. extra=None gives exactly downbeats_vmeter's path
    (checked in grid_bars_RESULTS.md). Vectorised over states.
    Round 2 (phase): extra1 (n, nL) is added only to the bar-START states (L, 1): evidence that beat i is a "1" of an
    L-beat bar. db_scale multiplies beat_this's downbeat emission (1 = as vmeter, 0 = ignore it)."""
    b = np.asarray(beat_times, float)
    if len(b) < 4:
        return b[:1]
    z = np.asarray(downbeat_logit, float)
    fr = np.clip(np.round(b * FPS).astype(int), 0, len(z) - 1)
    lo, hi = np.clip(fr - win, 0, len(z)), np.clip(fr + win + 1, 0, len(z))
    zz = np.array([z[l:h].max() for l, h in zip(lo, hi)])
    p = np.clip(1 / (1 + np.exp(-zz)), 1e-4, 1 - 1e-4)
    e1, e0 = db_scale * gamma * np.log(p), db_scale * gamma * np.log(1 - p)
    Ls = list(lengths)
    nL = len(Ls)
    states = [(L, q) for L in Ls for q in range(1, L + 1)]
    S = len(states)
    first = np.array([q == 1 for L, q in states])
    sid = {s: i for i, s in enumerate(states)}
    Lk = np.array([Ls.index(L) for L, q in states])
    ls_same, ls_other = np.log(1 - switch), np.log(switch / max(nL - 1, 1))
    end_idx = np.array([sid[(L, L)] for L in Ls])
    start_idx = np.array([sid[(L, 1)] for L in Ls])
    adv_to = np.array([sid[(L, q)] for L in Ls for q in range(2, L + 1)])
    adv_from = np.array([sid[(L, q - 1)] for L in Ls for q in range(2, L + 1)])
    trans_LL = np.full((nL, nL), ls_other)
    np.fill_diagonal(trans_LL, ls_same)
    if len_prior is not None:
        trans_LL = trans_LL + np.array([len_prior.get(L, 0.0) for L in Ls])[None, :]
    ex = np.zeros((len(b), nL)) if extra is None else np.asarray(extra, float)
    if extra1 is not None:
        ex1 = np.asarray(extra1, float)
        exs = ex[:, Lk] + np.where(first[None, :], ex1[:, Lk], 0.0)        # (n, S)
    else:
        exs = ex[:, Lk]
    delta = np.where(first, e1[0], e0[0]) - np.log(S) + exs[0]
    back = np.zeros((len(b), S), np.int32)
    cols = np.arange(nL)
    for i in range(1, len(b)):
        new = np.empty(S)
        bp = np.empty(S, np.int32)
        new[adv_to] = delta[adv_from]
        bp[adv_to] = adv_from
        cand = delta[end_idx][:, None] + trans_LL
        arg = cand.argmax(axis=0)
        new[start_idx] = cand[arg, cols]
        bp[start_idx] = end_idx[arg]
        delta = new + np.where(first, e1[i], e0[i]) + exs[i]
        back[i] = bp
    s = int(delta.argmax())
    path = [s]
    for i in range(len(b) - 1, 0, -1):
        s = int(back[i, s])
        path.append(s)
    path = path[::-1]
    return b[first[np.array(path)]]


def repetition_extra(beats, rows200, weight=REP_WEIGHT, smooth=REP_SMOOTH, rate=200.0, song_gate=None):
    """weight x period salience (n, nL), or None when off -- including when the song gate is closed."""
    if weight == 0 or rows200 is None or len(beats) < 4:
        return None
    E = period_evidence(beat_patterns(beats, rows200, rate), smooth=smooth)
    if (REP_SONG_GATE if song_gate is None else song_gate) and LENGTHS[int(np.argmax(E.mean(axis=0)))] in GATE_PLAIN_LENGTHS:
        return None
    return weight * E


# ------------------------------------------------------------------ round 2: PHASE evidence (where the "1" is) ---
# Each stream is a per-beat score "this beat looks like a bar start", z-scored over the song (clipped at +-3).
# It is folded at every bar length L (mean of the score at j, j+-L, j+-2L, ... within +-PHASE_SPAN beats), centred
# over the L positions of the cycle (so no length gets more "1"-credit than another), weighted and added to the bar-
# START states only (downbeats_vmeter_rep extra1). Holding the phase across a region comes from the Viterbi itself:
# a same-length bar keeps the phase; moving the "1" costs a bar-length switch (VMETER_SWITCH) like any regrouping.
PHASE_STREAMS = ("harm", "bass", "kick", "nov", "accent")
PHASE_W = {"harm": 0.0, "bass": 0.0, "kick": 0.0, "nov": 0.0, "accent": 0.0}   # 0 = off (round-1 behaviour)
PHASE_SPAN = 16        # +- beats over which a stream is folded at period L
DB_SCALE = 1.0         # weight of beat_this's downbeat emission (1 = as vmeter)
HIT_TOL_S = 0.05       # drum hit / note onset counts for a beat within +-50 ms
NOV_BEATS = 4          # texture novelty: level of the next 4 beats vs the previous 4 (fixed, bar-independent)
PITCHED = {"bass": 1.0, "guitar": 1.0, "piano": 1.0, "other": 1.0, "vocals": 0.5}   # harmony.py's stem weights


def _z(x):
    x = np.asarray(x, float)
    sd = x.std()
    return np.clip((x - x.mean()) / sd, -3, 3) if sd > 1e-9 else np.zeros_like(x)


def _near_sum(bt, t, w, tol=HIT_TOL_S):
    """per beat: sum of weights w of events at times t within +-tol."""
    out = np.zeros(len(bt))
    if len(t) == 0:
        return out
    o = np.argsort(t); t, w = np.asarray(t)[o], np.asarray(w)[o]
    cs = np.concatenate([[0.0], np.cumsum(w)])
    return cs[np.searchsorted(t, bt + tol, "right")] - cs[np.searchsorted(t, bt - tol, "left")]


def phase_streams(bt, rows200=None, drum_hits=None, notes=None, rate=200.0):
    """dict name -> (n,) z-scored 'bar start' score per beat. Inputs on the ORIGINAL timeline (drum_hits: dict
    class -> (k,3) [t, act, dB]; notes: dict stem -> (k,4) [pitch, t0, t1, strength]). Missing input -> stream absent.
      harm   chroma novelty 1 - cos(chroma_j, chroma_j-1); chroma from the pitched notes sounding in each beat
      bass   bass-note onsets at the beat (strength; a new pitch counts 1, a repeated pitch 0.5)
      kick   kick activation at the beat minus snare activation at the beat
      nov    mix texture change: |mean band level of beats j..j+3 - beats j-4..j-1| (Euclidean, 20 band groups)
      accent total band flux in the first quarter of the beat (the onset strength at the beat)"""
    b = np.asarray(bt, float)
    n = len(b)
    out = {}
    if n < 8:
        return out
    ends = np.append(b[1:], b[-1] + (b[-1] - b[-2]))
    if notes:
        C12 = np.zeros((n, 12))
        for stem, wt in PITCHED.items():
            a = notes.get(stem)
            if a is None or len(a) == 0:
                continue
            p, t0, t1, st = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
            j0 = np.clip(np.searchsorted(b, t0, "right") - 1, 0, n - 1)
            j1 = np.clip(np.searchsorted(b, t1, "left") - 1, 0, n - 1)
            for k in range(len(a)):                       # notes span few beats: loop over spanned beats
                for j in range(j0[k], j1[k] + 1):
                    ov = min(t1[k], ends[j]) - max(t0[k], b[j])
                    if ov > 0:
                        C12[j, int(p[k]) % 12] += wt * st[k] * ov
        nrm = np.linalg.norm(C12, axis=1)
        cos = (C12[1:] * C12[:-1]).sum(1) / np.maximum(nrm[1:] * nrm[:-1], 1e-9)
        nov = np.where((nrm[1:] > 0) & (nrm[:-1] > 0), 1 - cos, 0.0)
        out["harm"] = _z(np.concatenate([[0.0], nov]))
        ba = notes.get("bass")
        if ba is not None and len(ba):
            ba = ba[np.argsort(ba[:, 1])]
            newp = np.concatenate([[1.0], np.where(ba[1:, 0] != ba[:-1, 0], 1.0, 0.5)])
            out["bass"] = _z(_near_sum(b, ba[:, 1], ba[:, 3] * newp, 0.07))
    if drum_hits:
        k = drum_hits.get("kick", np.zeros((0, 3))); s = drum_hits.get("snare", np.zeros((0, 3)))
        out["kick"] = _z(_near_sum(b, k[:, 0], k[:, 1]) - _near_sum(b, s[:, 0], s[:, 1]))
    if rows200 is not None:
        x = rows200.astype(np.float32) / 255.0 if rows200.dtype == np.uint8 else rows200.astype(np.float32)
        g = x[:, :120].reshape(len(x), 20, 6).mean(axis=2)
        cs = np.vstack([np.zeros((1, 20)), np.cumsum(g, axis=0)])
        fr = np.clip(np.round(np.append(b, ends[-1]) * rate).astype(int), 0, len(g))
        lev = (cs[fr[1:]] - cs[fr[:-1]]) / np.maximum(fr[1:] - fr[:-1], 1)[:, None]      # (n, 20) per-beat level
        cl = np.vstack([np.zeros((1, 20)), np.cumsum(lev, axis=0)])
        j = np.arange(n)
        a0, a1 = np.clip(j - NOV_BEATS, 0, n), j
        c0, c1 = j, np.clip(j + NOV_BEATS, 0, n)
        ok = (a1 - a0 == NOV_BEATS) & (c1 - c0 == NOV_BEATS)
        d = np.linalg.norm((cl[c1] - cl[c0]) / NOV_BEATS - (cl[a1] - cl[a0]) / NOV_BEATS, axis=1)
        out["nov"] = _z(np.where(ok, d, np.median(d[ok]) if ok.any() else 0.0))
        flux = np.maximum(np.diff(x, axis=0, prepend=x[:1]), 0.0).sum(axis=1)
        cf = np.concatenate([[0.0], np.cumsum(flux)])
        f0 = np.clip(np.round((b - 0.02) * rate).astype(int), 0, len(flux))
        f1 = np.clip(np.round((b + (ends - b) / 4) * rate).astype(int), 0, len(flux))
        out["accent"] = _z(np.log1p(cf[f1] - cf[f0]))
    return out


def fold_phase(s, lengths=LENGTHS, span=PHASE_SPAN):
    """(n, nL): mean of s at j + kL (|kL| <= span), minus the mean over the L positions of the cycle around j."""
    s = np.asarray(s, float)
    n = len(s)
    out = np.zeros((n, len(lengths)))
    for c, L in enumerate(lengths):
        K = max(1, span // L)
        acc = np.zeros(n); cnt = np.zeros(n)
        for k in range(-K, K + 1):
            sh = k * L
            lo, hi = max(0, -sh), min(n, n - sh)
            if hi <= lo:
                continue
            acc[lo:hi] += s[lo + sh:hi + sh]; cnt[lo:hi] += 1
        E = acc / np.maximum(cnt, 1)
        ce = np.concatenate([[0.0], np.cumsum(E)])
        a = np.clip(np.arange(n) - L // 2, 0, max(n - L, 0))
        out[:, c] = E - (ce[a + L] - ce[a]) / L
    return out


def phase_extra(streams, weights=None, span=PHASE_SPAN):
    w = PHASE_W if weights is None else weights
    tot = None
    for k, v in w.items():
        if v and k in streams:
            f = v * fold_phase(streams[k], span=span)
            tot = f if tot is None else tot + f
    return tot


def load_phase_inputs(i):
    """drum_hits and notes on the ORIGINAL timeline (t_stem - late_s); None when the file is missing."""
    late = C.late_s(i)
    dh = nt = None
    if C.has(i, "drum_hits.npz"):
        with np.load(C.p(i, "drum_hits.npz")) as h:
            dh = {}
            for k in ("kick", "snare", "toms", "hh", "cymbals"):
                a = h[k].astype(np.float64).copy() if k in h.files else np.zeros((0, 3))
                a[:, 0] -= late; dh[k] = a
    if C.has(i, "notes.npz"):
        with np.load(C.p(i, "notes.npz")) as z:
            nt = {}
            for k in z.files:
                a = z[k].astype(np.float64).reshape(-1, 4).copy()
                a[:, 1:3] -= late
                nt[k] = a[a[:, 2] > 0]
    return dh, nt


def bars_from(bt, dt, n):
    """the bar-dependent keys exactly as grid.compute builds them."""
    bar_idx = np.searchsorted(bt, dt - 1e-6).astype(np.int32)
    bar_len = np.diff(np.append(bar_idx, n)).astype(np.int16)
    bar_complete = np.ones(len(dt), bool)
    if len(dt):
        bar_complete[-1] = False
    bar_t, bar_n = B.meter_per_bar(bt, dt)
    segs = B.meter_segments(bar_t, bar_n)
    chg = B.meter_changes(bar_t, bar_n)
    if len(bar_n):
        vals, cnt = np.unique(bar_n, return_counts=True)
        bpb, conf = int(vals[cnt.argmax()]), float(cnt.max() / len(bar_n))
    else:
        bpb, conf = 4, 0.0
    meter = {"segments": [[round(t, 4), int(nb), int(L)] for t, nb, L in segs],
             "changes": [[round(t, 4), int(a), int(b)] for t, a, b in chg],
             "segments_fields": ["t_start_s", "n_bars", "beats_per_bar"],
             "changes_fields": ["t_s", "from_beats", "to_beats"],
             "bpb_mode": bpb, "meter_conf": round(conf, 4)}
    return dict(bar_idx=bar_idx, bar_len=bar_len, bar_complete=bar_complete, meter_json=np.array(json.dumps(meter)))


def load_rows200(i):
    if not C.has(i, "bands_mix.npz"):
        return None
    with np.load(C.p(i, "bands_mix.npz")) as z:
        if float(z["rate"]) != 200.0:
            return None
        return z["rows200"]


def fused_downbeat(mb, md, mdb, db, dd, ddb):
    """the downbeat logit grid.grid_from_curves hands to downbeats_vmeter (same fuse call, bit-identical)."""
    pres = np.clip((ddb - mdb - B.PRES_LO_DB) / (B.PRES_HI_DB - B.PRES_LO_DB), 0, 1)
    return B.fuse((mb.astype(np.float32), md.astype(np.float32)), (db.astype(np.float32), dd.astype(np.float32)), pres)[1]


def compute(i, weight=REP_WEIGHT, smooth=REP_SMOOTH, phase_w=None, db_scale=None):
    g = G.compute(i)
    if isinstance(g, str):
        return g
    rows = load_rows200(i)
    if rows is None:
        return "skip: no bands_mix.npz (grid_bars needs the mix bands)"
    bt = np.asarray(g["beats"], float)
    with np.load(C.p(i, "beat_act.npz")) as z:
        z = {k: z[k] for k in z.files}
    fd = fused_downbeat(*curves_orig(z, C.late_s(i), C.mix_logits_on_stem_time(i)))
    ex = repetition_extra(bt, rows, weight, smooth)
    pw = PHASE_W if phase_w is None else phase_w
    ex1 = None
    if any(pw.values()):
        dh, nt = load_phase_inputs(i)
        ex1 = phase_extra(phase_streams(bt, rows, dh, nt), pw)
    dt = downbeats_vmeter_rep(bt, fd, ex, extra1=ex1, db_scale=DB_SCALE if db_scale is None else db_scale)
    out = dict(g)
    out.update(downbeats=dt.astype(np.float64), downbeat_strength=_at(sig(fd), dt).astype(np.float32),
               method=np.array(METHOD), **bars_from(bt, dt, len(bt)))
    return out


if __name__ == "__main__":
    print("grid_bars.py is an opt-in experiment: evaluate with `control.py --grid-module grid_bars`; it writes nothing.")
