#!/usr/bin/env python3
"""l4/grid.py -- TODO item 6 (+11 for the beat logits): beat_act.npz -> derived/<id>/grid.npz.

Beats, downbeats, bars with changing meter, tempo per beat, on the ORIGINAL file's timeline.
Method = the validated `refined` path of rework/beats (RESULTS.md, operator choice 2026-11-18: no tempo smoothing):
  drum presence from the stored 1 s dB curves (dr_db - mix_db) -> beats.fuse (drum share 0.5 where drums play,
  downbeat curve = mix) -> beats.pick_minimal (raw peaks, no DBN) -> beats.downbeats_vmeter (bar length 2..9, may change
  every bar) -> tempo_curve / meter_per_bar / meter_segments / meter_changes.
NOTE: rework/beats/beats.py `beats(None, None, sr, mix_logits=, drum_logits=)` IGNORES drum_logits when the drum audio
is None (it returns the mix-only `first_mix` grid). The harness computes `refined` the way done here
(report.py candidates()); this file calls the same building blocks in the same order.

TIMELINES (CONTRACT rule 1): dr_* (and mix_* when beats.modal exists) are on the stem timeline, which runs late by
common.late_s(id): t_orig = t_stem - late_s. Every curve is resampled onto the original 50 fps frame grid BEFORE
fusing: orig frame k <- stem frame k + late_s*50 (linear interpolation, fractional frames). Test: grid_test.py.

    python l4/grid.py --all | --ids FILE | <id>...  [--workers N] [--force]
    import grid; d = grid.compute(id)       # dict of arrays, or a str = skip reason
Keys: l4/grid.md.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "rework", "beats"))
import common as C          # noqa: E402
import beats as B           # noqa: E402  (post-processing only; torch/beat_this are imported lazily by BeatModel)

NAME, VER = "grid.npz", 2   # 2: + gap_after, skip offsets at the search bound
FPS = B.FPS
OFFSET_BOUND_S = 0.0999   # derive_offset.py MAXLAG = 4410 samples; a lag AT the bound = no real xcorr peak
GAP_RATIO = 1.8           # gap_after: next interval > 1.8 x the median of the 9 surrounding intervals
METHOD = "refined (beat_this mix+drum fused by presence, minimal peaks, vmeter bars 2..9; no tempo smoothing)"


def shift_curve(x, late, n_out):
    """stem-timeline curve (FPS) -> original timeline, n_out frames: y[k] = x(k + late*FPS) (linear, edges held).
    late > 0 = the curve runs late, so the value for original frame k sits later in x."""
    x = np.asarray(x, np.float64)
    if late == 0.0 and len(x) >= n_out:
        return x[:n_out].copy()
    return np.interp(np.arange(n_out) + late * FPS, np.arange(len(x)), x)


def _at(curve, t, win=1):
    """max of curve within +-win frames of each time t."""
    t = np.asarray(t, float)
    if len(t) == 0:
        return np.zeros(0)
    fr = np.round(t * FPS).astype(int)
    out = np.full(len(t), -np.inf)
    for d in range(-win, win + 1):
        out = np.maximum(out, curve[np.clip(fr + d, 0, len(curve) - 1)])
    return out


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, np.float64)))


def curves_orig(z, late, mix_on_stem):
    """all six beat_act curves on the original timeline, one common length."""
    lm = late if mix_on_stem else 0.0
    nm, nd = len(z["mix_b"]), len(z["dr_b"])
    # common length: frames whose source position lies inside both arrays (lengths can differ by a frame)
    n = int(min(nm - lm * FPS, nd - late * FPS))
    n = max(n, 0)
    mb, md, mdb = (shift_curve(z[k], lm, n) for k in ("mix_b", "mix_d", "mix_db"))
    db, dd, ddb = (shift_curve(z[k], late, n) for k in ("dr_b", "dr_d", "dr_db"))
    return mb, md, mdb, db, dd, ddb


def grid_from_curves(mb, md, mdb, db, dd, ddb):
    """the harness `refined` candidate (report.py candidates()) on curves already on one timeline."""
    pres = np.clip((ddb - mdb - B.PRES_LO_DB) / (B.PRES_HI_DB - B.PRES_LO_DB), 0, 1)
    fb, fd = B.fuse((mb.astype(np.float32), md.astype(np.float32)), (db.astype(np.float32), dd.astype(np.float32)), pres)
    bt, _ = B.pick_minimal(fb, fd)
    dt = B.downbeats_vmeter(bt, fd)
    return bt, dt, fb, fd, pres


def compute(i):
    if not C.has(i, "beat_act.npz"):
        return "skip: long file, no beat_act" if C.has(i, "beats.long") else "skip: no beat_act"
    late = C.late_s(i)
    if late is None:
        return "skip: no offset.json"
    if abs(late) >= OFFSET_BOUND_S:
        return "skip: offset at the +-100 ms search bound (measurement failed)"
    mos = C.mix_logits_on_stem_time(i)
    with np.load(C.p(i, "beat_act.npz")) as z:
        if int(z["fps"]) != FPS:
            return "skip: fps %d" % int(z["fps"])
        z = {k: z[k] for k in z.files}
    mb, md, mdb, db, dd, ddb = curves_orig(z, late, mos)
    bt, dt, fb, fd, pres = grid_from_curves(mb, md, mdb, db, dd, ddb)
    n = len(bt)

    # bars: one per downbeat; bar_len = beats up to the next downbeat (last bar: up to the end = partial)
    bar_idx = np.searchsorted(bt, dt - 1e-6).astype(np.int32)
    bar_len = np.diff(np.append(bar_idx, n)).astype(np.int16)
    bar_complete = np.ones(len(dt), bool)
    if len(dt):
        bar_complete[-1] = False
    # tempo per beat from the running-median tempo curve (values at interval midpoints -> beats, edges held)
    tc_t, tc_bpm = B.tempo_curve(bt)
    tempo = np.interp(bt, tc_t, tc_bpm) if len(tc_t) else np.zeros(n)
    gap_after = np.zeros(n, bool)
    if n >= 3:
        ibi = np.diff(bt)
        loc = np.array([np.median(ibi[max(0, k - 4):k + 5]) for k in range(len(ibi))])
        gap_after[:-1] = ibi > GAP_RATIO * loc
    bar_t, bar_n = B.meter_per_bar(bt, dt)               # complete bars only (the harness' definition)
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
    pb, pd = sig(fb), sig(fd)
    return dict(
        beats=bt.astype(np.float64), downbeats=dt.astype(np.float64), bar_idx=bar_idx, bar_len=bar_len,
        tempo_bpm=tempo.astype(np.float32), beat_strength=_at(pb, bt).astype(np.float32),
        meter_json=np.array(json.dumps(meter)), method=np.array(METHOD),
        # added keys
        bar_complete=bar_complete, gap_after=gap_after, downbeat_strength=_at(pd, dt).astype(np.float32),
        drum_presence=_at(pres, bt, 0).astype(np.float32),
        beat_prob=pb.astype(np.float16), downbeat_prob=pd.astype(np.float16), fps=np.int16(FPS),
        late_s=np.float32(late), mix_on_stem_time=np.bool_(mos),
    )


if __name__ == "__main__":
    import grid_final            # the shipped grid = this module's compute + the gated bar-length step
    C.run_cli(NAME, VER, grid_final.compute)
