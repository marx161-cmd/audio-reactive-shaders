"""l4 harmony (REWORK_TODO item 9): notes -> chroma per beat, chord per beat + segments, global key.
-> derived/<id>/harmony.npz   (keys: l4/harmony.md, checks: l4/harmony_RESULTS.md)

A thin wrapper around the VALIDATED code in rework/notes/harmony.py with the settings rework/notes/RESULTS.md
recommends (Beatles majmin 0.676, key exact 0.875 / GiantSteps 0.475):
  chroma  : notes of the 5 pitched stems, strength x stem weight (vocals 0.5), frame grid 20 fps (the eval's grid),
            mean per beat interval; bass chroma = lowest sounding note (bass stem first)
  chords  : maj/min templates + 0.3 x bass at the root, Viterbi with switch cost 0.5, 'N' for silent beats
  key     : duration x strength pitch-class histogram vs the Temperley profile
Time: notes are on the STEM timeline -> shifted to the original file: t_orig = t_stem - common.late_s(id).
Beats come from grid.npz (original time). No constant tempo / bar length is assumed anywhere: every beat interval
is its own column, bars are whatever grid.npz says.

    python l4/harmony.py --all | --ids FILE | <id>...  [--workers N] [--force]
    from harmony import compute; d = compute(id)        # dict of arrays (or a str = why it was skipped)
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C                                                       # noqa: E402
import importlib.util as _ilu                                            # rework/notes/harmony.py (same file name)
_s = _ilu.spec_from_file_location("notes_harmony", os.path.join(HERE, "..", "rework", "notes", "harmony.py"))
H = _ilu.module_from_spec(_s); _s.loader.exec_module(H)

NAME, VER = "harmony.npz", 1
PITCHED = ("bass", "guitar", "piano", "vocals", "other")
FPS = 20                      # frame grid of the validated evaluation (rework/notes/evaluate.py FPS)
VOCAB = ("maj", "min")        # RESULTS.md: maj/min vocabulary (7ths vocab: majmin 0.675 but sevenths only 0.535)
SWITCH_COST = 0.5             # RESULTS.md: chosen by both held-out folds
BASS_W = 0.3
KEY_PROFILE = "temperley"     # RESULTS.md: best on the Beatles (0.875 / 0.887), level with KK on GiantSteps
QUALS = list(VOCAB)
PC = H.PC                     # C C# D Eb E F F# G Ab A Bb B  (index = pitch class, C = 0, as v1's chroma rows)


# ------------------------------------------------------------------------------------------------ pure core

def shift_notes(notes_by_stem, late):
    """stem-timeline notes -> original timeline: t_orig = t_stem - late. Notes ending before 0 are dropped, the
    rest clipped at 0. Accepts (k,4) float arrays [pitch, t_on, t_off, strength] or the eval's structured arrays."""
    out = {}
    for s, ev in notes_by_stem.items():
        if isinstance(ev, np.ndarray) and ev.dtype.names:
            a = np.stack([ev["pitch"].astype(np.float64), ev["t_on"], ev["t_off"], ev["strength"]], 1)
        else:
            a = np.asarray(ev, np.float64).reshape(-1, 4).copy()
        a[:, 1:3] -= late
        a = a[a[:, 2] > 0]
        a[:, 1] = np.maximum(a[:, 1], 0.0)
        out[s] = a
    return out


def _bounds(beats, dur):
    """beat-interval edges as the validated eval builds them: [0, beats > 0.05 ..., dur]. Returns (edges, first)
    where column `first + k` of a chroma built on `edges` is beat k's interval (beat k -> beat k+1, last -> dur)."""
    beats = np.asarray(beats, np.float64)
    pre = len(beats) == 0 or beats[0] > 0.05
    edges = np.r_[0.0, beats, dur] if pre else np.r_[beats, dur]
    edges[-1] = max(edges[-1], edges[-2] + 1.0 / FPS)                  # last beat at/after dur: keep a 1-frame column
    return edges, (1 if pre else 0)


def harmonize(notes_by_stem, beats, dur):
    """notes on the ORIGINAL timeline (already shifted) + beats (original time) -> dict of output arrays."""
    beats = np.asarray(beats, np.float64)
    nt = {s: notes_by_stem[s] for s in PITCHED if s in notes_by_stem}
    edges, first = _bounds(beats, dur)
    Cf = H.chroma_from_notes(nt, edges[-1], FPS)                         # (12, T) frames, stem weights = H.STEM_W
    Bf = H.bass_chroma_from_notes(nt, edges[-1], FPS)
    Cb = H.beat_chroma(Cf, edges, FPS)                                   # (12, len(edges)-1), mean per interval
    Bb = H.beat_chroma(Bf, edges, FPS)
    segs = H.decode_chords(Cb, edges, bass=Bb, vocab=VOCAB, bass_w=BASS_W, switch_cost=SWITCH_COST)
    n = len(beats)
    # per-interval label from the merged segments (segment edges are interval edges)
    lab_iv = np.empty(len(edges) - 1, object)
    j = 0
    for k in range(len(edges) - 1):
        mid = 0.5 * (edges[k] + edges[k + 1])
        while j < len(segs) - 1 and segs[j][1] <= mid:
            j += 1
        lab_iv[k] = segs[j][2]
    def enc(lab):
        if lab == "N":
            return -1, -1
        r, q = lab.split(":")
        return PC.index(r), QUALS.index(q)
    rq = np.array([enc(l) for l in lab_iv[first:first + n]], np.int8).reshape(-1, 2)
    # chord fit: cosine of the chosen chord's template with the beat chroma (0 for N / silent)
    labels, T = H._templates(VOCAB)
    Cn = Cb / (np.linalg.norm(Cb, axis=0, keepdims=True) + 1e-9)
    fit = np.zeros(len(edges) - 1, np.float32)
    for k, l in enumerate(lab_iv):
        if l != "N":
            fit[k] = float(T[labels.index(l)] @ Cn[:, k])
    # v1-compatible chroma_beats: (12, n_beats), C = row 0, each column max-normalised to 1 (v1 = median of
    # chroma_cqt frames, which librosa max-normalises per frame -> column max ~0.85-1.0). Silent beats = 0.
    cb = Cb[:, first:first + n]
    cb = cb / np.maximum(cb.max(0, keepdims=True), 1e-9)
    # segments, original time; segment start beat index (-1 = the stretch before the first beat)
    st = np.array([a for a, _, _ in segs]); en = np.array([b for _, b, _ in segs])
    seg_rq = np.array([enc(l) for _, _, l in segs], np.int8).reshape(-1, 2)
    seg_beat = np.searchsorted(beats, st + 1e-6, side="right") - 1
    if len(en):
        en[-1] = max(min(en[-1], dur), st[-1])                           # the 1-frame guard may poke past dur
    # key
    h = H.pc_histogram(nt)
    sc = key_scores(h)
    order = np.argsort(sc)[::-1]
    best = int(order[0])
    return {
        "beats": beats,
        "chroma_beats": cb.astype(np.float16),
        "chroma_energy": Cb[:, first:first + n].sum(0).astype(np.float32),
        "chord_root": rq[:, 0], "chord_qual": rq[:, 1], "chord_fit": fit[first:first + n].astype(np.float16),
        "chord_quals": np.array(QUALS), "pc_names": np.array(PC),
        "chord_seg_t": np.stack([st, en], 1).astype(np.float64) if len(segs) else np.zeros((0, 2)),
        "chord_seg_root": seg_rq[:, 0], "chord_seg_qual": seg_rq[:, 1], "chord_seg_beat": seg_beat.astype(np.int32),
        "key_tonic": np.int8(best % 12), "key_mode": np.int8(best // 12),
        "key_label": np.array("%s %s" % (PC[best % 12], ("major", "minor")[best // 12])),
        "key_r": np.float32(sc[best]), "key_margin": np.float32(sc[best] - sc[order[1]]),
        "key_scores": sc.astype(np.float32), "pc_hist": h.astype(np.float32),
    }


def key_scores(h, profile=KEY_PROFILE):
    """(24,) Pearson r of the histogram with each rotated profile; index = mode*12 + tonic (0-11 major, 12-23 minor).
    argmax == H.estimate_key's choice (same loop, same order; ties -> the first, as there)."""
    maj, mnr = (np.array(p, float) for p in H.PROFILES[profile])
    sc = np.full(24, -2.0)
    if not np.any(h):
        return sc
    for r in range(12):
        sc[r] = np.corrcoef(h, np.roll(maj, r))[0, 1]
        sc[12 + r] = np.corrcoef(h, np.roll(mnr, r))[0, 1]
    return sc


# ------------------------------------------------------------------------------------------------ grid

ALLOW_FALLBACK_GRID = True     # importers (structure.py in development): grid.compute / provisional grid if no grid.npz
                               # the CLI sets this False: no grid.npz -> skipped ("no grid")


def load_grid(i):
    """(beats, downbeats, source, grid_ver) on the ORIGINAL timeline, or None."""
    f = C.p(i, "grid.npz")
    if os.path.exists(f):
        with np.load(f, allow_pickle=True) as z:
            return z["beats"].astype(np.float64), z["downbeats"].astype(np.float64), "grid.npz", int(z["ver"])
    if not ALLOW_FALLBACK_GRID:
        return None
    if os.path.exists(os.path.join(HERE, "grid.py")):
        import grid as G
        g = G.compute(i)
        if isinstance(g, str):
            return None
        return (np.asarray(g["beats"], np.float64), np.asarray(g["downbeats"], np.float64), "grid.compute",
                int(getattr(G, "VER", -1)))
    if not C.has(i, "beat_act.npz"):
        return None
    sys.path.insert(0, os.path.join(HERE, "..", "rework", "beats"))
    import beats as BB                                                  # provisional: same maths grid.py starts from
    with np.load(C.p(i, "beat_act.npz")) as z:
        r = BB.beats(None, None, C.D.SR, mix_logits=(z["mix_b"], z["mix_d"]))
    sh = C.late_s(i) if C.mix_logits_on_stem_time(i) else 0.0
    return np.asarray(r["beats"], np.float64) - sh, np.asarray(r["downbeats"], np.float64) - sh, "provisional", -1


# ------------------------------------------------------------------------------------------------ per song

def compute(i):
    late = C.late_s(i)
    if late is None:
        return "no offset"
    if not C.has(i, "notes.npz"):
        return "no notes"
    g = load_grid(i)
    if g is None:
        return "no grid"
    beats, downbeats, gsrc, gver = g
    keep = beats >= 0
    beats = beats[keep]
    with np.load(C.p(i, "notes.npz")) as z:
        nt = shift_notes({s: z[s] for s in PITCHED if s in z.files}, late)
    dur = C.D.seconds(i) - late                                          # stem length -> original length
    if dur <= 0:
        dur = max([float(a[:, 2].max()) for a in nt.values() if len(a)] + [float(beats[-1]) if len(beats) else 0.0])
    if len(beats) < 2:
        return "too few beats"
    out = harmonize(nt, beats, dur)
    out.update(dur_s=np.float64(dur), late_s=np.float64(late), grid_src=np.array(gsrc), grid_ver=np.int32(gver))
    return out


def _grid_current(i):
    """a harmony.npz only counts as done when it was built from the grid.npz that is on disk now (same ver)."""
    try:
        with np.load(C.p(i, NAME), allow_pickle=True) as z:
            src, gv = str(z["grid_src"]), int(z["grid_ver"])
        with np.load(C.p(i, "grid.npz"), allow_pickle=True) as g:
            return src == "grid.npz" and gv == int(g["ver"]) and \
                os.path.getmtime(C.p(i, "grid.npz")) <= os.path.getmtime(C.p(i, NAME))
    except Exception:
        return False


def main(argv=None):
    global ALLOW_FALLBACK_GRID
    ALLOW_FALLBACK_GRID = False
    _cur = C.current
    C.current = lambda i, name, ver: _cur(i, name, ver) and (name != NAME or _grid_current(i))
    C.run_cli(NAME, VER, compute, argv)


if __name__ == "__main__":
    main()
