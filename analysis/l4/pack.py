#!/usr/bin/env python3
"""l4/pack.py -- REWORK_TODO item 12 (L5): ONE v2 analysis file per song = a SUPERSET of the v1 file + every new layer.

-> ~/.local/share/shader-backdrop/features_v2/<stem>.npz + <stem>.json   (keys: l4/pack.md, numbers: l4/pack_RESULTS.md)

* Every v1 key (analyze.save + recompute_rhythm's bar map) with the same name, dtype, orientation and meaning, now built
  from the l4 layers (grid / curves / harmony / structure) and the raw derive layers. The sidecar .json carries the same
  fields as v1's (meta minus chords) -- shader-music, music-queue-bridge and player_offset read it.
* Variable meter -> v1 compat (operator 2026-11-18): beats_per_bar = most common complete-bar length,
  bar_lock = bars of exactly that length (complete bars only), meter_conf = share of such bars (grid.npz's numbers).
* hits_kick / hits_snare / hits_hat = ADTOF kick / snare / hh (toms + cymbals only in the new drum_* keys).
* ALL times are ORIGINAL-file seconds. Stem-timeline raw layers (drum_hits, notes, dr_* logits, loud_stems, and the mix_*
  logits when beats.modal exists) are shifted here: t_orig = t_stem - common.late_s(id). The l4 layers already are.
* NO partial pack (operator): every layer must exist and be consistent (same grid under harmony/curves/structure),
  otherwise the song is skipped with the missing / stale layer named.
* File stem = the v1 file's stem from the song_features index (pilot drums files, director plans and the crc32 split are
  keyed by that basename); songs without a v1 row: analyze.out_stem(src, features_v2). Never writes the v1 dir, never
  touches tracks.db.

    python l4/pack.py --all | --ids FILE | <id>...  [--workers N] [--force] [--compute-missing] [--out DIR]
    import pack; arrays, meta = pack.build(id)       # or a str = why it was skipped
--compute-missing (tests only): a missing / stale l4 layer is computed in memory with its module's compute(id) (never
saved into derived/) and the pack is marked provisional in its provenance.
"""
import json, os, sys, time, sqlite3
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C          # noqa: E402
import stem_side            # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import pack_codec           # noqa: E402

VER = 2                     # pack maths/layout version (provenance "pack_ver"); 2 = 2026-12-03: bands stored as
                            # bands_d8 (pack_codec time-delta, read as bands_u8), no bands200_u8 (nothing read it;
                            # stays in derived/<id>/bands_mix.npz), + the stem band side file (stem_side.py)
ANALYSIS_VERSION = 2        # meta "version" (v1 = 1); song_features.version column after a re-index
METER_VERSION = 4           # v1 recompute_rhythm wrote 3 (= has the per-bar map); 4 = l4 grid
FPS = 60
V1_DIR = os.path.expanduser("~/.local/share/shader-backdrop/features")
OUT_DIR = os.path.expanduser("~/.local/share/shader-backdrop/features_v2")
DB = os.path.expanduser("~/.local/share/shader-backdrop/tracks.db")
AXES = ("energy", "weight", "density", "brightness", "pulse", "voice", "tension", "impact")
REL = ("energy", "weight", "density", "brightness", "pulse", "voice")
CURVES = ("loudness_lufs", "weight", "density_per_s", "brightness_hz", "pulse", "voice")
DRUMS = ("kick", "snare", "toms", "hh", "cymbals")
V1_HITS = {"kick": "kick", "snare": "snare", "hat": "hh"}          # v1 name -> ADTOF drum
PITCHED = ("bass", "other", "vocals", "guitar", "piano")
STEMS6 = ("drums", "bass", "other", "vocals", "guitar", "piano")
LAYERS = ("grid", "curves", "harmony", "structure")               # l4 layers (files <name>.npz, modules <name>.py)
RAW = ("offset.json", "drum_hits.npz", "beat_act.npz", "notes.npz", "bands_mix.npz", "loud.npz", "loud_stems.npz")
STEM_LOUD_200 = False       # per-stem 200 Hz loudness: off (5x the size of everything else; stays in derived/)


# ------------------------------------------------------------------------------------------------ helpers

def _mod(name):
    import importlib
    return importlib.import_module(name)


def _npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _scalar(a):
    a = np.asarray(a)
    if a.dtype.kind in "US":
        return str(a)
    if a.dtype.kind == "b":
        return bool(a)
    if a.dtype.kind in "iu":
        return int(a)
    return float(a)


def fit(x, n, axis=0):
    """cut or edge-pad an array to n frames along `axis`."""
    x = np.asarray(x)
    m = x.shape[axis]
    if m >= n:
        return np.take(x, np.arange(n), axis=axis)
    pad = [(0, 0)] * x.ndim
    pad[axis] = (0, n - m)
    return np.pad(x, pad, mode="edge") if m else np.zeros([n if a == axis else s for a, s in enumerate(x.shape)], x.dtype)


def shift_series(x, rate, late, n_out):
    """stem-timeline series sampled at k/rate -> original timeline, n_out frames: y[k] = x(k/rate + late)."""
    x = np.asarray(x, np.float64)
    if late == 0.0:
        return fit(x, n_out)
    return np.interp(np.arange(n_out) + late * rate, np.arange(len(x)), x)


def jbytes(obj):
    return np.frombuffer(json.dumps(obj, ensure_ascii=False).encode(), dtype=np.uint8)


_V1 = None


def v1_index():
    """song id -> (src, v1 npz path) from song_features (read-only)."""
    global _V1
    if _V1 is None:
        _V1 = {}
        try:
            db = sqlite3.connect("file:%s?mode=ro" % DB, uri=True, timeout=5.0)
            for src, npz in db.execute("SELECT src, npz FROM song_features"):
                _V1.setdefault(C.D.id_of(src), (src, npz))
            db.close()
        except sqlite3.Error:
            pass
    return _V1


_IDMAP = None


def src_of(i):
    global _IDMAP
    v = v1_index().get(i)
    if v:
        return v[0]
    if _IDMAP is None:
        _IDMAP = C.D.idmap()
    return _IDMAP.get(i)


def out_stem(i, src, out_dir):
    """the v1 file's stem (index row) or, for a song without v1, the file-name stem in the v2 dir -- + '.' + 8 hex of
    the full path when that name already belongs to a DIFFERENT file (same rule as v1 analyze.out_stem)."""
    v = v1_index().get(i)
    if v:
        return os.path.splitext(os.path.basename(v[1]))[0]
    stem = os.path.splitext(os.path.basename(src))[0]
    try:
        with open(os.path.join(out_dir, stem + ".json"), encoding="utf-8") as f:
            owner = json.load(f).get("source")
    except (OSError, ValueError):
        return stem
    if not owner or os.path.abspath(owner) == os.path.abspath(src):
        return stem
    import hashlib
    return stem + "." + hashlib.sha1(os.path.abspath(src).encode()).hexdigest()[:8]


# ------------------------------------------------------------------------------------------------ layers

def load_layers(i, compute_missing=False):
    """{grid, curves, harmony, structure: dict of arrays} + provenance, or a str = skip reason (missing / stale)."""
    missing = [f for f in RAW if not C.has(i, f)]
    if missing:
        return "missing raw: " + ",".join(missing)
    L, prov = {}, {}
    for name in LAYERS:
        f = C.p(i, name + ".npz")
        ver = getattr(_mod(name), "VER", None)
        d, how = None, "file"
        if os.path.exists(f):
            d = _npz(f)
            if ver is not None and int(d.get("ver", -1)) != int(ver):
                d = None if compute_missing else "stale %s.npz (ver %s, module %s)" % (name, int(d.get("ver", -1)), ver)
        if isinstance(d, str):
            return d
        if d is None:
            if not compute_missing:
                return "missing layer: %s.npz" % name
            r = _mod(name).compute(i)                  # in memory only, never saved here
            if isinstance(r, str):
                return "%s.compute: %s" % (name, r)
            d, how = dict(r), "computed in memory (provisional)"
            d.setdefault("ver", np.int32(ver if ver is not None else -1))
        L[name] = d
        prov[name] = {"file": name + ".npz", "ver": _scalar(d["ver"]), "how": how,
                      "mtime": (os.path.getmtime(f) if os.path.exists(f) and how == "file" else None)}
    # consistency: one grid under everything
    g = L["grid"]; nb = len(g["beats"]); gv = int(g["ver"])
    h, cv, s = L["harmony"], L["curves"], L["structure"]
    if len(h["beats"]) != nb or not np.allclose(h["beats"], g["beats"], atol=1e-6):
        return "stale harmony.npz (its beats != grid beats)"
    if "grid_ver" in h and int(h["grid_ver"]) not in (gv, -1) and str(h.get("grid_src", "grid.npz")) == "grid.npz":
        return "stale harmony.npz (grid ver %d != %d)" % (int(h["grid_ver"]), gv)
    if h["chroma_beats"].shape != (12, nb):
        return "harmony chroma_beats shape %s != (12, %d)" % (h["chroma_beats"].shape, nb)
    if int(cv.get("pulse_ok", 0)) != 1 or int(cv.get("grid_ver", gv)) != gv:
        return "stale curves.npz (pulse_ok %s, grid ver %s)" % (int(cv.get("pulse_ok", 0)), int(cv.get("grid_ver", -1)))
    if int(s.get("n_beats", nb)) != nb or int(s.get("grid_ver", gv)) != gv:
        return "stale structure.npz (n_beats %s / grid ver %s vs %d / %d)" % (
            int(s.get("n_beats", -1)), int(s.get("grid_ver", -1)), nb, gv)
    for k, lay in (("harmony_ver", "harmony"), ("curves_ver", "curves")):
        if k in s and int(s[k]) != int(L[lay]["ver"]):
            return "stale structure.npz (%s %d != %d)" % (k, int(s[k]), int(L[lay]["ver"]))
    return L, prov


# ------------------------------------------------------------------------------------------------ build

def build(i, compute_missing=False, out_dir=OUT_DIR):
    """-> (arrays dict, meta dict, stem) or a str = why the song is skipped."""
    late = C.late_s(i)
    if late is None:
        return "missing raw: offset.json"
    src = src_of(i)
    if not src:
        return "no source path for id"
    r = load_layers(i, compute_missing)
    if isinstance(r, str):
        return r
    L, prov = r
    g, cv, h, st = L["grid"], L["curves"], L["harmony"], L["structure"]
    mos = C.mix_logits_on_stem_time(i)
    v1 = v1_index().get(i)
    v1meta = None
    if v1 and os.path.exists(v1[1][:-4] + ".json"):
        try:
            v1meta = json.load(open(v1[1][:-4] + ".json", encoding="utf-8"))
        except (OSError, ValueError):
            v1meta = None

    A = {}
    # ---- frame count: curves.npz is the authority (n = int(duration*60), checked == v1 by curves.py)
    F = len(cv["curve_loudness_lufs"])
    if v1meta and v1meta.get("duration_s"):
        dur, dur_src = float(v1meta["duration_s"]), "v1 meta (decoded samples / 44100)"
    else:
        dur, dur_src = (F + 0.5) / FPS, "curves frame count (n = int(duration*60)) + half a frame"
    if int(dur * FPS) != F:
        dur, dur_src = (F + 0.5) / FPS, "curves frame count (v1 duration disagreed: %.3f s)" % dur

    # ---- v1 keys: grid
    beats = np.asarray(g["beats"], np.float64)
    down = np.asarray(g["downbeats"], np.float64)
    nb = len(beats)
    A["beats"] = beats
    A["downbeats"] = down
    A["beats_raw"] = beats.copy()                      # v2 has no regularisation step: raw == final
    bar_idx = np.asarray(g["bar_idx"], np.int32)
    bar_len = np.asarray(g["bar_len"], np.int16)
    complete = np.asarray(g.get("bar_complete", np.ones(len(bar_idx), bool)), bool)
    meter = json.loads(str(g["meter_json"]))
    bpb, mconf = int(meter.get("bpb_mode", 4)), float(meter.get("meter_conf", 0.0))
    lock = (bar_len == bpb) & complete
    A["bar_db_idx"] = bar_idx                          # recompute_rhythm dtype: int32
    A["bar_lock"] = lock.astype(np.uint8)              # recompute_rhythm dtype: uint8
    # ---- v1 keys: curves (60 Hz, frame k = k/60 s original time)
    for k in CURVES:
        A["curve_" + k] = fit(np.asarray(cv["curve_" + k], np.float32), F)
    for k in REL:
        A["rel_" + k] = fit(np.asarray(cv["rel_" + k], np.float16), F)
    # ---- v1 keys: hits (ADTOF, stem time -> original time)
    with np.load(C.p(i, "drum_hits.npz")) as z:
        dh = {d: np.asarray(z[d], np.float32).reshape(-1, 3) for d in DRUMS if d in z.files}
        dh_meta = {k: _scalar(z[k]) for k in z.files if k not in DRUMS and z[k].ndim == 0}
    dropped = {}
    for d in DRUMS:
        a = dh.get(d, np.zeros((0, 3), np.float32)).astype(np.float64)
        a[:, 0] -= late
        keep = a[:, 0] >= 0.0
        dropped[d] = int((~keep).sum())
        a = a[keep]
        a = a[np.argsort(a[:, 0], kind="stable")]
        A["drum_" + d] = a.astype(np.float32)           # (k, 3): t (orig s), activation, peak dBFS @ -18 LUFS
    for v1name, d in V1_HITS.items():
        A["hits_" + v1name] = A["drum_" + d][:, 0].astype(np.float32).copy()
    # ---- v1 keys: harmony
    A["chroma_beats"] = np.asarray(h["chroma_beats"], np.float16)
    # ---- v1 keys: novelty per beat (structure gives it per bar = at each downbeat; other beats 0)
    nov = np.zeros(nb, np.float16)
    nbar = np.asarray(st.get("novelty_bars", np.zeros(0)), np.float32)
    m = min(len(nbar), len(bar_idx))
    ok = bar_idx[:m] < nb
    nov[bar_idx[:m][ok]] = nbar[:m][ok]
    A["novelty_beats"] = nov
    # ---- v1 keys: bands_u8 (120, F) at 60 Hz -- now the live-chain bands (rows60 transposed)
    with np.load(C.p(i, "bands_mix.npz")) as z:
        rows60 = z["rows60"]
        b_rate, b_out = float(z["rate"]), float(z["out_hz"])
    # stored coded (pack v2): bands_d8 = pack_codec.encode_d8(bands_u8); readers see bands_u8 (pack_codec / SongPack)
    A["bands_d8"] = pack_codec.encode_d8(np.ascontiguousarray(fit(rows60, F).T.astype(np.uint8)))

    # ---- new: loudness of the mix at 3 scales (original time already)
    with np.load(C.p(i, "loud.npz")) as z:
        n200 = len(z["200_t"])
        for sc in ("momentary", "shortterm", "punch_db"):
            A["loud60_" + sc] = fit(np.asarray(z["60_" + sc], np.float32), F)
            A["loud200_" + sc] = np.asarray(z["200_" + sc], np.float32)
    # ---- new: loudness per stem (stem time -> original), 60 Hz (+ 200 Hz if STEM_LOUD_200), float16 dB
    with np.load(C.p(i, "loud_stems.npz")) as z:
        for s in STEMS6:
            for sc in ("momentary", "shortterm", "punch_db"):
                A["stemloud60_%s_%s" % (s, sc)] = shift_series(z["%s_60_%s" % (s, sc)], 60.0, late, F).astype(np.float16)
                if STEM_LOUD_200:
                    A["stemloud200_%s_%s" % (s, sc)] = shift_series(z["%s_200_%s" % (s, sc)], 200.0, late,
                                                                    n200).astype(np.float16)
    # ---- new: notes per pitched stem (pitch midi, t_on, t_off, strength), stem time -> original
    with np.load(C.p(i, "notes.npz")) as z:
        for s in PITCHED:
            a = np.asarray(z[s], np.float64).reshape(-1, 4) if s in z.files else np.zeros((0, 4))
            a[:, 1:3] -= late
            keep = a[:, 1] >= 0.0
            dropped["notes_" + s] = int((~keep).sum())
            A["notes_" + s] = a[keep].astype(np.float32)
    # ---- new: beat activations (logits, 50 fps) on the original timeline -- grid.py's own shift
    G = _mod("grid")
    with np.load(C.p(i, "beat_act.npz")) as z:
        act_fps = int(z["fps"])
        mb, md, mdb, db_, dd, ddb = G.curves_orig({k: z[k] for k in z.files}, late, mos)
    for k, v in (("mix_b", mb), ("mix_d", md), ("mix_db", mdb), ("dr_b", db_), ("dr_d", dd), ("dr_db", ddb)):
        A["act_" + k] = np.asarray(v, np.float16)

    # ---- new: every array of the l4 layers, prefixed (scalars / strings -> provenance)
    used = {"grid": {"beats", "downbeats", "bar_idx", "bar_len", "meter_json", "bar_complete"},
            "curves": {"curve_" + k for k in CURVES} | {"rel_" + k for k in REL},
            "harmony": {"beats", "chroma_beats"},
            "structure": {"sections_json", "events_json", "novelty_bars"}}
    pre = {"grid": "grid_", "curves": "curves_", "harmony": "harm_", "structure": "struct_"}
    A["grid_bar_len"] = bar_len
    A["grid_bar_complete"] = complete.astype(np.uint8)
    A["struct_novelty_bars"] = nbar.astype(np.float32)
    for name in LAYERS:
        d = L[name]
        prov[name]["scalars"] = {}
        for k, v in d.items():
            if k in used[name] or k == "ver":
                continue
            v = np.asarray(v)
            if v.ndim == 0 or v.dtype.kind in "US":
                prov[name]["scalars"][k] = _scalar(v) if v.ndim == 0 else [str(x) for x in v.ravel()]
            else:
                A[pre[name] + k] = v

    # ---- meta (v1 fields first, same names / types)
    sections = json.loads(str(st["sections_json"]))
    events = json.loads(str(st["events_json"]))
    PC = [str(x) for x in h.get("pc_names", np.array(["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]))]
    QU = [str(x) for x in h.get("chord_quals", np.array(["maj", "min"]))]
    chords = []
    seg_t = np.asarray(h.get("chord_seg_t", np.zeros((0, 2))), np.float64).reshape(-1, 2)
    for (a, b), r_, q_ in zip(seg_t, np.asarray(h.get("chord_seg_root", [])), np.asarray(h.get("chord_seg_qual", []))):
        chords.append([round(float(a), 4), round(float(b), 4), "N" if int(r_) < 0 else "%s:%s" % (PC[int(r_)], QU[int(q_)])])
    if v1meta and v1meta.get("loudness_integrated_lufs") is not None:
        lufs, lufs_src = float(v1meta["loudness_integrated_lufs"]), "v1 meta (pyloudnorm on the decoded file)"
    else:
        lufs, lufs_src = float(dh_meta.get("lufs", float("nan"))), "drum_hits.npz lufs (%s)" % dh_meta.get("lufs_from", "?")
    med = float(np.median(np.diff(beats))) if nb > 1 else 0.5
    meta = {
        "version": ANALYSIS_VERSION, "stage": 2, "source": src, "duration_s": dur, "fps": FPS,
        "bpm": 60.0 / max(med, 1e-6), "beats_per_bar": bpb,
        "sections": sections, "events": events,
        "key": str(h["key_label"]) if "key_label" in h else None, "chords": chords,
        "loudness_integrated_lufs": lufs, "timing": {},
        # recompute_rhythm (meter_version 3) fields, v2 meaning
        "meter_conf": round(mconf, 4), "meter_version": METER_VERSION, "bar_lock_frac": round(float(lock.mean()) if len(lock) else 0.0, 4),
        # new
        "song_id": i, "pack_ver": VER, "meter": meter,
        "rates": {"frames_60": FPS, "bands200": b_rate, "bands_out": b_out, "loud200": 200.0, "act_fps": act_fps},
    }
    provenance = {
        "pack_ver": VER, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "song_id": i, "source": src,
        "derived_dir": C.DERIVED, "test_overlay": os.path.realpath(C.DERIVED) != os.path.realpath(C.D.DERIVED),
        "late_s": late, "stems_late_samples": json.load(open(C.p(i, "offset.json"))).get("stems_late_samples"),
        "mix_logits_on_stem_time": bool(mos), "duration_from": dur_src, "loudness_integrated_from": lufs_src,
        "v1_file": v1[1] if v1 else None, "layers": prov,
        "raw": {f: {"mtime": os.path.getmtime(C.p(i, f))} for f in RAW},
        "drum_hits": dh_meta, "dropped_before_zero": dropped,
        "coding": {"bands_d8": "pack_codec time-delta of bands_u8 along frames (int8 mod 256); read as bands_u8"},
        "timelines": {
            "original (no shift)": ["beats", "downbeats", "grid_*", "curve_*", "rel_*", "curves_*", "chroma_beats",
                                    "harm_*", "struct_*", "sections", "events", "chords", "bands_u8 (stored as bands_d8)",
                                    "loud60_*", "loud200_*"] + (["act_mix_*"] if not mos else []),
            "stem, shifted by -late_s here": ["drum_*", "hits_*", "notes_*", "stemloud60_*", "act_dr_*"]
                                             + (["act_mix_*"] if mos else []),
        },
    }
    A["meta_json"] = jbytes(meta)
    A["provenance_json"] = jbytes(provenance)
    return A, meta, out_stem(i, src, out_dir)


# ------------------------------------------------------------------------------------------------ checks (Part 3 too)

def check(A, meta):
    """the v1 reader contract (READERS.md section 3) -> list of problems (empty = ok)."""
    bad = []
    b = A["beats"]
    F = int(meta["duration_s"] * meta["fps"])
    if A["beats"].dtype != np.float64 or len(b) < 8 or np.any(np.diff(b) <= 0):
        bad.append("beats: f64, >= 8, strictly increasing")
    if len(A["downbeats"]) and not np.all(np.isin(A["downbeats"], b)):
        bad.append("downbeats not a subset of beats")
    if len(A["bar_db_idx"]) != len(A["downbeats"]) or (len(A["bar_db_idx"]) and A["bar_db_idx"].max() >= len(b)):
        bad.append("bar_db_idx")
    for k in [k for k in A if k.startswith(("curve_", "rel_"))]:
        if len(A[k]) != F:
            bad.append("%s len %d != %d" % (k, len(A[k]), F))
        if k.startswith("rel_") and (not np.all(np.isfinite(A[k])) or A[k].min() < 0 or A[k].max() > 1):
            bad.append(k + " outside 0..1 / NaN")
    if A["bands_d8"].shape != (120, F) or A["bands_d8"].dtype != np.int8:
        bad.append("bands_u8 shape")
    if A["chroma_beats"].shape != (12, len(b)) or A["novelty_beats"].shape != (len(b),):
        bad.append("per-beat arrays not aligned to beats")
    secs = meta["sections"]
    if not secs or abs(secs[0]["start_s"]) > 1e-6 or any(s2["start_s"] < s1["start_s"] for s1, s2 in zip(secs, secs[1:])):
        bad.append("sections: first at 0, sorted")
    for s in secs:
        if any(k not in s for k in ("start_s", "end_s", "start_beat", "end_beat", "score", "repeat_id")) or \
                any(not (0.0 <= float(s["score"].get(a, -1)) <= 1.0) for a in AXES) or not (0 <= s["start_beat"] <= len(b)):
            bad.append("section fields / scores"); break
    for e in meta["events"]:
        if "type" not in e or "t" not in e or (e["type"] in ("build", "silence") and "until" not in e):
            bad.append("event fields"); break
    for k, v in A.items():
        if v.dtype == object:
            bad.append(k + " is an object array")
    return bad


# ------------------------------------------------------------------------------------------------ write / CLI

def current(i, out_dir=OUT_DIR):
    """packed with this VER and newer than every input file."""
    st = out_stem(i, src_of(i) or "", out_dir) if src_of(i) else None
    if not st:
        return False
    f = os.path.join(out_dir, st + ".npz")
    if not os.path.exists(f):
        return False
    try:
        with np.load(f) as z:
            pv = json.loads(bytes(z["provenance_json"]))
    except Exception:
        return False
    if pv.get("pack_ver") != VER or pv.get("song_id") != i:
        return False
    t = os.path.getmtime(f)
    files = [C.p(i, n + ".npz") for n in LAYERS] + [C.p(i, n) for n in RAW]
    return all(os.path.exists(x) and os.path.getmtime(x) <= t for x in files) and \
        all(v.get("how") == "file" for v in pv.get("layers", {}).values())


def write(A, meta, stem, out_dir=OUT_DIR):
    assert os.path.realpath(out_dir) != os.path.realpath(V1_DIR), "never write the v1 dir"
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, stem + ".npz")
    tmp = npz + ".tmp.npz"
    np.savez_compressed(tmp, **A)
    os.replace(tmp, npz)
    js = os.path.join(out_dir, stem + ".json")
    with open(js + ".tmp", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in meta.items() if k != "chords"}, f, indent=1, ensure_ascii=False)
    os.replace(js + ".tmp", js)
    return npz


def one(i, force=False, compute_missing=False, out_dir=OUT_DIR):
    if not force and current(i, out_dir):
        return i, "current", 0
    try:
        r = build(i, compute_missing, out_dir)
    except Exception as e:
        return i, "error: %s: %s" % (type(e).__name__, str(e)[:120]), 0
    if isinstance(r, str):
        return i, r, 0
    A, meta, stem = r
    bad = check(A, meta)
    if bad:
        return i, "contract: " + "; ".join(bad), 0
    path = write(A, meta, stem, out_dir)
    side(i, stem, A["bands_d8"].shape[1], out_dir)
    return i, "ok", os.path.getsize(path)


def side(i, stem, F, out_dir=OUT_DIR):
    """the stem band side file (stem_side.py) next to a pack written to the live dir; skipped without stem bands."""
    if os.path.realpath(out_dir) != os.path.realpath(OUT_DIR):
        return "test out dir: no side file"
    late = C.late_s(i)
    S = stem_side.build(i, F, late if late is not None else 0.0)
    if isinstance(S, str):
        return S
    stem_side.write(S, stem)
    return "ok"


def main(argv=None):
    import argparse, collections
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--ids", dest="idfile"); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true"); ap.add_argument("--compute-missing", action="store_true")
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args(argv)
    ids = C.all_ids() if a.all else ([l.split()[0] for l in open(a.idfile) if l.strip()] if a.idfile else a.ids)
    why, sizes, t0 = collections.Counter(), [], time.time()
    job = lambda i: one(i, a.force, a.compute_missing, a.out)     # noqa: E731
    if a.workers > 1:
        import multiprocessing as mp
        with mp.Pool(min(a.workers, 2) if not a.all else a.workers) as pool:
            res = pool.imap_unordered(_job_star, [(i, a.force, a.compute_missing, a.out) for i in ids], chunksize=2)
            for i, r, sz in res:
                _tally(why, sizes, i, r, sz)
    else:
        for i in ids:
            _tally(why, sizes, *job(i))
    print("pack: %d ids, %.0f s -> %s; written %d files, %.1f MB (mean %.2f MB)" % (
        len(ids), time.time() - t0, dict(_group(why)), len(sizes), sum(sizes) / 1e6,
        (sum(sizes) / len(sizes) / 1e6) if sizes else 0), flush=True)


def _job_star(args):
    return one(*args)


def _tally(why, sizes, i, r, sz):
    why[r] += 1
    if r == "ok":
        sizes.append(sz)
    elif r != "current" and not r.startswith(("missing", "stale")):
        print(i, r, flush=True)


def _group(why):
    """skip reasons with the song-specific numbers folded (one line per kind)."""
    import collections, re
    g = collections.Counter()
    for r, n in why.items():
        g[re.sub(r"\(.*\)", "(..)", r)] += n
    return g


if __name__ == "__main__":
    main()
