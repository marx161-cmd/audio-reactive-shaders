"""song_inputs.py -- the desktop song layer core (SONG_INPUT_SPEC.md, package D, step D1). No GL in here.

What a shader receives when it declares `song_*` names: the v2 pack reader (features_v2/<stem>.npz), the 19 lists of
`song_table`, the whole-song textures as CPU arrays (`song_curves`, `song_spectrum`, the lazy 200/s ones), the cursors
and every "now" value of A.1, the live-mode values + live table (no pack), the song clock rules (song_jumps, pause,
song change, cache <-> live) and the B.2 validator. Everything is driven by `song_input/song_input_names.json` (THE
source of truth: names, types, absent values, table layouts, constants, messages); nothing is retyped here.

This is an INDEPENDENT implementation of the names-file rules (vectorised numpy where it pays); the reference
`song_input/gen_vectors.py` is never imported -- `test_song_inputs.py` checks this module against the vectors it wrote.

GL side (textures, uniform push, binding): `song_runtime.py`.
"""

import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import sys
import zipfile
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack_codec                                   # noqa: E402  (pack v2: compact bands, X_d8 read as X_u8)

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES_PATH = os.path.join(HERE, "song_input", "song_input_names.json")
FEATURES_V2_DIR = os.path.expanduser("~/.local/share/shader-backdrop/features_v2")
DB_PATH = os.path.expanduser("~/.local/share/shader-backdrop/tracks.db")


class SongInputError(Exception):
    """A shader's song_ declarations break a B.2 rule. str() = the messages, one per line."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("\n".join(self.errors))


# =====================================================================================================================
# The names file
class Names:
    def __init__(self, path=NAMES_PATH):
        raw = open(path, "rb").read()
        self.path = path
        self.file_sha256 = hashlib.sha256(raw).hexdigest()
        d = json.loads(raw.decode("utf-8"))
        self.d = d
        self.version = d["version"]
        self.K = d["constants"]
        self.uniforms = d["uniforms"]
        self.U = {u["name"]: u for u in self.uniforms}
        self.uniform_names = [u["name"] for u in self.uniforms]
        self.textures = d["textures"]
        self.T = {t["name"]: t for t in self.textures}
        self.texture_names = [t["name"] for t in self.textures]
        self.tables = d["tables"]
        self.tpi = [t["texels"] for t in self.tables]
        self.ipr = [t["items_per_row"] for t in self.tables]
        self.defines = d["defines"]
        self.curves = d["curves"]
        self.curves200 = d["curves200"]
        self.stems = d["stems_order"]
        self.note_instr = d["note_tables_order"]
        self.key_names = d["key_names"]
        self.key_quality = d["key_quality"]
        self.why_codes = d["why_codes"]
        self.aliases = d["aliases"]
        self.val = d["validation"]
        self.msg = self.val["messages"]
        # drum tables 0..4 in names-file order: subject word + pack key
        self.drums = [(t["name"], t["pack_key"]) for t in self.tables[:5]]
        self.TA = float(self.K["absent_T"])
        self.MA = float(self.K["absent_M"])
        self.CA = float(self.K["absent_C"])
        lines = [f"uniform {u['name']} {u['type']} {u['array']}\n" for u in self.uniforms]
        lines += [f"texture {t['name']}\n" for t in self.textures]
        lines += [f"define {k} {v}\n" for k, v in self.defines.items()]
        self.names_sha256 = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
        if self.names_sha256 != d["names_sha256"]:
            raise ValueError(f"song input: names file {path}: names_sha256 {self.names_sha256[:16]} != stored "
                             f"{d['names_sha256'][:16]} (edited by hand?)")
        self.sha16 = self.names_sha256[:16]
        # validator regexes, taken from the names file ("<declaration>  then names = comma split, each <name>")
        decl, _, each = self.val["declaration_regex"].partition("  then names = comma split, each ")
        assert each, "names file: declaration_regex format changed"
        self.decl_re = re.compile(decl)
        self.decl_name_re = re.compile(each)

    def log_line(self):
        return f"SongInput names v{self.version} {self.sha16}"

    def absent(self, name):
        """The absent value of a uniform (list for arrays); flags/counters -> 0."""
        u = self.U[name]
        a = u["absent"] if u["absent"] is not None else 0.0
        return [float(a)] * u["array"] if u["array"] else float(a)


_NAMES = None


def names():
    global _NAMES
    if _NAMES is None:
        _NAMES = Names()
    return _NAMES


# =====================================================================================================================
# B.2 validator (source text; the desktop GL ignores precision, so this is the only place the highp rule can be held)
def strip_comments(src):
    """/*...*/ and //... -> one space each; the newlines inside a block comment are kept (line numbers survive)."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(" " + "\n" * src.count("\n", i, j))
            i = j
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" ")
            i = j
        else:
            k = i
            while k < n and src[k] != "/":
                k += 1
            if k == i:
                k += 1
            out.append(src[i:k])
            i = k
    return "".join(out)


def levenshtein(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            cur = min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
            prev, row[j] = row[j], cur
    return row[-1]


def did_you_mean(name, candidates):
    best, bd = None, None
    for c in candidates:            # ties -> first in names-file order
        d = levenshtein(name, c)
        if bd is None or d < bd:
            best, bd = c, d
    return best


_PREC_HIGHP_RE = re.compile(r"\bprecision\s+highp\s+float\s*;")
_DEFINE_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+(SONG_\w+)[ \t]*(.*?)[ \t]*$", re.M)


def validate_unit(src, nm=None):
    """B.2 on ONE compilation unit. -> list of error messages (names-file wording), [] = fine."""
    nm = nm or names()
    if "song_" not in src and "SONG_" not in src:
        return []
    s = strip_comments(src)
    errs, seen = [], set()
    cand = nm.uniform_names + nm.texture_names
    for m in re.finditer(r"\bsong_\w+", s):
        x = m.group(0)
        if x in seen:
            continue
        seen.add(x)
        if x not in nm.U and x not in nm.T:
            errs.append(nm.msg["unknown"].format(name=x, suggestion=did_you_mean(x, cand)))
    for m in re.finditer(r"\bSONG_\w+", s):
        x = m.group(0)
        if x in seen:
            continue
        seen.add(x)
        if x not in nm.defines:
            errs.append(nm.msg["unknown"].format(name=x, suggestion=did_you_mean(x, list(nm.defines))))
    for m in _DEFINE_RE.finditer(s):
        x, val = m.group(1), m.group(2)
        if x not in nm.defines:
            continue
        try:
            ok = int(val) == nm.defines[x]
        except ValueError:
            ok = False
        if not ok:
            errs.append(nm.msg["stale_define"].format(name=x, expected=nm.defines[x], found=val))
    for m in nm.decl_re.finditer(s):
        prec, typ, rest = m.group(1), m.group(2), m.group(3)
        for part in rest.split(","):
            dm = nm.decl_name_re.match(part)
            if not dm or not dm.group(1).startswith("song_"):
                continue
            x, arr = dm.group(1), dm.group(2)
            found = typ + (f"[{arr}]" if arr else "")
            if x in nm.T:
                if found != "sampler2D":
                    errs.append(nm.msg["type"].format(name=x, expected="sampler2D", found=found))
                elif prec != "highp":
                    errs.append(nm.msg["precision_sampler"].format(name=x))
            elif x in nm.U:
                u = nm.U[x]
                want = u["type"] + (f"[{u['array']}]" if u["array"] else "")
                if found != want:
                    errs.append(nm.msg["type"].format(name=x, expected=want, found=found))
                elif u["highp_required"] and prec != "highp" and not _PREC_HIGHP_RE.search(s, 0, m.start()):
                    errs.append(nm.msg["precision_float"].format(name=x))
    return errs


def validate(units, nm=None):
    """Every compilation unit of a shader (single-pass file; or common + each pass; or compute common + kernel).
    -> the de-duplicated error list in order."""
    out = []
    for src in units:
        for e in validate_unit(src, nm):
            if e not in out:
                out.append(e)
    return out


def check(units, nm=None):
    errs = validate(units, nm)
    if errs:
        raise SongInputError(errs)


def declared_song_names(src_units, nm=None):
    """song_ names that appear (comment-stripped) anywhere in the sources -- cheap 'does this shader use the layer'."""
    nm = nm or names()
    out = set()
    for src in src_units:
        if "song_" in src:
            out.update(x for x in re.findall(r"\bsong_\w+", strip_comments(src)) if x in nm.U or x in nm.T)
    return out


# =====================================================================================================================
# small numeric helpers (float64 throughout; the names-file "precision" rule)
def level(L):
    return min(max((L + 40.0) / 40.0, 0.0), 1.0)


def f16_of(x):
    """float64 -> float32 -> float16 (round to nearest even at each step)."""
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float16)


def seq_sum(a):
    """Plain float64 sum in index order (the names-file 'plain float64 sum')."""
    a = np.asarray(a, np.float64)
    return float(np.cumsum(a)[-1]) if a.size else 0.0


# =====================================================================================================================
# Per-instrument bands (names VERSION 2, 2026-12-03): the stem band side file next to the pack, summarised once at load.
STEM_BANDS_DIR = os.path.expanduser("~/.local/share/shader-backdrop/stem_bands_v2")
SB_STEMS = ("drums", "bass", "guitar", "piano", "vocals", "other")
SB_SUFFIXES = ("_chroma", "_present", "_attack", "_height", "_phrase_in", "_phrase_since", "_phrase_strength",
               "_phrase_next_strength")
SB_GATE_BELOW_P98_DB, SB_GATE_FLOOR_DB, SB_PRESENT_SPAN_DB = 35.0, -55.0, 25.0
SB_ATTACK_LAG = 3                  # frames @ 60/s = 50 ms
SB_PHRASE_ON, SB_PHRASE_QUIET_S, SB_PHRASE_GAP_S, SB_PHRASE_MIN_S, SB_PHRASE_STRENGTH_S = 0.25, 0.4, 0.35, 0.15, 1.0


def _runs(mask):
    """[(start, end)) index runs of True."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _smooth(x, n, axis=-1):
    """centred moving mean over n frames (edges: shrinking window)."""
    if n <= 1:
        return x
    k = np.ones(n) / n
    num = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), axis, x)
    den = np.convolve(np.ones(x.shape[axis]), k, mode="same")
    shape = [1] * x.ndim
    shape[axis] = -1
    return num / den.reshape(shape)


def stem_band_summary(side_path, rate=60.0):
    """side file (pack_codec, <stem>_bands_d8 (120, F) u8 0..255 = -60..0 dB, original timeline) -> {stem: dict} with
    per-frame present / attack / height (F,), chroma (12, F) for pitched stems, and phrases (n, 2) [start_s, strength]."""
    out = {}
    with pack_codec.open_pack(side_path) as z:
        for s in SB_STEMS:
            k = s + "_bands_u8"
            if k not in z:
                continue
            u = z[k]
            db = u.astype(np.float32) * (60.0 / 255.0) - 60.0
            p = np.where(u > 2, np.power(10.0, db / 10.0), 0.0)          # linear power, the coded floor -> 0
            tot = p.sum(axis=0)
            body = 10.0 * np.log10(tot + 1e-9)
            p98 = float(np.percentile(body, 98)) if len(body) else -60.0
            gate = max(p98 - SB_GATE_BELOW_P98_DB, SB_GATE_FLOOR_DB)
            present = np.clip((body - gate) / SB_PRESENT_SPAN_DB, 0.0, 1.0)
            # attack: mean positive dB rise over 50 ms, / the song's p99 for this stem, gated by presence
            rise = np.zeros(db.shape[1], np.float32)
            L = SB_ATTACK_LAG
            if db.shape[1] > L:
                rise[L:] = np.maximum(db[:, L:] - db[:, :-L], 0.0).mean(axis=0)
            on = present > 0.05
            ref = float(np.percentile(rise[on], 99)) if on.sum() > 30 else 1.0
            attack = np.clip(rise / max(ref, 1e-3), 0.0, 1.0) * np.minimum(present * 4.0, 1.0)
            # height: power-weighted mean band, ~150 ms smoothed, held while silent
            cent = (p * np.arange(120, dtype=np.float64)[:, None]).sum(axis=0) / np.maximum(tot, 1e-12) / 119.0
            have = present > 0.05
            if have.any():
                idx = np.where(have, np.arange(len(cent)), -1)
                idx = np.maximum.accumulate(idx)
                first = int(np.argmax(have))
                idx[idx < 0] = first
                cent = cent[idx]
            else:
                cent = np.zeros_like(cent)
            height = _smooth(cent, 9)
            d = {"present": present.astype(np.float64), "attack": attack.astype(np.float64),
                 "height": height.astype(np.float64)}
            if s != "drums":
                pc = (np.arange(120) + 9) % 12                          # band 0 = A0 (27.5 Hz) -> pitch class 9
                E = np.zeros((12, p.shape[1]))
                for c in range(12):
                    E[c] = p[pc == c].sum(axis=0)
                E = _smooth(E, 3, axis=1)
                d["chroma"] = E / np.maximum(E.max(axis=0, keepdims=True), 1e-12) * present[None, :]
            # phrases: presence above SB_PHRASE_ON, short gaps closed, blips dropped, start after >= quiet_s
            m = present > SB_PHRASE_ON
            for a, b in _runs(~m):
                if 0 < a and b < len(m) and (b - a) / rate < SB_PHRASE_GAP_S:
                    m[a:b] = True
            for a, b in _runs(m):
                if (b - a) / rate < SB_PHRASE_MIN_S:
                    m[a:b] = False
            ph, last_end = [], None
            for a, b in _runs(m):
                if last_end is None or (a - last_end) / rate >= SB_PHRASE_QUIET_S:
                    n = max(1, min(b - a, int(SB_PHRASE_STRENGTH_S * rate)))
                    ph.append((a / rate, float(present[a:a + n].mean())))
                last_end = b
            d["phrases"] = np.array(ph, np.float64).reshape(-1, 2)
            out[s] = d
    return out


def interp_frames(a, rate, t, dur):
    """names-file 'interp'. None = absent."""
    n = len(a)
    if t < 0 or t > dur or n == 0:
        return None
    x = t * rate
    if x >= n - 1:
        return float(a[n - 1])
    k = int(math.floor(x))
    a0 = float(a[k])
    return a0 + (x - k) * (float(a[k + 1]) - a0)


def resample_50_to_60(src, F):
    """names-file 'resample50to60', vectorised with the same arithmetic per frame."""
    src = np.asarray(src, np.float64)
    n = len(src)
    out = np.empty(F)
    if n == 0:
        out[:] = 0.0
        return out
    x = np.arange(F, dtype=np.float64) * 50.0 / 60.0
    tail = x >= n - 1
    out[tail] = src[n - 1]
    xi = x[~tail]
    i = np.floor(xi).astype(np.int64)
    out[~tail] = src[i] + (xi - i) * (src[i + 1] - src[i])
    return out


def decimate(ch, base, cap):
    """(channels, frames) float64 -> (data, rate, frames'); mean of m frames, summed in order (names-file rule)."""
    frames = ch.shape[1]
    if frames <= cap:
        return ch, float(base), frames
    m = int(math.ceil(frames / cap))
    n = int(math.ceil(frames / m))
    full = frames // m
    acc = ch[:, 0:full * m:m].copy()
    for j in range(1, m):
        acc += ch[:, j:full * m:m]
    out = np.empty((ch.shape[0], n))
    out[:, :full] = acc / m
    if full < n:
        rest = ch[:, full * m:]
        r = rest[:, 0].copy()
        for j in range(1, rest.shape[1]):
            r += rest[:, j]
        out[:, full] = r / rest.shape[1]
    return out, base / m, n


def decimate_u8(bands, base, cap):
    """(120, frames) u8 -> ((frames', 120) u8, rate, frames')."""
    frames = bands.shape[1]
    if frames <= cap:
        return np.ascontiguousarray(bands.T), float(base), frames
    m = int(math.ceil(frames / cap))
    n = int(math.ceil(frames / m))
    out = np.zeros((n, bands.shape[0]), np.uint8)
    for j in range(n):
        seg = bands[:, j * m:min((j + 1) * m, frames)].astype(np.float64)
        out[j] = np.floor(seg.mean(axis=1) + 0.5).astype(np.uint8)
    return out, base / m, n


def _npz_shape(path, key):
    """Shape of one array of an .npz from its .npy header, without inflating the data (pack v2: X_d8 answers X_u8)."""
    return pack_codec.npz_shape(path, key)


# =====================================================================================================================
# The pack
NEED_ALL = frozenset(("curves", "spectrum", "bands", "curves200", "spectrum200", "stembands"))


# 2026-11-28 note cleanup (owner: "let's do that"). basic-pitch on the stems (a) chops one held note into pieces with
# short gaps -> fake note starts (median song: guitar 39 %, bass 34 %, vocals 25 % of starts) = the worms' twitch, and
# (b) transcribes bleed on stems that are practically silent (phantom piano at about -83 LUFS on a voice+guitar song,
# real notes sit at -25..-12). Measured: analysis/song_scope (session 2026-11-28). The SAME rule must run on the phone
# (ShaderEditor SongModel.java) so both sides see the same notes.
NOTE_GATE_LUFS = -40.0      # drop a note whose stem never gets louder than this while it sounds
NOTE_JOIN_GAP_S = 0.15      # join a same-pitch follower that starts within this gap ...
NOTE_JOIN_DIP_DB = 3.0      # ... only if the stem's FAST loudness (punch_db, not the 400 ms momentary) dips less than this
                            # in the gap; measured: ~40-55 % of same-pitch gaps dip < 3 dB (chops), 13-39 % > 6 dB (re-attacks)


def clean_notes(a, loud60, fast60):
    """a: (k, 4) notes (pitch, t_on, t_off, strength), sorted by t_on. loud60: the stem's momentary LUFS, 60/s (gate);
    fast60: its punch_db, 60/s (the re-attack test).
    Returns the cleaned (k', 4) array, sorted by t_on."""
    if len(a) == 0:
        return a
    L = np.asarray(loud60, np.float64)
    L = np.where(np.isfinite(L), L, -200.0)
    Fa = np.asarray(fast60, np.float64)
    Fa = np.where(np.isfinite(Fa), Fa, -200.0)
    n = min(len(L), len(Fa))

    def fpeak(t0, t1):
        i0 = min(max(int(t0 * 60.0), 0), n - 1)
        i1 = min(max(int(t1 * 60.0) + 1, i0 + 1), n)
        return float(Fa[i0:i1].max())

    def peak(t0, t1):
        i0 = min(max(int(t0 * 60.0), 0), n - 1)
        i1 = min(max(int(t1 * 60.0) + 1, i0 + 1), n)
        return float(L[i0:i1].max())

    keep = np.array([peak(r[1], r[2]) >= NOTE_GATE_LUFS for r in a]) if n else np.ones(len(a), bool)
    a = a[keep]
    out = []
    for p in np.unique(a[:, 0]):                                  # join per pitch, in time order
        q = a[a[:, 0] == p]
        q = q[np.argsort(q[:, 1], kind="stable")]
        cur = q[0].copy()
        for r in q[1:]:
            gap = r[1] - cur[2]
            if -0.05 <= gap < NOTE_JOIN_GAP_S and n:
                g0 = min(max(int(cur[2] * 60.0), 0), n - 1)
                g1 = min(max(int(r[1] * 60.0) + 1, g0 + 1), n)
                level = max(fpeak(cur[1], cur[2]), fpeak(r[1], r[2]))
                if level - float(Fa[g0:g1].min()) < NOTE_JOIN_DIP_DB:
                    cur[2] = max(cur[2], r[2])
                    cur[3] = max(cur[3], r[3])
                    continue
            out.append(cur)
            cur = r.copy()
        out.append(cur)
    out = np.array(out, np.float64).reshape(-1, 4)
    return out[np.argsort(out[:, 1], kind="stable")]


class Pack:
    """One song's v2 pack: lists, tables, whole-song textures (as CPU arrays) and the now-value evaluator.

    need: which whole-song arrays to inflate -- 'curves' (song_curves incl. act_*), 'spectrum' / 'bands' (bands_u8),
    'curves200', 'spectrum200'. The table and every now-value are always built."""

    def __init__(self, path, nm=None, need=NEED_ALL, read_arrays=()):
        nm = nm or names()
        self.nm = nm
        self.path = path
        self.stem = os.path.basename(path)[:-4] if path.endswith(".npz") else os.path.basename(path)
        self.need = frozenset(need)
        z = pack_codec.open_pack(path)
        self._z = z
        self.files = set(z.files)
        # per-instrument bands (names VERSION 2): only when a shader declares one of them (runtime adds "stembands")
        self.sb = None
        if "stembands" in self.need:
            sp = os.path.join(STEM_BANDS_DIR, self.stem + ".npz")
            if os.path.exists(sp):
                self.sb = stem_band_summary(sp)
        # the `// READ` declarations' raw arrays (analysis/song_read: lazy per declared array, f64 in, kept)
        self.read_arrays = {k: np.asarray(z[k], np.float64) for k in sorted(set(read_arrays)) if k in self.files}
        self.meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
        self.prov = json.loads(bytes(z["provenance_json"]).decode("utf-8"))
        m, K = self.meta, nm.K
        self.dur = float(m["duration_s"])
        self.beats = z["beats"].astype(np.float64)
        self.nb = len(self.beats)
        if self.nb < 2:
            raise ValueError(f"{self.stem}: fewer than 2 beats")
        self.db = z["downbeats"].astype(np.float64)
        self.bidx = z["bar_db_idx"].astype(np.int64)
        self.blen = z["grid_bar_len"].astype(np.int64)
        self.nbar = len(self.db)
        self.usual = int(m["beats_per_bar"])
        self.F = int(z["rel_energy"].shape[0])
        g = self._g = {}
        for k in ("grid_beat_strength", "grid_drum_presence", "harm_chord_fit", "grid_beat_prob", "grid_downbeat_prob",
                  "bar_lock", "grid_bar_complete", "grid_downbeat_strength", "struct_bar_tension",
                  "struct_novelty_bars", "struct_bar_low_db", "loud60_momentary", "loud60_punch_db",
                  "loud60_shortterm"):
            g[k] = z[k].astype(np.float64)
        for ax in ("energy", "weight", "density", "brightness", "pulse", "voice"):
            g["rel_" + ax] = z["rel_" + ax].astype(np.float64)
        for s in nm.stems:
            for sc in ("momentary", "punch_db", "shortterm"):
                g[f"stemloud60_{s}_{sc}"] = z[f"stemloud60_{s}_{sc}"].astype(np.float64)
        self.chroma = z["chroma_beats"].astype(np.float64)
        # meter segments, sections, chords, events
        self.seg = [(float(s[0]), int(s[1]), int(s[2])) for s in m["meter"]["segments"]]
        self.seg_t = np.array([s[0] for s in self.seg], np.float64)
        self.sec = m["sections"]
        self.sec_t = np.array([s["start_s"] for s in self.sec], np.float64)
        rep = [s["repeat_id"] for s in self.sec]
        first_of = {}
        for i, r in enumerate(rep):
            first_of.setdefault(r, i)
        self.sec_first = [first_of[r] for r in rep]
        self.ch_t = z["harm_chord_seg_t"].astype(np.float64).reshape(-1, 2)
        self.ch_root = z["harm_chord_seg_root"].astype(np.int64)
        self.ch_qual = z["harm_chord_seg_qual"].astype(np.int64)
        self.ch_beat = z["harm_chord_seg_beat"].astype(np.int64)
        ev = m["events"]
        self.drops = sorted([e for e in ev if e["type"] in ("drop", "entry")], key=lambda e: e["t"])
        self.builds = sorted([e for e in ev if e["type"] == "build"], key=lambda e: e["t"])
        self.sil = sorted([e for e in ev if e["type"] == "silence"], key=lambda e: e["t"])
        self.drop_t = np.array([e["t"] for e in self.drops], np.float64)
        self.build_t = np.array([e["t"] for e in self.builds], np.float64)
        self.sil_t = np.array([e["t"] for e in self.sil], np.float64)
        self.drum = [z[k].astype(np.float64).reshape(-1, 3) for _, k in nm.drums]       # (t, activation, peak)
        self.notes = [z["notes_" + i].astype(np.float64).reshape(-1, 4) for i in nm.note_instr]   # (pitch,on,off,str)
        self.notes = [clean_notes(a, g[f"stemloud60_{i}_momentary"], g[f"stemloud60_{i}_punch_db"])
                      for a, i in zip(self.notes, nm.note_instr)]
        self.prefmax = [np.maximum.accumulate(n[:, 2]) if len(n) else np.zeros(0) for n in self.notes]
        # per-frame shares (names-file 'share')
        fl = K["lufs_floor_share"]
        L = np.stack([g[f"stemloud60_{s}_momentary"] for s in nm.stems])
        L = np.where(np.isfinite(L) & (L >= fl), L, fl)
        p = 10.0 ** (L / 10.0)
        tot = ((((p[0] + p[1]) + p[2]) + p[3]) + p[4]) + p[5]
        self.share = p / tot
        self.sec_share = [[self._mean_frames(self.share[si], s["start_s"], s["end_s"]) for si in range(6)]
                          for s in self.sec]
        # smoothed tempo per beat interval J (names-file 'smoothed_tempo')
        iv = np.diff(self.beats)
        n = len(iv)
        w = int(K["smoothed_tempo_window_intervals"])
        half = (w - 1) // 2
        self.tempo_iv = np.zeros(n)
        for J in range(n):
            lo, hi = J - half, J + half
            if lo < 0:
                lo, hi = 0, min(w - 1, n - 1)
            if hi > n - 1:
                hi, lo = n - 1, max(0, n - 1 - (w - 1))
            self.tempo_iv[J] = 60.0 / float(np.median(iv[lo:hi + 1]))
        self.time_cols = ([d[:, 0] for d in self.drum] + [x[:, 1] for x in self.notes] +
                          [self.beats, self.db, self.sec_t, self.ch_t[:, 0], self.drop_t, self.build_t, self.sil_t,
                           self.seg_t])
        self.key_root, self.key_qual = self._key()
        self.build_table()
        self.build_textures()
        self._z = None
        z.close()

    # ------------------------------------------------------------------ identity (A.5)
    def identity(self):
        return {"bytes": os.path.getsize(self.path), "created": self.prov.get("created"),
                "song_id": self.prov.get("song_id"), "pack_ver": self.prov.get("pack_ver")}

    # ------------------------------------------------------------------ time maps
    def bi(self, t):
        b, n = self.beats, self.nb
        if t <= b[0]:
            return (t - b[0]) / max(b[1] - b[0], 1e-3)
        i = int(np.searchsorted(b, t, side="right")) - 1
        if i >= n - 1:
            return (n - 1) + (t - b[-1]) / max(b[-1] - b[-2], 1e-3)
        return i + (t - b[i]) / max(b[i + 1] - b[i], 1e-6)

    def bi_vec(self, t):
        b, n = self.beats, self.nb
        t = np.asarray(t, np.float64)
        out = np.empty(t.shape)
        i = np.searchsorted(b, t, side="right") - 1
        first = t <= b[0]
        last = ~first & (i >= n - 1)
        mid = ~(first | last)
        out[first] = (t[first] - b[0]) / max(b[1] - b[0], 1e-3)
        out[last] = (n - 1) + (t[last] - b[-1]) / max(b[-1] - b[-2], 1e-3)
        im = i[mid]
        out[mid] = im + (t[mid] - b[im]) / np.maximum(b[im + 1] - b[im], 1e-6)
        return out

    def beat_len(self, t):
        b, n = self.beats, self.nb
        if t <= b[0]:
            return max(b[1] - b[0], 1e-3)
        i = int(np.searchsorted(b, t, side="right")) - 1
        if i >= n - 1:
            return max(b[-1] - b[-2], 1e-3)
        return max(b[i + 1] - b[i], 1e-6)

    def bt(self, x):
        b, n = self.beats, self.nb
        if x <= 0:
            return b[0] + x * max(b[1] - b[0], 1e-3)
        if x >= n - 1:
            return b[-1] + (x - (n - 1)) * max(b[-1] - b[-2], 1e-3)
        i = int(math.floor(x))
        return b[i] + (x - i) * (b[i + 1] - b[i])

    def _mean_frames(self, curve, s, e):
        k0 = max(int(math.ceil(s * 60.0)), 0)
        k1 = min(int(math.ceil(e * 60.0)), self.F)
        if k1 <= k0:
            return 0.0
        return seq_sum(curve[k0:k1]) / (k1 - k0)

    def _key(self):
        k = self.meta.get("key")
        try:
            nm_, q = k.split()
            return float(self.nm.key_names.index(nm_)), float(self.nm.key_quality[q])
        except Exception:
            return -1.0, -1.0

    # ------------------------------------------------------------------ song_table (A.2.1)
    def build_table(self):
        nm, z, m, p = self.nm, self._z, self.meta, self.prov
        g = self._g
        N = lambda d, k: float(d[k]) if (isinstance(d, dict) and d.get(k) is not None) else -1.0
        items = {}
        for T, h in enumerate(self.drum):
            a = np.zeros((len(h), 4))
            if len(h):
                a[:, 0], a[:, 1], a[:, 2], a[:, 3] = h[:, 0], self.bi_vec(h[:, 0]), h[:, 1], h[:, 2]
            items[T] = a
        for n_, x in enumerate(self.notes):
            a = np.zeros((len(x), 8))
            if len(x):
                a[:, 0], a[:, 1] = x[:, 1], x[:, 2]
                a[:, 2], a[:, 3] = self.bi_vec(x[:, 1]), self.bi_vec(x[:, 2])
                a[:, 4], a[:, 5] = x[:, 0], x[:, 3]
                a[:, 6] = (x[:, 0].astype(np.int64) % 12).astype(np.float64)
            items[5 + n_] = a
        nb = self.nb
        bar_of = np.searchsorted(self.bidx, np.arange(nb), side="right") - 1
        a = np.zeros((nb, 24))
        a[:, 0] = self.beats
        a[:, 1] = g["grid_beat_strength"]
        a[:, 2] = z["grid_tempo_bpm"].astype(np.float64)
        a[:, 3] = z["grid_gap_after"].astype(bool).astype(np.float64)
        a[:, 4] = g["grid_drum_presence"]
        a[:, 5] = z["novelty_beats"].astype(np.float64)
        a[:, 6] = z["harm_chroma_energy"].astype(np.float64)
        a[:, 7] = g["harm_chord_fit"]
        a[:, 8] = z["harm_chord_root"].astype(np.float64)
        a[:, 9] = z["harm_chord_qual"].astype(np.float64)
        a[:, 10] = bar_of
        a[:, 11] = np.where(bar_of >= 0, np.arange(nb) - self.bidx[np.maximum(bar_of, 0)], -1)
        a[:, 12:24] = self.chroma[0:12, :].T
        items[10] = a
        a = np.zeros((self.nbar, 12))
        eb = self.bidx + self.blen
        a[:, 0], a[:, 1], a[:, 2], a[:, 3] = self.db, self.bidx, self.blen, g["grid_bar_complete"]
        a[:, 4], a[:, 5], a[:, 6], a[:, 7] = (g["bar_lock"], g["grid_downbeat_strength"], g["struct_novelty_bars"],
                                              g["struct_bar_tension"])
        a[:, 8] = g["struct_bar_low_db"]
        a[:, 9] = [self.bt(int(e)) for e in eb]
        a[:, 10] = eb
        a[:, 11] = np.searchsorted(self.seg_t, self.db, side="right") - 1
        items[11] = a
        AX = ("energy", "weight", "density", "brightness", "pulse", "voice", "tension", "impact")
        rows = []
        for i, s in enumerate(self.sec):
            sc, raw, tp, sh = s.get("score", {}), s.get("raw", {}), s.get("tension_parts", {}), self.sec_share[i]
            rows.append([N(s, "start_s"), N(s, "end_s"), N(s, "start_beat"), N(s, "end_beat"),
                         N(s, "repeat_id"), N(s, "occurrence"), float(self.sec_first[i]), N(s, "bars")]
                        + [N(sc, k) for k in AX] + [N(raw, k) for k in AX]
                        + [N(tp, k) for k in ("loud", "roll", "bright", "bass_out")]
                        + [N(tp, k) for k in ("rise_lu", "roll_x", "bright_oct", "bass_out_db")]
                        + list(sh[0:4]) + [sh[4], sh[5], N(s, "snare_accel"), 0.0])
        items[12] = np.array(rows, np.float64).reshape(-1, 40)
        fit = g["harm_chord_fit"]
        nc = len(self.ch_t)
        rows = []
        for i in range(nc):
            sb = int(self.ch_beat[i])
            ebi = int(self.ch_beat[i + 1]) if i + 1 < nc else nb
            j0, j1 = max(sb, 0), min(ebi, nb)
            mf = seq_sum(fit[j0:j1]) / (j1 - j0) if j1 > j0 else 0.0
            rows.append([self.ch_t[i, 0], self.ch_t[i, 1], float(self.ch_root[i]), float(self.ch_qual[i]),
                         float(sb), float(ebi), mf, 0.0])
        items[13] = np.array(rows, np.float64).reshape(-1, 8)
        sdt = z["struct_drop_t"].astype(np.float64).reshape(-1)
        sdj = z["struct_drop_jump_db"].astype(np.float64).reshape(-1)
        rows = []
        for e in self.drops:
            kind = 0.0 if e["type"] == "drop" else 1.0
            jump = -1.0
            if kind == 0.0 and len(sdt):
                k = int(np.argmin(np.abs(sdt - e["t"])))
                if abs(sdt[k] - e["t"]) < self.nm.K["drop_jump_match_s"]:
                    jump = float(sdj[k])
            why = float(nm.why_codes.index(e["why"])) if e.get("why") in nm.why_codes else -1.0
            rows.append([e["t"], kind, N(e, "strength_lu"), jump,
                         N(e, "void_s"), N(e, "low_jump_db"), N(e, "bass_jump_db"), N(e, "drum_jump_db"),
                         N(e, "kicks_before"), N(e, "kicks_after"), self.bi(e["t"]), why])
        items[14] = np.array(rows, np.float64).reshape(-1, 12)
        rows = []
        for e in self.builds:
            into = (1.0 if e["into_drop"] else 0.0) if "into_drop" in e else -1.0
            rows.append([e["t"], e["until"], N(e, "score"), into, N(e, "bars"), self.bi(e["t"]), self.bi(e["until"]),
                         0.0])
        items[15] = np.array(rows, np.float64).reshape(-1, 8)
        items[16] = np.array([[e["t"], e["until"], self.bi(e["t"]), self.bi(e["until"])] for e in self.sil],
                             np.float64).reshape(-1, 4)
        items[17] = np.array([[s[0], s[1], s[2], self.bi(s[0])] for s in self.seg], np.float64).reshape(-1, 4)
        L = p.get("layers", {})
        lv = lambda n: float(L[n]["ver"]) if n in L and "ver" in L[n] else -1.0
        dh = p.get("drum_hits", {})
        de = [float(x) for x in z["curves_density_events"]][:4]
        de += [0.0] * (4 - len(de))
        ks = [float(x) for x in z["harm_key_scores"]][:24]
        ks += [0.0] * (24 - len(ks))
        pc = [float(x) for x in z["harm_pc_hist"]][:12]
        pc += [0.0] * (12 - len(pc))
        dbz = p.get("dropped_before_zero")
        fact = ([self.dur, N(m, "bpm"), N(m, "beats_per_bar"), N(m, "meter_conf"),
                 self.key_root, self.key_qual, N(m, "loudness_integrated_lufs"), N(p, "late_s"),
                 N(m, "bar_lock_frac"), N(p, "pack_ver"), float(nb), float(self.nbar),
                 lv("grid"), lv("harmony"), lv("curves"), lv("structure"),
                 N(dh, "gain_db"), N(dh, "lufs"), N(p, "stems_late_samples"),
                 float(bool(p["mix_logits_on_stem_time"])) if "mix_logits_on_stem_time" in p else -1.0]
                + de + ks + pc
                + [float(sum(dbz.values())) if isinstance(dbz, dict) else -1.0,
                   float(bool(p["test_overlay"])) if "test_overlay" in p else -1.0, 0.0, 0.0])
        items[18] = np.array([fact], np.float64)
        self.items = items
        self.table, self.directory, self.cut_log = pack_table(items, nm)

    # ------------------------------------------------------------------ whole-song textures (A.3)
    def build_textures(self):
        nm, z, K, F = self.nm, self._z, self.nm.K, self.F
        self.curves_rate = self.curves_frames = 0
        self.curves_img = self.spec_img = self.c200_img = self.s200_img = None
        self.bands_u8 = None
        # texture facts: always (CLARIFICATION 14), from the array headers when the data is not needed
        if "curves" in self.need:
            ch = []
            for c in nm.curves:
                ci, r = c["c"], c["rule"]
                if ci < 33:
                    ch.append(z[r].astype(np.float64))
                elif ci < 39:
                    ch.append(self.share[ci - 33])
                else:
                    if ci < 45:
                        src = z[c["name"]].astype(np.float64)
                    elif ci == 45:
                        src = self._g["grid_beat_prob"]
                    elif ci == 46:
                        src = self._g["grid_downbeat_prob"]
                    else:
                        src = z["act_dr_db"].astype(np.float64) - z["act_mix_db"].astype(np.float64)
                    ch.append(resample_50_to_60(src, F))
            data, self.curves_rate, self.curves_frames = decimate(np.stack(ch), 60.0, K["curves_cap_frames"])
            self.curves_f16 = f16_of(data)                       # (48, frames') f16
            self.curves_img = curve_image(self.curves_f16)
        else:
            _, self.curves_rate, self.curves_frames = _dec_meta(F, 60.0, K["curves_cap_frames"])
        if self.need & {"spectrum", "bands"}:
            self.bands_u8 = z["bands_u8"]
            sp, self.spec_rate, self.spec_frames = decimate_u8(self.bands_u8, 60.0, K["spectrum_cap_frames"])
            self.spec_u8 = sp
            if "spectrum" in self.need:
                self.spec_img = spectrum_image(sp)
            self._bands64 = self.bands_u8.astype(np.float64) / 255.0
        else:
            _, self.spec_rate, self.spec_frames = _dec_meta(_npz_shape(self.path, "bands_u8")[1], 60.0,
                                                            K["spectrum_cap_frames"])
        if "curves200" in self.need:
            c200 = np.stack([z[c["rule"]].astype(np.float64) for c in nm.curves200])
            d2, self.c200_rate, self.c200_frames = decimate(c200, 200.0, K["curves200_cap_frames"])
            self.c200_f16 = f16_of(d2)
            self.c200_img = curve_image(self.c200_f16)
        else:
            _, self.c200_rate, self.c200_frames = _dec_meta(_npz_shape(self.path, nm.curves200[0]["rule"])[0], 200.0,
                                                            K["curves200_cap_frames"])
        # pack v2 has no bands200_u8 (nothing read it): song_spectrum200 then = the 60/s bands, rate 60
        k200, r200 = ("bands200_u8", 200.0) if "bands200_u8" in self.files else ("bands_u8", 60.0)
        if "spectrum200" in self.need:
            s2, self.s200_rate, self.s200_frames = decimate_u8(z[k200], r200, K["spectrum200_cap_frames"])
            self.s200_u8 = s2
            self.s200_img = spectrum_image(s2)
        else:
            _, self.s200_rate, self.s200_frames = _dec_meta(_npz_shape(self.path, k200)[1], r200,
                                                            K["spectrum200_cap_frames"])

    # ------------------------------------------------------------------ "now" (A.1)
    def cursors(self, t):
        cur = [int(np.searchsorted(c, t, side="right")) for c in self.time_cols]
        snd = [int(np.searchsorted(pm, t, side="right")) for pm in self.prefmax]
        return cur, snd

    def song_bands(self, t):
        if self.bands_u8 is None or not (0 <= t <= self.dur):
            return np.zeros(120)
        b = self._bands64
        n = b.shape[1]
        x = t * 60.0
        if x >= n - 1:
            return b[:, n - 1].copy()
        k = int(math.floor(x))
        return b[:, k] + (x - k) * (b[:, k + 1] - b[:, k])

    def now(self, t, groups=None):
        """Every A.1 value of the pack at heard time t (song_cached/playing/jumps/time are the caller's).
        groups: None = all, else a set of group names (GROUP_OF) -- only those are computed."""
        nm, g = self.nm, self._g
        TA, MA, CA, K = nm.TA, nm.MA, nm.CA, nm.K
        want = (lambda x: True) if groups is None else groups.__contains__
        U = {}
        cur, snd = self.cursors(t)
        bi = self.bi(t)
        j = int(math.floor(bi))
        jv = 0 <= j < self.nb
        if want("beat"):
            U["song_duration"] = self.dur
            U["song_phase"] = min(max(t / self.dur, 0.0), 1.0)
            J = min(max(j, 0), self.nb - 2)
            U["song_tempo"] = float(self.tempo_iv[J])
            U["song_tempo_usual"] = float(self.meta["bpm"])
            U["song_beat"] = bi
            U["song_beat_phase"] = bi - math.floor(bi)
            U["song_beat_length"] = self.beat_len(t)
            U["song_beat_strength"] = float(g["grid_beat_strength"][j]) if jv else MA
            v = interp_frames(g["grid_beat_prob"], 50.0, t, self.dur)
            U["song_beat_prob"] = v if v is not None else MA
            U["song_drums_presence"] = float(g["grid_drum_presence"][j]) if jv else MA
            U["song_beat_known"] = 2.0
        if want("bar"):
            cb = cur[11] - 1
            B = dict(song_bar=CA, song_bar_phase=MA, song_bar_length=TA, song_bar_length_beats=TA, song_bar_since=TA,
                     song_bar_since_beats=TA, song_bar_in=TA, song_bar_in_beats=TA, song_bar_regular=MA,
                     song_bar_complete=MA, song_bar_strength=MA, song_bar_tension=MA, song_bar_novelty=MA,
                     song_bar_low=MA)
            if cb < 0:
                B["song_bar_in"] = self.db[0] - t
                B["song_bar_in_beats"] = self.bidx[0] - bi
            else:
                real = t < self.bt(int(self.bidx[cb] + self.blen[cb]))
                if real:
                    first, ln, start, idx = int(self.bidx[cb]), int(self.blen[cb]), self.db[cb], cb
                else:
                    E = int(self.bidx[-1] + self.blen[-1])
                    u = self.usual
                    v = int(math.floor((bi - E) / u))
                    idx, first, ln = self.nbar + v, E + v * u, u
                    start = self.bt(first)
                end_t = self.bt(first + ln)
                B.update(song_bar=float(idx), song_bar_phase=(t - start) / (end_t - start),
                         song_bar_length=end_t - start, song_bar_length_beats=float(ln), song_bar_since=t - start,
                         song_bar_since_beats=bi - first, song_bar_in=end_t - t, song_bar_in_beats=(first + ln) - bi)
                if real:
                    B.update(song_bar_regular=float(g["bar_lock"][cb]),
                             song_bar_complete=float(g["grid_bar_complete"][cb]),
                             song_bar_strength=float(g["grid_downbeat_strength"][cb]),
                             song_bar_tension=float(g["struct_bar_tension"][cb]) / K["tension_divisor"],
                             song_bar_novelty=float(g["struct_novelty_bars"][cb]),
                             song_bar_low=level(float(g["struct_bar_low_db"][cb])))
            U.update(B)
            v = interp_frames(g["grid_downbeat_prob"], 50.0, t, self.dur)
            U["song_bar_prob"] = v if v is not None else MA
            U["song_bar_known"] = 2.0
        if want("meter"):
            sg = cur[17] - 1
            ns = len(self.seg)
            U["song_meter"] = float(self.seg[sg][2]) if sg >= 0 else CA
            U["song_meter_usual"] = float(self.usual)
            U["song_meter_next"] = float(self.seg[sg + 1][2]) if sg + 1 < ns else CA
            U["song_meter_in"] = self.seg[sg + 1][0] - t if sg + 1 < ns else TA
            U["song_meter_known"] = 2.0
        if want("section"):
            s = cur[12] - 1
            has = s >= 0 and t < self.sec[s]["end_s"]
            nx = cur[12] if cur[12] < len(self.sec) else None
            S = self.sec[s] if has else None
            Nx = self.sec[nx] if nx is not None else None
            U["song_section"] = float(s) if has else CA
            U["song_section_repeat"] = float(S["repeat_id"]) if has else CA
            U["song_section_first"] = float(self.sec_first[s]) if has else CA
            U["song_section_occurrence"] = float(S["occurrence"]) if has else CA
            U["song_section_since"] = t - S["start_s"] if has else TA
            U["song_section_in"] = Nx["start_s"] - t if Nx else TA
            U["song_section_length"] = S["end_s"] - S["start_s"] if has else TA
            U["song_section_in_beats"] = Nx["start_beat"] - bi if Nx else TA
            U["song_section_phase"] = (t - S["start_s"]) / (S["end_s"] - S["start_s"]) if has else MA
            for ax in AXES8:
                U["song_section_" + ax] = float(S["score"][ax]) if has else MA
            for ax in AXES8:
                U["song_section_next_" + ax] = float(Nx["score"][ax]) if Nx else MA
            U["song_section_next_repeat"] = float(Nx["repeat_id"]) if Nx else CA
            U["song_section_next_first"] = float(self.sec_first[nx]) if Nx else CA
            for si, st in enumerate(nm.stems):
                U[f"song_section_{st}_share"] = self.sec_share[s][si] if has else MA
            for si, st in enumerate(nm.stems):
                U[f"song_section_next_{st}_share"] = self.sec_share[nx][si] if Nx else MA
            U["song_section_known"] = 2.0
        if want("chord"):
            c = cur[13] - 1
            hc = c >= 0 and t < self.ch_t[c, 1]
            cn = cur[13] if cur[13] < len(self.ch_t) else None
            U["song_chord_root"] = float(self.ch_root[c]) if hc else CA
            U["song_chord_quality"] = float(self.ch_qual[c]) if hc else CA
            U["song_chord_fit"] = float(g["harm_chord_fit"][j]) if jv else MA
            U["song_chord_since"] = t - self.ch_t[c, 0] if hc else TA
            U["song_chord_in"] = self.ch_t[cn, 0] - t if cn is not None else TA
            U["song_chord_next_root"] = float(self.ch_root[cn]) if cn is not None else CA
            U["song_chord_next_quality"] = float(self.ch_qual[cn]) if cn is not None else CA
            U["song_chord_known"] = 2.0
        if want("key"):
            U["song_key_root"], U["song_key_quality"] = self.key_root, self.key_qual
            U["song_key_known"] = 2.0
        if want("chroma"):
            U["song_chroma"] = [float(x) for x in self.chroma[:, j]] if jv else [MA] * 12
        if want("moments"):
            d = cur[14]
            Ld = self.drops[d - 1] if d > 0 else None
            Nd = self.drops[d] if d < len(self.drops) else None
            div = K["drop_strength_divisor_lu"]
            st = lambda e: min(max(e["strength_lu"] / div, 0.0), 1.0)
            kd = lambda e: 0.0 if e["type"] == "drop" else 1.0
            U["song_drop_in"] = Nd["t"] - t if Nd else TA
            U["song_drop_since"] = t - Ld["t"] if Ld else TA
            U["song_drop_strength"] = st(Ld) if Ld else MA
            U["song_drop_kind"] = kd(Ld) if Ld else CA
            U["song_drop_next_strength"] = st(Nd) if Nd else MA
            U["song_drop_next_kind"] = kd(Nd) if Nd else CA
            for word, lst, T in (("build", self.builds, 15), ("silence", self.sil, 16)):
                b = cur[T] - 1
                on = b >= 0 and t < lst[b]["until"]
                U[f"song_{word}_on"] = 1.0 if on else 0.0
                U[f"song_{word}_phase"] = (t - lst[b]["t"]) / (lst[b]["until"] - lst[b]["t"]) if on else 0.0
                U[f"song_{word}_in"] = lst[b + 1]["t"] - t if b + 1 < len(lst) else TA
                U[f"song_{word}_since"] = t - lst[b]["t"] if b >= 0 else TA
            U["song_drop_known"] = U["song_build_known"] = U["song_silence_known"] = 2.0
        if want("drums"):
            for T, (dn, _) in enumerate(nm.drums):
                h = self.drum[T]
                ci = cur[T]
                U[f"song_{dn}_in"] = h[ci, 0] - t if ci < len(h) else TA
                U[f"song_{dn}_in_beats"] = self.bi(h[ci, 0]) - bi if ci < len(h) else TA
                U[f"song_{dn}_since"] = t - h[ci - 1, 0] if ci > 0 else TA
                U[f"song_{dn}_since_beats"] = bi - self.bi(h[ci - 1, 0]) if ci > 0 else TA
                U[f"song_{dn}_strength"] = h[ci - 1, 1] if ci > 0 else MA
                U[f"song_{dn}_known"] = 2.0
        if want("instr"):
            for si, st in enumerate(nm.stems):
                if st != "drums":
                    n_ = nm.note_instr.index(st)
                    x = self.notes[n_]
                    ci, sd = cur[5 + n_], snd[n_]
                    U[f"song_{st}_in"] = x[ci, 1] - t if ci < len(x) else TA
                    U[f"song_{st}_since"] = t - x[ci - 1, 1] if ci > 0 else TA
                    U[f"song_{st}_strength"] = x[ci - 1, 3] if ci > 0 else MA
                    seg = x[sd:ci]
                    on = seg[:, 2] > t
                    cnt = int(on.sum())
                    if cnt:
                        idx = np.flatnonzero(on)
                        U[f"song_{st}_pitch"] = seg[idx[int(np.argmax(seg[idx, 3]))], 0]
                    else:
                        U[f"song_{st}_pitch"] = CA
                    U[f"song_{st}_notes"] = float(cnt)
                for word, sc in (("level", "momentary"), ("level_fast", "punch_db"), ("level_slow", "shortterm")):
                    v = interp_frames(g[f"stemloud60_{st}_{sc}"], 60.0, t, self.dur)
                    U[f"song_{st}_{word}"] = level(v) if v is not None else MA
                v = interp_frames(self.share[si], 60.0, t, self.dur)
                U[f"song_{st}_share"] = v if v is not None else MA
                U[f"song_{st}_known"] = 2.0
        if want("mix"):
            for word, k in (("level", "loud60_momentary"), ("level_fast", "loud60_punch_db"),
                            ("level_slow", "loud60_shortterm")):
                v = interp_frames(g[k], 60.0, t, self.dur)
                U["song_mix_" + word] = level(v) if v is not None else MA
            for ax in AXES8[:6]:
                v = interp_frames(g["rel_" + ax], 60.0, t, self.dur)
                U["song_mix_" + ax] = v if v is not None else MA
            U["song_mix_known"] = 2.0
        if want("stemband"):
            U.update(self.stemband_now(t))
        if want("cursor"):
            U["song_cursor"] = [float(x) for x in cur]
            U["song_sounding"] = [float(x) for x in snd]
        if want("facts"):
            U.update(self.texture_facts())
        return U

    def stemband_now(self, t):
        """names VERSION 2 values at heard time t; absent (and song_stembands_known 0) without a side file."""
        nm, TA, MA = self.nm, self.nm.TA, self.nm.MA
        U = {}
        for s in SB_STEMS:
            d = self.sb.get(s) if self.sb else None
            if d is None:
                for suf in SB_SUFFIXES:
                    n = f"song_{s}{suf}"
                    if n in nm.U:
                        U[n] = nm.absent(n)
                continue
            for w in ("present", "attack", "height"):
                v = interp_frames(d[w], 60.0, t, self.dur)
                U[f"song_{s}_{w}"] = v if v is not None else MA
            if "chroma" in d:
                c = d["chroma"]
                U[f"song_{s}_chroma"] = [(interp_frames(c[k], 60.0, t, self.dur) or 0.0) for k in range(12)]
            ph = d["phrases"]
            j = int(np.searchsorted(ph[:, 0], t, side="right")) if len(ph) else 0
            U[f"song_{s}_phrase_in"] = ph[j, 0] - t if j < len(ph) else TA
            U[f"song_{s}_phrase_since"] = t - ph[j - 1, 0] if j > 0 else TA
            U[f"song_{s}_phrase_strength"] = ph[j - 1, 1] if j > 0 else MA
            U[f"song_{s}_phrase_next_strength"] = ph[j, 1] if j < len(ph) else MA
        U["song_stembands_known"] = 2.0 if self.sb else 0.0
        return U

    def texture_facts(self):
        return {"song_curves_rate": float(self.curves_rate), "song_curves_frames": float(self.curves_frames),
                "song_spectrum_rate": float(self.spec_rate), "song_spectrum_frames": float(self.spec_frames),
                "song_curves200_frames": float(self.c200_frames), "song_spectrum200_frames": float(self.s200_frames),
                "song_curves200_rate": float(self.c200_rate), "song_spectrum200_rate": float(self.s200_rate)}


AXES8 = ("energy", "weight", "density", "brightness", "pulse", "voice", "tension", "impact")


def _dec_meta(frames, base, cap):
    if frames <= cap:
        return None, float(base), int(frames)
    m = int(math.ceil(frames / cap))
    return None, base / m, int(math.ceil(frames / m))


def curve_image(f16):
    """(channels, frames) f16 -> the R16F image (channels*rows, 2048): channel c, frame k at (k % 2048, c*rows + k//2048)."""
    ch, n = f16.shape
    rows = max(1, -(-n // 2048))
    img = np.zeros((ch, rows * 2048), np.float16)
    img[:, :n] = f16
    return img.reshape(ch * rows, 2048)


def spectrum_image(u8):
    """(frames, 120) u8 -> the R8 image (rows, 1920): frame k, band b at ((k % 16)*120 + b, k // 16)."""
    n, nb = u8.shape
    rows = max(1, -(-n // 16))
    img = np.zeros((rows * 16, nb), np.uint8)
    img[:n] = u8
    return img.reshape(rows, 16 * nb)


def pack_table(items, nm):
    """items {T: (count, texels*4) float64} -> (float32 (rows, 2048, 4), directory [[start,count,tpi,ipr]...], cut log).
    names-file 'table_rows' incl. the overflow rule (cut the longest note table one row at a time)."""
    W, cap = nm.K["table_width"], nm.K["table_cap_rows"]
    tpi, ipr = nm.tpi, nm.ipr
    counts = [len(items.get(T, ())) for T in range(19)]
    log = []
    while True:
        rows_needed = 1 + sum(-(-counts[T] // ipr[T]) for T in range(19))
        if rows_needed <= cap:
            break
        T = max(range(5, 10), key=lambda q: (counts[q], -q))
        if counts[T] == 0:
            raise ValueError("song_table overflow without note rows to cut")
        new = (-(-counts[T] // ipr[T]) - 1) * ipr[T]
        log.append(f"song_table: {rows_needed} rows > {cap}: table {T} cut {counts[T]} -> {new} items")
        counts[T] = new
    tab = np.zeros((rows_needed, W, 4), np.float32)
    dirs = []
    row = 1
    for T in range(19):
        n = counts[T]
        tab[0, T] = (row, n, tpi[T], ipr[T])
        dirs.append([float(row), float(n), float(tpi[T]), float(ipr[T])])
        if n:
            a = np.asarray(items[T][:n], np.float64).astype(np.float32).reshape(n, tpi[T], 4)
            full = n // ipr[T]
            if full:
                tab[row:row + full, :ipr[T] * tpi[T]] = a[:full * ipr[T]].reshape(full, ipr[T] * tpi[T], 4)
            rem = n - full * ipr[T]
            if rem:
                tab[row + full, :rem * tpi[T]] = a[full * ipr[T]:].reshape(rem * tpi[T], 4)
            row += -(-n // ipr[T])
    return tab, dirs, log


# which group computes which name (Pack.now(groups=...))
def group_of(name):
    if name in ("song_cached", "song_playing", "song_jumps", "song_time"):
        return "clock"
    if name in ("song_cursor", "song_sounding"):
        return "cursor"
    if name.startswith(("song_curves", "song_spectrum")):
        return "facts"
    if name == "song_drums_presence" or name.startswith(("song_beat", "song_tempo")) or name in (
            "song_duration", "song_phase"):
        return "beat"
    for pre, grp in (("song_bar", "bar"), ("song_meter", "meter"), ("song_section", "section"),
                     ("song_chord", "chord"), ("song_key", "key"), ("song_chroma", "chroma"),
                     ("song_drop", "moments"), ("song_build", "moments"), ("song_silence", "moments"),
                     ("song_mix", "mix")):
        if name.startswith(pre):
            return grp
    if name == "song_stembands_known" or (name.split("_")[1] in SB_STEMS and name.endswith(SB_SUFFIXES)):
        return "stemband"
    word = name.split("_")[1]
    if word in ("kick", "snare", "tom", "hat", "cymbal"):
        return "drums"
    return "instr"


# =====================================================================================================================
# Live mode (no pack): A.2.3 + CLARIFICATION 19. A pure function of the live inputs (the test seam) + the EMA state.
LIVE_START = {0: 1, 10: 2, 11: 3, 12: 4}


def live_values(inp, nm=None):
    """inp = the vectors' live_inputs shape: {t, clock{running,count,bpm,conf}, kicks[[t,strength,count|-1]],
    section{changes,change_age,sec[8],change_list[[t,count|-1]]}, mix{rms,rms_raw,slow,cur[6]}, bands[120]}.
    mix.slow must already be the implementation's own EMA (LiveFeed). -> (U, bands, items{T: (n, texels*4)})."""
    nm = nm or names()
    K, TA = nm.K, nm.TA
    t = float(inp["t"])
    ck = inp["clock"]
    run = bool(ck["running"])
    c, bpm, conf = float(ck["count"]), float(ck["bpm"]), float(ck["conf"])
    sp = 60.0 / bpm if run and bpm > 0 else None
    run = run and sp is not None
    U = {}
    for u in nm.uniforms:
        U[u["name"]] = nm.absent(u["name"]) if u["class"] in ("T", "M", "C") else (
            [0.0] * u["array"] if u["array"] else 0.0)
    U["song_cached"] = 0.0
    U["song_playing"] = 1.0 if run else 0.0
    U["song_time"] = t
    U["song_chroma"] = [0.0] * 12
    U["song_tempo"] = U["song_tempo_usual"] = bpm if run else 0.0
    if run:
        r = c - 4.0 * math.floor(c / 4.0)
        U.update(song_beat=c, song_beat_phase=c - math.floor(c), song_beat_length=sp, song_beat_strength=conf,
                 song_beat_known=1.0 if conf > K["conf_gate"] else 0.0,
                 song_bar=float(math.floor(c / 4.0)), song_bar_phase=r / 4.0, song_bar_length=4.0 * sp,
                 song_bar_length_beats=4.0, song_bar_since=r * sp, song_bar_since_beats=r, song_bar_in=(4.0 - r) * sp,
                 song_bar_in_beats=4.0 - r, song_bar_known=1.0)
    sec = inp["section"]
    U["song_section"] = float(sec["changes"])
    U["song_section_since"] = float(sec["change_age"])
    for i, ax in enumerate(AXES8):
        U["song_section_" + ax] = 0.0 if ax == "tension" else float(sec["sec"][i])
    U["song_section_known"] = 1.0
    kicks = inp["kicks"]
    if kicks:
        kt, ks, kc = kicks[-1]
        U["song_kick_since"] = t - kt
        U["song_kick_since_beats"] = (c - kc) if (run and kc >= 0) else TA
        U["song_kick_strength"] = float(ks)
    U["song_kick_known"] = 1.0
    mx = inp["mix"]
    U["song_mix_level"], U["song_mix_level_fast"], U["song_mix_level_slow"] = (
        float(mx["rms"]), float(mx["rms_raw"]), float(mx["slow"]))
    for i, ax in enumerate(AXES8[:6]):
        U["song_mix_" + ax] = float(mx["cur"][i])
    U["song_mix_known"] = 1.0
    items = {T: np.zeros((0, nm.tpi[T] * 4)) for T in range(19)}
    cap = K["live_capacity"]
    kk = kicks[-cap["kick"]:]
    if kk:
        items[0] = np.array([[kt, kc, ks, 0.0] for kt, ks, kc in kk], np.float64)
    if run:
        f = int(math.floor(c))
        beats, bars = [], []
        for k in range(max(0, f - 15), f + 17):
            tk = t + (k - c) * sp
            beats.append([tk, conf, bpm, 0.0] + [0.0] * 4 + [-1.0, -1.0, float(k // 4), float(k % 4)] + [0.0] * 12)
            if k % 4 == 0:
                bars.append([tk, float(k), 4.0, 0.0] + [0.0] * 4 + [0.0, t + (k + 4 - c) * sp, k + 4.0, -1.0])
        items[10] = np.array(beats, np.float64).reshape(-1, 24)
        items[11] = np.array(bars, np.float64).reshape(-1, 12)
    cl = sec["change_list"][-cap["section"]:]
    if cl:
        items[12] = np.array([[ct, TA, cc, TA] + [-1.0] * 4 + [0.0] * 32 for ct, cc in cl], np.float64)
    U["song_cursor"] = [float(np.count_nonzero(items[T][:, 0] <= t)) if len(items[T]) else 0.0 for T in range(18)]
    U["song_sounding"] = [0.0] * 5
    return U, [float(x) for x in inp["bands"]], items


def live_table(items, nm=None):
    """The live song_table (5 rows): fixed start rows, counts, normal texels/items-per-row (review M7)."""
    nm = nm or names()
    W = nm.K["table_width"]
    tab = np.zeros((5, W, 4), np.float32)
    dirs = []
    for T in range(19):
        st = LIVE_START.get(T, 5)
        a = items.get(T)
        n = 0 if a is None else len(a)
        tab[0, T] = (st, n, nm.tpi[T], nm.ipr[T])
        dirs.append([float(st), float(n), float(nm.tpi[T]), float(nm.ipr[T])])
        if n:
            tab[st, :n * nm.tpi[T]] = np.asarray(a, np.float64).astype(np.float32).reshape(n * nm.tpi[T], 4)
    return tab, dirs


class LiveFeed:
    """Collects the machine's live signals into the live_inputs shape (the same shape the test seam feeds).

    Desktop sources (package D, decision 5): beat clock = beat_track's published count/bpm/conf (count unwrapped
    here); kick = the stem split's drums row rule (bands 4..27 rising > 0.08 above a 1 s EMA baseline, >= 0.28 s
    apart: AUDIO_PIPELINE.md 7.3, memory feedback_rhythm_source_is_live_pulses); section = the music-state layer's
    live change counter / age / section means; mix = u_rms (conditioned), raw rms, and the slow EMA kept here."""

    KICK_LO, KICK_HI, KICK_RISE, KICK_GAP_S, KICK_BASE_TAU = 4, 27, 0.08, 0.28, 1.0

    def __init__(self, nm=None):
        self.nm = nm or names()
        self.reset(0.0)

    def reset(self, wall):
        """A new live session (song change / start): the live clock restarts at `wall`."""
        self.t0 = wall
        self.kicks = []
        self.changes0 = None
        self.change_list = []
        self.slow = None
        self.last_wall = None
        self._raw_prev = None
        self._unwrap = 0.0
        self._base = None
        self._last_hit = -1e9
        self._last_stems = None

    def ema(self, x, wall):
        """song_mix_level_slow: e += (1 - exp(-dt/3)) (x - e), init = first sample."""
        if self.slow is None or self.last_wall is None:
            self.slow = float(x)
        else:
            dt = max(wall - self.last_wall, 0.0)
            self.slow += (1.0 - math.exp(-dt / self.nm.K["slow_level_ema_tau_s"])) * (float(x) - self.slow)
        self.last_wall = wall
        return self.slow

    def unwrap(self, raw):
        if self._raw_prev is not None and raw - self._raw_prev < -512.0:
            self._unwrap += 1024.0
        self._raw_prev = raw
        return raw + self._unwrap

    def kick_from_drums_row(self, drums_row, t, dt, count):
        """One 60 Hz step of the drums-row rule; appends a live kick (t, strength, count) on a hit."""
        if drums_row is None or len(drums_row) <= self.KICK_HI:
            return
        now_v = float(np.max(drums_row[self.KICK_LO:self.KICK_HI + 1]))
        a = math.exp(-max(dt, 0.0) / self.KICK_BASE_TAU)
        self._base = now_v if self._base is None else a * self._base + (1.0 - a) * now_v
        rise = now_v - self._base
        if rise > self.KICK_RISE and t - self._last_hit > self.KICK_GAP_S:
            self._last_hit = t
            self.kicks.append([t, min(max(rise, 0.0), 1.0), count])
            del self.kicks[:-self.nm.K["live_capacity"]["kick"]]

    def inputs(self, wall, scalars, frame_rms, bands, drums_row=None, stems_fresh=False, clock_running=True):
        """-> live_inputs dict at wall (monotonic s). scalars = the renderer's audio scalar dict."""
        t = wall - self.t0
        bpm = float(scalars.get("u_beat_bpm", 0.0) or 0.0)
        conf = float(scalars.get("u_beat_conf", 0.0) or 0.0)
        run = bool(clock_running and bpm > 0.0 and "u_beat_count" in scalars)
        count = self.unwrap(float(scalars["u_beat_count"])) if run else 0.0
        if stems_fresh:
            dt = (t - self._last_stems) if self._last_stems is not None else 1.0 / 60.0
            self._last_stems = t
            self.kick_from_drums_row(drums_row, t, dt, count if run else -1.0)
        ch = float(scalars.get("u_ms_change", 0.0) or 0.0)
        if self.changes0 is None:
            self.changes0 = ch
        if ch > self.changes0 + len(self.change_list):
            self.change_list.append([t, count if run else -1.0])
            del self.change_list[:-self.nm.K["live_capacity"]["section"]]
        sa = scalars.get("u_ms_sec_a", (0.0,) * 4)
        sb = scalars.get("u_ms_sec_b", (0.0,) * 4)
        sec = [max(float(x), 0.0) for x in list(sa) + list(sb)]
        ca = scalars.get("u_ms_cur_a", (0.0,) * 4)
        cb = scalars.get("u_ms_cur_b", (0.0,) * 4)
        rms = float(scalars.get("u_rms", 0.0))
        return {"t": t, "clock": {"running": run, "count": count, "bpm": bpm if run else 0.0,
                                  "conf": conf if run else 0.0},
                "kicks": [list(k) for k in self.kicks],
                "section": {"changes": int(ch - self.changes0), "change_age": float(scalars.get("u_ms_change_age", t)),
                            "sec": sec, "change_list": [list(c) for c in self.change_list]},
                "mix": {"rms": rms, "rms_raw": float(frame_rms), "slow": self.ema(rms, wall),
                        "cur": [float(x) for x in list(ca) + list(cb)[:2]]},
                "bands": bands}


# =====================================================================================================================
# The song clock + mode switching (C.1-C.3), GL-free so the scenarios run in pytest
class ClockSample:
    """What the time source says at a frame instant: key (song identity, None = nothing), heard time t, playing,
    anchored (position exact), wall (monotonic frame instant)."""
    __slots__ = ("key", "t", "playing", "anchored", "wall")

    def __init__(self, key, t, playing, anchored, wall):
        self.key, self.t, self.playing, self.anchored, self.wall = key, t, playing, anchored, wall


class SongLayer:
    """Per-frame CPU state of the song layer. step() -> (U, bands, mode, items_or_None):
    mode 'cache' (the pack's values; table = pack.table) or 'live' (live values; items = the live table lists).
    The caller owns pack loading / texture upload; it tells step() whether the pack for sample.key is ready."""

    def __init__(self, nm=None):
        self.nm = nm or names()
        self.jumps = 0
        self.key = None
        self.prev = None          # (t, wall, playing) of the previous cache-mode frame of this key
        self.live = LiveFeed(self.nm)
        self.started = False

    def step(self, sample, pack=None, ready=False, live_inputs=None, groups=None):
        nm = self.nm
        if not self.started or sample.key != self.key:
            if self.started or sample.key is not None:
                self.jumps += 1                     # a song change (the first song too), never on "ready"
            self.started = True
            self.key = sample.key
            self.prev = None
            self.live.reset(sample.wall)
        elif self.prev is not None and sample.t is not None:
            t0, w0, pl0, an0 = self.prev
            expected = t0 + (sample.wall - w0) * (1.0 if pl0 else 0.0)
            # a seek (a resume continues at t0: not a seek). Only between two ANCHORED positions: a coarse player's
            # position moves by up to 1 s when NowPlaying anchors it -- a correction, not the listener seeking.
            if an0 and sample.anchored and abs(sample.t - expected) > nm.K["jump_threshold_s"]:
                self.jumps += 1
        if sample.t is not None:
            self.prev = (sample.t, sample.wall, sample.playing, sample.anchored)
        if pack is not None and ready and sample.anchored and sample.t is not None:
            U = pack.now(sample.t, groups)
            U["song_cached"] = 1.0
            U["song_playing"] = 1.0 if sample.playing else 0.0
            U["song_time"] = sample.t
            U["song_jumps"] = float(self.jumps)
            bands = pack.song_bands(sample.t) if (groups is None or "bands" in groups) else None
            return U, bands, "cache", None
        inp = live_inputs if live_inputs is not None else nothing_live(sample.wall - self.live.t0)
        U, bands, items = live_values(inp, nm)
        U["song_jumps"] = float(self.jumps)
        return U, bands, "live", items


def nothing_live(t):
    return {"t": t, "clock": {"running": False, "count": 0.0, "bpm": 0.0, "conf": 0.0}, "kicks": [],
            "section": {"changes": 0, "change_age": t, "sec": [0.0] * 8, "change_list": []},
            "mix": {"rms": 0.0, "rms_raw": 0.0, "slow": 0.0, "cur": [0.0] * 6}, "bands": [0.0] * 120}


# =====================================================================================================================
# Pack lookup + identity (A.5): the index row's src must be the pack's song (song_id = sha1(realpath(src))[:16])
def song_id_of(src):
    return hashlib.sha1(os.path.realpath(src).encode()).hexdigest()[:16]


def index_src_of(npz_path, db_path=DB_PATH):
    try:
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            row = db.execute("SELECT src FROM song_features WHERE npz = ?", (npz_path,)).fetchone()
        finally:
            db.close()
        return row[0] if row else None
    except sqlite3.Error:
        return None


def verify_identity(pack, src):
    """True when the pack is the song the index row describes (provenance song_id + source)."""
    if src is None:
        return False
    sid = pack.prov.get("song_id")
    return sid is not None and sid == song_id_of(src)


# =====================================================================================================================
# THE DECLARATIVE RAW READER -- `// READ` lines (analysis/song_read/SONG_READ.md)
#
# A shader declares, in its header, what it wants from the song cache and gets a uniform; no app / renderer change is
# needed for a new value.  One declaration per line:
#
#     // READ <name> [float|vec2|vec3|vec4] : <source> [, <clause>]*
#
# <source>   pack.<array>              an array of the playing song's v2 pack, by its real name
#            <store>.<array>           an array of a SIDE FILE store (song_read_stores.json): e.g. emb.emb
#            genre "<a> | <b> | Family---*"   the tagger's reading: share of the listed styles / families
# clauses    at t | at t+2.5 | at beat | at beat-0.5     sample (default: at t; `beat` for per-beat arrays)
#            mean | min | max | pNN     whole-song statistic of the same series (p10 = 10th percentile)
#            hop <s> | rate <hz>        step seconds / steps per second (default: the store header or 60 Hz)
#            [i] | [a..b]               one row / a small range of a rows x steps array (vec2..vec4)
#            dot <file>[#key]           dot with a vector loaded from a named file (axis in embedding space)
#            scale <s> | offset <o>     v = v*scale + offset (applied after the statistic/dot)
#            clamp <lo> <hi>
#            smooth <s>                 one-pole EMA over song time (tau, seconds)
#
# Every declaration also gets `<name>_known` (2 = from the cache, 0 = not available), never a crash.
READ_REGISTRY = "song_read_stores.json"
READ_ROOTS = ("~/.shader", "~/.local/share/shader-backdrop")
READ_DOT_DIRS = ("~/.shader/read", "~/.local/share/shader-backdrop/read")
READ_TYPES = {"float": 1, "vec2": 2, "vec3": 3, "vec4": 4}
READ_CLAUSE_WORDS = ("at", "mean", "min", "max", "hop", "rate", "dot", "scale", "offset", "clamp", "smooth")
READ_STAT_RE = re.compile(r"^p(\d+(?:\.\d+)?)$")
READ_HEAD_RE = re.compile(r"^\s*//\s*READ\s+(.+?)\s*$")


class ReadError(Exception):
    """A `// READ` line that cannot be used. str() = one teaching line."""


def _read_cfg_paths(name):
    return [os.path.join(os.path.expanduser(r), name) for r in READ_ROOTS]


def _split_top(text, sep=","):
    """Split on `sep` outside double quotes."""
    out, cur, q = [], [], False
    i = 0
    while i < len(text):
        c = text[i]
        if c == '"':
            q = not q
            cur.append(c)
        elif c == sep and not q:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    return out


def _unquote(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _num(tok, what):
    try:
        return float(tok)
    except (TypeError, ValueError):
        raise ReadError(f"{what}: '{tok}' is not a number")


class ReadDecl:
    """One parsed `// READ` line. kind: 'pack' | 'store' | 'genre'."""
    __slots__ = ("name", "floats", "type", "kind", "store", "array", "genre", "first", "last", "stat", "pct",
                 "at_beat", "at_offset", "hop", "rate", "smooth", "scale", "offset", "clamp", "dot", "line")

    def __init__(self):
        self.name, self.floats, self.type = None, 1, "float"
        self.kind, self.store, self.array, self.genre = None, None, None, None
        self.first = self.last = -1
        self.stat, self.pct = "at", 50.0
        self.at_beat, self.at_offset = False, 0.0
        self.hop = self.rate = 0.0
        self.smooth = 0.0
        self.scale, self.offset, self.clamp = 1.0, 0.0, None
        self.dot = None
        self.line = ""

    def known_name(self):
        return self.name + "_known"

    def describe(self):
        src = (f"genre \"{self.genre}\"" if self.kind == "genre" else
               (f"pack.{self.array}" if self.kind == "pack" else f"{self.store}.{self.array}"))
        stat = self.stat if self.stat != "at" else ("at beat" if self.at_beat else "at t")
        if self.stat == "pct":
            stat = f"p{self.pct:g}"
        bits = [src, stat]
        if self.first >= 0:
            bits.append(f"[{self.first}]" if self.first == self.last else f"[{self.first}..{self.last}]")
        if self.dot:
            bits.append("dot " + self.dot[0])
        if self.smooth:
            bits.append(f"smooth {self.smooth:g}")
        return " ".join(bits)


def parse_reads(sources):
    """Every `// READ` line of a shader (single source or list of compilation units).
    -> (decls, errors); errors are teaching lines, decls in source order (first name wins)."""
    decls, errs, seen = [], [], set()
    for src in sources:
        for line in src.splitlines():
            m = READ_HEAD_RE.match(line)
            if not m:
                continue
            try:
                d = _parse_read_line(m.group(1))
            except ReadError as e:
                errs.append(f"// READ {e}")
                continue
            if d.name in seen:
                errs.append(f"// READ {d.name}: declared twice (the first line wins)")
                continue
            seen.add(d.name)
            decls.append(d)
    return decls, errs


def _parse_read_line(body):
    d = ReadDecl()
    d.line = body
    head, sep, rest = body.partition(":")
    if not sep:
        raise ReadError(f"'{body}': needs '<name> [type] : <source>'")
    words = head.split()
    if not words:
        raise ReadError("a declaration needs a uniform name")
    d.name = words[0]
    if not re.match(r"^[A-Za-z_]\w*$", d.name):
        raise ReadError(f"'{d.name}' is not a GLSL identifier")
    if d.name.startswith("song_"):
        raise ReadError(f"'{d.name}': names starting with song_ are the built-in family; pick another name")
    if len(words) > 1:
        if words[1] not in READ_TYPES:
            raise ReadError(f"'{d.name}': type '{words[1]}' is not one of float, vec2, vec3, vec4")
        d.type = words[1]
        d.floats = READ_TYPES[d.type]
        if len(words) > 2:
            raise ReadError(f"'{d.name}': unexpected '{' '.join(words[2:])}' after the type")
    parts = _split_top(rest)
    src = parts[0].strip()
    if not src:
        raise ReadError(f"'{d.name}': no source")
    _parse_source(d, src)
    for cl in parts[1:]:
        _parse_clause(d, cl.strip())
    if d.first >= 0 and d.kind == "genre":
        raise ReadError(f"'{d.name}': a row range [..] is for pack/store arrays; the genre reading is one value")
    if d.first >= 0 and not (0 <= d.first <= d.last):
        raise ReadError(f"'{d.name}': range [{d.first}..{d.last}] is empty")
    if d.dot is not None:
        d.dot = _resolve_dot(d.dot)
    return d


def _parse_source(d, src):
    m = re.match(r"^(.*?)\s*\[\s*(\d+)\s*(?:\.\.\s*(\d+)\s*)?\]$", src)
    if m:
        d.first = int(m.group(2))
        d.last = int(m.group(3)) if m.group(3) is not None else d.first
        src = m.group(1).strip()
    if src.startswith("genre"):
        list_src = _unquote(src[len("genre"):].strip())
        if not list_src:
            raise ReadError(f"'{d.name}': genre needs a list, e.g. genre \"Rock---Death Metal | Rock---*\"")
        d.kind, d.genre = "genre", list_src
        return
    if src.startswith("pack."):
        d.kind, d.array = "pack", src[len("pack."):].strip()
        if not d.array:
            raise ReadError(f"'{d.name}': pack. needs the array name")
        return
    if src.startswith("store."):
        src = src[len("store."):]
    store, dot, arr = src.partition(".")
    if not dot or not store or not arr:
        raise ReadError(f"'{d.name}': source '{src}' must be pack.<array>, <store>.<array> or genre \"<list>\"")
    d.kind, d.store, d.array = "store", store, arr


def _parse_clause(d, cl):
    if not cl:
        return
    if cl in ("mean", "min", "max"):
        d.stat = cl
        return
    m = READ_STAT_RE.match(cl)
    if m:
        q = float(m.group(1))
        if not (0.0 <= q <= 100.0):
            raise ReadError(f"'{d.name}': percentile {q:g} is not within 0..100")
        d.stat, d.pct = "pct", q
        return
    w = cl.split()
    k = w[0]
    if k == "at":
        what = " ".join(w[1:]).replace(" ", "") or "t"
        m = re.match(r"^(t|beat)(?:( *[+-]) *(.*))?$", what)
        if not m:
            raise ReadError(f"'{d.name}': at '{' '.join(w[1:])}' -- write 'at t', 'at t+2.5', 'at beat', 'at beat-0.5'")
        d.at_beat = m.group(1) == "beat"
        if m.group(2):
            off = _num(m.group(3), f"'{d.name}' at")
            d.at_offset = off if m.group(2).strip() == "+" else -off
        return
    if k in ("hop", "rate"):
        if len(w) != 2:
            raise ReadError(f"'{d.name}': {k} needs one number")
        v = _num(w[1], f"'{d.name}' {k}")
        if v <= 0:
            raise ReadError(f"'{d.name}': {k} must be > 0")
        if k == "hop":
            d.hop = v
        else:
            d.rate = v
        return
    if k == "dot":
        if len(w) != 2:
            raise ReadError(f"'{d.name}': dot needs one file (dot <file>[#key])")
        d.dot = w[1]
        return
    if k in ("scale", "offset", "smooth"):
        if len(w) != 2:
            raise ReadError(f"'{d.name}': {k} needs one number")
        v = _num(w[1], f"'{d.name}' {k}")
        if k == "scale":
            d.scale = v
        elif k == "offset":
            d.offset = v
        else:
            if v < 0:
                raise ReadError(f"'{d.name}': smooth must be >= 0")
            d.smooth = v
        return
    if k == "clamp":
        if len(w) != 3:
            raise ReadError(f"'{d.name}': clamp needs two numbers (clamp lo hi)")
        lo, hi = _num(w[1], f"'{d.name}' clamp"), _num(w[2], f"'{d.name}' clamp")
        if hi < lo:
            raise ReadError(f"'{d.name}': clamp {lo:g} {hi:g} has hi < lo")
        d.clamp = (lo, hi)
        return
    m = re.match(r"^\[\s*(\d+)\s*(?:\.\.\s*(\d+)\s*)?\]$", cl)
    if m:
        d.first = int(m.group(1))
        d.last = int(m.group(2)) if m.group(2) is not None else d.first
        return
    hint = did_you_mean(k, READ_CLAUSE_WORDS)
    raise ReadError(f"'{d.name}': unknown clause '{cl}'. Clauses: at | mean min max pNN | hop rate | [i] [a..b] | "
                    f"dot | scale offset clamp smooth" + (f" (did you mean '{hint}'?)" if hint else ""))


def _resolve_dot(spec):
    """'file.npz#key' -> (abs path, key or None). Searched in the READ_DOT_DIRS, then the shader's own folder."""
    path, _, key = spec.partition("#")
    key = key or None
    cands = [os.path.abspath(os.path.expanduser(path))]
    if not os.path.isabs(os.path.expanduser(path)):
        cands = [os.path.join(os.path.expanduser(d), path) for d in READ_DOT_DIRS] + [
            os.path.join(os.getcwd(), path)]
    for c in cands:
        if os.path.isfile(c):
            return (c, key)
    raise ReadError(f"dot file '{path}' not found (looked in: {', '.join(cands)})")


# ------------------------------------------------------------------------------------------------- stores
class ReadStore:
    """A SIDE FILE store: name -> directory list + file pattern + format. Added to song_read_stores.json with no
    app / renderer change."""

    def __init__(self, name, dirs, pattern, fmt):
        self.name = name
        self.dirs = [os.path.expanduser(d) for d in dirs]
        self.pattern = pattern.replace("{stem}", "<stem>")
        self.format = fmt

    def path(self, stem):
        rel = self.pattern.replace("<stem>", stem)
        for d in self.dirs:
            p = os.path.join(d, rel)
            if os.path.isfile(p):
                return p
        return None

    def tried(self, stem):
        rel = self.pattern.replace("<stem>", stem)
        return [os.path.join(d, rel) for d in self.dirs]


DEFAULT_STORES = {
    "emb": {"dirs": ["~/.shader/emb_v1", "~/.local/share/shader-backdrop/emb_v1"], "pattern": "{stem}.emb",
            "format": "emb1"},
    "genre": {"dirs": ["~/.shader/genre_v1", "~/.local/share/shader-backdrop/genre_v1"], "pattern": "{stem}.gnr",
              "format": "gnr1"},
}


class ReadStores:
    def __init__(self, path=None, cfg=None):
        self.path = path
        self.stores = {}
        cfg = cfg if cfg is not None else self._load_cfg()
        for name, s in (cfg.get("stores") or {}).items():
            self.stores[name] = ReadStore(name, s.get("dirs") or [], s.get("pattern") or "{stem}.bin",
                                          s.get("format") or "bin")

    @staticmethod
    def _load_cfg():
        for p in _read_cfg_paths(READ_REGISTRY):
            if os.path.isfile(p):
                try:
                    return json.load(open(p))
                except Exception:
                    break
        return {"version": 1, "stores": DEFAULT_STORES, "_source": "built-in defaults"}

    def get(self, name):
        s = self.stores.get(name)
        if s is None:
            raise ReadError(f"store '{name}' is not registered in {READ_REGISTRY} "
                            f"(registered: {', '.join(sorted(self.stores)) or 'none'})")
        return s


_STORES = None


def read_stores():
    global _STORES
    if _STORES is None:
        _STORES = ReadStores()
    return _STORES


# ------------------------------------------------------------------------------------------------- side files
def parse_gnr(path):
    """GNR1 genre side file -> (hop, patch, offset, idx (n,K) u16, score (n,K) u8). Mirrors music-hub genre.rs."""
    b = open(path, "rb").read()
    if len(b) < 32 or b[:4] != b"GNR1":
        raise ReadError(f"{path}: not a genre side file (no GNR1 header)")
    ver, k, n = struct.unpack("<HHI", b[4:12])
    hop, patch, offset = struct.unpack("<fff", b[12:24])
    n_labels, flags, blen = struct.unpack("<HHI", b[24:32])
    if ver != 1:
        raise ReadError(f"{path}: side file version {ver}, this reader reads version 1")
    if k == 0 or n == 0 or not (0.05 < hop < 60.0) or len(b) < 32 + blen:
        raise ReadError(f"{path}: damaged header (K {k}, n {n}, hop {hop}, body {blen})")
    body = b[32:32 + blen]
    if flags & 1:
        body = zlib.decompress(body)
    if len(body) != n * k * 3:
        raise ReadError(f"{path}: body is {len(body)} bytes, header says {n} x {k} x 3")
    idx = np.frombuffer(body[:n * k * 2], dtype="<u2").reshape(n, k)
    sc = np.frombuffer(body[n * k * 2:], dtype=np.uint8).reshape(n, k)
    if len(idx) and int(idx.max()) >= n_labels:
        raise ReadError(f"{path}: a style index is beyond its {n_labels} labels")
    return hop, patch, offset, idx, sc


def parse_emb(path):
    """EMB1 side file -> (hop, patch, offset, dim, emb (n,dim) float64, mean (dim,) float64 or None)."""
    b = open(path, "rb").read()
    if len(b) < 32 or b[:4] != b"EMB1":
        raise ReadError(f"{path}: not an embedding side file (no EMB1 header)")
    ver, dtype, n, dim, hop, patch, offset, flags = struct.unpack("<HHIIfffI", b[4:32])
    if ver != 1:
        raise ReadError(f"{path}: side file version {ver}, this reader reads version 1")
    if dtype not in (0, 1) or n == 0 or dim == 0 or not (hop > 0):
        raise ReadError(f"{path}: damaged header (dtype {dtype}, n {n}, dim {dim}, hop {hop})")
    w = 2 if dtype == 0 else 4
    need = n * dim * w
    if len(b) < 32 + need:
        raise ReadError(f"{path}: body is {len(b) - 32} bytes, header says {n} x {dim} x {w}")
    a = np.frombuffer(b[32:32 + need], dtype="<f2" if dtype == 0 else "<f4").astype(np.float64).reshape(n, dim)
    mean = None
    if flags & 1 and len(b) >= 32 + need + dim * 4:
        mean = np.frombuffer(b[32 + need:32 + need + dim * 4], dtype="<f4").astype(np.float64)
    return hop, patch, offset, dim, a, mean


def list_arrays(path):
    """[(name, shape, dtype)] of an .npz, from the member headers only (nothing inflated)."""
    out = []
    with zipfile.ZipFile(path) as z:
        for nm in sorted(z.namelist()):
            if not nm.endswith(".npy") or nm.startswith("meta_json") or nm.startswith("provenance_json"):
                continue
            with z.open(nm) as f:
                ver = np.lib.format.read_magic(f)
                if ver == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                else:
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            out.append((nm[:-4], tuple(shape), str(dtype)))
    return out


# ------------------------------------------------------------------------------------------------- reading
class GenreReading:
    """The label table + one song's GNR1 steps; `fraction` mirrors music-hub genre.rs (triangle +-1.5 s)."""
    SMOOTH_HALF_S = 1.5

    def __init__(self, labels, hop, patch, offset, idx, score):
        self.labels, self.hop, self.patch, self.offset = labels, hop, patch, offset
        self.idx, self.score = idx, score
        self.n, self.k = idx.shape

    def duration(self):
        return self.offset + (self.n - 1) * self.hop + self.patch

    def mask(self, entries):
        m = np.zeros(len(self.labels), bool)
        for i in entries:
            m[i] = True
        return m

    def _window(self, t):
        x = min(max((t - self.offset - self.patch / 2.0) / self.hop, 0.0), float(self.n - 1))
        h = max(self.SMOOTH_HALF_S / self.hop, 0.5)
        k0 = int(max(math.ceil(x - h), 0))
        k1 = int(min(math.floor(x + h), self.n - 1))
        any_ = False
        for k in range(k0, k1 + 1):
            w = 1.0 - abs(k - x) / h
            if w > 0.0:
                any_ = True
                yield k, w
        if not any_:
            yield int(round(x)), 1.0

    def fraction(self, m, t):
        num = den = 0.0
        for k, w in self._window(t):
            sc = self.score[k].astype(np.float64) * w
            den += float(sc.sum())
            num += float(sc[m[self.idx[k]]].sum())
        return None if den <= 0.0 else min(max(num / den, 0.0), 1.0)

    def step_share(self, m):
        """Per-step share without the triangle (the whole-song statistics use this grid)."""
        tot = self.score.astype(np.float64).sum(1)
        out = np.zeros(self.n)
        for k in range(self.n):
            if tot[k] > 0:
                out[k] = float(self.score[k][m[self.idx[k]]].astype(np.float64).sum()) / tot[k]
        return out


def _genre_labels(store, stem):
    p = store.path(stem)
    if p is None:
        raise ReadError(f"no genre side file (tried {', '.join(store.tried(stem))})")
    lab = os.path.join(os.path.dirname(p), "labels.json")
    if not os.path.isfile(lab):
        raise ReadError(f"{lab} is missing (the 400 style names)")
    classes = json.load(open(lab)).get("classes") or []
    return p, classes


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _genre_entries(word, classes):
    """One selector word -> [style indices]. Exact name, any case, source slug, or 'Family---*' / 'genre.family'."""
    w = word.strip()
    by = {c: i for i, c in enumerate(classes)}
    low = {c.lower(): i for i, c in enumerate(classes)}
    if w in by:
        return [by[w]]
    if w.lower() in low:
        return [low[w.lower()]]
    sl = w[len("genre."):] if w.startswith("genre.") else w
    slugs = {_slug(c): i for i, c in enumerate(classes)}
    if sl in slugs:
        return [slugs[sl]]
    fam = None
    if w.endswith("---*") or w.endswith("---"):
        fam = w[:-4] if w.endswith("---*") else w[:-3]
    elif w.startswith("genre."):
        fam = w[len("genre."):]
    if fam is not None:
        fam = fam.strip()
        out = [i for i, c in enumerate(classes) if c.split("---")[0].lower() == fam.lower() or _slug(c.split("---")[0]) == _slug(fam)]
        if out:
            return out
        fams = sorted({c.split("---")[0] for c in classes})
        hint = did_you_mean(fam, fams)
        raise ReadError(f"genre family '{fam}' does not exist" + (f" (did you mean '{hint}---*'?)" if hint else
                                                                  f" (families: {', '.join(fams)})"))
    style_part = w.rsplit("---", 1)[-1]
    near = [c for c in classes if c.rsplit("---", 1)[-1].lower() == style_part.lower()]
    hint = near[0] if near else did_you_mean(w, classes)
    raise ReadError(f"genre style '{w}' is not in the label list"
                    + (f" (did you mean '{hint}'?)" if hint else "")
                    + "; write 'Genre---Style', a family as 'Rock---*', or a slug like rock_death_metal")


class ReadSeries:
    """The native series behind one declaration: rows x steps (rows = 1 for a plain array), float64."""
    __slots__ = ("rows", "n", "rate", "offset", "data", "genre", "mask", "label")

    def __init__(self, rows, n, rate, offset, data, genre=None, mask=None, label=""):
        self.rows, self.n, self.rate, self.offset = rows, n, rate, offset
        self.data, self.genre, self.mask, self.label = data, genre, mask, label


def _pack_default_rate(name):
    if name.startswith(("loud200_", "bands200")):
        return 200.0
    return 60.0


class ReadBinds:
    """Everything a READ declaration needs from ONE song, prepared off the render thread."""

    def __init__(self):
        self.values = []        # per decl: native series (ReadSeries)
        self.stats = []         # per decl: precomputed whole-song value when stat != 'at'
        self.state = []         # per decl: (last value, last t) for smoothing
        self.known = []         # per decl: 2 / 0
        self.bi = None          # the pack's beat map (at beat)


class ReadLayer:
    """The renderer-side reader. `decls` come from the shader's `// READ` lines; `pack_arrays()` tells the pack
    loader which arrays to inflate; `eval(t)` returns the uniforms of this frame."""

    def __init__(self, sources=None, log=None, nm=None):
        self.nm = nm or names()
        self.log = log or (lambda m: print(m, file=sys.stderr))
        self.stores = read_stores()
        self.decls, self.errors = parse_reads(sources or [])
        self.pack_needed = frozenset(d.array for d in self.decls if d.kind == "pack")
        self.binds = None
        self.stem = None
        for e in self.errors:
            self.log("SongInput read " + e)

    def pack_arrays(self):
        return self.pack_needed

    # ------------------------------------------------------------------ attach (uniform discovery)
    def names(self):
        out = []
        for d in self.decls:
            out.append((d.name, d.floats))
            out.append((d.known_name(), 1))
        return out

    # ------------------------------------------------------------------ prepare (loader thread)
    def prepare(self, pack):
        self.stem = pack.stem
        self.binds = ReadBinds()
        self.binds.bi = pack.bi
        for d in self.decls:
            try:
                self._prepare_one(d, pack, self.binds)
            except ReadError as e:
                self.binds.values.append(None)
                self.binds.stats.append(None)
                self.binds.state.append([0.0, None])
                self.binds.known.append(0)
                self.log(f"SongInput read {d.name}: {e}")
        self.log(f"SongInput read prepared {len(self.decls)} declarations for {pack.stem}")

    def _prepare_one(self, d, pack, b):
        ser = self._load_series(d, pack)
        b.values.append(ser)
        b.known.append(2)
        b.state.append([0.0, None])
        if d.stat != "at":
            b.stats.append(self._stat(d, ser))
        else:
            b.stats.append(None)

    def _load_series(self, d, pack):
        if d.kind == "pack":
            name = d.array
            if name not in pack.read_arrays:
                raise ReadError(self._pack_missing(pack, name))
            a = pack.read_arrays[name]
            rate = d.rate or (1.0 / d.hop if d.hop else _pack_default_rate(name))
            return self._series_from_array(d, a, rate)
        if d.kind == "store":
            store = self.stores.get(d.store)
            p = store.path(pack.stem)
            if p is None:
                raise ReadError(f"store '{d.store}': no file for '{pack.stem}' (tried "
                                f"{', '.join(store.tried(pack.stem))})")
            fmt = store.format
            if fmt == "gnr1":
                raise ReadError(f"store '{d.store}' is a genre store; write genre \"<list>\"")
            if fmt == "emb1":
                hop, patch, offset, dim, a, mean = parse_emb(p)
                if d.array == "emb":
                    return self._series_from_array(d, a.T, d.rate or (1.0 / d.hop if d.hop else 1.0 / hop), offset)
                if d.array == "emb_mean" and mean is not None:
                    return ReadSeries(1, 1, 1.0, 0.0, mean.reshape(1, -1))
                if d.array == "hop":
                    return ReadSeries(1, 1, 1.0, 0.0, np.array([[hop]]))
                raise ReadError(f"store 'emb' exposes emb, emb_mean, hop (asked for '{d.array}')")
            if fmt == "npz":
                with np.load(p) as z:
                    if d.array not in z.files:
                        raise ReadError(f"{p}: no array '{d.array}' (has: {', '.join(z.files)})")
                    a = np.asarray(z[d.array], np.float64)
                return self._series_from_array(d, a, d.rate or (1.0 / d.hop if d.hop else 60.0))
            raise ReadError(f"store '{d.store}': format '{fmt}' is not readable (emb1, gnr1, npz)")
        # genre
        store = self.stores.get("genre")
        p, classes = _genre_labels(store, pack.stem)
        try:
            entries = []
            for word in d.genre.split("|"):
                entries.extend(_genre_entries(word, classes))
        except ReadError as e:
            raise ReadError(f"{e} (style list: {d.genre})")
        hop, patch, offset, idx, sc = parse_gnr(p)
        g = GenreReading(classes, hop, patch, offset, idx, sc)
        st = g.step_share(g.mask(entries))
        # the whole-song statistics use the per-step shares; `at t` uses the hub's triangle
        return ReadSeries(1, g.n, 1.0 / hop, offset, st.reshape(1, -1), genre=g, mask=g.mask(entries))

    @staticmethod
    def _pack_missing(pack, name):
        avail = sorted(pack.files - {"meta_json", "provenance_json"})
        hint = did_you_mean(name, avail)
        return (f"the pack has no array '{name}'"
                + (f" (did you mean '{hint}'?)" if hint else "")
                + ". Available: " + ", ".join(avail))

    def _series_from_array(self, d, a, rate, offset=0.0):
        a = np.asarray(a, np.float64)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        elif a.ndim == 1:
            a = a.reshape(1, -1)
        elif a.ndim > 2:
            a = a.reshape(-1, a.shape[-1])
        rows, n = a.shape
        if d.first >= 0:
            if d.last >= rows:
                raise ReadError(f"'{d.array}' has {rows} rows; rows {d.first}..{d.last} do not exist")
            a = a[d.first:d.last + 1]
            rows = a.shape[0]
        elif d.floats > 1:
            if rows < d.floats:
                raise ReadError(f"'{d.type}' needs {d.floats} rows of '{d.array}', which has {rows}")
            a = a[:d.floats]
            rows = d.floats
        if d.floats > 1 and rows != d.floats:
            raise ReadError(f"'{d.type}' needs exactly {d.floats} rows, the selection has {rows}")
        if d.dot is not None:
            vec = self._load_dot(d)
            if len(vec) != rows:
                raise ReadError(f"dot vector '{d.dot[0]}' has {len(vec)} numbers, '{d.array}' has {rows} rows")
            a = (a * vec[:, None]).sum(0, keepdims=True)
        return ReadSeries(a.shape[0], a.shape[1], rate, offset, a)

    def _load_dot(self, d):
        path, key = d.dot
        if path.endswith(".npz"):
            with np.load(path) as z:
                if key is None:
                    keys = [k for k in z.files if k != "pos"]
                    key = keys[0] if keys else None
                if key is None or key not in z.files:
                    raise ReadError(f"{path}: no array '{key}' (has: {', '.join(z.files)})")
                v = np.asarray(z[key], np.float64).reshape(-1)
        elif path.endswith((".f32", ".bin")):
            v = np.fromfile(path, dtype="<f4").astype(np.float64)
        elif path.endswith(".f16"):
            v = np.fromfile(path, dtype="<f2").astype(np.float64)
        else:
            raise ReadError(f"dot file '{path}': unknown format (npz, f32, f16)")
        if v.size == 0:
            raise ReadError(f"{path}: empty")
        return v

    # ------------------------------------------------------------------ per frame
    def eval(self, t):
        """-> {name: float | tuple, name_known: float} for this frame. t None = no cache (known 0)."""
        out = {}
        b = self.binds
        for i, d in enumerate(self.decls):
            ser = b.values[i] if b is not None else None
            if ser is None or t is None:
                out[d.name] = (0.0,) * d.floats if d.floats > 1 else 0.0
                out[d.known_name()] = 0.0
                continue
            try:
                if d.stat != "at":
                    v = b.stats[i]
                else:
                    raw = self._sample(d, ser, t)
                    if raw is None:
                        out[d.name] = (0.0,) * d.floats if d.floats > 1 else 0.0
                        out[d.known_name()] = 0.0
                        continue
                    v = self._affine(d, raw)
                    if v is None:
                        out[d.name] = (0.0,) * d.floats if d.floats > 1 else 0.0
                        out[d.known_name()] = 0.0
                        continue
                if d.smooth and d.stat == "at":
                    st = b.state[i]
                    if st[1] is None or t < st[1]:
                        st[0] = v
                    else:
                        a = 1.0 - math.exp(-max(t - st[1], 0.0) / d.smooth)
                        st[0] = st[0] + a * (v - st[0])
                    st[1] = t
                    v = st[0]
                if isinstance(v, tuple):
                    out[d.name] = tuple(float(x) for x in v)
                else:
                    out[d.name] = float(v)
                out[d.known_name()] = 2.0
            except Exception as e:                       # never take the frame down
                out[d.name] = (0.0,) * d.floats if d.floats > 1 else 0.0
                out[d.known_name()] = 0.0
                self.log(f"SongInput read {d.name}: {e}")
        return out

    def _sample(self, d, ser, t):
        if t < 0:
            return None
        if ser.genre is not None:
            return ser.genre.fraction(ser.mask, t)
        if d.at_beat:
            x = float(self.binds.bi(t)) + d.at_offset
        else:
            x = (t + d.at_offset - ser.offset) * ser.rate
        n = ser.n
        if n == 0:
            return None
        if x < 0:
            x = 0.0
        if x >= n - 1:
            x = float(n - 1)
        k = int(math.floor(x))
        if k >= n - 1:
            v = ser.data[:, n - 1]
        else:
            f = x - k
            v = ser.data[:, k] + f * (ser.data[:, k + 1] - ser.data[:, k])
        return float(v[0]) if ser.rows == 1 else tuple(float(y) for y in v)

    def _stat(self, d, ser):
        """The whole-song statistic IN THE VALUE THE SHADER SEES: the affine (monotone) is applied first, so `p10`
        means the 10th percentile of the declared value. A negative scale (e.g. the calm->heavy axis) then reads
        naturally: p10 = calm end, p90 = heavy end."""
        a = ser.data
        if ser.rows > 1:
            raise ReadError(f"'{d.type}' with a whole-song statistic needs a dot (a statistic of one value)")
        v = np.sort(a[0])
        neg = d.scale < 0
        if d.stat == "mean":
            x = float(v.mean())
        elif d.stat == "min":
            x = float(v.max() if neg else v.min())
        elif d.stat == "max":
            x = float(v.min() if neg else v.max())
        else:
            q = 100.0 - d.pct if neg else d.pct
            pos = (len(v) - 1) * (q / 100.0)
            lo = int(math.floor(pos))
            if lo >= len(v) - 1:
                x = float(v[-1])
            else:
                x = float(v[lo]) + (pos - lo) * float(v[lo + 1] - v[lo])
        return self._affine(d, x)

    def _affine(self, d, v):
        if isinstance(v, tuple):
            v = tuple(x * d.scale + d.offset for x in v)
            if d.clamp is not None:
                v = tuple(min(max(x, d.clamp[0]), d.clamp[1]) for x in v)
            return v
        v = v * d.scale + d.offset
        if d.clamp is not None:
            v = min(max(v, d.clamp[0]), d.clamp[1])
        return v


def shader_units(path):
    """The compilation units of a shader path (single .glsl, or a .mp folder's common + passes)."""
    if os.path.isdir(path):
        out = []
        c = os.path.join(path, "common.glsl")
        if os.path.isfile(c):
            out.append(open(c).read())
        for f in sorted(os.listdir(path)):
            if f.endswith((".glsl", ".comp")) and f != "common.glsl":
                out.append(open(os.path.join(path, f)).read())
        # 2026-11-28: kernels a shader keeps in a sub-folder count too (ember_merge*: phone/ctrl.comp holds its
        # song inputs and its // READ lines; without this the reader saw 0 declarations there). Old versions,
        # previews and caches are not part of the running shader.
        for sub in sorted(os.listdir(path)):
            d = os.path.join(path, sub)
            if not os.path.isdir(d) or sub in ("versions", "preview", "__pycache__", "world") or sub.startswith("."):
                continue
            for f in sorted(os.listdir(d)):
                if f.endswith((".glsl", ".comp")):
                    out.append(open(os.path.join(d, f)).read())
        return out
    return [open(path).read()]


def read_list(pack_path, stores=None):
    """The `--list` aid: every readable array of one pack with shape, rate and a sample value."""
    stores = stores or read_stores()
    stem = os.path.basename(pack_path)[:-4] if pack_path.endswith(".npz") else os.path.basename(pack_path)
    lines = [f"READ LIST {stem}"]
    with pack_codec.open_pack(pack_path) as z:
        for name in sorted(z.files):
            if name in ("meta_json", "provenance_json"):
                continue
            a = z[name]
            if a.ndim == 0:
                rate, sample = "-", float(a)
            elif a.ndim == 1:
                rate = f"{_pack_default_rate(name):g} Hz"
                sample = float(a[len(a) // 2]) if len(a) else 0.0
            else:
                rate = f"{_pack_default_rate(name):g} Hz"
                sample = (float(a[a.shape[0] // 2, a.shape[-1] // 2])
                          if a.shape[0] and a.shape[-1] else 0.0)
            lines.append(f"  pack.{name:40s} {str(tuple(a.shape)):16s} {str(a.dtype):8s} {rate:8s} {sample:.6g}")
    for nm, st in stores.stores.items():
        p = st.path(stem)
        if p is None:
            lines.append(f"  {nm}.*: no file (tried {', '.join(st.tried(stem))})")
            continue
        lines.append(f"  {nm}: {p} ({st.format})")
        try:
            if st.format == "emb1":
                hop, patch, offset, dim, a, mean = parse_emb(p)
                t0 = offset + (a.shape[0] // 2) * hop
                lines.append(f"    {nm}.emb{'':35s} {str(a.shape):16s} f16->f64 {1.0 / hop:.4g} Hz  "
                             f"{a[a.shape[0] // 2, 0]:.6g} (t={t0:.3f})")
                lines.append(f"    {nm}.hop{'':35s} (1,)             scalar   -        {hop:.6g}")
                if mean is not None:
                    lines.append(f"    {nm}.emb_mean{'':30s} {str(mean.shape):16s} f32      -        {mean[0]:.6g}")
            elif st.format == "gnr1":
                hop, patch, offset, idx, sc = parse_gnr(p)
                k = sc.shape[0] // 2
                lines.append(f"    genre  steps {sc.shape[0]} x {sc.shape[1]} hop {hop:.3f} s patch {patch:.3f} s; "
                             f"step {k}: " + ", ".join(f"#{int(idx[k, j])}={int(sc[k, j])}" for j in range(4)))
        except ReadError as e:
            lines.append(f"    error {e}")
    dirs = ", ".join(os.path.expanduser(d) for d in READ_DOT_DIRS)
    lines.append(f"  dot files: {dirs}")
    return lines


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="song_inputs.py: validate song_* names, list a pack, run // READ lines")
    ap.add_argument("paths", nargs="*", help="shader files / .mp folders to validate")
    ap.add_argument("--list", metavar="PACK", help="every readable array of one pack (path or stem)")
    ap.add_argument("--reads", metavar="SHADER", help="print a shader's // READ declarations")
    ap.add_argument("--read-pack", metavar="PACK", help="with --reads: prepare that pack (path or stem)")
    ap.add_argument("--times", default="0,60,120", help="with --reads --read-pack: song times (s), comma separated")
    a = ap.parse_args()
    nm = names()
    print(nm.log_line(), file=sys.stderr)
    if a.list:
        pp = a.list if os.path.isfile(a.list) else os.path.join(FEATURES_V2_DIR, a.list + ".npz")
        print("\n".join(read_list(pp)))
    if a.reads:
        layer = ReadLayer(shader_units(a.reads))
        for d in layer.decls:
            print(f"  {d.name:24s} {d.type:5s}  {d.describe()}")
        if a.read_pack:
            pp = a.read_pack if os.path.isfile(a.read_pack) else os.path.join(FEATURES_V2_DIR, a.read_pack + ".npz")
            pk = Pack(pp, nm, need=frozenset(), read_arrays=layer.pack_arrays())
            layer.prepare(pk)
            for t in [float(x) for x in a.times.split(",") if x.strip()]:
                U = layer.eval(t)
                vals = {k: v for k, v in U.items()}
                print(f"  t={t:8.3f}  " + "  ".join(
                    f"{d.name}={'(' + ', '.join(f'{x:.6f}' for x in vals[d.name]) + ')' if d.floats > 1 else f'{vals[d.name]:.6f}'}"
                    f"/{vals[d.known_name()]:.0f}" for d in layer.decls))
        for e in layer.errors:
            print("  error " + e, file=sys.stderr)
        if not a.paths and not a.list:
            raise SystemExit(0)
    for p in a.paths:
        units = shader_units(p)
        errs = validate(units, nm)
        print(p, "OK" if not errs else "\n  " + "\n  ".join(errs))
