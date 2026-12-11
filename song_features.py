"""Song -> offline analysis (analysis/analyze.py output) lookup, shared by
beat_session.py (beat steering) and music_state.py (the music-state uniforms).
scope.md 2026-10-11 "song cache in shaders: ONE live-capable interface".

Index = table song_features in tracks.db:
    src      the analysed audio file's path (UNIQUE)
    npz      the analysis file
    version  analyze.py ANALYSIS_VERSION
    yt       the YouTube id written into the file (comment=yt:<id>), or NULL
A playing song's key resolves through:
    file:<url-encoded path>  -> src (VLC plays the same files)
    any other key            -> its track in track_keys -> that track's yt:<id>
                                keys -> yt, and its file: keys -> src
    no exact hit (2026-12-04) -> by name: artist / title / duration (song_match.py, the phone's SongIndex rules,
                                SONG_INPUT_SPEC.md A.7). A CONFIDENT name hit is written back as an alias in
                                track_keys (the key joins the pack's track), so it is exact next time and the
                                nightly phone index export carries it.
Indexing is idempotent; analyze.py indexes each song it saves, and
`python3 song_features.py` (re)indexes the whole features folder.
"""

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.parse import quote, unquote

import numpy as np

import song_match

FEATURES_DIR = os.path.expanduser("~/.local/share/shader-backdrop/features")
DB_PATH = os.path.expanduser("~/.local/share/shader-backdrop/tracks.db")
# Marker files <basename(src)>.notmusic (talk / news / never-asked-for search hits: no song) in the shuffle's folder
# (same naming as ~/bin/shader-music build_list, music-queue-bridge ignored()). A .notmusic pack is never resolved
# (exact or by name) and never in the phone song index (2026-12-04). The user's thumb-down marker .excluded is for the
# SHUFFLE only (owner 2026-12-04): a thumbed-down song still resolves and is still exported.
NOT_MUSIC_DIR = os.path.expanduser(os.environ.get("SHADER_NOT_MUSIC_DIR",
                                                  "~/.local/share/shader-backdrop/not_music"))
NOT_MUSIC_SUFFIXES = (".notmusic",)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS song_features (
    src     TEXT PRIMARY KEY,
    npz     TEXT NOT NULL,
    version INTEGER,
    yt      TEXT,
    added   REAL
);
CREATE INDEX IF NOT EXISTS ix_song_features_yt ON song_features(yt);
-- 2026-12-04: the analysed audio's duration per analysis file, for the name match's duration check (reading it
-- from each npz is ~2 ms; 18k packs). Filled by index_json, the phone index export and `song_features.py --durations`.
CREATE TABLE IF NOT EXISTS pack_meta (
    npz        TEXT PRIMARY KEY,
    duration_s REAL
);
"""


def connect(path=DB_PATH):
    db = sqlite3.connect(path, timeout=5.0)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(_SCHEMA)
    return db


def _yt_of(src):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags=comment",
             "-of", "default=nw=1:nk=1", src],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out[3:] if out.startswith("yt:") else None


def index_json(db, json_path):
    """Index one analysis (its .json next to the .npz)."""
    with open(json_path, encoding="utf-8") as f:
        meta = json.load(f)
    src = meta.get("source")
    npz = json_path[:-5] + ".npz"
    if not src or not os.path.exists(npz):
        return False
    db.execute("INSERT OR REPLACE INTO song_features (src, npz, version, yt, added) "
               "VALUES (?, ?, ?, ?, ?)",
               (src, npz, meta.get("version"), _yt_of(src), time.time()))
    if meta.get("duration_s"):
        set_duration(db, npz, meta["duration_s"])
    db.commit()
    return True


def set_duration(db, npz, duration_s):
    db.execute("INSERT OR REPLACE INTO pack_meta (npz, duration_s) VALUES (?, ?)", (npz, float(duration_s)))


def fill_durations(db, verbose=False, limit=None):
    """pack_meta rows for every analysis that has none (reads meta_json of each; at most `limit`)."""
    rows = db.execute("""SELECT f.npz FROM song_features f LEFT JOIN pack_meta m ON m.npz = f.npz
                         WHERE m.npz IS NULL""" + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    n = 0
    for (npz,) in rows:
        try:
            with np.load(npz) as z:
                set_duration(db, npz, json.loads(bytes(z["meta_json"]))["duration_s"])
            n += 1
        except Exception as e:                               # noqa: BLE001
            if verbose:
                print(f"durations: skip {npz}: {e}", file=sys.stderr)
        if n % 500 == 0:
            db.commit()
    db.commit()
    return n


def track_identity(db, src, yt):
    """(artist, title, keys) of one analysed song -- the phone song index's naming (beatmaps-sync-pixel) and the
    desktop name match use this ONE helper. keys = file:<quote(src)>, then every key of the song's track: found by
    its yt:<id>, else by that file key (an alias made by the name match for a file-only pack)."""
    artist = title = None
    fkey = "file:" + quote(src)
    keys = [fkey]
    tid = None
    if yt:
        r = db.execute("""SELECT t.id, t.artist, t.title FROM track_keys k JOIN tracks t ON t.id = k.track_id
                          WHERE k.key = ? LIMIT 1""", ("yt:" + yt,)).fetchone()
        if r:
            tid, artist, title = r
        elif "yt:" + yt not in keys:
            keys.append("yt:" + yt)
    else:
        r = db.execute("SELECT track_id FROM track_keys WHERE key = ?", (fkey,)).fetchone()
        if r:
            tid = r[0]
    if tid is not None:
        keys += [k for (k,) in db.execute("SELECT key FROM track_keys WHERE track_id = ?", (tid,))
                 if k not in keys]
    if not title:                                    # local file: <artist folder>/<title>.<ext>
        artist = os.path.basename(os.path.dirname(src))
        title = os.path.splitext(os.path.basename(src))[0]
    return artist or "", title or "", keys


_NM = {"sig": None, "names": frozenset()}


def _not_music_names():
    """The marker file names in NOT_MUSIC_DIR (re-listed when the folder changes)."""
    try:
        sig = os.stat(NOT_MUSIC_DIR).st_mtime_ns
    except OSError:
        return frozenset()
    if _NM["sig"] != sig:
        try:
            _NM["names"] = frozenset(os.listdir(NOT_MUSIC_DIR))
        except OSError:
            _NM["names"] = frozenset()
        _NM["sig"] = sig
    return _NM["names"]


def not_music(src):
    """True when the pack of `src` has a .notmusic marker (thumb-down .excluded does not count: shuffle only)."""
    names = _not_music_names()
    b = os.path.basename(src or "")
    return bool(names) and any(b + s in names for s in NOT_MUSIC_SUFFIXES)


def _exact(db, key):
    """npz for an exact key (file: src, yt: id, or any key's track -> its yt: / file: keys), or None."""
    if key.startswith("file:"):
        src = unquote(key[5:])
        row = db.execute("SELECT npz FROM song_features WHERE src = ?", (src,)).fetchone()
        return row[0] if row and not not_music(src) else None
    ids = [key[3:]] if key.startswith("yt:") else []
    srcs = []
    try:
        for (k,) in db.execute(
                """SELECT k2.key FROM track_keys k1 JOIN track_keys k2
                   ON k2.track_id = k1.track_id
                   WHERE k1.key = ? AND (k2.key LIKE 'yt:%' OR k2.key LIKE 'file:%')""", (key,)):
            (ids if k.startswith("yt:") else srcs).append(k[3:] if k.startswith("yt:") else unquote(k[5:]))
    except sqlite3.Error:
        pass
    for vid in ids:
        for src, npz in db.execute("SELECT src, npz FROM song_features WHERE yt = ? ORDER BY added DESC",
                                   (vid,)).fetchall():
            if not not_music(src):
                return npz
    for src in srcs:
        row = db.execute("SELECT npz FROM song_features WHERE src = ?", (src,)).fetchone()
        if row and not not_music(src):
            return row[0]
    return None


# ---------------------------------------------------------------------------------------------- name fallback
_NAMES_LOCK = threading.Lock()
_NAMES = {"sig": None, "index": None}
NAME_KEYS = ("yt:", "meta:")            # streaming keys only: a local file is exact or not ours


def _names_sig(db):
    a = db.execute("SELECT COUNT(*), MAX(added) FROM song_features").fetchone()
    try:
        b = db.execute("SELECT COUNT(*) FROM track_keys").fetchone()
    except sqlite3.Error:
        b = (0,)
    c = db.execute("SELECT COUNT(*) FROM pack_meta").fetchone()
    f = db.execute("PRAGMA database_list").fetchone()
    return (f[2] if f else "", a[0], a[1], b[0], c[0], _not_music_names())


def name_index(db, v2_only=False):
    """song_match.NameIndex over every analysis, in the phone index's order (ORDER BY src), without the packs
    marked not-music (not_music()). Cached per process until song_features / track_keys / pack_meta /
    the markers change."""
    sig = _names_sig(db) + (v2_only,)
    with _NAMES_LOCK:
        if _NAMES["sig"] == sig and _NAMES["index"] is not None:
            return _NAMES["index"]
    try:
        if fill_durations(db, limit=300):                # new packs since the last build (~2 ms each)
            sig = _names_sig(db) + (v2_only,)
    except sqlite3.Error:
        pass
    dur = dict(db.execute("SELECT npz, duration_s FROM pack_meta"))
    entries = []
    for src, npz, yt in db.execute("SELECT src, npz, yt FROM song_features ORDER BY src").fetchall():
        if (v2_only and "/features_v2/" not in npz) or not_music(src):
            continue
        try:
            artist, title, keys = track_identity(db, src, yt)
        except sqlite3.Error:
            artist, title, keys = "", os.path.splitext(os.path.basename(src))[0], ["file:" + quote(src)]
        entries.append(song_match.Entry(len(entries), artist, title, dur.get(npz, 0.0), npz, keys,
                                        ref=(src, yt)))
    idx = song_match.NameIndex(entries)
    with _NAMES_LOCK:
        _NAMES["sig"], _NAMES["index"] = sig, idx
    return idx


def _meta_of(db, key, track):
    """(artist, title, duration_s) for a key: the nowplaying track dict, else what tracks / a meta: key know."""
    if track:
        return track.get("artist") or "", track.get("title") or "", float(track.get("duration_s") or 0.0)
    if key.startswith("meta:"):
        p = key[5:].split("|")
        if len(p) >= 3:
            try:
                d = int(p[-1]) / 1e6 if p[-1] else 0.0
            except ValueError:
                d = 0.0
            return "|".join(p[:-2]) if len(p) > 3 else p[0], p[-2], d
    try:
        r = db.execute("""SELECT t.artist, t.title, t.duration_s FROM track_keys k JOIN tracks t ON t.id = k.track_id
                          WHERE k.key = ?""", (key,)).fetchone()
    except sqlite3.Error:
        r = None
    return (r[0] or "", r[1] or "", float(r[2] or 0.0)) if r else ("", "", 0.0)


def alias(db, key, entry, track=None, source="name-match"):
    """Point `key` at the track of the pack `entry` (song_match.Entry from name_index). Creates the pack's track
    when it has none (a file-only pack). Moves the key if it already sat on its own (pack-less) track."""
    src, yt = entry.ref
    now = time.time()
    tid = None
    for k in (["yt:" + yt] if yt else []) + ["file:" + quote(src)]:
        r = db.execute("SELECT track_id FROM track_keys WHERE key = ?", (k,)).fetchone()
        if r:
            tid = r[0]
            break
    if tid is None:
        cur = db.execute("""INSERT INTO tracks (title, artist, album, duration_s, first_seen, last_seen, play_count)
                            VALUES (?, ?, NULL, ?, ?, ?, 0)""",
                         (entry.title or None, entry.artist or None, entry.duration_s or None, now, now))
        tid = cur.lastrowid
        anchor = "yt:" + yt if yt else "file:" + quote(src)
        db.execute("INSERT OR IGNORE INTO track_keys (key, track_id, source, added) VALUES (?, ?, ?, ?)",
                   (anchor, tid, "pack", now))
    r = db.execute("SELECT track_id FROM track_keys WHERE key = ?", (key,)).fetchone()
    if r is None:
        db.execute("INSERT INTO track_keys (key, track_id, source, added) VALUES (?, ?, ?, ?)",
                   (key, tid, source, now))
    elif r[0] != tid:
        db.execute("UPDATE track_keys SET track_id = ?, source = ? WHERE key = ?", (tid, source, key))
    db.commit()
    return tid


# The last resolution, for the go signal (shader-go-signal, Rust + Python): it sends the resolved pack to the phone
# (~/.shader/shader_go_song.txt) so the phone needs neither the same key nor tonight's index. One line:
# key \t npz \t src \t how \t unix time \t title. Written by whichever process resolves first (renderer threads);
# a miss is published too (empty npz), and the go signal only takes a line whose key AND title are the playing ones
# (a stale browser url keeps one key across songs, 2026-12-04).
RESOLVED_PATH = os.environ.get("SHADER_SONG_RESOLVED", "/dev/shm/shader-song-resolved.tsv")
_last_published = [None]


def _publish(db, key, npz, how, src=None, title=""):
    if not key or key.startswith("replay:") or _last_published[0] == (key, npz, title):
        return
    try:
        if src is None and npz:
            r = db.execute("SELECT src FROM song_features WHERE npz = ?", (npz,)).fetchone()
            src = r[0] if r else ""
        clean = [str(x or "").replace("\t", " ").replace("\n", " ") for x in (key, npz, src, how)]
        tmp = f"{RESOLVED_PATH}.{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\t".join(clean) + f"\t{time.time():.3f}\t"
                    + str(title or "").replace("\t", " ").replace("\n", " ") + "\n")
        os.replace(tmp, RESOLVED_PATH)
        _last_published[0] = (key, npz, title)
    except (OSError, sqlite3.Error):
        pass


YTM_DAYS = os.path.expanduser("~/.local/share/shader-backdrop/ytmusic/days")
_YTM = {"sig": None, "titles": {}}


def _ytm_titles():
    """videoId -> {titles} from the scraped YT Music history (cached until a day file changes)."""
    try:
        files = sorted(os.listdir(YTM_DAYS))
        sig = tuple((f, os.path.getmtime(os.path.join(YTM_DAYS, f))) for f in files)
    except OSError:
        return {}
    with _NAMES_LOCK:
        if _YTM["sig"] == sig:
            return _YTM["titles"]
    titles = {}
    for f in files:
        try:
            with open(os.path.join(YTM_DAYS, f), encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("videoId") and r.get("title"):
                        titles.setdefault(r["videoId"], set()).add(r["title"])
        except OSError:
            pass
    with _NAMES_LOCK:
        _YTM["sig"], _YTM["titles"] = sig, titles
    return titles


def _same_title(a, b):
    """Same song title: equal, equal after cleaning, or one cleaned title contains the other (SongIndex.titleAgrees)."""
    ca, cb = song_match.norm(song_match.clean_title(a)), song_match.norm(song_match.clean_title(b))
    return song_match.norm(a) == song_match.norm(b) or ca == cb or song_match.contains_either(ca, cb)


def stale_yt(db, key, title):
    """True when `key` (yt:<id>) is known for ANOTHER title: the browser's url is stale (YT Music album / playlist
    autoplay keeps the FIRST video's url while the songs advance, 2026-12-04). Known = the YT Music history, and the
    title the key's own track was first stored with. Such a key is never trusted: no exact hit, no alias."""
    if not key.startswith("yt:") or not title:
        return False
    known = set(_ytm_titles().get(key[3:], ()))
    try:
        r = db.execute("""SELECT t.title FROM track_keys k JOIN tracks t ON t.id = k.track_id
                          WHERE k.key = ? AND k.source NOT IN ('name-match')""", (key,)).fetchone()
        if r and r[0]:
            known.add(r[0])
    except sqlite3.Error:
        pass
    return bool(known) and not any(_same_title(title, k) for k in known)


_LAST_META = {"key": None, "meta": None}          # the last key that was name-resolved and its (artist, title)


def _is_live_db(db):
    """Only resolutions against the live tracks.db reach the go signal (selftests use temp DBs)."""
    try:
        f = db.execute("PRAGMA database_list").fetchone()
        return bool(f and f[2]) and os.path.realpath(f[2]) == os.path.realpath(DB_PATH)
    except sqlite3.Error:
        return False


def resolve(db, key, track=None, write_alias=True, publish=True):
    """(npz or None, how) for a nowplaying key -- _resolve() + every outcome (misses too) published for the go
    signal with the playing title (publish=False: replays / tests)."""
    path, how = _resolve(db, key, track, write_alias)
    if publish and key and (_is_live_db(db) or os.environ.get("SHADER_SONG_RESOLVED")):
        title = (track or {}).get("title") or _meta_of(db, key, track)[1]
        _publish(db, key, path or "", how, None if path else "", title)
    return path, how


def _resolve(db, key, track=None, write_alias=True):
    """(npz or None, how) for a nowplaying key. how: 'exact', 'name', 'clean' (+ ' ambiguous' / ' unsure' when not
    aliased), or 'miss'. track = the nowplaying track dict (artist / title / duration_s), when the caller has it.
    A hit is published to RESOLVED_PATH for the go signal (publish=False: replays / tests)."""
    if not key:
        return None, "miss"
    stale = stale_yt(db, key, (track or {}).get("title"))
    path = None if stale else _exact(db, key)
    if path:
        return path, "exact"
    if not key.startswith(NAME_KEYS):
        return None, "miss"
    artist, title, dur = _meta_of(db, key, track)
    if not title:
        return None, "miss"
    if stale:                                         # the url is another song's: use the name, never alias it
        write_alias = False
    # 2026-12-04 race guard (nowplaying TRACK-CHANGE DEBOUNCE is the fix; this is the belt): a NEW key still
    # carrying the previous key's artist + title is the player mid-update, not this song -- never name-match it.
    meta = (artist, title)
    with _NAMES_LOCK:
        stale_meta = _LAST_META["key"] not in (None, key) and _LAST_META["meta"] == meta
        if not stale_meta:
            _LAST_META["key"], _LAST_META["meta"] = key, meta
    if stale_meta:
        return None, "miss (stale metadata: the previous track's title)"
    try:
        m = name_index(db).match(artist, title, dur)
    except sqlite3.Error:
        return None, "miss"
    if m.entry is None:
        return None, "miss"
    how = m.via + (" (stale url: not aliased)" if stale else "")
    # an alias is forever: it also needs the player's length, agreeing with the pack (max(2 s, 10 %))
    length_ok = dur > 0 and m.entry.duration_s > 0 and song_match.duration_ok(dur, m.entry.duration_s)
    if m.confident and not length_ok:
        how += " unsure(no length)" if dur <= 0 or m.entry.duration_s <= 0 else " unsure(length)"
    elif m.confident and write_alias:
        try:
            alias(db, key, m.entry, track)
        except sqlite3.Error as e:
            how += f" (alias failed: {e})"
    elif not m.confident:
        how += " ambiguous" if m.candidates > 1 else " unsure"
    return m.entry.pack, how


def lookup(db, key, track=None):
    """npz path for a nowplaying key, or None (exact key, then the name fallback; see resolve())."""
    return resolve(db, key, track)[0]


def playing_track(np_source, key):
    """The nowplaying track dict when `np_source` (nowplaying.NowPlaying) is on `key`, else None."""
    try:
        track, _ = np_source.current() if np_source is not None else (None, None)
    except Exception:                                        # noqa: BLE001
        return None
    return track if track is not None and track.get("key") == key else None


class Song:
    """The parts of one analysis the runtime needs, loaded once per song."""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        meta = json.loads(bytes(z["meta_json"]))
        self.path = npz_path
        self.fps = float(meta["fps"])
        self.duration = float(meta["duration_s"])
        self.bpb = int(meta.get("beats_per_bar", 4))
        # Phase-1 meter confidence (scope.md 2026-10-14); absent = legacy
        # analysis whose bpb is the old unreliable one, so treat as untrusted.
        self.meter_conf = float(meta.get("meter_conf", 0.0))
        self.beats = z["beats"].astype(np.float64)
        self.downbeats = z["downbeats"].astype(np.float64)
        # Per-bar map (meter_version >= 3): bar starts as beat indices + lock flags.
        self.bar_db_idx = (z["bar_db_idx"].astype(np.int64) if "bar_db_idx" in z.files
                           else None)
        self.bar_lock = (z["bar_lock"].astype(bool) if "bar_lock" in z.files else None)
        self.rel = {k: z["rel_" + k].astype(np.float32)
                    for k in ("energy", "weight", "density", "brightness", "pulse", "voice")}
        self.sections = meta["sections"]
        self.starts = np.array([s["start_s"] for s in self.sections])
        self.drops = np.array([e["t"] for e in meta["events"] if e["type"] == "drop"])
        self.builds = [(e["t"], e["until"]) for e in meta["events"] if e["type"] == "build"]

    def curve(self, name, t):
        a = self.rel[name]
        i = int(np.clip(t * self.fps, 0, len(a) - 1))
        return float(a[i])

    def section_at(self, t):
        return int(max(np.searchsorted(self.starts, t, side="right") - 1, 0))

    def beat_index_at(self, t):
        """Fractional beat index at song time t (beats before the first beat < 0)."""
        b = self.beats
        if t <= b[0]:
            return (t - b[0]) / max(b[1] - b[0], 1e-3)
        i = int(np.searchsorted(b, t, side="right") - 1)
        if i >= len(b) - 1:
            return (len(b) - 1) + (t - b[-1]) / max(b[-1] - b[-2], 1e-3)
        return i + (t - b[i]) / max(b[i + 1] - b[i], 1e-6)


def main():
    db = connect()
    if "--durations" in sys.argv[1:]:
        print(f"durations: {fill_durations(db, verbose=True)} filled")
        return
    n = 0
    for name in sorted(os.listdir(FEATURES_DIR)):
        if name.endswith(".json") and index_json(db, os.path.join(FEATURES_DIR, name)):
            n += 1
    linked = db.execute("SELECT COUNT(*) FROM song_features WHERE yt IS NOT NULL").fetchone()[0]
    print(f"indexed {n} analyses ({linked} with a YouTube id)")
    if len(sys.argv) > 1:
        print(sys.argv[1], "->", lookup(db, sys.argv[1]))


if __name__ == "__main__":
    main()
