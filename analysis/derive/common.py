"""Shared bits of the L2/L3 derive workers (2026-11-18): song id <-> original file, stem paths, claims."""
import hashlib, os, subprocess, time
import numpy as np
WORK = os.path.expanduser(os.environ.get("SONGPACK_WORK", "~/stems-work"))   # songpack.py sets its own work dir
STEMS = os.path.join(WORK, "stems")              # NVMe (2026-11-18: HDD = iowait 30-60 % with 8 workers)
DERIVED = os.path.join(WORK, "derived")
ONCE = os.environ.get("DERIVE_ONCE") == "1"      # 2026-12-11 songpack.py: a worker stops after a pass with nothing to do
SR = 44100
SOURCES = ("drums", "bass", "other", "vocals", "guitar", "piano")
PITCHED = ("bass", "other", "vocals", "guitar", "piano")

def id_of(path):
    return hashlib.sha1(os.path.realpath(path).encode()).hexdigest()[:16]

def idmap():
    m = {}
    for man in (os.path.join(WORK, "manifest.tsv"), os.path.join(WORK, "next", "manifest_next.tsv")):
        if os.path.exists(man):
            for l in open(man):
                p = l.rstrip("\n").split("\t", 3)
                if len(p) == 4:
                    m[p[1]] = p[3]
    for nf in (os.path.join(WORK, "next", "next_files.txt"), os.path.join(WORK, "rest_files.txt")):
        if os.path.exists(nf):
            for l in open(nf):
                p = l.strip()
                if p:
                    m.setdefault(id_of(p), p)
    return m

def excluded():
    f = os.path.join(WORK, "excluded_ids.txt")     # user-dropped (non-music), 2026-11-18
    return set(open(f).read().split()) if os.path.exists(f) else set()

def only_ids():
    """DERIVE_ONLY=<file of ids> (2026-11-26, album backfill tools/album_fill.py): a worker started with it works ONLY
    these ids. The file is re-read on every pass (the backfill appends one album at a time). Unset = all songs."""
    f = os.environ.get("DERIVE_ONLY")
    if not f:
        return None
    try:
        return set(open(f).read().split())
    except OSError:
        return set()

def ready_songs():
    """song ids whose 6 stems + meta are fully present locally (minus excluded_ids.txt; only DERIVE_ONLY's if set)."""
    ex = excluded()
    only = only_ids()
    out = []
    names = sorted(os.listdir(STEMS)) if os.path.isdir(STEMS) else []
    if only is not None:
        names = [i for i in names if i in only]
    for i in names:
        d = os.path.join(STEMS, i)
        if i not in ex and os.path.exists(os.path.join(d, "meta.json")) and all(
                os.path.exists(os.path.join(d, s + ".opus")) and os.path.getsize(os.path.join(d, s + ".opus")) > 1024
                for s in SOURCES):       # > 1 KB: 2026-11-18 an aborted fetch left 0-byte stems that looped the workers
            out.append(i)
    return out

def decode(path, channels=1):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", str(channels), "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True).stdout
    if not raw:
        return None
    x = np.frombuffer(raw, dtype=np.float32)
    return x.reshape(-1, channels).T.copy() if channels > 1 else x.copy()

def claim(i, tag):
    """atomic per-song claim (mkdir); True = ours. Done markers are files <tag>.done."""
    d = os.path.join(DERIVED, i)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, tag + ".done")):
        return False
    c = os.path.join(d, "." + tag + ".claim")
    try:
        os.mkdir(c)
        return True
    except FileExistsError:
        # a claim older than 1 h without a result = its worker died (OOM, restart): take it over
        try:
            if time.time() - os.stat(c).st_mtime > 3600:
                os.utime(c)
                return True
        except OSError:
            pass
        return False

def seconds(i):
    import json
    try:
        return json.load(open(os.path.join(STEMS, i, "meta.json")))["samples"] / SR
    except Exception:
        return 0.0

def done(i, tag):
    d = os.path.join(DERIVED, i)
    open(os.path.join(d, tag + ".done"), "w").close()
