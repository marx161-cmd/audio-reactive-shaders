#!/usr/bin/env python3
"""Index every v2 pack that has no song_features row yet, and switch v1 rows whose v2 pack now exists (2026-11-18,
operator: the rest of the library migrates into the cache bit by bit). Run after pack.py; system python3."""
import glob, json, os, sqlite3, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import song_features as SF
V2 = os.path.expanduser("~/.local/share/shader-backdrop/features_v2")
db = SF.connect(os.path.expanduser("~/.local/share/shader-backdrop/tracks.db"))   # creates the tables if new
db.execute("PRAGMA busy_timeout=60000")
rows = db.execute("select src, npz, version from song_features").fetchall()
sw = 0
for src, npz, ver in rows:
    f = os.path.join(V2, os.path.basename(npz))
    if ver != 2 and os.path.isfile(f) and os.path.isfile(f[:-4] + ".json"):
        db.execute("update song_features set npz=?, version=2 where src=?", (f, src)); sw += 1
db.commit()
have = {r[0] for r in rows}; new = 0
for j in sorted(glob.glob(V2 + "/*.json")):
    try:
        s = json.load(open(j)).get("source")
    except Exception:
        continue
    if s and s not in have and SF.index_json(db, j):
        new += 1; have.add(s)
print("index: %d new rows, %d switched to v2 -> %s" % (new, sw, db.execute(
    "select version, count(*) from song_features group by version").fetchall()), flush=True)
