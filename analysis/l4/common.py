"""l4 shared helpers (lead-owned, see CONTRACT.md): ids, paths, the stem->original time shift, atomic save, CLI loop."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util as _ilu          # derive/common.py under another name (both files are called common.py)
_s = _ilu.spec_from_file_location("derive_common", os.path.join(HERE, "..", "derive", "common.py"))
D = _ilu.module_from_spec(_s); _s.loader.exec_module(D)   # STEMS, DERIVED, SR, idmap(), excluded(), seconds()
DERIVED, STEMS = D.DERIVED, D.STEMS

def p(i, name):
    return os.path.join(DERIVED, i, name)

def has(i, *names):
    return all(os.path.exists(p(i, n)) for n in names)

def late_s(i):
    """seconds the STEM timeline runs late vs the original file (t_orig = t_stem - late_s); None = not measured."""
    try:
        return json.load(open(p(i, "offset.json")))["stems_late_samples"] / D.SR
    except Exception:
        return None

def mix_logits_on_stem_time(i):
    """beat_act mix_* logits: original time unless the Modal run made them (then they came from the .mka copy)."""
    return os.path.exists(p(i, "beats.modal"))

def all_ids():
    ex = D.excluded()
    return [i for i in sorted(os.listdir(DERIVED)) if i not in ex and os.path.isdir(os.path.join(DERIVED, i))]

def current(i, name, ver):
    f = p(i, name)
    if not os.path.exists(f):
        return False
    try:
        with np.load(f, allow_pickle=True) as z:
            return int(z["ver"]) == ver
    except Exception:
        return False

def save(i, name, ver, **arrays):
    f = p(i, name); tmp = f + ".tmp.npz"
    np.savez_compressed(tmp, ver=ver, **arrays)
    os.replace(tmp, f)

_JOB = {}

def _one(i):
    name, ver, compute = _JOB["name"], _JOB["ver"], _JOB["compute"]
    try:
        r = compute(i)
    except Exception as e:
        return i, "error: %s: %s" % (type(e).__name__, str(e)[:80])
    if isinstance(r, str):
        return i, r
    save(i, name, ver, **r); return i, "ok"

def run_cli(name, ver, compute, argv=None):
    """compute(id) -> dict of arrays, or a str = reason it was skipped. Handles --all/--ids/--workers/--force."""
    import argparse, collections
    ap = argparse.ArgumentParser(); ap.add_argument("ids", nargs="*"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--ids", dest="idfile"); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    ids = all_ids() if a.all else ([l.split()[0] for l in open(a.idfile) if l.strip()] if a.idfile else a.ids)
    todo = [i for i in ids if a.force or not current(i, name, ver)]
    why = collections.Counter(); t0 = time.time()
    _JOB.update(name=name, ver=ver, compute=compute)       # module level: fork workers inherit it (no pickling)
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            res = pool.imap_unordered(_one, todo, chunksize=4)
            for i, r in res:
                why[r] += 1
                if r.startswith("error"): print(i, r, flush=True)
    else:
        for i in todo:
            _, r = _one(i); why[r] += 1
            if r.startswith("error"): print(i, r, flush=True)
    print("%s: %d ids, %d todo, %.0f s -> %s" % (name, len(ids), len(todo), time.time() - t0, dict(why)), flush=True)
