#!/usr/bin/env python3
"""songpack.py -- one song (or a few) from its audio file to a v2 song pack, on this machine (2026-12-11).

The library pipeline (derive/ workers + l4/ layers, see derive/README.md and l4/pack.md) is built for thousands of
songs: long-running workers that claim songs from a shared work dir. This driver runs the same code for the songs you
name, each step once, then exits:

  1 separate   htdemucs_6s (demucs) on the GPU -> 6 mono Opus stems + meta.json        (separate_batched.py)
  2 derive     offset (stem timeline vs the file), beats (beat_this), bands + loudness + notes (basic-pitch),
               drum hits (ADTOF-pytorch), per-stem loudness, per-stem bands (skip with --no-extras)
  3 layers     grid -> harmony -> curves -> structure -> pack (l4/)
  4 index      the pack goes into tracks.db, so the renderer finds it when the song plays (l4/index_new.py)

    python3 analysis/songpack.py song.flac [more files...] [--work DIR] [--out DIR] [--no-extras] [--cpu] [--no-index]

Packs land in ~/.local/share/shader-backdrop/features_v2/ (--out), intermediate files in --work (default
~/.local/share/shader-backdrop/songpack-work; safe to delete afterwards). Re-running skips finished steps.
Each step can run in its own Python (the libraries pin different torch / TF versions): SONGPACK_PY_<STEP> with STEP in
SEPARATE BEATS DRUMS NOTES, default SONGPACK_PY, default this interpreter. See analysis/SONGPACK.md.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
D, L4 = os.path.join(HERE, "derive"), os.path.join(HERE, "l4")
SR, OPUS_BR, MODEL = 44100, "96k", "htdemucs_6s"


def py(step):
    return os.environ.get("SONGPACK_PY_" + step) or os.environ.get("SONGPACK_PY") or sys.executable


def decode(path, ch):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", str(ch), "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, ch).T.copy() if raw else None


def separate(work, jobs, cpu):
    """jobs: [(id, path)] -> work/stems/<id>/{drums,bass,other,vocals,guitar,piano}.opus + meta.json (same format as
    the library run)."""
    import numpy as np, torch
    sys.path.insert(0, HERE)
    import separate_batched as SB
    dev = "cpu" if cpu or not torch.cuda.is_available() else "cuda"
    sep = SB.BatchSeparator(SB.load(MODEL, dev), batch=8, device=dev, gpu_accum=dev != "cpu", mono_out=True,
                            autocast_dtype=torch.float16 if dev != "cpu" else None)
    lengths = {}

    def songs():
        for i, p in jobs:
            w = decode(p, 2)
            if w is None:
                print(f"separate: cannot decode {p}", flush=True)
                continue
            lengths[i] = (p, w.shape[1])
            yield i, w

    for i, stems, sources in sep.run(songs()):
        p, n = lengths[i]
        d = os.path.join(work, "stems", i)
        os.makedirs(d, exist_ok=True)
        for k, name in enumerate(sources):
            x = np.ascontiguousarray(np.clip(stems[k], -1.0, 1.0).astype(np.float32))
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                            "-c:a", "libopus", "-b:a", OPUS_BR, "-application", "audio", f"{d}/{name}.opus"],
                           input=x.tobytes(), check=True)
        with open(f"{d}/meta.json", "w") as f:
            json.dump(dict(id=i, source=p, model=MODEL, overlap=0.25, shifts=0, split=True, sr=SR, samples=int(n),
                           format=f"opus mono {OPUS_BR}", precision="fp16 autocast" if dev != "cpu" else "fp32"), f)
        print(f"separate: {i} {os.path.basename(p)}", flush=True)


def run(cmd, env, what):
    t0 = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    print(f"  {what}: rc {r.returncode}, {time.time() - t0:.0f} s" + ("".join("\n    " + t for t in tail) if tail else ""),
          flush=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--work", default="~/.local/share/shader-backdrop/songpack-work")
    ap.add_argument("--out", default="~/.local/share/shader-backdrop/features_v2")
    ap.add_argument("--no-extras", action="store_true", help="skip the per-stem bands (the side file next to the pack)")
    ap.add_argument("--cpu", action="store_true", help="separate on the CPU (slow)")
    ap.add_argument("--no-index", action="store_true", help="do not add the packs to tracks.db")
    ap.add_argument("--_separate", nargs="+", help=argparse.SUPPRESS)
    a = ap.parse_args()
    work, out = os.path.expanduser(a.work), os.path.expanduser(a.out)

    if a._separate:                                  # child process: the separation in SONGPACK_PY_SEPARATE
        it = iter(a._separate)
        separate(work, list(zip(it, it)), a.cpu)
        return
    if not a.files:
        ap.error("name at least one audio file")

    os.makedirs(os.path.join(work, "stems"), exist_ok=True)
    os.makedirs(os.path.join(work, "derived"), exist_ok=True)
    env = dict(os.environ, SONGPACK_WORK=work, DERIVE_ONCE="1", PYTHONUNBUFFERED="1")
    sys.path.insert(0, D)
    os.environ["SONGPACK_WORK"] = work
    import common as C                                # derive/common.py, now pointed at the work dir

    jobs = []
    with open(os.path.join(work, "manifest.tsv"), "a") as man:
        known = C.idmap()
        for f in a.files:
            p = os.path.realpath(f)
            if not os.path.isfile(p):
                sys.exit(f"no such file: {f}")
            i = C.id_of(p)
            if known.get(i) != p:
                man.write(f"songpack\t{i}\t-\t{p}\n")
            jobs.append((i, p))
    ids_file = os.path.join(work, "ids.txt")
    with open(ids_file, "w") as fh:
        fh.write("\n".join(i for i, _ in jobs) + "\n")
    env["DERIVE_ONLY"] = ids_file

    todo = [(i, p) for i, p in jobs if not os.path.exists(os.path.join(work, "stems", i, "meta.json"))]
    print(f"songpack: {len(jobs)} song(s), {len(todo)} to separate; work {work}", flush=True)
    if todo:
        if not run([py("SEPARATE"), os.path.abspath(__file__), "--work", work] + (["--cpu"] if a.cpu else [])
                   + ["--_separate"] + [x for j in todo for x in j], env, "separate"):
            sys.exit("separation failed")

    steps = [("offset", "NOTES", "derive_offset.py", {}), ("beats", "BEATS", "derive_beats.py", {}),
             ("bands+loudness+notes", "NOTES", "derive_cpu.py", {"DERIVE_NOTES": "1"}),
             ("drum hits", "DRUMS", "derive_drums_adt.py", {}), ("stem loudness", "NOTES", "derive_stem_loud.py", {})]
    if not a.no_extras:
        steps += [("stem bands", "NOTES", "derive_stem_bands_lib.py", {})]
    for what, k, script, extra in steps:
        run([py(k), "-u", os.path.join(D, script)], dict(env, **extra), what)

    for layer in ("grid", "harmony", "curves", "structure"):
        run([py("NOTES"), os.path.join(L4, layer + ".py"), "--ids", ids_file], env, layer)
    run([py("NOTES"), os.path.join(L4, "pack.py"), "--ids", ids_file, "--out", out], env, "pack")
    if not a.no_index:
        run([py("NOTES"), os.path.join(L4, "index_new.py")], env, "index")
    for i, p in jobs:
        js = [f for f in os.listdir(out) if f.endswith(".json")] if os.path.isdir(out) else []
        hit = [f for f in js if json.load(open(os.path.join(out, f))).get("source") == p]
        print(f"{'OK  ' if hit else 'FAIL'} {os.path.basename(p)}" + (f" -> {os.path.join(out, hit[0][:-5])}.npz" if hit else ""),
              flush=True)


if __name__ == "__main__":
    main()
