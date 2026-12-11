"""song_runtime.py -- the renderer side of the song layer (SONG_INPUT_SPEC.md package D, steps D2/D4/D5).

Owns the GL objects and the per-frame push; the numbers come from song_inputs.py.
  * attach(programs) after every (re)load: which song_* uniforms / textures / alias names each program DECLARES (and
    the compiler kept). A program that declares nothing costs nothing; a frame with no declaring program returns at
    once.
  * Textures on the names-file desktop units (18-23), allocated ONCE at their cap size the first time a shader
    declares them; whole-song data uploaded in <= 1 MB sub-rectangles per frame; song_table written in one go when the
    pack is ready (so a live table is never overwritten half-way).
  * The song clock (C.1): NowPlaying position - VIDEO_DELAY at the frame instant (snapshot at 10 Hz, extrapolation
    capped at 1 s), song_cached only once NowPlaying.anchored(); replay test mode uses the replay position; a debug
    clock for the headless self-check.
  * Pack loading on a thread (index lookup -> Pack -> identity check A.5); live mode meanwhile.
  * Aliases (E.1): beatCount/beatPhase/beatConf/beatBpm <- u_beat_*, beatSource = 4 while the clock runs (conf > 0),
    else 0 -- pushed only to programs that declare them; bands_db is bound to the bands units by the renderer.
"""

import os
import sys
import threading
import time

import moderngl
import numpy as np

import song_inputs as si

GL_FLOAT, GL_INT, GL_SAMPLER_2D = 0x1406, 0x1404, 0x8B5E
UPLOAD_BUDGET_BYTES = 1 << 20
SNAPSHOT_PERIOD_S = 0.1
DELAY_PERIOD_S = 1.0

NM = si.names()
SAMPLER_UNITS = {t["name"]: int(t["desktop_unit"]) for t in NM.textures}
FIRST_SONG_UNIT = min(SAMPLER_UNITS.values())
# alias name -> (source scalar, accepted GL types)
ALIASES = {"beatCount": ("u_beat_count", (GL_FLOAT,)), "beatPhase": ("u_beat_phase", (GL_FLOAT,)),
           "beatConf": ("u_beat_conf", (GL_FLOAT,)), "beatBpm": ("u_beat_bpm", (GL_FLOAT,)),
           "beatSource": (None, (GL_INT, GL_FLOAT))}
# the texture each declared name needs inflated in the pack
NEED_OF = {"song_curves": "curves", "song_spectrum": "spectrum", "song_bands": "bands",
           "song_curves200": "curves200", "song_spectrum200": "spectrum200"}


def bind_sampler_units(prog):
    """Fixed sampler units of the song textures -- called wherever the renderer binds `bands`/`stems` at compile time
    (single-pass bind_static_samplers, compile_mp_pass, ComputeStage.kernel)."""
    for name, unit in SAMPLER_UNITS.items():
        u = prog.get(name, None)
        if u is not None:
            u.value = unit


def declares_song_texture(units):
    names_ = si.declared_song_names(units)
    return any(n in SAMPLER_UNITS for n in names_)


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


# =====================================================================================================================
class NowPlayingSource:
    """C.1 desktop local player: heard t at frame instant x = the player's position at x - VIDEO_DELAY (the sound
    leaving the speaker now left the player one delay ago). Same as position(x) - delay while playing; on a pause the
    heard time runs on for the delay and then freezes, and a resume is heard one delay later -- like the audio.
    Snapshots of NowPlaying.current() at 10 Hz are kept for the delay + 2 s; between them the position is
    extrapolated (capped at 1 s)."""

    def __init__(self, np_source, delay_fn):
        self.np = np_source
        self.delay_fn = delay_fn
        self._hist = []            # [(mono, key, pos, playing, anchored)] oldest first; key None = nothing playing
        self._snap_t = -1e9
        self._delay = 0.0
        self._delay_t = -1e9

    def _snapshot(self, wall):
        track, pos = (None, None) if self.np is None else self.np.current()
        mono = time.monotonic()
        if track is None:
            snap = (mono, None, None, False, False)
        else:
            snap = (mono, track["key"], float(pos), track.get("status") == "Playing", bool(self.np.anchored()))
        self._hist.append(snap)
        keep = wall - self._delay - 2.0
        while len(self._hist) > 2 and self._hist[1][0] <= keep:
            self._hist.pop(0)

    def sample(self, wall):
        if wall - self._delay_t >= DELAY_PERIOD_S:
            self._delay_t = wall
            try:
                self._delay = float(self.delay_fn())
            except Exception:
                pass
        if wall - self._snap_t >= SNAPSHOT_PERIOD_S:
            self._snap_t = wall
            self._snapshot(wall)
        x = wall - self._delay
        i = 0
        for j, h in enumerate(self._hist):       # the newest snapshot taken at or before x
            if h[0] <= x:
                i = j
            else:
                break
        mono, key, pos, playing, anchored = self._hist[i]
        if key is None:
            return si.ClockSample(None, None, False, False, wall), None
        t = pos + (min(max(x - mono, 0.0), 1.0) if playing else 0.0)
        if playing and i + 1 < len(self._hist):
            nxt = self._hist[i + 1]
            if nxt[1] == key and not nxt[3]:
                t = min(t, nxt[2])               # the player paused before the next snapshot: never run past it
        return si.ClockSample(key, t, playing, anchored, wall), None


class ReplaySource:
    """Replay test mode (song_replay.py): the replay song's own position, no speaker, anchored by construction."""

    def __init__(self, replay):
        self.replay = replay

    def active(self):
        r = self.replay
        return r is not None and getattr(r, "_active", False) and getattr(r, "path", None) and r.song is not None

    def sample(self, wall):
        r = self.replay
        t = min(max(wall - r.t0, 0.0), r.song.duration)
        return si.ClockSample("replay:" + r.path, t, True, True, wall), r.path


class DebugSource:
    """Test hook: a fixed / scripted clock. set(key, npz_path, t, playing)."""

    def __init__(self):
        self.state = (None, None, 0.0, False)

    def set(self, key, npz_path, t, playing=True):
        self.state = (key, npz_path, t, playing)

    def sample(self, wall):
        key, path, t, playing = self.state
        return si.ClockSample(key, t if key is not None else None, playing, key is not None, wall), path


# =====================================================================================================================
class SongRuntime:
    def __init__(self, ctx, log=_log, sync_load=False):
        self.ctx = ctx
        self.nm = NM
        self.log = log
        self.sync_load = sync_load
        self.layer = si.SongLayer(self.nm)
        self.tex = {}
        self.plans = []            # [(uniform, name, array_len)]
        self.alias_plans = []      # [(uniform, alias)]
        self.declared = set()
        self.groups = None
        self.need = frozenset()
        self.active = False
        # sources
        self.np_source = None
        self.replay_source = None
        self.debug = None
        # pack state
        self.key = None
        self.pack = None
        self.pack_ok = False
        self._loading = None       # (key, thread, result-holder)
        self.jobs = []
        self.ready = False
        self.debug_hold_not_ready = False
        self.upload_budget = UPLOAD_BUDGET_BYTES
        self._live_sig = None
        self._last_stems = None
        self.mode = None
        self.last_U = None
        self.reads = None          # the `// READ` layer (song_inputs.ReadLayer), attached by the renderer
        self.read_plans = []       # [(uniform, name, floats)]
        self._programs = []
        self.log(self.nm.log_line())

    # ------------------------------------------------------------------ setup
    def set_sources(self, np_source=None, delay_fn=None, replay=None):
        self.np_source = NowPlayingSource(np_source, delay_fn or (lambda: 0.0))
        self.replay_source = ReplaySource(replay) if replay is not None else None

    def set_debug_clock(self, key, npz_path, t, playing=True):
        if self.debug is None:
            self.debug = DebugSource()
        self.debug.set(key, npz_path, t, playing)

    def attach(self, programs):
        """After every successful (re)load, with every active program (passes + compute kernels)."""
        self._programs = list(programs)
        self.plans, self.alias_plans = [], []
        declared = set()
        for p in programs:
            for name in self.nm.uniform_names:
                u = p.get(name, None)
                if u is None or not hasattr(u, "gl_type"):
                    continue
                if u.gl_type != GL_FLOAT:
                    self.log(f"SongInput error '{name}' has GL type 0x{u.gl_type:x}, not float -- not set")
                    continue
                self.plans.append((u, name, int(u.array_length) if self.nm.U[name]["array"] else 0))
                declared.add(name)
            for name, unit in SAMPLER_UNITS.items():
                u = p.get(name, None)
                if u is not None and getattr(u, "gl_type", None) == GL_SAMPLER_2D:
                    u.value = unit
                    declared.add(name)
            for alias, (_, types) in ALIASES.items():
                u = p.get(alias, None)
                if u is not None and getattr(u, "gl_type", None) in types and not getattr(u, "array_length", 1) > 1:
                    self.alias_plans.append((u, alias))
        self.declared = declared
        self.active = bool(declared)
        groups = {si.group_of(n) for n in declared if n in self.nm.U}
        if "song_bands" in declared:
            groups.add("bands")
        self.groups = groups
        need = frozenset(NEED_OF[n] for n in declared if n in NEED_OF)
        if "stemband" in groups:
            need = need | {"stembands"}    # names VERSION 2: summarise the stem band side file at pack load
        for name in declared:
            if name in SAMPLER_UNITS and name not in self.tex:
                self.tex[name] = self._alloc(name)
        if need != self.need:
            self.need = need
            self._restart_pack()           # the arrays a pack inflates depend on the declared textures
        self._live_sig = None
        if self.active:
            self.log(f"SongInput attach: {len(self.plans)} uniform slots, textures "
                     f"{sorted(n for n in declared if n in SAMPLER_UNITS)}, groups {sorted(groups)}")

    def set_reads(self, reads):
        """Attach the shader's `// READ` declarations (analysis/song_read/SONG_READ.md). Values are pushed with the
        rest of the song layer; the pack loader inflates exactly the arrays these lines name."""
        self.reads = reads
        self.read_plans = []
        vec = {2: 0x8B50, 3: 0x8B51, 4: 0x8B52}
        if reads is not None and reads.decls:
            for name, floats in reads.names():
                want = GL_FLOAT if floats == 1 else vec.get(floats)
                for p in self._programs:
                    u = p.get(name, None)
                    if u is not None and getattr(u, "gl_type", None) == want:
                        self.read_plans.append((u, name, floats))
            self.log(f"SongInput read attach: {len(reads.decls)} declarations, {len(self.read_plans)} uniform slots")
            self._restart_pack()        # the arrays a pack inflates depend on the declarations
        self.active = bool(self.plans) or bool(self.read_plans)

    def _alloc(self, name):
        t = self.nm.T[name]
        ctx = self.ctx
        if name == "song_table":
            tex = ctx.texture((t["width"], t["cap_rows"]), 4, dtype="f4")
            tex.write(np.zeros((t["cap_rows"], t["width"], 4), np.float32).tobytes())
        elif name in ("song_curves", "song_curves200"):
            tex = ctx.texture((t["width"], t["cap_rows"]), 1, dtype="f2")
        elif name in ("song_spectrum", "song_spectrum200"):
            tex = ctx.texture((t["width"], t["cap_rows"]), 1, dtype="f1")
        else:                                                    # song_bands
            tex = ctx.texture((t["width"], 1), 1, dtype="f4")
            tex.write(np.zeros(t["width"], np.float32).tobytes())
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        tex.repeat_x = tex.repeat_y = False
        mb = tex.width * tex.height * tex.components * {"f4": 4, "f2": 2, "f1": 1}[tex.dtype] / 2 ** 20
        self.log(f"SongInput texture {name}: {tex.width}x{tex.height} {tex.dtype} unit {SAMPLER_UNITS[name]} "
                 f"({mb:.1f} MB)")
        return tex

    # ------------------------------------------------------------------ pack loading
    def _restart_pack(self):
        self.key = None             # forces a reload of the current song with the new `need`
        self.pack, self.pack_ok, self.ready, self.jobs = None, False, False, []
        self._loading = None

    def _load(self, key, path, holder):
        t0 = time.monotonic()
        try:
            if path is None and key and not key.startswith("replay:"):
                import song_features
                db = song_features.connect()
                try:
                    np_ = self.np_source.np if self.np_source is not None else None
                    path, how = song_features.resolve(db, key, song_features.playing_track(np_, key))
                finally:
                    db.close()
                if how != "exact":
                    self.log(f"SongInput match {'MISS' if path is None else 'HIT'} {key} via {how}"
                             + (f" -> {os.path.basename(path)}" if path else ""))
                if path is not None and "/features_v2/" not in path:
                    path = None            # a v1 analysis: the song layer reads v2 packs only
            if path is None:
                holder["result"] = (None, False)
                return
            pack = si.Pack(path, self.nm, need=self.need,
                           read_arrays=(self.reads.pack_arrays() if self.reads is not None else ()))
            src = si.index_src_of(path)
            if key.startswith("replay:") and src is None:
                ok = True                  # a replay pick that is not in the index (test mode)
            else:
                ok = si.verify_identity(pack, src)
            ms = (time.monotonic() - t0) * 1000.0
            if ok:
                if self.reads is not None and self.reads.decls:
                    self.reads.prepare(pack)
                self.log(f"SongInput load {ms:.0f} {pack.stem}")
                for line in pack.cut_log:
                    self.log("SongInput " + line)
            else:
                self.log(f"SongInput stale {pack.stem}")
            holder["result"] = (pack, ok)
        except Exception as e:
            self.log(f"SongInput error loading {path or key}: {e}")
            holder["result"] = (None, False)

    def _poll_pack(self, key, path):
        if key != self.key:
            self.key = key
            self.pack, self.pack_ok, self.ready, self.jobs = None, False, False, []
            self._loading = None
            if key is not None:
                holder = {}
                if self.sync_load:
                    self._load(key, path, holder)
                    self._loading = (key, None, holder)
                else:
                    th = threading.Thread(target=self._load, args=(key, path, holder), daemon=True,
                                          name="song-pack")
                    th.start()
                    self._loading = (key, th, holder)
        if self._loading is not None and "result" in self._loading[2]:
            pack, ok = self._loading[2]["result"]
            self._loading = None
            if pack is not None and ok:
                self.pack, self.pack_ok = pack, True
                self.jobs = self._upload_jobs(pack)

    def _upload_jobs(self, pack):
        """Chunks (tex, viewport, bytes) for the whole-song textures this program set declares."""
        jobs = []
        for name, img in (("song_curves", pack.curves_img), ("song_spectrum", pack.spec_img),
                          ("song_curves200", pack.c200_img), ("song_spectrum200", pack.s200_img)):
            tex = self.tex.get(name)
            if tex is None or img is None:
                continue
            h = min(img.shape[0], tex.height)
            row_bytes = img.shape[1] * img.itemsize
            step = max(1, UPLOAD_BUDGET_BYTES // row_bytes)
            for y in range(0, h, step):
                yy = min(h, y + step)
                jobs.append((tex, (0, y, img.shape[1], yy - y), np.ascontiguousarray(img[y:yy])))
        return jobs

    def _upload_some(self):
        budget = self.upload_budget
        while self.jobs and budget > 0:
            tex, vp, data = self.jobs.pop(0)
            tex.write(data.tobytes(), viewport=vp)
            budget -= data.nbytes
        if not self.jobs and self.pack_ok and not self.ready and not self.debug_hold_not_ready:
            tab = self.tex.get("song_table")
            if tab is not None:
                t = self.pack.table
                rows = min(t.shape[0], tab.height)
                tab.write(np.ascontiguousarray(t[:rows]).tobytes(), viewport=(0, 0, t.shape[1], rows))
            self._live_sig = None
            self.ready = True

    # ------------------------------------------------------------------ per frame
    def frame(self, wall, scalars=None, frame_rms=0.0, bands=None, stems=None, audio_live=True, live_inputs=None):
        """Once per rendered frame, before the draw. wall = the frame instant (monotonic)."""
        scalars = scalars or {}
        if self.alias_plans:
            self._push_aliases(scalars)
        if not self.active:
            return None
        if self.debug is not None:
            sample, path = self.debug.sample(wall)
        elif self.replay_source is not None and self.replay_source.active():
            sample, path = self.replay_source.sample(wall)
        elif self.np_source is not None:
            sample, path = self.np_source.sample(wall)
        else:
            sample, path = si.ClockSample(None, None, False, False, wall), None
        self._poll_pack(sample.key, path)
        if self.jobs or (self.pack_ok and not self.ready):
            self._upload_some()
        cache = self.ready and self.pack is not None
        if not cache and live_inputs is None:
            fresh = stems is not None and stems is not self._last_stems
            self._last_stems = stems
            drums = stems[0] if (stems is not None and len(stems)) else None
            live_inputs = self.layer.live.inputs(wall, scalars, frame_rms,
                                                 [float(x) for x in bands] if bands is not None else [0.0] * 120,
                                                 drums_row=drums, stems_fresh=fresh, clock_running=audio_live)
        U, sbands, mode, items = self.layer.step(sample, self.pack if cache else None, cache, live_inputs,
                                                 self.groups)
        self.mode = mode
        if self.reads is not None and self.read_plans:
            U.update(self.reads.eval(sample.t if mode == "cache" else None))
        self.last_U = U
        if mode == "live":
            self._write_live_table(items)
        if "song_bands" in self.tex and sbands is not None:
            b = np.zeros(120, np.float32)
            n = min(120, len(sbands))
            b[:n] = np.asarray(sbands[:n], np.float32)
            self.tex["song_bands"].write(b.tobytes())
        for u, name, alen in self.plans:
            v = U.get(name)
            if v is None:
                continue
            if alen:
                u.write(np.asarray(v[:alen], np.float32).tobytes())
            else:
                u.value = float(v)
        for u, name, floats in self.read_plans:
            v = U.get(name)
            if v is None:
                continue
            if floats > 1:
                u.value = tuple(float(x) for x in v)
            else:
                u.value = float(v)
        for name, tex in self.tex.items():
            if name in self.declared:
                tex.use(location=SAMPLER_UNITS[name])
        return U

    def _write_live_table(self, items):
        tex = self.tex.get("song_table")
        if tex is None:
            return
        sig = b"".join(np.asarray(items.get(T, ()), np.float32).tobytes() + b"|" for T in range(19))
        if sig == self._live_sig:             # unchanged lists (a few changes per second): no rebuild, no upload
            return
        self._live_sig = sig
        tab, dirs = si.live_table(items, self.nm)
        tex.write(np.ascontiguousarray(tab[0, :19]).tobytes(), viewport=(0, 0, 19, 1))
        for T, (st, n, tpi, _) in enumerate(dirs):
            if n and int(st) < 5:
                w = int(n) * int(tpi)
                tex.write(np.ascontiguousarray(tab[int(st), :w]).tobytes(), viewport=(0, int(st), w, 1))

    def _push_aliases(self, scalars):
        conf = scalars.get("u_beat_conf")
        for u, alias in self.alias_plans:
            src = ALIASES[alias][0]
            if src is None:
                if conf is None:
                    continue
                v = 4 if float(conf) > 0.0 else 0
                u.value = v if u.gl_type == GL_INT else float(v)
            else:
                v = scalars.get(src)
                if v is not None:
                    u.value = float(v)
