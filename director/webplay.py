"""WEB PLAYBACK (2026-11-12 ~21:10, eye check of the curve web; scope.md ~21:05). Enabled while the flag file
director/WEBPLAY exists. Bakes a ride in a SUBPROCESS (curveweb2_probe --ride-out, cap 30x) starting LEAD_TU of world
time ahead, holds the camera + 1x world speed until then, flies it; the next ride bakes while one plays (cut between).
View = gimbal onto the next SEEABLE alignment (pair midpoint), turn-rate limited + smoothed. Hits are on a 120 bpm grid
of the world clock, NOT synced to the music (motion feel test only)."""
import math, os, subprocess, sys
import numpy as np
from . import pose as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLAG = os.path.join(ROOT, "director", "WEBPLAY")
PHONE = "com.termux" in sys.executable
LEAD_TU = 5.0 if PHONE else 3.0          # TU = world MINUTES at 1x (bake ~2 min desktop, ~1.7 min phone)
K_WEB = 150
BEATS = 128
TURN_DPS = 120.0
VIEW_TAU = 0.25
FOV_HALF = 30.0
FOV_IN = 22.0        # a hit counts as framed inside this half-angle
TURN_COST = 6.0      # hits a 90 deg turn must win to be worth it
VIEW_TAU2 = 0.5      # s: view settle time on a bar change
TURN_MAX = 70.0      # deg/s


class WebPlayer:
    def __init__(self, E, log):
        self.E, self.log = E, log
        self.proc = None; self.out = None; self.ride = None; self.next_t0 = None
        self.view = None; self.n = 0; self.queue = []; self.last_t1 = None

    @staticmethod
    def enabled():
        return os.path.exists(FLAG)

    def _bake(self, t0):
        self.n += 1
        os.makedirs(os.path.join(ROOT, "director", "curveweb_out"), exist_ok=True)
        self.bake_out = os.path.join(ROOT, "director", "curveweb_out", f"ride_live_{self.n}.npz")
        cmd = [sys.executable, "-m", "director.curveweb2_probe", "--t0", f"{t0:.6f}", "--beats", str(BEATS),
               "--cap", "30", "--K", str(K_WEB), "--seed", str(self.n), "--ride-out", self.bake_out]
        logf = open(os.path.join(ROOT, "director", "curveweb_out", f"ride_live_{self.n}.log"), "w")
        env = dict(os.environ, G_SCALE="0.3", TURN_W="1.0", TURN_K="2")   # 2026-11-12 de-wobble (heading 84 -> 28 deg/beat)
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, env=env)
        self.next_t0 = t0
        self.log(f"webplay: baking ride {self.n} for t0 {t0:.4f}")

    def _load(self):
        z = np.load(self.out)
        frames = z["frames"].astype(float); hits = z["hits"]
        t0 = float(z["t0"]); fps = float(z["fps"])
        # VIEW PLAN (2026-11-12 user "very wobbly"): one held direction per BAR (4 beats), chosen to frame the most hits
        # of that bar inside FOV_IN, with a cost for turning; hits inside the frame count, the view does not chase them.
        hits = hits[np.argsort(hits[:, 0])]
        hd = []
        for hb, i, j in hits:
            k = min(int(hb * 30), len(frames) - 1)
            hd.append((hb, self._pair_dir(frames[k], int(i), int(j), t0 + hb * 0.5 / self.E.TU_S)))
        bars = []; prev = None; inframe = 0
        cosf = math.cos(math.radians(FOV_IN))
        for bar in range(BEATS // 4):
            hs = [d for hb, d in hd if bar * 4 <= hb < bar * 4 + 4]
            cands = [d for d in hs] + ([prev] if prev is not None else [])
            if not cands:
                bars.append(prev if prev is not None else np.array((0.0, 0.0, 1.0))); continue
            D = np.array(hs) if hs else np.zeros((0, 3))
            best, bs = None, -1e9
            for c in cands:
                n = int((D @ c > cosf).sum()) if len(D) else 0
                turn = 0.0 if prev is None else math.degrees(math.acos(max(-1, min(1, float(c @ prev)))))
                sc = n - TURN_COST * turn / 90.0
                if sc > bs: best, bs = c, sc
            inframe += int((D @ best > cosf).sum()) if len(D) else 0
            bars.append(best); prev = best
        self.ride = {"t0": t0, "fps": fps, "frames": frames, "bars": bars, "t1": t0 + (len(frames) - 1) / fps / self.E.TU_S}
        self.log(f"webplay: ride {self.n} loaded: {len(hits)} hits, {inframe} in frame, {inframe/BEATS:.2f}/beat")

    def _pair_dir(self, cam, i, j, t):
        a = np.array(self.E.bodyCalc(i, t)[:3]) - cam; b = np.array(self.E.bodyCalc(j, t)[:3]) - cam
        v = a / np.linalg.norm(a) + b / np.linalg.norm(b)
        return v / np.linalg.norm(v)

    def step(self, t, dt, pose):
        """-> (pose, speed). Holds `pose` while waiting. Chain: the next bake starts the moment the previous one ends,
        for the world time where that ride ends, so a ride is always queued (fell behind -> restart LEAD_TU ahead)."""
        import time as _t
        if _t.time() - getattr(self, "_st", 0) > 0.5:
            self._st = _t.time()
            r = self.ride
            try:
                with open(os.path.join(ROOT, "director", "curveweb_out", "webplay_status.txt"), "w") as fh:
                    fh.write(f"{_t.strftime('%H:%M:%S')} t {t:.5f} ride {self.n if r else '-'} "
                             f"t0 {r['t0'] if r else 0:.5f} t1 {r['t1'] if r else 0:.5f} next_t0 {self.next_t0} "
                             f"baking {self.proc is not None} queued {len(self.queue)}\n")
            except Exception:
                pass
        if self.proc is not None and self.proc.poll() is not None:
            ok = self.proc.returncode == 0 and os.path.exists(self.bake_out)
            self.proc = None
            if ok:
                self.queue.append(self.bake_out)
                z = np.load(self.bake_out); self.last_t1 = float(z["t0"]) + (len(z["frames"]) - 1) / float(z["fps"]) / self.E.TU_S
            else:
                self.log("webplay: bake failed, see log; retrying")
        if self.proc is None and len(self.queue) < 2:
            if self.last_t1 is None or self.last_t1 < t + 0.5:
                self.queue.clear(); self._bake(t + LEAD_TU)
            else:
                self._bake(self.last_t1)
        r = self.ride
        if (r is None or t >= r["t1"]) and self.queue:
            self.out = self.queue.pop(0); self._load(); r = self.ride
            if t >= r["t1"]:
                self.ride = r = None
        if r is None or t < r["t0"] or t >= r["t1"]:
            return pose, 1.0
        x = (t - r["t0"]) * self.E.TU_S * r["fps"]
        k = int(x); u = x - k; F = r["frames"]
        k = min(k, len(F) - 2)
        cam = F[k] * (1 - u) + F[k + 1] * u
        bar = min(int((t - r["t0"]) * self.E.TU_S / 0.5 / 4), len(r["bars"]) - 1)
        want = r["bars"][bar]
        if self.view is None:
            self.view = want
        ang = math.acos(max(-1.0, min(1.0, float(self.view @ want))))
        # critically damped turn rate (no start/stop snaps), capped
        wv = getattr(self, "wv", 0.0)
        acc = (ang / VIEW_TAU2 ** 2) - 2.0 * wv / VIEW_TAU2
        wv = min(max(wv + acc * dt, 0.0), math.radians(TURN_MAX))
        self.wv = wv
        if ang > 1e-6:
            self.view = np.array(P.slerp_dir(tuple(self.view), tuple(want), min(1.0, wv * dt / ang)))
        d = 0.05
        ctr = cam + self.view * d
        return (tuple(ctr), tuple(self.view), d, 0.0), 1.0
