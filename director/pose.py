"""Quaternions and camera poses, matching the shaders' common.glsl conventions.

Rig: ro = ctr + qrot(qconj(q), (0,0,-d)), view = qrot(qconj(q), (0,0,1)) (the camera looks at ctr).
A POSE is (ctr, view, d, roll): camera = ctr - d*view. Poses interpolate component-wise (ctr lerp, view on the great
circle, d in log, roll lerp) so d never collapses and the view never whips.
"""
import math


# ------------------------------------------------------------------ vectors
def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else (0.0, 0.0, 1.0)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def lerp3(a, b, u):
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)


def angle(a, b):
    return math.acos(max(-1.0, min(1.0, dot(unit(a), unit(b)))))


# ------------------------------------------------------------------ quaternions (x, y, z, w)
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + bw * ax + ay * bz - az * by,
            aw * by + bw * ay + az * bx - ax * bz,
            aw * bz + bw * az + ax * by - ay * bx,
            aw * bw - ax * bx - ay * by - az * bz)


def qaxis(ax, a):
    s = math.sin(0.5 * a)
    return (ax[0] * s, ax[1] * s, ax[2] * s, math.cos(0.5 * a))


def qconj(q):
    return (-q[0], -q[1], -q[2], q[3])


def qrot(q, v):
    qv = (q[0], q[1], q[2])
    t = cross(qv, v)
    t = (t[0] + q[3] * v[0], t[1] + q[3] * v[1], t[2] + q[3] * v[2])
    u = cross(qv, t)
    return (v[0] + 2.0 * u[0], v[1] + 2.0 * u[1], v[2] + 2.0 * u[2])


def qnorm(q):
    n = math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2 + q[3] ** 2)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n) if n > 1e-12 else (0.0, 0.0, 0.0, 1.0)


def quat_from_to(a, b):
    d = dot(a, b)
    if d > 0.999999:
        return (0.0, 0.0, 0.0, 1.0)
    if d < -0.999999:
        axis = unit(cross(a, (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 0.0, 1.0)))
        return qaxis(axis, math.pi)
    c = cross(a, b)
    return qnorm((c[0], c[1], c[2], 1.0 + d))


WORLD_UP = (0.0, 1.0, 0.0)        # the binary plane's normal: roll 0 = horizon level


def view_basis(view):
    """(right, up) of an un-rolled camera looking along view: up = world up made perpendicular (2026-11-13: was the
    shortest rotation from +z, which twists the frame by up to 180 deg as the view passes near -z = the one-frame
    spins in the replay). Near the poles (straight up / down) the reference fades to world +z."""
    v = unit(view)
    ref = WORLD_UP if abs(v[1]) < 0.995 else (0.0, 0.0, 1.0)
    right = cross(ref, v)
    if norm(right) < 1e-9:
        right = cross((1.0, 0.0, 0.0), v)
    right = unit(right)
    return right, cross(v, right)


def _quat_from_basis(x, y, z):
    """rotation taking (1,0,0),(0,1,0),(0,0,1) to the orthonormal columns x, y, z."""
    m00, m01, m02 = x[0], y[0], z[0]
    m10, m11, m12 = x[1], y[1], z[1]
    m20, m21, m22 = x[2], y[2], z[2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        k = 0.5 / math.sqrt(tr + 1.0)
        return qnorm(((m21 - m12) * k, (m02 - m20) * k, (m10 - m01) * k, 0.25 / k))
    if m00 > m11 and m00 > m22:
        k = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        return qnorm((0.25 * k, (m01 + m10) / k, (m02 + m20) / k, (m21 - m12) / k))
    if m11 > m22:
        k = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        return qnorm(((m01 + m10) / k, 0.25 * k, (m12 + m21) / k, (m02 - m20) / k))
    k = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
    return qnorm(((m02 + m20) / k, (m12 + m21) / k, 0.25 * k, (m10 - m01) / k))


def look_at_quat(view_dir, roll=0.0):
    """q so the camera sits at ctr - d*view and looks along view (at ctr); roll about the view from horizon level."""
    v = unit(view_dir)
    right, up = view_basis(v)
    q = qmul(qaxis(v, roll), _quat_from_basis(right, up, v))
    return qnorm(qconj(q))


def roll_of_q(q):
    """the roll look_at_quat would need to reproduce q's up vector."""
    v = cam_view(q)
    _, up0 = view_basis(v)
    upq = qrot(qconj(q), (0.0, 1.0, 0.0))
    return math.atan2(dot(upq, cross(v, up0)), dot(upq, up0))


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def cam_pos(q, d):
    return qrot(qconj(q), (0.0, 0.0, -d))


def cam_view(q):
    return qrot(qconj(q), (0.0, 0.0, 1.0))


def cam_space(q, cam, p):
    """direction of world point p in camera space (x right, y up, z forward)."""
    return qrot(q, unit(sub(p, cam)))


# ------------------------------------------------------------------ poses
def pose_cam(pose):
    ctr, view, d, _ = pose
    return (ctr[0] - d * view[0], ctr[1] - d * view[1], ctr[2] - d * view[2])


def pose_q(pose):
    return look_at_quat(pose[1], pose[3])


def pose_from_q(q, d, ctr=(0.0, 0.0, 0.0), roll=None):
    return (tuple(ctr), cam_view(q), d, roll_of_q(q) if roll is None else roll)


def pose_look(cam, ctr, roll=0.0):
    """the pose for a camera at `cam` looking at `ctr`."""
    v = sub(ctr, cam)
    return (tuple(ctr), unit(v), norm(v), roll)


def slerp_dir(a, b, u):
    """great-circle interpolation of unit vectors; anti-parallel pairs arc through a perpendicular."""
    c = max(-1.0, min(1.0, dot(a, b)))
    if c > 0.9995:
        return unit(lerp3(a, b, u))
    if c < -0.9995:
        axis = unit(cross(a, (0.0, 1.0, 0.0) if abs(a[1]) < 0.9 else (1.0, 0.0, 0.0)))
        mid = cross(axis, a)
        return slerp_dir(a, mid, 2.0 * u) if u < 0.5 else slerp_dir(mid, b, 2.0 * u - 1.0)
    th = math.acos(c)
    sa, sb = math.sin((1.0 - u) * th) / math.sin(th), math.sin(u * th) / math.sin(th)
    return unit((a[0] * sa + b[0] * sb, a[1] * sa + b[1] * sb, a[2] * sa + b[2] * sb))


def route(a, b):
    """Decide ONCE per move how the view travels from a to b: None = direct great circle; nearly opposite views get a
    fixed waypoint 90 deg from a (the camera arcs round rather than through). Per-frame decisions whipped."""
    c = dot(a, b)
    if c > 0.7:                                                  # < 45 deg: a direct great circle
        return None
    if c > -0.9:
        # 2026-11-13: turns over 45 deg get their midpoint fixed at the start too -- the end view keeps moving (a rest
        # riding a fast planet) and a great circle between nearly opposite views swings its plane wildly (whip pans)
        return slerp_dir(a, b, 0.5)
    n = cross(a, b)
    if norm(n) < 0.2:
        n = cross(a, (0.0, 1.0, 0.0) if abs(a[1]) < 0.9 else (1.0, 0.0, 0.0))
    return unit(cross(unit(n), a))


def lerp_pose(a, b, u, via=None):
    ca, va, da, ra = a
    cb, vb, db, rb = b
    la, lb = math.log(max(da, 1e-4)), math.log(max(db, 1e-4))
    if abs(lb - la) > 0.05:
        # 2026-11-13: the look-at point travels in step with the zoom (fraction of the distance change done), so the
        # speed relative to the current distance stays even -- a linear ctr with a log d rushed the end of a zoom-in
        g = (math.exp(la + (lb - la) * u) - math.exp(la)) / (math.exp(lb) - math.exp(la))
    else:
        g = u
    ctr = lerp3(ca, cb, g)
    if via is None:
        view = slerp_dir(va, vb, u)
    else:
        view = slerp_dir(va, via, 2.0 * u) if u < 0.5 else slerp_dir(via, vb, 2.0 * u - 1.0)
    d = math.exp(math.log(max(da, 1e-4)) * (1.0 - u) + math.log(max(db, 1e-4)) * u)
    return (ctr, view, d, ra + wrap_pi(rb - ra) * u)          # the short way round (rolls wrap at +-pi)


def rotate_rv(v, rv):
    """rotate v by the rotation vector rv (axis * angle, Rodrigues)."""
    th = norm(rv)
    if th < 1e-12:
        return v
    k = scale(rv, 1.0 / th)
    c, s_ = math.cos(th), math.sin(th)
    kv = cross(k, v)
    kd = dot(k, v)
    return (v[0] * c + kv[0] * s_ + k[0] * kd * (1.0 - c),
            v[1] * c + kv[1] * s_ + k[1] * kd * (1.0 - c),
            v[2] * c + kv[2] * s_ + k[2] * kd * (1.0 - c))


class Drift:
    """how far a moving endpoint's view has turned since a move began, accumulated frame by frame as a rotation
    vector (so it can pass 180 deg: a rest riding tide turns ~a full circle during a 5 s glide)."""
    def __init__(self, v0):
        self.prev = unit(v0)
        self.rv = (0.0, 0.0, 0.0)

    def update(self, v):
        v = unit(v)
        c = cross(self.prev, v)
        sn = norm(c)
        if sn > 1e-12:
            ang = math.atan2(sn, dot(self.prev, v))
            self.rv = add(self.rv, scale(c, ang / sn))
        self.prev = v
        return self

    def unwind(self, v, frac):
        """the live view with `frac` of the drift taken back out."""
        return rotate_rv(v, scale(self.rv, -frac))


def move_pose(a, b, u, via, da=None, db=None):
    """lerp_pose for a MOVE whose endpoints keep moving (a rest riding a fast planet, a chase seat): each endpoint's
    view drift since the move began (Drift, updated by the caller this frame) counts only as much as the move's weight
    on it -- the source's fades out, the target's fades in -- so the two can't swing to nearly opposite directions
    mid-move (the great circle between them flips its plane: whip pans, 2026-11-13). u = 0 / 1 give the live
    endpoints exactly."""
    w = min(max(u, 0.0), 1.0)
    va = unit(da.unwind(a[1], w)) if da is not None else a[1]
    vb = unit(db.unwind(b[1], 1.0 - w)) if db is not None else b[1]
    return lerp_pose((a[0], va, a[2], a[3]), (b[0], vb, b[2], b[3]), u, via)


def roll_to_vertical(view, cam, target, sign):
    """roll (for look_at_quat) that puts world point `target` on the frame's vertical axis, above (sign > 0) or below."""
    q0 = look_at_quat(view, 0.0)
    c0 = cam_space(q0, cam, target)
    want = math.atan2(c0[0], c0[1]) if sign > 0 else math.atan2(c0[0], c0[1]) + math.pi
    best = None
    for roll in (want, -want):
        q = look_at_quat(view, roll)
        c = cam_space(q, cam, target)
        err = abs(c[0]) + (0.0 if c[1] * sign > 0.0 else 10.0)
        if best is None or err < best[0]:
            best = (err, roll)
    return best[1]


def smootherstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


HEAVY_C = 1.39                   # ease_heavy overshoot: 4c^3 / (54 (c+1)^2) of the move = 3.5 % at 1.39 (user 2026-11-12: "heavier,
                                 # a little snapback when it lands")


SNAP_BEATS = 1.0                 # the snapback occupies the last beat of a move (user 2026-11-12: "align with the beat clock")
SNAP_A = 0.035                   # ... and overshoots by this fraction of the move, gated (user: "a bit much"):
SNAP_V_REF = 15.0                # deg per beat: a move slower than this snaps proportionally less (no momentum, no thunk)
SNAP_CAP_DEG = 1.0               # the swing never reaches farther than this on screen (a long sweep's 3.5 % was 2+ deg)


def move_deg(pose0, pose1):
    """how big a move looks: the view's turn, or the camera's travel as seen at the destination, whichever is larger."""
    turn = math.degrees(angle(pose0[1], pose1[1]))
    travel = math.degrees(norm(sub(pose_cam(pose1), pose_cam(pose0))) / max(pose1[2], 1e-6))
    return max(turn, travel)


def snap_amplitude(pose0, pose1, beats):
    """the overshoot fraction for this move: SNAP_A, scaled down for slow moves and capped at SNAP_CAP_DEG on screen."""
    m = move_deg(pose0, pose1)
    if m < 1e-6:
        return 0.0
    speed = m / max(float(beats), 1e-6)
    over = min(SNAP_A * m * min(1.0, speed / SNAP_V_REF), SNAP_CAP_DEG)
    return over / m


def ease_heavy_beats(u, total_beats, snap_beats=SNAP_BEATS, A=SNAP_A):
    """a move of `total_beats` that ends ON a beat: the camera crosses its target one snap_beats before the end (on the
    beat before), overshoots by A (peak a third of the snap later), settles exactly on the landing beat. The main travel
    is a slow-start cubic whose end velocity feeds the snap, so the whole move is C1. Moves shorter than 2 snaps snap
    over their second half."""
    u = min(max(u, 0.0), 1.0)
    total = max(float(total_beats), 1e-3)
    r = min(snap_beats / total, 0.5)                                  # the snap's share of the move
    # snap shape g(x) = (27/4) x (1-x)^2: g(0)=0, g'(0)=27/4, peak 1 at x=1/3, g(1)=g'(1)=0
    v_snap = 6.75 * A                                                 # the snap's start velocity (snap-local units)
    v_main = v_snap * (1.0 - r) / r                                   # ... as the main part's end velocity (main-local)
    if u < 1.0 - r:
        x = u / (1.0 - r)
        return (3.0 - v_main) * x * x + (v_main - 2.0) * x * x * x   # Hermite: p0 0, m0 0, p1 1, m1 v_main
    x = (u - (1.0 - r)) / r
    return 1.0 + A * 6.75 * x * (1.0 - x) * (1.0 - x)


def ease_heavy(u, c=HEAVY_C):
    """an inertia curve for camera moves: slow to get going (x^(c+3)), overshoots the target by ~3.5 % and settles back
    (easeOutBack); C1 at the midpoint and at both ends, so the follow phase after a glide starts without a kick. Values
    > 1 near the end are meant: lerp_pose extrapolates past the target and comes back."""
    u = min(max(u, 0.0), 1.0)
    if u < 0.5:
        return 0.5 * (2.0 * u) ** (c + 3.0)
    t = 2.0 * u - 2.0
    return 0.5 + 0.5 * (1.0 + (c + 1.0) * t * t * t + c * t * t)
