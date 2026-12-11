const float PI  = 3.141592653589793;
const float TAU = 6.283185307179586;
const float DEG = 0.017453292519943295;

#ifndef PHONE
uniform float u_xb_alive;
uniform vec2  u_xb_ls, u_xb_rs;
uniform vec2  u_xb_trig;
uniform vec4  u_xb_tap;

uniform sampler2D u_sunmap;
uniform sampler2D u_chromomap;
uniform sampler2D u_giantmap;
uniform sampler2D u_rockmap;
uniform sampler2D u_ringprof;
uniform sampler2D u_skymap;
uniform sampler2D u_atlasA;
uniform sampler2D u_atlasX;
#define ATLAS_TW      4096.0
#define CLOCK_NOW iTime
#define WALL_SOD  iDate.w
#else
#define CLOCK_NOW time
#define WALL_SOD  date.w
#define ATLAS_TW      1024.0
#endif

#define ATLAS_PAD     16.0
#define ATLAS_ROWS    5.0
#define N_SLOT        18
const bool ATLAS_OK[N_SLOT] = bool[](true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true);
int atlasSlot(int type) {
    if (type == 9)  return 0;
    if (type == 8)  return 1;
    if (type == 10) return 2;
    if (type == 2)  return 3;
    if (type == 3)  return 4;
    if (type == 15) return 5;
    if (type == 5)  return 13;
    if (type == 11) return 6;
    if (type == 12) return 7;
    if (type == 13) return 8;
    if (type == 1)  return 9;
    if (type == 4)  return 10;
    if (type == 6)  return 11;
    if (type == 14) return 12;
    if (type == 16) return 14;
    if (type == 17) return 15;
    if (type == 18) return 16;
    if (type == 19) return 17;
    return -1;
}

#define TU_S          60.0
#define STAR_PULSE    0.25
#define REAL_TU_S     5.28e6
#define SPEED_MIN     (TU_S / REAL_TU_S)
#define SPEED_MAX     10.0
#define SPEED_SWIPE_BAND 0.16
#define SPEED_SWIPE_GAIN 0.5
float speedOf(float u) {
    u = clamp(u, 0.0, 1.0);
    return u < 0.5 ? exp(mix(log(SPEED_MIN), 0.0, u * 2.0)) : exp(mix(0.0, log(SPEED_MAX), (u - 0.5) * 2.0));
}
float worldTime(vec4 clk, vec4 w10, vec4 w11) {
    return (clk.r * 60.0 + clk.g + w10.x * 3600.0 + w10.y * 60.0 + w10.z + w10.w * 1e-3 + w11.x * 1e-6) / TU_S;
}

#define FOCAL         1.0
#define CAM_D_HOME    1.7
#define CAM_D_MIN     0.08
#define CAM_LOCK_MIN_R 1.5
#define CAM_LOCK_D_R  9.0
#define N_TARGET      (1 + N_BODY)
#define CAM_D_MAX     6.0
#define HOME_ABOVE    6.0
#define SPIN_RATE     1.6
#define SPIN_ATTACK   8.0
#define SPIN_TAU      1.1
#define SPIN_TAU_DESK 0.12
#define STICK_CURVE   2.0
#define ROLL_RATE     1.2
#define XB_ROLL_SIGN  1.0
#define SPEED_TRIG_RATE 0.3
#define ZOOM_RATE     0.9
#define TRACK_GAIN    3.0
#define PINCH_GAIN    1.6
#define FLING_MAX     2.5
#define TOUCH_Y_SIGN  1.0
#define TAP_MAX_FRAMES 12.0
#define TAP_MAX_PX     30.0
#define TAP_TOL_PX     70.0

#define N_STAR 2
const float ST_GM[N_STAR]  = float[](1.00, 0.40);
const float ST_R[N_STAR]   = float[](0.011, 0.050);
const vec3  ST_COL[N_STAR] = vec3[](vec3(0.80, 0.88, 1.00), vec3(1.00, 0.17, 0.05));
const float ST_INT[N_STAR] = float[](1.30, 0.65);
const vec3  ST_CHROMO[N_STAR] = vec3[](vec3(0.55, 0.35, 1.00), vec3(1.00, 0.12, 0.04));
#define BIN_A   1.0
#define BIN_E   0.12
#define BIN_PERI 35.0
#define BIN_PH  0.15
#define GM_TOT  (ST_GM[0] + ST_GM[1])

const float SYS_I[N_STAR]    = float[](12.0, 30.0);
const float SYS_NODE[N_STAR] = float[](0.0, 110.0);

#ifndef BODY_SCALE
#define BODY_SCALE 0.7
#endif
#define BODY_SCALE3 (BODY_SCALE * BODY_SCALE * BODY_SCALE)
#define N_PL   10
const int   PL_HOST[N_PL] = int[](0,     0,     0,     0,     0,     0,       1,     1,     1,     1);
const float PL_A[N_PL]    = float[](0.038, 0.070, 0.106, 0.135, 0.200, 0.282,   0.165, 0.080, 0.112, 0.112);
const float PL_E[N_PL]    = float[](0.10,  0.04,  0.06,  0.04,  0.02,  0.02,    0.015, 0.02,  0.0,   0.0);
const float PL_I[N_PL]    = float[](4.0,  -3.0,   6.0,   5.0,  -5.0,  -7.0,     3.0,  -4.0,   1.5,   1.5);
const float PL_O[N_PL]    = float[](30.0, 200.0, 300.0, 40.0,  170.0, 330.0,   250.0, 80.0,  20.0,  20.0);
const float PL_W[N_PL]    = float[](80.0, 10.0,  250.0, 100.0, 200.0, 330.0,   40.0,  300.0, 0.0,   0.0);
const float PL_WDOT[N_PL] = float[](9.0,  6.0,   4.0,   3.0,   2.0,   1.5,     3.0,   6.0,   0.0,   0.0);
const float PL_PH[N_PL]   = float[](0.10, 0.60,  0.30,  0.50,  0.85,  0.60,    0.20,  0.45,  0.0,   0.0);
const float PL_R[N_PL]    = float[](0.0048*BODY_SCALE,0.0072*BODY_SCALE,0.0060*BODY_SCALE,0.0052*BODY_SCALE,0.0128*BODY_SCALE,0.0104*BODY_SCALE,  0.0130*BODY_SCALE,0.0062*BODY_SCALE,0.0045*BODY_SCALE,0.0040*BODY_SCALE);
const float PL_GM[N_PL]   = float[](0.003*BODY_SCALE3, 0.006*BODY_SCALE3, 0.004*BODY_SCALE3, 0.004*BODY_SCALE3, 0.014*BODY_SCALE3, 0.010*BODY_SCALE3,   0.016*BODY_SCALE3, 0.005*BODY_SCALE3, 0.002*BODY_SCALE3, 0.0015*BODY_SCALE3);
const float PL_TILT[N_PL] = float[](5.0,  23.0,  25.0,  12.0,  27.0,  82.0,    3.0,   40.0,  10.0,  18.0);
const float PL_AZ[N_PL]   = float[](0.0,  60.0,  200.0, 60.0,  150.0, 240.0,   0.0,   20.0,  90.0,  200.0);
const float PL_SPIN[N_PL] = float[](0.05, 0.08,  0.07,  0.06,  0.04,  0.05,    0.035, 0.045, 0.06,  0.07);
const float PL_RIN[N_PL]  = float[](0.0*BODY_SCALE,  0.0*BODY_SCALE,   0.0*BODY_SCALE,   0.0*BODY_SCALE,   0.0165*BODY_SCALE,0.0170*BODY_SCALE,  0.0*BODY_SCALE,   0.0085*BODY_SCALE,0.0*BODY_SCALE,   0.0*BODY_SCALE);
const float PL_ROUT[N_PL] = float[](0.0*BODY_SCALE,  0.0*BODY_SCALE,   0.0*BODY_SCALE,   0.0*BODY_SCALE,   0.0280*BODY_SCALE,0.0230*BODY_SCALE,  0.0*BODY_SCALE,   0.0150*BODY_SCALE,0.0*BODY_SCALE,   0.0*BODY_SCALE);
const int   PL_TYPE[N_PL] = int[](1, 3, 4, 2, 8, 10, 9, 14, 6, 15);
#define N_RING 3
const int   RING_K[N_RING] = int[](4, 5, 7);
#define PL_RING_A 4
#define PL_RING_B 5
#define PL_RING_C 7
#define HS_K1   8
#define HS_K2   9
#define HS_A    0.112
#define HS_AMP  70.0
#define HS_P    4.0
#define HS_RND  0.985
#define HS_PH   0.30

#define N_MOON 8
const int   MO_HOST[N_MOON] = int[](1,      4,      4,      4,      5,      6,      6,      6);
const float MO_D[N_MOON]    = float[](0.016*BODY_SCALE, 0.028*BODY_SCALE,  0.035*BODY_SCALE,  0.042*BODY_SCALE,  0.020*BODY_SCALE,  0.029*BODY_SCALE,  0.034*BODY_SCALE,  0.040*BODY_SCALE);
const float MO_RAD[N_MOON]  = float[](0.0018*BODY_SCALE,0.0022*BODY_SCALE, 0.0019*BODY_SCALE, 0.0026*BODY_SCALE, 0.0019*BODY_SCALE, 0.0024*BODY_SCALE, 0.0021*BODY_SCALE, 0.0027*BODY_SCALE);
const float MO_PH[N_MOON]   = float[](0.0,   0.0,    0.33,   0.66,   0.5,    0.0,    0.33,   0.66);
const int   MO_TYPE[N_MOON] = int[](11,     12,     17,     16,     18,     13,     19,     12);

#define N_TRO 3
const int   TR_HOST[N_TRO] = int[](2, 6, 6);
const float TR_SIGN[N_TRO] = float[](1.0, 1.0, -1.0);
const float TR_RAD[N_TRO]  = float[](0.0030*BODY_SCALE, 0.0036*BODY_SCALE, 0.0032*BODY_SCALE);

const float SYS_BOUND_R[N_STAR] = float[](0.33, 0.23);

#define B_PL   N_STAR
#define B_MO   (N_STAR + N_PL)
#define B_TR   (N_STAR + N_PL + N_MOON)
#define N_BODY (N_STAR + N_PL + N_MOON + N_TRO)

#ifndef N_MET
#define N_MET          6
#endif
#define MET_ROW0       3
#ifndef MET_HIST
#define MET_HIST       16
#endif
#define MET_HIST_EVERY 3
#define MET_EVERY_S    10.0
#define MET_JITTER     0.45
#define MET_FALL_S     16.0
#define MET_FIRST_S    3.0
#define MET_R_START    1.25
#define MET_R          (0.0035 * BODY_SCALE)
#define MET_KILL_R     2.8
#define MET_SOFT       0.004

#define SKY_GAIN      1.6
#define ATM_H         0.07
#define ATM_GLOW      1.0
#define ATM_HAZE      0.06
#define ATM_RIM       0.75
#define ATM_WRAP      0.22
#define RING_FWD      2.5
#define RING_GAP_R    3.0
#define RING_GAP_MIN  (0.0012 * BODY_SCALE)
#define RING_WAKE_AMP 0.6
#define RING_WAKE_LEN 10.0
#define RING_CLUMP    0.55
#define RING_WIND_T   3.0
#define RING_COORB    0.9
#define RING_COORB_W  3.0
#define RING_SLIP_P   0.33
#define RING_SLIP_TAU 0.5
#define RING_SLIP_V   1.5
#define RING_FINE     0.6
#define RING_GRAIN    0.5
#define RING_NEAR_PX  0.0012
#define RING_TRANS    0.3
#define AMBIENT       0.012

vec3 rotXv(vec3 v, float a) { float c = cos(a), s = sin(a); return vec3(v.x, c * v.y - s * v.z, s * v.y + c * v.z); }
vec3 rotYv(vec3 v, float a) { float c = cos(a), s = sin(a); return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z); }
float keplerE(float M, float e) {
    float E = M;
    for (int i = 0; i < 6; i++) E -= (E - e * sin(E) - M) / (1.0 - e * cos(E));
    return E;
}
vec3 ellipse(float a, float e, float M) {
    float E = keplerE(M, e);
    return vec3(a * (cos(E) - e), 0.0, a * sqrt(1.0 - e * e) * sin(E));
}
vec3 frameR(vec3 v, float node, float inc, float peri) { return rotYv(rotXv(rotYv(v, peri), inc), node); }

#define CYCLE_TU 720.0
float cycN(float n) { return TAU * max(floor(CYCLE_TU * n / TAU + 0.5), 1.0) / CYCLE_TU; }

vec3 binaryRel(float t) {
    float n = cycN(sqrt(GM_TOT / (BIN_A * BIN_A * BIN_A)));
    return rotYv(ellipse(BIN_A, BIN_E, n * t + TAU * BIN_PH), BIN_PERI * DEG);
}
vec3 starPos(int s, float t) {
    vec3 r = binaryRel(t);
    return s == 0 ? -r * (ST_GM[1] / GM_TOT) : r * (ST_GM[0] / GM_TOT);
}
vec3 sysR(int s, vec3 v) { return rotYv(rotXv(v, SYS_I[s] * DEG), SYS_NODE[s] * DEG); }
void horseshoe(int k, float t, out float r, out float lam) {
    float n0 = cycN(sqrt(ST_GM[1] / (HS_A * HS_A * HS_A)));
    float psi = TAU * (t / HS_P + HS_PH), s = sin(psi), c = cos(psi);
    float amp = HS_AMP * DEG * (2.0 / PI);
    float phi  = amp * asin(HS_RND * s);
    float dphi = amp * HS_RND * c / sqrt(1.0 - HS_RND * HS_RND * s * s) * (TAU / HS_P);
    float sgn = (k == HS_K1) ? 1.0 : -1.0;
    r   = HS_A - (2.0 / 3.0) * HS_A * sgn * dphi / n0;
    lam = n0 * t + sgn * phi + ((k == HS_K1) ? 0.0 : PI);
}
vec3 planetRel(int k, float t, float lead) {
    float a = PL_A[k], e = PL_E[k];
    float n = cycN(sqrt(ST_GM[PL_HOST[k]] / (a * a * a)));
    float M = n * t + TAU * PL_PH[k];
    if (k == HS_K1 || k == HS_K2) { horseshoe(k, t, a, M); e = 0.0; }
    vec3 v = ellipse(a, e, M + lead);
    return sysR(PL_HOST[k], frameR(v, PL_O[k] * DEG, PL_I[k] * DEG, (PL_W[k] + PL_WDOT[k] * t) * DEG));
}
vec3 planetPos(int k, float t) { return starPos(PL_HOST[k], t) + planetRel(k, t, 0.0); }
vec3 orbitNormal(int k, float t) { return sysR(PL_HOST[k], frameR(vec3(0.0, 1.0, 0.0), PL_O[k] * DEG, PL_I[k] * DEG, 0.0)); }
vec3 spinAxis(int k) { return sysR(PL_HOST[k], rotYv(rotXv(vec3(0.0, 1.0, 0.0), PL_TILT[k] * DEG), PL_AZ[k] * DEG)); }
void axisBasis(vec3 ax, out vec3 u, out vec3 v) {
    u = normalize(cross(ax, abs(ax.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0)));
    v = cross(ax, u);
}
float moonAngle(int m, float t) {
    int h = MO_HOST[m];
    float d = MO_D[m];
    return cycN(sqrt(PL_GM[h] / (d * d * d))) * t + TAU * MO_PH[m];
}
vec3 moonPos(int m, float t) {
    int h = MO_HOST[m];
    vec3 u, v; axisBasis(spinAxis(h), u, v);
    float th = moonAngle(m, t);
    return planetPos(h, t) + MO_D[m] * (cos(th) * u + sin(th) * v);
}
vec4 bodyCalc(int i, float t) {
    if (i < B_PL) return vec4(starPos(i, t), ST_R[i]);
    if (i < B_MO) { int k = i - B_PL; return vec4(planetPos(k, t), PL_R[k]); }
    if (i < B_TR) { int m = i - B_MO; return vec4(moonPos(m, t), MO_RAD[m]); }
    int tr = i - B_TR; int k = TR_HOST[tr];
    return vec4(starPos(PL_HOST[k], t) + planetRel(k, t, TR_SIGN[tr] * TAU / 6.0), TR_RAD[tr]);
}

float bodyRadius(int i) {
    if (i < B_PL) return ST_R[i];
    if (i < B_MO) return PL_R[i - B_PL];
    if (i < B_TR) return MO_RAD[i - B_MO];
    return TR_RAD[i - B_TR];
}
float discOverlap(float r1, float r2, float d) {
    if (d >= r1 + r2) return 0.0;
    float m = min(r1, r2);
    if (d <= abs(r1 - r2)) return PI * m * m;
    float a = r1 * r1, b = r2 * r2;
    float x = (d * d + a - b) / (2.0 * d);
    float y = sqrt(max(a - x * x, 0.0));
    return a * acos(clamp(x / r1, -1.0, 1.0)) + b * acos(clamp((d - x) / r2, -1.0, 1.0)) - d * y;
}
float starVisibleFrom(int s, vec3 ro, float t) {
    vec3 rs = starPos(s, t) - ro; float ds = length(rs); vec3 us = rs / ds;
    float as = ST_R[s] / ds, vis = 1.0;
    for (int i = N_STAR; i < N_BODY; i++) {
        vec4 b = bodyCalc(i, t);
        vec3 rb = b.xyz - ro; float db = length(rb);
        if (db >= ds) continue;
        float ab = b.w / db;
        float sep = acos(clamp(dot(us, rb / db), -1.0, 1.0));
        if (sep >= as + ab) continue;
        vis *= 1.0 - discOverlap(as, ab, sep) / (PI * as * as);
    }
    return vis;
}
int bodyStar(int i) {
    if (i < B_PL) return i;
    if (i < B_MO) return PL_HOST[i - B_PL];
    if (i < B_TR) return PL_HOST[MO_HOST[i - B_MO]];
    return PL_HOST[TR_HOST[i - B_TR]];
}

vec3 gravAt(vec3 p, float t) {
    vec3 g = vec3(0.0);
    for (int s = 0; s < N_STAR; s++) {
        vec3 d = starPos(s, t) - p; float r2 = dot(d, d) + MET_SOFT * MET_SOFT;
        g += d * (ST_GM[s] / (r2 * sqrt(r2)));
    }
    for (int k = 0; k < N_PL; k++) {
        vec3 d = planetPos(k, t) - p; float r2 = dot(d, d) + MET_SOFT * MET_SOFT;
        g += d * (PL_GM[k] / (r2 * sqrt(r2)));
    }
    return g;
}
int hitBody(vec3 p, float t) {
    for (int s = 0; s < N_STAR; s++) if (distance(p, starPos(s, t)) < ST_R[s]) return s;
    for (int k = 0; k < N_PL; k++) if (distance(p, planetPos(k, t)) < PL_R[k]) return B_PL + k;
    return -1;
}

vec4 qmul(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
vec4 qaxis(vec3 ax, float a) { return vec4(ax * sin(0.5 * a), cos(0.5 * a)); }
vec3 qrot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
vec4 qconj(vec4 q) { return vec4(-q.xyz, q.w); }
vec4 homeQuat() { return qmul(qaxis(vec3(0.0, 0.0, 1.0), 0.5 * PI), qaxis(vec3(1.0, 0.0, 0.0), HOME_ABOVE * DEG)); }

float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 34.56); return fract(p.x * p.y); }
float h31(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float vnoise3(vec3 p) {
    vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(h31(i), h31(i + vec3(1, 0, 0)), f.x), mix(h31(i + vec3(0, 1, 0)), h31(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(h31(i + vec3(0, 0, 1)), h31(i + vec3(1, 0, 1)), f.x), mix(h31(i + vec3(0, 1, 1)), h31(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
#ifdef PHONE
#define FBM_OCT 3
#else
#define FBM_OCT 5
#endif
float fbm3(vec3 p) { float s = 0.0, a = 0.5; for (int i = 0; i < FBM_OCT; i++) { s += a * vnoise3(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }
float wrapU(float u, float w) { return (0.5 + fract(u) * w) / (w + 1.0); }
vec3 hueRotate(vec3 c, float a) {
    const vec3 k = vec3(0.57735027); float ca = cos(a), sa = sin(a);
    return clamp(c * ca + cross(k, c) * sa + k * dot(k, c) * (1.0 - ca), 0.0, 1.0);
}
