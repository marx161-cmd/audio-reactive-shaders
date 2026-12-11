// Ringhole: image pass.
//
// The ringbox's N-body world (ringbox.mp's sim underneath) with a Kerr-Newman
// black hole where the star was. Every pixel computes its photon path in closed
// form and reads the live ring of grains where that path crosses the disk
// plane; redshift comes from the grains' own motion. Moons, jets and the Gaia
// sky are lensed.

uniform usampler2D u_map, u_mapv;
uniform sampler2D u_mapf;
uniform usampler3D u_jet, u_jetv;
uniform usampler2D u_jetacc;
uniform vec3 u_jetHalf;
uniform samplerCube u_skycube;
uniform sampler2D u_nebula;
uniform sampler2D u_kntable;
uniform sampler2D u_moonMap;
uniform sampler2D u_sunPhoto, u_sunEuv;
uniform vec3 u_ro, u_fw, u_rt, u_up;
uniform float u_fov;
uniform vec4 u_star;
uniform float u_rs;
uniform float u_c;
uniform float u_mapHalf;
uniform float u_starLum;
uniform int u_starMode;
uniform float u_flare;
uniform vec4 u_m0, u_m1, u_m2, u_m3;
uniform vec4 u_mh;
uniform vec4 u_sp0, u_sp1, u_sp2;
uniform vec4 u_sa0, u_sa1, u_sa2;
uniform vec4 u_shv0, u_shv1, u_shv2;
uniform vec4 u_bm0, u_bm1, u_bm2;
uniform vec4 u_pb, u_pwL, u_pwR;
uniform float u_cockpit;
uniform vec4 u_pvel;
uniform vec4 u_pmode;
uniform vec4 u_plock;
uniform vec4 u_nk0, u_nk1, u_nk2, u_nk3;
uniform vec4 u_fx0, u_fx1, u_fx2, u_fx3;
uniform vec4 u_fxs;

#define SKY_Q mat3(-0.3044324, 0.9028025, -0.3808417, 0.4184483, -0.1482536, -0.8665041, -0.8435236, -0.4137036, -0.3302147)
#define SKY64_GAIN      6.0
#define SKY64_SHARP     0.5
#define SKY64_MAXGRAD   0.026
#define SKY_LOD_OPEN    2.0
#define SKY_LOD_RING    0.5
#define SKY_STREAK_GAIN 2.0
#define SKY_STREAK_RATIO 8.0
#define SKY_STREAK_TAPS 5
#define SKY_STAR_GCUT   11.0
#define SKY_GAIN        3.20
#define SKY_CAPTURE     2.6
#define NEB_W           16383.0
#define NEB_GAIN        1.0
#define NEB_DUST        1.0
#define GRADE_CONTRAST  1.4
#define GRADE_SATURATION 1.2
#define GRADE_BLACK     -0.02
float wrapU(float u, float w) { return (0.5 + fract(u) * w) / (w + 1.0); }
vec3 skyGrade(vec3 c) {
    c = max(c, 0.0);
    c = 0.18 * pow(c / 0.18 + 1e-6, vec3(GRADE_CONTRAST));
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = max(mix(vec3(l), c, GRADE_SATURATION), 0.0);
    return max(c + GRADE_BLACK, 0.0);
}
vec3 skyRead(vec3 d, float L) { return textureLod(u_skycube, d, L).rgb * SKY64_GAIN; }
vec3 skyTuned(vec3 dir, float b) {
    vec3 d = SKY_Q * dir;
    vec3 gx = dFdx(d) * SKY64_SHARP, gy = dFdy(d) * SKY64_SHARP;
    float ga = dot(gx, gx), gb = dot(gx, gy), gc = dot(gy, gy), gtr = 0.5 * (ga + gc);
    float gMajor = sqrt(gtr + sqrt(max(gtr * gtr - (ga * gc - gb * gb), 0.0)));
    if (gMajor > SKY64_MAXGRAD) { float k = SKY64_MAXGRAD / gMajor; gx *= k; gy *= k; gMajor = SKY64_MAXGRAD; }
    float texel = 1.5708 / 16384.0;
    float Lt = log2(max(gMajor / SKY64_SHARP, 1e-9) / texel);
    float prox = 1.0 - smoothstep(SKY_CAPTURE * 1.05, SKY_CAPTURE * 3.0, b);
    float L = clamp(Lt, 0.0, SKY_LOD_OPEN + SKY_LOD_RING * prox);
    vec3 c = skyRead(d, L);
    if (prox > 0.001) {
        vec3 jx = gx / SKY64_SHARP, jy = gy / SKY64_SHARP;
        float a = dot(jx, jx), bb = dot(jx, jy), cc = dot(jy, jy);
        float tr = 0.5 * (a + cc), dt = sqrt(max(tr * tr - (a * cc - bb * bb), 0.0));
        float l1 = tr + dt;
        vec2 v1 = (abs(bb) > 1e-20) ? normalize(vec2(bb, l1 - a)) : ((a >= cc) ? vec2(1, 0) : vec2(0, 1));
        vec3 ax = jx * v1.x + jy * v1.y;
        float axl = length(ax);
        if (axl > 1e-12) {
            ax /= axl;
            float half_ = 0.5 * min(sqrt(l1), texel * exp2(L) * SKY_STREAK_RATIO);
            vec3 acc = vec3(0.0); float wt = 0.0;
            for (int i = -SKY_STREAK_TAPS; i <= SKY_STREAK_TAPS; i++) {
                float f = float(i) / float(SKY_STREAK_TAPS);
                float w = exp(-2.5 * f * f);
                acc += w * skyRead(normalize(d + ax * (f * half_)), L);
                wt += w;
            }
            c = mix(c, acc / wt * SKY_STREAK_GAIN, smoothstep(0.05, 0.9, prox));
        }
    }
    float pk = max(c.r, max(c.g, c.b)) / SKY64_GAIN;
    float thr = 0.5 * 0.13 * pow(10.0, 0.148 * (11.7 - SKY_STAR_GCUT));
    c *= smoothstep(thr * 0.5, thr * 1.5, pk);
    c *= SKY_GAIN;
    float lensStress = smoothstep(SKY_CAPTURE * 1.05, SKY_CAPTURE * 2.5, b);
    c = mix(vec3(dot(c, vec3(0.299, 0.587, 0.114))), c, clamp(lensStress, 0.35, 1.0));
    vec2 nuv = vec2(atan(d.z, d.x) / TAU + 0.5, 1.0 - acos(clamp(d.y, -1.0, 1.0)) / PI);
    vec4 neb = texture(u_nebula, vec2(wrapU(nuv.x, NEB_W), nuv.y));
    float ext = clamp(neb.a * NEB_DUST, 0.0, 1.0);
    return skyGrade(c * (1.0 - ext) + neb.rgb * NEB_GAIN);
}
#define CAM_RMIN    2.6
#define DISK_ORDERS 4
#define DISK_NREF   8.25
#define DISK_TAU    0.8
#define DISK_GAIN   0.5
#define DISK_TFALL  1.7
#define DISK_IFALL  1.0
#define BODY_PRE    1.6
#define BODY_HOLE   4.5
#define BODY_PRE2   3.0
#define MAP_N       2048.0
#define TAB_RIN     0.572600
#define TAB_ROUT    20.0
#define JET_ON      0
#define JET_NS      10
#define JET_RNEAR   7.0
#define JET_GAIN    0.012
#define JET_COL     vec3(0.55, 0.72, 1.00)
#define JET_ZFADE   4.0
float gDbgExact = 0.0, gDbgTPole = 1.0, gDbgDPole = 0.0;
#define POLE_COS    0.95
#define BODY_NS_D   64
#define BODY_NS     16
#define BODY_NR     6
#define BODY_RMAX   16.0
#define BODY_SEGM   0.6
#define SHELL_K     3.0
#define SHELL_GAIN  1.4
#define SHELL_W     0.55
#define SHELL_RIM   0.9
#define STAR_COL    vec3(0.94, 0.97, 1.00)
#define STAR_LIGHT  vec3(0.90, 0.95, 1.00)
#define MOON_AMB    0.035
#define LIMB_U1     0.60
#define LIMB_U2     0.12

vec3 kelvinToRgb(float k) {
    k = clamp(k, 1000.0, 40000.0) * 0.01;
    float r = (k <= 66.0) ? 255.0 : 329.698727446 * pow(max(k - 60.0, 1e-3), -0.1332047592);
    float g = (k <= 66.0) ? 99.4708025861 * log(max(k, 1.0)) - 161.1195681661
                          : 288.1221695283 * pow(max(k - 60.0, 1e-3), -0.0755148492);
    float b = (k >= 66.0) ? 255.0 : (k <= 19.0) ? 0.0 : 138.5177312231 * log(max(k - 10.0, 1e-3)) - 305.0447927307;
    return clamp(vec3(r, g, b) / 255.0, 0.0, 1.0);
}
float diskTpeak(int m) { return m == 1 ? 6000.0 : (m == 2 ? 4200.0 : 11000.0); }

vec2 knTauAtR(KRay R, float r0) {
    vec2 out2 = vec2(1.0);
    if (R.rcase == 2) {
        if (r0 < R.r4) return out2;
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1;
        float s0 = sqrt(clamp(r31 * (r0 - R.r4) / (r41 * (r0 - R.r3)), 0.0, 1.0));
        float F0 = ellF(kasin(s0), R.rk);
        out2 = vec2((F0 - R.rX0) / R.rc, (-F0 - R.rX0) / R.rc);
    } else if (R.rcase == 3) {
        float x3 = (R.rA * (r0 - R.r1) - R.rB * (r0 - R.r2)) / (R.rA * (r0 - R.r1) + R.rB * (r0 - R.r2));
        float F0 = ellF(kacos(clamp(x3, -1.0, 1.0)), R.rk);
        out2 = vec2((F0 - R.rX0) / R.rc, (-F0 - R.rX0) / R.rc);
    } else if (R.rcase == 4) {
        float X = ellF(katan((r0 - R.r2) / abs(R.im2)) + katan(R.g0), R.rk);
        out2 = vec2((X - R.rX0) / (R.rc * R.nur), 1.0);
    }
    if (!(out2.x < 0.0 && -out2.x < R.send)) out2.x = 1.0;
    if (!(out2.y < 0.0 && -out2.y < R.send)) out2.y = 1.0;
    return out2;
}
float knPhiRate(KRay R, float r, float c) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float Del = r * r - 2.0 * M * r + a * a + Q * Q;
    float s2 = max(1.0 - c * c, 1e-4);
    return a * (2.0 * M * r - Q * Q - a * R.lam) / Del + R.lam / s2;
}

float ditherHash(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
vec2 mapRead(float rc, float pc) {
    vec2 xy = u_star.xy + rc * u_rs * vec2(cos(pc), sin(pc));
    vec2 uv = (xy - u_star.xy + u_mapHalf) / (2.0 * u_mapHalf);
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec2(0.0);
    uv += (vec2(ditherHash(gl_FragCoord.xy + rc), ditherHash(gl_FragCoord.yx - pc)) - 0.5) / MAP_N;
    vec4 m = texture(u_mapf, uv);
    return vec2(m.x / DISK_NREF, m.y);
}
float knRedshift(float r, float Om, float lam) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float V = (2.0 * M * r - Q * Q) / (r * r);
    float gtt = -(1.0 - V), gtp = -a * V, gpp = r * r + a * a + a * a * V;
    float nrm = -(gtt + 2.0 * Om * gtp + Om * Om * gpp);
    float ut = inversesqrt(max(nrm, 0.02));
    return 1.0 / max(ut * (1.0 - Om * lam), 0.05);
}
vec4 diskCross(float rc, float pc, float lam) {
    vec2 m = mapRead(rc, pc);
    float dens = m.x;
    if (dens <= 0.001) return vec4(0.0);
    float Om = (m.y / (rc * u_rs)) * (u_rs / u_c);
    float g = knRedshift(rc, Om, lam);
    float rw = max(rc * u_rs, 0.35);
    float T = diskTpeak(u_starMode) * pow(1.0 / rw, DISK_TFALL);
    float alpha = 1.0 - exp(-DISK_TAU * dens);
    vec3 c = kelvinToRgb(g * min(T, diskTpeak(u_starMode) * 1.6));
    c *= c;
    float g2 = g * g;
    vec3 e = c * (g2 * g2) * min(dens, 3.0) * pow(1.0 / rw, DISK_IFALL) * DISK_GAIN;
    return vec4(e, alpha);
}

vec3 starBaseM(int m) {
    if (m == 1) return vec3(1.72, 0.78, 0.20);
    if (m == 2) return vec3(1.18, 0.095, 0.025);
    return vec3(1.48, 1.54, 1.68);
}
vec3 starActiveM(int m) {
    if (m == 1) return vec3(1.85, 1.05, 0.32);
    if (m == 2) return vec3(1.55, 0.30, 0.075);
    return vec3(1.40, 1.48, 1.62);
}
vec3 starPenM(int m) {
    if (m == 1) return vec3(1.15, 0.55, 0.15);
    if (m == 2) return vec3(0.82, 0.065, 0.015);
    return vec3(0.95, 1.05, 1.22);
}
vec3 starGlowM(int m) {
    if (m == 1) return vec3(1.00, 0.78, 0.42);
    if (m == 2) return vec3(1.00, 0.24, 0.09);
    return vec3(0.94, 0.97, 1.00);
}
vec3 starLightM(int m) {
    if (m == 1) return vec3(1.00, 0.78, 0.55);
    if (m == 2) return vec3(1.00, 0.27, 0.12);
    return vec3(0.90, 0.95, 1.00);
}
vec3 ringM(int m) {
    if (m == 1) return vec3(1.00, 0.78, 0.55);
    if (m == 2) return vec3(0.85, 0.23, 0.12);
    return vec3(0.72, 0.84, 1.00);
}
vec3 limbM(int m) {
    if (m == 1) return vec3(1.00, 0.48, 0.12);
    if (m == 2) return vec3(0.58, 0.055, 0.015);
    return vec3(0.74, 0.84, 1.00);
}
vec3 uvM(int m) {
    if (m == 1) return vec3(1.00, 0.55, 0.20);
    if (m == 2) return vec3(1.00, 0.12, 0.035);
    return vec3(0.32, 0.50, 1.00);
}
vec3 coronaM(int m) {
    if (m == 1) return vec3(1.00, 0.55, 0.18);
    if (m == 2) return vec3(1.00, 0.14, 0.04);
    return vec3(0.82, 0.90, 1.00);
}
float uvGlowM(int m) {
    return m == 0 ? 0.060 : (m == 1 ? 0.010 : 0.006);
}

float sphere(vec3 ro, vec3 rd, vec3 c, float r) {
    vec3 oc = ro - c;
    float b = dot(oc, rd), q = dot(oc, oc) - r * r, d = b * b - q;
    if (d < 0.0) return -1.0;
    float t = -b - sqrt(d);
    return t > 0.0 ? t : -1.0;
}
vec3 heatCol(float T) {
    float x = clamp((T - 0.45) / 0.75, 0.0, 1.2);
    return vec3(1.0, 0.35, 0.06) * smoothstep(0.0, 0.5, x) * 2.0 + vec3(0.0, 0.45, 0.25) * smoothstep(0.4, 1.0, x) * 2.0
         + vec3(0.0, 0.0, 0.35) * smoothstep(0.9, 1.2, x);
}
// @lib cockpit_hud_fn begin (generated by tools/lib_sync.py from shaders/_lib/cockpit_hud_fn.glsl -- edit that)
float seg7(vec2 p, int d) {
    int m = d == 0 ? 0x3F : d == 1 ? 0x06 : d == 2 ? 0x5B : d == 3 ? 0x4F : d == 4 ? 0x66 :
            d == 5 ? 0x6D : d == 6 ? 0x7D : d == 7 ? 0x07 : d == 8 ? 0x7F : 0x6F;
    float r = 0.0, w = 0.12;
    vec2 a[7] = vec2[7](vec2(0.5, 2.0), vec2(1.0, 1.5), vec2(1.0, 0.5), vec2(0.5, 0.0), vec2(0.0, 0.5), vec2(0.0, 1.5), vec2(0.5, 1.0));
    for (int i = 0; i < 7; i++) {
        if ((m >> i & 1) == 0) continue;
        bool hz = (i == 0 || i == 3 || i == 6);
        vec2 q = abs(p - a[i]);
        float dd = hz ? max(q.x - 0.4, q.y) : max(q.y - 0.4, q.x);
        r = max(r, 1.0 - smoothstep(w * 0.6, w, dd));
    }
    return r;
}
#ifndef COCKPIT_HUD_SCALE
#define COCKPIT_HUD_SCALE 1.0
#endif
// @lib cockpit_hud_fn end
vec3 toScreen(vec3 x, vec2 res) {
    vec3 rel = x - u_ro;
    float z = dot(rel, u_fw);
    vec2 uv = vec2(dot(rel, u_rt), dot(rel, u_up)) / max(z, 1e-4);
    return vec3(uv / (2.0 * u_fov) * min(res.x, res.y) + 0.5 * res, z);
}
float segDist(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}
float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }

#define SF_SPEED    0.035
#define SF_SPIN     0.012
#define SF_GAIN     3.0
#define SF_TINT     vec3(1.30, 0.92, 0.60)
#define LIMB_U1     0.60
#define LIMB_U2     0.12
#define LIMB_COL    vec3(0.74, 0.84, 1.00)
#define CORONA_G    0.9
#define CORONA_H    0.05
float sfHash(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float sfNoise(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(sfHash(i), sfHash(i + vec3(1, 0, 0)), u.x), mix(sfHash(i + vec3(0, 1, 0)), sfHash(i + vec3(1, 1, 0)), u.x), u.y),
               mix(mix(sfHash(i + vec3(0, 0, 1)), sfHash(i + vec3(1, 0, 1)), u.x), mix(sfHash(i + vec3(0, 1, 1)), sfHash(i + vec3(1, 1, 1)), u.x), u.y), u.z);
}
#define SHEAR_P     540.0
#define PULSE_S     2.2
float shearAge() { return mod(iTime, SHEAR_P); }
float sunPulse() { float a = shearAge(); float d = min(a, SHEAR_P - a); return exp(-(d / PULSE_S) * (d / PULSE_S)); }
vec3 sunFrame(vec3 n) {
    float lat = asin(clamp(n.z, -1.0, 1.0));
    float spin = mod(SF_SPIN * iTime, 6.28318530718) - SF_SPIN * 0.24 * sin(lat) * sin(lat) * shearAge();
    float cs = cos(spin), sn = sin(spin);
    return vec3(cs * n.x - sn * n.y, sn * n.x + cs * n.y, n.z);
}
vec2 sunUV(vec3 m) {
    return vec2(fract(atan(m.y, m.x) / 6.28318530718 + 0.5), acos(clamp(m.z, -1.0, 1.0)) / 3.14159265359);
}
vec3 starSurfaceM(vec3 n, float t, int mode) {
    vec3 m = sunFrame(n);
    vec2 uv = sunUV(m);
    vec3 ph = texture(u_sunPhoto, uv).rgb;
    float euv = dot(texture(u_sunEuv, uv).rgb, vec3(0.299, 0.587, 0.114));
    float lum = dot(ph, vec3(0.299, 0.587, 0.114));
    float act = smoothstep(0.04, 0.45, euv);
    vec3 base = mix(starBaseM(mode) * 0.055, starBaseM(mode),
                    smoothstep(0.02, 0.62, lum));
    base = mix(base, starActiveM(mode), act * 0.35);
    float spot = (1.0 - smoothstep(0.10, 0.28, lum)) * smoothstep(0.02, 0.22, euv);
    base *= 1.0 - 0.60 * spot;
    float pen = smoothstep(0.10, 0.20, lum) * (1.0 - smoothstep(0.24, 0.34, lum)) * smoothstep(0.02, 0.20, euv);
    base += starPenM(mode) * pen * 0.85;
    float n2 = sfNoise(m * 9.0 + vec3(0.0, 0.0, SF_SPEED * t * 2.0));
    base *= 0.88 + 0.24 * n2;
    return max(base, 0.0) * SF_GAIN * 0.39;
}

#define SHIP_DRAW   0.035
vec2 mapTinyShip(vec3 p) {
    vec3 s = p;
    s.x = abs(s.x);
    float fuseZ = max(-p.z - 1.2, p.z - 1.0);
    float fuseW = mix(0.04, 0.28, clamp((p.z + 1.2) * 0.45, 0.0, 1.0));
    float fuse = (s.x * 0.85 + abs(p.y) * 1.4) - fuseW;
    fuse = max(fuse, fuseZ);
    float wingZ = max(-s.z - 0.2, s.z - 0.95);
    float wingFlare = mix(0.1, 1.35, clamp((s.z + 0.2) * 0.85, 0.0, 1.0));
    float wingPlane = max(s.x - wingFlare, abs(s.y) - 0.025);
    float wings = max(wingPlane, wingZ);
    vec3 finP = s - vec3(0.35, 0.08, 0.6);
    finP.xy *= mat2(0.92, -0.38, 0.38, 0.92);
    float fin = max(max(abs(finP.x) - 0.015, finP.y - 0.32), abs(finP.z) - 0.25);
    fin = max(fin, -finP.y);
    float h = clamp(0.5 + 0.5 * (wings - fuse) / 0.08, 0.0, 1.0);
    float hull = mix(wings, fuse, h) - 0.08 * h * (1.0 - h);
    hull = min(hull, fin);
    vec3 aftP = s - vec3(0.18, 0.0, 1.02);
    float thruster = length(aftP) - 0.06;
    vec2 res = vec2(hull, 1.0);
    if (thruster < res.x) res = vec2(thruster, 2.0);
    return res;
}
vec2 traceShip(vec3 ro, vec3 rd, vec3 c, vec3 fwd, out mat3 B) {
    vec3 zb = -normalize(fwd);
    vec3 yb = vec3(0.0, 0.0, 1.0);
    if (abs(dot(yb, zb)) > 0.95) yb = vec3(1.0, 0.0, 0.0);
    vec3 xb = normalize(cross(yb, zb));
    yb = cross(zb, xb);
    B = mat3(xb, yb, zb);
    float R = SHIP_DRAW * 1.9;
    vec3 oc = ro - c;
    float b = dot(oc, rd), cc = dot(oc, oc) - R * R, disc = b * b - cc;
    if (disc < 0.0) return vec2(-1.0, 0.0);
    float t0 = max(-b - sqrt(disc), 0.0), t1 = -b + sqrt(disc);
    vec3 pm = transpose(B) * (ro + rd * t0 - c) / SHIP_DRAW;
    vec3 dm = transpose(B) * rd;
    float tm = 0.0, tmax = (t1 - t0) / SHIP_DRAW;
    for (int k = 0; k < 64; k++) {
        vec2 d = mapTinyShip(pm + dm * tm);
        if (d.x < 0.002) return vec2(t0 + tm * SHIP_DRAW, d.y);
        tm += max(d.x * 0.7, 0.003);
        if (tm > tmax) break;
    }
    return vec2(-1.0, 0.0);
}
vec3 shipNormal(vec3 pm) {
    const vec2 e = vec2(0.003, -0.003);
    return normalize(e.xyy * mapTinyShip(pm + e.xyy).x + e.yyx * mapTinyShip(pm + e.yyx).x +
                     e.yxy * mapTinyShip(pm + e.yxy).x + e.xxx * mapTinyShip(pm + e.xxx).x);
}

#define JET_DIMV vec3(128.0, 128.0, 128.0)
#define JET_PTGAIN  0.05
vec2 jetReadTL(vec3 w) {
    vec3 gc = (w - u_star.xyz + u_jetHalf) / (2.0 * u_jetHalf) * JET_DIMV - 0.5;
    if (any(lessThan(gc, vec3(0.0))) || any(greaterThanEqual(gc, JET_DIMV - 1.0))) return vec2(0.0);
    ivec3 q = ivec3(floor(gc)); vec3 f = fract(gc);
    float cnt = 0.0, vs = 0.0;
    for (int k = 0; k < 8; k++) {
        ivec3 o = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        float wgt = (o.x == 0 ? 1.0 - f.x : f.x) * (o.y == 0 ? 1.0 - f.y : f.y) * (o.z == 0 ? 1.0 - f.z : f.z);
        float n = float(texelFetch(u_jet, q + o, 0).r);
        cnt += wgt * n;
        vs += wgt * (float(texelFetch(u_jetv, q + o, 0).r) - 32768.0 * n) / 4096.0;
    }
    return vec2(cnt, cnt > 0.0 ? vs / cnt : 0.0);
}
vec2 jetReadNN(vec3 w, float jit) {
    vec3 gc = (w - u_star.xyz + u_jetHalf) / (2.0 * u_jetHalf) * JET_DIMV + (jit - 0.5);
    if (any(lessThan(gc, vec3(0.0))) || any(greaterThanEqual(gc, JET_DIMV))) return vec2(0.0);
    ivec3 q = ivec3(floor(gc));
    float n = float(texelFetch(u_jet, q, 0).r);
    return vec2(n, n > 0.0 ? (float(texelFetch(u_jetv, q, 0).r) - 32768.0 * n) / (4096.0 * n) : 0.0);
}
vec3 jetEmit(vec2 jr, float z, vec3 nhat) {
    if (jr.x <= 0.0) return vec3(0.0);
    float vz = jr.y;
    float dop = sqrt(max(1.0 - vz * vz, 0.01)) / max(1.0 - vz * nhat.z, 0.05);
    return JET_COL * jr.x * JET_GAIN * dop * dop * dop * exp(-abs(z) / JET_ZFADE);
}
vec3 jetStraight(vec3 o, vec3 d, float t0, float t1) {
    vec3 acc = vec3(0.0);
    float nearR = JET_RNEAR * u_rs;
    int n = 28;
    float dt = (t1 - t0) / float(n);
    for (int i = 0; i < n; i++) {
        vec3 w = o + d * (t0 + (float(i) + 0.5) * dt);
        vec3 rel = w - u_star.xyz;
        if (dot(rel, rel) < nearR * nearR) continue;
        acc += jetEmit(jetReadNN(w, ditherHash(gl_FragCoord.xy + float(i))), rel.z, -d) * dt;
    }
    return acc;
}
vec2 jetBox(vec3 o, vec3 d) {
    vec3 lo = u_star.xyz - u_jetHalf, hi = u_star.xyz + u_jetHalf;
    vec3 inv = 1.0 / (abs(d) + 1e-9) * sign(d + 1e-12);
    vec3 ta = (lo - o) * inv, tb = (hi - o) * inv;
    vec3 tmin = min(ta, tb), tmax = max(ta, tb);
    float t0 = max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), t1 = min(min(tmax.x, tmax.y), tmax.z);
    return vec2(t0, t1);
}
vec3 jetMarch(KRay R, float ph, vec3 relR, vec3 rd) {
    vec3 ro = u_star.xyz + relR * u_rs;
    vec3 acc = vec3(0.0);
    float nearR = JET_RNEAR * u_rs;
    float tch = max(dot(-relR, rd), 0.0);
    float b = length(-relR - rd * tch);
    bool nearIn = b < JET_RNEAR;
    vec2 tb = jetBox(ro, rd);
    if (tb.y > tb.x) {
        float tEnd = tb.y;
        if (nearIn) tEnd = min(tEnd, (tch - sqrt(max(JET_RNEAR * JET_RNEAR - b * b, 0.0))) * u_rs);
        if (tEnd > tb.x) acc += jetStraight(ro, rd, tb.x, tEnd);
    }
    if (!nearIn) return acc;
    vec2 tf = knTauAtR(R, JET_RNEAR);
    float ta = (tf.x < 0.0) ? tf.x : 0.0;
    float tb2 = (tf.y < 0.0) ? tf.y : -R.send * 0.999;
    if (tb2 >= ta) return acc;
    float phi = ph + knDPhi(R, ta);
    float r0 = knR(R, ta), c0 = clamp(knCosTh(R, ta), -1.0, 1.0);
    float rate0 = knPhiRate(R, r0, c0);
    vec3 pprev = relR, plast = relR, pbefore = relR;
    float dtau = (ta - tb2) / float(JET_NS);
    for (int i = 0; i < JET_NS; i++) {
        float t = mix(ta, tb2, (float(i) + 0.5) / float(JET_NS));
        float ri = knR(R, t), ci = clamp(knCosTh(R, t), -1.0, 1.0);
        float rate1 = knPhiRate(R, ri, ci);
        phi += 0.5 * (rate0 + rate1) * (t - (i == 0 ? ta : mix(ta, tb2, (float(i) - 0.5) / float(JET_NS))));
        rate0 = rate1;
        float si = sqrt(1.0 - ci * ci);
        vec3 p = vec3(ri * si * cos(phi), ri * si * sin(phi), ri * ci);
        vec3 w = u_star.xyz + p * u_rs;
        vec3 nhat = normalize(pprev - p);
        float seg = length(pprev - p) * u_rs;
        acc += jetEmit(jetReadTL(w), p.z * u_rs, nhat) * seg;
        pbefore = pprev; pprev = p;
    }
    if (R.escapes && tf.y < 0.0) {
        vec3 o2 = u_star.xyz + pprev * u_rs;
        vec3 d2 = normalize(pprev - pbefore);
        vec2 t2 = jetBox(o2, d2);
        if (t2.y > t2.x) acc += jetStraight(o2, d2, max(t2.x, 0.0), t2.y);
    }
    return acc;
}

float segSeg(vec3 p1, vec3 q1, vec3 p2, vec3 q2) {
    vec3 d1 = q1 - p1, d2 = q2 - p2, rr = p1 - p2;
    float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, rr);
    float sN, tN;
    if (a <= 1e-9 && e <= 1e-9) return length(rr);
    if (a <= 1e-9) { sN = 0.0; tN = clamp(f / e, 0.0, 1.0); }
    else {
        float c = dot(d1, rr);
        if (e <= 1e-9) { tN = 0.0; sN = clamp(-c / a, 0.0, 1.0); }
        else {
            float b = dot(d1, d2), den = a * e - b * b;
            sN = (den != 0.0) ? clamp((b * f - c * e) / den, 0.0, 1.0) : 0.0;
            tN = (b * sN + f) / e;
            if (tN < 0.0) { tN = 0.0; sN = clamp(-c / a, 0.0, 1.0); }
            else if (tN > 1.0) { tN = 1.0; sN = clamp((b - c) / a, 0.0, 1.0); }
        }
    }
    return length((p1 + d1 * sN) - (p2 + d2 * tN));
}
float segPt(vec3 p, vec3 q, vec3 x) { vec3 d = q - p; float h = clamp(dot(x - p, d) / max(dot(d, d), 1e-9), 0.0, 1.0); return length(x - (p + d * h)); }

vec3 shadeStarMoon(vec3 n, vec3 view, float T, int id) {
    int mode = id % 3;
    float om = 1.0 - max(dot(n, -view), 0.0);
    float I = max(1.0 - LIMB_U1 * om - LIMB_U2 * om * om, 0.03);
    vec3 col = starSurfaceM(n, iTime + 7.0 * float(id), mode) * I * 1.6;
    col = mix(col, limbM(mode) * length(col), smoothstep(0.35, 1.0, om) * 0.6);
    col += starGlowM(mode) * SHELL_RIM * pow(om, 3.0);
    col += heatCol(T) * 0.6;
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    float m = min(res.x, res.y);
    vec2 uv = (fragCoord - 0.5 * res) / m * 2.0 * u_fov;
    vec3 rd = normalize(u_fw + uv.x * u_rt + uv.y * u_up);
    vec3 hole = u_star.xyz;
    vec3 ro = u_ro;
    {
        vec3 d = ro - hole; float L = length(d);
        if (L < CAM_RMIN * u_rs) ro = hole + d * (CAM_RMIN * u_rs / max(L, 1e-6));
    }
    vec3 relR = (ro - hole) / u_rs;
    float r = length(relR);
    float th = kacos(clamp(relR.z / r, -1.0, 1.0));
    float ph = katan2(relR.y, relR.x);
    vec3 er = relR / r;
    vec3 eph = vec3(-sin(ph), cos(ph), 0.0);
    vec3 eth = vec3(cos(th) * cos(ph), cos(th) * sin(ph), -sin(th));
    vec3 n = -rd;
    KRay R = knSetup(r, th, ph, vec3(dot(n, er), dot(n, eth), dot(n, eph)));

    vec3 col = vec3(0.0);
    float Tr = 1.0;
    float tauBody = -1e9; vec3 bodyCol = vec3(0.0); bool bodyHit = false; vec3 shellCol = vec3(0.0);
    vec4 SPb[3] = vec4[3](u_sp0, u_sp1, u_sp2);
    vec4 SAb[3] = vec4[3](u_sa0, u_sa1, u_sa2);
    vec4 M[7] = vec4[7](u_m0, u_m1, u_m2, u_m3,
                        vec4(u_sp0.xyz, u_sp0.w > 0.5 ? SHIP_DRAW * 1.9 : 0.0),
                        vec4(u_sp1.xyz, u_sp1.w > 0.5 ? SHIP_DRAW * 1.9 : 0.0),
                        vec4(u_sp2.xyz, u_sp2.w > 0.5 ? SHIP_DRAW * 1.9 : 0.0));
    vec4 NKe[4] = vec4[4](u_nk0, u_nk1, u_nk2, u_nk3);
    vec4 FXe[4] = vec4[4](u_fx0, u_fx1, u_fx2, u_fx3);
    vec4 BMe[2] = vec4[2](u_bm0, u_bm1);
    bool beamOn[4]; vec3 beamA[4], beamB[4]; float dBeam[4], dBurn[4];
    for (int i = 0; i < 2; i++) {
        beamOn[i] = BMe[i].w > 0.5 && SPb[i].w > 0.5;
        beamA[i] = (SPb[i].xyz - hole) / u_rs; beamB[i] = (BMe[i].xyz - hole) / u_rs;
        dBeam[i] = 1e9; dBurn[i] = 1e9;
    }
    for (int i = 2; i < 4; i++) {
        beamOn[i] = u_pb.w > 0.5;
        beamA[i] = ((i == 2 ? u_pwL.xyz : u_pwR.xyz) - hole) / u_rs; beamB[i] = (u_pb.xyz - hole) / u_rs;
        dBeam[i] = 1e9; dBurn[i] = 1e9;
    }
    float dNuke[4], dBlast[4];
    for (int i = 0; i < 4; i++) { dNuke[i] = 1e9; dBlast[i] = 1e9; }
    bool fxOn = beamOn[0] || beamOn[1] || beamOn[2] || NKe[0].w > 0.5 || NKe[1].w > 0.5 || NKe[2].w > 0.5 || NKe[3].w > 0.5
             || FXe[0].w >= 0.0 || FXe[1].w >= 0.0 || FXe[2].w >= 0.0 || FXe[3].w >= 0.0;
    bool want[7];
    bool any = fxOn;
    {
        float tch = max(dot(-relR, rd), 0.0);
        vec3 perp = -relR - rd * tch;
        float b = length(perp);
        vec3 rd2 = normalize(rd + perp * (2.0 / max(b * b, 1.0)));
        vec3 o2 = relR + rd * tch;
        for (int k = 0; k < 7; k++) {
            want[k] = false;
            if (M[k].w <= 0.0) continue;
            vec3 cb = (M[k].xyz - hole) / u_rs;
            float rsh = M[k].w / u_rs * SHELL_K;
            vec3 oc = cb - relR;
            float tcl = max(dot(oc, rd), 0.0);
            bool ok = length(oc - rd * tcl) < rsh + BODY_PRE || b < BODY_HOLE;
            if (!ok && tch > 0.0) {
                vec3 oc2 = cb - o2;
                float t2 = max(dot(oc2, rd2), 0.0);
                ok = length(oc2 - rd2 * t2) < rsh + BODY_PRE2;
            }
            want[k] = ok; any = any || ok;
        }
    }
    float tcs[DISK_ORDERS], rcs[DISK_ORDERS], pcs[DISK_ORDERS];
    int ncross = 0;
    float tLast = 0.0;
    for (int i = 0; i < DISK_ORDERS; i++) {
        tcs[i] = 1.0; rcs[i] = 0.0; pcs[i] = 0.0;
        if (R.rcase == 1) continue;
        float tc = knCrossTau(R, i);
        if (tc > 0.0) continue;
        float rc = knR(R, tc);
        if (rc * u_rs > u_mapHalf * 1.4 || rc < 0.52) continue;
        tcs[i] = tc; rcs[i] = rc; ncross = i + 1; tLast = min(tLast, tc);
    }
    if (R.rcase != 1 && (any || ncross > 0)) {
        vec2 tf = knTauAtR(R, BODY_RMAX);
        float ta = 0.0;
        float tb = any ? ((tf.y < 0.0) ? tf.y : -R.send * 0.999) : 0.0;
        tb = min(tb, tLast - 1e-4);
        tb = max(tb, -R.send * 0.999);
        if (tb < ta) {
            vec3 bA[7], bB[7]; float bTa[7], bTb[7], bD[7];
            vec3 cbs[7]; float rshs[7];
            for (int k = 0; k < 7; k++) {
                cbs[k] = (M[k].xyz - hole) / u_rs; rshs[k] = M[k].w / u_rs * SHELL_K;
                bA[k] = vec3(0.0); bB[k] = vec3(0.0); bTa[k] = 0.0; bTb[k] = 0.0; bD[k] = 1e9;
            }
            float phi = ph;
            float r0 = r, c0 = clamp(cos(th), -1.0, 1.0);
            float rate0 = knPhiRate(R, r0, c0);
            vec3 prev = relR;
            float tprev = ta;
            float tPole = 1.0, phiAtPole = 0.0;
            {
                float phq = ph, rq0 = rate0, tq = ta; bool npq = abs(c0) > POLE_COS;
                for (int i = 1; i <= BODY_NS; i++) {
                    float t = mix(ta, tb, float(i) / float(BODY_NS));
                    float ci = clamp(knCosTh(R, t), -1.0, 1.0);
                    float rq1 = knPhiRate(R, knR(R, t), ci);
                    phq += 0.5 * (rq0 + rq1) * (t - tq);
                    bool np_ = abs(ci) > POLE_COS;
                    if (tPole == 1.0 && ((npq && !np_) || (np_ && i == BODY_NS))) { tPole = t; phiAtPole = phq; }
                    rq0 = rq1; tq = t; npq = np_;
                }
            }
            bool anyBody = false;
            for (int k = 0; k < 7; k++) anyBody = anyBody || want[k];
            bool wedgeC = tPole < 1.0;
            bool wedge = wedgeC && anyBody;
            if (wedgeC) for (int j = 0; j < DISK_ORDERS; j++) if (tcs[j] < 0.0) pcs[j] = ph + knDPhi(R, tcs[j]);
#ifdef RH_DBG9
            gDbgTPole = tPole; gDbgDPole = wedge ? 1.0 : 0.0;
#endif
            for (int i = 1; i <= BODY_NS; i++) {
                float t = mix(ta, tb, float(i) / float(BODY_NS));
                float ri = knR(R, t), ci = clamp(knCosTh(R, t), -1.0, 1.0);
                float rate1 = knPhiRate(R, ri, ci);
                if (!wedgeC) for (int j = 0; j < DISK_ORDERS; j++) {
                    if (tcs[j] <= tprev && tcs[j] > t) {
                        float ratec = knPhiRate(R, rcs[j], 0.0);
                        pcs[j] = phi + 0.5 * (rate0 + ratec) * (tcs[j] - tprev);
                    }
                }
                phi = phi + 0.5 * (rate0 + rate1) * (t - tprev);
                rate0 = rate1;
#ifdef RH_DBG8
                gDbgExact += (tPole < 1.0 && i == 1) ? 1.0 : 0.0;
#endif
                float si = sqrt(1.0 - ci * ci);
                vec3 pi_ = vec3(ri * si * cos(phi), ri * si * sin(phi), ri * ci);
                vec3 dseg = pi_ - prev;
                float L2 = max(dot(dseg, dseg), 1e-9);
                for (int k = 0; k < 7; k++) {
                    if (!want[k]) continue;
                    float h = clamp(dot(cbs[k] - prev, dseg) / L2, 0.0, 1.0);
                    float d = length(cbs[k] - (prev + dseg * h));
                    if (d < bD[k]) { bD[k] = d; bA[k] = prev; bB[k] = pi_; bTa[k] = tprev; bTb[k] = t; }
                }
                if (fxOn) {
                    for (int i = 0; i < 4; i++) if (beamOn[i]) {
                        dBeam[i] = min(dBeam[i], segSeg(prev, pi_, beamA[i], beamB[i]));
                        dBurn[i] = min(dBurn[i], segPt(prev, pi_, beamB[i]));
                    }
                    for (int i = 0; i < 4; i++) {
                        if (NKe[i].w > 0.5) dNuke[i] = min(dNuke[i], segPt(prev, pi_, (NKe[i].xyz - hole) / u_rs));
                        if (FXe[i].w >= 0.0) dBlast[i] = min(dBlast[i], segPt(prev, pi_, (FXe[i].xyz - hole) / u_rs));
                    }
                }
                prev = pi_; tprev = t;
            }
            if (wedge) {
                float phE = ph + knDPhi(R, tPole);
                float rE = knR(R, tPole), cE = clamp(knCosTh(R, tPole), -1.0, 1.0);
                float sE = sqrt(1.0 - cE * cE);
                vec3 prevE = vec3(rE * sE * cos(phE), rE * sE * sin(phE), rE * cE);
                float rateE = knPhiRate(R, rE, cE), tprevE = tPole;
                for (int k = 0; k < 7; k++) if (bTa[k] <= tPole) bD[k] = 1e9;
                for (int i = 1; i <= BODY_NS_D; i++) {
                    float t = mix(tPole, tb, float(i) / float(BODY_NS_D));
                    float ri = knR(R, t), ci = clamp(knCosTh(R, t), -1.0, 1.0);
                    float rate1 = knPhiRate(R, ri, ci);
                    phE += 0.5 * (rateE + rate1) * (t - tprevE);
                    rateE = rate1;
                    float si = sqrt(1.0 - ci * ci);
                    vec3 pE = vec3(ri * si * cos(phE), ri * si * sin(phE), ri * ci);
                    vec3 dseg = pE - prevE;
                    float L2 = max(dot(dseg, dseg), 1e-9);
                    for (int k = 0; k < 7; k++) {
                        if (!want[k]) continue;
                        float h = clamp(dot(cbs[k] - prevE, dseg) / L2, 0.0, 1.0);
                        float d = length(cbs[k] - (prevE + dseg * h));
                        if (d < bD[k]) { bD[k] = d; bA[k] = prevE; bB[k] = pE; bTa[k] = tprevE; bTb[k] = t; }
                    }
                    prevE = pE; tprevE = t;
                }
            }
            for (int k = 0; k < 7; k++) {
                if (!want[k] || bD[k] > rshs[k] + BODY_SEGM) continue;
                vec3 cb = cbs[k];
                float rho = M[k].w / u_rs, rsh = rshs[k];
                float tA = bTa[k], tB = bTb[k];
                vec3 pa = bA[k]; float phr = atan(pa.y, pa.x);
                float ra = length(pa), ca = clamp(pa.z / max(ra, 1e-6), -1.0, 1.0);
                float rateA = knPhiRate(R, ra, ca);
                float dmin = 1e9; vec3 qa = pa, qb = bB[k]; float tqa = tA, tqb = tB;
                vec3 pr2 = pa; float tp2 = tA;
                for (int j = 1; j <= BODY_NR; j++) {
                    float t = mix(tA, tB, float(j) / float(BODY_NR));
                    float rj = knR(R, t), cj = clamp(knCosTh(R, t), -1.0, 1.0);
                    float rateJ = knPhiRate(R, rj, cj);
                    phr = phr + 0.5 * (rateA + rateJ) * (t - tp2);
                    rateA = rateJ;
                    float sj = sqrt(1.0 - cj * cj);
                    vec3 pj = vec3(rj * sj * cos(phr), rj * sj * sin(phr), rj * cj);
                    vec3 dsg = pj - pr2;
                    float L2 = max(dot(dsg, dsg), 1e-9);
                    float h = clamp(dot(cb - pr2, dsg) / L2, 0.0, 1.0);
                    float d = length(cb - (pr2 + dsg * h));
                    if (d < dmin) { dmin = d; qa = pr2; qb = pj; tqa = tp2; tqb = t; }
                    pr2 = pj; tp2 = t;
                }
                if (dmin > rsh) continue;
                vec3 dseg = qb - qa;
                float Ls = max(length(dseg), 1e-6);
                vec3 u = dseg / Ls;
                vec3 oc = qa - cb;
                float bq = dot(oc, u), cq = dot(oc, oc) - rho * rho;
                float dline = sqrt(max(dot(oc, oc) - bq * bq, 0.0));
                float disc = bq * bq - cq;
                if (disc >= 0.0 && k >= 4) {
                    int si = k - 4;
                    vec3 hv = (si == 0 ? u_shv0 : si == 1 ? u_shv1 : u_shv2).xyz;
                    float th2 = length(SAb[si].xyz);
                    if (dot(hv, hv) < 1e-8) hv = th2 > 0.02 ? SAb[si].xyz : vec3(1.0, 0.0, 0.0);
                    mat3 SB;
                    vec3 paw = hole + qa * u_rs;
                    vec2 sh = traceShip(paw - u * (rho * 2.0 * u_rs), u, SPb[si].xyz, hv, SB);
                    if (sh.x > 0.0) {
                        float thw = sh.x - rho * 2.0 * u_rs;
                        float thit = mix(tqa, tqb, clamp(thw / (Ls * u_rs), 0.0, 1.0));
                        if (thit > tauBody) {
                            tauBody = thit; bodyHit = true;
                            vec3 pw = paw + u * thw;
                            vec3 nw = SB * shipNormal(transpose(SB) * (pw - SPb[si].xyz) / SHIP_DRAW);
                            vec3 Ls2 = hole - pw;
                            float dl = length(Ls2);
                            float lam = max(dot(nw, Ls2 / dl), 0.0);
                            float rim = pow(1.0 - max(dot(nw, -u), 0.0), 3.0);
                            if (sh.y > 1.5) bodyCol = vec3(1.0, 0.62, 0.28) * (1.5 + 3.0 * min(th2 * 3.0, 1.0));
                            else bodyCol = vec3(0.55, 0.58, 0.62) * ringM(u_starMode) * (lam * 1.3 / max(dl * dl, 0.25) + 0.14)
                                         + ringM(u_starMode) * rim * 0.12;
                        }
                    }
                    if (th2 > 0.02) {
                        vec3 tail = SPb[si].xyz - normalize(hv) * SHIP_DRAW * 1.05;
                        vec3 ot = paw - tail;
                        float bt = dot(ot, u);
                        float dt2 = sqrt(max(dot(ot, ot) - bt * bt, 0.0)) / (SHIP_DRAW * 0.45);
                        shellCol += vec3(1.0, 0.55, 0.2) * exp(-dt2 * dt2) * 1.6 * min(th2 * 3.0, 1.0);
                    }
                } else if (disc >= 0.0) {
                    float th = max(-bq - sqrt(disc), 0.0);
                    vec3 phit = qa + u * th;
                    float thit = mix(tqa, tqb, clamp(th / Ls, 0.0, 1.0));
                    if (thit > tauBody) {
                        tauBody = thit; bodyHit = true;
                        bodyCol = shadeStarMoon(normalize(phit - cb), u, u_mh[k], k);
                    }
                } else if (k < 4) {
                    float x = (dline - rho) / (rho * SHELL_W);
                    float glow = SHELL_GAIN * exp(-x * x) + 0.12 * SHELL_GAIN * exp(-x * 0.5);
                    shellCol += starGlowM(k % 3) * glow * (1.0 + 0.6 * u_mh[k]);
                }
            }
        }
    }
    if (fxOn) {
        float fl = 0.85 + 0.15 * sin(iTime * 90.0);
        for (int i = 0; i < 4; i++) if (beamOn[i]) {
            float x = dBeam[i] / (0.012 * u_rs / u_rs);
            vec3 bc = i < 2 ? vec3(0.45, 1.0, 0.85) : vec3(1.0, 0.30, 0.45);
            shellCol += bc * (exp(-x * x) * 2.2 + exp(-dBeam[i] / 0.08) * 0.10) * fl;
            float y = dBurn[i] / 0.05;
            shellCol += vec3(1.0, 0.85, 0.6) * (exp(-y * y) * 2.5 + exp(-dBurn[i] / 0.12) * 0.25) * fl * (i == 3 ? 0.0 : 1.0);
        }
        float blink = 0.6 + 0.4 * step(0.5, fract(iTime * 6.0));
        for (int i = 0; i < 4; i++) {
            if (NKe[i].w > 0.5) { float y = dNuke[i] / 0.03; shellCol += vec3(1.0, 0.3, 0.15) * (exp(-y * y) * 2.5 + exp(-dNuke[i] / 0.08) * 0.15) * blink; }
            if (FXe[i].w >= 0.0) {
                float age = FXe[i].w;
                float rW = (0.03 + 0.20 * u_fxs[i]) * sqrt(age) / u_rs;
                float kf = (1.0 - age) * (1.0 - age);
                shellCol += mix(vec3(1.0, 0.95, 0.85), vec3(1.0, 0.45, 0.12), age) * kf *
                            (smoothstep(rW, rW * 0.6, dBlast[i]) * 3.0 + exp(-dBlast[i] / max(rW, 0.01)) * 0.8);
            }
        }
    }
#ifdef RH_DBG3
    { fragColor = vec4(float(ncross), rcs[0], pcs[0], float(R.rcase) + (R.vort ? 10.0 : 0.0)); return; }
#endif
#ifdef RH_DBG4
    { fragColor = vec4(rcs[1], pcs[1], R.lam, R.eta); return; }
#endif
#ifdef RH_DBG6
    { vec2 mm = mapRead(rcs[0], pcs[0]);
      vec2 xy = u_star.xy + rcs[0] * u_rs * vec2(cos(pcs[0]), sin(pcs[0]));
      vec2 uv = (xy - u_star.xy + u_mapHalf) / (2.0 * u_mapHalf);
      vec2 dx = dFdx(uv) * MAP_N, dy = dFdy(uv) * MAP_N;
      fragColor = vec4(mm.x, mm.y, log2(max(length(dx), length(dy))), length(dx)); return; }
#endif
#ifdef RH_DBG8
    { fragColor = vec4(gDbgExact, float(ncross), any ? 1.0 : 0.0, float(R.rcase)); return; }
#endif
#ifdef RH_DBG9
    { float e0 = tcs[0] < 0.0 ? pcs[0] - (ph + knDPhi(R, tcs[0])) : 0.0; e0 -= 6.28318530718 * floor(e0 / 6.28318530718 + 0.5);
      float e1 = tcs[1] < 0.0 ? pcs[1] - (ph + knDPhi(R, tcs[1])) : 0.0; e1 -= 6.28318530718 * floor(e1 / 6.28318530718 + 0.5);
      fragColor = vec4(e0, e1, gDbgTPole, gDbgDPole); return; }
#endif
#ifdef RH_DBG7
    { fragColor = vec4(R.up, R.lam, R.vort ? 1.0 : 0.0, float(R.rcase)); return; }
#endif
#ifdef RH_DBG5
    { fragColor = vec4(tcs[0], tcs[1], R.send, float(R.escapes ? 1 : 0)); return; }
#endif
    if (R.rcase != 1) {
        for (int i = 0; i < DISK_ORDERS; i++) {
            float tc = tcs[i];
            if (tc > 0.0) continue;
            if (bodyHit && tc < tauBody) break;
            float rc = rcs[i], pc = pcs[i];
            vec4 e = diskCross(rc, pc, R.lam);
#ifdef RH_DBG
            { vec2 mm = mapRead(rc, pc); float Om = (mm.y / (rc * u_rs)) * (u_rs / u_c);
              fragColor = vec4(mm.x, knRedshift(rc, Om, R.lam), rc * u_rs, mm.y); return; }
#endif
            col += Tr * e.rgb;
            Tr *= 1.0 - e.a;
            if (Tr < 1e-3) break;
        }
    }
    if (bodyHit) {
        col += Tr * bodyCol;
        Tr = 0.0;
    }
#if JET_ON == 1
    if (R.rcase != 1) col += jetMarch(R, ph, relR, rd);
    {
        ivec2 ip = ivec2(fragCoord);
        float sum = 0.0;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++)
            sum += float(texelFetch(u_jetacc, clamp(ip + ivec2(dx, dy), ivec2(0), ivec2(res) - 1), 0).r);
        col += JET_COL * sum * JET_PTGAIN / 9.0;
    }
#endif
    col += shellCol;
    if (R.rcase != 1 && R.escapes && Tr > 1e-3) {
        float tau = -R.send;
        float c = clamp(knCosTh(R, tau), -1.0, 1.0), s = sqrt(1.0 - c * c);
        float p = ph + knDPhi(R, tau);
        vec3 dir = vec3(s * cos(p), s * sin(p), c);
        float tch = max(dot(-relR, rd), 0.0);
        float bImp = length(-relR - rd * tch);
        col += Tr * pow(skyTuned(dir, bImp), vec3(2.2));
    }

    float px = min(res.x, res.y) / 2410.0;
    for (int i = 0; i < 3; i++) {
        if (SPb[i].w < 0.5) continue;
        vec3 sp = toScreen(SPb[i].xyz, res);
        if (sp.z <= 0.0) continue;
        float d = length(fragCoord - sp.xy);
        col += vec3(0.75, 0.85, 1.0) * exp(-d / (9.0 * px)) * 0.06;
    }

    col = col / (1.0 + col * 0.6);
    if (u_cockpit > 0.5) {
// @lib cockpit_hud begin (generated by tools/lib_sync.py from shaders/_lib/cockpit_hud.glsl -- edit that)
        float pk = min(res.x, res.y) / 2410.0 * COCKPIT_HUD_SCALE;
        vec2 xc = 0.5 * res;
        if (u_plock.w > 0.5) {
            vec3 rl = u_plock.xyz - u_ro;
            float zl = dot(rl, u_fw);
            if (zl > 1e-3) xc = vec2(dot(rl, u_rt), dot(rl, u_up)) / zl * (min(res.x, res.y) / (2.0 * u_fov)) + 0.5 * res;
        }
        float dc = length(fragCoord - xc);
        float ring = exp(-pow((dc - 22.0 * pk) / (1.6 * pk), 2.0)) + exp(-dc * dc / (4.0 * pk * pk));
        col = mix(col, vec3(0.55, 1.0, 0.85), 0.55 * clamp(ring, 0.0, 1.0));
        vec3 sd = normalize(u_star.xyz - u_ro);
        vec2 cc = 0.5 * res - vec2(0.0, 300.0 * pk);
        float hs = 56.0 * pk;
        vec2 q = abs(fragCoord - cc);
        float box = exp(-pow((max(q.x, q.y) - hs) / (1.4 * pk), 2.0)) * step(min(q.x, q.y), hs);
        col = mix(col, vec3(0.55, 1.0, 0.85), 0.45 * box);
        vec2 dp = cc + vec2(dot(sd, u_rt), dot(sd, u_up)) * hs * 0.9;
        float dd = length(fragCoord - dp);
        vec3 dcol = dot(sd, u_fw) >= 0.0 ? vec3(0.35, 1.0, 0.45) : vec3(1.0, 0.25, 0.2);
        col = mix(col, dcol, clamp(exp(-dd * dd / (36.0 * pk * pk)) * 1.4, 0.0, 1.0));
        float spd = length(u_pvel.xyz);
        if (spd > 1e-5) {
            vec3 vd = u_pvel.xyz / spd;
            vec2 vp = cc + vec2(dot(vd, u_rt), dot(vd, u_up)) * hs * 0.9;
            float dv = length(fragCoord - vp);
            float mk = dot(vd, u_fw) >= 0.0 ? exp(-dv * dv / (30.0 * pk * pk)) * 1.4
                                            : exp(-pow((dv - 6.0 * pk) / (1.3 * pk), 2.0));
            col = mix(col, vec3(0.3, 0.85, 1.0), clamp(mk, 0.0, 1.0));
        }
        int fm = int(u_pmode.x + 0.5);
        if (fm > 0) {
            vec2 bq = fragCoord - (cc - vec2(0.0, hs + 16.0 * pk));
            float bar = exp(-pow(max(abs(bq.x) - hs * 0.8, 0.0) / (2.0 * pk), 2.0)) * exp(-pow(bq.y / (3.0 * pk), 2.0));
            vec3 mc = fm == 1 ? vec3(0.35, 1.0, 0.45) : fm == 2 ? vec3(1.0, 0.45, 1.0) : vec3(0.3, 0.85, 1.0);
            float lv = 0.75;
            if (u_pmode.z > 0.5) lv = 0.55 + 0.45 * sin(iTime * 9.0);
            if (u_pmode.y > 0.5) { mc = vec3(1.0, 0.25, 0.2); lv = step(0.0, sin(iTime * 12.0)); }
            col = mix(col, mc, clamp(bar * lv, 0.0, 1.0));
        }
        int kms = int(u_pvel.w + 0.5);
        float dh = 22.0 * pk;
        vec2 o = cc + vec2(hs + 18.0 * pk, -dh);
        int nd = kms >= 1000 ? 4 : kms >= 100 ? 3 : kms >= 10 ? 2 : 1;
        float txt = 0.0;
        for (int i = 0; i < 4; i++) {
            if (i >= nd) break;
            int pw = nd - 1 - i;
            int dig = (kms / (pw == 3 ? 1000 : pw == 2 ? 100 : pw == 1 ? 10 : 1)) % 10;
            vec2 pp = (fragCoord - o - vec2(float(i) * 1.6 * dh, 0.0)) / dh;
            if (pp.x > -0.2 && pp.x < 1.2 && pp.y > -0.2 && pp.y < 2.2) txt = max(txt, seg7(pp, dig));
        }
        col = mix(col, vec3(0.55, 1.0, 0.85), 0.8 * txt);
// @lib cockpit_hud end
    }
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}
