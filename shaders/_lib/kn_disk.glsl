uniform sampler2D u_kntable;
#ifndef DISK_ON
#define DISK_ON      1
#endif
#ifndef DISK_RIN
#define DISK_RIN     0.5726
#endif
#ifndef DISK_ROUT
#define DISK_ROUT    20.0
#endif
#ifndef DISK_ORDERS
#define DISK_ORDERS  4
#endif
#ifndef DISK_ALPHA
#define DISK_ALPHA   1.0
#endif
#ifndef DISK_TPEAK
#define DISK_TPEAK   6500.0
#endif
#ifndef DISK_GAIN
#define DISK_GAIN    3.0
#endif
#ifndef DISK_TONE_K
#define DISK_TONE_K  40.0
#endif
#ifndef DISK_TEX
#define DISK_TEX     0.35
#endif
#ifndef DISK_TIME
#define DISK_TIME    2.0
#endif
#ifndef TAB_RIN
#define TAB_RIN      0.572600
#endif
#ifndef TAB_ROUT
#define TAB_ROUT     20.0
#endif

vec3 kelvinToRgb(float k) {
    k = clamp(k, 1000.0, 40000.0) * 0.01;
    float r = (k <= 66.0) ? 255.0 : 329.698727446 * pow(max(k - 60.0, 1e-3), -0.1332047592);
    float g = (k <= 66.0) ? 99.4708025861 * log(max(k, 1.0)) - 161.1195681661
                          : 288.1221695283 * pow(max(k - 60.0, 1e-3), -0.0755148492);
    float b = (k >= 66.0) ? 255.0 : (k <= 19.0) ? 0.0 : 138.5177312231 * log(max(k - 10.0, 1e-3)) - 305.0447927307;
    return clamp(vec3(r, g, b) / 255.0, 0.0, 1.0);
}
float dHash(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float dNoise(vec3 p) {
    vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(dHash(i), dHash(i + vec3(1, 0, 0)), f.x), mix(dHash(i + vec3(0, 1, 0)), dHash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(dHash(i + vec3(0, 0, 1)), dHash(i + vec3(1, 0, 1)), f.x), mix(dHash(i + vec3(0, 1, 1)), dHash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float diskTex(float r, float ph, float Om, float t) {
    float P = 6.0;
    float acc = 0.0;
    for (int k = 0; k < 2; k++) {
        float tk = mod(t + float(k) * 0.5 * P, P);
        float w = 1.0 - abs(2.0 * tk / P - 1.0);
        float pc = ph - Om * tk;
        vec3 q = vec3(cos(pc) * 3.0, sin(pc) * 3.0, log(r) * 9.0 + float(k) * 17.0);
        float n = 0.6 * dNoise(q) + 0.3 * dNoise(q * 2.1) + 0.1 * dNoise(q * 4.3);
        acc += w * n;
    }
    return acc;
}
vec3 diskEmit(float r, float ph, float lam, float t) {
    float v = (log(r) - log(TAB_RIN)) / (log(TAB_ROUT) - log(TAB_RIN));
    vec4 T = texture(u_kntable, vec2(clamp(v, 0.0, 1.0), 0.5));
    float g = 1.0 / (T.y * (1.0 - T.x * lam));
    float F = max(T.z, 0.0);
    float tex = 1.0 + DISK_TEX * 2.0 * (diskTex(r, ph, T.x, t) - 0.5);
    vec3 c = kelvinToRgb(g * DISK_TPEAK * pow(F, 0.25));
    vec3 e = c * (g * g * g * g) * F * tex * DISK_GAIN;
    float L = max(max(e.r, e.g), max(e.b, 1e-6));
    return e * (log(1.0 + DISK_TONE_K * L) / (log(1.0 + DISK_TONE_K) * L));
}

#ifndef DISK_LOOK
#define DISK_LOOK    2
#endif
#if DISK_LOOK == 4
uniform sampler3D u_diskvol;
float gVolLod = 0.0;
#ifndef VOL_ABS
#define VOL_ABS      0
#endif
#ifndef VOL_RIN
#define VOL_RIN      2.0
#endif
#ifndef VOL_ROUT
#define VOL_ROUT     12.0
#endif
#ifndef VOL_U0
#define VOL_U0       0.16
#endif
#ifndef VOL_U1
#define VOL_U1       0.90
#endif
#ifndef VOL_ZMAX
#define VOL_ZMAX     2.0
#endif
#ifndef VOL_GAIN
#define VOL_GAIN     2.5
#endif
#endif
#ifndef KL_THIN
#define KL_THIN      0.75
#endif
#ifndef KL_HOPPER
#define KL_HOPPER    0.24
#endif
#ifndef KL_DARK
#define KL_DARK      0.5
#endif
#ifndef KL_REDDEN
#define KL_REDDEN    0.3
#endif
#ifndef KL_BB_EXP
#define KL_BB_EXP    0.5
#endif
#ifndef KL_RS_COL
#define KL_RS_COL    0.75
#endif
#ifndef KL_RS_INT
#define KL_RS_INT    3.0
#endif
#ifndef KL_SHIFTMAX
#define KL_SHIFTMAX  1.0
#endif
#ifndef KL_PR_BOOST
#define KL_PR_BOOST  7.0
#endif
#ifndef KL_PR_TEMP
#define KL_PR_TEMP   2.0
#endif
#ifndef KL_PR_O1
#define KL_PR_O1     0.0
#endif
#ifndef KL_TIME
#define KL_TIME      0.6
#endif
#ifndef KL_PEAKT
#define KL_PEAKT     9000.0
#endif
#ifndef KL_DIRY
#define KL_DIRY      0.5
#endif
#ifndef KL_NY
#define KL_NY        12
#endif
#ifndef KL_DETAIL
#define KL_DETAIL    1.5
#endif
#ifndef KV_DIFF
#define KV_DIFF      1
#endif
#ifndef KV_ROT_P
#define KV_ROT_P     12.0
#endif
#ifndef SPLIT_N
#define SPLIT_N      5
#endif
#ifndef SPLIT_SIGMA
#define SPLIT_SIGMA  0.55
#endif
#ifndef SPLIT_GAIN
#define SPLIT_GAIN   0.35
#endif
#ifndef KV_SS_MIN
#define KV_SS_MIN    3
#endif
#ifndef KV_SS
#define KV_SS        2
#endif
#ifndef KL_COS_MIN
#define KL_COS_MIN   0.08
#endif
#ifndef KL_T_SLOPE
#define KL_T_SLOPE   0.6
#endif
#ifndef KL_GAIN
#define KL_GAIN      3.0
#endif
#ifndef KL_OPAQ
#define KL_OPAQ      1.0
#endif
#ifndef KL_DILUTE
#define KL_DILUTE    1.5873
#endif

float klCubic(float x) { return 3.0 * x * x - 2.0 * x * x * x; }
float klPerlin(vec3 P) {
    vec3 i = floor(P), f = fract(P);
    float Sx = klCubic(f.x), Sy = klCubic(f.y), Sz = klCubic(f.z);
    #define KLH(o) (2.0 * fract(sin(dot(i + o, vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0)
    float v000 = KLH(vec3(0, 0, 0)), v100 = KLH(vec3(1, 0, 0)), v010 = KLH(vec3(0, 1, 0)), v110 = KLH(vec3(1, 1, 0));
    float v001 = KLH(vec3(0, 0, 1)), v101 = KLH(vec3(1, 0, 1)), v011 = KLH(vec3(0, 1, 1)), v111 = KLH(vec3(1, 1, 1));
    #undef KLH
    return mix(mix(mix(v000, v100, Sx), mix(v010, v110, Sx), Sy), mix(mix(v001, v101, Sx), mix(v011, v111, Sx), Sy), Sz);
}
float klSoftSat(float x) { return 1.0 - 1.0 / (max(x, 0.0) + 1.0); }
float klDiskNoise(vec3 P, float s0, float s1, float con) {
    float acc = 10.0;
    int i0 = int(floor(s0)), i1 = int(ceil(s1));
    for (int d = 0; d < i1 - i0; d++) {
        float fi = float(i0 + d);
        float w = max(0.0, min(s1, fi + 1.0) - max(s0, fi));
        if (w <= 0.0) continue;
        acc *= 1.0 + 0.1 * klPerlin(pow(3.0, fi) * P) * w;
    }
    return log(1.0 + pow(0.1 * acc, con));
}
float klShape(float x, float A, float B) {
    float k = pow(A + B, A + B) / (pow(A, A) * pow(B, B));
    return k * pow(max(x, 0.0), A) * pow(max(1.0 - x, 0.0), B);
}
vec3 klKelvin(float K) {
    if (K < 400.01) return vec3(0.0);
    float Te = (K - 6500.0) / (6500.0 * K * 2.2);
    vec3 c = vec3(exp(2.05539304e4 * Te), exp(2.63463675e4 * Te), exp(3.30145739e4 * Te));
    float s = 1.0 / max(max(1.5 * c.r, c.g), c.b);
    if (K < 1000.0) s *= (K - 400.0) / 600.0;
    return c * s;
}
float klWrap(float a) { return a - TAU * floor((a + PI) / TAU); }
float klSpiral(float r) {
    float u = sqrt(max(r, 1e-6)), k3 = KN_A * 0.70710678;
    float c = sign(k3) * pow(abs(k3), 0.33333333);
    return (5.6568542 / c) * (0.5 * log(max(1e-9, (r - c * u + c * c) / max(1e-9, (u + c) * (u + c))))
            + 1.7320508 * (atan(2.0 * u - c, 1.7320508 * c) - 1.5707963));
}
vec3 kvCrossSlope(KRay R, float r) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float Del = r * r - 2.0 * M * r + a * a + Q * Q;
    float P = r * r + a * a - a * R.lam;
    float Rr = max(P * P - Del * (R.eta + (R.lam - a) * (R.lam - a)), 0.0);
    float rate = a * (2.0 * M * r - Q * Q - a * R.lam) / Del + R.lam;
    float dz = max(r * sqrt(max(R.eta, 0.0)), 1e-6);
    float cosA = dz / max(sqrt(Rr + dz * dz + r * r * rate * rate), 1e-6);
    return vec3(cosA, sqrt(Rr) / dz, rate / dz);
}
vec4 diskEmitKNs(float r, float ph, float lam, float shell, float t, vec3 slope, float jit) {
    float cosA = slope.x;
    float v = (log(r) - log(TAB_RIN)) / (log(TAB_ROUT) - log(TAB_RIN));
    vec4 T = texture(u_kntable, vec2(clamp(v, 0.0, 1.0), 0.5));
    float g = 1.0 / (T.y * (1.0 - T.x * lam));
    float F = max(T.z, 0.0);
    float Rin = DISK_RIN, Rout = DISK_ROUT;
    float et = t;
    float gthin = KL_THIN + max(0.0, (r - 3.0) * KL_HOPPER);
    float nl = max(0.0, 2.0 - 0.6 * gthin);
    float x = (r - Rin) / max(1e-6, Rout - Rin);
    float ap = max(1.0, (Rout - Rin) / 10.0);
    float er = (ap == 1.0) ? x : (-1.0 + sqrt(max(0.0, 1.0 + 4.0 * ap * ap * x - 4.0 * x * ap))) / (2.0 * ap - 2.0);
    float dens = klShape(er, 0.9, 1.5);
    float posTh = klWrap(-klSpiral(r) - ph);
    float posLog = klWrap(-2.0 * log(max(r, 1e-6)) - ph);
    float lm = 0.91 * log(1.0 + (0.06 / 0.91 * max(0.0, min(1000.0, r) - 10.0)));
    float cm = 80.0 * log(1.0 + (0.1 * 0.06 * max(0.0, r - 10.0)));
    float rk = 0.02 * pow(Rout, 0.7);
    float tk = 0.4 + 0.6 * clamp(gthin - 0.5, 0.0, 2.5) / 2.5;
    float PT = max(1e-6, gthin * dens * (tk + (1.0 - tk) * klSoftSat(klDiskNoise(vec3(1.5 * posLog, r + 0.25 / 3.0 * et, 0.0), -0.7 + nl, 1.3 + nl, 80.0))));
    float tex = 0.0, texA = 0.0;
    for (int k = 0; k < KL_NY; k++) {
        float zf = -1.0 + (2.0 * float(k) + 2.0 * jit) / float(KL_NY);
        float yf = abs(zf);
        float y = zf * PT;
        float slantK = cosA / max(cosA, KL_COS_MIN);
        float rs_ = max(r + y * slope.y * slantK, 0.3);
        float phs = ph + y * slope.z * slantK;
        float posLogS = klWrap(-2.0 * log(rs_) - phs);
        float n = 0.0;
        for (int kc = 0; kc <= KV_DIFF; kc++) {
            float tk = (KV_DIFF == 1) ? mod(et + float(kc) * 0.5 * KV_ROT_P, KV_ROT_P) : 0.0;
            float wk = (KV_DIFF == 1) ? 1.0 - abs(2.0 * tk / KV_ROT_P - 1.0) : 1.0;
#if DISK_LOOK == 4
            float phiRot = phs - T.x * tk;
            float vu = (VOL_ABS == 1) ? clamp((rs_ - VOL_RIN) / (VOL_ROUT - VOL_RIN), 0.0, 1.0)
                                      : mix(VOL_U0, VOL_U1, clamp((rs_ - Rin) / max(Rout - Rin, 1e-6), 0.0, 1.0));
            vec3 vuv = vec3(vu, fract(-phiRot / TAU), clamp(0.5 + 0.5 * (y / max(gthin, 1e-3)) / VOL_ZMAX, 0.0, 1.0));
            float nk = textureLod(u_diskvol, vuv, gVolLod).r * VOL_GAIN;
#else
            float posThS = klWrap(-klSpiral(rs_) - (phs - T.x * tk));
            float nk = klDiskNoise(vec3(0.1 * (rs_ + 0.25 / 3.0 * et), 0.1 * y, rk * posThS), nl + 2.0 - lm, nl + 4.0 - lm + KL_DETAIL, 80.0 - cm);
            if (posThS + PI < 0.1 * PI) {
                float w = (posThS + PI) / (0.1 * PI);
                nk = w * nk + (1.0 - w) * klDiskNoise(vec3(0.1 * (rs_ + 0.25 / 3.0 * et), 0.1 * y, rk * (posThS + TAU)), nl + 2.0 - lm, nl + 4.0 - lm + KL_DETAIL, 80.0 - cm);
            }
#endif
            n += wk * nk;
        }
#if DISK_LOOK != 4
        if (rs_ > max(0.15379 * Rout, 0.15379 * 64.0)) {
            float tr = rs_ * 4.65114e-6 - 0.1 / 3.0 * et;
            float sp = klDiskNoise(vec3(0.1 * (tr - 0.08 * Rout * posLogS), 0.1 * y, rk * posLogS), nl + 2.0 - lm, nl + 3.0 - lm, 80.0 - cm);
            if (posLogS + PI < 0.1 * PI) {
                float w = (posLogS + PI) / (0.1 * PI);
                sp = w * sp + (1.0 - w) * klDiskNoise(vec3(0.1 * (tr - 0.08 * Rout * (posLogS + TAU)), 0.1 * y, rk * (posLogS + TAU)), nl + 2.0 - lm, nl + 3.0 - lm, 80.0 - cm);
            }
            n *= mix(1.0, clamp(0.7 * sp * 1.5 - 0.5, 0.0, 3.0), 0.5 + 0.5 * max(-1.0, 1.0 - exp(-1.5 * 0.1 * (100.0 * rs_ / max(Rout, 64.0) - 20.0))));
        }
#endif
        float dy = 0.7 * (1.0 - yf);
        tex  += n * dy * (0.2 + 2.0 * sqrt(yf * yf + 0.001));
        texA += n * dy * dy;
    }
    float dcol = 2.0 * PT / float(KL_NY) / max(cosA, KL_COS_MIN);
    tex *= dcol; texA *= dcol;
    float Temit = KL_PEAKT * pow(F, 0.25 * KL_T_SLOPE);
    float Tvis = Temit * pow(g, KL_RS_COL) * (1.0 + KL_PR_TEMP * shell);
    float bright = (0.05 * min(Rout / 1000.0, 1000.0 / Rout) + 0.55 / exp(5.0 * er) * mix(0.2 + 0.8 * KL_DIRY, 1.0, clamp(gthin - 0.8, 0.2, 1.0)))
                 * pow(Temit / KL_PEAKT, KL_BB_EXP);
    float ib = 1.0 - clamp(6.0 * (r - Rin) / (Rout - Rin), 0.0, 1.0); ib *= ib;
    float fade = clamp(1.3 * (Rout - r) / (Rout - Rin), 0.0, 1.0);
    vec3 e = vec3(tex) * dens * 1.4 * (1.0 + KL_PR_BOOST * shell)
           * bright * klKelvin(Tvis) * min(pow(g, KL_RS_INT), KL_SHIFTMAX) * fade * KL_DILUTE * (1.0 + 3.0 * ib) * KL_GAIN;
    float a = clamp(texA * dens * dens / 0.3 * 0.125 * KL_DARK * (1.0 + 4.0 * ib) * KL_OPAQ, 0.0, 1.0);
    return vec4(e, a);
}
vec4 diskEmitKN(float r, float ph, float lam, int order, float t, vec3 slope, float jit) {
    return diskEmitKNs(r, ph, lam, order >= 2 ? 1.0 : (order == 1 ? KL_PR_O1 : 0.0), t, slope, jit);
}
#ifndef KL_PR_RAMP
#define KL_PR_RAMP 0.25
#endif
float diskShellPhase(float f) {
    return mix(KL_PR_O1 * smoothstep(1.0 - KL_PR_RAMP, 1.0 + KL_PR_RAMP, f), 1.0, smoothstep(2.0 - KL_PR_RAMP, 2.0 + KL_PR_RAMP, f));
}
