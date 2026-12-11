#define KN_M   0.5
#define KN_A   (0.997 * 0.5)
#define KN_Q   (0.07 * 0.5)
#define PI     3.14159265358979
#define TAU    6.28318530717959

float katan2(float y, float x) {
    float t = atan(y, x);
    float c = cos(t), s = sin(t);
    return t + (y * c - x * s) / (x * c + y * s);
}
float katan(float y, float x) { return katan2(y, x); }
float katan(float x) { return katan2(x, 1.0); }
float kasin(float x) { return katan2(x, sqrt(max(1.0 - x * x, 0.0))); }
float kacos(float x) { return katan2(sqrt(max(1.0 - x * x, 0.0)), x); }

float RF(float x, float y, float z) {
    for (int i = 0; i < 5; i++) {
        float sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        float l = sx * sy + sx * sz + sy * sz;
        x = 0.25 * (x + l); y = 0.25 * (y + l); z = 0.25 * (z + l);
    }
    float A = (x + y + z) / 3.0;
    float X = 1.0 - x / A, Y = 1.0 - y / A, Z = -(X + Y);
    float E2 = X * Y - Z * Z, E3 = X * Y * Z;
    return (1.0 - E2 / 10.0 + E3 / 14.0 + E2 * E2 / 24.0 - 3.0 * E2 * E3 / 44.0) / sqrt(A);
}
float RCpos(float x, float y) {
    float d = x - y;
    if (d >= 0.0) {
        float s2 = d / x;
        if (s2 < 0.05) return (1.0 + s2 * (1.0/3.0 + s2 * (0.2 + s2 * (1.0/7.0 + s2 * (1.0/9.0 + s2 / 11.0))))) / sqrt(x);
        float s = sqrt(s2);
        return 0.5 * log((1.0 + s) / (1.0 - s)) / (s * sqrt(x));
    }
    float w2 = -d / x;
    if (w2 < 0.05) return (1.0 - w2 * (1.0/3.0 - w2 * (0.2 - w2 * (1.0/7.0 - w2 * (1.0/9.0 - w2 / 11.0))))) / sqrt(x);
    return katan2(sqrt(-d), sqrt(x)) / sqrt(-d);
}
float RC(float x, float y) {
    if (y > 0.0) return RCpos(x, y);
    return sqrt(x / (x - y)) * RCpos(x - y, -y);
}
float RJpos(float x, float y, float z, float p) {
    float sum = 0.0, fac = 1.0;
    for (int i = 0; i < 5; i++) {
        float sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        float l = sx * (sy + sz) + sy * sz;
        float al = p * (sx + sy + sz) + sx * sy * sz; al *= al;
        float be = p * (p + l) * (p + l);
        sum += fac * RCpos(al, be);
        fac *= 0.25;
        x = 0.25 * (x + l); y = 0.25 * (y + l); z = 0.25 * (z + l); p = 0.25 * (p + l);
    }
    float ave = 0.2 * (x + y + z + p + p);
    float dx = (ave - x) / ave, dy = (ave - y) / ave, dz = (ave - z) / ave, dp = (ave - p) / ave;
    float ea = dx * (dy + dz) + dy * dz, eb = dx * dy * dz, ec = dp * dp;
    float ed = ea - 3.0 * ec, ee = eb + 2.0 * dp * (ea - ec);
    const float C1 = 3.0 / 14.0, C2 = 1.0 / 3.0, C3 = 3.0 / 22.0, C4 = 3.0 / 26.0;
    const float C5 = 0.75 * C3, C6 = 1.5 * C4, C7 = 0.5 * C2, C8 = C3 + C3;
    return 3.0 * sum + fac * (1.0 + ed * (-C1 + C5 * ed - C6 * ee) + eb * (C7 + dp * (-C8 + dp * C4))
                              + dp * ea * (C2 - dp * C3) - C2 * dp * ec) / (ave * sqrt(ave));
}
float RJ(float x, float y, float z, float p) {
    if (p > 0.0) return RJpos(x, y, z, p);
    float xt = min(x, min(y, z)), zt = max(x, max(y, z)), yt = x + y + z - xt - zt;
    float a = 1.0 / (yt - p), b = a * (zt - yt) * (yt - xt), pt = yt + b;
    float rho = xt * zt / yt, tau = p * pt / yt;
    return a * (b * RJpos(xt, yt, zt, pt) + 3.0 * (RC(rho, tau) - RF(xt, yt, zt)));
}

float ellK(float m) { return RF(0.0, 1.0 - m, 1.0); }
float ellF(float phi, float m) {
    float j = floor(phi / PI + 0.5), p = phi - j * PI;
    float s = sin(p), c = cos(p);
    float inc = s * RF(c * c, 1.0 - m * s * s, 1.0);
    return inc + 2.0 * j * ellK(m);
}
float ellPi(float n, float phi, float m) {
    float j = floor(phi / PI + 0.5), p = phi - j * PI;
    float s = sin(p), c = cos(p), d2 = 1.0 - m * s * s;
    float inc = s * RF(c * c, d2, 1.0) + n / 3.0 * s * s * s * RJ(c * c, d2, 1.0, 1.0 - n * s * s);
    float comp = (j != 0.0) ? RF(0.0, 1.0 - m, 1.0) + n / 3.0 * RJ(0.0, 1.0 - m, 1.0, 1.0 - n) : 0.0;
    return inc + 2.0 * j * comp;
}

float ellPiMF_n(float n, float phi, float m) {
    float j = floor(phi / PI + 0.5), p = phi - j * PI;
    float s = sin(p), c = cos(p), d2 = 1.0 - m * s * s;
    float inc = s * s * s / 3.0 * RJ(c * c, d2, 1.0, 1.0 - n * s * s);
    float comp = (j != 0.0) ? RJ(0.0, 1.0 - m, 1.0, 1.0 - n) / 3.0 : 0.0;
    return inc + 2.0 * j * comp;
}

vec4 jacobi01(float u, float m) {
    float K = ellK(m);
    float nper = floor(u / (2.0 * K) + 0.5);
    float ur = u - 2.0 * nper * K;
    float a0 = 1.0, b = sqrt(max(1.0 - m, 0.0));
    float a1 = 0.5 * (a0 + b), c1 = 0.5 * (a0 - b); b = sqrt(a0 * b);
    float a2 = 0.5 * (a1 + b), c2 = 0.5 * (a1 - b); b = sqrt(a1 * b);
    float a3 = 0.5 * (a2 + b), c3 = 0.5 * (a2 - b); b = sqrt(a2 * b);
    float a4 = 0.5 * (a3 + b), c4 = 0.5 * (a3 - b); b = sqrt(a3 * b);
    float a5 = 0.5 * (a4 + b), c5 = 0.5 * (a4 - b); b = sqrt(a4 * b);
    float a6 = 0.5 * (a5 + b), c6 = 0.5 * (a5 - b);
    float ph = 64.0 * a6 * ur;
    ph = 0.5 * (ph + kasin(clamp(c6 / a6 * sin(ph), -1.0, 1.0)));
    ph = 0.5 * (ph + kasin(clamp(c5 / a5 * sin(ph), -1.0, 1.0)));
    ph = 0.5 * (ph + kasin(clamp(c4 / a4 * sin(ph), -1.0, 1.0)));
    ph = 0.5 * (ph + kasin(clamp(c3 / a3 * sin(ph), -1.0, 1.0)));
    ph = 0.5 * (ph + kasin(clamp(c2 / a2 * sin(ph), -1.0, 1.0)));
    float ph1 = ph;
    ph = 0.5 * (ph + kasin(clamp(c1 / a1 * sin(ph), -1.0, 1.0)));
    float sn = sin(ph), cn = cos(ph);
    float dn = cn / cos(ph1 - ph);
    if (mod(nper, 2.0) != 0.0) { sn = -sn; cn = -cn; }
    return vec4(sn, cn, dn, ph + nper * PI);
}
vec4 jacobi(float u, float m) {
    if (m >= 0.0) return jacobi01(u, m);
    float sq = sqrt(1.0 - m), mu = -m / (1.0 - m);
    vec4 J = jacobi01(u * sq, mu);
    float base = katan(J.x, sq * J.y);
    float am = base + TAU * floor((J.w - base) / TAU + 0.5);
    float sn = sin(am), cn = cos(am);
    return vec4(sn, cn, sqrt(1.0 - m * sn * sn), am);
}

vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 csqrt(vec2 z) {
    float r = length(z);
    float re = sqrt(max(0.5 * (r + z.x), 0.0)), im = sqrt(max(0.5 * (r - z.x), 0.0));
    return vec2(re, z.y < 0.0 ? -im : im);
}
vec2 ccbrt(vec2 z) {
    float r = pow(length(z), 1.0 / 3.0), t = katan(z.y, z.x) / 3.0;
    return r * vec2(cos(t), sin(t));
}

struct KRay {
    float lam, eta, nur, nuth;
    float rs, cths, phs;
    int   rcase;
    bool  escapes;
    float send;
    float r1, r2, r3, r4, im3, im2;
    float rk, rc, rX0;
    float rA, rB, g0;
    float up, um, thw, thX0, thm; bool vort; float h;
};

float knHorizon() { return KN_M + sqrt(KN_M * KN_M - KN_A * KN_A - KN_Q * KN_Q); }

void knZamo(float r, float th, vec3 n, out float lam, out float eta) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float s = sin(th), c = cos(th);
    float Sig = r * r + a * a * c * c;
    float Del = r * r - 2.0 * M * r + a * a + Q * Q;
    float A = (r * r + a * a) * (r * r + a * a) - a * a * Del * s * s;
    float alpha = sqrt(Sig * Del / A), omega = a * (2.0 * M * r - Q * Q) / A, varpi = sqrt(A / Sig) * s;
    float pt = 1.0 / alpha, pp = omega / alpha + n.z / varpi, pth = n.y / sqrt(Sig);
    float gtt = -(1.0 - (2.0 * M * r - Q * Q) / Sig);
    float gtp = -a * (2.0 * M * r - Q * Q) * s * s / Sig;
    float gpp = A * s * s / Sig;
    float E = -(gtt * pt + gtp * pp), L = gtp * pt + gpp * pp, pth_ = Sig * pth;
    float Qc = pth_ * pth_ + c * c * (L * L / (s * s) - a * a * E * E);
    lam = L / E; eta = Qc / (E * E);
}

KRay knSetup(float r, float th, float ph, vec3 n) {
    KRay R;
    float a = KN_A, Q = KN_Q, M = KN_M;
    knZamo(r, th, n, R.lam, R.eta);
    R.nur = n.x >= 0.0 ? 1.0 : -1.0; R.nuth = n.y >= 0.0 ? 1.0 : -1.0;
    R.rs = r; R.cths = cos(th); R.phs = ph;
    float lam = R.lam, eta = R.eta;
    float rp = knHorizon(), rstop = rp * (1.0 + 1e-4);
    float zeta = eta + (lam - a) * (lam - a);
    float A = a * a - eta - lam * lam, B = 2.0 * M * zeta, C = -a * a * eta - Q * Q * zeta;
    float P = -A * A / 12.0 - C;
    float Qd = -A * A * A / 108.0 + A * C / 3.0 - B * B / 8.0;
    float disc = Qd * Qd / 4.0 + P * P * P / 27.0;
    float xi0;
    if (disc >= 0.0) {
        float sq = sqrt(disc);
        xi0 = (sign(-Qd / 2.0 + sq) * pow(abs(-Qd / 2.0 + sq), 1.0 / 3.0)
             + sign(-Qd / 2.0 - sq) * pow(abs(-Qd / 2.0 - sq), 1.0 / 3.0)) - A / 3.0;
    } else {
        vec2 w = ccbrt(vec2(-Qd / 2.0, sqrt(-disc)));
        xi0 = 2.0 * w.x - A / 3.0;
    }
    for (int i = 0; i < 2; i++) {
        float g = ((xi0 + A) * xi0 + (A * A / 4.0 - C)) * xi0 - B * B / 8.0;
        float dg = (3.0 * xi0 + 2.0 * A) * xi0 + (A * A / 4.0 - C);
        xi0 -= g / dg;
    }
    float z = sqrt(max(xi0 * 0.5, 0.0));
    vec2 s1 = csqrt(vec2(-A / 2.0 - z * z + B / (4.0 * z), 0.0));
    vec2 s2 = csqrt(vec2(-A / 2.0 - z * z - B / (4.0 * z), 0.0));
    bool r4real = s2.y == 0.0, r2real = s1.y == 0.0;
    R.r1 = -z - s1.x; R.r2 = -z + s1.x; R.im2 = s1.y;
    R.r3 = z - s2.x;  R.r4 = z + s2.x;  R.im3 = s2.y;
    for (int i = 0; i < 2; i++) {
        if (r2real) { R.r1 -= (((R.r1 * R.r1 + A) * R.r1 + B) * R.r1 + C) / ((4.0 * R.r1 * R.r1 + 2.0 * A) * R.r1 + B);
                      R.r2 -= (((R.r2 * R.r2 + A) * R.r2 + B) * R.r2 + C) / ((4.0 * R.r2 * R.r2 + 2.0 * A) * R.r2 + B); }
        if (r4real) { R.r3 -= (((R.r3 * R.r3 + A) * R.r3 + B) * R.r3 + C) / ((4.0 * R.r3 * R.r3 + 2.0 * A) * R.r3 + B);
                      R.r4 -= (((R.r4 * R.r4 + A) * R.r4 + B) * R.r4 + C) / ((4.0 * R.r4 * R.r4 + 2.0 * A) * R.r4 + B); }
    }
    R.rcase = r4real ? 2 : (r2real ? 3 : 4);
    if (r4real && R.r3 > rp && r < R.r3) R.rcase = 1;
    if (R.rcase == 2) {
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1, r32 = R.r3 - R.r2, r42 = R.r4 - R.r2;
        R.rk = r32 * r41 / (r31 * r42);
        R.rc = 0.5 * sqrt(r31 * r42);
        float x2s = sqrt(max((r - R.r4) * r31 / ((r - R.r3) * r41), 0.0));
        float Fs = ellF(kasin(min(x2s, 1.0)), R.rk);
        R.rX0 = R.nur * Fs;
        float Finf = ellF(kasin(sqrt(r31 / r41)), R.rk);
        bool inside = R.r4 < rstop;
        float x2h = sqrt(max((max(rstop, R.r4) - R.r4) * r31 / ((max(rstop, R.r4) - R.r3) * r41), 0.0));
        float Fh = inside ? ellF(kasin(min(x2h, 1.0)), R.rk) : 0.0;
        bool cap = inside && R.nur > 0.0;
        R.send = cap ? (R.rX0 - Fh) / R.rc : (R.rX0 + Finf) / R.rc;
        R.escapes = !cap;
    } else if (R.rcase == 3) {
        float b1 = R.r4, a1 = abs(R.im3);
        R.rA = sqrt(a1 * a1 + (b1 - R.r2) * (b1 - R.r2));
        R.rB = sqrt(a1 * a1 + (b1 - R.r1) * (b1 - R.r1));
        float r21 = R.r2 - R.r1;
        R.rk = ((R.rA + R.rB) * (R.rA + R.rB) - r21 * r21) / (4.0 * R.rA * R.rB);
        R.rc = sqrt(R.rA * R.rB);
        float x3s = (R.rA * (r - R.r1) - R.rB * (r - R.r2)) / (R.rA * (r - R.r1) + R.rB * (r - R.r2));
        float x3h = (R.rA * (rstop - R.r1) - R.rB * (rstop - R.r2)) / (R.rA * (rstop - R.r1) + R.rB * (rstop - R.r2));
        float Fs = ellF(kacos(clamp(x3s, -1.0, 1.0)), R.rk);
        float Fh = ellF(kacos(clamp(x3h, -1.0, 1.0)), R.rk);
        float Finf = ellF(kacos(clamp((R.rA - R.rB) / (R.rA + R.rB), -1.0, 1.0)), R.rk);
        R.rX0 = R.nur * Fs;
        bool cap = R.nur > 0.0;
        R.send = cap ? (Fs - Fh) / R.rc : (Finf - Fs) / R.rc;
        R.escapes = !cap;
    } else if (R.rcase == 4) {
        float b1 = R.r4, a1 = abs(R.im3), b2 = R.r2, a2 = abs(R.im2);
        float Cc = sqrt((a1 - a2) * (a1 - a2) + (b1 - b2) * (b1 - b2));
        float Dd = sqrt((a1 + a2) * (a1 + a2) + (b1 - b2) * (b1 - b2));
        R.rk = 4.0 * Cc * Dd / ((Cc + Dd) * (Cc + Dd));
        R.g0 = sqrt(max((4.0 * a2 * a2 - (Cc - Dd) * (Cc - Dd)) / ((Cc + Dd) * (Cc + Dd) - 4.0 * a2 * a2), 0.0));
        R.rc = 0.5 * (Cc + Dd);
        float Fs = ellF(katan((r - b2) / a2) + katan(R.g0), R.rk);
        float Fh = ellF(katan((rstop - b2) / a2) + katan(R.g0), R.rk);
        float Finf = ellF(0.5 * PI + katan(R.g0), R.rk);
        R.rX0 = Fs;
        bool cap = R.nur > 0.0;
        R.send = cap ? (Fs - Fh) / R.rc : (Finf - Fs) / R.rc;
        R.escapes = !cap;
    } else {
        R.send = 0.0; R.escapes = false;
    }
    float dth = 0.5 * (1.0 - (eta + lam * lam) / (a * a));
    float root = sqrt(dth * dth + eta / (a * a));
    if (dth < 0.0) { R.um = dth - root; R.up = -eta / (a * a) / R.um; }
    else           { R.up = dth + root; R.um = (R.up != 0.0) ? -eta / (a * a) / R.up : dth - root; }
    R.vort = eta < 0.0; R.h = R.cths >= 0.0 ? 1.0 : -1.0;
    if (!R.vort) {
        R.thw = sqrt(-R.um * a * a); R.thm = R.up / R.um;
        float Gs = -ellF(kasin(clamp(R.cths / sqrt(R.up), -1.0, 1.0)), R.thm) / R.thw;
        R.thX0 = R.thw * R.nuth * Gs;
    } else {
        R.thw = sqrt(R.um * a * a); R.thm = 1.0 - R.up / R.um;
        float ups = kasin(sqrt(clamp((R.cths * R.cths - R.um) / (R.up - R.um), 0.0, 1.0)));
        float Gs = -R.h * ellF(ups, R.thm) / R.thw;
        R.thX0 = R.thw * R.nuth * Gs;
    }
    return R;
}

float knR(KRay R, float tau) {
    if (R.rcase == 2) {
        float X = R.rX0 + R.rc * tau;
        float sn = jacobi(X, R.rk).x, s2 = sn * sn;
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1;
        return (R.r4 * r31 - R.r3 * r41 * s2) / (r31 - r41 * s2);
    } else if (R.rcase == 3) {
        float X = R.rX0 + R.rc * tau;
        float cn = jacobi(X, R.rk).y;
        return ((R.rB * R.r2 - R.rA * R.r1) + (R.rB * R.r2 + R.rA * R.r1) * cn) / ((R.rB - R.rA) + (R.rB + R.rA) * cn);
    } else {
        float X = R.rX0 + R.rc * R.nur * tau;
        vec4 J = jacobi(X, R.rk);
        float sc = J.x / J.y;
        return -abs(R.im2) * (R.g0 - sc) / (1.0 + R.g0 * sc) - R.r4;
    }
}
float knCosTh(KRay R, float tau) {
    vec4 J = jacobi(R.thX0 + R.thw * tau, R.thm);
    return R.vort ? R.h * sqrt(abs(R.um)) * J.z : -R.nuth * sqrt(abs(R.up)) * J.x;
}

float knR1(float al, float phi, float j) {
    float a2 = al * al, p1 = sqrt((a2 - 1.0) / (j + (1.0 - j) * a2));
    float s = sin(phi), dn = sqrt(1.0 - j * s * s);
    float f1 = 0.5 * p1 * log(abs((p1 * dn + s) / (p1 * dn - s)));
    return (ellPi(a2 / (a2 - 1.0), phi, j) - al * f1) / (1.0 - a2);
}
float knS1(float al, float phi, float j) {
    float a2 = al * al, p2 = sqrt((1.0 + a2) / (1.0 - j + a2));
    float dn = sqrt(1.0 - j * sin(phi) * sin(phi));
    float f2 = 0.5 * p2 * log(abs((1.0 - p2) / (1.0 + p2) * (1.0 + p2 * dn) / (1.0 - p2 * dn)));
    return (ellF(phi, j) + a2 * ellPi(1.0 + a2, phi, j) - al * f2) / (1.0 + a2);
}

vec4 gKnDbg = vec4(0.0);
float knLamPiPolar(KRay R, float phi) {
    float m = R.thm, sa = KN_A * sqrt(-R.um);
    float j = floor(phi / PI + 0.5), p = phi - j * PI;
    float D = sqrt(1.0 - m * sin(p) * sin(p));
    float psi = katan2(R.lam * sin(p), sa * D * cos(p));
    return R.lam * (ellF(phi, m) - ellPi(1.0 / R.um, phi, m)) + sa * (psi + j * PI * sign(R.lam));
}
float knDPhi(KRay R, float tau) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float rp = knHorizon(), rm = KN_M - sqrt(KN_M * KN_M - a * a - Q * Q);
    float Ap = a * (2.0 * M * rp - Q * Q - a * R.lam) / (rp - rm);
    float Am = -a * (2.0 * M * rm - Q * Q - a * R.lam) / (rp - rm);
    float X = R.thX0 + R.thw * tau;
    float LG;
    if (R.vort) {
        float n = (R.up - R.um) / (1.0 - R.um);
        LG = R.lam * (ellPi(n, jacobi(X, R.thm).w, R.thm) - ellPi(n, jacobi(R.thX0, R.thm).w, R.thm)) / (R.thw * (1.0 - R.um));
    } else {
        LG = (knLamPiPolar(R, jacobi(X, R.thm).w) - knLamPiPolar(R, jacobi(R.thX0, R.thm).w)) / R.thw;
    }
    float I[2];
    float rr[2]; rr[0] = rp; rr[1] = rm;
    if (R.rcase == 2) {
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1, r42 = R.r4 - R.r2, r43 = R.r4 - R.r3;
        float ph = jacobi(R.rX0 + R.rc * tau, R.rk).w, ph0 = jacobi(R.rX0, R.rk).w;
        for (int i = 0; i < 2; i++) {
            float r3_ = rr[i] - R.r3, r4_ = rr[i] - R.r4;
            float nn = r3_ * r41 / (r4_ * r31);
            float Q = ellPiMF_n(nn, ph, R.rk) - ellPiMF_n(nn, ph0, R.rk);
            I[i] = -tau / r4_ - 2.0 / sqrt(r31 * r42) * r43 * r41 / (r4_ * r4_ * r31) * Q;
        }
    } else if (R.rcase == 3) {
        float ph = jacobi(R.rX0 + R.rc * tau, R.rk).w, ph0 = jacobi(R.rX0, R.rk).w;
        float r21 = R.r2 - R.r1;
        for (int i = 0; i < 2; i++) {
            float ra = rr[i] - R.r2, rb = rr[i] - R.r1;
            if (abs(R.rB * ra - R.rA * rb) < 1e-3 * (R.rB * ra + R.rA * rb)) ra *= 1.0 + 2e-3;
            float al = (R.rB * ra + R.rA * rb) / (R.rB * ra - R.rA * rb);
            float Pt = 2.0 * r21 * R.rc / (R.rB * ra - R.rA * rb) * (knR1(al, ph, R.rk) - knR1(al, ph0, R.rk));
            I[i] = -((R.rB + R.rA) * tau + Pt) / (R.rB * ra + R.rA * rb);
        }
    } else {
        float a2_ = abs(R.im2), b1_ = R.r4, g0 = R.g0;
        float ph = jacobi(R.rX0 + R.rc * R.nur * tau, R.rk).w, ph0 = jacobi(R.rX0, R.rk).w;
        for (int i = 0; i < 2; i++) {
            float x4 = (rr[i] + b1_) / a2_;
            float gpm = (g0 * x4 - 1.0) / (g0 + x4);
            float dS = knS1(gpm, ph, R.rk) - knS1(gpm, ph0, R.rk);
            I[i] = g0 / (a2_ * (1.0 - g0 * x4)) * tau + R.nur * (1.0 + g0 * g0) * dS / (a2_ * (g0 + x4) * (g0 * x4 - 1.0) * R.rc);
        }
    }
    gKnDbg = vec4(LG, I[0], I[1], float(R.rcase) + (R.vort ? 10.0 : 0.0));
    return Ap * I[0] + Am * I[1] + LG;
}

float knCrossTau(KRay R, int i) {
    if (R.vort || R.rcase == 1) return 1.0;
    float K2 = 2.0 * ellK(R.thm);
    float jf = floor(R.thX0 / K2);
    if (jf * K2 >= R.thX0) jf -= 1.0;
    float tau = ((jf - float(i)) * K2 - R.thX0) / R.thw;
    return (-tau < R.send) ? tau : 1.0;
}
