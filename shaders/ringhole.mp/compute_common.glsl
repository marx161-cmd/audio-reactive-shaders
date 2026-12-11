#define KN_M   0.5
#define KN_A   (0.997 * 0.5)
#define KN_Q   (0.07 * 0.5)
#define KN_RP  0.5165151

float ksR(vec3 X) {
    float a2 = KN_A * KN_A;
    float b = dot(X, X) - a2;
    float det = sqrt(b * b + 4.0 * a2 * X.z * X.z);
    float r2 = (b >= 0.0) ? 0.5 * (b + det) : (2.0 * a2 * X.z * X.z) / max(det - b, 1e-20);
    return sqrt(max(r2, 1e-12));
}
struct KSG { float r, f; vec3 l, gr, gf, glx, gly, glz; };
KSG ksGeom(vec3 X, bool grads) {
    KSG g;
    float a = KN_A, a2 = a * a, M = KN_M, Q2 = KN_Q * KN_Q;
    float r = ksR(X), r2 = r * r;
    float A = 1.0 / (r2 + a2);
    float nx = r * X.x + a * X.y, ny = r * X.y - a * X.x;
    g.r = r;
    g.l = vec3(nx * A, ny * A, X.z / r);
    float N = 2.0 * M * r2 * r - Q2 * r2;
    float D = r2 * r2 + a2 * X.z * X.z, iD = 1.0 / D;
    g.f = N * iD;
    g.gr = vec3(0.0); g.gf = vec3(0.0); g.glx = vec3(0.0); g.gly = vec3(0.0); g.glz = vec3(0.0);
    if (!grads) return g;
    g.gr = vec3(X.x * r2, X.y * r2, X.z * (r2 + a2)) * (r * iD);
    float z2 = X.z * X.z;
    float dfdr = r * (-2.0 * M * r2 * r2 * r + 2.0 * Q2 * r2 * r2 + 6.0 * M * a2 * r * z2 - 2.0 * Q2 * a2 * z2) * iD * iD;
    float dfdz = -N * 2.0 * a2 * X.z * iD * iD;
    g.gf = dfdr * g.gr; g.gf.z += dfdz;
    vec3 dA = -2.0 * r * A * A * g.gr;
    g.glx = A * (X.x * g.gr + vec3(r, a, 0.0)) + nx * dA;
    g.gly = A * (X.y * g.gr + vec3(-a, r, 0.0)) + ny * dA;
    g.glz = vec3(0.0, 0.0, 1.0) / r - (X.z / r2) * g.gr;
    return g;
}
vec4 ksMomentum(vec3 X, vec3 v) {
    KSG g = ksGeom(X, false);
    float lv = 1.0 + dot(g.l, v);
    float n2 = 1.0 - dot(v, v) - g.f * lv * lv;
    float ut = inversesqrt(max(n2, 1e-4));
    return vec4(ut * (v + g.f * lv * g.l), ut * (-1.0 + g.f * lv));
}
void ksDeriv(vec3 X, vec4 p, out vec3 dX, out vec3 dp) {
    KSG g = ksGeom(X, true);
    float lp = -p.w + dot(g.l, p.xyz);
    vec3 dXl = p.xyz - g.f * lp * g.l;
    float dtl = -p.w + g.f * lp;
    vec3 pdl = p.x * g.glx + p.y * g.gly + p.z * g.glz;
    vec3 dpl = 0.5 * (lp * lp * g.gf + 2.0 * g.f * lp * pdl);
    float idt = 1.0 / max(dtl, 1e-6);
    dX = dXl * idt; dp = dpl * idt;
}
vec3 ksVelocity(vec3 X, vec4 p) {
    KSG g = ksGeom(X, false);
    float lp = -p.w + dot(g.l, p.xyz);
    return (p.xyz - g.f * lp * g.l) / max(-p.w + g.f * lp, 1e-6);
}
void ksStep(inout vec3 X, inout vec3 v, float dt) {
    vec4 p = ksMomentum(X, v);
    vec3 k1x, k1p, k2x, k2p, k3x, k3p, k4x, k4p;
    ksDeriv(X, p, k1x, k1p);
    ksDeriv(X + 0.5 * dt * k1x, vec4(p.xyz + 0.5 * dt * k1p, p.w), k2x, k2p);
    ksDeriv(X + 0.5 * dt * k2x, vec4(p.xyz + 0.5 * dt * k2p, p.w), k3x, k3p);
    ksDeriv(X + dt * k3x, vec4(p.xyz + dt * k3p, p.w), k4x, k4p);
    X += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
    p.xyz += (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
    v = ksVelocity(X, p);
}
float ksOmega(float r) { float sM = sqrt(KN_M); return sM / (pow(r, 1.5) + KN_A * sM); }
