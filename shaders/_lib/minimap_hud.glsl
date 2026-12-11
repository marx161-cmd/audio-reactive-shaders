uniform vec4 u_hud;
uniform vec4 u_hpad;
uniform vec4 u_hring;
uniform vec4 u_hrn0, u_hrn1;
uniform vec4 u_hrd0a, u_hrd0b, u_hrd1a, u_hrd1b;
uniform vec4 u_hmenu;
uniform vec4 u_hchip;
uniform vec4 u_hmid;
uniform vec4 u_hgp0, u_hgp1, u_hgp2;
uniform vec4 u_hgq0, u_hgq1, u_hgq2;
uniform vec4 u_ht0, u_ht1, u_ht2, u_ht3, u_ht4, u_ht5, u_ht6, u_ht7, u_ht8, u_ht9, u_ht10, u_ht11, u_ht12, u_ht13, u_ht14;
uniform vec4 u_ht15, u_ht16, u_ht17, u_ht18, u_ht19, u_ht20, u_ht21, u_ht22, u_ht23, u_ht24, u_ht25, u_ht26;
const uint MM_F0[64] = uint[64](0u, 0u, 0u, 0u, 0u, 139875u, 0u, 0u, 0u, 0u, 0u, 1020032u, 0u, 1015808u, 0u, 139792u, 714286u, 135364u, 279086u, 266527u, 305544u, 539711u, 492620u, 139807u, 476718u, 1001006u, 6336u, 0u, 34952u, 0u, 532610u, 0u, 0u, 1033774u, 509487u, 34350u, 574759u, 492607u, 492607u, 951854u, 1033777u, 135310u, 270620u, 103729u, 33825u, 710513u, 708145u, 575022u, 509487u, 575022u, 509487u, 459838u, 135327u, 575025u, 575025u, 706097u, 141873u, 141873u, 139807u, 0u, 0u, 0u, 0u, 0u);
const uint MM_F1[64] = uint[64](0u, 0u, 0u, 0u, 0u, 25378u, 0u, 0u, 0u, 0u, 0u, 132u, 0u, 0u, 6336u, 1058u, 14899u, 14468u, 31812u, 14896u, 8479u, 14896u, 14897u, 2114u, 14897u, 6416u, 198u, 0u, 8322u, 0u, 2184u, 0u, 0u, 17969u, 15921u, 14881u, 7473u, 31777u, 1057u, 31281u, 17969u, 14468u, 6440u, 17701u, 31777u, 17969u, 17977u, 14897u, 1057u, 22837u, 17701u, 15888u, 4228u, 14897u, 4433u, 10933u, 17962u, 4228u, 31778u, 0u, 0u, 0u, 0u, 0u);

vec3 mmCol(float id) {
    if (id < -0.5) return vec3(0.6);
    if (id < 0.5) return vec3(0.30, 0.90, 1.00);
    if (id < 1.5) return vec3(1.00, 0.62, 0.20);
    if (id < 2.5) return vec3(1.00, 0.35, 0.90);
    return vec3(0.90, 0.90, 0.75);
}

float mmGlyph(int code, ivec2 g) {
    if (code < 32 || code > 95 || g.x < 0 || g.x > 4 || g.y < 0 || g.y > 6) return 0.0;
    int b = g.y * 5 + g.x;
    uint w = b < 20 ? MM_F0[code - 32] : MM_F1[code - 32];
    int s = b < 20 ? b : b - 20;
    return float((w >> uint(s)) & 1u);
}

float mmSeg(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    return length(p - a - ab * t);
}

float mmEll(vec2 p, vec2 c, vec2 A, vec2 B) {
    vec2 q = p - c;
    float det = A.x * B.y - A.y * B.x;
    float s2 = dot(A, A) + dot(B, B);
    if (abs(det) > 0.03 * s2) {
        mat2 Mi = inverse(mat2(A, B));
        vec2 u = Mi * q;
        float L = max(length(u), 1e-6);
        vec2 g = transpose(Mi) * (u / L);
        return abs(L - 1.0) / max(length(g), 1e-6);
    }
    vec2 dn = normalize(dot(A, A) > dot(B, B) ? A : B);
    float ext = sqrt(s2);
    return mmSeg(q, -dn * ext, dn * ext);
}

vec2 mmProj(vec3 p, int v) { return v == 0 ? p.xy : p.xz; }

float mmRingD(vec2 p, vec3 n, int v, float tau, vec4 da, vec4 db) {
    vec2 nv = v == 0 ? n.xy : n.xz;
    float nd = v == 0 ? n.z : n.y;
    float ln = length(nv);
    float hh = max(abs(dot(nv, p)) / max(ln, 1e-6) - tau, 0.0);
    float r = sqrt(dot(p, p) + hh * hh * ln * ln / max(nd * nd, 1e-8));
    float f = (r - u_hring.x) / max(u_hring.y - u_hring.x, 1e-6) * 8.0;
    vec4 w0 = max(vec4(0.0), 1.0 - abs(vec4(f) - vec4(0.5, 1.5, 2.5, 3.5)));
    vec4 w1 = max(vec4(0.0), 1.0 - abs(vec4(f) - vec4(4.5, 5.5, 6.5, 7.5)));
    return dot(da, w0) + dot(db, w1);
}

vec3 mmHud(vec3 col, vec2 fc, vec2 res) {
    if (u_hud.x < 0.5) return col;
    float S = u_hud.w * min(res.x, res.y);
    float gap = 0.04 * S;
    float W = 2.0 * S + gap;
    float un = W / 120.0;
    float tH = 28.0 * un;
    float H = S + gap + tH;
    vec2 o = vec2(u_hud.y > 0.5 ? res.x - u_hpad.x - W : u_hpad.x, u_hud.z > 0.5 ? res.y - u_hpad.y - H : u_hpad.y);
    vec2 l = fc - o;
    vec3 ink = vec3(0.80, 0.95, 1.00);
    if (u_hmenu.w > 0.5) {
        vec2 m = vec2(fc.x - u_hmenu.x, u_hmenu.y - fc.y);
        if (m.x >= 0.0 && m.x <= W && m.y >= 0.0 && m.y < u_hmenu.w * u_hmenu.z) {
            int row = int(floor(m.y / u_hmenu.z));
            float ry = m.y - float(row) * u_hmenu.z;
            col = mix(col, vec3(0.01, 0.015, 0.03), 0.8);
            if (ry < 1.0 && row > 0) col = mix(col, vec3(0.25, 0.55, 0.70), 0.45);
            if (m.x < 1.5 || m.x > W - 1.5) col = mix(col, vec3(0.25, 0.55, 0.70), 0.8);
            float mu = u_hmenu.z / 9.0;
            float gx = m.x / mu - 1.0, gy = ry / mu - 1.0;
            int ci = int(floor(gx / 6.0));
            if (gy >= 0.0 && gy < 7.0 && ci >= 0 && ci < 16) {
                vec4 L[12] = vec4[12](u_ht15, u_ht16, u_ht17, u_ht18, u_ht19, u_ht20, u_ht21, u_ht22, u_ht23, u_ht24,
                                      u_ht25, u_ht26);
                vec4 r4 = L[row];
                int q = ci / 4;
                float fv = q == 0 ? r4.x : q == 1 ? r4.y : q == 2 ? r4.z : r4.w;
                highp int iv = int(fv);
                int code = ((iv >> (6 * (ci - q * 4))) & 63) + 32;
                col = mix(col, ink, mmGlyph(code, ivec2(int(floor(gx)) - ci * 6, int(floor(gy)))));
            }
            return col;
        }
    }
    if (u_hchip.x > 0.5 && l.x >= 0.0 && l.x <= W && l.y > H && l.y < H + un + 16.0 * un) {
        float cw = W / 7.0;
        int ci = int(floor(l.x / cw));
        float cx = l.x - float(ci) * cw, cy = l.y - H - un;
        if (cy < 0.0 || cx < 0.6 * un || cx > cw - 0.6 * un) return col;
        int sel = int(u_hchip.y + 0.5);
        bool lit = ci == sel || (sel == 3 && ci < 2) || (ci == 6 && u_hchip.w > 0.5);
        bool dead = ci == 3 && u_hchip.z < 0.5;
        vec3 cc = ci < 3 ? mmCol(float(ci)) : (ci == 3 ? vec3(0.85, 0.85, 0.85) : (ci == 6 ? vec3(1.0, 0.72, 0.35) : vec3(0.40, 1.0, 0.91)));
        col = mix(col, vec3(0.01, 0.015, 0.03), 0.8);
        col = mix(col, cc, lit ? 0.55 : (dead ? 0.06 : 0.16));
        float ed = min(min(cx - 0.6 * un, cw - 0.6 * un - cx), min(cy, 16.0 * un - cy));
        if (ed < 1.5) col = mix(col, cc, lit ? 1.0 : 0.6);
        int n = ci == 3 ? 3 : (ci == 4 ? 5 : (ci == 5 ? 3 : (ci == 6 ? 4 : 1)));
        float u2 = min(1.4 * un, (cw - 2.6 * un) / (float(n) * 6.0));
        vec2 t = vec2(cx - 0.5 * (cw - float(n) * 6.0 * u2), (16.0 * un - cy) - 0.5 * (16.0 * un - 7.0 * u2)) / u2;
        int k = int(floor(t.x / 6.0));
        if (t.y >= 0.0 && t.y < 7.0 && k >= 0 && k < n) {
            int code = ci == 0 ? 65 : ci == 1 ? 66 : ci == 2 ? 67 :
                       ci == 3 ? (k == 0 ? 65 : k == 1 ? 43 : 66) :
                       ci == 4 ? (k == 0 ? 82 : k == 1 ? 79 : k == 2 ? 85 : k == 3 ? 78 : 68) :
                       ci == 5 ? (k == 0 ? 82 : k == 1 ? 69 : 83) :
                                 (k == 0 ? 77 : k == 1 ? 69 : k == 2 ? 78 : 85);
            col = mix(col, lit ? vec3(1.0) : (dead ? vec3(0.35) : vec3(0.85)), mmGlyph(code, ivec2(int(t.x) - k * 6, int(t.y))));
        }
        return col;
    }
    if (l.x < 0.0 || l.y < 0.0 || l.x > W || l.y > H) return col;
    if (l.y < tH) {
        col = mix(col, vec3(0.01, 0.015, 0.03), 0.75);
        float ty = tH - l.y - 0.5 * un;
        int row = int(floor(ty / (9.0 * un)));
        int gy = int(floor(ty / un)) - row * 9 - 1;
        int ci = int(floor(l.x / (6.0 * un)));
        int gx = int(floor(l.x / un)) - ci * 6;
        if (row >= 0 && row < 3 && ci >= 0 && ci < 20) {
            vec4 T[15] = vec4[15](u_ht0, u_ht1, u_ht2, u_ht3, u_ht4, u_ht5, u_ht6, u_ht7, u_ht8, u_ht9,
                                  u_ht10, u_ht11, u_ht12, u_ht13, u_ht14);
            int idx = row * 20 + ci;
            vec4 t4 = T[idx / 4];
            int k = idx - (idx / 4) * 4;
            int code = int(k == 0 ? t4.x : k == 1 ? t4.y : k == 2 ? t4.z : t4.w);
            col = mix(col, ink, mmGlyph(code, ivec2(gx, gy)));
        }
        return col;
    }
    if (l.y < tH + gap) return col;
    int v = l.x < S ? 0 : (l.x > S + gap ? 1 : -1);
    if (v < 0) return col;
    vec2 q = vec2(l.x - float(v) * (S + gap), l.y - tH - gap) / S;
    float R = u_hring.w;
    vec2 p = (q * 2.0 - 1.0) * R;
    float pw = 2.0 * R / S;
    col = mix(col, vec3(0.01, 0.015, 0.03), 0.72);
    float edge = min(min(q.x, q.y), min(1.0 - q.x, 1.0 - q.y)) * S;
    if (edge < 1.2) col = mix(col, vec3(0.25, 0.55, 0.70), 0.8);
    {
        float nd0 = abs(v == 0 ? u_hrn0.z : u_hrn0.y), nd1 = abs(v == 0 ? u_hrn1.z : u_hrn1.y);
        float d0 = mmRingD(p, u_hrn0.xyz, v, 1.2 * pw, u_hrd0a, u_hrd0b);
        float d1 = mmRingD(p, u_hrn1.xyz, v, 1.2 * pw, u_hrd1a, u_hrd1b);
        col = mix(col, vec3(1.0, 0.72, 0.35), step(0.5, u_hrn0.w) * clamp(d0 * mix(0.75, 0.3, nd0), 0.0, 0.85));
        col = mix(col, vec3(0.80, 0.78, 1.00), step(0.5, u_hrn1.w) * clamp(d1 * mix(0.75, 0.3, nd1), 0.0, 0.85));
    }
    vec4 GP[3] = vec4[3](u_hgp0, u_hgp1, u_hgp2);
    vec4 GQ[3] = vec4[3](u_hgq0, u_hgq1, u_hgq2);
    for (int k = 0; k < 3; k++) {
        if (GQ[k].w < 0.5) continue;
        vec3 aP = GP[k].xyz, bQ = GQ[k].xyz;
        vec3 c = -GP[k].w * aP;
        float d = mmEll(p, mmProj(c, v), mmProj(aP, v), mmProj(bQ, v));
        float sk = u_hchip.x > 0.5 ? ((int(u_hchip.y + 0.5) == k || (int(u_hchip.y + 0.5) == 3 && k < 2)) ? 1.0 : 0.0) : 0.5;
        float wd = mix(1.0, 1.8, sk);
        col = mix(col, mmCol(float(k)) * mix(0.75, 1.1, sk), mix(0.85, 0.35, step(sk, 0.0) * u_hchip.x)
                  * (1.0 - smoothstep(0.6 * pw * wd, 1.4 * pw * wd, d)));
    }
    vec3 sx = u_star.xyz;
    float ds = length(p - mmProj(vec3(0.0), v));
    col = mix(col, vec3(1.0, 0.92, 0.65), 1.0 - smoothstep(max(u_star.w, 2.5 * pw) - pw, max(u_star.w, 2.5 * pw), ds));
    vec4 M[4] = vec4[4](u_m0, u_m1, u_m2, u_m3);
    for (int j = 0; j < 4; j++) {
        if (M[j].w <= 0.0) continue;
        vec2 mp = mmProj(M[j].xyz - sx, v);
        float r = max(M[j].w, 2.0 * pw);
        float d = length(p - mp);
        float id = j == 0 ? u_hmid.x : j == 1 ? u_hmid.y : j == 2 ? u_hmid.z : u_hmid.w;
        col = mix(col, mmCol(id), 1.0 - smoothstep(r - pw, r, d));
    }
    for (int i = 0; i < 2; i++) {
        vec4 sp = i == 0 ? u_sp0 : u_sp1;
        if (sp.w < 0.5) continue;
        vec2 a = mmProj(sp.xyz - sx, v);
        vec2 hd = mmProj((i == 0 ? u_shv0 : u_shv1).xyz, v);
        float d = min(length(p - a) - 1.6 * pw, mmSeg(p, a, a + (length(hd) > 1e-4 ? normalize(hd) : vec2(0.0)) * 6.0 * pw) - 0.5 * pw);
        col = mix(col, vec3(1.0), 1.0 - smoothstep(0.0, pw, d));
    }
    {
        vec4 pp = u_cockpit > 0.5 ? vec4(u_ro, 1.0) : u_sp2;
        vec3 ph = u_cockpit > 0.5 ? u_fw : u_shv2.xyz;
        if (pp.w > 0.5) {
            vec2 a = mmProj(pp.xyz - sx, v);
            vec2 hd = mmProj(ph, v);
            float d = min(length(p - a) - 2.4 * pw, mmSeg(p, a, a + (length(hd) > 1e-4 ? normalize(hd) : vec2(0.0)) * 9.0 * pw) - 0.7 * pw);
            col = mix(col, vec3(0.40, 1.0, 0.91), 1.0 - smoothstep(0.0, pw, d));
        }
    }
    float lu = S / 70.0;
    vec2 lp = vec2(q.x * S - 2.0 * lu, (1.0 - q.y) * S - 2.0 * lu) / lu;
    int lc = int(floor(lp.x / 6.0));
    if (lp.y >= 0.0 && lp.y < 7.0 && lc >= 0 && lc < 4) {
        int code = v == 0 ? (lc == 0 ? 84 : lc == 1 ? 79 : lc == 2 ? 80 : 32) : (lc == 0 ? 83 : lc == 1 ? 73 : lc == 2 ? 68 : 69);
        col = mix(col, vec3(0.45, 0.70, 0.80), mmGlyph(code, ivec2(int(lp.x) - lc * 6, int(lp.y))));
    }
    return col;
}
