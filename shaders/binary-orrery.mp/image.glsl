// Binary-Orrery: image pass.
//
// Two stars orbit their barycentre, each with its own planets, moons and
// Trojans on honest Kepler rails; meteors are real test particles that bend,
// slingshot and hit. Analytic ray-sphere rendering, eclipses and ring shadows
// from both suns. Surface maps: see the dataset card.

float gT;
vec3  gRo;
float gPxA;

vec4  st(int x, int y) { return texelFetch(iChannel0, ivec2(x, y), 0); }
vec4  Bf(int i) { vec4 b = st(i, 1); b.xyz += st(i, 2).xyz; return b; }
vec4  Bc(int i) { return Bf(i); }

float sphereT(vec3 ro, vec3 rd, vec3 c, float r) {
    vec3 oc = ro - c; float b = dot(oc, rd); float h = b * b - dot(oc, oc) + r * r;
    if (h < 0.0) return -1.0;
    float t = -b - sqrt(h);
    return t > 0.0 ? t : -1.0;
}
bool rayHitsBound(vec3 ro, vec3 rd, vec3 c, float r) {
    vec3 oc = ro - c; float b = dot(oc, rd), cc = dot(oc, oc) - r * r;
    return cc < 0.0 || (b < 0.0 && b * b - cc >= 0.0);
}
float raySeg(vec3 ro, vec3 rd, vec3 a, vec3 b, out float t) {
    vec3 v = b - a, w = ro - a;
    float bb = dot(rd, v), c = dot(v, v), d = dot(rd, w), e = dot(v, w);
    float s = clamp((e - d * bb) / max(c - bb * bb, 1e-9), 0.0, 1.0);
    t = max(s * bb - d, 0.0);
    return length(w + rd * t - v * s);
}

#define SKIN_RED   vec3(1.0, 0.0, 0.20)
#define SKIN_TEAL  vec3(0.16, 1.0, 0.70)
#define SKIN_GLARE_CAP 1.6
float gSkin = 0.0;
vec3 starCol(int s) { return gSkin > 0.5 ? (s == 0 ? SKIN_TEAL : SKIN_RED) : ST_COL[s]; }
vec3 starLight(int s, vec3 p) { return starCol(s) * ST_INT[s] * pow(0.40 / max(distance(p, Bf(s).xyz), 0.05), 0.7); }

float ringBase(int k, float u) {
    if (k == PL_RING_A) {
        float d = texture(u_ringprof, vec2(clamp(u, 0.002, 0.998), 0.5)).r;
        return clamp(d * 1.1, 0.0, 1.0) * smoothstep(0.0, 0.04, u) * smoothstep(1.0, 0.93, u);
    }
    if (k == PL_RING_C) {
        float gap = 1.0 - 0.9 * exp(-pow((u - 0.55) / 0.06, 2.0));
        return 0.7 * gap * smoothstep(0.0, 0.08, u) * smoothstep(1.0, 0.85, u) * (0.8 + 0.2 * sin(u * 60.0));
    }
    float s = 0.0;
    for (int j = 0; j < 5; j++) {
        float c = (float(j) + 0.5) / 5.0 + 0.05 * sin(float(j) * 3.7);
        float x = (u - c) / 0.02;
        s += exp(-x * x);
    }
    return clamp(s * 0.8, 0.0, 1.0);
}
float shepherd(int k, float rr, float phi, out float add) {
    float d = 1.0; add = 0.0;
    for (int m = 0; m < N_MOON; m++) {
        if (MO_HOST[m] != k) continue;
        float dm = MO_D[m], gw = min(max(RING_GAP_R * MO_RAD[m], RING_GAP_MIN), 0.2 * (PL_ROUT[k] - PL_RIN[k]));
        if (dm < PL_RIN[k] - 2.0 * gw || dm > PL_ROUT[k] + 2.0 * gw) continue;
        bool edgeMoon = dm > PL_ROUT[k] - gw || dm < PL_RIN[k] + gw;
        float dr = rr - dm;
        float dphi = mod(phi - moonAngle(m, gT) + PI, TAU) - PI;
        float along = dr < 0.0 ? dphi : -dphi;
        float arc = along * dm / gw;
        float wake = along > 0.0 ? exp(-arc / RING_WAKE_LEN) : 0.0;
        float edge = gw * (1.0 + RING_WAKE_AMP * wake * sin(arc / 1.5));
        d *= smoothstep(0.6 * edge, edge, abs(dr));
        if (edgeMoon) {
            float band = smoothstep(0.5 * gw, 0.9 * gw, abs(dr)) * smoothstep(2.2 * gw, 1.2 * gw, abs(dr));
            float ride = exp(-0.5 * pow(dphi * dm / (RING_COORB_W * gw), 2.0));
            add += RING_COORB * band * ride;
            for (int j = 0; j < 2; j++) {
                float kk = floor(gT / RING_SLIP_P) - float(j) + 0.37 * float(m);
                float age = gT - kk * RING_SLIP_P;
                if (age < 0.0) continue;
                float pos = RING_SLIP_V * age * (2.0 + 1.5 * h21(vec2(kk, float(m))));
                float blob = exp(-0.5 * pow((arc - pos) / 1.2, 2.0)) * exp(-age / RING_SLIP_TAU);
                add += RING_COORB * 0.8 * band * blob * step(0.0, arc);
            }
        }
    }
    return d;
}
float ringDens(int k, vec3 p, bool detail) {
    vec3 c = Bf(B_PL + k).xyz, ax = spinAxis(k);
    vec3 d = p - c; float rr = length(d);
    float u = (rr - PL_RIN[k]) / (PL_ROUT[k] - PL_RIN[k]);
    if (u < -0.08 || u > 1.08) return 0.0;
    vec3 bu, bv; axisBasis(ax, bu, bv);
    float phi = atan(dot(d, bv), dot(d, bu));
    float dens = ringBase(k, clamp(u, 0.0, 1.0)) * smoothstep(-0.08, 0.0, u) * smoothstep(1.08, 1.0, u);
#ifdef PHONE
    if (!detail) return clamp(dens, 0.0, 1.0);
#endif
    float coorb;
    dens = dens * shepherd(k, rr, phi, coorb) + coorb * ringBase(k, clamp(u, 0.0, 1.0) * 0.98 + 0.01);
    if (detail && dens > 0.0) {
        float w = sqrt(PL_GM[k] / (rr * rr * rr));
        float gen = gT / RING_WIND_T;
        float cl = 0.0, wsum = 0.0;
#ifdef PHONE
        const int NGEN = 1;
#else
        const int NGEN = 2;
#endif
        for (int g = 0; g < NGEN; g++) {
            float gi = floor(gen - 0.5 * float(g)) + 0.5 * float(g);
            float age = (gen - gi) * RING_WIND_T;
            float wt = sin(PI * age / RING_WIND_T);
            float a = phi - w * age + gi * 7.31;
            cl += wt * fbm3(vec3(cos(a), sin(a), 0.0) * 5.0 + vec3(0.0, 0.0, u * 36.0 + gi * 3.7));
            wsum += wt;
        }
        cl /= max(wsum, 1e-3);
        dens *= 1.0 + RING_CLUMP * (cl - 0.5);
        float px = gPxA * distance(gRo, p);
        float near = smoothstep(RING_NEAR_PX, RING_NEAR_PX * 0.15, px);
        if (near > 0.0) {
            float fine = fbm3(vec3(u * 220.0, 0.37, 0.11));
            dens *= 1.0 + near * RING_FINE * (fine - 0.5);
#ifndef PHONE
            float grain = h21(vec2(fract(rr * 900.0), fract((phi - w * mod(gT, 64.0)) * 40.0)));
            dens *= 1.0 + near * near * RING_GRAIN * (grain - 0.5);
#endif
        }
    }
    return clamp(dens, 0.0, 1.0);
}
vec3 ringCol(int k) { return k == PL_RING_A ? vec3(0.95, 0.84, 0.64) : k == PL_RING_B ? vec3(0.62, 0.78, 0.84) : vec3(0.60, 0.46, 0.40); }
int ringK(int n) { return RING_K[n]; }

float shadowAt(vec3 p, int self, int ls) {
    vec3 tl = Bf(ls).xyz - p; float r = length(tl); vec3 L = tl / r;
    float sunAng = ST_R[ls] / r, sh = 1.0;
    bool sA = rayHitsBound(p, L, Bc(0).xyz, SYS_BOUND_R[0]), sB = rayHitsBound(p, L, Bc(1).xyz, SYS_BOUND_R[1]);
    for (int j = 0; j < N_BODY; j++) {
        if (j == self || j == ls) continue;
        if (bodyStar(j) == 0 ? !sA : !sB) continue;
        vec4 bj = Bc(j);
        vec3 rel = bj.xyz - p; float tt = dot(rel, L);
        if (tt <= 0.0 || tt >= r) continue;
        float d = length(rel - L * tt), w = tt * sunAng + 1e-5;
        sh *= smoothstep(bj.w - w, bj.w + w, d);
        if (sh < 0.01) return 0.0;
    }
    for (int n = 0; n < N_RING; n++) {
        int k = ringK(n);
        if (bodyStar(B_PL + k) == 0 ? !sA : !sB) continue;
        vec3 ax = spinAxis(k), c = Bc(B_PL + k).xyz;
        float dn = dot(L, ax);
        if (abs(dn) < 1e-5) continue;
        float s = dot(c - p, ax) / dn;
        if (s <= 1e-6 || s >= r) continue;
        sh *= 1.0 - 0.85 * ringDens(k, p + L * s, false);
    }
    return sh;
}

vec2 lonLat(vec3 n, vec3 ax, float spin) {
    vec3 ref = abs(ax.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 e1 = normalize(ref - ax * dot(ref, ax)), e2 = cross(ax, e1);
    float lon = atan(dot(n, e2), dot(n, e1)) - spin;
    return vec2(lon, asin(clamp(dot(n, ax), -1.0, 1.0)));
}
vec3 spunN(vec3 n, vec3 ax, float spin) {
    float c = cos(-spin), s = sin(-spin);
    return n * c + cross(ax, n) * s + ax * dot(ax, n) * (1.0 - c);
}
vec3 rockTex(vec2 ll, float seed) {
    vec2 uv = vec2(ll.x / TAU + seed, clamp(0.5 + ll.y / PI * 0.85 + (seed - 0.5) * 0.3, 0.004, 0.996));
    return texture(u_rockmap, vec2(wrapU(uv.x, 1024.0), uv.y)).rgb;
}
vec3 giantTex(vec2 ll, vec3 sn, float hue, float bandScale, float warp) {
    float w = fbm3(sn * 3.0) - 0.5;
    vec2 uv = vec2(ll.x / TAU + w * warp, clamp(0.5 + ll.y / PI * bandScale + w * warp * 0.3, 0.004, 0.996));
    return hueRotate(texture(u_giantmap, vec2(wrapU(uv.x, 1024.0), uv.y)).rgb, hue);
}

vec2 atlasUV(int slot, vec2 uv) {
    float tw = ATLAS_TW, th = 0.5 * ATLAS_TW;
    vec2 tile = vec2(float(slot - 4 * (slot / 4)), ATLAS_ROWS - 1.0 - float(slot / 4));
    vec2 px = tile * vec2(tw, th) + ATLAS_PAD + vec2(fract(uv.x) * (tw - 2.0 * ATLAS_PAD), clamp(uv.y, 0.0, 1.0) * (th - 2.0 * ATLAS_PAD));
    vec2 auv = px / (vec2(4.0, ATLAS_ROWS) * vec2(tw, th));
#ifdef PHONE
    auv.y = 1.0 - auv.y;
#endif
    return auv;
}
float gLod = 0.0;
vec3 atlasAlb(int slot, vec2 uv) { return textureLod(u_atlasA, atlasUV(slot, uv), gLod).rgb; }
vec4 atlasAux(int slot, vec2 uv) { return textureLod(u_atlasX, atlasUV(slot, uv), gLod); }
vec3 bumpN(vec3 n, vec3 ax, vec2 nm) {
    vec2 t = nm * 2.0 - 1.0;
    vec3 east = normalize(cross(ax, n)), north = cross(n, east);
    return normalize(east * t.x + north * t.y + n * sqrt(max(1.0 - dot(t, t), 0.0)));
}

vec3 atmCol(int type) {
    if (type == 3)  return vec3(0.30, 0.55, 1.00);
    if (type == 6)  return vec3(0.55, 0.45, 1.00) * 0.8;
    if (type == 15) return vec3(0.90, 0.40, 0.90) * 0.5;
    if (type == 4)  return vec3(0.85, 0.55, 0.35) * 0.6;
    if (type == 2)  return vec3(0.90, 0.60, 0.40) * 0.3;
    if (type == 1)  return vec3(0.70, 0.30, 0.12) * 0.35;
    if (type == 9)  return vec3(1.00, 0.80, 0.60) * 0.5;
    if (type == 8)  return vec3(0.90, 0.80, 0.55) * 0.55;
    if (type == 10) return vec3(0.45, 0.90, 1.00) * 0.9;
    if (type == 14) return vec3(0.75, 0.55, 1.00) * 0.6;
    return vec3(0.0);
}
int bodyType(int i) { return (i >= B_PL && i < B_MO) ? PL_TYPE[i - B_PL] : 0; }

void surface(int i, vec3 n, out vec3 alb, out vec3 emi, out vec3 atm, out float wet, out vec3 nn) {
    emi = vec3(0.0); atm = vec3(0.0); wet = 0.0; nn = n;
    int type; vec3 ax; float spin; float seed = float(i) * 0.137;
    if (i < B_MO) { int k = i - B_PL; type = PL_TYPE[k]; ax = spinAxis(k); spin = TAU * fract(gT / PL_SPIN[k]); }
    else if (i < B_TR) {
        int m = i - B_MO; type = MO_TYPE[m]; ax = spinAxis(MO_HOST[m]);
        spin = moonAngle(m, gT);
    } else { type = 5; ax = vec3(0.0, 1.0, 0.0); spin = TAU * fract(gT / 0.3); }
    vec2 ll = lonLat(n, ax, spin);
    vec3 sn = spunN(n, ax, spin) + seed * 7.0;
    float lat = abs(ll.y) / (0.5 * PI);

    int slot = atlasSlot(type);
    bool mapped = slot >= 0 && ATLAS_OK[slot];
    vec4 aux = vec4(0.5, 0.5, 0.5, 0.0);
    if (mapped) {
        vec2 uv = vec2(ll.x / TAU, 0.5 + ll.y / PI);
        alb = atlasAlb(slot, uv);
        aux = atlasAux(slot, uv);
        nn  = bumpN(n, ax, aux.gb);
        atm = atmCol(type);
        if (type == 9)       { atm = vec3(1.00, 0.80, 0.60) * 0.4; }
        else if (type == 1)  { emi = vec3(1.6, 0.45, 0.08) * aux.r * 1.2; }
        else if (type == 14) { atm = vec3(0.75, 0.55, 1.00) * 0.5; }
        else if (type == 8)  { atm = vec3(0.90, 0.80, 0.55) * 0.5; }
        else if (type == 10) { atm = vec3(0.45, 0.90, 1.00); }
        else if (type == 3)  {
            wet = smoothstep(0.08, 0.25, alb.b - alb.r);
            float cl = aux.a;
            alb = mix(alb, vec3(0.96), cl * 0.92); wet *= 1.0 - cl; nn = mix(nn, n, cl);
            atm = vec3(0.30, 0.55, 1.00);
        }
        else if (type == 4)  { atm = vec3(0.70, 0.45, 0.30) * 0.5; }
        else if (type == 6)  {
            wet = smoothstep(0.06, 0.22, alb.b - alb.r) * smoothstep(0.5, 0.3, alb.r);
            emi = vec3(0.25, 1.0, 0.9) * aux.r * 0.9;
            float cl = aux.a;
            alb = mix(alb, vec3(0.94, 0.92, 1.0), cl * 0.9); wet *= 1.0 - cl; emi *= 1.0 - cl; nn = mix(nn, n, cl);
            atm = vec3(0.55, 0.45, 1.00) * 0.8;
        }
        else if (type == 12) { alb *= vec3(0.90, 0.95, 1.05); }
        else if (type == 15) { wet = smoothstep(0.05, 0.20, alb.b - alb.g) * smoothstep(0.55, 0.35, alb.r); atm = vec3(0.90, 0.40, 0.90) * 0.5; }
        else if (type == 13 || type == 19) {
            float v = smoothstep(0.72, 0.80, fbm3(sn * 9.0));
            emi = vec3(1.2, 0.30, 0.05) * v * 0.6 * smoothstep(0.35, 0.15, dot(alb, vec3(0.33)));
        }
        return;
    }

    if (type == 1) {
        float f = fbm3(sn * 6.0);
        float crack = 1.0 - smoothstep(0.0, 0.045, abs(f - 0.5));
        alb = vec3(0.10, 0.08, 0.07) * (0.6 + 0.8 * fbm3(sn * 14.0));
        emi = vec3(1.6, 0.35, 0.05) * crack * (0.7 + 0.5 * fbm3(sn * 3.0 + gT * 3.0));
    } else if (type == 2) {
        alb = rockTex(ll, seed) * vec3(0.95, 0.55, 0.38);
    } else if (type == 3) {
        float land = smoothstep(0.52, 0.56, fbm3(sn * 2.2));
        vec3 sea = vec3(0.02, 0.10, 0.30), ground = mix(vec3(0.20, 0.32, 0.12), vec3(0.50, 0.42, 0.28), fbm3(sn * 7.0));
        alb = mix(sea, ground, land); wet = 1.0 - land;
        alb = mix(alb, vec3(0.92), smoothstep(0.80, 0.86, lat));
        float cl = smoothstep(0.50, 0.70, fbm3(spunN(n, ax, spin * 0.8) * 3.0 + 3.1));
        alb = mix(alb, vec3(0.95), cl * 0.85); wet *= 1.0 - cl;
        atm = vec3(0.30, 0.55, 1.00);
    } else if (type == 4) {
        alb = rockTex(ll, seed) * vec3(1.10, 0.62, 0.30) * (0.8 + 0.4 * fbm3(sn * 10.0));
        alb = mix(alb, vec3(0.90, 0.88, 0.85), smoothstep(0.88, 0.92, lat));
        atm = vec3(0.70, 0.45, 0.30) * 0.5;
    } else if (type == 5) {
        alb = rockTex(ll, seed) * 0.75;
    } else if (type == 6) {
        float land = smoothstep(0.48, 0.53, fbm3(sn * 2.6));
        alb = mix(vec3(0.02, 0.12, 0.16), mix(vec3(0.08, 0.40, 0.32), vec3(0.30, 0.45, 0.30), fbm3(sn * 8.0)), land);
        wet = 1.0 - land;
        float cl = smoothstep(0.55, 0.72, fbm3(spunN(n, ax, spin * 0.85) * 3.5 + 5.0));
        alb = mix(alb, vec3(0.92), cl * 0.8); wet *= 1.0 - cl;
        atm = vec3(0.30, 1.00, 0.85);
    } else if (type == 8) {
        alb = giantTex(ll, sn, 0.0, 1.0, 0.04);
        atm = vec3(0.90, 0.80, 0.55) * 0.5;
    } else if (type == 9) {
        alb = giantTex(ll, sn, -0.25, 1.7, 0.10) * vec3(1.05, 0.92, 0.80);
        vec2 sp = vec2(mod(ll.x + 1.2, TAU) - PI, ll.y + 0.35) * vec2(1.0, 2.2);
        float spot = smoothstep(0.32, 0.18, length(sp));
        alb = mix(alb, vec3(0.75, 0.30, 0.18), spot * 0.85);
        atm = vec3(1.00, 0.80, 0.60) * 0.4;
    } else if (type == 10) {
        float l = dot(giantTex(ll, sn, 0.0, 0.8, 0.02), vec3(0.33));
        alb = vec3(0.42, 0.80, 0.86) * (0.75 + 0.45 * l);
        atm = vec3(0.45, 0.90, 1.00);
    } else if (type == 14) {
        alb = giantTex(ll, sn, 0.55, 1.3, 0.06) * vec3(0.80, 0.70, 0.95);
        atm = vec3(0.75, 0.55, 1.00) * 0.5;
    } else if (type == 11) {
        alb = rockTex(ll, seed);
    } else if (type == 12) {
        float l = dot(rockTex(ll, seed), vec3(0.33));
        float crack = 1.0 - smoothstep(0.0, 0.03, abs(fbm3(sn * 5.0) - 0.5));
        alb = vec3(0.85, 0.90, 1.00) * (0.6 + 0.6 * l) - vec3(0.25, 0.35, 0.35) * crack;
    } else {
        alb = vec3(0.95, 0.80, 0.35) * (0.7 + 0.5 * fbm3(sn * 6.0));
        float v = smoothstep(0.72, 0.80, fbm3(sn * 9.0));
        alb = mix(alb, vec3(0.15, 0.05, 0.02), v);
        emi = vec3(1.2, 0.30, 0.05) * v * 0.6;
    }
}

vec3 litBy(vec3 p, vec3 n, vec3 rd, vec3 alb, vec3 atm, float wet, int self) {
    vec3 col = vec3(0.0);
    float mu = max(dot(n, -rd), 0.0);
    float a = clamp(length(atm), 0.0, 1.0);
    float rim = pow(1.0 - mu, 2.2);
    float w = ATM_WRAP * a;
    for (int li = 0; li < N_STAR; li++) {
        vec3 L = normalize(Bf(li).xyz - p);
        float ndl = dot(n, L);
        float sh = ndl > -0.3 ? shadowAt(p, self, li) : 0.0;
        vec3 Ls = starLight(li, p) * sh;
        float diff = clamp((ndl + w) / (1.0 + w), 0.0, 1.0);
        col += alb * Ls * diff;
        if (wet > 0.0) col += Ls * wet * 0.5 * pow(max(dot(reflect(-L, n), -rd), 0.0), 60.0) * step(0.0, ndl);
        float lit = clamp(ndl * 0.7 + 0.35, 0.0, 1.0);
        col += atm * Ls * (ATM_HAZE * diff + ATM_RIM * rim * lit);
    }
    return col;
}
vec3 shadeBody(int i, vec3 p, vec3 rd) {
    vec3 n = normalize(p - Bf(i).xyz);
    float R = max(Bf(i).w, 1e-4), mu = max(dot(n, -rd), 0.15);
    float texPerPx = gPxA * distance(gRo, p) / R * (ATLAS_TW / TAU) / mu;
    gLod = log2(max(texPerPx, 1e-3));
    vec3 alb, emi, atm, nn; float wet;
    surface(i, n, alb, emi, atm, wet, nn);
    return alb * AMBIENT + emi + litBy(p, nn, rd, alb, atm, wet, i);
}
#define RED_CORE (gSkin > 0.5 ? SKIN_RED : vec3(1.0, 0.16, 0.045))
#define RED_DIM  0.6
vec3 shadeStar(int s, vec3 p, vec3 rd, float pulse) {
    vec3 n = (p - Bf(s).xyz) / ST_R[s];
    float mu = max(dot(n, -rd), 0.0);
    if (s == 0) {
        vec2 ll = lonLat(n, vec3(0.0, 1.0, 0.0), TAU * fract(gT / 0.4));
        vec2 su = vec2(ll.x / TAU, clamp(0.5 + ll.y / PI, 0.002, 0.998));
        float lum = dot(texture(u_sunmap, vec2(wrapU(su.x, 2048.0), su.y)).rgb, vec3(0.30, 0.50, 0.20));
        vec3 c = mix(vec3(1.0), SKIN_TEAL, gSkin) * pow(mu, 0.25);
        return c * (3.2 + 1.0 * pulse) * (1.0 - gSkin);
    }
    vec2 ll = lonLat(n, vec3(0.0, 1.0, 0.0), TAU * fract(gT / 1.2));
    vec2 su = vec2(ll.x / TAU + 0.37, clamp(0.5 + ll.y / PI, 0.002, 0.998));
    float lum = dot(texture(u_sunmap, vec2(wrapU(su.x, 2048.0), su.y)).rgb, vec3(0.30, 0.50, 0.20));
    return vec3(0.0);
}
float heatAt(vec3 p) {
    float f = 0.0;
    for (int s = 0; s < N_STAR; s++) { float d = max(distance(p, Bf(s).xyz), ST_R[s]); f += ST_INT[s] * (ST_R[s] * ST_R[s]) / (d * d); }
    return f;
}
vec3 heatCol(float h) {
    return mix(vec3(1.0, 0.25, 0.04), vec3(1.0, 0.85, 0.65), clamp(h * 4.0, 0.0, 1.0));
}

vec3 coronae(vec3 ro, vec3 rd, int hit, float tHit, float visA, float visB, float pulse) {
    vec3 g = vec3(0.0);
    for (int s = 0; s < N_STAR; s++) {
        vec3 ds = Bf(s).xyz - ro; float dist = length(ds); ds /= dist;
        float tc = dist * dot(ds, rd);
        bool blocked = tc > 0.0 && tc >= tHit && hit != s;
        if (!blocked) {
            float k = ST_R[s] / max(dist * length(rd - ds), ST_R[s]);
            float vW = pow(k, 1.8) * (1.2 + 0.9 * pulse) + pow(k, 6.0) * 2.5;
            vW = mix(vW, SKIN_GLARE_CAP * (1.0 - exp(-vW / SKIN_GLARE_CAP)), gSkin);
            g += (s == 0 ? starCol(0) : RED_CORE) * (s == 0 ? vW
                                     : (pow(k, 1.8) * (1.2 + 0.9 * pulse) + pow(k, 6.0) * 2.5) * RED_DIM)
                           * (s == 0 ? visA : visB);
        }
    }
    return g;
}
vec3 atmoShells(vec3 ro, vec3 rd, float tHit, bool inA, bool inB) {
    vec3 g = vec3(0.0);
    if (!(inA || inB)) return g;
    for (int i = B_PL; i < B_MO; i++) {
        if (bodyStar(i) == 0 ? !inA : !inB) continue;
        vec3 ac = atmCol(bodyType(i));
        if (dot(ac, ac) < 1e-6) continue;
        vec4 bi = Bc(i); vec3 c = bi.xyz; float R = bi.w;
        vec3 rel = c - ro; float tc = dot(rel, rd);
        if (tc <= 0.0 || tc >= tHit) continue;
        float b = length(rel - rd * tc);
        float h = (b - R) / (R * ATM_H);
        if (h < 0.0 || h > 4.0) continue;
        vec3 n = normalize(ro + rd * tc - c);
        float dens = exp(-h) * (1.0 - exp(-h * 6.0 - 0.3));
        float path = sqrt(max(1.0 - pow(b / (R * (1.0 + 4.0 * ATM_H)), 2.0), 0.0)) + 0.3;
        for (int li = 0; li < N_STAR; li++) {
            vec3 L = normalize(Bf(li).xyz - c);
            float lit = clamp(dot(n, L) * 0.75 + 0.3, 0.0, 1.0);
            g += ac * starLight(li, c) * lit * dens * path * ATM_GLOW;
        }
    }
    return g;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    gT = worldTime(st(2, 0), st(10, 0), st(11, 0));
    gSkin = st(13, 0).r;
    vec4  q    = normalize(st(0, 0));
    float camD = exp(st(1, 0).w);
    float pulse = STAR_PULSE;

    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    vec4 qi = qconj(q);
    float tgt = st(7, 0).r;
    vec3 ctr = tgt > 0.5 ? Bf(int(tgt) - 1).xyz : vec3(0.0);
    vec3 ro = ctr + qrot(qi, vec3(0.0, 0.0, -camD));
    vec3 rd = qrot(qi, normalize(vec3(uv, FOCAL)));
    float pxA = 1.0 / (iResolution.y * FOCAL);
    gRo = ro; gPxA = pxA;

    vec3 mPos[N_MET]; float mOn[N_MET];
    for (int i = 0; i < N_MET; i++) {
        vec4 p = st(0, MET_ROW0 + i), v = st(1, MET_ROW0 + i);
#ifdef NO_METEORS
        mPos[i] = p.xyz; mOn[i] = 0.0;
#else
        mPos[i] = p.xyz; mOn[i] = (p.w > 0.5) ? 1.0 : 0.0;
#endif
    }

    float tHit = 1e9; int hit = -1;
    bool inA = rayHitsBound(ro, rd, Bf(0).xyz, SYS_BOUND_R[0]), inB = rayHitsBound(ro, rd, Bf(1).xyz, SYS_BOUND_R[1]);
    if (inA || inB) for (int i = 0; i < N_BODY; i++) {
        if (bodyStar(i) == 0 ? !inA : !inB) continue;
        float t = sphereT(ro, rd, Bf(i).xyz, Bf(i).w);
        if (t > 0.0 && t < tHit) { tHit = t; hit = i; }
    }
#ifndef NO_METEORS
    for (int i = 0; i < N_MET; i++) {
        if (mOn[i] < 0.5) continue;
        float t = sphereT(ro, rd, mPos[i], MET_R);
        if (t > 0.0 && t < tHit) { tHit = t; hit = 100 + i; }
    }
#endif

    vec2 suv = vec2(atan(rd.z, rd.x) / TAU + 0.5, 1.0 - acos(clamp(rd.y, -1.0, 1.0)) / PI);
    float skyLod = log2(max(pxA * 8192.0 / TAU, 1e-3));
    vec3 sky = textureLod(u_skymap, vec2(wrapU(suv.x, 8192.0), clamp(suv.y, 0.0005, 0.9995)), skyLod).rgb * SKY_GAIN;
    vec3 col = sky;

    float cov = 1.0;
    if (hit >= 0) {
        vec3 hc = hit >= 100 ? mPos[hit - 100] : Bf(hit).xyz;
        float hR = hit >= 100 ? MET_R : Bf(hit).w;
        vec3 rel = hc - ro; float tcb = dot(rel, rd);
        float bb = length(rel - rd * tcb), wpx = pxA * tcb;
        cov = clamp((hR + 0.5 * wpx - bb) / max(wpx, 1e-7), 0.0, 1.0);
    }

    if (hit >= 0 && hit < N_STAR) {
        col = shadeStar(hit, ro + rd * tHit, rd, pulse);
    } else if (hit >= 100) {
        int i = hit - 100; vec3 p = ro + rd * tHit, n = normalize(p - mPos[i]);
        float heat = heatAt(mPos[i]);
        vec3 alb = vec3(0.35, 0.32, 0.30) * (0.7 + 0.6 * fbm3(n * 4.0 + float(i)));
        col = alb * AMBIENT + litBy(p, n, rd, alb, vec3(0.0), 0.0, -1) + heatCol(heat) * heat * 12.0;
    } else if (hit >= 0) {
        col = shadeBody(hit, ro + rd * tHit, rd);
    }

    vec2  visAB = st(12, 0).xy;
    float visA = visAB.x, visB = visAB.y;
    col += coronae(ro, rd, hit, tHit, visA, visB, pulse);
    if (cov < 1.0) col = mix(sky + coronae(ro, rd, -1, 1e9, visA, visB, pulse), col, cov);

    col += atmoShells(ro, rd, tHit, inA, inB);

#ifndef NO_METEORS
    for (int i = 0; i < N_MET; i++) {
        int row = MET_ROW0 + i;
        if (mOn[i] > 0.5) {
            float heat = heatAt(mPos[i]);
            vec3 hc = heatCol(heat);
            float tq = dot(mPos[i] - ro, rd);
            if (tq > 0.0 && tq < tHit) {
                float k = MET_R / max(length(ro + rd * tq - mPos[i]), MET_R);
                col += hc * heat * (pow(k, 2.0) * 6.0 + pow(k, 6.0) * 10.0);
            }
            vec3 prev = mPos[i]; float fade = 1.0;
            for (int j = 0; j < MET_HIST; j++) {
                vec4 hsample = st(4 + j, row);
                if (hsample.w > 0.5) {
                    float ts; float d = raySeg(ro, rd, prev, hsample.xyz, ts);
                    if (ts < tHit) {
                        float w = max(0.0010, ts * pxA * 1.3);
                        float line = exp(-(d * d) / (w * w)) * (0.0010 / w);
                        col += hc * line * fade * (0.6 + 6.0 * heat);
                    }
                    prev = hsample.xyz; fade *= 0.82;
                }
            }
        }
        vec4 fx = st(2, row);
        if (fx.z < 1.2 && fx.w >= 0.0) {
            int b = int(fx.w);
            vec3 fp = Bf(b).xyz + st(3, row).xyz;
            float age = fx.z, tq = dot(fp - ro, rd);
            if (tq > 0.0 && tq < tHit + 0.002) {
                float R = 0.006 + 0.05 * age;
                float k = R / max(length(ro + rd * tq - fp), R);
                vec3 fc = b < N_STAR ? starCol(b) : vec3(1.0, 0.75, 0.45);
                col += fc * pow(k, 2.5) * pow(1.0 - age / 1.2, 2.0) * 8.0;
            }
        }
    }

#endif
    float rt[N_RING];
    for (int n = 0; n < N_RING; n++) {
        int k = ringK(n); rt[n] = -1.0;
        vec3 ax = spinAxis(k), c = Bf(B_PL + k).xyz;
        float dn = dot(rd, ax);
        if (abs(dn) < 1e-6) continue;
        float t = dot(c - ro, ax) / dn;
        if (t > 0.0 && t < tHit) rt[n] = t;
    }
    for (int pass = 0; pass < N_RING; pass++) {
        int best = -1; float bt = -1.0;
        for (int n = 0; n < N_RING; n++) if (rt[n] > bt) { bt = rt[n]; best = n; }
        if (best < 0) break;
        rt[best] = -1.0;
        int k = ringK(best);
        vec3 pq = ro + rd * bt;
        float dens = ringDens(k, pq, true);
        if (dens <= 0.0) continue;
        vec3 ax = spinAxis(k), rcen = Bf(B_PL + k).xyz;
        float camSide = sign(dot(ro - rcen, ax));
        vec3 rc = ringCol(k) * AMBIENT;
        float back = 0.0;
        for (int li = 0; li < N_STAR; li++) {
            vec3 L = normalize(Bf(li).xyz - pq);
            float fwd = pow(max(dot(rd, L), 0.0), 6.0);
            back = max(back, fwd);
            vec3 Ls = starLight(li, pq) * shadowAt(pq, -1, li);
            float tilt = abs(dot(ax, L));
            if (camSide * sign(dot(Bf(li).xyz - rcen, ax)) > 0.0) {
                rc += ringCol(k) * Ls * ((0.35 + 0.65 * tilt) * (1.0 - 0.6 * fwd) + RING_FWD * fwd);
            } else {
                float trans = 4.0 * dens * (1.0 - dens);
                rc += ringCol(k) * Ls * (RING_TRANS * trans * (0.4 + 0.6 * tilt) + RING_FWD * fwd * (1.0 - 0.5 * dens));
            }
        }
        col = mix(col, rc, dens * (0.85 - 0.35 * back));
    }

    col = col / (1.0 + col * 0.32);
    fragColor = vec4(col, 1.0);
}
