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
