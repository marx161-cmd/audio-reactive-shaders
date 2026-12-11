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
