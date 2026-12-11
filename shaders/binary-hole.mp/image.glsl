// Binary-Hole: image pass (scene + bloom, tonemapped).
//
// A charged, spinning black hole and a star system on Kepler rails. Every pixel
// traces its light path in closed form (_lib/kn_geodesic.glsl, see the
// kn-analytic repo). A beat-locked auto camera (director/) lines up
// occultations and lensing shots to the music.

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    vec3 col = texture(iChannel0, uv).rgb + BLOOM_GAIN * texture(iChannel1, uv).rgb;
    col = col / (1.0 + col * 0.32);
    fragColor = vec4(col, 1.0);
}
