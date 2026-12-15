//
//  FireworksShaders.swift
//  FireworksView
//
//  Created by Andreas Verhoeven on 15/12/2026.
//  Copyright © 2026 Andreas Verhoeven.
//

import Foundation

/// The Metal source code of the fireworks. The renderer compiles it at run time, so the project has no `.metal` file.
enum FireworksShaders {
	static let source = """
#include <metal_stdlib>
using namespace metal;

// Shared layouts. They must match the structs in FireworksRenderer and FireworksSimulation.

struct ParticleInstance {
    float2 p0;      // position last frame (units)
    float2 p1;      // position this frame (units)
    float4 color;   // HDR linear rgb, already multiplied by brightness
    float  radius;  // core radius (units)
    float  halo;    // 0…1 amount of soft wide glow
    float2 pad;
};

struct SceneUniforms {
    float2 viewUnits;   // view size in world units (1 unit = shorter screen side)
    float2 pad;
};

struct CompositeUniforms {
    float2 viewUnits;
    float2 viewPixels;
    float  time;
    float  pad0;
    float  bloomStrength;
    float  smoke;         // 0…1 amount of lingering smoke
    float  exposure;
    float  flashCount;
    float2 wind;
};

// Fullscreen helpers

struct FSOut {
    float4 position [[position]];
    float2 uv;          // 0…1, origin top-left
};

vertex FSOut fullscreenVertex(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);          // (0,0) (2,0) (0,2)
    FSOut o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}

// Particles (additive streak sprites)

struct ParticleVOut {
    float4 position [[position]];
    float2 st;          // x: along the streak, y: across (units)
    float4 color;
    float  length;
    float  radius;
    float  extent;
    float  halo;
};

vertex ParticleVOut particleVertex(uint vid [[vertex_id]],
                                   uint iid [[instance_id]],
                                   const device ParticleInstance *instances [[buffer(0)]],
                                   constant SceneUniforms &u [[buffer(1)]]) {
    ParticleInstance P = instances[iid];
    float2 d = P.p1 - P.p0;
    float L = length(d);
    float2 dir = L > 1e-6 ? d / L : float2(1.0, 0.0);
    float2 perp = float2(-dir.y, dir.x);

    float ext = P.radius * (2.6 + 3.2 * P.halo);
    float2 c = float2(float(vid & 1u), float((vid >> 1u) & 1u));
    float s = mix(-ext, L + ext, c.x);
    float t = mix(-ext, ext, c.y);
    float2 wp = P.p0 + dir * s + perp * t;

    ParticleVOut o;
    o.position = float4(wp / u.viewUnits * 2.0 - 1.0, 0.0, 1.0);
    o.st = float2(s, t);
    o.color = P.color;
    o.length = L;
    o.radius = P.radius;
    o.extent = ext;
    o.halo = P.halo;
    return o;
}

fragment float4 particleFragment(ParticleVOut in [[stage_in]]) {
    float s = clamp(in.st.x, 0.0, in.length);
    float dist = length(float2(in.st.x - s, in.st.y));
    float x = dist / in.radius;

    float core = exp(-x * x * 1.1);
    float halo = in.halo * 0.16 / (1.0 + x * x * 0.45);
    float edge = 1.0 - smoothstep(in.extent * 0.5, in.extent, dist);

    // Motion streaks: brighter head, dimmer tail, and the energy is spread
    // over the swept area just like a real long exposure.
    float tailPos = in.length > 1e-6 ? s / in.length : 1.0;
    float taper = mix(0.35, 1.0, tailPos);
    float spread = 1.0 / (1.0 + 0.25 * in.length / in.radius);

    float a = (core + halo) * edge * taper * spread;
    return float4(in.color.rgb * a, 1.0);
}

// Persistence (frame fade, which makes the motion trails)

fragment float4 fadeFragment(FSOut in [[stage_in]],
                             constant float &persistence [[buffer(0)]]) {
    // Blend: dst = dst * sourceAlpha, so alpha is the persistence factor.
    return float4(0.0, 0.0, 0.0, persistence);
}

// Bloom (dual-filter style down/up sampling)

fragment float4 downFragment(FSOut in [[stage_in]],
                             texture2d<float> src [[texture(0)]],
                             constant float2 &texel [[buffer(0)]]) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 t = texel;

    float3 a = src.sample(smp, uv + t * float2(-2, -2)).rgb;
    float3 b = src.sample(smp, uv + t * float2( 0, -2)).rgb;
    float3 c = src.sample(smp, uv + t * float2( 2, -2)).rgb;
    float3 d = src.sample(smp, uv + t * float2(-2,  0)).rgb;
    float3 e = src.sample(smp, uv).rgb;
    float3 f = src.sample(smp, uv + t * float2( 2,  0)).rgb;
    float3 g = src.sample(smp, uv + t * float2(-2,  2)).rgb;
    float3 h = src.sample(smp, uv + t * float2( 0,  2)).rgb;
    float3 i = src.sample(smp, uv + t * float2( 2,  2)).rgb;
    float3 j = src.sample(smp, uv + t * float2(-1, -1)).rgb;
    float3 k = src.sample(smp, uv + t * float2( 1, -1)).rgb;
    float3 l = src.sample(smp, uv + t * float2(-1,  1)).rgb;
    float3 m = src.sample(smp, uv + t * float2( 1,  1)).rgb;

    float3 col = e * 0.125
               + (a + c + g + i) * 0.03125
               + (b + d + f + h) * 0.0625
               + (j + k + l + m) * 0.125;
    return float4(min(col, float3(32.0)), 1.0);
}

fragment float4 upFragment(FSOut in [[stage_in]],
                           texture2d<float> src [[texture(0)]],
                           constant float2 &texel [[buffer(0)]],
                           constant float &weight [[buffer(1)]]) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 t = texel;

    float3 col = src.sample(smp, uv).rgb * 4.0;
    col += src.sample(smp, uv + t * float2(-1,  0)).rgb * 2.0;
    col += src.sample(smp, uv + t * float2( 1,  0)).rgb * 2.0;
    col += src.sample(smp, uv + t * float2( 0, -1)).rgb * 2.0;
    col += src.sample(smp, uv + t * float2( 0,  1)).rgb * 2.0;
    col += src.sample(smp, uv + t * float2(-1, -1)).rgb;
    col += src.sample(smp, uv + t * float2( 1, -1)).rgb;
    col += src.sample(smp, uv + t * float2(-1,  1)).rgb;
    col += src.sample(smp, uv + t * float2( 1,  1)).rgb;
    return float4(col * (weight / 16.0), 1.0);
}

// Noise

static float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

static float2 hash22(float2 p) {
    float n = hash21(p);
    return float2(n, hash21(p + n + 17.0));
}

static float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1, 0));
    float c = hash21(i + float2(0, 1));
    float d = hash21(i + float2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

static float fbm(float2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
        v += a * vnoise(p);
        p = p * 2.03 + float2(17.1, 9.2);
        a *= 0.5;
    }
    return v;
}

// Composite

struct CompositeCtx {
    constant CompositeUniforms &u;
    constant float4 *flashPos;     // xy position, z radius
    constant float4 *flashColor;   // rgb premultiplied by intensity
    texture2d<float> scene;
    texture2d<float> bloom;        // widest-reaching bloom (half res, all levels)
    texture2d<float> wide;         // very blurry (1/8 res) — used to light smoke
};

static float3 flashLight(thread const CompositeCtx &c, float2 wp) {
    float3 sum = float3(0.0);
    int n = int(c.u.flashCount);
    for (int i = 0; i < n; i++) {
        float2 d = wp - c.flashPos[i].xy;
        float r = c.flashPos[i].z;
        float q = dot(d, d) / (r * r);
        sum += c.flashColor[i].rgb / (1.0 + q * 3.0);
    }
    return sum;
}

static float3 stars(thread const CompositeCtx &c, float2 px, float skyH) {
    const float cell = 26.0;
    float2 g = floor(px / cell);
    float2 h = hash22(g);
    float2 center = (g + 0.15 + 0.7 * h) * cell;
    float d = length(px - center);
    float present = step(0.86, hash21(g + 91.7));
    float mag = pow(hash21(g + 3.3), 5.0);
    float tw = 0.65 + 0.35 * sin(c.u.time * (1.5 + 3.0 * h.x) + h.y * 40.0);
    float s = present * exp(-d * d * 0.9) * (0.25 + 1.6 * mag) * tw;
    float3 tint = mix(float3(0.7, 0.8, 1.0), float3(1.0, 0.9, 0.75), hash21(g + 7.7));
    return tint * s * 0.55 * smoothstep(0.0, 0.25, skyH);
}

// The whole backdrop: night sky, stars, lit smoke and the fireworks themselves.
static float3 shadeWorld(thread const CompositeCtx &c, float2 wp) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float2 uv = float2(wp.x / c.u.viewUnits.x, 1.0 - wp.y / c.u.viewUnits.y);
    float2 px = uv * c.u.viewPixels;
    float skyH = saturate(wp.y / c.u.viewUnits.y);

    float3 light  = flashLight(c, wp);
    float3 fire   = c.scene.sample(smp, uv).rgb;
    float3 bloom  = c.bloom.sample(smp, uv).rgb;
    float3 wideL  = c.wide.sample(smp, uv).rgb;

    // Night sky
    float3 horizonCol = float3(0.016, 0.022, 0.045);
    float3 zenithCol  = float3(0.002, 0.004, 0.013);
    float3 col = mix(horizonCol, zenithCol, pow(skyH, 0.45));
    col += stars(c, px, skyH);
    col += light * 0.045;                                     // haze glow

    // Smoke hanging in the air, lit by the bursts around it
    float2 sp = wp * float2(1.9, 1.5) + c.u.wind * c.u.time;
    float dens = fbm(sp + 0.35 * fbm(sp * 1.7 - c.u.time * 0.02));
    dens = smoothstep(0.38, 0.85, dens) * c.u.smoke;
    dens *= mix(1.0, 0.45, skyH);
    col += dens * (wideL * 1.5 + light * 0.28);

    // Fireworks themselves
    col += fire + bloom * c.u.bloomStrength;
    return col;
}

fragment float4 compositeFragment(FSOut in [[stage_in]],
                                  constant CompositeUniforms &u [[buffer(0)]],
                                  constant float4 *flashPos [[buffer(1)]],
                                  constant float4 *flashColor [[buffer(2)]],
                                  texture2d<float> scene [[texture(0)]],
                                  texture2d<float> bloom [[texture(1)]],
                                  texture2d<float> wide  [[texture(2)]]) {
    CompositeCtx ctx { u, flashPos, flashColor, scene, bloom, wide };

    float2 uv = in.uv;
    float2 wp = float2(uv.x * u.viewUnits.x, (1.0 - uv.y) * u.viewUnits.y);
    float3 col = shadeWorld(ctx, wp);

    // Tonemap: an exposure curve like film, but blended with a hue-preserving curve so
    // piles of overlapping sparks stay gold/red/blue instead of clipping to white.
    // (Only the very hottest cores should go white.)
    float peak = max(max(col.r, col.g), max(col.b, 1e-4));
    float3 perChannel = 1.0 - exp(-col * u.exposure);
    float3 hueKeep = col / peak * (1.0 - exp(-peak * u.exposure));
    col = mix(perChannel, hueKeep, 0.6);
    col = pow(col, float3(1.0 / 2.2));

    // Vignette + dither (kills banding in the dark gradients)
    float2 q = uv - 0.5;
    col *= 1.0 - 0.35 * dot(q, q) * 1.6;
    float2 px = uv * u.viewPixels;
    col += (hash21(px + fract(u.time) * 91.0) - 0.5) / 255.0;

    return float4(saturate(col), 1.0);
}
"""
}
