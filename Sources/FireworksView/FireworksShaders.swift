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

// Shared layouts. They must match the structs in FireworksPipeline and FireworksSimulation.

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
    float  bloomStrength;
    float  smoke;         // 0…1 amount of lingering smoke
    float  exposure;
    float  flashCount;
    float  pad0;
};

struct SmokeUniforms {
    float2 viewUnits;
    float2 wind;          // how fast the smoke drifts (noise cells per second)
    float  time;
    float  pad0;
    float  pad1;
    float  pad2;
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

// Particle simulation (compute)
//
// The particles live on the GPU in two lists. Every frame, `updateParticles` moves the particles of
// the last frame, and `spawnParticles` takes the ones that the CPU made. Both append every survivor to the
// other list, with the instance that draws it, and they append the sparks that a particle sheds, the stars
// that it splits into and the pops that it dies with. The order of a list does not matter, because the
// particles are drawn additively. `finishParticles` then makes the arguments of the indirect draw and of
// the next update.

struct Particle {
    float4 posPrev;     // xy: position, zw: position last frame (units)
    float4 velAgeLife;  // xy: velocity (units/s), z: age (s), w: life (s)
    float4 colorSize;   // xyz: HDR linear color, w: core radius (units)
    float4 motion;      // x: drag, y: gravity factor, z: twinkle depth, w: twinkle or strobe rate
    float4 shedding;    // x: phase, y: sparks shed per second, z: progress to the next spark, w: mean life of those sparks
    float4 splitting;   // xyz: color of the stars it splits into, w: age at which it splits (negative: never)
    uint4  meta;        // x: kind, y: flags
};

struct SimulationUniforms {
    float dt;
    float gravity;          // on the stars, already multiplied by the burst scale
    float burstScale;
    float floorY;           // particles below this die
    float minX;             // particles outside minX...maxX die
    float maxX;
    uint  seed;
    uint  capacity;         // the most particles in a list
    uint  readIndex;        // the list of the last frame
    uint  writeIndex;       // the list of this frame
    uint  spawnCount;
    uint  threadgroupSize;  // of updateParticles
};

struct DrawArguments {
    uint vertexCount;
    uint instanceCount;
    uint vertexStart;
    uint baseInstance;
};

#define KIND_STAR  0u
#define KIND_SPARK 1u
#define KIND_FLASH 2u

#define FLAG_COOLING 1u
#define FLAG_STROBE  2u
#define FLAG_CRACKLE 4u

// Particles that are shed stop when the list is nearly full.
#define SHED_HEADROOM 2000u

static uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

struct Rng {
    uint state;

    // Uniform from 0 up to, but not including, 1.
    float next() {
        state = pcgHash(state);
        return float(state >> 8) * (1.0 / 16777216.0);
    }

    float range(float low, float high) {
        return low + (high - low) * next();
    }

    float2 unitDisc() {
        float angle = next() * 6.2831853;
        float radius = sqrt(next());
        return float2(cos(angle), sin(angle)) * radius;
    }
};

static Particle makeParticle(uint kind, float2 pos, float2 vel, float3 color, float life, float drag, float size,
                             float gravity, uint flags, float twinkle, float rate, float phase) {
    Particle p;
    p.posPrev = float4(pos, pos);
    p.velAgeLife = float4(vel, 0.0, life);
    p.colorSize = float4(color, size);
    p.motion = float4(drag, gravity, twinkle, rate);
    p.shedding = float4(phase, 0.0, 0.0, 0.6);
    p.splitting = float4(0.0, 0.0, 0.0, -1.0);
    p.meta = uint4(kind, flags, 0u, 0u);
    return p;
}

// What a particle looks like at its age.
static ParticleInstance makeInstance(const thread Particle &p) {
    const float3 ember = float3(0.90, 0.144, 0.0225);

    float age = p.velAgeLife.z;
    float fraction = age / p.velAgeLife.w;
    float3 color = p.colorSize.rgb;
    float radius = p.colorSize.w;
    float rate = p.motion.w;
    float phase = p.shedding.x;
    uint flags = p.meta.y;
    float brightness;
    float halo;

    if (p.meta.x == KIND_STAR) {
        float attack = min(1.0, age * 28.0);
        float decay = fraction < 0.62 ? 1.0 : pow((1.0 - fraction) / 0.38, 1.6);
        brightness = attack * decay;
        // A star is white-hot when it ignites.
        float hot = exp(-age * 7.5);
        color = color * (1.0 + 0.25 * hot) + 0.7 * hot;
        radius *= 1.0 + 0.45 * hot;
        if ((flags & FLAG_COOLING) != 0u) {
            color = mix(color, ember, smoothstep(0.45, 1.0, fraction));
        }
        if ((flags & FLAG_STROBE) != 0u) {
            float blink = fract(age * rate + phase);
            brightness *= blink < 0.26 ? 2.8 : 0.03;
        }
        halo = 0.4;
    } else if (p.meta.x == KIND_SPARK) {
        float remaining = 1.0 - fraction;
        brightness = min(1.0, age * 40.0) * remaining * sqrt(remaining);
        if ((flags & FLAG_COOLING) != 0u) {
            color = mix(color, ember, smoothstep(0.25, 1.0, fraction));
        }
        halo = 0.18;
    } else {
        float remaining = 1.0 - fraction;
        brightness = remaining * remaining;
        radius *= 0.5 + 0.9 * fraction;
        halo = 1.0;
    }

    float twinkle = p.motion.z;
    if (twinkle > 0.0) {
        brightness *= 1.0 - twinkle * (0.5 + 0.5 * sin(age * rate + phase));
    }

    ParticleInstance instance;
    instance.p0 = p.posPrev.zw;
    instance.p1 = p.posPrev.xy;
    instance.color = float4(color * brightness, 1.0);
    instance.radius = radius;
    instance.halo = halo;
    instance.pad = float2(0.0);
    return instance;
}

struct Simulation {
    constant SimulationUniforms &u;
    device Particle *output;
    device ParticleInstance *instances;
    device atomic_uint *counts;
    Rng rng;

    // Adds a particle to the list of this frame, unless the list is full.
    void emit(const thread Particle &p) {
        uint index = atomic_fetch_add_explicit(&counts[u.writeIndex], 1u, memory_order_relaxed);
        if (index < u.capacity) {
            output[index] = p;
            instances[index] = makeInstance(p);
        }
    }

    // Moves a particle by one step of time: drag, gravity and the new position.
    void integrate(thread Particle &p) {
        float dt = u.dt;
        float2 velocity = p.velAgeLife.xy * exp(-p.motion.x * dt);
        velocity.y -= u.gravity * p.motion.y * dt;
        float2 previous = p.posPrev.xy;
        float2 position = previous + velocity * dt;
        p.posPrev = float4(position, previous);
        p.velAgeLife = float4(velocity, p.velAgeLife.z + dt, p.velAgeLife.w);
    }

    // Adds a particle that this frame made. It takes its first step right away, so it is as old as the particles that were already there.
    void emitChild(Particle p) {
        integrate(p);
        emit(p);
    }

    // A spark that breaks off a burning star.
    void shed(const thread Particle &p) {
        float2 pos = p.posPrev.xy;
        float2 prev = p.posPrev.zw;
        float2 position = prev + (pos - prev) * rng.next();
        float2 velocity = p.velAgeLife.xy * 0.06 + rng.unitDisc() * (0.05 * u.burstScale);
        uint flags = p.meta.y & ~(FLAG_STROBE | FLAG_CRACKLE);
        float life = p.shedding.w * rng.range(0.6, 1.4);
        float rate = rng.range(50.0, 130.0);
        float phase = rng.range(0.0, 6.28);
        emitChild(makeParticle(KIND_SPARK, position, velocity, p.colorSize.rgb * 0.55, life, 1.3, p.colorSize.w * 0.42, 1.0, flags, 0.55, rate, phase));
    }

    // A crossette star breaks into four stars.
    void split(const thread Particle &p) {
        float2 position = p.posPrev.xy;
        float baseAngle = rng.range(0.0, 1.5707964);
        float speed = 0.34 * u.burstScale;
        for (int i = 0; i < 4; i++) {
            float angle = baseAngle + float(i) * 1.5707964;
            float2 direction = float2(cos(angle), sin(angle));
            float2 velocity = p.velAgeLife.xy * 0.3 + direction * speed * rng.range(0.9, 1.1);
            float life = rng.range(0.85, 1.15);
            float rate = rng.range(30.0, 60.0);
            float phase = rng.range(0.0, 6.28);
            Particle star = makeParticle(KIND_STAR, position, velocity, p.splitting.rgb, life, 2.4, p.colorSize.w * 0.9, 1.0, 0u, 0.25, rate, phase);
            star.shedding.y = 14.0;
            star.shedding.w = 0.4;
            emitChild(star);
        }
        emitChild(makeParticle(KIND_FLASH, position, float2(0.0), float3(3.0, 2.85, 2.7), 0.10, 0.0, 0.016 * u.burstScale, 0.0, 0u, 0.0, 0.0, 0.0));
    }

    // The pop of a star that dies.
    void crackle(float2 position) {
        emitChild(makeParticle(KIND_FLASH, position, float2(0.0), float3(4.0, 3.8, 3.4), 0.09, 0.0, 0.011 * u.burstScale, 0.0, 0u, 0.0, 0.0, 0.0));
        for (int i = 0; i < 5; i++) {
            float angle = rng.range(0.0, 6.2832);
            float2 velocity = float2(cos(angle), sin(angle)) * rng.range(0.12, 0.42) * u.burstScale;
            float life = rng.range(0.18, 0.4);
            float phase = rng.range(0.0, 6.28);
            emitChild(makeParticle(KIND_SPARK, position, velocity, float3(2.2, 1.87, 1.32), life, 3.0, 0.0022, 1.0, 0u, 0.4, 90.0, phase));
        }
    }

    // Moves a particle by one step, and adds it to the list of this frame when it survives.
    void advance(Particle p) {
        float dt = u.dt;
        float age = p.velAgeLife.z + dt;
        if (age >= p.velAgeLife.w) {
            if ((p.meta.y & FLAG_CRACKLE) != 0u) {
                crackle(p.posPrev.xy);
            }
            return;
        }

        integrate(p);
        float2 position = p.posPrev.xy;

        float shedRate = p.shedding.y;
        if (shedRate > 0.0 && atomic_load_explicit(&counts[u.writeIndex], memory_order_relaxed) < u.capacity - SHED_HEADROOM) {
            float progress = p.shedding.z + shedRate * dt;
            for (uint i = 0u; i < 8u && progress >= 1.0; i++) {
                progress -= 1.0;
                shed(p);
            }
            p.shedding.z = progress;
        }

        if (p.splitting.w > 0.0 && age >= p.splitting.w) {
            split(p);
            return;
        }

        if (position.y < u.floorY || position.x < u.minX || position.x > u.maxX) {
            return;
        }

        emit(p);
    }
};

kernel void updateParticles(constant SimulationUniforms &u [[buffer(0)]],
                            device const Particle *input [[buffer(1)]],
                            device Particle *output [[buffer(2)]],
                            device ParticleInstance *instances [[buffer(3)]],
                            device atomic_uint *counts [[buffer(4)]],
                            uint gid [[thread_position_in_grid]]) {
    uint count = min(atomic_load_explicit(&counts[u.readIndex], memory_order_relaxed), u.capacity);
    if (gid >= count) { return; }

    Simulation simulation { u, output, instances, counts, Rng { pcgHash(u.seed + gid * 2654435769u) } };
    simulation.advance(input[gid]);
}

kernel void spawnParticles(constant SimulationUniforms &u [[buffer(0)]],
                           device const Particle *spawns [[buffer(1)]],
                           device Particle *output [[buffer(2)]],
                           device ParticleInstance *instances [[buffer(3)]],
                           device atomic_uint *counts [[buffer(4)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= u.spawnCount) { return; }

    Simulation simulation { u, output, instances, counts, Rng { pcgHash((u.seed ^ 2779126227u) + gid * 2654435769u) } };
    simulation.advance(spawns[gid]);
}

// One thread: closes the list of this frame, and prepares the draw and the next update.
kernel void finishParticles(constant SimulationUniforms &u [[buffer(0)]],
                            device atomic_uint *counts [[buffer(4)]],
                            device DrawArguments *draw [[buffer(5)]],
                            device uint *dispatch [[buffer(6)]]) {
    uint count = min(atomic_load_explicit(&counts[u.writeIndex], memory_order_relaxed), u.capacity);
    atomic_store_explicit(&counts[u.writeIndex], count, memory_order_relaxed);
    // The list of the last frame is used up, so the next frame can fill it.
    atomic_store_explicit(&counts[u.readIndex], 0u, memory_order_relaxed);

    draw->vertexCount = 4u;
    draw->instanceCount = count;
    draw->vertexStart = 0u;
    draw->baseInstance = 0u;

    dispatch[0] = (count + u.threadgroupSize - 1u) / u.threadgroupSize;
    dispatch[1] = 1u;
    dispatch[2] = 1u;
}

// Persistence (frame fade, which makes the motion trails)

fragment float4 fadeFragment(FSOut in [[stage_in]],
                             constant float &persistence [[buffer(0)]]) {
    // Blend: dst = dst * sourceAlpha, so alpha is the persistence factor.
    return float4(0.0, 0.0, 0.0, persistence);
}

// Bloom (dual-filter style down/up sampling)
//
// These are compute kernels, so one compute encoder runs every level. A render pass for each level costs far more CPU time.

kernel void bloomDown(texture2d<float> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(dst.get_width(), dst.get_height());
    if (any(gid >= size)) { return; }

    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(size);
    float2 t = 1.0 / float2(src.get_width(), src.get_height());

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
    dst.write(float4(min(col, float3(32.0)), 1.0), gid);
}

// dst = base + the blurred up-sampling of src. The base is the level above src.
kernel void bloomUp(texture2d<float> src [[texture(0)]],
                    texture2d<float> base [[texture(1)]],
                    texture2d<float, access::write> dst [[texture(2)]],
                    constant float &weight [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(dst.get_width(), dst.get_height());
    if (any(gid >= size)) { return; }

    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(size);
    float2 t = 1.0 / float2(src.get_width(), src.get_height());

    float3 col = src.sample(smp, uv).rgb * 4.0;
    col += src.sample(smp, uv + t * float2(-1,  0)).rgb * 2.0;
    col += src.sample(smp, uv + t * float2( 1,  0)).rgb * 2.0;
    col += src.sample(smp, uv + t * float2( 0, -1)).rgb * 2.0;
    col += src.sample(smp, uv + t * float2( 0,  1)).rgb * 2.0;
    col += src.sample(smp, uv + t * float2(-1, -1)).rgb;
    col += src.sample(smp, uv + t * float2( 1, -1)).rgb;
    col += src.sample(smp, uv + t * float2(-1,  1)).rgb;
    col += src.sample(smp, uv + t * float2( 1,  1)).rgb;
    dst.write(float4(base.read(gid).rgb + col * (weight / 16.0), 1.0), gid);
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

// Smoke
//
// The shape of the smoke is a noise that drifts so slowly (a thousandth of a noise cell per frame) that it is made
// every few frames, for every pixel, into a texture. How much smoke there is and how it is lit still change every
// frame, in the composite.

kernel void smokeDensity(constant SmokeUniforms &u [[buffer(0)]],
                         texture2d<float, access::write> field [[texture(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(field.get_width(), field.get_height());
    if (any(gid >= size)) { return; }

    float2 uv = (float2(gid) + 0.5) / float2(size);
    float2 wp = float2(uv.x * u.viewUnits.x, (1.0 - uv.y) * u.viewUnits.y);
    float skyH = saturate(wp.y / u.viewUnits.y);

    float2 sp = wp * float2(1.9, 1.5) + u.wind * u.time;
    float dens = fbm(sp + 0.35 * fbm(sp * 1.7 - u.time * 0.02));
    dens = smoothstep(0.38, 0.85, dens) * mix(1.0, 0.45, skyH);
    field.write(float4(dens, 0.0, 0.0, 0.0), gid);
}

// Composite

struct CompositeCtx {
    constant CompositeUniforms &u;
    constant float4 *flashPos;     // xy position, z radius
    constant float4 *flashColor;   // rgb premultiplied by intensity
    texture2d<float> scene;
    texture2d<float> bloom;        // widest-reaching bloom (half res, all levels)
    texture2d<float> wide;         // very blurry (1/8 res) — used to light smoke
    texture2d<float> smokeField;   // the shape of the smoke, one value for every pixel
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

    // Only one cell in seven has a star, so most pixels stop here.
    float present = step(0.86, hash21(g + 91.7));
    if (present == 0.0) { return float3(0.0); }

    float2 h = hash22(g);
    float2 center = (g + 0.15 + 0.7 * h) * cell;
    float2 offset = px - center;
    float d2 = dot(offset, offset);
    // A star fades with exp(-0.9 d^2): beyond 5 pixels it is below 1e-9, which no screen can show.
    if (d2 > 25.0) { return float3(0.0); }

    float mag = pow(hash21(g + 3.3), 5.0);
    float tw = 0.65 + 0.35 * sin(c.u.time * (1.5 + 3.0 * h.x) + h.y * 40.0);
    float s = exp(-d2 * 0.9) * (0.25 + 1.6 * mag) * tw;
    float3 tint = mix(float3(0.7, 0.8, 1.0), float3(1.0, 0.9, 0.75), hash21(g + 7.7));
    return tint * s * 0.55 * smoothstep(0.0, 0.25, skyH);
}

// The whole backdrop: night sky, stars, lit smoke and the fireworks themselves.
static float3 shadeWorld(thread const CompositeCtx &c, float2 wp, uint2 pixel) {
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
    if (c.u.smoke > 0.0) {
        col += c.smokeField.read(pixel).r * c.u.smoke * (wideL * 1.5 + light * 0.28);
    }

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
                                  texture2d<float> wide  [[texture(2)]],
                                  texture2d<float> smokeField [[texture(3)]]) {
    CompositeCtx ctx { u, flashPos, flashColor, scene, bloom, wide, smokeField };

    float2 uv = in.uv;
    float2 wp = float2(uv.x * u.viewUnits.x, (1.0 - uv.y) * u.viewUnits.y);
    float3 col = shadeWorld(ctx, wp, uint2(in.position.xy));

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
