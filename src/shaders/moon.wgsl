// Milestone 56: biome-tinted sunlit exosphere limb over M55 regolith.

struct HaloUniforms {
    view_proj: mat4x4<f32>,
    center: vec4<f32>,    // xyz = moon world position, w = moon radius (11.5)
    sun_dir: vec4<f32>,   // xyz = direction TOWARD sun
    params: vec4<f32>,    // xyz = alpha/night/time, w = planet theme
    cam_pos: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g : HaloUniforms;

struct VSOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) nrm : vec3<f32>,
    @location(1) wpos : vec3<f32>,
};

@vertex
fn vs_main(@location(0) pos : vec3<f32>, @location(1) uv : vec2<f32>) -> VSOut {
    var o : VSOut;
    let w = g.center.xyz + pos * g.center.w;
    o.clip = g.view_proj * vec4<f32>(w, 1.0);
    o.nrm = pos;
    o.wpos = w;
    return o;
}

fn hash_float(p : vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453123);
}

fn hash_vec3(p : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        hash_float(p + vec3<f32>(0.0, 17.0, 43.0)),
        hash_float(p + vec3<f32>(31.0, 7.0, 19.0)),
        hash_float(p + vec3<f32>(53.0, 61.0, 11.0))
    );
}

fn value_noise(p : vec3<f32>) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(hash_float(cell + vec3<f32>(0.0, 0.0, 0.0)),
                hash_float(cell + vec3<f32>(1.0, 0.0, 0.0)), u.x);
    let b = mix(hash_float(cell + vec3<f32>(0.0, 1.0, 0.0)),
                hash_float(cell + vec3<f32>(1.0, 1.0, 0.0)), u.x);
    let c = mix(hash_float(cell + vec3<f32>(0.0, 0.0, 1.0)),
                hash_float(cell + vec3<f32>(1.0, 0.0, 1.0)), u.x);
    let d = mix(hash_float(cell + vec3<f32>(0.0, 1.0, 1.0)),
                hash_float(cell + vec3<f32>(1.0, 1.0, 1.0)), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

fn fbm3(p : vec3<f32>) -> f32 {
    var sum = 0.0;
    var amplitude = 0.52;
    var q = p;
    for (var octave = 0; octave < 4; octave++) {
        sum = sum + value_noise(q) * amplitude;
        q = q * 2.03 + vec3<f32>(7.1, 3.7, 5.3);
        amplitude = amplitude * 0.49;
    }
    return sum;
}

fn ring_shadow_factor(wpos : vec3<f32>, sun : vec3<f32>) -> f32 {
    let ring_n = normalize(vec3<f32>(-0.371572, 0.834565, 0.406737));
    let denom = dot(sun, ring_n);
    if abs(denom) < 0.001 {
        return 1.0;
    }
    let t = -dot(wpos, ring_n) / denom;
    if t <= 0.0 {
        return 1.0;
    }
    let hit = wpos + sun * t;
    let hr = length(hit);
    if hr <= 92.0 || hr >= 148.0 {
        return 1.0;
    }
    let r = (hr - 92.0) / 56.0;
    let edge = smoothstep(0.0, 0.08, r) * (1.0 - smoothstep(0.90, 1.0, r));
    let cassini = 1.0 - smoothstep(0.61, 0.63, r) * (1.0 - smoothstep(0.66, 0.68, r));
    let bands = 0.52 + 0.32 * sin(r * 46.0) + 0.16 * sin(r * 118.0);
    return 1.0 - clamp(edge * cassini * bands * 0.46, 0.0, 0.46);
}

// Return crater height in x and its gradient in the unit-sphere tangent plane.
// Each hash cell contributes one circular bowl and a narrow raised rim.
fn crater_field(p : vec3<f32>, scale : f32) -> vec4<f32> {
    let q = p * scale;
    let cell = floor(q);
    var height = 0.0;
    var gradient = vec3<f32>(0.0);
    for (var x = -1; x <= 1; x++) {
        for (var y = -1; y <= 1; y++) {
            for (var z = -1; z <= 1; z++) {
                let offset = vec3<f32>(f32(x), f32(y), f32(z));
                let id = cell + offset;
                let random = hash_vec3(id);
                let center = id + vec3<f32>(0.12) + random * 0.76;
                let delta = q - center;
                let distance = length(delta);
                let radius = mix(0.20, 0.46, random.z);
                let r = distance / radius;
                if (r < 1.65) {
                    let bowl_s = 1.0 - smoothstep(0.0, 1.0, r);
                    let rim = exp(-16.0 * (r - 1.0) * (r - 1.0));
                    let edge_fade = 1.0 - smoothstep(1.15, 1.65, r);
                    let h = (-0.58 * bowl_s + 0.24 * rim) * edge_fade;
                    let bowl_derivative = 3.48 * r * (1.0 - r);
                    let rim_derivative = -7.68 * (r - 1.0) * rim;
                    let dh = (bowl_derivative + rim_derivative) * edge_fade / max(distance, 0.0001);
                    height = height + h;
                    gradient = gradient + delta * dh;
                }
            }
        }
    }
    return vec4<f32>(height, gradient);
}

@fragment
fn fs_main(i : VSOut) -> @location(0) vec4<f32> {
    let n = normalize(i.nrm);
    let sun = normalize(g.sun_dir.xyz);
    let terrain = fbm3(n * 3.2 + vec3<f32>(2.4));
    let highlands = smoothstep(0.43, 0.70, terrain);
    let broad_craters = crater_field(n, 7.5);
    let fine_craters = crater_field(n, 15.0);
    let crater_height = broad_craters.x * 0.72 + fine_craters.x * 0.38;
    let surface_gradient = (broad_craters.yzw * 7.5 * 0.72 + fine_craters.yzw * 15.0 * 0.38);
    let bumped_n = normalize(n - surface_gradient * 0.085);

    var regolith = vec3<f32>(0.64, 0.69, 0.78);
    if (g.params.w > 0.5 && g.params.w < 1.5) {
        regolith = vec3<f32>(0.59, 0.68, 0.80);
    } else if (g.params.w > 1.5 && g.params.w < 2.5) {
        regolith = vec3<f32>(0.72, 0.84, 0.96);
    } else if (g.params.w > 2.5 && g.params.w < 3.5) {
        let sulfur = smoothstep(0.46, 0.72, terrain);
        regolith = mix(vec3<f32>(0.42, 0.34, 0.27), vec3<f32>(0.76, 0.63, 0.25), sulfur);
    } else if (g.params.w > 3.5) {
        regolith = vec3<f32>(0.74, 0.59, 0.41);
    }
    let albedo = mix(0.31, 0.91, highlands) * (0.90 + crater_height * 0.34);
    let surface = regolith * albedo * (0.94 + 0.06 * value_noise(n * 42.0));

    let direct = max(dot(bumped_n, sun), 0.0);
    let b = dot(i.wpos, sun);
    var shadow = 1.0;
    if (b < 0.0) {
        let axis_dist = length(i.wpos - sun * b);
        shadow = smoothstep(63.2, 66.8, axis_dist);
    }
    let planet_dir = normalize(-i.wpos);
    let planetshine = max(dot(bumped_n, planet_dir), 0.0) * (1.0 - smoothstep(-0.08, 0.24, dot(n, sun)));
    let view_dir = normalize(g.cam_pos.xyz - i.wpos);
    let eclipse = shadow * ring_shadow_factor(i.wpos, sun);
    let blood_tint = vec3<f32>(0.58, 0.17, 0.065);
    let blood_eclipse = (1.0 - eclipse) * (0.28 + 0.72 * max(dot(bumped_n, sun), 0.0));
    let eclipse_rim = pow(1.0 - max(dot(n, view_dir), 0.0), 3.6) * (1.0 - eclipse) * 0.24;
    let limb = pow(1.0 - max(dot(n, view_dir), 0.0), 3.4) * smoothstep(-0.08, 0.35, dot(n, sun)) * eclipse * 0.22;
    let backlit_rim = pow(1.0 - max(dot(n, view_dir), 0.0), 4.2) * (0.28 + 0.72 * pow(max(dot(-view_dir, sun), 0.0), 2.0)) * eclipse * 0.36;
    let magma_noise = fbm3(n * 7.2 + vec3<f32>(1.7, -2.3, 0.9));
    let caldera = smoothstep(0.64, 0.82, magma_noise) * smoothstep(-0.08, -0.34, broad_craters.x)
        * select(0.0, 1.0, g.params.w > 2.5 && g.params.w < 3.5);
    let pulse = 0.82 + 0.18 * sin(g.params.z * 1.4 + magma_noise * 12.0);
    let magma_glow = vec3<f32>(1.0, 0.34, 0.06) * caldera * pulse * mix(0.85, 0.32, direct * eclipse);
    let stripe = pow(1.0 - abs(sin(n.x * 16.0 + n.z * 11.0 + terrain * 5.5)), 12.0);
    let south_belt = smoothstep(0.10, -0.55, n.y) * select(0.0, 1.0, g.params.w > 1.5 && g.params.w < 2.5);
    let cryo_rift = vec3<f32>(0.24, 0.82, 1.0) * stripe * south_belt * 0.28;
    var color = surface * (direct * eclipse + vec3<f32>(0.10, 0.15, 0.24) * planetshine) + regolith * limb
        + mix(regolith, vec3<f32>(0.92, 0.84, 0.72), 0.45) * backlit_rim;
    color += surface * blood_tint * blood_eclipse * 0.55 + blood_tint * eclipse_rim + magma_glow + cryo_rift;
    return vec4<f32>(color, 1.0);
}
