// Aether Worlds - M73 biome-tinted volumetric cloud shell with bounded Mie
// silver-lining and warm terminator scatter (r = 76.8).
// Procedural 3-octave sin-noise clouds on the sphere direction, slow time

struct CloudUniforms {
    view_proj: mat4x4<f32>,
    center: vec4<f32>,    // xyz = planet center (galaxy frame), w = radius
    sun_dir: vec4<f32>,   // xyz = direction TOWARD sun
    params: vec4<f32>,    // x = alpha, y = night (0..1), z = time, w = biome
    cam_pos: vec4<f32>,   // xyz = camera eye
};

@group(0) @binding(0) var<uniform> g : CloudUniforms;

struct VSOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) nrm : vec3<f32>,
    @location(1) wpos : vec3<f32>,
};

@vertex
fn vs_main(@location(0) pos : vec3<f32>) -> VSOut {
    var o : VSOut;
    let w = g.center.xyz + pos * g.center.w;
    o.clip = g.view_proj * vec4<f32>(w, 1.0);
    o.nrm = normalize(pos);
    o.wpos = w;
    return o;
}

fn cloud_fbm(p : vec3<f32>, t : f32) -> f32 {
    // 3-octave sin noise, domain-warped: patchy drifting cloud cells.
    let n = sin(p.x * 1.7 + sin(p.y * 2.3)) * 0.5 + 0.5;
    let m = sin(p.y * 1.3 + sin(p.z * 2.9 + t)) * 0.5 + 0.5;
    let k = sin(p.z * 2.1 + sin(p.x * 1.9 - t)) * 0.5 + 0.5;
    return smoothstep(0.30, 0.62, n * m * k);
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

@fragment
fn fs_main(i : VSOut) -> @location(0) vec4<f32> {
    let t = g.params.z * 0.02; // slow drift
    let p = i.nrm * 3.0 + vec3<f32>(t, t * 0.3, -t * 0.7);
    let sun = normalize(g.sun_dir.xyz);
    let shear = vec3<f32>(i.nrm.y * 1.35, -t * 1.15, i.nrm.x * 0.85);
    let wisp_density = cloud_fbm(p * 2.15 + shear, -t * 1.3);
    let base_density = clamp(cloud_fbm(p, t) * 0.72 + wisp_density * 0.42, 0.0, 1.0);
    if base_density <= 0.001 { discard; }
    let theme = g.params.w;
    var density = base_density;
    if theme >= 2.5 && theme < 3.5 {
        density = smoothstep(0.18, 0.72, density) * 0.75;
    }
    let sun_density = cloud_fbm(p + sun * 0.14, t);
    let powder = 1.0 - exp(-density * 2.5);
    let shadow = exp(-sun_density * 2.2);
    let sd = dot(i.nrm, sun);
    let view_dir = normalize(g.cam_pos.xyz - i.wpos);
    let ring_shadow = ring_shadow_factor(i.wpos - g.center.xyz, sun);
    let local_night = smoothstep(0.18, -0.18, sd);
    let direct = clamp(max(sd, 0.0) * shadow * ring_shadow + powder * 0.12, 0.0, 1.0);
    let night = g.params.y;
    var col : vec3<f32> = mix(vec3<f32>(0.42, 0.50, 0.66), vec3<f32>(1.0, 0.97, 0.92), direct);
    col = col * mix(1.0, 0.45, night);
    let silver = pow(max(dot(-view_dir, sun), 0.0), 8.0) * (1.0 - local_night) * ring_shadow * 0.28;
    col = col + vec3<f32>(1.0, 0.91, 0.72) * silver * (1.0 - powder * 0.65);
    let twilight = exp(-pow(sd * 4.5, 2.0));
    col = mix(col, vec3<f32>(1.0, 0.56, 0.34), twilight * 0.44);
    let cam_d = length(g.cam_pos.xyz - g.center.xyz);
    let cloud_fade = smoothstep(95.0, 145.0, cam_d);
    var a = density * g.params.x * cloud_fade * mix(0.66, 0.38, night) * mix(0.85, 1.0, powder);
    if theme >= 1.5 && theme < 2.5 {
        col *= vec3<f32>(0.88, 0.96, 1.04);
        let aurora = mix(vec3<f32>(0.08, 0.98, 0.54), vec3<f32>(0.52, 0.24, 1.0), 0.5 + 0.5 * sin(i.nrm.x * 5.0 + i.nrm.z * 7.0));
        col += aurora * smoothstep(0.35, 0.78, abs(i.nrm.y)) * (0.25 + 0.75 * local_night) * 0.22;
    } else if theme >= 2.5 && theme < 3.5 {
        col = mix(col, mix(vec3<f32>(0.16, 0.14, 0.13), vec3<f32>(0.48, 0.31, 0.18), direct), 0.72);
        col += vec3<f32>(1.0, 0.36, 0.08) * (0.35 + 0.65 * local_night) * 0.26;
        a *= 0.65;
    } else if theme > 3.5 {
        col *= vec3<f32>(1.06, 0.96, 0.76);
        a *= 0.55;
    }
    a = min(a, 0.46);
    return vec4<f32>(col, a);
}