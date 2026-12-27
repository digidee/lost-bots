// Aether Worlds — M21 volumetric sun-lit orbital cloud shell (r ≈ 74.5).
// Procedural 3-octave sin-noise clouds on the sphere direction, slow time
// drift, two-tap self-shadowing, sunset terminator, hidden in cutaway modes.

struct CloudUniforms {
    view_proj: mat4x4<f32>,
    center: vec4<f32>,    // xyz = planet center (galaxy frame), w = radius
    sun_dir: vec4<f32>,   // xyz = direction TOWARD sun
    params: vec4<f32>,    // x = alpha, y = night (0..1), z = time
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

@fragment
fn fs_main(i : VSOut) -> @location(0) vec4<f32> {
    let t = g.params.z * 0.02; // slow drift
    let p = i.nrm * 3.0 + vec3<f32>(t, t * 0.3, -t * 0.7);
    let sun = normalize(g.sun_dir.xyz);
    let density = cloud_fbm(p, t);
    if density <= 0.001 { discard; }
    let sun_density = cloud_fbm(p + sun * 0.14, t);
    let powder = 1.0 - exp(-density * 2.5);
    let shadow = exp(-sun_density * 2.2);
    let sd = dot(i.nrm, sun);
    let direct = clamp(max(sd, 0.0) * shadow + powder * 0.12, 0.0, 1.0);
    let night = g.params.y;
    var col : vec3<f32> = mix(vec3<f32>(0.42, 0.50, 0.66), vec3<f32>(1.0, 0.97, 0.92), direct);
    col = col * mix(1.0, 0.45, night);
    let terminator = exp(-sd * sd / 0.05) * (1.0 - night);
    col = mix(col, vec3<f32>(1.0, 0.62, 0.24), terminator * 0.42);
    let cam_d = length(g.cam_pos.xyz - g.center.xyz);
    let cloud_fade = smoothstep(95.0, 130.0, cam_d);
    let a = density * g.params.x * cloud_fade * mix(0.52, 0.30, night) * mix(0.85, 1.0, powder);
    return vec4<f32>(col, a);
}