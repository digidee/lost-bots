// Tilted planetary rings with procedural bands and an analytic sphere shadow.

struct HaloUniforms {
    view_proj: mat4x4<f32>,
    center: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>, // xyz = alpha/night/time, w = planet theme
    cam_pos: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g : HaloUniforms;

struct VSOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) uv : vec2<f32>,
    @location(1) wpos : vec3<f32>,
};

@vertex
fn vs_main(@location(0) pos : vec3<f32>, @location(1) uv : vec2<f32>) -> VSOut {
    var o : VSOut;
    o.clip = g.view_proj * vec4<f32>(pos + g.center.xyz, 1.0);
    o.uv = uv;
    o.wpos = pos + g.center.xyz;
    return o;
}

fn ring_hash(x : f32) -> f32 {
    return fract(sin(x * 127.1 + 311.7) * 43758.5453);
}

fn moon_position(time: f32) -> vec3<f32> {
    let angle = time * 0.025 - radians(172.0);
    let orbit = vec3<f32>(cos(angle), 0.0, sin(angle));
    let tilt = radians(10.0);
    return vec3<f32>(orbit.x, orbit.y * cos(tilt) - orbit.z * sin(tilt), orbit.y * sin(tilt) + orbit.z * cos(tilt)) * 174.0;
}

@fragment
fn fs_main(i : VSOut) -> @location(0) vec4<f32> {
    let r = i.uv.x;
    let angle = i.uv.y * 6.2831853;
    let t = g.params.z;
    let orbit_angle = angle + t * mix(0.032, 0.012, r);
    let edge = smoothstep(0.0, 0.08, r) * (1.0 - smoothstep(0.90, 1.0, r));
    let broad = 0.52 + 0.48 * sin(r * 54.0 + sin(orbit_angle * 3.0) * 0.7);
    let fine = 0.5 + 0.5 * sin(r * 317.0 + ring_hash(floor(r * 83.0)) * 9.0);
    let dust = ring_hash(floor(r * 173.0) + floor(orbit_angle * 8.0));
    let bands = (0.30 + 0.70 * broad) * (0.58 + 0.42 * fine) * (0.76 + 0.24 * dust);
    let cassini = 1.0 - 0.97 * smoothstep(0.62, 0.625, r) * (1.0 - smoothstep(0.665, 0.67, r));

    let sun = normalize(g.sun_dir.xyz);
    let b = dot(i.wpos, sun);
    let axis_dist = length(i.wpos - sun * b);
    var shadow = select(1.0, mix(0.10, 1.0, smoothstep(63.2, 66.8, axis_dist)), b < 0.0);
    let to_moon = moon_position(t) - i.wpos;
    let proj = dot(to_moon, sun);
    var moon_shadow = 1.0;
    if proj > 0.0 {
        let perp = length(to_moon - sun * proj);
        moon_shadow = mix(0.28, 1.0, smoothstep(10.2, 12.8, perp));
    }
    shadow = shadow * moon_shadow;

    var palette = vec3<f32>(0.68, 0.78, 0.94);
    var sheen = vec3<f32>(0.82, 0.90, 1.0);
    if g.params.w > 0.5 && g.params.w < 1.5 {
        palette = vec3<f32>(0.54, 0.86, 0.96);
        sheen = vec3<f32>(0.72, 0.96, 1.0);
    } else if g.params.w > 1.5 && g.params.w < 2.5 {
        palette = vec3<f32>(0.76, 0.92, 1.0);
        palette = palette + vec3<f32>(0.12, 0.16, 0.18) * pow(max(sin(orbit_angle * 48.0 + r * 90.0), 0.0), 24.0);
        sheen = vec3<f32>(0.88, 0.98, 1.0);
    } else if g.params.w > 2.5 && g.params.w < 3.5 {
        palette = vec3<f32>(0.32, 0.22, 0.20);
        let thermal_dust = 1.0 - smoothstep(0.0, 0.38, r);
        palette = mix(palette, vec3<f32>(1.0, 0.44, 0.12), thermal_dust * (0.40 + 0.60 * dust));
        sheen = vec3<f32>(1.0, 0.44, 0.12);
    } else if g.params.w > 3.5 {
        palette = vec3<f32>(0.92, 0.72, 0.44);
        sheen = vec3<f32>(1.0, 0.84, 0.58);
    }
    palette = mix(palette, sheen, dust * 0.30);
    let view_dir = normalize(g.cam_pos.xyz - i.wpos);
    let mie = pow(max(dot(-view_dir, sun), 0.0), 6.0) * shadow;
    let crystal = step(0.985, ring_hash(floor(r * 521.0) + floor(orbit_angle * 19.0) + floor(t * 6.0)));
    let glint = crystal * shadow * edge * cassini;
    let color = palette * (0.52 + 0.48 * bands) * shadow + sheen * mie * 0.55 + sheen * glint * 0.22;
    let alpha = edge * cassini * bands * 0.42;
    if alpha < 0.003 {
        discard;
    }
    return vec4<f32>(color, alpha);
}
