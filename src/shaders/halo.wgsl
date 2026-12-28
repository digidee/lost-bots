// Aether Worlds — M50 double-layer atmospheric corona: broad Fresnel limb
// plus a soft outer Rayleigh skirt on a focused voxel planet shell.

struct HaloUniforms {
    view_proj: mat4x4<f32>,
    center: vec4<f32>,    // xyz = planet center (galaxy frame), w = radius
    sun_dir: vec4<f32>,   // xyz = direction TOWARD sun
    params: vec4<f32>,    // x = alpha, y = night (0..1)
    cam_pos: vec4<f32>,   // xyz = camera eye
};

@group(0) @binding(0) var<uniform> g : HaloUniforms;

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

@fragment
fn fs_main(i : VSOut) -> @location(0) vec4<f32> {
    let view_dir = normalize(g.cam_pos.xyz - i.wpos);
    let n = normalize(i.nrm);
    let sun = normalize(g.sun_dir.xyz);
    let sd = dot(n, sun);
    let twilight = exp(-pow(sd * 4.8, 2.0));
    let term = exp(-sd * sd / 0.10);
    var day_limb = vec3<f32>(0.32, 0.56, 1.08);
    if (g.params.w > 0.5 && g.params.w < 1.5) {
        day_limb = vec3<f32>(0.22, 0.72, 1.05);
    } else if (g.params.w > 1.5 && g.params.w < 2.5) {
        day_limb = vec3<f32>(0.36, 0.78, 1.15);
    } else if (g.params.w > 2.5 && g.params.w < 3.5) {
        day_limb = vec3<f32>(1.05, 0.42, 0.14);
    } else if (g.params.w > 3.5) {
        day_limb = vec3<f32>(0.95, 0.68, 0.36);
    }
    let night_limb = vec3<f32>(0.16, 0.24, 0.44);
    let gold = vec3<f32>(1.0, 0.54, 0.18);
    let local_night = smoothstep(0.18, -0.18, sd);
    var col : vec3<f32> = mix(day_limb, night_limb, local_night);
    col = col + gold * twilight * (0.44 + term * 0.26);
    let ndv = abs(dot(n, view_dir));
    let outer_feather = smoothstep(0.0, 0.34, ndv);
    let fres = pow(1.0 - ndv, 2.6);
    let outer_fres = pow(1.0 - ndv, 5.0);
    let outer_limb = mix(day_limb, vec3<f32>(0.025, 0.055, 0.22), local_night);
    let mie = pow(max(dot(-view_dir, sun), 0.0), 10.0) * 0.55;
    col = col + vec3<f32>(1.0, 0.72, 0.32) * mie * fres;
    var aurora_term = vec3<f32>(0.0);
    if (g.params.w > 1.5 && g.params.w < 2.5) {
        let azimuth = atan2(n.z, n.x);
        let wave = sin(azimuth * 7.0 + g.params.z * 0.65);
        let ribbon = pow(0.5 + 0.5 * sin(azimuth * 14.0 + wave * 2.8 + n.y * 12.0 - g.params.z * 1.2), 2.4);
        let shimmer = 0.65 + 0.35 * sin(azimuth * 31.0 - g.params.z * 2.1);
        let polar = smoothstep(0.42, 0.78, abs(n.y));
        let aurora = mix(vec3<f32>(0.08, 0.98, 0.54), vec3<f32>(0.52, 0.24, 1.0),
            0.5 + 0.5 * sin(azimuth * 5.0 + g.params.z * 0.4));
        aurora_term = aurora * ribbon * polar * pow(fres, 0.75) * shimmer * (0.42 + 0.55 * g.params.y);
    } else if (g.params.w > 2.5 && g.params.w < 3.5) {
        aurora_term = aurora_term + vec3<f32>(1.0, 0.36, 0.10) * outer_fres * 0.24 * (0.6 + 0.4 * local_night);
    }
    return vec4<f32>((col * fres + outer_limb * outer_fres * 0.34 + aurora_term) * outer_feather * g.params.x, 1.0);
}