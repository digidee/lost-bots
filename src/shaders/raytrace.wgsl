// Half-resolution secondary diffuse/reflection tracing over the planet's
// height atlas. One exponential ray march resolves terrain occlusion and a
// direct-sun/sky second-bounce radiance estimate without requiring a G-buffer.

struct RayUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>, // full width, full height, time, enabled
}
@group(0) @binding(0) var<uniform> ru: RayUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var height_tex: texture_2d<f32>;
@group(0) @binding(4) var height_smp: sampler;
@group(0) @binding(5) var out_tex: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265358979;

fn atlas_coord(d: vec3<f32>) -> vec2<i32> {
    let nd = normalize(d);
    let ad = abs(nd);
    var face = 0.0;
    var major = nd.y;
    var u_axis = vec3<f32>(0.0, 0.0, 1.0);
    var v_axis = vec3<f32>(1.0, 0.0, 0.0);
    if ad.x >= ad.y && ad.x >= ad.z {
        major = nd.x;
        if nd.x > 0.0 { face = 2.0; u_axis = vec3<f32>(0.0, 1.0, 0.0); v_axis = vec3<f32>(0.0, 0.0, 1.0); }
        else { face = 3.0; u_axis = vec3<f32>(0.0, 0.0, 1.0); v_axis = vec3<f32>(0.0, 1.0, 0.0); }
    } else if ad.y >= ad.z {
        major = nd.y;
        if nd.y > 0.0 { face = 0.0; u_axis = vec3<f32>(1.0, 0.0, 0.0); v_axis = vec3<f32>(0.0, 0.0, 1.0); }
        else { face = 1.0; u_axis = vec3<f32>(0.0, 0.0, 1.0); v_axis = vec3<f32>(1.0, 0.0, 0.0); }
    } else {
        major = nd.z;
        if nd.z > 0.0 { face = 4.0; u_axis = vec3<f32>(1.0, 0.0, 0.0); v_axis = vec3<f32>(0.0, 1.0, 0.0); }
        else { face = 5.0; u_axis = vec3<f32>(0.0, 0.0, 1.0); v_axis = vec3<f32>(0.0, 1.0, 0.0); }
    }
    let inv = 1.0 / max(abs(major), 0.00001);
    let u = (atan(dot(nd, u_axis) * inv) / (PI * 0.25) + 1.0) * 32.0;
    let v = (atan(dot(nd, v_axis) * inv) / (PI * 0.25) + 1.0) * 32.0;
    return vec2<i32>(i32(face * 64.0 + clamp(u, 0.0, 63.0)), i32(clamp(v, 0.0, 63.0)));
}

fn terrain_radius(d: vec3<f32>) -> f32 {
    return 64.0 + textureLoad(height_tex, atlas_coord(d), 0).g * 255.0 * 0.85;
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let full_size = vec2<u32>(ru.params.xy);
    let half_size = max(vec2<u32>(full_size / 2u), vec2<u32>(1u));
    if id.x >= half_size.x || id.y >= half_size.y { return; }
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(half_size);
    let depth = textureLoad(depth_tex, vec2<i32>(uv * vec2<f32>(full_size)), 0);
    if depth >= 0.9995 || ru.params.w < 0.5 {
        textureStore(out_tex, vec2<i32>(id.xy), vec4<f32>(0.0));
        return;
    }
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let far = ru.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let world_far = far.xyz / far.w;
    let dir = normalize(world_far - ru.cam_pos.xyz);
    let view_z = (0.5 * 18000.0) / max(18000.0 - depth * (18000.0 - 0.5), 0.001);
    let p = ru.cam_pos.xyz + dir * view_z;
    let view_dir = normalize(ru.cam_pos.xyz - p);
    let up = normalize(p);
    let n = up;
    var ray = reflect(-view_dir, n);
    if dot(ray, n) < 0.05 { ray = n; }
    let origin = p + n * 0.16;
    var hit = false;
    var hit_distance = 0.45;
    for (var i = 0; i < 14; i = i + 1) {
        let distance = 0.45 * (pow(1.24, f32(i)) - 1.0) / 0.24;
        let q = origin + ray * distance;
        if length(q) < terrain_radius(q) {
            hit = true;
            hit_distance = distance;
            break;
        }
    }
    let sun = normalize(ru.sun_dir.xyz);
    var second_bounce = vec3<f32>(0.012, 0.020, 0.038);
    second_bounce = second_bounce + vec3<f32>(1.0, 0.85, 0.65) * max(dot(ray, sun), 0.0) * 0.22;
    if hit {
        let clip = ru.view_proj * vec4<f32>(origin + ray * hit_distance, 1.0);
        let hit_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (all(hit_uv > vec2<f32>(0.01)) && all(hit_uv < vec2<f32>(0.99))) {
            let hit_pixel = clamp(vec2<i32>(hit_uv * vec2<f32>(full_size)), vec2<i32>(0), vec2<i32>(full_size) - vec2<i32>(1));
            let reflected = min(textureLoad(hdr_tex, hit_pixel, 0).rgb, vec3<f32>(2.0));
            second_bounce = mix(second_bounce, reflected, 0.60) * 0.75;
        } else {
            second_bounce *= vec3<f32>(0.20, 0.24, 0.22);
        }
    }
    let fresnel = 0.06 + 0.94 * pow(1.0 - max(dot(n, view_dir), 0.0), 5.0);
    textureStore(out_tex, vec2<i32>(id.xy), vec4<f32>(second_bounce * mix(0.10, 0.35, fresnel), 1.0));
}
