// Half-resolution material-aware secondary tracing over the planet's height
// atlas: soft sun shadows, local AO, glossy reflections, and emissive GI.

struct RayUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>, // full width, full height, time, enabled
    temporal: vec4<f32>, // frame index, has history, unused, unused
}
@group(0) @binding(0) var<uniform> ru: RayUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var height_tex: texture_2d<f32>;
@group(0) @binding(4) var height_smp: sampler;
@group(0) @binding(5) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var history_tex: texture_2d<f32>;

const PI: f32 = 3.14159265358979;

fn moon_position(time: f32) -> vec3<f32> {
    let angle = time * 0.025 - radians(172.0);
    let orbit = vec3<f32>(cos(angle), 0.0, sin(angle));
    let tilt = radians(10.0);
    return vec3<f32>(orbit.x, orbit.y * cos(tilt) - orbit.z * sin(tilt), orbit.y * sin(tilt) + orbit.z * cos(tilt)) * 174.0;
}

fn sample_moonlight_glint(origin: vec3<f32>, n: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, time: f32) -> vec3<f32> {
    let moon_pos = moon_position(time);
    let to_moon = normalize(moon_pos - origin);
    let moon_above = smoothstep(0.0, 0.14, dot(n, to_moon));
    let night_weight = 1.0 - smoothstep(-0.08, 0.35, dot(n, sun));
    let glint = pow(max(dot(ray, to_moon), 0.0), 36.0);
    let b = dot(moon_pos, sun);
    let axis_dist = length(moon_pos - sun * b);
    let eclipse = select(1.0, smoothstep(61.5, 67.5, axis_dist), b < 0.0);
    let moon_col = mix(vec3<f32>(0.88, 0.28, 0.14), vec3<f32>(0.68, 0.80, 1.0), eclipse) * mix(0.11, 0.22, eclipse);
    return moon_col * glint * moon_above * night_weight;
}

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

fn atlas_uv(d: vec3<f32>) -> vec2<f32> {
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
    return vec2<f32>(face * 64.0 + clamp(u, 0.5, 63.5), clamp(v, 0.5, 63.5)) / vec2<f32>(384.0, 64.0);
}

fn terrain_radius(d: vec3<f32>) -> f32 {
    return 64.0 + textureLoad(height_tex, atlas_coord(d), 0).g * 255.0 * 0.85;
}

fn sample_moon_reflection(origin: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, time: f32) -> vec3<f32> {
    let center = moon_position(time);
    let oc = origin - center;
    let b = dot(oc, ray);
    let c = dot(oc, oc) - 11.5 * 11.5;
    let discriminant = b * b - c;
    if discriminant < 0.0 { return vec3<f32>(0.0); }
    let t = -b - sqrt(discriminant);
    if t <= 0.0 { return vec3<f32>(0.0); }
    let hit_n = normalize(origin + ray * t - center);
    let ndl = max(dot(hit_n, sun), 0.0);
    return vec3<f32>(0.82, 0.86, 0.94) * (0.04 + 0.34 * ndl);
}

fn biome_ring_color(theme: f32) -> vec3<f32> {
    if theme > 0.5 && theme < 1.5 { return vec3<f32>(0.58, 0.88, 0.98); }
    if theme > 1.5 && theme < 2.5 { return vec3<f32>(0.78, 0.93, 1.0); }
    if theme > 2.5 && theme < 3.5 { return vec3<f32>(0.95, 0.45, 0.16); }
    if theme > 3.5 { return vec3<f32>(0.94, 0.74, 0.46); }
    return vec3<f32>(0.75, 0.84, 0.96);
}

fn biome_sky_horizon(theme: f32) -> vec3<f32> {
    if theme > 0.5 && theme < 1.5 { return vec3<f32>(0.14, 0.40, 0.62); }
    if theme > 1.5 && theme < 2.5 { return vec3<f32>(0.28, 0.44, 0.64); }
    if theme > 2.5 && theme < 3.5 { return vec3<f32>(0.52, 0.28, 0.14); }
    if theme > 3.5 { return vec3<f32>(0.56, 0.44, 0.26); }
    return vec3<f32>(0.18, 0.34, 0.58);
}

fn sample_ring_reflection(origin: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, theme: f32) -> vec3<f32> {
    let ring_n = normalize(vec3<f32>(-0.371572, 0.834565, 0.406737));
    let denom = dot(ray, ring_n);
    if abs(denom) <= 0.001 {
        return vec3<f32>(0.0);
    }
    let t = -dot(origin, ring_n) / denom;
    if t <= 0.0 {
        return vec3<f32>(0.0);
    }
    let hit = origin + ray * t;
    let hr = length(hit);
    if hr <= 92.0 || hr >= 148.0 {
        return vec3<f32>(0.0);
    }
    let r = (hr - 92.0) / 56.0;
    let edge = smoothstep(0.0, 0.08, r) * (1.0 - smoothstep(0.90, 1.0, r));
    let cassini = 1.0 - smoothstep(0.61, 0.63, r) * (1.0 - smoothstep(0.66, 0.68, r));
    let bands = 0.52 + 0.32 * sin(r * 46.0) + 0.16 * sin(r * 118.0);
    let band_alpha = clamp(edge * cassini * bands, 0.0, 1.0);
    let b = dot(hit, sun);
    let axis_dist = length(hit - sun * b);
    let shadow = select(1.0, smoothstep(63.2, 66.8, axis_dist), b < 0.0);
    return biome_ring_color(theme) * band_alpha * shadow * 0.28;
}

fn sample_aurora_reflection(n: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, theme: f32, time: f32) -> vec3<f32> {
    if theme <= 1.5 || theme >= 2.5 { return vec3<f32>(0.0); }
    let sky_elev = clamp(dot(ray, n), 0.0, 1.0);
    let band = smoothstep(0.05, 0.35, sky_elev) * (1.0 - smoothstep(0.72, 0.98, sky_elev));
    let dir = normalize(ray);
    let azimuth = atan2(dir.z, dir.x);
    let wave = sin(azimuth * 7.0 + time * 0.65);
    let ribbon = pow(0.5 + 0.5 * sin(azimuth * 14.0 + wave * 2.8 + dir.y * 12.0 - time * 1.2), 2.4);
    let shimmer = 0.65 + 0.35 * sin(azimuth * 31.0 - time * 2.1);
    let polar = smoothstep(0.32, 0.72, max(abs(n.y), abs(dir.y)));
    let aurora_col = mix(vec3<f32>(0.08, 0.98, 0.54), vec3<f32>(0.52, 0.24, 1.0), 0.5 + 0.5 * sin(azimuth * 5.0 + time * 0.4));
    let daylight = smoothstep(-0.12, 0.32, dot(n, sun));
    let night_boost = mix(0.28, 0.14, daylight);
    return aurora_col * ribbon * shimmer * polar * band * night_boost;
}

fn sample_volcanic_sky_glow(n: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, theme: f32, time: f32) -> vec3<f32> {
    if theme <= 2.5 || theme >= 3.5 { return vec3<f32>(0.0); }
    let sky_elev = clamp(dot(ray, n), 0.0, 1.0);
    let horizon_band = pow(1.0 - sky_elev, 2.2) * smoothstep(0.0, 0.14, sky_elev + 0.05);
    let dir = normalize(ray);
    let azimuth = atan2(dir.z, dir.x);
    let pulse = 0.72 + 0.28 * sin(azimuth * 9.0 + dir.y * 8.0 - time * 1.4);
    let ember_col = mix(vec3<f32>(1.0, 0.34, 0.06), vec3<f32>(1.0, 0.62, 0.16), 0.5 + 0.5 * sin(azimuth * 4.0 + time * 0.5));
    let daylight = smoothstep(-0.12, 0.32, dot(n, sun));
    let intensity = mix(0.24, 0.12, daylight);
    return ember_col * horizon_band * pulse * intensity;
}

fn sample_arid_solar_shimmer(n: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, theme: f32, time: f32) -> vec3<f32> {
    if theme <= 3.5 { return vec3<f32>(0.0); }
    let daylight = smoothstep(-0.08, 0.35, dot(n, sun));
    let sky_elev = clamp(dot(ray, n), 0.0, 1.0);
    let mirage = pow(1.0 - sky_elev, 3.0) * smoothstep(0.0, 0.12, sky_elev + 0.04);
    let dir = normalize(ray);
    let azimuth = atan2(dir.z, dir.x);
    let shimmer = 0.75 + 0.25 * sin(azimuth * 12.0 + dir.y * 16.0 - time * 1.9);
    return vec3<f32>(1.0, 0.78, 0.38) * mirage * shimmer * daylight * 0.16;
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let full_size = vec2<u32>(ru.params.xy);
    let half_size = max(vec2<u32>(full_size / 2u), vec2<u32>(1u));
    if id.x >= half_size.x || id.y >= half_size.y { return; }
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(half_size);
    let depth = textureLoad(depth_tex, vec2<i32>(uv * vec2<f32>(full_size)), 0);
    if depth >= 0.9995 || ru.params.w < 0.5 {
        textureStore(out_tex, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let far = ru.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let world_far = far.xyz / far.w;
    let dir = normalize(world_far - ru.cam_pos.xyz);
    let view_z = (0.5 * 18000.0) / max(18000.0 - depth * (18000.0 - 0.5), 0.001);
    let p = ru.cam_pos.xyz + dir * view_z;
    let ign = fract(52.9829189 * fract(dot(vec2<f32>(id.xy), vec2<f32>(0.06711056, 0.00583715)) + ru.temporal.x * 0.61803399));
    let jitter = ign * PI * 2.0;
    let atlas_meta = textureLoad(height_tex, atlas_coord(p), 0);
    let discovered = atlas_meta.r;
    let mat_class = atlas_meta.b;
    if discovered < 0.5 {
        textureStore(out_tex, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let view_dir = normalize(ru.cam_pos.xyz - p);
    let n = normalize(p);
    let height_above_terrain = length(p) - terrain_radius(p);
    let is_entity = smoothstep(0.10, 0.28, height_above_terrain);

    // Exponential sun march: nearby blockers give contact shadows while distant
    // clearance produces a softer penumbra.
    var min_clearance = 1000.0;
    let sun_origin = p + n * 0.18;
    let sun = normalize(ru.sun_dir.xyz);
    let sun_visible = smoothstep(0.02, 0.14, dot(n, sun));
    for (var i = 0; i < 12; i = i + 1) {
        let distance = 0.14 + 0.08 * fract(jitter) + 0.5 + 0.35 * (pow(1.32, f32(i)) - 1.0) / 0.32;
        let q = sun_origin + sun * distance;
        let clearance = (length(q) - terrain_radius(q)) / max(distance, 0.5);
        min_clearance = min(min_clearance, clearance);
    }
    let rt_height_shadow = clamp(0.42 + min_clearance * 0.12, 0.42, 1.0);

    // Four IGN-jittered depth-buffer samples catch entity contact shadows on flat ground.
    var contact_shadow = 1.0;
    let contact_origin = p + n * 0.04;
    let contact_distances = array<f32, 4>(0.12, 0.28, 0.50, 0.80);
    if sun_visible > 0.01 {
        for (var i = 0; i < 4; i = i + 1) {
            let q = contact_origin + sun * contact_distances[i] * (0.85 + 0.30 * ign);
            let clip = ru.view_proj * vec4<f32>(q, 1.0);
            if clip.w > 0.001 {
                let ray_d = clip.z / clip.w;
                let ray_z = (0.5 * 18000.0) / max(18000.0 - ray_d * (18000.0 - 0.5), 0.001);
                let sample_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
                if all(sample_uv >= vec2<f32>(0.0)) && all(sample_uv <= vec2<f32>(1.0)) {
                    let sample_pixel = clamp(vec2<i32>(sample_uv * vec2<f32>(full_size)), vec2<i32>(0), vec2<i32>(full_size) - vec2<i32>(1));
                    let sample_d = textureLoad(depth_tex, sample_pixel, 0);
                    let sample_z = (0.5 * 18000.0) / max(18000.0 - sample_d * (18000.0 - 0.5), 0.001);
                    let depth_delta = ray_z - sample_z;
                    if sample_d < 0.9995 && depth_delta > 0.06 && depth_delta < 1.2 {
                        let occlusion = 1.0 - smoothstep(0.06, 1.2, depth_delta);
                        contact_shadow = min(contact_shadow, 1.0 - 0.45 * occlusion);
                    }
                }
            }
        }
    }
    contact_shadow = mix(1.0, contact_shadow, sun_visible);
    let rt_shadow = rt_height_shadow * contact_shadow;

    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.99);
    let t1 = normalize(cross(n, helper));
    let t2 = normalize(cross(n, t1));
    var crevice_occlusion = 0.0;
    var diffuse_gi = vec3<f32>(0.0);
    var emissive_hdr_gi = vec3<f32>(0.0);
    for (var i = 0; i < 6; i = i + 1) {
        let angle = f32(i) * PI / 3.0 + jitter;
        let tangent = t1 * cos(angle) + t2 * sin(angle);
        let neighbor = normalize(p + tangent * 1.1);
        let elevation = terrain_radius(neighbor) - length(p);
        crevice_occlusion = crevice_occlusion + clamp(elevation / 1.1, 0.0, 1.0);
        let neighbor_discovered = textureLoad(height_tex, atlas_coord(neighbor), 0).r >= 0.5;
        let neighbor_sun = max(dot(neighbor, sun), 0.0);
        if neighbor_discovered && elevation > -0.25 {
            let clip = ru.view_proj * vec4<f32>(neighbor * terrain_radius(neighbor), 1.0);
            let n_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            if clip.w > 0.001 && all(n_uv > vec2<f32>(0.01)) && all(n_uv < vec2<f32>(0.99)) {
                let raw_hdr = textureSampleLevel(hdr_tex, height_smp, n_uv, 0.0).rgb;
                if neighbor_sun > 0.05 {
                    let bounced = min(raw_hdr, vec3<f32>(1.6));
                    diffuse_gi = diffuse_gi + bounced * neighbor_sun * (0.35 + 0.65 * clamp(elevation / 1.1, 0.0, 1.0));
                }
                let excess = min(max(raw_hdr - vec3<f32>(0.85), vec3<f32>(0.0)), vec3<f32>(2.4));
                emissive_hdr_gi = emissive_hdr_gi + excess * (0.55 + 0.45 * clamp(elevation / 1.1, 0.0, 1.0));
            }
        }
    }
    diffuse_gi = clamp(diffuse_gi / 6.0 * 0.12, vec3<f32>(0.0), vec3<f32>(0.18));
    emissive_hdr_gi = clamp(emissive_hdr_gi / 6.0 * 0.16, vec3<f32>(0.0), vec3<f32>(0.22));
    let rt_ao = clamp(1.0 - (crevice_occlusion / 6.0) * 0.38, 0.62, 1.0);

    var gloss = 0.14;
    var tint = vec3<f32>(0.55, 0.62, 0.58);
    if mat_class > 0.20 && mat_class < 0.50 {
        gloss = 0.85;
        tint = vec3<f32>(0.35, 0.72, 1.0);
    } else if mat_class >= 0.50 && mat_class < 0.85 {
        gloss = 0.72;
        tint = vec3<f32>(0.65, 0.85, 1.0);
    } else if mat_class >= 0.85 {
        gloss = 0.25;
        tint = vec3<f32>(1.0, 0.55, 0.28);
    }
    if ru.temporal.z > 2.5 && ru.temporal.z < 3.5 && mat_class <= 0.20 && is_entity < 0.2 {
        gloss = 0.34;
        tint = vec3<f32>(0.78, 0.56, 0.44);
    }
    if ru.temporal.z > 3.5 && mat_class <= 0.20 && is_entity < 0.2 {
        gloss = 0.24;
        tint = vec3<f32>(0.96, 0.78, 0.48);
    }
    if ru.temporal.z > 0.5 && ru.temporal.z < 1.5 && mat_class > 0.20 && mat_class < 0.50 && is_entity < 0.2 {
        let caustic_a = sin(dot(p, vec3<f32>(2.4, 0.9, 1.9)) - ru.params.z * 2.1);
        let caustic_b = cos(dot(p, vec3<f32>(-1.7, 2.2, 1.5)) + ru.params.z * 1.7);
        let caustic = pow(0.5 + 0.5 * caustic_a * caustic_b, 2.0);
        tint = mix(tint, vec3<f32>(0.24, 0.92, 0.96), caustic * 0.42);
    }
    gloss = mix(gloss, 0.78, is_entity);
    tint = mix(tint, vec3<f32>(0.85, 0.90, 0.96), is_entity);

    if mat_class <= 0.20 && is_entity < 0.2
        && (ru.temporal.z < 2.5 || ru.temporal.z > 3.5) {
        let elev = (length(p) - 68.25) / 0.85;
        if elev >= -0.1 && elev < 1.15 {
            let coord = atlas_coord(p);
            let face_min = i32(coord.x / 64) * 64;
            let offsets = array<vec2<i32>, 4>(
                vec2<i32>(1, 0), vec2<i32>(-1, 0),
                vec2<i32>(0, 1), vec2<i32>(0, -1)
            );
            var adjacent_water = 0.0;
            for (var ni = 0; ni < 4; ni = ni + 1) {
                let neighbor_coord = clamp(coord + offsets[ni], vec2<i32>(face_min, 0), vec2<i32>(face_min + 63, 63));
                let neighbor = textureLoad(height_tex, neighbor_coord, 0);
                adjacent_water = max(adjacent_water, select(0.0, 1.0, neighbor.r >= 0.5 && neighbor.g <= 5.0 / 255.0));
            }
            let wet_shore = (1.0 - smoothstep(0.0, 1.15, max(elev, 0.0))) * adjacent_water;
            gloss = mix(gloss, 0.58, wet_shore);
            tint = mix(tint, vec3<f32>(0.68, 0.80, 0.88), wet_shore * 0.5);
        }
    }

    var refl_n = n;
    if mat_class > 0.20 && mat_class < 0.50 && is_entity < 0.2 {
        let wave_a = sin(dot(p, vec3<f32>(1.15, 0.45, 0.85)) - ru.params.z * 1.6);
        let wave_b = cos(dot(p, vec3<f32>(-0.75, 0.90, 1.10)) + ru.params.z * 1.2);
        refl_n = normalize(n + (t1 * wave_a + t2 * wave_b) * 0.032);
    } else if mat_class >= 0.85 && is_entity < 0.2 {
        let heat_a = sin(dot(p, vec3<f32>(1.80, 0.65, 1.35)) - ru.params.z * 2.2);
        let heat_b = cos(dot(p, vec3<f32>(-1.25, 1.10, 1.65)) + ru.params.z * 1.8);
        refl_n = normalize(n + (t1 * heat_a + t2 * heat_b) * 0.022);
    }

    var ray = reflect(-view_dir, refl_n);
    if dot(ray, n) < 0.05 { ray = n; }
    let origin = p + n * 0.16;
    var hit = false;
    var hit_distance = 0.45;
    var prev_distance = 0.0;
    for (var i = 0; i < 14; i = i + 1) {
        let distance = 0.45 * (pow(1.24, f32(i)) - 1.0) / 0.24;
        let q = origin + ray * distance;
        if length(q) < terrain_radius(q) {
            let mid = 0.5 * (prev_distance + distance);
            let mid_q = origin + ray * mid;
            hit = true;
            hit_distance = select(0.5 * (mid + distance), mid, length(mid_q) < terrain_radius(mid_q));
            break;
        }
        prev_distance = distance;
    }
    var reflection = tint * 0.012;
    if hit {
        let clip = ru.view_proj * vec4<f32>(origin + ray * hit_distance, 1.0);
        let hit_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if all(hit_uv > vec2<f32>(0.01)) && all(hit_uv < vec2<f32>(0.99)) {
            let hit_pixel = clamp(vec2<i32>(hit_uv * vec2<f32>(full_size)), vec2<i32>(0), vec2<i32>(full_size) - vec2<i32>(1));
            let reflected = min(textureLoad(hdr_tex, hit_pixel, 0).rgb, vec3<f32>(2.2));
            reflection = reflected * tint;
        } else {
            reflection = tint * max(dot(ray, sun), 0.0) * 0.08;
        }
    } else {
        let daylight = smoothstep(-0.12, 0.32, dot(n, sun));
        let sky_gradient = clamp(dot(ray, n), 0.0, 1.0);
        let sky = mix(biome_sky_horizon(ru.temporal.z), vec3<f32>(0.05, 0.11, 0.24), sky_gradient);
        let skylight = sky * daylight * 0.10 + vec3<f32>(0.012) * (1.0 - daylight);
        let sun_glint = vec3<f32>(1.0, 0.88, 0.68) * pow(max(dot(ray, sun), 0.0), 28.0) * daylight * 0.24;
        reflection = (skylight + sun_glint + sample_ring_reflection(origin, ray, sun, ru.temporal.z) + sample_moon_reflection(origin, ray, sun, ru.params.z) + sample_aurora_reflection(n, ray, sun, ru.temporal.z, ru.params.z) + sample_volcanic_sky_glow(n, ray, sun, ru.temporal.z, ru.params.z) + sample_arid_solar_shimmer(n, ray, sun, ru.temporal.z, ru.params.z) + sample_moonlight_glint(origin, n, ray, sun, ru.params.z)) * tint;
        if gloss >= 0.30 {
            let ssr_distances = array<f32, 6>(0.45, 0.95, 1.65, 2.60, 3.90, 5.60);
            for (var si = 0; si < 6; si = si + 1) {
                let q = origin + ray * ssr_distances[si] * (0.88 + 0.24 * ign);
                let clip = ru.view_proj * vec4<f32>(q, 1.0);
                if clip.w > 0.001 {
                    let ray_d = clip.z / clip.w;
                    let ray_z = (0.5 * 18000.0) / max(18000.0 - ray_d * (18000.0 - 0.5), 0.001);
                    let ssr_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
                    if all(ssr_uv > vec2<f32>(0.015)) && all(ssr_uv < vec2<f32>(0.985)) {
                        let ssr_pixel = clamp(vec2<i32>(ssr_uv * vec2<f32>(full_size)), vec2<i32>(0), vec2<i32>(full_size) - vec2<i32>(1));
                        let sample_d = textureLoad(depth_tex, ssr_pixel, 0);
                        let sample_z = (0.5 * 18000.0) / max(18000.0 - sample_d * (18000.0 - 0.5), 0.001);
                        let depth_delta = ray_z - sample_z;
                        if sample_d < 0.9995 && depth_delta > 0.08 && depth_delta < 1.35 {
                            let edge = min(min(ssr_uv.x, 1.0 - ssr_uv.x), min(ssr_uv.y, 1.0 - ssr_uv.y));
                            let ssr_weight = smoothstep(0.015, 0.09, edge) * (1.0 - smoothstep(0.08, 1.35, depth_delta) * 0.45);
                            let reflected = min(textureLoad(hdr_tex, ssr_pixel, 0).rgb, vec3<f32>(2.2));
                            reflection = mix(reflection, reflected * tint, ssr_weight * 0.78);
                            break;
                        }
                    }
                }
            }
        }
    }
    let fresnel = 0.06 + 0.94 * pow(1.0 - max(dot(n, view_dir), 0.0), 5.0);
    reflection = reflection * gloss * mix(0.20, 0.85, fresnel);
    reflection = clamp(reflection, vec3<f32>(0.0), vec3<f32>(0.55));

    var emissive_gi = vec3<f32>(0.0);
    for (var i = 0; i < 8; i = i + 1) {
        let angle = f32(i) * PI * 0.25;
        let tangent = t1 * cos(angle) + t2 * sin(angle);
        for (var r = 0; r < 2; r = r + 1) {
            let radius = select(1.2, 2.5, r == 1);
            let neighbor = textureSampleLevel(height_tex, height_smp, atlas_uv(normalize(p + tangent * radius)), 0.0);
            if neighbor.r >= 0.5 {
                let attenuation = 1.0 / (radius * radius);
                if neighbor.b > 0.85 {
                    emissive_gi = emissive_gi + vec3<f32>(1.0, 0.32, 0.05) * attenuation * 0.065;
                } else if neighbor.a > 0.55 && neighbor.a < 0.85 {
                    emissive_gi = emissive_gi + vec3<f32>(0.95, 0.18, 0.65) * attenuation * 0.045;
                } else if neighbor.a > 0.20 && neighbor.a <= 0.55 {
                    emissive_gi = emissive_gi + vec3<f32>(0.15, 0.85, 1.0) * attenuation * 0.045;
                }
            }
        }
    }
    emissive_gi = clamp(emissive_gi, vec3<f32>(0.0), vec3<f32>(0.38));
    let current = vec4<f32>(reflection + emissive_gi + diffuse_gi + emissive_hdr_gi, clamp(rt_shadow * rt_ao, 0.35, 1.0));
    var final_val = current;
    let prev_clip = ru.prev_view_proj * vec4<f32>(p, 1.0);
    if ru.temporal.y > 0.5 && prev_clip.w > 0.001 {
        let prev_uv = vec2<f32>(prev_clip.x / prev_clip.w * 0.5 + 0.5, 0.5 - prev_clip.y / prev_clip.w * 0.5);
        if all(prev_uv > vec2<f32>(0.01)) && all(prev_uv < vec2<f32>(0.99)) {
            let prev = textureSampleLevel(history_tex, height_smp, prev_uv, 0.0);
            let prev_clamped = clamp(prev, current * 0.65 - vec4<f32>(0.05), current * 1.35 + vec4<f32>(0.05));
            final_val = mix(current, prev_clamped, 0.72);
        }
    }
    textureStore(out_tex, vec2<i32>(id.xy), final_val);
}
