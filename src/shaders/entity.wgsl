// Aether Worlds — instanced entity pipeline (bots + buildings).
// Per-instance: model matrix, base color (rgb + visor flag), emissive rgb.
// M7: the Global uniform is a prefix-compatible subset of the scene buffer.
// M8: entities ride the SAME exact tangent-sphere wrap as the voxels
// (curve.yzw = planet centre, curve.x = wrap strength) and hand off via
// params.x = voxel_fade alpha (no dither).
// M13: sRGB -> linear conversion of instance colors + emissive RGB actually
// reaches the fragment stage (was reading e.emissive.a == 0 -> washed out).

struct Global {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    light_view_proj_far: mat4x4<f32>,
    sun_dir: vec4<f32>,
    focus: vec4<f32>,
    params: vec4<f32>,    // x = voxel_fade (LOD handoff), y = night 0..1
    curve: vec4<f32>,     // x = cutaway mode, yzw = slice direction
    // Prefix-compatible continuation of the scene Uniforms struct —
    // entity.wgsl only reads `era_tint` (M19 Pass B era light tint); the
    // rest keeps byte offsets exact.
    model_offset: vec4<f32>,
    lights: array<vec4<f32>, 16>,
    light_colors: array<vec4<f32>, 16>,
    cam_pos: vec4<f32>,
    era_tint: vec4<f32>,   // rgb = planetary era light tint (M19 Pass B)
};

struct EInst {
    model : mat4x4<f32>,
    color : vec4<f32>,    // rgb base, a = glow strength
    emissive : vec4<f32>, // rgb emissive
    anim : vec4<f32>,     // x = pose (0 none, 1 idle .. 7 bomber), y = phase
};

@group(0) @binding(0) var<uniform> g : Global;
@group(0) @binding(1) var<storage, read> inst : array<EInst>;
@group(0) @binding(2) var fog_atlas : texture_2d<f32>;
@group(0) @binding(3) var fog_sampler : sampler;
@group(0) @binding(4) var shadow_map : texture_depth_2d_array;
@group(0) @binding(5) var ibl_cube : texture_cube<f32>;
@group(0) @binding(6) var ibl_sampler : sampler;

// Matches voxel::PLANET_R and voxel::LAYER_H in the Rust world.
const BASE_R : f32 = 64.0;
const STEP_R : f32 = 0.85;

struct VSIn {
    @location(0) pos      : vec3<f32>,
    @location(1) color    : vec3<f32>,
    @location(2) normal   : vec3<f32>,
    @location(3) emissive : f32,
    @location(4) aux      : f32,
};

struct VSOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) color    : vec3<f32>,
    @location(1) nrm      : vec3<f32>,
    @location(2) emissive : vec3<f32>,
    @location(3) wpos     : vec3<f32>,
    @location(4) space    : f32,
    @location(5) pbr      : vec2<f32>,
    @location(6) lp       : vec4<f32>,
    @location(7) lp_far   : vec4<f32>,
    @location(8) local_pos : vec3<f32>,
    @location(9) local_n   : vec3<f32>,
    @location(10) axis_x   : vec3<f32>,
    @location(11) axis_y   : vec3<f32>,
    @location(12) axis_z   : vec3<f32>,
    @location(13) detail_mask : f32,
    @location(14) hologram  : f32,
};

// M11: NO wrap — entity model matrices already place every part on the
// true 360° sphere (tile_frame: translation + Y->normal rotation).

// Small, allocation-free skeletal-style deformation in each model's local
// frame. The seven authored bot poses share this silhouette-aware rig: opposed
// lower limbs swing while walking, role equipment moves during skills and
// special actions, and the whole shell tumbles when falling. No bones, CPU
// vertex writes, or allocations.
struct LocalVertex {
    pos: vec3<f32>,
    normal: vec3<f32>,
}

fn rig_rotate_x(p: vec3<f32>, normal: vec3<f32>, pivot: f32, angle: f32, weight: f32) -> LocalVertex {
    let a = angle * weight;
    let c = cos(a);
    let s = sin(a);
    let center = vec3<f32>(0.0, pivot, 0.0);
    let y = p.y - pivot;
    let rotated = center + vec3<f32>(p.x, c * y - s * p.z, s * y + c * p.z);
    return LocalVertex(mix(p, rotated, weight), vec3<f32>(normal.x, c * normal.y - s * normal.z, s * normal.y + c * normal.z));
}

fn rig_rotate_y(p: vec3<f32>, normal: vec3<f32>, angle: f32, weight: f32) -> LocalVertex {
    let a = angle * weight;
    let c = cos(a);
    let s = sin(a);
    let rotated = vec3<f32>(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
    return LocalVertex(mix(p, rotated, weight), vec3<f32>(c * normal.x + s * normal.z, normal.y, -s * normal.x + c * normal.z));
}

fn rig_rotate_z(p: vec3<f32>, normal: vec3<f32>, angle: f32, weight: f32) -> LocalVertex {
    let a = angle * weight;
    let c = cos(a);
    let s = sin(a);
    let rotated = vec3<f32>(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
    return LocalVertex(mix(p, rotated, weight), vec3<f32>(c * normal.x - s * normal.y, s * normal.x + c * normal.y, normal.z));
}

fn animate_local(p: vec3<f32>, normal: vec3<f32>, pose: f32, phase: f32) -> LocalVertex {
    if (pose < 0.5) {
        return LocalVertex(p, normal);
    }
    var q = p;
    var n = normal;
    if (pose < 1.5) {
        let chest = smoothstep(0.30, 0.42, p.y) * (1.0 - smoothstep(0.58, 0.65, p.y));
        q.y = q.y + sin(phase * 2.2) * 0.012 * chest;
        let head = smoothstep(0.64, 0.72, p.y);
        let turned = rig_rotate_y(q, n, sin(phase * 0.65) * 0.10, head);
        q = turned.pos;
        n = turned.normal;
    } else if (pose < 2.5) {
        let wave = sin(phase * 9.0);
        if (p.y < 0.28 && abs(p.x) > 0.06) {
            let hip = 1.0 - smoothstep(0.20, 0.28, p.y);
            let stepped = rig_rotate_x(q, n, 0.28, sign(p.x) * wave * 0.65, hip);
            q = stepped.pos;
            n = stepped.normal;
        }
        if (abs(p.x) > 0.20 && p.y > 0.22 && p.y < 0.60) {
            let shoulder = 1.0 - smoothstep(0.48, 0.56, p.y);
            let swung = rig_rotate_x(q, n, 0.56, -sign(p.x) * wave * 0.55, shoulder);
            q = swung.pos;
            n = swung.normal;
        }
        let torso = smoothstep(0.18, 0.32, p.y);
        q.y = q.y + abs(wave) * 0.028 * torso;
        let twisted = rig_rotate_y(q, n, sin(phase * 9.0) * 0.07, smoothstep(0.22, 0.42, p.y));
        q = twisted.pos;
        n = twisted.normal;
        let leaned = rig_rotate_x(q, n, 0.0, 0.105, smoothstep(0.05, 0.32, p.y));
        q = leaned.pos;
        n = leaned.normal;
        q.y = q.y + sin(phase * 9.0 + 0.6) * 0.012 * smoothstep(0.64, 0.78, p.y);
    } else if (pose < 3.5) {
        if (abs(p.x) > 0.18 && p.y >= 0.22 && p.y <= 0.60) {
            let shoulder = 1.0 - smoothstep(0.48, 0.56, p.y);
            let worked = rig_rotate_x(q, n, 0.56, -0.25 + sin(phase * 10.0) * 0.28, shoulder);
            q = worked.pos;
            n = worked.normal;
        }
        let nodded = rig_rotate_x(q, n, 0.64, 0.08 + sin(phase * 10.0) * 0.05, smoothstep(0.64, 0.74, p.y));
        q = nodded.pos;
        n = nodded.normal;
    } else if (pose < 4.5) {
        let wave = sin(phase * 5.0);
        if (p.y < 0.28 && abs(p.x) > 0.06) {
            let flailed = rig_rotate_x(q, n, 0.28, sign(p.x) * wave * 0.75, 1.0 - smoothstep(0.20, 0.28, p.y));
            q = flailed.pos;
            n = flailed.normal;
        }
        if (abs(p.x) > 0.20 && p.y > 0.22 && p.y < 0.60) {
            let flailed = rig_rotate_x(q, n, 0.56, -sign(p.x) * wave * 0.85, 1.0 - smoothstep(0.48, 0.56, p.y));
            q = flailed.pos;
            n = flailed.normal;
        }
        let tilted = rig_rotate_z(q, n, 0.30 + 0.20 * wave, 1.0);
        q = tilted.pos;
        n = tilted.normal;
    } else if (pose < 5.5) {
        if (p.y < 0.28 && abs(p.x) > 0.06) {
            q.x = q.x + sign(p.x) * 0.035 * (1.0 - smoothstep(0.20, 0.28, p.y));
        }
        if (abs(p.x) > 0.20 && p.y > 0.24) {
            let waved = rig_rotate_x(q, n, 0.56, sign(p.x) * (0.40 + sin(phase * 4.5) * 0.55), 1.0 - smoothstep(0.48, 0.56, p.y));
            q = waved.pos;
            n = waved.normal;
        }
    } else if (pose < 6.5) {
        if (p.y < 0.28 && abs(p.x) > 0.06) {
            let dangled = rig_rotate_x(q, n, 0.28, 0.20 + sin(phase * 3.0) * 0.12, 1.0 - smoothstep(0.20, 0.28, p.y));
            q = dangled.pos;
            n = dangled.normal;
        }
        if (p.y > 0.78) {
            let spun = rig_rotate_y(q, n, phase * 18.0, smoothstep(0.78, 0.84, p.y));
            q = spun.pos;
            n = spun.normal;
        }
        q.x = q.x + sin(phase * 2.0) * 0.025;
        q.z = q.z + cos(phase * 1.7) * 0.018;
    } else {
        let pulse = 0.5 + 0.5 * sin(phase * 16.0);
        q.y = p.y * (1.0 - 0.08 * pulse);
        q.x = q.x + sin(phase * 28.0) * 0.012;
    }
    return LocalVertex(q, n);
}

@vertex
fn vs_main(@builtin(instance_index) ii : u32, i : VSIn) -> VSOut {
    let e = inst[ii];
    var o : VSOut;
    let local = animate_local(i.pos, i.normal, e.anim.x, e.anim.y);
    let wp = (e.model * vec4<f32>(local.pos, 1.0)).xyz;
    o.clip = g.view_proj * vec4<f32>(wp, 1.0);
    let world = vec4<f32>(wp, 1.0);
    o.lp = g.light_view_proj * world;
    o.lp_far = g.light_view_proj_far * world;
    // Bit 15 distinguishes packed Blender PBR from legacy cube aux values.
    var fixed = i.aux >= 0.5;
    var metallic = 0.20;
    var roughness = 0.45;
    if i.aux >= 32768.0 {
        let p = u32(round(i.aux));
        fixed = (p & 1u) != 0u;
        metallic = f32((p >> 1u) & 127u) / 127.0;
        roughness = max(f32((p >> 8u) & 127u) / 127.0, 0.08);
    }
    // M13: sRGB -> linear so the bold palette survives the HDR pipeline.
    let lin = pow(max(e.color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
    o.color = select(i.color * lin, i.color, fixed);
    o.pbr = vec2<f32>(metallic, roughness);
    o.nrm = normalize(mat3x3<f32>(e.model[0].xyz, e.model[1].xyz, e.model[2].xyz) * local.normal);
    // M13 + Blender GLB: per-vertex emissive uses the vertex RGB so glowing
    // visors, crystals, furnaces, and lanterns emit true colored HDR bloom.
    o.emissive = e.emissive.rgb + i.color * i.emissive * 1.65;
    o.wpos = wp;
    o.space = e.emissive.a;
    o.local_pos = local.pos;
    o.local_n = normalize(local.normal);
    o.axis_x = normalize(e.model[0].xyz);
    o.axis_y = normalize(e.model[1].xyz);
    o.axis_z = normalize(e.model[2].xyz);
    o.detail_mask = select(0.0, 1.0, i.aux >= 32768.0 && i.emissive < 0.01);
    o.hologram = e.anim.w;
    return o;
}

fn hash13(p : vec3<f32>) -> f32 {
    let q = vec3<f32>(dot(p, vec3<f32>(127.1, 311.7, 74.7)),
                      dot(p, vec3<f32>(269.5, 183.3, 246.1)),
                      dot(p, vec3<f32>(113.5, 271.9, 124.6)));
    return fract(sin(q.x * 12.9898 + q.y * 78.233 + q.z * 37.719) * 43758.5453);
}

fn vnoise2(p : vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let n00 = hash13(vec3<f32>(i, 0.0));
    let n10 = hash13(vec3<f32>(i + vec2<f32>(1.0, 0.0), 0.0));
    let n01 = hash13(vec3<f32>(i + vec2<f32>(0.0, 1.0), 0.0));
    let n11 = hash13(vec3<f32>(i + vec2<f32>(1.0, 1.0), 0.0));
    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

fn entity_box_uv(p : vec3<f32>, n : vec3<f32>) -> vec2<f32> {
    let a = abs(n);
    if (a.x >= a.y && a.x >= a.z) {
        return p.yz;
    }
    if (a.y >= a.z) {
        return p.xz;
    }
    return p.xy;
}

fn vnoise3(p : vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash13(i);
    let n100 = hash13(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash13(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash13(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash13(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash13(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash13(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash13(i + vec3<f32>(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

fn entity_micro_height(p : vec3<f32>) -> f32 {
    return vnoise3(p * 64.0) * 0.68 + vnoise3(p * 173.0) * 0.32;
}

struct EntityPbrDetail {
    albedo_mul : vec3<f32>,
    normal_offset : vec3<f32>,
    roughness_delta : f32,
    ao : f32,
}

fn eval_entity_pbr_detail(local_pos : vec3<f32>, local_n : vec3<f32>, base_col : vec3<f32>, metallic : f32, cam_dist : f32) -> EntityPbrDetail {
    var detail : EntityPbrDetail;
    detail.albedo_mul = vec3<f32>(1.0);
    detail.normal_offset = vec3<f32>(0.0);
    detail.roughness_delta = 0.0;
    detail.ao = 1.0;
    let detail_fade = 1.0 - smoothstep(30.0, 120.0, cam_dist);
    if (detail_fade <= 0.001) {
        return detail;
    }
    let n = normalize(local_n);
    var tangent = cross(n, vec3<f32>(0.0, 1.0, 0.0));
    if (length(tangent) < 0.01) {
        tangent = cross(n, vec3<f32>(1.0, 0.0, 0.0));
    }
    tangent = normalize(tangent);
    let bitangent = normalize(cross(n, tangent));
    if (metallic > 0.35) {
        let panel_uv = entity_box_uv(local_pos, n) * 5.0;
        let cell = fract(panel_uv);
        let edge = min(min(cell.x, 1.0 - cell.x), min(cell.y, 1.0 - cell.y));
        let seam = 1.0 - smoothstep(0.008, 0.035, edge);
        let rim = (1.0 - smoothstep(0.025, 0.090, edge)) * smoothstep(0.004, 0.018, edge);
        let brush = sin(dot(local_pos, tangent) * 210.0 + vnoise2(panel_uv * 9.0) * 3.0);
        let groove = vec2<f32>(sign(cell.x - 0.5), sign(cell.y - 0.5)) * seam;
        detail.normal_offset = (tangent * (brush * 0.018 - groove.x * 0.035)
            + bitangent * (-groove.y * 0.035)) * detail_fade;
        detail.albedo_mul = vec3<f32>(1.0 - seam * 0.24 + rim * 0.10);
        detail.roughness_delta = (-rim * 0.18 + seam * 0.09 + brush * 0.025) * detail_fade;
        detail.ao = 1.0 - seam * 0.38 * detail_fade;
    } else {
        let epsilon = 0.002;
        let dx = entity_micro_height(local_pos + vec3<f32>(epsilon, 0.0, 0.0))
            - entity_micro_height(local_pos - vec3<f32>(epsilon, 0.0, 0.0));
        let dy = entity_micro_height(local_pos + vec3<f32>(0.0, epsilon, 0.0))
            - entity_micro_height(local_pos - vec3<f32>(0.0, epsilon, 0.0));
        let dz = entity_micro_height(local_pos + vec3<f32>(0.0, 0.0, epsilon))
            - entity_micro_height(local_pos - vec3<f32>(0.0, 0.0, epsilon));
        let gradient = vec3<f32>(dx, dy, dz) / (2.0 * epsilon);
        let medium = vnoise3(local_pos * 23.0);
        let fine = vnoise3(local_pos * 111.0);
        detail.normal_offset = (gradient - n * dot(gradient, n)) * 0.00018 * detail_fade;
        detail.albedo_mul = vec3<f32>(clamp(0.90 + fine * 0.16 + medium * 0.04, 0.72, 1.10));
        detail.roughness_delta = (medium - 0.5) * 0.14 * detail_fade;
        detail.ao = 1.0 - (1.0 - medium) * 0.18 * detail_fade;
    }
    // Keep very dark emitters from acquiring colored panel wear.
    detail.albedo_mul = mix(vec3<f32>(1.0), detail.albedo_mul, smoothstep(0.005, 0.04, max(base_col.r, max(base_col.g, base_col.b))));
    return detail;
}

// Keep the entity cloud pattern identical to the voxel cloud pattern.
fn cloud_shadow_factor(wpos : vec3<f32>, time : f32, sun_elev : f32) -> f32 {
    if (sun_elev <= 0.05) {
        return 1.0;
    }
    let up = normalize(wpos);
    let p = vec2<f32>(
        dot(up, vec3<f32>(0.83, 0.55, 0.12)),
        dot(up, vec3<f32>(-0.27, 0.41, 0.87))
    ) * 3.0 + vec2<f32>(time * 0.012, time * 0.008);
    let n0 = vnoise2(p);
    let n1 = vnoise2(p * 2.07 + vec2<f32>(17.3, 9.2));
    let n = n0 * 0.65 + n1 * 0.35;
    let cloud_clear = smoothstep(0.22, 0.78, n);
    return mix(0.84, 1.0, cloud_clear);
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

fn shadow_cascade(uv : vec2<f32>, depth : f32, ndl : f32, layer : i32) -> f32 {
    if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth < 0.0 || depth > 1.0 {
        return 1.0;
    }
    let base = vec2<f32>(uv * 2048.0);
    let angle = hash13(vec3<f32>(floor(base), f32(layer))) * 6.283185307179586;
    let rotation = mat2x2<f32>(cos(angle), -sin(angle), sin(angle), cos(angle));
    let disk = array<vec2<f32>, 9>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.45, 0.25), vec2<f32>(-1.45, -0.25),
        vec2<f32>(-0.25, 1.45), vec2<f32>(0.25, -1.45), vec2<f32>(1.05, 1.05),
        vec2<f32>(-1.05, 1.05), vec2<f32>(1.05, -1.05), vec2<f32>(-1.05, -1.05)
    );
    let bias = max(0.0008, 0.0020 * (1.0 - ndl));
    var occ = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        let texel = vec2<i32>(clamp(floor(base + rotation * disk[k]), vec2<f32>(0.0), vec2<f32>(2047.0)));
        let dd = textureLoad(shadow_map, texel, layer, 0);
        if depth > dd + bias { occ = occ + 1.0; }
    }
    return 1.0 - 0.72 * (occ / 9.0);
}

fn shadow_factor(near_uv : vec2<f32>, near_depth : f32, far_uv : vec2<f32>, far_depth : f32, ndl : f32) -> f32 {
    let near_valid = select(0.0, 1.0, near_uv.x >= 0.02 && near_uv.x <= 0.98
        && near_uv.y >= 0.02 && near_uv.y <= 0.98 && near_depth >= 0.0 && near_depth <= 1.0);
    let edge = max(abs(near_uv.x - 0.5), abs(near_uv.y - 0.5)) * 2.0;
    let near_weight = near_valid * (1.0 - smoothstep(0.84, 0.98, edge));
    return mix(shadow_cascade(far_uv, far_depth, ndl, 1),
        shadow_cascade(near_uv, near_depth, ndl, 0), near_weight);
}

fn fog_atlas_coord(dir : vec3<f32>) -> vec2<i32> {
    let d = normalize(dir);
    let ad = abs(d);
    var face = 0.0;
    var major = d.y;
    var u_axis = vec3<f32>(0.0, 0.0, 1.0);
    var v_axis = vec3<f32>(1.0, 0.0, 0.0);
    if (ad.x >= ad.y && ad.x >= ad.z) {
        major = d.x;
        if (d.x > 0.0) {
            face = 2.0;
            u_axis = vec3<f32>(0.0, 1.0, 0.0);
            v_axis = vec3<f32>(0.0, 0.0, 1.0);
        } else {
            face = 3.0;
            u_axis = vec3<f32>(0.0, 0.0, 1.0);
            v_axis = vec3<f32>(0.0, 1.0, 0.0);
        }
    } else if (ad.y >= ad.z) {
        major = d.y;
        if (d.y > 0.0) {
            face = 0.0;
            u_axis = vec3<f32>(0.0, 0.0, 1.0);
            v_axis = vec3<f32>(1.0, 0.0, 0.0);
        } else {
            face = 1.0;
            u_axis = vec3<f32>(1.0, 0.0, 0.0);
            v_axis = vec3<f32>(0.0, 0.0, 1.0);
        }
    } else {
        major = d.z;
        if (d.z > 0.0) {
            face = 4.0;
            u_axis = vec3<f32>(1.0, 0.0, 0.0);
            v_axis = vec3<f32>(0.0, 1.0, 0.0);
        } else {
            face = 5.0;
            u_axis = vec3<f32>(0.0, 1.0, 0.0);
            v_axis = vec3<f32>(1.0, 0.0, 0.0);
        }
    }
    let inv = 1.0 / abs(major);
    let pi = 3.14159265358979323846;
    let au = (atan(dot(d, u_axis) * inv) / (pi * 0.25) + 1.0) * 32.0;
    let av = (atan(dot(d, v_axis) * inv) / (pi * 0.25) + 1.0) * 32.0;
    let face_i = i32(face);
    let tile_u = clamp(i32(floor(au)), 0, 63);
    let tile_v = clamp(i32(floor(av)), 0, 63);
    return vec2<i32>(face_i * 64 + tile_u, tile_v);
}

fn sample_fog_vis(wpos : vec3<f32>) -> f32 {
    let coord = fog_atlas_coord(wpos);
    return textureLoad(fog_atlas, coord, 0).r;
}

fn sample_terrain_r(dir : vec3<f32>) -> f32 {
    let coord = fog_atlas_coord(dir);
    let texel = textureLoad(fog_atlas, coord, 0);
    if (texel.r < 128.0 / 255.0) {
        return BASE_R;
    }
    let h = texel.g * 255.0;
    return BASE_R + h * STEP_R;
}

fn apply_mist(col: vec3<f32>, wpos: vec3<f32>, vis: f32, local_night: f32, twilight: f32) -> vec3<f32> {
    let fog = 1.0 - smoothstep(0.05, 0.95, vis);
    if (fog <= 0.001) {
        return col;
    }
    let p = normalize(wpos) * 14.0 + vec3<f32>(g.params.z * 0.18, -g.params.z * 0.11, g.params.z * 0.14);
    let swirl = 0.5 + 0.5 * sin(p.x * 1.7 + sin(p.y * 1.3 + p.z))
        * sin(p.y * 1.9 + sin(p.z * 1.1 - p.x)) * sin(p.z * 1.5 + p.x * 0.7);
    let tone = 0.72 + 0.56 * swirl;
    let day_mist = vec3<f32>(0.085, 0.095, 0.11) * tone;
    let night_mist = vec3<f32>(0.012, 0.014, 0.020) * tone;
    var mist = mix(night_mist, day_mist, 1.0 - local_night);
    mist = mist + vec3<f32>(0.42, 0.16, 0.08) * twilight * 0.12;
    return mix(col, mist, fog * (0.88 + 0.12 * swirl));
}

fn ggx_specular(n: vec3<f32>, view_dir: vec3<f32>, sun: vec3<f32>, roughness: f32, f0: vec3<f32>) -> vec3<f32> {
    let half_dir = normalize(sun + view_dir);
    let ndh = max(dot(n, half_dir), 0.0);
    let ndv = max(dot(n, view_dir), 0.001);
    let ndl = max(dot(n, sun), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let distribution = a2 / max(3.14159265359 * denom * denom, 0.00001);
    let k = roughness * 0.5;
    let geometry = (ndv / max(ndv * (1.0 - k) + k, 0.00001))
        * (ndl / max(ndl * (1.0 - k) + k, 0.00001));
    let fresnel = f0 + (vec3<f32>(1.0) - f0)
        * pow(1.0 - max(dot(view_dir, half_dir), 0.0), 5.0);
    return fresnel * (distribution * geometry * ndl / max(4.0 * ndv, 0.00001));
}

@fragment
fn fs_main(i : VSOut) -> @location(0) vec4<f32> {
    if (i.hologram > 0.001) {
        return vec4<f32>(i.color * 2.4 + i.emissive * 0.35, i.hologram * g.params.x);
    }
    var n = normalize(i.nrm);
    let up = normalize(i.wpos);
    let sun = normalize(g.sun_dir.xyz);
    let ring_shadow = select(1.0, ring_shadow_factor(i.wpos, sun), g.curve.x < 0.5);
    let sun_elev = dot(up, sun);
    let view_dir = normalize(g.cam_pos.xyz - i.wpos);
    var ndl = max(dot(n, sun), 0.0);
    var fog_vis = 1.0;
    let space = i.space > 0.5;
    if !space && g.curve.x > 2.5 {
        // Core X-ray is an overlay, not surface geometry: do not discard
        // against fog/cutaway caps. The Always depth pass draws every part.
        let xray = i.color * 0.35 + i.emissive * 2.2
            + vec3<f32>(0.08, 0.16, 0.20) * (1.0 - max(dot(n, view_dir), 0.0));
        return vec4<f32>(xray, 1.0);
    }
    if i.space < 0.5 {
        fog_vis = sample_fog_vis(i.wpos);
        if (fog_vis < 128.0 / 255.0) {
            discard;
        }
    }
    if (i.space > 0.5) {
        // Galaxy-frame objects are not planet-local fog/cloud geometry.
        // Keep the existing entity pipeline, but use space lighting and HDR
        // emission so orbs, trails, and the Starship read against the stars.
        let space_fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);
        let space_f0 = mix(vec3<f32>(0.04), i.color, i.pbr.x);
        let space_ibl_fresnel = space_f0 + (vec3<f32>(1.0) - space_f0)
            * pow(1.0 - max(dot(n, view_dir), 0.0), 5.0);
        let space_ibl = textureSampleLevel(ibl_cube, ibl_sampler, reflect(-view_dir, n), i.pbr.y * 3.0).rgb;
        let space_col = i.color * (0.42 + 0.68 * ndl)
            + i.emissive * 1.35
            + min(space_ibl, vec3<f32>(1.5)) * space_ibl_fresnel * 0.65
            + vec3<f32>(0.16, 0.28, 0.52) * space_fresnel * 0.10;
        return vec4<f32>(space_col, g.params.x);
    }
    if (g.curve.x > 0.5 && length(i.wpos) >= BASE_R + 0.15) {
        let slice_dir = normalize(g.curve.yzw);
        let cut_cos = select(select(0.985, 0.948, g.curve.x >= 1.5), 0.32, g.curve.x >= 2.5);
        if (dot(up, slice_dir) > cut_cos) {
            discard;
        }
    }
    var local_night = g.params.y;
    var twilight = 0.0;
    var golden_hour = 0.0;
    if (g.era_tint.w > 0.5) {
        local_night = smoothstep(0.16, -0.16, sun_elev);
        twilight = exp(-pow(sun_elev * 5.5, 2.0));
        golden_hour = smoothstep(-0.12, 0.04, sun_elev)
            * (1.0 - smoothstep(0.28, 0.42, sun_elev));
    }
    // M13: crisper hemisphere ambient + directional sun (vivid palette).
    // M19 Pass B: ambient + sun gently tinted by the planetary era.
    let hemi = mix(vec3<f32>(0.14, 0.19, 0.28), vec3<f32>(0.30, 0.38, 0.52), dot(n, up) * 0.5 + 0.5);
    var amb = mix(hemi, hemi * 0.30, local_night) * g.era_tint.rgb;
    let sun_i = mix(0.95, 0.14, local_night) * ring_shadow;
    var sun_col = vec3<f32>(1.0, 0.94, 0.82) * g.era_tint.rgb;
    amb = amb + vec3<f32>(1.0, 0.48, 0.22) * twilight * 0.12;
    sun_col = mix(sun_col, vec3<f32>(1.0, 0.72, 0.42) * g.era_tint.rgb, golden_hour * 0.82);
    sun_col = sun_col + vec3<f32>(1.0, 0.48, 0.22) * twilight * 0.12;
    var detail : EntityPbrDetail;
    detail.albedo_mul = vec3<f32>(1.0);
    detail.normal_offset = vec3<f32>(0.0);
    detail.roughness_delta = 0.0;
    detail.ao = 1.0;
    if (i.detail_mask > 0.5) {
        detail = eval_entity_pbr_detail(i.local_pos, i.local_n, i.color, i.pbr.x,
            length(g.cam_pos.xyz - i.wpos));
        let world_offset = i.axis_x * detail.normal_offset.x
            + i.axis_y * detail.normal_offset.y + i.axis_z * detail.normal_offset.z;
        n = normalize(n + world_offset);
        ndl = max(dot(n, sun), 0.0);
    }
    let base_col = i.color * detail.albedo_mul;
    let metallic = i.pbr.x;
    let roughness = clamp(i.pbr.y + detail.roughness_delta, 0.06, 0.98);
    let f0 = mix(vec3<f32>(0.04), base_col, metallic);
    let view_fresnel = f0 + (vec3<f32>(1.0) - f0)
        * pow(1.0 - max(dot(n, view_dir), 0.0), 5.0);
    let kd = (vec3<f32>(1.0) - view_fresnel) * (1.0 - metallic);
    var col = base_col * kd * (amb + sun_col * ndl * sun_i) * detail.ao;
    col = col + sun_col * ggx_specular(n, view_dir, sun, roughness, f0) * sun_i * mix(0.65, 1.0, detail.ao);
    let clearcoat = ggx_specular(n, view_dir, sun, 0.14, vec3<f32>(0.04));
    col = col + clearcoat * sun_col * (0.28 * (1.0 - roughness)) * sun_i * mix(0.65, 1.0, detail.ao);

    let reflection_dir = reflect(-view_dir, n);
    let ibl_diffuse = textureSampleLevel(ibl_cube, ibl_sampler, n, 4.0).rgb;
    let ibl_specular = textureSampleLevel(ibl_cube, ibl_sampler, reflection_dir, roughness * 3.0).rgb;
    let ibl_weight = fog_vis * mix(0.12, 1.0, 1.0 - local_night) * g.era_tint.rgb;
    let ibl_reflection = min(ibl_specular, vec3<f32>(1.5)) * view_fresnel * mix(0.45, 1.0, metallic)
        * mix(0.75, 1.0, ring_shadow) * detail.ao;
    col = col + base_col * kd * ibl_diffuse * ibl_weight * 0.72 * detail.ao + ibl_reflection * ibl_weight;

    let near_uv = vec2<f32>(i.lp.x / i.lp.w * 0.5 + 0.5, 0.5 - i.lp.y / i.lp.w * 0.5);
    let far_uv = vec2<f32>(i.lp_far.x / i.lp_far.w * 0.5 + 0.5, 0.5 - i.lp_far.y / i.lp_far.w * 0.5);
    let cascade_shadow = shadow_factor(near_uv, i.lp.z / i.lp.w * 0.5 + 0.5,
        far_uv, i.lp_far.z / i.lp_far.w * 0.5 + 0.5, ndl);
    col = col * mix(1.0, cascade_shadow, max(ndl, 0.15));

    // Ground every asset at its base, then let the same drifting cloud
    // field pass over buildings, bots, trees, and terrain.
    let terrain_r = sample_terrain_r(up);
    let above = max(length(i.wpos) - terrain_r, 0.0);
    let contact = mix(0.68, 1.0, smoothstep(0.0, 0.75, above));
    let cloud_shadow = cloud_shadow_factor(i.wpos, g.params.z, sun_elev);
    col = col * contact * cloud_shadow;

    // Sun-tinted Fresnel rim: warm on the lit edge, a restrained cool fill
    // on the shadow edge. The 0.16..0.22 range is deliberately below the
    // bloom threshold so silhouettes stay readable without white blowout.
    let fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);
    let rim_mod = max(dot(n, sun) * 0.5 + 0.5, 0.15);
    let rim_sun = mix(sun_col, vec3<f32>(0.55, 0.66, 0.98) * g.era_tint.rgb, local_night);
    let rim_color = mix(vec3<f32>(0.16, 0.28, 0.52), rim_sun, rim_mod);
    let rim_strength = 0.16 + 0.06 * rim_mod;
    col = col + rim_color * fresnel * rim_strength;
    let crisp_rim = pow(1.0 - max(dot(n, view_dir), 0.0), 3.2);
    col = col + crisp_rim * sun_col * 0.12 * (1.0 - local_night) * ring_shadow;
    let up_dot = dot(n, up);
    let sky_ground = mix(
        vec3<f32>(0.10, 0.075, 0.055),
        vec3<f32>(0.42, 0.58, 0.82) * g.era_tint.rgb,
        0.5 + 0.5 * up_dot
    );
    col = col + sky_ground * fresnel * 0.07 * (1.0 - local_night * 0.65);

    // Milestone 36: match voxel point lighting and softly limit HDR buildup.
    var pl : vec3<f32> = vec3<f32>(0.0);
    for (var li = 0u; li < 16u; li = li + 1u) {
        let radius = g.lights[li].w;
        if (radius <= 0.001) { break; }
        let to_l = g.lights[li].xyz - i.wpos;
        let dist = length(to_l);
        if (dist < radius) {
            let att = pow(1.0 - dist / radius, 2.0) / (1.0 + dist * dist * 0.18);
            let l_dir = to_l / max(dist, 0.001);
            let l_ndl = max(dot(n, l_dir), 0.15);
            let light_col = g.light_colors[li].rgb * g.light_colors[li].a;
            let p_spec = ggx_specular(n, view_dir, l_dir, max(roughness, 0.16), f0) * light_col * att * 0.45 * mix(0.65, 1.0, detail.ao);
            pl = pl + base_col * light_col * att * l_ndl * 0.85 * detail.ao;
            pl = pl + p_spec;
        }
    }
    pl = pl / (1.0 + length(pl));
    col = col + pl;

    // M13: additive emissive glow, boosted at night.
    col = col + i.emissive * mix(0.7, 2.0, local_night);
    let cam_dist = length(g.cam_pos.xyz - i.wpos);
    let mist_mix = smoothstep(14.0, 48.0, cam_dist);
    let misted = apply_mist(col, i.wpos, fog_vis, local_night, twilight);
    col = mix(col, misted, mist_mix);
    // M8: clean alpha LOD handoff (params.x = voxel_fade), no dither.
    return vec4<f32>(col, g.params.x);
}