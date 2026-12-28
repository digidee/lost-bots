// Aether Worlds — voxel chunk pipeline (opaque + water).
// Golden rules: sun_dir points TOWARD the sun; shadow UV =
// vec2(lp.x/lp.w*0.5+0.5, 0.5 - lp.y/lp.w*0.5); AO is baked in vertex color.
// M2: ortho shadow frustum around focus (out-of-range / depth>1 => LIT),
// brighter hemisphere fill, 16 dynamic point lights (night colony glow),
// clean water surface pass (params.w = 1).
// M5: procedural ±6% micro-grain per sub-voxel texel, warm golden sun vs
// cool indigo ambient, animated ripple ocean + sapphire/turquoise depth +
// Fresnel sky/sun glints + baked coastal foam (aux mask), deeper AO.
// M8: the 256×256 continent wraps EXACTLY onto the tangent sphere of the
// constant-size R=140 giant planet (legacy yzw = planet centre); voxel meshes
// use true 3D spherical coordinates and curve.x now selects cutaway mode.

struct Global {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    light_view_proj_far: mat4x4<f32>,
    sun_dir: vec4<f32>,   // xyz = direction TOWARD sun (normalized)
    focus: vec4<f32>,     // xyz = camera focus (shadow frustum center)
    params : vec4<f32>,    // x = voxel_fade (LOD handoff to globe), y = night, z = time, w = water flag
    curve : vec4<f32>,     // x = cutaway mode 0..3, yzw = slice direction
    model_offset : vec4<f32>, // xyz = galaxy-frame offset of the voxel world
    lights : array<vec4<f32>, 16>,       // xyz = pos, w = intensity (0 = off)
    light_colors: array<vec4<f32>, 16>, // rgb = color
    cam_pos: vec4<f32>,                  // xyz = camera eye (water fresnel)
    era_tint : vec4<f32>,                // rgb = planetary era light tint (M19 Pass B)
};

@group(0) @binding(0) var<uniform> g : Global;
@group(0) @binding(1) var shadow_map : texture_depth_2d_array;
@group(0) @binding(2) var fog_atlas : texture_2d<f32>;
@group(0) @binding(3) var fog_sampler : sampler;
@group(0) @binding(4) var ibl_cube : texture_cube<f32>;
@group(0) @binding(5) var ibl_sampler : sampler;

struct VSIn {
    @location(0) pos      : vec3<f32>,
    @location(1) color    : vec3<f32>,  // rgb * baked AO
    @location(2) normal   : vec3<f32>,
    @location(3) emissive : f32,
    @location(4) aux      : f32,        // coastal foam (water) / baked AO (solid)
};

struct VSOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) color    : vec3<f32>,
    @location(1) nrm      : vec3<f32>,
    @location(2) emissive : f32,
    @location(3) lp       : vec4<f32>,
    @location(4) wpos     : vec3<f32>,
    @location(5) aux      : f32,
    @location(6) ao       : f32,
    @location(7) lp_far   : vec4<f32>,
};

// M11: NO wrap_to_globe — the voxel mesh vertices are ALREADY true 3D
// spherical coordinates (cube_to_sphere around the planet centre); the mesh
// IS the 360° planet at every zoom level.

@vertex
fn vs_main(i : VSIn) -> VSOut {
    var o : VSOut;
    let p = i.pos + g.model_offset.xyz;
    let world = vec4<f32>(p, 1.0);
    o.clip = g.view_proj * world;
    o.lp = g.light_view_proj * world;
    o.lp_far = g.light_view_proj_far * world;
    o.color = i.color;
    // M11: vertex normals are already outward spherical normals.
    o.nrm = i.normal;
    o.emissive = i.emissive;
    o.wpos = p;
    o.aux = i.aux;
    o.ao = i.aux;
    return o;
}

fn hash13(p : vec3<f32>) -> f32 {
    let q = vec3<f32>(dot(p, vec3<f32>(127.1, 311.7, 74.7)),
                      dot(p, vec3<f32>(269.5, 183.3, 246.1)),
                      dot(p, vec3<f32>(113.5, 271.9, 124.6)));
    return fract(sin(q.x * 12.9898 + q.y * 78.233 + q.z * 37.719) * 43758.5453);
}

// M9 Bug 2: large-scale smooth value noise (water depth variation) —
// bilinearly interpolated hash lattice; slow-drifting blobs, never a
// repeating stripe pattern at grazing angles.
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
    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// M9 Bug 5: daytime sky horizon colour (matches background.wgsl `hor`) —
// the distance-haze target so terrain dissolves into the horizon.
// These mirror voxel::PLANET_R and voxel::LAYER_H exactly.
const BASE_R : f32 = 64.0;
const STEP_R : f32 = 0.85;

// Two smooth noise octaves projected from the spherical direction. The
// drift is shared by terrain and entities so cloud shadows line up.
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

// M53: distance-haze palettes match each biome's daytime sky horizon.
fn biome_haze(theme : f32) -> vec3<f32> {
    var haze = vec3<f32>(0.30, 0.50, 0.82);
    if (theme >= 0.5 && theme < 1.5) {
        haze = vec3<f32>(0.24, 0.58, 0.86);
    } else if (theme >= 1.5 && theme < 2.5) {
        haze = vec3<f32>(0.46, 0.64, 0.86);
    } else if (theme >= 2.5 && theme < 3.5) {
        haze = vec3<f32>(0.72, 0.42, 0.22);
    } else if (theme >= 3.5) {
        haze = vec3<f32>(0.76, 0.62, 0.40);
    }
    return haze;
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
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.45, 0.25),
        vec2<f32>(-1.45, -0.25),
        vec2<f32>(-0.25, 1.45),
        vec2<f32>(0.25, -1.45),
        vec2<f32>(1.05, 1.05),
        vec2<f32>(-1.05, 1.05),
        vec2<f32>(1.05, -1.05),
        vec2<f32>(-1.05, -1.05)
    );
    let bias = max(0.0008, 0.0020 * (1.0 - ndl));
    var occ = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        let texel = vec2<i32>(clamp(floor(base + rotation * disk[k]), vec2<f32>(0.0), vec2<f32>(2047.0)));
        let dd = textureLoad(shadow_map, texel, layer, 0);
        if depth > dd + bias {
            occ = occ + 1.0;
        }
    }
    return 1.0 - 0.72 * (occ / 9.0);
}

fn shadow_factor(near_uv : vec2<f32>, near_depth : f32, far_uv : vec2<f32>, far_depth : f32, ndl : f32) -> f32 {
    let near_valid = select(0.0, 1.0, near_uv.x >= 0.02 && near_uv.x <= 0.98
        && near_uv.y >= 0.02 && near_uv.y <= 0.98 && near_depth >= 0.0 && near_depth <= 1.0);
    let edge = max(abs(near_uv.x - 0.5), abs(near_uv.y - 0.5)) * 2.0;
    let near_weight = near_valid * (1.0 - smoothstep(0.84, 0.98, edge));
    let far = shadow_cascade(far_uv, far_depth, ndl, 1);
    let near = shadow_cascade(near_uv, near_depth, ndl, 0);
    return mix(far, near, near_weight);
}

// Inverse of the equiangular cube-sphere mapping in voxel/mod.rs. The
// returned coordinates select one of six 64-pixel atlas strips.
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
    // Continuous texel coordinates are deliberately avoided here: filtered
    // sampling could bleed a surveyed neighbor into an unknown tile.
    let face_i = i32(face);
    let tile_u = clamp(i32(floor(au)), 0, 63);
    let tile_v = clamp(i32(floor(av)), 0, 63);
    return vec2<i32>(face_i * 64 + tile_u, tile_v);
}

fn fog_atlas_uv(dir : vec3<f32>) -> vec2<f32> {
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
    return vec2<f32>(face * 64.0 + au, av) / vec2<f32>(384.0, 64.0);
}

fn sample_fog_vis(wpos : vec3<f32>) -> f32 {
    // Recover continuous equiangular coordinates and filter inside one face
    // strip. Clamping to texel centers prevents a neighboring face leaking in.
    let d = normalize(wpos);
    let integer = fog_atlas_coord(d);
    let face_min = vec2<f32>(f32(integer.x - integer.x % 64), 0.0);
    let uv = fog_atlas_uv(d);
    let clamped = clamp(uv, (face_min + vec2<f32>(0.5)) / vec2<f32>(384.0, 64.0),
        (face_min + vec2<f32>(63.5)) / vec2<f32>(384.0, 64.0));
    let filtered = textureSampleLevel(fog_atlas, fog_sampler, clamped, 0.0).r;
    let p = d * 42.0 + vec3<f32>(g.params.z * 0.015, 0.0, -g.params.z * 0.01);
    let feather = (vnoise2(p.xz / max(abs(p.y), 0.35)) - 0.5) * 0.22;
    return smoothstep(0.08, 0.92, clamp(filtered + feather, 0.0, 1.0));
}

// The green channel always stores the exact integer voxel height so terrain
// can cast shadows and reflect lights smoothly across the undiscovered globe.
fn sample_terrain_r(dir : vec3<f32>) -> f32 {
    let coord = fog_atlas_coord(dir);
    let texel = textureLoad(fog_atlas, coord, 0);
    let h = texel.g * 255.0;
    return BASE_R + h * STEP_R;
}

// M40: cardinal atlas neighbors stay inside the current cube-face strip.
// Unknown neighbors are ignored so wet/ember detail never crosses fog.
fn adjacent_fluid(dir : vec3<f32>, lava : bool) -> f32 {
    let coord = fog_atlas_coord(dir);
    let face_min = i32(coord.x / 64) * 64;
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(1, 0), vec2<i32>(-1, 0),
        vec2<i32>(0, 1), vec2<i32>(0, -1)
    );
    var adjacent = 0.0;
    for (var ni = 0; ni < 4; ni = ni + 1) {
        let p = clamp(coord + offsets[ni], vec2<i32>(face_min, 0), vec2<i32>(face_min + 63, 63));
        let texel = textureLoad(fog_atlas, p, 0);
        let fluid = select(texel.g <= 5.0 / 255.0, texel.b >= 250.0 / 255.0, lava);
        adjacent = max(adjacent, select(0.0, 1.0, texel.r > 0.5 && fluid));
    }
    return adjacent;
}

// M128: two-octave value-noise FBM sampled on all three cube planes.
fn fbm2(p : vec2<f32>) -> f32 {
    return vnoise2(p) * 0.64 + vnoise2(p * 2.03 + vec2<f32>(17.1, 9.7)) * 0.36;
}

fn triplanar_sample(wpos : vec3<f32>, n : vec3<f32>, scale : f32) -> f32 {
    var weights = pow(abs(normalize(n)), vec3<f32>(4.0));
    weights = weights / max(weights.x + weights.y + weights.z, 0.0001);
    let p = wpos * scale;
    return fbm2(p.yz) * weights.x + fbm2(p.xz) * weights.y + fbm2(p.xy) * weights.z;
}

fn perturb_triplanar_normal(wpos : vec3<f32>, n : vec3<f32>, height_grad : vec3<f32>, strength : f32) -> vec3<f32> {
    let normal = normalize(n);
    let tangent_grad = height_grad - normal * dot(height_grad, normal);
    return normalize(normal - tangent_grad * strength);
}

fn triplanar_height_grad(wpos : vec3<f32>, n : vec3<f32>, scale : f32) -> vec3<f32> {
    var tangent = cross(n, vec3<f32>(0.0, 1.0, 0.0));
    if (length(tangent) < 0.01) {
        tangent = cross(n, vec3<f32>(1.0, 0.0, 0.0));
    }
    tangent = normalize(tangent);
    let bitangent = normalize(cross(n, tangent));
    let epsilon = 0.035;
    let dx = triplanar_sample(wpos + tangent * epsilon, n, scale)
        - triplanar_sample(wpos - tangent * epsilon, n, scale);
    let dy = triplanar_sample(wpos + bitangent * epsilon, n, scale)
        - triplanar_sample(wpos - bitangent * epsilon, n, scale);
    return tangent * (dx / (2.0 * epsilon)) + bitangent * (dy / (2.0 * epsilon));
}

fn triplanar_micro_bevel(wpos : vec3<f32>, cam_dist : f32) -> f32 {
    let detail_fade = 1.0 - smoothstep(45.0, 145.0, cam_dist);
    let tile_uv = fract(fog_atlas_uv(wpos) * vec2<f32>(384.0, 64.0));
    let tile_edge = min(min(tile_uv.x, 1.0 - tile_uv.x), min(tile_uv.y, 1.0 - tile_uv.y));
    let layer_frac = fract(length(wpos) / STEP_R);
    let layer_edge = min(layer_frac, 1.0 - layer_frac);
    let tile_bevel = 1.0 - smoothstep(0.0, 0.045, tile_edge);
    let layer_bevel = 1.0 - smoothstep(0.0, 0.075, layer_edge);
    return max(tile_bevel, layer_bevel * 0.72) * detail_fade;
}

struct TriplanarPbr {
    albedo : vec3<f32>,
    normal : vec3<f32>,
    roughness : f32,
    f0 : f32,
    crevice_ao : f32,
};

fn eval_triplanar_pbr(wpos : vec3<f32>, n : vec3<f32>, base_color : vec3<f32>, theme : f32, ao : f32, cam_dist : f32) -> TriplanarPbr {
    var p : TriplanarPbr;
    p.albedo = base_color;
    p.normal = n;
    p.roughness = 0.78;
    p.f0 = 0.04;
    p.crevice_ao = 1.0;

    let up = normalize(wpos);
    let top = smoothstep(0.45, 0.90, dot(n, up));
    let side = 1.0 - top;
    let detail_fade = 1.0 - smoothstep(45.0, 145.0, cam_dist);
    let broad = triplanar_sample(wpos, n, 0.42);
    let medium = triplanar_sample(wpos, n, 2.3);
    let fine = triplanar_sample(wpos, n, 10.0);
    let cavity_noise = triplanar_sample(wpos, n, 3.7);
    let micro_cavity = clamp(smoothstep(0.18, 0.82, cavity_noise) * 0.75 + fine * 0.25, 0.0, 1.0);
    var height_strength = 0.045;

    if (theme < 0.5) {
        let blade_phase = (wpos.x + wpos.z) * 31.0 + medium * 8.0;
        let blades = mix(0.5, 0.5 + 0.5 * sin(blade_phase), detail_fade);
        let grass = mix(vec3<f32>(0.075, 0.24, 0.055), vec3<f32>(0.20, 0.39, 0.11), blades * 0.65 + broad * 0.35);
        let moss = vec3<f32>(0.16, 0.30, 0.085) * (0.72 + medium * 0.56);
        p.albedo = mix(base_color, mix(grass, moss, medium * 0.30), top * 0.84);
        let strata = 0.5 + 0.5 * sin(length(wpos) * 10.0 + broad * 4.0);
        let soil = vec3<f32>(0.25, 0.14, 0.075) * (0.72 + medium * 0.56);
        let limestone = vec3<f32>(0.46, 0.43, 0.36) * (0.78 + fine * 0.30);
        p.albedo = mix(p.albedo, mix(soil, limestone, strata), side * 0.88);
        p.roughness = clamp(mix(0.76, 0.82, top) + (medium - 0.5) * 0.08, 0.68, 0.88);
        height_strength = 0.065;
    } else if (theme < 1.5) {
        let elev = (length(wpos) - (BASE_R + 5.0 * STEP_R)) / STEP_R;
        let shore = adjacent_fluid(up, false) * (1.0 - smoothstep(0.0, 1.3, max(elev, 0.0)));
        let ripples = sin(dot(wpos, vec3<f32>(8.1, 2.7, 6.3)) + vnoise2(wpos.xz * 3.0) * 4.0);
        let sand = mix(vec3<f32>(0.48, 0.34, 0.17), vec3<f32>(0.72, 0.59, 0.34), medium * 0.65 + ripples * 0.12 + 0.20);
        let coral = step(0.94, fine) * detail_fade;
        let sand_coral = mix(sand, vec3<f32>(0.62, 0.20, 0.16), coral * 0.55);
        let turf = vec3<f32>(0.08, 0.27, 0.09) * (0.72 + broad * 0.56);
        let basalt = vec3<f32>(0.025, 0.032, 0.038) * (0.70 + medium * 0.60);
        let sand_mask = top * (1.0 - smoothstep(0.8, 1.8, elev));
        p.albedo = mix(basalt, mix(turf, sand_coral, sand_mask), top);
        p.albedo = mix(p.albedo, p.albedo * 0.68, shore * 0.65);
        p.roughness = mix(0.72, 0.38, sand_mask);
        p.roughness = mix(p.roughness, 0.26 + medium * 0.26, shore);
        p.f0 = mix(0.04, 0.05, shore);
        height_strength = 0.035;
    } else if (theme < 2.5) {
        let ice = smoothstep(0.50, 0.76, broad * 0.65 + medium * 0.35);
        let snow = vec3<f32>(0.72, 0.84, 0.92) * (0.90 + fine * 0.14);
        let glacial_ice = vec3<f32>(0.24, 0.58, 0.78) * (0.82 + medium * 0.36);
        p.albedo = mix(snow, glacial_ice, ice);
        p.roughness = mix(0.66, 0.22, ice);
        p.f0 = 0.06;
        height_strength = 0.085;
    } else if (theme < 3.5) {
        let fault = vnoise3(wpos * 1.7);
        let ridge = 1.0 - abs(fault * 2.0 - 1.0);
        let cracks = pow(clamp(ridge, 0.0, 1.0), 12.0);
        let ash = smoothstep(0.56, 0.80, broad) * (1.0 - cracks);
        let obsidian = vec3<f32>(0.022, 0.026, 0.034) * (0.72 + medium * 0.56);
        let matte_ash = vec3<f32>(0.10, 0.082, 0.074) * (0.76 + fine * 0.40);
        p.albedo = mix(obsidian, matte_ash, max(ash, cracks * 0.65));
        p.roughness = mix(0.22, 0.84, max(ash, cracks));
        p.f0 = 0.065;
        let ember = adjacent_fluid(up, true) * (1.0 - micro_cavity) * (1.0 - smoothstep(0.0, 1.1, (length(wpos) - BASE_R) / STEP_R - 5.0));
        p.albedo = p.albedo + vec3<f32>(0.24, 0.035, 0.008) * ember * 0.65;
        height_strength = 0.075;
    } else {
        let warp = vnoise3(wpos * 0.38);
        let bands = 0.5 + 0.5 * sin(length(wpos) * 5.2 + warp * 2.4);
        let terracotta = vec3<f32>(0.55, 0.20, 0.09);
        let ochre = vec3<f32>(0.76, 0.52, 0.26);
        let dunes = sin(dot(wpos, vec3<f32>(2.4, 0.5, 1.3)) * 2.2 + warp * 3.0);
        let sand = mix(vec3<f32>(0.55, 0.35, 0.15), vec3<f32>(0.78, 0.62, 0.34), medium * 0.55 + dunes * 0.10 + 0.25);
        p.albedo = mix(mix(terracotta, ochre, bands), sand, top);
        p.roughness = clamp(mix(0.82, 0.78, top) + (fine - 0.5) * 0.08, 0.70, 0.86);
        height_strength = 0.05;
    }

    let height_grad = triplanar_height_grad(wpos, n, 9.0);
    p.normal = perturb_triplanar_normal(wpos, n, height_grad, height_strength * detail_fade);
    let bevel = triplanar_micro_bevel(wpos, cam_dist);
    p.normal = normalize(p.normal + up * bevel * 0.14);
    p.crevice_ao = clamp(ao * mix(0.84, 1.04, micro_cavity), 0.18, 1.0);
    if (theme > 1.5 && theme < 2.5) {
        p.albedo = mix(p.albedo, vec3<f32>(0.20, 0.55, 0.68), (1.0 - micro_cavity) * 0.16);
    }
    return p;
}

// Fourteen short radial samples along the sun give distant voxel cliffs a
// soft shadow even when they are outside the orthographic shadow frustum.
fn ray_march_voxel_shadow(wpos : vec3<f32>, n : vec3<f32>, sun : vec3<f32>) -> f32 {
    let up = normalize(wpos);
    let ndl = dot(n, sun);
    let sun_elev = dot(up, sun);
    if (ndl <= 0.01 || sun_elev <= -0.05) {
        return 1.0;
    }
    let origin = wpos + n * 0.25;
    var res = 1.0;
    for (var si = 0; si < 14; si = si + 1) {
        let t = 0.7 + (13.3 / 13.0) * f32(si);
        let p = origin + sun * t;
        let terrain_r = sample_terrain_r(normalize(p));
        res = min(res, clamp((length(p) - terrain_r) * 2.2 / t + 0.5, 0.0, 1.0));
        if (res <= 0.0) {
            break;
        }
    }
    return res;
}

// Six tangent directions at two distances provide a cheap horizon-AO/GI
// approximation on the spherical voxel surface.
fn voxel_sky_ao(wpos : vec3<f32>, up : vec3<f32>) -> f32 {
    let radial = length(wpos);
    var tangent = cross(up, vec3<f32>(0.0, 1.0, 0.0));
    if (length(tangent) < 0.01) {
        tangent = cross(up, vec3<f32>(1.0, 0.0, 0.0));
    }
    tangent = normalize(tangent);
    let bitangent = normalize(cross(up, tangent));
    var horizon = 0.0;
    for (var di = 0; di < 2; di = di + 1) {
        let dist = mix(2.0, 5.0, f32(di));
        for (var ai = 0; ai < 6; ai = ai + 1) {
            let angle = f32(ai) * 6.283185307179586 / 6.0;
            let tangent_dir = tangent * cos(angle) + bitangent * sin(angle);
            let p = wpos + tangent_dir * dist;
            let rise = sample_terrain_r(normalize(p)) - radial;
            horizon = max(horizon, smoothstep(0.15, 2.8, rise));
        }
    }
    return mix(0.68, 1.0, 1.0 - horizon);
}

fn apply_mist(col: vec3<f32>, wpos: vec3<f32>, vis: f32, sun_elev: f32, emissive: f32) -> vec3<f32> {
    let fog = 1.0 - smoothstep(0.0, 1.0, vis);
    if (fog <= 0.001 || g.curve.x > 2.5) {
        return col;
    }
    let p = normalize(wpos) * 14.0 + vec3<f32>(g.params.z * 0.18, -g.params.z * 0.11, g.params.z * 0.14);
    let swirl = 0.5 + 0.5 * sin(p.x * 1.7 + sin(p.y * 1.3 + p.z))
        * sin(p.y * 1.9 + sin(p.z * 1.1 - p.x)) * sin(p.z * 1.5 + p.x * 0.7);
    let cool = vec3<f32>(0.18, 0.25, 0.36) * (0.45 + 0.55 * max(sun_elev, 0.0));
    let biome_tint = select(
        select(select(vec3<f32>(0.06, 0.14, 0.18), vec3<f32>(0.10, 0.15, 0.22), g.model_offset.w > 1.5),
            vec3<f32>(0.11, 0.065, 0.055), g.model_offset.w > 2.5),
        vec3<f32>(0.16, 0.12, 0.07), g.model_offset.w > 3.5);
    let daylight = smoothstep(-0.16, 0.16, sun_elev);
    let tinted = mix(cool, biome_tint * (0.45 + 0.55 * max(sun_elev, 0.0)), daylight);
    var biome_cool = cool;
    if (g.model_offset.w >= 0.5) {
        biome_cool = tinted;
    }
    let ember = vec3<f32>(0.48, 0.12, 0.025) * (0.65 + 0.35 * max(sun_elev, 0.0));
    let mist = select(biome_cool, ember, emissive > 0.25) * (0.90 + 0.20 * swirl);
    let fog_amount = fog * 0.60 * (1.0 - 0.55 * clamp(emissive, 0.0, 1.0));
    var misted = mix(col, mist, fog_amount) + col * emissive * fog * 0.30;
    // M51: a delicate orbital scan traces only the explored frontier.
    let frontier = smoothstep(0.08, 0.45, vis) * (1.0 - smoothstep(0.55, 0.92, vis));
    if (g.curve.x < 0.5) {
        misted = misted + vec3<f32>(0.16, 0.78, 0.96) * frontier * (0.14 + 0.08 * sin(g.params.z * 2.4 + swirl * 6.0));
    }
    return misted;
}

fn ggx_specular(n: vec3<f32>, view_dir: vec3<f32>, sun: vec3<f32>, roughness: f32, f0: f32) -> vec3<f32> {
    let half_dir = normalize(sun + view_dir);
    let ndh = max(dot(n, half_dir), 0.0);
    let ndv = max(dot(n, view_dir), 0.001);
    let ndl = max(dot(n, sun), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let distribution = a2 / max(3.14159265359 * denom * denom, 0.00001);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(view_dir, half_dir), 0.0), 5.0);
    return vec3<f32>(distribution * fresnel * ndl / (4.0 * ndv));
}

@fragment
fn fs_main(i : VSOut) -> @location(0) vec4<f32> {
    let n = normalize(i.nrm);
    // The voxel world is a sphere centred at the origin. Use its radial
    // direction for local lighting rather than assuming a world-Y up axis.
    let up = normalize(i.wpos);
    let sun = normalize(g.sun_dir.xyz);
    let view_dir = normalize(g.cam_pos.xyz - i.wpos);
    let ring_shadow = select(1.0, ring_shadow_factor(i.wpos, sun), g.curve.x < 0.5);
    let sun_elev = dot(up, sun);
    let geometric_ndl = max(dot(n, sun), 0.0);
    let cam_dist = length(g.cam_pos.xyz - i.wpos);
    let detail_fade = 1.0 - smoothstep(45.0, 145.0, cam_dist);
    let fog_vis = sample_fog_vis(i.wpos);
    var cut_rim = 0.0;
    if (g.curve.x > 0.5) {
        let slice_dir = normalize(g.curve.yzw);
        let align = dot(up, slice_dir);
        let cut_cos = select(select(0.985, 0.948, g.curve.x >= 1.5), 0.32, g.curve.x >= 2.5);
        let rim_w = select(select(0.008, 0.015, g.curve.x >= 1.5), 0.045, g.curve.x >= 2.5);
        if (align > cut_cos) {
            discard;
        }
        cut_rim = smoothstep(cut_cos - rim_w, cut_cos, align);
    }
    var holographic = vec3<f32>(0.0);
    if (g.curve.x > 0.5) {
        let longitude = abs(fract(atan2(n.z, n.x) * 12.0 / 3.14159));
        let latitude = abs(fract(asin(clamp(n.y, -1.0, 1.0)) * 12.0 / 3.14159));
        let grid_distance = min(min(longitude, 1.0 - longitude), min(latitude, 1.0 - latitude));
        let blueprint_grid = 1.0 - smoothstep(0.0, 0.035, grid_distance);
        let holo_rim = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);
        holographic = vec3<f32>(0.08, 0.55, 0.78) * 0.22 * blueprint_grid
            + vec3<f32>(0.10, 0.65, 0.95) * 0.35 * holo_rim;
    }
    let t = g.params.z;
    let local_night = smoothstep(0.16, -0.16, sun_elev);
    let twilight = exp(-pow(sun_elev * 5.5, 2.0));
    // A broad, smooth terminator window: no tint at full noon or deep
    // night, and a gentle amber transition through dawn/dusk.
    let golden_hour = smoothstep(-0.12, 0.04, sun_elev)
        * (1.0 - smoothstep(0.28, 0.42, sun_elev));

    // M5 procedural micro-grain: ±6% value variation per sub-voxel texel —
    // grass gets blade texture, stone crisp mineral grain, ores sparkle.
    let cell = floor(i.wpos * 4.0);
    let micro_noise = hash13(cell);
    let grain = 0.94 + 0.12 * micro_noise;
    var albedo : vec3<f32> = i.color * grain;

    var micro_bevel = 0.0;
    var wet = 0.0;
    var ember_rim = 0.0;
    var drift_spec = 1.0;

    // M40: atlas-confirmed biomes only. Raw discovery and the cutaway gate
    // keep every new surface effect out of fog and holographic slices.
    let surface_texel = textureLoad(fog_atlas, fog_atlas_coord(up), 0);
    let surface_revealed = select(0.0, 1.0, surface_texel.r > 0.5 && g.curve.x < 0.5);
    if (g.params.w < 0.5 && surface_revealed > 0.5) {
        albedo = i.color / max(i.ao, 0.001) * grain;
    }
    if (g.params.w < 0.5 && surface_revealed > 0.5) {
        let r = length(i.wpos);
        let elev = (r - (BASE_R + 5.0 * STEP_R)) / STEP_R;
        let water_biome = g.model_offset.w < 0.5
            || (g.model_offset.w > 0.5 && g.model_offset.w < 1.5)
            || g.model_offset.w > 3.5;
        if (water_biome) {
            let tidal_noise = vnoise2(vec2<f32>(
                dot(up, vec3<f32>(0.71, 0.23, -0.46)),
                dot(up, vec3<f32>(-0.37, 0.61, 0.70))
            ) * 2.1);
            let wet_edge = 1.0 - smoothstep(0.0, 1.05 + tidal_noise * 0.20, max(elev, 0.0));
            wet = wet_edge * adjacent_fluid(up, false);
            albedo = albedo * mix(1.0, 0.72, wet);
        } else if (g.model_offset.w > 2.5 && g.model_offset.w < 3.5) {
            let lava_edge = adjacent_fluid(up, true);
            let scorch = lava_edge * (1.0 - smoothstep(0.0, 1.10, elev));
            albedo = mix(albedo, vec3<f32>(0.08, 0.06, 0.06), scorch * 0.55);
            let convection = vnoise3(i.wpos * 1.35 + vec3<f32>(t * 0.045, -t * 0.030, t * 0.035));
            ember_rim = lava_edge * (1.0 - smoothstep(0.0, 0.72, elev))
                * (0.55 + 0.45 * convection);
        } else if (g.model_offset.w > 1.5 && g.model_offset.w < 2.5) {
            let flat_snow = smoothstep(0.68, 0.90, dot(n, up))
                * smoothstep(0.08, 0.42, geometric_ndl) * smoothstep(9.0, 10.0, r / STEP_R - BASE_R / STEP_R);
            let wind_phase = dot(i.wpos, vec3<f32>(3.1, -1.7, 2.3)) + vnoise3(i.wpos * 0.80) * 2.4;
            let drift = clamp(sin(wind_phase) * 0.72 + (vnoise3(i.wpos * 1.7) - 0.5) * 0.56, -1.0, 1.0);
            let snow_mask = flat_snow * surface_revealed;
            albedo = albedo * (1.0 + drift * 0.05 * snow_mask);
            drift_spec = 1.0 + drift * 0.05 * snow_mask;
        }
    }

    // M21: radial sedimentary layers and a restrained sunlit bevel on cliffs.
    if g.params.w < 0.5 && abs(dot(n, up)) < 0.55 && surface_revealed > 0.5 {
        let r = length(i.wpos);
        let strata = sin(r * 14.0 + vnoise3(i.wpos * 0.45) * 2.5);
        albedo = albedo * (1.0 + strata * 0.08);
        micro_bevel = select(0.0, 1.0, fract(r / 0.85) > 0.88);
        // M85: revealed cliff lips and strata stay out of fog and cutaways.
        if g.model_offset.w < 0.5 {
            let layer_frac = fract(r / STEP_R);
            let moss_lip = smoothstep(0.76, 0.94, layer_frac) * smoothstep(5.5, 6.5, (r - BASE_R) / STEP_R);
            albedo = mix(albedo, vec3<f32>(0.14, 0.34, 0.12), moss_lip * (0.28 + 0.22 * vnoise3(i.wpos * 2.4)));
        } else if g.model_offset.w > 3.5 {
            let band = 0.5 + 0.5 * sin(r * 5.2 + vnoise3(i.wpos * 0.5) * 1.4);
            let terracotta = vec3<f32>(0.68, 0.32, 0.18);
            let ochre = vec3<f32>(0.76, 0.62, 0.42);
            albedo = mix(albedo, mix(terracotta, ochre, band), 0.26);
        }
    }

    if g.params.w < 0.5 {
        let flat_top = smoothstep(0.68, 0.90, dot(n, up));
        let dapple = vnoise2(vec2<f32>(
            dot(i.wpos, vec3<f32>(0.7, 0.2, -0.5)),
            dot(i.wpos, vec3<f32>(-0.4, 0.6, 0.7))
        ) * 0.45);
        albedo = albedo * mix(1.0, 0.94 + 0.12 * dapple, flat_top);
        if g.model_offset.w > 3.5 {
            let dune = sin(dot(i.wpos, vec3<f32>(2.4, 0.5, 1.3)) * 2.2 + vnoise3(i.wpos * 0.45) * 3.0);
            albedo = albedo * (1.0 + dune * 0.055 * flat_top);
        }
    }

    // M128: revealed solid terrain gets procedural PBR; water, lava and fog
    // retain their original normal, albedo and lighting response.
    var pbr : TriplanarPbr;
    pbr.albedo = albedo;
    pbr.normal = n;
    pbr.roughness = 0.78;
    pbr.f0 = 0.04;
    pbr.crevice_ao = 1.0;
    if (g.params.w < 0.5 && surface_revealed > 0.5) {
        pbr = eval_triplanar_pbr(i.wpos, n, albedo, g.model_offset.w, i.ao, cam_dist);
        albedo = pbr.albedo * pbr.crevice_ao;
        micro_bevel = max(micro_bevel, triplanar_micro_bevel(i.wpos, cam_dist));
    }
    var material_emissive = i.emissive;
    if (g.params.w < 0.5 && surface_revealed > 0.5) {
        let engineering_uv = fract(fog_atlas_uv(i.wpos) * vec2<f32>(384.0, 64.0));
        let vein = 1.0 - smoothstep(0.018, 0.055, abs(fract(engineering_uv.x * 1.7 + engineering_uv.y * 0.8) - 0.5));
        let chevron = 1.0 - smoothstep(0.025, 0.075, abs(fract((engineering_uv.x + abs(engineering_uv.y - 0.5)) * 2.0) - 0.5));
        if (surface_texel.b > 35.5 / 255.0 && surface_texel.b < 36.5 / 255.0) {
            pbr.roughness = 0.94;
            pbr.f0 = 0.025;
            albedo = mix(albedo, vec3<f32>(1.0, 0.42, 0.10), vein * 0.72);
            material_emissive = max(material_emissive, vein * 1.35);
        } else if (surface_texel.b > 63.5 / 255.0 && surface_texel.b < 64.5 / 255.0) {
            pbr.roughness = 0.16;
            pbr.f0 = 0.72;
            albedo = mix(albedo, vec3<f32>(0.24, 0.92, 1.0), chevron * 0.70);
            material_emissive = max(material_emissive, chevron * 1.15);
        } else if (surface_texel.b > 95.5 / 255.0 && surface_texel.b < 96.5 / 255.0) {
            pbr.roughness = 0.72;
            albedo = mix(albedo, vec3<f32>(1.0, 0.48, 0.08), vein * 0.88);
            material_emissive = max(material_emissive, 0.35 + vein * 1.55);
        }
    }
    let material_n = pbr.normal;
    let ndl = max(dot(material_n, sun), 0.0);

    // Hemisphere ambient: cool indigo ground bounce below, sky blue above —
    // warm golden sun against indigo shadows makes blocks pop.
    // M19 Pass B: ambient + sun gently tinted by the planetary era.
    let hemi = mix(vec3<f32>(0.18, 0.24, 0.36), vec3<f32>(0.36, 0.44, 0.60), dot(material_n, up) * 0.5 + 0.5);
    var amb = mix(hemi, hemi * 0.30, local_night) * g.era_tint.rgb;
    let sun_i = mix(1.0, 0.16, local_night) * ring_shadow;
    var sun_col = mix(vec3<f32>(1.0, 0.94, 0.82), vec3<f32>(0.55, 0.66, 0.98), local_night) * g.era_tint.rgb;
    amb = amb + vec3<f32>(1.0, 0.48, 0.22) * twilight * 0.12;
    // Blend rather than adding a large warm term: golden hour stays warm
    // without pushing bright snow/ice surfaces into the bloom threshold.
    sun_col = mix(sun_col, vec3<f32>(1.0, 0.72, 0.42) * g.era_tint.rgb, golden_hour * 0.82);
    sun_col = sun_col + vec3<f32>(1.0, 0.48, 0.22) * twilight * 0.12;

    // Horizon occlusion belongs to the ambient/GI term, not the direct sun.
    if g.params.w < 0.5 {
        amb = amb * voxel_sky_ao(i.wpos, up);
    }

    let haze_day = mix(biome_haze(g.model_offset.w), vec3<f32>(0.48, 0.40, 0.32), golden_hour * 0.45);
    let ibl_diffuse = textureSampleLevel(ibl_cube, ibl_sampler, material_n, 4.0).rgb;
    if g.params.w < 0.5 {
        amb = mix(amb, ibl_diffuse * 0.62, surface_revealed * 0.68);
    }

    var col : vec3<f32> = albedo * (amb + sun_col * ndl * sun_i);
    col = col + sun_col * (0.06 * ndl * micro_bevel);
    if g.params.w < 0.5 {
        let uv = vec2<f32>(i.lp.x / i.lp.w * 0.5 + 0.5, 0.5 - i.lp.y / i.lp.w * 0.5);
        let far_uv = vec2<f32>(i.lp_far.x / i.lp_far.w * 0.5 + 0.5, 0.5 - i.lp_far.y / i.lp_far.w * 0.5);
        let shadow_map_factor = shadow_factor(uv, i.lp.z / i.lp.w * 0.5 + 0.5, far_uv, i.lp_far.z / i.lp_far.w * 0.5 + 0.5, ndl);
        let voxel_ray_shadow = ray_march_voxel_shadow(i.wpos, material_n, sun);
        let shadow = min(shadow_map_factor, mix(0.32, 1.0, voxel_ray_shadow));
        col = col * shadow;
        col = col * cloud_shadow_factor(i.wpos, t, sun_elev);

        // GGX sun highlight plus a restrained hemisphere sky-fill rim.
        // M28: backlit Cryo ice transmits a crisp cyan-sapphire glow through
        // bright snow and ice tiles, strongest on the sunlit side of the planet.
        if g.model_offset.w > 1.5 && g.model_offset.w < 2.5 {
            let back_scatter = pow(max(dot(-view_dir, sun), 0.0), 3.0) * 0.45 + (1.0 - max(dot(material_n, view_dir), 0.0)) * 0.35;
            let ice_weight = smoothstep(0.35, 0.75, dot(albedo, vec3<f32>(0.33)));
            col = col + vec3<f32>(0.12, 0.58, 0.88) * back_scatter * 0.24
                * ice_weight * (1.0 - local_night) * ring_shadow;
        }
        // Biome-specific PBR response: wet oceans, polished ice, dry rock and
        // molten volcanic surfaces now read differently under the same sun.
        var roughness = pbr.roughness;
        var f0 = pbr.f0;
        var spec_strength = 0.72;
        if (surface_revealed < 0.5) {
            roughness = 0.78;
            f0 = 0.04;
            spec_strength = 0.26;
            if (g.model_offset.w > 0.5 && g.model_offset.w < 1.5) {
                roughness = 0.38;
                f0 = 0.08;
                spec_strength = 0.48;
            } else if (g.model_offset.w > 1.5 && g.model_offset.w < 2.5) {
                roughness = 0.16;
                f0 = 0.14;
                spec_strength = 0.72;
            } else if (g.model_offset.w > 3.5) {
                roughness = 0.92;
                spec_strength = 0.08;
            }
        }
        roughness = mix(roughness, select(0.14, 0.26, surface_revealed > 0.5), wet);
        spec_strength = mix(spec_strength * drift_spec, 0.68, wet);
        col = col + vec3<f32>(1.0, 0.28, 0.04) * ember_rim * 0.28 * (0.65 + 0.35 * local_night);
        col = col + sun_col * ggx_specular(material_n, view_dir, sun, roughness, f0) * sun_i * spec_strength;
        let ibl_specular = textureSampleLevel(ibl_cube, ibl_sampler, reflect(-view_dir, material_n), roughness * 3.0).rgb;
        let ibl_fresnel = vec3<f32>(f0) + (vec3<f32>(1.0) - vec3<f32>(f0))
            * pow(1.0 - max(dot(material_n, view_dir), 0.0), 5.0);
        col = col + min(ibl_specular, vec3<f32>(1.5)) * ibl_fresnel
            * fog_vis * surface_revealed * mix(0.18, 1.0, 1.0 - local_night) * 0.72;
        if (g.model_offset.w > 1.5 && g.model_offset.w < 2.5) {
            let glitter = step(0.982, micro_noise) * ndl * (1.0 - local_night) * detail_fade;
            col = col + vec3<f32>(0.55, 0.82, 1.0) * glitter * 0.65;
        }
        let spec_fresnel = pow(1.0 - max(dot(material_n, view_dir), 0.0), 5.0);
        col = col + hemi * spec_fresnel * 0.08 * (1.0 - local_night);
    }

    // Milestone 36: densely packed dynamic lights with soft HDR rolloff.
    var pl : vec3<f32> = vec3<f32>(0.0);
    var water_point_spec : vec3<f32> = vec3<f32>(0.0);
    for (var li = 0u; li < 16u; li = li + 1u) {
        let radius = g.lights[li].w;
        if (radius <= 0.001) { break; }
        let to_l = g.lights[li].xyz - i.wpos;
        let dist = length(to_l);
        if (dist < radius) {
            let att = pow(1.0 - dist / radius, 2.0) / (1.0 + dist * dist * 0.18);
            let l_dir = to_l / max(dist, 0.001);
            let l_ndl = max(dot(material_n, l_dir), 0.15);
            let light = g.light_colors[li].rgb * g.light_colors[li].a;
            pl = pl + albedo * light * att * l_ndl * 0.85;
            if (g.params.w > 0.5) {
                water_point_spec = water_point_spec + light * ggx_specular(material_n, normalize(g.cam_pos.xyz - i.wpos), l_dir, 0.18, 0.02) * att * 0.85;
            } else if (surface_revealed > 0.5) {
                water_point_spec = water_point_spec + light * ggx_specular(material_n, normalize(g.cam_pos.xyz - i.wpos), l_dir, pbr.roughness, pbr.f0) * att * 0.55;
            }
        }
    }
    pl = pl / (1.0 + length(pl));
    col = col + pl;
    if (g.params.w < 0.5) {
        col = col + water_point_spec;
    }

    // M44: sparse warm-gold/cyan orbital city-light twinkles on the settled
    // night hemisphere (distance-gated so close-up grass stays clean).
    if g.params.w < 0.5 && local_night > 0.25 {
        let urban_mask = smoothstep(0.10, 0.45, length(pl));
        let orbit_fade = smoothstep(55.0, 145.0, length(g.cam_pos.xyz - i.wpos));
        let window_shimmer = step(0.90, micro_noise);
        let urban_glow = 0.28 * urban_mask * orbit_fade * smoothstep(0.25, 0.75, local_night) * window_shimmer;
        let urban_color = mix(vec3<f32>(1.0, 0.65, 0.24), vec3<f32>(0.35, 0.85, 1.0), step(0.95, micro_noise));
        col = col + urban_color * urban_glow;
    }

    // Emissive glow (AetherCore / Uranium / lanterns / lava) — stronger at night.
    col = col + albedo * material_emissive * mix(0.55, 2.4, local_night);

    if (cut_rim > 0.01) {
        let rim_col = select(vec3<f32>(0.98, 0.64, 0.22), vec3<f32>(0.24, 0.92, 1.0), g.curve.x >= 2.5);
        col = mix(col, rim_col * 1.45, cut_rim * 0.72);
    }
    col = col + holographic;

    if g.params.w > 0.5 {
        // M9 Bug 2: soft MULTI-DIRECTIONAL wave ripples (three trains at
        // different directions/frequencies — no single diagonal stripe at
        // grazing angles), smooth turquoise<->sapphire depth variation from
        // large-scale value noise (never a repeating band), gentle Fresnel
        // sky reflection + sun glint. Water skips self-shadowing entirely
        // (shadow_factor is gated to params.w < 0.5), so no acne stripes.
        let v = normalize(g.cam_pos.xyz - i.wpos);
        let wv = i.wpos.xz;
        // Dual-octave animated ripples perturb the normal for crisp GGX glints.
        let micro = vec3<f32>(
            sin(i.wpos.x * 5.3 + i.wpos.z * 2.1 + t * 3.1),
            0.0,
            sin(i.wpos.z * 4.7 - i.wpos.x * 1.9 - t * 2.6)
        );
        let r1 = sin(wv.x * 0.85 + wv.y * 0.38 - t * 1.5);
        let r2 = sin(wv.x * -0.31 + wv.y * 1.0 + t * 1.1);
        let r3 = sin((wv.x + wv.y) * 0.5 - t * 0.7);
        let rip = vec3<f32>(r1 * 0.5 + r3 * 0.22 + micro.x * 0.12, 0.0, r2 * 0.5 - r3 * 0.22 + micro.z * 0.12);
        let n2 = normalize(n + rip * 0.055);
        let ndl2 = max(dot(n2, sun), 0.0);
        // Recover the exact seafloor height so coastal shelves, mid-depth
        // water and deep basins retain the terrain's bathymetric silhouette.
        let floor_h = textureLoad(fog_atlas, fog_atlas_coord(up), 0).g * 255.0;
        let depth = clamp(max(5.0 - floor_h, 0.0) / 5.0, 0.0, 1.0);
        let shelf = 1.0 - smoothstep(0.0, 0.35, depth);
        let basin = smoothstep(0.7, 1.0, depth);
        var bathymetry = mix(vec3<f32>(0.02, 0.16, 0.38), vec3<f32>(0.10, 0.68, 0.72), shelf);
        bathymetry = mix(bathymetry, vec3<f32>(0.02, 0.16, 0.38), basin);
        var wcol : vec3<f32> = bathymetry * (0.52 + 0.62 * ndl2 * ring_shadow);
        // M28: animated dual-layer caustics shimmer across sunlit shelves.
        if shelf > 0.05 {
            let caustic_net = pow(abs(sin(wv.x * 2.7 + sin(wv.y * 2.1 + t * 1.4)) * cos(wv.y * 2.9 - sin(wv.x * 1.9 - t * 1.1))), 3.0);
            wcol = wcol + vec3<f32>(0.32, 0.88, 0.96) * caustic_net * shelf * (1.0 - local_night) * ring_shadow * 0.36;
        }
        wcol = wcol + albedo * 0.30; // keep the kind's fluid tint (lava/ice)
        // March the perturbed reflection ray through the same height atlas.
        // A hit darkens the Fresnel sky colour toward a subtle cliff teal.
        let refl = reflect(-v, n2);
        let refl_origin = i.wpos + n2 * 0.08;
        var cliff_hit = 0.0;
        for (var ri = 0; ri < 10; ri = ri + 1) {
            let rt = 1.0 + (11.0 / 9.0) * f32(ri);
            let rp = refl_origin + refl * rt;
            if (sample_terrain_r(normalize(rp)) > length(rp)) {
                cliff_hit = 1.0;
                break;
            }
        }
        // Fresnel sky reflection and a Blinn-Phong sun sparkle.
        let fres = pow(1.0 - max(dot(n2, v), 0.0), 4.0);
        let reflection_color = mix(
            vec3<f32>(0.30, 0.52, 0.72),
            textureSampleLevel(ibl_cube, ibl_sampler, refl, 0.5).rgb,
            1.0 - cliff_hit * 0.72
        );
        wcol = wcol + reflection_color * fres * (0.42 + 0.18 * (1.0 - local_night));
        let water_spec = ggx_specular(n2, v, sun, 0.18, 0.02);
        wcol = wcol + sun_col * water_spec * (1.0 - local_night) * ring_shadow * 0.65;
        wcol = wcol + water_point_spec;
        // Grazing Sunsets draw a broken golden specular path across oceans.
        let sun_path = pow(max(dot(reflect(-v, n2), sun), 0.0), 48.0);
        let grazing_sun = 1.0 - smoothstep(0.08, 0.42, sun_elev);
        let ripple_glint = 0.72 + 0.28 * sin(wv.x * 3.1 + wv.y * 2.3 + t * 1.7);
        wcol = wcol + vec3<f32>(1.0, 0.62, 0.22) * sun_path
            * grazing_sun * ripple_glint * (1.0 - local_night) * ring_shadow * 1.65;
        // Two incommensurate, slowly interfering wave trains create sparse
        // sunlit caustic sparks without a repeating diagonal band pattern.
        let caustic_a = sin(wv.x * 2.3 + wv.y * 1.7 + t * 1.8)
            * sin(wv.x * -1.1 + wv.y * 2.9 - t * 1.3);
        let caustic_b = sin(wv.x * 3.7 - wv.y * 1.3 - t * 2.1)
            * sin(wv.x * 0.9 + wv.y * 3.1 + t * 1.6);
        let caustic = pow(max(caustic_a * 0.5 + caustic_b * 0.5, 0.0), 5.0);
        wcol = wcol + vec3<f32>(0.42, 0.82, 1.0) * caustic * (1.0 - local_night) * 0.14;
        // Soft coastal foam (slow, low-frequency — no stripes).
        let foam_n = 0.6 + 0.4 * sin(t * 2.2 + i.wpos.x * 0.5 + i.wpos.z * 0.4);
        wcol = mix(wcol, vec3<f32>(0.92, 0.97, 1.0) * (0.5 + 0.5 * ndl2), i.aux * foam_n * 0.8);
        // M44: an animated lapping crest ribbon inside the coastal foam mask.
        let ripple = rip.x;
        let wave_band = smoothstep(0.35, 0.85, sin(i.aux * 14.0 - t * 2.6 + ripple * 3.2) * 0.5 + 0.5) * smoothstep(0.05, 0.55, i.aux);
        let seafoam = vec3<f32>(0.90, 0.97, 1.0) * (0.30 + 0.70 * (1.0 - local_night));
        wcol = mix(wcol, seafoam, wave_band * 0.42);
        // A fine animated ribbon tracks the actual bathymetric shoreline,
        // independently of the baked foam mask used by the mesher.
        let shoreline = 1.0 - smoothstep(0.12, 0.16, depth);
        let shore_noise = vnoise2(wv * 1.7 + vec2<f32>(t * 0.42, -t * 0.31));
        let shore_wave = smoothstep(0.38, 0.72, shore_noise * 0.75 + 0.25 * sin(wv.x * 2.1 + wv.y * 1.7 - t * 2.4) * 0.5 + 0.125);
        wcol = mix(wcol, vec3<f32>(0.82, 0.98, 1.0), shoreline * shore_wave * 0.58);
        wcol = wcol * cloud_shadow_factor(i.wpos, t, sun_elev);
        if (cut_rim > 0.01) {
            let rim_col = select(vec3<f32>(0.98, 0.64, 0.22), vec3<f32>(0.24, 0.92, 1.0), g.curve.x >= 2.5);
            wcol = mix(wcol, rim_col * 1.45, cut_rim * 0.72);
        }
        wcol = wcol + holographic;
        // M9 Bug 5: gentle distance haze matched to the sky horizon.
        let hz = smoothstep(90.0, 520.0, length(g.cam_pos.xyz - i.wpos)) * mix(0.5, 0.18, local_night);
        wcol = mix(wcol, mix(haze_day, vec3<f32>(0.045, 0.06, 0.10), local_night), hz);
        if (i.emissive > 0.25 && g.model_offset.w > 2.5 && g.model_offset.w < 3.5) {
            let convection = i.wpos * 0.72 + vec3<f32>(t * 0.055, -t * 0.035, t * 0.045);
            let plate_noise = vnoise3(convection);
            let ridge = 1.0 - abs(plate_noise * 2.0 - 1.0);
            let detail = vnoise3(convection * 2.13 + vec3<f32>(11.7, 3.1, 7.9));
            let detail_ridge = 1.0 - abs(detail * 2.0 - 1.0);
            let magma_crack = pow(clamp(ridge * 0.78 + detail_ridge * 0.22, 0.0, 1.0), 7.0);
            let basalt = vec3<f32>(0.055, 0.045, 0.052) * (0.75 + 0.35 * detail);
            let molten = mix(vec3<f32>(0.85, 0.12, 0.015), vec3<f32>(1.0, 0.58, 0.10), detail);
            wcol = mix(basalt, molten, magma_crack) * (0.82 + 0.18 * (1.0 - local_night));
            let magma_fresnel = pow(1.0 - max(dot(n, v), 0.0), 4.0);
            wcol = wcol + vec3<f32>(0.20, 0.32, 0.42) * magma_fresnel * 0.04;
        } else if (i.emissive > 0.25) {
            let crust = vnoise2(i.wpos.xz * 0.42 + vec2<f32>(t * 0.035, -t * 0.025));
            wcol = i.color * (1.25 + 0.55 * i.emissive) * (0.88 + 0.24 * crust);
            let magma_fresnel = pow(1.0 - max(dot(n, v), 0.0), 4.0);
            wcol = wcol + vec3<f32>(0.20, 0.32, 0.42) * magma_fresnel * 0.08;
        }
        wcol = apply_mist(wcol, i.wpos, fog_vis, sun_elev, i.emissive);
        return vec4<f32>(wcol, 0.86 * g.params.x);
    }
    // M9 Bug 5: gentle distance atmospheric haze matched to the sky horizon —
    // distant terrain dissolves into the cerulean horizon so the planet feels
    // vast and lush instead of hard-edged.
    let hz = smoothstep(90.0, 520.0, length(g.cam_pos.xyz - i.wpos)) * mix(0.5, 0.18, local_night);
    col = mix(col, mix(haze_day, vec3<f32>(0.045, 0.06, 0.10), local_night), hz);
    col = apply_mist(col, i.wpos, fog_vis, sun_elev, i.emissive);
    // M8: clean alpha LOD handoff (params.x = voxel_fade) — the matched
    // R=140 globe texture takes over seamlessly at dist 240..320.
    return vec4<f32>(col, g.params.x);
}