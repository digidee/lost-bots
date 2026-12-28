// Procedural biome environment: sharp, GGX-prefiltered, and irradiance mips.

struct IblGlobal {
    sun_dir: vec4<f32>,
    params: vec4<f32>, // theme, night, mip, roughness
};

@group(0) @binding(0) var<uniform> g : IblGlobal;
@group(0) @binding(1) var output : texture_storage_2d_array<rgba16float, write>;

fn hash13(p : vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}

fn cube_direction(face : u32, uv : vec2<f32>) -> vec3<f32> {
    let u = uv.x;
    let v = uv.y;
    if (face == 0u) { return vec3<f32>(1.0, -v, -u); }
    if (face == 1u) { return vec3<f32>(-1.0, -v, u); }
    if (face == 2u) { return vec3<f32>(u, 1.0, v); }
    if (face == 3u) { return vec3<f32>(u, -1.0, -v); }
    if (face == 4u) { return vec3<f32>(u, -v, 1.0); }
    return vec3<f32>(-u, -v, -1.0);
}

fn basis(dir : vec3<f32>) -> mat2x3<f32> {
    var tangent = cross(dir, vec3<f32>(0.0, 1.0, 0.0));
    if (length(tangent) < 0.01) {
        tangent = cross(dir, vec3<f32>(1.0, 0.0, 0.0));
    }
    tangent = normalize(tangent);
    let bitangent = normalize(cross(dir, tangent));
    return mat2x3<f32>(tangent, bitangent);
}

fn biome_sky(theme : f32) -> vec3<f32> {
    if (theme < 0.5) { return vec3<f32>(0.16, 0.38, 0.78); }
    if (theme < 1.5) { return vec3<f32>(0.08, 0.42, 0.58); }
    if (theme < 2.5) { return vec3<f32>(0.18, 0.24, 0.42); }
    if (theme < 3.5) { return vec3<f32>(0.48, 0.20, 0.075); }
    return vec3<f32>(0.58, 0.38, 0.16);
}

fn biome_horizon(theme : f32) -> vec3<f32> {
    if (theme < 0.5) { return vec3<f32>(0.42, 0.62, 0.88); }
    if (theme < 1.5) { return vec3<f32>(0.24, 0.70, 0.76); }
    if (theme < 2.5) { return vec3<f32>(0.40, 0.42, 0.58); }
    if (theme < 3.5) { return vec3<f32>(0.82, 0.38, 0.12); }
    return vec3<f32>(0.82, 0.62, 0.32);
}

fn biome_ground(theme : f32) -> vec3<f32> {
    if (theme < 0.5) { return vec3<f32>(0.075, 0.15, 0.045); }
    if (theme < 1.5) { return vec3<f32>(0.015, 0.12, 0.20); }
    if (theme < 2.5) { return vec3<f32>(0.32, 0.46, 0.58); }
    if (theme < 3.5) { return vec3<f32>(0.035, 0.025, 0.028); }
    return vec3<f32>(0.38, 0.23, 0.085);
}

fn environment(dir_in : vec3<f32>) -> vec3<f32> {
    let dir = normalize(dir_in);
    let theme = g.params.x;
    let night = g.params.y;
    let day = 1.0 - night;
    let sun = normalize(g.sun_dir.xyz);
    let upper = smoothstep(-0.08, 0.20, dir.y);
    let gradient = pow(clamp(dir.y, 0.0, 1.0), 0.55);
    let sky = mix(biome_horizon(theme), biome_sky(theme), gradient);
    let ground = biome_ground(theme) * (0.72 + 0.28 * hash13(floor(dir * 48.0)));
    var color = mix(ground * mix(0.10, 1.0, day), sky * mix(0.075, 1.0, day), upper);

    let sun_dot = max(dot(dir, sun), 0.0);
    let sun_disc = smoothstep(0.99965, 0.99992, sun_dot) * 5.0;
    let mie_halo = pow(sun_dot, 90.0) * 0.20 + pow(sun_dot, 12.0) * 0.035;
    let sun_col = mix(vec3<f32>(1.0, 0.94, 0.80), vec3<f32>(1.0, 0.48, 0.18), night * 0.45);
    color = color + sun_col * (sun_disc + mie_halo) * upper * day;

    let ring_n = normalize(vec3<f32>(-0.371572, 0.834565, 0.406737));
    let ring_band = 1.0 - smoothstep(0.012, 0.050, abs(dot(dir, ring_n)));
    let ring_detail = 0.48 + 0.26 * sin(dir.x * 71.0 + dir.z * 43.0)
        + 0.18 * sin(dir.z * 137.0 - dir.x * 29.0);
    let cassini = 1.0 - smoothstep(0.48, 0.53, abs(sin(dir.x * 19.0 + dir.z * 11.0)));
    color = color + vec3<f32>(0.42, 0.35, 0.26) * ring_band * ring_detail * cassini * 0.12 * day;

    if (theme >= 1.5 && theme < 2.5 && dir.y > 0.38) {
        let ribbon = pow(0.5 + 0.5 * sin(dir.x * 19.0 + dir.z * 13.0 + dir.y * 8.0), 5.0);
        let polar = smoothstep(0.38, 0.85, dir.y);
        color = color + mix(vec3<f32>(0.08, 0.95, 0.62), vec3<f32>(0.38, 0.24, 0.95), ribbon)
            * ribbon * polar * day * 0.22;
    }

    let star = step(0.9975, hash13(floor(dir * 420.0)));
    let star_twinkle = 0.55 + 0.45 * hash13(floor(dir * 420.0) + 19.0);
    color = color + vec3<f32>(0.65, 0.76, 1.0) * star * star_twinkle * night * upper * 0.65;
    return max(color, vec3<f32>(0.0));
}

fn filtered_environment(dir : vec3<f32>, mip : u32) -> vec3<f32> {
    let axes = basis(dir);
    if (mip == 4u) {
        var irradiance = vec3<f32>(0.0);
        for (var i = 0u; i < 32u; i = i + 1u) {
            let radial = sqrt((f32(i) + 0.5) / 32.0);
            let axial = sqrt(max(1.0 - radial * radial, 0.0));
            let phi = f32(i) * 2.399963229728653;
            let sample_dir = normalize(axes[0] * (radial * cos(phi))
                + axes[1] * (radial * sin(phi)) + dir * axial);
            irradiance = irradiance + environment(sample_dir);
        }
        return irradiance * (3.14159265359 / 32.0);
    }
    let roughness = clamp(g.params.w, 0.0, 1.0);
    let alpha = max(0.025, roughness * roughness);
    let radius = atan(alpha) * 1.8;
    var filtered = vec3<f32>(0.0);
    for (var i = 0u; i < 16u; i = i + 1u) {
        let radial = sqrt((f32(i) + 0.5) / 16.0) * radius;
        let phi = f32(i) * 2.399963229728653;
        let sample_dir = normalize(dir + axes[0] * (radial * cos(phi))
            + axes[1] * (radial * sin(phi)));
        filtered = filtered + environment(sample_dir);
    }
    return filtered / 16.0;
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) id : vec3<u32>) {
    let dims = textureDimensions(output);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(dims) * 2.0 - vec2<f32>(1.0);
    let dir = cube_direction(id.z, uv);
    let mip = u32(round(g.params.z));
    let color = select(environment(dir), filtered_environment(dir, mip), mip > 0u);
    textureStore(output, vec2<i32>(id.xy), i32(id.z), vec4<f32>(color, 1.0));
}
