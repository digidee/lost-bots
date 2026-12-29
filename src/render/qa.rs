#[cfg(test)]
use super::*;

/// M142: serializes headless GPU/Renderer creation across parallel test
/// threads so concurrent `Renderer::new` allocations (shadow maps, post-FX
/// textures, model libraries) never exhaust VRAM under `cargo test --release`.
static HEADLESS_GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock_headless_gpu() -> std::sync::MutexGuard<'static, ()> {
    HEADLESS_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
use crate::voxel::block::Block;
use crate::voxel::Face;


#[test]
fn render_time_interpolates_monotonically_and_clamps_frame_alpha() {
    for tick in 0..64 {
        assert_eq!(render_time(tick, 1.0), render_time(tick + 1, 0.0));
        let mut previous = render_time(tick, 0.0);
        for step in 1..=144 {
            let current = render_time(tick, step as f32 / 144.0);
            assert!(current > previous);
            previous = current;
        }
    }
    assert_eq!(render_time(7, -0.5), render_time(7, 0.0));
    assert_eq!(render_time(7, 1.5), render_time(7, 1.0));
}

#[test]
fn cloud_radius_clears_crust_and_stays_below_halo() {
    const { assert!(CLOUD_RADIUS > PLANET_R + 12.0 && CLOUD_RADIUS < HALO_RADIUS); }
}

#[test]
fn swirling_coriolis_clouds_include_biome_underglow_and_compile() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/clouds.wgsl");
    for expected in [
        "let shear = vec3<f32>(i.nrm.y * 1.35, -t * 1.15, i.nrm.x * 0.85);",
        "let wisp_density = cloud_fbm(p * 2.15 + shear, -t * 1.3);",
        "let base_density = clamp(cloud_fbm(p, t) * 0.72 + wisp_density * 0.42, 0.0, 1.0);",
        "smoothstep(0.35, 0.78, abs(i.nrm.y)) * (0.25 + 0.75 * local_night) * 0.22",
        "vec3<f32>(1.0, 0.36, 0.08) * (0.35 + 0.65 * local_night) * 0.26",
    ] {
        assert!(shader.contains(expected), "missing cloud shader term: {expected}");
    }
    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn biome_unique_lunar_surface_and_ring_shadows_compile() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/moon.wgsl");
    for expected in [
        "fn ring_shadow_factor(wpos : vec3<f32>, sun : vec3<f32>) -> f32",
        "let cassini = 1.0 - smoothstep(0.61, 0.63, r)",
        "let magma_noise = fbm3(n * 7.2 + vec3<f32>(1.7, -2.3, 0.9));",
        "let caldera = smoothstep(0.64, 0.82, magma_noise)",
        "let magma_glow = vec3<f32>(1.0, 0.34, 0.06)",
        "let stripe = pow(1.0 - abs(sin(n.x * 16.0 + n.z * 11.0 + terrain * 5.5)), 12.0);",
        "let cryo_rift = vec3<f32>(0.24, 0.82, 1.0)",
    ] {
        assert!(shader.contains(expected), "missing moon shader term: {expected}");
    }

    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn halo_radius_clears_crust_and_mountains() {
    const { assert!(HALO_RADIUS > PLANET_R + 14.0); }
}

#[test]
fn triplanar_pbr_terrain_materials_are_wired_and_compile() {
    let _gpu_guard = lock_headless_gpu();
    let wgsl = include_str!("../shaders/voxel.wgsl");
    assert!(wgsl.contains("fn triplanar_sample"));
    assert!(wgsl.contains("fn eval_triplanar_pbr"));
    let gpu = crate::gpu::Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn entity_procedural_pbr_detail_is_wired_and_compiles() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/entity.wgsl");
    for expected in [
        "struct EntityPbrDetail",
        "fn eval_entity_pbr_detail",
        "1.0 - smoothstep(30.0, 120.0, cam_dist)",
        "detail = eval_entity_pbr_detail(i.local_pos, i.local_n",
        "i.detail_mask > 0.5",
        "detail.ao",
    ] {
        assert!(shader.contains(expected), "missing entity PBR detail term: {expected}");
    }
    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn solid_ibl_shader_bindings_and_all_pipelines_compile() {
    let _gpu_guard = lock_headless_gpu();
    for shader in [
        include_str!("../shaders/voxel.wgsl"),
        include_str!("../shaders/entity.wgsl"),
    ] {
        for expected in ["ibl_cube", "texture_depth_2d_array", "light_view_proj_far"] {
            assert!(shader.contains(expected), "missing IBL shader binding: {expected}");
        }
    }
    let gpu = crate::gpu::Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn ibl_cubemap_dirty_flag_caches_and_updates_every_theme() {
    let _gpu_guard = lock_headless_gpu();
    let gpu = crate::gpu::Gpu::headless();
    let mut ibl = ibl::IblCubemap::new(&gpu.device);
    let sun = Vec3::new(0.3, 0.8, -0.5).normalize();

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    assert!(ibl.update(&mut encoder, &gpu.queue, 0, sun, 0.25));
    assert_eq!(ibl.dispatch_count, 5);
    gpu.queue.submit(std::iter::once(encoder.finish()));
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    let dispatch_count = ibl.dispatch_count;
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    assert!(!ibl.update(&mut encoder, &gpu.queue, 0, sun, 0.25));
    assert_eq!(ibl.dispatch_count, dispatch_count);

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    assert!(ibl.update(&mut encoder, &gpu.queue, 0, Vec3::Y, 0.25));
    assert_eq!(ibl.dispatch_count, dispatch_count + 5);
    gpu.queue.submit(std::iter::once(encoder.finish()));
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    for theme in 0..5 {
        let dispatch_count = ibl.dispatch_count;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        assert!(ibl.update(&mut encoder, &gpu.queue, theme, sun, theme as f32 * 0.2));
        assert_eq!(ibl.dispatch_count, dispatch_count + 5);
        gpu.queue.submit(std::iter::once(encoder.finish()));
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }
}

#[test]
fn rgb_png_has_valid_chunks_crcs_scanlines_and_adler() {
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff;
        for &byte in bytes {
            crc ^= byte as u32;
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (0u32.wrapping_sub(crc & 1)));
            }
        }
        !crc
    }

    fn adler32(bytes: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in bytes {
            a = (a + byte as u32) % 65_521;
            b = (b + a) % 65_521;
        }
        (b << 16) | a
    }

    let rgb: Vec<u8> = (0..36).collect();
    let png = encode_rgb_png(4, 3, &rgb);
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let mut chunks = Vec::new();
    let mut offset = 8;
    while offset < png.len() {
        let len = u32::from_be_bytes(png[offset..offset + 4].try_into().unwrap()) as usize;
        let kind = png[offset + 4..offset + 8].to_vec();
        let data_start = offset + 8;
        let data_end = data_start + len;
        let expected_crc = u32::from_be_bytes(png[data_end..data_end + 4].try_into().unwrap());
        assert_eq!(crc32(&png[offset + 4..data_end]), expected_crc);
        chunks.push((kind, png[data_start..data_end].to_vec()));
        offset = data_end + 4;
    }
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].0, b"IHDR");
    assert_eq!(chunks[0].1, [0, 0, 0, 4, 0, 0, 0, 3, 8, 2, 0, 0, 0]);
    assert_eq!(chunks[1].0, b"IDAT");
    assert_eq!(chunks[2].0, b"IEND");
    assert!(chunks[2].1.is_empty());

    let zlib = &chunks[1].1;
    assert_eq!(&zlib[..2], &[0x78, 0x01]);
    assert_eq!(zlib[2] & 1, 1);
    let len = u16::from_le_bytes(zlib[3..5].try_into().unwrap()) as usize;
    assert_eq!(!u16::from_le_bytes(zlib[5..7].try_into().unwrap()) as usize, len);
    let raw: Vec<u8> = rgb
        .as_chunks::<12>()
        .0
        .iter()
        .flat_map(|row| std::iter::once(0).chain(row.iter().copied()))
        .collect();
    assert_eq!(&zlib[7..7 + len], raw);
    let checksum = u32::from_be_bytes(zlib[zlib.len() - 4..].try_into().unwrap());
    assert_eq!(checksum, adler32(&raw));
    assert_eq!(zlib.len(), 2 + 5 + raw.len() + 4);
}

#[test]
fn headless_capture_writes_png_and_cleans_up() {
    let _gpu_guard = lock_headless_gpu();
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    let camera = camera::OrbitCamera::default();
    let path = std::env::temp_dir().join(format!("lost-bots-capture-{}.png", std::process::id()));
    renderer
        .capture_png(
            &mut sim,
            &[],
            &[],
            &[],
            &camera,
            &HashMap::new(),
            0,
            0,
            0.5,
            [17, 13],
            &path,
        )
        .unwrap();
    let png = std::fs::read(&path).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn renderer_reset_clears_temporal_history() {
    let _gpu_guard = lock_headless_gpu();
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    renderer.post.set_temporal_history_for_test();

    renderer.reset_temporal_history();

    assert!(renderer.post.temporal_history_is_reset());
}

#[test]
fn toggle_supersample_alternates_and_resets_temporal_history() {
    let _gpu_guard = lock_headless_gpu();
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    renderer.supersample = 2;

    for expected in [1, 2] {
        renderer.post.set_temporal_history_for_test();
        assert_eq!(renderer.toggle_supersample(), expected);
        assert!(renderer.post.temporal_history_is_reset());
    }
}

#[test]
fn entity_shader_uses_ring_shadows_and_spherical_ibl() {
    let shader = include_str!("../shaders/entity.wgsl");
    assert!(shader.contains("ring_shadow_factor"));
    assert!(shader.contains("textureSampleLevel(ibl_cube, ibl_sampler, reflection_dir"));
}

#[test]
fn sun_modes_are_unit_length_and_orbit_is_continuous() {
    for mode in [SunMode::Day, SunMode::Sunset, SunMode::Orbit] {
        for time_secs in [0.0, 0.1, 1.0, 25.0] {
            assert!((sun_direction(mode, time_secs).length() - 1.0).abs() < 1e-5);
        }
    }
    let a = sun_direction(SunMode::Orbit, 1.0);
    let b = sun_direction(SunMode::Orbit, 1.1);
    assert!((a - b).length() < 0.01);
    assert!(a.dot(b) < 0.99999);
}

#[test]
fn moon_orbit_is_clear_continuous_and_pipeline_submits() {
    let _gpu_guard = lock_headless_gpu();
    let moon_shader = include_str!("../shaders/moon.wgsl");
    assert!(moon_shader.contains("backlit_rim"));
    assert!(moon_shader.contains("blood_eclipse"));
    for time in [0.0, 0.01, 1.0, 25.0, 100.0] {
        assert!(moon_position(time).length() > 155.0);
    }
    assert!((moon_position(1.0) - moon_position(1.01)).length() < 0.05);

    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    let mut camera = camera::OrbitCamera::default();
    camera.dist = camera::PRESET_GLOBE;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("moon-smoke-target"), dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    renderer.render(&mut sim, &[], &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[test]
fn moonlight_glint_shader_source_and_headless_pipeline() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/raytrace.wgsl");
    assert!(shader.contains("fn sample_moonlight_glint(origin: vec3<f32>, n: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, time: f32) -> vec3<f32>"));
    assert!(shader.contains("let moon_above = smoothstep(0.0, 0.14, dot(n, to_moon));"));
    assert!(shader.contains("let night_weight = 1.0 - smoothstep(-0.08, 0.35, dot(n, sun));"));
    assert!(shader.contains("let eclipse = select(1.0, smoothstep(61.5, 67.5, axis_dist), b < 0.0);"));
    assert!(shader.contains("vec3<f32>(0.68, 0.80, 1.0)"));
    assert!(shader.contains("vec3<f32>(0.88, 0.28, 0.14)"));
    assert!(shader.contains("+ sample_moonlight_glint(origin, n, ray, sun, ru.params.z)"));
    assert!(shader.contains("clamp(reflection, vec3<f32>(0.0), vec3<f32>(0.55))"));

    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn moon_shader_orbit_constants_match_rust_and_render() {
    let _gpu_guard = lock_headless_gpu();
    for shader in [include_str!("../shaders/raytrace.wgsl"), include_str!("../shaders/ring.wgsl")] {
        assert!(shader.contains("time * 0.025 - radians(172.0)"));
        assert!(shader.contains("radians(10.0)"));
        assert!(shader.contains("* 174.0;"));
    }
    for time in [0.0, 1.0, 25.0, 100.0] {
        let angle = time * 0.025 - 172.0f32.to_radians();
        let tilt = 10.0f32.to_radians();
        let expected = Vec3::new(angle.cos() * 174.0, -angle.sin() * tilt.sin() * 174.0, angle.sin() * tilt.cos() * 174.0);
        assert!((moon_position(time) - expected).length() < 1e-4);
    }

    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    renderer.set_ray_tracing(true);
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    let mut camera = camera::OrbitCamera::default();
    camera.dist = camera::PRESET_GLOBE;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("moon-consistency-target"), dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    renderer.render(&mut sim, &[], &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[test]
fn material_emissive_atlas_packing() {
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    let tile = |u| TileCoord::new(Face::PosY, u, 1);
    let tiles = [tile(1), tile(2), tile(3), tile(4), tile(5), tile(6), tile(7), tile(8), tile(9), tile(10)];
    for &t in &tiles {
        sim.level.world.set_height(t, 12);
    }
    sim.level.world.overlay.insert(tiles[0], Block::Stone);
    sim.level.world.set_height(tiles[1], 1);
    sim.level.world.overlay.insert(tiles[2], Block::Ice);
    sim.level.world.overlay.insert(tiles[3], Block::Lava);
    sim.level.teleporters = vec![(tiles[4], tiles[5])];
    sim.level.gates = vec![
        crate::sim::Gate { plate: tiles[4], barrier: tiles[6], kind: crate::sim::GateKind::Barrier, open: false },
        crate::sim::Gate { plate: tiles[4], barrier: tiles[7], kind: crate::sim::GateKind::Barrier, open: true },
    ];
    sim.level.pod_tile = tiles[8];
    sim.level.ship_tile = tiles[9];
    sim.level.revealed.insert(tiles[9]);

    assert_eq!(material_atlas_texel(&sim, tiles[0], true), [255, 12, 0, 0]);
    assert_eq!(material_atlas_texel(&sim, tiles[1], true)[2..], [85, 0]);
    assert_eq!(material_atlas_texel(&sim, tiles[2], true)[2..], [170, 0]);
    assert_eq!(material_atlas_texel(&sim, tiles[3], false), [0, 12, 255, 255]);
    assert_eq!(material_atlas_texel(&sim, tiles[4], true)[3], 85);
    assert_eq!(material_atlas_texel(&sim, tiles[5], true)[3], 170);
    assert_eq!(material_atlas_texel(&sim, tiles[6], true)[3], 170);
    assert_eq!(material_atlas_texel(&sim, tiles[7], true)[3], 85);
    assert_eq!(material_atlas_texel(&sim, tiles[8], true)[3], 85);
    assert_eq!(material_atlas_texel(&sim, tiles[9], true)[3], 85);
}

#[test]
fn collect_dynamic_lights_prioritizes_props_and_night_headlights() {
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    let tile = |face, u| TileCoord::new(face, u, 20);
    sim.bots.clear();
    sim.level.pod_tile = tile(Face::PosY, 1);
    sim.level.ship_tile = tile(Face::PosY, 2);
    sim.level.teleporters = vec![(tile(Face::PosY, 3), tile(Face::PosY, 4))];
    sim.level.gates = vec![
        crate::sim::Gate { plate: tile(Face::PosY, 5), barrier: tile(Face::PosY, 6), kind: crate::sim::GateKind::Barrier, open: false },
        crate::sim::Gate { plate: tile(Face::PosY, 7), barrier: tile(Face::PosY, 8), kind: crate::sim::GateKind::Barrier, open: true },
    ];
    for u in 1..=9 { sim.level.revealed.insert(tile(Face::PosY, u)); }

    let mut bomber = crate::sim::Bot::new(1, tile(Face::PosY, 9), (1, 0), 7);
    bomber.bomb_ticks = Some(3);
    let night_tile = tile(Face::PosX, 20);
    sim.level.revealed.insert(night_tile);
    let night_bot = crate::sim::Bot::new(2, night_tile, (1, 0), 7);
    let day_bot = crate::sim::Bot::new(3, tile(Face::PosY, 10), (1, 0), 7);
    sim.bots.extend([bomber, night_bot, day_bot]);

    let (lights, colors) = collect_dynamic_lights(&sim, 0.5, Vec3::Y);
    let pod = sim.level.pod_tile.surface_pos(sim.level.world.height(sim.level.pod_tile)) + sim.level.pod_tile.normal() * 0.8;
    assert!((Vec3::from_slice(&lights[0][..3]) - pod).length() < 1e-5);
    assert_eq!(lights[0][3], 6.5);
    assert_eq!(colors[0], [1.0, 0.72, 0.25, 1.3]);
    assert_eq!(colors[1], [0.25, 0.88, 1.0, 1.8]);
    assert_eq!(colors[2], [1.0, 0.25, 0.08, colors[2][3]]);
    assert!(colors[2][3] > 0.0 && colors[2][3] <= 2.2);
    assert_eq!(colors[3], [0.12, 0.88, 1.0, 1.5]);
    assert_eq!(colors[4], [1.0, 0.20, 0.78, 1.5]);
    assert_eq!(colors[5], [1.0, 0.14, 0.18, 1.4]);
    assert_eq!(colors[6], [0.15, 1.0, 0.45, 1.4]);
    assert_eq!(colors[7], [1.0, 0.72, 0.12, 0.9]);
    assert_eq!(colors[8], [0.15, 1.0, 0.45, 0.9]);
    assert_eq!(lights[9][3], 4.8);
    assert_eq!(colors[9], [1.0, 0.86, 0.62, 1.4]);
    assert_eq!(lights[10][3], 0.0);
}

#[test]
fn revealed_landmarks_fill_only_remaining_light_slots() {
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(2, 1));
    sim.bots.clear();
    sim.level.teleporters.clear();
    sim.level.gates.clear();
    sim.level.revealed.clear();
    assert!(entities::revealed_landmark_lights(&sim).is_empty());

    sim.level.revealed.extend([sim.level.pod_tile, sim.level.ship_tile]);
    for index in 0..14 {
        let tile = TileCoord::new(Face::PosY, 10 + index, 20);
        let mut bot = crate::sim::Bot::new(index as u64, tile, (1, 0), 7);
        bot.bomb_ticks = Some(3);
        sim.bots.push(bot);
        sim.level.revealed.insert(tile);
    }
    let gameplay = collect_dynamic_lights(&sim, 0.5, Vec3::Y);

    let mut with_landmarks = sim;
    with_landmarks.level.revealed = Face::ALL.into_iter().flat_map(|face| {
        (0..crate::voxel::FACE_N).flat_map(move |u| {
            (0..crate::voxel::FACE_N).map(move |v| TileCoord::new(face, u, v))
        })
    }).collect();
    assert!(!entities::revealed_landmark_lights(&with_landmarks).is_empty());
    assert_eq!(collect_dynamic_lights(&with_landmarks, 0.5, Vec3::Y), gameplay);

    with_landmarks.bots.clear();
    let (_, colors) = collect_dynamic_lights(&with_landmarks, 0.5, Vec3::Y);
    assert_eq!(colors[0], [1.0, 0.72, 0.25, 1.3]);
    assert_eq!(colors[1], [0.25, 0.88, 1.0, 1.8]);
    assert_eq!(colors[2], [0.14, 0.92, 1.0, 1.25]);
}

#[test]
fn atmosphere_shaders_have_biome_haze_and_meteor_streaks() {
    let voxel = include_str!("../shaders/voxel.wgsl");
    for palette in [
        "vec3<f32>(0.30, 0.50, 0.82)",
        "vec3<f32>(0.24, 0.58, 0.86)",
        "vec3<f32>(0.46, 0.64, 0.86)",
        "vec3<f32>(0.72, 0.42, 0.22)",
        "vec3<f32>(0.76, 0.62, 0.40)",
    ] {
        assert!(voxel.contains(palette));
    }
    assert!(voxel.contains("mix(biome_haze(g.model_offset.w), vec3<f32>(0.48, 0.40, 0.32), golden_hour * 0.45)"));
    let background = include_str!("../shaders/background.wgsl");
    assert!(background.contains("fn meteor_streak(dir : vec3<f32>, time : f32) -> vec3<f32>"));
}

#[test]
fn voxel_shader_has_biome_mist_and_survey_frontier() {
    let shader = include_str!("../shaders/voxel.wgsl");
    for tint in [
        "vec3<f32>(0.06, 0.14, 0.18)",
        "vec3<f32>(0.10, 0.15, 0.22)",
        "vec3<f32>(0.11, 0.065, 0.055)",
        "vec3<f32>(0.16, 0.12, 0.07)",
    ] {
        assert!(shader.contains(tint));
    }
    assert!(shader.contains("let frontier = smoothstep(0.08, 0.45, vis) * (1.0 - smoothstep(0.55, 0.92, vis));"));
    assert!(shader.contains("vec3<f32>(0.16, 0.78, 0.96) * frontier * (0.14 + 0.08 * sin(g.params.z * 2.4 + swirl * 6.0))"));
    assert!(shader.contains("if (g.curve.x < 0.5)"));
    assert!(shader.contains("g.curve.x > 2.5"));
    assert!(shader.contains("let moss_lip"));
    assert!(shader.contains("let terracotta"));
}

#[test]
fn halo_aurora_is_separate_and_biome_pipelines_submit() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/halo.wgsl");
    assert!(shader.contains("var aurora_term = vec3<f32>(0.0);"));
    assert!(shader.contains("aurora * ribbon * polar * pow(fres, 0.75) * shimmer"));
    assert!(shader.contains("col * fres + outer_limb * outer_fres * 0.34 + aurora_term"));
    assert!(shader.contains("let outer_feather = smoothstep(0.0, 0.34, ndv);"));
    assert!(shader.contains(") * outer_feather * g.params.x"));
    assert!(shader.contains("vec3<f32>(1.0, 0.36, 0.10) * outer_fres * 0.24"));

    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(3, 42));
    let mut camera = camera::OrbitCamera::default();
    camera.dist = camera::PRESET_GLOBE;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("halo-aurora-target"), dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    renderer.render(&mut sim, &[], &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[test]
fn taa_shader_and_consecutive_headless_frames_validate() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/tonemap.wgsl");
    for expected in [
        "struct TaaUniforms",
        "fn fs_taa",
        "var n_min",
        "var n_max",
        "let prev_uv",
        "clamp(history.rgb, n_min, n_max)",
    ] {
        assert!(shader.contains(expected), "missing TAA shader term: {expected}");
    }

    let gpu = Gpu::headless();
    let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut renderer = Renderer::new(&gpu);
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    let camera = camera::OrbitCamera::default();
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("taa-smoke-target"), dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    assert_eq!(renderer.post.taa_jitter_ndc([64, 64]), glam::Vec2::ZERO);
    for _ in 0..2 {
        renderer.render(&mut sim, &[], &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
    }
    assert_ne!(renderer.post.taa_jitter_ndc([64, 64]), glam::Vec2::ZERO);
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert!(pollster::block_on(error_scope.pop()).is_none());
}

#[test]
fn headless_frame_submits_with_solid_crust_and_xray_pipelines() {
    let _gpu_guard = lock_headless_gpu();
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    sim.level.world.cutaway_mode = crate::voxel::CutawayMode::CoreXRay;
    let camera = camera::OrbitCamera::default();
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("smoke-target"), dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    for _ in 0..2 {
        renderer.render(&mut sim, &[], &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
    }
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[test]
fn headless_cloud_and_voxel_shaders_compile_and_submit() {
    let _gpu_guard = lock_headless_gpu();
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    let mut camera = camera::OrbitCamera::default();
    camera.dist = 200.0;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cloud-voxel-smoke-target"), dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    renderer.render(&mut sim, &[], &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[test]
fn cryo_aurora_reflections_are_gated_wired_and_compile() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/raytrace.wgsl");
    assert!(shader.contains("fn sample_aurora_reflection(n: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, theme: f32, time: f32)"));
    assert!(shader.contains("theme <= 1.5 || theme >= 2.5"));
    assert!(shader.contains("sample_aurora_reflection(n, ray, sun, ru.temporal.z, ru.params.z)"));
    assert!(shader.contains("clamp(reflection, vec3<f32>(0.0), vec3<f32>(0.55))"));

    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn volcanic_sky_glow_and_glass_reflections_are_gated_wired_and_compile() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/raytrace.wgsl");
    assert!(shader.contains("fn sample_volcanic_sky_glow(n: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, theme: f32, time: f32)"));
    assert!(shader.contains("theme <= 2.5 || theme >= 3.5"));
    assert!(shader.contains("sample_volcanic_sky_glow(n, ray, sun, ru.temporal.z, ru.params.z)"));
    assert!(shader.contains("ru.temporal.z > 2.5 && ru.temporal.z < 3.5 && mat_class <= 0.20 && is_entity < 0.2"));
    assert!(shader.contains("vec3<f32>(0.78, 0.56, 0.44)"));
    assert!(shader.contains("mat_class >= 0.85 && is_entity < 0.2"));
    assert!(shader.contains("(t1 * heat_a + t2 * heat_b) * 0.022"));
    assert!(shader.contains("clamp(reflection, vec3<f32>(0.0), vec3<f32>(0.55))"));

    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn arid_solar_shimmer_and_oceanic_caustics_are_gated_wired_and_compile() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/raytrace.wgsl");
    assert!(shader.contains("fn sample_arid_solar_shimmer(n: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, theme: f32, time: f32)"));
    assert!(shader.contains("theme <= 3.5"));
    assert!(shader.contains("sample_arid_solar_shimmer(n, ray, sun, ru.temporal.z, ru.params.z)"));
    assert!(shader.contains("ru.temporal.z > 3.5 && mat_class <= 0.20 && is_entity < 0.2"));
    assert!(shader.contains("ru.temporal.z > 0.5 && ru.temporal.z < 1.5 && mat_class > 0.20 && mat_class < 0.50 && is_entity < 0.2"));
    assert!(shader.contains("let caustic = pow(0.5 + 0.5 * caustic_a * caustic_b, 2.0);"));
    assert!(shader.contains("tint = mix(tint, vec3<f32>(0.24, 0.92, 0.96), caustic * 0.42);"));
    assert!(shader.contains("clamp(reflection, vec3<f32>(0.0), vec3<f32>(0.55))"));

    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn hdr_emissive_indirect_bounce_is_bounded_and_compiles() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/raytrace.wgsl");
    for expected in [
        "var emissive_hdr_gi = vec3<f32>(0.0);",
        "if neighbor_discovered && elevation > -0.25",
        "let raw_hdr = textureSampleLevel(hdr_tex, height_smp, n_uv, 0.0).rgb;",
        "let excess = min(max(raw_hdr - vec3<f32>(0.85), vec3<f32>(0.0)), vec3<f32>(2.4));",
        "emissive_hdr_gi = clamp(emissive_hdr_gi / 6.0 * 0.16, vec3<f32>(0.0), vec3<f32>(0.22));",
        "vec4<f32>(reflection + emissive_gi + diffuse_gi + emissive_hdr_gi, clamp(rt_shadow * rt_ao, 0.35, 1.0))",
    ] {
        assert!(shader.contains(expected), "missing HDR emissive bounce term: {expected}");
    }

    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn raytrace_contact_shadows_submit_in_day_and_sunset() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/raytrace.wgsl");
    assert!(shader.contains("diffuse_gi"));
    assert!(shader.contains("reflection + emissive_gi + diffuse_gi"));
    assert!(shader.contains("biome_ring_color"));
    assert!(shader.contains("biome_sky_horizon"));
    assert!(shader.contains("refl_n"));
    assert!(shader.contains("wave_a"));
    assert!(shader.contains("wet_shore"));
    assert!(shader.contains("sun_visible"));

    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
    let camera = camera::OrbitCamera::default();
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("raytrace-contact-shadow-target"),
        dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    for sun_mode in [SunMode::Day, SunMode::Sunset] {
        renderer.sun_mode = sun_mode;
        for _ in 0..3 {
            renderer.render(&mut sim, &[], &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
        }
    }
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[test]
fn screen_space_entity_reflections_are_gated_wired_and_compile() {
    let _gpu_guard = lock_headless_gpu();
    let shader = include_str!("../shaders/raytrace.wgsl");
    assert!(shader.contains("let ssr_distances = array<f32, 6>(0.45, 0.95, 1.65, 2.60, 3.90, 5.60);"));
    assert!(shader.contains("if gloss >= 0.30"));
    assert!(shader.contains("depth_delta > 0.08 && depth_delta < 1.35"));
    assert!(shader.contains("let ssr_weight = smoothstep(0.015, 0.09, edge) * (1.0 - smoothstep(0.08, 1.35, depth_delta) * 0.45);"));
    assert!(shader.contains("reflection = mix(reflection, reflected * tint, ssr_weight * 0.78);"));
    assert!(shader.contains("clamp(reflection, vec3<f32>(0.0), vec3<f32>(0.55))"));

    let gpu = Gpu::headless();
    let _renderer = Renderer::new(&gpu);
}

#[test]
fn headless_visual_qa_dump_when_env_set() {
    let _gpu_guard = lock_headless_gpu();
    let Ok(out_dir) = std::env::var("LOST_BOTS_QA_DIR") else { return; };
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu);
    let (w, h) = (1280u32, 720u32);
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("qa-target"), dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let bytes_per_row = w * 4;
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("qa-readback"), size: (bytes_per_row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let scenes = [
        ("surface", 1u32, crate::voxel::CutawayMode::Off, camera::PRESET_SURFACE, false, 16u32, SunMode::Day),
        ("globe", 1u32, crate::voxel::CutawayMode::Off, camera::PRESET_GLOBE, false, 16u32, SunMode::Day),
        ("xray", 1u32, crate::voxel::CutawayMode::CoreXRay, camera::PRESET_SURFACE, false, 16u32, SunMode::Day),
        ("volcanic", 4u32, crate::voxel::CutawayMode::Off, camera::PRESET_SURFACE, false, 16u32, SunMode::Day),
        ("cryo", 3u32, crate::voxel::CutawayMode::Off, camera::PRESET_SURFACE, false, 16u32, SunMode::Day),
        ("autosolve", 2u32, crate::voxel::CutawayMode::Off, camera::PRESET_SURFACE, true, 40u32, SunMode::Day),
        ("closeup", 2u32, crate::voxel::CutawayMode::Off, 13.0, true, 40u32, SunMode::Day),
        ("sunset", 2u32, crate::voxel::CutawayMode::Off, 20.0, true, 40u32, SunMode::Sunset),
        ("volcanic_globe", 4u32, crate::voxel::CutawayMode::Off, camera::PRESET_GLOBE, false, 16u32, SunMode::Day),
        ("starship", 2u32, crate::voxel::CutawayMode::Off, 12.0, false, 40u32, SunMode::Day),
        ("arid", 5u32, crate::voxel::CutawayMode::Off, camera::PRESET_SURFACE, false, 16u32, SunMode::Day),
        ("dusk_globe", 2u32, crate::voxel::CutawayMode::Off, camera::PRESET_GLOBE, false, 16u32, SunMode::Sunset),
        ("cryo_globe", 3u32, crate::voxel::CutawayMode::Off, camera::PRESET_GLOBE, false, 16u32, SunMode::Sunset),
        ("arid_globe", 5u32, crate::voxel::CutawayMode::Off, camera::PRESET_GLOBE, false, 16u32, SunMode::Day),
    ];
    for (name, planet, cutaway, dist, auto_solve, ticks, sun_mode) in scenes {
        renderer.sun_mode = sun_mode;
        let level = crate::voxel::r#gen::generate_level(planet, 42);
        let mut solver = auto_solve.then(|| crate::sim::solver::AutoSolver::new(&level));
        let mut camera = camera::OrbitCamera::default();
        let focus_tile = if name == "starship" { level.ship_tile } else { level.pod_tile };
        camera.set_focus_dir(crate::voxel::tile_normal(focus_tile));
        camera.dist = dist;
        let mut sim = GameSim::new(level);
        if name == "starship" {
            sim.level.revealed.insert(sim.level.ship_tile);
            sim.status = crate::sim::GameStatus::Won;
        }
        for _ in 0..ticks {
            if let Some(solver) = &mut solver { solver.step(&mut sim); }
            sim.tick();
        }
        let ping = sim.ping();
        sim.level.world.cutaway_mode = cutaway;
        let mut hud = hud::Hud {
            planet,
            seed: 42,
            cutaway: match cutaway { crate::voxel::CutawayMode::Off => "OFF", _ => "X-RAY" },
            sun_mode,
            scanner_text: ping.map(hud::scanner_text).unwrap_or_default(),
            auto_solve,
            auto_status: solver.as_ref().map(|solver| solver.status().to_string()).unwrap_or_default(),
            difficulty: crate::sim::Level::difficulty(planet),
            ..Default::default()
        };
        let mut raw = None;
        for _ in 0..2 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w as f32, h as f32))),
                ..Default::default()
            };
            let mut out = renderer.egui_ctx.clone().run_ui(input, |ui| { let _ = hud::draw(ui, &sim, &mut hud); });
            for (id, delta) in &out.textures_delta.set {
                for delta in delta { renderer.egui_renderer.update_texture(&gpu.device, &gpu.queue, *id, delta); }
            }
            out.textures_delta.clear();
            raw = Some(out);
        }
        let raw = raw.unwrap();
        let jobs = renderer.egui_ctx.tessellate(raw.shapes, 1.0);
        let desc = egui_wgpu::ScreenDescriptor { size_in_pixels: [w, h], pixels_per_point: 1.0 };
        let until = sim.tick + 16;
        let blocker_redirects = sim.blocker_redirects().clone();
        let route_preview = if auto_solve && hud.show_route {
            solver.as_ref().map(|solver| solver.route_tiles()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let skill_preview = if auto_solve && hud.show_route {
            solver.as_ref().map(|solver| solver.pending_skill_tiles()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let frame_alpha = if name == "starship" { 0.25 } else { 0.5 };
        renderer.render(&mut sim, &route_preview, &skill_preview, &[], &camera, &blocker_redirects, until, 0, frame_alpha, &view, [w, h],
            if name == "starship" { None } else { Some((jobs, desc)) });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        gpu.queue.submit(std::iter::once(enc.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for px in data.as_chunks::<4>().0 { rgb.extend_from_slice(&[px[2], px[1], px[0]]); }
        drop(data);
        readback.unmap();
        let png = encode_rgb_png(w, h, &rgb);
        std::fs::write(format!("{out_dir}/{name}.png"), png).unwrap();
    }
}
