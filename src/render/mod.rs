//! Lost Bots single-planet rendering orchestration.

pub mod camera;
pub mod chunks;
pub mod entities;
pub mod globe;
pub mod hud;
pub mod models;
pub mod pipelines;
pub mod post;

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable, cast_slice};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::gpu::Gpu;
use crate::sim::{GameSim, GameStatus, Redirect};
use crate::voxel::block::Block;
use crate::voxel::{CutawayMode, Face, PLANET_R, TileCoord};

use chunks::ChunkCache;
use entities::{CUBE_INDICES, EInst};
use globe::{ring_mesh, uv_sphere_mesh};
use pipelines::ScenePipelines;

pub const CLOUD_RADIUS: f32 = PLANET_R + 12.8;
pub const HALO_RADIUS: f32 = PLANET_R + 14.5;

pub fn render_time(tick: u32, frame_alpha: f32) -> f32 {
    (tick as f32 + frame_alpha.clamp(0.0, 1.0)) / 4.0
}

pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    assert!(width > 0 && height > 0, "PNG dimensions must be nonzero");
    let row_bytes = width as usize * 3;
    assert_eq!(rgb.len(), row_bytes * height as usize, "RGB buffer size mismatch");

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

    fn push_chunk(png: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let crc_start = png.len();
        png.extend_from_slice(&kind);
        png.extend_from_slice(data);
        png.extend_from_slice(&crc32(&png[crc_start..]).to_be_bytes());
    }

    let mut raw = Vec::with_capacity(rgb.len() + height as usize);
    for row in rgb.chunks_exact(row_bytes) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut zlib = vec![0x78, 0x01];
    let block_count = raw.len().div_ceil(65_535);
    for (index, block) in raw.chunks(65_535).enumerate() {
        zlib.push(u8::from(index + 1 == block_count));
        let len = block.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_chunk(&mut png, *b"IHDR", &header);
    push_chunk(&mut png, *b"IDAT", &zlib);
    push_chunk(&mut png, *b"IEND", &[]);
    png
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SunMode { Day, Sunset, Orbit }

pub fn sun_direction(mode: SunMode, time_secs: f32) -> Vec3 {
    match mode {
        SunMode::Day => Vec3::new(0.45, 0.78, 0.42).normalize(),
        SunMode::Sunset => Vec3::new(0.92, 0.16, 0.36).normalize(),
        SunMode::Orbit => {
            let angle = time_secs * 0.08;
            Vec3::new(angle.cos() * 0.88, 0.25 + 0.55 * (angle * 0.5).sin(), angle.sin() * 0.88).normalize()
        }
    }
}

pub fn moon_position(time: f32) -> Vec3 {
    let angle = time * 0.025 - 172.0f32.to_radians();
    let orbit = Vec3::new(angle.cos(), 0.0, angle.sin());
    let tilt = glam::Quat::from_axis_angle(Vec3::X, 10.0f32.to_radians());
    (tilt * orbit) * 174.0
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Uniforms {
    pub view_proj: Mat4,
    pub light_view_proj: Mat4,
    pub sun_dir: [f32; 4],
    pub focus: [f32; 4],
    pub params: [f32; 4],
    pub curve: [f32; 4],
    pub model_offset: [f32; 4],
    pub lights: [[f32; 4]; 16],
    pub light_colors: [[f32; 4]; 16],
    pub cam_pos: [f32; 4],
    pub era_tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct HaloUniforms {
    pub view_proj: Mat4,
    pub center: [f32; 4],
    pub sun_dir: [f32; 4],
    pub params: [f32; 4],
    pub cam_pos: [f32; 4],
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: ScenePipelines,
    uniform_buf: wgpu::Buffer,
    shadow_view: wgpu::TextureView,
    fog_tex: wgpu::Texture,
    fog_cache: FogAtlasCache,
    chunk_cache: ChunkCache,
    entity_vbuf: wgpu::Buffer,
    entity_ibuf: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    inst_bg: wgpu::BindGroup,
    models_bg: Option<wgpu::BindGroup>,
    model_lib: Option<models::ModelLibrary>,
    model_batches: Vec<(models::ModelId, std::ops::Range<u32>)>,
    packed: Vec<EInst>,
    globe_vbuf: wgpu::Buffer,
    globe_ibuf: wgpu::Buffer,
    globe_icount: u32,
    ring_vbuf: wgpu::Buffer,
    ring_ibuf: wgpu::Buffer,
    ring_icount: u32,
    post: post::PostFx,
    pub egui_renderer: egui_wgpu::Renderer,
    pub egui_ctx: egui::Context,
    pub sun_mode: SunMode,
    pub supersample: u32,
}

pub(crate) struct FogAtlasCache {
    fingerprint: Option<u64>,
    buffer: Vec<u8>,
}

impl FogAtlasCache {
    pub(crate) fn new() -> Self {
        Self { fingerprint: None, buffer: vec![0u8; 384 * 64 * 4] }
    }

    fn mix(h: &mut u64, v: u64) {
        *h ^= v;
        *h = h.wrapping_mul(0x100000001b3);
    }

    fn tile_bits(t: TileCoord) -> u64 {
        ((t.face as u64) << 16) | ((t.u as u64) << 8) | (t.v as u64)
    }

    fn fingerprint(sim: &GameSim) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let world = &sim.level.world;
        Self::mix(&mut h, world.theme as u64);
        Self::mix(&mut h, world.heights.len() as u64);
        for chunk in world.heights.chunks(8) {
            let mut word = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                word |= (b as u64) << (i * 8);
            }
            Self::mix(&mut h, word);
        }
        Self::mix(&mut h, world.overlay.len() as u64);
        let mut ov_xor = 0u64;
        for (&tile, &blk) in &world.overlay {
            let entry = (Self::tile_bits(tile) << 8) ^ (blk as u64).wrapping_mul(0x9e3779b97f4a7c15);
            ov_xor ^= entry.rotate_left((tile.u + tile.v) & 63);
        }
        Self::mix(&mut h, ov_xor);
        Self::mix(&mut h, sim.level.revealed.len() as u64);
        let mut rev_xor = 0u64;
        for &tile in &sim.level.revealed {
            let bits = Self::tile_bits(tile).wrapping_mul(0x9e3779b97f4a7c15);
            rev_xor ^= bits.rotate_left((tile.u + tile.v) & 63);
        }
        Self::mix(&mut h, rev_xor);
        Self::mix(&mut h, Self::tile_bits(sim.level.pod_tile));
        Self::mix(&mut h, Self::tile_bits(sim.level.ship_tile));
        Self::mix(&mut h, sim.level.gates.len() as u64);
        for gate in &sim.level.gates {
            Self::mix(&mut h, Self::tile_bits(gate.barrier));
            Self::mix(&mut h, u64::from(gate.open));
        }
        Self::mix(&mut h, sim.level.teleporters.len() as u64);
        for &(a, b) in &sim.level.teleporters {
            Self::mix(&mut h, Self::tile_bits(a));
            Self::mix(&mut h, Self::tile_bits(b));
        }
        h
    }

    /// Rebuilds the 384x64x4 fog/material atlas only when relevant world or
    /// visibility state changes. Returns `true` when the buffer was updated.
    pub(crate) fn update(&mut self, sim: &GameSim) -> bool {
        let fp = Self::fingerprint(sim);
        if self.fingerprint == Some(fp) {
            return false;
        }
        for face in 0..6usize {
            for u in 0..64usize {
                for v in 0..64usize {
                    let target = (v * 384 + face * 64 + u) * 4;
                    let tile = TileCoord::new(Face::ALL[face], u as u32, v as u32);
                    let discovered = sim.level.revealed.contains(&tile);
                    self.buffer[target..target + 4].copy_from_slice(&material_atlas_texel(sim, tile, discovered));
                }
            }
        }
        self.fingerprint = Some(fp);
        true
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buffer
    }
}

#[cfg(test)]
mod fog_cache_tests {
    use super::*;

    #[test]
    fn fog_atlas_cache_hits_when_unchanged_and_invalidates_on_reveal() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let mut cache = FogAtlasCache::new();
        assert!(cache.update(&sim), "first update must populate atlas");
        assert!(!cache.update(&sim), "second unchanged update must hit cache");
        let new_tile = Face::ALL.into_iter()
            .flat_map(|f| (0..64).map(move |u| TileCoord::new(f, u, 32)))
            .find(|t| !sim.level.revealed.contains(t))
            .expect("unrevealed tile exists");
        sim.level.revealed.insert(new_tile);
        assert!(cache.update(&sim), "revealing a new tile must invalidate cache");
        assert!(!cache.update(&sim), "subsequent unchanged update must hit cache again");
    }
}

fn material_atlas_texel(sim: &GameSim, tile: TileCoord, discovered: bool) -> [u8; 4] {
    let world = &sim.level.world;
    let surface = world.surface_block(tile);
    let material = if surface == Block::Lava {
        255
    } else if matches!(surface, Block::Ice | Block::Snow) {
        170
    } else if world.is_water(tile) {
        85
    } else {
        0
    };
    let emissive = if surface == Block::Lava {
        255
    } else if sim.level.teleporters.iter().any(|&(_, exit)| exit == tile)
        || sim.level.gates.iter().any(|gate| gate.barrier == tile && !gate.open)
    {
        170
    } else if sim.level.teleporters.iter().any(|&(entry, _)| entry == tile)
        || sim.level.gates.iter().any(|gate| gate.barrier == tile && gate.open)
        || sim.level.pod_tile == tile
        || (sim.level.ship_tile == tile && sim.level.revealed.contains(&tile))
    {
        85
    } else {
        0
    };
    [u8::from(discovered) * 255, world.heights[tile.index()], material, emissive]
}

fn collect_dynamic_lights(sim: &GameSim, frame_alpha: f32, sun: Vec3) -> ([[f32; 4]; 16], [[f32; 4]; 16]) {
    let mut lights = [[0.0; 4]; 16];
    let mut colors = [[0.0; 4]; 16];
    let mut count = 0usize;
    let mut add_tile_light = |tile: TileCoord, lift: f32, color: [f32; 3], radius: f32, intensity: f32| {
        if count == 16 || !sim.level.revealed.contains(&tile) { return; }
        let position = tile.surface_pos(sim.level.world.height(tile)) + tile.normal() * lift;
        lights[count] = [position.x, position.y, position.z, radius];
        colors[count] = [color[0], color[1], color[2], intensity];
        count += 1;
    };

    add_tile_light(sim.level.pod_tile, 0.8, [1.0, 0.72, 0.25], 6.5, 1.3);
    let ship_color = if sim.status == GameStatus::Won { [1.0, 0.55, 0.14] } else { [0.25, 0.88, 1.0] };
    add_tile_light(sim.level.ship_tile, 1.2, ship_color, 8.0, 1.8);
    for bot in &sim.bots {
        if bot.bomb_ticks.is_some() {
            let pulse = 0.78 + 0.22 * (sim.tick as f32 * 0.55 + frame_alpha).sin();
            add_tile_light(bot.tile, 0.65, [1.0, 0.25, 0.08], 5.5, 2.2 * pulse);
        }
    }
    for &(entry, exit) in &sim.level.teleporters {
        add_tile_light(entry, 0.45, [0.12, 0.88, 1.0], 6.0, 1.5);
        add_tile_light(exit, 0.45, [1.0, 0.20, 0.78], 6.0, 1.5);
    }
    for gate in &sim.level.gates {
        let color = if gate.open { [0.15, 1.0, 0.45] } else { [1.0, 0.14, 0.18] };
        add_tile_light(gate.barrier, 0.5, color, 5.5, 1.4);
    }
    for gate in &sim.level.gates {
        let color = if gate.open { [0.15, 1.0, 0.45] } else { [1.0, 0.72, 0.12] };
        add_tile_light(gate.plate, 0.25, color, 4.0, 0.9);
    }

    for bot in &sim.bots {
        if count == 16 { break; }
        let position = entities::bot_position(&sim.level.world, bot, frame_alpha);
        let up = position.normalize_or(bot.tile.normal());
        if !sim.level.revealed.contains(&bot.tile) || bot.state != crate::sim::BotState::Marching || (up.dot(sun) >= 0.12 && bot.depth == 0) { continue; }
        let tangent = bot.tile.face.u_axis() * bot.direction.0 as f32 + bot.tile.face.v_axis() * bot.direction.1 as f32;
        let forward = (tangent - up * tangent.dot(up)).normalize_or(up.cross(Vec3::X).normalize());
        let position = position + forward * 0.5;
        lights[count] = [position.x, position.y, position.z, 4.8];
        colors[count] = [1.0, 0.86, 0.62, 1.4];
        count += 1;
    }
    for (position, color, radius) in entities::revealed_landmark_lights(sim) {
        if count == 16 { break; }
        lights[count] = [position.x, position.y, position.z, radius];
        colors[count] = color;
        count += 1;
    }
    (lights, colors)
}

impl Renderer {
    pub fn new(gpu: &Gpu<'static>) -> Self {
        let device = gpu.device.clone();
        let queue = gpu.queue.clone();
        let surface_format = match &gpu.surface {
            Some(surface) => surface.get_capabilities(&gpu.adapter).formats[0],
            None => wgpu::TextureFormat::Bgra8Unorm,
        };
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"), size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let shadow_view = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"), dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d { width: chunks::SHADOW_SIZE, height: chunks::SHADOW_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
        }).create_view(&Default::default());
        let fog_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fog"), dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d { width: 384, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
        });
        let fog_view = fog_tex.create_view(&Default::default());
        let fog_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge, address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default()
        });
        let pipes = pipelines::create(&device, wgpu::TextureFormat::Rgba16Float, &uniform_buf, &shadow_view, &fog_view, &fog_sampler);
        let (vertices, indices) = entities::cube_mesh();
        let entity_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("entities"), contents: cast_slice(&vertices), usage: wgpu::BufferUsages::VERTEX });
        let entity_ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("entities"), contents: cast_slice(&indices), usage: wgpu::BufferUsages::INDEX });
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"), size: (entities::MAX_ENTITIES * size_of::<EInst>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let inst_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instance-bg"), layout: &pipes.inst_bgl, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: inst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&fog_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&fog_sampler) },
            ],
        });
        let model_lib = models::ModelLibrary::load(&device);
        let models_bg = model_lib.as_ref().map(|lib| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model-bg"), layout: &pipes.inst_bgl, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lib.inst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&fog_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&fog_sampler) },
            ],
        }));
        let (vertices, indices) = uv_sphere_mesh();
        let globe_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("globe"), contents: cast_slice(&vertices), usage: wgpu::BufferUsages::VERTEX });
        let globe_ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("globe"), contents: cast_slice(&indices), usage: wgpu::BufferUsages::INDEX });
        let globe_icount = indices.len() as u32;
        let (vertices, indices) = ring_mesh(92.0, 148.0, 128);
        let ring_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("planetary-ring"), contents: cast_slice(&vertices), usage: wgpu::BufferUsages::VERTEX });
        let ring_ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("planetary-ring"), contents: cast_slice(&indices), usage: wgpu::BufferUsages::INDEX });
        let ring_icount = indices.len() as u32;
        let post = post::PostFx::new(&device, &queue, surface_format, wgpu::TextureFormat::Rgba16Float);
        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, Default::default());
        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());
        let chunk_cache = ChunkCache::new(&device);
        Self { device, queue, pipes, uniform_buf, shadow_view, fog_tex, fog_cache: FogAtlasCache::new(), chunk_cache,
            entity_vbuf, entity_ibuf, inst_buf, inst_bg, models_bg, model_lib, model_batches: Vec::new(), packed: Vec::new(),
            globe_vbuf, globe_ibuf, globe_icount,
            ring_vbuf, ring_ibuf, ring_icount,
            post, egui_renderer, egui_ctx, sun_mode: SunMode::Day,
            supersample: std::env::var("LOST_BOTS_SUPERSAMPLE").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(2).clamp(1, 2) }
    }

    pub fn ray_tracing_enabled(&self) -> bool {
        self.post.ray_tracing_enabled()
    }

    pub fn set_ray_tracing(&mut self, enabled: bool) {
        self.post.set_ray_tracing(enabled);
    }

    pub fn reset_temporal_history(&mut self) {
        self.post.reset_temporal_history();
    }

    pub fn toggle_supersample(&mut self) -> u32 {
        self.supersample = if self.supersample == 2 { 1 } else { 2 };
        self.reset_temporal_history();
        self.supersample
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture_png(
        &mut self,
        sim: &mut GameSim,
        route_preview: &[TileCoord],
        skill_preview: &[TileCoord],
        cam: &camera::OrbitCamera,
        redirects: &HashMap<u64, Redirect>,
        scanner_until_tick: u32,
        selected_id: u64,
        frame_alpha: f32,
        size: [u32; 2],
        path: &std::path::Path,
    ) -> std::io::Result<()> {
        let [width, height] = size;
        assert!(width > 0 && height > 0, "capture dimensions must be nonzero");
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("png-capture-target"),
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        self.render(
            sim,
            route_preview,
            skill_preview,
            cam,
            redirects,
            scanner_until_tick,
            selected_id,
            frame_alpha,
            &view,
            size,
            None,
        );

        let packed_bytes_per_row = width as usize * 4;
        let bytes_per_row = packed_bytes_per_row.div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png-capture-readback"),
            size: (bytes_per_row * height as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row as u32),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(std::io::Error::other)?;
        rx.recv()
            .map_err(std::io::Error::other)?
            .map_err(std::io::Error::other)?;
        let data = slice.get_mapped_range().map_err(std::io::Error::other)?;
        let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
        for row in data.chunks_exact(bytes_per_row).take(height as usize) {
            for pixel in row[..packed_bytes_per_row].as_chunks::<4>().0 {
                rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
            }
        }
        drop(data);
        readback.unmap();

        let png = encode_rgb_png(width, height, &rgb);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, png)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        sim: &mut GameSim,
        route_preview: &[TileCoord],
        skill_preview: &[TileCoord],
        cam: &camera::OrbitCamera,
        redirects: &HashMap<u64, Redirect>,
        scanner_until_tick: u32,
        selected_id: u64,
        frame_alpha: f32,
        color_view: &wgpu::TextureView,
        size: [u32; 2],
        egui_jobs: Option<(Vec<egui::epaint::ClippedPrimitive>, egui_wgpu::ScreenDescriptor)>,
    ) {
        let time = render_time(sim.tick, frame_alpha);
        self.chunk_cache.sync(&mut sim.level.world);
        let render_scale = self.supersample.clamp(1, 2);
        let render_size = [size[0].saturating_mul(render_scale).max(1), size[1].saturating_mul(render_scale).max(1)];
        self.post.ensure(render_size);
        let aspect = size[0] as f32 / size[1].max(1) as f32;
        let sun = sun_direction(self.sun_mode, time);
        let eye = cam.eye();
        let night = camera::smoothstepf(-0.16, 0.16, -cam.focus_dir.dot(sun));
        let cutaway = sim.level.world.cutaway_mode.is_active();
        let high_fade = 1.0 - camera::smoothstepf(260.0, 380.0, cam.dist);
        let halo_a = if cutaway { 0.0 } else { camera::smoothstepf(85.0, 165.0, cam.dist) * high_fade };
        let cloud_a = if cutaway { 0.0 } else { camera::smoothstepf(80.0, 180.0, cam.dist) * high_fade };
        let curve = if cutaway {
            let d = cam.focus_dir;
            [sim.level.world.cutaway_mode.shader_mode(), d.x, d.y, d.z]
        } else { [0.0; 4] };
        let (lights, light_colors) = collect_dynamic_lights(sim, frame_alpha, sun);
        let uniforms = Uniforms {
            view_proj: cam.view_proj(aspect), light_view_proj: cam.light_view_proj((cam.dist * 1.8).clamp(110.0, 220.0), sun),
            sun_dir: [sun.x, sun.y, sun.z, 1.0], focus: { let p = cam.look_target(); [p.x, p.y, p.z, 1.0] }, params: [1.0, night, time, 0.0],
            curve, model_offset: [0.0, 0.0, 0.0, sim.level.world.theme as usize as f32], lights, light_colors,
            cam_pos: { let p = eye; [p.x, p.y, p.z, 1.0] }, era_tint: [1.0, 1.0, 1.0, 0.0],
        };
        let mut water = uniforms;
        water.params[3] = 1.0;
        self.queue.write_buffer(&self.uniform_buf, 0, cast_slice(&[uniforms]));
        self.queue.write_buffer(&self.pipes.water_uniform_buf, 0, cast_slice(&[water]));

        if self.fog_cache.update(sim) {
            self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &self.fog_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, self.fog_cache.bytes(),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1536), rows_per_image: Some(64) },
                wgpu::Extent3d { width: 384, height: 64, depth_or_array_layers: 1 });
        }

        let scene = entities::build_scene(sim, route_preview, skill_preview, scanner_until_tick, redirects, selected_id, frame_alpha, sun);
        let mut cubes = scene.cubes;
        cubes.truncate(entities::MAX_ENTITIES);
        if !cubes.is_empty() { self.queue.write_buffer(&self.inst_buf, 0, cast_slice(&cubes)); }
        self.model_batches.clear();
        self.packed.clear();
        if let Some(lib) = &self.model_lib {
            let mut models = scene.models;
            models.sort_by_key(|(id, _)| *id as usize);
            models.truncate(models::MAX_MODEL_INSTANCES);
            models.retain(|(id, _)| lib.has(*id));
            self.packed.extend(models.iter().map(|(_, instance)| *instance));
            let mut cursor = 0u32;
            for id in models::ModelId::ALL {
                let count = models.iter().filter(|(candidate, _)| *candidate == id).count() as u32;
                if count > 0 { self.model_batches.push((id, cursor..cursor + count)); }
                cursor += count;
            }
            if !self.packed.is_empty() { self.queue.write_buffer(&lib.inst_buf, 0, cast_slice(&self.packed)); }
        }

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"), color_attachments: &[], depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None,
                }), timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&self.pipes.shadow);
            pass.set_bind_group(0, &self.pipes.shadow_bg, &[]);
            for chunk in self.chunk_cache.iter() {
                pass.set_vertex_buffer(0, chunk.vbuf.slice(..));
                pass.set_index_buffer(chunk.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..chunk.icount, 0, 0..1);
            }
        }
        let depth_view = self.chunk_cache.ensure_depth(&self.device, render_size);
        let hdr_view = self.post.hdr_view().clone();
        let theme = sim.level.world.theme as usize as f32;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("planet"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &hdr_view, depth_slice: None, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.01, g: 0.015, b: 0.04, a: 1.0 }), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            }).forget_lifetime();
            self.post.draw_sky(&mut pass, cam.view_proj(aspect).inverse(), time, night, camera::space_alpha(cam.dist), sun, theme);
            let backing_mode = if cutaway { -2.0 } else { -1.0 };
            let backing_radius = PLANET_R - 0.15;
            let backing = HaloUniforms { view_proj: cam.view_proj(aspect), center: [0.0, 0.0, 0.0, backing_radius],
                sun_dir: [sun.x, sun.y, sun.z, 1.0], params: [backing_mode, 0.0, time, theme], cam_pos: [eye.x, eye.y, eye.z, 1.0] };
            self.queue.write_buffer(&self.pipes.planet_backing_uniform_buf, 0, cast_slice(&[backing]));
            pass.set_pipeline(if cutaway { &self.pipes.cutaway_interior } else { &self.pipes.fog_shell });
            pass.set_bind_group(0, &self.pipes.planet_backing_bg, &[]);
            pass.set_vertex_buffer(0, self.globe_vbuf.slice(..));
            pass.set_index_buffer(self.globe_ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.globe_icount, 0, 0..1);
            pass.set_pipeline(&self.pipes.voxel);
            pass.set_bind_group(0, &self.pipes.scene_bg, &[]);
            for chunk in self.chunk_cache.iter() {
                pass.set_vertex_buffer(0, chunk.vbuf.slice(..));
                pass.set_index_buffer(chunk.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..chunk.icount, 0, 0..1);
            }
            if !cubes.is_empty() {
                pass.set_pipeline(&self.pipes.entity);
                pass.set_bind_group(0, &self.inst_bg, &[]);
                pass.set_vertex_buffer(0, self.entity_vbuf.slice(..));
                pass.set_index_buffer(self.entity_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..CUBE_INDICES, 0, 0..cubes.len() as u32);
            }
            if sim.level.world.cutaway_mode == crate::voxel::CutawayMode::CoreXRay && !cubes.is_empty() {
                pass.set_pipeline(&self.pipes.entity_xray);
                pass.set_bind_group(0, &self.inst_bg, &[]);
                pass.set_vertex_buffer(0, self.entity_vbuf.slice(..));
                pass.set_index_buffer(self.entity_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..CUBE_INDICES, 0, 0..cubes.len() as u32);
            }
            if let (Some(lib), Some(bg)) = (&self.model_lib, &self.models_bg) {
                pass.set_pipeline(&self.pipes.entity);
                pass.set_bind_group(0, bg, &[]);
                pass.set_vertex_buffer(0, lib.vbuf.slice(..));
                pass.set_index_buffer(lib.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                for (id, range) in &self.model_batches {
                    if let Some(slice) = lib.slices[*id as usize] {
                        pass.draw_indexed(slice.first_index..slice.first_index + slice.index_count, 0, range.clone());
                    }
                }
                if sim.level.world.cutaway_mode == crate::voxel::CutawayMode::CoreXRay {
                    pass.set_pipeline(&self.pipes.entity_xray);
                    pass.set_bind_group(0, bg, &[]);
                    for (id, range) in &self.model_batches {
                        if let Some(slice) = lib.slices[*id as usize] {
                            pass.draw_indexed(slice.first_index..slice.first_index + slice.index_count, 0, range.clone());
                        }
                    }
                }
            }
            pass.set_pipeline(&self.pipes.water);
            pass.set_bind_group(0, &self.pipes.water_bg, &[]);
            for chunk in self.chunk_cache.iter() {
                if let (Some(v), Some(i)) = (&chunk.wv, &chunk.wi) {
                    pass.set_vertex_buffer(0, v.slice(..));
                    pass.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..chunk.wicount, 0, 0..1);
                }
            }
            if cloud_a > 0.01 {
                let clouds = HaloUniforms {
                    view_proj: cam.view_proj(aspect),
                    center: [0.0, 0.0, 0.0, CLOUD_RADIUS],
                    sun_dir: [sun.x, sun.y, sun.z, 1.0],
                    params: [cloud_a * 0.6, night, time, theme],
                    cam_pos: [eye.x, eye.y, eye.z, 1.0],
                };
                self.queue.write_buffer(&self.pipes.cloud_uniform_buf, 0, cast_slice(&[clouds]));
                pass.set_pipeline(&self.pipes.clouds);
                pass.set_bind_group(0, &self.pipes.cloud_bg, &[]);
                pass.set_vertex_buffer(0, self.globe_vbuf.slice(..));
                pass.set_index_buffer(self.globe_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.globe_icount, 0, 0..1);
            }
            if sim.level.world.cutaway_mode != CutawayMode::CoreXRay {
                let moon_position = moon_position(time);
                let moon = HaloUniforms {
                    view_proj: cam.view_proj(aspect),
                    center: [moon_position.x, moon_position.y, moon_position.z, 11.5],
                    sun_dir: [sun.x, sun.y, sun.z, 1.0],
                    params: [1.0, night, time, theme],
                    cam_pos: [eye.x, eye.y, eye.z, 1.0],
                };
                self.queue.write_buffer(&self.pipes.moon_ub, 0, cast_slice(&[moon]));
                pass.set_pipeline(&self.pipes.moon_pipeline);
                pass.set_bind_group(0, &self.pipes.moon_bg, &[]);
                pass.set_vertex_buffer(0, self.globe_vbuf.slice(..));
                pass.set_index_buffer(self.globe_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.globe_icount, 0, 0..1);
            }
            if !cutaway {
                let rings = HaloUniforms {
                    view_proj: cam.view_proj(aspect),
                    center: [0.0; 4],
                    sun_dir: [sun.x, sun.y, sun.z, 1.0],
                    params: [1.0, night, time, theme],
                    cam_pos: [eye.x, eye.y, eye.z, 1.0],
                };
                self.queue.write_buffer(&self.pipes.ring_uniform_buf, 0, cast_slice(&[rings]));
                pass.set_pipeline(&self.pipes.ring);
                pass.set_bind_group(0, &self.pipes.ring_bg, &[]);
                pass.set_vertex_buffer(0, self.ring_vbuf.slice(..));
                pass.set_index_buffer(self.ring_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.ring_icount, 0, 0..1);
            }
            if halo_a > 0.01 {
                let halo = HaloUniforms {
                    view_proj: cam.view_proj(aspect),
                    center: [0.0, 0.0, 0.0, HALO_RADIUS],
                    sun_dir: [sun.x, sun.y, sun.z, 1.0],
                    params: [halo_a, night, time, theme],
                    cam_pos: [eye.x, eye.y, eye.z, 1.0],
                };
                self.queue.write_buffer(&self.pipes.halo_uniform_buf, 0, cast_slice(&[halo]));
                pass.set_pipeline(&self.pipes.halo);
                pass.set_bind_group(0, &self.pipes.halo_bg, &[]);
                pass.set_vertex_buffer(0, self.globe_vbuf.slice(..));
                pass.set_index_buffer(self.globe_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.globe_icount, 0, 0..1);
            }
        }
        let fog_view = self.fog_tex.create_view(&Default::default());
        self.post.trace_rays(&mut encoder, &depth_view, &fog_view, cam.view_proj(aspect), cam.view_proj(aspect).inverse(), eye, sun, time, theme, sim.level.world.cutaway_mode == CutawayMode::Off);
        let bright = self.post.bloom_a_view().clone();
        let blur_h = self.post.bloom_b_view().clone();
        let blur_v = self.post.bloom_a_view().clone();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("bright"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &bright, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None }).forget_lifetime();
            self.post.draw_bright(&mut pass);
        }
        let texel = [3.0 / size[0].max(1) as f32, 3.0 / size[1].max(1) as f32];
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("blur-h"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &blur_h, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None }).forget_lifetime();
            self.post.draw_blur(&mut pass, &bright, [texel[0], 0.0]);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("blur-v"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &blur_v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None }).forget_lifetime();
            self.post.draw_blur(&mut pass, &blur_h, [0.0, texel[1]]);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("composite"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: color_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None }).forget_lifetime();
            self.post.draw_composite(&mut pass, &depth_view, if sim.level.world.cutaway_mode == CutawayMode::Off { 0.45 } else { 0.0 }, cam.dist);
        }
        let mut extra = Vec::new();
        if let Some((jobs, descriptor)) = egui_jobs {
            extra = self.egui_renderer.update_buffers(&self.device, &self.queue, &mut encoder, &jobs, &descriptor);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hud"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: color_view, depth_slice: None, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None,
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            }).forget_lifetime();
            self.egui_renderer.render(&mut pass, &jobs, &descriptor);
        }
        self.queue.submit(std::iter::once(encoder.finish()).chain(extra));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let gpu = Gpu::headless();
        let mut renderer = Renderer::new(&gpu);
        renderer.post.set_temporal_history_for_test();

        renderer.reset_temporal_history();

        assert!(renderer.post.temporal_history_is_reset());
    }

    #[test]
    fn toggle_supersample_alternates_and_resets_temporal_history() {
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
        assert!(shader.contains("dot(reflection_dir, up)"));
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
        renderer.render(&mut sim, &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    #[test]
    fn moonlight_glint_shader_source_and_headless_pipeline() {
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
        renderer.render(&mut sim, &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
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
            crate::sim::Gate { plate: tiles[4], barrier: tiles[6], open: false },
            crate::sim::Gate { plate: tiles[4], barrier: tiles[7], open: true },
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
            crate::sim::Gate { plate: tile(Face::PosY, 5), barrier: tile(Face::PosY, 6), open: false },
            crate::sim::Gate { plate: tile(Face::PosY, 7), barrier: tile(Face::PosY, 8), open: true },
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
        renderer.render(&mut sim, &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    #[test]
    fn headless_frame_submits_with_solid_crust_and_xray_pipelines() {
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
            renderer.render(&mut sim, &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
        }
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    #[test]
    fn headless_cloud_and_voxel_shaders_compile_and_submit() {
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
        renderer.render(&mut sim, &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    #[test]
    fn cryo_aurora_reflections_are_gated_wired_and_compile() {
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
                renderer.render(&mut sim, &[], &[], &camera, &HashMap::new(), 16, 0, 0.5, &view, [64, 64], None);
            }
        }
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    #[test]
    fn screen_space_entity_reflections_are_gated_wired_and_compile() {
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
            renderer.render(&mut sim, &route_preview, &skill_preview, &camera, &blocker_redirects, until, 0, frame_alpha, &view, [w, h],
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
}
