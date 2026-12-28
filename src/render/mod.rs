//! Lost Bots single-planet rendering orchestration.

mod atlas;
pub mod camera;
pub mod chunks;
pub mod entities;
pub mod globe;
pub mod hud;
pub mod ibl;
mod lights;
pub mod models;
pub mod pipelines;
pub mod post;
#[cfg(test)]
mod qa;

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable, cast_slice};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::gpu::Gpu;
use crate::sim::{GameSim, Redirect};
use crate::voxel::{CutawayMode, PLANET_R, TileCoord};

use atlas::FogAtlasCache;
#[cfg(test)]
use atlas::material_atlas_texel;
use chunks::ChunkCache;
pub use lights::SunMode;
pub(crate) use lights::{collect_dynamic_lights, sun_direction};
use entities::{CUBE_INDICES, EInst};
use globe::{ring_mesh, uv_sphere_mesh};
use pipelines::ScenePipelines;

pub const CLOUD_RADIUS: f32 = PLANET_R + 12.8;
pub const HALO_RADIUS: f32 = PLANET_R + 14.5;

pub fn render_time(tick: u32, frame_alpha: f32) -> f32 {
    (tick as f32 + frame_alpha.clamp(0.0, 1.0)) / 4.0
}

fn instance_scale_max(instance: &EInst) -> f32 {
    instance.model.x_axis.truncate().length()
        .max(instance.model.y_axis.truncate().length())
        .max(instance.model.z_axis.truncate().length())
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
    pub light_view_proj_far: Mat4,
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
    pub pipes: ScenePipelines,
    pub ibl: ibl::IblCubemap,
    uniform_buf: wgpu::Buffer,
    shadow_far_uniform_buf: wgpu::Buffer,
    shadow_layer_views: [wgpu::TextureView; 2],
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
        let shadow_far_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow-far-uniforms"), size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow-cascades"), dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d { width: chunks::SHADOW_SIZE, height: chunks::SHADOW_SIZE, depth_or_array_layers: 2 },
            mip_level_count: 1, sample_count: 1, format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
        });
        let shadow_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default()
        });
        let shadow_layer_views = std::array::from_fn(|layer| {
            shadow_texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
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
        let ibl = ibl::IblCubemap::new(&device);
        let pipes = pipelines::create(&device, wgpu::TextureFormat::Rgba16Float, &uniform_buf, &shadow_far_uniform_buf, &shadow_view, &fog_view, &fog_sampler, &ibl.view, &ibl.sampler);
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
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&ibl.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&ibl.sampler) },
            ],
        });
        let model_lib = models::ModelLibrary::load(&device);
        let models_bg = model_lib.as_ref().map(|lib| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model-bg"), layout: &pipes.inst_bgl, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lib.inst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&fog_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&fog_sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&ibl.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&ibl.sampler) },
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
        Self { device, queue, pipes, ibl, uniform_buf, shadow_far_uniform_buf, shadow_layer_views, fog_tex, fog_cache: FogAtlasCache::new(), chunk_cache,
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
        let frustum = cam.frustum(aspect);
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
            view_proj: cam.view_proj(aspect),
            light_view_proj: cam.light_view_proj((cam.dist * 0.55).clamp(24.0, 68.0), sun),
            light_view_proj_far: cam.light_view_proj((cam.dist * 1.9).clamp(115.0, 230.0), sun),
            sun_dir: [sun.x, sun.y, sun.z, 1.0], focus: { let p = cam.look_target(); [p.x, p.y, p.z, 1.0] }, params: [1.0, night, time, 0.0],
            curve, model_offset: [0.0, 0.0, 0.0, sim.level.world.theme as usize as f32], lights, light_colors,
            cam_pos: { let p = eye; [p.x, p.y, p.z, 1.0] }, era_tint: [1.0, 1.0, 1.0, 0.0],
        };
        let mut water = uniforms;
        water.params[3] = 1.0;
        self.queue.write_buffer(&self.uniform_buf, 0, cast_slice(&[uniforms]));
        let mut shadow_far_uniforms = uniforms;
        shadow_far_uniforms.light_view_proj = shadow_far_uniforms.light_view_proj_far;
        self.queue.write_buffer(&self.shadow_far_uniform_buf, 0, cast_slice(&[shadow_far_uniforms]));
        self.queue.write_buffer(&self.pipes.water_uniform_buf, 0, cast_slice(&[water]));

        if self.fog_cache.update(sim) {
            self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &self.fog_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, self.fog_cache.bytes(),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1536), rows_per_image: Some(64) },
                wgpu::Extent3d { width: 384, height: 64, depth_or_array_layers: 1 });
        }

        let scene = entities::build_scene(sim, route_preview, skill_preview, scanner_until_tick, redirects, selected_id, frame_alpha, sun);
        let mut cubes = scene.cubes;
        cubes.retain(|instance| {
            frustum.intersects_sphere(
                instance.model.w_axis.truncate(),
                instance_scale_max(instance) * 2.5 + 1.5,
            )
        });
        cubes.truncate(entities::MAX_ENTITIES);
        if !cubes.is_empty() { self.queue.write_buffer(&self.inst_buf, 0, cast_slice(&cubes)); }
        self.model_batches.clear();
        self.packed.clear();
        if let Some(lib) = &self.model_lib {
            let mut models = scene.models;
            models.retain(|(_, instance)| {
                frustum.intersects_sphere(
                    instance.model.w_axis.truncate(),
                    instance_scale_max(instance) * 10.0 + 12.0,
                )
            });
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
        self.ibl.update(&mut encoder, &self.queue, sim.level.world.theme as u32, sun, night);
        for cascade in 0..2 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow-cascade"), color_attachments: &[], depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layer_views[cascade], depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None,
                }), timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&self.pipes.shadow);
            pass.set_bind_group(0, if cascade == 0 { &self.pipes.shadow_bg } else { &self.pipes.shadow_far_bg }, &[]);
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
                if !frustum.intersects_sphere(chunk.center, chunk.radius) {
                    continue;
                }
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
                if !frustum.intersects_sphere(chunk.center, chunk.radius) {
                    continue;
                }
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
