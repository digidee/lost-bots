//! Phase 8 post-processing: procedural cosmic background (starfield +
//! nebula), HDR (Rgba16Float) scene target, bright-pass -> separable blur
//! bloom chain, and ACES filmic tone-mapped composite. The egui HUD draws
//! AFTER the composite on the surface view.
//!
//! Fullscreen-triangle UVs everywhere:
//! `vec2<f32>(p[vi].x * 0.5 + 0.5, 0.5 - p[vi].y * 0.5)` (never flips Y).

use bytemuck::{Pod, Zeroable, cast_slice};
use glam::Mat4;

/// Post uniform mirror (matches bloom/tonemap WGSL `PostUniforms`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct PostUniforms {
    pub params: [f32; 4],
    pub ssao: [f32; 4], // x = strength, y = near plane, z = far plane
}

/// Sky uniform mirror (matches background.wgsl `SkyUniforms`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SkyUniforms {
    pub inv_view_proj: Mat4,
    pub params: [f32; 4], // x=time, y=night, z=scale_id
    pub sun_dir: [f32; 4], // xyz = live planetary sun direction
}

/// TAA reprojection uniform mirror (matches tonemap.wgsl `TaaUniforms`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct TaaUniforms {
    pub inv_view_proj: Mat4,
    pub prev_view_proj: Mat4,
    pub params: [f32; 4],
}

pub const BLOOM_THRESHOLD: f32 = 1.15;
pub const BLOOM_KNEE: f32 = 0.45;
pub const BLOOM_INTENSITY: f32 = 0.45;
pub const EXPOSURE: f32 = 1.1;

/// CPU mirror of the deterministic storm envelope in background/raytrace WGSL.
#[cfg(test)]
pub fn lightning_pulse(time: f32) -> f32 {
    let phase = time.rem_euclid(4.0);
    if phase < 0.5 { (-phase * 12.0).exp() } else { 0.0 }
}

/// ACES filmic fit (Narkowicz) — Rust mirror of tonemap.wgsl `aces`.
#[cfg(test)]
pub fn aces_tonemap(x: f32) -> f32 {
    const A: f32 = 2.51;
    const B: f32 = 0.03;
    const C: f32 = 2.43;
    const D: f32 = 0.59;
    const E: f32 = 0.14;
    ((x * (A * x + B)) / (x * (C * x + D) + E)).clamp(0.0, 1.0)
}

/// Bright-pass weight: smoothstep(threshold, threshold + knee, luminance).
#[cfg(test)]
pub fn bright_weight(lum: f32) -> f32 {
    let k = ((lum - BLOOM_THRESHOLD) / BLOOM_KNEE).clamp(0.0, 1.0);
    k * k * (3.0 - 2.0 * k)
}

/// Normalized separable bloom kernel (Rust mirror for tests).
#[cfg(test)]
pub fn bloom_kernel_weights(horizontal: bool) -> Vec<f32> {
    let gaussian = [
        0.227027,
        0.1945946, 0.1945946,
        0.1216216, 0.1216216,
        0.054054, 0.054054,
        0.016216, 0.016216,
    ];
    let anamorphic = [0.055, 0.055, 0.025, 0.025];
    let extra_energy = if horizontal { anamorphic.iter().sum() } else { 0.0 };
    let scale = 1.0 / (gaussian.iter().sum::<f32>() + extra_energy);
    let mut weights = gaussian.to_vec();
    if horizontal {
        weights.extend(anamorphic);
    }
    weights.into_iter().map(|weight| weight * scale).collect()
}

/// Fullscreen-triangle UV (WGSL golden rule) — Rust mirror for tests.
#[cfg(test)]
pub fn fulltri_uv(vi: u32) -> [f32; 2] {
    let p = [
        [-1.0, -1.0],
        [3.0, -1.0],
        [-1.0, 3.0],
    ];
    let c = p[vi as usize];
    [c[0] * 0.5 + 0.5, 0.5 - c[1] * 0.5]
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RayUniforms {
    view_proj: Mat4,
    inv_view_proj: Mat4,
    prev_view_proj: Mat4,
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    params: [f32; 4], // width, height, time, enabled
    temporal: [f32; 4], // frame index, has history, theme, unused
}

/// Half-resolution screen-space secondary ray tracer. The height atlas provides
/// a lightweight voxel BVH substitute; one reflection/diffuse bounce is marched
/// through that surface and shaded with direct sun, sky, or storm light.
struct RayTracer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    uniform_buf: wgpu::Buffer,
    sampler: wgpu::Sampler,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    target: Option<Target>,
    history: Option<Target>,
    prev_view_proj: Option<Mat4>,
    frame_index: u32,
    enabled: bool,
}

impl RayTracer {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, sampler: &wgpu::Sampler) -> Self {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ray-trace-uniforms"),
            size: size_of::<RayUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ray-trace-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let module = device.create_shader_module(wgpu::include_wgsl!("../shaders/raytrace.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("secondary-ray-trace"), layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 })),
            module: &module, entry_point: Some("cs_main"), compilation_options: Default::default(), cache: None,
        });
        let enabled = std::env::var("LOST_BOTS_RAY_TRACING").map(|v| v != "0" && !v.eq_ignore_ascii_case("false")).unwrap_or(true);
        Self { device: device.clone(), queue: queue.clone(), uniform_buf, sampler: sampler.clone(), bgl, pipeline, target: None, history: None, prev_view_proj: None, frame_index: 0, enabled }
    }

    fn ensure(&mut self, size: [u32; 2]) {
        let half = [(size[0] / 2).max(1), (size[1] / 2).max(1)];
        if self.target.as_ref().is_some() {
            return;
        }
        self.prev_view_proj = None;
        self.frame_index = 0;
        self.target = Some(make_ray_target(&self.device, "ray-trace-half", half, wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT));
        self.history = Some(make_ray_target(&self.device, "ray-trace-history", half, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::STORAGE_BINDING));
    }

    fn view(&self) -> &wgpu::TextureView { &self.target.as_ref().expect("ray target").view }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(&mut self, encoder: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, fog: &wgpu::TextureView, view_proj: Mat4, inv_view_proj: Mat4, eye: glam::Vec3, sun: glam::Vec3, time: f32, theme: f32, size: [u32; 2], enabled: bool) {
        let target = self.target.as_ref().expect("ray target");
        let history = self.history.as_ref().expect("ray history");
        let u = RayUniforms {
            view_proj,
            inv_view_proj,
            prev_view_proj: self.prev_view_proj.unwrap_or(view_proj),
            cam_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir: [sun.x, sun.y, sun.z, 0.0],
            params: [size[0] as f32, size[1] as f32, time, (self.enabled && enabled) as u32 as f32],
            temporal: [self.frame_index as f32, self.prev_view_proj.is_some() as u32 as f32, theme, 0.0],
        };
        self.queue.write_buffer(&self.uniform_buf, 0, cast_slice(&[u]));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ray-trace-bg"), layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hdr) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(fog) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&target.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&history.view) },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("secondary-ray-trace"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        let half = [(size[0] / 2).max(1), (size[1] / 2).max(1)];
        pass.dispatch_workgroups(half[0].div_ceil(8), half[1].div_ceil(8), 1);
        drop(pass);
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo { texture: &target.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyTextureInfo { texture: &history.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::Extent3d { width: half[0], height: half[1], depth_or_array_layers: 1 },
        );
        self.prev_view_proj = Some(view_proj);
        self.frame_index = self.frame_index.wrapping_add(1);
    }
}

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

fn make_target(device: &wgpu::Device, label: &str, size: [u32; 2]) -> Target {
    make_ray_target(device, label, size, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING)
}

fn make_ray_target(device: &wgpu::Device, label: &str, size: [u32; 2], usage: wgpu::TextureUsages) -> Target {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        format: wgpu::TextureFormat::Rgba16Float,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    Target { texture: tex, view }
}

pub struct PostFx {
    device: wgpu::Device,
    queue: wgpu::Queue,
    uniform_buf: wgpu::Buffer,
    sky_buf: wgpu::Buffer,
    taa_uniform_buf: wgpu::Buffer,
    sampler: wgpu::Sampler,
    sky_pipeline: wgpu::RenderPipeline,
    sky_bg: wgpu::BindGroup,
    bright_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    taa_pipeline: wgpu::RenderPipeline,
    /// uniform@0 + tex@1 + smp@2 (bright pass, one blur direction).
    bloom_src_bgl: wgpu::BindGroupLayout,
    /// uniform@0 + (hdr tex@1 + smp@2) + (bloom tex@3 + smp@4) + depth@5
    composite_bgl: wgpu::BindGroupLayout,
    taa_bgl: wgpu::BindGroupLayout,
    ray: RayTracer,
    hdr: Option<Target>,
    taa_resolved: Option<Target>,
    taa_history: Option<Target>,
    taa_prev_view_proj: Option<Mat4>,
    taa_frame_index: u32,
    bloom_a: Option<Target>,
    bloom_b: Option<Target>,
    size: [u32; 2],
}

impl PostFx {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        hdr_format: wgpu::TextureFormat,
    ) -> Self {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post-uniforms"),
            size: std::mem::size_of::<PostUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sky_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky-uniforms"),
            size: std::mem::size_of::<SkyUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let taa_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa-uniforms"),
            size: std::mem::size_of::<TaaUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let smp_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let depth_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-bgl"),
            entries: &[uniform_entry(0)],
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite-bgl"),
            entries: &[
                uniform_entry(0),
                tex_entry(1),
                smp_entry(2),
                tex_entry(3),
                smp_entry(4),
                depth_entry(5),
                tex_entry(6),
                smp_entry(7),
            ],
        });
        let bloom_src_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom-src-bgl"),
            entries: &[uniform_entry(0), tex_entry(1), smp_entry(2)],
        });
        let taa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa-bgl"),
            entries: &[uniform_entry(0), tex_entry(1), depth_entry(2), tex_entry(3), smp_entry(4)],
        });

        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-bg"),
            layout: &sky_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sky_buf.as_entire_binding(),
            }],
        });

        let sky_src =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/background.wgsl"));
        let bloom_src =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/bloom.wgsl"));
        let tonemap_src =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/tonemap.wgsl"));

        let pipeline = |module: &wgpu::ShaderModule,
                        vert: &str,
                        frag: &str,
                        bgl: &wgpu::BindGroupLayout,
                        fmt: wgpu::TextureFormat,
                        depth_stencil: Option<wgpu::DepthStencilState>| {
            let desc = wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(bgl)],
                    immediate_size: 0,
                })),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vert),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(frag),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: fmt,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            };
            device.create_render_pipeline(&desc)
        };

        // Sky draws into the HDR target: depth LessEqual at z=1, no write.
        let sky_pipeline = pipeline(
            &sky_src,
            "vs_main",
            "fs_main",
            &sky_bgl,
            hdr_format,
            Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
        );
        let bright_pipeline = pipeline(
            &bloom_src,
            "vs_full",
            "fs_bright",
            &bloom_src_bgl,
            hdr_format,
            None,
        );
        let blur_pipeline = pipeline(
            &bloom_src,
            "vs_full",
            "fs_blur",
            &bloom_src_bgl,
            hdr_format,
            None,
        );
        let composite_pipeline = pipeline(
            &tonemap_src,
            "vs_full",
            "fs_composite",
            &composite_bgl,
            surface_format,
            None,
        );
        let taa_pipeline = pipeline(
            &tonemap_src,
            "vs_full",
            "fs_taa",
            &taa_bgl,
            wgpu::TextureFormat::Rgba16Float,
            None,
        );

        let ray = RayTracer::new(device, queue, &sampler);

        Self {
            device: device.clone(),
            queue: queue.clone(),
            uniform_buf,
            sky_buf,
            taa_uniform_buf,
            sampler,
            sky_pipeline,
            sky_bg,
            bright_pipeline,
            blur_pipeline,
            composite_pipeline,
            taa_pipeline,
            bloom_src_bgl,
            composite_bgl,
            taa_bgl,
            ray,
            hdr: None,
            taa_resolved: None,
            taa_history: None,
            taa_prev_view_proj: None,
            taa_frame_index: 0,
            bloom_a: None,
            bloom_b: None,
            size: [0; 2],
        }
    }

    pub fn ray_tracing_enabled(&self) -> bool {
        self.ray.enabled
    }

    pub fn set_ray_tracing(&mut self, enabled: bool) {
        self.ray.enabled = enabled;
        self.reset_temporal_history();
    }

    pub fn reset_temporal_history(&mut self) {
        self.ray.prev_view_proj = None;
        self.ray.frame_index = 0;
        self.taa_prev_view_proj = None;
        self.taa_frame_index = 0;
    }

    #[cfg(test)]
    pub(crate) fn temporal_history_is_reset(&self) -> bool {
        self.ray.prev_view_proj.is_none()
            && self.ray.frame_index == 0
            && self.taa_prev_view_proj.is_none()
            && self.taa_frame_index == 0
    }

    #[cfg(test)]
    pub(crate) fn set_temporal_history_for_test(&mut self) {
        self.ray.prev_view_proj = Some(Mat4::IDENTITY);
        self.ray.frame_index = 9;
        self.taa_prev_view_proj = Some(Mat4::IDENTITY);
        self.taa_frame_index = 9;
    }

    pub fn taa_jitter_ndc(&self, size: [u32; 2]) -> glam::Vec2 {
        if self.taa_prev_view_proj.is_none() {
            return glam::Vec2::ZERO;
        }
        super::camera::halton_jitter(self.taa_frame_index, size)
    }

    /// (Re)create HDR + half-res bloom targets when the size changes.
    pub fn ensure(&mut self, size: [u32; 2]) {
        if self.size == size && self.hdr.is_some() {
            return;
        }
        let half = [(size[0].max(2)) / 2, (size[1].max(2)) / 2];
        self.reset_temporal_history();
        self.hdr = Some(make_target(&self.device, "hdr-color", size));
        let taa_usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        self.taa_resolved = Some(make_ray_target(&self.device, "taa-resolved", size, taa_usage));
        self.taa_history = Some(make_ray_target(&self.device, "taa-history", size, taa_usage));
        self.ray.target = None;
        self.ray.history = None;
        self.ray.ensure(size);
        self.bloom_a = Some(make_target(&self.device, "bloom-a", half));
        self.bloom_b = Some(make_target(&self.device, "bloom-b", half));
        self.size = size;
    }

    pub fn hdr_view(&self) -> &wgpu::TextureView {
        &self.hdr.as_ref().expect("hdr target").view
    }

    pub fn ray_view(&self) -> &wgpu::TextureView { self.ray.view() }

    #[allow(clippy::too_many_arguments)]
    pub fn trace_rays(&mut self, encoder: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView, fog: &wgpu::TextureView, view_proj: Mat4, inv_view_proj: Mat4, eye: glam::Vec3, sun: glam::Vec3, time: f32, theme: f32, enabled: bool) {
        let hdr = self.hdr.as_ref().expect("hdr").view.clone();
        self.ray.dispatch(encoder, &hdr, depth, fog, view_proj, inv_view_proj, eye, sun, time, theme, self.size, enabled);
    }

    /// Background pass (drawn FIRST inside the main HDR pass).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_sky(
        &self,
        rp: &mut wgpu::RenderPass<'static>,
        inv_view_proj: Mat4,
        time: f32,
        night: f32,
        scale_id: f32,
        sun_dir: glam::Vec3,
        theme_id: f32,
    ) {
        let u = SkyUniforms {
            inv_view_proj,
            params: [time, night, scale_id, theme_id],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
        };
        self.queue.write_buffer(&self.sky_buf, 0, cast_slice(&[u]));
        rp.set_pipeline(&self.sky_pipeline);
        rp.set_bind_group(0, &self.sky_bg, &[]);
        rp.draw(0..3, 0..1);
    }

    fn write_params(&self, params: [f32; 4], ssao: [f32; 4]) {
        self.queue.write_buffer(
            &self.uniform_buf,
            0,
            cast_slice(&[PostUniforms { params, ssao }]),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        inv_view_proj: Mat4,
        unjittered_view_proj: Mat4,
        ssao_strength: f32,
        focus_depth: f32,
    ) {
        let resolved = self.taa_resolved.as_ref().expect("taa-resolved").view.clone();
        let history = self.taa_history.as_ref().expect("taa-history").view.clone();
        let hdr = self.hdr.as_ref().expect("hdr").view.clone();
        let jitter_ndc = self.taa_jitter_ndc(self.size);
        let uniforms = TaaUniforms {
            inv_view_proj,
            prev_view_proj: self.taa_prev_view_proj.unwrap_or(unjittered_view_proj),
            params: [
                self.taa_prev_view_proj.is_some() as u32 as f32,
                0.85,
                jitter_ndc.x,
                jitter_ndc.y,
            ],
        };
        self.queue
            .write_buffer(&self.taa_uniform_buf, 0, cast_slice(&[uniforms]));
        let taa_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("taa-bg"),
            layout: &self.taa_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.taa_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&history) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("taa-resolve"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &resolved,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }).forget_lifetime();
        pass.set_pipeline(&self.taa_pipeline);
        pass.set_bind_group(0, &taa_bg, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.taa_resolved.as_ref().expect("taa-resolved").texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.taa_history.as_ref().expect("taa-history").texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d { width: self.size[0], height: self.size[1], depth_or_array_layers: 1 },
        );
        self.taa_prev_view_proj = Some(unjittered_view_proj);
        self.taa_frame_index = self.taa_frame_index.wrapping_add(1);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bloom-bright"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.bloom_a.as_ref().expect("bloom-a").view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }).forget_lifetime();
        self.draw_bright(&mut pass, &resolved);
        drop(pass);

        let bloom_a = self.bloom_a.as_ref().expect("bloom-a").view.clone();
        let bloom_b = self.bloom_b.as_ref().expect("bloom-b").view.clone();
        let texel = [3.0 / self.size[0].max(1) as f32, 3.0 / self.size[1].max(1) as f32];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bloom-horizontal"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &bloom_b,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }).forget_lifetime();
        self.draw_blur(&mut pass, &bloom_a, [texel[0], 0.0]);
        drop(pass);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bloom-vertical"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &bloom_a,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }).forget_lifetime();
        self.draw_blur(&mut pass, &bloom_b, [0.0, texel[1]]);
        drop(pass);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }).forget_lifetime();
        self.draw_composite(&mut pass, depth_view, &resolved, ssao_strength, focus_depth);
    }

    fn src_bind_group(&self, layout: &wgpu::BindGroupLayout, src: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom-src-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Bright-pass: HDR -> current target (bloom_a).
    pub fn draw_bright(&self, rp: &mut wgpu::RenderPass<'static>, src: &wgpu::TextureView) {
        let bg = self.src_bind_group(&self.bloom_src_bgl, src);
        self.write_params([0.0, 0.0, BLOOM_THRESHOLD, BLOOM_KNEE], [0.0; 4]);
        rp.set_pipeline(&self.bright_pipeline);
        rp.set_bind_group(0, &bg, &[]);
        rp.draw(0..3, 0..1);
    }

    /// One separable blur direction: `src` -> current target.
    pub fn draw_blur(&self, rp: &mut wgpu::RenderPass<'static>, src: &wgpu::TextureView, dir: [f32; 2]) {
        let bg = self.src_bind_group(&self.bloom_src_bgl, src);
        self.write_params([dir[0], dir[1], 0.0, 0.0], [0.0; 4]);
        rp.set_pipeline(&self.blur_pipeline);
        rp.set_bind_group(0, &bg, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Final composite: depth-aware HDR + bloom_a -> ACES -> surface.
    pub fn draw_composite(
        &self,
        rp: &mut wgpu::RenderPass<'static>,
        depth_view: &wgpu::TextureView,
        hdr_view: &wgpu::TextureView,
        ssao_strength: f32,
        focus_depth: f32,
    ) {
        let bloom = self.bloom_a.as_ref().expect("bloom_a").view.clone();
        let ray = self.ray_view().clone();
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite-bg"),
            layout: &self.composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&bloom),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(depth_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&ray) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.write_params(
            [
                1.0 / self.size[0].max(1) as f32,
                1.0 / self.size[1].max(1) as f32,
                BLOOM_INTENSITY,
                EXPOSURE,
            ],
            [ssao_strength, 0.5, 18000.0, focus_depth],
        );
        rp.set_pipeline(&self.composite_pipeline);
        rp.set_bind_group(0, &bg, &[]);
        rp.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_tracing_toggle_resets_temporal_history() {
        let gpu = crate::gpu::Gpu::headless();
        let mut post = PostFx::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Bgra8Unorm, wgpu::TextureFormat::Rgba16Float);

        post.set_ray_tracing(false);
        assert!(!post.ray_tracing_enabled());
        assert!(post.ray.prev_view_proj.is_none());
        assert_eq!(post.ray.frame_index, 0);

        post.ray.prev_view_proj = Some(Mat4::IDENTITY);
        post.ray.frame_index = 9;
        post.set_ray_tracing(true);
        assert!(post.ray_tracing_enabled());
        assert!(post.ray.prev_view_proj.is_none());
        assert_eq!(post.ray.frame_index, 0);
    }

    #[test]
    fn ray_uniform_layout_and_resize_reset_temporal_history() {
        assert_eq!(size_of::<RayUniforms>(), 256);
        assert_eq!(align_of::<RayUniforms>(), 16);
        assert_eq!(std::mem::offset_of!(RayUniforms, temporal), 240);

        let gpu = crate::gpu::Gpu::headless();
        let sampler = gpu.device.create_sampler(&Default::default());
        let mut ray = RayTracer::new(&gpu.device, &gpu.queue, &sampler);
        ray.ensure([64, 64]);
        ray.prev_view_proj = Some(Mat4::IDENTITY);
        ray.frame_index = 7;
        ray.target = None;
        ray.history = None;
        ray.ensure([128, 128]);
        assert!(ray.prev_view_proj.is_none());
        assert_eq!(ray.frame_index, 0);
    }

    #[test]
    fn aces_finite_and_bounded() {
        // Exact anchors.
        assert!(aces_tonemap(0.0).abs() < 1e-6);
        assert!(
            (aces_tonemap(16.0) - 1.0).abs() < 0.02,
            "hot input saturates"
        );
        // Monotonic + bounded over the whole HDR range, all finite.
        let mut prev = -1.0f32;
        for i in 0..2000 {
            let x = i as f32 * 0.05;
            let y = aces_tonemap(x);
            assert!(y.is_finite());
            assert!(y >= prev - 1e-6, "non-monotonic at {x}");
            assert!(y <= 1.0);
            prev = y;
        }
    }

    #[test]
    fn bright_pass_thresholds() {
        assert_eq!(bright_weight(0.0), 0.0);
        assert_eq!(bright_weight(BLOOM_THRESHOLD), 0.0);
        assert!(bright_weight(BLOOM_THRESHOLD + BLOOM_KNEE) > 0.999);
        let mid = bright_weight(BLOOM_THRESHOLD + BLOOM_KNEE * 0.5);
        assert!(mid > 0.4 && mid < 0.6, "soft knee midpoint: {mid}");
    }

    #[test]
    fn lightning_is_deterministic_and_has_a_clear_decay() {
        assert_eq!(lightning_pulse(0.0), 1.0);
        assert_eq!(lightning_pulse(0.0), lightning_pulse(0.0));
        assert!(lightning_pulse(0.08) < lightning_pulse(0.0));
        assert_eq!(lightning_pulse(2.0), 0.0);
    }

    #[test]
    fn bloom_kernel_weights_stay_bounded_and_energy_conserving() {
        for horizontal in [false, true] {
            let weights = bloom_kernel_weights(horizontal);
            let energy: f32 = weights.iter().sum();
            assert!((energy - 1.0).abs() <= 1e-4, "kernel energy: {energy}");
            assert!(weights.iter().all(|weight| *weight > 0.0));
        }
    }

    #[test]
    fn tonemap_alignment_and_triangular_dither_bounds() {
        let shader = include_str!("../shaders/tonemap.wgsl");
        assert!(shader.contains("vec2<f32>(offsets[k]) / vec2<f32>(full_dims)"));
        assert!(!shader.contains("half_dims"));

        let ign = |p: [f64; 2]| {
            (52.9829189 * (p[0] * 0.06711056 + p[1] * 0.00583715).rem_euclid(1.0)).rem_euclid(1.0)
        };
        for y in 0..256 {
            for x in 0..256 {
                let p = [x as f64, y as f64];
                let a = ign(p);
                let b = ign([p[0] + 19.19, p[1] + 73.73]);
                let dither = (a + b - 1.0) * (0.5 / 255.0);
                assert!(
                    (-0.5 / 255.0..=0.5 / 255.0).contains(&dither),
                    "out of bounds at ({x}, {y}): a={a}, b={b}, dither={dither}"
                );
            }
        }
    }

    #[test]
    fn fullscreen_triangle_uvs_never_flip() {
        // Golden-rule formula: uv = (p.x*0.5+0.5, 0.5 - p.y*0.5).
        assert_eq!(fulltri_uv(0), [0.0, 1.0]); // NDC (-1,-1) bottom-left
        assert_eq!(fulltri_uv(1), [2.0, 1.0]); // NDC ( 3,-1) bottom-right
        assert_eq!(fulltri_uv(2), [0.0, -1.0]); // NDC (-1, 3) top-left
        // uv.y = 1 <=> NDC y = -1 (bottom); uv.y = 0 <=> NDC y = +1 (top):
        // screen-space UVs are y-down, matching winit/egui coordinates.
        assert_eq!(fulltri_uv(0)[1], 1.0);
        assert_eq!(1.0 - 2.0 * fulltri_uv(0)[1], -1.0);
        let top_uv_y = 0.5 - 1.0 * 0.5; // NDC y=+1 (screen top) => uv.y = 0
        assert_eq!(top_uv_y, 0.0);
        assert_eq!(1.0 - 2.0 * top_uv_y, 1.0);
    }
}