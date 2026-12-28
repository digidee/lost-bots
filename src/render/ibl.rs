//! Dirty-flag GPU prefiltered biome environment generation.

use glam::Vec3;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct IblUniform {
    sun_dir: [f32; 4],
    params: [f32; 4],
}

pub struct IblCubemap {
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pipeline: wgpu::ComputePipeline,
    uniforms: [wgpu::Buffer; 5],
    bind_groups: [wgpu::BindGroup; 5],
    key: Option<(u32, [i16; 4])>,
    #[cfg(test)]
    pub dispatch_count: u32,
}

impl IblCubemap {
    pub fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("biome-ibl-cubemap"),
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 6 },
            mip_level_count: 5,
            sample_count: 1,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("biome-ibl-cube-view"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("biome-ibl-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let storage_views: [wgpu::TextureView; 5] = std::array::from_fn(|mip| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("biome-ibl-mip-storage"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: mip as u32,
                mip_level_count: Some(1),
                ..Default::default()
            })
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ibl-gen-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::include_wgsl!("../shaders/ibl_gen.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("biome-ibl-generation"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ibl-gen-layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            })),
            module: &module,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniforms: [wgpu::Buffer; 5] = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ibl-mip-uniforms"),
                size: size_of::<IblUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let bind_groups = std::array::from_fn(|mip| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ibl-mip-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniforms[mip].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&storage_views[mip]) },
                ],
            })
        });
        Self {
            view,
            sampler,
            pipeline,
            uniforms,
            bind_groups,
            key: None,
            #[cfg(test)]
            dispatch_count: 0,
        }
    }

    /// Returns true when the environment was regenerated.
    pub fn update(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        theme: u32,
        sun_dir: Vec3,
        night: f32,
    ) -> bool {
        let sun = sun_dir.normalize();
        let key = (theme, [
            (sun.x * 2048.0).round() as i16,
            (sun.y * 2048.0).round() as i16,
            (sun.z * 2048.0).round() as i16,
            (night.clamp(0.0, 1.0) * 512.0).round() as i16,
        ]);
        if self.key == Some(key) {
            return false;
        }
        for (mip, buffer) in self.uniforms.iter().enumerate() {
            let uniform = IblUniform {
                sun_dir: [sun.x, sun.y, sun.z, 0.0],
                params: [theme as f32, night.clamp(0.0, 1.0), mip as f32, mip as f32 / 4.0],
            };
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&uniform));
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("biome-ibl-generation"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        for (mip, bg) in self.bind_groups.iter().enumerate() {
            let size: u32 = 64 >> mip;
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 6);
        }
        drop(pass);
        self.key = Some(key);
        #[cfg(test)]
        {
            self.dispatch_count += 5;
        }
        true
    }
}
