//! Safe cross-platform `wgpu 31` WebGPU distilled track (`#![forbid(unsafe_code)]` compatible).

use std::sync::Mutex;

use wgpu::util::DeviceExt;

use crate::material_bank::PbrMaterialBankMipLevel;
use crate::scene_renderer::{
    RenderedFrame, SceneRenderSnapshot, CLEAR_COLOR_RGBA, UNIT_CUBE_VERTEX_COUNT,
};
use crate::shader::CompiledShaderPair;
use crate::{RhiBackendTrack, RhiError};

struct CachedWgpuPipeline {
    shader_blake3: String,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

struct CachedWgpuMaterialBank {
    blake3: [u8; 32],
    albedo_view: wgpu::TextureView,
    normal_view: wgpu::TextureView,
    orm_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

/// Persistent headless `wgpu` rendering backend matching the WebGPU binding contract.
pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    backend_name: String,
    pipeline_cache: Mutex<Option<CachedWgpuPipeline>>,
    bank_cache: Mutex<Option<CachedWgpuMaterialBank>>,
}

impl std::fmt::Debug for WgpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuBackend")
            .field("adapter", &self.adapter_name)
            .field("backend", &self.backend_name)
            .finish()
    }
}

impl WgpuBackend {
    /// Opens a persistent headless GPU device via `wgpu`.
    pub fn new_headless() -> Result<Self, RhiError> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| RhiError::Backend(format!("wgpu request_adapter failed: {e}")))?;

        let info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .map_err(|e| RhiError::Backend(format!("wgpu request_device failed: {e}")))?;

        Ok(Self {
            device,
            queue,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            pipeline_cache: Mutex::new(None),
            bank_cache: Mutex::new(None),
        })
    }

    /// Adapter description reported by `wgpu`.
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Underlying graphics backend selected by `wgpu`.
    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Compiles a Slang-emitted WGSL compute shader (`cs_restir_gi`) through `wgpu`/Naga into a
    /// live compute pipeline, proving WebGPU shader legality end-to-end.
    pub fn verify_compute_shader_wgsl(
        &self,
        wgsl_source: &str,
        entry_point: &str,
    ) -> Result<(), RhiError> {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("nomos_compute_verify_wgsl"),
                source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
            });
        let _pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("nomos_compute_verify_pso"),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        Ok(())
    }

    /// Compiles (or reuses cached) `shaders.wgsl_source` pipeline and renders `snapshot`.
    pub fn render_scene(
        &self,
        shaders: &CompiledShaderPair,
        snapshot: &SceneRenderSnapshot,
    ) -> Result<RenderedFrame, RhiError> {
        let mut cache_guard = self
            .pipeline_cache
            .lock()
            .map_err(|_| RhiError::Backend("wgpu pipeline cache mutex poisoned".to_owned()))?;
        let needs_rebuild = cache_guard
            .as_ref()
            .is_none_or(|c| c.shader_blake3 != shaders.source_blake3);

        if needs_rebuild {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("nomos_pbr_basic_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(shaders.wgsl_source.as_str().into()),
                });

            // Exact @group(0) @binding(N) layout emitted by `slangc -target wgsl`:
            // 0: g_frame (uniform 688B), 1: g_draw (uniform 96B), 2: g_vertices (storage read),
            // 3: g_albedo_array (2d-array), 4: g_linear_sampler (sampler),
            // 5: g_normal_array (2d-array), 6: g_orm_array (2d-array).
            let bind_group_layout =
                self.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("nomos_pbr_bgl"),
                        entries: &[
                            wgpu::BindGroupLayoutEntry {
                                binding: 0,
                                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Uniform,
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 1,
                                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Uniform,
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 2,
                                visibility: wgpu::ShaderStages::VERTEX,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 3,
                                visibility: wgpu::ShaderStages::FRAGMENT,
                                ty: wgpu::BindingType::Texture {
                                    sample_type: wgpu::TextureSampleType::Float {
                                        filterable: true,
                                    },
                                    view_dimension: wgpu::TextureViewDimension::D2Array,
                                    multisampled: false,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 4,
                                visibility: wgpu::ShaderStages::FRAGMENT,
                                ty: wgpu::BindingType::Sampler(
                                    wgpu::SamplerBindingType::Filtering,
                                ),
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 5,
                                visibility: wgpu::ShaderStages::FRAGMENT,
                                ty: wgpu::BindingType::Texture {
                                    sample_type: wgpu::TextureSampleType::Float {
                                        filterable: true,
                                    },
                                    view_dimension: wgpu::TextureViewDimension::D2Array,
                                    multisampled: false,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 6,
                                visibility: wgpu::ShaderStages::FRAGMENT,
                                ty: wgpu::BindingType::Texture {
                                    sample_type: wgpu::TextureSampleType::Float {
                                        filterable: true,
                                    },
                                    view_dimension: wgpu::TextureViewDimension::D2Array,
                                    multisampled: false,
                                },
                                count: None,
                            },
                        ],
                    });

            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("nomos_pbr_pipeline_layout"),
                        bind_group_layouts: &[Some(&bind_group_layout)],
                        immediate_size: 0,
                    });

            let pipeline = self
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("nomos_pbr_wgpu_pipeline"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Back),
                        unclipped_depth: false,
                        polygon_mode: wgpu::PolygonMode::Fill,
                        conservative: false,
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                });

            *cache_guard = Some(CachedWgpuPipeline {
                shader_blake3: shaders.source_blake3.clone(),
                bind_group_layout,
                pipeline,
            });
        }
        let cached = cache_guard.as_ref().expect("pipeline cached");
        let bind_group_layout = &cached.bind_group_layout;
        let pipeline = &cached.pipeline;

        let vertex_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nomos_cube_vertices"),
                contents: bytemuck::cast_slice(&snapshot.vertices),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let frame_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nomos_frame_uniforms"),
                contents: bytemuck::bytes_of(&snapshot.frame_uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let mut bank_guard = self
            .bank_cache
            .lock()
            .map_err(|_| RhiError::Backend("wgpu material bank mutex poisoned".to_owned()))?;
        if bank_guard
            .as_ref()
            .is_none_or(|b| b.blake3 != snapshot.material_bank.content_blake3)
        {
            let mips = snapshot.material_bank.build_mip_chains();
            let mip_count = mips.levels.len() as u32;
            let base_size = mips.levels[0].size;
            let upload_array = |label: &str, pick: fn(&PbrMaterialBankMipLevel) -> &[u8]| {
                let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: base_size,
                        height: base_size,
                        depth_or_array_layers: mips.layer_count,
                    },
                    mip_level_count: mip_count,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
                });
                for (mip_idx, lvl) in mips.levels.iter().enumerate() {
                    self.queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex,
                            mip_level: mip_idx as u32,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        pick(lvl),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(lvl.size * 4),
                            rows_per_image: Some(lvl.size),
                        },
                        wgpu::Extent3d {
                            width: lvl.size,
                            height: lvl.size,
                            depth_or_array_layers: mips.layer_count,
                        },
                    );
                }
                tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                })
            };
            let albedo_view = upload_array("nomos_albedo_array", |l| &l.albedo_rgba8);
            let normal_view = upload_array("nomos_normal_array", |l| &l.normal_rgba8);
            let orm_view = upload_array("nomos_orm_array", |l| &l.orm_rgba8);
            let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("nomos_linear_sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: 16,
                ..Default::default()
            });
            *bank_guard = Some(CachedWgpuMaterialBank {
                blake3: snapshot.material_bank.content_blake3,
                albedo_view,
                normal_view,
                orm_view,
                sampler,
            });
        }
        let bank_cached = bank_guard.as_ref().expect("material bank cached");
        let albedo_view = &bank_cached.albedo_view;
        let normal_view = &bank_cached.normal_view;
        let orm_view = &bank_cached.orm_view;
        let sampler = &bank_cached.sampler;

        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nomos_color_rt"),
            size: wgpu::Extent3d {
                width: snapshot.width,
                height: snapshot.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nomos_depth_rt"),
            size: wgpu::Extent3d {
                width: snapshot.width,
                height: snapshot.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Dedicated DrawUniforms buffer + BindGroup per draw avoids overwrite hazards inside one pass.
        let cube_vertex_count = UNIT_CUBE_VERTEX_COUNT.min(snapshot.vertices.len() as u32);
        let mut draw_calls =
            Vec::with_capacity(snapshot.draws.len() + snapshot.custom_draws.len());
        let make_draw_bg = |uniforms: &crate::scene_renderer::DrawUniforms| {
            let draw_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("nomos_draw_uniforms"),
                    contents: bytemuck::bytes_of(uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nomos_draw_bg"),
                layout: bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: draw_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: vertex_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(albedo_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(normal_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(orm_view),
                    },
                ],
            })
        };
        for draw in &snapshot.draws {
            draw_calls.push((make_draw_bg(&draw.uniforms), 0..cube_vertex_count));
        }
        for draw in &snapshot.custom_draws {
            if draw.vertex_count > 0 {
                let end = draw.vertex_start.saturating_add(draw.vertex_count);
                draw_calls.push((make_draw_bg(&draw.uniforms), draw.vertex_start..end));
            }
        }

        let unpadded_bytes_per_row = snapshot.width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let readback_size = u64::from(padded_bytes_per_row) * u64::from(snapshot.height);
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nomos_readback_buf"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nomos_wgpu_encoder"),
            });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pbr_whitebox_forward"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: CLEAR_COLOR_RGBA[0],
                            g: CLEAR_COLOR_RGBA[1],
                            b: CLEAR_COLOR_RGBA[2],
                            a: CLEAR_COLOR_RGBA[3],
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(pipeline);
            for (bg, range) in &draw_calls {
                rpass.set_bind_group(0, bg, &[]);
                rpass.draw(range.clone(), 0..1);
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(snapshot.height),
                },
            },
            wgpu::Extent3d {
                width: snapshot.width,
                height: snapshot.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RhiError::Backend(format!("wgpu readback channel error: {e}")))?
            .map_err(|e| RhiError::Backend(format!("wgpu map_async failed: {e}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RhiError::Backend(format!("wgpu get_mapped_range failed: {e}")))?;
        let mut rgba8 = Vec::with_capacity((unpadded_bytes_per_row * snapshot.height) as usize);
        for row in 0..snapshot.height {
            let start = (row * padded_bytes_per_row) as usize;
            rgba8.extend_from_slice(&mapped[start..start + unpadded_bytes_per_row as usize]);
        }
        drop(mapped);
        readback_buf.unmap();

        Ok(RenderedFrame::from_rgba8(
            RhiBackendTrack::WebGpuDistilled,
            snapshot.width,
            snapshot.height,
            rgba8,
            snapshot.render_graph.graph_blake3,
        ))
    }
}
