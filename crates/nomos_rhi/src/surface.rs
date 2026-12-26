//! Safe Metal-backed `wgpu` window surface presenter & 2D RGBA8 HUD GPU alpha-compositor.
//!
//! Zero `unsafe` code: accepts any [`wgpu::SurfaceTarget<'static>`] without adding windowing deps.

use bytemuck::Zeroable;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

use crate::material_bank::{PbrMaterialBank, PbrMaterialBankMipLevel};
use crate::scene_renderer::{
    DrawUniforms, RenderedFrame, SceneRenderSnapshot, VertexData, CLEAR_COLOR_RGBA,
    UNIT_CUBE_VERTEX_COUNT,
};
use crate::shader::CompiledShaderPair;
use crate::{RhiBackendTrack, RhiError};

const HUD_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(0) var hud_tex: texture_2d<f32>;
@group(0) @binding(1) var hud_sampler: sampler;
struct HudVsOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_hud(@builtin(vertex_index) vid: u32) -> HudVsOut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return HudVsOut(vec4<f32>(pos, 0.0, 1.0), vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5));
}
@fragment
fn fs_hud(in: HudVsOut) -> @location(0) vec4<f32> { return textureSample(hud_tex, hud_sampler, in.uv); }
"#;

/// Telemetry returned after presenting a 3D PBR + 2D HUD frame onto a window surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfacePresentInfo {
    pub width: u32,
    pub height: u32,
    pub draw_count: usize,
    pub hud_composited: bool,
    pub backend_name: String,
    pub adapter_name: String,
}

struct CachedPipe {
    key: String,
    fmt: TextureFormat,
    bgl: BindGroupLayout,
    pipe: RenderPipeline,
}

struct CachedTex {
    w: u32,
    h: u32,
    tex: Texture,
    view: TextureView,
}

struct CachedBankTex {
    blake3: [u8; 32],
    albedo_view: TextureView,
    normal_view: TextureView,
    orm_view: TextureView,
}

struct PipeSpec<'a> {
    label: &'a str,
    wgsl: &'a str,
    vs: &'a str,
    fs: &'a str,
    entries: &'a [BindGroupLayoutEntry],
    fmt: TextureFormat,
    with_depth: bool,
    blend: Option<BlendState>,
    key: String,
}

/// Interactive window swapchain & offscreen 3D+HUD GPU compositor backed by `wgpu` (Metal on macOS).
pub struct WindowSurfaceBackend {
    device: Device,
    queue: Queue,
    surface: Option<Surface<'static>>,
    surface_config: Option<SurfaceConfiguration>,
    target_format: TextureFormat,
    width: u32,
    height: u32,
    adapter_name: String,
    backend_name: String,
    depth_view: TextureView,
    albedo_sampler: Sampler,
    hud_sampler: Sampler,
    albedo_cache: Option<CachedTex>,
    bank_cache: Option<CachedBankTex>,
    hud_cache: Option<CachedTex>,
    frame_cache: Option<CachedTex>,
    pbr_pipe: Option<CachedPipe>,
    hud_pipe: Option<CachedPipe>,
    blit_pipe: Option<CachedPipe>,
}

impl std::fmt::Debug for WindowSurfaceBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowSurfaceBackend")
            .field("adapter", &self.adapter_name)
            .field("backend", &self.backend_name)
            .field("format", &self.target_format)
            .field("size", &(self.width, self.height))
            .field("has_surface", &self.surface.is_some())
            .finish()
    }
}

fn select_non_srgb_format(formats: &[TextureFormat]) -> Result<TextureFormat, RhiError> {
    for pref in [TextureFormat::Bgra8Unorm, TextureFormat::Rgba8Unorm] {
        if formats.contains(&pref) {
            return Ok(pref);
        }
    }
    formats
        .iter()
        .copied()
        .find(|f| *f == f.remove_srgb_suffix())
        .or_else(|| formats.first().copied())
        .ok_or_else(|| RhiError::Backend("surface reports no supported pixel formats".to_owned()))
}

fn tex_2d(device: &Device, label: &str, w: u32, h: u32, format: TextureFormat, usage: TextureUsages) -> (Texture, TextureView) {
    let tex = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: TextureDimension::D2,
        format, usage, view_formats: &[], texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&TextureViewDescriptor::default());
    (tex, view)
}

fn bgl(binding: u32, visibility: ShaderStages, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

fn build_pipe(device: &Device, spec: PipeSpec<'_>) -> CachedPipe {
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(spec.label),
        source: ShaderSource::Wgsl(spec.wgsl.into()),
    });
    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor { label: Some(spec.label), entries: spec.entries });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(spec.label), bind_group_layouts: &[Some(&bgl)], immediate_size: 0,
    });
    let pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(spec.label),
        layout: Some(&layout),
        vertex: VertexState { module: &module, entry_point: Some(spec.vs), buffers: &[], compilation_options: PipelineCompilationOptions::default() },
        primitive: PrimitiveState { front_face: FrontFace::Ccw, cull_mode: spec.with_depth.then_some(Face::Back), ..Default::default() },
        depth_stencil: spec.with_depth.then(|| DepthStencilState {
            format: TextureFormat::Depth32Float, depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::Less), stencil: StencilState::default(), bias: Default::default(),
        }),
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module: &module, entry_point: Some(spec.fs), compilation_options: PipelineCompilationOptions::default(),
            targets: &[Some(ColorTargetState { format: spec.fmt, blend: spec.blend, write_mask: ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    });
    CachedPipe { key: spec.key, fmt: spec.fmt, bgl, pipe }
}

fn build_pbr_pipe(device: &Device, shaders: &CompiledShaderPair, fmt: TextureFormat) -> CachedPipe {
    let ubo = BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
    let ssbo = BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
    let tex_arr = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2Array, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_pipe(device, PipeSpec {
        label: "nomos_surface_pbr", wgsl: &shaders.wgsl_source, vs: "vs_main", fs: "fs_main", fmt, with_depth: true, blend: None,
        key: shaders.source_blake3.clone(),
        entries: &[
            bgl(0, ShaderStages::VERTEX_FRAGMENT, ubo), bgl(1, ShaderStages::VERTEX_FRAGMENT, ubo),
            bgl(2, ShaderStages::VERTEX, ssbo), bgl(3, ShaderStages::FRAGMENT, tex_arr), bgl(4, ShaderStages::FRAGMENT, smp),
            bgl(5, ShaderStages::FRAGMENT, tex_arr), bgl(6, ShaderStages::FRAGMENT, tex_arr),
        ],
    })
}

fn build_hud_pipe(device: &Device, fmt: TextureFormat) -> CachedPipe {
    build_quad_pipe(device, "nomos_surface_hud", fmt, Some(BlendState::ALPHA_BLENDING))
}

fn build_quad_pipe(device: &Device, label: &str, fmt: TextureFormat, blend: Option<BlendState>) -> CachedPipe {
    let tex = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_pipe(device, PipeSpec {
        label, wgsl: HUD_COMPOSITE_WGSL, vs: "vs_hud", fs: "fs_hud", fmt, with_depth: false,
        blend, key: String::new(),
        entries: &[bgl(0, ShaderStages::FRAGMENT, tex), bgl(1, ShaderStages::FRAGMENT, smp)],
    })
}

fn upload_bank_mip_arrays(
    device: &Device,
    queue: &Queue,
    bank: &PbrMaterialBank,
) -> (TextureView, TextureView, TextureView) {
    let mips = bank.build_mip_chains();
    let mip_count = mips.levels.len() as u32;
    let base_size = mips.levels[0].size;
    let upload = |label: &str, pick: fn(&PbrMaterialBankMipLevel) -> &[u8]| -> TextureView {
        let tex = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width: base_size, height: base_size, depth_or_array_layers: mips.layer_count },
            mip_level_count: mip_count, sample_count: 1, dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm, usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[], texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
        });
        for (mip_idx, lvl) in mips.levels.iter().enumerate() {
            queue.write_texture(
                TexelCopyTextureInfo { texture: &tex, mip_level: mip_idx as u32, origin: Origin3d::ZERO, aspect: TextureAspect::All },
                pick(lvl),
                TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lvl.size * 4), rows_per_image: Some(lvl.size) },
                Extent3d { width: lvl.size, height: lvl.size, depth_or_array_layers: mips.layer_count },
            );
        }
        tex.create_view(&TextureViewDescriptor { dimension: Some(TextureViewDimension::D2Array), ..Default::default() })
    };
    (
        upload("nomos_surf_albedo_arr", |l| &l.albedo_rgba8),
        upload("nomos_surf_normal_arr", |l| &l.normal_rgba8),
        upload("nomos_surf_orm_arr", |l| &l.orm_rgba8),
    )
}

fn upload_rgba8_cached<'a>(
    device: &Device, queue: &Queue, cache: &'a mut Option<CachedTex>, label: &str, w: u32, h: u32, rgba8: &[u8],
) -> Result<&'a TextureView, RhiError> {
    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if rgba8.len() != expected {
        return Err(RhiError::Validation(format!("{label} length mismatch: expected {expected}, got {}", rgba8.len())));
    }
    if cache.as_ref().is_none_or(|c| c.w != w || c.h != h) {
        let (tex, view) = tex_2d(device, label, w, h, TextureFormat::Rgba8Unorm, TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST);
        *cache = Some(CachedTex { w, h, tex, view });
    }
    let entry = cache.as_ref().expect("cached tex");
    queue.write_texture(
        TexelCopyTextureInfo { texture: &entry.tex, mip_level: 0, origin: Origin3d::ZERO, aspect: TextureAspect::All },
        rgba8,
        TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    Ok(&entry.view)
}

impl WindowSurfaceBackend {
    fn init_from_instance(instance: Instance, surface: Option<Surface<'static>>, width: u32, height: u32) -> Result<Self, RhiError> {
        let (w, h) = (width.max(1), height.max(1));
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance, compatible_surface: surface.as_ref(),
            force_fallback_adapter: false, apply_limit_buckets: false,
        })).map_err(|e| RhiError::Backend(format!("wgpu request_adapter failed: {e}")))?;

        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor::default()))
            .map_err(|e| RhiError::Backend(format!("wgpu request_device failed: {e}")))?;

        let (target_format, surface_config) = if let Some(surf) = surface.as_ref() {
            let format = select_non_srgb_format(&surf.get_capabilities(&adapter).formats)?;
            let cfg = SurfaceConfiguration {
                usage: TextureUsages::RENDER_ATTACHMENT, format, color_space: SurfaceColorSpace::Auto,
                width: w, height: h, present_mode: PresentMode::AutoVsync,
                desired_maximum_frame_latency: 2, alpha_mode: CompositeAlphaMode::Auto, view_formats: vec![],
            };
            surf.configure(&device, &cfg);
            (format, Some(cfg))
        } else {
            (TextureFormat::Rgba8Unorm, None)
        };

        let depth_view = tex_2d(&device, "nomos_surface_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT).1;
        let albedo_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("nomos_albedo_smp"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let hud_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("nomos_hud_smp"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let hud_pipe = Some(build_hud_pipe(&device, target_format));
        let blit_pipe = Some(build_quad_pipe(&device, "nomos_surface_blit", target_format, None));
        Ok(Self {
            albedo_sampler,
            hud_sampler,
            device, queue, surface, surface_config, target_format, width: w, height: h,
            adapter_name: info.name, backend_name: format!("{:?}", info.backend),
            depth_view, albedo_cache: None, bank_cache: None, hud_cache: None, frame_cache: None, pbr_pipe: None, hud_pipe, blit_pipe,
        })
    }

    /// Creates a Metal-backed window surface preferring non-sRGB formats (`Bgra8Unorm`/`Rgba8Unorm`).
    pub fn new_for_surface(target: impl Into<SurfaceTarget<'static>>, width: u32, height: u32) -> Result<Self, RhiError> {
        let instance = Instance::default();
        let surface = instance.create_surface(target).map_err(|e| RhiError::Backend(format!("wgpu create_surface failed: {e}")))?;
        Self::init_from_instance(instance, Some(surface), width, height)
    }

    /// Creates a headless offscreen compositor for 3D + 2D HUD rendering and GPU tests.
    pub fn new_offscreen(width: u32, height: u32) -> Result<Self, RhiError> {
        Self::init_from_instance(Instance::default(), None, width, height)
    }

    pub fn adapter_name(&self) -> &str { &self.adapter_name }
    pub fn backend_name(&self) -> &str { &self.backend_name }
    pub fn size(&self) -> (u32, u32) { (self.width, self.height) }

    /// Safely clamps dimensions `>= 1`, reconfigures swapchain if present, and recreates depth RT.
    pub fn resize(&mut self, width: u32, height: u32) {
        let (w, h) = (width.max(1), height.max(1));
        self.width = w;
        self.height = h;
        if let (Some(s), Some(cfg)) = (self.surface.as_ref(), self.surface_config.as_mut()) {
            cfg.width = w;
            cfg.height = h;
            s.configure(&self.device, cfg);
        }
        self.depth_view = tex_2d(&self.device, "nomos_surface_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT).1;
    }

    fn encode_hud_pass(
        &mut self, encoder: &mut CommandEncoder, color_view: &TextureView, fmt: TextureFormat,
        hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<bool, RhiError> {
        let Some((hud_bytes, hud_w, hud_h)) = hud_rgba8.filter(|(_, w, h)| *w > 0 && *h > 0) else {
            return Ok(false);
        };
        if self.hud_pipe.as_ref().is_none_or(|c| c.fmt != fmt) {
            self.hud_pipe = Some(build_hud_pipe(&self.device, fmt));
        }
        let hud_view = upload_rgba8_cached(&self.device, &self.queue, &mut self.hud_cache, "nomos_hud", hud_w, hud_h, hud_bytes)?;
        let hud = self.hud_pipe.as_ref().expect("HUD cached");
        let hud_bg = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("nomos_hud_bg"), layout: &hud.bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(hud_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&self.hud_sampler) },
            ],
        });
        let mut hp = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("nomos_surface_hud"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: color_view, depth_slice: None, resolve_target: None,
                ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
            })],
            depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
        });
        hp.set_pipeline(&hud.pipe);
        hp.set_bind_group(0, &hud_bg, &[]);
        hp.draw(0..3, 0..1);
        Ok(true)
    }

    fn readback_offscreen_rgba8(&self, color_tex: &Texture, mut encoder: CommandEncoder, w: u32, h: u32, graph_blake3: [u8; 32]) -> Result<RenderedFrame, RhiError> {
        let unpadded = w * 4;
        let padded = unpadded.div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&BufferDescriptor {
            label: Some("nomos_off_readback"), size: u64::from(padded) * u64::from(h),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ, mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo { texture: color_tex, mip_level: 0, origin: Origin3d::ZERO, aspect: TextureAspect::All },
            TexelCopyBufferInfo { buffer: &readback, layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) } },
            Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |res| { let _ = tx.send(res); });
        let _ = self.device.poll(PollType::wait_indefinitely());
        rx.recv().map_err(|e| RhiError::Backend(format!("readback recv: {e}")))?
            .map_err(|e| RhiError::Backend(format!("map_async: {e}")))?;
        let mapped = slice.get_mapped_range().map_err(|e| RhiError::Backend(format!("mapped_range: {e}")))?;
        let mut rgba8 = Vec::with_capacity((unpadded * h) as usize);
        for row in 0..h {
            let start = (row * padded) as usize;
            rgba8.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
        drop(mapped);
        readback.unmap();
        let track = if self.backend_name.contains("Metal") { RhiBackendTrack::MacOsMetal } else { RhiBackendTrack::WebGpuDistilled };
        Ok(RenderedFrame::from_rgba8(track, w, h, rgba8, graph_blake3))
    }

    fn acquire_surface_frame(&self, caller: &str) -> Result<Option<(SurfaceTexture, bool)>, RhiError> {
        let Some(surface) = self.surface.as_ref() else {
            return Err(RhiError::Validation(format!("{caller} requires a windowed surface")));
        };
        let mut acquired = surface.get_current_texture();
        if matches!(acquired, CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated) {
            if let Some(cfg) = self.surface_config.as_ref() { surface.configure(&self.device, cfg); }
            acquired = surface.get_current_texture();
        }
        match acquired {
            CurrentSurfaceTexture::Success(tex) => Ok(Some((tex, false))),
            CurrentSurfaceTexture::Suboptimal(tex) => Ok(Some((tex, true))),
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => Ok(None),
            other => Err(RhiError::Backend(format!("surface acquire failed: {other:?}"))),
        }
    }

    fn finish_present(&self, encoder: CommandEncoder, output: SurfaceTexture, suboptimal: bool, draw_count: usize, hud_composited: bool) -> SurfacePresentInfo {
        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(output);
        if suboptimal {
            if let (Some(s), Some(cfg)) = (self.surface.as_ref(), self.surface_config.as_ref()) { s.configure(&self.device, cfg); }
        }
        SurfacePresentInfo {
            width: self.width, height: self.height, draw_count, hud_composited,
            backend_name: self.backend_name.clone(), adapter_name: self.adapter_name.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_scene_and_hud(
        &mut self, encoder: &mut CommandEncoder, color_view: &TextureView, depth_override: Option<&TextureView>,
        fmt: TextureFormat, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<(usize, bool), RhiError> {
        if self.pbr_pipe.as_ref().is_none_or(|c| c.key != shaders.source_blake3 || c.fmt != fmt) {
            self.pbr_pipe = Some(build_pbr_pipe(&self.device, shaders, fmt));
        }

        let fallback = [VertexData::zeroed()];
        let verts: &[VertexData] = if snapshot.vertices.is_empty() { &fallback } else { &snapshot.vertices };
        let vbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_verts"), contents: bytemuck::cast_slice(verts), usage: BufferUsages::STORAGE });
        let fbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_frame"), contents: bytemuck::bytes_of(&snapshot.frame_uniforms), usage: BufferUsages::UNIFORM });
        if self.bank_cache.as_ref().is_none_or(|b| b.blake3 != snapshot.material_bank.content_blake3) {
            let bank = &snapshot.material_bank;
            let (albedo_view, normal_view, orm_view) = upload_bank_mip_arrays(&self.device, &self.queue, bank);
            self.bank_cache = Some(CachedBankTex {
                blake3: bank.content_blake3,
                albedo_view,
                normal_view,
                orm_view,
            });
        }
        let bank_tex = self.bank_cache.as_ref().expect("bank cached");
        let _ = &self.albedo_cache;

        let pbr = self.pbr_pipe.as_ref().expect("PBR cached");
        let cube_verts = UNIT_CUBE_VERTEX_COUNT.min(snapshot.vertices.len() as u32);
        let mut draw_calls = Vec::with_capacity(snapshot.draws.len() + snapshot.custom_draws.len());
        let make_bg = |u: &DrawUniforms| {
            let dbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_draw"), contents: bytemuck::bytes_of(u), usage: BufferUsages::UNIFORM });
            self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_draw_bg"), layout: &pbr.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: fbuf.as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: dbuf.as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&bank_tex.albedo_view) },
                    BindGroupEntry { binding: 4, resource: BindingResource::Sampler(&self.albedo_sampler) },
                    BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&bank_tex.normal_view) },
                    BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&bank_tex.orm_view) },
                ],
            })
        };
        if cube_verts > 0 {
            for d in &snapshot.draws { draw_calls.push((make_bg(&d.uniforms), 0..cube_verts)); }
        }
        for d in &snapshot.custom_draws {
            if d.vertex_count > 0 { draw_calls.push((make_bg(&d.uniforms), d.vertex_start..d.vertex_start.saturating_add(d.vertex_count))); }
        }
        let draw_count = draw_calls.len();

        {
            let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_surface_3d"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: color_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color { r: CLEAR_COLOR_RGBA[0], g: CLEAR_COLOR_RGBA[1], b: CLEAR_COLOR_RGBA[2], a: CLEAR_COLOR_RGBA[3] }), store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: depth_override.unwrap_or(&self.depth_view),
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.0), store: StoreOp::Store }), stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            rp.set_pipeline(&pbr.pipe);
            for (bg, range) in &draw_calls { rp.set_bind_group(0, bg, &[]); rp.draw(range.clone(), 0..1); }
        }

        let hud_composited = self.encode_hud_pass(encoder, color_view, fmt, hud_rgba8)?;
        Ok((draw_count, hud_composited))
    }

    /// Renders 3D PBR (`draws` + `custom_draws`) + optional 2D RGBA8 HUD onto the live swapchain,
    /// reconfiguring and retrying once on `Lost | Outdated`.
    pub fn render_and_present(
        &mut self, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<SurfacePresentInfo, RhiError> {
        let Some((output, suboptimal)) = self.acquire_surface_frame("render_and_present")? else {
            return Ok(SurfacePresentInfo {
                width: self.width, height: self.height, draw_count: 0, hud_composited: false,
                backend_name: self.backend_name.clone(), adapter_name: self.adapter_name.clone(),
            });
        };
        let color_view = output.texture.create_view(&TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_present") });
        let (draw_count, hud_composited) = self.encode_scene_and_hud(&mut encoder, &color_view, None, self.target_format, shaders, snapshot, hud_rgba8)?;
        Ok(self.finish_present(encoder, output, suboptimal, draw_count, hud_composited))
    }

    /// Renders the exact 3D + 2D HUD composite pipeline into an `Rgba8Unorm` readback texture.
    pub fn render_offscreen_with_hud(
        &mut self, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<RenderedFrame, RhiError> {
        let (w, h) = (snapshot.width.max(1), snapshot.height.max(1));
        let local_depth = (w != self.width || h != self.height)
            .then(|| tex_2d(&self.device, "nomos_off_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT).1);
        let (color_tex, color_view) = tex_2d(&self.device, "nomos_off_color", w, h, TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_off_enc") });
        self.encode_scene_and_hud(&mut encoder, &color_view, local_depth.as_ref(), TextureFormat::Rgba8Unorm, shaders, snapshot, hud_rgba8)?;
        self.readback_offscreen_rgba8(&color_tex, encoder, w, h, snapshot.render_graph.graph_blake3)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rgba8_and_hud(
        &mut self, encoder: &mut CommandEncoder, color_view: &TextureView, fmt: TextureFormat,
        frame_rgba8: &[u8], frame_w: u32, frame_h: u32, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<bool, RhiError> {
        if self.blit_pipe.as_ref().is_none_or(|c| c.fmt != fmt) {
            self.blit_pipe = Some(build_quad_pipe(&self.device, "nomos_surface_blit", fmt, None));
        }
        let frame_view = upload_rgba8_cached(&self.device, &self.queue, &mut self.frame_cache, "nomos_rt_frame", frame_w.max(1), frame_h.max(1), frame_rgba8)?;
        let blit = self.blit_pipe.as_ref().expect("blit cached");
        let frame_bg = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("nomos_rt_frame_bg"), layout: &blit.bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(frame_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&self.hud_sampler) },
            ],
        });
        {
            let mut bp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_surface_rt_blit"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: color_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            bp.set_pipeline(&blit.pipe);
            bp.set_bind_group(0, &frame_bg, &[]);
            bp.draw(0..3, 0..1);
        }
        self.encode_hud_pass(encoder, color_view, fmt, hud_rgba8)
    }

    /// Uploads a hardware-raytraced RGBA8 frame, alpha-composites optional HUD, and presents to the swapchain.
    pub fn present_rgba8_with_hud(
        &mut self, frame_rgba8: &[u8], frame_w: u32, frame_h: u32, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<SurfacePresentInfo, RhiError> {
        let Some((output, suboptimal)) = self.acquire_surface_frame("present_rgba8_with_hud")? else {
            return Ok(SurfacePresentInfo {
                width: self.width, height: self.height, draw_count: 0, hud_composited: false,
                backend_name: self.backend_name.clone(), adapter_name: self.adapter_name.clone(),
            });
        };
        let color_view = output.texture.create_view(&TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_present_rt") });
        let hud_composited = self.encode_rgba8_and_hud(&mut encoder, &color_view, self.target_format, frame_rgba8, frame_w, frame_h, hud_rgba8)?;
        Ok(self.finish_present(encoder, output, suboptimal, 1, hud_composited))
    }

    /// Offscreen RGBA8 + HUD alpha-compositor for crisp `--smoke-rt` hardware ray-traced captures.
    pub fn composite_rgba8_with_hud_offscreen(
        &mut self, frame_rgba8: &[u8], frame_w: u32, frame_h: u32, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<RenderedFrame, RhiError> {
        let (w, h) = (frame_w.max(1), frame_h.max(1));
        let (color_tex, color_view) = tex_2d(&self.device, "nomos_rt_off_color", w, h, TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_rt_off_enc") });
        self.encode_rgba8_and_hud(&mut encoder, &color_view, TextureFormat::Rgba8Unorm, frame_rgba8, w, h, hud_rgba8)?;
        self.readback_offscreen_rgba8(&color_tex, encoder, w, h, [0u8; 32])
    }
}
