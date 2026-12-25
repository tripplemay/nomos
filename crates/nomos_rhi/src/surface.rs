//! Safe Metal-backed `wgpu` window surface presenter & 2D RGBA8 HUD GPU alpha-compositor.
//!
//! Zero `unsafe` code: accepts any [`wgpu::SurfaceTarget<'static>`] without adding windowing deps.

use bytemuck::Zeroable;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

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
    hud_cache: Option<CachedTex>,
    pbr_pipe: Option<CachedPipe>,
    hud_pipe: Option<CachedPipe>,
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
    let tex = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_pipe(device, PipeSpec {
        label: "nomos_surface_pbr", wgsl: &shaders.wgsl_source, vs: "vs_main", fs: "fs_main", fmt, with_depth: true, blend: None,
        key: shaders.source_blake3.clone(),
        entries: &[
            bgl(0, ShaderStages::VERTEX_FRAGMENT, ubo), bgl(1, ShaderStages::VERTEX_FRAGMENT, ubo),
            bgl(2, ShaderStages::VERTEX, ssbo), bgl(3, ShaderStages::FRAGMENT, tex), bgl(4, ShaderStages::FRAGMENT, smp),
        ],
    })
}

fn build_hud_pipe(device: &Device, fmt: TextureFormat) -> CachedPipe {
    let tex = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_pipe(device, PipeSpec {
        label: "nomos_surface_hud", wgsl: HUD_COMPOSITE_WGSL, vs: "vs_hud", fs: "fs_hud", fmt, with_depth: false,
        blend: Some(BlendState::ALPHA_BLENDING), key: String::new(),
        entries: &[bgl(0, ShaderStages::FRAGMENT, tex), bgl(1, ShaderStages::FRAGMENT, smp)],
    })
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
        let mk_smp = |label, mode| device.create_sampler(&SamplerDescriptor {
            label: Some(label), address_mode_u: mode, address_mode_v: mode,
            mag_filter: FilterMode::Linear, min_filter: FilterMode::Linear, ..Default::default()
        });
        let hud_pipe = Some(build_hud_pipe(&device, target_format));
        Ok(Self {
            albedo_sampler: mk_smp("nomos_albedo_smp", AddressMode::Repeat),
            hud_sampler: mk_smp("nomos_hud_smp", AddressMode::ClampToEdge),
            device, queue, surface, surface_config, target_format, width: w, height: h,
            adapter_name: info.name, backend_name: format!("{:?}", info.backend),
            depth_view, albedo_cache: None, hud_cache: None, pbr_pipe: None, hud_pipe,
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

    #[allow(clippy::too_many_arguments)]
    fn encode_scene_and_hud(
        &mut self, encoder: &mut CommandEncoder, color_view: &TextureView, depth_override: Option<&TextureView>,
        fmt: TextureFormat, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<(usize, bool), RhiError> {
        if self.pbr_pipe.as_ref().is_none_or(|c| c.key != shaders.source_blake3 || c.fmt != fmt) {
            self.pbr_pipe = Some(build_pbr_pipe(&self.device, shaders, fmt));
        }
        if self.hud_pipe.as_ref().is_none_or(|c| c.fmt != fmt) {
            self.hud_pipe = Some(build_hud_pipe(&self.device, fmt));
        }

        let fallback = [VertexData::zeroed()];
        let verts: &[VertexData] = if snapshot.vertices.is_empty() { &fallback } else { &snapshot.vertices };
        let vbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_verts"), contents: bytemuck::cast_slice(verts), usage: BufferUsages::STORAGE });
        let fbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_frame"), contents: bytemuck::bytes_of(&snapshot.frame_uniforms), usage: BufferUsages::UNIFORM });
        let albedo_view = upload_rgba8_cached(&self.device, &self.queue, &mut self.albedo_cache, "nomos_albedo", snapshot.albedo_size.max(1), snapshot.albedo_size.max(1), &snapshot.albedo_rgba8)?;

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
                    BindGroupEntry { binding: 3, resource: BindingResource::TextureView(albedo_view) },
                    BindGroupEntry { binding: 4, resource: BindingResource::Sampler(&self.albedo_sampler) },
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

        let mut hud_composited = false;
        if let Some((hud_bytes, hud_w, hud_h)) = hud_rgba8.filter(|(_, w, h)| *w > 0 && *h > 0) {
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
            hud_composited = true;
        }
        Ok((draw_count, hud_composited))
    }

    /// Renders 3D PBR (`draws` + `custom_draws`) + optional 2D RGBA8 HUD onto the live swapchain,
    /// reconfiguring and retrying once on `Lost | Outdated`.
    pub fn render_and_present(
        &mut self, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<SurfacePresentInfo, RhiError> {
        let Some(surface) = self.surface.as_ref() else {
            return Err(RhiError::Validation("render_and_present requires a windowed surface".to_owned()));
        };
        let mut acquired = surface.get_current_texture();
        if matches!(acquired, CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated) {
            if let Some(cfg) = self.surface_config.as_ref() { surface.configure(&self.device, cfg); }
            acquired = surface.get_current_texture();
        }
        let (output, suboptimal) = match acquired {
            CurrentSurfaceTexture::Success(tex) => (tex, false),
            CurrentSurfaceTexture::Suboptimal(tex) => (tex, true),
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => {
                return Ok(SurfacePresentInfo {
                    width: self.width, height: self.height, draw_count: 0, hud_composited: false,
                    backend_name: self.backend_name.clone(), adapter_name: self.adapter_name.clone(),
                });
            }
            other => return Err(RhiError::Backend(format!("surface acquire failed: {other:?}"))),
        };
        let color_view = output.texture.create_view(&TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_present") });
        let fmt = self.target_format;
        let (draw_count, hud_composited) = self.encode_scene_and_hud(&mut encoder, &color_view, None, fmt, shaders, snapshot, hud_rgba8)?;
        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(output);
        if suboptimal {
            if let (Some(s), Some(cfg)) = (self.surface.as_ref(), self.surface_config.as_ref()) { s.configure(&self.device, cfg); }
        }
        Ok(SurfacePresentInfo {
            width: self.width, height: self.height, draw_count, hud_composited,
            backend_name: self.backend_name.clone(), adapter_name: self.adapter_name.clone(),
        })
    }

    /// Renders the exact 3D + 2D HUD composite pipeline into an `Rgba8Unorm` readback texture.
    pub fn render_offscreen_with_hud(
        &mut self, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<RenderedFrame, RhiError> {
        let (w, h) = (snapshot.width.max(1), snapshot.height.max(1));
        let local_depth = (w != self.width || h != self.height)
            .then(|| tex_2d(&self.device, "nomos_off_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT).1);
        let (color_tex, color_view) = tex_2d(&self.device, "nomos_off_color", w, h, TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let unpadded = w * 4;
        let padded = unpadded.div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&BufferDescriptor {
            label: Some("nomos_off_readback"), size: u64::from(padded) * u64::from(h),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ, mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_off_enc") });
        self.encode_scene_and_hud(&mut encoder, &color_view, local_depth.as_ref(), TextureFormat::Rgba8Unorm, shaders, snapshot, hud_rgba8)?;
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo { texture: &color_tex, mip_level: 0, origin: Origin3d::ZERO, aspect: TextureAspect::All },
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
        Ok(RenderedFrame::from_rgba8(track, w, h, rgba8, snapshot.render_graph.graph_blake3))
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use glam::{Mat4, Vec3};
    use nomos_core::WorldPos;
    use super::*;
    use crate::scene_renderer::{unit_cube_vertices, SceneCameraView};
    use crate::shader::SlangCompiler;

    fn load_qinghe() -> (CompiledShaderPair, nomos_world_ir::ResolvedSceneLockfile) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let shaders = SlangCompiler::compile_pbr_dual_track_with_fallback(&root.join("shaders/pbr_basic.slang")).expect("shaders");
        let lockfile = nomos_world_ir::resolve_scene_directory(&root.join("cartridges/tactical_stealth/scenes/m01_qinghe_relay")).expect("qinghe");
        (shaders, lockfile)
    }

    #[test]
    fn offscreen_surface_pipeline_composites_3d_scene_and_alpha_hud() {
        let (shaders, lockfile) = load_qinghe();
        let (w, h) = (320_u32, 180_u32);
        let cam = SceneCameraView::default();
        let mut snap = SceneRenderSnapshot::from_resolved_scene_with_camera(&lockfile, cam, w, h, false, None);
        let banner_tf = WorldPos::from_meters_i64(4, 3, -6).expect("pos").camera_relative_transform_f32(cam.origin, 0, 0) * Mat4::from_scale(Vec3::splat(1.8));
        snap.append_custom_mesh(&unit_cube_vertices(), DrawUniforms { model: banner_tf.to_cols_array_2d(), base_color: [0.15, 0.85, 1.25, 1.0], metallic_roughness_mat_id: [0.1, 0.35, 0.0, 10.0] });

        let mut backend = WindowSurfaceBackend::new_offscreen(w, h).expect("offscreen");
        assert_eq!(backend.size(), (w, h));
        assert!(!backend.adapter_name().is_empty());
        let base = backend.render_offscreen_with_hud(&shaders, &snap, None).expect("3D");
        assert!(base.non_background_pixels > 5_000);

        let mut hud = vec![0_u8; (w * h * 4) as usize];
        for y in 0..32_u32 {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                hud[i..i + 4].copy_from_slice(&[240, 180, 40, 160]);
            }
        }
        let with_hud = backend.render_offscreen_with_hud(&shaders, &snap, Some((&hud, w, h))).expect("3D+HUD");
        assert!(with_hud.non_background_pixels > base.non_background_pixels);
        assert_ne!(base.pixel_blake3, with_hud.pixel_blake3);
        assert!(base.mean_abs_rgb_diff(&with_hud) > 0.02);
        let top_i = ((8 * w + 16) * 4) as usize;
        assert!(with_hud.rgba8[top_i] > base.rgba8[top_i].saturating_add(100));
        let bot_i = (((h - 8) * w + 16) * 4) as usize;
        assert_eq!(&with_hud.rgba8[bot_i..bot_i + 3], &base.rgba8[bot_i..bot_i + 3]);

        // Verify custom_draws parity across native Metal and wgpu headless backends too.
        let wgpu_f = crate::WgpuBackend::new_headless().expect("wgpu").render_scene(&shaders, &snap).expect("wgpu render");
        assert!(base.mean_abs_rgb_diff(&wgpu_f) < (1.0 / 255.0));
        #[cfg(target_os = "macos")]
        {
            let metal_f = crate::MetalBackend::new_headless().expect("metal").render_scene(&shaders, &snap).expect("metal render");
            assert!(base.mean_abs_rgb_diff(&metal_f) < (5.0 / 255.0));
        }
    }

    #[test]
    fn roof_cutaway_and_selection_highlight_change_rendered_pixels() {
        let (shaders, lockfile) = load_qinghe();
        let (w, h) = (320_u32, 180_u32);
        let cam = SceneCameraView::default();
        let mut backend = WindowSurfaceBackend::new_offscreen(w, h).expect("offscreen");
        let f_base = backend.render_offscreen_with_hud(&shaders, &SceneRenderSnapshot::from_resolved_scene_with_camera(&lockfile, cam, w, h, false, None), None).expect("base");
        let f_cut = backend.render_offscreen_with_hud(&shaders, &SceneRenderSnapshot::from_resolved_scene_with_camera(&lockfile, cam, w, h, true, None), None).expect("cutaway");
        let f_sel = backend.render_offscreen_with_hud(&shaders, &SceneRenderSnapshot::from_resolved_scene_with_camera(&lockfile, cam, w, h, false, Some("watchtower_east")), None).expect("selected");

        let changed_px = |a: &RenderedFrame, b: &RenderedFrame| -> usize {
            a.rgba8.as_chunks::<4>().0.iter().zip(b.rgba8.as_chunks::<4>().0.iter())
                .filter(|(p, q)| p[0].abs_diff(q[0]) > 8 || p[1].abs_diff(q[1]) > 8 || p[2].abs_diff(q[2]) > 8)
                .count()
        };
        assert!(f_cut.non_background_pixels > 3_000 && f_sel.non_background_pixels > 5_000);
        assert_ne!(f_base.pixel_blake3, f_cut.pixel_blake3);
        assert_ne!(f_base.pixel_blake3, f_sel.pixel_blake3);
        assert!(f_base.mean_abs_rgb_diff(&f_cut) > 0.005 && changed_px(&f_base, &f_cut) > 400);
        assert!(f_base.mean_abs_rgb_diff(&f_sel) > 0.001 && changed_px(&f_base, &f_sel) > 250);
    }
}
