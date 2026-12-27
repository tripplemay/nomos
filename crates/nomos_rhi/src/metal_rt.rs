//! Native Apple M4 Metal 4 Hardware Ray Tracing (`MTLAccelerationStructure` BLAS/TLAS +
//! Slang `RayQuery` Soft Shadows & 1-Bounce GI) + Real Apple `MetalFX`
//! (`MTLFXTemporalDenoisedScaler` / `MTLFXSpatialScaler`) Denoiser.
//!
//! All Objective-C / Metal / MetalFX FFI `unsafe` blocks are strictly isolated inside this module
//! with documented `// SAFETY:` invariants.

#![allow(unsafe_code)]

use core::ffi::c_void;
use core::ptr::NonNull;
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2::{msg_send, sel, Encode, Encoding};
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;

use crate::env_hdri::EnvHdriMap;
use crate::gltf_loader::EmbeddedTextureRgba8;
use crate::material_bank::PbrMaterialBank;
use crate::scene_renderer::{
    unit_cube_vertices, PointLightGpu, RenderedFrame, SceneRenderSnapshot, VertexData,
    MAX_POINT_LIGHTS, UNIT_CUBE_VERTEX_COUNT,
};
use crate::shader::CompiledMetalHwRtShader;
use crate::{GeometryVisibilityMask, RhiBackendTrack, RhiError};
pub use crate::{
    MetalFxDenoiserMode, MetalRtCapabilities, MetalRtCutawayRoof, MetalRtFrameConfig,
    MetalRtRenderedFrame,
};

const ASSET_RT_TEX_SIZE: u32 = 1024;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}
#[link(name = "MetalFX", kind = "framework")]
extern "C" {}

/// ABI-exact `simd_float4x4` matching Apple Silicon ARM64 HVA (`v0..v3`) and Objective-C encoding
/// `{?=[4]}` required by `MTLFXTemporalDenoisedScaler::{setWorldToViewMatrix:,setViewToClipMatrix:}`.
#[cfg(target_arch = "aarch64")]
#[repr(C)]
#[derive(Clone, Copy)]
struct SimdFloat4x4([core::arch::aarch64::float32x4_t; 4]);

#[cfg(target_arch = "aarch64")]
impl SimdFloat4x4 {
    fn from_cols(c: [[f32; 4]; 4]) -> Self {
        // SAFETY: `c[i]` is a valid 4-element `f32` array on aarch64 with NEON always present.
        unsafe {
            Self([
                core::arch::aarch64::vld1q_f32(c[0].as_ptr()),
                core::arch::aarch64::vld1q_f32(c[1].as_ptr()),
                core::arch::aarch64::vld1q_f32(c[2].as_ptr()),
                core::arch::aarch64::vld1q_f32(c[3].as_ptr()),
            ])
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct SimdFloat4x4([[f32; 4]; 4]);

#[cfg(not(target_arch = "aarch64"))]
impl SimdFloat4x4 {
    fn from_cols(c: [[f32; 4]; 4]) -> Self { Self(c) }
}

// SAFETY: Clang encodes `typedef struct { simd_float4 columns[4]; } simd_float4x4` as `{?=[4]}`.
unsafe impl Encode for SimdFloat4x4 {
    const ENCODING: Encoding = Encoding::Struct("?", &[Encoding::Array(4, &Encoding::None)]);
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RtFrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    camera_pos_rel: [f32; 4],
    sun_dir_intensity: [f32; 4],
    sun_color_ambient: [f32; 4],
    rt_params: [f32; 4],
    frame_dims_masks: [u32; 4],
    fog_color_density: [f32; 4],
    sky_zenith_exposure: [f32; 4],
    sky_horizon_wetness: [f32; 4],
    light_counts_flags: [u32; 4],
    point_lights: [PointLightGpu; MAX_POINT_LIGHTS],
}

const _: () = assert!(core::mem::size_of::<RtFrameUniforms>() == 848);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RtInstanceData {
    model: [[f32; 4]; 4],
    base_color: [f32; 4],
    metallic_roughness_mat_id: [f32; 4],
    mesh_meta: [u32; 4],
}

struct CachedRtPipelines {
    shader_blake3: String,
    raytrace_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    tonemap_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

struct CachedRtTargets {
    width: u32,
    height: u32,
    denoiser_mode: MetalFxDenoiserMode,
    scaler: Option<Retained<AnyObject>>,
    noisy_radiance: Retained<ProtocolObject<dyn MTLTexture>>,
    depth: Retained<ProtocolObject<dyn MTLTexture>>,
    motion: Retained<ProtocolObject<dyn MTLTexture>>,
    diffuse_albedo: Retained<ProtocolObject<dyn MTLTexture>>,
    specular_albedo: Retained<ProtocolObject<dyn MTLTexture>>,
    normal: Retained<ProtocolObject<dyn MTLTexture>>,
    roughness: Retained<ProtocolObject<dyn MTLTexture>>,
    spec_hit_dist: Retained<ProtocolObject<dyn MTLTexture>>,
    reactive: Retained<ProtocolObject<dyn MTLTexture>>,
    denoised_hdr: Retained<ProtocolObject<dyn MTLTexture>>,
    ldr_denoised: Retained<ProtocolObject<dyn MTLTexture>>,
    ldr_noisy: Retained<ProtocolObject<dyn MTLTexture>>,
}

struct CachedRtBank {
    blake3: [u8; 32],
    albedo: Retained<ProtocolObject<dyn MTLTexture>>,
    normal: Retained<ProtocolObject<dyn MTLTexture>>,
    orm: Retained<ProtocolObject<dyn MTLTexture>>,
}

struct CachedBlas {
    _vbuf: Retained<ProtocolObject<dyn MTLBuffer>>,
    blas: Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
}

struct CachedRtAssetArrays {
    key_blake3: [u8; 32],
    albedo: Retained<ProtocolObject<dyn MTLTexture>>,
    normal: Retained<ProtocolObject<dyn MTLTexture>>,
    orm: Retained<ProtocolObject<dyn MTLTexture>>,
}

struct CachedRtEnvHdri {
    blake3: [u8; 32],
    tex: Retained<ProtocolObject<dyn MTLTexture>>,
}

/// Persistent native Apple Silicon Metal 4 Hardware Ray Tracing + MetalFX Denoiser backend.
pub struct MetalRayTracingBackend {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    capabilities: MetalRtCapabilities,
    pipelines: Option<CachedRtPipelines>,
    cube_blas: Option<Retained<ProtocolObject<dyn MTLAccelerationStructure>>>,
    blas_cache: BTreeMap<[u8; 32], CachedBlas>,
    asset_tex_cache: Option<CachedRtAssetArrays>,
    env_cache: Option<CachedRtEnvHdri>,
    fallback_env: EnvHdriMap,
    targets: Option<CachedRtTargets>,
    bank_cache: Option<CachedRtBank>,
    prev_view_proj: Option<[[f32; 4]; 4]>,
    has_history: bool,
}

impl std::fmt::Debug for MetalRayTracingBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalRayTracingBackend")
            .field("capabilities", &self.capabilities)
            .field("has_history", &self.has_history)
            .finish()
    }
}

fn mat4_to_packed_4x3(m: [[f32; 4]; 4]) -> MTLPackedFloat4x3 {
    MTLPackedFloat4x3 {
        columns: [
            MTLPackedFloat3 { x: m[0][0], y: m[0][1], z: m[0][2] },
            MTLPackedFloat3 { x: m[1][0], y: m[1][1], z: m[1][2] },
            MTLPackedFloat3 { x: m[2][0], y: m[2][1], z: m[2][2] },
            MTLPackedFloat3 { x: m[3][0], y: m[3][1], z: m[3][2] },
        ],
    }
}

fn new_shared_buffer(device: &ProtocolObject<dyn MTLDevice>, bytes: &[u8], label: &str) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RhiError> {
    if bytes.is_empty() {
        return device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| RhiError::Backend(format!("failed creating empty {label}")));
    }
    // SAFETY: `bytes` is a valid live slice copied immediately into Metal shared storage.
    unsafe {
        let ptr = NonNull::new(bytes.as_ptr().cast_mut().cast::<c_void>())
            .ok_or_else(|| RhiError::Backend(format!("null ptr for {label}")))?;
        device.newBufferWithBytes_length_options(ptr, bytes.len(), MTLResourceOptions::StorageModeShared)
    }
    .ok_or_else(|| RhiError::Backend(format!("failed creating Metal buffer {label}")))
}

fn new_tex_2d(
    device: &ProtocolObject<dyn MTLDevice>, width: u32, height: u32,
    format: MTLPixelFormat, storage: MTLStorageMode, usage: MTLTextureUsage, label: &str,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RhiError> {
    let desc = MTLTextureDescriptor::new();
    desc.setPixelFormat(format);
    // SAFETY: `width` and `height` are strictly clamped `>= 1`.
    unsafe {
        desc.setWidth(width.max(1) as usize);
        desc.setHeight(height.max(1) as usize);
    }
    desc.setStorageMode(storage);
    desc.setUsage(usage);
    device
        .newTextureWithDescriptor(&desc)
        .ok_or_else(|| RhiError::Backend(format!("failed creating Metal texture {label}")))
}

/// Computes mean local 3×3 spatial luminance variance over interior pixels (`[0, 1]` luma).
pub fn local_3x3_luma_variance(rgba8: &[u8], width: u32, height: u32) -> f32 {
    let (w, h) = (width as usize, height as usize);
    if w < 3 || h < 3 || rgba8.len() < w * h * 4 {
        return 0.0;
    }
    let luma = |x: usize, y: usize| -> f64 {
        let i = (y * w + x) * 4;
        (0.2126 * f64::from(rgba8[i]) + 0.7152 * f64::from(rgba8[i + 1]) + 0.0722 * f64::from(rgba8[i + 2])) / 255.0
    };
    let (mut sum_sq, mut count) = (0.0_f64, 0_u64);
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = luma(x, y);
            let mean = (luma(x - 1, y - 1) + luma(x, y - 1) + luma(x + 1, y - 1)
                + luma(x - 1, y) + c + luma(x + 1, y)
                + luma(x - 1, y + 1) + luma(x, y + 1) + luma(x + 1, y + 1)) / 9.0;
            let d = c - mean;
            sum_sq += d * d;
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { (sum_sq / count as f64) as f32 }
}

fn query_metalfx_capabilities(device: &ProtocolObject<dyn MTLDevice>) -> (bool, bool) {
    let Some(cls) = AnyClass::get(c"MTLFXTemporalDenoisedScalerDescriptor") else {
        return (false, false);
    };
    let dev_obj: &AnyObject = device.as_ref();
    // SAFETY: Selectors verified against macOS MetalFX SDK `MTLFXTemporalDenoisedScaler.h`.
    unsafe {
        let temporal: bool = msg_send![cls, supportsDevice: dev_obj];
        let has_m4: bool = msg_send![cls, respondsToSelector: sel!(supportsMetal4FX:)];
        let m4: bool = if has_m4 { msg_send![cls, supportsMetal4FX: dev_obj] } else { false };
        (temporal, m4)
    }
}

fn create_temporal_denoised_scaler(device: &ProtocolObject<dyn MTLDevice>, width: u32, height: u32) -> Option<Retained<AnyObject>> {
    let cls = AnyClass::get(c"MTLFXTemporalDenoisedScalerDescriptor")?;
    let dev_obj: &AnyObject = device.as_ref();
    // SAFETY: Class & property selectors verified against macOS MetalFX SDK headers.
    unsafe {
        let supported: bool = msg_send![cls, supportsDevice: dev_obj];
        if !supported { return None; }
        let desc: Retained<AnyObject> = msg_send![cls, new];
        let _: () = msg_send![&*desc, setColorTextureFormat: MTLPixelFormat::RGBA16Float];
        let _: () = msg_send![&*desc, setDepthTextureFormat: MTLPixelFormat::R32Float];
        let _: () = msg_send![&*desc, setMotionTextureFormat: MTLPixelFormat::RG16Float];
        let _: () = msg_send![&*desc, setDiffuseAlbedoTextureFormat: MTLPixelFormat::RGBA16Float];
        let _: () = msg_send![&*desc, setSpecularAlbedoTextureFormat: MTLPixelFormat::RGBA16Float];
        let _: () = msg_send![&*desc, setNormalTextureFormat: MTLPixelFormat::RGBA16Float];
        let _: () = msg_send![&*desc, setRoughnessTextureFormat: MTLPixelFormat::R16Float];
        let _: () = msg_send![&*desc, setSpecularHitDistanceTextureFormat: MTLPixelFormat::R16Float];
        let _: () = msg_send![&*desc, setSpecularHitDistanceTextureEnabled: true];
        let _: () = msg_send![&*desc, setReactiveMaskTextureFormat: MTLPixelFormat::R8Unorm];
        let _: () = msg_send![&*desc, setReactiveMaskTextureEnabled: true];
        let _: () = msg_send![&*desc, setOutputTextureFormat: MTLPixelFormat::RGBA16Float];
        let _: () = msg_send![&*desc, setInputWidth: width as usize];
        let _: () = msg_send![&*desc, setInputHeight: height as usize];
        let _: () = msg_send![&*desc, setOutputWidth: width as usize];
        let _: () = msg_send![&*desc, setOutputHeight: height as usize];
        let _: () = msg_send![&*desc, setAutoExposureEnabled: false];
        msg_send![&*desc, newTemporalDenoisedScalerWithDevice: dev_obj]
    }
}

fn create_spatial_scaler(device: &ProtocolObject<dyn MTLDevice>, width: u32, height: u32) -> Option<Retained<AnyObject>> {
    let cls = AnyClass::get(c"MTLFXSpatialScalerDescriptor")?;
    let dev_obj: &AnyObject = device.as_ref();
    // SAFETY: Class & property selectors verified against macOS MetalFX SDK `MTLFXSpatialScaler.h`.
    unsafe {
        let supported: bool = msg_send![cls, supportsDevice: dev_obj];
        if !supported { return None; }
        let desc: Retained<AnyObject> = msg_send![cls, new];
        let _: () = msg_send![&*desc, setColorTextureFormat: MTLPixelFormat::RGBA16Float];
        let _: () = msg_send![&*desc, setOutputTextureFormat: MTLPixelFormat::RGBA16Float];
        let _: () = msg_send![&*desc, setInputWidth: width as usize];
        let _: () = msg_send![&*desc, setInputHeight: height as usize];
        let _: () = msg_send![&*desc, setOutputWidth: width as usize];
        let _: () = msg_send![&*desc, setOutputHeight: height as usize];
        let _: () = msg_send![&*desc, setColorProcessingMode: 2_isize]; // HDR
        msg_send![&*desc, newSpatialScalerWithDevice: dev_obj]
    }
}

type BuiltBlas = (
    Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
    Retained<ProtocolObject<dyn MTLBuffer>>,
);

fn build_triangle_blas_on_encoder(
    device: &ProtocolObject<dyn MTLDevice>,
    accel_enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
    vertex_buf: &ProtocolObject<dyn MTLBuffer>,
    triangle_count: usize,
) -> Result<BuiltBlas, RhiError> {
    let tri = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    tri.setVertexBuffer(Some(vertex_buf));
    // SAFETY: offset 0 is always aligned and within bounds of `vertex_buf`.
    unsafe { tri.setVertexBufferOffset(0); }
    tri.setVertexFormat(MTLAttributeFormat::Float3);
    tri.setVertexStride(core::mem::size_of::<VertexData>());
    tri.setTriangleCount(triangle_count);
    tri.setOpaque(true);

    let geom_arr = NSArray::from_retained_slice(&[Retained::into_super(tri)]);
    let prim_desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    prim_desc.setGeometryDescriptors(Some(&geom_arr));

    let sizes = device.accelerationStructureSizesWithDescriptor(&prim_desc);
    let blas = device
        .newAccelerationStructureWithSize(sizes.accelerationStructureSize.max(16))
        .ok_or_else(|| RhiError::Backend("newAccelerationStructureWithSize (BLAS) failed".to_owned()))?;
    let scratch = device
        .newBufferWithLength_options(sizes.buildScratchBufferSize.max(16), MTLResourceOptions::StorageModePrivate)
        .ok_or_else(|| RhiError::Backend("failed creating BLAS scratch buffer".to_owned()))?;
    accel_enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&blas, &prim_desc, &scratch, 0);
    Ok((blas, scratch))
}

impl MetalRayTracingBackend {
    /// Opens the Apple Silicon default Metal device, probes hardware ray-tracing and MetalFX
    /// denoiser support, and creates a persistent command queue + linear sampler.
    pub fn new_headless() -> Result<Self, RhiError> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| RhiError::Backend("MTLCreateSystemDefaultDevice returned None".to_owned()))?;
        let device_name = device.name().to_string();
        let supports_raytracing = device.supportsRaytracing();
        let (supports_metalfx_temporal_denoiser, supports_metal4_fx) = query_metalfx_capabilities(&device);
        let queue = device.newCommandQueue()
            .ok_or_else(|| RhiError::Backend("MTLDevice::newCommandQueue returned None".to_owned()))?;

        let sdesc = MTLSamplerDescriptor::new();
        sdesc.setMinFilter(MTLSamplerMinMagFilter::Linear);
        sdesc.setMagFilter(MTLSamplerMinMagFilter::Linear);
        sdesc.setSAddressMode(MTLSamplerAddressMode::Repeat);
        sdesc.setTAddressMode(MTLSamplerAddressMode::Repeat);
        let sampler = device.newSamplerStateWithDescriptor(&sdesc)
            .ok_or_else(|| RhiError::Backend("newSamplerStateWithDescriptor failed".to_owned()))?;

        Ok(Self {
            device, queue, sampler,
            capabilities: MetalRtCapabilities {
                device_name, supports_raytracing, supports_metalfx_temporal_denoiser, supports_metal4_fx,
            },
            pipelines: None, cube_blas: None, blas_cache: BTreeMap::new(),
            asset_tex_cache: None, env_cache: None, fallback_env: EnvHdriMap::fallback_night(),
            targets: None, bank_cache: None, prev_view_proj: None, has_history: false,
        })
    }

    pub fn capabilities(&self) -> &MetalRtCapabilities { &self.capabilities }
    pub fn device_name(&self) -> &str { &self.capabilities.device_name }

    /// Explicitly resets MetalFX temporal accumulation history on the next rendered frame.
    pub fn reset_temporal_history(&mut self) {
        self.has_history = false;
        self.prev_view_proj = None;
    }

    fn ensure_pipelines(&mut self, shader: &CompiledMetalHwRtShader) -> Result<(), RhiError> {
        if self.pipelines.as_ref().is_some_and(|p| p.shader_blake3 == shader.source_blake3) {
            return Ok(());
        }
        let lib = self.device.newLibraryWithSource_options_error(&NSString::from_str(&shader.msl_source), None)
            .map_err(|e| RhiError::Backend(format!("Metal HW RT library compile failed: {e}")))?;
        let rt_fn = lib.newFunctionWithName(&NSString::from_str("cs_hw_raytrace"))
            .ok_or_else(|| RhiError::Backend("MSL library missing cs_hw_raytrace".to_owned()))?;
        let tm_fn = lib.newFunctionWithName(&NSString::from_str("cs_tonemap_to_rgba8"))
            .ok_or_else(|| RhiError::Backend("MSL library missing cs_tonemap_to_rgba8".to_owned()))?;
        let raytrace_pso = self.device.newComputePipelineStateWithFunction_error(&rt_fn)
            .map_err(|e| RhiError::Backend(format!("cs_hw_raytrace PSO failed: {e}")))?;
        let tonemap_pso = self.device.newComputePipelineStateWithFunction_error(&tm_fn)
            .map_err(|e| RhiError::Backend(format!("cs_tonemap_to_rgba8 PSO failed: {e}")))?;
        self.pipelines = Some(CachedRtPipelines { shader_blake3: shader.source_blake3.clone(), raytrace_pso, tonemap_pso });
        Ok(())
    }

    fn ensure_cube_blas(&mut self) -> Result<Retained<ProtocolObject<dyn MTLAccelerationStructure>>, RhiError> {
        if let Some(blas) = &self.cube_blas {
            return Ok(blas.clone());
        }
        let vbuf = new_shared_buffer(&self.device, bytemuck::cast_slice(&unit_cube_vertices()), "cube_blas_verts")?;
        let cmd = self.queue.commandBuffer().ok_or_else(|| RhiError::Backend("commandBuffer returned None".to_owned()))?;
        let enc = cmd.accelerationStructureCommandEncoder()
            .ok_or_else(|| RhiError::Backend("accelerationStructureCommandEncoder returned None".to_owned()))?;
        let (blas, _scratch) = build_triangle_blas_on_encoder(&self.device, &enc, &vbuf, (UNIT_CUBE_VERTEX_COUNT / 3) as usize)?;
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        self.cube_blas = Some(blas.clone());
        Ok(blas)
    }

    fn ensure_targets(&mut self, width: u32, height: u32, enable_denoiser: bool) -> Result<(), RhiError> {
        let same = self.targets.as_ref().is_some_and(|t| {
            t.width == width && t.height == height
                && ((enable_denoiser && t.denoiser_mode != MetalFxDenoiserMode::PassthroughFallback)
                    || (!enable_denoiser && t.denoiser_mode == MetalFxDenoiserMode::PassthroughFallback))
        });
        if same { return Ok(()); }

        let (denoiser_mode, scaler) = if !enable_denoiser {
            (MetalFxDenoiserMode::PassthroughFallback, None)
        } else if let Some(s) = create_temporal_denoised_scaler(&self.device, width, height) {
            (MetalFxDenoiserMode::TemporalDenoisedScaler, Some(s))
        } else if let Some(s) = create_spatial_scaler(&self.device, width, height) {
            (MetalFxDenoiserMode::SpatialScaler, Some(s))
        } else {
            (MetalFxDenoiserMode::PassthroughFallback, None)
        };

        let rw = MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite;
        let (mut cu, mut du, mut mu, mut dfu, mut spu, mut nu, mut ru, mut hu, mut rcu, mut ou) =
            (rw, rw, rw, rw, rw, rw, rw, rw, rw, rw);
        if let Some(s) = scaler.as_ref() {
            // SAFETY: Querying readonly `MTLTextureUsage` getters on a live MetalFX scaler object.
            unsafe {
                cu |= msg_send![&**s, colorTextureUsage];
                ou |= msg_send![&**s, outputTextureUsage];
                if denoiser_mode == MetalFxDenoiserMode::TemporalDenoisedScaler {
                    du |= msg_send![&**s, depthTextureUsage];
                    mu |= msg_send![&**s, motionTextureUsage];
                    dfu |= msg_send![&**s, diffuseAlbedoTextureUsage];
                    spu |= msg_send![&**s, specularAlbedoTextureUsage];
                    nu |= msg_send![&**s, normalTextureUsage];
                    ru |= msg_send![&**s, roughnessTextureUsage];
                    hu |= msg_send![&**s, specularHitDistanceTextureUsage];
                    let has_rm: bool = msg_send![&**s, respondsToSelector: sel!(reactiveMaskTextureUsage)];
                    rcu |= if has_rm { msg_send![&**s, reactiveMaskTextureUsage] } else { msg_send![&**s, reactiveTextureUsage] };
                }
            }
        }

        let (p, sh, d) = (MTLStorageMode::Private, MTLStorageMode::Shared, &self.device);
        self.targets = Some(CachedRtTargets {
            width, height, denoiser_mode, scaler,
            noisy_radiance: new_tex_2d(d, width, height, MTLPixelFormat::RGBA16Float, p, cu, "rt_noisy")?,
            depth: new_tex_2d(d, width, height, MTLPixelFormat::R32Float, p, du, "rt_depth")?,
            motion: new_tex_2d(d, width, height, MTLPixelFormat::RG16Float, p, mu, "rt_motion")?,
            diffuse_albedo: new_tex_2d(d, width, height, MTLPixelFormat::RGBA16Float, p, dfu, "rt_diff")?,
            specular_albedo: new_tex_2d(d, width, height, MTLPixelFormat::RGBA16Float, p, spu, "rt_spec")?,
            normal: new_tex_2d(d, width, height, MTLPixelFormat::RGBA16Float, p, nu, "rt_norm")?,
            roughness: new_tex_2d(d, width, height, MTLPixelFormat::R16Float, p, ru, "rt_rough")?,
            spec_hit_dist: new_tex_2d(d, width, height, MTLPixelFormat::R16Float, p, hu, "rt_hit")?,
            reactive: new_tex_2d(d, width, height, MTLPixelFormat::R8Unorm, p, rcu, "rt_react")?,
            denoised_hdr: new_tex_2d(d, width, height, MTLPixelFormat::RGBA16Float, p, ou, "rt_denoised")?,
            ldr_denoised: new_tex_2d(d, width, height, MTLPixelFormat::RGBA8Unorm, sh, rw, "rt_ldr")?,
            ldr_noisy: new_tex_2d(d, width, height, MTLPixelFormat::RGBA8Unorm, sh, rw, "rt_ldr_noisy")?,
        });
        self.has_history = false;
        self.prev_view_proj = None;
        Ok(())
    }

    /// Renders `snapshot` on Apple Silicon hardware RT cores (`MTLAccelerationStructure` BLAS/TLAS +
    /// Slang `RayQuery`), denoises via real Apple `MTLFXTemporalDenoisedScaler`, and returns RGBA8.
    pub fn render_scene(
        &mut self, shader: &CompiledMetalHwRtShader, snapshot: &SceneRenderSnapshot, config: &MetalRtFrameConfig,
    ) -> Result<MetalRtRenderedFrame, RhiError> {
        if !self.capabilities.supports_raytracing {
            return Err(RhiError::Backend(format!("Metal device '{}' lacks ray tracing", self.capabilities.device_name)));
        }
        let (width, height) = (snapshot.width.max(1), snapshot.height.max(1));
        self.ensure_pipelines(shader)?;
        let cube_blas = self.ensure_cube_blas()?;
        self.ensure_targets(width, height, config.enable_metalfx_denoiser)?;

        // Build vertex buffer combining snapshot.vertices + deduplicated resident_draws slices.
        let mut combined_verts: Vec<VertexData> = if snapshot.vertices.is_empty() {
            vec![VertexData::zeroed()]
        } else {
            snapshot.vertices.clone()
        };
        let mut res_vert_ranges: BTreeMap<[u8; 32], (u32, u32)> = BTreeMap::new();
        for rd in &snapshot.resident_draws {
            let vcount = ((rd.vertices.len() / 3) * 3) as u32;
            if vcount == 0 { continue; }
            res_vert_ranges.entry(rd.mesh_key).or_insert_with(|| {
                let start = combined_verts.len() as u32;
                combined_verts.extend_from_slice(&rd.vertices[..vcount as usize]);
                (start, vcount)
            });
        }
        let vertex_buf = new_shared_buffer(&self.device, bytemuck::cast_slice(&combined_verts), "rt_vertices")?;

        let upload_array = |bank: &PbrMaterialBank, data: &[u8]| -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RhiError> {
            let desc = MTLTextureDescriptor::new();
            desc.setTextureType(MTLTextureType::Type2DArray);
            desc.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            // SAFETY: dimensions and layer count are strictly positive.
            unsafe {
                desc.setWidth(bank.tex_size as usize);
                desc.setHeight(bank.tex_size as usize);
                desc.setArrayLength(bank.layer_count as usize);
            }
            desc.setStorageMode(MTLStorageMode::Shared);
            desc.setUsage(MTLTextureUsage::ShaderRead);
            let tex = self.device.newTextureWithDescriptor(&desc)
                .ok_or_else(|| RhiError::Backend("failed creating Metal RT 2DArray texture".to_owned()))?;
            let sz = bank.tex_size as usize;
            let bpr = sz * 4;
            let bpi = bpr * sz;
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize { width: sz, height: sz, depth: 1 },
            };
            for slice in 0..(bank.layer_count as usize) {
                let slice_bytes = &data[slice * bpi..(slice + 1) * bpi];
                // SAFETY: `slice_bytes` holds `sz * sz * 4` RGBA8 bytes for layer `slice`.
                unsafe {
                    let ptr = NonNull::new(slice_bytes.as_ptr().cast_mut().cast::<c_void>())
                        .ok_or_else(|| RhiError::Backend("null RT texture array slice ptr".to_owned()))?;
                    tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                        region, 0, slice, ptr, bpr, bpi,
                    );
                }
            }
            Ok(tex)
        };
        if self.bank_cache.as_ref().is_none_or(|b| b.blake3 != snapshot.material_bank.content_blake3) {
            let bank = &snapshot.material_bank;
            self.bank_cache = Some(CachedRtBank {
                blake3: bank.content_blake3,
                albedo: upload_array(bank, &bank.albedo_layers_rgba8)?,
                normal: upload_array(bank, &bank.normal_layers_rgba8)?,
                orm: upload_array(bank, &bank.orm_layers_rgba8)?,
            });
        }

        // Upload real equirectangular HDRI mip 0 for Metal 4 RT sky & specular parity.
        let env_ref: &EnvHdriMap = snapshot.env_hdri.as_deref().unwrap_or(&self.fallback_env);
        if self.env_cache.as_ref().is_none_or(|e| e.blake3 != env_ref.blake3) {
            let m0 = &env_ref.mips[0];
            let edesc = MTLTextureDescriptor::new();
            edesc.setTextureType(MTLTextureType::Type2D);
            edesc.setPixelFormat(MTLPixelFormat::RGBA16Float);
            // SAFETY: HDRI mip 0 dimensions are strictly positive.
            unsafe {
                edesc.setWidth(m0.width.max(1) as usize);
                edesc.setHeight(m0.height.max(1) as usize);
            }
            edesc.setStorageMode(MTLStorageMode::Shared);
            edesc.setUsage(MTLTextureUsage::ShaderRead);
            let etex = self.device.newTextureWithDescriptor(&edesc)
                .ok_or_else(|| RhiError::Backend("failed creating Metal RT HDRI texture".to_owned()))?;
            let bpr = (m0.width as usize) * 8;
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize { width: m0.width as usize, height: m0.height as usize, depth: 1 },
            };
            // SAFETY: `m0.rgba16f_bytes` contains `width * height * 8` bytes.
            unsafe {
                let ptr = NonNull::new(m0.rgba16f_bytes.as_ptr().cast_mut().cast::<c_void>())
                    .ok_or_else(|| RhiError::Backend("null HDRI ptr".to_owned()))?;
                etex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, ptr, bpr);
            }
            self.env_cache = Some(CachedRtEnvHdri { blake3: env_ref.blake3, tex: etex });
        }

        // Collect unique per-asset PBR material sets used by `resident_draws`.
        type MatKey = ([u8; 32], [u8; 32], [u8; 32]);
        let mut mat_slice_map: BTreeMap<MatKey, u32> = BTreeMap::new();
        let mut mat_sets: Vec<(
            Option<&EmbeddedTextureRgba8>,
            Option<&EmbeddedTextureRgba8>,
            Option<&EmbeddedTextureRgba8>,
        )> = Vec::new();
        let mut asset_hasher = blake3::Hasher::new();
        for rd in &snapshot.resident_draws {
            let Some(m) = rd.material.as_ref() else { continue; };
            let k: MatKey = (
                m.albedo.as_ref().map_or([0; 32], |t| t.blake3),
                m.normal.as_ref().map_or([0; 32], |t| t.blake3),
                m.orm.as_ref().map_or([0; 32], |t| t.blake3),
            );
            if let Entry::Vacant(e) = mat_slice_map.entry(k) {
                e.insert(mat_sets.len() as u32);
                asset_hasher.update(&k.0);
                asset_hasher.update(&k.1);
                asset_hasher.update(&k.2);
                mat_sets.push((m.albedo.as_deref(), m.normal.as_deref(), m.orm.as_deref()));
            }
        }
        let asset_key = *asset_hasher.finalize().as_bytes();
        if self.asset_tex_cache.as_ref().is_none_or(|c| c.key_blake3 != asset_key) {
            let slices = mat_sets.len().max(1);
            let tex_sz = if mat_sets.is_empty() { 4 } else { ASSET_RT_TEX_SIZE };
            let make_arr = |srgb: bool, pick_fallback: [u8; 4], slot: usize| -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RhiError> {
                let desc = MTLTextureDescriptor::new();
                desc.setTextureType(MTLTextureType::Type2DArray);
                desc.setPixelFormat(if srgb { MTLPixelFormat::RGBA8Unorm_sRGB } else { MTLPixelFormat::RGBA8Unorm });
                // SAFETY: `tex_sz` and `slices` are strictly positive.
                unsafe {
                    desc.setWidth(tex_sz as usize);
                    desc.setHeight(tex_sz as usize);
                    desc.setArrayLength(slices);
                }
                desc.setStorageMode(MTLStorageMode::Shared);
                desc.setUsage(MTLTextureUsage::ShaderRead);
                let tex = self.device.newTextureWithDescriptor(&desc)
                    .ok_or_else(|| RhiError::Backend("failed creating Metal RT asset Texture2DArray".to_owned()))?;
                let bpr = (tex_sz * 4) as usize;
                let bpi = bpr * tex_sz as usize;
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize { width: tex_sz as usize, height: tex_sz as usize, depth: 1 },
                };
                for slice in 0..slices {
                    let chosen = mat_sets.get(slice).and_then(|s| match slot {
                        0 => s.0,
                        1 => s.1,
                        _ => s.2,
                    });
                    let buf: Vec<u8> = match chosen {
                        Some(img) if img.width == tex_sz && img.height == tex_sz => img.rgba8.clone(),
                        Some(img) => {
                            let rgba = image::RgbaImage::from_raw(img.width, img.height, img.rgba8.clone())
                                .ok_or_else(|| RhiError::Validation("invalid embedded image dims".to_owned()))?;
                            image::imageops::resize(&rgba, tex_sz, tex_sz, image::imageops::FilterType::Triangle).into_raw()
                        }
                        None => pick_fallback.repeat((tex_sz * tex_sz) as usize),
                    };
                    // SAFETY: `buf` holds exactly `tex_sz * tex_sz * 4` RGBA8 bytes.
                    unsafe {
                        let ptr = NonNull::new(buf.as_ptr().cast_mut().cast::<c_void>())
                            .ok_or_else(|| RhiError::Backend("null asset tex slice ptr".to_owned()))?;
                        tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                            region, 0, slice, ptr, bpr, bpi,
                        );
                    }
                }
                Ok(tex)
            };
            self.asset_tex_cache = Some(CachedRtAssetArrays {
                key_blake3: asset_key,
                albedo: make_arr(true, [255, 255, 255, 255], 0)?,
                normal: make_arr(false, [128, 128, 255, 255], 1)?,
                orm: make_arr(false, [255, 255, 255, 0], 2)?,
            });
        }

        let bank_tex = self.bank_cache.as_ref().expect("RT material bank cached");
        let asset_tex = self.asset_tex_cache.as_ref().expect("RT asset tex cached");
        let env_tex = &self.env_cache.as_ref().expect("RT env HDRI cached").tex;

        let cmd_buf = self.queue.commandBuffer().ok_or_else(|| RhiError::Backend("commandBuffer returned None".to_owned()))?;
        let mut blas_list: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>> = vec![cube_blas];
        let mut resident_blas_idx: BTreeMap<[u8; 32], u32> = BTreeMap::new();
        let mut missing_res_blas: Vec<([u8; 32], u32, u32)> = Vec::new();
        for (&mesh_key, &(vstart, vcount)) in &res_vert_ranges {
            if let Some(cached) = self.blas_cache.get(&mesh_key) {
                resident_blas_idx.insert(mesh_key, blas_list.len() as u32);
                blas_list.push(cached.blas.clone());
            } else {
                resident_blas_idx.insert(mesh_key, blas_list.len() as u32 + missing_res_blas.len() as u32);
                missing_res_blas.push((mesh_key, vstart, vcount));
            }
        }

        let mut custom_blas_map: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut custom_ranges: Vec<(u32, u32)> = Vec::new();
        let mut keepalive_bufs: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();

        let base_dyn_blas_idx = blas_list.len() as u32 + missing_res_blas.len() as u32;
        for cd in &snapshot.custom_draws {
            let vcount = (cd.vertex_count / 3) * 3;
            let end = cd.vertex_start.saturating_add(vcount) as usize;
            if vcount > 0 && end <= snapshot.vertices.len() {
                let key = (cd.vertex_start, vcount);
                if let Entry::Vacant(e) = custom_blas_map.entry(key) {
                    e.insert(base_dyn_blas_idx + custom_ranges.len() as u32);
                    custom_ranges.push(key);
                }
            }
        }
        if !missing_res_blas.is_empty() || !custom_ranges.is_empty() {
            let blas_enc = cmd_buf.accelerationStructureCommandEncoder()
                .ok_or_else(|| RhiError::Backend("custom BLAS encoder returned None".to_owned()))?;
            for (mesh_key, vstart, vcount) in missing_res_blas {
                let slice = &combined_verts[vstart as usize..(vstart + vcount) as usize];
                let sub_buf = new_shared_buffer(&self.device, bytemuck::cast_slice(slice), "res_blas_vbuf")?;
                let (blas, scratch) = build_triangle_blas_on_encoder(&self.device, &blas_enc, &sub_buf, (vcount / 3) as usize)?;
                blas_list.push(blas.clone());
                self.blas_cache.insert(mesh_key, CachedBlas { _vbuf: sub_buf, blas });
                keepalive_bufs.push(scratch);
            }
            for (vstart, vcount) in custom_ranges {
                let sub_buf = new_shared_buffer(&self.device, bytemuck::cast_slice(&combined_verts[vstart as usize..(vstart + vcount) as usize]), "custom_blas_vbuf")?;
                let (blas, scratch) = build_triangle_blas_on_encoder(&self.device, &blas_enc, &sub_buf, (vcount / 3) as usize)?;
                blas_list.push(blas);
                keepalive_bufs.push(sub_buf);
                keepalive_bufs.push(scratch);
            }
            blas_enc.endEncoding();
        }

        let opaque_opts = MTLAccelerationStructureInstanceOptions::Opaque | MTLAccelerationStructureInstanceOptions::DisableTriangleCulling;
        let alpha_opts = MTLAccelerationStructureInstanceOptions::DisableTriangleCulling;
        let std_mask = u32::from(GeometryVisibilityMask::STANDARD_OPAQUE.0);
        let cap = snapshot.draws.len() + snapshot.custom_draws.len() + snapshot.resident_draws.len() + config.cutaway_roof_boxes.len() + 1;
        let (mut tlas_descs, mut gpu_instances) = (Vec::with_capacity(cap), Vec::with_capacity(cap));

        let mut real_instance_count = 0_u32;
        let mut push_inst = |model: [[f32; 4]; 4], base_color: [f32; 4], mr_mat: [f32; 4], mask: u32, blas_idx: u32, meta: [u32; 4], opts: MTLAccelerationStructureInstanceOptions| {
            tlas_descs.push(MTLAccelerationStructureInstanceDescriptor {
                transformationMatrix: mat4_to_packed_4x3(model), options: opts, mask,
                intersectionFunctionTableOffset: 0, accelerationStructureIndex: blas_idx,
            });
            gpu_instances.push(RtInstanceData { model, base_color, metallic_roughness_mat_id: mr_mat, mesh_meta: meta });
        };
        for d in &snapshot.draws {
            push_inst(d.uniforms.model, d.uniforms.base_color, d.uniforms.metallic_roughness_mat_id, std_mask, 0, [0, UNIT_CUBE_VERTEX_COUNT, std_mask, 0], opaque_opts);
            real_instance_count += 1;
        }
        for cd in &snapshot.custom_draws {
            let vcount = (cd.vertex_count / 3) * 3;
            if let Some(&bidx) = custom_blas_map.get(&(cd.vertex_start, vcount)) {
                let mr = cd.uniforms.metallic_roughness_mat_id;
                let is_tactical_overlay = (mr[3] - 11.0).abs() < 0.5 && mr[2] == 0.0;
                let mask = if is_tactical_overlay {
                    u32::from(GeometryVisibilityMask::PRIMARY_VISIBLE.0)
                } else {
                    std_mask
                };
                push_inst(cd.uniforms.model, cd.uniforms.base_color, mr, mask, bidx, [cd.vertex_start, vcount, mask, 1], opaque_opts);
                real_instance_count += 1;
            }
        }
        for rd in &snapshot.resident_draws {
            let (Some(&(vstart, vcount)), Some(&bidx)) = (res_vert_ranges.get(&rd.mesh_key), resident_blas_idx.get(&rd.mesh_key)) else {
                continue;
            };
            let (flags, opts) = if let Some(m) = rd.material.as_ref() {
                let k: MatKey = (
                    m.albedo.as_ref().map_or([0; 32], |t| t.blake3),
                    m.normal.as_ref().map_or([0; 32], |t| t.blake3),
                    m.orm.as_ref().map_or([0; 32], |t| t.blake3),
                );
                let slice = mat_slice_map.get(&k).copied().unwrap_or(0);
                if m.alpha_cutoff > 0.001 {
                    ((100 + slice) | 0x10000, alpha_opts)
                } else {
                    (100 + slice, opaque_opts)
                }
            } else {
                (1, opaque_opts)
            };
            let mask = if rd.cast_shadows { std_mask } else { u32::from(GeometryVisibilityMask::PRIMARY_VISIBLE.0) };
            push_inst(rd.uniforms.model, rd.uniforms.base_color, rd.uniforms.metallic_roughness_mat_id, mask, bidx, [vstart, vcount, mask, flags], opts);
            real_instance_count += 1;
        }
        for roof in &config.cutaway_roof_boxes {
            let mask = u32::from(roof.visibility_mask.0);
            push_inst(roof.model, roof.base_color, [0.0, 0.85, 0.5, 11.0], mask, 0, [0, UNIT_CUBE_VERTEX_COUNT, mask, 2], opaque_opts);
            real_instance_count += 1;
        }
        if real_instance_count == 0 {
            push_inst(Mat4::IDENTITY.to_cols_array_2d(), [0.0; 4], [0.0, 1.0, 0.0, 0.0], 0, 0, [0, UNIT_CUBE_VERTEX_COUNT, 0, 0], opaque_opts);
        }

        // SAFETY: `MTLAccelerationStructureInstanceDescriptor` is a `#[repr(C)]` plain struct (64B).
        let inst_desc_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(tlas_descs.as_ptr().cast::<u8>(), core::mem::size_of_val(tlas_descs.as_slice()))
        };
        let inst_desc_buf = new_shared_buffer(&self.device, inst_desc_bytes, "tlas_inst_descs")?;
        let gpu_inst_buf = new_shared_buffer(&self.device, bytemuck::cast_slice(&gpu_instances), "rt_instances")?;

        let blas_nsarray = NSArray::from_retained_slice(&blas_list);
        let tlas_desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
        tlas_desc.setInstanceDescriptorBuffer(Some(&inst_desc_buf));
        tlas_desc.setInstanceCount(tlas_descs.len());
        tlas_desc.setInstancedAccelerationStructures(Some(&blas_nsarray));

        let tlas_sizes = self.device.accelerationStructureSizesWithDescriptor(&tlas_desc);
        let tlas = self.device.newAccelerationStructureWithSize(tlas_sizes.accelerationStructureSize.max(16))
            .ok_or_else(|| RhiError::Backend("newAccelerationStructureWithSize (TLAS) failed".to_owned()))?;
        let tlas_scratch = self.device.newBufferWithLength_options(tlas_sizes.buildScratchBufferSize.max(16), MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| RhiError::Backend("failed creating TLAS scratch buffer".to_owned()))?;
        {
            let tlas_enc = cmd_buf.accelerationStructureCommandEncoder()
                .ok_or_else(|| RhiError::Backend("TLAS encoder returned None".to_owned()))?;
            tlas_enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&tlas, &tlas_desc, &tlas_scratch, 0);
            tlas_enc.endEncoding();
        }

        let vp_mat = Mat4::from_cols_array_2d(&snapshot.frame_uniforms.view_proj);
        let should_reset = config.reset_history || !self.has_history;
        let prev_vp = if should_reset { snapshot.frame_uniforms.view_proj } else { self.prev_view_proj.unwrap_or(snapshot.frame_uniforms.view_proj) };
        let masks_packed = u32::from(GeometryVisibilityMask::PRIMARY_VISIBLE.0) | (u32::from(GeometryVisibilityMask::GI_AND_SHADOW_VISIBLE.0) << 8);
        let frame_ubo = RtFrameUniforms {
            view_proj: snapshot.frame_uniforms.view_proj,
            inv_view_proj: vp_mat.inverse().to_cols_array_2d(),
            prev_view_proj: prev_vp,
            camera_pos_rel: [snapshot.frame_uniforms.camera_pos_rel[0], snapshot.frame_uniforms.camera_pos_rel[1], snapshot.frame_uniforms.camera_pos_rel[2], 250.0],
            sun_dir_intensity: snapshot.frame_uniforms.sun_dir_intensity,
            sun_color_ambient: snapshot.frame_uniforms.sun_color,
            rt_params: [config.sun_softness_rad.max(0.0), config.gi_bounce_intensity.max(0.0), 0.0, 0.0],
            frame_dims_masks: [width, height, config.frame_index, masks_packed],
            fog_color_density: snapshot.frame_uniforms.fog_color_density,
            sky_zenith_exposure: snapshot.frame_uniforms.sky_zenith_exposure,
            sky_horizon_wetness: snapshot.frame_uniforms.sky_horizon_wetness,
            light_counts_flags: snapshot.frame_uniforms.light_counts_flags,
            point_lights: snapshot.frame_uniforms.point_lights,
        };
        let frame_buf = new_shared_buffer(&self.device, bytemuck::bytes_of(&frame_ubo), "rt_frame")?;

        let pipes = self.pipelines.as_ref().expect("RT pipelines cached");
        let targets = self.targets.as_ref().expect("RT targets cached");
        let tg = MTLSize { width: 8, height: 8, depth: 1 };
        let grid = MTLSize { width: width as usize, height: height as usize, depth: 1 };

        // Pass 1: Hardware RayQuery Compute Dispatch (`cs_hw_raytrace`)
        {
            let enc = cmd_buf.computeCommandEncoder().ok_or_else(|| RhiError::Backend("computeCommandEncoder (RT) None".to_owned()))?;
            enc.setComputePipelineState(&pipes.raytrace_pso);
            for blas in &blas_list { enc.useResource_usage(ProtocolObject::from_ref(&**blas), MTLResourceUsage::Read); }
            // SAFETY: Exact binding indices verified against `metal_hw_raytrace.metal`; all resources outlive `waitUntilCompleted()`.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&frame_buf), 0, 0);
                enc.setAccelerationStructure_atBufferIndex(Some(&tlas), 1);
                enc.setBuffer_offset_atIndex(Some(&vertex_buf), 0, 2);
                enc.setBuffer_offset_atIndex(Some(&gpu_inst_buf), 0, 3);
                enc.setTexture_atIndex(Some(&bank_tex.albedo), 0);
                enc.setTexture_atIndex(Some(&targets.noisy_radiance), 1);
                enc.setTexture_atIndex(Some(&targets.depth), 2);
                enc.setTexture_atIndex(Some(&targets.motion), 3);
                enc.setTexture_atIndex(Some(&targets.diffuse_albedo), 4);
                enc.setTexture_atIndex(Some(&targets.specular_albedo), 5);
                enc.setTexture_atIndex(Some(&targets.normal), 6);
                enc.setTexture_atIndex(Some(&targets.roughness), 7);
                enc.setTexture_atIndex(Some(&targets.spec_hit_dist), 8);
                enc.setTexture_atIndex(Some(&targets.reactive), 9);
                enc.setTexture_atIndex(Some(&bank_tex.normal), 10);
                enc.setTexture_atIndex(Some(&bank_tex.orm), 11);
                enc.setTexture_atIndex(Some(&asset_tex.albedo), 12);
                enc.setTexture_atIndex(Some(&asset_tex.normal), 13);
                enc.setTexture_atIndex(Some(&asset_tex.orm), 14);
                enc.setTexture_atIndex(Some(env_tex), 15);
                enc.setSamplerState_atIndex(Some(&self.sampler), 0);
            }
            enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
            enc.endEncoding();
        }

        // Pass 2: Real Apple MetalFX Hardware Denoiser (`MTLFXTemporalDenoisedScaler` / `SpatialScaler`)
        let denoiser_mode = targets.denoiser_mode;
        let final_hdr_tex: &ProtocolObject<dyn MTLTexture> = match (denoiser_mode, targets.scaler.as_ref()) {
            (MetalFxDenoiserMode::TemporalDenoisedScaler, Some(scaler)) => {
                let (w2v, v2c) = (SimdFloat4x4::from_cols(snapshot.view_matrix), SimdFloat4x4::from_cols(snapshot.proj_matrix));
                let cmd_obj: &AnyObject = cmd_buf.as_ref();
                // SAFETY: All textures are `StorageMode::Private` matching MetalFX descriptor formats/usages; `SimdFloat4x4` matches arm64 ABI.
                unsafe {
                    let _: () = msg_send![&**scaler, setColorTexture: &*targets.noisy_radiance];
                    let _: () = msg_send![&**scaler, setDepthTexture: &*targets.depth];
                    let _: () = msg_send![&**scaler, setMotionTexture: &*targets.motion];
                    let _: () = msg_send![&**scaler, setDiffuseAlbedoTexture: &*targets.diffuse_albedo];
                    let _: () = msg_send![&**scaler, setSpecularAlbedoTexture: &*targets.specular_albedo];
                    let _: () = msg_send![&**scaler, setNormalTexture: &*targets.normal];
                    let _: () = msg_send![&**scaler, setRoughnessTexture: &*targets.roughness];
                    let _: () = msg_send![&**scaler, setSpecularHitDistanceTexture: &*targets.spec_hit_dist];
                    let _: () = msg_send![&**scaler, setReactiveMaskTexture: &*targets.reactive];
                    let _: () = msg_send![&**scaler, setOutputTexture: &*targets.denoised_hdr];
                    let _: () = msg_send![&**scaler, setMotionVectorScaleX: 1.0_f32];
                    let _: () = msg_send![&**scaler, setMotionVectorScaleY: 1.0_f32];
                    let _: () = msg_send![&**scaler, setJitterOffsetX: 0.0_f32];
                    let _: () = msg_send![&**scaler, setJitterOffsetY: 0.0_f32];
                    let _: () = msg_send![&**scaler, setPreExposure: 1.0_f32];
                    let _: () = msg_send![&**scaler, setDepthReversed: false];
                    let _: () = msg_send![&**scaler, setShouldResetHistory: should_reset];
                    let _: () = msg_send![&**scaler, setWorldToViewMatrix: w2v];
                    let _: () = msg_send![&**scaler, setViewToClipMatrix: v2c];
                    let _: () = msg_send![&**scaler, encodeToCommandBuffer: cmd_obj];
                }
                &targets.denoised_hdr
            }
            (MetalFxDenoiserMode::SpatialScaler, Some(scaler)) => {
                let cmd_obj: &AnyObject = cmd_buf.as_ref();
                // SAFETY: `MTLFXSpatialScaler` properties & formats verified against SDK headers.
                unsafe {
                    let _: () = msg_send![&**scaler, setColorTexture: &*targets.noisy_radiance];
                    let _: () = msg_send![&**scaler, setOutputTexture: &*targets.denoised_hdr];
                    let _: () = msg_send![&**scaler, setInputContentWidth: width as usize];
                    let _: () = msg_send![&**scaler, setInputContentHeight: height as usize];
                    let _: () = msg_send![&**scaler, encodeToCommandBuffer: cmd_obj];
                }
                &targets.denoised_hdr
            }
            _ => &targets.noisy_radiance,
        };

        // Pass 3: ACES Filmic Tonemap -> Shared `RGBA8Unorm` Readback
        {
            let enc = cmd_buf.computeCommandEncoder().ok_or_else(|| RhiError::Backend("computeCommandEncoder (tonemap) None".to_owned()))?;
            enc.setComputePipelineState(&pipes.tonemap_pso);
            // SAFETY: `cs_tonemap_to_rgba8` binds `g_hdr_in` at texture(16) and `g_ldr_out` at texture(17).
            unsafe {
                enc.setTexture_atIndex(Some(final_hdr_tex), 16);
                enc.setTexture_atIndex(Some(&targets.ldr_denoised), 17);
            }
            enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
            if config.capture_noisy_comparison {
                // SAFETY: Second dispatch tonemaps pre-denoiser radiance for honest A/B comparison.
                unsafe {
                    enc.setTexture_atIndex(Some(&targets.noisy_radiance), 16);
                    enc.setTexture_atIndex(Some(&targets.ldr_noisy), 17);
                }
                enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
            }
            enc.endEncoding();
        }

        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        drop(keepalive_bufs);

        let read_rgba8 = |tex: &ProtocolObject<dyn MTLTexture>| -> Result<Vec<u8>, RhiError> {
            let bpr = (width * 4) as usize;
            let mut out = vec![0_u8; bpr * height as usize];
            // SAFETY: `out` matches `width * height * 4` bytes for `RGBA8Unorm` texture `tex`.
            unsafe {
                let ptr = NonNull::new(out.as_mut_ptr().cast::<c_void>()).ok_or_else(|| RhiError::Backend("null readback ptr".to_owned()))?;
                tex.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    ptr, bpr,
                    MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: width as usize, height: height as usize, depth: 1 } },
                    0,
                );
            }
            Ok(out)
        };

        let denoised_rgba8 = read_rgba8(&targets.ldr_denoised)?;
        let denoised_luma_variance = local_3x3_luma_variance(&denoised_rgba8, width, height);
        let frame = RenderedFrame::from_rgba8(RhiBackendTrack::MacOsMetal, width, height, denoised_rgba8, snapshot.render_graph.graph_blake3);
        let (noisy_frame, noisy_luma_variance) = if config.capture_noisy_comparison {
            let noisy_rgba8 = read_rgba8(&targets.ldr_noisy)?;
            let var = local_3x3_luma_variance(&noisy_rgba8, width, height);
            (Some(RenderedFrame::from_rgba8(RhiBackendTrack::MacOsMetal, width, height, noisy_rgba8, snapshot.render_graph.graph_blake3)), var)
        } else {
            (None, denoised_luma_variance)
        };

        self.prev_view_proj = Some(snapshot.frame_uniforms.view_proj);
        self.has_history = true;
        Ok(MetalRtRenderedFrame {
            frame, noisy_frame, denoiser_mode, tlas_instance_count: real_instance_count,
            blas_count: blas_list.len() as u32, noisy_luma_variance, denoised_luma_variance,
        })
    }
}
