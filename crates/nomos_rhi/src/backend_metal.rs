//! Native macOS `objc2-metal` backend (Metal 4 / Metal 3 Global-Barrier track).
//!
//! All FFI `unsafe` blocks are strictly isolated inside this module with documented `// SAFETY:`
//! invariants.

#![allow(unsafe_code)]

use core::ffi::c_void;
use core::ptr::NonNull;
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLCompareFunction, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLCullMode,
    MTLDepthStencilDescriptor,
    MTLDevice, MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRegion,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerMipFilter, MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureType, MTLTextureUsage, MTLWinding,
};

use crate::material_bank::{PbrMaterialBankMipChain, PbrMaterialBankMipLevel};
use crate::scene_renderer::{
    DrawUniforms, RenderedFrame, SceneRenderSnapshot, CLEAR_COLOR_RGBA, UNIT_CUBE_VERTEX_COUNT,
};
use crate::shader::CompiledShaderPair;
use crate::{RhiBackendTrack, RhiError};

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

struct CachedMetalPipeline {
    shader_blake3: String,
    pipeline: Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
    depth_state: Retained<ProtocolObject<dyn objc2_metal::MTLDepthStencilState>>,
    sampler: Retained<ProtocolObject<dyn objc2_metal::MTLSamplerState>>,
}

struct CachedMetalMaterialBank {
    blake3: [u8; 32],
    albedo: Retained<ProtocolObject<dyn MTLTexture>>,
    normal: Retained<ProtocolObject<dyn MTLTexture>>,
    orm: Retained<ProtocolObject<dyn MTLTexture>>,
}

/// Persistent headless native macOS Metal backend.
pub struct MetalBackend {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    device_name: String,
    pipeline_cache: Mutex<Option<CachedMetalPipeline>>,
    bank_cache: Mutex<Option<CachedMetalMaterialBank>>,
}

impl std::fmt::Debug for MetalBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBackend")
            .field("device", &self.device_name)
            .finish()
    }
}

impl MetalBackend {
    /// Opens the system default Metal device and persistent command queue.
    pub fn new_headless() -> Result<Self, RhiError> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| RhiError::Backend("MTLCreateSystemDefaultDevice returned None".to_owned()))?;
        let device_name = device.name().to_string();
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| RhiError::Backend("MTLDevice::newCommandQueue returned None".to_owned()))?;
        Ok(Self {
            device,
            queue,
            device_name,
            pipeline_cache: Mutex::new(None),
            bank_cache: Mutex::new(None),
        })
    }

    /// Hardware adapter name reported by Metal.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Compiles a Slang-emitted MSL compute shader (`cs_restir_gi`) into a live Metal compute PSO
    /// on the active Apple Silicon device, verifying hardware MSL legality end-to-end.
    pub fn verify_compute_shader_msl(
        &self,
        msl_source: &str,
        entry_point: &str,
    ) -> Result<usize, RhiError> {
        let source = NSString::from_str(msl_source);
        let library = self
            .device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|e| RhiError::Backend(format!("Metal compute shader compile failed: {e}")))?;
        let fn_name = NSString::from_str(entry_point);
        let func = library.newFunctionWithName(&fn_name).ok_or_else(|| {
            RhiError::Backend(format!("Metal compute library missing '{entry_point}'"))
        })?;
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| RhiError::Backend(format!("Metal compute PSO build failed: {e}")))?;
        Ok(pso.maxTotalThreadsPerThreadgroup())
    }

    /// Compiles (or reuses cached) `shaders.msl_source` pipeline and renders `snapshot`.
    pub fn render_scene(
        &self,
        shaders: &CompiledShaderPair,
        snapshot: &SceneRenderSnapshot,
    ) -> Result<RenderedFrame, RhiError> {
        let mut cache_guard = self
            .pipeline_cache
            .lock()
            .map_err(|_| RhiError::Backend("Metal pipeline cache mutex poisoned".to_owned()))?;
        let needs_rebuild = cache_guard
            .as_ref()
            .is_none_or(|c| c.shader_blake3 != shaders.source_blake3);

        if needs_rebuild {
            let source = NSString::from_str(&shaders.msl_source);
            let library = self
                .device
                .newLibraryWithSource_options_error(&source, None)
                .map_err(|e| RhiError::Backend(format!("Metal shader compile failed: {e}")))?;

            let vs_name = NSString::from_str("vs_main");
            let fs_name = NSString::from_str("fs_main");
            let vs_fn = library
                .newFunctionWithName(&vs_name)
                .ok_or_else(|| RhiError::Backend("Metal library missing vs_main".to_owned()))?;
            let fs_fn = library
                .newFunctionWithName(&fs_name)
                .ok_or_else(|| RhiError::Backend("Metal library missing fs_main".to_owned()))?;

            // Build render pipeline matching RGBA8Unorm + Depth32Float.
            let pso_desc = MTLRenderPipelineDescriptor::new();
            pso_desc.setVertexFunction(Some(&vs_fn));
            pso_desc.setFragmentFunction(Some(&fs_fn));
            // SAFETY: index 0 is always present on MTLRenderPipelineDescriptor.
            let color_att = unsafe { pso_desc.colorAttachments().objectAtIndexedSubscript(0) };
            color_att.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            pso_desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
            let pipeline = self
                .device
                .newRenderPipelineStateWithDescriptor_error(&pso_desc)
                .map_err(|e| RhiError::Backend(format!("Metal PSO build failed: {e}")))?;

            let depth_desc = MTLDepthStencilDescriptor::new();
            depth_desc.setDepthCompareFunction(MTLCompareFunction::Less);
            depth_desc.setDepthWriteEnabled(true);
            let depth_state = self
                .device
                .newDepthStencilStateWithDescriptor(&depth_desc)
                .ok_or_else(|| {
                    RhiError::Backend("newDepthStencilStateWithDescriptor failed".to_owned())
                })?;

            let sampler_desc = MTLSamplerDescriptor::new();
            sampler_desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
            sampler_desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
            sampler_desc.setMipFilter(MTLSamplerMipFilter::Linear);
            sampler_desc.setMaxAnisotropy(16);
            sampler_desc.setSAddressMode(MTLSamplerAddressMode::Repeat);
            sampler_desc.setTAddressMode(MTLSamplerAddressMode::Repeat);
            let sampler = self
                .device
                .newSamplerStateWithDescriptor(&sampler_desc)
                .ok_or_else(|| {
                    RhiError::Backend("newSamplerStateWithDescriptor failed".to_owned())
                })?;

            *cache_guard = Some(CachedMetalPipeline {
                shader_blake3: shaders.source_blake3.clone(),
                pipeline,
                depth_state,
                sampler,
            });
        }
        let cached = cache_guard.as_ref().expect("Metal pipeline cached");
        let pipeline = &cached.pipeline;
        let depth_state = &cached.depth_state;
        let sampler = &cached.sampler;

        // Upload vertex buffer ([[buffer(2)]]) and frame uniform buffer ([[buffer(0)]]).
        let vertex_bytes = bytemuck::cast_slice::<_, u8>(&snapshot.vertices);
        // SAFETY: vertex_bytes is a valid, non-empty slice copied immediately by Metal.
        let vertex_buf = unsafe {
            let ptr = NonNull::new(vertex_bytes.as_ptr().cast_mut().cast::<c_void>())
                .ok_or_else(|| RhiError::Backend("null vertex slice ptr".to_owned()))?;
            self.device.newBufferWithBytes_length_options(
                ptr,
                vertex_bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| RhiError::Backend("failed creating Metal vertex buffer".to_owned()))?;

        let frame_bytes = bytemuck::bytes_of(&snapshot.frame_uniforms);
        // SAFETY: frame_bytes is a valid live slice copied immediately by Metal.
        let frame_buf = unsafe {
            let ptr = NonNull::new(frame_bytes.as_ptr().cast_mut().cast::<c_void>())
                .ok_or_else(|| RhiError::Backend("null frame slice ptr".to_owned()))?;
            self.device.newBufferWithBytes_length_options(
                ptr,
                frame_bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| RhiError::Backend("failed creating Metal frame buffer".to_owned()))?;

        // Upload/cache 16-layer OpenPBR Texture2DArray bank with full Toksvig mipmaps (`[[texture(0..2)]]`).
        let upload_array = |mips: &PbrMaterialBankMipChain,
                            pick: fn(&PbrMaterialBankMipLevel) -> &[u8]|
         -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RhiError> {
            let base_sz = mips.levels[0].size as usize;
            let desc = MTLTextureDescriptor::new();
            desc.setTextureType(MTLTextureType::Type2DArray);
            desc.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            // SAFETY: dimensions, mip count, and layer count are strictly positive.
            unsafe {
                desc.setWidth(base_sz);
                desc.setHeight(base_sz);
                desc.setMipmapLevelCount(mips.levels.len());
                desc.setArrayLength(mips.layer_count as usize);
            }
            desc.setStorageMode(MTLStorageMode::Shared);
            desc.setUsage(MTLTextureUsage::ShaderRead);
            let tex = self
                .device
                .newTextureWithDescriptor(&desc)
                .ok_or_else(|| RhiError::Backend("failed creating Metal 2DArray texture".to_owned()))?;
            for (mip_idx, lvl) in mips.levels.iter().enumerate() {
                let sz = lvl.size as usize;
                let bpr = sz * 4;
                let bpi = bpr * sz;
                let data = pick(lvl);
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize { width: sz, height: sz, depth: 1 },
                };
                for slice in 0..(mips.layer_count as usize) {
                    let slice_bytes = &data[slice * bpi..(slice + 1) * bpi];
                    // SAFETY: `slice_bytes` holds exactly `sz * sz * 4` RGBA8 bytes for `(mip_idx, slice)`.
                    unsafe {
                        let ptr = NonNull::new(slice_bytes.as_ptr().cast_mut().cast::<c_void>())
                            .ok_or_else(|| RhiError::Backend("null texture array slice ptr".to_owned()))?;
                        tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                            region, mip_idx, slice, ptr, bpr, bpi,
                        );
                    }
                }
            }
            Ok(tex)
        };

        let mut bank_guard = self
            .bank_cache
            .lock()
            .map_err(|_| RhiError::Backend("Metal material bank mutex poisoned".to_owned()))?;
        if bank_guard
            .as_ref()
            .is_none_or(|b| b.blake3 != snapshot.material_bank.content_blake3)
        {
            let mips = snapshot.material_bank.build_mip_chains();
            *bank_guard = Some(CachedMetalMaterialBank {
                blake3: snapshot.material_bank.content_blake3,
                albedo: upload_array(&mips, |l| &l.albedo_rgba8)?,
                normal: upload_array(&mips, |l| &l.normal_rgba8)?,
                orm: upload_array(&mips, |l| &l.orm_rgba8)?,
            });
        }
        let bank_cached = bank_guard.as_ref().expect("Metal material bank cached");
        let albedo_tex = &bank_cached.albedo;
        let normal_tex = &bank_cached.normal;
        let orm_tex = &bank_cached.orm;

        // Create color & depth attachments.
        let color_desc = MTLTextureDescriptor::new();
        color_desc.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        // SAFETY: snapshot dimensions are positive.
        unsafe {
            color_desc.setWidth(snapshot.width as usize);
            color_desc.setHeight(snapshot.height as usize);
        }
        color_desc.setStorageMode(MTLStorageMode::Shared);
        color_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        let color_tex = self
            .device
            .newTextureWithDescriptor(&color_desc)
            .ok_or_else(|| RhiError::Backend("failed creating Metal color RT".to_owned()))?;

        let depth_desc_tex = MTLTextureDescriptor::new();
        depth_desc_tex.setPixelFormat(MTLPixelFormat::Depth32Float);
        // SAFETY: snapshot dimensions are positive.
        unsafe {
            depth_desc_tex.setWidth(snapshot.width as usize);
            depth_desc_tex.setHeight(snapshot.height as usize);
        }
        depth_desc_tex.setStorageMode(MTLStorageMode::Private);
        depth_desc_tex.setUsage(MTLTextureUsage::RenderTarget);
        let depth_tex = self
            .device
            .newTextureWithDescriptor(&depth_desc_tex)
            .ok_or_else(|| RhiError::Backend("failed creating Metal depth RT".to_owned()))?;

        // Encode render pass matching compiled RenderGraph v0.1.
        let pass_desc = MTLRenderPassDescriptor::new();
        // SAFETY: color attachment 0 is always present.
        let rp_color = unsafe { pass_desc.colorAttachments().objectAtIndexedSubscript(0) };
        rp_color.setTexture(Some(&color_tex));
        rp_color.setLoadAction(MTLLoadAction::Clear);
        rp_color.setStoreAction(MTLStoreAction::Store);
        rp_color.setClearColor(MTLClearColor {
            red: CLEAR_COLOR_RGBA[0],
            green: CLEAR_COLOR_RGBA[1],
            blue: CLEAR_COLOR_RGBA[2],
            alpha: CLEAR_COLOR_RGBA[3],
        });

        let rp_depth = pass_desc.depthAttachment();
        rp_depth.setTexture(Some(&depth_tex));
        rp_depth.setLoadAction(MTLLoadAction::Clear);
        rp_depth.setStoreAction(MTLStoreAction::DontCare);
        rp_depth.setClearDepth(1.0);

        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| RhiError::Backend("commandBuffer returned None".to_owned()))?;
        let encoder = cmd_buf
            .renderCommandEncoderWithDescriptor(&pass_desc)
            .ok_or_else(|| RhiError::Backend("renderCommandEncoder returned None".to_owned()))?;

        encoder.setRenderPipelineState(pipeline);
        encoder.setDepthStencilState(Some(depth_state));
        encoder.setFrontFacingWinding(MTLWinding::CounterClockwise);
        encoder.setCullMode(MTLCullMode::Back);

        // Exact buffer/texture/sampler indices emitted by `slangc -target metal`:
        // buffer(0) = g_frame (688B), buffer(1) = g_draw (96B), buffer(2) = g_vertices,
        // texture(0) = g_albedo_array, texture(1) = g_normal_array, texture(2) = g_orm_array,
        // sampler(0) = g_linear_sampler.
        // SAFETY: all bound resources live until waitUntilCompleted() returns below.
        unsafe {
            encoder.setVertexBuffer_offset_atIndex(Some(&frame_buf), 0, 0);
            encoder.setFragmentBuffer_offset_atIndex(Some(&frame_buf), 0, 0);
            encoder.setVertexBuffer_offset_atIndex(Some(&vertex_buf), 0, 2);
            encoder.setFragmentBuffer_offset_atIndex(Some(&vertex_buf), 0, 2);
            encoder.setVertexTexture_atIndex(Some(albedo_tex), 0);
            encoder.setFragmentTexture_atIndex(Some(albedo_tex), 0);
            encoder.setVertexTexture_atIndex(Some(normal_tex), 1);
            encoder.setFragmentTexture_atIndex(Some(normal_tex), 1);
            encoder.setVertexTexture_atIndex(Some(orm_tex), 2);
            encoder.setFragmentTexture_atIndex(Some(orm_tex), 2);
            encoder.setVertexSamplerState_atIndex(Some(sampler), 0);
            encoder.setFragmentSamplerState_atIndex(Some(sampler), 0);
        }

        let cube_vertex_count = (UNIT_CUBE_VERTEX_COUNT as usize).min(snapshot.vertices.len());
        for draw in &snapshot.draws {
            let draw_bytes = bytemuck::bytes_of(&draw.uniforms);
            // SAFETY: setVertexBytes/setFragmentBytes copies draw_bytes inline (96B << 4KB limit).
            unsafe {
                let ptr = NonNull::new(draw_bytes.as_ptr().cast_mut().cast::<c_void>())
                    .ok_or_else(|| RhiError::Backend("null draw uniforms ptr".to_owned()))?;
                encoder.setVertexBytes_length_atIndex(
                    ptr,
                    core::mem::size_of::<DrawUniforms>(),
                    1,
                );
                encoder.setFragmentBytes_length_atIndex(
                    ptr,
                    core::mem::size_of::<DrawUniforms>(),
                    1,
                );
                encoder.drawPrimitives_vertexStart_vertexCount(
                    MTLPrimitiveType::Triangle,
                    0,
                    cube_vertex_count,
                );
            }
        }
        for draw in &snapshot.custom_draws {
            if draw.vertex_count == 0 {
                continue;
            }
            let draw_bytes = bytemuck::bytes_of(&draw.uniforms);
            // SAFETY: setVertexBytes/setFragmentBytes copies draw_bytes inline (96B << 4KB limit).
            unsafe {
                let ptr = NonNull::new(draw_bytes.as_ptr().cast_mut().cast::<c_void>())
                    .ok_or_else(|| RhiError::Backend("null custom draw uniforms ptr".to_owned()))?;
                encoder.setVertexBytes_length_atIndex(ptr, core::mem::size_of::<DrawUniforms>(), 1);
                encoder.setFragmentBytes_length_atIndex(ptr, core::mem::size_of::<DrawUniforms>(), 1);
                encoder.drawPrimitives_vertexStart_vertexCount(
                    MTLPrimitiveType::Triangle,
                    draw.vertex_start as usize,
                    draw.vertex_count as usize,
                );
            }
        }

        // Honor Global-Barrier scope emitted by compiled RenderGraph v0.1.
        if snapshot
            .render_graph
            .barriers_before_pass
            .iter()
            .skip(1)
            .any(|b| b.is_active())
        {
            encoder.memoryBarrierWithScope_afterStages_beforeStages(
                MTLBarrierScope::RenderTargets,
                objc2_metal::MTLRenderStages::Fragment,
                objc2_metal::MTLRenderStages::Fragment,
            );
        }

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let bytes_per_row = (snapshot.width * 4) as usize;
        let mut rgba8 = vec![0_u8; bytes_per_row * (snapshot.height as usize)];
        let full_region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: snapshot.width as usize,
                height: snapshot.height as usize,
                depth: 1,
            },
        };
        // SAFETY: rgba8 buffer matches full_region dimensions (width * height * 4 bytes).
        unsafe {
            let ptr = NonNull::new(rgba8.as_mut_ptr().cast::<c_void>())
                .ok_or_else(|| RhiError::Backend("null readback ptr".to_owned()))?;
            color_tex.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                ptr,
                bytes_per_row,
                full_region,
                0,
            );
        }

        Ok(RenderedFrame::from_rgba8(
            RhiBackendTrack::MacOsMetal,
            snapshot.width,
            snapshot.height,
            rgba8,
            snapshot.render_graph.graph_blake3,
        ))
    }
}
