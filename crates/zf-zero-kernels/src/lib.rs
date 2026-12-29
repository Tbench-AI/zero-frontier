//! `zf-zero-kernels`: Z3-Verified Tbench Zero GPU & SIMD Compute Pipeline for Zero-Frontier.
//!
//! Every kernel in this crate is authored in Tbench Zero (`.zero` under `../../kernels/`),
//! formally verified ahead-of-time with Z3 (`5.5.0`) across all 6 hardware targets:
//! - `vulkan:spirv` (Vulkan GLSL 4.50 -> SPIR-V 1.3)
//! - `metal:apple` (Apple Silicon Metal 3.1)
//! - `cuda:sm90` / `cuda:sm100` (NVIDIA Hopper / Blackwell)
//! - `hip:gfx942` (AMD ROCm CDNA/RDNA)
//! - `cpu:c11` (Portable strict-FP C11 linked statically via `libzf_zero_kernels.a`)

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fmt;
use std::ops::{Deref, DerefMut};

use zf_core::HostGpuBackend;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroStatus {
    Ok = 0,
    NullPointer = 1,
    MisalignedPointer = 2,
    NonFiniteScalar = 3,
    ContractViolation = 4,
    DeviceLaunchError = 5,
    AliasingOverlap = 6,
    ShapeMismatch = 7,
}

impl fmt::Display for ZeroStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ZeroStatus {}

impl ZeroStatus {
    pub fn from_rc(rc: i32) -> Result<(), Self> {
        match rc {
            0 => Ok(()),
            1 => Err(Self::NullPointer),
            2 => Err(Self::MisalignedPointer),
            3 => Err(Self::NonFiniteScalar),
            4 => Err(Self::ContractViolation),
            5 => Err(Self::DeviceLaunchError),
            6 => Err(Self::AliasingOverlap),
            _ => Err(Self::ContractViolation),
        }
    }
}

/// 16-byte aligned buffer satisfying Tbench Zero's SIMD / GPU vector pointer alignment invariant.
pub struct AlignedBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
    layout: Layout,
}

unsafe impl<T: Copy + Send> Send for AlignedBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedBuffer<T> {}

impl<T: Copy> AlignedBuffer<T> {
    pub fn zeroed(len: usize) -> Self {
        let cap = len.max(1);
        let bytes = cap * std::mem::size_of::<T>();
        let align = 16.max(std::mem::align_of::<T>());
        let layout = Layout::from_size_align(bytes, align).expect("invalid aligned layout");
        let ptr = unsafe { alloc_zeroed(layout) as *mut T };
        assert!(!ptr.is_null(), "aligned allocation failed");
        Self { ptr, len, layout }
    }

    pub fn from_slice(src: &[T]) -> Self {
        let mut buf = Self::zeroed(src.len());
        buf.copy_from_slice(src);
        buf
    }
}

impl<T: Copy> Deref for AlignedBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: Copy> DerefMut for AlignedBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T: Copy> Drop for AlignedBuffer<T> {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr as *mut u8, self.layout) };
    }
}

extern "C" {
    fn zero_untile_sw4kb_cpu(
        th: u64,
        tw: u64,
        h: u64,
        w: u64,
        tiled: *const f32,
        linear: *mut f32,
    ) -> i32;

    fn zero_hdr_tonemap_pq_cpu(
        n: u64,
        exposure: f32,
        hdr_in: *const f32,
        display_out: *mut f32,
    ) -> i32;

    fn zero_cas_sharpen_cpu(
        h: u64,
        w: u64,
        sharpness: f32,
        img: *const f32,
        out: *mut f32,
    ) -> i32;

    fn zero_frame_warp_cpu(
        h: u64,
        w: u64,
        dt: f32,
        prev_frame: *const f32,
        mv_x: *const f32,
        mv_y: *const f32,
        warped: *mut f32,
    ) -> i32;

    fn zero_taa_resolve_cpu(
        h: u64,
        w: u64,
        alpha: f32,
        curr_frame: *const f32,
        history_frame: *const f32,
        mv_x: *const f32,
        mv_y: *const f32,
        resolved: *mut f32,
    ) -> i32;

    fn zero_audio_spatial_mix_cpu(
        frames: u64,
        master_gain: f32,
        surround_gain: f32,
        bed: *const f32,
        stereo_out: *mut f32,
    ) -> i32;
}

/// Deswizzles an `8x8` Morton-tiled console surface (`[TH, TW, 64]`) into linear row-major `[H, W]`.
pub fn untile_sw4kb(
    height: usize,
    width: usize,
    tiled: &[f32],
    linear_out: &mut [f32],
) -> Result<(), ZeroStatus> {
    if height == 0 || width == 0 || (height & 7) != 0 || (width & 7) != 0 {
        return Err(ZeroStatus::ContractViolation);
    }
    let th = height / 8;
    let tw = width / 8;
    let total = height * width;
    if tiled.len() != th * tw * 64 || linear_out.len() != total {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe {
        zero_untile_sw4kb_cpu(
            th as u64,
            tw as u64,
            height as u64,
            width as u64,
            tiled.as_ptr(),
            linear_out.as_mut_ptr(),
        )
    };
    ZeroStatus::from_rc(rc)
}

/// Helper to Morton-encode a linear `[H, W]` surface into `[TH, TW, 64]` console `8x8` tiles (used for game surface upload / round-trip tests).
pub fn encode_morton_sw4kb(height: usize, width: usize, linear: &[f32]) -> AlignedBuffer<f32> {
    assert!(height > 0 && width > 0 && (height & 7) == 0 && (width & 7) == 0);
    assert_eq!(linear.len(), height * width);
    let tw = width / 8;
    let mut tiled = AlignedBuffer::<f32>::zeroed(height * width);
    for y in 0..height {
        for x in 0..width {
            let tx = x / 8;
            let ty = y / 8;
            let lx = x % 8;
            let ly = y % 8;
            let m = (lx & 1)
                | ((ly & 1) << 1)
                | (((lx >> 1) & 1) << 2)
                | (((ly >> 1) & 1) << 3)
                | (((lx >> 2) & 1) << 4)
                | (((ly >> 2) & 1) << 5);
            tiled[(ty * tw + tx) * 64 + m] = linear[y * width + x];
        }
    }
    tiled
}

/// Applies Z3-verified ACES filmic + perceptual gamma HDR->display tonemapping.
pub fn hdr_tonemap_pq(
    exposure: f32,
    hdr_in: &[f32],
    display_out: &mut [f32],
) -> Result<(), ZeroStatus> {
    if hdr_in.len() != display_out.len() {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe {
        zero_hdr_tonemap_pq_cpu(
            hdr_in.len() as u64,
            exposure,
            hdr_in.as_ptr(),
            display_out.as_mut_ptr(),
        )
    };
    ZeroStatus::from_rc(rc)
}

/// Applies Z3-verified 5-tap Contrast-Adaptive Spatial Sharpening (`cas_sharpen`).
pub fn cas_sharpen(
    height: usize,
    width: usize,
    sharpness: f32,
    img: &[f32],
    out: &mut [f32],
) -> Result<(), ZeroStatus> {
    let total = height * width;
    if img.len() != total || out.len() != total {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe {
        zero_cas_sharpen_cpu(
            height as u64,
            width as u64,
            sharpness,
            img.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    ZeroStatus::from_rc(rc)
}

/// Applies Z3-verified sub-pixel Motion-Vector Asynchronous Frame Warp with anti-ghosting clamp.
pub fn frame_warp(
    height: usize,
    width: usize,
    dt: f32,
    prev_frame: &[f32],
    mv_x: &[f32],
    mv_y: &[f32],
    warped_out: &mut [f32],
) -> Result<(), ZeroStatus> {
    let total = height * width;
    if prev_frame.len() != total
        || mv_x.len() != total
        || mv_y.len() != total
        || warped_out.len() != total
    {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe {
        zero_frame_warp_cpu(
            height as u64,
            width as u64,
            dt,
            prev_frame.as_ptr(),
            mv_x.as_ptr(),
            mv_y.as_ptr(),
            warped_out.as_mut_ptr(),
        )
    };
    ZeroStatus::from_rc(rc)
}

/// Applies Z3-verified 9-tap neighborhood variance-clamped Temporal Anti-Aliasing (`taa_resolve`).
#[allow(clippy::too_many_arguments)]
pub fn taa_resolve(
    height: usize,
    width: usize,
    alpha: f32,
    curr_frame: &[f32],
    history_frame: &[f32],
    mv_x: &[f32],
    mv_y: &[f32],
    resolved_out: &mut [f32],
) -> Result<(), ZeroStatus> {
    let total = height * width;
    if curr_frame.len() != total
        || history_frame.len() != total
        || mv_x.len() != total
        || mv_y.len() != total
        || resolved_out.len() != total
    {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe {
        zero_taa_resolve_cpu(
            height as u64,
            width as u64,
            alpha,
            curr_frame.as_ptr(),
            history_frame.as_ptr(),
            mv_x.as_ptr(),
            mv_y.as_ptr(),
            resolved_out.as_mut_ptr(),
        )
    };
    ZeroStatus::from_rc(rc)
}

/// Downmixes 4-channel console spatial audio (`[FRAMES, 4]`) into stereo PCM (`[FRAMES, 2]`)
/// with a Z3-verified overflow-free soft-clipper.
pub fn audio_spatial_mix(
    frames: usize,
    master_gain: f32,
    surround_gain: f32,
    bed_4ch: &[f32],
    stereo_out: &mut [f32],
) -> Result<(), ZeroStatus> {
    if bed_4ch.len() != frames * 4 || stereo_out.len() != frames * 2 {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe {
        zero_audio_spatial_mix_cpu(
            frames as u64,
            master_gain,
            surround_gain,
            bed_4ch.as_ptr(),
            stereo_out.as_mut_ptr(),
        )
    };
    ZeroStatus::from_rc(rc)
}

/// Multi-vendor verified shader & ABI bundle generated by `zero build --target all`.
#[derive(Debug, Clone, Copy)]
pub struct VerifiedKernelBundle {
    pub name: &'static str,
    pub summary: &'static str,
    pub abi_json: &'static str,
    pub vulkan_glsl450: &'static str,
    pub metal_msl31: &'static str,
    pub cuda_sm90: &'static str,
    pub rocm_hip_gfx942: &'static str,
}

impl VerifiedKernelBundle {
    pub fn shader_source_for(&self, backend: HostGpuBackend) -> &'static str {
        match backend {
            HostGpuBackend::VulkanSpirv => self.vulkan_glsl450,
            HostGpuBackend::MetalApple => self.metal_msl31,
            HostGpuBackend::CudaSm90 => self.cuda_sm90,
            HostGpuBackend::RocmHipGfx942 => self.rocm_hip_gfx942,
            HostGpuBackend::VerifiedCpuC11 => self.abi_json,
        }
    }
}

pub const VERIFIED_KERNEL_CATALOG: &[VerifiedKernelBundle] = &[
    VerifiedKernelBundle {
        name: "untile_sw4kb",
        summary: "Console 8x8 Morton micro-tile surface deswizzler -> linear desktop pitch",
        abi_json: include_str!("../generated/untile_sw4kb.abi.json"),
        vulkan_glsl450: include_str!("../generated/untile_sw4kb.comp"),
        metal_msl31: include_str!("../generated/untile_sw4kb.metal"),
        cuda_sm90: include_str!("../generated/untile_sw4kb.sm90.cu"),
        rocm_hip_gfx942: include_str!("../generated/untile_sw4kb.gfx942.hip"),
    },
    VerifiedKernelBundle {
        name: "frame_warp",
        summary: "Sub-pixel motion-vector asynchronous frame warp with neighborhood anti-ghosting clamp",
        abi_json: include_str!("../generated/frame_warp.abi.json"),
        vulkan_glsl450: include_str!("../generated/frame_warp.comp"),
        metal_msl31: include_str!("../generated/frame_warp.metal"),
        cuda_sm90: include_str!("../generated/frame_warp.sm90.cu"),
        rocm_hip_gfx942: include_str!("../generated/frame_warp.gfx942.hip"),
    },
    VerifiedKernelBundle {
        name: "hdr_tonemap_pq",
        summary: "ACES filmic HDR10 -> display perceptual curve (proved zero div-by-zero & NaN-free)",
        abi_json: include_str!("../generated/hdr_tonemap_pq.abi.json"),
        vulkan_glsl450: include_str!("../generated/hdr_tonemap_pq.comp"),
        metal_msl31: include_str!("../generated/hdr_tonemap_pq.metal"),
        cuda_sm90: include_str!("../generated/hdr_tonemap_pq.sm90.cu"),
        rocm_hip_gfx942: include_str!("../generated/hdr_tonemap_pq.gfx942.hip"),
    },
    VerifiedKernelBundle {
        name: "taa_resolve",
        summary: "9-tap soft-AABB neighborhood-clamped Temporal Anti-Aliasing (FSR2/PSSR-style)",
        abi_json: include_str!("../generated/taa_resolve.abi.json"),
        vulkan_glsl450: include_str!("../generated/taa_resolve.comp"),
        metal_msl31: include_str!("../generated/taa_resolve.metal"),
        cuda_sm90: include_str!("../generated/taa_resolve.sm90.cu"),
        rocm_hip_gfx942: include_str!("../generated/taa_resolve.gfx942.hip"),
    },
    VerifiedKernelBundle {
        name: "cas_sharpen",
        summary: "5-tap FidelityFX-style Contrast-Adaptive Spatial Sharpening",
        abi_json: include_str!("../generated/cas_sharpen.abi.json"),
        vulkan_glsl450: include_str!("../generated/cas_sharpen.comp"),
        metal_msl31: include_str!("../generated/cas_sharpen.metal"),
        cuda_sm90: include_str!("../generated/cas_sharpen.sm90.cu"),
        rocm_hip_gfx942: include_str!("../generated/cas_sharpen.gfx942.hip"),
    },
    VerifiedKernelBundle {
        name: "audio_spatial_mix",
        summary: "4-channel console spatial audio bed stereo downmix & soft-clip limiter",
        abi_json: include_str!("../generated/audio_spatial_mix.abi.json"),
        vulkan_glsl450: include_str!("../generated/audio_spatial_mix.comp"),
        metal_msl31: include_str!("../generated/audio_spatial_mix.metal"),
        cuda_sm90: include_str!("../generated/audio_spatial_mix.sm90.cu"),
        rocm_hip_gfx942: include_str!("../generated/audio_spatial_mix.gfx942.hip"),
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_untile_sw4kb_exact_roundtrip() {
        let h = 16usize;
        let w = 24usize;
        let mut orig = AlignedBuffer::<f32>::zeroed(h * w);
        for (i, slot) in orig.iter_mut().enumerate() {
            *slot = (i as f32) * 0.25;
        }
        let tiled = encode_morton_sw4kb(h, w, &orig);
        let mut recovered = AlignedBuffer::<f32>::zeroed(h * w);
        untile_sw4kb(h, w, &tiled, &mut recovered).expect("verified untile_sw4kb");
        assert_eq!(&orig[..], &recovered[..]);
    }

    #[test]
    fn test_hdr_tonemap_and_contract_guard() {
        let hdr = AlignedBuffer::from_slice(&[0.0f32, 0.5, 1.0, 4.0, 16.0]);
        let mut sdr = AlignedBuffer::<f32>::zeroed(5);
        hdr_tonemap_pq(1.0, &hdr, &mut sdr).expect("verified hdr_tonemap_pq");
        assert_eq!(sdr[0], 0.0);
        for i in 1..5 {
            assert!(sdr[i] > sdr[i - 1], "tonemap must be strictly monotonic");
            assert!(sdr[i] <= 1.0);
        }
        // Exposure outside Z3 precondition [0.01, 16.0] must fail cleanly with ContractViolation
        assert_eq!(
            hdr_tonemap_pq(0.0, &hdr, &mut sdr),
            Err(ZeroStatus::ContractViolation)
        );
    }

    #[test]
    fn test_frame_warp_and_cas_sharpen_pipeline() {
        let (h, w) = (16usize, 16usize);
        let mut prev = AlignedBuffer::<f32>::zeroed(h * w);
        for y in 0..h {
            for x in 0..w {
                prev[y * w + x] = ((x + y) as f32) / ((h + w) as f32);
            }
        }
        let mv_x = AlignedBuffer::from_slice(&vec![0.5f32; h * w]);
        let mv_y = AlignedBuffer::from_slice(&vec![-0.25f32; h * w]);
        let mut warped = AlignedBuffer::<f32>::zeroed(h * w);
        frame_warp(h, w, 0.5, &prev, &mv_x, &mv_y, &mut warped).expect("verified frame_warp");

        let mut sharp = AlignedBuffer::<f32>::zeroed(h * w);
        cas_sharpen(h, w, 0.7, &warped, &mut sharp).expect("verified cas_sharpen");
        for &px in sharp.iter() {
            assert!((0.0..=1.0).contains(&px));
        }
    }

    #[test]
    fn test_audio_spatial_mix_bounds() {
        let frames = 64usize;
        let mut bed = AlignedBuffer::<f32>::zeroed(frames * 4);
        for f in 0..frames {
            bed[f * 4] = 0.8;
            bed[f * 4 + 1] = -0.6;
            bed[f * 4 + 2] = 0.5;
            bed[f * 4 + 3] = 0.4;
        }
        let mut stereo = AlignedBuffer::<f32>::zeroed(frames * 2);
        audio_spatial_mix(frames, 1.2, 0.8, &bed, &mut stereo).expect("verified audio_spatial_mix");
        for &sample in stereo.iter() {
            assert!(sample > -1.0 && sample < 1.0);
        }
    }

    #[test]
    fn test_taa_resolve_clamps_disocclusion_ghosting() {
        let (h, w) = (16usize, 16usize);
        let curr = AlignedBuffer::from_slice(&vec![0.25f32; h * w]);
        // Stale bright history (1.0) should be clamped down to curr's [0.25, 0.25] neighborhood box!
        let hist = AlignedBuffer::from_slice(&vec![1.0f32; h * w]);
        let mv = AlignedBuffer::<f32>::zeroed(h * w);
        let mut out = AlignedBuffer::<f32>::zeroed(h * w);
        taa_resolve(h, w, 0.85, &curr, &hist, &mv, &mv, &mut out).expect("verified taa_resolve");
        assert!((out[8 * w + 8] - 0.25).abs() < 1e-5);
    }

    #[test]
    fn test_embedded_multi_vendor_shader_catalog() {
        assert_eq!(VERIFIED_KERNEL_CATALOG.len(), 6);
        for b in VERIFIED_KERNEL_CATALOG {
            assert!(b.vulkan_glsl450.contains("#version 450"));
            assert!(b.metal_msl31.contains("kernel void"));
            assert!(b.cuda_sm90.contains("__global__"));
        }
    }
}
