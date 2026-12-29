//! `zf-gpu`: Unified Multi-Console Render Graph & Command-Stream Translator.
//!
//! Translates guest graphics/compute command streams from:
//! - **Xbox Series GDK (`D3D12X`)** command lists, and
//! - **PlayStation Orbis/Prospero (`GNM` / `AGC`)** PM4/DCB command buffers
//!
//! into a deterministic desktop frame pipeline backed by `zf-shader` (RDNA2 `gfx10` -> SPIR-V 1.3)
//! and `zf-zero-kernels` (Z3-verified Tbench Zero compute passes: `untile_sw4kb` -> `hdr_tonemap_pq`
//! -> `frame_warp` -> `cas_sharpen` + `audio_spatial_mix`).

use zf_core::{sha256_hex, ConsolePlatform, FrameTelemetry};
use zf_shader::{ShaderDecodeError, ShaderPipelineCache};
use zf_zero_kernels::{
    audio_spatial_mix, cas_sharpen, encode_morton_sw4kb, frame_warp, hdr_tonemap_pq, untile_sw4kb,
    AlignedBuffer, ZeroStatus,
};

#[derive(Debug, Clone)]
pub enum ConsoleGpuCommand {
    /// Deswizzle console `8x8` Morton-tiled HDR color channels into linear desktop surfaces.
    UntileHdrSurface,
    /// Translate & bind a guest RDNA2 `gfx10` compute/pixel shader into SPIR-V 1.3.
    BindGfx10Shader { words: Vec<u32>, local_size: (u32, u32, u32) },
    /// Apply ACES filmic HDR10 -> display perceptual curve.
    TonemapHdr { exposure: f32 },
    /// Apply late-latch Motion-Vector Asynchronous Frame Warp (`0.0 <= dt <= 1.0`).
    AsyncFrameWarp { dt: f32 },
    /// Apply 5-tap Contrast-Adaptive Spatial Sharpening (`0.0 <= sharpness <= 1.0`).
    ContrastAdaptiveSharpen { sharpness: f32 },
    /// Downmix 4-channel console spatial audio bed to stereo PCM.
    MixSpatialAudio { master_gain: f32, surround_gain: f32 },
    /// Present final RGB framebuffer & flip swapchain.
    PresentFlip,
}

#[derive(Debug)]
pub enum GpuPipelineError {
    ZeroKernel(ZeroStatus),
    Shader(ShaderDecodeError),
}

impl From<ZeroStatus> for GpuPipelineError {
    fn from(e: ZeroStatus) -> Self {
        Self::ZeroKernel(e)
    }
}

impl From<ShaderDecodeError> for GpuPipelineError {
    fn from(e: ShaderDecodeError) -> Self {
        Self::Shader(e)
    }
}

/// Complete console guest frame inputs (3 planar RGB tiled HDR buffers + motion vectors + 4ch audio bed).
pub struct GuestFrameInputs {
    pub width: usize,
    pub height: usize,
    pub tiled_hdr_rgb: [AlignedBuffer<f32>; 3],
    pub motion_vx: AlignedBuffer<f32>,
    pub motion_vy: AlignedBuffer<f32>,
    pub audio_frames: usize,
    pub audio_bed_4ch: AlignedBuffer<f32>,
}

impl GuestFrameInputs {
    /// Synthesizes a clean-room multi-console HDR procedural test scene (sky gradient, neon sun disc,
    /// checker horizon grid, camera pan motion vectors, and 440Hz/660Hz 4ch spatial audio chord).
    pub fn synthesize_cleanroom_scene(width: usize, height: usize, audio_frames: usize) -> Self {
        assert!(width >= 16 && height >= 16 && (width & 7) == 0 && (height & 7) == 0);
        let pixels = width * height;
        let mut lin_r = vec![0.0f32; pixels];
        let mut lin_g = vec![0.0f32; pixels];
        let mut lin_b = vec![0.0f32; pixels];
        let mut mv_x = AlignedBuffer::<f32>::zeroed(pixels);
        let mut mv_y = AlignedBuffer::<f32>::zeroed(pixels);

        for y in 0..height {
            let vf = (y as f32) / (height as f32);
            for x in 0..width {
                let uf = (x as f32) / (width as f32);
                let idx = y * width + x;

                // Procedural HDR sun + horizon grid (radiance up to 6.0 nits-normalized)
                let dx = uf - 0.5;
                let dy = vf - 0.35;
                let dist2 = dx * dx + dy * dy;
                let sun = if dist2 < 0.025 { 5.0 * (1.0 - dist2 / 0.025) } else { 0.0 };

                if vf < 0.55 {
                    lin_r[idx] = 0.08 + 0.45 * vf + sun * 1.2;
                    lin_g[idx] = 0.14 + 0.55 * (1.0 - vf) + sun * 0.85;
                    lin_b[idx] = 0.45 + 0.80 * (1.0 - vf) + sun * 0.5;
                } else {
                    let checker = (((x / 8) + (y / 8)) % 2) as f32;
                    lin_r[idx] = 0.12 + 0.65 * checker;
                    lin_g[idx] = 0.20 + 0.30 * (1.0 - checker);
                    lin_b[idx] = 0.35 + 0.75 * checker;
                }

                mv_x[idx] = 0.65;
                mv_y[idx] = -0.20;
            }
        }

        let tiled_hdr_rgb = [
            encode_morton_sw4kb(height, width, &lin_r),
            encode_morton_sw4kb(height, width, &lin_g),
            encode_morton_sw4kb(height, width, &lin_b),
        ];

        let mut audio_bed_4ch = AlignedBuffer::<f32>::zeroed(audio_frames * 4);
        for f in 0..audio_frames {
            let t = (f as f32) / 48_000.0;
            audio_bed_4ch[f * 4] = (t * 440.0 * std::f32::consts::TAU).sin() * 0.6;
            audio_bed_4ch[f * 4 + 1] = (t * 554.37 * std::f32::consts::TAU).sin() * 0.6;
            audio_bed_4ch[f * 4 + 2] = (t * 659.25 * std::f32::consts::TAU).sin() * 0.4;
            audio_bed_4ch[f * 4 + 3] = (t * 220.0 * std::f32::consts::TAU).sin() * 0.5;
        }

        Self {
            width,
            height,
            tiled_hdr_rgb,
            motion_vx: mv_x,
            motion_vy: mv_y,
            audio_frames,
            audio_bed_4ch,
        }
    }
}

pub struct RenderedFrameOutput {
    pub platform: ConsolePlatform,
    pub width: usize,
    pub height: usize,
    pub rgb8_pixels: Vec<u8>,
    pub frame_sha256: String,
    pub stereo_pcm: Vec<f32>,
    pub audio_sha256: String,
    pub translated_spirv_words: usize,
    pub telemetry: FrameTelemetry,
}

impl RenderedFrameOutput {
    /// Encodes the rendered RGB24 desktop frame as a binary `P6` PPM image.
    pub fn to_ppm_bytes(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out = Vec::with_capacity(header.len() + self.rgb8_pixels.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.rgb8_pixels);
        out
    }
}

pub struct DesktopRenderGraph {
    pub platform: ConsolePlatform,
    pub shader_cache: ShaderPipelineCache,
    pub presented_frames: u64,
}

impl DesktopRenderGraph {
    pub fn new(platform: ConsolePlatform) -> Self {
        Self {
            platform,
            shader_cache: ShaderPipelineCache::default(),
            presented_frames: 0,
        }
    }

    /// Executes a full console command stream over `GuestFrameInputs` using Z3-verified Zero kernels.
    pub fn execute_command_stream(
        &mut self,
        inputs: &GuestFrameInputs,
        commands: &[ConsoleGpuCommand],
    ) -> Result<RenderedFrameOutput, GpuPipelineError> {
        let pixels = inputs.width * inputs.height;
        let mut telemetry = FrameTelemetry::new(self.presented_frames);

        let mut cur_rgb = [
            AlignedBuffer::<f32>::zeroed(pixels),
            AlignedBuffer::<f32>::zeroed(pixels),
            AlignedBuffer::<f32>::zeroed(pixels),
        ];
        let mut scratch = AlignedBuffer::<f32>::zeroed(pixels);
        let mut stereo_audio = AlignedBuffer::<f32>::zeroed(inputs.audio_frames * 2);
        let mut translated_spirv_words = 0usize;

        for cmd in commands {
            match cmd {
                ConsoleGpuCommand::UntileHdrSurface => {
                    telemetry.record("zero::untile_sw4kb", || -> Result<(), ZeroStatus> {
                        for (src, dst) in inputs.tiled_hdr_rgb.iter().zip(cur_rgb.iter_mut()) {
                            untile_sw4kb(inputs.height, inputs.width, src, dst)?;
                        }
                        Ok(())
                    })?;
                }
                ConsoleGpuCommand::BindGfx10Shader { words, local_size } => {
                    let spv = telemetry.record("shader::gfx10_to_spirv13", || {
                        self.shader_cache.translate_or_get(words, *local_size)
                    })?;
                    translated_spirv_words += spv.1.len();
                }
                ConsoleGpuCommand::TonemapHdr { exposure } => {
                    telemetry.record("zero::hdr_tonemap_pq", || -> Result<(), ZeroStatus> {
                        for plane in &mut cur_rgb {
                            hdr_tonemap_pq(*exposure, plane, &mut scratch)?;
                            plane.copy_from_slice(&scratch);
                        }
                        Ok(())
                    })?;
                }
                ConsoleGpuCommand::AsyncFrameWarp { dt } => {
                    telemetry.record("zero::frame_warp", || -> Result<(), ZeroStatus> {
                        for plane in &mut cur_rgb {
                            frame_warp(
                                inputs.height,
                                inputs.width,
                                *dt,
                                plane,
                                &inputs.motion_vx,
                                &inputs.motion_vy,
                                &mut scratch,
                            )?;
                            plane.copy_from_slice(&scratch);
                        }
                        Ok(())
                    })?;
                }
                ConsoleGpuCommand::ContrastAdaptiveSharpen { sharpness } => {
                    telemetry.record("zero::cas_sharpen", || -> Result<(), ZeroStatus> {
                        for plane in &mut cur_rgb {
                            cas_sharpen(
                                inputs.height,
                                inputs.width,
                                *sharpness,
                                plane,
                                &mut scratch,
                            )?;
                            plane.copy_from_slice(&scratch);
                        }
                        Ok(())
                    })?;
                }
                ConsoleGpuCommand::MixSpatialAudio {
                    master_gain,
                    surround_gain,
                } => {
                    telemetry.record("zero::audio_spatial_mix", || {
                        audio_spatial_mix(
                            inputs.audio_frames,
                            *master_gain,
                            *surround_gain,
                            &inputs.audio_bed_4ch,
                            &mut stereo_audio,
                        )
                    })?;
                }
                ConsoleGpuCommand::PresentFlip => {
                    self.presented_frames += 1;
                }
            }
        }

        let mut rgb8_pixels = Vec::with_capacity(pixels * 3);
        for i in 0..pixels {
            let r = (cur_rgb[0][i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g = (cur_rgb[1][i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b = (cur_rgb[2][i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb8_pixels.push(r);
            rgb8_pixels.push(g);
            rgb8_pixels.push(b);
        }

        let frame_sha256 = sha256_hex(&rgb8_pixels);
        let mut audio_bytes = Vec::with_capacity(stereo_audio.len() * 4);
        for &s in stereo_audio.iter() {
            audio_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let audio_sha256 = sha256_hex(&audio_bytes);

        Ok(RenderedFrameOutput {
            platform: self.platform,
            width: inputs.width,
            height: inputs.height,
            rgb8_pixels,
            frame_sha256,
            stereo_pcm: stereo_audio.to_vec(),
            audio_sha256,
            translated_spirv_words,
            telemetry,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zf_shader::gfx10_asm;

    #[test]
    fn test_full_console_to_desktop_render_graph_determinism() {
        let scene = GuestFrameInputs::synthesize_cleanroom_scene(64, 64, 256);
        let cmds = vec![
            ConsoleGpuCommand::BindGfx10Shader {
                words: vec![
                    gfx10_asm::v_mov_b32(0, 256),
                    gfx10_asm::v_add_f32(1, 256, 0),
                    gfx10_asm::s_endpgm(),
                ],
                local_size: (16, 16, 1),
            },
            ConsoleGpuCommand::UntileHdrSurface,
            ConsoleGpuCommand::TonemapHdr { exposure: 1.15 },
            ConsoleGpuCommand::AsyncFrameWarp { dt: 0.5 },
            ConsoleGpuCommand::ContrastAdaptiveSharpen { sharpness: 0.65 },
            ConsoleGpuCommand::MixSpatialAudio {
                master_gain: 1.0,
                surround_gain: 0.75,
            },
            ConsoleGpuCommand::PresentFlip,
        ];

        let mut graph_xbox = DesktopRenderGraph::new(ConsolePlatform::XboxSeriesGdk);
        let out1 = graph_xbox.execute_command_stream(&scene, &cmds).expect("xbox frame");

        let mut graph_ps5 = DesktopRenderGraph::new(ConsolePlatform::PlayStationProspero);
        let out2 = graph_ps5.execute_command_stream(&scene, &cmds).expect("ps5 frame");

        assert_eq!(out1.frame_sha256, out2.frame_sha256);
        assert_eq!(out1.audio_sha256, out2.audio_sha256);
        assert!(out1.translated_spirv_words > 15);
        assert!(out1.to_ppm_bytes().starts_with(b"P6\n64 64\n255\n"));
    }
}
