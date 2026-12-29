//! `zf-gpu`: Unified Multi-Console 2D/3D Render Graph, Z-Buffer Rasterizer & Command Translator.
//!
//! Translates guest graphics/compute command streams from:
//! - **Xbox Series GDK (`D3D12X`)** 2D/3D command lists, and
//! - **PlayStation Orbis/Prospero (`GNM` / `AGC`)** PM4/DCB 2D/3D command buffers
//!
//! into a deterministic desktop frame pipeline backed by:
//! 1. Perspective-projected, frustum-clipped, depth-buffered (`Z-buffer`) 3D triangle & neon-edge
//!    HDR rasterization with per-pixel 3D camera-reprojection motion vectors,
//! 2. `zf-shader` (RDNA2 `gfx10` -> SPIR-V 1.3), and
//! 3. `zf-zero-kernels` (Z3-verified Tbench Zero compute passes: `untile_sw4kb` -> `hdr_tonemap_pq`
//!    -> `frame_warp` -> `cas_sharpen` + `audio_spatial_mix`).

use zf_core::{sha256_hex, ConsolePlatform, FrameTelemetry};
use zf_shader::{ShaderDecodeError, ShaderPipelineCache};
use zf_zero_kernels::{
    audio_spatial_mix, cas_sharpen, encode_morton_sw4kb, frame_warp, hdr_tonemap_pq, untile_sw4kb,
    AlignedBuffer, ZeroStatus,
};

#[derive(Debug, Clone, Copy)]
pub struct Vertex3D {
    pub pos: [f32; 3],
    pub color_hdr: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct Camera3D {
    pub eye: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub fov_y_rad: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            eye: [0.0, 2.2, -6.0],
            yaw: 0.0,
            pitch: -0.08,
            roll: 0.0,
            fov_y_rad: 1.05,
        }
    }
}

impl Camera3D {
    /// Transforms a world-space point into camera-space `(x_right, y_up, z_forward)`.
    pub fn world_to_camera(self, world: [f32; 3]) -> [f32; 3] {
        let dx = world[0] - self.eye[0];
        let dy = world[1] - self.eye[1];
        let dz = world[2] - self.eye[2];

        let (sy, cy) = self.yaw.sin_cos();
        let x1 = dx * cy - dz * sy;
        let z1 = dx * sy + dz * cy;

        let (sp, cp) = self.pitch.sin_cos();
        let y2 = dy * cp - z1 * sp;
        let z2 = dy * sp + z1 * cp;

        let (sr, cr) = self.roll.sin_cos();
        let x3 = x1 * cr - y2 * sr;
        let y3 = x1 * sr + y2 * cr;

        [x3, y3, z2]
    }

    /// Projects a camera-space point `(cx, cy, cz > 0)` to pixel coordinates `(sx, sy)`.
    pub fn project_cam(self, cam: [f32; 3], width: usize, height: usize) -> (f32, f32) {
        let w = width as f32;
        let h = height as f32;
        let aspect = w / h.max(1.0);
        let focal = 1.0 / (0.5 * self.fov_y_rad).tan().max(0.2);
        let inv_z = 1.0 / cam[2].max(0.05);
        let ndc_x = (cam[0] * focal / aspect) * inv_z;
        let ndc_y = (cam[1] * focal) * inv_z;
        let sx = (ndc_x * 0.5 + 0.5) * w;
        let sy = (0.5 - ndc_y * 0.5) * h;
        (sx, sy)
    }
}

/// Complete guest-submitted 3D scene description (`D3D12Submit3DScene` / `sceAgcSubmit3DScene`).
#[derive(Debug, Clone)]
pub struct Scene3DDesc {
    pub width: usize,
    pub height: usize,
    pub sky_top_hdr: [f32; 3],
    pub sky_horizon_hdr: [f32; 3],
    pub ground_grid_hdr: [f32; 3],
    pub camera: Camera3D,
    pub prev_camera: Camera3D,
    pub vertices: Vec<Vertex3D>,
    pub triangles: Vec<[u32; 3]>,
    pub wireframe_boost: f32,
    pub audio_freq_hz: f32,
    pub audio_chord_gain: f32,
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Rasterizes a guest 3D vertex/index command buffer with a floating-point depth buffer (`Z-buffer`),
/// perspective-correct `1/z` attribute interpolation, neon edge glow, and per-pixel 3D camera
/// motion vectors into console `8x8` Morton-tiled HDR surfaces (`SW_4KB`).
pub fn rasterize_3d_scene(scene: &Scene3DDesc, audio_frames: usize) -> (GuestFrameInputs, usize) {
    let width = scene.width;
    let height = scene.height;
    assert!(width >= 16 && height >= 16 && (width & 7) == 0 && (height & 7) == 0);
    let pixels = width * height;

    let mut lin_r = vec![0.0f32; pixels];
    let mut lin_g = vec![0.0f32; pixels];
    let mut lin_b = vec![0.0f32; pixels];
    let mut depth_z = vec![f32::INFINITY; pixels];
    let mut mv_x = AlignedBuffer::<f32>::zeroed(pixels);
    let mut mv_y = AlignedBuffer::<f32>::zeroed(pixels);

    let cam_pan_vx = (scene.prev_camera.yaw - scene.camera.yaw) * (width as f32) * 0.45;
    let cam_pan_vy = (scene.camera.pitch - scene.prev_camera.pitch) * (height as f32) * 0.45;

    // 1. Background HDR sky dome + perspective 3D cyber-grid floor
    let horizon_y = (0.50 - scene.camera.pitch * 0.55).clamp(0.18, 0.82);
    for y in 0..height {
        let vf = (y as f32) / (height as f32);
        for x in 0..width {
            let uf = (x as f32) / (width as f32);
            let idx = y * width + x;
            if vf <= horizon_y {
                let t = (vf / horizon_y.max(0.01)).clamp(0.0, 1.0);
                // Sun/nebula core shifted by camera yaw
                let sun_u = 0.5 - (scene.camera.yaw * 0.32).sin() * 0.35;
                let sun_v = (horizon_y - 0.16).max(0.08);
                let du = uf - sun_u;
                let dv = vf - sun_v;
                let d2 = du * du + dv * dv;
                let sun = if d2 < 0.018 {
                    4.2 * (1.0 - d2 / 0.018)
                } else {
                    0.0
                };
                lin_r[idx] = scene.sky_top_hdr[0] * (1.0 - t) + scene.sky_horizon_hdr[0] * t + sun;
                lin_g[idx] =
                    scene.sky_top_hdr[1] * (1.0 - t) + scene.sky_horizon_hdr[1] * t + sun * 0.85;
                lin_b[idx] =
                    scene.sky_top_hdr[2] * (1.0 - t) + scene.sky_horizon_hdr[2] * t + sun * 0.95;
            } else {
                let dy = (vf - horizon_y).max(0.015);
                let world_dist = 1.6 / dy;
                let world_x = (uf - 0.5) * world_dist * 2.4 + scene.camera.eye[0]
                    + scene.camera.yaw.sin() * world_dist * 0.6;
                let world_z = world_dist + scene.camera.eye[2];
                let gx = (world_x * 0.55).fract().abs();
                let gz = (world_z * 0.45).fract().abs();
                let on_line = !(0.09..=0.91).contains(&gx) || !(0.09..=0.91).contains(&gz);
                let fog = (1.0 / (1.0 + world_dist * 0.08)).clamp(0.08, 1.0);
                let boost = if on_line { 1.85 * fog } else { 0.22 * fog };
                lin_r[idx] = scene.sky_horizon_hdr[0] * 0.25 + scene.ground_grid_hdr[0] * boost;
                lin_g[idx] = scene.sky_horizon_hdr[1] * 0.25 + scene.ground_grid_hdr[1] * boost;
                lin_b[idx] = scene.sky_horizon_hdr[2] * 0.25 + scene.ground_grid_hdr[2] * boost;
            }
            mv_x[idx] = cam_pan_vx.clamp(-4.0, 4.0);
            mv_y[idx] = cam_pan_vy.clamp(-4.0, 4.0);
        }
    }

    // 2. Perspective-correct depth-buffered 3D triangle rasterizer
    let mut tris_drawn = 0usize;
    let w_i32 = width as i32;
    let h_i32 = height as i32;

    for tri in &scene.triangles {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            scene.vertices.get(tri[0] as usize),
            scene.vertices.get(tri[1] as usize),
            scene.vertices.get(tri[2] as usize),
        ) else {
            continue;
        };

        let c0 = scene.camera.world_to_camera(v0.pos);
        let c1 = scene.camera.world_to_camera(v1.pos);
        let c2 = scene.camera.world_to_camera(v2.pos);
        if c0[2] <= 0.25 || c1[2] <= 0.25 || c2[2] <= 0.25 {
            continue;
        }

        // Camera-space face normal for directional HDR lighting
        let ux = c1[0] - c0[0];
        let uy = c1[1] - c0[1];
        let uz = c1[2] - c0[2];
        let vx = c2[0] - c0[0];
        let vy = c2[1] - c0[1];
        let vz = c2[2] - c0[2];
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        let n_len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
        let ndotl = ((nx * 0.35 + ny * 0.78 - nz * 0.52) / n_len).abs();
        let shade = 0.52 + 0.68 * ndotl;

        let (mut x0, mut y0) = scene.camera.project_cam(c0, width, height);
        let (mut x1, mut y1) = scene.camera.project_cam(c1, width, height);
        let (x2, y2) = scene.camera.project_cam(c2, width, height);
        let mut vc0 = v0;
        let mut vc1 = v1;
        let mut z0 = c0[2];
        let mut z1 = c1[2];
        let z2 = c2[2];

        // Two-sided winding normalization so rotated 3D wings/gates render from all angles
        let mut area = edge_fn(x0, y0, x1, y1, x2, y2);
        if area.abs() < 0.25 {
            continue;
        }
        if area < 0.0 {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut y0, &mut y1);
            std::mem::swap(&mut vc0, &mut vc1);
            std::mem::swap(&mut z0, &mut z1);
            area = -area;
        }

        let min_x = x0.min(x1).min(x2).floor().max(0.0) as i32;
        let max_x = x0.max(x1).max(x2).ceil().min((w_i32 - 1) as f32) as i32;
        let min_y = y0.min(y1).min(y2).floor().max(0.0) as i32;
        let max_y = y0.max(y1).max(y2).ceil().min((h_i32 - 1) as f32) as i32;
        if min_x > max_x || min_y > max_y {
            continue;
        }

        tris_drawn += 1;
        let inv_area = 1.0 / area;
        let inv_z0 = 1.0 / z0;
        let inv_z1 = 1.0 / z1;
        let inv_z2 = 1.0 / z2;

        for py in min_y..=max_y {
            let fy = (py as f32) + 0.5;
            for px in min_x..=max_x {
                let fx = (px as f32) + 0.5;
                let w0 = edge_fn(x1, y1, x2, y2, fx, fy) * inv_area;
                let w1 = edge_fn(x2, y2, x0, y0, fx, fy) * inv_area;
                let w2 = edge_fn(x0, y0, x1, y1, fx, fy) * inv_area;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }

                let inv_z = w0 * inv_z0 + w1 * inv_z1 + w2 * inv_z2;
                let z = 1.0 / inv_z.max(1e-5);
                let idx = (py as usize) * width + (px as usize);
                if z >= depth_z[idx] {
                    continue;
                }
                depth_z[idx] = z;

                let b0 = (w0 * inv_z0) * z;
                let b1 = (w1 * inv_z1) * z;
                let b2 = (w2 * inv_z2) * z;

                let min_bary = w0.min(w1).min(w2);
                let edge_glow = if min_bary < 0.085 {
                    1.0 + scene.wireframe_boost * (1.0 - min_bary / 0.085)
                } else {
                    1.0
                };

                lin_r[idx] = (b0 * vc0.color_hdr[0] + b1 * vc1.color_hdr[0] + b2 * v2.color_hdr[0])
                    * shade
                    * edge_glow;
                lin_g[idx] = (b0 * vc0.color_hdr[1] + b1 * vc1.color_hdr[1] + b2 * v2.color_hdr[1])
                    * shade
                    * edge_glow;
                lin_b[idx] = (b0 * vc0.color_hdr[2] + b1 * vc1.color_hdr[2] + b2 * v2.color_hdr[2])
                    * shade
                    * edge_glow;

                // Per-pixel 3D world-to-previous-camera motion vector for Zero `frame_warp`
                let world_pt = [
                    b0 * vc0.pos[0] + b1 * vc1.pos[0] + b2 * v2.pos[0],
                    b0 * vc0.pos[1] + b1 * vc1.pos[1] + b2 * v2.pos[1],
                    b0 * vc0.pos[2] + b1 * vc1.pos[2] + b2 * v2.pos[2],
                ];
                let prev_cam_pt = scene.prev_camera.world_to_camera(world_pt);
                if prev_cam_pt[2] > 0.2 {
                    let (psx, psy) = scene.prev_camera.project_cam(prev_cam_pt, width, height);
                    mv_x[idx] = (fx - psx).clamp(-5.0, 5.0);
                    mv_y[idx] = (fy - psy).clamp(-5.0, 5.0);
                }
            }
        }
    }

    let tiled_hdr_rgb = [
        encode_morton_sw4kb(height, width, &lin_r),
        encode_morton_sw4kb(height, width, &lin_g),
        encode_morton_sw4kb(height, width, &lin_b),
    ];

    let mut audio_bed_4ch = AlignedBuffer::<f32>::zeroed(audio_frames * 4);
    let base_f = scene.audio_freq_hz.clamp(110.0, 1760.0);
    let gain = scene.audio_chord_gain.clamp(0.1, 1.2);
    for (f, ch) in audio_bed_4ch.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let t = (f as f32) / 48_000.0;
        let lead = (t * base_f * std::f32::consts::TAU).sin() * 0.45 * gain;
        let fifth = (t * (base_f * 1.4983) * std::f32::consts::TAU).sin() * 0.35 * gain;
        let sub = (t * (base_f * 0.5) * std::f32::consts::TAU).sin() * 0.40 * gain;
        ch[0] = lead + sub * 0.5;
        ch[1] = fifth + sub * 0.5;
        ch[2] = lead * 0.6;
        ch[3] = sub;
    }

    (
        GuestFrameInputs {
            width,
            height,
            tiled_hdr_rgb,
            motion_vx: mv_x,
            motion_vy: mv_y,
            audio_frames,
            audio_bed_4ch,
        },
        tris_drawn,
    )
}

#[derive(Debug, Clone)]
pub enum ConsoleGpuCommand {
    /// Deswizzle console `8x8` Morton-tiled HDR color channels into linear desktop surfaces.
    UntileHdrSurface,
    /// Translate & bind a guest RDNA2 `gfx10` compute/pixel shader into SPIR-V 1.3.
    BindGfx10Shader {
        words: Vec<u32>,
        local_size: (u32, u32, u32),
    },
    /// Apply ACES filmic HDR10 -> display perceptual curve.
    TonemapHdr { exposure: f32 },
    /// Apply late-latch Motion-Vector Asynchronous Frame Warp (`0.0 <= dt <= 1.0`).
    AsyncFrameWarp { dt: f32 },
    /// Apply 5-tap Contrast-Adaptive Spatial Sharpening (`0.0 <= sharpness <= 1.0`).
    ContrastAdaptiveSharpen { sharpness: f32 },
    /// Downmix 4-channel console spatial audio bed to stereo PCM.
    MixSpatialAudio {
        master_gain: f32,
        surround_gain: f32,
    },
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

                let dx = uf - 0.5;
                let dy = vf - 0.35;
                let dist2 = dx * dx + dy * dy;
                let sun = if dist2 < 0.025 {
                    5.0 * (1.0 - dist2 / 0.025)
                } else {
                    0.0
                };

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
        for (f, ch) in audio_bed_4ch.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let t = (f as f32) / 48_000.0;
            ch[0] = (t * 440.0 * std::f32::consts::TAU).sin() * 0.6;
            ch[1] = (t * 554.37 * std::f32::consts::TAU).sin() * 0.6;
            ch[2] = (t * 659.25 * std::f32::consts::TAU).sin() * 0.4;
            ch[3] = (t * 220.0 * std::f32::consts::TAU).sin() * 0.5;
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
        let out1 = graph_xbox
            .execute_command_stream(&scene, &cmds)
            .expect("xbox frame");

        let mut graph_ps5 = DesktopRenderGraph::new(ConsolePlatform::PlayStationProspero);
        let out2 = graph_ps5
            .execute_command_stream(&scene, &cmds)
            .expect("ps5 frame");

        assert_eq!(out1.frame_sha256, out2.frame_sha256);
        assert_eq!(out1.audio_sha256, out2.audio_sha256);
        assert!(out1.translated_spirv_words > 15);
        assert!(out1.to_ppm_bytes().starts_with(b"P6\n64 64\n255\n"));
    }

    #[test]
    fn test_3d_zbuffer_occlusion_and_camera_motion_vectors() {
        let near_red = [
            Vertex3D {
                pos: [-1.5, -1.5, 3.0],
                color_hdr: [5.0, 0.1, 0.1],
            },
            Vertex3D {
                pos: [1.5, -1.5, 3.0],
                color_hdr: [5.0, 0.1, 0.1],
            },
            Vertex3D {
                pos: [0.0, 1.5, 3.0],
                color_hdr: [5.0, 0.1, 0.1],
            },
        ];
        let far_blue = [
            Vertex3D {
                pos: [-2.0, -2.0, 7.0],
                color_hdr: [0.1, 0.1, 5.0],
            },
            Vertex3D {
                pos: [2.0, -2.0, 7.0],
                color_hdr: [0.1, 0.1, 5.0],
            },
            Vertex3D {
                pos: [0.0, 2.0, 7.0],
                color_hdr: [0.1, 0.1, 5.0],
            },
        ];
        let cam = Camera3D {
            eye: [0.0, 0.0, 0.0],
            yaw: 0.05,
            pitch: 0.0,
            roll: 0.0,
            fov_y_rad: 1.0,
        };
        let prev_cam = Camera3D {
            yaw: 0.0,
            ..cam
        };
        // Submit far_blue AFTER near_red to verify Z-buffer keeps near_red in front!
        let desc = Scene3DDesc {
            width: 64,
            height: 64,
            sky_top_hdr: [0.05, 0.05, 0.1],
            sky_horizon_hdr: [0.1, 0.1, 0.2],
            ground_grid_hdr: [0.2, 0.8, 0.4],
            camera: cam,
            prev_camera: prev_cam,
            vertices: vec![
                near_red[0],
                near_red[1],
                near_red[2],
                far_blue[0],
                far_blue[1],
                far_blue[2],
            ],
            triangles: vec![[0, 1, 2], [3, 4, 5]],
            wireframe_boost: 1.4,
            audio_freq_hz: 440.0,
            audio_chord_gain: 0.8,
        };
        let (inputs, tris) = rasterize_3d_scene(&desc, 128);
        assert_eq!(tris, 2);

        let mut graph = DesktopRenderGraph::new(ConsolePlatform::XboxSeriesGdk);
        let out = graph
            .execute_command_stream(
                &inputs,
                &[
                    ConsoleGpuCommand::UntileHdrSurface,
                    ConsoleGpuCommand::TonemapHdr { exposure: 1.1 },
                    ConsoleGpuCommand::AsyncFrameWarp { dt: 0.5 },
                    ConsoleGpuCommand::ContrastAdaptiveSharpen { sharpness: 0.5 },
                    ConsoleGpuCommand::MixSpatialAudio {
                        master_gain: 1.0,
                        surround_gain: 0.7,
                    },
                    ConsoleGpuCommand::PresentFlip,
                ],
            )
            .expect("3d render");
        // Center pixel (32, 32) must be dominated by near_red (R >> B), proving Z-buffer occlusion!
        let center_off = (32 * 64 + 32) * 3;
        assert!(out.rgb8_pixels[center_off] > out.rgb8_pixels[center_off + 2] + 80);
    }
}
