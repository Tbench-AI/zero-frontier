//! `zf-core`: Core clean-room platform definitions, automatic hardware capability switches,
//! SHA-256 binary integrity verification, unified controller/haptics abstraction
//! (DualSense + Xbox Impulse Triggers), and microsecond frame-pacing telemetry.
//!
//! Zero external dependencies. No copyrighted console firmware, keys, or game assets.

use std::fmt;
use std::time::Instant;

/// Clean-room guest console target architectures supported by Zero-Frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConsolePlatform {
    /// Xbox Series S|X / Xbox One GDK user-space PE32+ (`x86_64`, MS x64 ABI, D3D12X / RDNA2 `gfx10`).
    XboxSeriesGdk,
    /// PlayStation 4 Orbis clean-room unencrypted ELF64 (`x86_64`, System V FreeBSD ABI, GNM / GCN).
    PlayStationOrbis,
    /// PlayStation 5 Prospero clean-room unencrypted ELF64 (`x86_64`, System V FreeBSD ABI, AGC / RDNA2 `gfx10`).
    PlayStationProspero,
    /// Cross-platform desktop homebrew test executable.
    DesktopHomebrew,
}

impl ConsolePlatform {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XboxSeriesGdk => "xbox-series-gdk",
            Self::PlayStationOrbis => "playstation-orbis-ps4",
            Self::PlayStationProspero => "playstation-prospero-ps5",
            Self::DesktopHomebrew => "desktop-homebrew",
        }
    }

    pub fn gpu_isa(self) -> &'static str {
        match self {
            Self::XboxSeriesGdk => "rdna2-gfx10-dxil",
            Self::PlayStationOrbis => "gcn-gfx7-pssl",
            Self::PlayStationProspero => "rdna2-gfx10-agc",
            Self::DesktopHomebrew => "vulkan-spirv-1.3",
        }
    }

    pub fn page_granularity_bytes(self) -> usize {
        match self {
            Self::XboxSeriesGdk => 64 * 1024,       // 64 KiB GDK virtual allocation granularity
            Self::PlayStationOrbis => 16 * 1024,    // 16 KiB Orbis direct/flexible memory page
            Self::PlayStationProspero => 64 * 1024, // 64 KiB Prospero unified GPU/CPU page
            Self::DesktopHomebrew => 4 * 1024,
        }
    }
}

impl fmt::Display for ConsolePlatform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Host GPU compute/graphics backend automatically selected by Zero-Frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostGpuBackend {
    VulkanSpirv,
    MetalApple,
    CudaSm90,
    RocmHipGfx942,
    VerifiedCpuC11,
}

impl HostGpuBackend {
    pub fn zero_target_id(self) -> &'static str {
        match self {
            Self::VulkanSpirv => "vulkan:spirv",
            Self::MetalApple => "metal:apple",
            Self::CudaSm90 => "cuda:sm90",
            Self::RocmHipGfx942 => "hip:gfx942",
            Self::VerifiedCpuC11 => "cpu:c11",
        }
    }
}

/// Automatic hardware switch profile (inspired by `larp-frontier` zero-config hardware switches).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostHardwareProfile {
    pub os: &'static str,
    pub arch: &'static str,
    pub logical_cores: usize,
    pub simd_tier: &'static str,
    pub preferred_gpu_backend: HostGpuBackend,
    pub enable_frame_warp: bool,
    pub enable_cas_sharpen: bool,
    pub large_pages_recommended: bool,
}

impl HostHardwareProfile {
    /// Probes the current desktop host and selects safe automatic runtime switches.
    pub fn detect() -> Self {
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);

        let simd_tier = if arch == "x86_64" {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    "x86_64-avx512-zen5"
                } else if std::arch::is_x86_feature_detected!("avx2") {
                    "x86_64-avx2-fma"
                } else {
                    "x86_64-sse4.2"
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                "x86_64"
            }
        } else if arch == "aarch64" {
            "aarch64-neon-dotprod"
        } else {
            "portable-scalar"
        };

        let preferred_gpu_backend = if os == "macos" {
            HostGpuBackend::MetalApple
        } else {
            HostGpuBackend::VulkanSpirv
        };

        Self {
            os,
            arch,
            logical_cores,
            simd_tier,
            preferred_gpu_backend,
            enable_frame_warp: true,
            enable_cas_sharpen: true,
            large_pages_recommended: logical_cores >= 8,
        }
    }
}

/// Unified desktop controller & haptics state bridging Xbox Impulse Triggers and PS5 DualSense.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnifiedPadState {
    pub buttons_mask: u32,
    pub left_stick: (f32, f32),
    pub right_stick: (f32, f32),
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub low_freq_rumble: f32,
    pub high_freq_rumble: f32,
    pub dualsense_adaptive_resistance: (f32, f32),
    pub lightbar_rgb: (u8, u8, u8),
}

impl Default for UnifiedPadState {
    fn default() -> Self {
        Self {
            buttons_mask: 0,
            left_stick: (0.0, 0.0),
            right_stick: (0.0, 0.0),
            left_trigger: 0.0,
            right_trigger: 0.0,
            low_freq_rumble: 0.0,
            high_freq_rumble: 0.0,
            dualsense_adaptive_resistance: (0.0, 0.0),
            lightbar_rgb: (0, 112, 209),
        }
    }
}

impl UnifiedPadState {
    /// Applies deadzone normalization (`[0.0, 1.0]`) to analog sticks to prevent console drift bugs.
    pub fn normalized(mut self, radial_deadzone: f32) -> Self {
        let dz = radial_deadzone.clamp(0.0, 0.45);
        self.left_stick = apply_deadzone(self.left_stick.0, self.left_stick.1, dz);
        self.right_stick = apply_deadzone(self.right_stick.0, self.right_stick.1, dz);
        self.left_trigger = self.left_trigger.clamp(0.0, 1.0);
        self.right_trigger = self.right_trigger.clamp(0.0, 1.0);
        self
    }
}

fn apply_deadzone(x: f32, y: f32, dz: f32) -> (f32, f32) {
    let mag = (x * x + y * y).sqrt();
    if mag <= dz || mag == 0.0 {
        return (0.0, 0.0);
    }
    let scaled = ((mag - dz) / (1.0 - dz)).min(1.0) / mag;
    (x * scaled, y * scaled)
}

/// Microsecond flight-recorder span for frame pacing and pass latency diagnostics.
#[derive(Debug, Clone)]
pub struct FlightSpan {
    pub pass_name: &'static str,
    pub duration_us: u64,
}

#[derive(Debug, Default, Clone)]
pub struct FrameTelemetry {
    pub frame_index: u64,
    pub spans: Vec<FlightSpan>,
}

impl FrameTelemetry {
    pub fn new(frame_index: u64) -> Self {
        Self {
            frame_index,
            spans: Vec::with_capacity(8),
        }
    }

    pub fn record<T>(&mut self, pass_name: &'static str, f: impl FnOnce() -> T) -> T {
        let t0 = Instant::now();
        let out = f();
        let duration_us = t0.elapsed().as_micros() as u64;
        self.spans.push(FlightSpan {
            pass_name,
            duration_us,
        });
        out
    }

    pub fn total_us(&self) -> u64 {
        self.spans.iter().map(|s| s.duration_us).sum()
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 implementation for clean-room binary dump verification
/// and deterministic shader cache digests (zero external crate dependencies).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() & 63) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            let b = &chunk[i * 4..i * 4 + 4];
            *slot = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);

        for (&ki, &wi) in K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ki)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        use fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_pad_deadzone_normalization() {
        let pad = UnifiedPadState {
            left_stick: (0.04, -0.03),
            right_stick: (0.8, 0.0),
            ..Default::default()
        };
        let norm = pad.normalized(0.10);
        assert_eq!(norm.left_stick, (0.0, 0.0));
        assert!(norm.right_stick.0 > 0.75 && norm.right_stick.0 <= 1.0);
    }

    #[test]
    fn test_hardware_profile_detection() {
        let hw = HostHardwareProfile::detect();
        assert!(hw.logical_cores >= 1);
        assert!(!hw.os.is_empty());
    }
}
