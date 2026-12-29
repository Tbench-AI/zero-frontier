//! `zf-hle`: Clean-Room Multi-Console High-Level OS & Subsystem Emulation.
//!
//! Provides:
//! 1. **`GuestMemoryArena`** — Page-aligned guest virtual memory manager enforcing W^X (`Write XOR Execute`)
//!    with 16 KiB / 64 KiB console allocation granularity.
//! 2. **`SandboxedVfs`** — Traversal-proof virtual file system mapping `/app0`, `/data`, `G:\`, `T:\`
//!    strictly inside the user's title directory.
//! 3. **`HleKernel`** — Cross-platform module & syscall dispatcher handling Xbox Series GDK imports
//!    (`xgameruntime.dll`, `kernelx.dll`, `d3d12_xs.dll`, `xinput1_4.dll`) and PlayStation Orbis/Prospero
//!    exports/syscalls (`libkernel`, `libSceVideoOut`, `libScePad`, `libSceAudioOut`).

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use zf_abi::CanonicalCallFrame;
use zf_core::{ConsolePlatform, UnifiedPadState};
use zf_loader::{LoadedImage, MemorySegment};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagePerms {
    pub read: bool,
    pub write: bool,
    pub exec: bool,
}

impl PagePerms {
    pub const RW: Self = Self { read: true, write: true, exec: false };
    pub const RX: Self = Self { read: true, write: false, exec: true };
    pub const RO: Self = Self { read: true, write: false, exec: false };

    pub fn is_wx_violating(self) -> bool {
        self.write && self.exec
    }
}

#[derive(Debug, Clone)]
pub struct MappedRegion {
    pub base_va: u64,
    pub size: usize,
    pub perms: PagePerms,
    pub label: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HleError {
    WxViolation,
    OutOfMemory,
    AccessViolation(u64),
    PathTraversalBlocked(String),
    UnimplementedImport(String),
}

#[derive(Debug, Clone)]
pub struct MemorySnapshot {
    next_alloc_va: u64,
    regions: BTreeMap<u64, MappedRegion>,
}

#[derive(Debug, Clone)]
pub struct HleStateSnapshot {
    pub memory: MemorySnapshot,
    pub video_flip_count: u64,
    pub audio_frames_submitted: u64,
    pub gdk_runtime_initialized: bool,
    pub qpc_ticks: u64,
}

/// Deterministic guest virtual-address space manager with strict W^X enforcement.
pub struct GuestMemoryArena {
    platform: ConsolePlatform,
    next_alloc_va: u64,
    regions: BTreeMap<u64, MappedRegion>,
}

impl GuestMemoryArena {
    pub fn new(platform: ConsolePlatform) -> Self {
        let next_alloc_va = match platform {
            ConsolePlatform::XboxSeriesGdk => 0x0000_0200_0000_0000,
            ConsolePlatform::PlayStationOrbis | ConsolePlatform::PlayStationProspero => {
                0x0000_0010_0000_0000
            }
            ConsolePlatform::DesktopHomebrew => 0x0000_0100_0000_0000,
        };
        Self {
            platform,
            next_alloc_va,
            regions: BTreeMap::new(),
        }
    }

    pub fn align_up(&self, size: usize) -> usize {
        let gran = self.platform.page_granularity_bytes();
        size.max(1).div_ceil(gran) * gran
    }

    pub fn alloc(&mut self, size: usize, perms: PagePerms, label: impl Into<String>) -> Result<u64, HleError> {
        if perms.is_wx_violating() {
            return Err(HleError::WxViolation);
        }
        let aligned = self.align_up(size);
        let va = self.next_alloc_va;
        self.next_alloc_va = self
            .next_alloc_va
            .checked_add(aligned as u64)
            .ok_or(HleError::OutOfMemory)?;
        self.regions.insert(
            va,
            MappedRegion {
                base_va: va,
                size: aligned,
                perms,
                label: label.into(),
                data: vec![0u8; aligned],
            },
        );
        Ok(va)
    }

    pub fn map_fixed(
        &mut self,
        base_va: u64,
        size: usize,
        perms: PagePerms,
        label: impl Into<String>,
        initial_bytes: &[u8],
    ) -> Result<(), HleError> {
        if perms.is_wx_violating() {
            return Err(HleError::WxViolation);
        }
        let cap = size.max(initial_bytes.len()).max(4096);
        let mut data = vec![0u8; cap];
        data[..initial_bytes.len()].copy_from_slice(initial_bytes);
        self.regions.insert(
            base_va,
            MappedRegion {
                base_va,
                size: cap,
                perms,
                label: label.into(),
                data,
            },
        );
        Ok(())
    }

    pub fn map_loaded_image(&mut self, img: &LoadedImage, raw_file: &[u8]) -> Result<usize, HleError> {
        let mut mapped = 0usize;
        for seg in &img.segments {
            let perms = resolve_wx_safe_perms(seg);
            let slice = if seg.file_size > 0 {
                &raw_file[seg.file_offset..seg.file_offset + seg.file_size]
            } else {
                &[]
            };
            self.map_fixed(
                seg.virtual_addr,
                seg.virtual_size as usize,
                perms,
                seg.name.clone(),
                slice,
            )?;
            mapped += 1;
        }
        Ok(mapped)
    }

    pub fn write_bytes(&mut self, va: u64, src: &[u8]) -> Result<(), HleError> {
        let (_, region) = self
            .regions
            .range_mut(..=va)
            .next_back()
            .ok_or(HleError::AccessViolation(va))?;
        let off = (va - region.base_va) as usize;
        if !region.perms.write || off.saturating_add(src.len()) > region.size {
            return Err(HleError::AccessViolation(va));
        }
        region.data[off..off + src.len()].copy_from_slice(src);
        Ok(())
    }

    pub fn read_bytes(&self, va: u64, len: usize) -> Result<&[u8], HleError> {
        let (_, region) = self
            .regions
            .range(..=va)
            .next_back()
            .ok_or(HleError::AccessViolation(va))?;
        let off = (va - region.base_va) as usize;
        if !region.perms.read || off.saturating_add(len) > region.size {
            return Err(HleError::AccessViolation(va));
        }
        Ok(&region.data[off..off + len])
    }

    /// Returns `true` iff `va` lies inside a mapped region with `PagePerms.exec == true`.
    pub fn is_executable_va(&self, va: u64) -> bool {
        let Some((_, region)) = self.regions.range(..=va).next_back() else {
            return false;
        };
        let off = (va - region.base_va) as usize;
        region.perms.exec && off < region.size
    }

    /// Fetches up to `max_len` instruction bytes starting at `va` within an executable (`RX`) region.
    pub fn read_exec_window(&self, va: u64, max_len: usize) -> Result<Vec<u8>, HleError> {
        let (_, region) = self
            .regions
            .range(..=va)
            .next_back()
            .ok_or(HleError::AccessViolation(va))?;
        let off = (va - region.base_va) as usize;
        if !region.perms.exec || off >= region.size {
            return Err(HleError::AccessViolation(va));
        }
        let avail = (region.size - off).min(max_len);
        Ok(region.data[off..off + avail].to_vec())
    }

    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    pub fn total_mapped_bytes(&self) -> usize {
        self.regions.values().map(|r| r.size).sum()
    }

    pub fn snapshot(&self) -> MemorySnapshot {
        MemorySnapshot {
            next_alloc_va: self.next_alloc_va,
            regions: self.regions.clone(),
        }
    }

    pub fn restore(&mut self, snap: &MemorySnapshot) {
        self.next_alloc_va = snap.next_alloc_va;
        self.regions = snap.regions.clone();
    }
}

fn resolve_wx_safe_perms(seg: &MemorySegment) -> PagePerms {
    if seg.executable {
        // Enforce W^X on code segments at load time
        PagePerms {
            read: seg.readable,
            write: false,
            exec: true,
        }
    } else {
        PagePerms {
            read: seg.readable,
            write: seg.writable,
            exec: false,
        }
    }
}

/// Traversal-proof virtual file system mapping console virtual paths (`/app0/...`, `G:\...`)
/// strictly inside a local user-supplied game directory.
pub struct SandboxedVfs {
    root: PathBuf,
}

impl SandboxedVfs {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn resolve_guest_path(&self, guest_path: &str) -> Result<PathBuf, HleError> {
        if guest_path.contains('\0') {
            return Err(HleError::PathTraversalBlocked(guest_path.to_string()));
        }
        let normalized = guest_path.replace('\\', "/");
        let stripped = normalized
            .strip_prefix("/app0/")
            .or_else(|| normalized.strip_prefix("/data/"))
            .or_else(|| normalized.strip_prefix("G:/"))
            .or_else(|| normalized.strip_prefix("g:/"))
            .or_else(|| normalized.strip_prefix("T:/"))
            .or_else(|| normalized.strip_prefix("t:/"))
            .or_else(|| normalized.strip_prefix("D:/"))
            .unwrap_or(normalized.trim_start_matches('/'));

        let mut out = self.root.clone();
        for comp in Path::new(stripped).components() {
            match comp {
                Component::Normal(seg) => out.push(seg),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(HleError::PathTraversalBlocked(guest_path.to_string()));
                }
            }
        }
        Ok(out)
    }
}

/// Multi-console High-Level OS/Kernel execution context.
pub struct HleKernel {
    pub platform: ConsolePlatform,
    pub memory: GuestMemoryArena,
    pub vfs: SandboxedVfs,
    pub pad: UnifiedPadState,
    pub video_flip_count: u64,
    pub audio_frames_submitted: u64,
    pub gdk_runtime_initialized: bool,
    qpc_ticks: u64,
}

impl HleKernel {
    pub fn new(platform: ConsolePlatform, title_root: impl Into<PathBuf>) -> Self {
        Self {
            platform,
            memory: GuestMemoryArena::new(platform),
            vfs: SandboxedVfs::new(title_root),
            pad: UnifiedPadState::default(),
            video_flip_count: 0,
            audio_frames_submitted: 0,
            gdk_runtime_initialized: false,
            qpc_ticks: 1_000_000,
        }
    }

    /// Dispatches a named console API export (`module!symbol`) using a normalized ABI call frame.
    pub fn dispatch_import(
        &mut self,
        module: &str,
        symbol: &str,
        frame: &CanonicalCallFrame,
    ) -> Result<u64, i32> {
        match (module, symbol) {
            // --- Xbox Series GDK High-Level APIs ---
            ("xgameruntime.dll", "XGameRuntimeInitialize") => {
                self.gdk_runtime_initialized = true;
                Ok(0) // S_OK
            }
            ("kernelx.dll", "VirtualAlloc") => {
                let size = frame.args[1] as usize;
                match self.memory.alloc(size.max(4096), PagePerms::RW, "kernelx!VirtualAlloc") {
                    Ok(va) => Ok(va),
                    Err(_) => Ok(0), // NULL on failure per Win32 contract
                }
            }
            ("kernelx.dll", "VirtualFree") => Ok(1),
            ("kernelx.dll", "GetTickCount64") => {
                self.qpc_ticks += 16;
                Ok(self.qpc_ticks / 1000)
            }
            ("kernelx.dll", "QueryPerformanceCounter") => {
                self.qpc_ticks += 16_667;
                let out_ptr = frame.args[0];
                if out_ptr != 0 {
                    let _ = self.memory.write_bytes(out_ptr, &self.qpc_ticks.to_le_bytes());
                }
                Ok(1) // TRUE
            }
            ("d3d12_xs.dll", "D3D12CreateDevice") => {
                Ok(0) // S_OK synthetic device handle
            }
            ("d3d12_xs.dll", "D3D12Submit3DScene") => {
                self.video_flip_count += 1;
                Ok(0)
            }
            ("xinput1_4.dll", "XInputGetState") => {
                let user_idx = frame.args[0];
                if user_idx == 0 {
                    Ok(0) // ERROR_SUCCESS
                } else {
                    Ok(1167) // ERROR_DEVICE_NOT_CONNECTED
                }
            }

            // --- PlayStation Orbis / Prospero High-Level APIs ---
            ("libkernel", "sceKernelMapNamedFlexibleMemory") => {
                let len = frame.args[1] as usize;
                match self.memory.alloc(len.max(16384), PagePerms::RW, "sceKernelFlexibleMem") {
                    Ok(va) => {
                        let addr_slot = frame.args[0];
                        if addr_slot != 0 {
                            let _ = self.memory.write_bytes(addr_slot, &va.to_le_bytes());
                        }
                        Ok(0) // SCE_OK
                    }
                    Err(_) => Err(-2147352564), // SCE_KERNEL_ERROR_ENOMEM
                }
            }
            ("libSceVideoOut", "sceVideoOutOpen") => Ok(1), // VideoOut handle #1
            ("libSceVideoOut", "sceVideoOutSubmitFlip") => {
                self.video_flip_count += 1;
                Ok(0)
            }
            ("libSceAgcDriver", "sceAgcSubmit3DScene") => {
                self.video_flip_count += 1;
                Ok(0)
            }
            ("libkernel", "sceKernelGetProcessTime") => {
                self.qpc_ticks += 16_667;
                Ok(self.qpc_ticks)
            }
            ("libScePad", "scePadReadState") => {
                let norm = self.pad.normalized(0.08);
                let out_va = frame.args[1];
                if out_va != 0 {
                    let _ = self.memory.write_bytes(out_va, &norm.buttons_mask.to_le_bytes());
                }
                Ok(0)
            }
            ("libSceAudioOut", "sceAudioOutOutput") => {
                let frames = frame.args[2].max(256);
                self.audio_frames_submitted += frames;
                Ok(frames)
            }
            _ => Err(-1),
        }
    }

    /// Dispatches a FreeBSD / Orbis / Prospero raw `SYSCALL` number.
    pub fn dispatch_freebsd_syscall(&mut self, frame: &CanonicalCallFrame) -> Result<u64, i32> {
        match frame.syscall_or_ordinal {
            20 => Ok(1001), // sys_getpid
            477 => {
                // sys_mmap(addr, len, prot, flags, fd, offset)
                let len = frame.args[1] as usize;
                let prot = frame.args[2];
                let perms = PagePerms {
                    read: (prot & 1) != 0,
                    write: (prot & 2) != 0,
                    exec: (prot & 4) != 0,
                };
                self.memory
                    .alloc(len.max(16384), perms, "sys_mmap")
                    .map_err(|e| match e {
                        HleError::WxViolation => 13, // EACCES
                        _ => 12,                     // ENOMEM
                    })
            }
            _ => Err(78), // ENOSYS
        }
    }

    pub fn snapshot(&self) -> HleStateSnapshot {
        HleStateSnapshot {
            memory: self.memory.snapshot(),
            video_flip_count: self.video_flip_count,
            audio_frames_submitted: self.audio_frames_submitted,
            gdk_runtime_initialized: self.gdk_runtime_initialized,
            qpc_ticks: self.qpc_ticks,
        }
    }

    pub fn restore(&mut self, snap: &HleStateSnapshot) {
        self.memory.restore(&snap.memory);
        self.video_flip_count = snap.video_flip_count;
        self.audio_frames_submitted = snap.audio_frames_submitted;
        self.gdk_runtime_initialized = snap.gdk_runtime_initialized;
        self.qpc_ticks = snap.qpc_ticks;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zf_abi::{CallingConvention, GuestRegsX64};

    #[test]
    fn test_wx_enforcement_and_memory_rw() {
        let mut mem = GuestMemoryArena::new(ConsolePlatform::XboxSeriesGdk);
        assert_eq!(
            mem.alloc(4096, PagePerms { read: true, write: true, exec: true }, "bad"),
            Err(HleError::WxViolation)
        );

        let va = mem.alloc(1024, PagePerms::RW, "heap").expect("alloc RW");
        mem.write_bytes(va, b"ZERO-FRONTIER").expect("write");
        assert_eq!(mem.read_bytes(va, 13).unwrap(), b"ZERO-FRONTIER");
    }

    #[test]
    fn test_vfs_blocks_directory_traversal() {
        let vfs = SandboxedVfs::new("/sandbox/title");
        assert!(vfs.resolve_guest_path("/app0/shaders/main.sb").is_ok());
        assert!(vfs.resolve_guest_path("G:\\assets\\world.pak").is_ok());
        assert!(matches!(
            vfs.resolve_guest_path("/app0/../../etc/passwd"),
            Err(HleError::PathTraversalBlocked(_))
        ));
    }

    #[test]
    fn test_gdk_and_orbis_hle_dispatch() {
        let mut gdk = HleKernel::new(ConsolePlatform::XboxSeriesGdk, "/tmp/gdk");
        let regs = GuestRegsX64 {
            rdx: 65536,
            ..Default::default()
        };
        let frame = CanonicalCallFrame::from_guest_call(CallingConvention::MicrosoftX64, &regs, &[]);
        assert_eq!(
            gdk.dispatch_import("xgameruntime.dll", "XGameRuntimeInitialize", &frame),
            Ok(0)
        );
        assert!(gdk.gdk_runtime_initialized);
        let alloc_va = gdk
            .dispatch_import("kernelx.dll", "VirtualAlloc", &frame)
            .expect("VirtualAlloc");
        assert!(alloc_va >= 0x0000_0200_0000_0000);

        let mut orbis = HleKernel::new(ConsolePlatform::PlayStationOrbis, "/tmp/orbis");
        assert_eq!(
            orbis.dispatch_import("libSceVideoOut", "sceVideoOutSubmitFlip", &frame),
            Ok(0)
        );
        assert_eq!(orbis.video_flip_count, 1);
    }
}
