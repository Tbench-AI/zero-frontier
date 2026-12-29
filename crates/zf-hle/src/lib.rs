//! `zf-hle`: Clean-Room Multi-Console High-Level OS, VFS File Descriptor & Snapshot Subsystem.
//!
//! Provides:
//! 1. **`GuestMemoryArena`** — Page-aligned guest virtual memory manager enforcing W^X (`Write XOR Execute`)
//!    with 16 KiB / 64 KiB console allocation granularity and binary snapshot serialization.
//! 2. **`SandboxedVfs`** — Traversal-proof virtual file system mapping `/app0`, `/data`, `G:\`, `T:\`
//!    strictly inside the user's title directory, with in-memory virtual overlays & open file descriptors.
//! 3. **`HleKernel`** — Cross-platform module & syscall dispatcher handling Xbox Series GDK imports
//!    (`xgameruntime.dll`, `kernelx.dll`, `d3d12_xs.dll`, `xinput1_4.dll`) and PlayStation Orbis/Prospero
//!    exports/syscalls (`libkernel`, `libSceVideoOut`, `libSceAgcDriver`, `libScePad`, `libSceAudioOut`).

use std::collections::BTreeMap;
use std::fs;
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
    pub const RW: Self = Self {
        read: true,
        write: true,
        exec: false,
    };
    pub const RX: Self = Self {
        read: true,
        write: false,
        exec: true,
    };
    pub const RO: Self = Self {
        read: true,
        write: false,
        exec: false,
    };

    pub fn is_wx_violating(self) -> bool {
        self.write && self.exec
    }

    pub fn to_bits(self) -> u8 {
        u8::from(self.read) | (u8::from(self.write) << 1) | (u8::from(self.exec) << 2)
    }

    pub fn from_bits(bits: u8) -> Result<Self, &'static str> {
        let p = Self {
            read: (bits & 1) != 0,
            write: (bits & 2) != 0,
            exec: (bits & 4) != 0,
        };
        if p.is_wx_violating() {
            Err("corrupt save-state: W^X violating page permission")
        } else {
            Ok(p)
        }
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
    FileNotFound(String),
    UnimplementedImport(String),
}

#[derive(Debug, Clone)]
pub struct OpenVfsFile {
    pub guest_path: String,
    pub data: Vec<u8>,
    pub cursor: usize,
}

#[derive(Debug, Clone)]
pub struct MemorySnapshot {
    pub next_alloc_va: u64,
    pub regions: BTreeMap<u64, MappedRegion>,
}

#[derive(Debug, Clone)]
pub struct HleStateSnapshot {
    pub memory: MemorySnapshot,
    pub video_flip_count: u64,
    pub audio_frames_submitted: u64,
    pub gdk_runtime_initialized: bool,
    pub qpc_ticks: u64,
    pub open_files: BTreeMap<u64, OpenVfsFile>,
    pub next_fd: u64,
    pub vfs_ops_count: u64,
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_bytes(out: &mut Vec<u8>, b: &[u8]) {
    push_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}

fn take_u8(cur: &mut &[u8]) -> Result<u8, &'static str> {
    if cur.is_empty() {
        return Err("truncated save-state u8");
    }
    let v = cur[0];
    *cur = &cur[1..];
    Ok(v)
}

fn take_u32(cur: &mut &[u8]) -> Result<u32, &'static str> {
    if cur.len() < 4 {
        return Err("truncated save-state u32");
    }
    let v = u32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
    *cur = &cur[4..];
    Ok(v)
}

fn take_u64(cur: &mut &[u8]) -> Result<u64, &'static str> {
    if cur.len() < 8 {
        return Err("truncated save-state u64");
    }
    let v = u64::from_le_bytes([
        cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6], cur[7],
    ]);
    *cur = &cur[8..];
    Ok(v)
}

fn take_vec(cur: &mut &[u8], max_cap: usize) -> Result<Vec<u8>, &'static str> {
    let len = take_u32(cur)? as usize;
    if len > max_cap || cur.len() < len {
        return Err("save-state byte slice exceeds bounds");
    }
    let out = cur[..len].to_vec();
    *cur = &cur[len..];
    Ok(out)
}

impl HleStateSnapshot {
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        push_u64(out, self.memory.next_alloc_va);
        push_u32(out, self.memory.regions.len() as u32);
        for reg in self.memory.regions.values() {
            push_u64(out, reg.base_va);
            push_u32(out, reg.size as u32);
            out.push(reg.perms.to_bits());
            push_bytes(out, reg.label.as_bytes());
            push_bytes(out, &reg.data);
        }
        push_u64(out, self.video_flip_count);
        push_u64(out, self.audio_frames_submitted);
        out.push(u8::from(self.gdk_runtime_initialized));
        push_u64(out, self.qpc_ticks);
        push_u64(out, self.next_fd);
        push_u64(out, self.vfs_ops_count);
        push_u32(out, self.open_files.len() as u32);
        for (&fd, f) in &self.open_files {
            push_u64(out, fd);
            push_bytes(out, f.guest_path.as_bytes());
            push_bytes(out, &f.data);
            push_u32(out, f.cursor as u32);
        }
    }

    pub fn decode_from(cur: &mut &[u8]) -> Result<Self, &'static str> {
        let next_alloc_va = take_u64(cur)?;
        let reg_count = take_u32(cur)? as usize;
        if reg_count > 1024 {
            return Err("too many mapped regions in save-state");
        }
        let mut regions = BTreeMap::new();
        for _ in 0..reg_count {
            let base_va = take_u64(cur)?;
            let size = take_u32(cur)? as usize;
            let perms = PagePerms::from_bits(take_u8(cur)?)?;
            let label_bytes = take_vec(cur, 4096)?;
            let label = String::from_utf8(label_bytes).map_err(|_| "invalid utf8 region label")?;
            let data = take_vec(cur, 64 * 1024 * 1024)?;
            if data.len() != size {
                return Err("region size mismatch in save-state");
            }
            regions.insert(
                base_va,
                MappedRegion {
                    base_va,
                    size,
                    perms,
                    label,
                    data,
                },
            );
        }
        let video_flip_count = take_u64(cur)?;
        let audio_frames_submitted = take_u64(cur)?;
        let gdk_runtime_initialized = take_u8(cur)? != 0;
        let qpc_ticks = take_u64(cur)?;
        let next_fd = take_u64(cur)?;
        let vfs_ops_count = take_u64(cur)?;
        let file_count = take_u32(cur)? as usize;
        if file_count > 512 {
            return Err("too many open VFS handles in save-state");
        }
        let mut open_files = BTreeMap::new();
        for _ in 0..file_count {
            let fd = take_u64(cur)?;
            let gp = String::from_utf8(take_vec(cur, 4096)?).map_err(|_| "invalid utf8 vfs path")?;
            let data = take_vec(cur, 32 * 1024 * 1024)?;
            let cursor = (take_u32(cur)? as usize).min(data.len());
            open_files.insert(
                fd,
                OpenVfsFile {
                    guest_path: gp,
                    data,
                    cursor,
                },
            );
        }
        Ok(Self {
            memory: MemorySnapshot {
                next_alloc_va,
                regions,
            },
            video_flip_count,
            audio_frames_submitted,
            gdk_runtime_initialized,
            qpc_ticks,
            open_files,
            next_fd,
            vfs_ops_count,
        })
    }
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

    pub fn alloc(
        &mut self,
        size: usize,
        perms: PagePerms,
        label: impl Into<String>,
    ) -> Result<u64, HleError> {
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

    /// Reads a NUL-terminated UTF-8 guest string up to `max_len` bytes from readable guest RAM.
    pub fn read_c_string(&self, va: u64, max_len: usize) -> Result<String, HleError> {
        let (_, region) = self
            .regions
            .range(..=va)
            .next_back()
            .ok_or(HleError::AccessViolation(va))?;
        let off = (va - region.base_va) as usize;
        if !region.perms.read || off >= region.size {
            return Err(HleError::AccessViolation(va));
        }
        let avail = (region.size - off).min(max_len);
        let window = &region.data[off..off + avail];
        let end = window.iter().position(|&b| b == 0).unwrap_or(avail);
        Ok(String::from_utf8_lossy(&window[..end]).into_owned())
    }

    pub fn is_executable_va(&self, va: u64) -> bool {
        let Some((_, region)) = self.regions.range(..=va).next_back() else {
            return false;
        };
        let off = (va - region.base_va) as usize;
        region.perms.exec && off < region.size
    }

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

    pub fn set_root(&mut self, root: impl Into<PathBuf>) {
        self.root = root.into();
    }

    pub fn normalize_rel_key(guest_path: &str) -> Result<String, HleError> {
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

        let mut parts = Vec::new();
        for comp in Path::new(stripped).components() {
            match comp {
                Component::Normal(seg) => parts.push(seg.to_string_lossy().into_owned()),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(HleError::PathTraversalBlocked(guest_path.to_string()));
                }
            }
        }
        Ok(parts.join("/"))
    }

    pub fn resolve_guest_path(&self, guest_path: &str) -> Result<PathBuf, HleError> {
        let rel = Self::normalize_rel_key(guest_path)?;
        let mut out = self.root.clone();
        for seg in rel.split('/').filter(|s| !s.is_empty()) {
            out.push(seg);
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
    pub vfs_ops_count: u64,
    qpc_ticks: u64,
    virtual_files: BTreeMap<String, Vec<u8>>,
    open_files: BTreeMap<u64, OpenVfsFile>,
    next_fd: u64,
}

impl HleKernel {
    pub fn new(platform: ConsolePlatform, title_root: impl Into<PathBuf>) -> Self {
        let mut virtual_files = BTreeMap::new();
        virtual_files.insert(
            "zf_sdk_manifest.txt".to_string(),
            b"Zero-Frontier Clean-Room Console SDK v0.4.0\n".to_vec(),
        );
        Self {
            platform,
            memory: GuestMemoryArena::new(platform),
            vfs: SandboxedVfs::new(title_root),
            pad: UnifiedPadState::default(),
            video_flip_count: 0,
            audio_frames_submitted: 0,
            gdk_runtime_initialized: false,
            vfs_ops_count: 0,
            qpc_ticks: 1_000_000,
            virtual_files,
            open_files: BTreeMap::new(),
            next_fd: 0x100,
        }
    }

    /// Mounts an in-memory read-only asset inside `/app0/...` or `G:\...` for deterministic guest testing.
    pub fn mount_virtual_file(&mut self, guest_path: &str, data: Vec<u8>) -> Result<(), HleError> {
        let key = SandboxedVfs::normalize_rel_key(guest_path)?;
        self.virtual_files.insert(key, data);
        Ok(())
    }

    /// Opens a guest file strictly inside the sandboxed VFS root (or mounted virtual overlay).
    pub fn vfs_open_read(&mut self, guest_path: &str) -> Result<u64, HleError> {
        let key = SandboxedVfs::normalize_rel_key(guest_path)?;
        let host_path = self.vfs.resolve_guest_path(guest_path)?;
        let data = if let Some(v) = self.virtual_files.get(&key) {
            v.clone()
        } else {
            fs::read(&host_path).map_err(|_| HleError::FileNotFound(guest_path.to_string()))?
        };
        let fd = self.next_fd;
        self.next_fd += 1;
        self.vfs_ops_count += 1;
        self.open_files.insert(
            fd,
            OpenVfsFile {
                guest_path: key,
                data,
                cursor: 0,
            },
        );
        Ok(fd)
    }

    pub fn vfs_read(&mut self, fd: u64, max_bytes: usize) -> Option<Vec<u8>> {
        let file = self.open_files.get_mut(&fd)?;
        let end = file.cursor.saturating_add(max_bytes).min(file.data.len());
        let chunk = file.data[file.cursor..end].to_vec();
        file.cursor = end;
        self.vfs_ops_count += 1;
        Some(chunk)
    }

    pub fn vfs_size(&self, fd: u64) -> Option<u64> {
        self.open_files.get(&fd).map(|f| f.data.len() as u64)
    }

    pub fn vfs_close(&mut self, fd: u64) -> bool {
        let removed = self.open_files.remove(&fd).is_some();
        if removed {
            self.vfs_ops_count += 1;
        }
        removed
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
                Ok(0)
            }
            ("kernelx.dll", "VirtualAlloc") => {
                let size = frame.args[1] as usize;
                match self
                    .memory
                    .alloc(size.max(4096), PagePerms::RW, "kernelx!VirtualAlloc")
                {
                    Ok(va) => Ok(va),
                    Err(_) => Ok(0),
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
                Ok(1)
            }
            ("kernelx.dll", "CreateFileA") => {
                let path_va = frame.args[0];
                let Ok(guest_path) = self.memory.read_c_string(path_va, 512) else {
                    return Ok(u64::MAX); // INVALID_HANDLE_VALUE
                };
                match self.vfs_open_read(&guest_path) {
                    Ok(fd) => Ok(fd),
                    Err(_) => Ok(u64::MAX),
                }
            }
            ("kernelx.dll", "ReadFile") => {
                // BOOL ReadFile(HANDLE hFile, LPVOID lpBuffer, DWORD nBytes, LPDWORD lpBytesRead, ...)
                let fd = frame.args[0];
                let dst_va = frame.args[1];
                let count = (frame.args[2] as usize).min(16 * 1024 * 1024);
                let bytes_read_va = frame.args[3];
                let Some(chunk) = self.vfs_read(fd, count) else {
                    return Ok(0);
                };
                if dst_va != 0 && self.memory.write_bytes(dst_va, &chunk).is_err() {
                    return Ok(0);
                }
                if bytes_read_va != 0 {
                    let _ = self
                        .memory
                        .write_bytes(bytes_read_va, &(chunk.len() as u32).to_le_bytes());
                }
                Ok(1)
            }
            ("kernelx.dll", "GetFileSizeEx") => {
                let fd = frame.args[0];
                let out_va = frame.args[1];
                let Some(sz) = self.vfs_size(fd) else {
                    return Ok(0);
                };
                if out_va != 0 && self.memory.write_bytes(out_va, &sz.to_le_bytes()).is_err() {
                    return Ok(0);
                }
                Ok(1)
            }
            ("kernelx.dll", "CloseHandle") => Ok(u64::from(self.vfs_close(frame.args[0]))),
            ("d3d12_xs.dll", "D3D12CreateDevice") => Ok(0),
            ("d3d12_xs.dll", "D3D12Submit3DScene") => {
                self.video_flip_count += 1;
                Ok(0)
            }
            ("xinput1_4.dll", "XInputGetState") => {
                if frame.args[0] == 0 {
                    Ok(0)
                } else {
                    Ok(1167)
                }
            }

            // --- PlayStation Orbis / Prospero High-Level APIs ---
            ("libkernel", "sceKernelMapNamedFlexibleMemory") => {
                let len = frame.args[1] as usize;
                match self
                    .memory
                    .alloc(len.max(16384), PagePerms::RW, "sceKernelFlexibleMem")
                {
                    Ok(va) => {
                        let addr_slot = frame.args[0];
                        if addr_slot != 0 {
                            let _ = self.memory.write_bytes(addr_slot, &va.to_le_bytes());
                        }
                        Ok(0)
                    }
                    Err(_) => Err(-2147352564),
                }
            }
            ("libkernel", "sceKernelOpen") => {
                let Ok(path) = self.memory.read_c_string(frame.args[0], 512) else {
                    return Err(-2147352550);
                };
                self.vfs_open_read(&path).map_err(|_| -2147352574)
            }
            ("libkernel", "sceKernelRead") => {
                let fd = frame.args[0];
                let dst_va = frame.args[1];
                let count = (frame.args[2] as usize).min(16 * 1024 * 1024);
                let Some(chunk) = self.vfs_read(fd, count) else {
                    return Err(-2147352567);
                };
                if dst_va != 0 && self.memory.write_bytes(dst_va, &chunk).is_err() {
                    return Err(-2147352550);
                }
                Ok(chunk.len() as u64)
            }
            ("libkernel", "sceKernelClose") => {
                if self.vfs_close(frame.args[0]) {
                    Ok(0)
                } else {
                    Err(-2147352567)
                }
            }
            ("libSceVideoOut", "sceVideoOutOpen") => Ok(1),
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
            3 => {
                // sys_read(fd, buf, nbytes)
                let fd = frame.args[0];
                let dst_va = frame.args[1];
                let count = (frame.args[2] as usize).min(16 * 1024 * 1024);
                let chunk = self.vfs_read(fd, count).ok_or(9)?; // EBADF
                if dst_va != 0 {
                    self.memory.write_bytes(dst_va, &chunk).map_err(|_| 14)?; // EFAULT
                }
                Ok(chunk.len() as u64)
            }
            5 => {
                // sys_open(path_va, flags, mode)
                let path = self.memory.read_c_string(frame.args[0], 512).map_err(|_| 14)?;
                self.vfs_open_read(&path).map_err(|e| match e {
                    HleError::PathTraversalBlocked(_) => 13, // EACCES
                    _ => 2,                                  // ENOENT
                })
            }
            6 => {
                // sys_close(fd)
                if self.vfs_close(frame.args[0]) {
                    Ok(0)
                } else {
                    Err(9)
                }
            }
            20 => Ok(1001), // sys_getpid
            477 => {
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
                        HleError::WxViolation => 13,
                        _ => 12,
                    })
            }
            _ => Err(78),
        }
    }

    pub fn snapshot(&self) -> HleStateSnapshot {
        HleStateSnapshot {
            memory: self.memory.snapshot(),
            video_flip_count: self.video_flip_count,
            audio_frames_submitted: self.audio_frames_submitted,
            gdk_runtime_initialized: self.gdk_runtime_initialized,
            qpc_ticks: self.qpc_ticks,
            open_files: self.open_files.clone(),
            next_fd: self.next_fd,
            vfs_ops_count: self.vfs_ops_count,
        }
    }

    pub fn restore(&mut self, snap: &HleStateSnapshot) {
        self.memory.restore(&snap.memory);
        self.video_flip_count = snap.video_flip_count;
        self.audio_frames_submitted = snap.audio_frames_submitted;
        self.gdk_runtime_initialized = snap.gdk_runtime_initialized;
        self.qpc_ticks = snap.qpc_ticks;
        self.open_files = snap.open_files.clone();
        self.next_fd = snap.next_fd;
        self.vfs_ops_count = snap.vfs_ops_count;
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
            mem.alloc(
                4096,
                PagePerms {
                    read: true,
                    write: true,
                    exec: true
                },
                "bad"
            ),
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
    fn test_vfs_guest_file_open_read_and_snapshot_roundtrip() {
        let mut hle = HleKernel::new(ConsolePlatform::XboxSeriesGdk, ".");
        hle.mount_virtual_file("G:\\levels\\stage1.cfg", b"SPEED=740".to_vec())
            .unwrap();
        let scratch_va = hle.memory.alloc(4096, PagePerms::RW, "io_buf").unwrap();
        hle.memory
            .write_bytes(scratch_va, b"G:\\levels\\stage1.cfg\0")
            .unwrap();

        let open_frame = CanonicalCallFrame::from_guest_call(
            CallingConvention::MicrosoftX64,
            &GuestRegsX64 {
                rcx: scratch_va,
                ..Default::default()
            },
            &[],
        );
        let fd = hle
            .dispatch_import("kernelx.dll", "CreateFileA", &open_frame)
            .unwrap();
        assert_ne!(fd, u64::MAX);

        let snap = hle.snapshot();
        let mut blob = Vec::new();
        snap.encode_into(&mut blob);
        let decoded = HleStateSnapshot::decode_from(&mut &blob[..]).expect("decode snapshot");
        hle.restore(&decoded);

        let read_frame = CanonicalCallFrame::from_guest_call(
            CallingConvention::MicrosoftX64,
            &GuestRegsX64 {
                rcx: fd,
                rdx: scratch_va + 256,
                r8: 9,
                r9: scratch_va + 512,
                ..Default::default()
            },
            &[],
        );
        assert_eq!(
            hle.dispatch_import("kernelx.dll", "ReadFile", &read_frame),
            Ok(1)
        );
        assert_eq!(hle.memory.read_bytes(scratch_va + 256, 9).unwrap(), b"SPEED=740");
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
