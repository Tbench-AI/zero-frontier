//! `zf-cpu`: Clean-Room `x86_64` + `SSE2` User-Space Guest Execution Engine & Multi-Frame Console VM.
//!
//! Executes real unencrypted `x86_64` + `SSE2` (`XMM0..XMM15`, scalar & packed 4-lane SIMD) guest
//! machine code inside `HleKernel`'s `W^X` virtual memory:
//! - Enforces `PagePerms.exec` (`NX` bit) on every instruction fetch.
//! - Traps Windows/Xbox Series GDK `PE32+` Import Address Table (`IAT`) indirect calls
//!   (`CALL QWORD PTR [RIP + disp32]`) into `HleKernel::dispatch_import` via Microsoft x64 ABI.
//! - Traps PlayStation Orbis/Prospero `ELF64` `SYSCALL` (`0F 05`) instructions into
//!   `HleKernel` via System V FreeBSD AMD64 ABI (including sandboxed VFS `sys_open`/`sys_read`/`sys_close`).
//! - Provides `ConsoleSession` for stateful multi-frame console execution (60 FPS persistent guest RAM,
//!   portable `.zfsave` binary Save-State / Load-State serialization including TAA temporal history,
//!   sandboxed `--game-dir` VFS mounting, and booting external `.exe` / `.elf` ROM files).
//! - Includes clean-room `x86_64` + `SSE2` builders for both 2D and widescreen `160x96` `ZFTX`
//!   perspective-textured 3D Xbox Series GDK (`PE32+`) and PlayStation 5 Prospero (`ELF64`) games.

use std::collections::HashMap;
use std::path::PathBuf;

use zf_abi::{CallingConvention, CanonicalCallFrame, GuestRegsX64};
use zf_core::{ConsolePlatform, UnifiedPadState};
use zf_gpu::{
    rasterize_3d_scene, Camera3D, ConsoleGpuCommand, DesktopRenderGraph, GpuPipelineError,
    GuestFrameInputs, RenderHistorySnapshot, RenderedFrameOutput, Scene3DDesc, Vertex3D,
};
use zf_hle::{HleError, HleKernel, HleStateSnapshot, PagePerms};
use zf_loader::{parse_executable, BinaryFormat, LoadedImage, LoaderError};
use zf_shader::gfx10_asm;
use zf_zero_kernels::{encode_morton_sw4kb, AlignedBuffer};

pub const HLE_THUNK_BASE_VA: u64 = 0x0000_7FFF_0000_0000;
pub const RETURN_SENTINEL_VA: u64 = 0x0000_7FFE_DEAD_0000;
pub const ZF3D_SCENE_MAGIC: u32 = 0x3344_465A; // "ZF3D" (24-byte solid Vertex3D)
pub const ZFTX_SCENE_MAGIC: u32 = 0x5854_465A; // "ZFTX" (36-byte UV-textured Vertex3D)
pub const ZFSAVE_MAGIC: &[u8; 8] = b"ZFSAVE04";

const RFLAGS_CF: u64 = 1 << 0;
const RFLAGS_ZF: u64 = 1 << 6;
const RFLAGS_SF: u64 = 1 << 7;
const RFLAGS_OF: u64 = 1 << 11;

#[derive(Debug)]
pub enum CpuTrap {
    Loader(LoaderError),
    Hle(HleError),
    Gpu(GpuPipelineError),
    NxInstructionFetch(u64),
    UnsupportedOpcode { rip: u64, byte0: u8, byte1: u8 },
    InstructionBudgetExceeded(u64),
    MissingGuestFramebuffer,
    Malformed3DSceneHeader(u32),
}

impl From<LoaderError> for CpuTrap {
    fn from(e: LoaderError) -> Self {
        Self::Loader(e)
    }
}

impl From<HleError> for CpuTrap {
    fn from(e: HleError) -> Self {
        Self::Hle(e)
    }
}

impl From<GpuPipelineError> for CpuTrap {
    fn from(e: GpuPipelineError) -> Self {
        Self::Gpu(e)
    }
}

#[derive(Debug, Clone)]
pub struct GuestExecutionReport {
    pub platform: ConsolePlatform,
    pub entry_point_va: u64,
    pub instructions_executed: u64,
    pub hle_calls_dispatched: u64,
    pub vfs_ops_count: u64,
    pub exit_rax: u64,
    pub guest_framebuffer_va: u64,
    pub player_pos: (u32, u32),
    pub frame_number: u64,
    pub triangles_3d: usize,
    pub score: u32,
    pub audio_freq_hz: f32,
    pub last_xmm0: [f32; 4],
    pub mapped_regions: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum SubmittedFrameKind {
    None,
    Tiled2D { va: u64, width: usize, height: usize },
    Scene3D { va: u64, width: usize, height: usize },
}

/// User-space `x86_64` + `SSE2` execution context bound to an `HleKernel`.
pub struct GuestCpuX64 {
    pub regs: GuestRegsX64,
    pub xmm: [[f32; 4]; 16],
    pub instructions_executed: u64,
    pub hle_calls_dispatched: u64,
    pub thunks: HashMap<u64, (String, String)>,
    pub submitted_frame: SubmittedFrameKind,
}

impl Default for GuestCpuX64 {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestCpuX64 {
    pub fn new() -> Self {
        Self {
            regs: GuestRegsX64::default(),
            xmm: [[0.0; 4]; 16],
            instructions_executed: 0,
            hle_calls_dispatched: 0,
            thunks: HashMap::new(),
            submitted_frame: SubmittedFrameKind::None,
        }
    }

    fn get_reg(&self, idx: u8) -> u64 {
        match idx & 0x0F {
            0 => self.regs.rax,
            1 => self.regs.rcx,
            2 => self.regs.rdx,
            3 => self.regs.rbx,
            4 => self.regs.rsp,
            5 => self.regs.rbp,
            6 => self.regs.rsi,
            7 => self.regs.rdi,
            8 => self.regs.r8,
            9 => self.regs.r9,
            10 => self.regs.r10,
            11 => self.regs.r11,
            12 => self.regs.r12,
            13 => self.regs.r13,
            14 => self.regs.r14,
            _ => self.regs.r15,
        }
    }

    fn set_reg(&mut self, idx: u8, val: u64) {
        match idx & 0x0F {
            0 => self.regs.rax = val,
            1 => self.regs.rcx = val,
            2 => self.regs.rdx = val,
            3 => self.regs.rbx = val,
            4 => self.regs.rsp = val,
            5 => self.regs.rbp = val,
            6 => self.regs.rsi = val,
            7 => self.regs.rdi = val,
            8 => self.regs.r8 = val,
            9 => self.regs.r9 = val,
            10 => self.regs.r10 = val,
            11 => self.regs.r11 = val,
            12 => self.regs.r12 = val,
            13 => self.regs.r13 = val,
            14 => self.regs.r14 = val,
            _ => self.regs.r15 = val,
        }
    }

    fn update_flags_sub(&mut self, a: u64, b: u64, res: u64) {
        let mut f = self.regs.rflags & !(RFLAGS_CF | RFLAGS_ZF | RFLAGS_SF | RFLAGS_OF);
        if a < b {
            f |= RFLAGS_CF;
        }
        if res == 0 {
            f |= RFLAGS_ZF;
        }
        if (res as i64) < 0 {
            f |= RFLAGS_SF;
        }
        if (((a ^ b) & (a ^ res)) >> 63) != 0 {
            f |= RFLAGS_OF;
        }
        self.regs.rflags = f;
    }

    fn update_flags_logic(&mut self, res: u64) {
        let mut f = self.regs.rflags & !(RFLAGS_CF | RFLAGS_ZF | RFLAGS_SF | RFLAGS_OF);
        if res == 0 {
            f |= RFLAGS_ZF;
        }
        if (res as i64) < 0 {
            f |= RFLAGS_SF;
        }
        self.regs.rflags = f;
    }

    fn cond_holds(&self, cc: u8) -> bool {
        let zf = (self.regs.rflags & RFLAGS_ZF) != 0;
        let cf = (self.regs.rflags & RFLAGS_CF) != 0;
        let sf = (self.regs.rflags & RFLAGS_SF) != 0;
        let of = (self.regs.rflags & RFLAGS_OF) != 0;
        match cc & 0x0F {
            0x2 => cf,
            0x3 => !cf,
            0x4 => zf,
            0x5 => !zf,
            0x6 => cf || zf,
            0x7 => !cf && !zf,
            0xC => sf != of,
            0xD => sf == of,
            0xE => zf || (sf != of),
            0xF => !zf && (sf == of),
            _ => false,
        }
    }

    fn push_u64(&mut self, hle: &mut HleKernel, val: u64) -> Result<(), CpuTrap> {
        self.regs.rsp = self.regs.rsp.wrapping_sub(8);
        hle.memory.write_bytes(self.regs.rsp, &val.to_le_bytes())?;
        Ok(())
    }

    fn pop_u64(&mut self, hle: &HleKernel) -> Result<u64, CpuTrap> {
        let b = hle.memory.read_bytes(self.regs.rsp, 8)?;
        let val = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        self.regs.rsp = self.regs.rsp.wrapping_add(8);
        Ok(val)
    }

    /// Initializes guest stack, maps segments, installs PE32+ IAT thunks, and sets `RIP`.
    pub fn load_and_prepare(
        &mut self,
        hle: &mut HleKernel,
        raw_binary: &[u8],
    ) -> Result<(LoadedImage, u64), CpuTrap> {
        let img = parse_executable(raw_binary)?;
        hle.memory.map_loaded_image(&img, raw_binary)?;

        let stack_base = hle.memory.alloc(65536, PagePerms::RW, "guest_stack")?;
        let stack_top = stack_base + 65536 - 64;
        self.reset_entry_frame(hle, img.entry_point_va, stack_top, 0)?;

        if img.format == BinaryFormat::Pe64 {
            self.install_pe64_iat_thunks(hle, &img, raw_binary)?;
        }
        Ok((img, stack_top))
    }

    /// Resets `RIP` and `RSP` for a fresh frame entry invocation while keeping `GuestMemoryArena` intact.
    pub fn reset_entry_frame(
        &mut self,
        hle: &mut HleKernel,
        entry_va: u64,
        stack_top: u64,
        arg0_persist_va: u64,
    ) -> Result<(), CpuTrap> {
        self.instructions_executed = 0;
        self.hle_calls_dispatched = 0;
        self.submitted_frame = SubmittedFrameKind::None;
        self.regs = GuestRegsX64 {
            rsp: stack_top,
            rip: entry_va,
            rcx: arg0_persist_va,
            rdi: arg0_persist_va,
            ..Default::default()
        };
        self.push_u64(hle, RETURN_SENTINEL_VA)?;
        Ok(())
    }

    fn install_pe64_iat_thunks(
        &mut self,
        hle: &mut HleKernel,
        img: &LoadedImage,
        raw: &[u8],
    ) -> Result<(), CpuTrap> {
        if raw.len() < 0x100 {
            return Ok(());
        }
        let pe_off = u32::from_le_bytes([raw[0x3C], raw[0x3D], raw[0x3E], raw[0x3F]]) as usize;
        let opt_off = pe_off + 24;
        if opt_off + 128 > raw.len() {
            return Ok(());
        }
        let import_rva = u32::from_le_bytes([
            raw[opt_off + 120],
            raw[opt_off + 121],
            raw[opt_off + 122],
            raw[opt_off + 123],
        ]);
        if import_rva == 0 {
            return Ok(());
        }

        let import_va = img.image_base + (import_rva as u64);
        for seg in &img.segments {
            if import_va >= seg.virtual_addr && import_va < seg.virtual_addr + seg.virtual_size {
                let slice = &raw[seg.file_offset..seg.file_offset + seg.file_size];
                hle.memory.map_fixed(
                    seg.virtual_addr,
                    seg.virtual_size as usize,
                    PagePerms::RW,
                    format!("{}_bound_iat", seg.name),
                    slice,
                )?;
            }
        }

        let mut sym_cursor = 0usize;
        let mut desc_va = import_va;
        while let Ok(desc) = hle.memory.read_bytes(desc_va, 20).map(|b| b.to_vec()) {
            let ilt_rva = u32::from_le_bytes([desc[0], desc[1], desc[2], desc[3]]);
            let name_rva = u32::from_le_bytes([desc[12], desc[13], desc[14], desc[15]]);
            let iat_rva = u32::from_le_bytes([desc[16], desc[17], desc[18], desc[19]]);
            if ilt_rva == 0 && name_rva == 0 && iat_rva == 0 {
                break;
            }
            let mut slot_va = img.image_base + (iat_rva as u64);
            while let Ok(eb) = hle.memory.read_bytes(slot_va, 8).map(|b| b.to_vec()) {
                let entry =
                    u64::from_le_bytes([eb[0], eb[1], eb[2], eb[3], eb[4], eb[5], eb[6], eb[7]]);
                if entry == 0 {
                    break;
                }
                if let Some(imp) = img.imported_symbols.get(sym_cursor) {
                    let thunk_va = HLE_THUNK_BASE_VA + ((sym_cursor as u64) * 8);
                    self.thunks
                        .insert(thunk_va, (imp.module.clone(), imp.name.clone()));
                    hle.memory.write_bytes(slot_va, &thunk_va.to_le_bytes())?;
                    sym_cursor += 1;
                } else {
                    break;
                }
                slot_va += 8;
            }
            desc_va += 20;
        }
        Ok(())
    }

    fn write_pad_packet(&self, hle: &mut HleKernel, state_va: u64) -> Result<(), CpuTrap> {
        if state_va != 0 {
            let norm = hle.pad.normalized(0.08);
            let lx = (norm.left_stick.0 * 1000.0) as i32;
            let ly = (norm.left_stick.1 * 1000.0) as i32;
            let rx = (norm.right_stick.0 * 1000.0) as i32;
            let ry = (norm.right_stick.1 * 1000.0) as i32;
            let mut pkt = [0u8; 20];
            pkt[0..4].copy_from_slice(&norm.buttons_mask.to_le_bytes());
            pkt[4..8].copy_from_slice(&lx.to_le_bytes());
            pkt[8..12].copy_from_slice(&ly.to_le_bytes());
            pkt[12..16].copy_from_slice(&rx.to_le_bytes());
            pkt[16..20].copy_from_slice(&ry.to_le_bytes());
            hle.memory.write_bytes(state_va, &pkt)?;
        }
        Ok(())
    }

    fn dispatch_hle_call(
        &mut self,
        hle: &mut HleKernel,
        module: &str,
        symbol: &str,
    ) -> Result<(), CpuTrap> {
        self.hle_calls_dispatched += 1;
        let conv = CallingConvention::for_platform(hle.platform);
        let mut stack_words = [0u64; 6];
        for (i, slot) in stack_words.iter_mut().enumerate() {
            if let Ok(b) = hle
                .memory
                .read_bytes(self.regs.rsp.wrapping_add(8 + (i as u64) * 8), 8)
            {
                *slot = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            }
        }
        let frame = CanonicalCallFrame::from_guest_call(conv, &self.regs, &stack_words);

        let res = match (module, symbol) {
            ("xinput1_4.dll", "XInputGetState") => {
                self.write_pad_packet(hle, frame.args[1])?;
                Ok(0)
            }
            ("d3d12_xs.dll", "D3D12PresentTiledFrame") => {
                self.submitted_frame = SubmittedFrameKind::Tiled2D {
                    va: frame.args[0],
                    width: frame.args[1] as usize,
                    height: frame.args[2] as usize,
                };
                hle.video_flip_count += 1;
                Ok(0)
            }
            ("d3d12_xs.dll", "D3D12Submit3DScene") => {
                self.submitted_frame = SubmittedFrameKind::Scene3D {
                    va: frame.args[0],
                    width: frame.args[1] as usize,
                    height: frame.args[2] as usize,
                };
                hle.video_flip_count += 1;
                Ok(0)
            }
            _ => hle.dispatch_import(module, symbol, &frame),
        };
        frame.write_return(&mut self.regs, res);
        Ok(())
    }

    fn dispatch_syscall(&mut self, hle: &mut HleKernel) -> Result<(), CpuTrap> {
        self.hle_calls_dispatched += 1;
        let frame = CanonicalCallFrame::from_sysv_syscall(&self.regs);
        let res = match frame.syscall_or_ordinal {
            601 => {
                self.write_pad_packet(hle, frame.args[0])?;
                Ok(0)
            }
            602 => {
                self.submitted_frame = SubmittedFrameKind::Tiled2D {
                    va: frame.args[0],
                    width: frame.args[1] as usize,
                    height: frame.args[2] as usize,
                };
                hle.video_flip_count += 1;
                Ok(0)
            }
            603 => {
                self.submitted_frame = SubmittedFrameKind::Scene3D {
                    va: frame.args[0],
                    width: frame.args[1] as usize,
                    height: frame.args[2] as usize,
                };
                hle.video_flip_count += 1;
                Ok(0)
            }
            _ => hle.dispatch_freebsd_syscall(&frame),
        };
        frame.write_return(&mut self.regs, res);
        Ok(())
    }

    /// Executes guest `x86_64` + `SSE2` machine code until top-level `RET` or `max_steps`.
    pub fn run(&mut self, hle: &mut HleKernel, max_steps: u64) -> Result<u64, CpuTrap> {
        while self.regs.rip != RETURN_SENTINEL_VA {
            if self.instructions_executed >= max_steps {
                return Err(CpuTrap::InstructionBudgetExceeded(max_steps));
            }
            if let Some((module, symbol)) = self.thunks.get(&self.regs.rip).cloned() {
                self.dispatch_hle_call(hle, &module, &symbol)?;
                self.regs.rip = self.pop_u64(hle)?;
                continue;
            }
            let rip = self.regs.rip;
            if !hle.memory.is_executable_va(rip) {
                return Err(CpuTrap::NxInstructionFetch(rip));
            }
            let fetch = hle.memory.read_exec_window(rip, 15)?;
            self.step_one(hle, rip, &fetch)?;
            self.instructions_executed += 1;
        }
        Ok(self.regs.rax)
    }

    fn read_xmm_or_m32(&self, hle: &HleKernel, target: ModRmTarget) -> Result<f32, CpuTrap> {
        match target {
            ModRmTarget::Reg(rm) => Ok(self.xmm[(rm & 0x0F) as usize][0]),
            ModRmTarget::Mem(addr) => {
                let b = hle.memory.read_bytes(addr, 4)?;
                Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
        }
    }

    fn read_xmm_or_m128(&self, hle: &HleKernel, target: ModRmTarget) -> Result<[f32; 4], CpuTrap> {
        match target {
            ModRmTarget::Reg(rm) => Ok(self.xmm[(rm & 0x0F) as usize]),
            ModRmTarget::Mem(addr) => {
                let b = hle.memory.read_bytes(addr, 16)?;
                Ok([
                    read_f32_le(b, 0),
                    read_f32_le(b, 4),
                    read_f32_le(b, 8),
                    read_f32_le(b, 12),
                ])
            }
        }
    }

    fn step_one(&mut self, hle: &mut HleKernel, rip: u64, bytes: &[u8]) -> Result<(), CpuTrap> {
        let mut pos = 0usize;
        let mut rep_f3 = false;
        let mut rex_w = false;
        let mut rex_r = 0u8;
        let mut rex_x = 0u8;
        let mut rex_b = 0u8;

        if bytes.get(pos) == Some(&0xF3) {
            rep_f3 = true;
            pos += 1;
        }
        if let Some(&rex) = bytes.get(pos).filter(|&&b| (0x40..=0x4F).contains(&b)) {
            rex_w = (rex & 0x08) != 0;
            rex_r = (rex & 0x04) << 1;
            rex_x = (rex & 0x02) << 2;
            rex_b = (rex & 0x01) << 3;
            pos += 1;
        }

        let op = *bytes
            .get(pos)
            .ok_or(CpuTrap::UnsupportedOpcode { rip, byte0: 0, byte1: 0 })?;
        pos += 1;

        match op {
            0x90 => {
                self.regs.rip = rip + (pos as u64);
            }
            0x98 => {
                // CDQE (REX.W) or CWDE
                if rex_w {
                    self.regs.rax = ((self.regs.rax as u32) as i32 as i64) as u64;
                } else {
                    self.regs.rax = ((self.regs.rax as u16) as i16 as i32 as u32) as u64;
                }
                self.regs.rip = rip + (pos as u64);
            }
            0x99 => {
                // CQO (REX.W) or CDQ
                if rex_w {
                    self.regs.rdx = if (self.regs.rax as i64) < 0 {
                        u64::MAX
                    } else {
                        0
                    };
                } else {
                    self.regs.rdx = if ((self.regs.rax as u32) as i32) < 0 {
                        0xFFFF_FFFF
                    } else {
                        0
                    };
                }
                self.regs.rip = rip + (pos as u64);
            }
            0xC3 => {
                self.regs.rip = self.pop_u64(hle)?;
            }
            0xC9 => {
                self.regs.rsp = self.regs.rbp;
                let bp = self.pop_u64(hle)?;
                self.regs.rbp = bp;
                self.regs.rip = rip + (pos as u64);
            }
            0x50..=0x57 => {
                let reg = (op - 0x50) | rex_b;
                let val = self.get_reg(reg);
                self.regs.rip = rip + (pos as u64);
                self.push_u64(hle, val)?;
            }
            0x58..=0x5F => {
                let reg = (op - 0x58) | rex_b;
                let val = self.pop_u64(hle)?;
                self.set_reg(reg, val);
                self.regs.rip = rip + (pos as u64);
            }
            0x68 => {
                let s = &bytes[pos..pos + 4];
                let imm = (i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64) as u64;
                self.regs.rip = rip + (pos as u64) + 4;
                self.push_u64(hle, imm)?;
            }
            0x6A => {
                let imm = ((bytes[pos] as i8) as i64) as u64;
                self.regs.rip = rip + (pos as u64) + 1;
                self.push_u64(hle, imm)?;
            }
            0xB8..=0xBF => {
                let reg = (op - 0xB8) | rex_b;
                if rex_w {
                    let s = &bytes[pos..pos + 8];
                    let imm = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                    self.set_reg(reg, imm);
                    self.regs.rip = rip + (pos as u64) + 8;
                } else {
                    let s = &bytes[pos..pos + 4];
                    let imm = u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u64;
                    self.set_reg(reg, imm);
                    self.regs.rip = rip + (pos as u64) + 4;
                }
            }
            0xC7 => {
                let modrm = bytes[pos];
                let subop = (modrm >> 3) & 7;
                if subop != 0 {
                    return Err(CpuTrap::UnsupportedOpcode {
                        rip,
                        byte0: op,
                        byte1: modrm,
                    });
                }
                let (target, consumed) = self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                let imm_off = pos + consumed;
                let s = &bytes[imm_off..imm_off + 4];
                let imm32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                self.regs.rip = rip + (imm_off as u64) + 4;
                match target {
                    ModRmTarget::Reg(rm) => {
                        let v = if rex_w {
                            ((imm32 as i32) as i64) as u64
                        } else {
                            imm32 as u64
                        };
                        self.set_reg(rm, v);
                    }
                    ModRmTarget::Mem(addr) => {
                        if rex_w {
                            let v = ((imm32 as i32) as i64) as u64;
                            hle.memory.write_bytes(addr, &v.to_le_bytes())?;
                        } else {
                            hle.memory.write_bytes(addr, &imm32.to_le_bytes())?;
                        }
                    }
                }
            }
            0x85 => {
                let modrm = bytes[pos];
                let reg = ((modrm >> 3) & 7) | rex_r;
                let (target, consumed) = self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                self.regs.rip = rip + (pos as u64) + (consumed as u64);
                let lhs = match target {
                    ModRmTarget::Reg(rm) => self.get_reg(rm),
                    ModRmTarget::Mem(addr) => {
                        if rex_w {
                            let b = hle.memory.read_bytes(addr, 8)?;
                            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                        } else {
                            let b = hle.memory.read_bytes(addr, 4)?;
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64
                        }
                    }
                };
                let rhs = self.get_reg(reg);
                let res = if rex_w {
                    lhs & rhs
                } else {
                    ((lhs & rhs) as u32 as i32 as i64) as u64
                };
                self.update_flags_logic(res);
            }
            0x88 | 0x89 => {
                let modrm = bytes[pos];
                let reg = ((modrm >> 3) & 7) | rex_r;
                let (ea_or_reg, consumed) = self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                let src_val = self.get_reg(reg);
                self.regs.rip = rip + (pos as u64) + (consumed as u64);
                match ea_or_reg {
                    ModRmTarget::Reg(rm) => {
                        let v = if op == 0x88 {
                            (self.get_reg(rm) & !0xFF) | (src_val & 0xFF)
                        } else if rex_w {
                            src_val
                        } else {
                            src_val & 0xFFFF_FFFF
                        };
                        self.set_reg(rm, v);
                    }
                    ModRmTarget::Mem(addr) => {
                        if op == 0x88 {
                            hle.memory.write_bytes(addr, &[src_val as u8])?;
                        } else if rex_w {
                            hle.memory.write_bytes(addr, &src_val.to_le_bytes())?;
                        } else {
                            hle.memory.write_bytes(addr, &(src_val as u32).to_le_bytes())?;
                        }
                    }
                }
            }
            0x8B | 0x63 => {
                let modrm = bytes[pos];
                let reg = ((modrm >> 3) & 7) | rex_r;
                let (ea_or_reg, consumed) = self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                self.regs.rip = rip + (pos as u64) + (consumed as u64);
                let val = match ea_or_reg {
                    ModRmTarget::Reg(rm) => {
                        let raw = self.get_reg(rm);
                        if op == 0x63 {
                            ((raw as u32) as i32 as i64) as u64
                        } else if rex_w {
                            raw
                        } else {
                            raw & 0xFFFF_FFFF
                        }
                    }
                    ModRmTarget::Mem(addr) => {
                        if op == 0x63 {
                            let b = hle.memory.read_bytes(addr, 4)?;
                            (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64) as u64
                        } else if rex_w {
                            let b = hle.memory.read_bytes(addr, 8)?;
                            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                        } else {
                            let b = hle.memory.read_bytes(addr, 4)?;
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64
                        }
                    }
                };
                self.set_reg(reg, val);
            }
            0x8D => {
                let modrm = bytes[pos];
                let reg = ((modrm >> 3) & 7) | rex_r;
                let (ea_or_reg, consumed) = self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                self.regs.rip = rip + (pos as u64) + (consumed as u64);
                if let ModRmTarget::Mem(addr) = ea_or_reg {
                    self.set_reg(reg, if rex_w { addr } else { addr & 0xFFFF_FFFF });
                }
            }
            0x01 | 0x09 | 0x21 | 0x29 | 0x31 | 0x39 => {
                let modrm = bytes[pos];
                let reg = ((modrm >> 3) & 7) | rex_r;
                let (ModRmTarget::Reg(rm), consumed) =
                    self.decode_modrm(rip, bytes, pos, rex_x, rex_b)
                else {
                    return Err(CpuTrap::UnsupportedOpcode {
                        rip,
                        byte0: op,
                        byte1: modrm,
                    });
                };
                self.regs.rip = rip + (pos as u64) + (consumed as u64);
                let a = if rex_w {
                    self.get_reg(rm)
                } else {
                    self.get_reg(rm) & 0xFFFF_FFFF
                };
                let b = if rex_w {
                    self.get_reg(reg)
                } else {
                    self.get_reg(reg) & 0xFFFF_FFFF
                };
                match op {
                    0x01 => {
                        let r = a.wrapping_add(b);
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_logic(r);
                    }
                    0x29 => {
                        let r = a.wrapping_sub(b);
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_sub(a, b, r);
                    }
                    0x31 => {
                        let r = a ^ b;
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_logic(r);
                    }
                    0x21 => {
                        let r = a & b;
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_logic(r);
                    }
                    0x09 => {
                        let r = a | b;
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_logic(r);
                    }
                    _ => {
                        let r = a.wrapping_sub(b);
                        self.update_flags_sub(a, b, r);
                    }
                }
            }
            0x81 | 0x83 => {
                let modrm = bytes[pos];
                let subop = (modrm >> 3) & 7;
                let (target, consumed) = self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                let imm_off = pos + consumed;
                let (imm, imm_len) = if op == 0x83 {
                    (((bytes[imm_off] as i8) as i64) as u64, 1usize)
                } else {
                    let s = &bytes[imm_off..imm_off + 4];
                    (
                        (i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64) as u64,
                        4usize,
                    )
                };
                self.regs.rip = rip + (imm_off as u64) + (imm_len as u64);
                let a = match target {
                    ModRmTarget::Reg(rm) => {
                        if rex_w {
                            self.get_reg(rm)
                        } else {
                            self.get_reg(rm) & 0xFFFF_FFFF
                        }
                    }
                    ModRmTarget::Mem(addr) => {
                        if rex_w {
                            let b = hle.memory.read_bytes(addr, 8)?;
                            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                        } else {
                            let b = hle.memory.read_bytes(addr, 4)?;
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64
                        }
                    }
                };
                let b = if rex_w { imm } else { imm & 0xFFFF_FFFF };
                let write_back =
                    |cpu: &mut Self, hle_m: &mut HleKernel, val: u64| -> Result<(), CpuTrap> {
                        match target {
                            ModRmTarget::Reg(rm) => {
                                cpu.set_reg(rm, if rex_w { val } else { val & 0xFFFF_FFFF });
                            }
                            ModRmTarget::Mem(addr) => {
                                if rex_w {
                                    hle_m.memory.write_bytes(addr, &val.to_le_bytes())?;
                                } else {
                                    hle_m.memory.write_bytes(addr, &(val as u32).to_le_bytes())?;
                                }
                            }
                        }
                        Ok(())
                    };
                match subop {
                    0 => {
                        let r = a.wrapping_add(b);
                        write_back(self, hle, r)?;
                        self.update_flags_logic(r);
                    }
                    1 => {
                        let r = a | b;
                        write_back(self, hle, r)?;
                        self.update_flags_logic(r);
                    }
                    4 => {
                        let r = a & b;
                        write_back(self, hle, r)?;
                        self.update_flags_logic(r);
                    }
                    5 => {
                        let r = a.wrapping_sub(b);
                        write_back(self, hle, r)?;
                        self.update_flags_sub(a, b, r);
                    }
                    6 => {
                        let r = a ^ b;
                        write_back(self, hle, r)?;
                        self.update_flags_logic(r);
                    }
                    7 => {
                        let r = a.wrapping_sub(b);
                        self.update_flags_sub(a, b, r);
                    }
                    _ => {
                        return Err(CpuTrap::UnsupportedOpcode {
                            rip,
                            byte0: op,
                            byte1: modrm,
                        })
                    }
                }
            }
            0xC1 => {
                let modrm = bytes[pos];
                let subop = (modrm >> 3) & 7;
                let (ModRmTarget::Reg(rm), consumed) =
                    self.decode_modrm(rip, bytes, pos, rex_x, rex_b)
                else {
                    return Err(CpuTrap::UnsupportedOpcode {
                        rip,
                        byte0: op,
                        byte1: modrm,
                    });
                };
                let count = (bytes[pos + consumed] & 63) as u32;
                self.regs.rip = rip + (pos as u64) + (consumed as u64) + 1;
                let a = self.get_reg(rm);
                let r = match subop {
                    4 => a.wrapping_shl(count),
                    5 => a.wrapping_shr(count),
                    7 => ((a as i64).wrapping_shr(count)) as u64,
                    _ => {
                        return Err(CpuTrap::UnsupportedOpcode {
                            rip,
                            byte0: op,
                            byte1: modrm,
                        })
                    }
                };
                self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                self.update_flags_logic(r);
            }
            0xF7 => {
                // NOT (/2), NEG (/3), MUL (/4)
                let modrm = bytes[pos];
                let subop = (modrm >> 3) & 7;
                let (ModRmTarget::Reg(rm), consumed) =
                    self.decode_modrm(rip, bytes, pos, rex_x, rex_b)
                else {
                    return Err(CpuTrap::UnsupportedOpcode {
                        rip,
                        byte0: op,
                        byte1: modrm,
                    });
                };
                self.regs.rip = rip + (pos as u64) + (consumed as u64);
                let a = if rex_w {
                    self.get_reg(rm)
                } else {
                    self.get_reg(rm) & 0xFFFF_FFFF
                };
                match subop {
                    2 => {
                        let r = !a;
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                    }
                    3 => {
                        let r = 0u64.wrapping_sub(a);
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_sub(0, a, r);
                    }
                    4 => {
                        if rex_w {
                            let full = (self.regs.rax as u128) * (a as u128);
                            self.regs.rax = full as u64;
                            self.regs.rdx = (full >> 64) as u64;
                        } else {
                            let full = (self.regs.rax & 0xFFFF_FFFF) * a;
                            self.regs.rax = full & 0xFFFF_FFFF;
                            self.regs.rdx = (full >> 32) & 0xFFFF_FFFF;
                        }
                    }
                    _ => {
                        return Err(CpuTrap::UnsupportedOpcode {
                            rip,
                            byte0: op,
                            byte1: modrm,
                        })
                    }
                }
            }
            0x70..=0x7F => {
                let disp = (bytes[pos] as i8) as i64;
                let next_rip = rip + (pos as u64) + 1;
                self.regs.rip = if self.cond_holds(op - 0x70) {
                    (next_rip as i64).wrapping_add(disp) as u64
                } else {
                    next_rip
                };
            }
            0xEB => {
                let disp = (bytes[pos] as i8) as i64;
                let next_rip = rip + (pos as u64) + 1;
                self.regs.rip = (next_rip as i64).wrapping_add(disp) as u64;
            }
            0xE9 => {
                let s = &bytes[pos..pos + 4];
                let disp = i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64;
                let next_rip = rip + (pos as u64) + 4;
                self.regs.rip = (next_rip as i64).wrapping_add(disp) as u64;
            }
            0xE8 => {
                let s = &bytes[pos..pos + 4];
                let disp = i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64;
                let ret_rip = rip + (pos as u64) + 4;
                self.push_u64(hle, ret_rip)?;
                self.regs.rip = (ret_rip as i64).wrapping_add(disp) as u64;
            }
            0xFF => {
                let modrm = bytes[pos];
                let subop = (modrm >> 3) & 7;
                let (target, consumed) = self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                let next_rip = rip + (pos as u64) + (consumed as u64);
                match subop {
                    0 | 1 => {
                        match target {
                            ModRmTarget::Reg(rm) => {
                                let v = self.get_reg(rm);
                                let r = if subop == 0 {
                                    v.wrapping_add(1)
                                } else {
                                    v.wrapping_sub(1)
                                };
                                self.set_reg(rm, r);
                                self.update_flags_logic(r);
                            }
                            ModRmTarget::Mem(addr) => {
                                let b = hle.memory.read_bytes(addr, 4)?;
                                let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                                let r = if subop == 0 {
                                    v.wrapping_add(1)
                                } else {
                                    v.wrapping_sub(1)
                                };
                                hle.memory.write_bytes(addr, &r.to_le_bytes())?;
                                self.update_flags_logic(r as u64);
                            }
                        }
                        self.regs.rip = next_rip;
                    }
                    2 | 4 => {
                        let dst = match target {
                            ModRmTarget::Reg(rm) => self.get_reg(rm),
                            ModRmTarget::Mem(addr) => {
                                let b = hle.memory.read_bytes(addr, 8)?;
                                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                            }
                        };
                        if subop == 2 {
                            if let Some((module, symbol)) = self.thunks.get(&dst).cloned() {
                                self.push_u64(hle, next_rip)?;
                                self.dispatch_hle_call(hle, &module, &symbol)?;
                                self.regs.rip = self.pop_u64(hle)?;
                            } else {
                                self.push_u64(hle, next_rip)?;
                                self.regs.rip = dst;
                            }
                        } else {
                            self.regs.rip = dst;
                        }
                    }
                    _ => {
                        return Err(CpuTrap::UnsupportedOpcode {
                            rip,
                            byte0: op,
                            byte1: modrm,
                        })
                    }
                }
            }
            0x0F => {
                let op2 = bytes[pos];
                pos += 1;
                match op2 {
                    0x05 => {
                        let next_rip = rip + (pos as u64);
                        self.regs.rcx = next_rip;
                        self.regs.rip = next_rip;
                        self.dispatch_syscall(hle)?;
                    }
                    0x10 | 0x28 if !rep_f3 => {
                        // MOVUPS (10) / MOVAPS (28) xmm_reg, xmm_rm/m128
                        let modrm = bytes[pos];
                        let dst = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        self.xmm[dst] = self.read_xmm_or_m128(hle, target)?;
                    }
                    0x11 | 0x29 if !rep_f3 => {
                        // MOVUPS (11) / MOVAPS (29) xmm_rm/m128, xmm_reg
                        let modrm = bytes[pos];
                        let src = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let vec4 = self.xmm[src];
                        match target {
                            ModRmTarget::Reg(rm) => {
                                self.xmm[(rm & 0x0F) as usize] = vec4;
                            }
                            ModRmTarget::Mem(addr) => {
                                let mut raw = [0u8; 16];
                                for (i, lane) in vec4.iter().enumerate() {
                                    raw[i * 4..i * 4 + 4].copy_from_slice(&lane.to_le_bytes());
                                }
                                hle.memory.write_bytes(addr, &raw)?;
                            }
                        }
                    }
                    0x10 if rep_f3 => {
                        // MOVSS xmm_reg, xmm_rm/m32
                        let modrm = bytes[pos];
                        let dst = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        match target {
                            ModRmTarget::Reg(rm) => {
                                self.xmm[dst][0] = self.xmm[(rm & 0x0F) as usize][0];
                            }
                            ModRmTarget::Mem(addr) => {
                                let b = hle.memory.read_bytes(addr, 4)?;
                                self.xmm[dst] =
                                    [f32::from_le_bytes([b[0], b[1], b[2], b[3]]), 0.0, 0.0, 0.0];
                            }
                        }
                    }
                    0x11 if rep_f3 => {
                        // MOVSS xmm_rm/m32, xmm_reg
                        let modrm = bytes[pos];
                        let src = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let val = self.xmm[src][0];
                        match target {
                            ModRmTarget::Reg(rm) => {
                                self.xmm[(rm & 0x0F) as usize][0] = val;
                            }
                            ModRmTarget::Mem(addr) => {
                                hle.memory.write_bytes(addr, &val.to_le_bytes())?;
                            }
                        }
                    }
                    0x2A if rep_f3 => {
                        let modrm = bytes[pos];
                        let dst = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let f = match target {
                            ModRmTarget::Reg(rm) => {
                                let raw = self.get_reg(rm);
                                if rex_w {
                                    (raw as i64) as f32
                                } else {
                                    ((raw as u32) as i32) as f32
                                }
                            }
                            ModRmTarget::Mem(addr) => {
                                if rex_w {
                                    let b = hle.memory.read_bytes(addr, 8)?;
                                    (i64::from_le_bytes([
                                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                                    ])) as f32
                                } else {
                                    let b = hle.memory.read_bytes(addr, 4)?;
                                    (i32::from_le_bytes([b[0], b[1], b[2], b[3]])) as f32
                                }
                            }
                        };
                        self.xmm[dst][0] = f;
                    }
                    0x2C if rep_f3 => {
                        let modrm = bytes[pos];
                        let dst = ((modrm >> 3) & 7) | rex_r;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let f = self.read_xmm_or_m32(hle, target)?;
                        let iv = if rex_w {
                            (f as i64) as u64
                        } else {
                            ((f as i32) as u32) as u64
                        };
                        self.set_reg(dst, iv);
                    }
                    0x2E if !rep_f3 => {
                        let modrm = bytes[pos];
                        let lhs_reg = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let a = self.xmm[lhs_reg][0];
                        let b = self.read_xmm_or_m32(hle, target)?;
                        let mut f =
                            self.regs.rflags & !(RFLAGS_CF | RFLAGS_ZF | RFLAGS_SF | RFLAGS_OF);
                        if a.is_nan() || b.is_nan() {
                            f |= RFLAGS_ZF | RFLAGS_CF;
                        } else if a < b {
                            f |= RFLAGS_CF;
                        } else if a == b {
                            f |= RFLAGS_ZF;
                        }
                        self.regs.rflags = f;
                    }
                    0x51 => {
                        // SQRTSS (rep_f3) / SQRTPS (!rep_f3)
                        let modrm = bytes[pos];
                        let dst = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        if rep_f3 {
                            self.xmm[dst][0] = self.read_xmm_or_m32(hle, target)?.sqrt();
                        } else {
                            let v = self.read_xmm_or_m128(hle, target)?;
                            self.xmm[dst] = [v[0].sqrt(), v[1].sqrt(), v[2].sqrt(), v[3].sqrt()];
                        }
                    }
                    0x57 if !rep_f3 => {
                        let modrm = bytes[pos];
                        let dst = (((modrm >> 3) & 7) | rex_r) as usize;
                        let src_vec = {
                            let (target, consumed) =
                                self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                            self.regs.rip = rip + (pos as u64) + (consumed as u64);
                            self.read_xmm_or_m128(hle, target)?
                        };
                        for (d, s) in self.xmm[dst].iter_mut().zip(src_vec.iter()) {
                            *d = f32::from_bits(d.to_bits() ^ s.to_bits());
                        }
                    }
                    0x58 | 0x59 | 0x5C | 0x5D | 0x5E | 0x5F if rep_f3 => {
                        // ADDSS (58), MULSS (59), SUBSS (5C), MINSS (5D), DIVSS (5E), MAXSS (5F)
                        let modrm = bytes[pos];
                        let dst = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let rhs = self.read_xmm_or_m32(hle, target)?;
                        let lhs = self.xmm[dst][0];
                        self.xmm[dst][0] = match op2 {
                            0x58 => lhs + rhs,
                            0x59 => lhs * rhs,
                            0x5C => lhs - rhs,
                            0x5D => lhs.min(rhs),
                            0x5E => lhs / rhs,
                            _ => lhs.max(rhs),
                        };
                    }
                    0x58 | 0x59 | 0x5C | 0x5D | 0x5E | 0x5F if !rep_f3 => {
                        // Packed 4-lane SIMD: ADDPS (58), MULPS (59), SUBPS (5C), MINPS (5D), DIVPS (5E), MAXPS (5F)
                        let modrm = bytes[pos];
                        let dst = (((modrm >> 3) & 7) | rex_r) as usize;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let rhs = self.read_xmm_or_m128(hle, target)?;
                        for (lane, &r) in self.xmm[dst].iter_mut().zip(rhs.iter()) {
                            *lane = match op2 {
                                0x58 => *lane + r,
                                0x59 => *lane * r,
                                0x5C => *lane - r,
                                0x5D => (*lane).min(r),
                                0x5E => *lane / r,
                                _ => (*lane).max(r),
                            };
                        }
                    }
                    0x40..=0x4F => {
                        let modrm = bytes[pos];
                        let dst = ((modrm >> 3) & 7) | rex_r;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let val = match target {
                            ModRmTarget::Reg(rm) => self.get_reg(rm),
                            ModRmTarget::Mem(addr) => {
                                if rex_w {
                                    let b = hle.memory.read_bytes(addr, 8)?;
                                    u64::from_le_bytes([
                                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                                    ])
                                } else {
                                    let b = hle.memory.read_bytes(addr, 4)?;
                                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64
                                }
                            }
                        };
                        if self.cond_holds(op2 - 0x40) {
                            self.set_reg(dst, if rex_w { val } else { val & 0xFFFF_FFFF });
                        }
                    }
                    0x80..=0x8F => {
                        let s = &bytes[pos..pos + 4];
                        let disp = i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64;
                        let next_rip = rip + (pos as u64) + 4;
                        self.regs.rip = if self.cond_holds(op2 - 0x80) {
                            (next_rip as i64).wrapping_add(disp) as u64
                        } else {
                            next_rip
                        };
                    }
                    0x90..=0x9F => {
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let bit = u8::from(self.cond_holds(op2 - 0x90));
                        match target {
                            ModRmTarget::Reg(rm) => {
                                let cur = self.get_reg(rm);
                                self.set_reg(rm, (cur & !0xFF) | (bit as u64));
                            }
                            ModRmTarget::Mem(addr) => {
                                hle.memory.write_bytes(addr, &[bit])?;
                            }
                        }
                    }
                    0xAF => {
                        let modrm = bytes[pos];
                        let reg = ((modrm >> 3) & 7) | rex_r;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let rhs = match target {
                            ModRmTarget::Reg(rm) => self.get_reg(rm),
                            ModRmTarget::Mem(addr) => {
                                if rex_w {
                                    let b = hle.memory.read_bytes(addr, 8)?;
                                    u64::from_le_bytes([
                                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                                    ])
                                } else {
                                    let b = hle.memory.read_bytes(addr, 4)?;
                                    (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64) as u64
                                }
                            }
                        };
                        let prod = (self.get_reg(reg) as i64).wrapping_mul(rhs as i64) as u64;
                        self.set_reg(reg, if rex_w { prod } else { prod & 0xFFFF_FFFF });
                    }
                    0xB6 => {
                        let modrm = bytes[pos];
                        let reg = ((modrm >> 3) & 7) | rex_r;
                        let (target, consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_x, rex_b);
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let v = match target {
                            ModRmTarget::Reg(rm) => self.get_reg(rm) & 0xFF,
                            ModRmTarget::Mem(addr) => hle.memory.read_bytes(addr, 1)?[0] as u64,
                        };
                        self.set_reg(reg, v);
                    }
                    _ => {
                        return Err(CpuTrap::UnsupportedOpcode {
                            rip,
                            byte0: op,
                            byte1: op2,
                        })
                    }
                }
            }
            other => {
                let b1 = bytes.get(pos).copied().unwrap_or(0);
                return Err(CpuTrap::UnsupportedOpcode {
                    rip,
                    byte0: other,
                    byte1: b1,
                });
            }
        }
        Ok(())
    }

    fn decode_modrm(
        &self,
        rip: u64,
        bytes: &[u8],
        modrm_pos: usize,
        rex_x: u8,
        rex_b: u8,
    ) -> (ModRmTarget, usize) {
        let modrm = bytes[modrm_pos];
        let mod_bits = modrm >> 6;
        let rm_low = modrm & 7;
        let rm = rm_low | rex_b;

        if mod_bits == 3 {
            return (ModRmTarget::Reg(rm), 1);
        }

        if mod_bits == 0 && rm_low == 5 {
            let s = &bytes[modrm_pos + 1..modrm_pos + 5];
            let disp = i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64;
            let instr_end = rip + (modrm_pos as u64) + 5;
            let addr = (instr_end as i64).wrapping_add(disp) as u64;
            return (ModRmTarget::Mem(addr), 5);
        }

        let (base_addr, mut consumed) = if rm_low == 4 {
            let sib = bytes[modrm_pos + 1];
            let scale = 1u64 << (sib >> 6);
            let idx_low = (sib >> 3) & 7;
            let idx_reg = idx_low | rex_x;
            let base_reg = (sib & 7) | rex_b;
            let base = if mod_bits == 0 && (sib & 7) == 5 {
                0
            } else {
                self.get_reg(base_reg)
            };
            let index = if idx_low == 4 && rex_x == 0 {
                0
            } else {
                self.get_reg(idx_reg).wrapping_mul(scale)
            };
            (base.wrapping_add(index), 2usize)
        } else {
            (self.get_reg(rm), 1usize)
        };

        let addr = match mod_bits {
            0 => base_addr,
            1 => {
                let disp = (bytes[modrm_pos + consumed] as i8) as i64;
                consumed += 1;
                (base_addr as i64).wrapping_add(disp) as u64
            }
            _ => {
                let s = &bytes[modrm_pos + consumed..modrm_pos + consumed + 4];
                let disp = i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64;
                consumed += 4;
                (base_addr as i64).wrapping_add(disp) as u64
            }
        };
        (ModRmTarget::Mem(addr), consumed)
    }
}

enum ModRmTarget {
    Reg(u8),
    Mem(u64),
}

/// Complete Save-State snapshot of a running `ConsoleSession` (RAM + OS/VFS + XMM + TAA history).
#[derive(Debug, Clone)]
pub struct ConsoleStateSnapshot {
    pub hle: HleStateSnapshot,
    pub xmm: [[f32; 4]; 16],
    pub frame_number: u64,
    pub render_history: RenderHistorySnapshot,
}

impl ConsoleStateSnapshot {
    /// Serializes the full VM snapshot (guest RAM, W^X permissions, VFS handles, SSE2 XMM0..15,
    /// and TAA temporal history planes) into a portable `.zfsave` binary file.
    pub fn to_zfsave_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(131_072);
        out.extend_from_slice(ZFSAVE_MAGIC);
        out.extend_from_slice(&self.frame_number.to_le_bytes());
        for reg in &self.xmm {
            for lane in reg {
                out.extend_from_slice(&lane.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.render_history.presented_frames.to_le_bytes());
        match &self.render_history.history {
            None => out.push(0),
            Some((w, h, planes)) => {
                out.push(1);
                out.extend_from_slice(&(*w as u32).to_le_bytes());
                out.extend_from_slice(&(*h as u32).to_le_bytes());
                for p in planes {
                    out.extend_from_slice(&(p.len() as u32).to_le_bytes());
                    for &v in p {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        self.hle.encode_into(&mut out);
        out
    }

    /// Restores a `ConsoleStateSnapshot` from a `.zfsave` binary buffer with strict bounds checks.
    pub fn from_zfsave_bytes(raw: &[u8]) -> Result<Self, &'static str> {
        if raw.len() < 8 + 8 + 256 + 9 || &raw[..8] != ZFSAVE_MAGIC {
            return Err("invalid or unsupported .zfsave header magic");
        }
        let mut cur = &raw[8..];
        let frame_number = take_u64_le(&mut cur)?;
        let mut xmm = [[0.0f32; 4]; 16];
        for reg in &mut xmm {
            for lane in reg {
                *lane = f32::from_bits(take_u32_le(&mut cur)?);
            }
        }
        let presented_frames = take_u64_le(&mut cur)?;
        if cur.is_empty() {
            return Err("truncated .zfsave render history tag");
        }
        let has_hist = cur[0];
        cur = &cur[1..];
        let history = if has_hist == 0 {
            None
        } else {
            let w = take_u32_le(&mut cur)? as usize;
            let h = take_u32_le(&mut cur)? as usize;
            let expected = w.checked_mul(h).ok_or("corrupt .zfsave history dimensions")?;
            if expected > 4_194_304 {
                return Err(".zfsave TAA history exceeds 4M pixel safety bound");
            }
            let mut planes = [Vec::new(), Vec::new(), Vec::new()];
            for p in &mut planes {
                let len = take_u32_le(&mut cur)? as usize;
                if len != expected || cur.len() < len * 4 {
                    return Err("corrupt .zfsave TAA plane length");
                }
                let mut buf = Vec::with_capacity(len);
                for _ in 0..len {
                    buf.push(f32::from_bits(take_u32_le(&mut cur)?));
                }
                *p = buf;
            }
            Some((w, h, planes))
        };
        let hle = HleStateSnapshot::decode_from(&mut cur)?;
        if !cur.is_empty() {
            return Err("unexpected trailing bytes in .zfsave payload");
        }
        Ok(Self {
            hle,
            xmm,
            frame_number,
            render_history: RenderHistorySnapshot {
                presented_frames,
                history,
            },
        })
    }
}

fn take_u32_le(cur: &mut &[u8]) -> Result<u32, &'static str> {
    if cur.len() < 4 {
        return Err("truncated .zfsave u32");
    }
    let v = u32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
    *cur = &cur[4..];
    Ok(v)
}

fn take_u64_le(cur: &mut &[u8]) -> Result<u64, &'static str> {
    if cur.len() < 8 {
        return Err("truncated .zfsave u64");
    }
    let v = u64::from_le_bytes([
        cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6], cur[7],
    ]);
    *cur = &cur[8..];
    Ok(v)
}

/// Persistent multi-frame Console Emulator Virtual Machine capable of running both built-in
/// and user-loaded `.exe` (Xbox Series GDK `PE32+`) and `.elf` (PS4 `Orbis` / PS5 `Prospero`) ROMs.
pub struct ConsoleSession {
    raw_rom: Vec<u8>,
    title_root: PathBuf,
    pub image: LoadedImage,
    pub hle: HleKernel,
    pub cpu: GuestCpuX64,
    pub render_graph: DesktopRenderGraph,
    stack_top: u64,
    persist_va: u64,
    pub frame_number: u64,
}

impl ConsoleSession {
    pub fn from_rom_bytes(raw_rom: Vec<u8>) -> Result<Self, CpuTrap> {
        Self::from_rom_bytes_with_root(raw_rom, ".")
    }

    pub fn from_rom_bytes_with_root(
        raw_rom: Vec<u8>,
        title_root: impl Into<PathBuf>,
    ) -> Result<Self, CpuTrap> {
        let root = title_root.into();
        let preview = parse_executable(&raw_rom)?;
        let mut hle = HleKernel::new(preview.platform, root.clone());
        let mut cpu = GuestCpuX64::new();
        let (image, stack_top) = cpu.load_and_prepare(&mut hle, &raw_rom)?;
        let persist_va = hle
            .memory
            .alloc(65536, PagePerms::RW, "persistent_game_ram")?;
        let render_graph = DesktopRenderGraph::new(image.platform);
        Ok(Self {
            raw_rom,
            title_root: root,
            image,
            hle,
            cpu,
            render_graph,
            stack_top,
            persist_va,
            frame_number: 0,
        })
    }

    pub fn reset(&mut self) -> Result<(), CpuTrap> {
        let fresh = Self::from_rom_bytes_with_root(self.raw_rom.clone(), self.title_root.clone())?;
        *self = fresh;
        Ok(())
    }

    pub fn save_state(&self) -> ConsoleStateSnapshot {
        ConsoleStateSnapshot {
            hle: self.hle.snapshot(),
            xmm: self.cpu.xmm,
            frame_number: self.frame_number,
            render_history: self.render_graph.snapshot_history(),
        }
    }

    pub fn load_state(&mut self, snap: &ConsoleStateSnapshot) {
        self.hle.restore(&snap.hle);
        self.cpu.xmm = snap.xmm;
        self.frame_number = snap.frame_number;
        self.render_graph.restore_history(&snap.render_history);
    }

    /// Executes one full console frame with default `taa_alpha = 0.72` temporal anti-aliasing.
    pub fn step_frame(
        &mut self,
        pad: UnifiedPadState,
        exposure: f32,
        warp_dt: f32,
        sharpness: f32,
    ) -> Result<(GuestExecutionReport, RenderedFrameOutput), CpuTrap> {
        self.step_frame_with_options(pad, exposure, warp_dt, 0.72, sharpness)
    }

    /// Executes one full console frame inside the persistent `W^X` guest address space with explicit TAA blend weight.
    pub fn step_frame_with_options(
        &mut self,
        pad: UnifiedPadState,
        exposure: f32,
        warp_dt: f32,
        taa_alpha: f32,
        sharpness: f32,
    ) -> Result<(GuestExecutionReport, RenderedFrameOutput), CpuTrap> {
        self.hle.pad = pad;
        self.cpu.reset_entry_frame(
            &mut self.hle,
            self.image.entry_point_va,
            self.stack_top,
            self.persist_va,
        )?;
        let exit_rax = self.cpu.run(&mut self.hle, 350_000)?;
        self.frame_number += 1;

        render_submitted_guest_frame(
            &self.image,
            &self.hle,
            &self.cpu,
            &mut self.render_graph,
            FrameRenderParams {
                pad,
                exit_rax,
                frame_number: self.frame_number,
                exposure,
                warp_dt,
                taa_alpha,
                sharpness,
            },
        )
    }
}

struct FrameRenderParams {
    pad: UnifiedPadState,
    exit_rax: u64,
    frame_number: u64,
    exposure: f32,
    warp_dt: f32,
    taa_alpha: f32,
    sharpness: f32,
}

fn read_f32_le(slice: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

fn read_u32_le(slice: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

fn render_submitted_guest_frame(
    img: &LoadedImage,
    hle: &HleKernel,
    cpu: &GuestCpuX64,
    graph: &mut DesktopRenderGraph,
    params: FrameRenderParams,
) -> Result<(GuestExecutionReport, RenderedFrameOutput), CpuTrap> {
    let is_xbox = img.platform == ConsolePlatform::XboxSeriesGdk;
    let (inputs, fb_va, player_pos, triangles_3d, score, audio_freq_hz) = match cpu.submitted_frame {
        SubmittedFrameKind::None => return Err(CpuTrap::MissingGuestFramebuffer),
        SubmittedFrameKind::Tiled2D { va, width, height } => {
            if va == 0 || width < 16 || height < 16 {
                return Err(CpuTrap::MissingGuestFramebuffer);
            }
            let pixels = width * height;
            let raw_fb = hle.memory.read_bytes(va, pixels)?.to_vec();
            let hdr_pos = hle.memory.read_bytes(va + 0x1000, 8)?;
            let px = read_u32_le(hdr_pos, 0);
            let py = read_u32_le(hdr_pos, 4);

            let mut lin_r = vec![0.0f32; pixels];
            let mut lin_g = vec![0.0f32; pixels];
            let mut lin_b = vec![0.0f32; pixels];

            for (i, &intensity_u8) in raw_fb.iter().enumerate() {
                let v = (intensity_u8 as f32) / 255.0;
                if v > 0.85 {
                    if is_xbox {
                        lin_r[i] = 0.6 * v;
                        lin_g[i] = 4.8 * v;
                        lin_b[i] = 0.9 * v;
                    } else {
                        lin_r[i] = 0.7 * v;
                        lin_g[i] = 2.2 * v;
                        lin_b[i] = 5.2 * v;
                    }
                } else if is_xbox {
                    lin_r[i] = 0.08 + 0.30 * v;
                    lin_g[i] = 0.22 + 0.95 * v;
                    lin_b[i] = 0.14 + 0.45 * v;
                } else {
                    lin_r[i] = 0.10 + 0.35 * v;
                    lin_g[i] = 0.16 + 0.65 * v;
                    lin_b[i] = 0.35 + 1.15 * v;
                }
            }

            let audio_frames = 512usize;
            let mut audio_bed = AlignedBuffer::<f32>::zeroed(audio_frames * 4);
            let freq = if params.pad.buttons_mask != 0 {
                659.25f32
            } else {
                440.0f32
            };
            for (f, ch) in audio_bed.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let t = (f as f32) / 48_000.0;
                let wave = (t * freq * std::f32::consts::TAU).sin() * 0.5;
                ch[0] = wave;
                ch[1] = wave;
                ch[2] = wave * 0.5;
                ch[3] = wave * 0.25;
            }

            let inp = GuestFrameInputs {
                width,
                height,
                tiled_hdr_rgb: [
                    encode_morton_sw4kb(height, width, &lin_r),
                    encode_morton_sw4kb(height, width, &lin_g),
                    encode_morton_sw4kb(height, width, &lin_b),
                ],
                motion_vx: AlignedBuffer::from_slice(&vec![params.pad.left_stick.0; pixels]),
                motion_vy: AlignedBuffer::from_slice(&vec![params.pad.left_stick.1; pixels]),
                audio_frames,
                audio_bed_4ch: audio_bed,
            };
            (inp, va, (px, py), 0usize, 0u32, freq)
        }
        SubmittedFrameKind::Scene3D { va, width, height } => {
            if va == 0 || width < 16 || height < 16 {
                return Err(CpuTrap::MissingGuestFramebuffer);
            }
            let head = hle.memory.read_bytes(va, 64)?;
            let magic = read_u32_le(head, 0);
            let stride = match magic {
                ZF3D_SCENE_MAGIC => 24usize,
                ZFTX_SCENE_MAGIC => 36usize,
                other => return Err(CpuTrap::Malformed3DSceneHeader(other)),
            };
            let v_count = (read_u32_le(head, 4) as usize).min(2048);
            let t_count = (read_u32_le(head, 8) as usize).min(4096);
            let flags = read_u32_le(head, 12);
            let cam = Camera3D {
                eye: [
                    read_f32_le(head, 16),
                    read_f32_le(head, 20),
                    read_f32_le(head, 24),
                ],
                yaw: read_f32_le(head, 28),
                pitch: read_f32_le(head, 32),
                roll: read_f32_le(head, 36),
                fov_y_rad: 1.02,
            };
            let prev_cam = Camera3D {
                eye: [
                    read_f32_le(head, 40),
                    read_f32_le(head, 44),
                    read_f32_le(head, 48),
                ],
                yaw: read_f32_le(head, 52),
                pitch: read_f32_le(head, 56),
                roll: cam.roll,
                fov_y_rad: 1.02,
            };
            let score = read_u32_le(head, 60);

            let vb_bytes = hle.memory.read_bytes(va + 64, v_count * stride)?;
            let mut vertices = Vec::with_capacity(v_count);
            for i in 0..v_count {
                let o = i * stride;
                let pos = [
                    read_f32_le(vb_bytes, o),
                    read_f32_le(vb_bytes, o + 4),
                    read_f32_le(vb_bytes, o + 8),
                ];
                let color_hdr = [
                    read_f32_le(vb_bytes, o + 12),
                    read_f32_le(vb_bytes, o + 16),
                    read_f32_le(vb_bytes, o + 20),
                ];
                if stride == 36 {
                    let uv = [read_f32_le(vb_bytes, o + 24), read_f32_le(vb_bytes, o + 28)];
                    let tex_id = read_u32_le(vb_bytes, o + 32);
                    vertices.push(Vertex3D::textured(pos, color_hdr, uv, tex_id));
                } else {
                    vertices.push(Vertex3D::solid(pos, color_hdr));
                }
            }

            let ib_va = va + 64 + (v_count * stride) as u64;
            let ib_bytes = hle.memory.read_bytes(ib_va, t_count * 12)?;
            let mut triangles = Vec::with_capacity(t_count);
            for i in 0..t_count {
                let o = i * 12;
                triangles.push([
                    read_u32_le(ib_bytes, o),
                    read_u32_le(ib_bytes, o + 4),
                    read_u32_le(ib_bytes, o + 8),
                ]);
            }

            let boost = (flags & 1) != 0;
            let (sky_top_hdr, sky_horizon_hdr, ground_grid_hdr) = if is_xbox {
                (
                    [0.03, 0.09, 0.08],
                    [0.09, 0.34, 0.22],
                    [0.18, 1.95, 0.65],
                )
            } else {
                (
                    [0.04, 0.06, 0.20],
                    [0.18, 0.25, 0.72],
                    [0.45, 0.85, 2.25],
                )
            };
            let freq = if boost {
                587.33 + (cam.eye[0].abs() * 18.0)
            } else {
                329.63 + (cam.eye[0].abs() * 14.0)
            };
            let desc = Scene3DDesc {
                width,
                height,
                sky_top_hdr,
                sky_horizon_hdr,
                ground_grid_hdr,
                camera: cam,
                prev_camera: prev_cam,
                vertices,
                triangles,
                wireframe_boost: if boost { 1.75 } else { 0.95 },
                audio_freq_hz: freq,
                audio_chord_gain: if boost { 1.0 } else { 0.65 },
            };
            let (inp, tris_drawn) = rasterize_3d_scene(&desc, 512);
            let hud_px =
                ((cam.eye[0] * 12.0 + (width as f32) * 0.5).clamp(0.0, width as f32)) as u32;
            let hud_py =
                (((height as f32) * 0.5 - cam.eye[1] * 9.0).clamp(0.0, height as f32)) as u32;
            (inp, va, (hud_px, hud_py), tris_drawn, score, freq)
        }
    };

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
        ConsoleGpuCommand::TonemapHdr {
            exposure: params.exposure.clamp(0.05, 8.0),
        },
        ConsoleGpuCommand::AsyncFrameWarp {
            dt: params.warp_dt.clamp(0.0, 1.0),
        },
        ConsoleGpuCommand::TemporalAntiAlias {
            alpha: params.taa_alpha.clamp(0.0, 0.98),
        },
        ConsoleGpuCommand::ContrastAdaptiveSharpen {
            sharpness: params.sharpness.clamp(0.0, 1.0),
        },
        ConsoleGpuCommand::MixSpatialAudio {
            master_gain: 1.0,
            surround_gain: 0.75,
        },
        ConsoleGpuCommand::PresentFlip,
    ];

    let rendered = graph.execute_command_stream(&inputs, &cmds)?;
    let report = GuestExecutionReport {
        platform: img.platform,
        entry_point_va: img.entry_point_va,
        instructions_executed: cpu.instructions_executed,
        hle_calls_dispatched: cpu.hle_calls_dispatched,
        vfs_ops_count: hle.vfs_ops_count,
        exit_rax: params.exit_rax,
        guest_framebuffer_va: fb_va,
        player_pos,
        frame_number: params.frame_number,
        triangles_3d,
        score,
        audio_freq_hz,
        last_xmm0: cpu.xmm[0],
        mapped_regions: hle.memory.region_count(),
    };
    Ok((report, rendered))
}

fn emit_mov_mem_rbx_u32(code: &mut Vec<u8>, disp: i32, val: u32) {
    if (-128..=127).contains(&disp) {
        code.extend_from_slice(&[0xC7, 0x43, disp as i8 as u8]);
    } else {
        code.extend_from_slice(&[0xC7, 0x83]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
    code.extend_from_slice(&val.to_le_bytes());
}

fn emit_mov_mem_rbx_f32(code: &mut Vec<u8>, disp: i32, val: f32) {
    emit_mov_mem_rbx_u32(code, disp, val.to_bits());
}

fn emit_write_ascii_at_rbx(code: &mut Vec<u8>, base_disp: i32, text_nul: &[u8]) {
    let mut off = 0usize;
    while off < text_nul.len() {
        let mut word = [0u8; 4];
        let take = (text_nul.len() - off).min(4);
        word[..take].copy_from_slice(&text_nul[off..off + take]);
        emit_mov_mem_rbx_u32(code, base_disp + (off as i32), u32::from_le_bytes(word));
        off += 4;
    }
}

/// Emits shared `x86_64` + `SSE2` (`XMM0..XMM5`) 3D flight physics & dynamic `ZFTX` UV-textured
/// 3D vertex/index buffer generation (including a near-plane straddling Runway Deck quad!) into `code`.
fn emit_shared_3d_sse2_flight_engine(code: &mut Vec<u8>, pad_off: u8, is_xbox: bool) {
    code.extend_from_slice(&[0x4C, 0x89, 0xE3]); // mov rbx, r12

    // Check [rbx + 0x00] == 0x5A46_494E ("ZFIN")
    code.extend_from_slice(&[0x8B, 0x03]); // mov eax, [rbx]
    code.extend_from_slice(&[0x81, 0xF8]); // cmp eax, 0x5A46494E
    code.extend_from_slice(&0x5A46_494Eu32.to_le_bytes());
    let j_already_init = code.len();
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // je +rel32

    emit_mov_mem_rbx_u32(code, 0x00, 0x5A46_494E);
    emit_mov_mem_rbx_u32(code, 0x04, 0);
    emit_mov_mem_rbx_f32(code, 0x08, 0.0); // ship_x
    emit_mov_mem_rbx_f32(code, 0x0C, 1.8); // ship_y
    emit_mov_mem_rbx_f32(code, 0x10, 0.0); // ship_z
    emit_mov_mem_rbx_f32(code, 0x14, 0.0); // yaw
    emit_mov_mem_rbx_f32(code, 0x18, -0.06); // pitch
    emit_mov_mem_rbx_f32(code, 0x1C, 0.0); // roll
    emit_mov_mem_rbx_u32(code, 0x20, 0); // score

    emit_mov_mem_rbx_f32(code, 0x40, 0.00055);
    emit_mov_mem_rbx_f32(code, 0x44, 0.32);
    emit_mov_mem_rbx_f32(code, 0x48, 0.74);
    emit_mov_mem_rbx_f32(code, 0x4C, 3.30);
    emit_mov_mem_rbx_f32(code, 0x50, -3.60);
    emit_mov_mem_rbx_f32(code, 0x54, -0.00046);
    emit_mov_mem_rbx_f32(code, 0x58, 0.00018);
    emit_mov_mem_rbx_f32(code, 0x5C, -0.00036);

    let after_init = code.len();
    let rel32 = (after_init - (j_already_init + 6)) as i32;
    code[j_already_init + 2..j_already_init + 6].copy_from_slice(&rel32.to_le_bytes());

    // Increment frame_count: inc dword ptr [rbx + 0x04]
    code.extend_from_slice(&[0xFF, 0x43, 0x04]);

    // Save previous camera pose into ZFTX header [rbx + 0x200 + 0x28..0x3C] BEFORE updating physics!
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x08]); // movss xmm0, [rbx+0x08]
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x83, 0x28, 0x02, 0x00, 0x00]); // prev_cam_x
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x0C]); // movss xmm0, [rbx+0x0C]
    emit_mov_mem_rbx_f32(code, 0x38, 0.55);
    code.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x43, 0x38]); // addss xmm0, 0.55
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x83, 0x2C, 0x02, 0x00, 0x00]); // prev_cam_y
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x10]); // movss xmm0, [rbx+0x10]
    code.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x43, 0x50]); // addss xmm0, -3.60
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x83, 0x30, 0x02, 0x00, 0x00]); // prev_cam_z
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x14]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x83, 0x34, 0x02, 0x00, 0x00]); // prev_yaw
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x18]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x83, 0x38, 0x02, 0x00, 0x00]); // prev_pitch

    // Read controller packet from [rsp + pad_off]
    code.extend_from_slice(&[0x44, 0x8B, 0x6C, 0x24, pad_off]); // mov r13d, [rsp+pad_off]
    code.extend_from_slice(&[0x8B, 0x44, 0x24, pad_off + 4]); // mov eax, [rsp+pad_off+4]
    code.extend_from_slice(&[0x8B, 0x4C, 0x24, pad_off + 8]); // mov ecx, [rsp+pad_off+8]

    // SSE2 Physics Integration
    code.extend_from_slice(&[0xF3, 0x0F, 0x2A, 0xC8]); // cvtsi2ss xmm1, eax
    code.extend_from_slice(&[0xF3, 0x0F, 0x2A, 0xD1]); // cvtsi2ss xmm2, ecx

    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0xC1]); // movss xmm0, xmm1
    code.extend_from_slice(&[0xF3, 0x0F, 0x59, 0x43, 0x40]); // mulss xmm0, [rbx+0x40]
    code.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x43, 0x08]); // addss xmm0, [rbx+0x08]
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x43, 0x08]); // movss [rbx+0x08], xmm0

    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0xC2]); // movss xmm0, xmm2
    code.extend_from_slice(&[0xF3, 0x0F, 0x59, 0x43, 0x5C]); // mulss xmm0, [rbx+0x5C]
    code.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x43, 0x0C]); // addss xmm0, [rbx+0x0C]
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x43, 0x0C]); // movss [rbx+0x0C], xmm0

    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0xC1]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x59, 0x43, 0x54]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x43, 0x1C]); // roll

    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0xC1]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x59, 0x43, 0x58]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x43, 0x14]); // yaw

    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x44]); // base_speed
    code.extend_from_slice(&[0x45, 0x85, 0xED]); // test r13d, r13d
    code.extend_from_slice(&[0x74, 0x05]); // je +5
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x48]); // boost_speed
    code.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x43, 0x10]); // addss xmm0, ship_z
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x43, 0x10]); // ship_z

    // score = int(ship_z) * 16
    code.extend_from_slice(&[0xF3, 0x0F, 0x2C, 0xC0]);
    code.extend_from_slice(&[0xC1, 0xE0, 0x04]);
    code.extend_from_slice(&[0x89, 0x43, 0x20]);

    // Populate ZFTX Textured 3D Header at [rbx + 0x200] (19 vertices, 11 triangles!)
    emit_mov_mem_rbx_u32(code, 0x200, ZFTX_SCENE_MAGIC);
    emit_mov_mem_rbx_u32(code, 0x204, 19); // vertex_count = 19
    emit_mov_mem_rbx_u32(code, 0x208, 11); // tri_count = 11
    code.extend_from_slice(&[0x44, 0x89, 0xAB, 0x0C, 0x02, 0x00, 0x00]); // mov [rbx+0x20C], r13d

    // Write current camera pose
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x08]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x83, 0x10, 0x02, 0x00, 0x00]); // cam_x
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x4B, 0x0C]); // movss xmm1, [rbx+0x0C]
    emit_mov_mem_rbx_f32(code, 0x38, 0.55);
    code.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x4B, 0x38]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x8B, 0x14, 0x02, 0x00, 0x00]); // cam_y
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x53, 0x10]); // movss xmm2, [rbx+0x10]
    code.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x53, 0x50]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x93, 0x18, 0x02, 0x00, 0x00]); // cam_z

    code.extend_from_slice(&[0x8B, 0x43, 0x14]);
    code.extend_from_slice(&[0x89, 0x83, 0x1C, 0x02, 0x00, 0x00]); // cam_yaw
    code.extend_from_slice(&[0x8B, 0x43, 0x18]);
    code.extend_from_slice(&[0x89, 0x83, 0x20, 0x02, 0x00, 0x00]); // cam_pitch
    code.extend_from_slice(&[0x8B, 0x43, 0x1C]);
    code.extend_from_slice(&[0x89, 0x83, 0x24, 0x02, 0x00, 0x00]); // cam_roll
    code.extend_from_slice(&[0x8B, 0x43, 0x20]);
    code.extend_from_slice(&[0x89, 0x83, 0x3C, 0x02, 0x00, 0x00]); // score

    // Load xmm0 = ship_x, xmm1 = ship_y, xmm2 = ship_z for 36-byte ZFTX vertex assembly!
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x43, 0x08]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x4B, 0x0C]);
    code.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x53, 0x10]);

    let (hull_c, wing_c, flare_c, gate1_c, gate2_c, runway_c) = if is_xbox {
        (
            [0.45f32, 3.90, 1.15],
            [0.25f32, 2.50, 0.70],
            [2.40f32, 5.40, 1.40],
            [0.35f32, 3.40, 1.10],
            [2.80f32, 2.30, 0.35],
            [0.28f32, 1.65, 0.62],
        )
    } else {
        (
            [0.55f32, 1.95, 4.40],
            [0.30f32, 1.25, 3.10],
            [3.80f32, 1.40, 5.20],
            [0.45f32, 2.20, 4.20],
            [3.60f32, 0.65, 2.80],
            [0.36f32, 0.92, 2.10],
        )
    };

    #[allow(clippy::too_many_arguments)]
    let emit_zftx_vertex = |buf: &mut Vec<u8>,
                            idx: i32,
                            dx: f32,
                            dy: f32,
                            dz: f32,
                            use_ship_z: bool,
                            col: [f32; 3],
                            uv: [f32; 2],
                            tex_id: u32| {
        let v_off = 0x240 + idx * 36;
        if use_ship_z {
            emit_mov_mem_rbx_f32(buf, 0x30, dx);
            buf.extend_from_slice(&[0xF3, 0x0F, 0x10, 0xD8]); // movss xmm3, xmm0
            buf.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x5B, 0x30]);
            buf.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x9B]);
            buf.extend_from_slice(&v_off.to_le_bytes());

            emit_mov_mem_rbx_f32(buf, 0x30, dy);
            buf.extend_from_slice(&[0xF3, 0x0F, 0x10, 0xD9]); // movss xmm3, xmm1
            buf.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x5B, 0x30]);
            buf.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x9B]);
            buf.extend_from_slice(&(v_off + 4).to_le_bytes());

            emit_mov_mem_rbx_f32(buf, 0x30, dz);
            buf.extend_from_slice(&[0xF3, 0x0F, 0x10, 0xDA]); // movss xmm3, xmm2
            buf.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x5B, 0x30]);
            buf.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x9B]);
            buf.extend_from_slice(&(v_off + 8).to_le_bytes());
        } else {
            // World-anchored Z snapped to 8-unit cells (`float((int(ship_z) & !7)) + dz`)
            buf.extend_from_slice(&[0xF3, 0x0F, 0x2C, 0xC2]); // cvttss2si eax, xmm2
            buf.extend_from_slice(&[0x83, 0xE0, 0xF8]); // and eax, -8
            buf.extend_from_slice(&[0xF3, 0x0F, 0x2A, 0xD8]); // cvtsi2ss xmm3, eax
            emit_mov_mem_rbx_f32(buf, 0x30, dz);
            buf.extend_from_slice(&[0xF3, 0x0F, 0x58, 0x5B, 0x30]);
            buf.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x9B]);
            buf.extend_from_slice(&(v_off + 8).to_le_bytes());
            emit_mov_mem_rbx_f32(buf, v_off, dx);
            emit_mov_mem_rbx_f32(buf, v_off + 4, dy);
        }

        emit_mov_mem_rbx_f32(buf, v_off + 12, col[0]);
        emit_mov_mem_rbx_f32(buf, v_off + 16, col[1]);
        emit_mov_mem_rbx_f32(buf, v_off + 20, col[2]);
        emit_mov_mem_rbx_f32(buf, v_off + 24, uv[0]);
        emit_mov_mem_rbx_f32(buf, v_off + 28, uv[1]);
        emit_mov_mem_rbx_u32(buf, v_off + 32, tex_id);
    };

    // 1. Textured 3D Starfighter Mesh (tex_id = 1: Armor Plating & Neon Energy Rib Seams)
    emit_zftx_vertex(code, 0, 0.0, 0.08, 2.35, true, hull_c, [0.5, 1.0], 1);
    emit_zftx_vertex(code, 1, -0.58, -0.10, -0.35, true, wing_c, [0.0, 0.0], 1);
    emit_zftx_vertex(code, 2, 0.58, -0.10, -0.35, true, wing_c, [1.0, 0.0], 1);

    emit_zftx_vertex(code, 3, -1.68, -0.20, -0.50, true, wing_c, [0.0, 0.0], 1);
    emit_zftx_vertex(code, 4, 0.0, 0.02, 1.35, true, hull_c, [0.5, 1.0], 1);
    emit_zftx_vertex(code, 5, 1.68, -0.20, -0.50, true, wing_c, [1.0, 0.0], 1);

    emit_zftx_vertex(code, 6, 0.0, 0.46, -0.10, true, flare_c, [0.5, 1.0], 1);
    emit_zftx_vertex(code, 7, -0.30, -0.14, -0.52, true, flare_c, [0.0, 0.0], 1);
    emit_zftx_vertex(code, 8, 0.30, -0.14, -0.52, true, flare_c, [1.0, 0.0], 1);

    // 2. World-Anchored 3D Holo-Portal Gate Spires & Arch (tex_id = 2: Plasma Chevrons)
    emit_zftx_vertex(code, 9, -3.6, 0.0, 9.5, false, gate1_c, [0.0, 0.0], 2);
    emit_zftx_vertex(code, 10, -2.1, 0.0, 9.5, false, gate1_c, [1.0, 0.0], 2);
    emit_zftx_vertex(code, 11, -2.8, 4.4, 9.5, false, flare_c, [0.5, 1.0], 2);

    emit_zftx_vertex(code, 12, 2.1, 0.0, 9.5, false, gate1_c, [0.0, 0.0], 2);
    emit_zftx_vertex(code, 13, 3.6, 0.0, 9.5, false, gate1_c, [1.0, 0.0], 2);
    emit_zftx_vertex(code, 14, 2.8, 4.4, 9.5, false, gate2_c, [0.5, 1.0], 2);

    // 3. Near-Plane Straddling 3D Perspective Runway Deck Quad (tex_id = 3: Checker + Centerline Strobe!)
    // Spans z = snapped_z - 6.0 (behind camera!) to z = snapped_z + 18.0 (ahead of camera), exercising
    // Sutherland-Hodgman 3D near-plane clipping and perspective-correct (u/z, v/z) every frame!
    emit_zftx_vertex(code, 15, -1.9, -0.05, -6.0, false, runway_c, [0.0, 0.0], 3);
    emit_zftx_vertex(code, 16, 1.9, -0.05, -6.0, false, runway_c, [1.0, 0.0], 3);
    emit_zftx_vertex(code, 17, 1.9, -0.05, 18.0, false, runway_c, [1.0, 3.0], 3);
    emit_zftx_vertex(code, 18, -1.9, -0.05, 18.0, false, runway_c, [0.0, 3.0], 3);

    // Index Buffer right after 19 * 36 = 684 (0x2AC) -> [rbx + 0x4EC]
    let tris: [[u32; 3]; 11] = [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
        [12, 13, 14],
        [11, 10, 14],
        [10, 12, 14],
        [0, 3, 1],
        [0, 2, 5],
        [15, 16, 17],
        [15, 17, 18],
    ];
    for (ti, tri) in tris.iter().enumerate() {
        let off = 0x4EC + (ti as i32) * 12;
        emit_mov_mem_rbx_u32(code, off, tri[0]);
        emit_mov_mem_rbx_u32(code, off + 4, tri[1]);
        emit_mov_mem_rbx_u32(code, off + 8, tri[2]);
    }
}

/// Assembles a clean-room playable widescreen `160x96` **Textured 3D Xbox Series GDK (`PE32+`, `x86_64` + `SSE2`)** game!
pub fn build_playable_xbox_3d_game_pe64() -> Vec<u8> {
    let mut code: Vec<u8> = Vec::with_capacity(3200);
    let emit_call_iat = |buf: &mut Vec<u8>, target_rva: u32| {
        let next_rva = 0x1000u32 + (buf.len() as u32) + 6;
        let disp = (target_rva as i64 - next_rva as i64) as i32;
        buf.extend_from_slice(&[0xFF, 0x15]);
        buf.extend_from_slice(&disp.to_le_bytes());
    };

    // Push 6 callee-saved regs (rbx, rsi, rdi, r12, r13, r14) + sub rsp, 0x58 -> 16-byte aligned RSP!
    code.extend_from_slice(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x58]);

    code.extend_from_slice(&[0x49, 0x89, 0xCC]); // mov r12, rcx

    // IAT 0x5010: XGameRuntimeInitialize()
    emit_call_iat(&mut code, 0x5010);

    // If R12 == 0, call kernelx!VirtualAlloc(NULL, 65536) at IAT 0x5030
    code.extend_from_slice(&[0x4D, 0x85, 0xE4]);
    let j_have_mem = code.len();
    code.extend_from_slice(&[0x75, 0x00]);
    code.extend_from_slice(&[0x31, 0xC9]);
    code.extend_from_slice(&[0xBA]);
    code.extend_from_slice(&65536u32.to_le_bytes());
    emit_call_iat(&mut code, 0x5030);
    code.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax
    let after_alloc = code.len();
    code[j_have_mem + 1] = (after_alloc - (j_have_mem + 2)) as u8;

    // One-time sandboxed VFS SDK manifest read via kernelx.dll!CreateFileA + ReadFile + CloseHandle!
    code.extend_from_slice(&[0x4C, 0x89, 0xE3]); // mov rbx, r12
    code.extend_from_slice(&[0x8B, 0x43, 0x24]); // mov eax, [rbx+0x24]
    code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    let j_vfs_done = code.len();
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne +rel32

    emit_mov_mem_rbx_u32(&mut code, 0x24, 1);
    emit_write_ascii_at_rbx(&mut code, 0x100, b"G:\\zf_sdk_manifest.txt\0");

    // CreateFileA(rcx = r12 + 0x100) at IAT 0x5050
    code.extend_from_slice(&[0x49, 0x8D, 0x8C, 0x24, 0x00, 0x01, 0x00, 0x00]);
    emit_call_iat(&mut code, 0x5050);
    code.extend_from_slice(&[0x49, 0x89, 0xC6]); // mov r14, rax (fd)

    // ReadFile(rcx = r14, rdx = r12 + 0x140, r8d = 44, r9 = r12 + 0x13C) at IAT 0x5060
    code.extend_from_slice(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    code.extend_from_slice(&[0x49, 0x8D, 0x94, 0x24, 0x40, 0x01, 0x00, 0x00]); // lea rdx, [r12+0x140]
    code.extend_from_slice(&[0x41, 0xB8, 44, 0, 0, 0]); // mov r8d, 44
    code.extend_from_slice(&[0x4D, 0x8D, 0x8C, 0x24, 0x3C, 0x01, 0x00, 0x00]); // lea r9, [r12+0x13C]
    emit_call_iat(&mut code, 0x5060);

    // CloseHandle(rcx = r14) at IAT 0x5070
    code.extend_from_slice(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    emit_call_iat(&mut code, 0x5070);

    let after_vfs = code.len();
    let vfs_rel = (after_vfs - (j_vfs_done + 6)) as i32;
    code[j_vfs_done + 2..j_vfs_done + 6].copy_from_slice(&vfs_rel.to_le_bytes());

    // IAT 0x5020: XInputGetState(0, rsp+0x28)
    code.extend_from_slice(&[0x31, 0xC9]);
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x28]);
    emit_call_iat(&mut code, 0x5020);

    emit_shared_3d_sse2_flight_engine(&mut code, 0x28, true);

    // IAT 0x5040: d3d12_xs!D3D12Submit3DScene(r12 + 0x200, 160, 96)
    code.extend_from_slice(&[0x49, 0x8D, 0x8C, 0x24, 0x00, 0x02, 0x00, 0x00]);
    code.extend_from_slice(&[0xBA, 160, 0, 0, 0]);
    code.extend_from_slice(&[0x41, 0xB8, 96, 0, 0, 0]);
    emit_call_iat(&mut code, 0x5040);

    code.extend_from_slice(&[0x31, 0xC0]);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x58]);
    code.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);

    assert!(code.len() < 0x2000, "3D textured code fits in 8 KiB .text");
    let mut buf = vec![0u8; 0x2A00];
    buf[0..2].copy_from_slice(b"MZ");
    buf[0x3C..0x40].copy_from_slice(&(0x80u32).to_le_bytes());

    let pe = 0x80usize;
    buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
    buf[pe + 4..pe + 6].copy_from_slice(&0x8664u16.to_le_bytes());
    buf[pe + 6..pe + 8].copy_from_slice(&2u16.to_le_bytes());
    buf[pe + 20..pe + 22].copy_from_slice(&0x00F0u16.to_le_bytes());
    buf[pe + 22..pe + 24].copy_from_slice(&0x0022u16.to_le_bytes());

    let opt = pe + 24;
    buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
    buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes());
    buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[opt + 56..opt + 60].copy_from_slice(&0x6000u32.to_le_bytes());
    buf[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[opt + 68..opt + 70].copy_from_slice(&2u16.to_le_bytes());
    buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
    buf[opt + 120..opt + 124].copy_from_slice(&0x5100u32.to_le_bytes());
    buf[opt + 124..opt + 128].copy_from_slice(&180u32.to_le_bytes());

    let sh0 = opt + 240;
    buf[sh0..sh0 + 5].copy_from_slice(b".text");
    buf[sh0 + 8..sh0 + 12].copy_from_slice(&0x2000u32.to_le_bytes());
    buf[sh0 + 12..sh0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[sh0 + 16..sh0 + 20].copy_from_slice(&0x2000u32.to_le_bytes());
    buf[sh0 + 20..sh0 + 24].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[sh0 + 36..sh0 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

    let sh1 = sh0 + 40;
    buf[sh1..sh1 + 6].copy_from_slice(b".idata");
    buf[sh1 + 8..sh1 + 12].copy_from_slice(&0x0800u32.to_le_bytes());
    buf[sh1 + 12..sh1 + 16].copy_from_slice(&0x5000u32.to_le_bytes());
    buf[sh1 + 16..sh1 + 20].copy_from_slice(&0x0800u32.to_le_bytes());
    buf[sh1 + 20..sh1 + 24].copy_from_slice(&0x2200u32.to_le_bytes());
    buf[sh1 + 36..sh1 + 40].copy_from_slice(&0xC000_0040u32.to_le_bytes());

    buf[0x200..0x200 + code.len()].copy_from_slice(&code);

    struct Pe3dImport<'a> {
        dll: &'a [u8],
        sym: &'a [u8],
        iat_rva: u32,
        ilt_rva: u32,
        dll_rva: u32,
        hn_rva: u32,
    }
    let imports = [
        Pe3dImport {
            dll: b"xgameruntime.dll\0",
            sym: b"XGameRuntimeInitialize\0",
            iat_rva: 0x5010,
            ilt_rva: 0x5200,
            dll_rva: 0x5300,
            hn_rva: 0x5400,
        },
        Pe3dImport {
            dll: b"xinput1_4.dll\0",
            sym: b"XInputGetState\0",
            iat_rva: 0x5020,
            ilt_rva: 0x5210,
            dll_rva: 0x5320,
            hn_rva: 0x5420,
        },
        Pe3dImport {
            dll: b"kernelx.dll\0",
            sym: b"VirtualAlloc\0",
            iat_rva: 0x5030,
            ilt_rva: 0x5220,
            dll_rva: 0x5340,
            hn_rva: 0x5440,
        },
        Pe3dImport {
            dll: b"d3d12_xs.dll\0",
            sym: b"D3D12Submit3DScene\0",
            iat_rva: 0x5040,
            ilt_rva: 0x5230,
            dll_rva: 0x5360,
            hn_rva: 0x5460,
        },
        Pe3dImport {
            dll: b"kernelx.dll\0",
            sym: b"CreateFileA\0",
            iat_rva: 0x5050,
            ilt_rva: 0x5240,
            dll_rva: 0x5380,
            hn_rva: 0x5480,
        },
        Pe3dImport {
            dll: b"kernelx.dll\0",
            sym: b"ReadFile\0",
            iat_rva: 0x5060,
            ilt_rva: 0x5250,
            dll_rva: 0x53A0,
            hn_rva: 0x54A0,
        },
        Pe3dImport {
            dll: b"kernelx.dll\0",
            sym: b"CloseHandle\0",
            iat_rva: 0x5070,
            ilt_rva: 0x5260,
            dll_rva: 0x53C0,
            hn_rva: 0x54C0,
        },
    ];
    for (idx, imp) in imports.iter().enumerate() {
        let base_file = 0x2200usize;
        let d_off = base_file + 0x100 + idx * 20;
        buf[d_off..d_off + 4].copy_from_slice(&imp.ilt_rva.to_le_bytes());
        buf[d_off + 12..d_off + 16].copy_from_slice(&imp.dll_rva.to_le_bytes());
        buf[d_off + 16..d_off + 20].copy_from_slice(&imp.iat_rva.to_le_bytes());

        let iat_off = base_file + (imp.iat_rva - 0x5000) as usize;
        let ilt_off = base_file + (imp.ilt_rva - 0x5000) as usize;
        buf[iat_off..iat_off + 8].copy_from_slice(&(imp.hn_rva as u64).to_le_bytes());
        buf[ilt_off..ilt_off + 8].copy_from_slice(&(imp.hn_rva as u64).to_le_bytes());

        let dll_off = base_file + (imp.dll_rva - 0x5000) as usize;
        buf[dll_off..dll_off + imp.dll.len()].copy_from_slice(imp.dll);

        let hn_off = base_file + (imp.hn_rva - 0x5000) as usize;
        buf[hn_off + 2..hn_off + 2 + imp.sym.len()].copy_from_slice(imp.sym);
    }
    buf
}

/// Assembles a clean-room playable widescreen `160x96` **Textured 3D PlayStation 5 Prospero (`ELF64`, `x86_64` + `SSE2`)** game!
pub fn build_playable_ps5_3d_game_elf64() -> Vec<u8> {
    let mut code: Vec<u8> = Vec::with_capacity(3200);
    code.extend_from_slice(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x58]);

    code.extend_from_slice(&[0x49, 0x89, 0xFC]); // mov r12, rdi
    code.extend_from_slice(&[0x4D, 0x85, 0xE4]); // test r12, r12
    let j_have_mem = code.len();
    code.extend_from_slice(&[0x75, 0x00]);

    // FreeBSD sys_mmap (#477)
    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&477u32.to_le_bytes());
    code.extend_from_slice(&[0x31, 0xFF]);
    code.extend_from_slice(&[0xBE]);
    code.extend_from_slice(&65536u32.to_le_bytes());
    code.extend_from_slice(&[0xBA, 3, 0, 0, 0]);
    code.extend_from_slice(&[0x41, 0xBA]);
    code.extend_from_slice(&0x1002u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x05]);
    code.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax

    let after_alloc = code.len();
    code[j_have_mem + 1] = (after_alloc - (j_have_mem + 2)) as u8;

    // One-time sandboxed VFS SDK manifest read via FreeBSD sys_open (#5) + sys_read (#3) + sys_close (#6)!
    code.extend_from_slice(&[0x4C, 0x89, 0xE3]); // mov rbx, r12
    code.extend_from_slice(&[0x8B, 0x43, 0x24]); // mov eax, [rbx+0x24]
    code.extend_from_slice(&[0x85, 0xC0]);
    let j_vfs_done = code.len();
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);

    emit_mov_mem_rbx_u32(&mut code, 0x24, 1);
    emit_write_ascii_at_rbx(&mut code, 0x100, b"/app0/zf_sdk_manifest.txt\0");

    // sys_open(rdi = r12 + 0x100, rsi = 0, rdx = 0)
    code.extend_from_slice(&[0xB8, 5, 0, 0, 0]);
    code.extend_from_slice(&[0x49, 0x8D, 0xBC, 0x24, 0x00, 0x01, 0x00, 0x00]);
    code.extend_from_slice(&[0x31, 0xF6]);
    code.extend_from_slice(&[0x31, 0xD2]);
    code.extend_from_slice(&[0x0F, 0x05]);
    code.extend_from_slice(&[0x49, 0x89, 0xC6]); // mov r14, rax (fd)

    // sys_read(rdi = r14, rsi = r12 + 0x140, rdx = 44)
    code.extend_from_slice(&[0xB8, 3, 0, 0, 0]);
    code.extend_from_slice(&[0x4C, 0x89, 0xF7]); // mov rdi, r14
    code.extend_from_slice(&[0x49, 0x8D, 0xB4, 0x24, 0x40, 0x01, 0x00, 0x00]); // lea rsi, [r12+0x140]
    code.extend_from_slice(&[0xBA, 44, 0, 0, 0]);
    code.extend_from_slice(&[0x0F, 0x05]);

    // sys_close(rdi = r14)
    code.extend_from_slice(&[0xB8, 6, 0, 0, 0]);
    code.extend_from_slice(&[0x4C, 0x89, 0xF7]);
    code.extend_from_slice(&[0x0F, 0x05]);

    let after_vfs = code.len();
    let vfs_rel = (after_vfs - (j_vfs_done + 6)) as i32;
    code[j_vfs_done + 2..j_vfs_done + 6].copy_from_slice(&vfs_rel.to_le_bytes());

    // SYSCALL #601: scePadReadState(rsp + 0x18)
    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&601u32.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x24, 0x18]);
    code.extend_from_slice(&[0x0F, 0x05]);

    emit_shared_3d_sse2_flight_engine(&mut code, 0x18, false);

    // SYSCALL #603: sceAgcSubmit3DScene(r12 + 0x200, 160, 96)
    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&603u32.to_le_bytes());
    code.extend_from_slice(&[0x49, 0x8D, 0xBC, 0x24, 0x00, 0x02, 0x00, 0x00]);
    code.extend_from_slice(&[0xBE, 160, 0, 0, 0]);
    code.extend_from_slice(&[0xBA, 96, 0, 0, 0]);
    code.extend_from_slice(&[0x0F, 0x05]);

    code.extend_from_slice(&[0x31, 0xC0]);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x58]);
    code.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);

    assert!(code.len() < 0x2000);
    let mut buf = vec![0u8; 0x2400];
    buf[0..4].copy_from_slice(b"\x7FELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    buf[7] = 9;
    buf[16..18].copy_from_slice(&0xFE18u16.to_le_bytes()); // Prospero ET_SCE_EXEC
    buf[18..20].copy_from_slice(&62u16.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&0x0000_0008_0000_0200u64.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes());
    buf[52..54].copy_from_slice(&64u16.to_le_bytes());
    buf[54..56].copy_from_slice(&56u16.to_le_bytes());
    buf[56..58].copy_from_slice(&2u16.to_le_bytes());

    let ph0 = 64usize;
    buf[ph0..ph0 + 4].copy_from_slice(&1u32.to_le_bytes());
    buf[ph0 + 4..ph0 + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[ph0 + 8..ph0 + 16].copy_from_slice(&0x200u64.to_le_bytes());
    buf[ph0 + 16..ph0 + 24].copy_from_slice(&0x0000_0008_0000_0200u64.to_le_bytes());
    buf[ph0 + 32..ph0 + 40].copy_from_slice(&0x2000u64.to_le_bytes());
    buf[ph0 + 40..ph0 + 48].copy_from_slice(&0x2000u64.to_le_bytes());
    buf[ph0 + 48..ph0 + 56].copy_from_slice(&0x4000u64.to_le_bytes());

    let ph1 = ph0 + 56;
    buf[ph1..ph1 + 4].copy_from_slice(&2u32.to_le_bytes());
    buf[ph1 + 4..ph1 + 8].copy_from_slice(&4u32.to_le_bytes());
    buf[ph1 + 8..ph1 + 16].copy_from_slice(&0x2200u64.to_le_bytes());
    buf[ph1 + 16..ph1 + 24].copy_from_slice(&0x0000_0008_0000_2200u64.to_le_bytes());
    buf[ph1 + 32..ph1 + 40].copy_from_slice(&48u64.to_le_bytes());
    buf[ph1 + 40..ph1 + 48].copy_from_slice(&48u64.to_le_bytes());

    buf[0x200..0x200 + code.len()].copy_from_slice(&code);
    buf[0x2200..0x2208].copy_from_slice(&1u64.to_le_bytes());
    buf[0x2208..0x2210].copy_from_slice(&1u64.to_le_bytes());
    buf[0x2210..0x2218].copy_from_slice(&5u64.to_le_bytes());
    buf[0x2218..0x2220].copy_from_slice(&0x0000_0008_0000_2240u64.to_le_bytes());
    let st = b"\0libSceAgcDriver.sprx\0";
    buf[0x2240..0x2240 + st.len()].copy_from_slice(st);
    buf
}

fn emit_shared_64x40_pixel_kernel(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0x45, 0x89, 0x84, 0x24, 0x00, 0x10, 0x00, 0x00]);
    code.extend_from_slice(&[0x45, 0x89, 0x8C, 0x24, 0x04, 0x10, 0x00, 0x00]);

    code.extend_from_slice(&[0x4C, 0x89, 0xE3]);
    code.extend_from_slice(&[0x31, 0xF6]);
    let loop_y = code.len();
    code.extend_from_slice(&[0x31, 0xFF]);
    let loop_x = code.len();

    code.extend_from_slice(&[0x48, 0x89, 0xF8]);
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x01]);
    code.extend_from_slice(&[0x48, 0x01, 0xF0]);
    code.extend_from_slice(&[0x48, 0x83, 0xE0, 0x3F]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x1C]);

    code.extend_from_slice(&[0x48, 0x89, 0xF9]);
    code.extend_from_slice(&[0x4C, 0x29, 0xC1]);
    code.extend_from_slice(&[0x48, 0x83, 0xC1, 0x03]);
    code.extend_from_slice(&[0x48, 0x83, 0xF9, 0x06]);
    let j_skip1 = code.len();
    code.extend_from_slice(&[0x77, 0x00]);

    code.extend_from_slice(&[0x48, 0x89, 0xF2]);
    code.extend_from_slice(&[0x4C, 0x29, 0xCA]);
    code.extend_from_slice(&[0x48, 0x83, 0xC2, 0x03]);
    code.extend_from_slice(&[0x48, 0x83, 0xFA, 0x06]);
    let j_skip2 = code.len();
    code.extend_from_slice(&[0x77, 0x00]);

    code.extend_from_slice(&[0xB8, 235, 0, 0, 0]);
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 0x00]);
    code.extend_from_slice(&[0x74, 0x04]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x14]);

    let skip_target = code.len();
    code[j_skip1 + 1] = (skip_target - (j_skip1 + 2)) as u8;
    code[j_skip2 + 1] = (skip_target - (j_skip2 + 2)) as u8;

    code.extend_from_slice(&[0x88, 0x03]);
    code.extend_from_slice(&[0x48, 0xFF, 0xC3]);
    code.extend_from_slice(&[0x48, 0xFF, 0xC7]);
    code.extend_from_slice(&[0x48, 0x83, 0xFF, 64]);
    let disp_x = (loop_x as isize - (code.len() as isize + 2)) as i8;
    code.extend_from_slice(&[0x7C, disp_x as u8]);

    code.extend_from_slice(&[0x48, 0xFF, 0xC6]);
    code.extend_from_slice(&[0x48, 0x83, 0xFE, 40]);
    let disp_y = (loop_y as isize - (code.len() as isize + 2)) as i8;
    code.extend_from_slice(&[0x7C, disp_y as u8]);
}

/// Assembles a clean-room playable 2D **Xbox Series GDK (`PE32+`, MS x64 ABI)** interactive mini-game!
pub fn build_playable_xbox_gdk_game_pe64() -> Vec<u8> {
    let mut code: Vec<u8> = Vec::with_capacity(256);
    let emit_call_iat = |buf: &mut Vec<u8>, target_rva: u32| {
        let next_rva = 0x1000u32 + (buf.len() as u32) + 6;
        let disp = (target_rva as i64 - next_rva as i64) as i32;
        buf.extend_from_slice(&[0xFF, 0x15]);
        buf.extend_from_slice(&disp.to_le_bytes());
    };

    code.extend_from_slice(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]);

    emit_call_iat(&mut code, 0x2030);

    code.extend_from_slice(&[0x31, 0xC9]);
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x20]);
    emit_call_iat(&mut code, 0x2040);

    code.extend_from_slice(&[0x31, 0xC9]);
    code.extend_from_slice(&[0xBA]);
    code.extend_from_slice(&16384u32.to_le_bytes());
    emit_call_iat(&mut code, 0x2050);
    code.extend_from_slice(&[0x49, 0x89, 0xC4]);

    code.extend_from_slice(&[0x48, 0x63, 0x44, 0x24, 0x24]);
    code.extend_from_slice(&[0x48, 0xC1, 0xF8, 0x06]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 32]);
    code.extend_from_slice(&[0x49, 0x89, 0xC0]);

    code.extend_from_slice(&[0x48, 0x63, 0x44, 0x24, 0x28]);
    code.extend_from_slice(&[0x48, 0xC1, 0xF8, 0x07]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 20]);
    code.extend_from_slice(&[0x49, 0x89, 0xC1]);

    code.extend_from_slice(&[0x44, 0x8B, 0x6C, 0x24, 0x20]);

    emit_shared_64x40_pixel_kernel(&mut code);

    code.extend_from_slice(&[0x4C, 0x89, 0xE1]);
    code.extend_from_slice(&[0xBA, 64, 0, 0, 0]);
    code.extend_from_slice(&[0x41, 0xB8, 40, 0, 0, 0]);
    emit_call_iat(&mut code, 0x2060);

    code.extend_from_slice(&[0x31, 0xC0]);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x40]);
    code.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);

    let mut buf = vec![0u8; 0x800];
    buf[0..2].copy_from_slice(b"MZ");
    buf[0x3C..0x40].copy_from_slice(&(0x80u32).to_le_bytes());

    let pe = 0x80usize;
    buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
    buf[pe + 4..pe + 6].copy_from_slice(&0x8664u16.to_le_bytes());
    buf[pe + 6..pe + 8].copy_from_slice(&2u16.to_le_bytes());
    buf[pe + 20..pe + 22].copy_from_slice(&0x00F0u16.to_le_bytes());
    buf[pe + 22..pe + 24].copy_from_slice(&0x0022u16.to_le_bytes());

    let opt = pe + 24;
    buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
    buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes());
    buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes());
    buf[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[opt + 68..opt + 70].copy_from_slice(&2u16.to_le_bytes());
    buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
    buf[opt + 120..opt + 124].copy_from_slice(&0x2080u32.to_le_bytes());
    buf[opt + 124..opt + 128].copy_from_slice(&100u32.to_le_bytes());

    let sh0 = opt + 240;
    buf[sh0..sh0 + 5].copy_from_slice(b".text");
    buf[sh0 + 8..sh0 + 12].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[sh0 + 12..sh0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[sh0 + 16..sh0 + 20].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[sh0 + 20..sh0 + 24].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[sh0 + 36..sh0 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

    let sh1 = sh0 + 40;
    buf[sh1..sh1 + 6].copy_from_slice(b".idata");
    buf[sh1 + 8..sh1 + 12].copy_from_slice(&0x0400u32.to_le_bytes());
    buf[sh1 + 12..sh1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
    buf[sh1 + 16..sh1 + 20].copy_from_slice(&0x0400u32.to_le_bytes());
    buf[sh1 + 20..sh1 + 24].copy_from_slice(&0x0400u32.to_le_bytes());
    buf[sh1 + 36..sh1 + 40].copy_from_slice(&0xC000_0040u32.to_le_bytes());

    buf[0x200..0x200 + code.len()].copy_from_slice(&code);

    struct PeImportSpec<'a> {
        dll: &'a [u8],
        sym: &'a [u8],
        iat_rva: u32,
        ilt_rva: u32,
        dll_rva: u32,
        hn_rva: u32,
    }

    let imports = [
        PeImportSpec {
            dll: b"xgameruntime.dll\0",
            sym: b"XGameRuntimeInitialize\0",
            iat_rva: 0x2030,
            ilt_rva: 0x2100,
            dll_rva: 0x2160,
            hn_rva: 0x2178,
        },
        PeImportSpec {
            dll: b"xinput1_4.dll\0",
            sym: b"XInputGetState\0",
            iat_rva: 0x2040,
            ilt_rva: 0x2110,
            dll_rva: 0x2198,
            hn_rva: 0x21B0,
        },
        PeImportSpec {
            dll: b"kernelx.dll\0",
            sym: b"VirtualAlloc\0",
            iat_rva: 0x2050,
            ilt_rva: 0x2120,
            dll_rva: 0x21C8,
            hn_rva: 0x21E0,
        },
        PeImportSpec {
            dll: b"d3d12_xs.dll\0",
            sym: b"D3D12PresentTiledFrame\0",
            iat_rva: 0x2060,
            ilt_rva: 0x2130,
            dll_rva: 0x21F8,
            hn_rva: 0x2210,
        },
    ];

    for (idx, imp) in imports.iter().enumerate() {
        let d_off = 0x480 + idx * 20;
        buf[d_off..d_off + 4].copy_from_slice(&imp.ilt_rva.to_le_bytes());
        buf[d_off + 12..d_off + 16].copy_from_slice(&imp.dll_rva.to_le_bytes());
        buf[d_off + 16..d_off + 20].copy_from_slice(&imp.iat_rva.to_le_bytes());

        let iat_off = 0x400 + (imp.iat_rva - 0x2000) as usize;
        let ilt_off = 0x400 + (imp.ilt_rva - 0x2000) as usize;
        buf[iat_off..iat_off + 8].copy_from_slice(&(imp.hn_rva as u64).to_le_bytes());
        buf[ilt_off..ilt_off + 8].copy_from_slice(&(imp.hn_rva as u64).to_le_bytes());

        let dll_off = 0x400 + (imp.dll_rva - 0x2000) as usize;
        buf[dll_off..dll_off + imp.dll.len()].copy_from_slice(imp.dll);

        let hn_off = 0x400 + (imp.hn_rva - 0x2000) as usize;
        buf[hn_off + 2..hn_off + 2 + imp.sym.len()].copy_from_slice(imp.sym);
    }

    buf
}

/// Assembles a clean-room playable 2D **PlayStation Orbis/Prospero (`ELF64`, System V FreeBSD ABI)** mini-game!
pub fn build_playable_playstation_elf64_game(prospero: bool) -> Vec<u8> {
    let mut code: Vec<u8> = Vec::with_capacity(256);

    code.extend_from_slice(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]);

    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&477u32.to_le_bytes());
    code.extend_from_slice(&[0x31, 0xFF]);
    code.extend_from_slice(&[0xBE]);
    code.extend_from_slice(&16384u32.to_le_bytes());
    code.extend_from_slice(&[0xBA, 3, 0, 0, 0]);
    code.extend_from_slice(&[0x41, 0xBA]);
    code.extend_from_slice(&0x1002u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x05]);
    code.extend_from_slice(&[0x49, 0x89, 0xC4]);

    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&601u32.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x24, 0x10]);
    code.extend_from_slice(&[0x0F, 0x05]);

    code.extend_from_slice(&[0x48, 0x63, 0x44, 0x24, 0x14]);
    code.extend_from_slice(&[0x48, 0xC1, 0xF8, 0x06]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 32]);
    code.extend_from_slice(&[0x49, 0x89, 0xC0]);

    code.extend_from_slice(&[0x48, 0x63, 0x44, 0x24, 0x18]);
    code.extend_from_slice(&[0x48, 0xC1, 0xF8, 0x07]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 20]);
    code.extend_from_slice(&[0x49, 0x89, 0xC1]);

    code.extend_from_slice(&[0x44, 0x8B, 0x6C, 0x24, 0x10]);

    emit_shared_64x40_pixel_kernel(&mut code);

    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&602u32.to_le_bytes());
    code.extend_from_slice(&[0x4C, 0x89, 0xE7]);
    code.extend_from_slice(&[0xBE, 64, 0, 0, 0]);
    code.extend_from_slice(&[0xBA, 40, 0, 0, 0]);
    code.extend_from_slice(&[0x0F, 0x05]);

    code.extend_from_slice(&[0x31, 0xC0]);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x40]);
    code.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);

    let mut buf = vec![0u8; 0x500];
    buf[0..4].copy_from_slice(b"\x7FELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    buf[7] = 9;
    let e_type: u16 = if prospero { 0xFE18 } else { 2 };
    buf[16..18].copy_from_slice(&e_type.to_le_bytes());
    buf[18..20].copy_from_slice(&62u16.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&0x0000_0008_0000_0200u64.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes());
    buf[52..54].copy_from_slice(&64u16.to_le_bytes());
    buf[54..56].copy_from_slice(&56u16.to_le_bytes());
    buf[56..58].copy_from_slice(&2u16.to_le_bytes());

    let ph0 = 64usize;
    buf[ph0..ph0 + 4].copy_from_slice(&1u32.to_le_bytes());
    buf[ph0 + 4..ph0 + 8].copy_from_slice(&5u32.to_le_bytes());
    buf[ph0 + 8..ph0 + 16].copy_from_slice(&0x200u64.to_le_bytes());
    buf[ph0 + 16..ph0 + 24].copy_from_slice(&0x0000_0008_0000_0200u64.to_le_bytes());
    buf[ph0 + 32..ph0 + 40].copy_from_slice(&0x300u64.to_le_bytes());
    buf[ph0 + 40..ph0 + 48].copy_from_slice(&0x300u64.to_le_bytes());
    buf[ph0 + 48..ph0 + 56].copy_from_slice(&0x4000u64.to_le_bytes());

    let ph1 = ph0 + 56;
    buf[ph1..ph1 + 4].copy_from_slice(&2u32.to_le_bytes());
    buf[ph1 + 4..ph1 + 8].copy_from_slice(&4u32.to_le_bytes());
    buf[ph1 + 8..ph1 + 16].copy_from_slice(&0x400u64.to_le_bytes());
    buf[ph1 + 16..ph1 + 24].copy_from_slice(&0x0000_0008_0000_0400u64.to_le_bytes());
    buf[ph1 + 32..ph1 + 40].copy_from_slice(&48u64.to_le_bytes());
    buf[ph1 + 40..ph1 + 48].copy_from_slice(&48u64.to_le_bytes());

    buf[0x200..0x200 + code.len()].copy_from_slice(&code);

    buf[0x400..0x408].copy_from_slice(&1u64.to_le_bytes());
    buf[0x408..0x410].copy_from_slice(&1u64.to_le_bytes());
    buf[0x410..0x418].copy_from_slice(&5u64.to_le_bytes());
    buf[0x418..0x420].copy_from_slice(&0x0000_0008_0000_0440u64.to_le_bytes());
    let st: &[u8] = if prospero {
        b"\0libSceAgcDriver.sprx\0"
    } else {
        b"\0libSceVideoOut.sprx\0"
    };
    buf[0x440..0x440 + st.len()].copy_from_slice(st);

    buf
}

/// Single-frame stateless convenience runner over `ConsoleSession`.
pub fn execute_guest_game_frame(
    raw_executable: &[u8],
    pad: UnifiedPadState,
    exposure: f32,
    warp_dt: f32,
    sharpness: f32,
) -> Result<(GuestExecutionReport, RenderedFrameOutput), CpuTrap> {
    let mut session = ConsoleSession::from_rom_bytes(raw_executable.to_vec())?;
    session.step_frame(pad, exposure, warp_dt, sharpness)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xbox_gdk_pe64_game_executes_and_responds_to_controller() {
        let pe = build_playable_xbox_gdk_game_pe64();

        let pad_center = UnifiedPadState::default();
        let (rep_center, frame_center) =
            execute_guest_game_frame(&pe, pad_center, 1.2, 0.5, 0.65).expect("xbox center frame");
        assert_eq!(rep_center.platform, ConsolePlatform::XboxSeriesGdk);
        assert_eq!(rep_center.exit_rax, 0);
        assert_eq!(rep_center.hle_calls_dispatched, 4);
        assert!(rep_center.instructions_executed > 20_000);
        assert_eq!(rep_center.player_pos, (32, 20));

        let pad_moved = UnifiedPadState {
            buttons_mask: 1,
            left_stick: (0.95, 0.85),
            ..Default::default()
        };
        let (rep_moved, frame_moved) =
            execute_guest_game_frame(&pe, pad_moved, 1.2, 0.5, 0.65).expect("xbox moved frame");
        assert!(rep_moved.player_pos.0 > rep_center.player_pos.0 + 8);
        assert!(rep_moved.player_pos.1 > rep_center.player_pos.1 + 4);
        assert_ne!(frame_center.frame_sha256, frame_moved.frame_sha256);
    }

    #[test]
    fn test_playstation_elf64_game_executes_and_responds_to_dualsense() {
        let elf = build_playable_playstation_elf64_game(true);

        let pad_idle = UnifiedPadState::default();
        let (rep_idle, frame_idle) =
            execute_guest_game_frame(&elf, pad_idle, 1.2, 0.5, 0.65).expect("ps5 idle frame");
        assert_eq!(rep_idle.platform, ConsolePlatform::PlayStationProspero);
        assert_eq!(rep_idle.exit_rax, 0);
        assert_eq!(rep_idle.hle_calls_dispatched, 3);
        assert_eq!(rep_idle.player_pos, (32, 20));

        let pad_left = UnifiedPadState {
            buttons_mask: 4,
            left_stick: (-0.90, -0.80),
            ..Default::default()
        };
        let (rep_left, frame_left) =
            execute_guest_game_frame(&elf, pad_left, 1.2, 0.5, 0.65).expect("ps5 moved frame");
        assert!(rep_left.player_pos.0 < rep_idle.player_pos.0 - 8);
        assert!(rep_left.player_pos.1 < rep_idle.player_pos.1 - 4);
        assert_ne!(frame_idle.frame_sha256, frame_left.frame_sha256);
    }

    #[test]
    fn test_3d_zftx_vfs_taa_and_zfsave_binary_roundtrip() {
        for (rom, expected_plat) in [
            (
                build_playable_xbox_3d_game_pe64(),
                ConsolePlatform::XboxSeriesGdk,
            ),
            (
                build_playable_ps5_3d_game_elf64(),
                ConsolePlatform::PlayStationProspero,
            ),
        ] {
            let mut session = ConsoleSession::from_rom_bytes(rom).expect("boot 3D ZFTX ROM");
            let pad_right = UnifiedPadState {
                buttons_mask: 1,
                left_stick: (0.90, -0.60),
                ..Default::default()
            };

            // Step 2 frames so TAA temporal history buffer is warm!
            let (rep1, f1) = session
                .step_frame_with_options(pad_right, 1.25, 0.5, 0.75, 0.65)
                .expect("frame 1");
            assert_eq!(rep1.platform, expected_plat);
            assert_eq!(f1.width, 160);
            assert_eq!(f1.height, 96);
            assert!(rep1.triangles_3d >= 9);
            assert_eq!(rep1.vfs_ops_count, 3, "SDK manifest open + read + close");

            // Verify guest RAM at [persist_va + 0x140] actually received the VFS file contents!
            let manifest_slice = session
                .hle
                .memory
                .read_bytes(session.persist_va + 0x140, 23)
                .unwrap();
            assert_eq!(manifest_slice, b"Zero-Frontier Clean-Roo");

            let (_rep2, _f2) = session
                .step_frame_with_options(pad_right, 1.25, 0.5, 0.75, 0.65)
                .expect("frame 2 (populates TAA history)");

            // Serialize full VM state + TAA temporal history into `.zfsave` bytes!
            let zfsave_blob = session.save_state().to_zfsave_bytes();
            assert!(zfsave_blob.starts_with(ZFSAVE_MAGIC));

            // Step 4 more frames holding right + boost -> ship flies further forward & right!
            let mut last_rep = rep1.clone();
            let mut last_frame = f1;
            for _ in 0..4 {
                let (r, f) = session
                    .step_frame_with_options(pad_right, 1.25, 0.5, 0.75, 0.65)
                    .expect("subsequent frame");
                last_rep = r;
                last_frame = f;
            }
            assert_eq!(last_rep.frame_number, 6);
            assert!(last_rep.player_pos.0 > rep1.player_pos.0);
            assert!(last_rep.score > rep1.score);

            // Decode `.zfsave` binary and restore -> next frame MUST match clean Frame 3 bit-for-bit!
            let (_rep3_expected, f3_expected) = {
                let mut clone_sess =
                    ConsoleSession::from_rom_bytes(session.raw_rom.clone()).unwrap();
                let _ = clone_sess
                    .step_frame_with_options(pad_right, 1.25, 0.5, 0.75, 0.65)
                    .unwrap();
                let _ = clone_sess
                    .step_frame_with_options(pad_right, 1.25, 0.5, 0.75, 0.65)
                    .unwrap();
                clone_sess
                    .step_frame_with_options(pad_right, 1.25, 0.5, 0.75, 0.65)
                    .unwrap()
            };
            let decoded_snap =
                ConsoleStateSnapshot::from_zfsave_bytes(&zfsave_blob).expect("decode .zfsave");
            session.load_state(&decoded_snap);
            let (rep3_restored, f3_restored) = session
                .step_frame_with_options(pad_right, 1.25, 0.5, 0.75, 0.65)
                .expect("restored frame 3");
            assert_eq!(rep3_restored.frame_number, 3);
            assert_eq!(f3_restored.frame_sha256, f3_expected.frame_sha256);
            assert_ne!(f3_restored.frame_sha256, last_frame.frame_sha256);
        }
    }

    #[test]
    fn test_packed_4lane_sse_simd_ops() {
        // Test MOVUPS, ADDPS, MULPS, SQRTPS inside W^X RX segment
        let mut hle = HleKernel::new(ConsolePlatform::DesktopHomebrew, ".");
        let code_va = hle.memory.alloc(4096, PagePerms::RW, "simd_code").unwrap();
        let data_va = hle.memory.alloc(4096, PagePerms::RW, "simd_data").unwrap();
        let vec_a = [4.0f32, 9.0, 16.0, 25.0];
        let vec_b = [2.0f32, 3.0, 4.0, 5.0];
        let mut raw_data = Vec::new();
        for v in vec_a {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        for v in vec_b {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        hle.memory.write_bytes(data_va, &raw_data).unwrap();

        // movups xmm0, [rcx]; sqrtps xmm0, xmm0; movups xmm1, [rcx+16]; mulps xmm0, xmm1; movups [rcx+32], xmm0; xor eax, eax; ret
        let code: &[u8] = &[
            0x0F, 0x10, 0x01, // movups xmm0, [rcx]
            0x0F, 0x51, 0xC0, // sqrtps xmm0, xmm0 -> [2, 3, 4, 5]
            0x0F, 0x10, 0x49, 0x10, // movups xmm1, [rcx+16] -> [2, 3, 4, 5]
            0x0F, 0x59, 0xC1, // mulps xmm0, xmm1 -> [4, 9, 16, 25]
            0x0F, 0x58, 0xC1, // addps xmm0, xmm1 -> [6, 12, 20, 30]
            0x0F, 0x11, 0x41, 0x20, // movups [rcx+32], xmm0
            0x31, 0xC0, // xor eax, eax
            0xC3, // ret
        ];
        hle.memory
            .map_fixed(code_va, 4096, PagePerms::RX, "simd_rx", code)
            .unwrap();
        let stack_va = hle.memory.alloc(16384, PagePerms::RW, "stack").unwrap();
        let mut cpu = GuestCpuX64::new();
        cpu.reset_entry_frame(&mut hle, code_va, stack_va + 16000, data_va)
            .unwrap();
        assert_eq!(cpu.run(&mut hle, 64).unwrap(), 0);
        assert_eq!(cpu.xmm[0], [6.0, 12.0, 20.0, 30.0]);
    }

    #[test]
    fn test_wx_nx_trap_blocks_jumping_to_rw_heap() {
        let pe = build_playable_xbox_gdk_game_pe64();
        let mut hle = HleKernel::new(ConsolePlatform::XboxSeriesGdk, ".");
        let mut cpu = GuestCpuX64::new();
        cpu.load_and_prepare(&mut hle, &pe).expect("load");
        let heap_va = hle.memory.alloc(4096, PagePerms::RW, "non_exec_heap").unwrap();
        hle.memory.write_bytes(heap_va, &[0xC3]).unwrap();
        cpu.regs.rip = heap_va;
        assert!(matches!(
            cpu.run(&mut hle, 16),
            Err(CpuTrap::NxInstructionFetch(va)) if va == heap_va
        ));
    }
}
