//! `zf-cpu`: Clean-Room `x86_64` User-Space Guest Execution Engine & End-to-End Game Runner.
//!
//! Executes real unencrypted `x86_64` guest machine code inside `HleKernel`'s `W^X` virtual memory:
//! - Enforces `PagePerms.exec` (`NX` bit) on every instruction fetch.
//! - Traps Windows/Xbox Series GDK `PE32+` Import Address Table (`IAT`) indirect calls
//!   (`CALL QWORD PTR [RIP + disp32]`) into `HleKernel::dispatch_import` via Microsoft x64 ABI.
//! - Traps PlayStation Orbis/Prospero `ELF64` `SYSCALL` (`0F 05`) instructions into
//!   `HleKernel` via System V FreeBSD AMD64 ABI.
//! - Includes clean-room `x86_64` builders for interactive, controller-driven Xbox GDK (`PE32+`)
//!   and PlayStation (`ELF64`) homebrew mini-games that allocate guest memory, poll gamepad state,
//!   render dynamic pixels into guest RAM, and present through the Z3-verified Zero GPU pipeline.

use std::collections::HashMap;

use zf_abi::{CallingConvention, CanonicalCallFrame, GuestRegsX64};
use zf_core::{ConsolePlatform, UnifiedPadState};
use zf_gpu::{
    ConsoleGpuCommand, DesktopRenderGraph, GpuPipelineError, GuestFrameInputs, RenderedFrameOutput,
};
use zf_hle::{HleError, HleKernel, PagePerms};
use zf_loader::{parse_executable, BinaryFormat, LoadedImage, LoaderError};
use zf_shader::gfx10_asm;
use zf_zero_kernels::{encode_morton_sw4kb, AlignedBuffer};

pub const HLE_THUNK_BASE_VA: u64 = 0x0000_7FFF_0000_0000;
pub const RETURN_SENTINEL_VA: u64 = 0x0000_7FFE_DEAD_0000;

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
    pub exit_rax: u64,
    pub guest_framebuffer_va: u64,
    pub player_pos: (u32, u32),
}

/// User-space `x86_64` execution context bound to an `HleKernel`.
pub struct GuestCpuX64 {
    pub regs: GuestRegsX64,
    pub instructions_executed: u64,
    pub hle_calls_dispatched: u64,
    pub thunks: HashMap<u64, (String, String)>,
    pub submitted_fb_va: u64,
    pub submitted_fb_dims: (usize, usize),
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
            instructions_executed: 0,
            hle_calls_dispatched: 0,
            thunks: HashMap::new(),
            submitted_fb_va: 0,
            submitted_fb_dims: (0, 0),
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
    ) -> Result<LoadedImage, CpuTrap> {
        let img = parse_executable(raw_binary)?;
        hle.memory.map_loaded_image(&img, raw_binary)?;

        let stack_base = hle.memory.alloc(65536, PagePerms::RW, "guest_stack")?;
        self.regs = GuestRegsX64 {
            rsp: stack_base + 65536 - 64,
            rip: img.entry_point_va,
            ..Default::default()
        };
        self.push_u64(hle, RETURN_SENTINEL_VA)?;

        if img.format == BinaryFormat::Pe64 {
            self.install_pe64_iat_thunks(hle, &img, raw_binary)?;
        }
        Ok(img)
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
                let state_va = frame.args[1];
                if state_va != 0 {
                    let norm = hle.pad.normalized(0.08);
                    let lx = (norm.left_stick.0 * 1000.0) as i32;
                    let ly = (norm.left_stick.1 * 1000.0) as i32;
                    let mut pkt = [0u8; 12];
                    pkt[0..4].copy_from_slice(&norm.buttons_mask.to_le_bytes());
                    pkt[4..8].copy_from_slice(&lx.to_le_bytes());
                    pkt[8..12].copy_from_slice(&ly.to_le_bytes());
                    hle.memory.write_bytes(state_va, &pkt)?;
                }
                Ok(0)
            }
            ("d3d12_xs.dll", "D3D12PresentTiledFrame") => {
                self.submitted_fb_va = frame.args[0];
                self.submitted_fb_dims = (frame.args[1] as usize, frame.args[2] as usize);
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
                let state_va = frame.args[0];
                if state_va != 0 {
                    let norm = hle.pad.normalized(0.08);
                    let lx = (norm.left_stick.0 * 1000.0) as i32;
                    let ly = (norm.left_stick.1 * 1000.0) as i32;
                    let mut pkt = [0u8; 12];
                    pkt[0..4].copy_from_slice(&norm.buttons_mask.to_le_bytes());
                    pkt[4..8].copy_from_slice(&lx.to_le_bytes());
                    pkt[8..12].copy_from_slice(&ly.to_le_bytes());
                    hle.memory.write_bytes(state_va, &pkt)?;
                }
                Ok(0)
            }
            602 => {
                self.submitted_fb_va = frame.args[0];
                self.submitted_fb_dims = (frame.args[1] as usize, frame.args[2] as usize);
                hle.video_flip_count += 1;
                Ok(0)
            }
            _ => hle.dispatch_freebsd_syscall(&frame),
        };
        frame.write_return(&mut self.regs, res);
        Ok(())
    }

    /// Executes guest `x86_64` machine code until top-level `RET` or `max_steps`.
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

    fn step_one(&mut self, hle: &mut HleKernel, rip: u64, bytes: &[u8]) -> Result<(), CpuTrap> {
        let mut pos = 0usize;
        let mut rex_w = false;
        let mut rex_r = 0u8;
        let mut rex_b = 0u8;

        if !bytes.is_empty() && (0x40..=0x4F).contains(&bytes[0]) {
            let rex = bytes[0];
            rex_w = (rex & 0x08) != 0;
            rex_r = (rex & 0x04) << 1;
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
            0xC3 => {
                self.regs.rip = self.pop_u64(hle)?;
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
            0x88 | 0x89 => {
                let modrm = bytes[pos];
                let reg = ((modrm >> 3) & 7) | rex_r;
                let (ea_or_reg, consumed) = self.decode_modrm(rip, bytes, pos, rex_b);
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
                let (ea_or_reg, consumed) = self.decode_modrm(rip, bytes, pos, rex_b);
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
                let (ea_or_reg, consumed) = self.decode_modrm(rip, bytes, pos, rex_b);
                self.regs.rip = rip + (pos as u64) + (consumed as u64);
                if let ModRmTarget::Mem(addr) = ea_or_reg {
                    self.set_reg(reg, if rex_w { addr } else { addr & 0xFFFF_FFFF });
                }
            }
            0x01 | 0x09 | 0x21 | 0x29 | 0x31 | 0x39 => {
                let modrm = bytes[pos];
                let reg = ((modrm >> 3) & 7) | rex_r;
                let (ModRmTarget::Reg(rm), consumed) = self.decode_modrm(rip, bytes, pos, rex_b)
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
                let (ModRmTarget::Reg(rm), consumed) = self.decode_modrm(rip, bytes, pos, rex_b)
                else {
                    return Err(CpuTrap::UnsupportedOpcode {
                        rip,
                        byte0: op,
                        byte1: modrm,
                    });
                };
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
                let a = if rex_w {
                    self.get_reg(rm)
                } else {
                    self.get_reg(rm) & 0xFFFF_FFFF
                };
                let b = if rex_w { imm } else { imm & 0xFFFF_FFFF };
                match subop {
                    0 => {
                        let r = a.wrapping_add(b);
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_logic(r);
                    }
                    1 => {
                        let r = a | b;
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_logic(r);
                    }
                    4 => {
                        let r = a & b;
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_logic(r);
                    }
                    5 => {
                        let r = a.wrapping_sub(b);
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
                        self.update_flags_sub(a, b, r);
                    }
                    6 => {
                        let r = a ^ b;
                        self.set_reg(rm, if rex_w { r } else { r & 0xFFFF_FFFF });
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
                let (ModRmTarget::Reg(rm), consumed) = self.decode_modrm(rip, bytes, pos, rex_b)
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
                let (target, consumed) = self.decode_modrm(rip, bytes, pos, rex_b);
                let next_rip = rip + (pos as u64) + (consumed as u64);
                match subop {
                    0 | 1 => {
                        let ModRmTarget::Reg(rm) = target else {
                            return Err(CpuTrap::UnsupportedOpcode {
                                rip,
                                byte0: op,
                                byte1: modrm,
                            });
                        };
                        let v = self.get_reg(rm);
                        let r = if subop == 0 {
                            v.wrapping_add(1)
                        } else {
                            v.wrapping_sub(1)
                        };
                        self.set_reg(rm, r);
                        self.update_flags_logic(r);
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
                    0xAF => {
                        let modrm = bytes[pos];
                        let reg = ((modrm >> 3) & 7) | rex_r;
                        let (ModRmTarget::Reg(rm), consumed) =
                            self.decode_modrm(rip, bytes, pos, rex_b)
                        else {
                            return Err(CpuTrap::UnsupportedOpcode {
                                rip,
                                byte0: op,
                                byte1: op2,
                            });
                        };
                        self.regs.rip = rip + (pos as u64) + (consumed as u64);
                        let prod =
                            (self.get_reg(reg) as i64).wrapping_mul(self.get_reg(rm) as i64) as u64;
                        self.set_reg(reg, prod);
                    }
                    0xB6 => {
                        let modrm = bytes[pos];
                        let reg = ((modrm >> 3) & 7) | rex_r;
                        let (target, consumed) = self.decode_modrm(rip, bytes, pos, rex_b);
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
            let idx_reg = (sib >> 3) & 7;
            let base_reg = (sib & 7) | rex_b;
            let base = if mod_bits == 0 && (sib & 7) == 5 {
                0
            } else {
                self.get_reg(base_reg)
            };
            let index = if idx_reg == 4 {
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

fn emit_shared_64x40_pixel_kernel(code: &mut Vec<u8>) {
    // Assumes:
    //   r12 = guest framebuffer base VA
    //   r8  = player_x (in 0..64)
    //   r9  = player_y (in 0..40)
    //   r13 = buttons_mask
    // Writes (player_x: u32, player_y: u32) at [r12 + 0x1000] and 64x40=2560 intensity bytes at [r12 + 0..2560]
    code.extend_from_slice(&[0x45, 0x89, 0x84, 0x24, 0x00, 0x10, 0x00, 0x00]); // mov [r12+0x1000], r8d
    code.extend_from_slice(&[0x45, 0x89, 0x8C, 0x24, 0x04, 0x10, 0x00, 0x00]); // mov [r12+0x1004], r9d

    code.extend_from_slice(&[0x4C, 0x89, 0xE3]); // mov rbx, r12
    code.extend_from_slice(&[0x31, 0xF6]);       // xor esi, esi (y = 0)
    let loop_y = code.len();
    code.extend_from_slice(&[0x31, 0xFF]);       // xor edi, edi (x = 0)
    let loop_x = code.len();

    // Background horizon & grid: eax = ((x * 2 + y) & 63) + 28
    code.extend_from_slice(&[0x48, 0x89, 0xF8]);
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x01]);
    code.extend_from_slice(&[0x48, 0x01, 0xF0]);
    code.extend_from_slice(&[0x48, 0x83, 0xE0, 0x3F]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x1C]);

    // Check |x - player_x| <= 3 && |y - player_y| <= 3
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
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 0x00]); // cmp r13, 0
    code.extend_from_slice(&[0x74, 0x04]);             // je +4
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x14]); // add rax, 20 -> 255 HDR flare!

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

/// Assembles a clean-room playable **Xbox Series GDK (`PE32+`, MS x64 ABI)** interactive mini-game!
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

    // IAT slots: 0x2030 (XGameRuntimeInitialize), 0x2040 (XInputGetState), 0x2050 (VirtualAlloc), 0x2060 (D3D12PresentTiledFrame)
    emit_call_iat(&mut code, 0x2030);

    code.extend_from_slice(&[0x31, 0xC9]);
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x20]);
    emit_call_iat(&mut code, 0x2040);

    code.extend_from_slice(&[0x31, 0xC9]);
    code.extend_from_slice(&[0xBA]);
    code.extend_from_slice(&16384u32.to_le_bytes());
    emit_call_iat(&mut code, 0x2050);
    code.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax

    // player_x = 32 + (lx >> 6), player_y = 20 + (ly >> 7)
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

    // CALL d3d12_xs!D3D12PresentTiledFrame(r12, 64, 40)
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
    buf[opt + 120..opt + 124].copy_from_slice(&0x2080u32.to_le_bytes()); // Import Directory at RVA 0x2080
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

    // Populate .idata (file 0x400 == RVA 0x2000):
    // IATs at 0x2030, 0x2040, 0x2050, 0x2060 (each 8B entry + 8B null terminator)
    // Descriptors at 0x2080..0x20E4
    // ILTs at 0x2100, 0x2110, 0x2120, 0x2130
    // Strings & Hint/Names starting at 0x2160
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

/// Assembles a clean-room playable **PlayStation Orbis/Prospero (`ELF64`, System V FreeBSD ABI)** mini-game!
pub fn build_playable_playstation_elf64_game(prospero: bool) -> Vec<u8> {
    let mut code: Vec<u8> = Vec::with_capacity(256);

    code.extend_from_slice(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]);

    // 1. FreeBSD/Orbis sys_mmap (#477): rax=477, rdi=0, rsi=16384, rdx=3 (RW), r10=0x1002
    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&477u32.to_le_bytes());
    code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
    code.extend_from_slice(&[0xBE]);
    code.extend_from_slice(&16384u32.to_le_bytes());
    code.extend_from_slice(&[0xBA, 3, 0, 0, 0]);
    code.extend_from_slice(&[0x41, 0xBA]);
    code.extend_from_slice(&0x1002u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    code.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax

    // 2. Orbis/Prospero HLE scePadReadState (#601): rax=601, rdi = rsp+16
    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&601u32.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x24, 0x10]); // lea rdi, [rsp+16]
    code.extend_from_slice(&[0x0F, 0x05]); // syscall

    // player_x = 32 + (lx >> 6), player_y = 20 + (ly >> 7)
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

    // 3. Orbis/Prospero HLE sceVideoOutSubmitFlip (#602): rax=602, rdi=r12, rsi=64, rdx=40
    code.extend_from_slice(&[0xB8]);
    code.extend_from_slice(&602u32.to_le_bytes());
    code.extend_from_slice(&[0x4C, 0x89, 0xE7]); // mov rdi, r12
    code.extend_from_slice(&[0xBE, 64, 0, 0, 0]);
    code.extend_from_slice(&[0xBA, 40, 0, 0, 0]);
    code.extend_from_slice(&[0x0F, 0x05]); // syscall

    code.extend_from_slice(&[0x31, 0xC0]);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x40]);
    code.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);

    let mut buf = vec![0u8; 0x500];
    buf[0..4].copy_from_slice(b"\x7FELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    buf[7] = 9; // FreeBSD / Orbis OSABI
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
    buf[ph0 + 4..ph0 + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[ph0 + 8..ph0 + 16].copy_from_slice(&0x200u64.to_le_bytes());
    buf[ph0 + 16..ph0 + 24].copy_from_slice(&0x0000_0008_0000_0200u64.to_le_bytes());
    buf[ph0 + 32..ph0 + 40].copy_from_slice(&0x300u64.to_le_bytes());
    buf[ph0 + 40..ph0 + 48].copy_from_slice(&0x300u64.to_le_bytes());
    buf[ph0 + 48..ph0 + 56].copy_from_slice(&0x4000u64.to_le_bytes());

    let ph1 = ph0 + 56;
    buf[ph1..ph1 + 4].copy_from_slice(&2u32.to_le_bytes()); // PT_DYNAMIC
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

/// Boots an unencrypted Xbox GDK `PE32+` or PlayStation `ELF64` executable in `GuestCpuX64`,
/// feeds it live `UnifiedPadState` controller input, reads the guest's `VirtualAlloc`/`mmap`
/// framebuffer from `GuestMemoryArena`, tiles it into `8x8` Morton surfaces, and renders it
/// through the 5 Z3-verified Tbench Zero GPU & audio kernels!
pub fn execute_guest_game_frame(
    raw_executable: &[u8],
    pad: UnifiedPadState,
    exposure: f32,
    warp_dt: f32,
    sharpness: f32,
) -> Result<(GuestExecutionReport, RenderedFrameOutput), CpuTrap> {
    let parsed_preview = parse_executable(raw_executable)?;
    let mut hle = HleKernel::new(parsed_preview.platform, ".");
    hle.pad = pad;

    let mut cpu = GuestCpuX64::new();
    let img = cpu.load_and_prepare(&mut hle, raw_executable)?;
    let exit_rax = cpu.run(&mut hle, 250_000)?;

    if cpu.submitted_fb_va == 0 {
        return Err(CpuTrap::MissingGuestFramebuffer);
    }
    let (w, h) = cpu.submitted_fb_dims;
    let pixels = w * h;
    let raw_fb = hle.memory.read_bytes(cpu.submitted_fb_va, pixels)?.to_vec();
    let hdr_pos = hle.memory.read_bytes(cpu.submitted_fb_va + 0x1000, 8)?;
    let px = u32::from_le_bytes([hdr_pos[0], hdr_pos[1], hdr_pos[2], hdr_pos[3]]);
    let py = u32::from_le_bytes([hdr_pos[4], hdr_pos[5], hdr_pos[6], hdr_pos[7]]);

    // Convert guest 8-bit intensity buffer into console-themed HDR RGB linear channels (0..6.0 nits)
    let mut lin_r = vec![0.0f32; pixels];
    let mut lin_g = vec![0.0f32; pixels];
    let mut lin_b = vec![0.0f32; pixels];
    let is_xbox = img.platform == ConsolePlatform::XboxSeriesGdk;

    for (i, &intensity_u8) in raw_fb.iter().enumerate() {
        let v = (intensity_u8 as f32) / 255.0;
        if v > 0.85 {
            // Player HDR sprite flare!
            if is_xbox {
                lin_r[i] = 0.6 * v;
                lin_g[i] = 4.8 * v; // Xbox Series Neon Emerald HDR
                lin_b[i] = 0.9 * v;
            } else {
                lin_r[i] = 0.7 * v;
                lin_g[i] = 2.2 * v;
                lin_b[i] = 5.2 * v; // PlayStation Astro Neon Cobalt HDR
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
    let freq = if pad.buttons_mask != 0 { 659.25f32 } else { 440.0f32 };
    for (f, ch) in audio_bed.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let t = (f as f32) / 48_000.0;
        let wave = (t * freq * std::f32::consts::TAU).sin() * 0.5;
        ch[0] = wave;
        ch[1] = wave;
        ch[2] = wave * 0.5;
        ch[3] = wave * 0.25;
    }

    let inputs = GuestFrameInputs {
        width: w,
        height: h,
        tiled_hdr_rgb: [
            encode_morton_sw4kb(h, w, &lin_r),
            encode_morton_sw4kb(h, w, &lin_g),
            encode_morton_sw4kb(h, w, &lin_b),
        ],
        motion_vx: AlignedBuffer::from_slice(&vec![pad.left_stick.0; pixels]),
        motion_vy: AlignedBuffer::from_slice(&vec![pad.left_stick.1; pixels]),
        audio_frames,
        audio_bed_4ch: audio_bed,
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
            exposure: exposure.clamp(0.05, 8.0),
        },
        ConsoleGpuCommand::AsyncFrameWarp {
            dt: warp_dt.clamp(0.0, 1.0),
        },
        ConsoleGpuCommand::ContrastAdaptiveSharpen {
            sharpness: sharpness.clamp(0.0, 1.0),
        },
        ConsoleGpuCommand::MixSpatialAudio {
            master_gain: 1.0,
            surround_gain: 0.75,
        },
        ConsoleGpuCommand::PresentFlip,
    ];

    let mut graph = DesktopRenderGraph::new(img.platform);
    let rendered = graph.execute_command_stream(&inputs, &cmds)?;

    let report = GuestExecutionReport {
        platform: img.platform,
        entry_point_va: img.entry_point_va,
        instructions_executed: cpu.instructions_executed,
        hle_calls_dispatched: cpu.hle_calls_dispatched,
        exit_rax,
        guest_framebuffer_va: cpu.submitted_fb_va,
        player_pos: (px, py),
    };
    Ok((report, rendered))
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

        // Move Xbox left stick right & down + press A button -> player sprite & pixels MUST shift!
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
