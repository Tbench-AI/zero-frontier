//! `zf-abi`: Cross-ABI Calling Convention & Register Frame Bridge.
//!
//! Xbox Series / One (GDK) uses the **Microsoft x64** calling convention:
//! - Integer/pointer args 0..4 in `RCX, RDX, R8, R9`
//! - 32-byte mandatory caller-allocated shadow space before return address
//! - Non-volatile `XMM6..XMM15`, `RBX, RBP, RDI, RSI, R12..R15`
//!
//! PlayStation 4 (Orbis) & PlayStation 5 (Prospero) use **System V AMD64 (FreeBSD)**:
//! - Integer/pointer args 0..6 in `RDI, RSI, RDX, RCX, R8, R9`
//! - 128-byte red zone below `RSP`, no shadow space
//! - `SYSCALL` clobbers `RCX`/`R11`, carries syscall number in `RAX`, Carry Flag (`CF`) indicates `errno`
//!
//! `zf-abi` normalizes guest register frames from either console ABI into a deterministic
//! `CanonicalCallFrame` so `zf-hle` syscall/import handlers remain 100% platform-agnostic.

use zf_core::ConsolePlatform;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallingConvention {
    /// Xbox Series / One GDK (`RCX, RDX, R8, R9`, 32B shadow space).
    MicrosoftX64,
    /// PlayStation Orbis / Prospero (`RDI, RSI, RDX, RCX, R8, R9`, 128B red zone).
    SystemVAmd64,
}

impl CallingConvention {
    pub fn for_platform(platform: ConsolePlatform) -> Self {
        match platform {
            ConsolePlatform::XboxSeriesGdk => Self::MicrosoftX64,
            ConsolePlatform::PlayStationOrbis | ConsolePlatform::PlayStationProspero => {
                Self::SystemVAmd64
            }
            ConsolePlatform::DesktopHomebrew => {
                if cfg!(target_os = "windows") {
                    Self::MicrosoftX64
                } else {
                    Self::SystemVAmd64
                }
            }
        }
    }

    pub fn shadow_space_bytes(self) -> usize {
        match self {
            Self::MicrosoftX64 => 32,
            Self::SystemVAmd64 => 0,
        }
    }

    pub fn red_zone_bytes(self) -> usize {
        match self {
            Self::MicrosoftX64 => 0,
            Self::SystemVAmd64 => 128,
        }
    }
}

/// Guest `x86_64` general-purpose register snapshot at an HLE thunk or `syscall` boundary.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GuestRegsX64 {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub rsp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
}

pub const RFLAGS_CARRY: u64 = 1 << 0;

/// ABI-normalized call frame holding up to 6 integer/pointer arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalCallFrame {
    pub convention: CallingConvention,
    pub syscall_or_ordinal: u64,
    pub args: [u64; 6],
}

impl CanonicalCallFrame {
    /// Extracts up to 6 arguments from a guest `x86_64` register state + stack slice
    /// (`stack_words` represents 8-byte words starting at `[RSP + 8]` after the return address).
    pub fn from_guest_call(
        convention: CallingConvention,
        regs: &GuestRegsX64,
        stack_after_ret: &[u64],
    ) -> Self {
        match convention {
            CallingConvention::MicrosoftX64 => {
                // [RSP+8..RSP+32] is 32B shadow space (4 u64 words); arg4 is at index 4, arg5 at index 5
                let arg4 = stack_after_ret.get(4).copied().unwrap_or(0);
                let arg5 = stack_after_ret.get(5).copied().unwrap_or(0);
                Self {
                    convention,
                    syscall_or_ordinal: regs.rax,
                    args: [regs.rcx, regs.rdx, regs.r8, regs.r9, arg4, arg5],
                }
            }
            CallingConvention::SystemVAmd64 => Self {
                convention,
                syscall_or_ordinal: regs.rax,
                args: [regs.rdi, regs.rsi, regs.rdx, regs.rcx, regs.r8, regs.r9],
            },
        }
    }

    /// Extracts a FreeBSD/Orbis/Prospero `SYSCALL` frame (`R10` replaces `RCX` because `SYSCALL` saves `RIP` in `RCX`).
    pub fn from_sysv_syscall(regs: &GuestRegsX64) -> Self {
        Self {
            convention: CallingConvention::SystemVAmd64,
            syscall_or_ordinal: regs.rax,
            args: [regs.rdi, regs.rsi, regs.rdx, regs.r10, regs.r8, regs.r9],
        }
    }

    /// Writes a return value (or FreeBSD `CF=1` + positive `errno`) back into guest registers.
    pub fn write_return(&self, regs: &mut GuestRegsX64, result: Result<u64, i32>) {
        match (self.convention, result) {
            (_, Ok(val)) => {
                regs.rax = val;
                regs.rflags &= !RFLAGS_CARRY;
            }
            (CallingConvention::MicrosoftX64, Err(nt_or_hresult)) => {
                regs.rax = (nt_or_hresult as i64) as u64;
            }
            (CallingConvention::SystemVAmd64, Err(errno)) => {
                regs.rax = errno.unsigned_abs() as u64;
                regs.rflags |= RFLAGS_CARRY;
            }
        }
    }
}

/// Synthesizes a deterministic `x86_64` ABI adapter trampoline byte sequence (`MOV` register shims + `JMP RAX`)
/// for ahead-of-time or JIT thunking from MS x64 -> SysV AMD64 or vice-versa.
pub fn emit_x64_thunk_stub(from: CallingConvention, to: CallingConvention, target_addr: u64) -> Vec<u8> {
    let mut code = Vec::with_capacity(32);
    match (from, to) {
        (CallingConvention::MicrosoftX64, CallingConvention::MicrosoftX64)
        | (CallingConvention::SystemVAmd64, CallingConvention::SystemVAmd64) => {
            // movabs rax, target_addr; jmp rax
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&target_addr.to_le_bytes());
            code.extend_from_slice(&[0xFF, 0xE0]);
        }
        (CallingConvention::MicrosoftX64, CallingConvention::SystemVAmd64) => {
            // Remap MS x64 (RCX, RDX, R8, R9) -> SysV (RDI, RSI, RDX, RCX)
            // mov rdi, rcx (48 89 CF)
            // mov rsi, rdx (48 89 D6)
            // mov rdx, r8  (4C 89 C2)
            // mov rcx, r9  (4C 89 C9)
            // movabs rax, target_addr; jmp rax
            code.extend_from_slice(&[
                0x48, 0x89, 0xCF,
                0x48, 0x89, 0xD6,
                0x4C, 0x89, 0xC2,
                0x4C, 0x89, 0xC9,
                0x48, 0xB8,
            ]);
            code.extend_from_slice(&target_addr.to_le_bytes());
            code.extend_from_slice(&[0xFF, 0xE0]);
        }
        (CallingConvention::SystemVAmd64, CallingConvention::MicrosoftX64) => {
            // Remap SysV (RDI, RSI, RDX, RCX) -> MS x64 (RCX, RDX, R8, R9)
            // mov r9, rcx  (49 89 C9)
            // mov r8, rdx  (49 89 D0)
            // mov rdx, rsi (48 89 F2)
            // mov rcx, rdi (48 89 F9)
            // movabs rax, target_addr; jmp rax
            code.extend_from_slice(&[
                0x49, 0x89, 0xC9,
                0x49, 0x89, 0xD0,
                0x48, 0x89, 0xF2,
                0x48, 0x89, 0xF9,
                0x48, 0xB8,
            ]);
            code.extend_from_slice(&target_addr.to_le_bytes());
            code.extend_from_slice(&[0xFF, 0xE0]);
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ms_x64_and_sysv_frame_extraction() {
        let mut regs = GuestRegsX64 {
            rcx: 10,
            rdx: 20,
            r8: 30,
            r9: 40,
            ..Default::default()
        };
        let stack = [0, 0, 0, 0, 50, 60]; // 4 shadow words + arg4 + arg5
        let ms = CanonicalCallFrame::from_guest_call(CallingConvention::MicrosoftX64, &regs, &stack);
        assert_eq!(ms.args, [10, 20, 30, 40, 50, 60]);

        regs.rax = 477; // FreeBSD mmap
        regs.rdi = 0x1000;
        regs.rsi = 0x10000;
        regs.rdx = 3;
        regs.r10 = 0x1002;
        regs.r8 = u64::MAX;
        regs.r9 = 0;
        let mut sc = CanonicalCallFrame::from_sysv_syscall(&regs);
        assert_eq!(sc.syscall_or_ordinal, 477);
        assert_eq!(sc.args[3], 0x1002);

        sc.write_return(&mut regs, Err(12)); // ENOMEM
        assert_eq!(regs.rax, 12);
        assert_ne!(regs.rflags & RFLAGS_CARRY, 0);
        sc.write_return(&mut regs, Ok(0x2000_0000));
        assert_eq!(regs.rax, 0x2000_0000);
        assert_eq!(regs.rflags & RFLAGS_CARRY, 0);
    }

    #[test]
    fn test_thunk_stub_emission() {
        let stub = emit_x64_thunk_stub(
            CallingConvention::MicrosoftX64,
            CallingConvention::SystemVAmd64,
            0x0000_7FF6_1234_5678,
        );
        assert_eq!(stub.len(), 24);
        assert_eq!(&stub[stub.len() - 2..], &[0xFF, 0xE0]); // jmp rax
    }
}
