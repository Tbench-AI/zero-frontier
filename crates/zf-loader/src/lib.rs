//! `zf-loader`: Clean-Room Multi-Console Executable Parser & Segment Mapper.
//!
//! Supports:
//! 1. **PE32+ (`x86_64`)** user-space executables (Xbox Series / One GDK & Windows x64 homebrew).
//! 2. **ELF64 (`x86_64`)** user-space executables (PlayStation Orbis / Prospero unencrypted ELF64 & SysV/FreeBSD homebrew).
//!
//! **Strict Clean-Room Enforcement**: Encrypted console containers (such as encrypted PlayStation SELF
//! files or encrypted Xbox XVD volumes) are explicitly detected and rejected. Zero-Frontier never ships
//! cryptographic keys, firmware dumps, or DRM circumvention routines.

use std::fmt;
use zf_core::{sha256_hex, ConsolePlatform};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoaderError {
    TooSmall(usize),
    EncryptedContainerUnsupported(&'static str),
    UnknownBinaryFormat,
    MalformedHeader(&'static str),
    UnsupportedArchitecture(u16),
    SectionOutOfBounds(&'static str),
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooSmall(n) => write!(f, "binary too small ({n} bytes)"),
            Self::EncryptedContainerUnsupported(kind) => write!(
                f,
                "clean-room policy refusal: encrypted container ({kind}) is unsupported; supply an unencrypted legal dump or homebrew binary"
            ),
            Self::UnknownBinaryFormat => write!(f, "unrecognized executable header (expected PE32+ or ELF64)"),
            Self::MalformedHeader(msg) => write!(f, "malformed binary header: {msg}"),
            Self::UnsupportedArchitecture(m) => write!(f, "unsupported machine architecture: 0x{m:04x}"),
            Self::SectionOutOfBounds(msg) => write!(f, "segment/section exceeds file bounds: {msg}"),
        }
    }
}

impl std::error::Error for LoaderError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryFormat {
    Pe64,
    Elf64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorySegment {
    pub name: String,
    pub virtual_addr: u64,
    pub virtual_size: u64,
    pub file_offset: usize,
    pub file_size: usize,
    pub readable: bool,
    pub writable: bool,
    pub executable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedSymbol {
    pub module: String,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedImage {
    pub format: BinaryFormat,
    pub platform: ConsolePlatform,
    pub sha256: String,
    pub image_base: u64,
    pub entry_point_va: u64,
    pub segments: Vec<MemorySegment>,
    pub imported_modules: Vec<String>,
    pub imported_symbols: Vec<ImportedSymbol>,
    pub relocations_dir64: Vec<u64>,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, LoaderError> {
    let s = buf.get(off..off + 2).ok_or(LoaderError::MalformedHeader("u16 out of range"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, LoaderError> {
    let s = buf.get(off..off + 4).ok_or(LoaderError::MalformedHeader("u32 out of range"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, LoaderError> {
    let s = buf.get(off..off + 8).ok_or(LoaderError::MalformedHeader("u64 out of range"))?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn read_cstr(buf: &[u8], off: usize) -> Result<String, LoaderError> {
    if off >= buf.len() {
        return Err(LoaderError::MalformedHeader("cstring offset out of bounds"));
    }
    let slice = &buf[off..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len().min(256));
    Ok(String::from_utf8_lossy(&slice[..end]).into_owned())
}

/// Parses an unencrypted PE32+ (`x86_64`) or ELF64 (`x86_64`) image in clean-room mode.
pub fn parse_executable(bytes: &[u8]) -> Result<LoadedImage, LoaderError> {
    if bytes.len() < 64 {
        return Err(LoaderError::TooSmall(bytes.len()));
    }

    // 1. Strict Clean-Room Encryption / DRM Refusal Gate
    if bytes.starts_with(&[0x4F, 0x15, 0x3D, 0x1D]) {
        return Err(LoaderError::EncryptedContainerUnsupported("PlayStation Orbis SELF"));
    }
    if bytes.starts_with(&[0x54, 0x14, 0xF5, 0xEE]) {
        return Err(LoaderError::EncryptedContainerUnsupported("PlayStation Prospero SELF"));
    }
    if bytes.len() >= 0x208 && &bytes[0x200..0x208] == b"Msft-xvd" {
        return Err(LoaderError::EncryptedContainerUnsupported("Xbox XVD encrypted volume"));
    }

    // 2. Dispatch to PE32+ or ELF64 parser
    if bytes.starts_with(b"MZ") {
        parse_pe64(bytes)
    } else if bytes.starts_with(b"\x7FELF") {
        parse_elf64(bytes)
    } else {
        Err(LoaderError::UnknownBinaryFormat)
    }
}

fn rva_to_offset(rva: u32, segments: &[MemorySegment], image_base: u64) -> Option<usize> {
    let target_va = image_base.wrapping_add(rva as u64);
    for seg in segments {
        let seg_end = seg.virtual_addr.saturating_add(seg.virtual_size.max(seg.file_size as u64));
        if target_va >= seg.virtual_addr && target_va < seg_end {
            let delta = (target_va - seg.virtual_addr) as usize;
            if delta < seg.file_size {
                return Some(seg.file_offset + delta);
            }
        }
    }
    None
}

fn parse_pe64(bytes: &[u8]) -> Result<LoadedImage, LoaderError> {
    let pe_off = read_u32_le(bytes, 0x3C)? as usize;
    if bytes.get(pe_off..pe_off + 4) != Some(b"PE\0\0") {
        return Err(LoaderError::MalformedHeader("missing PE\\0\\0 signature"));
    }

    let coff_off = pe_off + 4;
    let machine = read_u16_le(bytes, coff_off)?;
    if machine != 0x8664 {
        return Err(LoaderError::UnsupportedArchitecture(machine));
    }
    let num_sections = read_u16_le(bytes, coff_off + 2)? as usize;
    let opt_hdr_size = read_u16_le(bytes, coff_off + 16)? as usize;
    let opt_off = coff_off + 20;
    if opt_hdr_size < 112 || opt_off + opt_hdr_size > bytes.len() {
        return Err(LoaderError::MalformedHeader("truncated PE32+ optional header"));
    }

    let magic = read_u16_le(bytes, opt_off)?;
    if magic != 0x020B {
        return Err(LoaderError::MalformedHeader("expected PE32+ (0x020B) optional header"));
    }

    let entry_rva = read_u32_le(bytes, opt_off + 16)?;
    let image_base = read_u64_le(bytes, opt_off + 24)?;
    let num_rva_sizes = read_u32_le(bytes, opt_off + 108)? as usize;

    let sec_table_off = opt_off + opt_hdr_size;
    if sec_table_off + num_sections * 40 > bytes.len() {
        return Err(LoaderError::MalformedHeader("section headers exceed file size"));
    }

    let mut segments = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let sh = sec_table_off + i * 40;
        let raw_name = &bytes[sh..sh + 8];
        let name_end = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
        let name = String::from_utf8_lossy(&raw_name[..name_end]).into_owned();
        let virtual_size = read_u32_le(bytes, sh + 8)? as u64;
        let virtual_rva = read_u32_le(bytes, sh + 12)? as u64;
        let raw_size = read_u32_le(bytes, sh + 16)? as usize;
        let raw_ptr = read_u32_le(bytes, sh + 20)? as usize;
        let chars = read_u32_le(bytes, sh + 36)?;

        if raw_size > 0 && raw_ptr.saturating_add(raw_size) > bytes.len() {
            return Err(LoaderError::SectionOutOfBounds("PE section raw data out of bounds"));
        }

        segments.push(MemorySegment {
            name,
            virtual_addr: image_base.wrapping_add(virtual_rva),
            virtual_size: virtual_size.max(raw_size as u64),
            file_offset: raw_ptr,
            file_size: raw_size,
            executable: (chars & 0x2000_0000) != 0,
            readable: (chars & 0x4000_0000) != 0,
            writable: (chars & 0x8000_0000) != 0,
        });
    }

    let data_dir_off = opt_off + 112;
    let mut imported_modules = Vec::new();
    let mut imported_symbols = Vec::new();

    // Parse Import Directory (index 1)
    if num_rva_sizes > 1 && data_dir_off + 16 <= opt_off + opt_hdr_size {
        let import_rva = read_u32_le(bytes, data_dir_off + 8)?;
        let import_size = read_u32_le(bytes, data_dir_off + 12)?;
        if import_rva != 0 && import_size >= 20 {
            if let Some(mut desc_off) = rva_to_offset(import_rva, &segments, image_base) {
                while desc_off + 20 <= bytes.len() {
                    let ilt_rva = read_u32_le(bytes, desc_off)?;
                    let name_rva = read_u32_le(bytes, desc_off + 12)?;
                    let iat_rva = read_u32_le(bytes, desc_off + 16)?;
                    if ilt_rva == 0 && name_rva == 0 && iat_rva == 0 {
                        break;
                    }
                    if let Some(name_off) = rva_to_offset(name_rva, &segments, image_base) {
                        let dll_name = read_cstr(bytes, name_off)?;
                        let thunk_rva = if ilt_rva != 0 { ilt_rva } else { iat_rva };
                        if let Some(mut t_off) = rva_to_offset(thunk_rva, &segments, image_base) {
                            while t_off + 8 <= bytes.len() {
                                let entry = read_u64_le(bytes, t_off)?;
                                if entry == 0 {
                                    break;
                                }
                                let sym_name = if (entry & (1u64 << 63)) != 0 {
                                    format!("ordinal#{}", entry & 0xFFFF)
                                } else if let Some(hn_off) =
                                    rva_to_offset((entry & 0x7FFF_FFFF) as u32, &segments, image_base)
                                {
                                    if hn_off + 2 < bytes.len() {
                                        read_cstr(bytes, hn_off + 2)?
                                    } else {
                                        "unknown".to_string()
                                    }
                                } else {
                                    "unknown".to_string()
                                };
                                imported_symbols.push(ImportedSymbol {
                                    module: dll_name.clone(),
                                    name: sym_name,
                                });
                                t_off += 8;
                            }
                        }
                        imported_modules.push(dll_name);
                    }
                    desc_off += 20;
                }
            }
        }
    }

    // Parse Base Relocations (index 5)
    let mut relocations_dir64 = Vec::new();
    if num_rva_sizes > 5 && data_dir_off + 48 <= opt_off + opt_hdr_size {
        let reloc_rva = read_u32_le(bytes, data_dir_off + 40)?;
        let reloc_size = read_u32_le(bytes, data_dir_off + 44)? as usize;
        if reloc_rva != 0 && reloc_size >= 8 {
            if let Some(start_off) = rva_to_offset(reloc_rva, &segments, image_base) {
                let end_off = (start_off + reloc_size).min(bytes.len());
                let mut cur = start_off;
                while cur + 8 <= end_off {
                    let page_rva = read_u32_le(bytes, cur)? as u64;
                    let block_size = read_u32_le(bytes, cur + 4)? as usize;
                    if block_size < 8 || cur + block_size > end_off {
                        break;
                    }
                    let count = (block_size - 8) / 2;
                    for idx in 0..count {
                        let word = read_u16_le(bytes, cur + 8 + idx * 2)?;
                        let rtype = word >> 12;
                        let roff = (word & 0x0FFF) as u64;
                        if rtype == 10 {
                            // IMAGE_REL_BASED_DIR64
                            relocations_dir64.push(image_base + page_rva + roff);
                        }
                    }
                    cur += block_size;
                }
            }
        }
    }

    let is_xbox_gdk = imported_modules.iter().any(|m| {
        let lower = m.to_ascii_lowercase();
        lower.contains("kernelx")
            || lower.contains("xgameruntime")
            || lower.contains("d3d12_xs")
            || lower.contains("xinput")
    });

    let platform = if is_xbox_gdk {
        ConsolePlatform::XboxSeriesGdk
    } else {
        ConsolePlatform::DesktopHomebrew
    };

    Ok(LoadedImage {
        format: BinaryFormat::Pe64,
        platform,
        sha256: sha256_hex(bytes),
        image_base,
        entry_point_va: image_base.wrapping_add(entry_rva as u64),
        segments,
        imported_modules,
        imported_symbols,
        relocations_dir64,
    })
}

fn parse_elf64(bytes: &[u8]) -> Result<LoadedImage, LoaderError> {
    let ei_class = bytes[4];
    let ei_data = bytes[5];
    let ei_osabi = bytes[7];
    if ei_class != 2 || ei_data != 1 {
        return Err(LoaderError::MalformedHeader("expected 64-bit little-endian ELF64"));
    }

    let e_type = read_u16_le(bytes, 16)?;
    let e_machine = read_u16_le(bytes, 18)?;
    if e_machine != 62 {
        return Err(LoaderError::UnsupportedArchitecture(e_machine));
    }

    let e_entry = read_u64_le(bytes, 24)?;
    let e_phoff = read_u64_le(bytes, 32)? as usize;
    let e_phentsize = read_u16_le(bytes, 54)? as usize;
    let e_phnum = read_u16_le(bytes, 56)? as usize;

    if e_phnum > 0 && (e_phentsize < 56 || e_phoff.saturating_add(e_phnum * e_phentsize) > bytes.len()) {
        return Err(LoaderError::MalformedHeader("ELF64 program headers exceed file bounds"));
    }

    let mut segments = Vec::new();
    let mut image_base = u64::MAX;
    let mut dyn_offset_size: Option<(usize, usize)> = None;
    let mut has_sce_segment = false;

    for i in 0..e_phnum {
        let ph = e_phoff + i * e_phentsize;
        let p_type = read_u32_le(bytes, ph)?;
        let p_flags = read_u32_le(bytes, ph + 4)?;
        let p_offset = read_u64_le(bytes, ph + 8)? as usize;
        let p_vaddr = read_u64_le(bytes, ph + 16)?;
        let p_filesz = read_u64_le(bytes, ph + 32)? as usize;
        let p_memsz = read_u64_le(bytes, ph + 40)?;

        if p_filesz > 0 && p_offset.saturating_add(p_filesz) > bytes.len() {
            return Err(LoaderError::SectionOutOfBounds("ELF64 segment exceeds file bounds"));
        }

        if (0x6100_0000..=0x6100_FFFF).contains(&p_type) {
            has_sce_segment = true;
        }

        if p_type == 1 {
            // PT_LOAD
            if p_vaddr < image_base {
                image_base = p_vaddr;
            }
            segments.push(MemorySegment {
                name: format!("PT_LOAD#{i}"),
                virtual_addr: p_vaddr,
                virtual_size: p_memsz.max(p_filesz as u64),
                file_offset: p_offset,
                file_size: p_filesz,
                executable: (p_flags & 1) != 0,
                writable: (p_flags & 2) != 0,
                readable: (p_flags & 4) != 0,
            });
        } else if p_type == 2 {
            // PT_DYNAMIC
            dyn_offset_size = Some((p_offset, p_filesz));
        }
    }

    if image_base == u64::MAX {
        image_base = 0;
    }

    // Parse PT_DYNAMIC DT_NEEDED + DT_STRTAB if present
    let mut imported_modules = Vec::new();
    if let Some((dyn_off, dyn_sz)) = dyn_offset_size {
        let mut needed_str_offsets = Vec::new();
        let mut strtab_va: Option<u64> = None;
        let count = dyn_sz / 16;
        for i in 0..count {
            let entry_off = dyn_off + i * 16;
            if entry_off + 16 > bytes.len() {
                break;
            }
            let d_tag = read_u64_le(bytes, entry_off)?;
            let d_val = read_u64_le(bytes, entry_off + 8)?;
            if d_tag == 0 {
                break;
            } else if d_tag == 1 {
                // DT_NEEDED
                needed_str_offsets.push(d_val as usize);
            } else if d_tag == 5 {
                // DT_STRTAB
                strtab_va = Some(d_val);
            }
        }
        if let Some(stva) = strtab_va {
            for seg in &segments {
                if stva >= seg.virtual_addr && stva < seg.virtual_addr + (seg.file_size as u64) {
                    let base_off = seg.file_offset + (stva - seg.virtual_addr) as usize;
                    for noff in &needed_str_offsets {
                        if let Ok(s) = read_cstr(bytes, base_off + *noff) {
                            if !s.is_empty() {
                                imported_modules.push(s);
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    let is_prospero = imported_modules
        .iter()
        .any(|m| m.contains("Agc") || m.contains("Prospero"))
        || e_type == 0xFE18;
    let is_orbis = ei_osabi == 9
        || has_sce_segment
        || (0xFE00..0xFE18).contains(&e_type)
        || imported_modules
            .iter()
            .any(|m| m.contains("libSce") || m.contains("libkernel"));

    let platform = if is_prospero {
        ConsolePlatform::PlayStationProspero
    } else if is_orbis {
        ConsolePlatform::PlayStationOrbis
    } else {
        ConsolePlatform::DesktopHomebrew
    };

    Ok(LoadedImage {
        format: BinaryFormat::Elf64,
        platform,
        sha256: sha256_hex(bytes),
        image_base,
        entry_point_va: e_entry,
        segments,
        imported_modules,
        imported_symbols: Vec::new(),
        relocations_dir64: Vec::new(),
    })
}

/// Synthesizes a clean-room minimal Xbox Series GDK PE32+ (`x86_64`) executable for testing & demos.
pub fn build_minimal_pe64_gdk(code_bytes: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 0x600];
    // DOS header
    buf[0..2].copy_from_slice(b"MZ");
    buf[0x3C..0x40].copy_from_slice(&(0x80u32).to_le_bytes());

    // PE\0\0 + COFF
    let pe = 0x80usize;
    buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
    buf[pe + 4..pe + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
    buf[pe + 6..pe + 8].copy_from_slice(&2u16.to_le_bytes()); // 2 sections (.text, .idata)
    buf[pe + 20..pe + 22].copy_from_slice(&0x00F0u16.to_le_bytes()); // SizeOfOptionalHeader (240)
    buf[pe + 22..pe + 24].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // Optional Header PE32+
    let opt = pe + 24;
    buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
    buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    buf[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes()); // ImageBase
    buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    buf[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    buf[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes()); // SizeOfImage
    buf[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    buf[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // CONSOLE
    buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
    // Import Directory at RVA 0x2000, size 40
    buf[opt + 120..opt + 124].copy_from_slice(&0x2000u32.to_le_bytes());
    buf[opt + 124..opt + 128].copy_from_slice(&40u32.to_le_bytes());

    // Section 0: .text -> RVA 0x1000, file offset 0x200, size 0x200
    let sh0 = opt + 240;
    buf[sh0..sh0 + 5].copy_from_slice(b".text");
    buf[sh0 + 8..sh0 + 12].copy_from_slice(&(code_bytes.len().max(16) as u32).to_le_bytes());
    buf[sh0 + 12..sh0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[sh0 + 16..sh0 + 20].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[sh0 + 20..sh0 + 24].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[sh0 + 36..sh0 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE | EXECUTE | READ

    // Section 1: .idata -> RVA 0x2000, file offset 0x400, size 0x200
    let sh1 = sh0 + 40;
    buf[sh1..sh1 + 6].copy_from_slice(b".idata");
    buf[sh1 + 8..sh1 + 12].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[sh1 + 12..sh1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
    buf[sh1 + 16..sh1 + 20].copy_from_slice(&0x0200u32.to_le_bytes());
    buf[sh1 + 20..sh1 + 24].copy_from_slice(&0x0400u32.to_le_bytes());
    buf[sh1 + 36..sh1 + 40].copy_from_slice(&0x4000_0040u32.to_le_bytes()); // INITIALIZED_DATA | READ

    // Copy .text code
    let copy_len = code_bytes.len().min(0x200);
    buf[0x200..0x200 + copy_len].copy_from_slice(&code_bytes[..copy_len]);

    // Populate .idata: 1 import descriptor for `xgameruntime.dll` -> `XGameRuntimeInitialize`
    let id = 0x400usize;
    buf[id..id + 4].copy_from_slice(&0x2030u32.to_le_bytes()); // ILT RVA
    buf[id + 12..id + 16].copy_from_slice(&0x2050u32.to_le_bytes()); // Name RVA
    buf[id + 16..id + 20].copy_from_slice(&0x2030u32.to_le_bytes()); // IAT RVA
    // ILT at offset 0x430 (RVA 0x2030) -> Hint/Name at RVA 0x2070
    buf[0x430..0x438].copy_from_slice(&0x2070u64.to_le_bytes());
    // DLL Name at offset 0x450 (RVA 0x2050)
    let dll = b"xgameruntime.dll\0";
    buf[0x450..0x450 + dll.len()].copy_from_slice(dll);
    // Hint/Name at offset 0x470 (RVA 0x2070): u16 hint=0 + "XGameRuntimeInitialize\0"
    let sym = b"XGameRuntimeInitialize\0";
    buf[0x472..0x472 + sym.len()].copy_from_slice(sym);

    buf
}

/// Synthesizes a clean-room minimal PlayStation Orbis/FreeBSD ELF64 (`x86_64`) executable for testing & demos.
pub fn build_minimal_elf64_orbis(code_bytes: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 0x400];
    // ELF64 header (64 bytes)
    buf[0..4].copy_from_slice(b"\x7FELF");
    buf[4] = 2; // 64-bit
    buf[5] = 1; // little-endian
    buf[6] = 1; // version
    buf[7] = 9; // EI_OSABI = FreeBSD / Orbis
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&0x0000_0008_0000_0200u64.to_le_bytes()); // e_entry
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum (PT_LOAD + PT_DYNAMIC)

    // Program Header 0: PT_LOAD covering 0x200..0x400 at VA 0x0000_0008_0000_0200
    let ph0 = 64usize;
    buf[ph0..ph0 + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    buf[ph0 + 4..ph0 + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[ph0 + 8..ph0 + 16].copy_from_slice(&0x200u64.to_le_bytes()); // p_offset
    buf[ph0 + 16..ph0 + 24].copy_from_slice(&0x0000_0008_0000_0200u64.to_le_bytes()); // p_vaddr
    buf[ph0 + 32..ph0 + 40].copy_from_slice(&0x200u64.to_le_bytes()); // p_filesz
    buf[ph0 + 40..ph0 + 48].copy_from_slice(&0x200u64.to_le_bytes()); // p_memsz
    buf[ph0 + 48..ph0 + 56].copy_from_slice(&0x4000u64.to_le_bytes()); // 16 KiB align

    // Program Header 1: PT_DYNAMIC at offset 0x300 (VA 0x0000_0008_0000_0300), size 48
    let ph1 = ph0 + 56;
    buf[ph1..ph1 + 4].copy_from_slice(&2u32.to_le_bytes()); // PT_DYNAMIC
    buf[ph1 + 4..ph1 + 8].copy_from_slice(&4u32.to_le_bytes()); // PF_R
    buf[ph1 + 8..ph1 + 16].copy_from_slice(&0x300u64.to_le_bytes());
    buf[ph1 + 16..ph1 + 24].copy_from_slice(&0x0000_0008_0000_0300u64.to_le_bytes());
    buf[ph1 + 32..ph1 + 40].copy_from_slice(&48u64.to_le_bytes());
    buf[ph1 + 40..ph1 + 48].copy_from_slice(&48u64.to_le_bytes());

    // Code at 0x200
    let copy_len = code_bytes.len().min(0x100);
    buf[0x200..0x200 + copy_len].copy_from_slice(&code_bytes[..copy_len]);

    // PT_DYNAMIC entries at 0x300: DT_NEEDED(1) -> offset 1, DT_STRTAB(5) -> VA 0x0000_0008_0000_0340, DT_NULL(0)
    buf[0x300..0x308].copy_from_slice(&1u64.to_le_bytes());
    buf[0x308..0x310].copy_from_slice(&1u64.to_le_bytes());
    buf[0x310..0x318].copy_from_slice(&5u64.to_le_bytes());
    buf[0x318..0x320].copy_from_slice(&0x0000_0008_0000_0340u64.to_le_bytes());
    // String table at 0x340
    let st = b"\0libSceVideoOut.sprx\0";
    buf[0x340..0x340 + st.len()].copy_from_slice(st);

    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_refuses_encrypted_self_and_xvd() {
        let mut self_ps4 = vec![0u8; 128];
        self_ps4[0..4].copy_from_slice(&[0x4F, 0x15, 0x3D, 0x1D]);
        assert!(matches!(
            parse_executable(&self_ps4),
            Err(LoaderError::EncryptedContainerUnsupported(_))
        ));

        let mut xvd = vec![0u8; 0x300];
        xvd[0x200..0x208].copy_from_slice(b"Msft-xvd");
        assert!(matches!(
            parse_executable(&xvd),
            Err(LoaderError::EncryptedContainerUnsupported(_))
        ));
    }

    #[test]
    fn test_parse_minimal_pe64_gdk() {
        let pe = build_minimal_pe64_gdk(&[0x48, 0x31, 0xC0, 0xC3]); // xor rax, rax; ret
        let img = parse_executable(&pe).expect("valid PE32+ GDK");
        assert_eq!(img.format, BinaryFormat::Pe64);
        assert_eq!(img.platform, ConsolePlatform::XboxSeriesGdk);
        assert_eq!(img.entry_point_va, 0x0000_0001_4000_1000);
        assert_eq!(img.imported_modules, vec!["xgameruntime.dll"]);
        assert_eq!(img.imported_symbols[0].name, "XGameRuntimeInitialize");
    }

    #[test]
    fn test_parse_minimal_elf64_orbis() {
        let elf = build_minimal_elf64_orbis(&[0x48, 0x31, 0xC0, 0xC3]);
        let img = parse_executable(&elf).expect("valid ELF64 Orbis");
        assert_eq!(img.format, BinaryFormat::Elf64);
        assert_eq!(img.platform, ConsolePlatform::PlayStationOrbis);
        assert_eq!(img.entry_point_va, 0x0000_0008_0000_0200);
        assert_eq!(img.imported_modules, vec!["libSceVideoOut.sprx"]);
    }
}
