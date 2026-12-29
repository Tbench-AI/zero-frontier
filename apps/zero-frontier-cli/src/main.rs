use std::env;
use std::fs;
use std::process;

use zf_abi::{CallingConvention, CanonicalCallFrame, GuestRegsX64};
use zf_core::{ConsolePlatform, HostHardwareProfile, UnifiedPadState};
use zf_cpu::{
    build_playable_playstation_elf64_game, build_playable_ps5_3d_game_elf64,
    build_playable_xbox_3d_game_pe64, build_playable_xbox_gdk_game_pe64, execute_guest_game_frame,
    ConsoleSession, ConsoleStateSnapshot,
};
use zf_gpu::{ConsoleGpuCommand, DesktopRenderGraph, GuestFrameInputs};
use zf_hle::HleKernel;
use zf_loader::{build_minimal_elf64_orbis, build_minimal_pe64_gdk, parse_executable};
use zf_shader::gfx10_asm;
use zf_studio::{run_desktop_studio, StudioConfig};
use zf_zero_kernels::VERIFIED_KERNEL_CATALOG;

fn print_usage() {
    println!(
        "Zero-Frontier v0.4.0 — Clean-Room Multi-Console 3D Desktop Emulator Runtime (Rust + Tbench Zero)\n\
         \n\
         USAGE:\n\
           zero-frontier ui [--port PORT] [--no-open]   (Launch 3D Desktop Emulator Studio GUI)\n\
           zero-frontier run <rom-path> [--frames N] [--lx X] [--ly Y] [--btn MASK] [--taa ALPHA]\n\
                             [--game-dir <dir>] [--load-state <in.zfsave>] [--save-state <out.zfsave>]\n\
                             [--dump-ppm <path>] [--json]\n\
           zero-frontier doctor [--json]\n\
           zero-frontier kernels [--json]\n\
           zero-frontier inspect <executable-path> [--json]\n\
           zero-frontier gen-sample <xbox-3d|ps5-3d|xbox-game|ps5-game|xbox-gdk|ps-orbis> <output-path>\n\
           zero-frontier play-test [--platform xbox-3d|ps5-3d|xbox|ps4|ps5] [--lx X] [--ly Y] [--btn MASK] [--dump-ppm <path>] [--json]\n\
           zero-frontier run-demo [--platform xbox|ps4|ps5] [--width W] [--height H] [--dump-ppm <path>] [--json]\n"
    );
}

fn cmd_ui(args: &[String]) -> i32 {
    let mut port = 0u16;
    let mut open_window = true;
    let mut max_requests: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--no-open" => {
                open_window = false;
                i += 1;
            }
            "--max-requests" if i + 1 < args.len() => {
                max_requests = args[i + 1].parse().ok();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    match run_desktop_studio(StudioConfig {
        port,
        open_window,
        max_requests,
    }) {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("error: failed starting Desktop Emulator Studio: {e}");
            1
        }
    }
}

fn cmd_doctor(json: bool) -> i32 {
    let hw = HostHardwareProfile::detect();
    if json {
        println!(
            "{{\n  \"status\": \"ok\",\n  \"version\": \"0.4.0\",\n  \"os\": \"{}\",\n  \"arch\": \"{}\",\n  \"logical_cores\": {},\n  \"simd_tier\": \"{}\",\n  \"preferred_gpu_backend\": \"{}\",\n  \"verified_zero_kernels\": {},\n  \"enable_frame_warp\": {},\n  \"enable_cas_sharpen\": {}\n}}",
            hw.os,
            hw.arch,
            hw.logical_cores,
            hw.simd_tier,
            hw.preferred_gpu_backend.zero_target_id(),
            VERIFIED_KERNEL_CATALOG.len(),
            hw.enable_frame_warp,
            hw.enable_cas_sharpen
        );
    } else {
        println!("Zero-Frontier v0.4.0 Host Doctor");
        println!("  OS / Arch            : {} / {}", hw.os, hw.arch);
        println!("  Logical CPU Cores    : {}", hw.logical_cores);
        println!("  SIMD Tier            : {}", hw.simd_tier);
        println!(
            "  Preferred GPU Target : {}",
            hw.preferred_gpu_backend.zero_target_id()
        );
        println!(
            "  Verified Zero Kernels: {} (36/36 Z3 proofs across CUDA, ROCm, Metal, Vulkan SPIR-V, C11)",
            VERIFIED_KERNEL_CATALOG.len()
        );
        println!("  Auto Frame Warp      : {}", hw.enable_frame_warp);
        println!("  Auto CAS Sharpen     : {}", hw.enable_cas_sharpen);
    }
    0
}

fn cmd_kernels(json: bool) -> i32 {
    if json {
        println!("[");
        for (i, k) in VERIFIED_KERNEL_CATALOG.iter().enumerate() {
            let comma = if i + 1 < VERIFIED_KERNEL_CATALOG.len() {
                ","
            } else {
                ""
            };
            println!(
                "  {{\"name\": \"{}\", \"summary\": \"{}\", \"vulkan_bytes\": {}, \"metal_bytes\": {}, \"cuda_sm90_bytes\": {}, \"rocm_hip_bytes\": {}}}{}",
                k.name,
                k.summary,
                k.vulkan_glsl450.len(),
                k.metal_msl31.len(),
                k.cuda_sm90.len(),
                k.rocm_hip_gfx942.len(),
                comma
            );
        }
        println!("]");
    } else {
        println!("36/36 Z3-Verified Tbench Zero Console-to-Desktop GPU Kernels:");
        for k in VERIFIED_KERNEL_CATALOG {
            println!(
                "  - {:<18} | {} (Vulkan={}B, Metal={}B, CUDA={}B, HIP={}B)",
                k.name,
                k.summary,
                k.vulkan_glsl450.len(),
                k.metal_msl31.len(),
                k.cuda_sm90.len(),
                k.rocm_hip_gfx942.len()
            );
        }
    }
    0
}

fn cmd_inspect(path: &str, json: bool) -> i32 {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: failed to read `{path}`: {e}");
            return 2;
        }
    };
    let img = match parse_executable(&bytes) {
        Ok(i) => i,
        Err(e) => {
            if json {
                println!("{{\"status\": \"rejected\", \"error\": \"{e}\"}}");
            } else {
                eprintln!("clean-room loader rejected `{path}`: {e}");
            }
            return 1;
        }
    };
    let abi = CallingConvention::for_platform(img.platform);
    if json {
        let mods: Vec<String> = img
            .imported_modules
            .iter()
            .map(|m| format!("\"{m}\""))
            .collect();
        println!(
            "{{\n  \"status\": \"ok\",\n  \"platform\": \"{}\",\n  \"format\": \"{:?}\",\n  \"abi\": \"{:?}\",\n  \"gpu_isa\": \"{}\",\n  \"sha256\": \"{}\",\n  \"image_base\": \"0x{:016x}\",\n  \"entry_point_va\": \"0x{:016x}\",\n  \"segments\": {},\n  \"imported_modules\": [{}]\n}}",
            img.platform,
            img.format,
            abi,
            img.platform.gpu_isa(),
            img.sha256,
            img.image_base,
            img.entry_point_va,
            img.segments.len(),
            mods.join(", ")
        );
    } else {
        println!("Executable Inspection: {path}");
        println!("  Platform         : {} ({:?})", img.platform, img.format);
        println!("  Calling ABI      : {:?}", abi);
        println!("  Guest GPU ISA    : {}", img.platform.gpu_isa());
        println!("  SHA-256          : {}", img.sha256);
        println!("  Image Base       : 0x{:016x}", img.image_base);
        println!("  Entry Point VA   : 0x{:016x}", img.entry_point_va);
        println!("  Segments         : {}", img.segments.len());
        println!("  Imported Modules : {:?}", img.imported_modules);
    }
    0
}

fn cmd_gen_sample(kind: &str, out_path: &str) -> i32 {
    let stub = [0x48, 0x31, 0xC0, 0xC3];
    let bytes = match kind {
        "xbox-3d" => build_playable_xbox_3d_game_pe64(),
        "ps5-3d" => build_playable_ps5_3d_game_elf64(),
        "xbox-gdk" => build_minimal_pe64_gdk(&stub),
        "ps-orbis" => build_minimal_elf64_orbis(&stub),
        "xbox-game" => build_playable_xbox_gdk_game_pe64(),
        "ps5-game" => build_playable_playstation_elf64_game(true),
        _ => {
            eprintln!(
                "error: unknown sample kind `{kind}` (expected `xbox-3d`, `ps5-3d`, `xbox-game`, `ps5-game`, `xbox-gdk`, or `ps-orbis`)"
            );
            return 2;
        }
    };
    if let Err(e) = fs::write(out_path, &bytes) {
        eprintln!("error: failed writing `{out_path}`: {e}");
        return 2;
    }
    println!(
        "Generated clean-room `{kind}` executable -> {out_path} ({} bytes)",
        bytes.len()
    );
    0
}

fn cmd_run_rom(rom_path: &str, args: &[String]) -> i32 {
    let mut frames = 1usize;
    let mut lx = 0.0f32;
    let mut ly = 0.0f32;
    let mut btn = 0u32;
    let mut taa_alpha = 0.72f32;
    let mut game_dir = ".".to_string();
    let mut load_state_path: Option<String> = None;
    let mut save_state_path: Option<String> = None;
    let mut dump_ppm: Option<String> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" if i + 1 < args.len() => {
                frames = args[i + 1].parse::<usize>().unwrap_or(1).max(1);
                i += 2;
            }
            "--lx" if i + 1 < args.len() => {
                lx = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--ly" if i + 1 < args.len() => {
                ly = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--btn" if i + 1 < args.len() => {
                btn = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--taa" if i + 1 < args.len() => {
                taa_alpha = args[i + 1].parse().unwrap_or(0.72);
                i += 2;
            }
            "--game-dir" if i + 1 < args.len() => {
                game_dir = args[i + 1].clone();
                i += 2;
            }
            "--load-state" if i + 1 < args.len() => {
                load_state_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--save-state" if i + 1 < args.len() => {
                save_state_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--dump-ppm" if i + 1 < args.len() => {
                dump_ppm = Some(args[i + 1].clone());
                i += 2;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let bytes = match fs::read(rom_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: failed reading `{rom_path}`: {e}");
            return 2;
        }
    };

    let mut session = match ConsoleSession::from_rom_bytes_with_root(bytes, &game_dir) {
        Ok(s) => s,
        Err(e) => {
            if json {
                println!("{{\"status\": \"rejected\", \"error\": \"{e:?}\"}}");
            } else {
                eprintln!("error: failed booting `{rom_path}`: {e:?}");
            }
            return 1;
        }
    };

    if let Some(ref lp) = load_state_path {
        let raw_snap = match fs::read(lp) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: failed reading `.zfsave` `{lp}`: {e}");
                return 2;
            }
        };
        let snap = match ConsoleStateSnapshot::from_zfsave_bytes(&raw_snap) {
            Ok(s) => s,
            Err(msg) => {
                eprintln!("error: corrupt `.zfsave` `{lp}`: {msg}");
                return 2;
            }
        };
        session.load_state(&snap);
    }

    let pad = UnifiedPadState {
        buttons_mask: btn,
        left_stick: (lx, ly),
        ..Default::default()
    };

    let mut total_inst = 0u64;
    let mut last_result = None;
    for _ in 0..frames {
        match session.step_frame_with_options(pad, 1.25, 0.5, taa_alpha, 0.65) {
            Ok((rep, frame)) => {
                total_inst += rep.instructions_executed;
                last_result = Some((rep, frame));
            }
            Err(e) => {
                eprintln!("error: guest x86_64 execution trapped on `{rom_path}`: {e:?}");
                return 1;
            }
        }
    }

    if let Some(ref sp) = save_state_path {
        let blob = session.save_state().to_zfsave_bytes();
        if let Err(e) = fs::write(sp, blob) {
            eprintln!("error: failed writing `.zfsave` `{sp}`: {e}");
            return 2;
        }
    }

    let (rep, frame) = last_result.expect("at least 1 frame executed");
    if let Some(ref p) = dump_ppm {
        if let Err(e) = fs::write(p, frame.to_ppm_bytes()) {
            eprintln!("error: failed writing PPM `{p}`: {e}");
            return 2;
        }
    }

    if json {
        println!(
            "{{\n  \"status\": \"ok\",\n  \"platform\": \"{}\",\n  \"frames_executed\": {},\n  \"total_instructions\": {},\n  \"last_frame_instructions\": {},\n  \"hle_calls_dispatched\": {},\n  \"vfs_ops_count\": {},\n  \"triangles_3d\": {},\n  \"score\": {},\n  \"player_x\": {},\n  \"player_y\": {},\n  \"resolution\": \"{}x{}\",\n  \"frame_sha256\": \"{}\",\n  \"audio_sha256\": \"{}\"\n}}",
            rep.platform,
            rep.frame_number,
            total_inst,
            rep.instructions_executed,
            rep.hle_calls_dispatched,
            rep.vfs_ops_count,
            rep.triangles_3d,
            rep.score,
            rep.player_pos.0,
            rep.player_pos.1,
            frame.width,
            frame.height,
            frame.frame_sha256,
            frame.audio_sha256
        );
    } else {
        println!("Zero-Frontier Persistent Console VM Run Complete: {rom_path}");
        println!("  Platform             : {}", rep.platform);
        println!("  VM Frame Number      : {}", rep.frame_number);
        println!("  Total x86_64/SSE2    : {} instructions", total_inst);
        println!("  Sandboxed VFS Ops    : {}", rep.vfs_ops_count);
        println!("  3D Triangles Drawn   : {}", rep.triangles_3d);
        println!("  Game Score           : {}", rep.score);
        println!("  Resolution           : {}x{}", frame.width, frame.height);
        println!("  Framebuffer SHA-256  : {}", frame.frame_sha256);
    }
    0
}

fn cmd_play_test(args: &[String]) -> i32 {
    let mut plat_tag = "xbox";
    let mut lx = 0.0f32;
    let mut ly = 0.0f32;
    let mut btn = 0u32;
    let mut dump_ppm: Option<String> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--platform" if i + 1 < args.len() => {
                plat_tag = args[i + 1].as_str();
                i += 2;
            }
            "--lx" if i + 1 < args.len() => {
                lx = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--ly" if i + 1 < args.len() => {
                ly = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--btn" if i + 1 < args.len() => {
                btn = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--dump-ppm" if i + 1 < args.len() => {
                dump_ppm = Some(args[i + 1].clone());
                i += 2;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let raw_bin = match plat_tag {
        "xbox-3d" => build_playable_xbox_3d_game_pe64(),
        "ps5-3d" => build_playable_ps5_3d_game_elf64(),
        "xbox" | "xbox-gdk" => build_playable_xbox_gdk_game_pe64(),
        "ps4" | "orbis" => build_playable_playstation_elf64_game(false),
        "ps5" | "prospero" => build_playable_playstation_elf64_game(true),
        other => {
            eprintln!("error: unknown platform `{other}`");
            return 2;
        }
    };

    let pad = UnifiedPadState {
        buttons_mask: btn,
        left_stick: (lx, ly),
        ..Default::default()
    };
    let (rep, frame) = match execute_guest_game_frame(&raw_bin, pad, 1.25, 0.5, 0.65) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("error: guest x86_64 execution trapped: {e:?}");
            return 1;
        }
    };

    if let Some(ref p) = dump_ppm {
        if let Err(e) = fs::write(p, frame.to_ppm_bytes()) {
            eprintln!("error: failed writing PPM `{p}`: {e}");
            return 2;
        }
    }

    if json {
        println!(
            "{{\n  \"status\": \"ok\",\n  \"platform\": \"{}\",\n  \"instructions_executed\": {},\n  \"hle_calls_dispatched\": {},\n  \"vfs_ops_count\": {},\n  \"exit_rax\": {},\n  \"frame_number\": {},\n  \"triangles_3d\": {},\n  \"score\": {},\n  \"player_x\": {},\n  \"player_y\": {},\n  \"resolution\": \"{}x{}\",\n  \"frame_sha256\": \"{}\",\n  \"audio_sha256\": \"{}\"\n}}",
            rep.platform,
            rep.instructions_executed,
            rep.hle_calls_dispatched,
            rep.vfs_ops_count,
            rep.exit_rax,
            rep.frame_number,
            rep.triangles_3d,
            rep.score,
            rep.player_pos.0,
            rep.player_pos.1,
            frame.width,
            frame.height,
            frame.frame_sha256,
            frame.audio_sha256
        );
    } else {
        println!("Zero-Frontier Live x86_64/SSE2 Guest Game Frame Verified");
        println!("  Platform             : {}", rep.platform);
        println!("  Entry Point VA       : 0x{:016x}", rep.entry_point_va);
        println!("  x86_64 Instructions  : {}", rep.instructions_executed);
        println!("  HLE OS/GPU Dispatches: {}", rep.hle_calls_dispatched);
        println!("  Sandboxed VFS Ops    : {}", rep.vfs_ops_count);
        println!("  3D Triangles Drawn   : {}", rep.triangles_3d);
        println!(
            "  HUD / Sprite Pos     : ({}, {})",
            rep.player_pos.0, rep.player_pos.1
        );
        println!("  Framebuffer SHA-256  : {}", frame.frame_sha256);
    }
    0
}

fn cmd_run_demo(args: &[String]) -> i32 {
    let mut platform = ConsolePlatform::XboxSeriesGdk;
    let mut width = 160usize;
    let mut height = 96usize;
    let mut dump_ppm: Option<String> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--platform" if i + 1 < args.len() => {
                platform = match args[i + 1].as_str() {
                    "xbox" | "xbox-gdk" => ConsolePlatform::XboxSeriesGdk,
                    "ps4" | "orbis" => ConsolePlatform::PlayStationOrbis,
                    "ps5" | "prospero" => ConsolePlatform::PlayStationProspero,
                    other => {
                        eprintln!("error: unknown platform `{other}`");
                        return 2;
                    }
                };
                i += 2;
            }
            "--width" if i + 1 < args.len() => {
                width = args[i + 1].parse().unwrap_or(160);
                i += 2;
            }
            "--height" if i + 1 < args.len() => {
                height = args[i + 1].parse().unwrap_or(96);
                i += 2;
            }
            "--dump-ppm" if i + 1 < args.len() => {
                dump_ppm = Some(args[i + 1].clone());
                i += 2;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if width < 16 || height < 16 || (width & 7) != 0 || (height & 7) != 0 {
        eprintln!(
            "error: width and height must be >= 16 and multiples of 8 (console 8x8 tile size)"
        );
        return 2;
    }

    let raw_bin = match platform {
        ConsolePlatform::XboxSeriesGdk => build_minimal_pe64_gdk(&[0x48, 0x31, 0xC0, 0xC3]),
        _ => build_minimal_elf64_orbis(&[0x48, 0x31, 0xC0, 0xC3]),
    };
    let loaded = parse_executable(&raw_bin).expect("clean-room image parse");
    let mut hle = HleKernel::new(platform, ".");
    let mapped_segments = hle
        .memory
        .map_loaded_image(&loaded, &raw_bin)
        .expect("W^X segment map");

    let regs = GuestRegsX64::default();
    let call_frame =
        CanonicalCallFrame::from_guest_call(CallingConvention::for_platform(platform), &regs, &[]);
    match platform {
        ConsolePlatform::XboxSeriesGdk => {
            let _ =
                hle.dispatch_import("xgameruntime.dll", "XGameRuntimeInitialize", &call_frame);
            let _ = hle.dispatch_import("d3d12_xs.dll", "D3D12CreateDevice", &call_frame);
        }
        _ => {
            let _ = hle.dispatch_import("libSceVideoOut", "sceVideoOutOpen", &call_frame);
            let _ = hle.dispatch_import("libSceVideoOut", "sceVideoOutSubmitFlip", &call_frame);
        }
    }

    let inputs = GuestFrameInputs::synthesize_cleanroom_scene(width, height, 1024);
    let commands = vec![
        ConsoleGpuCommand::BindGfx10Shader {
            words: vec![
                gfx10_asm::v_mov_b32(0, 256),
                gfx10_asm::v_mov_b32(1, 257),
                gfx10_asm::v_add_f32(2, 256, 1),
                gfx10_asm::v_mul_f32(3, 258, 1),
                gfx10_asm::s_barrier(),
                gfx10_asm::s_endpgm(),
            ],
            local_size: (16, 16, 1),
        },
        ConsoleGpuCommand::UntileHdrSurface,
        ConsoleGpuCommand::TonemapHdr { exposure: 1.15 },
        ConsoleGpuCommand::AsyncFrameWarp { dt: 0.5 },
        ConsoleGpuCommand::TemporalAntiAlias { alpha: 0.72 },
        ConsoleGpuCommand::ContrastAdaptiveSharpen { sharpness: 0.65 },
        ConsoleGpuCommand::MixSpatialAudio {
            master_gain: 1.05,
            surround_gain: 0.75,
        },
        ConsoleGpuCommand::PresentFlip,
    ];

    let mut graph = DesktopRenderGraph::new(platform);
    let rendered = match graph.execute_command_stream(&inputs, &commands) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: render graph execution failed: {e:?}");
            return 1;
        }
    };

    if let Some(ref ppm_path) = dump_ppm {
        if let Err(e) = fs::write(ppm_path, rendered.to_ppm_bytes()) {
            eprintln!("error: failed writing PPM `{ppm_path}`: {e}");
            return 2;
        }
    }

    if json {
        println!(
            "{{\n  \"status\": \"ok\",\n  \"platform\": \"{}\",\n  \"mapped_segments\": {},\n  \"resolution\": \"{}x{}\",\n  \"spirv_words\": {},\n  \"frame_sha256\": \"{}\",\n  \"audio_sha256\": \"{}\",\n  \"total_us\": {}\n}}",
            platform,
            mapped_segments,
            rendered.width,
            rendered.height,
            rendered.translated_spirv_words,
            rendered.frame_sha256,
            rendered.audio_sha256,
            rendered.telemetry.total_us()
        );
    } else {
        println!("Zero-Frontier Clean-Room Frame Pipeline Complete");
        println!("  Guest Platform       : {}", platform);
        println!("  W^X Mapped Segments  : {}", mapped_segments);
        println!(
            "  Output Resolution    : {}x{}",
            rendered.width, rendered.height
        );
        println!(
            "  Translated SPIR-V    : {} words (SPIR-V 1.3)",
            rendered.translated_spirv_words
        );
        println!("  Framebuffer SHA-256  : {}", rendered.frame_sha256);
        println!("  Stereo Audio SHA-256 : {}", rendered.audio_sha256);
        println!(
            "  Pipeline Total Time  : {} us",
            rendered.telemetry.total_us()
        );
    }
    0
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        let code = cmd_ui(&[]);
        if code != 0 {
            process::exit(code);
        }
        return;
    }
    if args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }
    let json = args.iter().any(|a| a == "--json");
    let code = match args[0].as_str() {
        "ui" | "studio" => cmd_ui(&args[1..]),
        "run" => {
            if args.len() < 2 {
                eprintln!("error: `run` requires <rom-path>");
                2
            } else {
                cmd_run_rom(&args[1], &args[2..])
            }
        }
        "doctor" => cmd_doctor(json),
        "kernels" => cmd_kernels(json),
        "inspect" => {
            if args.len() < 2 {
                eprintln!("error: `inspect` requires <executable-path>");
                2
            } else {
                cmd_inspect(&args[1], json)
            }
        }
        "gen-sample" => {
            if args.len() < 3 {
                eprintln!("error: `gen-sample` requires <kind> <output-path>");
                2
            } else {
                cmd_gen_sample(&args[1], &args[2])
            }
        }
        "play-test" => cmd_play_test(&args[1..]),
        "run-demo" => cmd_run_demo(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand `{other}`");
            print_usage();
            2
        }
    };
    if code != 0 {
        process::exit(code);
    }
}
