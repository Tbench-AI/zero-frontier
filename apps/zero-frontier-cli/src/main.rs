use std::env;
use std::fs;
use std::process;

use zf_abi::{CallingConvention, CanonicalCallFrame, GuestRegsX64};
use zf_core::{ConsolePlatform, HostHardwareProfile};
use zf_gpu::{ConsoleGpuCommand, DesktopRenderGraph, GuestFrameInputs};
use zf_hle::HleKernel;
use zf_loader::{build_minimal_elf64_orbis, build_minimal_pe64_gdk, parse_executable};
use zf_shader::gfx10_asm;
use zf_zero_kernels::VERIFIED_KERNEL_CATALOG;

fn print_usage() {
    println!(
        "Zero-Frontier v0.1.0 — Clean-Room Multi-Console Desktop Runtime (Rust + Tbench Zero)\n\
         \n\
         USAGE:\n\
           zero-frontier doctor [--json]\n\
           zero-frontier kernels [--json]\n\
           zero-frontier inspect <executable-path> [--json]\n\
           zero-frontier gen-sample <xbox-gdk|ps-orbis> <output-path>\n\
           zero-frontier run-demo [--platform xbox|ps4|ps5] [--width W] [--height H] [--dump-ppm <path>] [--json]\n"
    );
}

fn cmd_doctor(json: bool) -> i32 {
    let hw = HostHardwareProfile::detect();
    if json {
        println!(
            "{{\n  \"status\": \"ok\",\n  \"os\": \"{}\",\n  \"arch\": \"{}\",\n  \"logical_cores\": {},\n  \"simd_tier\": \"{}\",\n  \"preferred_gpu_backend\": \"{}\",\n  \"verified_zero_kernels\": {},\n  \"enable_frame_warp\": {},\n  \"enable_cas_sharpen\": {}\n}}",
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
        println!("Zero-Frontier Host Doctor");
        println!("  OS / Arch            : {} / {}", hw.os, hw.arch);
        println!("  Logical CPU Cores    : {}", hw.logical_cores);
        println!("  SIMD Tier            : {}", hw.simd_tier);
        println!(
            "  Preferred GPU Target : {}",
            hw.preferred_gpu_backend.zero_target_id()
        );
        println!(
            "  Verified Zero Kernels: {} (Z3-proved across CUDA, ROCm, Metal, Vulkan SPIR-V, C11)",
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
            let comma = if i + 1 < VERIFIED_KERNEL_CATALOG.len() { "," } else { "" };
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
        println!("Z3-Verified Tbench Zero Console-to-Desktop GPU Kernels:");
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
    let stub = [0x48, 0x31, 0xC0, 0xC3]; // xor rax, rax; ret
    let bytes = match kind {
        "xbox-gdk" => build_minimal_pe64_gdk(&stub),
        "ps-orbis" => build_minimal_elf64_orbis(&stub),
        _ => {
            eprintln!("error: unknown sample kind `{kind}` (expected `xbox-gdk` or `ps-orbis`)");
            return 2;
        }
    };
    if let Err(e) = fs::write(out_path, &bytes) {
        eprintln!("error: failed writing `{out_path}`: {e}");
        return 2;
    }
    println!("Generated clean-room `{kind}` sample executable -> {out_path} ({} bytes)", bytes.len());
    0
}

fn cmd_run_demo(args: &[String]) -> i32 {
    let mut platform = ConsolePlatform::XboxSeriesGdk;
    let mut width = 128usize;
    let mut height = 72usize;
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
                width = args[i + 1].parse().unwrap_or(128);
                i += 2;
            }
            "--height" if i + 1 < args.len() => {
                height = args[i + 1].parse().unwrap_or(72);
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
        eprintln!("error: width and height must be >= 16 and multiples of 8 (console 8x8 tile size)");
        return 2;
    }

    // 1. Synthesize & map clean-room guest image + dispatch HLE initialization
    let raw_bin = match platform {
        ConsolePlatform::XboxSeriesGdk => build_minimal_pe64_gdk(&[0x48, 0x31, 0xC0, 0xC3]),
        _ => build_minimal_elf64_orbis(&[0x48, 0x31, 0xC0, 0xC3]),
    };
    let loaded = parse_executable(&raw_bin).expect("clean-room image parse");
    let mut hle = HleKernel::new(platform, ".");
    let mapped_segments = hle.memory.map_loaded_image(&loaded, &raw_bin).expect("W^X segment map");

    let regs = GuestRegsX64::default();
    let call_frame = CanonicalCallFrame::from_guest_call(
        CallingConvention::for_platform(platform),
        &regs,
        &[],
    );
    match platform {
        ConsolePlatform::XboxSeriesGdk => {
            let _ = hle.dispatch_import("xgameruntime.dll", "XGameRuntimeInitialize", &call_frame);
            let _ = hle.dispatch_import("d3d12_xs.dll", "D3D12CreateDevice", &call_frame);
        }
        _ => {
            let _ = hle.dispatch_import("libSceVideoOut", "sceVideoOutOpen", &call_frame);
            let _ = hle.dispatch_import("libSceVideoOut", "sceVideoOutSubmitFlip", &call_frame);
        }
    }

    // 2. Synthesize console tiled HDR frame & run full Z3-verified Zero render graph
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
        println!("  Output Resolution    : {}x{}", rendered.width, rendered.height);
        println!("  Translated SPIR-V    : {} words (SPIR-V 1.3)", rendered.translated_spirv_words);
        println!("  Framebuffer SHA-256  : {}", rendered.frame_sha256);
        println!("  Stereo Audio SHA-256 : {}", rendered.audio_sha256);
        println!("  Pipeline Total Time  : {} us", rendered.telemetry.total_us());
        for span in &rendered.telemetry.spans {
            println!("    - {:<26}: {} us", span.pass_name, span.duration_us);
        }
        if let Some(p) = dump_ppm {
            println!("  Dumped RGB24 PPM     : {p}");
        }
    }
    0
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }
    let json = args.iter().any(|a| a == "--json");
    let code = match args[0].as_str() {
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
                eprintln!("error: `gen-sample` requires <xbox-gdk|ps-orbis> <output-path>");
                2
            } else {
                cmd_gen_sample(&args[1], &args[2])
            }
        }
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
