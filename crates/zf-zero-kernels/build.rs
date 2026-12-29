use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let gen_dir = manifest_dir.join("generated");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let kernels = [
        "untile_sw4kb",
        "hdr_tonemap_pq",
        "cas_sharpen",
        "frame_warp",
        "taa_resolve",
        "audio_spatial_mix",
    ];

    if target_env == "msvc" {
        let cl = env::var("CC").unwrap_or_else(|_| "cl.exe".to_string());
        let mut objs = Vec::new();
        for k in &kernels {
            let c_path = gen_dir.join(format!("{k}.c"));
            println!("cargo:rerun-if-changed={}", c_path.display());
            let obj_path = out_dir.join(format!("{k}.obj"));
            let status = Command::new(&cl)
                .args([
                    "/nologo",
                    "/O2",
                    "/std:c11",
                    "/fp:strict",
                    &format!("/I{}", gen_dir.display()),
                    "/c",
                    c_path.to_str().unwrap(),
                    &format!("/Fo{}", obj_path.display()),
                ])
                .status()
                .expect("failed to invoke MSVC cl.exe on verified Zero C11 kernel");
            assert!(status.success(), "cl.exe failed on {}", c_path.display());
            objs.push(obj_path);
        }
        let lib_path = out_dir.join("zf_zero_kernels.lib");
        let mut lib_cmd = Command::new("lib.exe");
        lib_cmd.arg("/nologo").arg(format!("/OUT:{}", lib_path.display()));
        for o in &objs {
            lib_cmd.arg(o);
        }
        let st = lib_cmd.status().expect("failed to invoke lib.exe");
        assert!(st.success(), "lib.exe failed creating zf_zero_kernels.lib");
    } else {
        let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
        let mut objs = Vec::new();
        for k in &kernels {
            let c_path = gen_dir.join(format!("{k}.c"));
            println!("cargo:rerun-if-changed={}", c_path.display());
            let obj_path = out_dir.join(format!("{k}.o"));
            let status = Command::new(&cc)
                .args([
                    "-std=c11",
                    "-O3",
                    "-ffp-contract=off",
                    "-I",
                    gen_dir.to_str().unwrap(),
                    "-c",
                    c_path.to_str().unwrap(),
                    "-o",
                    obj_path.to_str().unwrap(),
                ])
                .status()
                .expect("failed to invoke C11 compiler on verified Zero kernel");
            assert!(status.success(), "C11 compiler failed on {}", c_path.display());
            objs.push(obj_path);
        }
        let archive = out_dir.join("libzf_zero_kernels.a");
        let mut ar = Command::new("ar");
        ar.arg("rcs").arg(&archive);
        for o in &objs {
            ar.arg(o);
        }
        let st = ar.status().expect("failed to invoke ar");
        assert!(st.success(), "ar failed creating libzf_zero_kernels.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=zf_zero_kernels");
    if env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() != "windows" {
        println!("cargo:rustc-link-lib=m");
    }
}
