use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_kolibry_metal)");
    println!("cargo::rustc-check-cfg=cfg(has_kolibry_cuda)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=shaders/kolibry_metal.metal");
    println!("cargo:rerun-if-changed=shaders/kolibry_cuda.cu");
    println!("cargo:rerun-if-changed=ffi/kolibry_metal_bridge.m");

    let has_std = env::var_os("CARGO_FEATURE_STD").is_some();
    if !has_std {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));

    if target_os == "macos" {
        build_metal(&out_dir);
    } else if target_os == "linux" {
        try_build_cuda_ptx(&out_dir);
    }
}

fn build_metal(out_dir: &Path) {
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let metal_src = manifest_dir.join("shaders/kolibry_metal.metal");
    let bridge_src = manifest_dir.join("ffi/kolibry_metal_bridge.m");

    let air_path = out_dir.join("kolibry_metal.air");
    let metallib_path = out_dir.join("kolibry_metal.metallib");
    let obj_path = out_dir.join("kolibry_metal_bridge.o");
    let lib_path = out_dir.join("libkolibry_metal_bridge.a");

    let status_metal = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-O3",
            "-ffast-math",
            "-c",
            metal_src.to_str().expect("valid utf-8 metal path"),
            "-o",
            air_path.to_str().expect("valid utf-8 air path"),
        ])
        .status()
        .expect("failed to execute xcrun metal");
    assert!(
        status_metal.success(),
        "xcrun metal compilation failed with status {status_metal}"
    );

    let status_lib = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metallib",
            air_path.to_str().expect("valid utf-8 air path"),
            "-o",
            metallib_path.to_str().expect("valid utf-8 metallib path"),
        ])
        .status()
        .expect("failed to execute xcrun metallib");
    assert!(
        status_lib.success(),
        "xcrun metallib linking failed with status {status_lib}"
    );

    let status_clang = Command::new("xcrun")
        .args([
            "clang",
            "-fobjc-arc",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror=implicit-function-declaration",
            "-c",
            bridge_src.to_str().expect("valid utf-8 bridge path"),
            "-o",
            obj_path.to_str().expect("valid utf-8 obj path"),
        ])
        .status()
        .expect("failed to execute xcrun clang");
    assert!(
        status_clang.success(),
        "xcrun clang failed for kolibry_metal_bridge.m with status {status_clang}"
    );

    if lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
    }
    let status_ar = Command::new("ar")
        .args([
            "rcs",
            lib_path.to_str().expect("valid utf-8 archive path"),
            obj_path.to_str().expect("valid utf-8 obj path"),
        ])
        .status()
        .expect("failed to execute ar");
    assert!(status_ar.success(), "ar failed with status {status_ar}");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=kolibry_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-cfg=has_kolibry_metal");
}

fn try_build_cuda_ptx(out_dir: &Path) {
    let Ok(output) = Command::new("nvcc").arg("--version").output() else {
        return;
    };
    if !output.status.success() {
        return;
    }

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let cu_src = manifest_dir.join("shaders/kolibry_cuda.cu");
    let ptx_out = out_dir.join("kolibry_cuda.ptx");

    let status = Command::new("nvcc")
        .args([
            "-arch=sm_89",
            "-ptx",
            "-O3",
            "--use_fast_math",
            cu_src.to_str().expect("valid utf-8 cu path"),
            "-o",
            ptx_out.to_str().expect("valid utf-8 ptx path"),
        ])
        .status();

    if let Ok(st) = status
        && st.success()
    {
        println!(
            "cargo:rustc-env=KOLIBRY_CUDA_PTX_PATH={}",
            ptx_out.display()
        );
        println!("cargo:rustc-cfg=has_kolibry_cuda");
    }
}
