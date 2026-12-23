//! Compiles and runs the C smoke test against libmongreldb.

use std::path::{Path, PathBuf};

#[test]
fn c_smoke_test() {
    use std::process::Command;

    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let header = crate_root.join("include/mongreldb.h");
    let c_source = crate_root.join("tests/c_test.c");
    // Respect CARGO_TARGET_DIR (CI Clean release qualification sets this to
    // /tmp/mongreldb-qualification-target). Otherwise use the root workspace
    // target. Looking under crates/mongreldb-ffi/target can silently link a
    // stale pre-workspace library with an older ABI.
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate_root.join("../..").join("target"));
    let lib_path = target_dir.join("release");
    let sanitize = std::env::var_os("MONGRELDB_C_SANITIZE").is_some();
    let mut binary = std::env::temp_dir();
    binary.push(if sanitize {
        "mongreldb_c_smoke_sanitize"
    } else {
        "mongreldb_c_smoke"
    });
    if cfg!(windows) {
        binary.set_extension("exe");
    }

    assert!(header.exists(), "mongreldb.h not found at {:?}", header);
    assert!(c_source.exists(), "c_test.c not found at {:?}", c_source);

    // Always build into the workspace target dir (not a stale
    // crates/mongreldb-ffi/target or target/<triple> leftover).
    let status = Command::new("cargo")
        .args([
            "build",
            "--release",
            "-p",
            "mongreldb-ffi",
            "--target-dir",
            lib_path
                .parent()
                .expect("release dir has parent")
                .to_str()
                .unwrap(),
        ])
        .current_dir(crate_root.join("../.."))
        .status()
        .expect("failed to build C library");
    assert!(status.success(), "failed to build C library");

    assert!(
        lib_path.join("libmongreldb.so").exists()
            || lib_path.join("libmongreldb.a").exists()
            || lib_path.join("libmongreldb.dylib").exists()
            || lib_path.join("mongreldb.dll").exists()
            || lib_path.join("libmongreldb.dll").exists()
            || lib_path.join("libmongreldb.dll.a").exists()
            || lib_path.join("mongreldb.dll.lib").exists(),
        "libmongreldb not found under {} after cargo build --release (CARGO_TARGET_DIR={:?})",
        lib_path.display(),
        std::env::var_os("CARGO_TARGET_DIR")
    );

    let output = compile_c_smoke(
        &c_source,
        header.parent().unwrap(),
        &lib_path,
        &binary,
        sanitize,
    );

    if !output.status.success() {
        panic!(
            "C compilation failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    // Run the compiled C test. Prefer the just-built release library so a
    // stale debug/triple lib cannot satisfy libmongreldb.so first.
    let mut smoke = Command::new(&binary);
    if cfg!(windows) {
        let dll_src = lib_path.join("mongreldb.dll");
        if dll_src.exists() {
            let dll_dst = binary.with_file_name("mongreldb.dll");
            std::fs::copy(&dll_src, &dll_dst)
                .expect("failed to copy mongreldb.dll next to the C smoke binary");
        }
        let mut paths = vec![lib_path.clone()];
        if let Some(existing) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        smoke.env(
            "PATH",
            std::env::join_paths(paths).expect("failed to build PATH for C smoke test"),
        );
    } else {
        smoke.env("LD_LIBRARY_PATH", &lib_path);
    }
    if sanitize {
        smoke.env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1");
        smoke.env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1");
    }
    let output = smoke.output().expect("failed to run C test binary");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    println!("C test stdout:\n{}", stdout);
    if !stderr.is_empty() {
        eprintln!("C test stderr:\n{}", stderr);
    }

    assert!(
        output.status.success(),
        "C smoke test exited with status {:?}",
        output.status
    );
    assert!(
        stdout.contains("All C smoke tests passed!"),
        "C smoke test did not print success message"
    );
}

fn compile_c_smoke(
    c_source: &Path,
    include_dir: &Path,
    lib_path: &Path,
    binary: &Path,
    sanitize: bool,
) -> std::process::Output {
    #[cfg(all(windows, target_env = "msvc"))]
    {
        let _ = sanitize;
        compile_windows_msvc(c_source, include_dir, lib_path, binary)
    }

    #[cfg(not(all(windows, target_env = "msvc")))]
    {
        let mut compiler = std::process::Command::new("cc");
        compiler.args([
            "-std=c11",
            "-D_GNU_SOURCE",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            binary.to_str().unwrap(),
            c_source.to_str().unwrap(),
            "-I",
            include_dir.to_str().unwrap(),
            "-L",
            lib_path.to_str().unwrap(),
            "-lmongreldb",
        ]);
        if cfg!(unix) {
            compiler.args([
                "-Wl,-rpath",
                lib_path.to_str().unwrap(),
                "-lpthread",
                "-ldl",
                "-lm",
            ]);
        }
        if sanitize {
            compiler.args(["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]);
        }
        compiler.output().expect("failed to invoke cc")
    }
}

#[cfg(all(windows, target_env = "msvc"))]
fn compile_windows_msvc(
    c_source: &Path,
    include_dir: &Path,
    lib_path: &Path,
    binary: &Path,
) -> std::process::Output {
    let target = format!("{}-pc-windows-msvc", std::env::consts::ARCH);
    let mut compiler =
        cc::windows_registry::find(&target, "cl.exe").expect("MSVC cl.exe not found");
    let object = binary.with_extension("obj");
    compiler.args([
        "/nologo",
        "/TC",
        "/std:c11",
        "/W4",
        "/WX",
        &format!("/I{}", include_dir.display()),
        &format!("/Fo:{}", object.display()),
        &format!("/Fe:{}", binary.display()),
        c_source.to_str().expect("C smoke source path is UTF-8"),
        "/link",
        &format!("/LIBPATH:{}", lib_path.display()),
        "mongreldb.dll.lib",
    ]);
    compiler.output().expect("failed to invoke cl")
}
