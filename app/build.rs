//! Luna.exe is who says that the Visual C++ Redistributable is missing, so it cannot need it: its C runtime goes inside,
//! and only the part that comes with Windows (ucrt) stays out.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|e| e == "msvc") {
        for arg in ["/NODEFAULTLIB:msvcrt.lib", "/NODEFAULTLIB:vcruntime.lib", "/NODEFAULTLIB:libucrt.lib"] {
            println!("cargo:rustc-link-arg-bins={arg}");
        }
        for lib in ["libcmt", "libvcruntime", "ucrt"] {
            println!("cargo:rustc-link-arg-bins=/DEFAULTLIB:{lib}.lib");
        }
    }
}
