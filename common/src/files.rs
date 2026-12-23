//! Where the files of the programs are: next to the exe (the release package) or in the repository.

use std::path::{Path, PathBuf};

/// Folder of the executable.
fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))
}

/// Repository root when running from target/<profile>/<program>.exe.
fn repo_dir() -> Option<PathBuf> {
    exe_dir().and_then(|d| d.ancestors().nth(2).map(Path::to_path_buf))
}

/// A file next to the exe or in the repository, if it exists.
pub fn near(rel: &str) -> Option<PathBuf> {
    [exe_dir(), repo_dir()].into_iter().flatten().map(|d| d.join(rel)).find(|p| p.exists())
}

/// A model that comes with a part of this repository: next to the exe (the release package) or in the part's folder.
pub fn part_file(part: &str, rel: &str) -> PathBuf {
    near(rel).or_else(|| near(&format!("{part}/{rel}"))).unwrap_or_else(|| format!("{part}/{rel}").into())
}

/// The onnxruntime.dll to load: `given` (--ort), ORT_DYLIB_PATH, or the one that install.ps1 leaves. Always the path of a
/// file that exists: with a bare name Windows would look for it by itself, and find the old one in System32.
pub fn onnxruntime(given: Option<PathBuf>) -> Result<PathBuf, String> {
    let variable = || std::env::var_os("ORT_DYLIB_PATH").filter(|p| !p.is_empty()).map(PathBuf::from);
    let Some(p) = given.or_else(variable) else {
        let missing = "onnxruntime.dll is not next to the program nor in this repository: run install.ps1, or use --ort";
        return near("onnxruntime.dll").ok_or(missing.into());
    };
    // a relative path may start at the exe folder too, as in ort
    let found = exe_dir().map(|d| d.join(&p)).filter(|f| f.is_file()).or_else(|| std::path::absolute(&p).ok());
    let missing = || format!("ONNX Runtime not found: {} (from --ort or ORT_DYLIB_PATH)", p.display());
    found.filter(|f| f.is_file()).ok_or_else(missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dll_of_windows_is_never_used() {
        // the tests run in a folder without these DLLs, but Windows has ones that LoadLibrary would find
        for dll in ["onnxruntime.dll", "kernel32.dll"] {
            let e = onnxruntime(Some(dll.into())).unwrap_err();
            assert_eq!(e, format!("ONNX Runtime not found: {dll} (from --ort or ORT_DYLIB_PATH)"));
        }
        let found = onnxruntime(Some("Cargo.toml".into())).unwrap();
        assert!(found.is_absolute() && found.ends_with("Cargo.toml"));
    }
}
