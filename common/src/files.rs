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
        let missing = "onnxruntime.dll is not next to the program nor in this repository: unzip the whole package or run install.ps1, or use --ort";
        return near("onnxruntime.dll").ok_or(missing.into());
    };
    // a relative path may start at the exe folder too, as in ort
    let found = exe_dir().map(|d| d.join(&p)).filter(|f| f.is_file()).or_else(|| std::path::absolute(&p).ok());
    let missing = || format!("ONNX Runtime not found: {} (from --ort or ORT_DYLIB_PATH)", p.display());
    found.filter(|f| f.is_file()).ok_or_else(missing)
}

/// The folder of the user's own files (settings.json, names.txt) and of models/: the release package or the repository,
/// where onnxruntime.dll is, or else the exe's.
pub fn home() -> PathBuf {
    let installed = near("onnxruntime.dll").and_then(|f| f.parent().map(Path::to_path_buf));
    installed.or_else(exe_dir).unwrap_or_default()
}

/// The text of a file, in UTF-8 or as Windows PowerShell 5.1 writes it.
///
/// `>>` does not look at what is in the file: Windows PowerShell 5.1 adds UTF-16, and the other shells UTF-8. Nor does it
/// end a last line that had no end.
pub fn decode(bytes: &[u8]) -> String {
    let utf16 = |b: &[u8], unit: fn([u8; 2]) -> u16| {
        String::from_utf16_lossy(&b.chunks_exact(2).map(|c| unit([c[0], c[1]])).collect::<Vec<_>>())
    };
    let (mut wide, mut rest) = match bytes {
        [0xfe, 0xff, rest @ ..] => return utf16(rest, u16::from_be_bytes),
        [0xff, 0xfe, rest @ ..] => (true, rest),
        _ => (false, bytes),
    };
    // the second byte of a letter in UTF-16, up to U+08FF: names in UTF-8 have none of these
    let high = |b: &u8| *b < 9;
    let mut text = String::new();
    while !rest.is_empty() {
        let end = if wide {
            // an end of line with none beside it is in UTF-8, which starts after the last one before it
            let alone = |&i: &usize| rest[i] == b'\n' && !high(&rest[i - 1]) && !rest.get(i + 1).is_some_and(high);
            let line = (1..rest.len()).find(alone);
            line.map_or(rest.len(), |i| rest[..i].iter().rposition(high).map_or(0, |last| last + 1))
        } else {
            rest.iter().position(high).map_or(rest.len(), |second| second.saturating_sub(1))
        };
        let part = &rest[..end];
        text += &if wide { utf16(part, u16::from_le_bytes) } else { String::from_utf8_lossy(part).into_owned() };
        text.push('\n');
        (wide, rest) = (!wide, &rest[end..]);
    }
    text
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
