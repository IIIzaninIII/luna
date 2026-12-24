//! What the window asks of Windows.

use std::io::Read;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::ptr::{null, null_mut};

fn wide(s: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    s.as_ref().encode_wide().chain([0]).collect()
}

/// There is no console to write to.
pub fn show_error(text: &str) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MessageBoxW};
    unsafe { MessageBoxW(null_mut(), wide(text).as_ptr(), wide("Luna").as_ptr(), MB_ICONERROR) };
}

/// Opens a page in the user's browser.
pub fn open_page(url: &str) {
    use windows_sys::Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL};
    unsafe { ShellExecuteW(null_mut(), wide("open").as_ptr(), wide(url).as_ptr(), null(), null(), SW_SHOWNORMAL) };
}

pub fn system32(file: &str) -> PathBuf {
    let windows = std::env::var_os("SystemRoot").map_or("C:\\Windows".into(), PathBuf::from);
    windows.join("System32").join(file)
}

/// "HH:MM".
pub fn now() -> String {
    unsafe {
        let mut t = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
        format!("{:02}:{:02}", t.wHour, t.wMinute)
    }
}

/// Starts a program with no console window, which ends when this one does, however that is.
pub fn spawn(command: &mut Command) -> std::io::Result<Child> {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::JobObjects::*;
    static JOB: OnceLock<usize> = OnceLock::new();
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    // never closed: Windows does it at the end, and that is what ends the programs in it
    let job = *JOB.get_or_init(|| unsafe {
        let job = CreateJobObjectW(null(), null());
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let size = size_of_val(&limits) as u32;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits as *const _ as *const _, size);
        job as usize
    });
    let child = command.creation_flags(CREATE_NO_WINDOW).spawn()?;
    unsafe { AssignProcessToJobObject(job as _, child.as_raw_handle() as _) };
    Ok(child)
}

/// Bytes free for this user in the disk of a folder.
pub fn free_space(folder: &Path) -> Option<u64> {
    let mut free = 0;
    let done = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(wide(folder).as_ptr(), &mut free, null_mut(), null_mut())
    };
    (done != 0).then_some(free)
}

/// The version of a DLL, as (major, minor).
fn version(file: &Path) -> Option<(u32, u32)> {
    use windows_sys::Win32::Storage::FileSystem::{GetFileVersionInfoSizeW, GetFileVersionInfoW, VS_FIXEDFILEINFO, VerQueryValueW};
    let file = wide(file);
    unsafe {
        let mut data = vec![0u8; GetFileVersionInfoSizeW(file.as_ptr(), null_mut()) as usize];
        let (mut info, mut size) = (null_mut(), 0);
        if data.is_empty()
            || GetFileVersionInfoW(file.as_ptr(), 0, data.len() as u32, data.as_mut_ptr().cast()) == 0
            || VerQueryValueW(data.as_ptr().cast(), wide("\\").as_ptr(), &mut info, &mut size) == 0
        {
            return None;
        }
        let version = (*info.cast::<VS_FIXEDFILEINFO>()).dwFileVersionMS;
        Some((version >> 16, version & 0xffff))
    }
}

/// Whether the Visual C++ Redistributable is here, and new enough for ONNX Runtime (as install.ps1 sees it).
pub fn has_visual_cpp() -> bool {
    let dlls = ["msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"];
    dlls.iter().all(|dll| version(&system32(dll)).is_some_and(|v| v >= (14, 44)))
}

/// The SHA-256 of a file, in hexadecimal. `go_on` hears how much was read, and false stops it.
pub fn sha256(file: &Path, mut go_on: impl FnMut(u64) -> bool) -> std::io::Result<String> {
    use windows_sys::Win32::Security::Cryptography::*;
    let mut file = std::fs::File::open(file)?;
    let mut buffer = vec![0u8; 1 << 20];
    let (mut hash, mut digest, mut done) = (null_mut(), [0u8; 32], 0);
    let ok = |status: i32| if status == 0 { Ok(()) } else { Err(std::io::Error::other(format!("SHA-256: {status:#x}"))) };
    ok(unsafe { BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &mut hash, null_mut(), 0, null(), 0, 0) })?;
    let read = loop {
        match file.read(&mut buffer) {
            Ok(0) => break Ok(()),
            Ok(n) => {
                done += n as u64;
                let status = unsafe { BCryptHashData(hash, buffer.as_ptr(), n as u32, 0) };
                if let Err(e) = ok(status) {
                    break Err(e);
                }
                if !go_on(done) {
                    break Err(std::io::ErrorKind::Interrupted.into());
                }
            }
            Err(e) => break Err(e),
        }
    };
    let end = read.and_then(|_| ok(unsafe { BCryptFinishHash(hash, digest.as_mut_ptr(), 32, 0) }));
    unsafe { BCryptDestroyHash(hash) };
    end.map(|_| digest.iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_answers() {
        assert!(version(&system32("curl.exe")).unwrap().0 >= 7);
        assert_eq!(version(&system32("no such.dll")), None);
        assert!(free_space(&std::env::temp_dir()).unwrap() > 0);
        let file = std::env::temp_dir().join(format!("luna_sha_{}", std::process::id()));
        std::fs::write(&file, "abc").unwrap();
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(sha256(&file, |_| true).unwrap(), abc);
        assert!(sha256(&file, |_| false).is_err());
        std::fs::remove_file(file).unwrap();
    }
}
