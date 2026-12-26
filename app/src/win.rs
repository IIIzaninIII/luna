//! What the window asks of Windows.

use std::io::Read;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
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
    let t = luna_common::process::local_time();
    format!("{:02}:{:02}", t.wHour, t.wMinute)
}

/// Starts a program with no console window, which ends when this one does, however that is.
pub fn spawn(command: &mut Command) -> std::io::Result<Child> {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    luna_common::process::spawn(command.creation_flags(CREATE_NO_WINDOW))
}

/// Asks for a file, over the window that is in front, and waits: not for the thread that draws.
pub fn pick_file(kind: &str, pattern: &str) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize};
    use windows_sys::Win32::UI::Controls::Dialogs::*;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    let (filter, mut file) = (wide(format!("{kind}\0{pattern}\0")), vec![0u16; 32_768]);
    let chosen = unsafe {
        let com = CoInitializeEx(null(), COINIT_APARTMENTTHREADED as u32);
        let mut ask: OPENFILENAMEW = std::mem::zeroed();
        ask.lStructSize = size_of::<OPENFILENAMEW>() as u32;
        ask.hwndOwner = GetForegroundWindow();
        ask.lpstrFilter = filter.as_ptr();
        ask.lpstrFile = file.as_mut_ptr();
        ask.nMaxFile = file.len() as u32;
        ask.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_HIDEREADONLY | OFN_NOCHANGEDIR;
        let chosen = GetOpenFileNameW(&mut ask) != 0;
        if com >= 0 {
            CoUninitialize();
        }
        chosen
    };
    let end = file.iter().position(|c| *c == 0)?;
    chosen.then(|| std::ffi::OsString::from_wide(&file[..end]).into())
}

/// Bytes free for this user in the disk of a folder.
pub fn free_space(folder: &Path) -> Option<u64> {
    let mut free = 0;
    let done = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(wide(folder).as_ptr(), &mut free, null_mut(), null_mut())
    };
    (done != 0).then_some(free)
}

/// What a language model needs of this computer, in GiB.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Machine {
    /// Of the NVIDIA card, or 0 if there is none.
    pub gpu: f32,
    pub driver: u32,
    pub memory: f32,
}

/// Takes some tenths of a second.
pub fn machine() -> Machine {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let memory = unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        GlobalMemoryStatusEx(&mut m);
        m.ullTotalPhys as f32 / (1u64 << 30) as f32
    };
    // it comes with the driver
    let mut ask = Command::new(system32("nvidia-smi.exe"));
    ask.args(["--query-gpu=memory.total,driver_version", "--format=csv,noheader,nounits"]);
    let said = spawn(ask.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null())).and_then(Child::wait_with_output);
    let (gpu, driver) = said.map_or((0.0, 0), |out| cards(&String::from_utf8_lossy(&out.stdout)));
    Machine { gpu, driver, memory }
}

/// The largest one, in GiB, and the driver: "12282, 621.47".
fn cards(said: &str) -> (f32, u32) {
    let card = |line: &str| {
        let (mib, driver) = line.split_once(',')?;
        Some((mib.trim().parse::<f32>().ok()? / 1024.0, driver.trim().split('.').next()?.parse().ok()?))
    };
    said.lines().filter_map(card).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or_default()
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
    fn the_largest_card() {
        assert_eq!(cards("8192, 621.47\r\n12288, 621.47\r\n"), (12.0, 621));
        assert_eq!([cards(""), cards("[N/A], 5\n"), cards("NVIDIA-SMI has failed")], [(0.0, 0); 3]);
        assert!(machine().memory > 1.0);
    }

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
