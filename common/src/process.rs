//! Opening another program, and the time.

use std::os::windows::io::AsRawHandle;
use std::process::{Child, Command};
use std::ptr::null;

use windows_sys::Win32::Foundation::SYSTEMTIME;

/// Starts a program that ends when this one does, however that is.
pub fn spawn(command: &mut Command) -> std::io::Result<Child> {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::JobObjects::*;
    static JOB: OnceLock<usize> = OnceLock::new();
    // never closed: Windows does it at the end, and that is what ends the programs in it
    let job = *JOB.get_or_init(|| unsafe {
        let job = CreateJobObjectW(null(), null());
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let size = size_of_val(&limits) as u32;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits as *const _ as *const _, size);
        job as usize
    });
    let child = command.spawn()?;
    unsafe { AssignProcessToJobObject(job as _, child.as_raw_handle() as _) };
    Ok(child)
}

pub fn local_time() -> SYSTEMTIME {
    unsafe {
        let mut t = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
        t
    }
}

/// Local time "YYYY-MM-DD HH:MM:SS".
pub fn now() -> String {
    let t = local_time();
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond)
}
