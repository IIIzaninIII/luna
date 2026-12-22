//! A "polite" process for running 24/7: below-normal priority and EcoQoS.
//! It does not call timeBeginPeriod (and also asks Windows to ignore timer resolution requests).

use windows_sys::Win32::System::SystemInformation::{GetLocalTime};
use windows_sys::Win32::System::Threading::{
    BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
    PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling, SetPriorityClass, SetProcessInformation,
};

pub fn economize() -> Result<(), String> {
    unsafe {
        let me = GetCurrentProcess();
        if SetPriorityClass(me, BELOW_NORMAL_PRIORITY_CLASS) == 0 {
            return Err(format!("SetPriorityClass failed: {}", std::io::Error::last_os_error()));
        }
    }
    if set_eco(true) { Ok(()) } else { Err(format!("SetProcessInformation (EcoQoS) failed: {}", std::io::Error::last_os_error())) }
}

/// EcoQoS for the whole process, on or off (off: high QoS, for short work someone is waiting for).
pub fn set_eco(on: bool) -> bool {
    unsafe {
        let mask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: mask,
            StateMask: if on { mask } else { PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION },
        };
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            &state as *const _ as *const _,
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        ) != 0
    }
}

/// Takes the current thread out of EcoQoS (the process stays in it). Used on the cpal capture
/// thread: with EcoQoS it sometimes ran late and WASAPI dropped samples (discontinuity).
pub fn thread_without_eco() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
        THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
    };
    let state = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0, // controlled by us and off = HighQoS
    };
    unsafe {
        SetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            &state as *const _ as *const _,
            std::mem::size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
        );
    }
}

/// Local time "YYYY-MM-DD HH:MM:SS".
pub fn now() -> String {
    unsafe {
        let mut t = std::mem::zeroed();
        GetLocalTime(&mut t);
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond
        )
    }
}

/// Local time "YYYYMMDD_HHMMSS_mmm", for file names.
pub fn stamp() -> String {
    unsafe {
        let mut t = std::mem::zeroed();
        GetLocalTime(&mut t);
        format!(
            "{:04}{:02}{:02}_{:02}{:02}{:02}_{:03}",
            t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds
        )
    }
}

/// Gives back to Windows the working-set pages that are not in use (those from loading the
/// model); the ones inference uses come back on their own.
pub fn trim_memory() {
    use windows_sys::Win32::System::Threading::SetProcessWorkingSetSize;
    unsafe {
        SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}
