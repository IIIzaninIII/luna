//! A "polite" process for running 24/7: EcoQoS, at normal priority.
//! It does not call timeBeginPeriod (and also asks Windows to ignore timer resolution requests).

use windows_sys::Win32::System::SystemInformation::{GetLocalTime, GetTickCount64};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, NORMAL_PRIORITY_CLASS, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
    PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling, SetPriorityClass, SetProcessInformation,
};

/// EcoQoS saves the energy. The priority is normal, not lower: with other programs on every core, a lower one gets no
/// CPU at all, and the engine hears nothing. It has to be asked for, because a process inherits a low priority from the
/// one that starts it (Task Scheduler, by default, is below normal).
pub fn economize() -> Result<(), String> {
    unsafe {
        let me = GetCurrentProcess();
        if SetPriorityClass(me, NORMAL_PRIORITY_CLASS) == 0 {
            return Err(format!("SetPriorityClass failed: {}", std::io::Error::last_os_error()));
        }
    }
    if set_eco(true) { Ok(()) } else { Err(format!("SetProcessInformation (EcoQoS) failed: {}", std::io::Error::last_os_error())) }
}

/// EcoQoS for the whole process, on or off (off: high QoS, for short work someone is waiting for).
pub fn set_eco(on: bool) -> bool {
    throttle(on, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION)
}

/// EcoQoS and an `extra` that Windows may not know (Windows 10 has no IGNORE_TIMER_RESOLUTION). It then refuses the
/// whole request, so EcoQoS is asked for again, alone. A refusal takes about 1 µs: no need to remember it.
fn throttle(on: bool, extra: u32) -> bool {
    let speed = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    [speed | extra, speed].into_iter().any(|mask| {
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: mask,
            StateMask: if on { mask } else { mask & !speed },
        };
        let size = std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32;
        unsafe {
            SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state as *const _ as *const _, size) != 0
        }
    })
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

/// Whether no other process of this user has taken this name, in any session: a task that runs without the user logged
/// on is in another one. It is free again when the process ends, however it ends.
pub fn take_name(name: &str) -> bool {
    use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, GetLastError};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    let user = std::env::var("USERNAME").unwrap_or_default().to_lowercase();
    let name: Vec<u16> = format!("Global\\{name}_{user}").encode_utf16().chain([0]).collect();
    unsafe {
        // never closed: Windows does it at the end
        CreateMutexW(std::ptr::null(), 0, name.as_ptr());
        // denied: it is there, and belongs to one that runs as administrator
        !matches!(GetLastError(), ERROR_ALREADY_EXISTS | ERROR_ACCESS_DENIED)
    }
}

/// Time since Windows started, with the time it slept. Setting the clock does not change it.
pub fn uptime_ms() -> u64 {
    unsafe { GetTickCount64() }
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

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Threading::{
        BELOW_NORMAL_PRIORITY_CLASS, GetPriorityClass, GetProcessInformation, IDLE_PRIORITY_CLASS,
    };

    /// Whether this process is in EcoQoS.
    fn eco() -> bool {
        let mut state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: 0,
            StateMask: 0,
        };
        let size = std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32;
        let read = unsafe {
            GetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &mut state as *mut _ as *mut _, size)
        };
        assert!(read != 0, "{}", std::io::Error::last_os_error());
        state.ControlMask & state.StateMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED != 0
    }

    // one test for everything: these are settings of the whole process, and the tests run at the same time
    #[test]
    fn economy_is_ecoqos_at_normal_priority() {
        for inherited in [BELOW_NORMAL_PRIORITY_CLASS, IDLE_PRIORITY_CLASS] {
            assert!(unsafe { SetPriorityClass(GetCurrentProcess(), inherited) } != 0);
            economize().unwrap();
            assert_eq!(unsafe { GetPriorityClass(GetCurrentProcess()) }, NORMAL_PRIORITY_CLASS);
            assert!(eco());
        }
        assert!(set_eco(false) && !eco());
        assert!(set_eco(true) && eco());
        // no Windows knows this bit: refused, as Windows 10 does with IGNORE_TIMER_RESOLUTION
        assert!(throttle(false, 1 << 31) && !eco());
        assert!(throttle(true, 1 << 31) && eco());
    }
}
