//! What else this computer is doing: a program in full screen, which is most likely a game and needs the GPU, and how much
//! memory there is.

use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HWND, LPARAM, RECT};
use windows_sys::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
use windows_sys::Win32::UI::Shell::{
    QUNS_BUSY, QUNS_PRESENTATION_MODE, QUNS_RUNNING_D3D_FULL_SCREEN, SHQueryUserNotificationState,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GWL_EXSTYLE, GWL_STYLE, GetClassNameW, GetForegroundWindow, GetWindowLongW, GetWindowRect, IsIconic,
    IsWindowVisible, WS_CAPTION, WS_EX_TRANSPARENT, WS_THICKFRAME,
};

/// Alt+Tab and the like take the whole screen for a moment.
const FOR_SURE: Duration = Duration::from_secs(3);

#[derive(Default)]
pub struct Screen {
    full_since: Option<Instant>,
}

impl Screen {
    /// Whether a program has been in full screen for some seconds. To be asked every now and then.
    pub fn full(&mut self) -> bool {
        self.seen(full_now(), Instant::now())
    }

    fn seen(&mut self, full: bool, now: Instant) -> bool {
        self.full_since = full.then(|| self.full_since.unwrap_or(now));
        self.full_since.is_some_and(|since| now.duration_since(since) >= FOR_SURE)
    }
}

fn full_now() -> bool {
    let mut state = 0;
    let told = unsafe { SHQueryUserNotificationState(&mut state) } == 0;
    let sure = [QUNS_RUNNING_D3D_FULL_SCREEN, QUNS_PRESENTATION_MODE].contains(&state);
    // it is also "busy", all the time, when another program draws the desktop instead of the Explorer
    told && (sure || state == QUNS_BUSY && some_is_full()) || is_full(unsafe { GetForegroundWindow() })
}

/// Whether any window that can be seen takes the whole screen.
fn some_is_full() -> bool {
    unsafe extern "system" fn look(window: HWND, found: LPARAM) -> i32 {
        unsafe {
            let mut hidden = 0u32;
            DwmGetWindowAttribute(window, DWMWA_CLOAKED as u32, (&raw mut hidden).cast(), 4);
            // what lets the clicks through is drawn over the others, like the counters of a game
            let over = GetWindowLongW(window, GWL_EXSTYLE) as u32 & WS_EX_TRANSPARENT != 0;
            let seen = IsWindowVisible(window) != 0 && IsIconic(window) == 0 && hidden == 0 && !over;
            if seen && is_full(window) {
                *(found as *mut bool) = true;
                return 0;
            }
        }
        1
    }
    let mut found = false;
    unsafe { EnumWindows(Some(look), &raw mut found as LPARAM) };
    found
}

/// Windows does not promise to tell of a game in a window with no frame.
fn is_full(window: HWND) -> bool {
    unsafe {
        let mut rect: RECT = std::mem::zeroed();
        let mut monitor: MONITORINFO = std::mem::zeroed();
        monitor.cbSize = size_of::<MONITORINFO>() as u32;
        if window.is_null()
            || GetWindowRect(window, &mut rect) == 0
            || GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &mut monitor) == 0
        {
            return false;
        }
        let mut class = [0; 64];
        let n = GetClassNameW(window, class.as_mut_ptr(), class.len() as i32);
        let class = String::from_utf16_lossy(&class[..n.max(0) as usize]);
        fills(rect, monitor.rcMonitor, GetWindowLongW(window, GWL_STYLE) as u32, &class)
    }
}

/// With no title and no border, as high as the screen and at least half as wide: a game may leave the sides of a very wide
/// screen black. A maximized window also takes all of it, if the taskbar hides itself, but it has a title.
fn fills(window: RECT, screen: RECT, style: u32, class: &str) -> bool {
    // the desktop, Alt+Tab, and what Windows draws over everything
    const WINDOWS: [&str; 4] = ["Progman", "WorkerW", "XamlExplorerHostIslandWindow", "Windows.UI.Core.CoreWindow"];
    let framed = style & WS_CAPTION == WS_CAPTION || style & WS_THICKFRAME != 0;
    let high = window.top <= screen.top && window.bottom >= screen.bottom;
    let wide = window.right.min(screen.right) - window.left.max(screen.left);
    !framed && high && 2 * wide >= screen.right - screen.left && !WINDOWS.contains(&class)
}

/// How many bytes programs can still take.
pub fn free_memory() -> u64 {
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        GlobalMemoryStatusEx(&mut m);
        m.ullAvailPhys
    }
}

/// How many bytes of memory this program has now, or 0 if it is not open.
pub fn memory_of(pid: u32) -> u64 {
    unsafe {
        let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if process.is_null() {
            return 0;
        }
        let mut m: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        GetProcessMemoryInfo(process, &mut m, size_of::<PROCESS_MEMORY_COUNTERS>() as u32);
        CloseHandle(process);
        m.WorkingSetSize as u64
    }
}

#[cfg(test)]
mod tests {
    use windows_sys::Win32::UI::WindowsAndMessaging::{WS_POPUP, WS_VISIBLE};

    use super::*;

    #[test]
    fn what_fills_the_screen() {
        let rect = |left, top, right, bottom| RECT { left, top, right, bottom };
        let (wide, common) = (rect(0, 0, 5120, 1440), rect(1920, 0, 3840, 1080));
        let game = WS_POPUP | WS_VISIBLE;
        let program = WS_CAPTION | WS_THICKFRAME | WS_VISIBLE;
        for (window, screen, style, class, full) in [
            (wide, wide, game, "UnityWndClass", true),
            (rect(1280, 0, 3840, 1440), wide, game, "UnrealWindow", true),
            (common, common, game, "SDL_app", true),
            // maximized, with a taskbar that hides itself
            (rect(-8, -8, 5128, 1448), wide, program, "Chrome_WidgetWin_1", false),
            (rect(1912, -8, 3848, 1088), common, program, "Notepad", false),
            // a menu, a small window with no frame and the ones of Windows
            (rect(0, 0, 300, 1440), wide, game, "Menu", false),
            (rect(2000, 100, 3800, 1000), common, game, "Splash", false),
            (wide, wide, game, "Progman", false),
            (wide, wide, game, "Windows.UI.Core.CoreWindow", false),
        ] {
            assert_eq!(fills(window, screen, style, class), full, "{class}");
        }
    }

    /// With nothing in full screen: --ignored
    #[test]
    #[ignore]
    fn nothing_is_full() {
        assert!(!some_is_full() && !full_now());
    }

    #[test]
    fn only_after_some_seconds() {
        let (mut screen, start) = (Screen::default(), Instant::now());
        let mut at = |s, full| screen.seen(full, start + Duration::from_secs(s));
        assert_eq!([at(0, true), at(2, true), at(3, true), at(9, true)], [false, false, true, true]);
        assert_eq!([at(10, false), at(11, true), at(13, true), at(14, true)], [false, false, false, true]);
    }

    #[test]
    fn the_memory() {
        let (free, own) = (free_memory(), memory_of(std::process::id()));
        assert!(free > 1 << 20 && own > 1 << 20 && own < 1 << 32, "{free} {own}");
        assert_eq!(memory_of(u32::MAX), 0);
    }
}
